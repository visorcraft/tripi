/*
 * test_hf_quantize_unit.c - Comprehensive ASan+UBSan+LSan unit test suite for
 *                           Wave 2 Task V6 (HF SafeTensors validation, load-plan,
 *                           GGUF v3 conversion, deterministic Q8_0/Q4_K quantization,
 *                           imatrix JSON/binary calibration, mixed-precision recipes,
 *                           and atomic failure cleanup).
 */
#define _GNU_SOURCE

#include "tripi_gguf.h"
#include "tripi_hf_convert.h"
#include "tripi_json.h"
#include "tripi_safetensors.h"
#include "tripi_tokenizer.h"

#include <dirent.h>
#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

extern float    tripi_st_fp16_to_f32_portable(uint16_t h);
extern uint16_t tripi_st_f32_to_fp16_portable(float f);

static int g_checks = 0;

#define CHECK(cond, fmt, ...) do { \
    g_checks++; \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        exit(1); \
    } \
} while (0)

/* ============================================================================
 * Deterministic PRNG & Binary Helpers
 * ============================================================================ */

static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;

static uint64_t xorshift64(void) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return x * 2685821657736338717ULL;
}

static float rand_gauss_like(float scale) {
    /* Sum of 4 uniforms in [-0.5, 0.5] -> approximate zero-mean bell curve */
    double s = 0.0;
    for (int i = 0; i < 4; i++) {
        double u = (double)(xorshift64() >> 11) * (1.0 / 9007199254740992.0) - 0.5;
        s += u;
    }
    return (float)(s * (double)scale);
}

static uint16_t f32_to_bf16_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

static float bf16_to_f32_val(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static void write_text_file(const char *path, const char *txt) {
    FILE *fp = fopen(path, "wb");
    CHECK(fp != NULL, "fopen write '%s' failed: %s", path, strerror(errno));
    size_t n = strlen(txt);
    CHECK(fwrite(txt, 1, n, fp) == n, "fwrite '%s' failed", path);
    CHECK(fclose(fp) == 0, "fclose '%s' failed", path);
}

static uint8_t *read_whole_file(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    CHECK(fp != NULL, "fopen read '%s' failed", path);
    CHECK(fseek(fp, 0, SEEK_END) == 0, "fseek failed");
    long sz = ftell(fp);
    CHECK(sz >= 0, "ftell failed");
    rewind(fp);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz + 1u);
    CHECK(buf != NULL, "OOM");
    if (sz > 0) CHECK(fread(buf, 1, (size_t)sz, fp) == (size_t)sz, "fread failed");
    buf[sz] = 0;
    fclose(fp);
    *out_len = (size_t)sz;
    return buf;
}

static void assert_files_byte_identical(const char *p1, const char *p2, const char *label) {
    size_t l1 = 0, l2 = 0;
    uint8_t *b1 = read_whole_file(p1, &l1);
    uint8_t *b2 = read_whole_file(p2, &l2);
    CHECK(l1 == l2, "%s: file size mismatch (%zu vs %zu)", label, l1, l2);
    CHECK(memcmp(b1, b2, l1) == 0, "%s: file bytes differ", label);
    free(b1);
    free(b2);
}

static int count_tmp_files_in_dir(const char *dir) {
    DIR *dp = opendir(dir);
    CHECK(dp != NULL, "opendir '%s' failed", dir);
    int cnt = 0;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (strstr(de->d_name, ".tmp.") != NULL) cnt++;
    }
    closedir(dp);
    return cnt;
}

static void rm_rf_temp_dir(const char *dir) {
    DIR *dp = opendir(dir);
    if (!dp) return;
    struct dirent *de;
    char child[1024];
    while ((de = readdir(dp)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        snprintf(child, sizeof(child), "%s/%s", dir, de->d_name);
        struct stat sb;
        if (lstat(child, &sb) == 0 && S_ISDIR(sb.st_mode)) {
            rm_rf_temp_dir(child);
        } else {
            (void)unlink(child);
        }
    }
    closedir(dp);
    (void)rmdir(dir);
}

/* ============================================================================
 * Synthetic SafeTensors Shard Builder
 * ============================================================================ */

typedef struct {
    char         name[128];
    TriPiStDtype dtype;
    int          ndims;
    uint64_t     dims[2];
    uint8_t     *raw;
    size_t       nbytes;
} SynthStTensor;

typedef struct {
    SynthStTensor *items;
    size_t         len;
    size_t         cap;
} SynthShard;

static void shard_free(SynthShard *sh) {
    for (size_t i = 0; i < sh->len; i++) free(sh->items[i].raw);
    free(sh->items);
    memset(sh, 0, sizeof(*sh));
}

static void shard_add_f32(SynthShard *sh, const char *name, TriPiStDtype dt,
                          int ndims, uint64_t d0, uint64_t d1, const float *vals) {
    if (sh->len == sh->cap) {
        size_t ncap = sh->cap ? sh->cap * 2u : 32u;
        sh->items = (SynthStTensor *)realloc(sh->items, ncap * sizeof(SynthStTensor));
        CHECK(sh->items != NULL, "OOM");
        sh->cap = ncap;
    }
    SynthStTensor *t = &sh->items[sh->len++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->dtype   = dt;
    t->ndims   = ndims;
    t->dims[0] = d0;
    t->dims[1] = d1;
    uint64_t ne = (ndims == 1) ? d0 : (d0 * d1);
    size_t eb = (dt == TRIPI_ST_F32 || dt == TRIPI_ST_I32) ? 4u : 2u;
    t->nbytes = (size_t)ne * eb;
    t->raw = (uint8_t *)malloc(t->nbytes);
    CHECK(t->raw != NULL, "OOM");

    if (dt == TRIPI_ST_F32) {
        memcpy(t->raw, vals, t->nbytes);
    } else if (dt == TRIPI_ST_F16) {
        for (uint64_t i = 0; i < ne; i++) {
            uint16_t h = tripi_st_f32_to_fp16_portable(vals[i]);
            memcpy(t->raw + (size_t)i * 2u, &h, 2u);
        }
    } else if (dt == TRIPI_ST_BF16) {
        for (uint64_t i = 0; i < ne; i++) {
            uint16_t b = f32_to_bf16_bits(vals[i]);
            memcpy(t->raw + (size_t)i * 2u, &b, 2u);
        }
    } else if (dt == TRIPI_ST_I32) {
        for (uint64_t i = 0; i < ne; i++) {
            int32_t v = (int32_t)vals[i];
            memcpy(t->raw + (size_t)i * 4u, &v, 4u);
        }
    }
}

static void shard_write_file(const SynthShard *sh, const char *path) {
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 1024u);
    tripi_jb_puts(&jb, "{");
    uint64_t off = 0;
    for (size_t i = 0; i < sh->len; i++) {
        const SynthStTensor *t = &sh->items[i];
        if (i > 0) tripi_jb_puts(&jb, ",");
        tripi_jb_cstr(&jb, t->name);
        tripi_jb_puts(&jb, ":{\"dtype\":");
        tripi_jb_cstr(&jb, tripi_hf_dtype_name(t->dtype));
        tripi_jb_puts(&jb, ",\"shape\":[");
        for (int d = 0; d < t->ndims; d++) {
            if (d > 0) tripi_jb_puts(&jb, ",");
            tripi_jb_printf(&jb, "%llu", (unsigned long long)t->dims[d]);
        }
        tripi_jb_printf(&jb, "],\"data_offsets\":[%llu,%llu]}",
                        (unsigned long long)off, (unsigned long long)(off + t->nbytes));
        off += t->nbytes;
    }
    tripi_jb_puts(&jb, "}");

    uint64_t hlen = (uint64_t)jb.len;
    FILE *fp = fopen(path, "wb");
    CHECK(fp != NULL, "fopen shard '%s' failed", path);
    CHECK(fwrite(&hlen, 8, 1, fp) == 1, "write hlen failed");
    CHECK(fwrite(jb.buf, 1, jb.len, fp) == jb.len, "write hdr failed");
    for (size_t i = 0; i < sh->len; i++) {
        CHECK(fwrite(sh->items[i].raw, 1, sh->items[i].nbytes, fp) == sh->items[i].nbytes,
              "write tensor payload failed");
    }
    CHECK(fclose(fp) == 0, "fclose shard failed");
    tripi_jb_free(&jb);
}

static float *make_rand_buf(uint64_t ne, float scale) {
    float *p = (float *)malloc((size_t)ne * sizeof(float));
    CHECK(p != NULL, "OOM");
    for (uint64_t i = 0; i < ne; i++) p[i] = rand_gauss_like(scale);
    return p;
}

static float *make_norm_buf(uint64_t ne) {
    float *p = (float *)malloc((size_t)ne * sizeof(float));
    CHECK(p != NULL, "OOM");
    for (uint64_t i = 0; i < ne; i++) p[i] = 0.8f + 0.4f * (float)(i % 7) / 6.0f;
    return p;
}

/* ============================================================================
 * Synthetic HF Directory Generator
 * ============================================================================ */

typedef struct {
    const char  *hf_arch;    /* "Qwen3ForCausalLM", "LlamaForCausalLM", "Qwen2ForCausalLM" */
    const char  *model_type; /* "qwen3", "llama", "qwen2" */
    uint32_t     nl, H, NH, NKV, HD, FF, V;
    bool         tie_embd;
    bool         qk_norm;
    bool         multi_shard;
    bool         unigram_tok;
    bool         array_merges;
    TriPiStDtype dt_2d;
    TriPiStDtype dt_1d;
} SynthHfSpec;

static void write_synth_bpe_tokenizer(const char *dir, uint32_t V, bool array_merges) {
    char p_tok[1024], p_tcfg[1024];
    snprintf(p_tok, sizeof(p_tok), "%s/tokenizer.json", dir);
    snprintf(p_tcfg, sizeof(p_tcfg), "%s/tokenizer_config.json", dir);

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 4096u);
    tripi_jb_puts(&jb, "{\"version\":\"1.0\",\"model\":{\"type\":\"BPE\",\"vocab\":{");
    /* Base tokens: ASCII single chars + merged words + padding */
    const char *fixed[] = {
        "<|endoftext|>", "<|im_start|>", "<|im_end|>",
        "h", "e", "l", "o", "w", "r", "d", " ",
        "he", "ll", "lo", "hello", "wor", "ld", "world",
        "\xC4\xA0w", "\xC4\xA0world", "a", "b", "c", "1", "2", "3"
    };
    uint32_t nfixed = (uint32_t)(sizeof(fixed) / sizeof(fixed[0]));
    uint32_t base_v = (V >= 4) ? (V - 2u) : V;
    for (uint32_t i = 0; i < base_v; i++) {
        if (i > 0) tripi_jb_puts(&jb, ",");
        if (i < nfixed) {
            tripi_jb_cstr(&jb, fixed[i]);
        } else {
            char tmp[32];
            snprintf(tmp, sizeof(tmp), "tok_%u", i);
            tripi_jb_cstr(&jb, tmp);
        }
        tripi_jb_printf(&jb, ":%u", i);
    }
    tripi_jb_puts(&jb, "},\"merges\":[");
    if (array_merges) {
        tripi_jb_puts(&jb, "[\"h\",\"e\"],[\"l\",\"l\"],[\"l\",\"o\"],[\"he\",\"llo\"]");
    } else {
        tripi_jb_puts(&jb, "\"h e\",\"l l\",\"l o\",\"he llo\"");
    }
    tripi_jb_puts(&jb, "]},\"added_tokens\":[");
    tripi_jb_puts(&jb, "{\"id\":0,\"content\":\"<|endoftext|>\",\"special\":true},");
    tripi_jb_puts(&jb, "{\"id\":1,\"content\":\"<|im_start|>\",\"special\":true},");
    tripi_jb_puts(&jb, "{\"id\":2,\"content\":\"<|im_end|>\",\"special\":true}");
    if (V >= 4) {
        tripi_jb_printf(&jb, ",{\"id\":%u,\"content\":\"<|extra_0|>\",\"special\":true}", V - 2u);
        tripi_jb_printf(&jb, ",{\"id\":%u,\"content\":\"<|extra_1|>\",\"special\":false}", V - 1u);
    }
    tripi_jb_puts(&jb, "]}\n");
    write_text_file(p_tok, jb.buf);
    tripi_jb_free(&jb);

    write_text_file(p_tcfg,
        "{\n"
        "  \"bos_token\": {\"content\": \"<|im_start|>\"},\n"
        "  \"eos_token\": \"<|im_end|>\",\n"
        "  \"pad_token\": \"<|endoftext|>\",\n"
        "  \"add_bos_token\": false,\n"
        "  \"chat_template\": \"{% for m in messages %}<|im_start|>{{ m.role }}\\n{{ m.content }}<|im_end|>\\n{% endfor %}\"\n"
        "}\n");
}

static void write_synth_unigram_tokenizer(const char *dir, uint32_t V) {
    char p_tok[1024], p_tcfg[1024];
    snprintf(p_tok, sizeof(p_tok), "%s/tokenizer.json", dir);
    snprintf(p_tcfg, sizeof(p_tcfg), "%s/tokenizer_config.json", dir);

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 4096u);
    tripi_jb_puts(&jb, "{\"version\":\"1.0\",\"pre_tokenizer\":{\"type\":\"Metaspace\",\"add_prefix_space\":true},");
    tripi_jb_puts(&jb, "\"model\":{\"type\":\"Unigram\",\"unk_id\":0,\"vocab\":[");
    for (uint32_t i = 0; i < V; i++) {
        if (i > 0) tripi_jb_puts(&jb, ",");
        char tmp[32];
        const char *s = tmp;
        if (i == 0) s = "<unk>";
        else if (i == 1) s = "<s>";
        else if (i == 2) s = "</s>";
        else if (i == 3) s = "\xE2\x96\x81hello";
        else if (i == 4) s = "\xE2\x96\x81world";
        else snprintf(tmp, sizeof(tmp), "\xE2\x96\x81p%u", i);
        tripi_jb_puts(&jb, "[");
        tripi_jb_cstr(&jb, s);
        tripi_jb_printf(&jb, ",%.4f]", -0.5f * (float)(i + 1u));
    }
    tripi_jb_puts(&jb, "]},\"added_tokens\":[");
    tripi_jb_puts(&jb, "{\"id\":1,\"content\":\"<s>\",\"special\":true},");
    tripi_jb_puts(&jb, "{\"id\":2,\"content\":\"</s>\",\"special\":true}]}\n");
    write_text_file(p_tok, jb.buf);
    tripi_jb_free(&jb);

    write_text_file(p_tcfg,
        "{\n"
        "  \"bos_token\": \"<s>\",\n"
        "  \"eos_token\": \"</s>\",\n"
        "  \"add_bos_token\": true\n"
        "}\n");
}

static void build_synth_hf_dir(const char *dir, const SynthHfSpec *sp,
                               SynthShard *out_all_tensors_copy) {
    CHECK(mkdir(dir, 0755) == 0 || errno == EEXIST, "mkdir '%s' failed", dir);

    /* config.json */
    char p_cfg[1024];
    snprintf(p_cfg, sizeof(p_cfg), "%s/config.json", dir);
    char cfg_json[2048];
    snprintf(cfg_json, sizeof(cfg_json),
        "{\n"
        "  \"architectures\": [\"%s\"],\n"
        "  \"model_type\": \"%s\",\n"
        "  \"num_hidden_layers\": %u,\n"
        "  \"hidden_size\": %u,\n"
        "  \"num_attention_heads\": %u,\n"
        "  \"num_key_value_heads\": %u,\n"
        "  \"head_dim\": %u,\n"
        "  \"intermediate_size\": %u,\n"
        "  \"vocab_size\": %u,\n"
        "  \"max_position_embeddings\": 2048,\n"
        "  \"rms_norm_eps\": %s,\n"
        "  \"rope_theta\": %s,\n"
        "  \"hidden_act\": \"silu\",\n"
        "  \"tie_word_embeddings\": %s,\n"
        "  \"bos_token_id\": 1,\n"
        "  \"eos_token_id\": 2,\n"
        "  \"pad_token_id\": 0\n"
        "}\n",
        sp->hf_arch, sp->model_type, sp->nl, sp->H, sp->NH, sp->NKV, sp->HD,
        sp->FF, sp->V,
        (strcmp(sp->model_type, "llama") == 0) ? "1e-5" : "1e-6",
        (strcmp(sp->model_type, "llama") == 0) ? "500000.0" : "1000000.0",
        sp->tie_embd ? "true" : "false");
    write_text_file(p_cfg, cfg_json);

    if (sp->unigram_tok) write_synth_unigram_tokenizer(dir, sp->V);
    else write_synth_bpe_tokenizer(dir, sp->V, sp->array_merges);

    /* Create tensors */
    SynthShard sh0 = {0}, sh1 = {0};
    uint64_t q_dim  = (uint64_t)sp->NH * (uint64_t)sp->HD;
    uint64_t kv_dim = (uint64_t)sp->NKV * (uint64_t)sp->HD;

    float *buf = make_rand_buf((uint64_t)sp->V * sp->H, 0.25f);
    shard_add_f32(&sh0, "model.embed_tokens.weight", sp->dt_2d, 2, sp->V, sp->H, buf);
    if (out_all_tensors_copy) shard_add_f32(out_all_tensors_copy, "model.embed_tokens.weight", sp->dt_2d, 2, sp->V, sp->H, buf);
    free(buf);

    for (uint32_t l = 0; l < sp->nl; l++) {
        SynthShard *dst = (sp->multi_shard && l >= sp->nl / 2u) ? &sh1 : &sh0;
        char nm[128];

        buf = make_norm_buf(sp->H);
        snprintf(nm, sizeof(nm), "model.layers.%u.input_layernorm.weight", l);
        shard_add_f32(dst, nm, sp->dt_1d, 1, sp->H, 0, buf);
        if (out_all_tensors_copy) shard_add_f32(out_all_tensors_copy, nm, sp->dt_1d, 1, sp->H, 0, buf);
        free(buf);

        buf = make_norm_buf(sp->H);
        snprintf(nm, sizeof(nm), "model.layers.%u.post_attention_layernorm.weight", l);
        shard_add_f32(dst, nm, sp->dt_1d, 1, sp->H, 0, buf);
        if (out_all_tensors_copy) shard_add_f32(out_all_tensors_copy, nm, sp->dt_1d, 1, sp->H, 0, buf);
        free(buf);

        if (sp->qk_norm) {
            buf = make_norm_buf(sp->HD);
            snprintf(nm, sizeof(nm), "model.layers.%u.self_attn.q_norm.weight", l);
            shard_add_f32(dst, nm, sp->dt_1d, 1, sp->HD, 0, buf);
            if (out_all_tensors_copy) shard_add_f32(out_all_tensors_copy, nm, sp->dt_1d, 1, sp->HD, 0, buf);
            free(buf);

            buf = make_norm_buf(sp->HD);
            snprintf(nm, sizeof(nm), "model.layers.%u.self_attn.k_norm.weight", l);
            shard_add_f32(dst, nm, sp->dt_1d, 1, sp->HD, 0, buf);
            if (out_all_tensors_copy) shard_add_f32(out_all_tensors_copy, nm, sp->dt_1d, 1, sp->HD, 0, buf);
            free(buf);
        }

        buf = make_rand_buf(q_dim * sp->H, 0.2f);
        snprintf(nm, sizeof(nm), "model.layers.%u.self_attn.q_proj.weight", l);
        shard_add_f32(dst, nm, sp->dt_2d, 2, q_dim, sp->H, buf);
        if (out_all_tensors_copy) shard_add_f32(out_all_tensors_copy, nm, sp->dt_2d, 2, q_dim, sp->H, buf);
        free(buf);

        buf = make_rand_buf(kv_dim * sp->H, 0.2f);
        snprintf(nm, sizeof(nm), "model.layers.%u.self_attn.k_proj.weight", l);
        shard_add_f32(dst, nm, sp->dt_2d, 2, kv_dim, sp->H, buf);
        if (out_all_tensors_copy) shard_add_f32(out_all_tensors_copy, nm, sp->dt_2d, 2, kv_dim, sp->H, buf);
        free(buf);

        buf = make_rand_buf(kv_dim * sp->H, 0.2f);
        snprintf(nm, sizeof(nm), "model.layers.%u.self_attn.v_proj.weight", l);
        shard_add_f32(dst, nm, sp->dt_2d, 2, kv_dim, sp->H, buf);
        if (out_all_tensors_copy) shard_add_f32(out_all_tensors_copy, nm, sp->dt_2d, 2, kv_dim, sp->H, buf);
        free(buf);

        buf = make_rand_buf((uint64_t)sp->H * q_dim, 0.2f);
        snprintf(nm, sizeof(nm), "model.layers.%u.self_attn.o_proj.weight", l);
        shard_add_f32(dst, nm, sp->dt_2d, 2, sp->H, q_dim, buf);
        if (out_all_tensors_copy) shard_add_f32(out_all_tensors_copy, nm, sp->dt_2d, 2, sp->H, q_dim, buf);
        free(buf);

        buf = make_rand_buf((uint64_t)sp->FF * sp->H, 0.18f);
        snprintf(nm, sizeof(nm), "model.layers.%u.mlp.gate_proj.weight", l);
        shard_add_f32(dst, nm, sp->dt_2d, 2, sp->FF, sp->H, buf);
        if (out_all_tensors_copy) shard_add_f32(out_all_tensors_copy, nm, sp->dt_2d, 2, sp->FF, sp->H, buf);
        free(buf);

        buf = make_rand_buf((uint64_t)sp->FF * sp->H, 0.18f);
        snprintf(nm, sizeof(nm), "model.layers.%u.mlp.up_proj.weight", l);
        shard_add_f32(dst, nm, sp->dt_2d, 2, sp->FF, sp->H, buf);
        if (out_all_tensors_copy) shard_add_f32(out_all_tensors_copy, nm, sp->dt_2d, 2, sp->FF, sp->H, buf);
        free(buf);

        buf = make_rand_buf((uint64_t)sp->H * sp->FF, 0.18f);
        /* Inject controlled channel outliers in layer 0 down_proj for imatrix sensitivity tests */
        if (l == 0 && sp->FF >= 256) {
            for (uint64_t r = 0; r < sp->H; r++) {
                for (uint64_t c = 0; c < sp->FF; c++) {
                    if ((c % 32u) == 31u) buf[r * sp->FF + c] *= 14.0f;
                    else if ((c % 32u) < 4u) buf[r * sp->FF + c] *= 0.25f;
                }
            }
        }
        snprintf(nm, sizeof(nm), "model.layers.%u.mlp.down_proj.weight", l);
        shard_add_f32(dst, nm, sp->dt_2d, 2, sp->H, sp->FF, buf);
        if (out_all_tensors_copy) shard_add_f32(out_all_tensors_copy, nm, sp->dt_2d, 2, sp->H, sp->FF, buf);
        free(buf);
    }

    SynthShard *tail_sh = sp->multi_shard ? &sh1 : &sh0;
    buf = make_norm_buf(sp->H);
    shard_add_f32(tail_sh, "model.norm.weight", sp->dt_1d, 1, sp->H, 0, buf);
    if (out_all_tensors_copy) shard_add_f32(out_all_tensors_copy, "model.norm.weight", sp->dt_1d, 1, sp->H, 0, buf);
    free(buf);

    if (!sp->tie_embd) {
        buf = make_rand_buf((uint64_t)sp->V * sp->H, 0.22f);
        shard_add_f32(tail_sh, "lm_head.weight", sp->dt_2d, 2, sp->V, sp->H, buf);
        if (out_all_tensors_copy) shard_add_f32(out_all_tensors_copy, "lm_head.weight", sp->dt_2d, 2, sp->V, sp->H, buf);
        free(buf);
    }

    if (!sp->multi_shard) {
        char spath[1024];
        snprintf(spath, sizeof(spath), "%s/model.safetensors", dir);
        shard_write_file(&sh0, spath);
    } else {
        const char *s0_name = "model-00001-of-00002.safetensors";
        const char *s1_name = "model-00002-of-00002.safetensors";
        char p0[1024], p1[1024], pidx[1024];
        snprintf(p0, sizeof(p0), "%s/%s", dir, s0_name);
        snprintf(p1, sizeof(p1), "%s/%s", dir, s1_name);
        snprintf(pidx, sizeof(pidx), "%s/model.safetensors.index.json", dir);
        shard_write_file(&sh0, p0);
        shard_write_file(&sh1, p1);

        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 2048u);
        tripi_jb_puts(&jb, "{\"metadata\":{\"total_size\":0},\"weight_map\":{");
        bool first = true;
        for (size_t i = 0; i < sh0.len; i++) {
            if (!first) tripi_jb_puts(&jb, ",");
            first = false;
            tripi_jb_cstr(&jb, sh0.items[i].name);
            tripi_jb_puts(&jb, ":");
            tripi_jb_cstr(&jb, s0_name);
        }
        for (size_t i = 0; i < sh1.len; i++) {
            if (!first) tripi_jb_puts(&jb, ",");
            first = false;
            tripi_jb_cstr(&jb, sh1.items[i].name);
            tripi_jb_puts(&jb, ":");
            tripi_jb_cstr(&jb, s1_name);
        }
        tripi_jb_puts(&jb, "}}\n");
        write_text_file(pidx, jb.buf);
        tripi_jb_free(&jb);
    }

    shard_free(&sh0);
    shard_free(&sh1);
}

static const SynthStTensor *find_synth_tensor(const SynthShard *sh, const char *name) {
    for (size_t i = 0; i < sh->len; i++) {
        if (strcmp(sh->items[i].name, name) == 0) return &sh->items[i];
    }
    return NULL;
}

static double compute_cosine(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; i++) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

static double compute_max_abs_err(const float *a, const float *b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > m) m = d;
    }
    return m;
}

static double compute_weighted_mse_2d(const float *ref, const float *approx,
                                      uint64_t R, uint64_t K, const float *w_col) {
    double s = 0.0, sw = 0.0;
    for (uint64_t r = 0; r < R; r++) {
        for (uint64_t c = 0; c < K; c++) {
            double d = (double)ref[r * K + c] - (double)approx[r * K + c];
            double w = (double)w_col[c];
            s  += w * d * d;
            sw += w;
        }
    }
    return (sw > 0.0) ? (s / sw) : 0.0;
}

/* ============================================================================
 * Test 1: Qwen3 Dense Single-Shard F32 (QK-norm, NH*HD != H, tied, BPE)
 * ============================================================================ */

static void test_qwen3_unquantized_roundtrip(const char *root) {
    printf("[1] Qwen3 dense single-shard F32 (QK-norm, NH*HD!=H, tied, BPE) round-trip...\n");
    char hf_dir[512], gguf_out[512];
    snprintf(hf_dir, sizeof(hf_dir), "%s/hf_qwen3_f32", root);
    snprintf(gguf_out, sizeof(gguf_out), "%s/qwen3_f32.gguf", root);

    SynthHfSpec sp = {
        .hf_arch = "Qwen3ForCausalLM", .model_type = "qwen3",
        .nl = 2, .H = 64, .NH = 4, .NKV = 2, .HD = 32, .FF = 128, .V = 40,
        .tie_embd = true, .qk_norm = true, .multi_shard = false,
        .unigram_tok = false, .array_merges = true,
        .dt_2d = TRIPI_ST_F32, .dt_1d = TRIPI_ST_F32
    };
    SynthShard ref = {0};
    build_synth_hf_dir(hf_dir, &sp, &ref);

    /* Validate via direct HF inspection/load-plan API */
    char err[512] = {0};
    TriPiHfModel *m = tripi_hf_open(hf_dir, err, sizeof(err));
    CHECK(m != NULL, "tripi_hf_open failed: %s", err);
    const TriPiHfConfig *cfg = tripi_hf_config(m);
    CHECK(cfg->arch == TRIPI_HF_ARCH_QWEN3, "expected QWEN3 arch");
    CHECK(strcmp(cfg->gguf_arch, "qwen3") == 0, "expected gguf arch qwen3");
    CHECK(cfg->has_qk_norm && !cfg->has_output_weight && cfg->tie_word_embeddings,
          "expected qk_norm=true, tied embd");
    CHECK(tripi_hf_num_shards(m) == 1, "expected 1 shard");
    /* 2 global (embd, out_norm) + 2 layers * 11 tensors = 24 */
    CHECK(tripi_hf_num_tensors(m) == 24, "expected 24 tensors, got %u", tripi_hf_num_tensors(m));
    const TriPiHfTensorEntry *q0 = tripi_hf_find_by_gguf(m, "blk.0.attn_q.weight");
    CHECK(q0 != NULL && !q0->permute_rope_norm, "qwen3 must not permute RoPE");
    CHECK(q0->gguf_dims[0] == 64 && q0->gguf_dims[1] == 128, "expected q_proj [64, 128]");
    CHECK(tripi_hf_estimate_gguf_bytes(m, TRIPI_HF_QUANT_AUTO, NULL) > tripi_hf_total_src_bytes(m),
          "estimated GGUF bytes should exceed raw source bytes");
    tripi_hf_close(m);

    /* Convert HF -> unquantized GGUF */
    TriPiHfConvertOpts opts;
    tripi_hf_convert_opts_default(&opts);
    opts.out_type = TRIPI_HF_QUANT_AUTO;
    opts.model_name = "synth-qwen3-test";
    TriPiHfConvertStats st;
    CHECK(tripi_hf_convert_to_gguf(hf_dir, gguf_out, &opts, &st, err, sizeof(err)) == 0,
          "hf_convert_to_gguf failed: %s", err);
    CHECK(st.n_tensors == 24 && st.count_f32 == 24, "expected 24 F32 tensors");
    CHECK(st.peak_work_bytes <= 2ULL * 1024ULL * 1024ULL, "peak_work_bytes bounded");

    /* Open back with real tripi_gguf_open + tripi_tok_from_gguf */
    TriPiGguf *g = tripi_gguf_open(gguf_out);
    CHECK(g != NULL, "tripi_gguf_open failed on converted Qwen3 GGUF");
    CHECK(strcmp(tripi_gguf_arch(g), "qwen3") == 0, "arch mismatch");
    CHECK(strcmp(tripi_gguf_get_str(g, "general.name", ""), "synth-qwen3-test") == 0, "name mismatch");
    CHECK(tripi_gguf_arch_i64(g, "block_count", 0) == 2, "nl mismatch");
    CHECK(tripi_gguf_arch_i64(g, "embedding_length", 0) == 64, "H mismatch");
    CHECK(tripi_gguf_arch_i64(g, "attention.head_count", 0) == 4, "NH mismatch");
    CHECK(tripi_gguf_arch_i64(g, "attention.head_count_kv", 0) == 2, "NKV mismatch");
    CHECK(tripi_gguf_arch_i64(g, "attention.key_length", 0) == 32, "HD mismatch");
    CHECK(tripi_gguf_arch_i64(g, "feed_forward_length", 0) == 128, "FF mismatch");
    CHECK(fabs(tripi_gguf_arch_f64(g, "rope.freq_base", 0.0) - 1000000.0) < 1e-3, "rope_theta mismatch");
    CHECK(tripi_gguf_find_tensor(g, "output.weight") == NULL, "tied model must omit output.weight");
    CHECK(tripi_gguf_num_tensors(g) == 24, "tensor count mismatch");

    /* Tokenizer round-trip verification via real TriPiTokenizer */
    TriPiTokenizer *tok = tripi_tok_from_gguf(g);
    CHECK(tok != NULL, "tripi_tok_from_gguf failed on converted Qwen3 GGUF");
    CHECK(tripi_tok_vocab_size(tok) == 40, "vocab size mismatch: %d", tripi_tok_vocab_size(tok));
    CHECK(tripi_tok_eos_id(tok) == 2, "eos_id mismatch: %d", tripi_tok_eos_id(tok));
    int32_t *ids = NULL;
    int32_t n_tok = tripi_tok_encode(tok, "hello", 5, 0, true, &ids);
    CHECK(n_tok >= 1 && ids != NULL, "tripi_tok_encode failed");
    size_t dlen = 0;
    char *decoded = tripi_tok_decode(tok, ids, n_tok, true, &dlen);
    CHECK(decoded != NULL && dlen == 5 && strcmp(decoded, "hello") == 0,
          "tokenizer round-trip got '%s'", decoded ? decoded : "(null)");
    free(decoded);
    free(ids);
    tripi_tok_free(tok);

    /* Bit-accurate tensor round-trip for every single tensor */
    m = tripi_hf_open(hf_dir, err, sizeof(err));
    CHECK(m != NULL, "reopen hf failed");
    for (uint32_t i = 0; i < tripi_hf_num_tensors(m); i++) {
        const TriPiHfTensorEntry *e = tripi_hf_tensor_at(m, i);
        const TriPiGgufTensor *gt = tripi_gguf_find_tensor(g, e->gguf_name);
        CHECK(gt != NULL, "missing GGUF tensor '%s'", e->gguf_name);
        CHECK(gt->ggml_type == 0, "expected F32 for '%s'", e->gguf_name);
        CHECK(gt->ndims == e->ndims, "ndims mismatch for '%s'", e->gguf_name);
        for (uint32_t d = 0; d < e->ndims; d++) {
            CHECK(gt->dims[d] == e->gguf_dims[d], "dim[%u] mismatch for '%s'", d, e->gguf_name);
        }
        const SynthStTensor *rt = find_synth_tensor(&ref, e->hf_name);
        CHECK(rt != NULL && gt->nbytes == rt->nbytes, "nbytes mismatch for '%s'", e->gguf_name);
        CHECK(memcmp(gt->ptr, rt->raw, rt->nbytes) == 0,
              "bit-exact mismatch on tensor '%s'", e->gguf_name);
    }
    tripi_hf_close(m);
    tripi_gguf_close(g);
    shard_free(&ref);
}

/* ============================================================================
 * Test 2: Llama Dense Multi-Shard BF16/F16 (index.json, untied, RoPE permute, Unigram)
 * ============================================================================ */

static void test_llama_multishard_bf16_roundtrip(const char *root) {
    printf("[2] Llama dense multi-shard BF16+F16 (index.json, untied, RoPE permute, Unigram)...\n");
    char hf_dir[512], gguf_auto[512], gguf_f16[512];
    snprintf(hf_dir, sizeof(hf_dir), "%s/hf_llama_bf16", root);
    snprintf(gguf_auto, sizeof(gguf_auto), "%s/llama_bf16.gguf", root);
    snprintf(gguf_f16, sizeof(gguf_f16), "%s/llama_f16.gguf", root);

    SynthHfSpec sp = {
        .hf_arch = "LlamaForCausalLM", .model_type = "llama",
        .nl = 2, .H = 64, .NH = 4, .NKV = 2, .HD = 16, .FF = 128, .V = 32,
        .tie_embd = false, .qk_norm = false, .multi_shard = true,
        .unigram_tok = true, .array_merges = false,
        .dt_2d = TRIPI_ST_BF16, .dt_1d = TRIPI_ST_F16
    };
    SynthShard ref = {0};
    build_synth_hf_dir(hf_dir, &sp, &ref);

    char err[512] = {0};
    TriPiHfModel *m = tripi_hf_open(hf_dir, err, sizeof(err));
    CHECK(m != NULL, "tripi_hf_open multi-shard Llama failed: %s", err);
    CHECK(tripi_hf_num_shards(m) == 2, "expected 2 shards");
    /* 3 global (embd, out_norm, output) + 2 * 9 = 21 */
    CHECK(tripi_hf_num_tensors(m) == 21, "expected 21 tensors, got %u", tripi_hf_num_tensors(m));
    const TriPiHfTensorEntry *q0 = tripi_hf_find_by_gguf(m, "blk.0.attn_q.weight");
    const TriPiHfTensorEntry *k0 = tripi_hf_find_by_gguf(m, "blk.0.attn_k.weight");
    const TriPiHfTensorEntry *v0 = tripi_hf_find_by_gguf(m, "blk.0.attn_v.weight");
    CHECK(q0 && q0->permute_rope_norm && q0->rope_heads == 4 && q0->rope_head_dim == 16,
          "Llama attn_q must flag permute_rope_norm");
    CHECK(k0 && k0->permute_rope_norm && k0->rope_heads == 2 && k0->rope_head_dim == 16,
          "Llama attn_k must flag permute_rope_norm");
    CHECK(v0 && !v0->permute_rope_norm, "Llama attn_v must NOT permute RoPE");

    TriPiHfConvertOpts opts;
    tripi_hf_convert_opts_default(&opts);
    opts.out_type = TRIPI_HF_QUANT_AUTO;
    TriPiHfConvertStats st;
    CHECK(tripi_hf_convert_to_gguf(hf_dir, gguf_auto, &opts, &st, err, sizeof(err)) == 0,
          "Llama HF -> AUTO GGUF failed: %s", err);
    /* 16 BF16 2D tensors + 5 F16 1D norms */
    CHECK(st.count_bf16 == 16 && st.count_f16 == 5,
          "expected 16 BF16 + 5 F16, got bf16=%u f16=%u", st.count_bf16, st.count_f16);

    TriPiGguf *g = tripi_gguf_open(gguf_auto);
    CHECK(g != NULL, "tripi_gguf_open failed on Llama BF16 GGUF");
    CHECK(strcmp(tripi_gguf_arch(g), "llama") == 0, "expected llama arch");
    CHECK(tripi_gguf_find_tensor(g, "output.weight") != NULL, "untied Llama must include output.weight");
    CHECK(tripi_gguf_get_bool(g, "tokenizer.ggml.add_bos_token", false) == true, "expected add_bos_token=true");
    CHECK(tripi_gguf_find_kv(g, "tokenizer.ggml.scores") != NULL, "expected Unigram scores KV");

    TriPiTokenizer *tok = tripi_tok_from_gguf(g);
    CHECK(tok != NULL && tripi_tok_vocab_size(tok) == 32, "Unigram tokenizer load failed");
    CHECK(tripi_tok_bos_id(tok) == 1 && tripi_tok_eos_id(tok) == 2, "BOS/EOS mismatch");
    tripi_tok_free(tok);

    /* Verify exact bit-for-bit tensor bytes, including exact RoPE NORM row permutation on Q/K */
    for (uint32_t i = 0; i < tripi_hf_num_tensors(m); i++) {
        const TriPiHfTensorEntry *e = tripi_hf_tensor_at(m, i);
        const TriPiGgufTensor *gt = tripi_gguf_find_tensor(g, e->gguf_name);
        const SynthStTensor *rt = find_synth_tensor(&ref, e->hf_name);
        CHECK(gt != NULL && rt != NULL, "missing tensor '%s'", e->gguf_name);
        if (!e->permute_rope_norm) {
            CHECK(gt->nbytes == rt->nbytes && memcmp(gt->ptr, rt->raw, rt->nbytes) == 0,
                  "bit-exact mismatch on non-permuted Llama tensor '%s'", e->gguf_name);
        } else {
            uint64_t R = e->gguf_dims[1];
            uint64_t row_b = e->gguf_dims[0] * 2ULL;
            for (uint64_t r = 0; r < R; r++) {
                uint64_t src_r = tripi_hf_permute_rope_src_row(r, e->rope_heads, e->rope_head_dim);
                CHECK(memcmp(gt->ptr + r * row_b, rt->raw + src_r * row_b, (size_t)row_b) == 0,
                      "RoPE NORM row permutation mismatch at row %llu of '%s'",
                      (unsigned long long)r, e->gguf_name);
            }
        }
    }
    tripi_gguf_close(g);
    tripi_hf_close(m);

    /* Also verify BF16 -> F16 unquantized conversion */
    opts.out_type = TRIPI_HF_QUANT_F16;
    CHECK(tripi_hf_convert_to_gguf(hf_dir, gguf_f16, &opts, &st, err, sizeof(err)) == 0,
          "Llama BF16 -> F16 GGUF failed: %s", err);
    CHECK(st.count_f16 == 21, "expected all 21 tensors F16");
    g = tripi_gguf_open(gguf_f16);
    CHECK(g != NULL, "tripi_gguf_open failed on Llama F16 GGUF");
    size_t ne = 0;
    float *emb_f16 = tripi_gguf_alloc_f32(g, "token_embd.weight", &ne);
    const SynthStTensor *ref_emb = find_synth_tensor(&ref, "model.embed_tokens.weight");
    CHECK(emb_f16 != NULL && ref_emb != NULL && ne == 32u * 64u, "alloc_f32 emb failed");
    float *emb_ref = (float *)malloc(ne * sizeof(float));
    for (size_t k = 0; k < ne; k++) {
        uint16_t b = 0;
        memcpy(&b, ref_emb->raw + k * 2u, 2u);
        emb_ref[k] = bf16_to_f32_val(b);
    }
    CHECK(compute_cosine(emb_ref, emb_f16, ne) > 0.99999, "BF16->F16 cosine too low");
    free(emb_ref);
    free(emb_f16);
    tripi_gguf_close(g);
    shard_free(&ref);
}

/* ============================================================================
 * Test 3: Qwen2 Dense Single-Shard F16 Round-Trip
 * ============================================================================ */

static void test_qwen2_f16_roundtrip(const char *root) {
    printf("[3] Qwen2 dense bias-free single-shard F16 round-trip...\n");
    char hf_dir[512], gguf_out[512];
    snprintf(hf_dir, sizeof(hf_dir), "%s/hf_qwen2_f16", root);
    snprintf(gguf_out, sizeof(gguf_out), "%s/qwen2_f16.gguf", root);

    SynthHfSpec sp = {
        .hf_arch = "Qwen2ForCausalLM", .model_type = "qwen2",
        .nl = 1, .H = 64, .NH = 4, .NKV = 2, .HD = 16, .FF = 128, .V = 32,
        .tie_embd = false, .qk_norm = false, .multi_shard = false,
        .unigram_tok = false, .array_merges = false,
        .dt_2d = TRIPI_ST_F16, .dt_1d = TRIPI_ST_F16
    };
    SynthShard ref = {0};
    build_synth_hf_dir(hf_dir, &sp, &ref);

    TriPiHfConvertOpts opts;
    tripi_hf_convert_opts_default(&opts);
    opts.out_type = TRIPI_HF_QUANT_F16;
    char err[512] = {0};
    TriPiHfConvertStats st;
    CHECK(tripi_hf_convert_to_gguf(hf_dir, gguf_out, &opts, &st, err, sizeof(err)) == 0,
          "Qwen2 F16 convert failed: %s", err);
    CHECK(st.n_tensors == 12 && st.count_f16 == 12, "expected 12 F16 tensors");

    TriPiGguf *g = tripi_gguf_open(gguf_out);
    CHECK(g != NULL && strcmp(tripi_gguf_arch(g), "qwen2") == 0, "Qwen2 GGUF open failed");
    const TriPiGgufTensor *tq = tripi_gguf_find_tensor(g, "blk.0.attn_q.weight");
    const SynthStTensor *rq = find_synth_tensor(&ref, "model.layers.0.self_attn.q_proj.weight");
    CHECK(tq && rq && tq->nbytes == rq->nbytes && memcmp(tq->ptr, rq->raw, rq->nbytes) == 0,
          "Qwen2 F16 q_proj bit-exact mismatch");
    tripi_gguf_close(g);
    shard_free(&ref);
}

/* ============================================================================
 * Test 4 & 5: Q8_0, Q4_K, Mixed-Precision Recipe, and JSON/Binary imatrix
 * ============================================================================ */

static void write_binary_imatrix_legacy(const char *path, const char *tname,
                                        const float *vals, uint32_t nval, int32_t ncall) {
    FILE *fp = fopen(path, "wb");
    CHECK(fp != NULL, "fopen imatrix bin failed");
    int32_t ne = 1;
    int32_t nlen = (int32_t)strlen(tname);
    int32_t nv = (int32_t)nval;
    CHECK(fwrite(&ne, 4, 1, fp) == 1, "write ne");
    CHECK(fwrite(&nlen, 4, 1, fp) == 1, "write nlen");
    CHECK(fwrite(tname, 1, (size_t)nlen, fp) == (size_t)nlen, "write name");
    CHECK(fwrite(&ncall, 4, 1, fp) == 1, "write ncall");
    CHECK(fwrite(&nv, 4, 1, fp) == 1, "write nv");
    for (uint32_t i = 0; i < nval; i++) {
        float v = vals[i] * (float)(ncall > 0 ? ncall : 1);
        CHECK(fwrite(&v, 4, 1, fp) == 1, "write val");
    }
    CHECK(fclose(fp) == 0, "fclose");
}

static void write_binary_imatrix_tpim(const char *path, const char *tname,
                                      const float *vals, uint32_t nval) {
    FILE *fp = fopen(path, "wb");
    CHECK(fp != NULL, "fopen tpim failed");
    uint32_t ver = 1, ne = 1, nlen = (uint32_t)strlen(tname), ncall = 1, nv = nval;
    CHECK(fwrite("TPIM", 1, 4, fp) == 4, "magic");
    CHECK(fwrite(&ver, 4, 1, fp) == 1, "ver");
    CHECK(fwrite(&ne, 4, 1, fp) == 1, "ne");
    CHECK(fwrite(&nlen, 4, 1, fp) == 1, "nlen");
    CHECK(fwrite(tname, 1, nlen, fp) == nlen, "name");
    CHECK(fwrite(&ncall, 4, 1, fp) == 1, "ncall");
    CHECK(fwrite(&nv, 4, 1, fp) == 1, "nv");
    CHECK(fwrite(vals, 4, nval, fp) == nval, "vals");
    CHECK(fclose(fp) == 0, "fclose");
}

static void write_json_imatrix(const char *path, const char *tname,
                               const float *vals, uint32_t nval) {
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 8192u);
    tripi_jb_puts(&jb, "{\"version\":1,\"ncall\":1,\"tensors\":{");
    tripi_jb_cstr(&jb, tname);
    tripi_jb_puts(&jb, ":{\"ncall\":1,\"values\":[");
    for (uint32_t i = 0; i < nval; i++) {
        if (i > 0) tripi_jb_puts(&jb, ",");
        tripi_jb_printf(&jb, "%.8g", (double)vals[i]);
    }
    tripi_jb_puts(&jb, "]}}}\n");
    write_text_file(path, jb.buf);
    tripi_jb_free(&jb);
}

static void test_quantization_q8_q4k_recipe_imatrix(const char *root) {
    printf("[4] Q8_0, Q4_K, mixed-precision recipe, imatrix (JSON+binary), and determinism...\n");
    char hf_dir[512];
    char p_f32[512], p_q8_a[512], p_q8_b[512], p_q8_direct[512];
    char p_q4k_a[512], p_q4k_b[512], p_q4k_im_json[512], p_q4k_im_bin[512], p_q4k_im_tpim[512];
    char p_q8_im[512], p_mixed[512];
    char p_recipe[512], p_im_json[512], p_im_bin[512], p_im_tpim[512];

    snprintf(hf_dir, sizeof(hf_dir), "%s/hf_qwen3_256", root);
    snprintf(p_f32, sizeof(p_f32), "%s/m_f32.gguf", root);
    snprintf(p_q8_a, sizeof(p_q8_a), "%s/m_q8_a.gguf", root);
    snprintf(p_q8_b, sizeof(p_q8_b), "%s/m_q8_b.gguf", root);
    snprintf(p_q8_direct, sizeof(p_q8_direct), "%s/m_q8_direct.gguf", root);
    snprintf(p_q4k_a, sizeof(p_q4k_a), "%s/m_q4k_a.gguf", root);
    snprintf(p_q4k_b, sizeof(p_q4k_b), "%s/m_q4k_b.gguf", root);
    snprintf(p_q4k_im_json, sizeof(p_q4k_im_json), "%s/m_q4k_im_json.gguf", root);
    snprintf(p_q4k_im_bin, sizeof(p_q4k_im_bin), "%s/m_q4k_im_bin.gguf", root);
    snprintf(p_q4k_im_tpim, sizeof(p_q4k_im_tpim), "%s/m_q4k_im_tpim.gguf", root);
    snprintf(p_q8_im, sizeof(p_q8_im), "%s/m_q8_im.gguf", root);
    snprintf(p_mixed, sizeof(p_mixed), "%s/m_mixed.gguf", root);
    snprintf(p_recipe, sizeof(p_recipe), "%s/mixed_recipe.json", root);
    snprintf(p_im_json, sizeof(p_im_json), "%s/imatrix.json", root);
    snprintf(p_im_bin, sizeof(p_im_bin), "%s/imatrix.dat", root);
    snprintf(p_im_tpim, sizeof(p_im_tpim), "%s/imatrix.tpim", root);

    /* H=256, q_dim=256, FF=512 -> every 2D K is divisible by 256! */
    SynthHfSpec sp = {
        .hf_arch = "Qwen3ForCausalLM", .model_type = "qwen3",
        .nl = 2, .H = 256, .NH = 4, .NKV = 2, .HD = 64, .FF = 512, .V = 64,
        .tie_embd = false, .qk_norm = true, .multi_shard = false,
        .unigram_tok = false, .array_merges = true,
        .dt_2d = TRIPI_ST_F32, .dt_1d = TRIPI_ST_F32
    };
    build_synth_hf_dir(hf_dir, &sp, NULL);

    char err[512] = {0};
    TriPiHfConvertOpts opts;
    TriPiHfConvertStats st;

    /* Base F32 GGUF */
    tripi_hf_convert_opts_default(&opts);
    opts.out_type = TRIPI_HF_QUANT_F32;
    CHECK(tripi_hf_convert_to_gguf(hf_dir, p_f32, &opts, &st, err, sizeof(err)) == 0,
          "F32 convert failed: %s", err);

    /* Q8_0 via GGUF->GGUF twice + direct HF->Q8_0 */
    opts.out_type = TRIPI_HF_QUANT_Q8_0;
    CHECK(tripi_gguf_quantize_file(p_f32, p_q8_a, &opts, &st, err, sizeof(err)) == 0,
          "GGUF->Q8_0 (a) failed: %s", err);
    CHECK(st.count_q8_0 == 16 && st.count_f32 == 9,
          "expected 16 Q8_0 + 9 F32 norms, got q8=%u f32=%u", st.count_q8_0, st.count_f32);
    CHECK(st.peak_work_bytes <= 2ULL * 1024ULL * 1024ULL, "peak_work_bytes exceeded 2 MiB");

    CHECK(tripi_gguf_quantize_file(p_f32, p_q8_b, &opts, &st, err, sizeof(err)) == 0,
          "GGUF->Q8_0 (b) failed: %s", err);
    assert_files_byte_identical(p_q8_a, p_q8_b, "Q8_0 determinism");

    CHECK(tripi_hf_convert_to_gguf(hf_dir, p_q8_direct, &opts, &st, err, sizeof(err)) == 0,
          "HF->Q8_0 direct failed: %s", err);

    /* Verify Q8_0 numerical accuracy & direct vs two-step tensor identity */
    TriPiGguf *gf = tripi_gguf_open(p_f32);
    TriPiGguf *gq8 = tripi_gguf_open(p_q8_a);
    TriPiGguf *gq8d = tripi_gguf_open(p_q8_direct);
    CHECK(gf && gq8 && gq8d, "open Q8_0 GGUFs failed");
    CHECK(tripi_gguf_get_u64(gq8, "general.file_type", 0) == 7ULL, "expected file_type=7 (Q8_0)");
    CHECK(tripi_gguf_arch_i64(gq8, "embedding_length", 0) == 256, "preserved KV check failed");

    for (uint64_t i = 0; i < tripi_gguf_num_tensors(gf); i++) {
        const TriPiGgufTensor *tf  = tripi_gguf_tensor_at(gf, i);
        const TriPiGgufTensor *tq  = tripi_gguf_find_tensor(gq8, tf->name);
        const TriPiGgufTensor *tqd = tripi_gguf_find_tensor(gq8d, tf->name);
        CHECK(tq && tqd, "missing tensor '%s'", tf->name);
        CHECK(tq->nbytes == tqd->nbytes && memcmp(tq->ptr, tqd->ptr, tq->nbytes) == 0,
              "direct HF->Q8_0 and HF->F32->Q8_0 differ on '%s'", tf->name);

        size_t nef = 0, neq = 0;
        float *vf = tripi_gguf_alloc_f32(gf, tf->name, &nef);
        float *vq = tripi_gguf_alloc_f32(gq8, tf->name, &neq);
        CHECK(vf && vq && nef == neq, "dequant failed for '%s'", tf->name);
        if (tf->ndims == 1) {
            CHECK(tq->ggml_type == 0, "1D norm '%s' must remain F32", tf->name);
            CHECK(compute_max_abs_err(vf, vq, nef) == 0.0, "1D norm must be exact");
        } else {
            CHECK(tq->ggml_type == 8, "2D tensor '%s' must be Q8_0", tf->name);
            double cos_sim = compute_cosine(vf, vq, nef);
            double max_err = compute_max_abs_err(vf, vq, nef);
            CHECK(cos_sim > 0.9999, "Q8_0 cosine too low on '%s': %.6f", tf->name, cos_sim);
            CHECK(max_err < 0.05, "Q8_0 max_err too high on '%s': %.6f", tf->name, max_err);
        }
        free(vf);
        free(vq);
    }
    tripi_gguf_close(gq8d);

    /* Q4_K quantization + determinism + accuracy */
    opts.out_type = TRIPI_HF_QUANT_Q4_K;
    CHECK(tripi_gguf_quantize_file(p_f32, p_q4k_a, &opts, &st, err, sizeof(err)) == 0,
          "GGUF->Q4_K (a) failed: %s", err);
    CHECK(st.count_q4_k == 16 && st.count_f32 == 9, "expected 16 Q4_K + 9 F32");
    CHECK(tripi_gguf_quantize_file(p_f32, p_q4k_b, &opts, &st, err, sizeof(err)) == 0,
          "GGUF->Q4_K (b) failed: %s", err);
    assert_files_byte_identical(p_q4k_a, p_q4k_b, "Q4_K determinism");

    TriPiGguf *gq4 = tripi_gguf_open(p_q4k_a);
    CHECK(gq4 != NULL, "open Q4_K GGUF failed");
    CHECK(tripi_gguf_get_u64(gq4, "general.file_type", 0) == 14ULL, "expected file_type=14 (Q4_K_S)");
    for (uint64_t i = 0; i < tripi_gguf_num_tensors(gf); i++) {
        const TriPiGgufTensor *tf = tripi_gguf_tensor_at(gf, i);
        const TriPiGgufTensor *tq = tripi_gguf_find_tensor(gq4, tf->name);
        CHECK(tq != NULL, "missing Q4_K tensor '%s'", tf->name);
        size_t nef = 0, neq = 0;
        float *vf = tripi_gguf_alloc_f32(gf, tf->name, &nef);
        float *vq = tripi_gguf_alloc_f32(gq4, tf->name, &neq);
        CHECK(vf && vq && nef == neq, "dequant Q4_K failed");
        if (tf->ndims >= 2) {
            CHECK(tq->ggml_type == 12, "expected Q4_K (12) on '%s'", tf->name);
            double cos_sim = compute_cosine(vf, vq, nef);
            double min_cos = (strcmp(tf->name, "blk.0.ffn_down.weight") == 0) ? 0.990 : 0.996;
            CHECK(cos_sim > min_cos, "Q4_K cosine too low on '%s': %.6f (min %.3f)",
                  tf->name, cos_sim, min_cos);
        }
        free(vf);
        free(vq);
    }

    /* Importance Matrix (JSON, legacy binary .dat, and TPIM binary) */
    float imp_down[512];
    for (uint32_t c = 0; c < 512; c++) {
        /* Huge importance on channels 0..3 of every 32-group, tiny importance on outlier channel 31 */
        if ((c % 32u) < 4u) imp_down[c] = 1000.0f;
        else if ((c % 32u) == 31u) imp_down[c] = 0.001f;
        else imp_down[c] = 1.0f;
    }
    write_json_imatrix(p_im_json, "blk.0.ffn_down.weight", imp_down, 512u);
    write_binary_imatrix_legacy(p_im_bin, "blk.0.ffn_down.weight", imp_down, 512u, 4);
    write_binary_imatrix_tpim(p_im_tpim, "blk.0.ffn_down.weight", imp_down, 512u);

    TriPiImatrix *im_j = tripi_imatrix_load(p_im_json, err, sizeof(err));
    CHECK(im_j != NULL && tripi_imatrix_count(im_j) == 1, "load JSON imatrix failed: %s", err);
    TriPiImatrix *im_b = tripi_imatrix_load(p_im_bin, err, sizeof(err));
    CHECK(im_b != NULL && tripi_imatrix_count(im_b) == 1, "load binary .dat imatrix failed: %s", err);
    TriPiImatrix *im_t = tripi_imatrix_load(p_im_tpim, err, sizeof(err));
    CHECK(im_t != NULL && tripi_imatrix_count(im_t) == 1, "load TPIM imatrix failed: %s", err);

    opts.out_type = TRIPI_HF_QUANT_Q4_K;
    opts.imatrix  = im_j;
    CHECK(tripi_gguf_quantize_file(p_f32, p_q4k_im_json, &opts, &st, err, sizeof(err)) == 0,
          "Q4_K + JSON imatrix failed: %s", err);
    CHECK(st.count_imatrix_used == 1, "expected 1 imatrix-calibrated tensor");

    opts.imatrix = im_b;
    CHECK(tripi_gguf_quantize_file(p_f32, p_q4k_im_bin, &opts, &st, err, sizeof(err)) == 0,
          "Q4_K + binary imatrix failed: %s", err);
    assert_files_byte_identical(p_q4k_im_json, p_q4k_im_bin, "JSON vs binary .dat imatrix parity");

    opts.imatrix = im_t;
    CHECK(tripi_gguf_quantize_file(p_f32, p_q4k_im_tpim, &opts, &st, err, sizeof(err)) == 0,
          "Q4_K + TPIM imatrix failed: %s", err);
    assert_files_byte_identical(p_q4k_im_json, p_q4k_im_tpim, "JSON vs TPIM imatrix parity");

    /* Verify imatrix strictly lowers weighted MSE on blk.0.ffn_down.weight for BOTH Q4_K and Q8_0! */
    TriPiGguf *gq4_im = tripi_gguf_open(p_q4k_im_json);
    CHECK(gq4_im != NULL, "open imatrix Q4_K GGUF failed");
    size_t ne_d = 0;
    float *d_ref   = tripi_gguf_alloc_f32(gf,     "blk.0.ffn_down.weight", &ne_d);
    float *d_q4    = tripi_gguf_alloc_f32(gq4,    "blk.0.ffn_down.weight", &ne_d);
    float *d_q4_im = tripi_gguf_alloc_f32(gq4_im, "blk.0.ffn_down.weight", &ne_d);
    double wmse_q4    = compute_weighted_mse_2d(d_ref, d_q4,    256, 512, imp_down);
    double wmse_q4_im = compute_weighted_mse_2d(d_ref, d_q4_im, 256, 512, imp_down);
    printf("    Q4_K weighted MSE: baseline=%.6e vs imatrix=%.6e\n", wmse_q4, wmse_q4_im);
    CHECK(wmse_q4_im < wmse_q4, "Q4_K imatrix must reduce weighted MSE (%.6e vs %.6e)",
          wmse_q4_im, wmse_q4);

    opts.out_type = TRIPI_HF_QUANT_Q8_0;
    opts.imatrix  = im_j;
    CHECK(tripi_gguf_quantize_file(p_f32, p_q8_im, &opts, &st, err, sizeof(err)) == 0,
          "Q8_0 + imatrix failed: %s", err);
    TriPiGguf *gq8_im = tripi_gguf_open(p_q8_im);
    CHECK(gq8_im != NULL, "open imatrix Q8_0 GGUF failed");
    float *d_q8    = tripi_gguf_alloc_f32(gq8,    "blk.0.ffn_down.weight", &ne_d);
    float *d_q8_im = tripi_gguf_alloc_f32(gq8_im, "blk.0.ffn_down.weight", &ne_d);
    double wmse_q8    = compute_weighted_mse_2d(d_ref, d_q8,    256, 512, imp_down);
    double wmse_q8_im = compute_weighted_mse_2d(d_ref, d_q8_im, 256, 512, imp_down);
    printf("    Q8_0 weighted MSE: baseline=%.6e vs imatrix=%.6e\n", wmse_q8, wmse_q8_im);
    CHECK(wmse_q8_im < wmse_q8, "Q8_0 imatrix must reduce weighted MSE (%.6e vs %.6e)",
          wmse_q8_im, wmse_q8);

    free(d_ref); free(d_q4); free(d_q4_im); free(d_q8); free(d_q8_im);
    tripi_gguf_close(gq4_im);
    tripi_gguf_close(gq8_im);
    tripi_gguf_close(gq4);
    tripi_gguf_close(gq8);
    tripi_gguf_close(gf);

    /* Mixed-precision JSON recipe (TriPi RCO/GSQ style) */
    write_text_file(p_recipe,
        "{\n"
        "  \"name\": \"test_rco_mixed\",\n"
        "  \"description\": \"Q4_K default, Q8_0 head/embd/qkv/o, L0_dn override Q8_0, blk.1.ffn_up F16\",\n"
        "  \"default\": \"q4_k\",\n"
        "  \"embd\": \"q8_0\",\n"
        "  \"head\": \"q8_0\",\n"
        "  \"by_linear\": {\n"
        "    \"qkv\": \"q8_0\",\n"
        "    \"o\": \"q8_0\",\n"
        "    \"gu\": \"q4_k\",\n"
        "    \"dn\": \"q4_k\"\n"
        "  },\n"
        "  \"overrides\": {\n"
        "    \"L0_dn\": \"q8_0\",\n"
        "    \"blk.1.ffn_up.weight\": \"f16\"\n"
        "  }\n"
        "}\n");

    TriPiQuantRecipe *rec = tripi_quant_recipe_load(p_recipe, err, sizeof(err));
    CHECK(rec != NULL && strcmp(tripi_quant_recipe_name(rec), "test_rco_mixed") == 0,
          "load mixed recipe failed: %s", err);

    tripi_hf_convert_opts_default(&opts);
    opts.out_type = TRIPI_HF_QUANT_Q4_K;
    opts.recipe   = rec;
    opts.imatrix  = im_j;
    CHECK(tripi_gguf_quantize_file(p_f32, p_mixed, &opts, &st, err, sizeof(err)) == 0,
          "mixed-precision quantize failed: %s", err);

    TriPiGguf *gm = tripi_gguf_open(p_mixed);
    CHECK(gm != NULL, "open mixed-precision GGUF failed");
    CHECK(tripi_gguf_get_u64(gm, "general.file_type", 0) == 15ULL, "expected file_type=15 (Q4_K_M)");
    CHECK(tripi_gguf_find_tensor(gm, "token_embd.weight")->ggml_type == 8, "embd -> Q8_0");
    CHECK(tripi_gguf_find_tensor(gm, "output.weight")->ggml_type == 8, "head -> Q8_0");
    CHECK(tripi_gguf_find_tensor(gm, "output_norm.weight")->ggml_type == 0, "norm -> F32");
    CHECK(tripi_gguf_find_tensor(gm, "blk.0.attn_q.weight")->ggml_type == 8, "qkv -> Q8_0");
    CHECK(tripi_gguf_find_tensor(gm, "blk.0.attn_output.weight")->ggml_type == 8, "o -> Q8_0");
    CHECK(tripi_gguf_find_tensor(gm, "blk.0.ffn_gate.weight")->ggml_type == 12, "gu -> Q4_K");
    CHECK(tripi_gguf_find_tensor(gm, "blk.0.ffn_down.weight")->ggml_type == 8, "L0_dn override -> Q8_0");
    CHECK(tripi_gguf_find_tensor(gm, "blk.1.ffn_down.weight")->ggml_type == 12, "L1 dn -> Q4_K");
    CHECK(tripi_gguf_find_tensor(gm, "blk.1.ffn_up.weight")->ggml_type == 1, "exact override -> F16");
    tripi_gguf_close(gm);

    tripi_quant_recipe_free(rec);
    tripi_imatrix_free(im_j);
    tripi_imatrix_free(im_b);
    tripi_imatrix_free(im_t);
}

/* ============================================================================
 * Test 6: Negative Validation & Atomic Partial-Write Failure Guarantees
 * ============================================================================ */

static void test_negative_and_atomic_guarantees(const char *root) {
    printf("[5] Negative validation & atomic partial-write failure cleanup...\n");
    char err[512] = {0};

    /* 6a. Reject trust_remote_code / auto_map */
    {
        char dir[512];
        snprintf(dir, sizeof(dir), "%s/neg_automap", root);
        SynthHfSpec sp = {
            .hf_arch = "Qwen3ForCausalLM", .model_type = "qwen3",
            .nl = 1, .H = 32, .NH = 2, .NKV = 1, .HD = 16, .FF = 64, .V = 16,
            .tie_embd = true, .qk_norm = false, .dt_2d = TRIPI_ST_F32, .dt_1d = TRIPI_ST_F32
        };
        build_synth_hf_dir(dir, &sp, NULL);
        char p_cfg[600];
        snprintf(p_cfg, sizeof(p_cfg), "%s/config.json", dir);
        write_text_file(p_cfg,
            "{\"architectures\":[\"Qwen3ForCausalLM\"],\"model_type\":\"qwen3\","
            "\"auto_map\":{\"AutoModelForCausalLM\":\"modeling_custom.CustomModel\"},"
            "\"num_hidden_layers\":1,\"hidden_size\":32,\"num_attention_heads\":2,"
            "\"num_key_value_heads\":1,\"head_dim\":16,\"intermediate_size\":64,\"vocab_size\":16}\n");
        TriPiHfModel *m = tripi_hf_open(dir, err, sizeof(err));
        CHECK(m == NULL && strstr(err, "auto_map") != NULL,
              "auto_map must be rejected (err='%s')", err);
    }

    /* 6b. Reject unknown/unmapped tensor name */
    {
        char dir[512];
        snprintf(dir, sizeof(dir), "%s/neg_unknown_tensor", root);
        SynthHfSpec sp = {
            .hf_arch = "Qwen2ForCausalLM", .model_type = "qwen2",
            .nl = 1, .H = 32, .NH = 2, .NKV = 1, .HD = 16, .FF = 64, .V = 16,
            .tie_embd = true, .qk_norm = false, .dt_2d = TRIPI_ST_F32, .dt_1d = TRIPI_ST_F32
        };
        SynthShard copy = {0};
        build_synth_hf_dir(dir, &sp, &copy);
        float *extra = make_norm_buf(32);
        shard_add_f32(&copy, "model.layers.0.self_attn.q_proj.bias", TRIPI_ST_F32, 1, 32, 0, extra);
        free(extra);
        char spath[600];
        snprintf(spath, sizeof(spath), "%s/model.safetensors", dir);
        shard_write_file(&copy, spath);
        shard_free(&copy);

        TriPiHfModel *m = tripi_hf_open(dir, err, sizeof(err));
        CHECK(m == NULL && strstr(err, "unknown/unmapped") != NULL,
              "unknown tensor must be rejected (err='%s')", err);
    }

    /* 6c. Reject missing shard referenced by index.json */
    {
        char dir[512];
        snprintf(dir, sizeof(dir), "%s/neg_missing_shard", root);
        SynthHfSpec sp = {
            .hf_arch = "LlamaForCausalLM", .model_type = "llama",
            .nl = 2, .H = 32, .NH = 2, .NKV = 1, .HD = 16, .FF = 64, .V = 16,
            .tie_embd = false, .multi_shard = true, .dt_2d = TRIPI_ST_F32, .dt_1d = TRIPI_ST_F32
        };
        build_synth_hf_dir(dir, &sp, NULL);
        char s1[600];
        snprintf(s1, sizeof(s1), "%s/model-00002-of-00002.safetensors", dir);
        CHECK(unlink(s1) == 0, "unlink shard 2 failed");

        TriPiHfModel *m = tripi_hf_open(dir, err, sizeof(err));
        CHECK(m == NULL && strstr(err, "missing SafeTensors shard") != NULL,
              "missing shard must be rejected (err='%s')", err);
    }

    /* 6d. Reject path traversal shard name in index.json */
    {
        char dir[512];
        snprintf(dir, sizeof(dir), "%s/neg_traversal", root);
        SynthHfSpec sp = {
            .hf_arch = "LlamaForCausalLM", .model_type = "llama",
            .nl = 1, .H = 32, .NH = 2, .NKV = 1, .HD = 16, .FF = 64, .V = 16,
            .tie_embd = true, .dt_2d = TRIPI_ST_F32, .dt_1d = TRIPI_ST_F32
        };
        build_synth_hf_dir(dir, &sp, NULL);
        char pidx[600];
        snprintf(pidx, sizeof(pidx), "%s/model.safetensors.index.json", dir);
        write_text_file(pidx, "{\"weight_map\":{\"model.embed_tokens.weight\":\"../evil.safetensors\"}}\n");
        TriPiHfModel *m = tripi_hf_open(dir, err, sizeof(err));
        CHECK(m == NULL && strstr(err, "invalid shard filename") != NULL,
              "path traversal shard must be rejected (err='%s')", err);
    }

    /* 6e. Reject shape mismatch */
    {
        char dir[512];
        snprintf(dir, sizeof(dir), "%s/neg_shape", root);
        SynthHfSpec sp = {
            .hf_arch = "Qwen3ForCausalLM", .model_type = "qwen3",
            .nl = 1, .H = 32, .NH = 2, .NKV = 1, .HD = 16, .FF = 64, .V = 16,
            .tie_embd = true, .dt_2d = TRIPI_ST_F32, .dt_1d = TRIPI_ST_F32
        };
        SynthShard copy = {0};
        build_synth_hf_dir(dir, &sp, &copy);
        /* Corrupt shape of q_proj: [32, 32] -> [64, 16] (same elem count, wrong dims!) */
        for (size_t i = 0; i < copy.len; i++) {
            if (strcmp(copy.items[i].name, "model.layers.0.self_attn.q_proj.weight") == 0) {
                copy.items[i].dims[0] = 64;
                copy.items[i].dims[1] = 16;
            }
        }
        char spath[600];
        snprintf(spath, sizeof(spath), "%s/model.safetensors", dir);
        shard_write_file(&copy, spath);
        shard_free(&copy);

        TriPiHfModel *m = tripi_hf_open(dir, err, sizeof(err));
        CHECK(m == NULL && strstr(err, "shape mismatch") != NULL,
              "shape mismatch must be rejected (err='%s')", err);
    }

    /* 6f. Reject unsupported dtype (I32 weight tensor) */
    {
        char dir[512];
        snprintf(dir, sizeof(dir), "%s/neg_dtype", root);
        SynthHfSpec sp = {
            .hf_arch = "Qwen3ForCausalLM", .model_type = "qwen3",
            .nl = 1, .H = 32, .NH = 2, .NKV = 1, .HD = 16, .FF = 64, .V = 16,
            .tie_embd = true, .dt_2d = TRIPI_ST_F32, .dt_1d = TRIPI_ST_I32
        };
        build_synth_hf_dir(dir, &sp, NULL);
        TriPiHfModel *m = tripi_hf_open(dir, err, sizeof(err));
        CHECK(m == NULL && strstr(err, "unsupported dtype") != NULL,
              "I32 dtype must be rejected (err='%s')", err);
    }

    /* 6g. Reject corrupt JSON & truncated SafeTensors header */
    {
        char dir[512];
        snprintf(dir, sizeof(dir), "%s/neg_corrupt_json", root);
        SynthHfSpec sp = {
            .hf_arch = "Qwen3ForCausalLM", .model_type = "qwen3",
            .nl = 1, .H = 32, .NH = 2, .NKV = 1, .HD = 16, .FF = 64, .V = 16,
            .tie_embd = true, .dt_2d = TRIPI_ST_F32, .dt_1d = TRIPI_ST_F32
        };
        build_synth_hf_dir(dir, &sp, NULL);
        char p_cfg[600];
        snprintf(p_cfg, sizeof(p_cfg), "%s/config.json", dir);
        write_text_file(p_cfg, "{\"architectures\":[\"Qwen3ForCausalLM\"");
        CHECK(tripi_hf_open(dir, err, sizeof(err)) == NULL, "corrupt config.json must fail");

        /* Truncated SafeTensors file */
        snprintf(dir, sizeof(dir), "%s/neg_trunc_st", root);
        build_synth_hf_dir(dir, &sp, NULL);
        char spath[600];
        snprintf(spath, sizeof(spath), "%s/model.safetensors", dir);
        CHECK(truncate(spath, 24) == 0, "truncate failed");
        CHECK(tripi_hf_open(dir, err, sizeof(err)) == NULL, "truncated SafeTensors must fail");
    }

    /* 6h. Reject invalid recipes & invalid imatrix */
    {
        const char *bad_rec1 = "{\"unknown_key\":\"q8_0\"}";
        CHECK(tripi_quant_recipe_parse(bad_rec1, strlen(bad_rec1), err, sizeof(err)) == NULL,
              "unknown top-level recipe key must fail");
        const char *bad_rec2 = "{\"default\":\"q99_bogus\"}";
        CHECK(tripi_quant_recipe_parse(bad_rec2, strlen(bad_rec2), err, sizeof(err)) == NULL,
              "unknown recipe quant type must fail");
        const char *bad_rec3 = "{\"overrides\":{\"output_norm.weight\":\"q8_0\"}}";
        TriPiQuantRecipe *r3 = tripi_quant_recipe_parse(bad_rec3, strlen(bad_rec3), err, sizeof(err));
        CHECK(r3 != NULL, "parse r3");
        TriPiHfQuantType out_qt = TRIPI_HF_QUANT_F32;
        CHECK(tripi_quant_recipe_resolve(r3, "output_norm.weight", 1, false,
                                         TRIPI_HF_QUANT_Q8_0, &out_qt, err, sizeof(err)) != 0,
              "block-quantizing 1D norm via recipe override must fail");
        tripi_quant_recipe_free(r3);

        /* Explicit shorthand override requesting Q4_K on K=128 (non-256-aligned) must fail cleanly */
        const char *bad_rec4 = "{\"overrides\":{\"L0_dn\":\"q4_k\"}}";
        TriPiQuantRecipe *r4 = tripi_quant_recipe_parse(bad_rec4, strlen(bad_rec4), err, sizeof(err));
        CHECK(r4 != NULL, "parse r4");
        char hf_small[512];
        snprintf(hf_small, sizeof(hf_small), "%s/hf_qwen3_f32", root);
        TriPiHfModel *ms = tripi_hf_open(hf_small, err, sizeof(err));
        CHECK(ms != NULL, "reopen hf_qwen3_f32");
        bool saw_align_err = false;
        for (uint32_t ti = 0; ti < tripi_hf_num_tensors(ms); ti++) {
            TriPiHfQuantType rt = TRIPI_HF_QUANT_AUTO;
            if (tripi_hf_plan_tensor_type(ms, ti, TRIPI_HF_QUANT_Q8_0, r4, &rt, err, sizeof(err)) != 0) {
                if (strstr(err, "not divisible by Q4_K block size 256") != NULL) saw_align_err = true;
            }
        }
        CHECK(saw_align_err, "shorthand L0_dn Q4_K override on K=128 must fail alignment check");
        tripi_hf_close(ms);
        tripi_quant_recipe_free(r4);

        /* Reject missing lm_head.weight when tie_word_embeddings=false */
        {
            char dir_notie[512];
            snprintf(dir_notie, sizeof(dir_notie), "%s/neg_missing_lmhead", root);
            SynthHfSpec sp = {
                .hf_arch = "Qwen3ForCausalLM", .model_type = "qwen3",
                .nl = 1, .H = 32, .NH = 2, .NKV = 1, .HD = 16, .FF = 64, .V = 16,
                .tie_embd = true, .dt_2d = TRIPI_ST_F32, .dt_1d = TRIPI_ST_F32
            };
            build_synth_hf_dir(dir_notie, &sp, NULL);
            char p_cfg[600];
            snprintf(p_cfg, sizeof(p_cfg), "%s/config.json", dir_notie);
            write_text_file(p_cfg,
                "{\"architectures\":[\"Qwen3ForCausalLM\"],\"model_type\":\"qwen3\","
                "\"num_hidden_layers\":1,\"hidden_size\":32,\"num_attention_heads\":2,"
                "\"num_key_value_heads\":1,\"head_dim\":16,\"intermediate_size\":64,"
                "\"vocab_size\":16,\"tie_word_embeddings\":false}\n");
            CHECK(tripi_hf_open(dir_notie, err, sizeof(err)) == NULL &&
                  strstr(err, "lm_head.weight") != NULL,
                  "missing lm_head with tie_word_embeddings=false must fail (err='%s')", err);
        }

        /* Reject unsupported architecture & corrupt tokenizer_config.json */
        {
            char dir_arch[512];
            snprintf(dir_arch, sizeof(dir_arch), "%s/neg_bad_arch", root);
            SynthHfSpec sp = {
                .hf_arch = "Qwen3ForCausalLM", .model_type = "qwen3",
                .nl = 1, .H = 32, .NH = 2, .NKV = 1, .HD = 16, .FF = 64, .V = 16,
                .tie_embd = true, .dt_2d = TRIPI_ST_F32, .dt_1d = TRIPI_ST_F32
            };
            build_synth_hf_dir(dir_arch, &sp, NULL);
            char p_cfg[600];
            snprintf(p_cfg, sizeof(p_cfg), "%s/config.json", dir_arch);
            write_text_file(p_cfg,
                "{\"architectures\":[\"DeepseekV3ForCausalLM\"],\"num_hidden_layers\":1,"
                "\"hidden_size\":32,\"num_attention_heads\":2,\"intermediate_size\":64,\"vocab_size\":16}\n");
            CHECK(tripi_hf_open(dir_arch, err, sizeof(err)) == NULL &&
                  strstr(err, "unsupported HF architecture") != NULL,
                  "unsupported arch must fail (err='%s')", err);

            char dir_tcfg[512];
            snprintf(dir_tcfg, sizeof(dir_tcfg), "%s/neg_bad_tcfg", root);
            build_synth_hf_dir(dir_tcfg, &sp, NULL);
            char p_tcfg[600];
            snprintf(p_tcfg, sizeof(p_tcfg), "%s/tokenizer_config.json", dir_tcfg);
            write_text_file(p_tcfg, "{corrupt json");
            CHECK(tripi_hf_open(dir_tcfg, err, sizeof(err)) == NULL,
                  "corrupt tokenizer_config.json must fail");
        }

        char bad_im_path[512];
        snprintf(bad_im_path, sizeof(bad_im_path), "%s/bad_im.json", root);
        write_text_file(bad_im_path, "{\"tensors\":{\"blk.0.ffn_down.weight\":[-1.0, 2.0]}}\n");
        CHECK(tripi_imatrix_load(bad_im_path, err, sizeof(err)) == NULL,
              "negative imatrix weight must fail");

        /* imatrix length mismatch */
        write_text_file(bad_im_path, "{\"tensors\":{\"blk.0.attn_q.weight\":[1.0, 2.0, 3.0]}}\n");
        TriPiImatrix *im_short = tripi_imatrix_load(bad_im_path, err, sizeof(err));
        CHECK(im_short != NULL, "load short imatrix");
        char hf_ok[512], out_bad[512];
        snprintf(hf_ok, sizeof(hf_ok), "%s/hf_qwen3_f32", root);
        snprintf(out_bad, sizeof(out_bad), "%s/out_bad_im.gguf", root);
        TriPiHfConvertOpts opts;
        tripi_hf_convert_opts_default(&opts);
        opts.out_type = TRIPI_HF_QUANT_Q8_0;
        opts.imatrix  = im_short;
        CHECK(tripi_hf_convert_to_gguf(hf_ok, out_bad, &opts, NULL, err, sizeof(err)) != 0 &&
              strstr(err, "length mismatch") != NULL,
              "imatrix length mismatch must fail (err='%s')", err);
        CHECK(access(out_bad, F_OK) != 0, "failed conversion must leave zero output file");
        tripi_imatrix_free(im_short);
    }

    /* 6i. Atomic partial-write failure: zero corrupt output AND zero leftover .tmp files! */
    {
        char atomic_dir[512], target_fresh[600], target_existing[600], target_is_dir[600];
        snprintf(atomic_dir, sizeof(atomic_dir), "%s/atomic_test", root);
        CHECK(mkdir(atomic_dir, 0755) == 0, "mkdir atomic_dir");
        snprintf(target_fresh, sizeof(target_fresh), "%s/fresh.gguf", atomic_dir);
        snprintf(target_existing, sizeof(target_existing), "%s/existing.gguf", atomic_dir);
        snprintf(target_is_dir, sizeof(target_is_dir), "%s/subdir_target", atomic_dir);
        CHECK(mkdir(target_is_dir, 0755) == 0, "mkdir subdir_target");

        const char *sentinel = "ORIGINAL_GOOD_GGUF_SENTINEL_CONTENT_V6";
        write_text_file(target_existing, sentinel);

        char hf_ok[512];
        snprintf(hf_ok, sizeof(hf_ok), "%s/hf_qwen3_f32", root);

        /* Trigger mid-stream write abort after partial header/tensor bytes via max_output_bytes */
        TriPiHfConvertOpts opts;
        tripi_hf_convert_opts_default(&opts);
        opts.out_type         = TRIPI_HF_QUANT_F32;
        opts.max_output_bytes = 256ULL;

        CHECK(tripi_hf_convert_to_gguf(hf_ok, target_fresh, &opts, NULL, err, sizeof(err)) != 0,
              "mid-stream max_output_bytes cap must fail");
        CHECK(access(target_fresh, F_OK) != 0,
              "fresh target must NOT exist after partial write failure");
        CHECK(count_tmp_files_in_dir(atomic_dir) == 0,
              "zero leftover .tmp.* files allowed after partial write failure");

        CHECK(tripi_hf_convert_to_gguf(hf_ok, target_existing, &opts, NULL, err, sizeof(err)) != 0,
              "mid-stream cap on existing target must fail");
        size_t slen = 0;
        uint8_t *sbuf = read_whole_file(target_existing, &slen);
        CHECK(slen == strlen(sentinel) && memcmp(sbuf, sentinel, slen) == 0,
              "pre-existing target file was corrupted by failed conversion!");
        free(sbuf);
        CHECK(count_tmp_files_in_dir(atomic_dir) == 0,
              "zero leftover .tmp.* files allowed after existing-target failure");

        /* Rename failure against an existing directory must also clean up temp file */
        opts.max_output_bytes = 0;
        CHECK(tripi_hf_convert_to_gguf(hf_ok, target_is_dir, &opts, NULL, err, sizeof(err)) != 0,
              "rename over directory must fail");
        CHECK(count_tmp_files_in_dir(atomic_dir) == 0,
              "zero leftover .tmp.* files allowed after rename failure");
    }
}

int main(void) {
    char tmpl[] = "/tmp/tripi_hf_quant_test_XXXXXX";
    char *root = mkdtemp(tmpl);
    CHECK(root != NULL, "mkdtemp failed: %s", strerror(errno));

    test_qwen3_unquantized_roundtrip(root);
    test_llama_multishard_bf16_roundtrip(root);
    test_qwen2_f16_roundtrip(root);
    test_quantization_q8_q4k_recipe_imatrix(root);
    test_negative_and_atomic_guarantees(root);

    rm_rf_temp_dir(root);
    printf("PASS: test_hf_quantize_unit (%d checks passed, 0 failures)\n", g_checks);
    return 0;
}
