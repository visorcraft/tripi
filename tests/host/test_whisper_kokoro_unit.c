/*
 * test_whisper_kokoro_unit.c - Comprehensive ASan+UBSan+LSan & TSan host unit &
 *                              HTTP route verification suite for Phase 5E-Audio
 *                              (X7 Real Whisper ASR + Real Kokoro-82M TTS).
 */
#define _GNU_SOURCE

#include "tripi_audio.h"
#include "tripi_executor.h"
#include "tripi_gguf.h"
#include "tripi_hash.h"
#include "tripi_json.h"
#include "tripi_kokoro.h"
#include "tripi_safetensors.h"
#include "tripi_server_http.h"
#include "tripi_server_routes_audio.h"
#include "tripi_whisper.h"

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#define TEST_PI 3.14159265358979323846

static int g_checks = 0;
static int g_fails  = 0;
static pthread_mutex_t g_chk_mu = PTHREAD_MUTEX_INITIALIZER;

#define CHECK(cond, msg) do {                                                 \
    pthread_mutex_lock(&g_chk_mu);                                            \
    g_checks++;                                                               \
    if (!(cond)) {                                                            \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);       \
        g_fails++;                                                            \
    }                                                                         \
    pthread_mutex_unlock(&g_chk_mu);                                          \
} while (0)

/* ============================================================================
 * Minimal SafeTensors & GGUF Writers for Synthetic End-to-End Checkpoints
 * ============================================================================ */

typedef struct {
    char     name[192];
    int      dtype; /* 0=F32, 1=F16 */
    int      ndims;
    uint64_t dims[4];
    uint8_t *bytes;
    size_t   nbytes;
} StBuildTensor;

typedef struct {
    StBuildTensor *items;
    size_t         len;
    size_t         cap;
} StBuilder;

static uint16_t f32_to_f16(float x) {
    uint32_t bits = 0u;
    memcpy(&bits, &x, 4u);
    uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    uint32_t exp  = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp == 255u) return mant ? (uint16_t)(sign | 0x7E00u) : (uint16_t)(sign | 0x7C00u);
    int32_t nexp = (int32_t)exp - 127 + 15;
    if (nexp >= 31) return (uint16_t)(sign | 0x7C00u);
    if (nexp <= 0) {
        if (nexp < -10) return sign;
        uint32_t sig = mant | 0x00800000u;
        uint32_t sh  = (uint32_t)(14 - nexp);
        return (uint16_t)(sign | (uint16_t)(sig >> sh));
    }
    return (uint16_t)(sign | ((uint16_t)nexp << 10) | (uint16_t)(mant >> 13));
}

static void stb_free(StBuilder *b) {
    for (size_t i = 0; i < b->len; i++) free(b->items[i].bytes);
    free(b->items);
    memset(b, 0, sizeof(*b));
}

static void stb_add(StBuilder *b, const char *name, int dtype, int ndims,
                    const uint64_t *dims, const float *vals) {
    if (b->len == b->cap) {
        size_t nc = b->cap ? b->cap * 2u : 64u;
        b->items = (StBuildTensor *)realloc(b->items, nc * sizeof(StBuildTensor));
        b->cap = nc;
    }
    StBuildTensor *t = &b->items[b->len++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->dtype = dtype;
    t->ndims = ndims;
    size_t ne = 1u;
    for (int i = 0; i < ndims; i++) { t->dims[i] = dims[i]; ne *= (size_t)dims[i]; }
    if (dtype == 0) {
        t->nbytes = ne * 4u;
        t->bytes  = (uint8_t *)calloc(1u, t->nbytes ? t->nbytes : 1u);
        if (vals) memcpy(t->bytes, vals, t->nbytes);
    } else {
        t->nbytes = ne * 2u;
        t->bytes  = (uint8_t *)calloc(1u, t->nbytes ? t->nbytes : 1u);
        if (vals) {
            uint16_t *p = (uint16_t *)t->bytes;
            for (size_t i = 0; i < ne; i++) p[i] = f32_to_f16(vals[i]);
        }
    }
}

static void stb_add_const(StBuilder *b, const char *name, int dtype, int ndims,
                          const uint64_t *dims, float val) {
    size_t ne = 1u;
    for (int i = 0; i < ndims; i++) ne *= (size_t)dims[i];
    float *tmp = (float *)malloc(ne * sizeof(float));
    for (size_t i = 0; i < ne; i++) tmp[i] = val;
    stb_add(b, name, dtype, ndims, dims, tmp);
    free(tmp);
}

static void stb_add_pattern(StBuilder *b, const char *name, int dtype, int ndims,
                            const uint64_t *dims, float scale, uint32_t seed) {
    size_t ne = 1u;
    for (int i = 0; i < ndims; i++) ne *= (size_t)dims[i];
    float *tmp = (float *)malloc(ne * sizeof(float));
    uint32_t s = seed ? seed : 1u;
    for (size_t i = 0; i < ne; i++) {
        s = s * 1664525u + 1013904223u;
        float u = ((float)(s >> 8) / 16777216.0f) * 2.0f - 1.0f;
        tmp[i] = u * scale;
    }
    stb_add(b, name, dtype, ndims, dims, tmp);
    free(tmp);
}

static bool stb_write_file(const StBuilder *b, const char *path) {
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 4096u);
    tripi_jb_putc(&jb, '{');
    uint64_t off = 0u;
    for (size_t i = 0; i < b->len; i++) {
        const StBuildTensor *t = &b->items[i];
        if (i > 0u) tripi_jb_putc(&jb, ',');
        tripi_jb_cstr(&jb, t->name);
        tripi_jb_printf(&jb, ":{\"dtype\":\"%s\",\"shape\":[", t->dtype == 0 ? "F32" : "F16");
        for (int d = 0; d < t->ndims; d++) {
            if (d > 0) tripi_jb_putc(&jb, ',');
            tripi_jb_printf(&jb, "%llu", (unsigned long long)t->dims[d]);
        }
        uint64_t end = off + (uint64_t)t->nbytes;
        tripi_jb_printf(&jb, "],\"data_offsets\":[%llu,%llu]}",
                        (unsigned long long)off, (unsigned long long)end);
        off = end;
    }
    tripi_jb_putc(&jb, '}');
    while ((jb.len & 7u) != 0u) tripi_jb_putc(&jb, ' ');

    FILE *fp = fopen(path, "wb");
    if (!fp) { tripi_jb_free(&jb); return false; }
    uint64_t hlen = (uint64_t)jb.len;
    bool ok = (fwrite(&hlen, 8u, 1u, fp) == 1u) &&
              (fwrite(jb.buf, 1u, jb.len, fp) == jb.len);
    for (size_t i = 0; ok && i < b->len; i++) {
        if (b->items[i].nbytes > 0u) {
            ok = (fwrite(b->items[i].bytes, 1u, b->items[i].nbytes, fp) == b->items[i].nbytes);
        }
    }
    fclose(fp);
    tripi_jb_free(&jb);
    return ok;
}

static bool write_text_file(const char *path, const char *content) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return false;
    size_t n = strlen(content);
    bool ok = (fwrite(content, 1u, n, fp) == n);
    fclose(fp);
    return ok;
}

/* ============================================================================
 * Synthetic Tiny Whisper Builder (HF SafeTensors F32/F16 + whisper.cpp GGUF)
 *
 * Vocabulary (size = 32):
 *   0: "Hello"
 *   1: "\xc4\xa0world" (GPT-2 'Ġworld' -> " world")
 *   2: "\xc4\xa0test"  (GPT-2 'Ġtest'  -> " test")
 *   3: "!"
 *   4: "\xc4\xa0bonjour"
 *   5: "\xc3\xa9"      (multi-byte UTF-8 test piece)
 *   6..17: filler pieces
 *   18: "<|endoftext|>"
 *   19: "<|startoftranscript|>"
 *   20: "<|en|>"
 *   21: "<|fr|>"
 *   22: "<|translate|>"
 *   23: "<|transcribe|>"
 *   24: "<|startoflm|>"
 *   25: "<|startofprev|>"
 *   26: "<|nospeech|>"
 *   27: "<|notimestamps|>"
 *   28: "<|0.00|>"
 *   29: "<|0.20|>"
 *   30: "<|0.40|>"
 *   31: "<|0.60|>"
 *
 * Clever deterministic weight engineering:
 *   - All layer projections are tiny/zero except decoder.layer_norm.bias and
 *     decoder.embed_tokens.weight + decoder.embed_positions.weight!
 *   - At decoder position p, residual stream x_p = embed_tokens[tok] + dec_pos[p],
 *     passed through decoder.layer_norm (w=1, b=0) -> dotted with embed_tokens!
 *   - By setting dec_pos[p] strongly aligned with the desired NEXT token's embedding
 *     (orthogonal basis vectors across dims!), the greedy decoder deterministically
 *     emits:
 *       * At pos 0 (after SOT): favors <|en|> (20)!
 *       * Without timestamps (prompt len 4: SOT, en, task, notimestamps):
 *           pos 3 -> "Hello" (0)
 *           pos 4 -> "Ġworld" (1)
 *           pos 5 -> "!" (3)
 *           pos 6 -> <|endoftext|> (18)
 *         => Exact decoded transcript: "Hello world!"
 *       * With timestamps (prompt len 3: SOT, en, task):
 *           pos 2 -> <|0.00|> (28)
 *           pos 3 -> "Hello" (0)
 *           pos 4 -> "Ġworld" (1)
 *           pos 5 -> <|0.40|> (30) -> wait: if pos 5 emits <|0.40|> and pos 6 emits <|endoftext|>,
 *             we get an exact timestamped segment [0.00s .. 0.40s] "Hello world"!
 * ============================================================================ */

static void build_tiny_whisper_weights(float **out_emb, float **out_dpos,
                                       uint32_t V, uint32_t D, uint32_t max_tgt,
                                       bool ts_mode_bias) {
    float *emb  = (float *)calloc((size_t)V * D, sizeof(float));
    float *dpos = (float *)calloc((size_t)max_tgt * D, sizeof(float));

    /* Assign clean unit-like orthogonal signatures for key tokens within D >= 16 */
    /* Zero-mean vectors so LayerNorm preserves exact direction! */
    const int key_toks[] = { 0, 1, 3, 18, 20, 21, 28, 30, 2 };
    for (size_t ki = 0; ki < sizeof(key_toks) / sizeof(key_toks[0]); ki++) {
        if (ki * 2u + 1u >= D) break;
        int tok = key_toks[ki];
        float *row = emb + (size_t)tok * D;
        row[ki * 2u + 0u] =  1.0f;
        row[ki * 2u + 1u] = -1.0f;
    }

    /* Set dec_pos[p] = 20.0 * emb[target_next_tok] so pos p dominates residual */
    #define SET_TARGET(pos, tok) do { \
        for (uint32_t d = 0; d < D; d++) dpos[(size_t)(pos) * D + d] = 20.0f * emb[(size_t)(tok) * D + d]; \
    } while (0)

    SET_TARGET(0, 20); /* after SOT -> detect <|en|> */
    if (ts_mode_bias) {
        SET_TARGET(2, 28); /* after [SOT, en, task] -> <|0.00|> */
        SET_TARGET(3, 0);  /* -> "Hello" */
        SET_TARGET(4, 1);  /* -> " world" */
        SET_TARGET(5, 30); /* -> <|0.40|> (note: 30 - 28 = 2 -> 0.04s) */
        SET_TARGET(6, 18); /* -> <|endoftext|> */
    } else {
        SET_TARGET(3, 0);  /* after [SOT, en, task, notimestamps] -> "Hello" */
        SET_TARGET(4, 1);  /* -> " world" */
        SET_TARGET(5, 3);  /* -> "!" */
        SET_TARGET(6, 18); /* -> <|endoftext|> */
        if (D >= 20u && max_tgt >= 11u) {
            /* Prompt-conditioned positions after [sot_prev, 0, 1, 3, SOT, en, task, notimestamps] (8 toks -> pos 7) */
            SET_TARGET(7, 2);  /* -> " test" */
            SET_TARGET(8, 3);  /* -> "!" */
            SET_TARGET(9, 18); /* -> <|endoftext|> */
        }
    }
    #undef SET_TARGET

    *out_emb  = emb;
    *out_dpos = dpos;
}

static bool write_tiny_whisper_hf_dir(const char *dir, int dtype, uint32_t n_mels,
                                      uint32_t D, uint32_t n_enc, uint32_t n_dec,
                                      uint32_t n_heads, uint32_t ffn,
                                      uint32_t max_src, uint32_t max_tgt,
                                      bool ts_mode_bias) {
    mkdir(dir, 0700);
    const uint32_t V = 32u;

    char p[640];
    char cfg_json[1024];
    snprintf(cfg_json, sizeof(cfg_json),
             "{\"model_type\":\"whisper\",\"d_model\":%u,\"encoder_layers\":%u,\"decoder_layers\":%u,"
             "\"encoder_attention_heads\":%u,\"decoder_attention_heads\":%u,"
             "\"encoder_ffn_dim\":%u,\"decoder_ffn_dim\":%u,\"num_mel_bins\":%u,"
             "\"vocab_size\":%u,\"max_source_positions\":%u,\"max_target_positions\":%u,"
             "\"bos_token_id\":18,\"eos_token_id\":18,\"pad_token_id\":18,"
             "\"decoder_start_token_id\":19,\"scale_embedding\":false}",
             D, n_enc, n_dec, n_heads, n_heads, ffn, ffn, n_mels, V, max_src, max_tgt);
    snprintf(p, sizeof(p), "%.512s/config.json", dir);
    if (!write_text_file(p, cfg_json)) return false;

    const char *gen_json =
        "{\"is_multilingual\":true,\"eos_token_id\":18,\"bos_token_id\":18,"
        "\"decoder_start_token_id\":19,\"no_timestamps_token_id\":27,\"prev_sot_token_id\":25,"
        "\"max_initial_timestamp_index\":3,"
        "\"lang_to_id\":{\"<|en|>\":20,\"<|fr|>\":21},"
        "\"task_to_id\":{\"translate\":22,\"transcribe\":23},"
        "\"suppress_tokens\":[19,22,23,24,25,26],\"begin_suppress_tokens\":[]}";
    snprintf(p, sizeof(p), "%.512s/generation_config.json", dir);
    if (!write_text_file(p, gen_json)) return false;

    const char *vocab_json =
        "{\"Hello\":0,\"\xc4\xa0world\":1,\"\xc4\xa0test\":2,\"!\":3,\"\xc4\xa0" "bonjour\":4,"
        "\"\xc3\xa9\":5,\"a\":6,\"b\":7,\"c\":8,\"d\":9,\"e\":10,\"f\":11,\"g\":12,"
        "\"h\":13,\"i\":14,\"j\":15,\"k\":16,\"l\":17}";
    snprintf(p, sizeof(p), "%.512s/vocab.json", dir);
    if (!write_text_file(p, vocab_json)) return false;

    const char *added_json =
        "{\"<|endoftext|>\":18,\"<|startoftranscript|>\":19,\"<|en|>\":20,\"<|fr|>\":21,"
        "\"<|translate|>\":22,\"<|transcribe|>\":23,\"<|startoflm|>\":24,\"<|startofprev|>\":25,"
        "\"<|nospeech|>\":26,\"<|notimestamps|>\":27,\"<|0.00|>\":28,\"<|0.02|>\":29,"
        "\"<|0.04|>\":30,\"<|0.06|>\":31}";
    snprintf(p, sizeof(p), "%.512s/added_tokens.json", dir);
    if (!write_text_file(p, added_json)) return false;

    float *emb = NULL, *dpos = NULL;
    build_tiny_whisper_weights(&emb, &dpos, V, D, max_tgt, ts_mode_bias);

    StBuilder sb;
    memset(&sb, 0, sizeof(sb));
    uint64_t sh1[1], sh2[2], sh3[3];

    /* Encoder */
    sh3[0] = D; sh3[1] = n_mels; sh3[2] = 3;
    stb_add_pattern(&sb, "model.encoder.conv1.weight", dtype, 3, sh3, 0.02f, 11u);
    sh1[0] = D;
    stb_add_const(&sb, "model.encoder.conv1.bias", dtype, 1, sh1, 0.0f);
    sh3[0] = D; sh3[1] = D; sh3[2] = 3;
    stb_add_pattern(&sb, "model.encoder.conv2.weight", dtype, 3, sh3, 0.02f, 12u);
    stb_add_const(&sb, "model.encoder.conv2.bias", dtype, 1, sh1, 0.0f);
    sh2[0] = max_src; sh2[1] = D;
    stb_add_pattern(&sb, "model.encoder.embed_positions.weight", dtype, 2, sh2, 0.01f, 13u);
    stb_add_const(&sb, "model.encoder.layer_norm.weight", dtype, 1, sh1, 1.0f);
    stb_add_const(&sb, "model.encoder.layer_norm.bias",   dtype, 1, sh1, 0.0f);

    char k[192];
    for (uint32_t i = 0; i < n_enc; i++) {
        sh2[0] = D; sh2[1] = D;
        snprintf(k, sizeof(k), "model.encoder.layers.%u.self_attn.q_proj.weight", i);
        stb_add_pattern(&sb, k, dtype, 2, sh2, 0.02f, 20u + i);
        snprintf(k, sizeof(k), "model.encoder.layers.%u.self_attn.q_proj.bias", i);
        stb_add_const(&sb, k, dtype, 1, sh1, 0.0f);
        snprintf(k, sizeof(k), "model.encoder.layers.%u.self_attn.k_proj.weight", i);
        stb_add_pattern(&sb, k, dtype, 2, sh2, 0.02f, 30u + i);
        /* Note: NO k_proj.bias — matches real HF Whisper! */
        snprintf(k, sizeof(k), "model.encoder.layers.%u.self_attn.v_proj.weight", i);
        stb_add_pattern(&sb, k, dtype, 2, sh2, 0.02f, 40u + i);
        snprintf(k, sizeof(k), "model.encoder.layers.%u.self_attn.v_proj.bias", i);
        stb_add_const(&sb, k, dtype, 1, sh1, 0.0f);
        snprintf(k, sizeof(k), "model.encoder.layers.%u.self_attn.out_proj.weight", i);
        stb_add_pattern(&sb, k, dtype, 2, sh2, 0.02f, 50u + i);
        snprintf(k, sizeof(k), "model.encoder.layers.%u.self_attn.out_proj.bias", i);
        stb_add_const(&sb, k, dtype, 1, sh1, 0.0f);
        snprintf(k, sizeof(k), "model.encoder.layers.%u.self_attn_layer_norm.weight", i);
        stb_add_const(&sb, k, dtype, 1, sh1, 1.0f);
        snprintf(k, sizeof(k), "model.encoder.layers.%u.self_attn_layer_norm.bias", i);
        stb_add_const(&sb, k, dtype, 1, sh1, 0.0f);

        sh2[0] = ffn; sh2[1] = D;
        snprintf(k, sizeof(k), "model.encoder.layers.%u.fc1.weight", i);
        stb_add_pattern(&sb, k, dtype, 2, sh2, 0.02f, 60u + i);
        sh1[0] = ffn;
        snprintf(k, sizeof(k), "model.encoder.layers.%u.fc1.bias", i);
        stb_add_const(&sb, k, dtype, 1, sh1, 0.0f);
        sh2[0] = D; sh2[1] = ffn;
        snprintf(k, sizeof(k), "model.encoder.layers.%u.fc2.weight", i);
        stb_add_pattern(&sb, k, dtype, 2, sh2, 0.02f, 70u + i);
        sh1[0] = D;
        snprintf(k, sizeof(k), "model.encoder.layers.%u.fc2.bias", i);
        stb_add_const(&sb, k, dtype, 1, sh1, 0.0f);
        snprintf(k, sizeof(k), "model.encoder.layers.%u.final_layer_norm.weight", i);
        stb_add_const(&sb, k, dtype, 1, sh1, 1.0f);
        snprintf(k, sizeof(k), "model.encoder.layers.%u.final_layer_norm.bias", i);
        stb_add_const(&sb, k, dtype, 1, sh1, 0.0f);
    }

    /* Decoder (weight-tied proj_out -> NO separate proj_out.weight!) */
    sh2[0] = V; sh2[1] = D;
    stb_add(&sb, "model.decoder.embed_tokens.weight", dtype, 2, sh2, emb);
    sh2[0] = max_tgt; sh2[1] = D;
    stb_add(&sb, "model.decoder.embed_positions.weight", dtype, 2, sh2, dpos);
    sh1[0] = D;
    stb_add_const(&sb, "model.decoder.layer_norm.weight", dtype, 1, sh1, 1.0f);
    stb_add_const(&sb, "model.decoder.layer_norm.bias",   dtype, 1, sh1, 0.0f);

    for (uint32_t i = 0; i < n_dec; i++) {
        sh2[0] = D; sh2[1] = D;
        /* Keep decoder sublayer weights tiny so our engineered dec_pos signal dominates deterministically */
        snprintf(k, sizeof(k), "model.decoder.layers.%u.self_attn.q_proj.weight", i);
        stb_add_pattern(&sb, k, dtype, 2, sh2, 0.001f, 80u + i);
        snprintf(k, sizeof(k), "model.decoder.layers.%u.self_attn.q_proj.bias", i);
        stb_add_const(&sb, k, dtype, 1, sh1, 0.0f);
        snprintf(k, sizeof(k), "model.decoder.layers.%u.self_attn.k_proj.weight", i);
        stb_add_pattern(&sb, k, dtype, 2, sh2, 0.001f, 81u + i);
        snprintf(k, sizeof(k), "model.decoder.layers.%u.self_attn.v_proj.weight", i);
        stb_add_pattern(&sb, k, dtype, 2, sh2, 0.001f, 82u + i);
        snprintf(k, sizeof(k), "model.decoder.layers.%u.self_attn.v_proj.bias", i);
        stb_add_const(&sb, k, dtype, 1, sh1, 0.0f);
        snprintf(k, sizeof(k), "model.decoder.layers.%u.self_attn.out_proj.weight", i);
        stb_add_pattern(&sb, k, dtype, 2, sh2, 0.001f, 83u + i);
        snprintf(k, sizeof(k), "model.decoder.layers.%u.self_attn.out_proj.bias", i);
        stb_add_const(&sb, k, dtype, 1, sh1, 0.0f);
        snprintf(k, sizeof(k), "model.decoder.layers.%u.self_attn_layer_norm.weight", i);
        stb_add_const(&sb, k, dtype, 1, sh1, 1.0f);
        snprintf(k, sizeof(k), "model.decoder.layers.%u.self_attn_layer_norm.bias", i);
        stb_add_const(&sb, k, dtype, 1, sh1, 0.0f);

        snprintf(k, sizeof(k), "model.decoder.layers.%u.encoder_attn.q_proj.weight", i);
        stb_add_pattern(&sb, k, dtype, 2, sh2, 0.001f, 90u + i);
        snprintf(k, sizeof(k), "model.decoder.layers.%u.encoder_attn.q_proj.bias", i);
        stb_add_const(&sb, k, dtype, 1, sh1, 0.0f);
        snprintf(k, sizeof(k), "model.decoder.layers.%u.encoder_attn.k_proj.weight", i);
        stb_add_pattern(&sb, k, dtype, 2, sh2, 0.001f, 91u + i);
        snprintf(k, sizeof(k), "model.decoder.layers.%u.encoder_attn.v_proj.weight", i);
        stb_add_pattern(&sb, k, dtype, 2, sh2, 0.001f, 92u + i);
        snprintf(k, sizeof(k), "model.decoder.layers.%u.encoder_attn.v_proj.bias", i);
        stb_add_const(&sb, k, dtype, 1, sh1, 0.0f);
        snprintf(k, sizeof(k), "model.decoder.layers.%u.encoder_attn.out_proj.weight", i);
        stb_add_pattern(&sb, k, dtype, 2, sh2, 0.001f, 93u + i);
        snprintf(k, sizeof(k), "model.decoder.layers.%u.encoder_attn.out_proj.bias", i);
        stb_add_const(&sb, k, dtype, 1, sh1, 0.0f);
        snprintf(k, sizeof(k), "model.decoder.layers.%u.encoder_attn_layer_norm.weight", i);
        stb_add_const(&sb, k, dtype, 1, sh1, 1.0f);
        snprintf(k, sizeof(k), "model.decoder.layers.%u.encoder_attn_layer_norm.bias", i);
        stb_add_const(&sb, k, dtype, 1, sh1, 0.0f);

        sh2[0] = ffn; sh2[1] = D;
        snprintf(k, sizeof(k), "model.decoder.layers.%u.fc1.weight", i);
        stb_add_pattern(&sb, k, dtype, 2, sh2, 0.001f, 100u + i);
        sh1[0] = ffn;
        snprintf(k, sizeof(k), "model.decoder.layers.%u.fc1.bias", i);
        stb_add_const(&sb, k, dtype, 1, sh1, 0.0f);
        sh2[0] = D; sh2[1] = ffn;
        snprintf(k, sizeof(k), "model.decoder.layers.%u.fc2.weight", i);
        stb_add_pattern(&sb, k, dtype, 2, sh2, 0.001f, 110u + i);
        sh1[0] = D;
        snprintf(k, sizeof(k), "model.decoder.layers.%u.fc2.bias", i);
        stb_add_const(&sb, k, dtype, 1, sh1, 0.0f);
        snprintf(k, sizeof(k), "model.decoder.layers.%u.final_layer_norm.weight", i);
        stb_add_const(&sb, k, dtype, 1, sh1, 1.0f);
        snprintf(k, sizeof(k), "model.decoder.layers.%u.final_layer_norm.bias", i);
        stb_add_const(&sb, k, dtype, 1, sh1, 0.0f);
    }

    snprintf(p, sizeof(p), "%.512s/model.safetensors", dir);
    bool ok = stb_write_file(&sb, p);
    stb_free(&sb);
    free(emb);
    free(dpos);
    return ok;
}

/* ============================================================================
 * Minimal GGUF v3 Writer for Tiny whisper.cpp Checkpoint
 * ============================================================================ */

static void gg_wr_u32(FILE *fp, uint32_t v) { fwrite(&v, 4u, 1u, fp); }
static void gg_wr_u64(FILE *fp, uint64_t v) { fwrite(&v, 8u, 1u, fp); }
static void gg_wr_str(FILE *fp, const char *s) {
    uint64_t l = (uint64_t)strlen(s);
    gg_wr_u64(fp, l);
    if (l > 0u) fwrite(s, 1u, (size_t)l, fp);
}
static void gg_wr_kv_u32(FILE *fp, const char *k, uint32_t v) {
    gg_wr_str(fp, k);
    gg_wr_u32(fp, 4u); /* UINT32 */
    gg_wr_u32(fp, v);
}
static void gg_wr_kv_str(FILE *fp, const char *k, const char *v) {
    gg_wr_str(fp, k);
    gg_wr_u32(fp, 8u); /* STRING */
    gg_wr_str(fp, v);
}

static bool write_tiny_whisper_gguf(const char *path) {
    const uint32_t D = 16u, M = 80u, EF = 32u, V = 32u, MS = 20u, MT = 16u;
    float *emb = NULL, *dpos = NULL;
    build_tiny_whisper_weights(&emb, &dpos, V, D, MT, false);

    StBuilder sb;
    memset(&sb, 0, sizeof(sb));
    /* Note: in GGUF dims are innermost-first! */
    uint64_t s1[1], s2[2], s3[3];
    s3[0] = 3; s3[1] = M; s3[2] = D; stb_add_const(&sb, "encoder.conv1.weight", 0, 3, s3, 0.01f);
    s1[0] = D;                       stb_add_const(&sb, "encoder.conv1.bias",   0, 1, s1, 0.0f);
    s3[0] = 3; s3[1] = D; s3[2] = D; stb_add_const(&sb, "encoder.conv2.weight", 0, 3, s3, 0.01f);
    s1[0] = D;                       stb_add_const(&sb, "encoder.conv2.bias",   0, 1, s1, 0.0f);
    s2[0] = D; s2[1] = MS;           stb_add_const(&sb, "encoder.positional_embedding", 0, 2, s2, 0.0f);
    s1[0] = D;                       stb_add_const(&sb, "encoder.ln_post.weight", 0, 1, s1, 1.0f);
    s1[0] = D;                       stb_add_const(&sb, "encoder.ln_post.bias",   0, 1, s1, 0.0f);

    s2[0] = D; s2[1] = D;
    stb_add_const(&sb, "encoder.blocks.0.attn.query.weight", 0, 2, s2, 0.0f);
    stb_add_const(&sb, "encoder.blocks.0.attn.key.weight",   0, 2, s2, 0.0f);
    stb_add_const(&sb, "encoder.blocks.0.attn.value.weight", 0, 2, s2, 0.0f);
    stb_add_const(&sb, "encoder.blocks.0.attn.out.weight",   0, 2, s2, 0.0f);
    s1[0] = D;
    stb_add_const(&sb, "encoder.blocks.0.attn_ln.weight", 0, 1, s1, 1.0f);
    stb_add_const(&sb, "encoder.blocks.0.attn_ln.bias",   0, 1, s1, 0.0f);
    s2[0] = D;  s2[1] = EF; stb_add_const(&sb, "encoder.blocks.0.mlp.0.weight", 0, 2, s2, 0.0f);
    s1[0] = EF;             stb_add_const(&sb, "encoder.blocks.0.mlp.0.bias",   0, 1, s1, 0.0f);
    s2[0] = EF; s2[1] = D;  stb_add_const(&sb, "encoder.blocks.0.mlp.2.weight", 0, 2, s2, 0.0f);
    s1[0] = D;              stb_add_const(&sb, "encoder.blocks.0.mlp.2.bias",   0, 1, s1, 0.0f);
    stb_add_const(&sb, "encoder.blocks.0.mlp_ln.weight", 0, 1, s1, 1.0f);
    stb_add_const(&sb, "encoder.blocks.0.mlp_ln.bias",   0, 1, s1, 0.0f);

    s2[0] = D; s2[1] = V;  stb_add(&sb, "decoder.token_embedding.weight", 0, 2, s2, emb);
    s2[0] = D; s2[1] = MT; stb_add(&sb, "decoder.positional_embedding",   0, 2, s2, dpos);
    s1[0] = D;
    stb_add_const(&sb, "decoder.ln.weight", 0, 1, s1, 1.0f);
    stb_add_const(&sb, "decoder.ln.bias",   0, 1, s1, 0.0f);

    s2[0] = D; s2[1] = D;
    stb_add_const(&sb, "decoder.blocks.0.attn.query.weight",       0, 2, s2, 0.0f);
    stb_add_const(&sb, "decoder.blocks.0.attn.key.weight",         0, 2, s2, 0.0f);
    stb_add_const(&sb, "decoder.blocks.0.attn.value.weight",       0, 2, s2, 0.0f);
    stb_add_const(&sb, "decoder.blocks.0.attn.out.weight",         0, 2, s2, 0.0f);
    stb_add_const(&sb, "decoder.blocks.0.attn_ln.weight",          0, 1, s1, 1.0f);
    stb_add_const(&sb, "decoder.blocks.0.attn_ln.bias",            0, 1, s1, 0.0f);
    stb_add_const(&sb, "decoder.blocks.0.cross_attn.query.weight", 0, 2, s2, 0.0f);
    stb_add_const(&sb, "decoder.blocks.0.cross_attn.key.weight",   0, 2, s2, 0.0f);
    stb_add_const(&sb, "decoder.blocks.0.cross_attn.value.weight", 0, 2, s2, 0.0f);
    stb_add_const(&sb, "decoder.blocks.0.cross_attn.out.weight",   0, 2, s2, 0.0f);
    stb_add_const(&sb, "decoder.blocks.0.cross_attn_ln.weight",    0, 1, s1, 1.0f);
    stb_add_const(&sb, "decoder.blocks.0.cross_attn_ln.bias",      0, 1, s1, 0.0f);
    s2[0] = D;  s2[1] = EF; stb_add_const(&sb, "decoder.blocks.0.mlp.0.weight", 0, 2, s2, 0.0f);
    s1[0] = EF;             stb_add_const(&sb, "decoder.blocks.0.mlp.0.bias",   0, 1, s1, 0.0f);
    s2[0] = EF; s2[1] = D;  stb_add_const(&sb, "decoder.blocks.0.mlp.2.weight", 0, 2, s2, 0.0f);
    s1[0] = D;              stb_add_const(&sb, "decoder.blocks.0.mlp.2.bias",   0, 1, s1, 0.0f);
    stb_add_const(&sb, "decoder.blocks.0.mlp_ln.weight", 0, 1, s1, 1.0f);
    stb_add_const(&sb, "decoder.blocks.0.mlp_ln.bias",   0, 1, s1, 0.0f);

    static const char *const k_toks[32] = {
        "Hello", "\xc4\xa0world", "\xc4\xa0test", "!", "\xc4\xa0" "bonjour", "\xc3\xa9",
        "a","b","c","d","e","f","g","h","i","j","k","l",
        "<|endoftext|>", "<|startoftranscript|>", "<|en|>", "<|fr|>",
        "<|translate|>", "<|transcribe|>", "<|startoflm|>", "<|startofprev|>",
        "<|nospeech|>", "<|notimestamps|>", "<|0.00|>", "<|0.02|>", "<|0.04|>", "<|0.06|>"
    };

    FILE *fp = fopen(path, "wb");
    if (!fp) { stb_free(&sb); free(emb); free(dpos); return false; }
    fwrite("GGUF", 1u, 4u, fp);
    gg_wr_u32(fp, 3u); /* version 3 */
    gg_wr_u64(fp, (uint64_t)sb.len);
    gg_wr_u64(fp, 11u); /* KV count */

    gg_wr_kv_str(fp, "general.architecture", "whisper");
    gg_wr_kv_u32(fp, "whisper.n_audio_state", D);
    gg_wr_kv_u32(fp, "whisper.n_audio_head",  2u);
    gg_wr_kv_u32(fp, "whisper.n_audio_layer", 1u);
    gg_wr_kv_u32(fp, "whisper.n_text_head",   2u);
    gg_wr_kv_u32(fp, "whisper.n_text_layer",  1u);
    gg_wr_kv_u32(fp, "whisper.n_mels",        M);
    gg_wr_kv_u32(fp, "whisper.n_vocab",       V);
    gg_wr_kv_u32(fp, "whisper.n_audio_ctx",   MS);
    gg_wr_kv_u32(fp, "whisper.n_text_ctx",    MT);
    /* tokenizer.ggml.tokens array of 32 strings */
    gg_wr_str(fp, "tokenizer.ggml.tokens");
    gg_wr_u32(fp, 9u); /* ARRAY */
    gg_wr_u32(fp, 8u); /* STRING */
    gg_wr_u64(fp, V);
    for (uint32_t i = 0; i < V; i++) gg_wr_str(fp, k_toks[i]);

    /* Tensor info headers */
    uint64_t off = 0u;
    for (size_t i = 0; i < sb.len; i++) {
        const StBuildTensor *t = &sb.items[i];
        gg_wr_str(fp, t->name);
        gg_wr_u32(fp, (uint32_t)t->ndims);
        for (int d = 0; d < t->ndims; d++) gg_wr_u64(fp, t->dims[d]);
        gg_wr_u32(fp, 0u); /* GGML_TYPE_F32 */
        gg_wr_u64(fp, off);
        off += (uint64_t)((t->nbytes + 31u) & ~(size_t)31u);
    }
    /* Pad header to 32-byte alignment */
    long cur = ftell(fp);
    size_t pad = (32u - ((size_t)cur & 31u)) & 31u;
    uint8_t zeros[32] = {0};
    if (pad > 0u) fwrite(zeros, 1u, pad, fp);

    /* Tensor data */
    for (size_t i = 0; i < sb.len; i++) {
        const StBuildTensor *t = &sb.items[i];
        fwrite(t->bytes, 1u, t->nbytes, fp);
        size_t tpad = (32u - (t->nbytes & 31u)) & 31u;
        if (tpad > 0u) fwrite(zeros, 1u, tpad, fp);
    }

    fclose(fp);
    stb_free(&sb);
    free(emb);
    free(dpos);
    return true;
}

/* C2 negative Whisper GGUF writer: exercises division-by-zero & mismatched tensor element counts */
static bool write_bad_whisper_gguf(const char *path, int bad_mode) {
    const uint32_t D = 16u, M = 80u, EF = 32u, V = 32u, MS = 20u, MT = 16u;
    float *emb = NULL, *dpos = NULL;
    build_tiny_whisper_weights(&emb, &dpos, V, D, MT, false);

    StBuilder sb;
    memset(&sb, 0, sizeof(sb));
    uint64_t s1[1], s2[2], s3[3];
    s3[0] = 3; s3[1] = M; s3[2] = D; stb_add_const(&sb, "encoder.conv1.weight", 0, 3, s3, 0.01f);
    s1[0] = D;                       stb_add_const(&sb, "encoder.conv1.bias",   0, 1, s1, 0.0f);
    s3[0] = 3; s3[1] = D; s3[2] = D; stb_add_const(&sb, "encoder.conv2.weight", 0, 3, s3, 0.01f);
    s1[0] = D;                       stb_add_const(&sb, "encoder.conv2.bias",   0, 1, s1, 0.0f);
    s2[0] = D; s2[1] = MS;           stb_add_const(&sb, "encoder.positional_embedding", 0, 2, s2, 0.0f);
    s1[0] = (bad_mode == 5) ? (D + 4u) : D;
    stb_add_const(&sb, "encoder.ln_post.weight", 0, 1, s1, 1.0f);
    s1[0] = D;
    stb_add_const(&sb, "encoder.ln_post.bias",   0, 1, s1, 0.0f);

    s2[0] = D; s2[1] = (bad_mode == 4) ? (D + 4u) : D;
    stb_add_const(&sb, "encoder.blocks.0.attn.query.weight", 0, 2, s2, 0.0f);
    s2[0] = D; s2[1] = D;
    stb_add_const(&sb, "encoder.blocks.0.attn.key.weight",   0, 2, s2, 0.0f);
    stb_add_const(&sb, "encoder.blocks.0.attn.value.weight", 0, 2, s2, 0.0f);
    stb_add_const(&sb, "encoder.blocks.0.attn.out.weight",   0, 2, s2, 0.0f);
    s1[0] = D;
    stb_add_const(&sb, "encoder.blocks.0.attn_ln.weight", 0, 1, s1, 1.0f);
    stb_add_const(&sb, "encoder.blocks.0.attn_ln.bias",   0, 1, s1, 0.0f);
    s2[0] = D;  s2[1] = EF; stb_add_const(&sb, "encoder.blocks.0.mlp.0.weight", 0, 2, s2, 0.0f);
    s1[0] = EF;             stb_add_const(&sb, "encoder.blocks.0.mlp.0.bias",   0, 1, s1, 0.0f);
    s2[0] = EF; s2[1] = D;  stb_add_const(&sb, "encoder.blocks.0.mlp.2.weight", 0, 2, s2, 0.0f);
    s1[0] = D;              stb_add_const(&sb, "encoder.blocks.0.mlp.2.bias",   0, 1, s1, 0.0f);
    stb_add_const(&sb, "encoder.blocks.0.mlp_ln.weight", 0, 1, s1, 1.0f);
    stb_add_const(&sb, "encoder.blocks.0.mlp_ln.bias",   0, 1, s1, 0.0f);

    if (bad_mode == 3) {
        /* Larger embedding tensor than whisper.n_vocab * d_model would overflow heap buffer if unchecked */
        s2[0] = D; s2[1] = V + 8u;
        stb_add_const(&sb, "decoder.token_embedding.weight", 0, 2, s2, 0.0f);
    } else {
        s2[0] = D; s2[1] = V;
        stb_add(&sb, "decoder.token_embedding.weight", 0, 2, s2, emb);
    }
    s2[0] = D; s2[1] = MT; stb_add(&sb, "decoder.positional_embedding", 0, 2, s2, dpos);
    s1[0] = D;
    stb_add_const(&sb, "decoder.ln.weight", 0, 1, s1, 1.0f);
    stb_add_const(&sb, "decoder.ln.bias",   0, 1, s1, 0.0f);

    s2[0] = D; s2[1] = D;
    stb_add_const(&sb, "decoder.blocks.0.attn.query.weight",       0, 2, s2, 0.0f);
    stb_add_const(&sb, "decoder.blocks.0.attn.key.weight",         0, 2, s2, 0.0f);
    stb_add_const(&sb, "decoder.blocks.0.attn.value.weight",       0, 2, s2, 0.0f);
    stb_add_const(&sb, "decoder.blocks.0.attn.out.weight",         0, 2, s2, 0.0f);
    stb_add_const(&sb, "decoder.blocks.0.attn_ln.weight",          0, 1, s1, 1.0f);
    stb_add_const(&sb, "decoder.blocks.0.attn_ln.bias",            0, 1, s1, 0.0f);
    stb_add_const(&sb, "decoder.blocks.0.cross_attn.query.weight", 0, 2, s2, 0.0f);
    stb_add_const(&sb, "decoder.blocks.0.cross_attn.key.weight",   0, 2, s2, 0.0f);
    stb_add_const(&sb, "decoder.blocks.0.cross_attn.value.weight", 0, 2, s2, 0.0f);
    stb_add_const(&sb, "decoder.blocks.0.cross_attn.out.weight",   0, 2, s2, 0.0f);
    stb_add_const(&sb, "decoder.blocks.0.cross_attn_ln.weight",    0, 1, s1, 1.0f);
    stb_add_const(&sb, "decoder.blocks.0.cross_attn_ln.bias",      0, 1, s1, 0.0f);
    s2[0] = D;  s2[1] = EF; stb_add_const(&sb, "decoder.blocks.0.mlp.0.weight", 0, 2, s2, 0.0f);
    s1[0] = EF;             stb_add_const(&sb, "decoder.blocks.0.mlp.0.bias",   0, 1, s1, 0.0f);
    s2[0] = EF; s2[1] = D;  stb_add_const(&sb, "decoder.blocks.0.mlp.2.weight", 0, 2, s2, 0.0f);
    s1[0] = D;              stb_add_const(&sb, "decoder.blocks.0.mlp.2.bias",   0, 1, s1, 0.0f);
    stb_add_const(&sb, "decoder.blocks.0.mlp_ln.weight", 0, 1, s1, 1.0f);
    stb_add_const(&sb, "decoder.blocks.0.mlp_ln.bias",   0, 1, s1, 1.0f);

    static const char *const k_toks[32] = {
        "Hello", "\xc4\xa0world", "\xc4\xa0test", "!", "\xc4\xa0" "bonjour", "\xc3\xa9",
        "a","b","c","d","e","f","g","h","i","j","k","l",
        "<|endoftext|>", "<|startoftranscript|>", "<|en|>", "<|fr|>",
        "<|translate|>", "<|transcribe|>", "<|startoflm|>", "<|startofprev|>",
        "<|nospeech|>", "<|notimestamps|>", "<|0.00|>", "<|0.02|>", "<|0.04|>", "<|0.06|>"
    };

    FILE *fp = fopen(path, "wb");
    if (!fp) { stb_free(&sb); free(emb); free(dpos); return false; }
    fwrite("GGUF", 1u, 4u, fp);
    gg_wr_u32(fp, 3u);
    gg_wr_u64(fp, (uint64_t)sb.len);
    gg_wr_u64(fp, 11u);

    gg_wr_kv_str(fp, "general.architecture", "whisper");
    gg_wr_kv_u32(fp, "whisper.n_audio_state", (bad_mode == 2) ? 0u : D);
    gg_wr_kv_u32(fp, "whisper.n_audio_head",  (bad_mode == 0) ? 0u : 2u);
    gg_wr_kv_u32(fp, "whisper.n_audio_layer", 1u);
    gg_wr_kv_u32(fp, "whisper.n_text_head",   (bad_mode == 1) ? 0u : 2u);
    gg_wr_kv_u32(fp, "whisper.n_text_layer",  1u);
    gg_wr_kv_u32(fp, "whisper.n_mels",        M);
    gg_wr_kv_u32(fp, "whisper.n_vocab",       V);
    gg_wr_kv_u32(fp, "whisper.n_audio_ctx",   MS);
    gg_wr_kv_u32(fp, "whisper.n_text_ctx",    MT);
    gg_wr_str(fp, "tokenizer.ggml.tokens");
    gg_wr_u32(fp, 9u);
    gg_wr_u32(fp, 8u);
    gg_wr_u64(fp, V);
    for (uint32_t i = 0; i < V; i++) gg_wr_str(fp, k_toks[i]);

    uint64_t off = 0u;
    for (size_t i = 0; i < sb.len; i++) {
        const StBuildTensor *t = &sb.items[i];
        gg_wr_str(fp, t->name);
        gg_wr_u32(fp, (uint32_t)t->ndims);
        for (int d = 0; d < t->ndims; d++) gg_wr_u64(fp, t->dims[d]);
        gg_wr_u32(fp, 0u);
        gg_wr_u64(fp, off);
        off += (uint64_t)((t->nbytes + 31u) & ~(size_t)31u);
    }
    long cur = ftell(fp);
    size_t pad = (32u - ((size_t)cur & 31u)) & 31u;
    uint8_t zeros[32] = {0};
    if (pad > 0u) fwrite(zeros, 1u, pad, fp);
    for (size_t i = 0; i < sb.len; i++) {
        const StBuildTensor *t = &sb.items[i];
        fwrite(t->bytes, 1u, t->nbytes, fp);
        size_t tpad = (32u - (t->nbytes & 31u)) & 31u;
        if (tpad > 0u) fwrite(zeros, 1u, tpad, fp);
    }

    fclose(fp);
    stb_free(&sb);
    free(emb);
    free(dpos);
    return true;
}

static void test_c2_whisper_gguf_negative_guards(const char *tmp_root) {
    static const char *const k_labels[6] = {
        "C2: zero whisper.n_audio_head rejected without SIGFPE",
        "C2: zero whisper.n_text_head rejected without SIGFPE",
        "C2: zero whisper.n_audio_state rejected cleanly",
        "C2: oversized decoder.token_embedding.weight rejected before dequant (no heap overflow)",
        "C2: oversized encoder.blocks.0.attn.query.weight rejected in wh_mat_from_gguf",
        "C2: oversized encoder.ln_post.weight rejected in gg_req_f32",
    };
    for (int mode = 0; mode < 6; mode++) {
        char path[512];
        snprintf(path, sizeof(path), "%s/whisper_c2_bad_%d.gguf", tmp_root, mode);
        CHECK(write_bad_whisper_gguf(path, mode), "C2: write malformed whisper GGUF fixture");
        TriPiWhisper *w = NULL;
        char err[256] = {0};
        TriPiAudioError rc = tripi_whisper_load(path, NULL, &w, err, sizeof(err));
        TriPiAudioError exp_rc = (mode < 3) ? TRIPI_AUDIO_ERR_INVALID_ARG : TRIPI_AUDIO_ERR_BACKEND_FAILED;
        CHECK(rc == exp_rc && w == NULL, k_labels[mode]);
        tripi_whisper_free(w);
    }
}

/* ============================================================================
 * Synthetic Tiny Kokoro-82M Builder (EXACT 548-Tensor Architecture + Voices!)
 * ============================================================================ */

static void add_wn_conv(StBuilder *sb, const char *prefix, uint64_t d0, uint64_t d1, uint64_t d2,
                        bool has_bias, uint32_t seed) {
    char k[256];
    uint64_t shg[3] = { d0, 1, 1 };
    uint64_t shv[3] = { d0, d1, d2 };
    snprintf(k, sizeof(k), "%s.weight_g", prefix);
    stb_add_const(sb, k, 0, 3, shg, 0.5f);
    snprintf(k, sizeof(k), "%s.weight_v", prefix);
    stb_add_pattern(sb, k, 0, 3, shv, 0.1f, seed);
    if (has_bias) {
        uint64_t shb[1] = { d0 };
        snprintf(k, sizeof(k), "%s.bias", prefix);
        stb_add_const(sb, k, 0, 1, shb, 0.01f);
    }
}

static void add_wn_convt(StBuilder *sb, const char *prefix, uint64_t c_in, uint64_t c_out_g,
                         uint64_t ksz, uint64_t bias_dim, uint32_t seed) {
    char k[256];
    uint64_t shg[3] = { c_in, 1, 1 };
    uint64_t shv[3] = { c_in, c_out_g, ksz };
    uint64_t shb[1] = { bias_dim };
    snprintf(k, sizeof(k), "%s.weight_g", prefix);
    stb_add_const(sb, k, 0, 3, shg, 0.5f);
    snprintf(k, sizeof(k), "%s.weight_v", prefix);
    stb_add_pattern(sb, k, 0, 3, shv, 0.1f, seed);
    snprintf(k, sizeof(k), "%s.bias", prefix);
    stb_add_const(sb, k, 0, 1, shb, 0.0f);
}

static void add_bilstm(StBuilder *sb, const char *prefix, uint64_t in_dim, uint64_t h_dim, uint32_t seed) {
    char k[256];
    uint64_t sh_ih[2] = { 4 * h_dim, in_dim };
    uint64_t sh_hh[2] = { 4 * h_dim, h_dim };
    uint64_t sh_b[1]  = { 4 * h_dim };
    snprintf(k, sizeof(k), "%s.weight_ih_l0", prefix); stb_add_pattern(sb, k, 0, 2, sh_ih, 0.05f, seed);
    snprintf(k, sizeof(k), "%s.weight_hh_l0", prefix); stb_add_pattern(sb, k, 0, 2, sh_hh, 0.05f, seed + 1u);
    snprintf(k, sizeof(k), "%s.bias_ih_l0", prefix);   stb_add_const(sb, k, 0, 1, sh_b, 0.0f);
    snprintf(k, sizeof(k), "%s.bias_hh_l0", prefix);   stb_add_const(sb, k, 0, 1, sh_b, 0.0f);
    snprintf(k, sizeof(k), "%s.weight_ih_l0_reverse", prefix); stb_add_pattern(sb, k, 0, 2, sh_ih, 0.05f, seed + 2u);
    snprintf(k, sizeof(k), "%s.weight_hh_l0_reverse", prefix); stb_add_pattern(sb, k, 0, 2, sh_hh, 0.05f, seed + 3u);
    snprintf(k, sizeof(k), "%s.bias_ih_l0_reverse", prefix);   stb_add_const(sb, k, 0, 1, sh_b, 0.0f);
    snprintf(k, sizeof(k), "%s.bias_hh_l0_reverse", prefix);   stb_add_const(sb, k, 0, 1, sh_b, 0.0f);
}

static void add_linear(StBuilder *sb, const char *prefix, uint64_t out_d, uint64_t in_d, uint32_t seed) {
    char k[256];
    uint64_t shw[2] = { out_d, in_d };
    uint64_t shb[1] = { out_d };
    snprintf(k, sizeof(k), "%s.weight", prefix); stb_add_pattern(sb, k, 0, 2, shw, 0.05f, seed);
    snprintf(k, sizeof(k), "%s.bias", prefix);   stb_add_const(sb, k, 0, 1, shb, 0.0f);
}

static void add_adain_resblk1d(StBuilder *sb, const char *prefix, uint64_t dim_in, uint64_t dim_out,
                               uint64_t style_dim, bool upsample, uint32_t seed) {
    char k[256];
    snprintf(k, sizeof(k), "%s.conv1", prefix); add_wn_conv(sb, k, dim_out, dim_in, 3, true, seed);
    snprintf(k, sizeof(k), "%s.conv2", prefix); add_wn_conv(sb, k, dim_out, dim_out, 3, true, seed + 1u);
    snprintf(k, sizeof(k), "%s.norm1.fc", prefix); add_linear(sb, k, dim_in * 2u, style_dim, seed + 2u);
    snprintf(k, sizeof(k), "%s.norm2.fc", prefix); add_linear(sb, k, dim_out * 2u, style_dim, seed + 3u);
    if (dim_in != dim_out) {
        snprintf(k, sizeof(k), "%s.conv1x1", prefix);
        add_wn_conv(sb, k, dim_out, dim_in, 1, false, seed + 4u);
    }
    if (upsample) {
        snprintf(k, sizeof(k), "%s.pool", prefix);
        add_wn_convt(sb, k, dim_in, 1, 3, dim_in, seed + 5u);
    }
}

static void add_resblock1(StBuilder *sb, const char *prefix, uint64_t ch, uint64_t ks,
                          uint64_t style_dim, uint32_t seed) {
    char k[256];
    uint64_t sha[3] = { 1, ch, 1 };
    for (int i = 0; i < 3; i++) {
        snprintf(k, sizeof(k), "%s.convs1.%d", prefix, i); add_wn_conv(sb, k, ch, ch, ks, true, seed + (uint32_t)i * 6u);
        snprintf(k, sizeof(k), "%s.convs2.%d", prefix, i); add_wn_conv(sb, k, ch, ch, ks, true, seed + (uint32_t)i * 6u + 1u);
        snprintf(k, sizeof(k), "%s.adain1.%d.fc", prefix, i); add_linear(sb, k, ch * 2u, style_dim, seed + (uint32_t)i * 6u + 2u);
        snprintf(k, sizeof(k), "%s.adain2.%d.fc", prefix, i); add_linear(sb, k, ch * 2u, style_dim, seed + (uint32_t)i * 6u + 3u);
        snprintf(k, sizeof(k), "%s.alpha1.%d", prefix, i); stb_add_const(sb, k, 0, 3, sha, 1.0f);
        snprintf(k, sizeof(k), "%s.alpha2.%d", prefix, i); stb_add_const(sb, k, 0, 3, sha, 1.0f);
    }
}

static bool write_tiny_kokoro_dir(const char *dir, size_t *out_tensor_count) {
    mkdir(dir, 0700);
    char vdir[640];
    snprintf(vdir, sizeof(vdir), "%.512s/voices", dir);
    mkdir(vdir, 0700);

    const uint32_t NT = 178u, PE = 8u, PH = 8u, PI = 16u, MP = 64u;
    const uint32_t H = 8u, S = 4u, EC = 16u, AC = 4u, UP0 = 8u;
    const uint32_t NFFT = 8u, HOP = 2u;

    /* Write config.json (uses default 114-entry Kokoro-82M vocab by omitting/or specifying core entries;
     * let's write minimal config without overriding default vocab so ALL 114 Misaki entries are active!) */
    char cfg_json[1024];
    snprintf(cfg_json, sizeof(cfg_json),
             "{\"n_token\":%u,\"hidden_dim\":%u,\"style_dim\":%u,\"n_layer\":3,\"max_dur\":4,"
             "\"text_encoder_kernel_size\":5,\"n_mels\":16,"
             "\"plbert\":{\"hidden_size\":%u,\"num_attention_heads\":2,\"intermediate_size\":%u,"
             "\"max_position_embeddings\":%u,\"num_hidden_layers\":2},"
             "\"istftnet\":{\"upsample_initial_channel\":%u,\"upsample_rates\":[4,2],"
             "\"upsample_kernel_sizes\":[8,4],\"gen_istft_n_fft\":%u,\"gen_istft_hop_size\":%u,"
             "\"resblock_kernel_sizes\":[3,5,7],"
             "\"resblock_dilation_sizes\":[[1,3,5],[1,3,5],[1,3,5]]}}",
             NT, H, S, PH, PI, MP, UP0, NFFT, HOP);
    char p[640];
    snprintf(p, sizeof(p), "%.512s/config.json", dir);
    if (!write_text_file(p, cfg_json)) return false;

    StBuilder sb;
    memset(&sb, 0, sizeof(sb));
    uint64_t s1[1], s2[2], s3[3];

    /* 1. bert (25 tensors — EXACT match to #157!) */
    s2[0] = NT; s2[1] = PE; stb_add_pattern(&sb, "bert.embeddings.word_embeddings.weight", 0, 2, s2, 0.1f, 1u);
    s2[0] = MP; s2[1] = PE; stb_add_pattern(&sb, "bert.embeddings.position_embeddings.weight", 0, 2, s2, 0.05f, 2u);
    s2[0] = 2;  s2[1] = PE; stb_add_const(&sb, "bert.embeddings.token_type_embeddings.weight", 0, 2, s2, 0.0f);
    s1[0] = PE; stb_add_const(&sb, "bert.embeddings.LayerNorm.weight", 0, 1, s1, 1.0f);
    stb_add_const(&sb, "bert.embeddings.LayerNorm.bias", 0, 1, s1, 0.0f);
    add_linear(&sb, "bert.encoder.embedding_hidden_mapping_in", PH, PE, 3u);
    const char *ap = "bert.encoder.albert_layer_groups.0.albert_layers.0";
    char k[256];
    snprintf(k, sizeof(k), "%s.attention.query", ap); add_linear(&sb, k, PH, PH, 4u);
    snprintf(k, sizeof(k), "%s.attention.key", ap);   add_linear(&sb, k, PH, PH, 5u);
    snprintf(k, sizeof(k), "%s.attention.value", ap); add_linear(&sb, k, PH, PH, 6u);
    snprintf(k, sizeof(k), "%s.attention.dense", ap); add_linear(&sb, k, PH, PH, 7u);
    s1[0] = PH;
    snprintf(k, sizeof(k), "%s.attention.LayerNorm.weight", ap); stb_add_const(&sb, k, 0, 1, s1, 1.0f);
    snprintf(k, sizeof(k), "%s.attention.LayerNorm.bias", ap);   stb_add_const(&sb, k, 0, 1, s1, 0.0f);
    snprintf(k, sizeof(k), "%s.ffn", ap);        add_linear(&sb, k, PI, PH, 8u);
    snprintf(k, sizeof(k), "%s.ffn_output", ap); add_linear(&sb, k, PH, PI, 9u);
    snprintf(k, sizeof(k), "%s.full_layer_layer_norm.weight", ap); stb_add_const(&sb, k, 0, 1, s1, 1.0f);
    snprintf(k, sizeof(k), "%s.full_layer_layer_norm.bias", ap);   stb_add_const(&sb, k, 0, 1, s1, 0.0f);
    add_linear(&sb, "bert.pooler", PH, PH, 10u);

    /* 2. bert_encoder (2 tensors) */
    add_linear(&sb, "bert_encoder", H, PH, 11u);

    /* 3. text_encoder (24 tensors) */
    s2[0] = NT; s2[1] = H; stb_add_pattern(&sb, "text_encoder.embedding.weight", 0, 2, s2, 0.1f, 12u);
    for (int i = 0; i < 3; i++) {
        snprintf(k, sizeof(k), "text_encoder.cnn.%d.0", i); add_wn_conv(&sb, k, H, H, 5, true, 20u + (uint32_t)i);
        s1[0] = H;
        snprintf(k, sizeof(k), "text_encoder.cnn.%d.1.gamma", i); stb_add_const(&sb, k, 0, 1, s1, 1.0f);
        snprintf(k, sizeof(k), "text_encoder.cnn.%d.1.beta", i);  stb_add_const(&sb, k, 0, 1, s1, 0.0f);
    }
    add_bilstm(&sb, "text_encoder.lstm", H, H / 2u, 30u);

    /* 4. predictor (122 tensors) */
    for (int i = 0; i < 3; i++) {
        snprintf(k, sizeof(k), "predictor.text_encoder.lstms.%d", 2 * i);
        add_bilstm(&sb, k, H + S, H / 2u, 40u + (uint32_t)i * 4u);
        snprintf(k, sizeof(k), "predictor.text_encoder.lstms.%d.fc", 2 * i + 1);
        add_linear(&sb, k, H * 2u, S, 60u + (uint32_t)i);
    }
    add_bilstm(&sb, "predictor.lstm", H + S, H / 2u, 70u);
    add_linear(&sb, "predictor.duration_proj.linear_layer", 4u, H, 75u);
    add_bilstm(&sb, "predictor.shared", H + S, H / 2u, 80u);
    add_adain_resblk1d(&sb, "predictor.F0.0", H, H, S, false, 90u);
    add_adain_resblk1d(&sb, "predictor.F0.1", H, H / 2u, S, true, 100u);
    add_adain_resblk1d(&sb, "predictor.F0.2", H / 2u, H / 2u, S, false, 110u);
    s3[0] = 1; s3[1] = H / 2u; s3[2] = 1;
    stb_add_pattern(&sb, "predictor.F0_proj.weight", 0, 3, s3, 0.1f, 115u);
    s1[0] = 1; stb_add_const(&sb, "predictor.F0_proj.bias", 0, 1, s1, 220.0f); /* voiced ~220Hz F0! */
    add_adain_resblk1d(&sb, "predictor.N.0", H, H, S, false, 120u);
    add_adain_resblk1d(&sb, "predictor.N.1", H, H / 2u, S, true, 130u);
    add_adain_resblk1d(&sb, "predictor.N.2", H / 2u, H / 2u, S, false, 140u);
    stb_add_pattern(&sb, "predictor.N_proj.weight", 0, 3, s3, 0.1f, 145u);
    stb_add_const(&sb, "predictor.N_proj.bias", 0, 1, s1, 0.0f);

    /* 5. decoder (375 tensors) */
    add_adain_resblk1d(&sb, "decoder.encode", H + 2u, EC, S, false, 150u);
    add_adain_resblk1d(&sb, "decoder.decode.0", EC + AC + 2u, EC, S, false, 160u);
    add_adain_resblk1d(&sb, "decoder.decode.1", EC + AC + 2u, EC, S, false, 170u);
    add_adain_resblk1d(&sb, "decoder.decode.2", EC + AC + 2u, EC, S, false, 180u);
    add_adain_resblk1d(&sb, "decoder.decode.3", EC + AC + 2u, UP0, S, true, 190u);
    add_wn_conv(&sb, "decoder.F0_conv", 1, 1, 3, true, 200u);
    add_wn_conv(&sb, "decoder.N_conv",  1, 1, 3, true, 201u);
    add_wn_conv(&sb, "decoder.asr_res.0", AC, H, 1, true, 202u);

    add_linear(&sb, "decoder.generator.m_source.l_linear", 1u, 9u, 210u);
    /* ups.0 (8->4, k=8, u=4), ups.1 (4->2, k=4, u=2) */
    add_wn_convt(&sb, "decoder.generator.ups.0", UP0, UP0 / 2u, 8u, UP0 / 2u, 220u);
    add_wn_convt(&sb, "decoder.generator.ups.1", UP0 / 2u, UP0 / 4u, 4u, UP0 / 4u, 225u);
    /* noise_convs.0 (stride=2 -> k=4), noise_convs.1 (k=1) */
    s3[0] = UP0 / 2u; s3[1] = NFFT + 2u; s3[2] = 4u;
    stb_add_pattern(&sb, "decoder.generator.noise_convs.0.weight", 0, 3, s3, 0.05f, 230u);
    s1[0] = UP0 / 2u; stb_add_const(&sb, "decoder.generator.noise_convs.0.bias", 0, 1, s1, 0.0f);
    s3[0] = UP0 / 4u; s3[1] = NFFT + 2u; s3[2] = 1u;
    stb_add_pattern(&sb, "decoder.generator.noise_convs.1.weight", 0, 3, s3, 0.05f, 231u);
    s1[0] = UP0 / 4u; stb_add_const(&sb, "decoder.generator.noise_convs.1.bias", 0, 1, s1, 0.0f);

    add_resblock1(&sb, "decoder.generator.noise_res.0", UP0 / 2u, 7u, S, 240u);
    add_resblock1(&sb, "decoder.generator.noise_res.1", UP0 / 4u, 11u, S, 260u);

    const uint64_t rks[3] = { 3u, 5u, 7u };
    for (int i = 0; i < 2; i++) {
        uint64_t ch = UP0 >> (i + 1);
        for (int j = 0; j < 3; j++) {
            snprintf(k, sizeof(k), "decoder.generator.resblocks.%d", i * 3 + j);
            add_resblock1(&sb, k, ch, rks[j], S, 300u + (uint32_t)(i * 3 + j) * 20u);
        }
    }
    add_wn_conv(&sb, "decoder.generator.conv_post", NFFT + 2u, UP0 / 4u, 7u, true, 500u);

    if (out_tensor_count) *out_tensor_count = sb.len;

    snprintf(p, sizeof(p), "%.512s/kokoro-v1_0.safetensors", dir);
    bool ok = stb_write_file(&sb, p);
    stb_free(&sb);
    if (!ok) return false;

    /* Write two voice packs: voices/af_heart.safetensors & voices/am_adam.safetensors [510, 1, 2*S] */
    const char *vnames[2] = { "af_heart", "am_adam" };
    for (int vi = 0; vi < 2; vi++) {
        StBuilder vsb;
        memset(&vsb, 0, sizeof(vsb));
        uint64_t vsh[3] = { 510u, 1u, S * 2u };
        stb_add_pattern(&vsb, "voice", 0, 3, vsh, 0.25f, 900u + (uint32_t)vi);
        snprintf(p, sizeof(p), "%.512s/voices/%s.safetensors", dir, vnames[vi]);
        ok = stb_write_file(&vsb, p);
        stb_free(&vsb);
        if (!ok) return false;
    }
    return true;
}

/* ============================================================================
 * Suite 1: Whisper SafeTensors (F32 80-mel, F16 128-mel, Timestamps, >30s, Q8_0)
 * ============================================================================ */

static uint8_t *make_sine_wav(uint32_t sr, double dur_s, double freq_hz, size_t *out_len) {
    size_t n = (size_t)llround(dur_s * (double)sr);
    float *pcm = (float *)malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) {
        pcm[i] = (float)(0.4 * sin(2.0 * TEST_PI * freq_hz * (double)i / (double)sr));
    }
    uint8_t *wav = NULL;
    char err[128] = {0};
    (void)tripi_audio_wav_encode_pcm16(pcm, n, sr, TRIPI_AUDIO_ASR_DEFAULT_MAX_BYTES,
                                       NULL, &wav, out_len, err, sizeof(err));
    free(pcm);
    return wav;
}

static void test_whisper_safetensors_and_gguf(const char *tmp_root) {
    char err[256] = {0};
    char dir_f32[512], dir_ts[512], dir_f16[512], gguf_path[512];
    snprintf(dir_f32,   sizeof(dir_f32),   "%s/whisper_f32_80", tmp_root);
    snprintf(dir_ts,    sizeof(dir_ts),    "%s/whisper_f32_ts", tmp_root);
    snprintf(dir_f16,   sizeof(dir_f16),   "%s/whisper_f16_128", tmp_root);
    snprintf(gguf_path, sizeof(gguf_path), "%s/whisper_tiny.gguf", tmp_root);

    /* 1. F32 80-mel SafeTensors (whisper-small layout) */
    CHECK(write_tiny_whisper_hf_dir(dir_f32, 0, 80u, 16u, 2u, 2u, 2u, 32u, 20u, 32u, false),
          "write tiny F32 80-mel HF Whisper checkpoint");

    TriPiWhisperLoadOptions lopt;
    tripi_whisper_load_options_default(&lopt);
    lopt.n_threads = 2;
    TriPiWhisper *w_f32 = NULL;
    TriPiAudioError rc = tripi_whisper_load(dir_f32, &lopt, &w_f32, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK && w_f32 != NULL, "load F32 80-mel Whisper SafeTensors");
    CHECK(tripi_whisper_config(w_f32)->n_mels == 80u &&
          tripi_whisper_config(w_f32)->d_model == 16u &&
          tripi_whisper_config(w_f32)->model_format == TRIPI_WHISPER_FMT_SAFETENSORS &&
          tripi_audio_is_valid_sha256_hex(tripi_whisper_sha256(w_f32)),
          "Whisper F32 config & SHA-256 populated");

    /* Exact Whisper reflect-padded log-mel (40 frames -> 20 enc positions) */
    size_t wav_len = 0u;
    uint8_t *wav = make_sine_wav(16000u, 0.35, 440.0, &wav_len);
    CHECK(wav != NULL, "build 0.35s 16kHz test WAV");

    TriPiWhisperDecodeOptions dopt;
    tripi_whisper_decode_options_default(&dopt);
    TriPiAsrResult res;
    rc = tripi_whisper_transcribe_wav(w_f32, wav, wav_len, &dopt, NULL, &res, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK, "F32 Whisper transcribe WAV succeeds");
    CHECK(res.text && strcmp(res.text, "Hello world!") == 0,
          "F32 Whisper decodes exact GPT-2 byte-level BPE transcript 'Hello world!'");
    CHECK(strcmp(res.language, "en") == 0 && !res.is_translation,
          "F32 Whisper auto-detects language 'en' in transcribe mode");
    tripi_audio_asr_result_free(&res);

    /* Translate mode */
    dopt.is_translation = true;
    rc = tripi_whisper_transcribe_wav(w_f32, wav, wav_len, &dopt, NULL, &res, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK && res.is_translation && strcmp(res.text, "Hello world!") == 0,
          "F32 Whisper translate mode succeeds");
    tripi_audio_asr_result_free(&res);

    /* Multi-chunk windowing (> 1 window: max_src=20 -> 40 frames * 160 = 6400 samples = 0.4s; send 1.0s) */
    size_t long_len = 0u;
    uint8_t *long_wav = make_sine_wav(24000u, 1.0, 440.0, &long_len); /* also tests 24kHz->16kHz resample! */
    dopt.is_translation = false;
    rc = tripi_whisper_transcribe_wav(w_f32, long_wav, long_len, &dopt, NULL, &res, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK && res.n_segments >= 2u && strstr(res.text, "Hello world!") != NULL,
          "Whisper multi-window chunked transcription & 24kHz->16kHz resample succeeds");
    tripi_audio_asr_result_free(&res);
    free(long_wav);

    /* Integration with tripi_audio.h backend runner */
    TriPiAudioAsrBackend backend;
    CHECK(tripi_whisper_make_audio_backend(w_f32, &backend) == TRIPI_AUDIO_OK,
          "tripi_whisper_make_audio_backend succeeds");
    TriPiAsrRunOptions ropts;
    tripi_audio_asr_run_options_default(&ropts);
    ropts.mel_cfg.whisper_clamp_norm = true;
    rc = tripi_audio_asr_run_backend(&backend, wav, wav_len, &ropts, NULL, &res, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK && res.text && strcmp(res.text, "Hello world!") == 0,
          "tripi_audio_asr_run_backend executes real Whisper end-to-end");
    tripi_audio_asr_result_free(&res);

    /* Temperature fallback path test (T=0.0 forced fallback via very high logprob_threshold -> T=0.2) */
    dopt.temperatures[0] = 0.0f;
    dopt.temperatures[1] = 0.2f;
    dopt.n_temperatures  = 2u;
    dopt.logprob_threshold = 0.0f; /* triggers fallback to T=0.2 */
    rc = tripi_whisper_transcribe_wav(w_f32, wav, wav_len, &dopt, NULL, &res, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK && res.text != NULL, "Whisper temperature fallback (0.0 -> 0.2) succeeds");
    tripi_audio_asr_result_free(&res);
    tripi_whisper_free(w_f32);

    /* 2. Timestamp token handling test */
    CHECK(write_tiny_whisper_hf_dir(dir_ts, 0, 80u, 16u, 1u, 1u, 2u, 32u, 20u, 32u, true),
          "write tiny Whisper timestamp-mode checkpoint");
    TriPiWhisper *w_ts = NULL;
    CHECK(tripi_whisper_load(dir_ts, NULL, &w_ts, err, sizeof(err)) == TRIPI_AUDIO_OK,
          "load timestamp-mode Whisper");
    tripi_whisper_decode_options_default(&dopt);
    dopt.return_timestamps = true;
    rc = tripi_whisper_transcribe_wav(w_ts, wav, wav_len, &dopt, NULL, &res, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK && res.n_segments >= 1u &&
          strcmp(res.segments[0].text, "Hello world") == 0 &&
          fabs(res.segments[0].start_s - 0.0) < 1e-6 &&
          fabs(res.segments[0].end_s - 0.04) < 1e-6,
          "Whisper parses <|0.00|> Hello world <|0.04|> timestamped segment accurately");
    tripi_audio_asr_result_free(&res);
    tripi_whisper_free(w_ts);

    /* 3. F16 128-mel SafeTensors (whisper-large-v3-turbo layout: D=32, 2 enc, 1 dec, 4 heads)
     *    tested in BOTH native F16 AND Q8_0 quantized modes! */
    CHECK(write_tiny_whisper_hf_dir(dir_f16, 1, 128u, 32u, 2u, 1u, 4u, 64u, 20u, 32u, false),
          "write tiny F16 128-mel HF Whisper-turbo checkpoint");
    TriPiWhisper *w_f16 = NULL;
    tripi_whisper_load_options_default(&lopt);
    lopt.n_threads = 2;
    rc = tripi_whisper_load(dir_f16, &lopt, &w_f16, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK && tripi_whisper_config(w_f16)->n_mels == 128u &&
          tripi_whisper_config(w_f16)->weight_dtype == TRIPI_WHISPER_DTYPE_F16,
          "load F16 128-mel Whisper-turbo checkpoint");
    tripi_whisper_decode_options_default(&dopt);
    rc = tripi_whisper_transcribe_wav(w_f16, wav, wav_len, &dopt, NULL, &res, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK && strcmp(res.text, "Hello world!") == 0,
          "F16 128-mel Whisper-turbo transcribes 'Hello world!'");
    tripi_audio_asr_result_free(&res);
    tripi_whisper_free(w_f16);

    TriPiWhisper *w_q8 = NULL;
    lopt.weight_dtype = TRIPI_WHISPER_DTYPE_Q8_0;
    rc = tripi_whisper_load(dir_f16, &lopt, &w_q8, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK && tripi_whisper_config(w_q8)->weight_dtype == TRIPI_WHISPER_DTYPE_Q8_0,
          "load Q8_0 Whisper-turbo checkpoint");
    rc = tripi_whisper_transcribe_wav(w_q8, wav, wav_len, &dopt, NULL, &res, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK && strcmp(res.text, "Hello world!") == 0,
          "Q8_0 Whisper-turbo transcribes 'Hello world!'");
    tripi_audio_asr_result_free(&res);
    tripi_whisper_free(w_q8);

    /* 4. whisper.cpp GGUF checkpoint */
    CHECK(write_tiny_whisper_gguf(gguf_path), "write tiny whisper.cpp GGUF checkpoint");
    TriPiWhisper *w_gg = NULL;
    rc = tripi_whisper_load(gguf_path, NULL, &w_gg, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK && w_gg != NULL &&
          tripi_whisper_config(w_gg)->model_format == TRIPI_WHISPER_FMT_GGUF,
          "load whisper.cpp GGUF checkpoint");
    rc = tripi_whisper_transcribe_wav(w_gg, wav, wav_len, &dopt, NULL, &res, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK && strcmp(res.text, "Hello world!") == 0,
          "whisper.cpp GGUF transcribes exact 'Hello world!'");
    tripi_audio_asr_result_free(&res);
    tripi_whisper_free(w_gg);

    free(wav);
}

/* ============================================================================
 * Suite 2: Pure-C11 Kokoro G2P (Lexicon, Normalizer, Stemmer, LTS, Raw IPA)
 * ============================================================================ */

static void test_kokoro_g2p(const char *tmp_root) {
    /* 1. Built-in .rodata lexicon stats */
    size_t lcnt = tripi_kokoro_builtin_lexicon_count();
    size_t lbytes = tripi_kokoro_builtin_lexicon_rodata_bytes();
    CHECK(lcnt >= 20000u && lbytes >= 300u * 1024u && lbytes <= 512u * 1024u,
          "built-in Kokoro Misaki lexicon has >=20k words in 300-500 KiB .rodata");

    /* 2. English text normalizer */
    char *norm = NULL;
    size_t nlen = 0u;
    CHECK(tripi_kokoro_normalize_english("Dr. Smith paid $12.50 on the 1st of Jan 2026 at 10:05 (99.5%)...",
                                         &norm, &nlen) == TRIPI_AUDIO_OK,
          "English normalizer succeeds");
    CHECK(strstr(norm, "doctor") != NULL &&
          strstr(norm, "twelve dollars and fifty cents") != NULL &&
          strstr(norm, "first") != NULL &&
          strstr(norm, "twenty twenty six") != NULL &&
          strstr(norm, "ten oh five") != NULL &&
          strstr(norm, "ninety nine point five percent") != NULL &&
          strstr(norm, "\xe2\x80\xa6") != NULL,
          "Normalizer expands abbreviations, currency, ordinals, year, time, decimal %, ellipsis");
    free(norm);

    /* 3. Built-in lexicon IPA lookups + context rules ("the apple" vs "the cat") */
    char *ipa = NULL;
    size_t ilen = 0u;
    CHECK(tripi_kokoro_text_to_ipa(NULL, "Hello world!", false, &ipa, &ilen) == TRIPI_AUDIO_OK,
          "G2P 'Hello world!' succeeds");
    CHECK(strcmp(ipa, "h\xc9\x99l\xcb\x88O w\xcb\x88\xc9\x9c\xc9\xb9ld!") == 0,
          "G2P 'Hello world!' matches exact Misaki IPA 'həlˈO wˈɜɹld!'");

    int32_t tids[128];
    size_t ntids = 0u;
    CHECK(tripi_kokoro_ipa_to_tokens(NULL, ipa, tids, 128u, &ntids) == TRIPI_AUDIO_OK && ntids >= 10u,
          "Every Misaki IPA phoneme of 'Hello world!' maps to Kokoro vocab IDs");
    free(ipa);

    CHECK(tripi_kokoro_text_to_ipa(NULL, "the apple and the cat", false, &ipa, &ilen) == TRIPI_AUDIO_OK &&
          strncmp(ipa, "\xc3\xb0i ", 4u) == 0 && strstr(ipa, " \xc3\xb0\xc9\x99 ") != NULL,
          "Context rule: 'the apple' -> ði, 'the cat' -> ðə");
    free(ipa);

    /* 4. Morphological inflection + LTS OOV fallback */
    CHECK(tripi_kokoro_text_to_ipa(NULL, "whispering blorptastic shightch", false, &ipa, &ilen) == TRIPI_AUDIO_OK &&
          ilen > 10u,
          "Morphological stemmer & LTS fallback handle OOV words cleanly");
    CHECK(tripi_kokoro_ipa_to_tokens(NULL, ipa, tids, 128u, &ntids) == TRIPI_AUDIO_OK && ntids > 8u,
          "LTS fallback emits valid Kokoro vocab tokens");
    free(ipa);

    /* 5. Raw IPA passthrough: inline /.../ AND explicit phonemes_mode=true */
    CHECK(tripi_kokoro_text_to_ipa(NULL, "Say /h\xc9\x99l\xcb\x88O/ now", false, &ipa, &ilen) == TRIPI_AUDIO_OK &&
          strstr(ipa, "h\xc9\x99l\xcb\x88O") != NULL,
          "Inline /.../ raw IPA passthrough preserved verbatim");
    free(ipa);

    CHECK(tripi_kokoro_text_to_ipa(NULL, "k\xcb\x88Ok\xc9\x99\xc9\xb9O", true, &ipa, &ilen) == TRIPI_AUDIO_OK &&
          strcmp(ipa, "k\xcb\x88Ok\xc9\x99\xc9\xb9O") == 0,
          "Explicit phonemes_mode=true passes raw IPA through verbatim");
    free(ipa);

    /* 6. External lexicon override file */
    char lpath[512];
    snprintf(lpath, sizeof(lpath), "%s/custom_lex.tsv", tmp_root);
    CHECK(write_text_file(lpath, "# custom override\nzorgblatt\tz\xcb\x88\xc9\x94\xc9\xb9\xc9\xa1\n"),
          "write custom lexicon override TSV");
    /* Verify loaded inside Kokoro suite below */
}

/* ============================================================================
 * Suite 3: Tiny Kokoro-82M SafeTensors (548 Keys + Voices + WAV + Streaming)
 * ============================================================================ */

static TriPiAudioError test_count_stream_cb(const float *pcm, size_t n, uint32_t sr,
                                            uint32_t chunk_idx, void *user) {
    (void)pcm; (void)sr; (void)chunk_idx;
    if (n > 0u && user) (*(uint32_t *)user)++;
    return TRIPI_AUDIO_OK;
}

static void test_kokoro_e2e(const char *tmp_root, TriPiKokoro **out_k) {
    char err[256] = {0};
    char kdir[512], lpath[512];
    snprintf(kdir, sizeof(kdir), "%s/kokoro_tiny", tmp_root);
    snprintf(lpath, sizeof(lpath), "%s/custom_lex.tsv", tmp_root);

    size_t n_tensors = 0u;
    CHECK(write_tiny_kokoro_dir(kdir, &n_tensors), "write tiny Kokoro SafeTensors directory");
    CHECK(n_tensors == 548u, "synthetic Kokoro checkpoint has EXACT 548 tensors matching #157!");

    TriPiKokoroLoadOptions lopt;
    tripi_kokoro_load_options_default(&lopt);
    lopt.n_threads = 2;
    lopt.lexicon_override = lpath;
    TriPiKokoro *k = NULL;
    TriPiAudioError rc = tripi_kokoro_load(kdir, &lopt, &k, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK && k != NULL, "load 548-tensor Kokoro SafeTensors + voices + lexicon");
    CHECK(tripi_kokoro_num_voices(k) == 2u &&
          tripi_audio_is_valid_sha256_hex(tripi_kokoro_sha256(k)),
          "Kokoro loads both [510,1,2*S] voices & SHA-256");

    /* Verify external lexicon override active on loaded model */
    char *ipa = NULL;
    size_t ilen = 0u;
    CHECK(tripi_kokoro_text_to_ipa(k, "zorgblatt", false, &ipa, &ilen) == TRIPI_AUDIO_OK &&
          strcmp(ipa, "z\xcb\x88\xc9\x94\xc9\xb9\xc9\xa1") == 0,
          "External lexicon override resolves 'zorgblatt'");
    free(ipa);

    /* Full 24 kHz WAV synthesis */
    TriPiKokoroSynthOptions sopt;
    tripi_kokoro_synth_options_default(&sopt);
    sopt.voice = "af_heart";
    sopt.speed = 1.0f;
    uint8_t *wav = NULL;
    size_t wav_len = 0u;
    rc = tripi_kokoro_synthesize_wav(k, "Hello world!", &sopt, NULL, &wav, &wav_len, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK && wav != NULL && wav_len > 44u,
          "Kokoro full forward pass (PLBERT+TextEnc+Predictor+iSTFTNet) emits 24kHz WAV");

    TriPiAudioPcmBuffer dec;
    rc = tripi_audio_wav_parse(wav, wav_len, NULL, NULL, &dec, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK && dec.sample_rate == 24000u && dec.n_samples > 0u,
          "Kokoro emitted 24kHz WAV round-trips cleanly through strict WAV parser");
    bool all_fin = true;
    for (size_t i = 0; i < dec.n_samples; i++) {
        if (!isfinite(dec.samples[i])) all_fin = false;
    }
    CHECK(all_fin, "all Kokoro synthesized samples are finite");
    tripi_audio_pcm_free(&dec);
    free(wav);

    /* Blended voice + raw IPA passthrough + speed control */
    sopt.voice = "af_heart,am_adam";
    sopt.phonemes_mode = true;
    sopt.speed = 1.5f;
    float *pcm = NULL;
    size_t n_samp = 0u;
    rc = tripi_kokoro_synthesize_pcm(k, "h\xc9\x99l\xcb\x88O", &sopt, NULL, &pcm, &n_samp, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK && pcm != NULL && n_samp > 0u,
          "Kokoro voice blending + phonemes_mode + speed=1.5 succeeds");
    free(pcm);

    /* Multi-sentence streaming synthesis (>360 chars -> >=2 streamed chunks) */
    const char *long_text =
        "The quick brown fox jumps over the lazy dog. "
        "Kokoro synthesizes natural twenty four kilohertz audio in pure C eleven. "
        "Whisper transcribes multilingual speech accurately on heterogeneous silicon. "
        "Numbers like twelve dollars and fifty cents normalize cleanly without external dependencies. "
        "This final sentence ensures multiple streamed sentence chunks are emitted cleanly.";
    uint32_t stream_chunks = 0u;
    size_t stream_total = 0u;
    sopt.voice = "af_heart";
    sopt.phonemes_mode = false;
    sopt.speed = 1.0f;
    rc = tripi_kokoro_synthesize_stream(k, long_text, &sopt, test_count_stream_cb,
                                        &stream_chunks, NULL, &stream_total, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK && stream_chunks >= 2u && stream_total > 0u,
          "Kokoro sentence-chunked streaming emits >=2 chunks for long multi-sentence text");

    /* Integration with tripi_audio.h two-stage TTS pipeline */
    TriPiAudioTtsBackend tback;
    CHECK(tripi_kokoro_make_audio_backend(k, &tback) == TRIPI_AUDIO_OK,
          "tripi_kokoro_make_audio_backend succeeds");
    const char *req_json =
        "{\"model\":\"kokoro-82m\",\"input\":\"Hello world\",\"voice\":\"af_heart\",\"response_format\":\"wav\",\"speed\":1.0}";
    TriPiTtsSpeechRequest sreq;
    rc = tripi_audio_tts_parse_speech_request(&tback.cap, req_json, strlen(req_json), &sreq, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK, "tripi_audio_tts_parse_speech_request validates Kokoro request");
    TriPiTtsResult tres;
    rc = tripi_audio_tts_run_backend(&tback, &sreq, NULL, &tres, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK && tres.sample_rate == 24000u && tres.audio_len > 44u,
          "tripi_audio_tts_run_backend runs two-stage Kokoro acoustic + iSTFTNet vocoder");
    tripi_audio_tts_result_free(&tres);
    tripi_audio_tts_request_free(&sreq);

    *out_k = k;
}

/* ============================================================================
 * Suite 4: tripi_server_routes_audio HTTP Handler E2E (socketpair + router)
 * ============================================================================ */

static char *dispatch_raw_http(const TriPiHttpRouter *router,
                               const uint8_t *req_bytes, size_t req_len,
                               size_t *out_resp_len) {
    int fds[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) return NULL;

    /* Write request on client side (requests in unit tests are < 64 KiB, fits in socket buf) */
    size_t sent = 0u;
    while (sent < req_len) {
        ssize_t w = send(fds[1], req_bytes + sent, req_len - sent, MSG_NOSIGNAL);
        if (w <= 0) break;
        sent += (size_t)w;
    }
    shutdown(fds[1], SHUT_WR);

    (void)tripi_http_dispatch_fd(router, fds[0]);
    close(fds[0]);

    size_t cap = 4096u, len = 0u;
    char *resp = (char *)malloc(cap);
    for (;;) {
        if (len + 1024u > cap) {
            cap *= 2u;
            resp = (char *)realloc(resp, cap);
        }
        ssize_t r = recv(fds[1], resp + len, cap - len - 1u, 0);
        if (r <= 0) break;
        len += (size_t)r;
    }
    close(fds[1]);
    resp[len] = '\0';
    if (out_resp_len) *out_resp_len = len;
    return resp;
}

static void test_server_routes_audio(const TriPiWhisper *w, const TriPiKokoro *k) {
    char err[256] = {0};

    /* 1. Unconfigured routes -> 503 (default) and 501 (opt-in) fail-closed */
    TriPiHttpTransport tp = { NULL, -1, 4u * 1024u * 1024u, NULL };
    TriPiHttpRouter router;
    tripi_http_router_init(&router, &tp);

    TriPiAudioRoutesConfig rcfg;
    tripi_server_audio_routes_config_default(&rcfg);
    rcfg.unconfigured_http_status = 501;
    TriPiAudioRoutesState *st = tripi_server_audio_routes_create(&rcfg, err, sizeof(err));
    CHECK(st != NULL, "create unconfigured TriPiAudioRoutesState");
    CHECK(tripi_server_audio_routes_advertised_endpoints(st) == TRIPI_AUDIO_EP_NONE,
          "unconfigured audio routes advertise 0 endpoints");
    CHECK(tripi_server_audio_routes_register(&router, st) == 0,
          "register /v1/audio/{transcriptions,translations,speech}");

    const char *req_501_sp =
        "POST /v1/audio/speech HTTP/1.1\r\nHost: localhost\r\n"
        "Content-Type: application/json\r\nContent-Length: 2\r\n\r\n{}";
    size_t rlen = 0u;
    char *resp = dispatch_raw_http(&router, (const uint8_t *)req_501_sp, strlen(req_501_sp), &rlen);
    CHECK(resp && strstr(resp, "HTTP/1.1 501 ") != NULL && strstr(resp, "\"error\"") != NULL,
          "unconfigured /v1/audio/speech returns 501 OpenAI error");
    free(resp);

    const char *req_501_tr =
        "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: localhost\r\n"
        "Content-Type: audio/wav\r\nContent-Length: 4\r\n\r\nRIFF";
    resp = dispatch_raw_http(&router, (const uint8_t *)req_501_tr, strlen(req_501_tr), &rlen);
    CHECK(resp && strstr(resp, "HTTP/1.1 501 ") != NULL,
          "unconfigured /v1/audio/transcriptions returns 501");
    free(resp);

    /* 2. Hot-attach Whisper & Kokoro backends */
    CHECK(tripi_server_audio_routes_set_whisper(st, w, NULL) == 0 &&
          tripi_server_audio_routes_set_kokoro(st, k, NULL) == 0,
          "attach Whisper & Kokoro to audio routes");
    CHECK(tripi_server_audio_routes_advertised_endpoints(st) ==
          (TRIPI_AUDIO_EP_TRANSCRIPTIONS | TRIPI_AUDIO_EP_TRANSLATIONS | TRIPI_AUDIO_EP_SPEECH),
          "configured audio routes advertise all 3 endpoints");

    /* 3. POST /v1/audio/transcriptions (multipart/form-data) */
    size_t wav_len = 0u;
    uint8_t *wav = make_sine_wav(16000u, 0.25, 440.0, &wav_len);
    const char *mp_head =
        "--tripiBnd\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-tiny\r\n"
        "--tripiBnd\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\nverbose_json\r\n"
        "--tripiBnd\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
        "Content-Type: audio/wav\r\n\r\n";
    const char *mp_tail = "\r\n--tripiBnd--\r\n";
    size_t mp_len = strlen(mp_head) + wav_len + strlen(mp_tail);
    char hdr_buf[512];
    int hlen = snprintf(hdr_buf, sizeof(hdr_buf),
                        "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: localhost\r\n"
                        "Content-Type: multipart/form-data; boundary=tripiBnd\r\n"
                        "Content-Length: %zu\r\n\r\n", mp_len);
    uint8_t *full_req = (uint8_t *)malloc((size_t)hlen + mp_len);
    memcpy(full_req, hdr_buf, (size_t)hlen);
    memcpy(full_req + hlen, mp_head, strlen(mp_head));
    memcpy(full_req + hlen + strlen(mp_head), wav, wav_len);
    memcpy(full_req + hlen + strlen(mp_head) + wav_len, mp_tail, strlen(mp_tail));

    resp = dispatch_raw_http(&router, full_req, (size_t)hlen + mp_len, &rlen);
    CHECK(resp && strstr(resp, "HTTP/1.1 200 OK") != NULL &&
          strstr(resp, "\"task\":\"transcribe\"") != NULL &&
          strstr(resp, "\"text\":\"Hello world!\"") != NULL,
          "POST /v1/audio/transcriptions multipart verbose_json returns 200 & 'Hello world!'");
    free(resp);

    /* 4. POST /v1/audio/translations (raw audio/wav with query param) */
    hlen = snprintf(hdr_buf, sizeof(hdr_buf),
                    "POST /v1/audio/translations?response_format=verbose_json HTTP/1.1\r\nHost: localhost\r\n"
                    "Content-Type: audio/wav\r\nContent-Length: %zu\r\n\r\n", wav_len);
    uint8_t *tr_req = (uint8_t *)malloc((size_t)hlen + wav_len);
    memcpy(tr_req, hdr_buf, (size_t)hlen);
    memcpy(tr_req + hlen, wav, wav_len);
    resp = dispatch_raw_http(&router, tr_req, (size_t)hlen + wav_len, &rlen);
    CHECK(resp && strstr(resp, "HTTP/1.1 200 OK") != NULL &&
          strstr(resp, "\"task\":\"translate\"") != NULL,
          "POST /v1/audio/translations returns 200 & task=translate");
    free(resp);
    free(tr_req);
    free(full_req);
    free(wav);

    /* 5. POST /v1/audio/speech (buffered WAV + chunked streaming PCM) */
    const char *sp_body =
        "{\"model\":\"kokoro-82m\",\"input\":\"Hello world!\",\"voice\":\"af_heart\",\"response_format\":\"wav\"}";
    hlen = snprintf(hdr_buf, sizeof(hdr_buf),
                    "POST /v1/audio/speech HTTP/1.1\r\nHost: localhost\r\n"
                    "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                    strlen(sp_body), sp_body);
    resp = dispatch_raw_http(&router, (const uint8_t *)hdr_buf, (size_t)hlen, &rlen);
    const char *body_sep = resp ? strstr(resp, "\r\n\r\n") : NULL;
    CHECK(resp && body_sep && strstr(resp, "HTTP/1.1 200 OK") != NULL &&
          strstr(resp, "Content-Type: audio/wav") != NULL &&
          (rlen - (size_t)(body_sep + 4 - resp)) > 44u &&
          memcmp(body_sep + 4, "RIFF", 4u) == 0,
          "POST /v1/audio/speech buffered WAV returns 200 valid RIFF/WAVE");
    free(resp);

    const char *sp_strm =
        "{\"model\":\"kokoro-82m\",\"input\":\"Hello world.\",\"voice\":\"af_heart\","
        "\"response_format\":\"pcm\",\"stream\":true}";
    hlen = snprintf(hdr_buf, sizeof(hdr_buf),
                    "POST /v1/audio/speech HTTP/1.1\r\nHost: localhost\r\n"
                    "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                    strlen(sp_strm), sp_strm);
    resp = dispatch_raw_http(&router, (const uint8_t *)hdr_buf, (size_t)hlen, &rlen);
    CHECK(resp && strstr(resp, "HTTP/1.1 200 OK") != NULL &&
          strstr(resp, "Content-Type: audio/pcm") != NULL &&
          strstr(resp, "Transfer-Encoding: chunked") != NULL &&
          rlen >= 7u && memcmp(resp + rlen - 7u, "\r\n0\r\n\r\n", 7u) == 0,
          "POST /v1/audio/speech stream=true returns 200 Transfer-Encoding: chunked PCM");
    free(resp);

    /* 6. Validation errors (400 Bad Request) */
    const char *bad_sp = "{\"model\":\"kokoro-82m\",\"input\":\"Hi\",\"unknown_key\":1}";
    hlen = snprintf(hdr_buf, sizeof(hdr_buf),
                    "POST /v1/audio/speech HTTP/1.1\r\nHost: localhost\r\n"
                    "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                    strlen(bad_sp), bad_sp);
    resp = dispatch_raw_http(&router, (const uint8_t *)hdr_buf, (size_t)hlen, &rlen);
    CHECK(resp && strstr(resp, "HTTP/1.1 400 Bad Request") != NULL,
          "POST /v1/audio/speech rejects unknown JSON key with 400");
    free(resp);

    tripi_server_audio_routes_destroy(st);
}

/* ============================================================================
 * Suite 5: Multi-Thread Concurrent Inference TSan Stress Test
 * ============================================================================ */

typedef struct {
    const TriPiWhisper *w;
    const TriPiKokoro  *k;
    const uint8_t      *wav;
    size_t              wav_len;
    int                 tid;
} TsanWorkerArg;

static void *tsan_worker(void *arg) {
    TsanWorkerArg *a = (TsanWorkerArg *)arg;
    char err[128] = {0};
    for (int iter = 0; iter < 2; iter++) {
        TriPiWhisperDecodeOptions dopt;
        tripi_whisper_decode_options_default(&dopt);
        TriPiAsrResult ares;
        TriPiAudioError rc = tripi_whisper_transcribe_wav(a->w, a->wav, a->wav_len, &dopt, NULL, &ares, err, sizeof(err));
        CHECK(rc == TRIPI_AUDIO_OK && ares.text && strcmp(ares.text, "Hello world!") == 0,
              "concurrent Whisper thread decodes cleanly");
        tripi_audio_asr_result_free(&ares);

        TriPiKokoroSynthOptions sopt;
        tripi_kokoro_synth_options_default(&sopt);
        sopt.voice = (a->tid & 1) ? "am_adam" : "af_heart";
        float *pcm = NULL;
        size_t ns = 0u;
        rc = tripi_kokoro_synthesize_pcm(a->k, "Hello world", &sopt, NULL, &pcm, &ns, err, sizeof(err));
        CHECK(rc == TRIPI_AUDIO_OK && pcm != NULL && ns > 0u,
              "concurrent Kokoro thread synthesizes cleanly");
        free(pcm);
    }
    return NULL;
}

static void test_concurrent_tsan(const TriPiWhisper *w, const TriPiKokoro *k) {
    size_t wav_len = 0u;
    uint8_t *wav = make_sine_wav(16000u, 0.25, 440.0, &wav_len);
    pthread_t th[4];
    TsanWorkerArg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].w = w; args[i].k = k; args[i].wav = wav; args[i].wav_len = wav_len; args[i].tid = i;
        CHECK(pthread_create(&th[i], NULL, tsan_worker, &args[i]) == 0, "spawn TSan audio worker");
    }
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
    free(wav);
}

/* ============================================================================
 * Suite 6: Codex Review S5-F1 / S5-F2 / S5-F7 / S5-F8 / S5-F9 Targeted Tests
 * ============================================================================ */

static void test_codex_s5_audio_fixes(const char *tmp_root, const TriPiWhisper *w_base, const TriPiKokoro *k) {
    char err[256] = {0};

    /* 1. S5-F1: tripi_kokoro_ipa_to_tokens reports TRIPI_AUDIO_ERR_BUFFER_LIMIT
     *    instead of silently truncating past max_ids, and synthesize_stream splits
     *    expanded IPA > max_toks cleanly without dropping trailing speech. */
    {
        int32_t small_ids[4];
        size_t n_small = 0u;
        TriPiAudioError trc = tripi_kokoro_ipa_to_tokens(
            NULL, "h\xc9\x99l\xcb\x88O w\xcb\x88\xc9\x9c\xc9\xb9ld!", small_ids, 4u, &n_small);
        CHECK(trc == TRIPI_AUDIO_ERR_BUFFER_LIMIT && n_small == 4u,
              "S5-F1: tripi_kokoro_ipa_to_tokens detects unconsumed IPA past max_ids");

        /* Short raw string (<360 bytes) whose number expansion exceeds tiny Kokoro's max_toks=62 */
        const char *num_heavy = "123456789 987654321 456789123 789123456";
        char *exp_ipa = NULL;
        size_t exp_ipa_len = 0u;
        CHECK(tripi_kokoro_text_to_ipa(k, num_heavy, false, &exp_ipa, &exp_ipa_len) == TRIPI_AUDIO_OK &&
              exp_ipa_len > 100u,
              "S5-F1: short numeric text expands to long IPA exceeding single-chunk token cap");
        free(exp_ipa);

        TriPiKokoroSynthOptions sopt;
        tripi_kokoro_synth_options_default(&sopt);
        sopt.voice = "af_heart";
        uint32_t chunks = 0u;
        size_t total_samp = 0u;
        TriPiAudioError src = tripi_kokoro_synthesize_stream(
            k, num_heavy, &sopt, test_count_stream_cb, &chunks, NULL, &total_samp, err, sizeof(err));
        CHECK(src == TRIPI_AUDIO_OK && chunks >= 2u && total_samp > 0u,
              "S5-F1: synthesize_stream splits expanded IPA > max_toks into multiple chunks");

        /* Compare single-chunk prefix vs full string to confirm trailing speech is synthesized */
        uint32_t chunks_one = 0u;
        size_t samp_one = 0u;
        src = tripi_kokoro_synthesize_stream(
            k, "123456789", &sopt, test_count_stream_cb, &chunks_one, NULL, &samp_one, err, sizeof(err));
        CHECK(src == TRIPI_AUDIO_OK && total_samp > samp_one * 2u,
              "S5-F1: trailing speech past max_toks cap is synthesized rather than dropped");
    }

    /* 2. S5-F7: kk_find_sentence_split backtracks over UTF-8 continuation bytes
     *    on hard split so multi-byte IPA code points at byte 360 are never bisected. */
    {
        /* 'h' (1B) + 220 * "ə" (0xC9 0x99, 2B each) = 441 bytes; byte 360 is 0x99 (continuation)! */
        char ipa_u8[512];
        size_t p = 0u;
        ipa_u8[p++] = 'h';
        for (int i = 0; i < 220; i++) {
            ipa_u8[p++] = (char)0xC9;
            ipa_u8[p++] = (char)0x99;
        }
        ipa_u8[p] = '\0';

        TriPiKokoroSynthOptions sopt;
        tripi_kokoro_synth_options_default(&sopt);
        sopt.voice = "af_heart";
        sopt.phonemes_mode = true;
        uint32_t u8_chunks = 0u;
        size_t u8_samples = 0u;
        TriPiAudioError urc = tripi_kokoro_synthesize_stream(
            k, ipa_u8, &sopt, test_count_stream_cb, &u8_chunks, NULL, &u8_samples, err, sizeof(err));
        CHECK(urc == TRIPI_AUDIO_OK && u8_chunks >= 4u && u8_samples > 0u,
              "S5-F7: hard split at byte 360 cleanly splits multi-byte UTF-8 IPA without bisecting");
    }

    /* 3. S5-F2: Whisper opt->prompt conditioning prepends bounded sot_prev_id + prompt tokens */
    {
        char pdir[512];
        snprintf(pdir, sizeof(pdir), "%s/whisper_prompt_cond", tmp_root);
        CHECK(write_tiny_whisper_hf_dir(pdir, 0, 80u, 24u, 1u, 1u, 2u, 48u, 20u, 32u, false),
              "S5-F2: write tiny D=24 prompt-conditioning Whisper checkpoint");
        TriPiWhisper *wp = NULL;
        CHECK(tripi_whisper_load(pdir, NULL, &wp, err, sizeof(err)) == TRIPI_AUDIO_OK && wp != NULL,
              "S5-F2: load prompt-conditioning Whisper checkpoint");

        size_t wav_len = 0u;
        uint8_t *wav = make_sine_wav(16000u, 0.25, 440.0, &wav_len);

        TriPiWhisperDecodeOptions dopt;
        tripi_whisper_decode_options_default(&dopt);
        TriPiAsrResult res;
        CHECK(tripi_whisper_transcribe_wav(wp, wav, wav_len, &dopt, NULL, &res, err, sizeof(err)) == TRIPI_AUDIO_OK &&
              res.text && strcmp(res.text, "Hello world!") == 0,
              "S5-F2: unprompted decode produces baseline 'Hello world!'");
        tripi_audio_asr_result_free(&res);

        /* Prompt "Hello world!" -> [sot_prev, 0, 1, 3, SOT, en, transcribe, notimestamps] -> pos 7 -> "test!" */
        dopt.prompt = "Hello world!";
        CHECK(tripi_whisper_transcribe_wav(wp, wav, wav_len, &dopt, NULL, &res, err, sizeof(err)) == TRIPI_AUDIO_OK &&
              res.text && strcmp(res.text, "test!") == 0,
              "S5-F2: opt->prompt tokenizes and prepends sot_prev + prompt tokens before SOT");
        tripi_audio_asr_result_free(&res);

        /* Oversized prompt (> max_target_positions/2 = 16 tokens) stays strictly bounded */
        char long_prompt[1024];
        long_prompt[0] = '\0';
        for (int i = 0; i < 40; i++) strncat(long_prompt, "Hello world! ", sizeof(long_prompt) - strlen(long_prompt) - 1u);
        dopt.prompt = long_prompt;
        CHECK(tripi_whisper_transcribe_wav(wp, wav, wav_len, &dopt, NULL, &res, err, sizeof(err)) == TRIPI_AUDIO_OK,
              "S5-F2: oversized opt->prompt safely bounded to <= max_target_positions / 2");
        tripi_audio_asr_result_free(&res);

        /* Verify HTTP route honors prompt via both multipart and raw audio/wav query param */
        TriPiHttpTransport tp = { NULL, -1, 4u * 1024u * 1024u, NULL };
        TriPiHttpRouter router;
        tripi_http_router_init(&router, &tp);
        TriPiAudioRoutesState *st = tripi_server_audio_routes_create(NULL, err, sizeof(err));
        CHECK(st && tripi_server_audio_routes_set_whisper(st, wp, NULL) == 0 &&
              tripi_server_audio_routes_register(&router, st) == 0,
              "S5-F2: mount prompt-conditioning Whisper on HTTP audio routes");

        char hdr_buf[512];
        int hlen = snprintf(hdr_buf, sizeof(hdr_buf),
                            "POST /v1/audio/transcriptions?prompt=Hello+world%%21 HTTP/1.1\r\n"
                            "Host: localhost\r\nContent-Type: audio/wav\r\nContent-Length: %zu\r\n\r\n",
                            wav_len);
        uint8_t *raw_req = (uint8_t *)malloc((size_t)hlen + wav_len);
        memcpy(raw_req, hdr_buf, (size_t)hlen);
        memcpy(raw_req + hlen, wav, wav_len);
        size_t rlen = 0u;
        char *resp = dispatch_raw_http(&router, raw_req, (size_t)hlen + wav_len, &rlen);
        CHECK(resp && strstr(resp, "HTTP/1.1 200 OK") != NULL &&
              strstr(resp, "\"text\":\"test!\"") != NULL,
              "S5-F2: HTTP /v1/audio/transcriptions honors prompt conditioning end-to-end");
        free(resp);
        free(raw_req);
        tripi_server_audio_routes_destroy(st);
        free(wav);
        tripi_whisper_free(wp);
    }

    /* 4. S5-F8: RFC 2046 multipart boundary framing skips embedded false boundary bytes in binary WAV */
    {
        TriPiHttpTransport tp = { NULL, -1, 4u * 1024u * 1024u, NULL };
        TriPiHttpRouter router;
        tripi_http_router_init(&router, &tp);
        TriPiAudioRoutesState *st = tripi_server_audio_routes_create(NULL, err, sizeof(err));
        CHECK(st && tripi_server_audio_routes_set_whisper(st, w_base, NULL) == 0 &&
              tripi_server_audio_routes_register(&router, st) == 0,
              "S5-F8: mount Whisper on audio routes for multipart framing test");

        size_t wav_len = 0u;
        uint8_t *wav = make_sine_wav(16000u, 0.25, 440.0, &wav_len);
        /* Inject embedded false delimiter patterns directly into PCM payload bytes! */
        const char *poison = "--tripiBnd\r\n--tripiBndXYZ\r\n--tripiBnd--BAD";
        size_t plen = strlen(poison);
        CHECK(wav && wav_len > 120u + plen, "S5-F8: WAV large enough to embed false boundary bytes");
        memcpy(wav + 100u, poison, plen);

        const char *mp_pre  = "preamble --tripiBndFAKE\r\n";
        const char *mp_head =
            "--tripiBnd   \r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
            "Content-Type: audio/wav\r\n\r\n";
        const char *mp_tail = "\r\n--tripiBnd--\r\n";
        size_t mp_len = strlen(mp_pre) + strlen(mp_head) + wav_len + strlen(mp_tail);
        char hdr_buf[512];
        int hlen = snprintf(hdr_buf, sizeof(hdr_buf),
                            "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: localhost\r\n"
                            "Content-Type: multipart/form-data; boundary=tripiBnd\r\n"
                            "Content-Length: %zu\r\n\r\n", mp_len);
        uint8_t *req = (uint8_t *)malloc((size_t)hlen + mp_len);
        size_t off = 0u;
        memcpy(req + off, hdr_buf, (size_t)hlen); off += (size_t)hlen;
        memcpy(req + off, mp_pre,  strlen(mp_pre)); off += strlen(mp_pre);
        memcpy(req + off, mp_head, strlen(mp_head)); off += strlen(mp_head);
        memcpy(req + off, wav,     wav_len); off += wav_len;
        memcpy(req + off, mp_tail, strlen(mp_tail)); off += strlen(mp_tail);

        size_t rlen = 0u;
        char *resp = dispatch_raw_http(&router, req, off, &rlen);
        CHECK(resp && strstr(resp, "HTTP/1.1 200 OK") != NULL &&
              strstr(resp, "\"text\":\"Hello world!\"") != NULL,
              "S5-F8: multipart parser skips embedded false boundary bytes in binary WAV payload");
        free(resp);
        free(req);

        /* Missing closing boundary must be rejected with 400 Bad Request */
        const char *mp_unclosed =
            "--tripiBnd\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\n";
        const char *mp_no_close = "\r\n--tripiBnd\r\n";
        size_t bad_len = strlen(mp_unclosed) + wav_len + strlen(mp_no_close);
        hlen = snprintf(hdr_buf, sizeof(hdr_buf),
                        "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: localhost\r\n"
                        "Content-Type: multipart/form-data; boundary=tripiBnd\r\n"
                        "Content-Length: %zu\r\n\r\n", bad_len);
        req = (uint8_t *)malloc((size_t)hlen + bad_len);
        off = 0u;
        memcpy(req + off, hdr_buf, (size_t)hlen); off += (size_t)hlen;
        memcpy(req + off, mp_unclosed, strlen(mp_unclosed)); off += strlen(mp_unclosed);
        memcpy(req + off, wav, wav_len); off += wav_len;
        memcpy(req + off, mp_no_close, strlen(mp_no_close)); off += strlen(mp_no_close);
        resp = dispatch_raw_http(&router, req, off, &rlen);
        CHECK(resp && strstr(resp, "HTTP/1.1 400 Bad Request") != NULL,
              "S5-F8: multipart payload missing closing boundary rejected with 400");
        free(resp);
        free(req);
        free(wav);
        tripi_server_audio_routes_destroy(st);
    }

    /* 5. S5-F9: Streaming /v1/audio/speech enforces max_output_bytes strictly even when
     *    bytes_sent == max_output_bytes (rem == 0 must NEVER reset to default cap). */
    {
        /* Measure exact PCM byte length of chunk 0 ("Hello world.") */
        TriPiKokoroSynthOptions sopt;
        tripi_kokoro_synth_options_default(&sopt);
        sopt.voice = "af_heart";
        float *c0_pcm = NULL;
        size_t c0_samp = 0u;
        CHECK(tripi_kokoro_synthesize_pcm(k, "Hello world.", &sopt, NULL, &c0_pcm, &c0_samp, err, sizeof(err)) == TRIPI_AUDIO_OK &&
              c0_samp > 0u,
              "S5-F9: measure exact chunk 0 PCM size");
        free(c0_pcm);
        size_t chunk0_bytes = c0_samp * 2u;

        TriPiTtsCapability tight_cap;
        CHECK(tripi_kokoro_fill_capability(k, &tight_cap) == TRIPI_AUDIO_OK,
              "S5-F9: fill Kokoro capability");

        /* Subtest A: max_output_bytes < chunk0_bytes -> rejected BEFORE committing HTTP 200 headers */
        TriPiHttpTransport tp = { NULL, -1, 4u * 1024u * 1024u, NULL };
        TriPiHttpRouter router;
        tripi_http_router_init(&router, &tp);
        TriPiAudioRoutesState *st = tripi_server_audio_routes_create(NULL, err, sizeof(err));
        tight_cap.max_output_bytes = chunk0_bytes / 2u;
        CHECK(st && tripi_server_audio_routes_set_kokoro(st, k, &tight_cap) == 0 &&
              tripi_server_audio_routes_register(&router, st) == 0,
              "S5-F9: mount Kokoro with tight chunk-0 output cap");

        const char *sp_body =
            "{\"model\":\"kokoro-82m\",\"input\":\"Hello world.\",\"voice\":\"af_heart\","
            "\"response_format\":\"pcm\",\"stream\":true}";
        char hdr_buf[1024];
        int hlen = snprintf(hdr_buf, sizeof(hdr_buf),
                            "POST /v1/audio/speech HTTP/1.1\r\nHost: localhost\r\n"
                            "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                            strlen(sp_body), sp_body);
        size_t rlen = 0u;
        char *resp = dispatch_raw_http(&router, (const uint8_t *)hdr_buf, (size_t)hlen, &rlen);
        CHECK(resp && strstr(resp, "HTTP/1.1 200 OK") == NULL && strstr(resp, "\"error\"") != NULL,
              "S5-F9: chunk 0 exceeding max_output_bytes rejected before HTTP 200 stream headers");
        free(resp);

        /* Subtest B: max_output_bytes == chunk0_bytes -> chunk 0 exhausts exact cap (rem == 0),
         *            chunk 1 MUST abort with TRIPI_AUDIO_ERR_BUFFER_LIMIT (no final 0\r\n\r\n)! */
        tight_cap.max_output_bytes = chunk0_bytes;
        CHECK(tripi_server_audio_routes_set_kokoro(st, k, &tight_cap) == 0,
              "S5-F9: update Kokoro cap to exact chunk-0 byte size");

        /* Input > 360 chars with first sentence "Hello world." so chunk 0 == chunk0_bytes
         * and chunk 1 attempts to stream additional samples when bytes_sent == max_output_bytes! */
        const char *two_chunk_body =
            "{\"model\":\"kokoro-82m\",\"input\":"
            "\"Hello world. "
            "The quick brown fox jumps over the lazy dog again and again to ensure we cross "
            "the sentence chunk boundary cleanly in pure C eleven. "
            "Kokoro synthesizes natural twenty four kilohertz audio in pure C eleven. "
            "Whisper transcribes multilingual speech accurately on heterogeneous silicon. "
            "Numbers normalize cleanly without external dependencies. "
            "This extra sentence forces a second chunk.\","
            "\"voice\":\"af_heart\",\"response_format\":\"pcm\",\"stream\":true}";
        hlen = snprintf(hdr_buf, sizeof(hdr_buf),
                        "POST /v1/audio/speech HTTP/1.1\r\nHost: localhost\r\n"
                        "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                        strlen(two_chunk_body), two_chunk_body);
        resp = dispatch_raw_http(&router, (const uint8_t *)hdr_buf, (size_t)hlen, &rlen);
        bool has_clean_eof = (resp && rlen >= 7u && memcmp(resp + rlen - 7u, "\r\n0\r\n\r\n", 7u) == 0);
        CHECK(resp && !has_clean_eof,
              "S5-F9: chunk 1 after bytes_sent == max_output_bytes aborts stream instead of resetting cap");
        free(resp);
        tripi_server_audio_routes_destroy(st);
    }
}

/* ============================================================================
 * M1 + B-E2 (Whisper GGUF & SafeTensors Overflow/Cap Guards)
 * M4 + B-E3 (Kokoro BiLSTM, Conv1d Orientation/Bias/weight_g, Config & Voice)
 * ============================================================================ */

static bool write_overflow_whisper_gguf(const char *path, int case_id) {
    const uint32_t D = 16u, M = 80u, V = 32u, MS = 16u, MT = 16u;
    float *emb = NULL, *dpos = NULL;
    build_tiny_whisper_weights(&emb, &dpos, V, D, MT, false);

    StBuilder sb;
    memset(&sb, 0, sizeof(sb));
    uint64_t s2[2], s3[3];
    s3[0] = 3u; s3[1] = M; s3[2] = D;
    stb_add_const(&sb, "encoder.conv1.weight", 0, 3, s3, 0.0f);
    s2[0] = D; s2[1] = MS;
    stb_add_const(&sb, "encoder.positional_embedding", 0, 2, s2, 0.0f);
    s2[0] = D; s2[1] = V;
    stb_add(&sb, "decoder.token_embedding.weight", 0, 2, s2, emb);
    s2[0] = D; s2[1] = MT;
    stb_add(&sb, "decoder.positional_embedding", 0, 2, s2, dpos);

    FILE *fp = fopen(path, "wb");
    if (!fp) { stb_free(&sb); free(emb); free(dpos); return false; }
    fwrite("GGUF", 1u, 4u, fp);
    gg_wr_u32(fp, 3u);
    gg_wr_u64(fp, (uint64_t)sb.len);
    gg_wr_u64(fp, 10u);

    uint32_t kv_d = D, kv_m = M, kv_s = MS, kv_t = MT;
    if (case_id == 0) kv_d = 0x40000001u; /* overflows d_model * 4u AND > WH_MAX_D_MODEL */
    if (case_id == 1) kv_d = 70000u;      /* exceeds WH_MAX_D_MODEL */
    if (case_id == 2) kv_m = 50000u;      /* exceeds WH_MAX_N_MELS */
    if (case_id == 3) kv_s = 100000u;     /* exceeds WH_MAX_SRC_POS */
    if (case_id == 4) kv_t = 100000u;     /* exceeds WH_MAX_TGT_POS */

    gg_wr_kv_str(fp, "general.architecture", "whisper");
    gg_wr_kv_u32(fp, "whisper.n_audio_state", kv_d);
    gg_wr_kv_u32(fp, "whisper.n_audio_head",  2u);
    gg_wr_kv_u32(fp, "whisper.n_audio_layer", 1u);
    gg_wr_kv_u32(fp, "whisper.n_text_head",   2u);
    gg_wr_kv_u32(fp, "whisper.n_text_layer",  1u);
    gg_wr_kv_u32(fp, "whisper.n_mels",        kv_m);
    gg_wr_kv_u32(fp, "whisper.n_vocab",       V);
    gg_wr_kv_u32(fp, "whisper.n_audio_ctx",   kv_s);
    gg_wr_kv_u32(fp, "whisper.n_text_ctx",    kv_t);

    uint64_t off = 0u;
    for (size_t i = 0; i < sb.len; i++) {
        const StBuildTensor *t = &sb.items[i];
        gg_wr_str(fp, t->name);
        gg_wr_u32(fp, (uint32_t)t->ndims);
        for (int d = 0; d < t->ndims; d++) gg_wr_u64(fp, t->dims[d]);
        gg_wr_u32(fp, 0u);
        gg_wr_u64(fp, off);
        off += (uint64_t)((t->nbytes + 31u) & ~(size_t)31u);
    }
    long cur = ftell(fp);
    size_t pad = (32u - ((size_t)cur & 31u)) & 31u;
    uint8_t zeros[32] = {0};
    if (pad > 0u) fwrite(zeros, 1u, pad, fp);
    for (size_t i = 0; i < sb.len; i++) {
        const StBuildTensor *t = &sb.items[i];
        fwrite(t->bytes, 1u, t->nbytes, fp);
        size_t tpad = (32u - (t->nbytes & 31u)) & 31u;
        if (tpad > 0u) fwrite(zeros, 1u, tpad, fp);
    }
    fclose(fp);
    stb_free(&sb);
    free(emb);
    free(dpos);
    return true;
}

static void test_m1_whisper_overflow_and_bounds(const char *tmp_root) {
    /* 1. GGUF overflow & architectural cap negative tests */
    for (int c = 0; c < 5; c++) {
        char gpath[512];
        snprintf(gpath, sizeof(gpath), "%s/whisper_m1_ovf_%d.gguf", tmp_root, c);
        CHECK(write_overflow_whisper_gguf(gpath, c), "M1: write Whisper GGUF overflow fixture");
        TriPiWhisper *w = NULL;
        char err[256] = {0};
        TriPiAudioError rc = tripi_whisper_load(gpath, NULL, &w, err, sizeof(err));
        CHECK(rc == TRIPI_AUDIO_ERR_INVALID_ARG && w == NULL,
              "M1: Whisper GGUF oversized/overflowing dim rejected cleanly");
        tripi_whisper_free(w);
    }

    /* 2. B-E2: SafeTensors config.json overflow & architectural cap negative tests */
    static const char *const k_bad_st_cfgs[] = {
        /* d_model * 4u 32-bit wrap */
        "{\"model_type\":\"whisper\",\"d_model\":1073741825,\"encoder_layers\":1,\"decoder_layers\":1,"
        "\"encoder_attention_heads\":1,\"decoder_attention_heads\":1,\"num_mel_bins\":80,\"vocab_size\":32}",
        /* d_model > WH_MAX_D_MODEL */
        "{\"model_type\":\"whisper\",\"d_model\":70000,\"encoder_layers\":1,\"decoder_layers\":1,"
        "\"encoder_attention_heads\":2,\"decoder_attention_heads\":2,\"num_mel_bins\":80,\"vocab_size\":32}",
        /* negative d_model */
        "{\"model_type\":\"whisper\",\"d_model\":-16,\"encoder_layers\":1,\"decoder_layers\":1,"
        "\"encoder_attention_heads\":2,\"decoder_attention_heads\":2,\"num_mel_bins\":80,\"vocab_size\":32}",
        /* huge num_mel_bins */
        "{\"model_type\":\"whisper\",\"d_model\":16,\"encoder_layers\":1,\"decoder_layers\":1,"
        "\"encoder_attention_heads\":2,\"decoder_attention_heads\":2,\"num_mel_bins\":100000,\"vocab_size\":32}",
        /* huge max_source_positions */
        "{\"model_type\":\"whisper\",\"d_model\":16,\"encoder_layers\":1,\"decoder_layers\":1,"
        "\"encoder_attention_heads\":2,\"decoder_attention_heads\":2,\"max_source_positions\":200000,\"vocab_size\":32}",
        /* 64-bit narrowing wrap on encoder_ffn_dim (4294967360 -> 64 if unchecked!) */
        "{\"model_type\":\"whisper\",\"d_model\":16,\"encoder_layers\":1,\"decoder_layers\":1,"
        "\"encoder_attention_heads\":2,\"decoder_attention_heads\":2,\"encoder_ffn_dim\":4294967360,\"vocab_size\":32}"
    };
    char st_dir[512], cfg_p[600];
    snprintf(st_dir, sizeof(st_dir), "%s/whisper_be2_st", tmp_root);
    CHECK(write_tiny_whisper_hf_dir(st_dir, 0, 80u, 16u, 1u, 1u, 2u, 64u, 16u, 16u, false),
          "B-E2: create base Whisper SafeTensors fixture");
    snprintf(cfg_p, sizeof(cfg_p), "%s/config.json", st_dir);
    for (size_t i = 0; i < sizeof(k_bad_st_cfgs) / sizeof(k_bad_st_cfgs[0]); i++) {
        CHECK(write_text_file(cfg_p, k_bad_st_cfgs[i]), "B-E2: write malicious config.json");
        TriPiWhisper *w = NULL;
        char err[256] = {0};
        TriPiAudioError rc = tripi_whisper_load(st_dir, NULL, &w, err, sizeof(err));
        CHECK(rc == TRIPI_AUDIO_ERR_INVALID_ARG && w == NULL,
              "B-E2: Whisper SafeTensors malformed/overflowing config.json rejected");
        tripi_whisper_free(w);
    }
}

/* Helper to build a synthetic Kokoro checkpoint with one targeted corruption mode:
 *   mode 0: BiLSTM forward weight_hh_l0 gate count mismatch (dims[0] != 4*H)
 *   mode 1: BiLSTM reverse weight_ih_l0_reverse wrong shape
 *   mode 2: BiLSTM reverse weight_hh_l0_reverse 1D rank (invalid rank)
 *   mode 3: BiLSTM predictor.lstm wrong input dim (I != H + S)
 *   mode 4: Conv1d wrong .bias element count
 *   mode 5: ConvTranspose1d wrong channel orientation (swapped d0/d1)
 *   mode 6: B-E3 unsupported weight_g shape [1,1,k] (must fail, never silently keep unfused weight_v)
 */
static bool write_corrupt_kokoro_dir(const char *dir, int mode) {
    mkdir(dir, 0700);
    const uint32_t NT = 178u, PE = 8u, PH = 8u, PI = 16u, MP = 64u;
    const uint32_t H = 8u, S = 4u, EC = 16u, AC = 4u, UP0 = 8u;
    const uint32_t NFFT = 8u, HOP = 2u;

    char cfg_json[1024];
    snprintf(cfg_json, sizeof(cfg_json),
             "{\"n_token\":%u,\"hidden_dim\":%u,\"style_dim\":%u,\"n_layer\":3,\"max_dur\":4,"
             "\"text_encoder_kernel_size\":5,\"n_mels\":16,"
             "\"plbert\":{\"hidden_size\":%u,\"num_attention_heads\":2,\"intermediate_size\":%u,"
             "\"max_position_embeddings\":%u,\"num_hidden_layers\":2},"
             "\"istftnet\":{\"upsample_initial_channel\":%u,\"upsample_rates\":[4,2],"
             "\"upsample_kernel_sizes\":[8,4],\"gen_istft_n_fft\":%u,\"gen_istft_hop_size\":%u,"
             "\"resblock_kernel_sizes\":[3,5,7],"
             "\"resblock_dilation_sizes\":[[1,3,5],[1,3,5],[1,3,5]]}}",
             NT, H, S, PH, PI, MP, UP0, NFFT, HOP);
    char p[640];
    snprintf(p, sizeof(p), "%.512s/config.json", dir);
    if (!write_text_file(p, cfg_json)) return false;

    StBuilder sb;
    memset(&sb, 0, sizeof(sb));
    uint64_t s1[1], s2[2], s3[3];

    s2[0] = NT; s2[1] = PE; stb_add_pattern(&sb, "bert.embeddings.word_embeddings.weight", 0, 2, s2, 0.1f, 1u);
    s2[0] = MP; s2[1] = PE; stb_add_pattern(&sb, "bert.embeddings.position_embeddings.weight", 0, 2, s2, 0.05f, 2u);
    s2[0] = 2;  s2[1] = PE; stb_add_const(&sb, "bert.embeddings.token_type_embeddings.weight", 0, 2, s2, 0.0f);
    s1[0] = PE; stb_add_const(&sb, "bert.embeddings.LayerNorm.weight", 0, 1, s1, 1.0f);
    stb_add_const(&sb, "bert.embeddings.LayerNorm.bias", 0, 1, s1, 0.0f);
    add_linear(&sb, "bert.encoder.embedding_hidden_mapping_in", PH, PE, 3u);
    const char *ap = "bert.encoder.albert_layer_groups.0.albert_layers.0";
    char k[256];
    snprintf(k, sizeof(k), "%s.attention.query", ap); add_linear(&sb, k, PH, PH, 4u);
    snprintf(k, sizeof(k), "%s.attention.key", ap);   add_linear(&sb, k, PH, PH, 5u);
    snprintf(k, sizeof(k), "%s.attention.value", ap); add_linear(&sb, k, PH, PH, 6u);
    snprintf(k, sizeof(k), "%s.attention.dense", ap); add_linear(&sb, k, PH, PH, 7u);
    s1[0] = PH;
    snprintf(k, sizeof(k), "%s.attention.LayerNorm.weight", ap); stb_add_const(&sb, k, 0, 1, s1, 1.0f);
    snprintf(k, sizeof(k), "%s.attention.LayerNorm.bias", ap);   stb_add_const(&sb, k, 0, 1, s1, 0.0f);
    snprintf(k, sizeof(k), "%s.ffn", ap);        add_linear(&sb, k, PI, PH, 8u);
    snprintf(k, sizeof(k), "%s.ffn_output", ap); add_linear(&sb, k, PH, PI, 9u);
    snprintf(k, sizeof(k), "%s.full_layer_layer_norm.weight", ap); stb_add_const(&sb, k, 0, 1, s1, 1.0f);
    snprintf(k, sizeof(k), "%s.full_layer_layer_norm.bias", ap);   stb_add_const(&sb, k, 0, 1, s1, 0.0f);
    add_linear(&sb, "bert_encoder", H, PH, 11u);

    s2[0] = NT; s2[1] = H; stb_add_pattern(&sb, "text_encoder.embedding.weight", 0, 2, s2, 0.1f, 12u);
    for (int i = 0; i < 3; i++) {
        snprintf(k, sizeof(k), "text_encoder.cnn.%d.0", i);
        if (i == 0 && mode == 4) {
            /* Conv1d with wrong bias count (H + 2 instead of H) */
            add_wn_conv(&sb, k, H, H, 5, false, 20u);
            s1[0] = H + 2u;
            stb_add_const(&sb, "text_encoder.cnn.0.0.bias", 0, 1, s1, 0.0f);
        } else if (i == 0 && mode == 6) {
            /* B-E3: unsupported weight_g shape [1, 1, 5] */
            uint64_t shg_bad[3] = { 1, 1, 5 };
            uint64_t shv[3] = { H, H, 5 };
            s1[0] = H;
            stb_add_const(&sb, "text_encoder.cnn.0.0.weight_g", 0, 3, shg_bad, 0.5f);
            stb_add_pattern(&sb, "text_encoder.cnn.0.0.weight_v", 0, 3, shv, 0.1f, 20u);
            stb_add_const(&sb, "text_encoder.cnn.0.0.bias", 0, 1, s1, 0.0f);
        } else {
            add_wn_conv(&sb, k, H, H, 5, true, 20u + (uint32_t)i);
        }
        s1[0] = H;
        snprintf(k, sizeof(k), "text_encoder.cnn.%d.1.gamma", i); stb_add_const(&sb, k, 0, 1, s1, 1.0f);
        snprintf(k, sizeof(k), "text_encoder.cnn.%d.1.beta", i);  stb_add_const(&sb, k, 0, 1, s1, 0.0f);
    }

    if (mode == 0 || mode == 1 || mode == 2) {
        uint64_t hd = H / 2u, h4 = 4u * hd;
        uint64_t sh_ih[2] = { h4, H };
        uint64_t sh_hh[2] = { (mode == 0) ? (h4 + 4u) : h4, hd };
        uint64_t sh_ihr[2] = { h4, (mode == 1) ? (H + 2u) : H };
        uint64_t sh_hhr[2] = { h4, hd };
        uint64_t sh_b[1] = { h4 };
        stb_add_pattern(&sb, "text_encoder.lstm.weight_ih_l0", 0, 2, sh_ih, 0.05f, 30u);
        stb_add_pattern(&sb, "text_encoder.lstm.weight_hh_l0", 0, 2, sh_hh, 0.05f, 31u);
        stb_add_const(&sb, "text_encoder.lstm.bias_ih_l0", 0, 1, sh_b, 0.0f);
        stb_add_const(&sb, "text_encoder.lstm.bias_hh_l0", 0, 1, sh_b, 0.0f);
        stb_add_pattern(&sb, "text_encoder.lstm.weight_ih_l0_reverse", 0, 2, sh_ihr, 0.05f, 32u);
        if (mode == 2) {
            uint64_t sh_1d[1] = { h4 * hd };
            stb_add_pattern(&sb, "text_encoder.lstm.weight_hh_l0_reverse", 0, 1, sh_1d, 0.05f, 33u);
        } else {
            stb_add_pattern(&sb, "text_encoder.lstm.weight_hh_l0_reverse", 0, 2, sh_hhr, 0.05f, 33u);
        }
        stb_add_const(&sb, "text_encoder.lstm.bias_ih_l0_reverse", 0, 1, sh_b, 0.0f);
        stb_add_const(&sb, "text_encoder.lstm.bias_hh_l0_reverse", 0, 1, sh_b, 0.0f);
    } else {
        add_bilstm(&sb, "text_encoder.lstm", H, H / 2u, 30u);
    }

    for (int i = 0; i < 3; i++) {
        snprintf(k, sizeof(k), "predictor.text_encoder.lstms.%d", 2 * i);
        add_bilstm(&sb, k, H + S, H / 2u, 40u + (uint32_t)i * 4u);
        snprintf(k, sizeof(k), "predictor.text_encoder.lstms.%d.fc", 2 * i + 1);
        add_linear(&sb, k, H * 2u, S, 60u + (uint32_t)i);
    }
    add_bilstm(&sb, "predictor.lstm", (mode == 3) ? H : (H + S), H / 2u, 70u);
    add_linear(&sb, "predictor.duration_proj.linear_layer", 4u, H, 75u);
    add_bilstm(&sb, "predictor.shared", H + S, H / 2u, 80u);
    add_adain_resblk1d(&sb, "predictor.F0.0", H, H, S, false, 90u);
    add_adain_resblk1d(&sb, "predictor.F0.1", H, H / 2u, S, true, 100u);
    add_adain_resblk1d(&sb, "predictor.F0.2", H / 2u, H / 2u, S, false, 110u);
    s3[0] = 1; s3[1] = H / 2u; s3[2] = 1;
    stb_add_pattern(&sb, "predictor.F0_proj.weight", 0, 3, s3, 0.1f, 115u);
    s1[0] = 1; stb_add_const(&sb, "predictor.F0_proj.bias", 0, 1, s1, 220.0f);
    add_adain_resblk1d(&sb, "predictor.N.0", H, H, S, false, 120u);
    add_adain_resblk1d(&sb, "predictor.N.1", H, H / 2u, S, true, 130u);
    add_adain_resblk1d(&sb, "predictor.N.2", H / 2u, H / 2u, S, false, 140u);
    stb_add_pattern(&sb, "predictor.N_proj.weight", 0, 3, s3, 0.1f, 145u);
    stb_add_const(&sb, "predictor.N_proj.bias", 0, 1, s1, 0.0f);

    add_adain_resblk1d(&sb, "decoder.encode", H + 2u, EC, S, false, 150u);
    add_adain_resblk1d(&sb, "decoder.decode.0", EC + AC + 2u, EC, S, false, 160u);
    add_adain_resblk1d(&sb, "decoder.decode.1", EC + AC + 2u, EC, S, false, 170u);
    add_adain_resblk1d(&sb, "decoder.decode.2", EC + AC + 2u, EC, S, false, 180u);
    add_adain_resblk1d(&sb, "decoder.decode.3", EC + AC + 2u, UP0, S, true, 190u);
    add_wn_conv(&sb, "decoder.F0_conv", 1, 1, 3, true, 200u);
    add_wn_conv(&sb, "decoder.N_conv",  1, 1, 3, true, 201u);
    add_wn_conv(&sb, "decoder.asr_res.0", AC, H, 1, true, 202u);
    add_linear(&sb, "decoder.generator.m_source.l_linear", 1u, 9u, 210u);

    if (mode == 5) {
        /* Swapped ConvTranspose1d orientation [c_out, c_in, k] instead of [c_in, c_out, k] */
        add_wn_convt(&sb, "decoder.generator.ups.0", UP0 / 2u, UP0, 8u, UP0 / 2u, 220u);
    } else {
        add_wn_convt(&sb, "decoder.generator.ups.0", UP0, UP0 / 2u, 8u, UP0 / 2u, 220u);
    }
    add_wn_convt(&sb, "decoder.generator.ups.1", UP0 / 2u, UP0 / 4u, 4u, UP0 / 4u, 225u);
    s3[0] = UP0 / 2u; s3[1] = NFFT + 2u; s3[2] = 4u;
    stb_add_pattern(&sb, "decoder.generator.noise_convs.0.weight", 0, 3, s3, 0.05f, 230u);
    s1[0] = UP0 / 2u; stb_add_const(&sb, "decoder.generator.noise_convs.0.bias", 0, 1, s1, 0.0f);
    s3[0] = UP0 / 4u; s3[1] = NFFT + 2u; s3[2] = 1u;
    stb_add_pattern(&sb, "decoder.generator.noise_convs.1.weight", 0, 3, s3, 0.05f, 231u);
    s1[0] = UP0 / 4u; stb_add_const(&sb, "decoder.generator.noise_convs.1.bias", 0, 1, s1, 0.0f);
    add_resblock1(&sb, "decoder.generator.noise_res.0", UP0 / 2u, 7u, S, 240u);
    add_resblock1(&sb, "decoder.generator.noise_res.1", UP0 / 4u, 11u, S, 260u);
    const uint64_t rks[3] = { 3u, 5u, 7u };
    for (int i = 0; i < 2; i++) {
        uint64_t ch = UP0 >> (i + 1);
        for (int j = 0; j < 3; j++) {
            snprintf(k, sizeof(k), "decoder.generator.resblocks.%d", i * 3 + j);
            add_resblock1(&sb, k, ch, rks[j], S, 300u + (uint32_t)(i * 3 + j) * 20u);
        }
    }
    add_wn_conv(&sb, "decoder.generator.conv_post", NFFT + 2u, UP0 / 4u, 7u, true, 500u);

    snprintf(p, sizeof(p), "%.512s/kokoro-v1_0.safetensors", dir);
    bool ok = stb_write_file(&sb, p);
    stb_free(&sb);
    return ok;
}

static void test_m4_kokoro_validation_and_bounds(const char *tmp_root, TriPiKokoro *valid_k) {
    static const char *const k_mode_msgs[7] = {
        "M4: BiLSTM forward weight_hh_l0 gate count mismatch rejected",
        "M4: BiLSTM reverse weight_ih_l0_reverse shape mismatch rejected",
        "M4: BiLSTM reverse weight_hh_l0_reverse 1D rank rejected",
        "M4: BiLSTM predictor.lstm caller I/H mismatch rejected",
        "M4: Conv1d wrong .bias element count rejected",
        "M4: ConvTranspose1d wrong channel orientation rejected",
        "B-E3: Conv1d unsupported weight_g shape rejected (never kept unfused)"
    };
    for (int mode = 0; mode < 7; mode++) {
        char kdir[512];
        snprintf(kdir, sizeof(kdir), "%s/kokoro_m4_bad_%d", tmp_root, mode);
        CHECK(write_corrupt_kokoro_dir(kdir, mode), "M4: write corrupt Kokoro fixture");
        TriPiKokoro *bad_k = NULL;
        char err[256] = {0};
        TriPiAudioError rc = tripi_kokoro_load(kdir, NULL, &bad_k, err, sizeof(err));
        CHECK(rc != TRIPI_AUDIO_OK && bad_k == NULL, k_mode_msgs[mode]);
        tripi_kokoro_free(bad_k);
    }

    /* Config.json int64 narrowing overflow / negative / out-of-range tests */
    char cfg_dir[512], cfg_p[600];
    snprintf(cfg_dir, sizeof(cfg_dir), "%s/kokoro_m4_badcfg", tmp_root);
    CHECK(write_tiny_kokoro_dir(cfg_dir, NULL), "M4: write base Kokoro fixture for config tests");
    snprintf(cfg_p, sizeof(cfg_p), "%s/config.json", cfg_dir);

    static const char *const k_bad_kcfgs[] = {
        "{\"style_dim\": 4294967296}",  /* wraps to 0 on uint32_t cast */
        "{\"style_dim\": 2147483648}",  /* wraps style_dim * 2u to 0 */
        "{\"hidden_dim\": -8}",         /* negative */
        "{\"hidden_dim\": 7}",          /* odd */
        "{\"n_layer\": 4294967299}",    /* > UINT32_MAX */
        "{\"istftnet\":{\"upsample_initial_channel\":8,\"upsample_rates\":[0,2],\"upsample_kernel_sizes\":[4,4]}}",
        "{\"istftnet\":{\"upsample_initial_channel\":8,\"upsample_rates\":[4,2],\"upsample_kernel_sizes\":[2,4]}}"
    };
    for (size_t i = 0; i < sizeof(k_bad_kcfgs) / sizeof(k_bad_kcfgs[0]); i++) {
        CHECK(write_text_file(cfg_p, k_bad_kcfgs[i]), "M4: write bad Kokoro config.json");
        TriPiKokoro *bad_k = NULL;
        char err[256] = {0};
        TriPiAudioError rc = tripi_kokoro_load(cfg_dir, NULL, &bad_k, err, sizeof(err));
        CHECK(rc == TRIPI_AUDIO_ERR_INVALID_ARG && bad_k == NULL,
              "M4: invalid/overflowing Kokoro config.json rejected");
        tripi_kokoro_free(bad_k);
    }

    /* Voice tensor element count not divisible by 2 * style_dim rejected cleanly */
    if (valid_k) {
        char bad_v[512];
        snprintf(bad_v, sizeof(bad_v), "%s/bad_voice.safetensors", tmp_root);
        StBuilder vsb;
        memset(&vsb, 0, sizeof(vsb));
        uint64_t sh[1] = { 3u }; /* not divisible by 2*style_dim=8 */
        stb_add_const(&vsb, "voice", 0, 1, sh, 0.1f);
        CHECK(stb_write_file(&vsb, bad_v), "M4: write bad voice safetensors");
        stb_free(&vsb);
        char err[256] = {0};
        CHECK(tripi_kokoro_load_voice_file(valid_k, "bad_v", bad_v, err, sizeof(err)) != TRIPI_AUDIO_OK,
              "M4: voice tensor indivisible by 2*style_dim rejected");
    }
}

/* ============================================================================
 * Suite 7: Tier 1/2/3 Optimization Determinism & Parity (Whisper + Kokoro)
 * ============================================================================ */

static double test_vec_cos_and_maxdiff(const float *a, const float *b, size_t n, double *out_maxdiff) {
    double dot = 0.0, na = 0.0, nb = 0.0, md = 0.0;
    for (size_t i = 0; i < n; i++) {
        double da = (double)a[i], db = (double)b[i];
        if (!isfinite(da) || !isfinite(db)) {
            if (out_maxdiff) *out_maxdiff = 1e30;
            return -1.0;
        }
        double d = fabs(da - db);
        if (d > md) md = d;
        dot += da * db; na += da * da; nb += db * db;
    }
    if (out_maxdiff) *out_maxdiff = md;
    if (na > 1e-24 && nb > 1e-24) return dot / (sqrt(na) * sqrt(nb));
    return (md == 0.0) ? 1.0 : 0.0;
}

static bool write_medium_kokoro_dir(const char *dir) {
    mkdir(dir, 0700);
    char vdir[640];
    snprintf(vdir, sizeof(vdir), "%.512s/voices", dir);
    mkdir(vdir, 0700);

    const uint32_t NT = 178u, PE = 16u, PH = 32u, PI = 64u, MP = 64u;
    const uint32_t H = 32u, S = 8u, EC = 32u, AC = 16u, UP0 = 64u;
    const uint32_t NFFT = 20u, HOP = 5u;

    char cfg_json[1024];
    snprintf(cfg_json, sizeof(cfg_json),
             "{\"n_token\":%u,\"hidden_dim\":%u,\"style_dim\":%u,\"n_layer\":3,\"max_dur\":4,"
             "\"text_encoder_kernel_size\":5,\"n_mels\":16,"
             "\"plbert\":{\"hidden_size\":%u,\"num_attention_heads\":4,\"intermediate_size\":%u,"
             "\"max_position_embeddings\":%u,\"num_hidden_layers\":2},"
             "\"istftnet\":{\"upsample_initial_channel\":%u,\"upsample_rates\":[4,2],"
             "\"upsample_kernel_sizes\":[8,4],\"gen_istft_n_fft\":%u,\"gen_istft_hop_size\":%u,"
             "\"resblock_kernel_sizes\":[3,5,7],"
             "\"resblock_dilation_sizes\":[[1,3,5],[1,3,5],[1,3,5]]}}",
             NT, H, S, PH, PI, MP, UP0, NFFT, HOP);
    char p[640];
    snprintf(p, sizeof(p), "%.512s/config.json", dir);
    if (!write_text_file(p, cfg_json)) return false;

    StBuilder sb;
    memset(&sb, 0, sizeof(sb));
    uint64_t s1[1], s2[2], s3[3];
    char k[256];

    s2[0] = NT; s2[1] = PE; stb_add_pattern(&sb, "bert.embeddings.word_embeddings.weight", 0, 2, s2, 0.1f, 1u);
    s2[0] = MP; s2[1] = PE; stb_add_pattern(&sb, "bert.embeddings.position_embeddings.weight", 0, 2, s2, 0.05f, 2u);
    s2[0] = 2;  s2[1] = PE; stb_add_const(&sb, "bert.embeddings.token_type_embeddings.weight", 0, 2, s2, 0.0f);
    s1[0] = PE; stb_add_const(&sb, "bert.embeddings.LayerNorm.weight", 0, 1, s1, 1.0f);
    stb_add_const(&sb, "bert.embeddings.LayerNorm.bias", 0, 1, s1, 0.0f);
    add_linear(&sb, "bert.encoder.embedding_hidden_mapping_in", PH, PE, 3u);
    const char *ap = "bert.encoder.albert_layer_groups.0.albert_layers.0";
    snprintf(k, sizeof(k), "%s.attention.query", ap); add_linear(&sb, k, PH, PH, 4u);
    snprintf(k, sizeof(k), "%s.attention.key", ap);   add_linear(&sb, k, PH, PH, 5u);
    snprintf(k, sizeof(k), "%s.attention.value", ap); add_linear(&sb, k, PH, PH, 6u);
    snprintf(k, sizeof(k), "%s.attention.dense", ap); add_linear(&sb, k, PH, PH, 7u);
    s1[0] = PH;
    snprintf(k, sizeof(k), "%s.attention.LayerNorm.weight", ap); stb_add_const(&sb, k, 0, 1, s1, 1.0f);
    snprintf(k, sizeof(k), "%s.attention.LayerNorm.bias", ap);   stb_add_const(&sb, k, 0, 1, s1, 0.0f);
    snprintf(k, sizeof(k), "%s.ffn", ap);        add_linear(&sb, k, PI, PH, 8u);
    snprintf(k, sizeof(k), "%s.ffn_output", ap); add_linear(&sb, k, PH, PI, 9u);
    snprintf(k, sizeof(k), "%s.full_layer_layer_norm.weight", ap); stb_add_const(&sb, k, 0, 1, s1, 1.0f);
    snprintf(k, sizeof(k), "%s.full_layer_layer_norm.bias", ap);   stb_add_const(&sb, k, 0, 1, s1, 0.0f);
    add_linear(&sb, "bert.pooler", PH, PH, 10u);
    add_linear(&sb, "bert_encoder", H, PH, 11u);

    s2[0] = NT; s2[1] = H; stb_add_pattern(&sb, "text_encoder.embedding.weight", 0, 2, s2, 0.1f, 12u);
    for (int i = 0; i < 3; i++) {
        snprintf(k, sizeof(k), "text_encoder.cnn.%d.0", i); add_wn_conv(&sb, k, H, H, 5, true, 20u + (uint32_t)i);
        s1[0] = H;
        snprintf(k, sizeof(k), "text_encoder.cnn.%d.1.gamma", i); stb_add_const(&sb, k, 0, 1, s1, 1.0f);
        snprintf(k, sizeof(k), "text_encoder.cnn.%d.1.beta", i);  stb_add_const(&sb, k, 0, 1, s1, 0.0f);
    }
    add_bilstm(&sb, "text_encoder.lstm", H, H / 2u, 30u);

    for (int i = 0; i < 3; i++) {
        snprintf(k, sizeof(k), "predictor.text_encoder.lstms.%d", 2 * i);
        add_bilstm(&sb, k, H + S, H / 2u, 40u + (uint32_t)i * 4u);
        snprintf(k, sizeof(k), "predictor.text_encoder.lstms.%d.fc", 2 * i + 1);
        add_linear(&sb, k, H * 2u, S, 60u + (uint32_t)i);
    }
    add_bilstm(&sb, "predictor.lstm", H + S, H / 2u, 70u);
    add_linear(&sb, "predictor.duration_proj.linear_layer", 4u, H, 75u);
    add_bilstm(&sb, "predictor.shared", H + S, H / 2u, 80u);
    add_adain_resblk1d(&sb, "predictor.F0.0", H, H, S, false, 90u);
    add_adain_resblk1d(&sb, "predictor.F0.1", H, H / 2u, S, true, 100u);
    add_adain_resblk1d(&sb, "predictor.F0.2", H / 2u, H / 2u, S, false, 110u);
    s3[0] = 1; s3[1] = H / 2u; s3[2] = 1;
    stb_add_pattern(&sb, "predictor.F0_proj.weight", 0, 3, s3, 0.1f, 115u);
    s1[0] = 1; stb_add_const(&sb, "predictor.F0_proj.bias", 0, 1, s1, 220.0f);
    add_adain_resblk1d(&sb, "predictor.N.0", H, H, S, false, 120u);
    add_adain_resblk1d(&sb, "predictor.N.1", H, H / 2u, S, true, 130u);
    add_adain_resblk1d(&sb, "predictor.N.2", H / 2u, H / 2u, S, false, 140u);
    stb_add_pattern(&sb, "predictor.N_proj.weight", 0, 3, s3, 0.1f, 145u);
    stb_add_const(&sb, "predictor.N_proj.bias", 0, 1, s1, 0.0f);

    add_adain_resblk1d(&sb, "decoder.encode", H + 2u, EC, S, false, 150u);
    add_adain_resblk1d(&sb, "decoder.decode.0", EC + AC + 2u, EC, S, false, 160u);
    add_adain_resblk1d(&sb, "decoder.decode.1", EC + AC + 2u, EC, S, false, 170u);
    add_adain_resblk1d(&sb, "decoder.decode.2", EC + AC + 2u, EC, S, false, 180u);
    add_adain_resblk1d(&sb, "decoder.decode.3", EC + AC + 2u, UP0, S, true, 190u);
    add_wn_conv(&sb, "decoder.F0_conv", 1, 1, 3, true, 200u);
    add_wn_conv(&sb, "decoder.N_conv",  1, 1, 3, true, 201u);
    add_wn_conv(&sb, "decoder.asr_res.0", AC, H, 1, true, 202u);

    add_linear(&sb, "decoder.generator.m_source.l_linear", 1u, 9u, 210u);
    add_wn_convt(&sb, "decoder.generator.ups.0", UP0, UP0 / 2u, 8u, UP0 / 2u, 220u);
    add_wn_convt(&sb, "decoder.generator.ups.1", UP0 / 2u, UP0 / 4u, 4u, UP0 / 4u, 225u);
    s3[0] = UP0 / 2u; s3[1] = NFFT + 2u; s3[2] = 4u;
    stb_add_pattern(&sb, "decoder.generator.noise_convs.0.weight", 0, 3, s3, 0.05f, 230u);
    s1[0] = UP0 / 2u; stb_add_const(&sb, "decoder.generator.noise_convs.0.bias", 0, 1, s1, 0.0f);
    s3[0] = UP0 / 4u; s3[1] = NFFT + 2u; s3[2] = 1u;
    stb_add_pattern(&sb, "decoder.generator.noise_convs.1.weight", 0, 3, s3, 0.05f, 231u);
    s1[0] = UP0 / 4u; stb_add_const(&sb, "decoder.generator.noise_convs.1.bias", 0, 1, s1, 0.0f);
    add_resblock1(&sb, "decoder.generator.noise_res.0", UP0 / 2u, 7u, S, 240u);
    add_resblock1(&sb, "decoder.generator.noise_res.1", UP0 / 4u, 11u, S, 260u);
    const uint64_t rks[3] = { 3u, 5u, 7u };
    for (int i = 0; i < 2; i++) {
        uint64_t ch = UP0 >> (i + 1);
        for (int j = 0; j < 3; j++) {
            snprintf(k, sizeof(k), "decoder.generator.resblocks.%d", i * 3 + j);
            add_resblock1(&sb, k, ch, rks[j], S, 300u + (uint32_t)(i * 3 + j) * 20u);
        }
    }
    add_wn_conv(&sb, "decoder.generator.conv_post", NFFT + 2u, UP0 / 4u, 7u, true, 500u);

    snprintf(p, sizeof(p), "%.512s/kokoro-v1_0.safetensors", dir);
    bool ok = stb_write_file(&sb, p);
    stb_free(&sb);
    if (!ok) return false;

    StBuilder vsb;
    memset(&vsb, 0, sizeof(vsb));
    uint64_t vsh[3] = { 510u, 1u, S * 2u };
    stb_add_pattern(&vsb, "voice", 0, 3, vsh, 0.25f, 950u);
    snprintf(p, sizeof(p), "%.512s/voices/af_heart.safetensors", dir);
    ok = stb_write_file(&vsb, p);
    stb_free(&vsb);
    return ok;
}

static void test_opt_tier123_e2e_parity(const char *tmp_root) {
    char err[256] = {0};

    /* 1. Whisper larger-shape (D=64, 2 enc, 2 dec, 4 heads, ffn=128, max_src=64)
     *    1T vs 4T determinism + F32/F16/Q8_0 + BF16 toggle + auto-lang KV reuse + audio_ctx modes */
    char wdir[512];
    snprintf(wdir, sizeof(wdir), "%s/whisper_opt_d64", tmp_root);
    CHECK(write_tiny_whisper_hf_dir(wdir, 1, 80u, 64u, 2u, 2u, 4u, 128u, 64u, 32u, false),
          "Opt7: write D=64 F16 Whisper checkpoint");

    size_t wav_len = 0u;
    uint8_t *wav = make_sine_wav(16000u, 0.25, 440.0, &wav_len);
    TriPiAudioPcmBuffer pcm;
    CHECK(tripi_audio_wav_parse(wav, wav_len, NULL, NULL, &pcm, err, sizeof(err)) == TRIPI_AUDIO_OK,
          "Opt7: parse test WAV");
    TriPiLogMelSpec mel;
    CHECK(tripi_audio_extract_whisper_log_mel(pcm.samples, pcm.n_samples, 80u, 128u, NULL, &mel, err, sizeof(err)) == TRIPI_AUDIO_OK,
          "Opt7: extract 128-frame log-mel");

    const TriPiWhisperWeightDtype dts[3] = {
        TRIPI_WHISPER_DTYPE_F32, TRIPI_WHISPER_DTYPE_F16, TRIPI_WHISPER_DTYPE_Q8_0
    };
    for (int di = 0; di < 3; di++) {
        TriPiWhisperLoadOptions lo1, lo4;
        tripi_whisper_load_options_default(&lo1);
        tripi_whisper_load_options_default(&lo4);
        lo1.weight_dtype = dts[di]; lo1.n_threads = 1;
        lo4.weight_dtype = dts[di]; lo4.n_threads = 4;

        TriPiWhisper *w1 = NULL, *w4 = NULL;
        CHECK(tripi_whisper_load(wdir, &lo1, &w1, err, sizeof(err)) == TRIPI_AUDIO_OK &&
              tripi_whisper_load(wdir, &lo4, &w4, err, sizeof(err)) == TRIPI_AUDIO_OK,
              "Opt7: load D=64 Whisper in 1T and 4T modes");

        setenv("TRIPI_WHISPER_BF16", "0", 1);
        float *e1 = NULL, *e4 = NULL, *eb = NULL;
        size_t n1 = 0u, n4 = 0u, nb = 0u;
        CHECK(tripi_whisper_encode_mel(w1, &mel, &e1, &n1, NULL, err, sizeof(err)) == TRIPI_AUDIO_OK &&
              tripi_whisper_encode_mel(w4, &mel, &e4, &n4, NULL, err, sizeof(err)) == TRIPI_AUDIO_OK &&
              n1 == 64u && n4 == 64u,
              "Opt7: D=64 Whisper 1T & 4T encoder succeed");
        double md = 0.0;
        double cs = test_vec_cos_and_maxdiff(e1, e4, n1 * 64u, &md);
        CHECK(cs >= 0.999999 && md < 1e-5, "Opt7: Whisper 1T vs 4T encoder deterministic parity");

        setenv("TRIPI_WHISPER_BF16", "1", 1);
        CHECK(tripi_whisper_encode_mel(w4, &mel, &eb, &nb, NULL, err, sizeof(err)) == TRIPI_AUDIO_OK && nb == 64u,
              "Opt7: D=64 Whisper BF16-enabled encoder succeeds");
        double md_bf = 0.0;
        double cs_bf = test_vec_cos_and_maxdiff(eb, e1, n1 * 64u, &md_bf);
        CHECK(cs_bf >= 0.9999, "Opt7: Whisper BF16 vs FP32 encoder parity (cos >= 0.9999)");
        unsetenv("TRIPI_WHISPER_BF16");
        free(e1); free(e4); free(eb);

        /* Verify auto-lang cross-KV reuse matches explicit lang + audio_ctx modes */
        TriPiWhisperDecodeOptions dopt;
        tripi_whisper_decode_options_default(&dopt);
        TriPiAsrResult r_auto, r_en;
        CHECK(tripi_whisper_transcribe_wav(w4, wav, wav_len, &dopt, NULL, &r_auto, err, sizeof(err)) == TRIPI_AUDIO_OK,
              "Opt7: Whisper auto-lang transcribe with reused cross-KV succeeds");
        snprintf(dopt.language, sizeof(dopt.language), "en");
        CHECK(tripi_whisper_transcribe_wav(w4, wav, wav_len, &dopt, NULL, &r_en, err, sizeof(err)) == TRIPI_AUDIO_OK,
              "Opt7: Whisper explicit-lang transcribe succeeds");
        CHECK(r_auto.text && r_en.text && strcmp(r_auto.text, "Hello world!") == 0 &&
              strcmp(r_auto.text, r_en.text) == 0 && strcmp(r_auto.language, "en") == 0,
              "Opt7: Whisper auto-lang cross-KV reuse matches explicit lang verbatim");
        tripi_audio_asr_result_free(&r_auto);
        tripi_audio_asr_result_free(&r_en);

        if (di == 0) {
            const char *ctx_vals[3] = { "0", "auto", "32" };
            for (int ci = 0; ci < 3; ci++) {
                setenv("TRIPI_WHISPER_AUDIO_CTX", ctx_vals[ci], 1);
                TriPiAsrResult rc_res;
                CHECK(tripi_whisper_transcribe_wav(w4, wav, wav_len, &dopt, NULL, &rc_res, err, sizeof(err)) == TRIPI_AUDIO_OK &&
                      rc_res.text && strcmp(rc_res.text, "Hello world!") == 0,
                      "Opt7: Whisper TRIPI_WHISPER_AUDIO_CTX mode decodes cleanly");
                tripi_audio_asr_result_free(&rc_res);
            }
            unsetenv("TRIPI_WHISPER_AUDIO_CTX");
        }
        tripi_whisper_free(w1);
        tripi_whisper_free(w4);
    }
    tripi_audio_log_mel_free(&mel);
    tripi_audio_pcm_free(&pcm);
    free(wav);

    /* 2. Kokoro medium-shape (H=32, UP0=64, NFFT=20, HOP=5)
     *    1T vs 4T determinism + exact_sin vs fast_sin + BF16 toggle */
    char kdir[512];
    snprintf(kdir, sizeof(kdir), "%s/kokoro_opt_med", tmp_root);
    CHECK(write_medium_kokoro_dir(kdir), "Opt7: write medium Kokoro checkpoint (UP0=64, NFFT=20)");

    TriPiKokoroLoadOptions kl1, kl4;
    tripi_kokoro_load_options_default(&kl1);
    tripi_kokoro_load_options_default(&kl4);
    kl1.n_threads = 1;
    kl4.n_threads = 4;
    TriPiKokoro *k1 = NULL, *k4 = NULL;
    CHECK(tripi_kokoro_load(kdir, &kl1, &k1, err, sizeof(err)) == TRIPI_AUDIO_OK &&
          tripi_kokoro_load(kdir, &kl4, &k4, err, sizeof(err)) == TRIPI_AUDIO_OK,
          "Opt7: load medium Kokoro in 1T and 4T modes");

    TriPiKokoroSynthOptions sopt;
    tripi_kokoro_synth_options_default(&sopt);
    sopt.voice = "af_heart";
    sopt.seed  = 4242ULL;

    float *p1 = NULL, *p4 = NULL, *pe = NULL, *pb = NULL;
    size_t n1 = 0u, n4 = 0u, ne = 0u, nb = 0u;
    setenv("TRIPI_KOKORO_BF16", "0", 1);
    setenv("TRIPI_KOKORO_EXACT_SIN", "1", 1);
    CHECK(tripi_kokoro_synthesize_pcm(k1, "Hello world!", &sopt, NULL, &p1, &n1, err, sizeof(err)) == TRIPI_AUDIO_OK &&
          tripi_kokoro_synthesize_pcm(k4, "Hello world!", &sopt, NULL, &p4, &n4, err, sizeof(err)) == TRIPI_AUDIO_OK &&
          n1 > 0u && n1 == n4,
          "Opt7: medium Kokoro 1T & 4T synthesis succeed with identical sample count");
    double k_md = 0.0;
    double k_cs = test_vec_cos_and_maxdiff(p1, p4, n1, &k_md);
    CHECK(k_cs >= 0.999999 && k_md < 1e-5, "Opt7: Kokoro 1T vs 4T deterministic waveform parity");

    setenv("TRIPI_KOKORO_EXACT_SIN", "0", 1);
    CHECK(tripi_kokoro_synthesize_pcm(k4, "Hello world!", &sopt, NULL, &pe, &ne, err, sizeof(err)) == TRIPI_AUDIO_OK &&
          ne == n1,
          "Opt7: medium Kokoro fast SIMD Snake1D synthesis succeeds");
    double ks_md = 0.0;
    double ks_cs = test_vec_cos_and_maxdiff(pe, p1, n1, &ks_md);
    CHECK(ks_cs >= 0.9999 && ks_md < 1e-3, "Opt7: Kokoro fast Snake1D vs exact sinf parity (cos >= 0.9999)");

    setenv("TRIPI_KOKORO_BF16", "1", 1);
    CHECK(tripi_kokoro_synthesize_pcm(k4, "Hello world!", &sopt, NULL, &pb, &nb, err, sizeof(err)) == TRIPI_AUDIO_OK &&
          nb == n1,
          "Opt7: medium Kokoro BF16-enabled synthesis succeeds");
    double kb_md = 0.0;
    double kb_cs = test_vec_cos_and_maxdiff(pb, p1, n1, &kb_md);
    CHECK(kb_cs >= 0.999, "Opt7: Kokoro BF16 vs FP32 E2E vocoder parity (cos >= 0.999)");
    unsetenv("TRIPI_KOKORO_BF16");
    unsetenv("TRIPI_KOKORO_EXACT_SIN");

    free(p1); free(p4); free(pe); free(pb);
    tripi_kokoro_free(k1);
    tripi_kokoro_free(k4);
}

int main(void) {
    char tmp_tmpl[] = "/tmp/tripi_wk_test_XXXXXX";
    char *tmp_root = mkdtemp(tmp_tmpl);
    CHECK(tmp_root != NULL, "create temp test directory");
    if (!tmp_root) return 1;

    test_whisper_safetensors_and_gguf(tmp_root);
    test_c2_whisper_gguf_negative_guards(tmp_root);
    test_m1_whisper_overflow_and_bounds(tmp_root);
    test_kokoro_g2p(tmp_root);

    TriPiKokoro *k = NULL;
    test_kokoro_e2e(tmp_root, &k);
    test_m4_kokoro_validation_and_bounds(tmp_root, k);

    char wdir[512];
    snprintf(wdir, sizeof(wdir), "%s/whisper_f32_80", tmp_root);
    TriPiWhisper *w = NULL;
    char err[256] = {0};
    CHECK(tripi_whisper_load(wdir, NULL, &w, err, sizeof(err)) == TRIPI_AUDIO_OK,
          "reload F32 Whisper for route & TSan suites");

    if (w && k) {
        test_server_routes_audio(w, k);
        test_codex_s5_audio_fixes(tmp_root, w, k);
        test_concurrent_tsan(w, k);
    }

    tripi_whisper_free(w);
    tripi_kokoro_free(k);

    test_opt_tier123_e2e_parity(tmp_root);

    /* Clean up temp dir files cleanly */
    char cmd[640];
    snprintf(cmd, sizeof(cmd), "rm -rf %s", tmp_root);
    if (system(cmd) != 0) {}

    printf("test_whisper_kokoro_unit: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails ? 1 : 0;
}
