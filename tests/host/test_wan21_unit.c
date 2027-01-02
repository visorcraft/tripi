/*
 * test_wan21_unit.c - Comprehensive ASan+UBSan+LSan & TSan Host Verification Suite
 *                     for Phase 5E-Video (Wan 2.1 1.3B T2V: UMT5-XXL, 3D DiT,
 *                     Causal 3D AutoencoderKLWan VAE, MJPEG-in-AVI / PNG / opt-in
 *                     ffmpeg muxers, and Async-First HTTP Video Routes).
 */
#define _GNU_SOURCE

#include "tripi_anima.h"
#include "tripi_artifacts.h"
#include "tripi_json.h"
#include "tripi_server_http.h"
#include "tripi_server_routes_video.h"
#include "tripi_video_gen.h"
#include "tripi_wan21.h"
#include "tripi_wan21_vae.h"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#include "third_party/stb_image.h"

#include <dirent.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static int g_checks = 0;
static int g_fails  = 0;

#define CHECK(cond, msg) do {                                            \
    g_checks++;                                                          \
    if (!(cond)) {                                                       \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);  \
        g_fails++;                                                       \
    }                                                                    \
} while (0)

/* ============================================================================
 * Synthetic SafeTensors Builder & Temp Directory Helpers
 * ============================================================================ */

typedef struct {
    char    *name;
    int      ndims;
    uint64_t dims[5];
    size_t   n_elems;
    float   *data;
} StBuildTensor;

typedef struct {
    StBuildTensor *items;
    size_t         count;
    size_t         cap;
} StBuilder;

static void stb_free(StBuilder *b) {
    if (!b) return;
    for (size_t i = 0u; i < b->count; i++) {
        free(b->items[i].name);
        free(b->items[i].data);
    }
    free(b->items);
    memset(b, 0, sizeof(*b));
}

static float det_val(uint64_t seed, size_t idx, float scale) {
    uint64_t x = seed ^ (uint64_t)idx * 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x ^= (x >> 31);
    double u = (double)(x & 0xFFFFFFu) / (double)0x800000u - 1.0; /* [-1, 1] */
    return (float)(u * (double)scale);
}

static void stb_add(StBuilder *b, const char *name, int ndims, const uint64_t *dims,
                    uint64_t seed, float scale, float bias) {
    if (b->count == b->cap) {
        size_t ncap = b->cap ? b->cap * 2u : 32u;
        b->items = (StBuildTensor *)realloc(b->items, ncap * sizeof(StBuildTensor));
        b->cap = ncap;
    }
    StBuildTensor *t = &b->items[b->count++];
    memset(t, 0, sizeof(*t));
    t->name  = strdup(name);
    t->ndims = ndims;
    size_t ne = 1u;
    for (int d = 0; d < ndims; d++) {
        t->dims[d] = dims[d];
        ne *= (size_t)dims[d];
    }
    t->n_elems = ne;
    t->data = (float *)malloc(ne * sizeof(float));
    for (size_t i = 0u; i < ne; i++) t->data[i] = bias + det_val(seed, i, scale);
}

static int stb_write_file(const StBuilder *b, const char *path) {
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 4096u);
    tripi_jb_putc(&jb, '{');
    uint64_t offset = 0u;
    for (size_t i = 0u; i < b->count; i++) {
        const StBuildTensor *t = &b->items[i];
        uint64_t nbytes = (uint64_t)t->n_elems * sizeof(float);
        if (i > 0u) tripi_jb_putc(&jb, ',');
        tripi_jb_cstr(&jb, t->name);
        tripi_jb_puts(&jb, ":{\"dtype\":\"F32\",\"shape\":[");
        for (int d = 0; d < t->ndims; d++) {
            if (d > 0) tripi_jb_putc(&jb, ',');
            tripi_jb_printf(&jb, "%llu", (unsigned long long)t->dims[d]);
        }
        tripi_jb_printf(&jb, "],\"data_offsets\":[%llu,%llu]}",
                        (unsigned long long)offset, (unsigned long long)(offset + nbytes));
        offset += nbytes;
    }
    tripi_jb_putc(&jb, '}');

    FILE *f = fopen(path, "wb");
    if (!f) { tripi_jb_free(&jb); return -1; }
    uint64_t hdr_len = (uint64_t)jb.len;
    fwrite(&hdr_len, 8u, 1u, f);
    fwrite(jb.buf, 1u, jb.len, f);
    for (size_t i = 0u; i < b->count; i++) {
        fwrite(b->items[i].data, sizeof(float), b->items[i].n_elems, f);
    }
    fclose(f);
    tripi_jb_free(&jb);
    return 0;
}

static int write_text_file(const char *path, const char *text) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    fwrite(text, 1u, strlen(text), f);
    fclose(f);
    return 0;
}

static void rm_rf_dir(const char *dir) {
    DIR *dp = opendir(dir);
    if (!dp) { (void)unlink(dir); return; }
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        char full[1024];
        snprintf(full, sizeof(full), "%s/%s", dir, de->d_name);
        struct stat st;
        if (lstat(full, &st) == 0 && S_ISDIR(st.st_mode)) rm_rf_dir(full);
        else (void)unlink(full);
    }
    closedir(dp);
    (void)rmdir(dir);
}

/* ============================================================================
 * Tiny Wan 2.1 Model Fixture Generator (Exact #157 Schemas, Multi-Shard!)
 * ============================================================================ */

static int build_tiny_wan21_model(const char *root_dir) {
    char p[1024];
    snprintf(p, sizeof(p), "%s/tokenizer", root_dir);    if (mkdir(p, 0755) != 0) return -1;
    snprintf(p, sizeof(p), "%s/text_encoder", root_dir); if (mkdir(p, 0755) != 0) return -1;
    snprintf(p, sizeof(p), "%s/transformer", root_dir);  if (mkdir(p, 0755) != 0) return -1;
    snprintf(p, sizeof(p), "%s/vae", root_dir);          if (mkdir(p, 0755) != 0) return -1;

    /* 1. T5 Unigram SPM tokenizer.json (reusing tripi_hf_tok_load!) */
    snprintf(p, sizeof(p), "%s/tokenizer/tokenizer.json", root_dir);
    const char *tok_json =
        "{"
        "\"model\":{\"type\":\"Unigram\",\"unk_id\":2,\"vocab\":["
        "[\"<pad>\",0.0],[\"</s>\",0.0],[\"<unk>\",0.0],"
        "[\"\\u2581cat\",-1.0],[\"\\u2581dog\",-1.1],[\"\\u2581sunset\",-1.2],"
        "[\"\\u2581ocean\",-1.3],[\"\\u2581a\",-0.8],[\"\\u2581\",-2.0],"
        "[\"c\",-4.0],[\"a\",-4.0],[\"t\",-4.0],[\"d\",-4.0],[\"o\",-4.0],[\"g\",-4.0],"
        "[\"s\",-4.0],[\"u\",-4.0],[\"n\",-4.0],[\"e\",-4.0],[\"r\",-4.0],"
        "[\"b\",-4.0],[\"l\",-4.0],[\"i\",-4.0],[\"m\",-4.0],[\"p\",-4.0],"
        "[\"w\",-4.0],[\"v\",-4.0],[\"h\",-4.0],[\"k\",-4.0],[\"y\",-4.0],"
        "[\"f\",-4.0],[\"z\",-4.0]"
        "]},"
        "\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":["
        "{\"type\":\"WhitespaceSplit\"},{\"type\":\"Metaspace\"}"
        "]},"
        "\"post_processor\":{\"type\":\"TemplateProcessing\",\"single\":["
        "{\"Sequence\":{\"id\":\"A\",\"type_id\":0}},"
        "{\"SpecialToken\":{\"id\":\"</s>\",\"type_id\":0}}"
        "]},"
        "\"added_tokens\":["
        "{\"id\":0,\"content\":\"<pad>\",\"special\":true},"
        "{\"id\":1,\"content\":\"</s>\",\"special\":true},"
        "{\"id\":2,\"content\":\"<unk>\",\"special\":true}"
        "]}";
    if (write_text_file(p, tok_json) != 0) return -1;

    /* 2. Multi-Shard UMT5 (2 layers, d_model=16, d_ff=32, 2h x 8, vocab=32, 2 shards!) */
    snprintf(p, sizeof(p), "%s/text_encoder/config.json", root_dir);
    if (write_text_file(p,
        "{\"d_model\":16,\"d_ff\":32,\"d_kv\":8,\"num_heads\":2,\"num_layers\":2,"
        "\"vocab_size\":32,\"relative_attention_num_buckets\":8,"
        "\"relative_attention_max_distance\":16,\"layer_norm_epsilon\":1e-6}") != 0) return -1;

    StBuilder u_s1 = {0}, u_s2 = {0};
    uint64_t sh_emb[2] = {32, 16}, sh_qq[2] = {16, 16}, sh_ff[2] = {32, 16}, sh_wo[2] = {16, 32};
    uint64_t sh_rb[2] = {8, 2}, sh_ln[1] = {16};
    stb_add(&u_s1, "shared.weight", 2, sh_emb, 100, 0.25f, 0.0f);

    TriPiJsonBuf u_idx;
    tripi_jb_init(&u_idx, 2048u);
    tripi_jb_puts(&u_idx, "{\"weight_map\":{\"shared.weight\":\"model-00001-of-00002.safetensors\"");

    for (int l = 0; l < 2; l++) {
        StBuilder *dst = (l == 0) ? &u_s1 : &u_s2;
        const char *sname = (l == 0) ? "model-00001-of-00002.safetensors" : "model-00002-of-00002.safetensors";
        char kn[160];
        const char *sub_qq[4] = { "q", "k", "v", "o" };
        for (int q = 0; q < 4; q++) {
            snprintf(kn, sizeof(kn), "encoder.block.%d.layer.0.SelfAttention.%s.weight", l, sub_qq[q]);
            stb_add(dst, kn, 2, sh_qq, (uint64_t)(200 + l * 20 + q), 0.15f, 0.0f);
            tripi_jb_putc(&u_idx, ','); tripi_jb_cstr(&u_idx, kn); tripi_jb_putc(&u_idx, ':'); tripi_jb_cstr(&u_idx, sname);
        }
        snprintf(kn, sizeof(kn), "encoder.block.%d.layer.0.SelfAttention.relative_attention_bias.weight", l);
        stb_add(dst, kn, 2, sh_rb, (uint64_t)(250 + l), 0.1f, 0.0f);
        tripi_jb_putc(&u_idx, ','); tripi_jb_cstr(&u_idx, kn); tripi_jb_putc(&u_idx, ':'); tripi_jb_cstr(&u_idx, sname);

        snprintf(kn, sizeof(kn), "encoder.block.%d.layer.0.layer_norm.weight", l);
        stb_add(dst, kn, 1, sh_ln, (uint64_t)(260 + l), 0.05f, 1.0f);
        tripi_jb_putc(&u_idx, ','); tripi_jb_cstr(&u_idx, kn); tripi_jb_putc(&u_idx, ':'); tripi_jb_cstr(&u_idx, sname);

        snprintf(kn, sizeof(kn), "encoder.block.%d.layer.1.DenseReluDense.wi_0.weight", l);
        stb_add(dst, kn, 2, sh_ff, (uint64_t)(270 + l), 0.12f, 0.0f);
        tripi_jb_putc(&u_idx, ','); tripi_jb_cstr(&u_idx, kn); tripi_jb_putc(&u_idx, ':'); tripi_jb_cstr(&u_idx, sname);

        snprintf(kn, sizeof(kn), "encoder.block.%d.layer.1.DenseReluDense.wi_1.weight", l);
        stb_add(dst, kn, 2, sh_ff, (uint64_t)(280 + l), 0.12f, 0.0f);
        tripi_jb_putc(&u_idx, ','); tripi_jb_cstr(&u_idx, kn); tripi_jb_putc(&u_idx, ':'); tripi_jb_cstr(&u_idx, sname);

        snprintf(kn, sizeof(kn), "encoder.block.%d.layer.1.DenseReluDense.wo.weight", l);
        stb_add(dst, kn, 2, sh_wo, (uint64_t)(290 + l), 0.12f, 0.0f);
        tripi_jb_putc(&u_idx, ','); tripi_jb_cstr(&u_idx, kn); tripi_jb_putc(&u_idx, ':'); tripi_jb_cstr(&u_idx, sname);

        snprintf(kn, sizeof(kn), "encoder.block.%d.layer.1.layer_norm.weight", l);
        stb_add(dst, kn, 1, sh_ln, (uint64_t)(300 + l), 0.05f, 1.0f);
        tripi_jb_putc(&u_idx, ','); tripi_jb_cstr(&u_idx, kn); tripi_jb_putc(&u_idx, ':'); tripi_jb_cstr(&u_idx, sname);
    }
    stb_add(&u_s2, "encoder.final_layer_norm.weight", 1, sh_ln, 350, 0.05f, 1.0f);
    tripi_jb_puts(&u_idx, ",\"encoder.final_layer_norm.weight\":\"model-00002-of-00002.safetensors\"}}");

    snprintf(p, sizeof(p), "%s/text_encoder/model-00001-of-00002.safetensors", root_dir);
    if (stb_write_file(&u_s1, p) != 0) { stb_free(&u_s1); stb_free(&u_s2); tripi_jb_free(&u_idx); return -1; }
    snprintf(p, sizeof(p), "%s/text_encoder/model-00002-of-00002.safetensors", root_dir);
    if (stb_write_file(&u_s2, p) != 0) { stb_free(&u_s1); stb_free(&u_s2); tripi_jb_free(&u_idx); return -1; }
    snprintf(p, sizeof(p), "%s/text_encoder/model.safetensors.index.json", root_dir);
    if (write_text_file(p, u_idx.buf) != 0) { stb_free(&u_s1); stb_free(&u_s2); tripi_jb_free(&u_idx); return -1; }
    stb_free(&u_s1); stb_free(&u_s2); tripi_jb_free(&u_idx);

    /* 3. Multi-Shard WanModel 3D DiT (exact #157 schema: 15 non-block + 2*27 block keys) */
    snprintf(p, sizeof(p), "%s/transformer/config.json", root_dir);
    if (write_text_file(p,
        "{\"num_layers\":2,\"num_attention_heads\":2,\"attention_head_dim\":12,"
        "\"ffn_dim\":48,\"patch_size\":[1,2,2],\"in_channels\":4,\"out_channels\":4,"
        "\"text_dim\":16,\"freq_dim\":16,\"eps\":1e-6}") != 0) return -1;

    StBuilder d_s1 = {0}, d_s2 = {0};
    TriPiJsonBuf d_idx;
    tripi_jb_init(&d_idx, 4096u);
    tripi_jb_puts(&d_idx, "{\"weight_map\":{");
    bool d_first = true;
    #define D_ADD(SB, SNAME, KEY, ND, DIMS, SEED, SC, BS) do { \
        stb_add((SB), (KEY), (ND), (DIMS), (SEED), (SC), (BS)); \
        if (!d_first) tripi_jb_putc(&d_idx, ','); \
        d_first = false; \
        tripi_jb_cstr(&d_idx, (KEY)); tripi_jb_putc(&d_idx, ':'); tripi_jb_cstr(&d_idx, (SNAME)); \
    } while (0)

    const char *ds1 = "diffusion_pytorch_model-00001-of-00002.safetensors";
    const char *ds2 = "diffusion_pytorch_model-00002-of-00002.safetensors";
    uint64_t sh_pe_w[5] = {24, 4, 1, 2, 2}, sh_d[1] = {24}, sh_d_f[2] = {24, 16};
    uint64_t sh_dd[2] = {24, 24}, sh_6d_d[2] = {144, 24}, sh_6d[1] = {144};
    uint64_t sh_sst2[3] = {1, 2, 24}, sh_po_w[2] = {16, 24}, sh_po_b[1] = {16};
    uint64_t sh_ff0[2] = {48, 24}, sh_ff0b[1] = {48}, sh_ff2[2] = {24, 48}, sh_sst6[3] = {1, 6, 24};

    D_ADD(&d_s1, ds1, "patch_embedding.weight", 5, sh_pe_w, 401, 0.1f, 0.0f);
    D_ADD(&d_s1, ds1, "patch_embedding.bias",   1, sh_d,    402, 0.02f, 0.0f);
    D_ADD(&d_s1, ds1, "condition_embedder.time_embedder.linear_1.weight", 2, sh_d_f,  403, 0.1f, 0.0f);
    D_ADD(&d_s1, ds1, "condition_embedder.time_embedder.linear_1.bias",   1, sh_d,    404, 0.02f, 0.0f);
    D_ADD(&d_s1, ds1, "condition_embedder.time_embedder.linear_2.weight", 2, sh_dd,   405, 0.1f, 0.0f);
    D_ADD(&d_s1, ds1, "condition_embedder.time_embedder.linear_2.bias",   1, sh_d,    406, 0.02f, 0.0f);
    D_ADD(&d_s1, ds1, "condition_embedder.time_proj.weight",              2, sh_6d_d, 407, 0.05f, 0.0f);
    D_ADD(&d_s1, ds1, "condition_embedder.time_proj.bias",                1, sh_6d,   408, 0.01f, 0.0f);
    D_ADD(&d_s1, ds1, "condition_embedder.text_embedder.linear_1.weight", 2, sh_d_f,  409, 0.1f, 0.0f);
    D_ADD(&d_s1, ds1, "condition_embedder.text_embedder.linear_1.bias",   1, sh_d,    410, 0.02f, 0.0f);
    D_ADD(&d_s1, ds1, "condition_embedder.text_embedder.linear_2.weight", 2, sh_dd,   411, 0.1f, 0.0f);
    D_ADD(&d_s1, ds1, "condition_embedder.text_embedder.linear_2.bias",   1, sh_d,    412, 0.02f, 0.0f);
    D_ADD(&d_s2, ds2, "scale_shift_table",                                3, sh_sst2, 413, 0.02f, 0.0f);
    D_ADD(&d_s2, ds2, "proj_out.weight",                                  2, sh_po_w, 414, 0.1f, 0.0f);
    D_ADD(&d_s2, ds2, "proj_out.bias",                                    1, sh_po_b, 415, 0.01f, 0.0f);

    for (int b = 0; b < 2; b++) {
        StBuilder *sb = (b == 0) ? &d_s1 : &d_s2;
        const char *sn = (b == 0) ? ds1 : ds2;
        char k[160];
        const char *projs[4] = { "to_q", "to_k", "to_v", "to_out.0" };
        for (int a = 1; a <= 2; a++) {
            for (int pi = 0; pi < 4; pi++) {
                snprintf(k, sizeof(k), "blocks.%d.attn%d.%s.weight", b, a, projs[pi]);
                D_ADD(sb, sn, k, 2, sh_dd, (uint64_t)(500 + b * 60 + a * 10 + pi), 0.1f, 0.0f);
                snprintf(k, sizeof(k), "blocks.%d.attn%d.%s.bias", b, a, projs[pi]);
                D_ADD(sb, sn, k, 1, sh_d, (uint64_t)(505 + b * 60 + a * 10 + pi), 0.01f, 0.0f);
            }
            snprintf(k, sizeof(k), "blocks.%d.attn%d.norm_q.weight", b, a);
            D_ADD(sb, sn, k, 1, sh_d, (uint64_t)(520 + b * 60 + a), 0.05f, 1.0f);
            snprintf(k, sizeof(k), "blocks.%d.attn%d.norm_k.weight", b, a);
            D_ADD(sb, sn, k, 1, sh_d, (uint64_t)(525 + b * 60 + a), 0.05f, 1.0f);
        }
        snprintf(k, sizeof(k), "blocks.%d.norm2.weight", b);
        D_ADD(sb, sn, k, 1, sh_d, (uint64_t)(540 + b), 0.05f, 1.0f);
        snprintf(k, sizeof(k), "blocks.%d.norm2.bias", b);
        D_ADD(sb, sn, k, 1, sh_d, (uint64_t)(545 + b), 0.01f, 0.0f);
        snprintf(k, sizeof(k), "blocks.%d.ffn.net.0.proj.weight", b);
        D_ADD(sb, sn, k, 2, sh_ff0, (uint64_t)(550 + b), 0.1f, 0.0f);
        snprintf(k, sizeof(k), "blocks.%d.ffn.net.0.proj.bias", b);
        D_ADD(sb, sn, k, 1, sh_ff0b, (uint64_t)(551 + b), 0.01f, 0.0f);
        snprintf(k, sizeof(k), "blocks.%d.ffn.net.2.weight", b);
        D_ADD(sb, sn, k, 2, sh_ff2, (uint64_t)(552 + b), 0.1f, 0.0f);
        snprintf(k, sizeof(k), "blocks.%d.ffn.net.2.bias", b);
        D_ADD(sb, sn, k, 1, sh_d, (uint64_t)(553 + b), 0.01f, 0.0f);
        snprintf(k, sizeof(k), "blocks.%d.scale_shift_table", b);
        D_ADD(sb, sn, k, 3, sh_sst6, (uint64_t)(555 + b), 0.02f, 0.0f);
    }
    #undef D_ADD
    tripi_jb_puts(&d_idx, "}}");

    snprintf(p, sizeof(p), "%s/transformer/%s", root_dir, ds1);
    if (stb_write_file(&d_s1, p) != 0) { stb_free(&d_s1); stb_free(&d_s2); tripi_jb_free(&d_idx); return -1; }
    snprintf(p, sizeof(p), "%s/transformer/%s", root_dir, ds2);
    if (stb_write_file(&d_s2, p) != 0) { stb_free(&d_s1); stb_free(&d_s2); tripi_jb_free(&d_idx); return -1; }
    snprintf(p, sizeof(p), "%s/transformer/diffusion_pytorch_model.safetensors.index.json", root_dir);
    if (write_text_file(p, d_idx.buf) != 0) { stb_free(&d_s1); stb_free(&d_s2); tripi_jb_free(&d_idx); return -1; }
    stb_free(&d_s1); stb_free(&d_s2); tripi_jb_free(&d_idx);

    /* 4. Tiny Causal 3D AutoencoderKLWan VAE (z_dim=4, base_dim=4, dim_mult=[1,2,4,4], num_res_blocks=1) */
    snprintf(p, sizeof(p), "%s/vae/config.json", root_dir);
    if (write_text_file(p,
        "{\"z_dim\":4,\"base_dim\":4,\"dim_mult\":[1,2,4,4],\"num_res_blocks\":1,"
        "\"temperal_downsample\":[false,true,true],"
        "\"latents_mean\":[-0.1,0.2,-0.15,0.05],"
        "\"latents_std\":[1.2,0.9,1.1,1.3]}") != 0) return -1;

    StBuilder vb = {0};
    uint64_t seed = 900;
    #define V_GAMMA(KEY, C) do { \
        uint64_t _d[4] = {(uint64_t)(C), 1, 1, 1}; \
        stb_add(&vb, (KEY), 4, _d, seed++, 0.08f, 1.0f); \
    } while (0)
    #define V_C3(KEYW, KEYB, CO, CI, KT, KH, KW) do { \
        uint64_t _dw[5] = {(uint64_t)(CO),(uint64_t)(CI),(uint64_t)(KT),(uint64_t)(KH),(uint64_t)(KW)}; \
        uint64_t _db[1] = {(uint64_t)(CO)}; \
        stb_add(&vb, (KEYW), 5, _dw, seed++, 0.08f, 0.0f); \
        stb_add(&vb, (KEYB), 1, _db, seed++, 0.02f, 0.0f); \
    } while (0)
    #define V_C2(KEYW, KEYB, CO, CI, KH, KW) do { \
        uint64_t _dw[4] = {(uint64_t)(CO),(uint64_t)(CI),(uint64_t)(KH),(uint64_t)(KW)}; \
        uint64_t _db[1] = {(uint64_t)(CO)}; \
        stb_add(&vb, (KEYW), 4, _dw, seed++, 0.08f, 0.0f); \
        stb_add(&vb, (KEYB), 1, _db, seed++, 0.02f, 0.0f); \
    } while (0)
    #define V_RES(PFX, CI, CO) do { \
        char _k1[160], _k2[160]; \
        snprintf(_k1, sizeof(_k1), "%s.norm1.gamma", (PFX)); V_GAMMA(_k1, (CI)); \
        snprintf(_k1, sizeof(_k1), "%s.conv1.weight", (PFX)); \
        snprintf(_k2, sizeof(_k2), "%s.conv1.bias",   (PFX)); V_C3(_k1, _k2, (CO), (CI), 3, 3, 3); \
        snprintf(_k1, sizeof(_k1), "%s.norm2.gamma", (PFX)); V_GAMMA(_k1, (CO)); \
        snprintf(_k1, sizeof(_k1), "%s.conv2.weight", (PFX)); \
        snprintf(_k2, sizeof(_k2), "%s.conv2.bias",   (PFX)); V_C3(_k1, _k2, (CO), (CO), 3, 3, 3); \
        if ((CI) != (CO)) { \
            snprintf(_k1, sizeof(_k1), "%s.conv_shortcut.weight", (PFX)); \
            snprintf(_k2, sizeof(_k2), "%s.conv_shortcut.bias",   (PFX)); V_C3(_k1, _k2, (CO), (CI), 1, 1, 1); \
        } \
    } while (0)

    V_C3("post_quant_conv.weight", "post_quant_conv.bias", 4, 4, 1, 1, 1);
    V_C3("decoder.conv_in.weight", "decoder.conv_in.bias", 16, 4, 3, 3, 3);
    V_RES("decoder.mid_block.resnets.0", 16, 16);
    {
        uint64_t g3[3] = {16, 1, 1};
        stb_add(&vb, "decoder.mid_block.attentions.0.norm.gamma", 3, g3, seed++, 0.05f, 1.0f);
    }
    V_C2("decoder.mid_block.attentions.0.to_qkv.weight", "decoder.mid_block.attentions.0.to_qkv.bias", 48, 16, 1, 1);
    V_C2("decoder.mid_block.attentions.0.proj.weight",   "decoder.mid_block.attentions.0.proj.bias",   16, 16, 1, 1);
    V_RES("decoder.mid_block.resnets.1", 16, 16);

    static const int mults[4] = {4, 4, 2, 1};
    static const bool has_tc[4] = {true, true, false, false};
    int cur_in = 16;
    for (int u = 0; u < 4; u++) {
        int out_c = 4 * mults[u];
        for (int r = 0; r < 2; r++) {
            char pfx[128];
            snprintf(pfx, sizeof(pfx), "decoder.up_blocks.%d.resnets.%d", u, r);
            V_RES(pfx, cur_in, out_c);
            cur_in = out_c;
        }
        if (u < 3) {
            char kw[160], kb[160];
            if (has_tc[u]) {
                snprintf(kw, sizeof(kw), "decoder.up_blocks.%d.upsamplers.0.time_conv.weight", u);
                snprintf(kb, sizeof(kb), "decoder.up_blocks.%d.upsamplers.0.time_conv.bias", u);
                V_C3(kw, kb, out_c * 2, out_c, 3, 1, 1);
            }
            int next_c = out_c / 2;
            snprintf(kw, sizeof(kw), "decoder.up_blocks.%d.upsamplers.0.resample.1.weight", u);
            snprintf(kb, sizeof(kb), "decoder.up_blocks.%d.upsamplers.0.resample.1.bias", u);
            V_C2(kw, kb, next_c, out_c, 3, 3);
            cur_in = next_c;
        }
    }
    V_GAMMA("decoder.norm_out.gamma", 4);
    V_C3("decoder.conv_out.weight", "decoder.conv_out.bias", 3, 4, 3, 3, 3);
    #undef V_GAMMA
    #undef V_C3
    #undef V_C2
    #undef V_RES

    snprintf(p, sizeof(p), "%s/vae/diffusion_pytorch_model.safetensors", root_dir);
    int vrc = stb_write_file(&vb, p);
    stb_free(&vb);
    return vrc;
}

/* ============================================================================
 * Suite 1: Multi-Shard UMT5-XXL Load, Encode, Cancel & BF16 Residency
 * ============================================================================ */

static void test_suite1_umt5_sharded(const char *model_dir) {
    char err[256] = {0};
    CHECK(tripi_wan21_is_model_dir(model_dir), "tripi_wan21_is_model_dir detects model root");

    TriPiWan21Umt5 *enc = tripi_wan21_umt5_load(model_dir, NULL, 2, err, sizeof(err));
    CHECK(enc != NULL, "multi-shard UMT5 loads cleanly via model.safetensors.index.json");
    if (!enc) return;

    TriPiWan21Umt5Config cfg;
    tripi_wan21_umt5_get_config(enc, &cfg);
    CHECK(cfg.d_model == 16 && cfg.num_layers == 2 && cfg.vocab_size == 32, "UMT5 config parsed");
    CHECK(tripi_wan21_umt5_weight_bytes(enc) > 0u, "UMT5 weight residency tracked");

    float emb_a[16 * 16], emb_b[16 * 16];
    int ntok_a = 0, ntok_b = 0;
    TriPiVideoError rc = tripi_wan21_umt5_encode(enc, "a cat sunset", 16, NULL,
                                                 emb_a, &ntok_a, err, sizeof(err));
    CHECK(rc == TRIPI_VIDEO_OK && ntok_a >= 3 && ntok_a < 16, "UMT5 encodes prompt via T5 Unigram SPM");

    rc = tripi_wan21_umt5_encode(enc, "a dog ocean", 16, NULL, emb_b, &ntok_b, err, sizeof(err));
    CHECK(rc == TRIPI_VIDEO_OK && ntok_b >= 3, "UMT5 encodes second prompt");

    bool finite = true, zero_pad_ok = true;
    double diff = 0.0;
    for (int s = 0; s < 16; s++) {
        for (int d = 0; d < 16; d++) {
            float va = emb_a[s * 16 + d], vb = emb_b[s * 16 + d];
            if (!isfinite(va) || !isfinite(vb)) finite = false;
            if (s >= ntok_a && va != 0.0f) zero_pad_ok = false;
            diff += fabs((double)va - (double)vb);
        }
    }
    CHECK(finite, "UMT5 outputs are all finite");
    CHECK(zero_pad_ok, "UMT5 zero-pads positions >= seq_len");
    CHECK(diff > 1e-3, "distinct prompts produce distinct UMT5 embeddings");

    /* Pre-cancelled encode aborts cleanly */
    TriPiVideoCancelToken ctok;
    tripi_video_cancel_init(&ctok);
    tripi_video_cancel_signal(&ctok);
    rc = tripi_wan21_umt5_encode(enc, "a cat", 16, &ctok, emb_a, NULL, err, sizeof(err));
    CHECK(rc == TRIPI_VIDEO_ERR_CANCELLED, "UMT5 honors cooperative TriPiVideoCancelToken");

    tripi_wan21_umt5_free(enc);

    /* spiece.model protobuf fallback (no tokenizer.json in separate tok_dir) */
    char spm_dir[1056], spm_file[1088];
    snprintf(spm_dir, sizeof(spm_dir), "%s/spm_only", model_dir);
    if (mkdir(spm_dir, 0755) == 0) {
        /* Valid ModelProto with 4 SentencePiece entries: <pad>, </s>, <unk>, \xe2\x96\x81cat */
        static const uint8_t spm_pb[] = {
            0x0a, 0x0c, 0x0a, 0x05, '<','p','a','d','>', 0x15, 0x00,0x00,0x00,0x00,
            0x0a, 0x0b, 0x0a, 0x04, '<','/','s','>',     0x15, 0x00,0x00,0x00,0x00,
            0x0a, 0x0c, 0x0a, 0x05, '<','u','n','k','>', 0x15, 0x00,0x00,0x00,0x00,
            0x0a, 0x0d, 0x0a, 0x06, 0xe2,0x96,0x81,'c','a','t', 0x15, 0x00,0x00,0x80,0xbf
        };
        snprintf(spm_file, sizeof(spm_file), "%s/spiece.model", spm_dir);
        FILE *sf = fopen(spm_file, "wb");
        if (sf) {
            fwrite(spm_pb, 1u, sizeof(spm_pb), sf);
            fclose(sf);
        }
        TriPiWan21Umt5 *enc_spm = tripi_wan21_umt5_load(model_dir, spm_dir, 1, err, sizeof(err));
        CHECK(enc_spm != NULL, "UMT5 loads cleanly with spiece.model fallback (no tokenizer.json)");
        if (enc_spm) {
            int ntok_s = 0;
            rc = tripi_wan21_umt5_encode(enc_spm, "cat", 8, NULL, emb_a, &ntok_s, err, sizeof(err));
            CHECK(rc == TRIPI_VIDEO_OK && ntok_s == 2, "spiece.model encodes 'cat' -> [cat, </s>]");
            tripi_wan21_umt5_free(enc_spm);
        }
    }
}

/* ============================================================================
 * Suite 2: WanModel 3D DiT (3D RoPE, UniPC, Euler, TeaCache, Cancel)
 * ============================================================================ */

typedef struct {
    TriPiVideoCancelToken *tok;
    uint32_t               cancel_after_step;
    uint32_t               progress_calls;
} CancelAfterStepCtx;

static void cancel_after_step_cb(const TriPiVideoProgress *p, void *user) {
    CancelAfterStepCtx *c = (CancelAfterStepCtx *)user;
    if (!c || !p) return;
    c->progress_calls++;
    if (p->phase == TRIPI_VIDEO_PHASE_DENOISE && p->current_step >= c->cancel_after_step) {
        tripi_video_cancel_signal(c->tok);
    }
}

static void test_suite2_dit_rope_samplers_teacache_cancel(const char *model_dir) {
    char err[256] = {0};

    /* 1. FlowMatch sigma schedule (flow_shift = 3.0) */
    float sig3[11], sig1[11];
    tripi_wan21_flow_sigmas(10, 3.0f, sig3);
    tripi_wan21_flow_sigmas(10, 1.0f, sig1);
    bool mono = (fabsf(sig3[0] - 1.0f) < 1e-5f) && (sig3[10] == 0.0f);
    for (int i = 0; i < 10; i++) {
        if (sig3[i] <= sig3[i + 1]) mono = false;
    }
    CHECK(mono, "FlowMatch sigmas monotonically decrease from 1.0 to 0.0");
    CHECK(sig3[5] > sig1[5] + 0.1f, "flow_shift=3.0 shifts intermediate sigmas upward vs shift=1.0");

    /* 2. 3D Factorized RoPE (t, h, w) unit-circle & axis factorization */
    float rc[2 * 2 * 2 * 6], rs[2 * 2 * 2 * 6]; /* head_dim=12 -> half=6 (d_t=4, d_h=4, d_w=4 -> 2,2,2) */
    tripi_wan21_rope_3d_precompute(2, 2, 2, 12, 10000.0f, rc, rs);
    bool unit_ok = true;
    for (int i = 0; i < 8 * 6; i++) {
        if (fabsf(rc[i] * rc[i] + rs[i] * rs[i] - 1.0f) > 1e-5f) unit_ok = false;
    }
    CHECK(unit_ok, "3D RoPE cos^2 + sin^2 == 1.0 everywhere");
    /* Token (0,0,0) has cos=1, sin=0; token (1,0,0) changes t-subspace [0..1] but keeps h/w [2..5] identical */
    CHECK(fabsf(rc[0] - 1.0f) < 1e-6f && fabsf(rs[0]) < 1e-6f, "3D RoPE origin is identity");
    CHECK(fabsf(rs[4 * 6 + 0]) > 0.1f && fabsf(rs[4 * 6 + 2]) < 1e-6f && fabsf(rs[4 * 6 + 4]) < 1e-6f,
          "3D RoPE t-offset rotates only temporal subspace");
    CHECK(fabsf(rs[2 * 6 + 0]) < 1e-6f && fabsf(rs[2 * 6 + 2]) > 0.1f && fabsf(rs[2 * 6 + 4]) < 1e-6f,
          "3D RoPE h-offset rotates only height subspace");
    CHECK(fabsf(rs[1 * 6 + 0]) < 1e-6f && fabsf(rs[1 * 6 + 2]) < 1e-6f && fabsf(rs[1 * 6 + 4]) > 0.1f,
          "3D RoPE w-offset rotates only width subspace");

    /* 3. Load multi-shard WanModel 3D DiT */
    TriPiWan21Dit *dit = tripi_wan21_dit_load(model_dir, 2, err, sizeof(err));
    CHECK(dit != NULL, "multi-shard WanModel 3D DiT loads exact #157 schema");
    if (!dit) return;
    CHECK(tripi_wan21_dit_weight_bytes(dit) > 0u, "DiT BF16 weight bytes tracked");

    float cond[8 * 16], uncond[8 * 16];
    for (int i = 0; i < 8 * 16; i++) {
        cond[i]   = det_val(777, (size_t)i, 0.5f);
        uncond[i] = det_val(888, (size_t)i, 0.5f);
    }

    const int lat_t = 2, lat_h = 4, lat_w = 4; /* [4, 2, 4, 4] = 128 floats */
    float lat_unipc_a[128], lat_unipc_b[128], lat_euler[128], lat_tc[128];

    TriPiWan21GenConfig cfg;
    tripi_wan21_config_default(&cfg);
    cfg.steps     = 5u;
    cfg.cfg_scale = 3.0f;
    cfg.seed      = 12345ULL;
    cfg.use_unipc = true;

    TriPiWan21Stats st_a = {0}, st_b = {0}, st_e = {0}, st_tc = {0};
    CHECK(tripi_wan21_dit_denoise(dit, cond, uncond, 8, lat_t, lat_h, lat_w, &cfg,
                                  lat_unipc_a, &st_a, err, sizeof(err)) == TRIPI_VIDEO_OK,
          "WanModel UniPC-BH2 CFG denoise succeeds");
    CHECK(st_a.steps_executed == 5u && st_a.teacache_skipped == 0u,
          "UniPC ran all 5 steps with TeaCache OFF by default");

    /* Deterministic reproducibility with same seed */
    CHECK(tripi_wan21_dit_denoise(dit, cond, uncond, 8, lat_t, lat_h, lat_w, &cfg,
                                  lat_unipc_b, &st_b, err, sizeof(err)) == TRIPI_VIDEO_OK,
          "second UniPC run succeeds");
    bool exact_det = true, all_fin = true;
    for (int i = 0; i < 128; i++) {
        if (!isfinite(lat_unipc_a[i])) all_fin = false;
        if (lat_unipc_a[i] != lat_unipc_b[i]) exact_det = false;
    }
    CHECK(all_fin && exact_det, "WanModel UniPC output is finite and bit-identical for same seed");

    /* Euler sampler */
    cfg.use_unipc = false;
    CHECK(tripi_wan21_dit_denoise(dit, cond, uncond, 8, lat_t, lat_h, lat_w, &cfg,
                                  lat_euler, &st_e, err, sizeof(err)) == TRIPI_VIDEO_OK,
          "WanModel Euler CFG denoise succeeds");
    double eu_diff = 0.0;
    for (int i = 0; i < 128; i++) eu_diff += fabs((double)lat_euler[i] - (double)lat_unipc_a[i]);
    CHECK(eu_diff > 1e-5, "UniPC-BH2 multistep diverges cleanly from 1st-order Euler");

    /* Opt-in TeaCache skips intermediate steps while keeping output finite */
    cfg.use_unipc       = true;
    cfg.teacache_thresh = 10.0f; /* high threshold guarantees intermediate step skip on tiny weights */
    CHECK(tripi_wan21_dit_denoise(dit, cond, uncond, 8, lat_t, lat_h, lat_w, &cfg,
                                  lat_tc, &st_tc, err, sizeof(err)) == TRIPI_VIDEO_OK,
          "WanModel opt-in TeaCache denoise succeeds");
    CHECK(st_tc.steps_executed == 5u && st_tc.teacache_skipped >= 1u && st_tc.teacache_skipped <= 3u,
          "TeaCache skips intermediate steps while always computing first & last step");

    /* Cooperative cancel token mid-denoising (cancel after step 1 of 5) */
    TriPiVideoCancelToken ctok;
    tripi_video_cancel_init(&ctok);
    CancelAfterStepCtx cctx = { &ctok, 1u, 0u };
    cfg.teacache_thresh = 0.0f;
    cfg.cancel          = &ctok;
    cfg.on_progress     = cancel_after_step_cb;
    cfg.progress_ctx    = &cctx;
    TriPiWan21Stats st_cancel = {0};
    TriPiVideoError crc = tripi_wan21_dit_denoise(dit, cond, uncond, 8, lat_t, lat_h, lat_w,
                                                  &cfg, lat_tc, &st_cancel, err, sizeof(err));
    CHECK(crc == TRIPI_VIDEO_ERR_CANCELLED && st_cancel.steps_executed == 1u && cctx.progress_calls == 1u,
          "cooperative cancel token interrupts DiT cleanly right after step 1");

    tripi_wan21_dit_free(dit);
}

/* ============================================================================
 * Suite 3: Causal 3D AutoencoderKLWan VAE (feat_cache Chunked == Full Causal!)
 * ============================================================================ */

static void test_suite3_causal_3d_vae_feat_cache_parity(const char *model_dir) {
    char err[256] = {0};
    TriPiWan21Vae *vae = tripi_wan21_vae_load(model_dir, 2, err, sizeof(err));
    CHECK(vae != NULL, "Causal 3D AutoencoderKLWan VAE loads cleanly");
    if (!vae) return;

    CHECK(tripi_wan21_vae_output_frames(vae, 1) == 1 &&
          tripi_wan21_vae_output_frames(vae, 2) == 5 &&
          tripi_wan21_vae_output_frames(vae, 3) == 9,
          "AutoencoderKLWan causal frame count formula 1 + 4*(T_lat - 1) exact");

    const int lat_t = 3, lat_h = 4, lat_w = 4; /* out: 9 frames of 32x32 RGB */
    const int out_t = 9, out_h = 32, out_w = 32;
    size_t lat_n = (size_t)4 * lat_t * lat_h * lat_w;
    size_t rgb_n = (size_t)out_t * out_h * out_w * 3u;

    float *lat   = (float *)malloc(lat_n * sizeof(float));
    float *full  = (float *)malloc(rgb_n * sizeof(float));
    float *chk1  = (float *)malloc(rgb_n * sizeof(float));
    float *chk2  = (float *)malloc(rgb_n * sizeof(float));
    float *tiled = (float *)malloc(rgb_n * sizeof(float));
    uint8_t *u8  = (uint8_t *)malloc(rgb_n);
    for (size_t i = 0u; i < lat_n; i++) lat[i] = det_val(2025, i, 0.7f);

    TriPiWan21VaeDecodeOpts opts;
    tripi_wan21_vae_decode_opts_default(&opts);

    /* 1. Full unchunked causal 3D decode */
    opts.use_feat_cache = false;
    CHECK(tripi_wan21_vae_decode(vae, lat, lat_t, lat_h, lat_w, &opts, full, NULL, err, sizeof(err))
              == TRIPI_VIDEO_OK,
          "full causal 3D VAE decode succeeds");

    /* 2. Streaming feat_cache chunked decode (1 frame then 1-latent=4-pixel chunks) */
    opts.use_feat_cache     = true;
    opts.temporal_chunk_lat = 1;
    CHECK(tripi_wan21_vae_decode(vae, lat, lat_t, lat_h, lat_w, &opts, chk1, u8, err, sizeof(err))
              == TRIPI_VIDEO_OK,
          "feat_cache 1+4-frame chunked 3D VAE decode succeeds");

    /* 3. Streaming feat_cache chunked decode (1 frame then 2-latent=8-pixel chunk) */
    opts.temporal_chunk_lat = 2;
    CHECK(tripi_wan21_vae_decode(vae, lat, lat_t, lat_h, lat_w, &opts, chk2, NULL, err, sizeof(err))
              == TRIPI_VIDEO_OK,
          "feat_cache 1+8-frame chunked 3D VAE decode succeeds");

    double max_err_1 = 0.0, max_err_2 = 0.0;
    bool all_fin = true;
    for (size_t i = 0u; i < rgb_n; i++) {
        if (!isfinite(full[i]) || !isfinite(chk1[i]) || !isfinite(chk2[i])) all_fin = false;
        double e1 = fabs((double)chk1[i] - (double)full[i]);
        double e2 = fabs((double)chk2[i] - (double)full[i]);
        if (e1 > max_err_1) max_err_1 = e1;
        if (e2 > max_err_2) max_err_2 = e2;
    }
    CHECK(all_fin, "all 3D VAE decoded pixel values are finite");
    CHECK(max_err_1 < 1e-4, "feat_cache (1+4-frame) chunked decode matches full causal decode (<1e-4)");
    CHECK(max_err_2 < 1e-4, "feat_cache (1+8-frame) chunked decode matches full causal decode (<1e-4)");

    /* 4. Spatial tiling driven by tripi_video_plan_spatial_tiles() */
    opts.temporal_chunk_lat       = 1;
    opts.use_spatial_tiling       = true;
    opts.spatial_tile_lat_w       = 2u;
    opts.spatial_tile_lat_h       = 2u;
    opts.spatial_tile_lat_overlap = 1u;
    CHECK(tripi_wan21_vae_decode(vae, lat, lat_t, lat_h, lat_w, &opts, tiled, NULL, err, sizeof(err))
              == TRIPI_VIDEO_OK,
          "spatially tiled + feat_cache 3D VAE decode succeeds");
    bool tiled_fin = true;
    for (size_t i = 0u; i < rgb_n; i++) {
        if (!isfinite(tiled[i]) || tiled[i] < -1.0001f || tiled[i] > 1.0001f) tiled_fin = false;
    }
    CHECK(tiled_fin, "spatially tiled 3D VAE output is finite and clamped to [-1, 1]");

    /* 5. Cooperative cancel token */
    TriPiVideoCancelToken ctok;
    tripi_video_cancel_init(&ctok);
    tripi_video_cancel_signal(&ctok);
    opts.cancel = &ctok;
    CHECK(tripi_wan21_vae_decode(vae, lat, lat_t, lat_h, lat_w, &opts, tiled, NULL, err, sizeof(err))
              == TRIPI_VIDEO_ERR_CANCELLED,
          "3D VAE honors cooperative cancel token");

    free(lat); free(full); free(chk1); free(chk2); free(tiled); free(u8);
    tripi_wan21_vae_free(vae);
}

/* ============================================================================
 * Suite 4: End-to-End Phase-Sequential Pipeline Residency Audit
 * ============================================================================ */

typedef struct {
    TriPiWan21StageEvent events[16];
    uint64_t             s1[16], s2[16], s3[16];
    int                  count;
} StageAuditLog;

static void stage_audit_cb(TriPiWan21StageEvent ev, uint64_t s1, uint64_t s2, uint64_t s3, void *user) {
    StageAuditLog *log = (StageAuditLog *)user;
    if (!log || log->count >= 16) return;
    int i = log->count++;
    log->events[i] = ev;
    log->s1[i] = s1;
    log->s2[i] = s2;
    log->s3[i] = s3;
}

static void test_suite4_phase_sequential_residency(const char *model_dir) {
    char err[256] = {0};
    StageAuditLog audit;
    memset(&audit, 0, sizeof(audit));

    TriPiWan21GenConfig cfg;
    tripi_wan21_config_default(&cfg);
    cfg.prompt       = "a cat sunset";
    cfg.negative_prompt = "dog";
    cfg.width        = 32u;
    cfg.height       = 32u;
    cfg.n_frames     = 5u;
    cfg.fps          = 16u;
    cfg.steps        = 3u;
    cfg.cfg_scale    = 3.0f;
    cfg.text_max_len = 16u;
    cfg.n_threads    = 2;
    cfg.format       = TRIPI_VIDEO_FMT_AVI_MJPEG;
    cfg.on_stage     = stage_audit_cb;
    cfg.stage_ctx    = &audit;

    TriPiVideoAsyncOutput out;
    TriPiWan21Stats stats;
    TriPiVideoError rc = tripi_wan21_generate(model_dir, &cfg, &out, &stats, err, sizeof(err));
    CHECK(rc == TRIPI_VIDEO_OK, "end-to-end phase-sequential tripi_wan21_generate succeeds");

    /* Strict phase-sequential residency proof: NEVER two stages resident simultaneously! */
    CHECK(audit.count == 6, "exact 6 stage load/unload transitions observed");
    if (audit.count == 6) {
        CHECK(audit.events[0] == TRIPI_WAN21_STAGE_UMT5_LOADED &&
              audit.s1[0] > 0u && audit.s2[0] == 0u && audit.s3[0] == 0u,
              "Stage 1 UMT5 loaded alone");
        CHECK(audit.events[1] == TRIPI_WAN21_STAGE_UMT5_FREED &&
              audit.s1[1] == 0u && audit.s2[1] == 0u && audit.s3[1] == 0u,
              "Stage 1 UMT5 completely freed BEFORE Stage 2 loads");
        CHECK(audit.events[2] == TRIPI_WAN21_STAGE_DIT_LOADED &&
              audit.s1[2] == 0u && audit.s2[2] > 0u && audit.s3[2] == 0u,
              "Stage 2 DiT loaded alone");
        CHECK(audit.events[3] == TRIPI_WAN21_STAGE_DIT_FREED &&
              audit.s1[3] == 0u && audit.s2[3] == 0u && audit.s3[3] == 0u,
              "Stage 2 DiT completely freed BEFORE Stage 3 loads");
        CHECK(audit.events[4] == TRIPI_WAN21_STAGE_VAE_LOADED &&
              audit.s1[4] == 0u && audit.s2[4] == 0u && audit.s3[4] > 0u,
              "Stage 3 3D VAE loaded alone");
        CHECK(audit.events[5] == TRIPI_WAN21_STAGE_VAE_FREED &&
              audit.s1[5] == 0u && audit.s2[5] == 0u && audit.s3[5] == 0u,
              "Stage 3 3D VAE completely freed before return");
    }

    uint64_t max_single = stats.stage1_weight_bytes;
    if (stats.stage2_weight_bytes > max_single) max_single = stats.stage2_weight_bytes;
    if (stats.stage3_weight_bytes > max_single) max_single = stats.stage3_weight_bytes;
    CHECK(stats.simultaneous_peak_weight_bytes == max_single,
          "simultaneous_peak_weight_bytes equals max single stage (zero cross-stage overlap)");
    CHECK(out.data && out.data_len > 256u && memcmp(out.data, "RIFF", 4u) == 0 &&
          memcmp(out.data + 8u, "AVI ", 4u) == 0,
          "generated output is valid RIFF/AVI container");
    CHECK(out.poster_png && out.poster_png_len > 32u &&
          memcmp(out.poster_png, "\x89PNG\r\n\x1a\n", 8u) == 0,
          "generated poster_png is valid PNG");
    CHECK(strlen(out.sha256_hex) == 64u, "output SHA-256 populated");

    /* Verify Wan 2.1 1.3B LPDDR5 pre-load memory budget admission on 32 GiB CIX P1 */
    TriPiVideoModelSpec wspec;
    tripi_video_model_spec_wan21_1_3b(&wspec);
    TriPiVideoMemLimits wlim;
    tripi_video_mem_limits_default(&wlim);
    TriPiVideoJobRequest wreq;
    memset(&wreq, 0, sizeof(wreq));
    wreq.width = 480u; wreq.height = 320u; wreq.n_frames = 17u; wreq.fps = 16u;
    wreq.spatial_tile_w = 256u; wreq.spatial_tile_h = 256u; wreq.use_cfg = true;
    TriPiVideoMemBudget wbud;
    CHECK(tripi_video_estimate_budget(&wspec, &wreq, &wlim, &wbud, err, sizeof(err)) == TRIPI_VIDEO_OK &&
          wbud.admitted && wbud.total_required_bytes <= 24ULL * 1024ULL * 1024ULL * 1024ULL,
          "Wan 2.1 1.3B 480x320x17 admits within <= 24 GiB LPDDR5 envelope");

    tripi_video_async_output_free(&out);
}

/* ============================================================================
 * Suite 5: Pure-C11 MJPEG-in-AVI (stbi JPEG Decode!), PNG Seq & ffmpeg Guard
 * ============================================================================ */

static uint32_t rd_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void test_suite5_muxers_and_guards(const char *tmp_root) {
    char err[256] = {0};
    const uint32_t nf = 5u, w = 32u, h = 24u, fps = 16u;
    size_t frame_bytes = (size_t)w * (size_t)h * 3u;
    uint8_t *frames = (uint8_t *)malloc((size_t)nf * frame_bytes);

    /* Colorful smooth gradient animation */
    for (uint32_t f = 0u; f < nf; f++) {
        for (uint32_t y = 0u; y < h; y++) {
            for (uint32_t x = 0u; x < w; x++) {
                uint8_t *px = frames + (size_t)f * frame_bytes + ((size_t)y * (size_t)w + (size_t)x) * 3u;
                px[0] = (uint8_t)((x * 7u + f * 25u) & 0xFFu);
                px[1] = (uint8_t)((y * 9u + f * 15u) & 0xFFu);
                px[2] = (uint8_t)(40u + (x + y) * 3u);
            }
        }
    }

    /* 1. Pure-C11 MJPEG-in-AVI mux + full header/index/JPEG roundtrip verification */
    uint8_t *avi = NULL;
    size_t avi_len = 0u;
    CHECK(tripi_wan21_mux_avi_mjpeg(frames, nf, w, h, fps, 92, NULL,
                                    &avi, &avi_len, err, sizeof(err)) == TRIPI_VIDEO_OK,
          "pure-C11 MJPEG-in-AVI mux succeeds");
    CHECK(avi && avi_len > 256u, "AVI buffer non-empty");
    CHECK(memcmp(avi, "RIFF", 4u) == 0 && rd_le32(avi + 4u) == (uint32_t)(avi_len - 8u) &&
          memcmp(avi + 8u, "AVI ", 4u) == 0,
          "AVI RIFF header & exact file size valid");
    CHECK(memcmp(avi + 12u, "LIST", 4u) == 0 && memcmp(avi + 20u, "hdrl", 4u) == 0 &&
          memcmp(avi + 24u, "avih", 4u) == 0,
          "AVI hdrl/avih header valid");
    CHECK(rd_le32(avi + 32u + 16u) == nf && rd_le32(avi + 32u + 32u) == w &&
          rd_le32(avi + 32u + 36u) == h,
          "avih frame count and dimensions exact");

    /* Locate movi & idx1, decode EVERY embedded JPEG frame using stb_image! */
    size_t pos = 12u + 8u + rd_le32(avi + 16u); /* right after LIST hdrl */
    CHECK(pos + 12u < avi_len && memcmp(avi + pos, "LIST", 4u) == 0 &&
          memcmp(avi + pos + 8u, "movi", 4u) == 0,
          "LIST movi chunk positioned cleanly after hdrl");
    uint32_t movi_size = rd_le32(avi + pos + 4u);
    size_t movi_base = pos + 8u; /* start of 'movi' tag */
    size_t idx1_pos  = pos + 8u + movi_size;
    CHECK(idx1_pos + 8u + 16u * nf == avi_len &&
          memcmp(avi + idx1_pos, "idx1", 4u) == 0 &&
          rd_le32(avi + idx1_pos + 4u) == 16u * nf,
          "idx1 index chunk matches exact end of AVI");

    double worst_psnr = 999.0;
    bool all_jpegs_valid = true;
    for (uint32_t f = 0u; f < nf; f++) {
        const uint8_t *ie = avi + idx1_pos + 8u + (size_t)f * 16u;
        uint32_t off = rd_le32(ie + 8u);
        uint32_t len = rd_le32(ie + 12u);
        const uint8_t *chunk = avi + movi_base + off;
        if (memcmp(ie, "00dc", 4u) != 0 || memcmp(chunk, "00dc", 4u) != 0 ||
            rd_le32(chunk + 4u) != len || len < 4u) {
            all_jpegs_valid = false;
            break;
        }
        const uint8_t *jpg = chunk + 8u;
        if (jpg[0] != 0xFFu || jpg[1] != 0xD8u || jpg[len - 2u] != 0xFFu || jpg[len - 1u] != 0xD9u) {
            all_jpegs_valid = false;
            break;
        }
        int dw = 0, dh = 0, dc = 0;
        unsigned char *dec = stbi_load_from_memory(jpg, (int)len, &dw, &dh, &dc, 3);
        if (!dec || dw != (int)w || dh != (int)h) {
            stbi_image_free(dec);
            all_jpegs_valid = false;
            break;
        }
        double sq = 0.0;
        const uint8_t *ref = frames + (size_t)f * frame_bytes;
        for (size_t i = 0u; i < frame_bytes; i++) {
            double d = (double)dec[i] - (double)ref[i];
            sq += d * d;
        }
        double mse = sq / (double)frame_bytes;
        double psnr = (mse <= 1e-9) ? 100.0 : 10.0 * log10((255.0 * 255.0) / mse);
        if (psnr < worst_psnr) worst_psnr = psnr;
        stbi_image_free(dec);
    }
    CHECK(all_jpegs_valid, "all 5 AVI MJPEG frames have valid SOI/EOI/idx1 and decode via stb_image");
    CHECK(worst_psnr > 28.0, "pure-C11 JPEG roundtrip PSNR > 28 dB on all frames");
    free(avi);

    /* 2. PNG-sequence export */
    char png_dir[1024];
    snprintf(png_dir, sizeof(png_dir), "%s/png_seq", tmp_root);
    CHECK(tripi_wan21_export_png_sequence(frames, nf, w, h, png_dir, NULL, err, sizeof(err))
              == TRIPI_VIDEO_OK,
          "PNG sequence export succeeds");
    char f0_path[1056];
    snprintf(f0_path, sizeof(f0_path), "%s/frame_0000.png", png_dir);
    int pw = 0, ph = 0, pc = 0;
    unsigned char *dec_png = stbi_load(f0_path, &pw, &ph, &pc, 3);
    CHECK(dec_png != NULL && pw == (int)w && ph == (int)h &&
          memcmp(dec_png, frames, frame_bytes) == 0,
          "exported frame_0000.png round-trips bit-exact via stb_image");
    stbi_image_free(dec_png);

    /* 3. Opt-in --allow-ffmpeg-mux fail-closed + shell-injection rejection + Linlon VPU guard */
    char mp4_path[1024];
    snprintf(mp4_path, sizeof(mp4_path), "%s/out.mp4", tmp_root);
    CHECK(tripi_wan21_mux_ffmpeg_mp4(frames, nf, w, h, fps, mp4_path, NULL, false, NULL, NULL,
                                     err, sizeof(err)) == TRIPI_VIDEO_ERR_CODEC_UNSUPPORTED,
          "ffmpeg MP4 mux fails closed when allow_ffmpeg_mux=false (default OFF)");
    CHECK(tripi_wan21_mux_ffmpeg_mp4(frames, nf, w, h, fps, "/tmp/bad;id.mp4", NULL, true, NULL, NULL,
                                     err, sizeof(err)) == TRIPI_VIDEO_ERR_INVALID_ARG,
          "ffmpeg MP4 mux rejects shell metacharacters in output path");
    CHECK(tripi_wan21_mux_ffmpeg_mp4(frames, nf, w, h, fps, "-option-inject.mp4", NULL, true, NULL, NULL,
                                     err, sizeof(err)) == TRIPI_VIDEO_ERR_INVALID_ARG,
          "ffmpeg MP4 mux rejects leading-dash option injection");
    CHECK(tripi_wan21_mux_ffmpeg_mp4(frames, nf, w, h, fps, "/tmp/../escape.mp4", NULL, true, NULL, NULL,
                                     err, sizeof(err)) == TRIPI_VIDEO_ERR_INVALID_ARG,
          "ffmpeg MP4 mux rejects path traversal");

    TriPiVideoCodecPolicy vpu_pol;
    tripi_video_codec_policy_default(&vpu_pol);
    vpu_pol.default_output_path = TRIPI_VIDEO_HW_LINLON_VPU; /* unverified! */
    CHECK(tripi_wan21_mux_ffmpeg_mp4(frames, nf, w, h, fps, mp4_path, NULL, true, &vpu_pol, NULL,
                                     err, sizeof(err)) == TRIPI_VIDEO_ERR_OUTPUT_ENCODER_UNVERIFIED,
          "ffmpeg MP4 mux preserves fail-closed Linlon VPU input-decode-only guard");

    free(frames);
}

/* ============================================================================
 * Suite 6: Async-First HTTP Route Lifecycle (POST/GET/DELETE, 501, D4, Cancel)
 * ============================================================================ */

typedef struct {
    int     status;
    char   *raw;
    size_t  raw_len;
    const char *body;
    size_t      body_len;
} HttpTestResp;

static void http_resp_free(HttpTestResp *r) {
    free(r->raw);
    memset(r, 0, sizeof(*r));
}

typedef struct {
    const TriPiHttpRouter *router;
    int                    fd;
} ServerDispatchArg;

static void *server_dispatch_thread(void *arg) {
    ServerDispatchArg *a = (ServerDispatchArg *)arg;
    (void)tripi_http_dispatch_fd(a->router, a->fd);
    close(a->fd);
    return NULL;
}

static int http_do_req(const TriPiHttpRouter *router,
                       const char *method,
                       const char *path,
                       const char *tenant_hdr,
                       const char *body,
                       HttpTestResp *out) {
    memset(out, 0, sizeof(*out));
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return -1;

    ServerDispatchArg arg = { router, sv[1] };
    pthread_t th;
    if (pthread_create(&th, NULL, server_dispatch_thread, &arg) != 0) {
        close(sv[0]); close(sv[1]);
        return -1;
    }

    size_t blen = body ? strlen(body) : 0u;
    char req_hdr[1024];
    int hn = snprintf(req_hdr, sizeof(req_hdr),
                      "%s %s HTTP/1.1\r\nHost: localhost\r\n%s%s%sContent-Type: application/json\r\n"
                      "Content-Length: %zu\r\nConnection: close\r\n\r\n",
                      method, path,
                      tenant_hdr ? "X-Tenant-Id: " : "",
                      tenant_hdr ? tenant_hdr : "",
                      tenant_hdr ? "\r\n" : "",
                      blen);
    (void)send(sv[0], req_hdr, (size_t)hn, MSG_NOSIGNAL);
    if (blen > 0u) (void)send(sv[0], body, blen, MSG_NOSIGNAL);
    (void)shutdown(sv[0], SHUT_WR);

    size_t cap = 4096u, len = 0u;
    char *buf = (char *)malloc(cap);
    for (;;) {
        if (len + 1024u > cap) {
            cap *= 2u;
            buf = (char *)realloc(buf, cap);
        }
        ssize_t n = recv(sv[0], buf + len, cap - len - 1u, 0);
        if (n <= 0) break;
        len += (size_t)n;
    }
    buf[len] = '\0';
    close(sv[0]);
    pthread_join(th, NULL);

    out->raw     = buf;
    out->raw_len = len;
    if (strncmp(buf, "HTTP/1.", 7u) == 0) {
        const char *sp = strchr(buf, ' ');
        if (sp) out->status = atoi(sp + 1);
    }
    const char *sep = strstr(buf, "\r\n\r\n");
    if (sep) {
        out->body     = sep + 4;
        out->body_len = len - (size_t)(out->body - buf);
    }
    return 0;
}

/* Gated slow mock backend to test deterministic mid-flight DELETE cancellation */
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    bool            started;
    bool            saw_cancel;
} SlowCancelBackendCtx;

static TriPiVideoError slow_cancel_backend(const TriPiVideoAsyncReq *req,
                                           const TriPiVideoCancelToken *cancel,
                                           TriPiVideoProgressFn on_progress,
                                           void *progress_ctx,
                                           TriPiVideoAsyncOutput *out,
                                           void *backend_ctx,
                                           char *err,
                                           size_t err_cap) {
    (void)req; (void)out;
    SlowCancelBackendCtx *sc = (SlowCancelBackendCtx *)backend_ctx;
    if (on_progress) {
        TriPiVideoProgress p = { TRIPI_VIDEO_PHASE_DENOISE, 1u, 10u, 0.2, 0u, 0u };
        on_progress(&p, progress_ctx);
    }
    pthread_mutex_lock(&sc->mu);
    sc->started = true;
    pthread_cond_broadcast(&sc->cv);
    pthread_mutex_unlock(&sc->mu);

    for (int i = 0; i < 400; i++) {
        if (tripi_video_cancel_is_set(cancel)) {
            pthread_mutex_lock(&sc->mu);
            sc->saw_cancel = true;
            pthread_cond_broadcast(&sc->cv);
            pthread_mutex_unlock(&sc->mu);
            snprintf(err, err_cap, "cancelled via DELETE");
            return TRIPI_VIDEO_ERR_CANCELLED;
        }
        struct timespec ts = { 0, 5 * 1000 * 1000 }; /* 5 ms */
        nanosleep(&ts, NULL);
    }
    return TRIPI_VIDEO_ERR_BACKEND_FAILED;
}

static void test_suite6_http_routes_async_sync_d4_cancel(const char *model_dir, const char *tmp_root) {
    char err[256] = {0};
    TriPiHttpTransport tp = { NULL, -1, 1024u * 1024u, NULL };

    /* 1. Unconfigured video routes return clean 501 Not Implemented */
    {
        TriPiHttpRouter router;
        tripi_http_router_init(&router, &tp);
        TriPiVideoRouteConfig vcfg;
        tripi_server_video_config_default(&vcfg);
        TriPiVideoRouteState *vst = tripi_server_video_create(&vcfg, err, sizeof(err));
        CHECK(vst != NULL && !tripi_server_video_is_configured(vst), "unconfigured route state creates cleanly");
        CHECK(tripi_server_video_register_routes(&router, vst) == 0, "unconfigured routes register cleanly");

        HttpTestResp r = {0};
        http_do_req(&router, "POST", "/v1/videos/generations", NULL, "{\"prompt\":\"hello\"}", &r);
        CHECK(r.status == 501, "unconfigured POST /v1/videos/generations returns 501");
        http_resp_free(&r);

        http_do_req(&router, "GET", "/v1/videos/generations/vid-1234", NULL, NULL, &r);
        CHECK(r.status == 501, "unconfigured GET /v1/videos/generations/{id} returns 501");
        http_resp_free(&r);

        http_do_req(&router, "DELETE", "/v1/videos/generations/vid-1234", NULL, NULL, &r);
        CHECK(r.status == 501, "unconfigured DELETE /v1/videos/generations/{id} returns 501");
        http_resp_free(&r);

        tripi_server_video_destroy(vst);
    }

    /* 2. Configured route wired to real tiny Wan 2.1 model + real D4 TriPiArtifactStore */
    {
        char art_dir[1024];
        snprintf(art_dir, sizeof(art_dir), "%s/artifacts", tmp_root);
        TriPiArtifactStoreConfig acfg;
        tripi_artifact_store_config_default(&acfg, art_dir);
        acfg.sync_on_commit = false;
        TriPiArtError aerr = TRIPI_ART_OK;
        TriPiArtifactStore *arts = tripi_artifact_store_open(&acfg, &aerr, err, sizeof(err));
        CHECK(arts != NULL, "D4 TriPiArtifactStore opens cleanly");

        TriPiHttpRouter router;
        tripi_http_router_init(&router, &tp);
        TriPiVideoRouteConfig vcfg;
        tripi_server_video_config_default(&vcfg);
        vcfg.model_dir       = model_dir;
        vcfg.artifacts       = arts;
        vcfg.n_threads       = 2;
        vcfg.sync_max_frames = 5u;
        TriPiVideoRouteState *vst = tripi_server_video_create(&vcfg, err, sizeof(err));
        CHECK(vst != NULL && tripi_server_video_is_configured(vst), "configured video route state created");
        CHECK(tripi_server_video_register_routes(&router, vst) == 0, "video routes registered");

        /* Default POST -> 202 Accepted (async) */
        const char *async_body =
            "{\"prompt\":\"a cat sunset\",\"width\":32,\"height\":32,\"num_frames\":5,"
            "\"fps\":16,\"steps\":2,\"cfg_scale\":2.0}";
        HttpTestResp r = {0};
        http_do_req(&router, "POST", "/v1/videos/generations", "tenant-a", async_body, &r);
        CHECK(r.status == 202 && strstr(r.raw, "Location: /v1/videos/generations/vid-") != NULL,
              "default POST /v1/videos/generations returns 202 Accepted with Location header");
        TriPiJson *jpost = tripi_json_parse_ex(r.body, r.body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
        CHECK(jpost != NULL, "202 response body is valid strict JSON");
        char job_id[64] = {0};
        if (jpost) {
            snprintf(job_id, sizeof(job_id), "%s", tripi_json_get_str(jpost, "id", ""));
            CHECK(strncmp(job_id, "vid-", 4u) == 0, "async job ID has vid- prefix");
            tripi_json_free(jpost);
        }
        http_resp_free(&r);

        /* Poll GET /v1/videos/generations/{id} until completed */
        char get_path[128], dl_path[256], poster_url[256];
        snprintf(get_path, sizeof(get_path), "/v1/videos/generations/%s", job_id);
        dl_path[0] = '\0'; poster_url[0] = '\0';
        bool completed = false;
        for (int tries = 0; tries < 200; tries++) {
            http_do_req(&router, "GET", get_path, "tenant-a", NULL, &r);
            CHECK(r.status == 200, "GET /v1/videos/generations/{id} returns 200");
            TriPiJson *jg = tripi_json_parse_ex(r.body, r.body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
            if (jg) {
                const char *st_s = tripi_json_get_str(jg, "status", "");
                if (strcmp(st_s, "completed") == 0) {
                    completed = true;
                    snprintf(dl_path, sizeof(dl_path), "%s", tripi_json_get_str(jg, "download_url", ""));
                    snprintf(poster_url, sizeof(poster_url), "%s", tripi_json_get_str(jg, "poster_url", ""));
                    CHECK(strcmp(tripi_json_get_str(jg, "phase", ""), "done") == 0, "completed phase is done");
                    CHECK(tripi_json_get_i64(jg, "size_bytes", 0) > 256, "completed size_bytes > 256");
                    tripi_json_free(jg);
                    http_resp_free(&r);
                    break;
                }
                tripi_json_free(jg);
            }
            http_resp_free(&r);
            struct timespec ts = { 0, 10 * 1000 * 1000 };
            nanosleep(&ts, NULL);
        }
        CHECK(completed, "async Wan 2.1 video job completed cleanly");
        CHECK(strstr(poster_url, "/v1/files/img-") != NULL,
              "D4 artifact store published poster PNG URL (/v1/files/img-...)");

        /* Direct binary content download returns valid RIFF/AVI */
        char content_path[160];
        snprintf(content_path, sizeof(content_path), "/v1/videos/generations/%s/content", job_id);
        http_do_req(&router, "GET", content_path, "tenant-a", NULL, &r);
        CHECK(r.status == 200 && r.body_len > 256u &&
              memcmp(r.body, "RIFF", 4u) == 0 && memcmp(r.body + 8u, "AVI ", 4u) == 0,
              "GET /v1/videos/generations/{id}/content streams valid RIFF/AVI");
        http_resp_free(&r);

        /* Cross-tenant isolation: tenant-b denied (404) on tenant-a's job */
        http_do_req(&router, "GET", get_path, "tenant-b", NULL, &r);
        CHECK(r.status == 404, "cross-tenant GET video job denied with 404");
        http_resp_free(&r);
        http_do_req(&router, "DELETE", get_path, "tenant-b", NULL, &r);
        CHECK(r.status == 404, "cross-tenant DELETE video job denied with 404");
        http_resp_free(&r);

        /* Tenant-scoped GET /v1/videos/generations listing */
        http_do_req(&router, "GET", "/v1/videos/generations", "tenant-a", NULL, &r);
        CHECK(r.status == 200 && r.body && strstr(r.body, job_id) != NULL,
              "GET /v1/videos/generations lists tenant-a's job");
        http_resp_free(&r);
        http_do_req(&router, "GET", "/v1/videos/generations", "tenant-b", NULL, &r);
        CHECK(r.status == 200 && r.body && strstr(r.body, job_id) == NULL,
              "GET /v1/videos/generations hides tenant-a's job from tenant-b");
        http_resp_free(&r);

        /* Optional synchronous short smoke clip ("async": false) -> 200 OK */
        const char *sync_body =
            "{\"prompt\":\"a dog ocean\",\"width\":32,\"height\":32,\"num_frames\":1,"
            "\"fps\":16,\"steps\":2,\"cfg_scale\":1.0,\"response_format\":\"png_sequence\",\"async\":false}";
        http_do_req(&router, "POST", "/v1/videos/generations", "tenant-a", sync_body, &r);
        CHECK(r.status == 200, "POST with async=false short smoke clip returns 200 OK");
        TriPiJson *js = tripi_json_parse_ex(r.body, r.body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
        if (js) {
            CHECK(strcmp(tripi_json_get_str(js, "status", ""), "completed") == 0,
                  "sync response status is completed");
            CHECK(strstr(tripi_json_get_str(js, "download_url", ""), "/v1/files/img-") != NULL,
                  "png_sequence publishes directly to D4 /v1/files/img-.../content");
            tripi_json_free(js);
        }
        http_resp_free(&r);

        /* Reject async=false when num_frames > sync_max_frames, and reject mp4 when ffmpeg off */
        const char *too_long_sync =
            "{\"prompt\":\"long\",\"width\":32,\"height\":32,\"num_frames\":9,\"async\":false}";
        http_do_req(&router, "POST", "/v1/videos/generations", "tenant-a", too_long_sync, &r);
        CHECK(r.status == 400, "async=false with num_frames > sync_max_frames rejected with 400");
        http_resp_free(&r);

        const char *mp4_body =
            "{\"prompt\":\"x\",\"width\":32,\"height\":32,\"num_frames\":1,\"response_format\":\"mp4\"}";
        http_do_req(&router, "POST", "/v1/videos/generations", "tenant-a", mp4_body, &r);
        CHECK(r.status == 400, "mp4 response_format rejected with 400 when allow_ffmpeg_mux=false");
        http_resp_free(&r);

        tripi_server_video_destroy(vst);
        tripi_artifact_store_close(arts);
    }

    /* 3. Mid-flight DELETE /v1/videos/generations/{id} triggers TriPiVideoCancelToken */
    {
        SlowCancelBackendCtx sc;
        memset(&sc, 0, sizeof(sc));
        pthread_mutex_init(&sc.mu, NULL);
        pthread_cond_init(&sc.cv, NULL);

        TriPiHttpRouter router;
        tripi_http_router_init(&router, &tp);
        TriPiVideoRouteConfig vcfg;
        tripi_server_video_config_default(&vcfg);
        vcfg.backend_override     = slow_cancel_backend;
        vcfg.backend_override_ctx = &sc;
        TriPiVideoRouteState *vst = tripi_server_video_create(&vcfg, err, sizeof(err));
        CHECK(vst != NULL && tripi_server_video_register_routes(&router, vst) == 0,
              "slow-cancel test route registered");

        HttpTestResp r = {0};
        http_do_req(&router, "POST", "/v1/videos/generations", "tenant-c",
                    "{\"prompt\":\"slow clip\",\"width\":32,\"height\":32,\"num_frames\":5}", &r);
        CHECK(r.status == 202, "slow job accepted with 202");
        TriPiJson *jp = tripi_json_parse_ex(r.body, r.body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
        char jid[64] = {0};
        if (jp) {
            snprintf(jid, sizeof(jid), "%s", tripi_json_get_str(jp, "id", ""));
            tripi_json_free(jp);
        }
        http_resp_free(&r);

        /* Wait until worker has actually entered the backend */
        pthread_mutex_lock(&sc.mu);
        while (!sc.started) pthread_cond_wait(&sc.cv, &sc.mu);
        pthread_mutex_unlock(&sc.mu);

        char del_path[128];
        snprintf(del_path, sizeof(del_path), "/v1/videos/generations/%s", jid);
        http_do_req(&router, "DELETE", del_path, "tenant-c", NULL, &r);
        CHECK(r.status == 200 && strstr(r.body, "\"cancel_requested\":true") != NULL,
              "DELETE /v1/videos/generations/{id} signals cancel cleanly");
        http_resp_free(&r);

        /* Wait for backend to observe cancel token and job to transition to cancelled */
        pthread_mutex_lock(&sc.mu);
        while (!sc.saw_cancel) pthread_cond_wait(&sc.cv, &sc.mu);
        pthread_mutex_unlock(&sc.mu);

        bool is_cancelled = false;
        for (int tries = 0; tries < 100; tries++) {
            http_do_req(&router, "GET", del_path, "tenant-c", NULL, &r);
            if (r.status == 200 && r.body && strstr(r.body, "\"status\":\"cancelled\"") != NULL) {
                is_cancelled = true;
                http_resp_free(&r);
                break;
            }
            http_resp_free(&r);
            struct timespec ts = { 0, 5 * 1000 * 1000 };
            nanosleep(&ts, NULL);
        }
        CHECK(is_cancelled, "in-flight job transitions cleanly to status=cancelled after DELETE");

        tripi_server_video_destroy(vst);
        pthread_cond_destroy(&sc.cv);
        pthread_mutex_destroy(&sc.mu);
    }
}

/* ============================================================================
 * Suite 7: Codex Review S5-F3 / S5-F4 / S5-F5 Video Queue Concurrency Tests
 * ============================================================================ */

static TriPiVideoError fast_ok_video_backend(const TriPiVideoAsyncReq *req,
                                             const TriPiVideoCancelToken *cancel,
                                             TriPiVideoProgressFn on_progress,
                                             void *progress_ctx,
                                             TriPiVideoAsyncOutput *out,
                                             void *backend_ctx,
                                             char *err,
                                             size_t err_cap) {
    (void)cancel; (void)on_progress; (void)progress_ctx; (void)backend_ctx;
    (void)err; (void)err_cap;
    out->data = (uint8_t *)malloc(16u);
    if (!out->data) return TRIPI_VIDEO_ERR_OOM;
    memset(out->data, 0xAB, 16u);
    out->data_len = 16u;
    snprintf(out->content_type, sizeof(out->content_type), "video/x-msvideo");
    snprintf(out->filename, sizeof(out->filename), "fast.avi");
    out->width    = req->width;
    out->height   = req->height;
    out->n_frames = req->n_frames;
    out->fps      = req->fps;
    return TRIPI_VIDEO_OK;
}

typedef struct {
    TriPiVideoJobQueue *q;
    int                 stop;
} EvictStormArg;

static void *evict_storm_thread(void *arg) {
    EvictStormArg *a = (EvictStormArg *)arg;
    TriPiVideoAsyncReq req;
    memset(&req, 0, sizeof(req));
    req.prompt   = "storm";
    req.width    = 32u;
    req.height   = 32u;
    req.n_frames = 1u;
    req.fps      = 8u;
    req.steps    = 1u;
    req.cfg_scale = 1.0f;
    req.format   = TRIPI_VIDEO_FMT_AVI_MJPEG;

    while (!__atomic_load_n(&a->stop, __ATOMIC_ACQUIRE)) {
        TriPiVideoJobSnapshot snap;
        char err[128] = {0};
        (void)tripi_video_queue_submit(a->q, &req, &snap, err, sizeof(err));
    }
    return NULL;
}

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    bool            job1_started;
    bool            release_job1;
    char            executed[8][32];
    int             n_executed;
} FifoCancelCtx;

static TriPiVideoError fifo_cancel_backend(const TriPiVideoAsyncReq *req,
                                           const TriPiVideoCancelToken *cancel,
                                           TriPiVideoProgressFn on_progress,
                                           void *progress_ctx,
                                           TriPiVideoAsyncOutput *out,
                                           void *backend_ctx,
                                           char *err,
                                           size_t err_cap) {
    (void)cancel; (void)on_progress; (void)progress_ctx; (void)err; (void)err_cap;
    FifoCancelCtx *fc = (FifoCancelCtx *)backend_ctx;
    pthread_mutex_lock(&fc->mu);
    if (fc->n_executed < 8) {
        snprintf(fc->executed[fc->n_executed++], 32u, "%s", req->prompt ? req->prompt : "");
    }
    if (req->prompt && strcmp(req->prompt, "job-1") == 0) {
        fc->job1_started = true;
        pthread_cond_broadcast(&fc->cv);
        while (!fc->release_job1) pthread_cond_wait(&fc->cv, &fc->mu);
    }
    pthread_mutex_unlock(&fc->mu);

    out->data = (uint8_t *)malloc(8u);
    if (!out->data) return TRIPI_VIDEO_ERR_OOM;
    memset(out->data, 0x11, 8u);
    out->data_len = 8u;
    snprintf(out->content_type, sizeof(out->content_type), "video/x-msvideo");
    snprintf(out->filename, sizeof(out->filename), "fifo.avi");
    return TRIPI_VIDEO_OK;
}

typedef struct {
    pthread_mutex_t     mu;
    pthread_cond_t      cv;
    bool                exec_entered;
    bool                allow_exec_return;
    bool                publish_entered;
    bool                allow_publish_return;
    int                 publish_calls;
    TriPiArtifactStore *arts;
} LateCancelArtCtx;

static TriPiVideoError late_cancel_ignore_backend(const TriPiVideoAsyncReq *req,
                                                  const TriPiVideoCancelToken *cancel,
                                                  TriPiVideoProgressFn on_progress,
                                                  void *progress_ctx,
                                                  TriPiVideoAsyncOutput *out,
                                                  void *backend_ctx,
                                                  char *err,
                                                  size_t err_cap) {
    (void)cancel; (void)on_progress; (void)progress_ctx; (void)err; (void)err_cap;
    LateCancelArtCtx *lc = (LateCancelArtCtx *)backend_ctx;
    pthread_mutex_lock(&lc->mu);
    lc->exec_entered = true;
    pthread_cond_broadcast(&lc->cv);
    while (!lc->allow_exec_return) pthread_cond_wait(&lc->cv, &lc->mu);
    pthread_mutex_unlock(&lc->mu);

    /* Emit a valid 8x8 JPEG as image payload for D4 TriPiArtifactStore publish */
    uint8_t rgb[8u * 8u * 3u];
    memset(rgb, 0x42, sizeof(rgb));
    uint8_t *jpg = NULL;
    size_t jpg_len = 0u;
    if (tripi_wan21_jpeg_encode_rgb24(rgb, 8u, 8u, 85, &jpg, &jpg_len, err, err_cap) != TRIPI_VIDEO_OK) {
        return TRIPI_VIDEO_ERR_OOM;
    }
    out->data = jpg;
    out->data_len = jpg_len;
    snprintf(out->content_type, sizeof(out->content_type), "image/jpeg");
    snprintf(out->filename, sizeof(out->filename), "frame0.jpg");
    out->width    = 8u;
    out->height   = 8u;
    out->n_frames = 1u;
    out->fps      = 8u;
    return TRIPI_VIDEO_OK;
}

static void late_cancel_on_complete(const char *job_id,
                                    const char *tenant_id,
                                    const TriPiVideoAsyncOutput *out,
                                    char artifact_id[TRIPI_VIDEO_JOB_ID_MAX],
                                    char download_url[TRIPI_VIDEO_URL_MAX],
                                    char poster_artifact_id[TRIPI_VIDEO_JOB_ID_MAX],
                                    char poster_url[TRIPI_VIDEO_URL_MAX],
                                    void *user_ctx) {
    (void)job_id; (void)poster_artifact_id; (void)poster_url;
    LateCancelArtCtx *lc = (LateCancelArtCtx *)user_ctx;
    pthread_mutex_lock(&lc->mu);
    lc->publish_calls++;
    lc->publish_entered = true;
    pthread_cond_broadcast(&lc->cv);
    while (!lc->allow_publish_return) pthread_cond_wait(&lc->cv, &lc->mu);
    pthread_mutex_unlock(&lc->mu);

    TriPiAuthPrincipal princ;
    memset(&princ, 0, sizeof(princ));
    princ.mode = TRIPI_AUTH_MODE_SCOPED;
    princ.authenticated = true;
    princ.scopes = TRIPI_AUTH_SCOPE_INFERENCE;
    snprintf(princ.tenant_id, sizeof(princ.tenant_id), "%s", tenant_id);

    TriPiArtifactInfo info;
    memset(&info, 0, sizeof(info));
    char aerr[128] = {0};
    if (tripi_artifact_publish_image(lc->arts, &princ, out->data, out->data_len,
                                     "image/jpeg", 8, 8, 0.0, &info, aerr, sizeof(aerr)) == TRIPI_ART_OK) {
        snprintf(artifact_id, TRIPI_VIDEO_JOB_ID_MAX, "%.*s",
                 (int)(TRIPI_VIDEO_JOB_ID_MAX - 1u), info.artifact_id);
        snprintf(download_url, TRIPI_VIDEO_URL_MAX, "%.*s",
                 (int)(TRIPI_VIDEO_URL_MAX - 1u), info.download_url);
    }
}

typedef struct {
    TriPiVideoJobQueue   *q;
    char                  job_id[TRIPI_VIDEO_JOB_ID_MAX];
    char                  tenant[TRIPI_VIDEO_TENANT_ID_MAX];
    TriPiVideoError       rc;
    TriPiVideoJobSnapshot snap;
} ConcurrentCancelArg;

static void *concurrent_cancel_thread(void *arg) {
    ConcurrentCancelArg *a = (ConcurrentCancelArg *)arg;
    a->rc = tripi_video_queue_cancel(a->q, a->job_id, a->tenant, &a->snap);
    return NULL;
}

static void test_suite7_codex_s5_video_queue_fixes(const char *tmp_root) {
    char err[256] = {0};

    /* 1. S5-F3: Sync waiter pins its slot against concurrent eviction under tight max_jobs=2 */
    {
        TriPiVideoJobQueueConfig qcfg;
        tripi_video_queue_config_default(&qcfg);
        qcfg.max_jobs   = 2u;
        qcfg.max_queued = 2u;
        qcfg.exec_fn    = fast_ok_video_backend;
        TriPiVideoJobQueue *q = tripi_video_queue_create(&qcfg, err, sizeof(err));
        CHECK(q != NULL, "S5-F3: create tight max_jobs=2 video queue");

        EvictStormArg storm = { q, 0 };
        pthread_t th;
        CHECK(pthread_create(&th, NULL, evict_storm_thread, &storm) == 0,
              "S5-F3: start concurrent eviction storm thread");

        TriPiVideoAsyncReq sreq;
        memset(&sreq, 0, sizeof(sreq));
        sreq.prompt   = "sync-pinned";
        sreq.width    = 32u;
        sreq.height   = 32u;
        sreq.n_frames = 1u;
        sreq.fps      = 8u;
        sreq.steps    = 1u;
        sreq.cfg_scale = 1.0f;
        sreq.format   = TRIPI_VIDEO_FMT_AVI_MJPEG;

        int completed_sync = 0;
        bool saw_eviction = false;
        for (int iter = 0; iter < 150 && completed_sync < 20; iter++) {
            TriPiVideoJobSnapshot snap;
            memset(&snap, 0, sizeof(snap));
            TriPiVideoError rc = tripi_video_queue_run_sync(q, &sreq, &snap, err, sizeof(err));
            if (rc == TRIPI_VIDEO_OK) {
                if (snap.status != TRIPI_VIDEO_JOB_COMPLETED) saw_eviction = true;
                completed_sync++;
            } else if (rc == TRIPI_VIDEO_ERR_CANCELLED) {
                saw_eviction = true;
            } else if (rc == TRIPI_VIDEO_ERR_BUDGET_EXCEEDED) {
                struct timespec ts = { 0, 1 * 1000 * 1000 };
                nanosleep(&ts, NULL);
            }
        }
        __atomic_store_n(&storm.stop, 1, __ATOMIC_RELEASE);
        pthread_join(th, NULL);
        CHECK(!saw_eviction && completed_sync >= 10,
              "S5-F3: sync waiter slot pinned against concurrent eviction (zero evicted-before-completion)");
        tripi_video_queue_destroy(q);
    }

    /* 2. S5-F4: Cancelling a queued job compacts pending_idx in FIFO order and frees pending_count */
    {
        FifoCancelCtx fc;
        memset(&fc, 0, sizeof(fc));
        pthread_mutex_init(&fc.mu, NULL);
        pthread_cond_init(&fc.cv, NULL);

        TriPiVideoJobQueueConfig qcfg;
        tripi_video_queue_config_default(&qcfg);
        qcfg.max_jobs    = 4u;
        qcfg.max_queued  = 2u;
        qcfg.exec_fn     = fifo_cancel_backend;
        qcfg.backend_ctx = &fc;
        TriPiVideoJobQueue *q = tripi_video_queue_create(&qcfg, err, sizeof(err));
        CHECK(q != NULL, "S5-F4: create max_queued=2 video queue");

        TriPiVideoAsyncReq req;
        memset(&req, 0, sizeof(req));
        req.width = 32u; req.height = 32u; req.n_frames = 1u; req.fps = 8u; req.steps = 1u;
        req.cfg_scale = 1.0f; req.format = TRIPI_VIDEO_FMT_AVI_MJPEG;

        TriPiVideoJobSnapshot s1, s2, s3, s4, sovf, scanc;
        req.prompt = "job-1";
        CHECK(tripi_video_queue_submit(q, &req, &s1, err, sizeof(err)) == TRIPI_VIDEO_OK,
              "S5-F4: submit job-1");
        pthread_mutex_lock(&fc.mu);
        while (!fc.job1_started) pthread_cond_wait(&fc.cv, &fc.mu);
        pthread_mutex_unlock(&fc.mu);

        /* Queue 2 jobs (fills max_queued=2 while job-1 is running) */
        req.prompt = "job-2";
        CHECK(tripi_video_queue_submit(q, &req, &s2, err, sizeof(err)) == TRIPI_VIDEO_OK,
              "S5-F4: submit queued job-2");
        req.prompt = "job-3";
        CHECK(tripi_video_queue_submit(q, &req, &s3, err, sizeof(err)) == TRIPI_VIDEO_OK,
              "S5-F4: submit queued job-3");
        req.prompt = "job-overflow";
        CHECK(tripi_video_queue_submit(q, &req, &sovf, err, sizeof(err)) == TRIPI_VIDEO_ERR_BUDGET_EXCEEDED,
              "S5-F4: queue rejects 3rd queued job when full");

        /* Cancel queued job-2 -> MUST compact pending_idx and decrement pending_count immediately! */
        CHECK(tripi_video_queue_cancel(q, s2.job_id, "default", &scanc) == TRIPI_VIDEO_OK &&
              scanc.status == TRIPI_VIDEO_JOB_CANCELLED,
              "S5-F4: cancel queued job-2 succeeds immediately");

        /* Now job-4 MUST fit while job-1 is still running! */
        req.prompt = "job-4";
        CHECK(tripi_video_queue_submit(q, &req, &s4, err, sizeof(err)) == TRIPI_VIDEO_OK,
              "S5-F4: submitting job-4 succeeds immediately after cancelling queued job-2");

        /* Release job-1 and wait for job-4 to complete */
        pthread_mutex_lock(&fc.mu);
        fc.release_job1 = true;
        pthread_cond_broadcast(&fc.cv);
        pthread_mutex_unlock(&fc.mu);

        bool j4_done = false;
        for (int tries = 0; tries < 200; tries++) {
            TriPiVideoJobSnapshot cur;
            if (tripi_video_queue_get(q, s4.job_id, "default", &cur) == TRIPI_VIDEO_OK &&
                cur.status == TRIPI_VIDEO_JOB_COMPLETED) {
                j4_done = true;
                break;
            }
            struct timespec ts = { 0, 5 * 1000 * 1000 };
            nanosleep(&ts, NULL);
        }
        CHECK(j4_done, "S5-F4: job-4 completes cleanly");
        pthread_mutex_lock(&fc.mu);
        CHECK(fc.n_executed == 3 &&
              strcmp(fc.executed[0], "job-1") == 0 &&
              strcmp(fc.executed[1], "job-3") == 0 &&
              strcmp(fc.executed[2], "job-4") == 0,
              "S5-F4: FIFO execution order preserved [job-1, job-3, job-4] and cancelled job-2 skipped");
        pthread_mutex_unlock(&fc.mu);

        tripi_video_queue_destroy(q);
        pthread_cond_destroy(&fc.cv);
        pthread_mutex_destroy(&fc.mu);
    }

    /* 3. S5-F5: Atomic completion vs cancellation prevents orphaned artifacts in TriPiArtifactStore */
    {
        char art_dir[1024];
        snprintf(art_dir, sizeof(art_dir), "%s/s5f5_artifacts", tmp_root);
        TriPiArtifactStoreConfig acfg;
        tripi_artifact_store_config_default(&acfg, art_dir);
        acfg.sync_on_commit = false;
        TriPiArtError aerr = TRIPI_ART_OK;
        TriPiArtifactStore *arts = tripi_artifact_store_open(&acfg, &aerr, err, sizeof(err));
        CHECK(arts != NULL, "S5-F5: open TriPiArtifactStore");

        LateCancelArtCtx lc;
        memset(&lc, 0, sizeof(lc));
        pthread_mutex_init(&lc.mu, NULL);
        pthread_cond_init(&lc.cv, NULL);
        lc.arts = arts;

        TriPiVideoJobQueueConfig qcfg;
        tripi_video_queue_config_default(&qcfg);
        qcfg.exec_fn         = late_cancel_ignore_backend;
        qcfg.backend_ctx     = &lc;
        qcfg.on_complete_fn  = late_cancel_on_complete;
        qcfg.on_complete_ctx = &lc;
        TriPiVideoJobQueue *q = tripi_video_queue_create(&qcfg, err, sizeof(err));
        CHECK(q != NULL, "S5-F5: create artifact-publishing video queue");

        TriPiVideoAsyncReq req;
        memset(&req, 0, sizeof(req));
        req.prompt = "race-test"; req.tenant_id = "tenant-r";
        req.width = 32u; req.height = 32u; req.n_frames = 1u; req.fps = 8u; req.steps = 1u;
        req.cfg_scale = 1.0f; req.format = TRIPI_VIDEO_FMT_PNG_SEQ;

        /* Subcase A: Cancel signaled BEFORE exec_fn returns TRIPI_VIDEO_OK ->
         *            worker MUST skip on_complete_fn so 0 orphan artifacts are published! */
        TriPiVideoJobSnapshot sA;
        CHECK(tripi_video_queue_submit(q, &req, &sA, err, sizeof(err)) == TRIPI_VIDEO_OK,
              "S5-F5a: submit job A");
        pthread_mutex_lock(&lc.mu);
        while (!lc.exec_entered) pthread_cond_wait(&lc.cv, &lc.mu);
        pthread_mutex_unlock(&lc.mu);

        CHECK(tripi_video_queue_cancel(q, sA.job_id, "tenant-r", NULL) == TRIPI_VIDEO_OK,
              "S5-F5a: cancel running job A before backend returns OK");

        pthread_mutex_lock(&lc.mu);
        lc.allow_exec_return = true;
        pthread_cond_broadcast(&lc.cv);
        pthread_mutex_unlock(&lc.mu);

        bool a_cancelled = false;
        for (int tries = 0; tries < 200; tries++) {
            TriPiVideoJobSnapshot cur;
            if (tripi_video_queue_get(q, sA.job_id, "tenant-r", &cur) == TRIPI_VIDEO_OK &&
                cur.status == TRIPI_VIDEO_JOB_CANCELLED) {
                a_cancelled = true;
                break;
            }
            struct timespec ts = { 0, 5 * 1000 * 1000 };
            nanosleep(&ts, NULL);
        }
        TriPiArtifactStoreStats astats;
        tripi_artifact_store_get_stats(arts, &astats);
        CHECK(a_cancelled && lc.publish_calls == 0 && astats.live_artifacts == 0u,
              "S5-F5a: cancelled job skips on_complete_fn and leaves 0 orphaned artifacts");

        /* Subcase B: Cancel arrives concurrently WHILE on_complete_fn is publishing ->
         *            completion already linearized; cancel waits and returns COMPLETED with artifact_id! */
        pthread_mutex_lock(&lc.mu);
        lc.exec_entered = false;
        lc.allow_exec_return = true;
        lc.publish_entered = false;
        lc.allow_publish_return = false;
        pthread_mutex_unlock(&lc.mu);

        TriPiVideoJobSnapshot sB;
        CHECK(tripi_video_queue_submit(q, &req, &sB, err, sizeof(err)) == TRIPI_VIDEO_OK,
              "S5-F5b: submit job B");
        pthread_mutex_lock(&lc.mu);
        while (!lc.publish_entered) pthread_cond_wait(&lc.cv, &lc.mu);
        pthread_mutex_unlock(&lc.mu);

        ConcurrentCancelArg carg;
        memset(&carg, 0, sizeof(carg));
        carg.q = q;
        snprintf(carg.job_id, sizeof(carg.job_id), "%s", sB.job_id);
        snprintf(carg.tenant, sizeof(carg.tenant), "tenant-r");
        pthread_t cth;
        CHECK(pthread_create(&cth, NULL, concurrent_cancel_thread, &carg) == 0,
              "S5-F5b: start concurrent late-cancel thread during publish");

        struct timespec ts = { 0, 10 * 1000 * 1000 };
        nanosleep(&ts, NULL);
        pthread_mutex_lock(&lc.mu);
        lc.allow_publish_return = true;
        pthread_cond_broadcast(&lc.cv);
        pthread_mutex_unlock(&lc.mu);

        pthread_join(cth, NULL);
        TriPiVideoJobSnapshot b_after;
        CHECK(carg.rc == TRIPI_VIDEO_OK &&
              carg.snap.status == TRIPI_VIDEO_JOB_COMPLETED &&
              carg.snap.artifact_id[0] != '\0',
              "S5-F5b: late cancel during publish linearizes as COMPLETED with published artifact_id");
        CHECK(tripi_video_queue_get(q, sB.job_id, "tenant-r", &b_after) == TRIPI_VIDEO_OK &&
              b_after.status == TRIPI_VIDEO_JOB_COMPLETED &&
              strcmp(b_after.artifact_id, carg.snap.artifact_id) == 0,
              "S5-F5b: job snapshot matches published artifact (zero orphaned artifacts)");

        tripi_artifact_store_get_stats(arts, &astats);
        CHECK(astats.live_artifacts == 1u,
              "S5-F5b: TriPiArtifactStore contains exactly 1 owned artifact (zero orphans)");

        tripi_video_queue_destroy(q);
        pthread_cond_destroy(&lc.cv);
        pthread_mutex_destroy(&lc.mu);
        tripi_artifact_store_close(arts);
    }
}

/* ============================================================================
 * Suite 8: C8(f) & Codex New #9 — Geometry/MemLimits Guards & Safe MP4 Temp Path
 * ============================================================================ */

static int count_wan21_tmp_mp4s(const char *dir) {
    DIR *d = opendir(dir);
    if (!d) return -1;
    int cnt = 0;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (strncmp(de->d_name, "tripi_wan21_", 12u) == 0 && strstr(de->d_name, ".mp4") != NULL) {
            cnt++;
        }
    }
    closedir(d);
    return cnt;
}

static bool write_exec_script(const char *path, const char *body) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return false;
    size_t n = strlen(body);
    bool ok = (fwrite(body, 1u, n, fp) == n);
    fclose(fp);
    if (!ok) return false;
    return chmod(path, 0755) == 0;
}

static void test_suite8_c8f_bounds_memlimits_and_mp4_temp(const char *model_dir, const char *tmp_root) {
    char err[256] = {0};

    /* 1. Geometry / frame / step / text_max_len upper bounds enforced BEFORE Stage 1 */
    {
        TriPiWan21GenConfig cfg;
        tripi_wan21_config_default(&cfg);
        StageAuditLog audit;
        memset(&audit, 0, sizeof(audit));
        cfg.prompt     = "bounds check";
        cfg.n_threads  = 1;
        cfg.on_stage   = stage_audit_cb;
        cfg.stage_ctx  = &audit;

        TriPiVideoAsyncOutput out;
        TriPiWan21Stats st;

        cfg.width = 4096u; cfg.height = 32u; cfg.n_frames = 5u; cfg.steps = 1u; cfg.text_max_len = 16u;
        CHECK(tripi_wan21_generate(model_dir, &cfg, &out, &st, err, sizeof(err)) == TRIPI_VIDEO_ERR_INVALID_ARG &&
              audit.count == 0,
              "C8(f): oversized width=4096 rejected before Stage 1");

        cfg.width = 32u; cfg.height = 32u; cfg.n_frames = 512u;
        CHECK(tripi_wan21_generate(model_dir, &cfg, &out, &st, err, sizeof(err)) == TRIPI_VIDEO_ERR_INVALID_ARG &&
              audit.count == 0,
              "C8(f): oversized n_frames=512 rejected before Stage 1");

        cfg.n_frames = 5u; cfg.steps = 500u;
        CHECK(tripi_wan21_generate(model_dir, &cfg, &out, &st, err, sizeof(err)) == TRIPI_VIDEO_ERR_INVALID_ARG &&
              audit.count == 0,
              "C8(f): excessive steps=500 rejected before Stage 1");

        cfg.steps = 1u; cfg.text_max_len = 4096u;
        CHECK(tripi_wan21_generate(model_dir, &cfg, &out, &st, err, sizeof(err)) == TRIPI_VIDEO_ERR_INVALID_ARG &&
              audit.count == 0,
              "C8(f): excessive text_max_len=4096 rejected before Stage 1");

        /* 2. Tight cfg.mem_limits rejected pre-load with TRIPI_VIDEO_ERR_BUDGET_EXCEEDED */
        cfg.text_max_len = 16u;
        cfg.mem_limits.total_unified_ram_bytes = 256ULL * 1024ULL * 1024ULL;
        cfg.mem_limits.os_and_service_reserve  = 64ULL * 1024ULL * 1024ULL;
        cfg.mem_limits.hard_ceiling_bytes      = 64ULL * 1024ULL * 1024ULL;
        CHECK(tripi_wan21_generate(model_dir, &cfg, &out, &st, err, sizeof(err)) == TRIPI_VIDEO_ERR_BUDGET_EXCEEDED &&
              audit.count == 0,
              "C8(f): tight cfg.mem_limits rejected with BUDGET_EXCEEDED before Stage 1");
    }

    /* 3. Opt-in MP4 mux: unique mkstemps temp file cleaned up + I/O error != OOM (Codex New #9) */
    {
        char out_dir[768];
        snprintf(out_dir, sizeof(out_dir), "%s/mp4_tmp_dir", tmp_root);
        CHECK(mkdir(out_dir, 0755) == 0, "C8(f): create mp4 temp dir");

        char fake_ok[800], fake_empty[800];
        snprintf(fake_ok, sizeof(fake_ok), "%s/fake_ffmpeg_ok.sh", tmp_root);
        snprintf(fake_empty, sizeof(fake_empty), "%s/fake_ffmpeg_empty.sh", tmp_root);
        CHECK(write_exec_script(
                  fake_ok,
                  "#!/bin/sh\n"
                  "cat >/dev/null\n"
                  "for a in \"$@\"; do out=\"$a\"; done\n"
                  "printf 'FTYPMP4TESTPAYLOAD0123456789ABCDEF' > \"$out\"\n"
                  "exit 0\n"),
              "C8(f): write fake ok ffmpeg script");
        CHECK(write_exec_script(
                  fake_empty,
                  "#!/bin/sh\n"
                  "cat >/dev/null\n"
                  "for a in \"$@\"; do out=\"$a\"; done\n"
                  ": > \"$out\"\n"
                  "exit 0\n"),
              "C8(f): write fake empty-output ffmpeg script");

        TriPiWan21GenConfig cfg;
        tripi_wan21_config_default(&cfg);
        cfg.prompt           = "mp4 temp test";
        cfg.width            = 32u;
        cfg.height           = 32u;
        cfg.n_frames         = 1u;
        cfg.fps              = 8u;
        cfg.steps            = 1u;
        cfg.cfg_scale        = 1.0f;
        cfg.text_max_len     = 8u;
        cfg.n_threads        = 1;
        cfg.format           = TRIPI_VIDEO_FMT_MP4_FFMPEG;
        cfg.allow_ffmpeg_mux = true;
        cfg.output_dir       = out_dir;
        cfg.ffmpeg_bin       = fake_ok;

        TriPiVideoAsyncOutput out;
        TriPiWan21Stats st;
        TriPiVideoError rc = tripi_wan21_generate(model_dir, &cfg, &out, &st, err, sizeof(err));
        CHECK(rc == TRIPI_VIDEO_OK && out.data && out.data_len == 34u &&
              memcmp(out.data, "FTYPMP4TESTPAYLOAD0123456789ABCDEF", 34u) == 0 &&
              strcmp(out.content_type, "video/mp4") == 0,
              "C8(f): opt-in MP4 mux via mkstemps succeeds and reads unique temp file");
        CHECK(count_wan21_tmp_mp4s(out_dir) == 0,
              "C8(f): unique mkstemps MP4 temp file unlinked cleanly after success");
        tripi_video_async_output_free(&out);

        /* Empty/unreadable MP4 must return TRIPI_VIDEO_ERR_BACKEND_FAILED (not OOM) and unlink temp file */
        cfg.ffmpeg_bin = fake_empty;
        rc = tripi_wan21_generate(model_dir, &cfg, &out, &st, err, sizeof(err));
        CHECK(rc == TRIPI_VIDEO_ERR_BACKEND_FAILED,
              "Codex #9: empty/unreadable MP4 returns BACKEND_FAILED (never OOM)");
        CHECK(count_wan21_tmp_mp4s(out_dir) == 0,
              "C8(f): unique mkstemps MP4 temp file unlinked cleanly after failure");

        /* Overly long output_dir triggers snprintf truncation guard -> INVALID_ARG */
        char long_dir[600];
        memset(long_dir, 'a', sizeof(long_dir) - 1u);
        long_dir[0] = '/';
        long_dir[sizeof(long_dir) - 1u] = '\0';
        cfg.output_dir = long_dir;
        cfg.ffmpeg_bin = fake_ok;
        rc = tripi_wan21_generate(model_dir, &cfg, &out, &st, err, sizeof(err));
        CHECK(rc == TRIPI_VIDEO_ERR_INVALID_ARG,
              "C8(f): overly long output_dir rejected by snprintf truncation check");
    }
}

/* ============================================================================
 * Suite 9: V1(d) Per-Job Isolated PNG-Sequence Subdirectories & Cancel Cleanup
 * ============================================================================ */

static int count_png_frames_in_dir(const char *dir) {
    DIR *dp = opendir(dir);
    if (!dp) return -1;
    int cnt = 0;
    struct dirent *ent;
    while ((ent = readdir(dp)) != NULL) {
        size_t nl = strlen(ent->d_name);
        if (nl > 10u && strncmp(ent->d_name, "frame_", 6u) == 0 &&
            strcmp(ent->d_name + nl - 4u, ".png") == 0) {
            cnt++;
        }
    }
    closedir(dp);
    return cnt;
}

typedef struct {
    const char *model_dir;
    const char *out_root;
    uint32_t    n_frames;
    char        out_job_dir[TRIPI_VIDEO_PATH_MAX];
    TriPiVideoError rc;
} V1dConcurrentGenArg;

static void *v1d_concurrent_gen_thread(void *arg) {
    V1dConcurrentGenArg *a = (V1dConcurrentGenArg *)arg;
    char err[256] = {0};
    TriPiWan21GenConfig cfg;
    tripi_wan21_config_default(&cfg);
    cfg.prompt       = "a cat sunset";
    cfg.width        = 32u;
    cfg.height       = 32u;
    cfg.n_frames     = a->n_frames;
    cfg.fps          = 16u;
    cfg.steps        = 1u;
    cfg.cfg_scale    = 1.0f;
    cfg.text_max_len = 8u;
    cfg.n_threads    = 1;
    cfg.format       = TRIPI_VIDEO_FMT_PNG_SEQ;
    cfg.output_dir   = a->out_root;

    TriPiVideoAsyncOutput out;
    memset(&out, 0, sizeof(out));
    a->rc = tripi_wan21_generate(a->model_dir, &cfg, &out, NULL, err, sizeof(err));
    if (a->rc == TRIPI_VIDEO_OK) {
        snprintf(a->out_job_dir, sizeof(a->out_job_dir), "%s", out.output_dir);
    }
    tripi_video_async_output_free(&out);
    return NULL;
}

typedef struct {
    bool fail_after_partial;
    char observed_dir[TRIPI_VIDEO_PATH_MAX];
} V1dPartialBackendCtx;

static TriPiVideoError v1d_partial_png_backend(const TriPiVideoAsyncReq *req,
                                               const TriPiVideoCancelToken *cancel,
                                               TriPiVideoProgressFn on_progress,
                                               void *progress_ctx,
                                               TriPiVideoAsyncOutput *out,
                                               void *backend_ctx,
                                               char *err,
                                               size_t err_cap) {
    (void)cancel; (void)on_progress; (void)progress_ctx;
    V1dPartialBackendCtx *ctx = (V1dPartialBackendCtx *)backend_ctx;
    if (!req->output_dir || !req->output_dir[0]) return TRIPI_VIDEO_ERR_INVALID_ARG;
    snprintf(ctx->observed_dir, sizeof(ctx->observed_dir), "%s", req->output_dir);

    /* Create per-job dir and write a partial frame_0000.png before failing/cancelling */
    uint8_t dummy_rgb[32 * 32 * 3];
    memset(dummy_rgb, 0x42, sizeof(dummy_rgb));
    TriPiVideoError erc = tripi_wan21_export_png_sequence(dummy_rgb, 1u, 32u, 32u,
                                                          req->output_dir, NULL, err, err_cap);
    if (erc != TRIPI_VIDEO_OK) return erc;
    snprintf(out->output_dir, sizeof(out->output_dir), "%s", req->output_dir);
    if (ctx->fail_after_partial) {
        snprintf(err, err_cap, "simulated mid-job failure");
        return TRIPI_VIDEO_ERR_BACKEND_FAILED;
    }
    snprintf(err, err_cap, "simulated mid-job cancel");
    return TRIPI_VIDEO_ERR_CANCELLED;
}

static void test_suite9_v1d_png_sequence_isolation_and_cleanup(const char *model_dir, const char *tmp_root) {
    char err[256] = {0};

    /* 1. Sequential queue png_sequence jobs with shared output_dir isolate into <output_dir>/<job_id>
     *    so a 5-frame job followed by a 1-frame job never clobbers or leaves stale trailing frames! */
    {
        char shared_root[768];
        snprintf(shared_root, sizeof(shared_root), "%s/v1d_queue_png", tmp_root);
        CHECK(mkdir(shared_root, 0755) == 0, "V1d: create shared queue png root");

        TriPiWan21QueueBackendCtx bctx;
        memset(&bctx, 0, sizeof(bctx));
        snprintf(bctx.model_dir, sizeof(bctx.model_dir), "%s", model_dir);
        bctx.n_threads = 1;
        tripi_video_mem_limits_default(&bctx.mem_limits);
        tripi_video_codec_policy_default(&bctx.codec_policy);

        TriPiVideoJobQueueConfig qcfg;
        tripi_video_queue_config_default(&qcfg);
        qcfg.exec_fn     = tripi_wan21_queue_backend_exec;
        qcfg.backend_ctx = &bctx;
        TriPiVideoJobQueue *q = tripi_video_queue_create(&qcfg, err, sizeof(err));
        CHECK(q != NULL, "V1d: create queue for png_sequence isolation");

        TriPiVideoAsyncReq req;
        memset(&req, 0, sizeof(req));
        req.prompt     = "a cat sunset";
        req.width      = 32u;
        req.height     = 32u;
        req.n_frames   = 5u;
        req.fps        = 16u;
        req.steps      = 1u;
        req.cfg_scale  = 1.0f;
        req.format     = TRIPI_VIDEO_FMT_PNG_SEQ;
        req.output_dir = shared_root;

        TriPiVideoJobSnapshot snap1, snap2;
        CHECK(tripi_video_queue_run_sync(q, &req, &snap1, err, sizeof(err)) == TRIPI_VIDEO_OK &&
              snap1.status == TRIPI_VIDEO_JOB_COMPLETED,
              "V1d: 5-frame png_sequence job 1 completed");

        req.n_frames = 1u;
        CHECK(tripi_video_queue_run_sync(q, &req, &snap2, err, sizeof(err)) == TRIPI_VIDEO_OK &&
              snap2.status == TRIPI_VIDEO_JOB_COMPLETED,
              "V1d: 1-frame png_sequence job 2 completed");
        CHECK(strcmp(snap1.job_id, snap2.job_id) != 0, "V1d: distinct job IDs");

        char dir1[1024], dir2[1024];
        snprintf(dir1, sizeof(dir1), "%s/%s", shared_root, snap1.job_id);
        snprintf(dir2, sizeof(dir2), "%s/%s", shared_root, snap2.job_id);
        CHECK(count_png_frames_in_dir(shared_root) == 0,
              "V1d: no frame_*.png written directly into shared root");
        CHECK(count_png_frames_in_dir(dir1) == 5,
              "V1d: job 1 isolated subdir retains all 5 frames untouched");
        CHECK(count_png_frames_in_dir(dir2) == 1,
              "V1d: job 2 isolated subdir has exact 1 frame (zero stale trailing frames)");

        tripi_video_queue_destroy(q);
    }

    /* 2. Concurrent direct tripi_wan21_generate() calls sharing output_dir produce distinct subdirs */
    {
        char direct_root[768];
        snprintf(direct_root, sizeof(direct_root), "%s/v1d_direct_png", tmp_root);
        CHECK(mkdir(direct_root, 0755) == 0, "V1d: create direct png root");

        V1dConcurrentGenArg a1 = { model_dir, direct_root, 5u, {0}, TRIPI_VIDEO_ERR_BACKEND_FAILED };
        V1dConcurrentGenArg a2 = { model_dir, direct_root, 1u, {0}, TRIPI_VIDEO_ERR_BACKEND_FAILED };
        pthread_t t1, t2;
        CHECK(pthread_create(&t1, NULL, v1d_concurrent_gen_thread, &a1) == 0 &&
              pthread_create(&t2, NULL, v1d_concurrent_gen_thread, &a2) == 0,
              "V1d: spawn concurrent png_sequence generators");
        pthread_join(t1, NULL);
        pthread_join(t2, NULL);

        CHECK(a1.rc == TRIPI_VIDEO_OK && a2.rc == TRIPI_VIDEO_OK,
              "V1d: both concurrent direct png_sequence generations succeeded");
        CHECK(a1.out_job_dir[0] != '\0' && a2.out_job_dir[0] != '\0' &&
              strcmp(a1.out_job_dir, a2.out_job_dir) != 0 &&
              strcmp(a1.out_job_dir, direct_root) != 0 &&
              strcmp(a2.out_job_dir, direct_root) != 0,
              "V1d: concurrent direct runs wrote to distinct per-run subdirectories");
        CHECK(count_png_frames_in_dir(a1.out_job_dir) == 5 &&
              count_png_frames_in_dir(a2.out_job_dir) == 1,
              "V1d: concurrent runs preserved exact per-run frame counts without clobber");
    }

    /* 3. Cancelled/failed png_sequence jobs clean up partial per-job output directories */
    {
        char clean_root[768];
        snprintf(clean_root, sizeof(clean_root), "%s/v1d_cleanup_png", tmp_root);
        CHECK(mkdir(clean_root, 0755) == 0, "V1d: create cleanup png root");

        for (int mode = 0; mode < 2; mode++) {
            V1dPartialBackendCtx pctx;
            memset(&pctx, 0, sizeof(pctx));
            pctx.fail_after_partial = (mode == 1);

            TriPiVideoJobQueueConfig qcfg;
            tripi_video_queue_config_default(&qcfg);
            qcfg.exec_fn     = v1d_partial_png_backend;
            qcfg.backend_ctx = &pctx;
            TriPiVideoJobQueue *q = tripi_video_queue_create(&qcfg, err, sizeof(err));
            CHECK(q != NULL, "V1d: create partial-cleanup queue");

            TriPiVideoAsyncReq req;
            memset(&req, 0, sizeof(req));
            req.prompt     = "cleanup check";
            req.width      = 32u;
            req.height     = 32u;
            req.n_frames   = 5u;
            req.fps        = 16u;
            req.steps      = 1u;
            req.cfg_scale  = 1.0f;
            req.format     = TRIPI_VIDEO_FMT_PNG_SEQ;
            req.output_dir = clean_root;

            TriPiVideoJobSnapshot snap;
            TriPiVideoError rc = tripi_video_queue_run_sync(q, &req, &snap, err, sizeof(err));
            CHECK(rc == (mode == 0 ? TRIPI_VIDEO_ERR_CANCELLED : TRIPI_VIDEO_ERR_BACKEND_FAILED),
                  "V1d: partial png_sequence job returned expected cancel/fail error");
            CHECK(pctx.observed_dir[0] != '\0' && strstr(pctx.observed_dir, snap.job_id) != NULL,
                  "V1d: queue isolated partial job into <output_dir>/<job_id>");
            struct stat st;
            CHECK(stat(pctx.observed_dir, &st) != 0,
                  "V1d: partial per-job png_sequence dir removed cleanly on cancel/failure");
            tripi_video_queue_destroy(q);
        }

        /* Also verify direct tripi_wan21_export_png_sequence honors cancel and leaves no dir */
        char cancel_dir[800];
        snprintf(cancel_dir, sizeof(cancel_dir), "%s/direct_cancel_dir", clean_root);
        TriPiVideoCancelToken ctok;
        tripi_video_cancel_init(&ctok);
        tripi_video_cancel_signal(&ctok);
        uint8_t dummy_rgb[32 * 32 * 3];
        memset(dummy_rgb, 0, sizeof(dummy_rgb));
        CHECK(tripi_wan21_export_png_sequence(dummy_rgb, 1u, 32u, 32u, cancel_dir, &ctok,
                                              err, sizeof(err)) == TRIPI_VIDEO_ERR_CANCELLED,
              "V1d: direct export_png_sequence fails fast on cancel");
        struct stat st;
        CHECK(stat(cancel_dir, &st) != 0,
              "V1d: direct cancelled export_png_sequence leaves no stale output dir");
    }
}

/* ============================================================================
 * Suite 10: Optimization Parity (Batched CFG vs Separate CFG & Multi-Thread)
 * ============================================================================ */

static double w21_vec_cos(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < n; i++) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (na == 0.0 && nb == 0.0) return 1.0;
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

static void test_suite10_opt_parity_and_multithread(const char *model_dir) {
    char err[256] = {0};

    /* 1. UMT5 1-thread vs 4-thread parity (parallel attn + RMSNorm + gated-GELU + BF16 pack) */
    {
        TriPiWan21Umt5 *u1 = tripi_wan21_umt5_load(model_dir, NULL, 1, err, sizeof(err));
        TriPiWan21Umt5 *u4 = tripi_wan21_umt5_load(model_dir, NULL, 4, err, sizeof(err));
        CHECK(u1 != NULL && u4 != NULL, "S10: UMT5 loads at 1T and 4T");
        if (u1 && u4) {
            float e1[16 * 16], e4[16 * 16];
            int n1 = 0, n4 = 0;
            bool ok_u = (tripi_wan21_umt5_encode(u1, "a cat dog sunset ocean", 16, NULL, e1, &n1, err, sizeof(err)) == TRIPI_VIDEO_OK &&
                         tripi_wan21_umt5_encode(u4, "a cat dog sunset ocean", 16, NULL, e4, &n4, err, sizeof(err)) == TRIPI_VIDEO_OK);
            CHECK(ok_u, "S10: UMT5 encodes cleanly at 1T and 4T");
            if (ok_u) {
                double max_d = 0.0;
                for (int i = 0; i < 16 * 16; i++) {
                    double d = fabs((double)e1[i] - (double)e4[i]);
                    if (d > max_d) max_d = d;
                }
                CHECK(n1 == n4 && max_d < 1e-5 && w21_vec_cos(e1, e4, 16u * 16u) >= 0.999999,
                      "S10: UMT5 4T matches 1T within <1e-5 and cos>=0.999999");
            }
        }
        tripi_wan21_umt5_free(u1);
        tripi_wan21_umt5_free(u4);
    }

    /* 2. DiT Batched CFG (B=2) vs Separate CFG (B=1) + 1T vs 4T parity across even & odd N */
    {
        TriPiWan21Dit *d1 = tripi_wan21_dit_load(model_dir, 1, err, sizeof(err));
        TriPiWan21Dit *d4 = tripi_wan21_dit_load(model_dir, 4, err, sizeof(err));
        CHECK(d1 != NULL && d4 != NULL, "S10: DiT loads at 1T and 4T");
        if (d1 && d4) {
            float cond[12 * 16], uncond[12 * 16];
            for (int i = 0; i < 12 * 16; i++) {
                cond[i]   = det_val(31415, (size_t)i, 0.45f);
                uncond[i] = det_val(27182, (size_t)i, 0.45f);
            }
            const int shapes[2][3] = {
                { 2, 4, 4 }, /* N = 2*2*2 = 8 (even) */
                { 1, 6, 6 }, /* N = 1*3*3 = 9 (odd, tests non-multiple-of-4/8 N) */
            };
            for (int si = 0; si < 2; si++) {
                int lt = shapes[si][0], lh = shapes[si][1], lw = shapes[si][2];
                size_t ne = (size_t)4u * (size_t)lt * (size_t)lh * (size_t)lw;
                float *lat_b2_4t = (float *)malloc(ne * sizeof(float));
                float *lat_b1_4t = (float *)malloc(ne * sizeof(float));
                float *lat_b2_1t = (float *)malloc(ne * sizeof(float));
                CHECK(lat_b2_4t != NULL && lat_b1_4t != NULL && lat_b2_1t != NULL,
                      "S10: allocated DiT parity buffers");
                if (lat_b2_4t && lat_b1_4t && lat_b2_1t) {
                    TriPiWan21GenConfig cfg;
                    tripi_wan21_config_default(&cfg);
                    cfg.steps     = 3u;
                    cfg.cfg_scale = 3.5f;
                    cfg.seed      = 98765ULL + (uint64_t)si;
                    cfg.use_unipc = (si == 0);

                    setenv("TRIPI_WAN21_BATCH_CFG", "1", 1);
                    bool ok_b2_4t = (tripi_wan21_dit_denoise(d4, cond, uncond, 12, lt, lh, lw, &cfg,
                                                             lat_b2_4t, NULL, err, sizeof(err)) == TRIPI_VIDEO_OK);
                    CHECK(ok_b2_4t, "S10: DiT 4T batched CFG succeeds");
                    bool ok_b2_1t = (tripi_wan21_dit_denoise(d1, cond, uncond, 12, lt, lh, lw, &cfg,
                                                             lat_b2_1t, NULL, err, sizeof(err)) == TRIPI_VIDEO_OK);
                    CHECK(ok_b2_1t, "S10: DiT 1T batched CFG succeeds");

                    setenv("TRIPI_WAN21_BATCH_CFG", "0", 1);
                    bool ok_b1_4t = (tripi_wan21_dit_denoise(d4, cond, uncond, 12, lt, lh, lw, &cfg,
                                                             lat_b1_4t, NULL, err, sizeof(err)) == TRIPI_VIDEO_OK);
                    CHECK(ok_b1_4t, "S10: DiT 4T separate CFG succeeds");
                    unsetenv("TRIPI_WAN21_BATCH_CFG");

                    if (ok_b2_4t && ok_b1_4t) {
                        double max_cfg = 0.0;
                        for (size_t i = 0u; i < ne; i++) {
                            double dc = fabs((double)lat_b2_4t[i] - (double)lat_b1_4t[i]);
                            if (dc > max_cfg) max_cfg = dc;
                        }
                        CHECK(max_cfg < 1e-5 && w21_vec_cos(lat_b2_4t, lat_b1_4t, ne) >= 0.999999,
                              "S10: DiT batched CFG matches separate CFG (<1e-5, cos>=0.999999)");
                    }
                    if (ok_b2_4t && ok_b2_1t) {
                        double max_mt = 0.0;
                        for (size_t i = 0u; i < ne; i++) {
                            double dm = fabs((double)lat_b2_4t[i] - (double)lat_b2_1t[i]);
                            if (dm > max_mt) max_mt = dm;
                        }
                        CHECK(max_mt < 1e-5 && w21_vec_cos(lat_b2_4t, lat_b2_1t, ne) >= 0.999999,
                              "S10: DiT 4T matches 1T (<1e-5, cos>=0.999999)");
                    }
                }

                free(lat_b2_4t); free(lat_b1_4t); free(lat_b2_1t);
            }
        }
        tripi_wan21_dit_free(d1);
        tripi_wan21_dit_free(d4);
    }

    /* 3. Causal 3D VAE 1T vs 4T parity across 4 latent frames (tests cache slot reuse + fused 3-slice Conv3d) */
    {
        TriPiWan21Vae *v1 = tripi_wan21_vae_load(model_dir, 1, err, sizeof(err));
        TriPiWan21Vae *v4 = tripi_wan21_vae_load(model_dir, 4, err, sizeof(err));
        CHECK(v1 != NULL && v4 != NULL, "S10: VAE loads at 1T and 4T");
        if (v1 && v4) {
            const int lt = 4, lh = 4, lw = 4; /* 13 output frames of 32x32 */
            const int ot = 13, oh = 32, ow = 32;
            size_t ln = (size_t)4u * (size_t)lt * (size_t)lh * (size_t)lw;
            size_t rn = (size_t)ot * (size_t)oh * (size_t)ow * 3u;
            float *lat = (float *)malloc(ln * sizeof(float));
            float *o1  = (float *)malloc(rn * sizeof(float));
            float *o4  = (float *)malloc(rn * sizeof(float));
            float *of  = (float *)malloc(rn * sizeof(float));
            CHECK(lat != NULL && o1 != NULL && o4 != NULL && of != NULL,
                  "S10: allocated VAE parity buffers");
            if (lat && o1 && o4 && of) {
                for (size_t i = 0u; i < ln; i++) lat[i] = det_val(9001, i, 0.6f);

                TriPiWan21VaeDecodeOpts opts;
                tripi_wan21_vae_decode_opts_default(&opts);
                opts.use_feat_cache = true;
                opts.temporal_chunk_lat = 1;
                bool ok_14 = (tripi_wan21_vae_decode(v1, lat, lt, lh, lw, &opts, o1, NULL, err, sizeof(err)) == TRIPI_VIDEO_OK &&
                              tripi_wan21_vae_decode(v4, lat, lt, lh, lw, &opts, o4, NULL, err, sizeof(err)) == TRIPI_VIDEO_OK);
                CHECK(ok_14, "S10: VAE 4-latent chunked decode succeeds at 1T and 4T");
                opts.use_feat_cache = false;
                bool ok_f = (tripi_wan21_vae_decode(v4, lat, lt, lh, lw, &opts, of, NULL, err, sizeof(err)) == TRIPI_VIDEO_OK);
                CHECK(ok_f, "S10: VAE 4-latent full causal decode succeeds at 4T");

                if (ok_14) {
                    double max_mt = 0.0;
                    for (size_t i = 0u; i < rn; i++) {
                        double d1 = fabs((double)o1[i] - (double)o4[i]);
                        if (d1 > max_mt) max_mt = d1;
                    }
                    CHECK(max_mt < 1e-5 && w21_vec_cos(o1, o4, rn) >= 0.999999,
                          "S10: VAE 4T matches 1T (<1e-5, cos>=0.999999)");
                }
                if (ok_14 && ok_f) {
                    double max_fc = 0.0;
                    for (size_t i = 0u; i < rn; i++) {
                        double d2 = fabs((double)o4[i] - (double)of[i]);
                        if (d2 > max_fc) max_fc = d2;
                    }
                    CHECK(max_fc < 1e-4 && w21_vec_cos(o4, of, rn) >= 0.99999,
                          "S10: VAE 4-latent cached decode matches full causal decode after slot buffer reuse");
                }
            }
            free(lat); free(o1); free(o4); free(of);
        }
        tripi_wan21_vae_free(v1);
        tripi_wan21_vae_free(v4);
    }
}

int main(void) {
    char tmp_tmpl[] = "/tmp/tripi_wan21_test_XXXXXX";
    char *tmp_root = mkdtemp(tmp_tmpl);
    CHECK(tmp_root != NULL, "created temp fixture directory");
    if (!tmp_root) return 1;

    char model_dir[1024];
    snprintf(model_dir, sizeof(model_dir), "%s/wan21_tiny", tmp_root);
    CHECK(mkdir(model_dir, 0755) == 0 && build_tiny_wan21_model(model_dir) == 0,
          "built tiny multi-shard Wan 2.1 SafeTensors fixture");

    test_suite1_umt5_sharded(model_dir);
    test_suite2_dit_rope_samplers_teacache_cancel(model_dir);
    test_suite3_causal_3d_vae_feat_cache_parity(model_dir);
    test_suite4_phase_sequential_residency(model_dir);
    test_suite5_muxers_and_guards(tmp_root);
    test_suite6_http_routes_async_sync_d4_cancel(model_dir, tmp_root);
    test_suite7_codex_s5_video_queue_fixes(tmp_root);
    test_suite8_c8f_bounds_memlimits_and_mp4_temp(model_dir, tmp_root);
    test_suite9_v1d_png_sequence_isolation_and_cleanup(model_dir, tmp_root);
    test_suite10_opt_parity_and_multithread(model_dir);

    rm_rf_dir(tmp_root);

    printf("test_wan21_unit: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
