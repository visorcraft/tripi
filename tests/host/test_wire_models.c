/*
 * test_wire_models.c - Host-native end-to-end integration tests under ASan+UBSan+LSan for:
 *   1. Nemotron-Labs-Cascade-3-30B-A3B (nemotron_h_moe):
 *      - Registry descriptor & ops vtable contract (no TRIPI_CAP_STANDALONE)
 *      - Full tripi_engine_create() -> prefill -> decode -> logits -> reset -> generate_ids
 *        on a real synthetic 3-layer (M, E, *) GGUF v3 fixture with embedded tokenizer
 *      - <think> & <tool_call> XML parsing via tripi_nh_parse_response, tripi_tools_parse_output,
 *        and Ollama /api/chat & /api/generate (non-streaming + streaming NDJSON over socketpair)
 *   2. Ideogram 4 (TriPiIdeogram4):
 *      - Registry descriptor & absent-weights diagnostic error
 *      - Auto-detection (tripi_i4_is_model_dir vs tripi_anima_is_model_dir)
 *      - Full end-to-end safetensors load -> Euler flow-matching -> FLUX.2 VAE decode -> PNG
 *        on a real synthetic safetensors diffusers fixture
 *      - HTTP POST /v1/images/generations dispatch over socketpair returning base64 PNG JSON
 */
#define _GNU_SOURCE

#include "tripi_backend_bind.h"
#include "tripi_config.h"
#include "tripi_drafter.h"
#include "tripi_engine_c.h"
#include "tripi_engine_priv.h"
#include "tripi_gguf.h"
#include "tripi_ideogram4.h"
#include "tripi_json.h"
#include "tripi_nemotron_h.h"
#include "tripi_ollama.h"
#include "tripi_png.h"
#include "tripi_registry.h"
#include "tripi_server_http.h"
#include "tripi_tokenizer.h"
#include "tripi_tools.h"
#include "tripi_v4_families.h"

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_pass = 0;

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "  [FAIL] %s:%d: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        exit(1); \
    } \
} while (0)

/* ============================================================================
 * 1. Synthetic 3-layer (M, E, *) nemotron_h_moe GGUF v3 Writer
 * ============================================================================ */

static void w_u32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void w_i32(FILE *f, int32_t v)  { fwrite(&v, 4, 1, f); }
static void w_f32(FILE *f, float v)    { fwrite(&v, 4, 1, f); }
static void w_u64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void w_str(FILE *f, const char *s) {
    uint64_t l = (uint64_t)strlen(s);
    w_u64(f, l);
    if (l > 0) fwrite(s, 1, (size_t)l, f);
}

static void w_kv_str(FILE *f, const char *k, const char *v) {
    w_str(f, k); w_u32(f, TRIPI_GGUF_TYPE_STRING); w_str(f, v);
}
static void w_kv_u32(FILE *f, const char *k, uint32_t v) {
    w_str(f, k); w_u32(f, TRIPI_GGUF_TYPE_UINT32); w_u32(f, v);
}
static void w_kv_f32(FILE *f, const char *k, float v) {
    w_str(f, k); w_u32(f, TRIPI_GGUF_TYPE_FLOAT32); w_f32(f, v);
}
static void w_kv_u32_arr(FILE *f, const char *k, const uint32_t *vals, uint64_t n) {
    w_str(f, k); w_u32(f, TRIPI_GGUF_TYPE_ARRAY); w_u32(f, TRIPI_GGUF_TYPE_UINT32); w_u64(f, n);
    for (uint64_t i = 0; i < n; i++) w_u32(f, vals[i]);
}
static void w_kv_i32_arr(FILE *f, const char *k, const int32_t *vals, uint64_t n) {
    w_str(f, k); w_u32(f, TRIPI_GGUF_TYPE_ARRAY); w_u32(f, TRIPI_GGUF_TYPE_INT32); w_u64(f, n);
    for (uint64_t i = 0; i < n; i++) w_i32(f, vals[i]);
}
static void w_kv_f32_arr(FILE *f, const char *k, const float *vals, uint64_t n) {
    w_str(f, k); w_u32(f, TRIPI_GGUF_TYPE_ARRAY); w_u32(f, TRIPI_GGUF_TYPE_FLOAT32); w_u64(f, n);
    for (uint64_t i = 0; i < n; i++) w_f32(f, vals[i]);
}
static void w_kv_str_arr(FILE *f, const char *k, const char *const *vals, uint64_t n) {
    w_str(f, k); w_u32(f, TRIPI_GGUF_TYPE_ARRAY); w_u32(f, TRIPI_GGUF_TYPE_STRING); w_u64(f, n);
    for (uint64_t i = 0; i < n; i++) w_str(f, vals[i]);
}

typedef struct {
    char     name[128];
    uint32_t ndims;
    uint64_t dims[4];
    float   *data;
    size_t   n_elems;
    uint64_t offset;
} GgufTensorSpec;

static uint64_t g_rng = 0x123456789abcdef0ULL;
static float next_f32(float scale, float bias) {
    g_rng += 0x9e3779b97f4a7c15ULL;
    uint64_t z = g_rng;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    float u = (float)((double)(z >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f;
    return bias + u * scale;
}

static void add_gguf_tensor(GgufTensorSpec *arr, int *n, const char *name,
                            uint32_t ndims, uint64_t d0, uint64_t d1, uint64_t d2,
                            float scale, float bias) {
    GgufTensorSpec *t = &arr[(*n)++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->ndims = ndims;
    t->dims[0] = d0;
    t->dims[1] = d1;
    t->dims[2] = d2;
    size_t ne = (size_t)d0;
    if (ndims >= 2) ne *= (size_t)d1;
    if (ndims >= 3) ne *= (size_t)d2;
    t->n_elems = ne;
    t->data = (float *)malloc(ne * sizeof(float));
    CHECK(t->data != NULL, "OOM synth gguf tensor %s", name);
    for (size_t i = 0; i < ne; i++) t->data[i] = next_f32(scale, bias);
}

/* pad_mode: 0 = native 1D/2D/3D, 1 = pad all tensors to 4D with trailing 1s (llama-quantize parity),
 *           2 = pad to 4D + corrupt 2D blk.2.attn_q.weight with non-1 3rd dim [K,N,2,1],
 *           3 = pad to 4D + corrupt 3D blk.1.ffn_up_exps.weight with non-1 4th dim [K,N,NE,2]. */
static void write_synthetic_cascade3_gguf_ex(const char *path, int pad_mode) {
    g_rng = 0x123456789abcdef0ULL;
    const uint32_t H = 16, V = 32, NL = 3;
    const uint32_t NH = 2, NKV = 1, HD = 8, ROPE_DIM = 4;
    const uint32_t SSM_INNER = 16, SSM_NH = 2, SSM_STATE = 4, SSM_CONV = 4, SSM_GRP = 1;
    const uint32_t NE = 4, TOPK = 2, MOE_FF = 16, SH_FF = 16;
    const uint32_t CONV_DIM = SSM_INNER + 2 * SSM_GRP * SSM_STATE; /* 16 + 8 = 24 */
    const uint32_t SSM_IN_DIM = SSM_INNER + CONV_DIM + SSM_NH;     /* 16 + 24 + 2 = 42 */

    static const char *const VOCAB[32] = {
        "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>",
        "</think>", "<tool_call>", "</tool_call>", "hello",
        " world", "!", " the", " cat", " sat", " on", " mat", ".",
        "A", "B", "C", "D", "E", "F", "G", "H",
        "0", "1", "2", "3", "4", "5", "\n", " "
    };
    float tok_scores[32];
    int32_t tok_types[32];
    for (int i = 0; i < 32; i++) {
        tok_scores[i] = -(float)i;
        tok_types[i] = (i < 7) ? 3 : 1; /* control tokens for 0..6 */
    }

    GgufTensorSpec ts[64];
    int nt = 0;
    add_gguf_tensor(ts, &nt, "token_embd.weight", 2, H, V, 0, 0.1f, 0.0f);
    add_gguf_tensor(ts, &nt, "output_norm.weight", 1, H, 0, 0, 0.02f, 1.0f);
    add_gguf_tensor(ts, &nt, "output.weight", 2, H, V, 0, 0.1f, 0.0f);

    /* Layer 0: Mamba-2 ('M') */
    add_gguf_tensor(ts, &nt, "blk.0.attn_norm.weight", 1, H, 0, 0, 0.02f, 1.0f);
    add_gguf_tensor(ts, &nt, "blk.0.ssm_in.weight", 2, H, SSM_IN_DIM, 0, 0.08f, 0.0f);
    add_gguf_tensor(ts, &nt, "blk.0.ssm_out.weight", 2, SSM_INNER, H, 0, 0.08f, 0.0f);
    add_gguf_tensor(ts, &nt, "blk.0.ssm_conv1d.weight", 2, SSM_CONV, CONV_DIM, 0, 0.08f, 0.0f);
    add_gguf_tensor(ts, &nt, "blk.0.ssm_conv1d.bias", 1, CONV_DIM, 0, 0, 0.01f, 0.0f);
    add_gguf_tensor(ts, &nt, "blk.0.ssm_dt.bias", 1, SSM_NH, 0, 0, 0.05f, 0.1f);
    add_gguf_tensor(ts, &nt, "blk.0.ssm_a", 1, SSM_NH, 0, 0, 0.05f, -0.5f);
    add_gguf_tensor(ts, &nt, "blk.0.ssm_d", 1, SSM_NH, 0, 0, 0.02f, 1.0f);
    add_gguf_tensor(ts, &nt, "blk.0.ssm_norm.weight", 1, SSM_INNER, 0, 0, 0.02f, 1.0f);

    /* Layer 1: Sparse ReLU2 MoE ('E') */
    add_gguf_tensor(ts, &nt, "blk.1.attn_norm.weight", 1, H, 0, 0, 0.02f, 1.0f);
    add_gguf_tensor(ts, &nt, "blk.1.ffn_gate_inp.weight", 2, H, NE, 0, 0.1f, 0.0f);
    add_gguf_tensor(ts, &nt, "blk.1.exp_probs_b.bias", 1, NE, 0, 0, 0.02f, 0.0f);
    add_gguf_tensor(ts, &nt, "blk.1.ffn_up_exps.weight", 3, H, MOE_FF, NE, 0.08f, 0.0f);
    add_gguf_tensor(ts, &nt, "blk.1.ffn_down_exps.weight", 3, MOE_FF, H, NE, 0.08f, 0.0f);
    add_gguf_tensor(ts, &nt, "blk.1.ffn_up_shexp.weight", 2, H, SH_FF, 0, 0.08f, 0.0f);
    add_gguf_tensor(ts, &nt, "blk.1.ffn_down_shexp.weight", 2, SH_FF, H, 0, 0.08f, 0.0f);

    /* Layer 2: Partial-RoPE GQA Attention ('*') */
    add_gguf_tensor(ts, &nt, "blk.2.attn_norm.weight", 1, H, 0, 0, 0.02f, 1.0f);
    add_gguf_tensor(ts, &nt, "blk.2.attn_q.weight", 2, H, NH * HD, 0, 0.08f, 0.0f);
    add_gguf_tensor(ts, &nt, "blk.2.attn_k.weight", 2, H, NKV * HD, 0, 0.08f, 0.0f);
    add_gguf_tensor(ts, &nt, "blk.2.attn_v.weight", 2, H, NKV * HD, 0, 0.08f, 0.0f);
    add_gguf_tensor(ts, &nt, "blk.2.attn_output.weight", 2, NH * HD, H, 0, 0.08f, 0.0f);

    if (pad_mode >= 1) {
        for (int i = 0; i < nt; i++) {
            for (uint32_t d = ts[i].ndims; d < 4u; d++) ts[i].dims[d] = 1u;
            ts[i].ndims = 4u;
            if ((pad_mode == 2 && strcmp(ts[i].name, "blk.2.attn_q.weight") == 0) ||
                (pad_mode == 3 && strcmp(ts[i].name, "blk.1.ffn_up_exps.weight") == 0)) {
                uint32_t bad_axis = (pad_mode == 2) ? 2u : 3u;
                ts[i].dims[bad_axis] = 2u;
                size_t new_ne = ts[i].n_elems * 2u;
                float *nd = (float *)realloc(ts[i].data, new_ne * sizeof(float));
                CHECK(nd != NULL, "OOM corrupt tensor %s", ts[i].name);
                memcpy(nd + ts[i].n_elems, nd, ts[i].n_elems * sizeof(float));
                ts[i].data = nd;
                ts[i].n_elems = new_ne;
            }
        }
    }

    uint64_t off = 0;
    for (int i = 0; i < nt; i++) {
        ts[i].offset = off;
        uint64_t nb = (uint64_t)ts[i].n_elems * 4u;
        off += (nb + 31u) & ~31ULL;
    }

    FILE *f = fopen(path, "wb");
    CHECK(f != NULL, "fopen %s", path);
    fwrite("GGUF", 1, 4, f);
    w_u32(f, 3);
    w_u64(f, (uint64_t)nt);
    w_u64(f, 27); /* KV count */

    const uint32_t kv_heads[3] = { 0, 0, NKV };
    const uint32_t ff_lens[3]  = { 0, MOE_FF, 0 };

    w_kv_str(f, "general.architecture", "nemotron_h_moe");
    w_kv_u32(f, "nemotron_h_moe.block_count", NL);
    w_kv_u32(f, "nemotron_h_moe.embedding_length", H);
    w_kv_u32(f, "nemotron_h_moe.vocab_size", V);
    w_kv_u32(f, "nemotron_h_moe.context_length", 256);
    w_kv_f32(f, "nemotron_h_moe.attention.layer_norm_rms_epsilon", 1e-5f);
    w_kv_u32(f, "nemotron_h_moe.attention.head_count", NH);
    w_kv_u32_arr(f, "nemotron_h_moe.attention.head_count_kv", kv_heads, 3);
    w_kv_u32(f, "nemotron_h_moe.attention.key_length", HD);
    w_kv_u32(f, "nemotron_h_moe.rope.dimension_count", ROPE_DIM);
    w_kv_f32(f, "nemotron_h_moe.rope.freq_base", 10000.0f);
    w_kv_u32(f, "nemotron_h_moe.ssm.conv_kernel", SSM_CONV);
    w_kv_u32(f, "nemotron_h_moe.ssm.state_size", SSM_STATE);
    w_kv_u32(f, "nemotron_h_moe.ssm.group_count", SSM_GRP);
    w_kv_u32(f, "nemotron_h_moe.ssm.inner_size", SSM_INNER);
    w_kv_u32(f, "nemotron_h_moe.ssm.time_step_rank", SSM_NH);
    w_kv_u32(f, "nemotron_h_moe.expert_count", NE);
    w_kv_u32(f, "nemotron_h_moe.expert_used_count", TOPK);
    w_kv_u32_arr(f, "nemotron_h_moe.feed_forward_length", ff_lens, 3);
    w_kv_u32(f, "nemotron_h_moe.expert_feed_forward_length", MOE_FF);
    w_kv_u32(f, "nemotron_h_moe.expert_shared_feed_forward_length", SH_FF);
    w_kv_str(f, "tokenizer.ggml.model", "gpt2");
    w_kv_str_arr(f, "tokenizer.ggml.tokens", VOCAB, 32);
    w_kv_f32_arr(f, "tokenizer.ggml.scores", tok_scores, 32);
    w_kv_i32_arr(f, "tokenizer.ggml.token_type", tok_types, 32);
    w_kv_u32(f, "tokenizer.ggml.bos_token_id", 1);
    w_kv_u32(f, "tokenizer.ggml.eos_token_id", 2);

    for (int i = 0; i < nt; i++) {
        w_str(f, ts[i].name);
        w_u32(f, ts[i].ndims);
        for (uint32_t d = 0; d < ts[i].ndims; d++) w_u64(f, ts[i].dims[d]);
        w_u32(f, 0); /* GGML_TYPE_F32 */
        w_u64(f, ts[i].offset);
    }

    long pos = ftell(f);
    long pad = (32 - (pos % 32)) % 32;
    for (long p = 0; p < pad; p++) fputc(0, f);

    uint8_t zpad[32] = {0};
    for (int i = 0; i < nt; i++) {
        fwrite(ts[i].data, sizeof(float), ts[i].n_elems, f);
        size_t nb = ts[i].n_elems * 4u;
        size_t rem = (32u - (nb % 32u)) % 32u;
        if (rem) fwrite(zpad, 1, rem, f);
        free(ts[i].data);
    }
    fclose(f);
}

static void write_synthetic_cascade3_gguf(const char *path) {
    write_synthetic_cascade3_gguf_ex(path, 0);
}

/* ============================================================================
 * 2. Synthetic Ideogram 4 Safetensors Fixture Writer (DiT + FLUX.2 KL VAE)
 * ============================================================================ */

typedef struct {
    char     name[128];
    char     dtype[8];
    int      ndims;
    uint64_t dims[4];
    void    *data;
    size_t   nbytes;
} StSpec;

static void add_st_f32(StSpec *arr, int *n, const char *name,
                       int ndims, uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3,
                       float scale, float bias) {
    StSpec *e = &arr[(*n)++];
    memset(e, 0, sizeof(*e));
    snprintf(e->name, sizeof(e->name), "%s", name);
    snprintf(e->dtype, sizeof(e->dtype), "F32");
    e->ndims = ndims;
    e->dims[0] = d0; e->dims[1] = d1; e->dims[2] = d2; e->dims[3] = d3;
    size_t ne = (size_t)d0;
    if (ndims >= 2) ne *= (size_t)d1;
    if (ndims >= 3) ne *= (size_t)d2;
    if (ndims >= 4) ne *= (size_t)d3;
    e->nbytes = ne * sizeof(float);
    float *buf = (float *)malloc(e->nbytes);
    CHECK(buf != NULL, "OOM st tensor %s", name);
    for (size_t i = 0; i < ne; i++) buf[i] = next_f32(scale, bias);
    e->data = buf;
}

static void add_st_nf4(StSpec *arr, int *n, const char *prefix, int out_f, int in_f) {
    size_t ne = (size_t)out_f * (size_t)in_f;
    size_t nb = (ne + 1u) / 2u;
    size_t n_blocks = (ne + 63u) / 64u;
    StSpec *ew = &arr[(*n)++];
    memset(ew, 0, sizeof(*ew));
    snprintf(ew->name, sizeof(ew->name), "%s.weight", prefix);
    snprintf(ew->dtype, sizeof(ew->dtype), "U8");
    ew->ndims = 2; ew->dims[0] = (uint64_t)nb; ew->dims[1] = 1;
    ew->nbytes = nb;
    uint8_t *wbuf = (uint8_t *)malloc(nb);
    CHECK(wbuf != NULL, "OOM nf4 weight");
    for (size_t i = 0; i < nb; i++) wbuf[i] = (uint8_t)(((i * 3u + 5u) & 0x0Fu) << 4 | ((i * 7u + 1u) & 0x0Fu));
    ew->data = wbuf;

    StSpec *ea = &arr[(*n)++];
    memset(ea, 0, sizeof(*ea));
    snprintf(ea->name, sizeof(ea->name), "%s.weight.absmax", prefix);
    snprintf(ea->dtype, sizeof(ea->dtype), "F32");
    ea->ndims = 1; ea->dims[0] = (uint64_t)n_blocks;
    ea->nbytes = n_blocks * sizeof(float);
    float *abuf = (float *)malloc(ea->nbytes);
    CHECK(abuf != NULL, "OOM nf4 absmax");
    for (size_t i = 0; i < n_blocks; i++) abuf[i] = 0.05f;
    ea->data = abuf;
}

static void write_st_file(const char *path, StSpec *entries, int n) {
    char *hdr = (char *)malloc(65536u);
    CHECK(hdr != NULL, "OOM hdr");
    size_t hp = 0;
    hp += (size_t)snprintf(hdr + hp, 65536u - hp, "{");
    size_t data_off = 0;
    for (int i = 0; i < n; i++) {
        StSpec *e = &entries[i];
        hp += (size_t)snprintf(hdr + hp, 65536u - hp, "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[",
                               i ? "," : "", e->name, e->dtype);
        for (int d = 0; d < e->ndims; d++) {
            hp += (size_t)snprintf(hdr + hp, 65536u - hp, "%s%llu",
                                   d ? "," : "", (unsigned long long)e->dims[d]);
        }
        hp += (size_t)snprintf(hdr + hp, 65536u - hp, "],\"data_offsets\":[%zu,%zu]}",
                               data_off, data_off + e->nbytes);
        data_off += e->nbytes;
    }
    hp += (size_t)snprintf(hdr + hp, 65536u - hp, "}");

    FILE *fp = fopen(path, "wb");
    CHECK(fp != NULL, "fopen %s", path);
    uint64_t hdr_len = (uint64_t)hp;
    CHECK(fwrite(&hdr_len, 8, 1, fp) == 1, "write hdr len");
    CHECK(fwrite(hdr, 1, hp, fp) == hp, "write hdr");
    for (int i = 0; i < n; i++) {
        CHECK(fwrite(entries[i].data, 1, entries[i].nbytes, fp) == entries[i].nbytes, "write tensor");
        free(entries[i].data);
    }
    fclose(fp);
    free(hdr);
}

static void add_vae_gn(StSpec *arr, int *n, const char *pfx, int ch) {
    char k[128];
    snprintf(k, sizeof(k), "%s.weight", pfx); add_st_f32(arr, n, k, 1, (uint64_t)ch, 0, 0, 0, 0.01f, 1.0f);
    snprintf(k, sizeof(k), "%s.bias",   pfx); add_st_f32(arr, n, k, 1, (uint64_t)ch, 0, 0, 0, 0.01f, 0.0f);
}

static void add_vae_conv(StSpec *arr, int *n, const char *pfx, int cout, int cin, int ks) {
    char k[128];
    snprintf(k, sizeof(k), "%s.weight", pfx);
    add_st_f32(arr, n, k, 4, (uint64_t)cout, (uint64_t)cin, (uint64_t)ks, (uint64_t)ks, 0.05f, 0.0f);
    snprintf(k, sizeof(k), "%s.bias", pfx);
    add_st_f32(arr, n, k, 1, (uint64_t)cout, 0, 0, 0, 0.01f, 0.0f);
}

static void add_vae_resblock(StSpec *arr, int *n, const char *pfx, int cin, int cout) {
    char k[128];
    snprintf(k, sizeof(k), "%s.norm1", pfx); add_vae_gn(arr, n, k, cin);
    snprintf(k, sizeof(k), "%s.conv1", pfx); add_vae_conv(arr, n, k, cout, cin, 3);
    snprintf(k, sizeof(k), "%s.norm2", pfx); add_vae_gn(arr, n, k, cout);
    snprintf(k, sizeof(k), "%s.conv2", pfx); add_vae_conv(arr, n, k, cout, cout, 3);
    if (cin != cout) {
        snprintf(k, sizeof(k), "%s.nin_shortcut", pfx);
        add_vae_conv(arr, n, k, cout, cin, 1);
    }
}

static void write_synthetic_ideogram4_dir(const char *dir) {
    char p[2048];
    CHECK(mkdir(dir, 0755) == 0 || errno == EEXIST, "mkdir %s", dir);
    snprintf(p, sizeof(p), "%s/transformer", dir);
    CHECK(mkdir(p, 0755) == 0 || errno == EEXIST, "mkdir transformer");
    snprintf(p, sizeof(p), "%s/vae", dir);
    CHECK(mkdir(p, 0755) == 0 || errno == EEXIST, "mkdir vae");

    /* Write ideogram4_config.json */
    snprintf(p, sizeof(p), "%s/ideogram4_config.json", dir);
    FILE *cf = fopen(p, "wb");
    CHECK(cf != NULL, "fopen ideogram4_config.json");
    fprintf(cf,
        "{\n"
        "  \"emb_dim\": 16,\n"
        "  \"num_layers\": 1,\n"
        "  \"num_heads\": 2,\n"
        "  \"intermediate_size\": 32,\n"
        "  \"adaln_dim\": 8,\n"
        "  \"ae_channels\": 4,\n"
        "  \"patch_size\": 2,\n"
        "  \"in_channels\": 16,\n"
        "  \"ae_scale_factor\": 8,\n"
        "  \"qwen_hidden_size\": 8,\n"
        "  \"num_activation_layers\": 2,\n"
        "  \"llm_features_dim\": 16,\n"
        "  \"mrope_section\": [2, 1, 1],\n"
        "  \"vae_ch\": 4,\n"
        "  \"vae_ch_mult\": [1, 1, 1, 1],\n"
        "  \"vae_num_res_blocks\": 1,\n"
        "  \"vae_num_groups\": 2\n"
        "}\n");
    fclose(cf);

    /* Write transformer/model.safetensors */
    StSpec dit_e[64];
    int nd = 0;
    add_st_f32(dit_e, &nd, "input_proj.weight", 2, 16, 16, 0, 0, 0.05f, 0.0f);
    add_st_f32(dit_e, &nd, "input_proj.bias", 1, 16, 0, 0, 0, 0.01f, 0.0f);
    add_st_f32(dit_e, &nd, "llm_cond_norm.weight", 1, 16, 0, 0, 0, 0.01f, 1.0f);
    add_st_f32(dit_e, &nd, "llm_cond_proj.weight", 2, 16, 16, 0, 0, 0.05f, 0.0f);
    add_st_f32(dit_e, &nd, "llm_cond_proj.bias", 1, 16, 0, 0, 0, 0.01f, 0.0f);
    add_st_f32(dit_e, &nd, "t_embedding.mlp_in.weight", 2, 16, 16, 0, 0, 0.05f, 0.0f);
    add_st_f32(dit_e, &nd, "t_embedding.mlp_in.bias", 1, 16, 0, 0, 0, 0.01f, 0.0f);
    add_st_f32(dit_e, &nd, "t_embedding.mlp_out.weight", 2, 16, 16, 0, 0, 0.05f, 0.0f);
    add_st_f32(dit_e, &nd, "t_embedding.mlp_out.bias", 1, 16, 0, 0, 0, 0.01f, 0.0f);
    add_st_f32(dit_e, &nd, "adaln_proj.weight", 2, 8, 16, 0, 0, 0.05f, 0.0f);
    add_st_f32(dit_e, &nd, "adaln_proj.bias", 1, 8, 0, 0, 0, 0.01f, 0.0f);
    add_st_f32(dit_e, &nd, "embed_image_indicator.weight", 2, 2, 16, 0, 0, 0.02f, 0.0f);

    add_st_f32(dit_e, &nd, "layers.0.attention.qkv.weight", 2, 48, 16, 0, 0, 0.05f, 0.0f);
    add_st_f32(dit_e, &nd, "layers.0.attention.norm_q.weight", 1, 8, 0, 0, 0, 0.01f, 1.0f);
    add_st_f32(dit_e, &nd, "layers.0.attention.norm_k.weight", 1, 8, 0, 0, 0, 0.01f, 1.0f);
    add_st_f32(dit_e, &nd, "layers.0.attention.o.weight", 2, 16, 16, 0, 0, 0.05f, 0.0f);
    add_st_f32(dit_e, &nd, "layers.0.feed_forward.w1.weight", 2, 32, 16, 0, 0, 0.05f, 0.0f);
    add_st_f32(dit_e, &nd, "layers.0.feed_forward.w2.weight", 2, 16, 32, 0, 0, 0.05f, 0.0f);
    add_st_f32(dit_e, &nd, "layers.0.feed_forward.w3.weight", 2, 32, 16, 0, 0, 0.05f, 0.0f);
    add_st_f32(dit_e, &nd, "layers.0.attention_norm1.weight", 1, 16, 0, 0, 0, 0.01f, 1.0f);
    add_st_f32(dit_e, &nd, "layers.0.attention_norm2.weight", 1, 16, 0, 0, 0, 0.01f, 1.0f);
    add_st_f32(dit_e, &nd, "layers.0.ffn_norm1.weight", 1, 16, 0, 0, 0, 0.01f, 1.0f);
    add_st_f32(dit_e, &nd, "layers.0.ffn_norm2.weight", 1, 16, 0, 0, 0, 0.01f, 1.0f);
    add_st_f32(dit_e, &nd, "layers.0.adaln_modulation.weight", 2, 64, 8, 0, 0, 0.02f, 0.0f);
    add_st_f32(dit_e, &nd, "layers.0.adaln_modulation.bias", 1, 64, 0, 0, 0, 0.01f, 0.0f);

    add_st_f32(dit_e, &nd, "final_layer.adaln_modulation.weight", 2, 16, 8, 0, 0, 0.02f, 0.0f);
    add_st_f32(dit_e, &nd, "final_layer.adaln_modulation.bias", 1, 16, 0, 0, 0, 0.01f, 0.0f);
    add_st_f32(dit_e, &nd, "final_layer.linear.weight", 2, 16, 16, 0, 0, 0.05f, 0.0f);
    add_st_f32(dit_e, &nd, "final_layer.linear.bias", 1, 16, 0, 0, 0, 0.01f, 0.0f);

    snprintf(p, sizeof(p), "%s/transformer/model.safetensors", dir);
    write_st_file(p, dit_e, nd);

    /* Write vae/diffusion_pytorch_model.safetensors (ae_channels=4, vae_ch=4, ch_mult=[1,1,1,1], res=1) */
    StSpec vae_e[256];
    int nv = 0;
    add_vae_conv(vae_e, &nv, "decoder.post_quant_conv", 4, 4, 1);
    add_vae_conv(vae_e, &nv, "decoder.conv_in", 4, 4, 3);
    add_vae_resblock(vae_e, &nv, "decoder.mid.block_1", 4, 4);
    add_vae_gn(vae_e, &nv, "decoder.mid.attn_1.norm", 4);
    add_vae_conv(vae_e, &nv, "decoder.mid.attn_1.q", 4, 4, 1);
    add_vae_conv(vae_e, &nv, "decoder.mid.attn_1.k", 4, 4, 1);
    add_vae_conv(vae_e, &nv, "decoder.mid.attn_1.v", 4, 4, 1);
    add_vae_conv(vae_e, &nv, "decoder.mid.attn_1.proj_out", 4, 4, 1);
    add_vae_resblock(vae_e, &nv, "decoder.mid.block_2", 4, 4);

    for (int lv = 3; lv >= 0; lv--) {
        for (int b = 0; b < 2; b++) {
            char bp[128];
            snprintf(bp, sizeof(bp), "decoder.up.%d.block.%d", lv, b);
            add_vae_resblock(vae_e, &nv, bp, 4, 4);
        }
        if (lv != 0) {
            char up[128];
            snprintf(up, sizeof(up), "decoder.up.%d.upsample.conv", lv);
            add_vae_conv(vae_e, &nv, up, 4, 4, 3);
        }
    }
    add_vae_gn(vae_e, &nv, "decoder.norm_out", 4);
    add_vae_conv(vae_e, &nv, "decoder.conv_out", 3, 4, 3);

    snprintf(p, sizeof(p), "%s/vae/diffusion_pytorch_model.safetensors", dir);
    write_st_file(p, vae_e, nv);
}

/* ============================================================================
 * 3. Socketpair HTTP Helper for Ollama & /v1/images/generations E2E
 * ============================================================================ */

typedef struct {
    TriPiHttpRouter *router;
    int              fd;
} HttpDispatchArg;

static void *http_dispatch_thread(void *arg) {
    HttpDispatchArg *a = (HttpDispatchArg *)arg;
    (void)tripi_http_dispatch_fd(a->router, a->fd);
    shutdown(a->fd, SHUT_WR);
    close(a->fd);
    return NULL;
}

static char *send_http_req(TriPiHttpRouter *router, const char *raw_req, size_t *out_len) {
    int sv[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair");
    HttpDispatchArg arg = { router, sv[1] };
    pthread_t th;
    CHECK(pthread_create(&th, NULL, http_dispatch_thread, &arg) == 0, "pthread_create");

    size_t rlen = strlen(raw_req);
    size_t sent = 0;
    while (sent < rlen) {
        ssize_t n = send(sv[0], raw_req + sent, rlen - sent, 0);
        CHECK(n > 0, "send");
        sent += (size_t)n;
    }

    size_t cap = 8192, len = 0;
    char *buf = (char *)malloc(cap);
    CHECK(buf != NULL, "OOM resp");
    for (;;) {
        if (len + 4096 >= cap) {
            cap *= 2;
            buf = (char *)realloc(buf, cap);
            CHECK(buf != NULL, "OOM realloc");
        }
        ssize_t n = recv(sv[0], buf + len, cap - len - 1, 0);
        if (n <= 0) break;
        len += (size_t)n;
    }
    buf[len] = '\0';
    close(sv[0]);
    pthread_join(th, NULL);
    if (out_len) *out_len = len;
    return buf;
}

/* ============================================================================
 * 4. Mock Ollama Backend for nemotron_h_moe <think>/<tool_call> E2E
 * ============================================================================ */

typedef struct {
    const char *reply_text;
    bool        emitted;
    int         pipe_fds[2];
} MockNhHandle;

typedef struct {
    const char *reply_text;
} MockNhBackend;

static void mock_nh_get_info(void *user, TriPiOllamaModelInfo *out) {
    (void)user;
    memset(out, 0, sizeof(*out));
    snprintf(out->model_name, sizeof(out->model_name), "nemotron-cascade-3-30b-a3b");
    snprintf(out->arch, sizeof(out->arch), "nemotron_h_moe");
    snprintf(out->active_template, sizeof(out->active_template), "qwen35");
    out->tmax = 8192;
    out->has_tools = true;
}

static int mock_nh_submit(void *user, const TriPiOllamaGenReq *req,
                          TriPiOllamaSubmitOut *out, int *err_status,
                          char *err_msg, size_t err_cap) {
    (void)err_status; (void)err_msg; (void)err_cap;
    MockNhBackend *b = (MockNhBackend *)user;
    MockNhHandle *h = (MockNhHandle *)calloc(1, sizeof(*h));
    CHECK(h != NULL, "OOM MockNhHandle");
    h->reply_text = b->reply_text;
    h->pipe_fds[0] = -1;
    h->pipe_fds[1] = -1;
    if (req->stream) {
        CHECK(pipe(h->pipe_fds) == 0, "pipe");
        char one = 1;
        CHECK(write(h->pipe_fds[1], &one, 1) == 1, "wake write");
    }
    out->handle          = h;
    out->req_seq         = 1;
    out->parse_tools     = (req->jtools != NULL);
    out->starts_in_think = req->enable_thinking;
    out->glimmer_mode    = false;
    return 0;
}

static int mock_nh_wake_fd(void *user, void *handle) {
    (void)user;
    MockNhHandle *h = (MockNhHandle *)handle;
    return h->pipe_fds[0];
}

static int mock_nh_drain_chunks(void *user, void *handle, TriPiSseChunkCb on_chunk, void *cb_user) {
    (void)user;
    MockNhHandle *h = (MockNhHandle *)handle;
    if (!h->emitted && h->reply_text) {
        size_t len = strlen(h->reply_text);
        int count = 0;
        for (size_t i = 0; i < len; i += 5) {
            size_t chunk = (len - i > 5) ? 5 : (len - i);
            on_chunk((int32_t)i, h->reply_text + i, chunk, cb_user);
            count++;
        }
        h->emitted = true;
        return count;
    }
    return -1;
}

static bool mock_nh_is_done(void *user, void *handle) {
    (void)user;
    MockNhHandle *h = (MockNhHandle *)handle;
    return h->emitted;
}

static bool mock_nh_was_cancelled(void *user, void *handle) {
    (void)user; (void)handle;
    return false;
}

static void mock_nh_cancel(void *user, void *handle, const char *reason) {
    (void)user; (void)handle; (void)reason;
}

static int mock_nh_wait_done(void *user, void *handle, char **out_text,
                             size_t *out_len, TriPiGenStats *out_st) {
    (void)user;
    MockNhHandle *h = (MockNhHandle *)handle;
    if (out_text) *out_text = strdup(h->reply_text ? h->reply_text : "");
    if (out_len)  *out_len  = h->reply_text ? strlen(h->reply_text) : 0u;
    if (out_st) {
        memset(out_st, 0, sizeof(*out_st));
        out_st->prompt_tokens = 8;
        out_st->generated_tokens = 12;
        snprintf(out_st->finish_reason, sizeof(out_st->finish_reason), "stop");
    }
    return 0;
}

static void mock_nh_release(void *user, void *handle) {
    (void)user;
    MockNhHandle *h = (MockNhHandle *)handle;
    if (!h) return;
    if (h->pipe_fds[0] >= 0) close(h->pipe_fds[0]);
    if (h->pipe_fds[1] >= 0) close(h->pipe_fds[1]);
    free(h);
}

/* ============================================================================
 * 5. Mock /v1/images/generations Route Handler (exact tripi_server.c Ideogram 4 path)
 * ============================================================================ */

typedef struct {
    TriPiHttpTransport *tp;
    const char         *model_dir;
} I4RouteCtx;

static void route_i4_images(int fd, const TriPiHttpReq *req, void *user) {
    I4RouteCtx *rc = (I4RouteCtx *)user;
    TriPiJson *body = tripi_json_parse(req->body, req->body_len);
    CHECK(body != NULL && body->type == TRIPI_JSON_OBJECT, "parse images JSON");
    const char *prompt = tripi_json_get_str(body, "prompt", "");
    int w = (int)tripi_json_get_i64(body, "width", 16);
    int h = (int)tripi_json_get_i64(body, "height", 16);
    int steps = (int)tripi_json_get_i64(body, "steps", 2);

    TriPiIdeogram4GenConfig gcfg;
    tripi_i4_gen_config_preset(&gcfg, TRIPI_I4_PRESET_DEFAULT_20);
    gcfg.width = w;
    gcfg.height = h;
    gcfg.num_steps = steps;
    gcfg.seed = 42;
    gcfg.n_threads = 1;

    uint8_t *png = NULL;
    size_t png_len = 0;
    TriPiIdeogram4Stats st;
    char err[256] = {0};
    int grc = tripi_i4_generate_png(rc->model_dir, prompt, &gcfg, &png, &png_len, &st, err, sizeof(err));
    tripi_json_free(body);
    CHECK(grc == 0 && png != NULL && png_len > 8, "tripi_i4_generate_png failed: %s", err);
    CHECK(memcmp(png, "\x89PNG\r\n\x1a\n", 8) == 0, "valid PNG signature");

    size_t b64_len = 0;
    char *b64 = tripi_base64_encode(png, png_len, &b64_len);
    free(png);
    CHECK(b64 != NULL && b64_len > 16, "base64 encode");

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, b64_len + 256u);
    tripi_jb_puts(&jb, "{\"created\":1,\"data\":[{\"b64_json\":\"");
    tripi_jb_raw(&jb, b64, b64_len);
    tripi_jb_printf(&jb, "\"}],\"tripi_stats\":{\"backend\":\"ideogram4\",\"steps_executed\":%d}}",
                    st.steps_executed);
    free(b64);

    tripi_http_send_json(rc->tp, fd, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

/* ============================================================================
 * 6. Test Suites
 * ============================================================================ */

static void test_registry_and_routing(void) {
    TriPiArchProbe p;
    memset(&p, 0, sizeof(p));
    p.arch = "nemotron_h_moe";
    const TriPiArchDescriptor *d = tripi_registry_find(&p);
    CHECK(d != NULL && strcmp(d->name, "nemotron_h_moe") == 0, "nemotron_h_moe registry lookup");
    CHECK(d->family == TRIPI_FAMILY_NEMOTRON_H, "nemotron_h_moe family == TRIPI_FAMILY_NEMOTRON_H");
    CHECK((d->caps & TRIPI_CAP_STANDALONE) == 0, "nemotron_h_moe must NOT have TRIPI_CAP_STANDALONE");
    CHECK((d->caps & TRIPI_CAP_PREFILL) != 0 && (d->caps & TRIPI_CAP_STEP) != 0 &&
          (d->caps & TRIPI_CAP_BODY_STEP) != 0 && (d->caps & TRIPI_CAP_LOGITS) != 0 &&
          (d->caps & TRIPI_CAP_RECURRENT) != 0, "nemotron_h_moe caps");
    CHECK(d->load != NULL, "nemotron_h_moe real loader hook");
    CHECK(d->ops.destroy && d->ops.reset && d->ops.prefill && d->ops.step &&
          d->ops.body_step && d->ops.logits, "nemotron_h_moe real ops vtable");

    memset(&p, 0, sizeof(p));
    p.arch = "ideogram4";
    const TriPiArchDescriptor *di = tripi_registry_find(&p);
    CHECK(di != NULL && strcmp(di->name, "ideogram4") == 0, "ideogram4 registry lookup");
    CHECK((di->caps & TRIPI_CAP_STANDALONE) != 0 && di->load != NULL, "ideogram4 diagnostic loader");

    CHECK(strcmp(tripi_chat_detect_template("nemotron_h_moe", NULL, NULL), "qwen35") == 0,
          "nemotron_h_moe default template is qwen35");

    TriPiToolRoute tr;
    CHECK(tripi_tools_route("nemotron_h_moe", NULL, NULL, true, true, NULL, &tr) == 0, "tools route");
    CHECK(tr.shell == TRIPI_TOOL_SHELL_QWEN35 && tr.format == TRIPI_TOOL_FMT_XML,
          "nemotron_h_moe routes to XML tool calling");

    printf("[PASS] test_registry_and_routing\n");
    g_pass++;
}

static void mock_gpu_head_launch_fail(const float *x, const float *norm_w, float eps, int m) {
    (void)x; (void)norm_w; (void)eps; (void)m;
}

static void mock_gpu_head_wait_fail(int m, float *gmax, int32_t *gid, float *cmax, int32_t *cid,
                                    double *gms, double *cms) {
    for (int i = 0; i < m; i++) {
        if (gmax) gmax[i] = -3.4e38f;
        if (gid)  gid[i]  = -1; /* Simulate Vulkan GPU fault/timeout */
        if (cmax) cmax[i] = -3.4e38f;
        if (cid)  cid[i]  = -1;
    }
    if (gms) *gms = 0.0;
    if (cms) *cms = 0.0;
}

static void test_cascade3_engine_e2e(const char *tmp_dir) {
    char gguf_path[1024];
    snprintf(gguf_path, sizeof(gguf_path), "%s/cascade3_mini.gguf", tmp_dir);
    write_synthetic_cascade3_gguf(gguf_path);

    TriPiEngineConfig cfg;
    tripi_engine_config_default(&cfg);
    cfg.gguf_path = gguf_path;
    cfg.n_threads = 2;
    cfg.tmax      = 64;
    cfg.kv_type   = 1; /* Q8_0 */

    TriPiEngine *eng = tripi_engine_create(&cfg);
    CHECK(eng != NULL, "tripi_engine_create failed on synthetic nemotron_h_moe GGUF");

    TriPiEngineInfo info;
    tripi_engine_info(eng, &info);
    CHECK(info.family == TRIPI_FAMILY_NEMOTRON_H, "info.family == TRIPI_FAMILY_NEMOTRON_H");
    CHECK(strcmp(info.arch, "nemotron_h_moe") == 0, "info.arch");
    CHECK(info.nl == 3 && info.H == 16 && info.vocab == 32, "info dims");
    CHECK(info.has_recurrent, "info.has_recurrent");
    CHECK(strcmp(info.default_template, "qwen35") == 0, "info.default_template");

    /* Low-level prefill -> decode -> logits parity + P1-6 real out_h, custom h logits, pos validation */
    const int32_t prompt[4] = { 1, 7, 8, 9 };
    float h_buf[16];
    memset(h_buf, 0, sizeof(h_buf));
    int32_t t0 = -1, t1 = -1;
    CHECK(tripi_engine_prefill_ex(eng, prompt, 4, -1, true, h_buf, &t0) != 0, "negative pos0 rejected");
    CHECK(tripi_engine_prefill_ex(eng, prompt, 4, 0, true, h_buf, &t0) == 0, "prefill_ex");
    CHECK(t0 >= 0 && t0 < 32, "prefill argmax in vocab");
    float h_norm = 0.0f;
    for (int i = 0; i < 16; i++) h_norm += fabsf(h_buf[i]);
    CHECK(h_norm > 1e-6f, "P1-6: prefill out_h must be non-zero real hidden state");

    float logits[32], logits_custom[32], custom_h[16];
    CHECK(tripi_engine_logits(eng, h_buf, logits) == 0, "logits after prefill");
    int32_t best = 0;
    for (int i = 0; i < 32; i++) {
        CHECK(isfinite(logits[i]), "prefill logit finite");
        if (logits[i] > logits[best]) best = i;
    }
    CHECK(best == t0, "prefill logits argmax matches prefill_ex");

    for (int i = 0; i < 16; i++) custom_h[i] = -h_buf[i] + 0.5f * (float)(i & 1 ? 1 : -1);
    CHECK(tripi_engine_logits(eng, custom_h, logits_custom) == 0, "P1-6: logits from custom h");
    float ldiff = 0.0f;
    for (int i = 0; i < 32; i++) ldiff += fabsf(logits[i] - logits_custom[i]);
    CHECK(ldiff > 1e-4f, "P1-6: tripi_engine_logits must project from caller-supplied h");

    CHECK(tripi_engine_step_ex(eng, t0, -1, h_buf, &t1) != 0, "P1-6: negative step pos rejected");
    CHECK(tripi_engine_step_ex(eng, t0, 99, h_buf, &t1) != 0, "P1-6: desynced step pos rejected");
    CHECK(tripi_engine_step_ex(eng, t0, 4, h_buf, &t1) == 0, "step_ex");
    CHECK(t1 >= 0 && t1 < 32, "step argmax in vocab");
    CHECK(tripi_engine_logits(eng, h_buf, logits) == 0, "logits after step");
    best = 0;
    for (int i = 0; i < 32; i++) {
        CHECK(isfinite(logits[i]), "step logit finite");
        if (logits[i] > logits[best]) best = i;
    }
    CHECK(best == t1, "step logits argmax matches step_ex");

    /* Reset & deterministic replay */
    tripi_engine_reset(eng);
    int32_t t0_r = -1, t1_r = -1;
    CHECK(tripi_engine_prefill_ex(eng, prompt, 4, 0, true, h_buf, &t0_r) == 0, "replay prefill");
    CHECK(tripi_engine_step_ex(eng, t0_r, 4, h_buf, &t1_r) == 0, "replay step");
    CHECK(t0_r == t0 && t1_r == t1, "reset deterministic replay parity");

    /* Injected GPU head failure (gid[0] = -1) with tiny partial CPU slice [0, 1):
     * must recover via full [0, vocab) CPU scan and NOT increment run_gpu_head_dispatches. */
    tripi_engine_reset(eng);
    eng->run_gpu_head_dispatches = 0;
    eng->gpu_head.active = true;
    eng->gpu_head.cpu_r0 = 0;
    eng->gpu_head.cpu_r1 = 1;
    eng->gpu_head.head_launch = mock_gpu_head_launch_fail;
    eng->gpu_head.head_wait   = mock_gpu_head_wait_fail;
    int32_t t0_fb = -1, t1_fb = -1;
    CHECK(tripi_engine_prefill_ex(eng, prompt, 4, 0, true, h_buf, &t0_fb) == 0, "gpu-fail fallback prefill");
    CHECK(tripi_engine_step_ex(eng, t0_fb, 4, h_buf, &t1_fb) == 0, "gpu-fail fallback step");
    CHECK(t0_fb == t0 && t1_fb == t1,
          "GPU failure must recover exact full-vocab CPU tokens (got %d/%d vs %d/%d)",
          t0_fb, t1_fb, t0, t1);
    CHECK(eng->run_gpu_head_dispatches == 0,
          "failed GPU head dispatches must not increment run_gpu_head_dispatches (got %llu)",
          (unsigned long long)eng->run_gpu_head_dispatches);
    eng->gpu_head.active = false;
    eng->gpu_head.head_launch = NULL;
    eng->gpu_head.head_wait   = NULL;

    /* High-level tripi_engine_generate_ids (greedy + stochastic) */
    TriPiGenParams gp;
    tripi_gen_params_default(&gp);
    gp.max_new = 6;
    gp.temperature = 0.0f;
    int32_t *out_ids = NULL;
    int out_n = 0;
    TriPiGenStats st;
    CHECK(tripi_engine_generate_ids(eng, prompt, 4, &gp, NULL, NULL, &out_ids, &out_n, &st) == 0,
          "generate_ids greedy");
    CHECK(out_n >= 1 && out_n <= 6 && out_ids[0] == t0, "greedy gen first token matches prefill");
    free(out_ids);

    gp.temperature = 0.8f;
    gp.top_k = 8;
    gp.seed = 12345;
    out_ids = NULL;
    out_n = 0;
    CHECK(tripi_engine_generate_ids(eng, prompt, 4, &gp, NULL, NULL, &out_ids, &out_n, &st) == 0,
          "generate_ids stochastic");
    CHECK(out_n >= 1 && out_n <= 6, "stochastic gen produced tokens");
    free(out_ids);

    tripi_engine_destroy(eng);

    /* Verify llama-quantize-style 4D-padded trailing-1 GGUF ([d0,1,1,1], [K,N,1,1], [K,N,NE,1])
     * loads natively and produces 100% bit-exact logits/tokens vs the unpadded GGUF, while
     * non-1 extra dimensions on 2D/3D weights fail closed! */
    char pad_path[1088], bad2d_path[1088], bad3d_path[1088];
    snprintf(pad_path, sizeof(pad_path), "%s.pad4d.gguf", gguf_path);
    snprintf(bad2d_path, sizeof(bad2d_path), "%s.bad2d.gguf", gguf_path);
    snprintf(bad3d_path, sizeof(bad3d_path), "%s.bad3d.gguf", gguf_path);
    write_synthetic_cascade3_gguf_ex(pad_path, 1);
    write_synthetic_cascade3_gguf_ex(bad2d_path, 2);
    write_synthetic_cascade3_gguf_ex(bad3d_path, 3);

    cfg.gguf_path = pad_path;
    TriPiEngine *eng_pad = tripi_engine_create(&cfg);
    CHECK(eng_pad != NULL, "tripi_engine_create failed on 4D-padded trailing-1 nemotron_h_moe GGUF");
    if (eng_pad) {
        float h_pad[16], logits_pad[32];
        int32_t t0_p = -1, t1_p = -1;
        CHECK(tripi_engine_prefill_ex(eng_pad, prompt, 4, 0, true, h_pad, &t0_p) == 0, "pad4d prefill");
        CHECK(tripi_engine_step_ex(eng_pad, t0_p, 4, h_pad, &t1_p) == 0, "pad4d step");
        CHECK(tripi_engine_logits(eng_pad, h_pad, logits_pad) == 0, "pad4d logits");
        CHECK(t0_p == t0 && t1_p == t1, "pad4d tokens match unpadded (%d/%d vs %d/%d)", t0_p, t1_p, t0, t1);
        for (int i = 0; i < 32; i++) {
            CHECK(logits_pad[i] == logits[i], "pad4d logit[%d] bit-exact parity", i);
        }
        tripi_engine_destroy(eng_pad);
    }

    cfg.gguf_path = bad2d_path;
    TriPiEngine *eng_b2 = tripi_engine_create(&cfg);
    CHECK(eng_b2 == NULL, "2D weight with non-1 3rd dim [K,N,2,1] must fail closed");
    if (eng_b2) tripi_engine_destroy(eng_b2);

    cfg.gguf_path = bad3d_path;
    TriPiEngine *eng_b3 = tripi_engine_create(&cfg);
    CHECK(eng_b3 == NULL, "3D MoE weight with non-1 4th dim [K,N,NE,2] must fail closed");
    if (eng_b3) tripi_engine_destroy(eng_b3);

    unlink(pad_path);
    unlink(bad2d_path);
    unlink(bad3d_path);

    printf("[PASS] test_cascade3_engine_e2e\n");
    g_pass++;
}

static void test_cascade3_ollama_xml_e2e(void) {
    const char *payload =
        "<think>\nLet me check Zurich weather.\n</think>\n"
        "<tool_call>\n"
        "<function=get_weather>\n"
        "<parameter=city>\nZurich\n</parameter>\n"
        "</function>\n"
        "</tool_call>";

    /* Direct tripi_nh_parse_response parity */
    TriPiNhParsedResponse pr;
    CHECK(tripi_nh_parse_response(payload, &pr) == 0, "tripi_nh_parse_response");
    CHECK(pr.thinking && strstr(pr.thinking, "Zurich weather") != NULL, "nh thinking parsed");
    CHECK(pr.n_tool_calls == 1 && strcmp(pr.tool_calls[0].function_name, "get_weather") == 0,
          "nh tool_call parsed");
    CHECK(pr.tool_calls[0].n_params == 1 &&
          strcmp(pr.tool_calls[0].params[0].name, "city") == 0 &&
          strcmp(pr.tool_calls[0].params[0].value, "Zurich") == 0, "nh tool param parsed");
    tripi_nh_parsed_response_free(&pr);

    /* Ollama /api/chat (non-streaming + streaming) and /api/generate (non-streaming + streaming) */
    TriPiHttpTransport tp = { .shutdown_flag = NULL, .stop_efd = -1, .max_body_bytes = 1024u * 1024u, .api_key = NULL };
    TriPiHttpRouter router;
    tripi_http_router_init(&router, &tp);

    MockNhBackend mb = { .reply_text = payload };
    TriPiOllamaBackend ob;
    memset(&ob, 0, sizeof(ob));
    ob.get_model_info = mock_nh_get_info;
    ob.submit         = mock_nh_submit;
    ob.wake_fd        = mock_nh_wake_fd;
    ob.drain_chunks   = mock_nh_drain_chunks;
    ob.is_done        = mock_nh_is_done;
    ob.was_cancelled  = mock_nh_was_cancelled;
    ob.cancel         = mock_nh_cancel;
    ob.wait_done      = mock_nh_wait_done;
    ob.release        = mock_nh_release;

    TriPiOllamaContext octx;
    tripi_ollama_ctx_init(&octx, &tp, &ob, &mb);
    tripi_ollama_register_routes(&router, &octx);

    /* 1. POST /api/chat stream=false */
    {
        const char *body =
            "{\"model\":\"nemotron-cascade-3-30b-a3b\",\"stream\":false,"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Weather in Zurich?\"}]}";
        char req[1024];
        snprintf(req, sizeof(req),
                 "POST /api/chat HTTP/1.1\r\nHost: localhost\r\nContent-Length: %zu\r\n\r\n%s",
                 strlen(body), body);
        size_t rlen = 0;
        char *resp = send_http_req(&router, req, &rlen);
        CHECK(strstr(resp, "200 OK") != NULL, "/api/chat non-stream 200");
        CHECK(strstr(resp, "\"thinking\":\"Let me check Zurich weather.\"") != NULL,
              "/api/chat non-stream thinking");
        CHECK(strstr(resp, "\"get_weather\"") != NULL && strstr(resp, "\"Zurich\"") != NULL,
              "/api/chat non-stream XML tool_call");
        free(resp);
    }

    /* 2. POST /api/chat stream=true */
    {
        const char *body =
            "{\"model\":\"nemotron-cascade-3-30b-a3b\",\"stream\":true,"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Weather in Zurich?\"}]}";
        char req[1024];
        snprintf(req, sizeof(req),
                 "POST /api/chat HTTP/1.1\r\nHost: localhost\r\nContent-Length: %zu\r\n\r\n%s",
                 strlen(body), body);
        size_t rlen = 0;
        char *resp = send_http_req(&router, req, &rlen);
        CHECK(strstr(resp, "application/x-ndjson") != NULL, "/api/chat stream ndjson");
        CHECK(strstr(resp, "\"thinking\":") != NULL, "/api/chat stream thinking");
        CHECK(strstr(resp, "\"get_weather\"") != NULL && strstr(resp, "\"Zurich\"") != NULL,
              "/api/chat stream XML tool_call");
        free(resp);
    }

    /* 3. POST /api/generate stream=false & stream=true */
    mb.reply_text = "<think>\nReasoning step.\n</think>\nFinal answer 42.";
    {
        const char *body =
            "{\"model\":\"nemotron-cascade-3-30b-a3b\",\"stream\":false,\"think\":true,\"prompt\":\"Hi\"}";
        char req[1024];
        snprintf(req, sizeof(req),
                 "POST /api/generate HTTP/1.1\r\nHost: localhost\r\nContent-Length: %zu\r\n\r\n%s",
                 strlen(body), body);
        size_t rlen = 0;
        char *resp = send_http_req(&router, req, &rlen);
        CHECK(strstr(resp, "\"thinking\":\"Reasoning step.\"") != NULL, "/api/generate non-stream thinking");
        CHECK(strstr(resp, "\"response\":\"Final answer 42.\"") != NULL, "/api/generate non-stream response");
        free(resp);
    }
    {
        const char *body =
            "{\"model\":\"nemotron-cascade-3-30b-a3b\",\"stream\":true,\"think\":true,\"prompt\":\"Hi\"}";
        char req[1024];
        snprintf(req, sizeof(req),
                 "POST /api/generate HTTP/1.1\r\nHost: localhost\r\nContent-Length: %zu\r\n\r\n%s",
                 strlen(body), body);
        size_t rlen = 0;
        char *resp = send_http_req(&router, req, &rlen);
        CHECK(strstr(resp, "\"thinking\":") != NULL && strstr(resp, "\"response\":") != NULL,
              "/api/generate stream thinking + response");
        free(resp);
    }

    tripi_ollama_ctx_destroy(&octx);
    printf("[PASS] test_cascade3_ollama_xml_e2e\n");
    g_pass++;
}

static void test_ideogram4_e2e(const char *tmp_dir) {
    char i4_dir[1024], empty_dir[1024];
    snprintf(i4_dir, sizeof(i4_dir), "%s/ideogram4_synth", tmp_dir);
    snprintf(empty_dir, sizeof(empty_dir), "%s/ideogram4_empty", tmp_dir);
    write_synthetic_ideogram4_dir(i4_dir);
    CHECK(mkdir(empty_dir, 0755) == 0 || errno == EEXIST, "mkdir empty_dir");

    /* P1-8: Auto-detection must exclude ALL Anima dir layouts (text_encoder/model.safetensors, model_index.json) */
    char anima_dir[1024], anima_marker[2048];
    snprintf(anima_dir, sizeof(anima_dir), "%s/anima_fake", tmp_dir);
    CHECK(mkdir(anima_dir, 0755) == 0 || errno == EEXIST, "mkdir anima_dir");
    snprintf(anima_marker, sizeof(anima_marker), "%s/Anima-Gem-2.9B-v2.safetensors", anima_dir);
    FILE *af = fopen(anima_marker, "wb");
    CHECK(af != NULL, "touch anima marker");
    fclose(af);
    CHECK(tripi_i4_is_model_dir(i4_dir), "tripi_i4_is_model_dir true on fixture");
    CHECK(!tripi_i4_is_model_dir(anima_dir), "tripi_i4_is_model_dir false on Anima single-file dir");
    CHECK(!tripi_i4_is_model_dir(empty_dir), "tripi_i4_is_model_dir false on empty dir");

    /* Anima-Gem-2.9B-v3 single-file dir must also be excluded from Ideogram 4 */
    char anima_v3_dir[1024], anima_v3_marker[2048];
    snprintf(anima_v3_dir, sizeof(anima_v3_dir), "%s/anima_v3_fake", tmp_dir);
    CHECK(mkdir(anima_v3_dir, 0755) == 0 || errno == EEXIST, "mkdir anima_v3_dir");
    snprintf(anima_v3_marker, sizeof(anima_v3_marker), "%s/Anima-Gem-2.9B-v3.safetensors", anima_v3_dir);
    af = fopen(anima_v3_marker, "wb");
    CHECK(af != NULL, "touch anima v3 marker");
    fclose(af);
    CHECK(!tripi_i4_is_model_dir(anima_v3_dir), "tripi_i4_is_model_dir false on Anima v3 dir");

    /* Anima diffusers dir with text_encoder/model.safetensors + transformer/ + vae/ must NOT match Ideogram 4 */
    char anima_diff[1024], p2[2048];
    snprintf(anima_diff, sizeof(anima_diff), "%s/anima_diffusers", tmp_dir);
    CHECK(mkdir(anima_diff, 0755) == 0 || errno == EEXIST, "mkdir anima_diff");
    snprintf(p2, sizeof(p2), "%s/text_encoder", anima_diff);
    CHECK(mkdir(p2, 0755) == 0 || errno == EEXIST, "mkdir te");
    snprintf(p2, sizeof(p2), "%s/text_encoder/model.safetensors", anima_diff);
    af = fopen(p2, "wb"); CHECK(af != NULL, "touch te"); fclose(af);
    snprintf(p2, sizeof(p2), "%s/transformer", anima_diff);
    CHECK(mkdir(p2, 0755) == 0 || errno == EEXIST, "mkdir tr");
    snprintf(p2, sizeof(p2), "%s/vae", anima_diff);
    CHECK(mkdir(p2, 0755) == 0 || errno == EEXIST, "mkdir vae");
    snprintf(p2, sizeof(p2), "%s/vae/diffusion_pytorch_model.safetensors", anima_diff);
    af = fopen(p2, "wb"); CHECK(af != NULL, "touch vae"); fclose(af);
    CHECK(!tripi_i4_is_model_dir(anima_diff), "P1-8: Anima diffusers dir must NOT match tripi_i4_is_model_dir");

    /* P0-5: Reject ae_scale_factor != 8 cleanly (no 4x VAE heap overflow) */
    {
        TriPiIdeogram4Config bad_cfg;
        tripi_i4_config_default(&bad_cfg);
        bad_cfg.vae_ch = 4;
        bad_cfg.ae_channels = 4;
        bad_cfg.ae_scale_factor = 4;
        char berr[256] = {0};
        CHECK(tripi_i4_vae_create_synthetic(&bad_cfg, 1, 1, berr, sizeof(berr)) == NULL,
              "P0-5: ae_scale_factor=4 must be rejected");
        CHECK(strstr(berr, "ae_scale_factor") != NULL, "P0-5 error msg: %s", berr);
    }

    /* Clean diagnostic errors when weights are absent */
    char err[256] = {0};
    CHECK(tripi_i4_pipeline_load("/nonexistent/tripi_i4_missing", NULL, 1, err, sizeof(err)) == NULL,
          "absent dir must fail cleanly");
    CHECK(strstr(err, "not found") != NULL, "absent dir diagnostic message: %s", err);

    err[0] = '\0';
    CHECK(tripi_i4_pipeline_load(empty_dir, NULL, 1, err, sizeof(err)) == NULL,
          "empty dir missing weights must fail cleanly");
    CHECK(strstr(err, "missing") != NULL, "missing weights diagnostic message: %s", err);

    /* P1-7: Without TRIPI_I4_SYNTHETIC_COND=1, text prompt must return clean diagnostic error */
    unsetenv("TRIPI_I4_SYNTHETIC_COND");
    TriPiIdeogram4GenConfig gcfg;
    tripi_i4_gen_config_preset(&gcfg, TRIPI_I4_PRESET_DEFAULT_20);
    gcfg.width = 16;
    gcfg.height = 16;
    gcfg.num_steps = 2;
    gcfg.seed = 7;
    gcfg.n_threads = 1;
    uint8_t *png = NULL;
    size_t png_len = 0;
    TriPiIdeogram4Stats st;
    err[0] = '\0';
    CHECK(tripi_i4_generate_png(i4_dir, "neon cyberpunk orange", &gcfg, &png, &png_len, &st, err, sizeof(err)) == TRIPI_I4_ERR_UNSUPPORTED,
          "P1-7: production tripi_i4_generate_png must return TRIPI_I4_ERR_UNSUPPORTED without Qwen3-VL encoder");
    CHECK(strstr(err, "missing text_encoder") != NULL && strstr(err, "tokenizer.json") != NULL,
          "P1-7 diagnostic message: %s", err);

    /* With explicit opt-in TRIPI_I4_SYNTHETIC_COND=1, synthetic E2E PNG & HTTP dispatch succeed */
    setenv("TRIPI_I4_SYNTHETIC_COND", "1", 1);
    err[0] = '\0';
    CHECK(tripi_i4_generate_png(i4_dir, "neon cyberpunk orange", &gcfg, &png, &png_len, &st, err, sizeof(err)) == 0,
          "tripi_i4_generate_png (synthetic opt-in): %s", err);
    CHECK(png != NULL && png_len > 32 && memcmp(png, "\x89PNG\r\n\x1a\n", 8) == 0, "valid PNG output");
    CHECK(st.steps_executed == 2, "steps_executed == 2");
    free(png);

    /* HTTP POST /v1/images/generations dispatch over socketpair */
    TriPiHttpTransport tp = { .shutdown_flag = NULL, .stop_efd = -1, .max_body_bytes = 1024u * 1024u, .api_key = NULL };
    TriPiHttpRouter router;
    tripi_http_router_init(&router, &tp);
    I4RouteCtx rc = { .tp = &tp, .model_dir = i4_dir };
    tripi_http_router_add(&router, "POST", "/v1/images/generations", false, route_i4_images, &rc);

    const char *body = "{\"prompt\":\"a bright orange\",\"width\":16,\"height\":16,\"steps\":2}";
    char req[1024];
    snprintf(req, sizeof(req),
             "POST /v1/images/generations HTTP/1.1\r\nHost: localhost\r\nContent-Length: %zu\r\n\r\n%s",
             strlen(body), body);
    size_t rlen = 0;
    char *resp = send_http_req(&router, req, &rlen);
    CHECK(strstr(resp, "200 OK") != NULL, "/v1/images/generations 200 OK");
    CHECK(strstr(resp, "\"b64_json\":\"iVBORw0KGgo") != NULL, "/v1/images/generations base64 PNG header");
    CHECK(strstr(resp, "\"backend\":\"ideogram4\"") != NULL, "/v1/images/generations ideogram4 stats");
    free(resp);
    unsetenv("TRIPI_I4_SYNTHETIC_COND");

    /* Real Qwen3-VL NF4 2-layer text encoder + tokenizer.json + model_index.json (Ideogram4Pipeline)
     * running WITHOUT TRIPI_I4_SYNTHETIC_COND=1! */
    {
        char p3[2048];
        snprintf(p3, sizeof(p3), "%s/model_index.json", i4_dir);
        FILE *mf = fopen(p3, "wb"); CHECK(mf != NULL, "fopen model_index.json");
        fprintf(mf, "{\"_class_name\":\"Ideogram4Pipeline\",\"text_encoder\":[\"transformers\",\"Qwen3VLModel\"]}\n");
        fclose(mf);

        snprintf(p3, sizeof(p3), "%s/text_encoder", i4_dir);
        CHECK(mkdir(p3, 0755) == 0 || errno == EEXIST, "mkdir text_encoder");
        snprintf(p3, sizeof(p3), "%s/tokenizer", i4_dir);
        CHECK(mkdir(p3, 0755) == 0 || errno == EEXIST, "mkdir tokenizer");

        snprintf(p3, sizeof(p3), "%s/text_encoder/config.json", i4_dir);
        FILE *tf = fopen(p3, "wb"); CHECK(tf != NULL, "fopen te config.json");
        fprintf(tf,
            "{\"text_config\":{\"num_hidden_layers\":2,\"hidden_size\":8,\"intermediate_size\":16,"
            "\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":4,"
            "\"vocab_size\":64,\"rms_norm_eps\":1e-6,\"rope_theta\":5000000.0}}\n");
        fclose(tf);

        snprintf(p3, sizeof(p3), "%s/tokenizer/tokenizer.json", i4_dir);
        FILE *kf = fopen(p3, "wb"); CHECK(kf != NULL, "fopen tokenizer.json");
        fprintf(kf, "{\"added_tokens\":[{\"id\":63,\"content\":\"<|im_start|>\",\"special\":true}],"
                    "\"model\":{\"vocab\":{\"a\":1,\"b\":2,\"c\":3,\"n\":4,\"e\":5,\"o\":6,\"r\":7,\"g\":8,"
                    "\"\\u0120\":9,\"ne\":10,\"on\":11,\"neon\":12,\"d\":13,\"'\":14,\"t\":15,"
                    "\"4\":16,\"2\":17,\"!\":18},\"merges\":[\"n e\",\"o n\",\"ne on\"]}}\n");
        fclose(kf);

        StSpec te_e[64];
        int nte = 0;
        add_st_f32(te_e, &nte, "language_model.embed_tokens.weight", 2, 64, 8, 0, 0, 0.1f, 0.0f);
        for (int l = 0; l < 2; l++) {
            char kn[128];
            snprintf(kn, sizeof(kn), "language_model.layers.%d.input_layernorm.weight", l);
            add_st_f32(te_e, &nte, kn, 1, 8, 0, 0, 0, 0.01f, 1.0f);
            snprintf(kn, sizeof(kn), "language_model.layers.%d.post_attention_layernorm.weight", l);
            add_st_f32(te_e, &nte, kn, 1, 8, 0, 0, 0, 0.01f, 1.0f);
            snprintf(kn, sizeof(kn), "language_model.layers.%d.self_attn.q_norm.weight", l);
            add_st_f32(te_e, &nte, kn, 1, 4, 0, 0, 0, 0.01f, 1.0f);
            snprintf(kn, sizeof(kn), "language_model.layers.%d.self_attn.k_norm.weight", l);
            add_st_f32(te_e, &nte, kn, 1, 4, 0, 0, 0, 0.01f, 1.0f);
            snprintf(kn, sizeof(kn), "language_model.layers.%d.self_attn.q_proj", l);
            add_st_nf4(te_e, &nte, kn, 8, 8);
            snprintf(kn, sizeof(kn), "language_model.layers.%d.self_attn.k_proj", l);
            add_st_nf4(te_e, &nte, kn, 4, 8);
            snprintf(kn, sizeof(kn), "language_model.layers.%d.self_attn.v_proj", l);
            add_st_nf4(te_e, &nte, kn, 4, 8);
            snprintf(kn, sizeof(kn), "language_model.layers.%d.self_attn.o_proj", l);
            add_st_nf4(te_e, &nte, kn, 8, 8);
            snprintf(kn, sizeof(kn), "language_model.layers.%d.mlp.gate_proj", l);
            add_st_nf4(te_e, &nte, kn, 16, 8);
            snprintf(kn, sizeof(kn), "language_model.layers.%d.mlp.up_proj", l);
            add_st_nf4(te_e, &nte, kn, 16, 8);
            snprintf(kn, sizeof(kn), "language_model.layers.%d.mlp.down_proj", l);
            add_st_nf4(te_e, &nte, kn, 8, 16);
        }
        snprintf(p3, sizeof(p3), "%s/text_encoder/model.safetensors", i4_dir);
        write_st_file(p3, te_e, nte);

        /* Must STILL detect as Ideogram 4 even with text_encoder/model.safetensors present */
        CHECK(tripi_i4_is_model_dir(i4_dir), "Ideogram4Pipeline with text_encoder must match tripi_i4_is_model_dir");

        uint8_t *png2 = NULL;
        size_t png2_len = 0;
        TriPiIdeogram4Stats st2;
        err[0] = '\0';
        CHECK(tripi_i4_generate_png(i4_dir, "neon orange", &gcfg, &png2, &png2_len, &st2, err, sizeof(err)) == 0,
              "real NF4 Qwen3-VL text encoder E2E failed: %s", err);
        CHECK(png2 != NULL && png2_len > 32 && memcmp(png2, "\x89PNG\r\n\x1a\n", 8) == 0,
              "real NF4 Qwen3-VL E2E produced valid PNG");
        free(png2);

        /* Diffusers layout test: split NF4 to_q/to_k/to_v + to_out.0 in DiT,
         * and diffusers AutoencoderKLFlux2 VAE WITHOUT post_quant_conv (with bn.running_mean/var). */
        {
            StSpec dit_d[96];
            int ndd = 0;
            add_st_f32(dit_d, &ndd, "input_proj.weight", 2, 16, 16, 0, 0, 0.05f, 0.0f);
            add_st_f32(dit_d, &ndd, "input_proj.bias", 1, 16, 0, 0, 0, 0.01f, 0.0f);
            add_st_f32(dit_d, &ndd, "llm_cond_norm.weight", 1, 16, 0, 0, 0, 0.01f, 1.0f);
            add_st_f32(dit_d, &ndd, "llm_cond_proj.weight", 2, 16, 16, 0, 0, 0.05f, 0.0f);
            add_st_f32(dit_d, &ndd, "llm_cond_proj.bias", 1, 16, 0, 0, 0, 0.01f, 0.0f);
            add_st_f32(dit_d, &ndd, "t_embedding.mlp_in.weight", 2, 16, 16, 0, 0, 0.05f, 0.0f);
            add_st_f32(dit_d, &ndd, "t_embedding.mlp_in.bias", 1, 16, 0, 0, 0, 0.01f, 0.0f);
            add_st_f32(dit_d, &ndd, "t_embedding.mlp_out.weight", 2, 16, 16, 0, 0, 0.05f, 0.0f);
            add_st_f32(dit_d, &ndd, "t_embedding.mlp_out.bias", 1, 16, 0, 0, 0, 0.01f, 0.0f);
            add_st_f32(dit_d, &ndd, "adaln_proj.weight", 2, 8, 16, 0, 0, 0.05f, 0.0f);
            add_st_f32(dit_d, &ndd, "adaln_proj.bias", 1, 8, 0, 0, 0, 0.01f, 0.0f);
            add_st_f32(dit_d, &ndd, "embed_image_indicator.weight", 2, 2, 16, 0, 0, 0.02f, 0.0f);

            add_st_nf4(dit_d, &ndd, "layers.0.attention.to_q", 16, 16);
            add_st_nf4(dit_d, &ndd, "layers.0.attention.to_k", 16, 16);
            add_st_nf4(dit_d, &ndd, "layers.0.attention.to_v", 16, 16);
            add_st_f32(dit_d, &ndd, "layers.0.attention.norm_q.weight", 1, 8, 0, 0, 0, 0.01f, 1.0f);
            add_st_f32(dit_d, &ndd, "layers.0.attention.norm_k.weight", 1, 8, 0, 0, 0, 0.01f, 1.0f);
            add_st_nf4(dit_d, &ndd, "layers.0.attention.to_out.0", 16, 16);
            add_st_nf4(dit_d, &ndd, "layers.0.feed_forward.w1", 32, 16);
            add_st_nf4(dit_d, &ndd, "layers.0.feed_forward.w2", 16, 32);
            add_st_nf4(dit_d, &ndd, "layers.0.feed_forward.w3", 32, 16);
            add_st_f32(dit_d, &ndd, "layers.0.attention_norm1.weight", 1, 16, 0, 0, 0, 0.01f, 1.0f);
            add_st_f32(dit_d, &ndd, "layers.0.attention_norm2.weight", 1, 16, 0, 0, 0, 0.01f, 1.0f);
            add_st_f32(dit_d, &ndd, "layers.0.ffn_norm1.weight", 1, 16, 0, 0, 0, 0.01f, 1.0f);
            add_st_f32(dit_d, &ndd, "layers.0.ffn_norm2.weight", 1, 16, 0, 0, 0, 0.01f, 1.0f);
            add_st_f32(dit_d, &ndd, "layers.0.adaln_modulation.weight", 2, 64, 8, 0, 0, 0.02f, 0.0f);
            add_st_f32(dit_d, &ndd, "layers.0.adaln_modulation.bias", 1, 64, 0, 0, 0, 0.01f, 0.0f);

            add_st_f32(dit_d, &ndd, "final_layer.adaln_modulation.weight", 2, 16, 8, 0, 0, 0.02f, 0.0f);
            add_st_f32(dit_d, &ndd, "final_layer.adaln_modulation.bias", 1, 16, 0, 0, 0, 0.01f, 0.0f);
            add_st_f32(dit_d, &ndd, "final_layer.linear.weight", 2, 16, 16, 0, 0, 0.05f, 0.0f);
            add_st_f32(dit_d, &ndd, "final_layer.linear.bias", 1, 16, 0, 0, 0, 0.01f, 0.0f);

            snprintf(p3, sizeof(p3), "%s/transformer/model.safetensors", i4_dir);
            write_st_file(p3, dit_d, ndd);

            StSpec vae_d[256];
            int nvd = 0;
            /* Intentionally omit post_quant_conv to match AutoencoderKLFlux2 diffusers layout */
            add_vae_conv(vae_d, &nvd, "decoder.conv_in", 4, 4, 3);
            add_vae_resblock(vae_d, &nvd, "decoder.mid_block.resnets.0", 4, 4);
            add_vae_gn(vae_d, &nvd, "decoder.mid_block.attentions.0.group_norm", 4);
            add_st_f32(vae_d, &nvd, "decoder.mid_block.attentions.0.to_q.weight", 2, 4, 4, 0, 0, 0.05f, 0.0f);
            add_st_f32(vae_d, &nvd, "decoder.mid_block.attentions.0.to_q.bias", 1, 4, 0, 0, 0, 0.01f, 0.0f);
            add_st_f32(vae_d, &nvd, "decoder.mid_block.attentions.0.to_k.weight", 2, 4, 4, 0, 0, 0.05f, 0.0f);
            add_st_f32(vae_d, &nvd, "decoder.mid_block.attentions.0.to_k.bias", 1, 4, 0, 0, 0, 0.01f, 0.0f);
            add_st_f32(vae_d, &nvd, "decoder.mid_block.attentions.0.to_v.weight", 2, 4, 4, 0, 0, 0.05f, 0.0f);
            add_st_f32(vae_d, &nvd, "decoder.mid_block.attentions.0.to_v.bias", 1, 4, 0, 0, 0, 0.01f, 0.0f);
            add_st_f32(vae_d, &nvd, "decoder.mid_block.attentions.0.to_out.0.weight", 2, 4, 4, 0, 0, 0.05f, 0.0f);
            add_st_f32(vae_d, &nvd, "decoder.mid_block.attentions.0.to_out.0.bias", 1, 4, 0, 0, 0, 0.01f, 0.0f);
            add_vae_resblock(vae_d, &nvd, "decoder.mid_block.resnets.1", 4, 4);
            for (int lv = 3; lv >= 0; lv--) {
                int diff_idx = 3 - lv;
                for (int b = 0; b < 2; b++) {
                    char bp[128];
                    snprintf(bp, sizeof(bp), "decoder.up_blocks.%d.resnets.%d", diff_idx, b);
                    add_vae_resblock(vae_d, &nvd, bp, 4, 4);
                }
                if (lv != 0) {
                    char up[128];
                    snprintf(up, sizeof(up), "decoder.up_blocks.%d.upsamplers.0.conv", diff_idx);
                    add_vae_conv(vae_d, &nvd, up, 4, 4, 3);
                }
            }
            add_vae_gn(vae_d, &nvd, "decoder.conv_norm_out", 4);
            add_vae_conv(vae_d, &nvd, "decoder.conv_out", 3, 4, 3);
            add_st_f32(vae_d, &nvd, "bn.running_mean", 1, 16, 0, 0, 0, 0.01f, 0.0f);
            add_st_f32(vae_d, &nvd, "bn.running_var", 1, 16, 0, 0, 0, 0.01f, 1.0f);
            snprintf(p3, sizeof(p3), "%s/vae/diffusion_pytorch_model.safetensors", i4_dir);
            write_st_file(p3, vae_d, nvd);

            /* Diffusers AutoencoderKLFlux2 vae/config.json has "in_channels": 3 (RGB pixels);
             * verify tripi_i4_config_from_dir() does NOT clobber DiT cfg.in_channels (16)! */
            snprintf(p3, sizeof(p3), "%s/vae/config.json", i4_dir);
            FILE *vf = fopen(p3, "wb"); CHECK(vf != NULL, "fopen vae/config.json");
            fprintf(vf, "{\"in_channels\":3,\"out_channels\":3,\"latent_channels\":4,"
                        "\"block_out_channels\":[4,4,4,4],\"layers_per_block\":1,\"norm_num_groups\":4}\n");
            fclose(vf);
            TriPiIdeogram4Config dcfg;
            CHECK(tripi_i4_config_from_dir(i4_dir, &dcfg) == 0, "tripi_i4_config_from_dir with vae/config.json");
            CHECK(dcfg.in_channels == 16, "vae/config.json in_channels=3 must NOT overwrite DiT in_channels=16 (got %d)", dcfg.in_channels);
            CHECK(dcfg.ae_channels == 4 && dcfg.vae_ch == 4 && dcfg.vae_num_res_blocks == 1, "vae/config.json fields applied");

            uint8_t *png3 = NULL;
            size_t png3_len = 0;
            TriPiIdeogram4Stats st3;
            err[0] = '\0';
            CHECK(tripi_i4_generate_png(i4_dir, "neon orange", &gcfg, &png3, &png3_len, &st3, err, sizeof(err)) == 0,
                  "diffusers split-QKV + no-post_quant_conv E2E failed: %s", err);
            CHECK(png3 != NULL && png3_len > 32 && memcmp(png3, "\x89PNG\r\n\x1a\n", 8) == 0,
                  "diffusers split-QKV E2E produced valid PNG");
            free(png3);

            /* Test BPE pre-tokenizer with contractions, digits, punctuation, and added_tokens */
            png3 = NULL; png3_len = 0; err[0] = '\0';
            CHECK(tripi_i4_generate_png(i4_dir, "<|im_start|>don't 42!", &gcfg, &png3, &png3_len, &st3, err, sizeof(err)) == 0,
                  "BPE pre-tokenizer contractions/digits/added_tokens E2E failed: %s", err);
            CHECK(png3 != NULL && png3_len > 32, "BPE prompt produced valid PNG");
            free(png3);
        }

        /* Negative tests for NEW-P0-1 (feature dim mismatch), NEW-P0-2 (bad GQA),
         * NEW-P0-3 (U8 embedding dtype), and NEW-P1-5 (incomplete VAE BN pair). */
        snprintf(p3, sizeof(p3), "%s/text_encoder/config.json", i4_dir);
        tf = fopen(p3, "wb"); CHECK(tf != NULL, "rewrite bad gqa cfg");
        fprintf(tf, "{\"text_config\":{\"num_hidden_layers\":2,\"hidden_size\":8,\"intermediate_size\":16,"
                    "\"num_attention_heads\":3,\"num_key_value_heads\":2,\"head_dim\":4,\"vocab_size\":64}}\n");
        fclose(tf);
        err[0] = '\0';
        CHECK(tripi_i4_generate_png(i4_dir, "neon", &gcfg, &png2, &png2_len, &st2, err, sizeof(err)) != 0,
              "NEW-P0-2: non-divisible NH/NKV must be rejected");
        CHECK(strstr(err, "invalid Qwen3-VL config") != NULL, "NEW-P0-2 msg: %s", err);

        tf = fopen(p3, "wb"); CHECK(tf != NULL, "rewrite dim mismatch cfg");
        fprintf(tf, "{\"text_config\":{\"num_hidden_layers\":2,\"hidden_size\":16,\"intermediate_size\":16,"
                    "\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":8,\"vocab_size\":64}}\n");
        fclose(tf);
        err[0] = '\0';
        CHECK(tripi_i4_generate_png(i4_dir, "neon", &gcfg, &png2, &png2_len, &st2, err, sizeof(err)) != 0,
              "NEW-P0-1: H * num_taps != llm_features_dim must be rejected");
        CHECK(strstr(err, "feature dim mismatch") != NULL, "NEW-P0-1 msg: %s", err);

        /* Restore valid config, write U8 embed_tokens.weight -> NEW-P0-3 reject */
        tf = fopen(p3, "wb"); CHECK(tf != NULL, "restore valid cfg");
        fprintf(tf, "{\"text_config\":{\"num_hidden_layers\":2,\"hidden_size\":8,\"intermediate_size\":16,"
                    "\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":4,\"vocab_size\":64}}\n");
        fclose(tf);
        StSpec bad_emb[1];
        memset(bad_emb, 0, sizeof(bad_emb));
        snprintf(bad_emb[0].name, sizeof(bad_emb[0].name), "language_model.embed_tokens.weight");
        snprintf(bad_emb[0].dtype, sizeof(bad_emb[0].dtype), "U8");
        bad_emb[0].ndims = 2; bad_emb[0].dims[0] = 64; bad_emb[0].dims[1] = 8;
        bad_emb[0].nbytes = 512;
        bad_emb[0].data = calloc(1, 512);
        snprintf(p3, sizeof(p3), "%s/text_encoder/model.safetensors", i4_dir);
        write_st_file(p3, bad_emb, 1);
        err[0] = '\0';
        CHECK(tripi_i4_generate_png(i4_dir, "neon", &gcfg, &png2, &png2_len, &st2, err, sizeof(err)) != 0,
              "NEW-P0-3: U8 embed_tokens must be rejected");
        CHECK(strstr(err, "unsupported dtype") != NULL, "NEW-P0-3 msg: %s", err);

        /* NEW-P1-5: Incomplete VAE BN pair (bn.running_mean without bn.running_var) rejected */
        char bad_vae_path[2048];
        snprintf(bad_vae_path, sizeof(bad_vae_path), "%s/bad_bn_vae.safetensors", tmp_dir);
        StSpec bad_vae[256];
        int nbv = 0;
        add_vae_conv(bad_vae, &nbv, "decoder.post_quant_conv", 4, 4, 1);
        add_vae_conv(bad_vae, &nbv, "decoder.conv_in", 4, 4, 3);
        add_vae_resblock(bad_vae, &nbv, "decoder.mid.block_1", 4, 4);
        add_vae_gn(bad_vae, &nbv, "decoder.mid.attn_1.norm", 4);
        add_vae_conv(bad_vae, &nbv, "decoder.mid.attn_1.q", 4, 4, 1);
        add_vae_conv(bad_vae, &nbv, "decoder.mid.attn_1.k", 4, 4, 1);
        add_vae_conv(bad_vae, &nbv, "decoder.mid.attn_1.v", 4, 4, 1);
        add_vae_conv(bad_vae, &nbv, "decoder.mid.attn_1.proj_out", 4, 4, 1);
        add_vae_resblock(bad_vae, &nbv, "decoder.mid.block_2", 4, 4);
        for (int lv = 3; lv >= 0; lv--) {
            for (int b = 0; b < 2; b++) {
                char bp[128]; snprintf(bp, sizeof(bp), "decoder.up.%d.block.%d", lv, b);
                add_vae_resblock(bad_vae, &nbv, bp, 4, 4);
            }
            if (lv != 0) {
                char up[128]; snprintf(up, sizeof(up), "decoder.up.%d.upsample.conv", lv);
                add_vae_conv(bad_vae, &nbv, up, 4, 4, 3);
            }
        }
        add_vae_gn(bad_vae, &nbv, "decoder.norm_out", 4);
        add_vae_conv(bad_vae, &nbv, "decoder.conv_out", 3, 4, 3);
        add_st_f32(bad_vae, &nbv, "bn.running_mean", 1, 16, 0, 0, 0, 0.01f, 0.0f);
        write_st_file(bad_vae_path, bad_vae, nbv);
        TriPiIdeogram4Config vcfg;
        (void)tripi_i4_config_from_dir(i4_dir, &vcfg);
        err[0] = '\0';
        CHECK(tripi_i4_vae_load(bad_vae_path, &vcfg, 1, err, sizeof(err)) == NULL,
              "NEW-P1-5: incomplete BN pair must be rejected");
        CHECK(strstr(err, "incomplete VAE batch-norm") != NULL, "NEW-P1-5 msg: %s", err);

        /* Negative VAE BN variance must be rejected cleanly instead of clamped */
        StSpec bad_vae2[256];
        int nbv2 = 0;
        add_vae_conv(bad_vae2, &nbv2, "decoder.post_quant_conv", 4, 4, 1);
        add_vae_conv(bad_vae2, &nbv2, "decoder.conv_in", 4, 4, 3);
        add_vae_resblock(bad_vae2, &nbv2, "decoder.mid.block_1", 4, 4);
        add_vae_gn(bad_vae2, &nbv2, "decoder.mid.attn_1.norm", 4);
        add_vae_conv(bad_vae2, &nbv2, "decoder.mid.attn_1.q", 4, 4, 1);
        add_vae_conv(bad_vae2, &nbv2, "decoder.mid.attn_1.k", 4, 4, 1);
        add_vae_conv(bad_vae2, &nbv2, "decoder.mid.attn_1.v", 4, 4, 1);
        add_vae_conv(bad_vae2, &nbv2, "decoder.mid.attn_1.proj_out", 4, 4, 1);
        add_vae_resblock(bad_vae2, &nbv2, "decoder.mid.block_2", 4, 4);
        for (int lv = 3; lv >= 0; lv--) {
            for (int b = 0; b < 2; b++) {
                char bp[128]; snprintf(bp, sizeof(bp), "decoder.up.%d.block.%d", lv, b);
                add_vae_resblock(bad_vae2, &nbv2, bp, 4, 4);
            }
            if (lv != 0) {
                char up[128]; snprintf(up, sizeof(up), "decoder.up.%d.upsample.conv", lv);
                add_vae_conv(bad_vae2, &nbv2, up, 4, 4, 3);
            }
        }
        add_vae_gn(bad_vae2, &nbv2, "decoder.norm_out", 4);
        add_vae_conv(bad_vae2, &nbv2, "decoder.conv_out", 3, 4, 3);
        add_st_f32(bad_vae2, &nbv2, "bn.running_mean", 1, 16, 0, 0, 0, 0.01f, 0.0f);
        add_st_f32(bad_vae2, &nbv2, "bn.running_var", 1, 16, 0, 0, 0, -1.0f, 0.0f);
        write_st_file(bad_vae_path, bad_vae2, nbv2);
        err[0] = '\0';
        CHECK(tripi_i4_vae_load(bad_vae_path, &vcfg, 1, err, sizeof(err)) == NULL,
              "P1: negative VAE BN variance must be rejected");
        CHECK(strstr(err, "invalid VAE batch-norm stats") != NULL, "negative BN var msg: %s", err);
    }

    printf("[PASS] test_ideogram4_e2e\n");
    g_pass++;
}

/* ============================================================================
 * 5. Drafter Dimension Limits & Overflow Safety (Glimmer 30B / 40B DFlash2)
 * ============================================================================ */

static int g_mock_df_calls = 0;
static int g_mock_df_nl = 0, g_mock_df_H = 0, g_mock_df_FF = 0;
static int g_mock_df_NH = 0, g_mock_df_NKV = 0, g_mock_df_HD = 0;
static int g_mock_df_B = 0, g_mock_df_n_aux = 0, g_mock_df_head_N = 0;

static int mock_cix_init_pool(int n, const int *cpus) { (void)n; (void)cpus; return 0; }
static void mock_cix_pack_i8mm4(const int8_t *wq, const uint16_t *ws, int N, int K, uint8_t *dst) {
    (void)wq; (void)ws; (void)N; (void)K; (void)dst;
}
static void mock_cix_pack_q4_gsq(const int8_t *wq, const uint16_t *ws, int N, int K, uint8_t *dst) {
    (void)wq; (void)ws; (void)N; (void)K; (void)dst;
}
static int mock_cix_dflash2_max_B(void) { return 16; }
static void mock_cix_df_reset(void) {}
static void mock_cix_df_set_ctx(int n) { (void)n; }
static int mock_cix_df_get_ctx(void) { return 0; }
static void mock_cix_df_set_tier2(int hot_N, float thresh, uint64_t *s, uint64_t *t) {
    (void)hot_N; (void)thresh; (void)s; (void)t;
}
static void mock_cix_df_step(const float *aux_new, int n_new_aux, int ctx_pos0,
                             int32_t anchor_tok, int anchor_pos, int n_draft, int do_draft, int use_sel,
                             int32_t *out_toks, int32_t *out_unary, float *out_probs,
                             double *t0, double *t1, double *t2, double *t3) {
    (void)aux_new; (void)n_new_aux; (void)ctx_pos0; (void)anchor_tok; (void)anchor_pos;
    (void)n_draft; (void)do_draft; (void)use_sel; (void)out_toks; (void)out_unary; (void)out_probs;
    (void)t0; (void)t1; (void)t2; (void)t3;
}
static int mock_cix_dflash2_init_ex(
    int nl, int H, int FF, int NH, int NKV, int HD, int B, int conv_g,
    int n_aux, int swa_causal, int rank, int topk, int W_swa, int tmax, int mask_id,
    float eps, float rope_theta, float emb_scale, int body_fmt, int head_fmt, int head_N,
    const int32_t *head_ids, const int32_t *is_swa,
    const uint8_t *fc_w, const float *enc_norm, const float *out_norm,
    const uint8_t *head_w, const uint8_t *sel_hid_w,
    const int8_t *emb_wq, const uint16_t *emb_ws,
    const int8_t *sp_wq, const uint16_t *sp_ws,
    const int8_t *ss_wq, const uint16_t *ss_ws,
    const TriPiDFlash2Layer *layers
) {
    (void)conv_g; (void)swa_causal; (void)rank; (void)topk; (void)W_swa; (void)tmax; (void)mask_id;
    (void)eps; (void)rope_theta; (void)emb_scale; (void)body_fmt; (void)head_fmt;
    (void)head_ids; (void)is_swa; (void)fc_w; (void)enc_norm; (void)out_norm; (void)head_w; (void)sel_hid_w;
    (void)emb_wq; (void)emb_ws; (void)sp_wq; (void)sp_ws; (void)ss_wq; (void)ss_ws; (void)layers;
    g_mock_df_calls++;
    g_mock_df_nl = nl; g_mock_df_H = H; g_mock_df_FF = FF;
    g_mock_df_NH = NH; g_mock_df_NKV = NKV; g_mock_df_HD = HD;
    g_mock_df_B = B; g_mock_df_n_aux = n_aux; g_mock_df_head_N = head_N;
    return 0;
}
static int g_mock_ds_calls = 0;
static int g_mock_ds_nl = 0, g_mock_ds_H = 0, g_mock_ds_FF = 0, g_mock_ds_NH = 0, g_mock_ds_NKV = 0;
static int g_mock_ds_HD = 0, g_mock_ds_B = 0, g_mock_ds_n_aux = 0, g_mock_ds_rank = 0;
static int g_mock_ds_W_swa = -1, g_mock_ds_mask_id = -1, g_mock_ds_swa_causal = -1;
static int g_mock_ds_sample_anchor = -1, g_mock_ds_head_N = 0, g_mock_ds_is_swa0 = -1;
static int g_mock_ds_has_mk1 = 0, g_mock_ds_has_mk2 = 0, g_mock_ds_has_conf = 0;

static int mock_cix_dspark_init(
    int nl, int H, int FF, int NH, int NKV, int HD, int B, int n_aux,
    int rank, int W_swa, int tmax, int mask_id, int swa_causal, int sample_from_anchor,
    float eps, float rope_theta, float emb_scale, int body_fmt, int head_fmt, int mk_fmt,
    int head_N, const int32_t *d2t, const int32_t *is_swa,
    const uint8_t *fc_w, const float *enc_norm, const float *out_norm, const uint8_t *head_w,
    const int8_t *emb_wq, const uint16_t *emb_ws,
    const int8_t *mk1_wq, const uint16_t *mk1_ws, const uint8_t *mk2_w,
    const int8_t *mk2_wq, const uint16_t *mk2_ws,
    const float *conf_w, float conf_b, const TriPiDFlash2Layer *layers
) {
    (void)tmax; (void)eps; (void)rope_theta; (void)emb_scale; (void)body_fmt; (void)head_fmt; (void)mk_fmt;
    (void)d2t; (void)fc_w; (void)enc_norm; (void)out_norm; (void)head_w;
    (void)emb_wq; (void)emb_ws; (void)mk2_w; (void)conf_b; (void)layers;
    g_mock_ds_calls++;
    g_mock_ds_nl = nl; g_mock_ds_H = H; g_mock_ds_FF = FF;
    g_mock_ds_NH = NH; g_mock_ds_NKV = NKV; g_mock_ds_HD = HD;
    g_mock_ds_B = B; g_mock_ds_n_aux = n_aux; g_mock_ds_rank = rank;
    g_mock_ds_W_swa = W_swa; g_mock_ds_mask_id = mask_id; g_mock_ds_swa_causal = swa_causal;
    g_mock_ds_sample_anchor = sample_from_anchor; g_mock_ds_head_N = head_N;
    g_mock_ds_is_swa0 = is_swa ? is_swa[0] : -1;
    g_mock_ds_has_mk1 = (mk1_wq != NULL && mk1_ws != NULL) ? 1 : 0;
    g_mock_ds_has_mk2 = (mk2_wq != NULL && mk2_ws != NULL) ? 1 : 0;
    g_mock_ds_has_conf = (conf_w != NULL) ? 1 : 0;
    return 0;
}

int tripi_bind_cix_ops(const char *lib_dir_opt, TriPiCixOps *out, char *err, size_t err_cap) {
    (void)lib_dir_opt; (void)err; (void)err_cap;
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    out->abi_version                = TRIPI_BACKEND_BIND_ABI_VERSION;
    out->init_pool                  = mock_cix_init_pool;
    out->pack_i8mm4                 = mock_cix_pack_i8mm4;
    out->pack_q4_g128_gsq_from_q8   = mock_cix_pack_q4_gsq;
    out->dflash2_init_ex            = mock_cix_dflash2_init_ex;
    out->dspark_init                = mock_cix_dspark_init;
    out->dflash2_reset              = mock_cix_df_reset;
    out->dflash2_set_ctx_len        = mock_cix_df_set_ctx;
    out->dflash2_get_ctx_len        = mock_cix_df_get_ctx;
    out->dflash2_set_tier2          = mock_cix_df_set_tier2;
    out->dflash2_step               = mock_cix_df_step;
    out->dflash2_max_block_size     = mock_cix_dflash2_max_B;
    return 0;
}

int tripi_v4_dequant_rows_to_q8(TriPiRuntime *rt, const uint8_t *src, int type,
                                const int32_t *row_ids, int n_rows, int K,
                                int8_t *out_q, uint16_t *out_d) {
    (void)rt; (void)src; (void)type; (void)row_ids;
    if (!out_q || !out_d || n_rows <= 0 || K <= 0 || (K & 31) != 0) return -1;
    memset(out_q, 0, (size_t)n_rows * (size_t)K);
    memset(out_d, 0, (size_t)n_rows * (size_t)(K / 32) * sizeof(uint16_t));
    return 0;
}

static void write_drafter_meta_gguf(const char *path, uint32_t nl, uint32_t H, uint32_t FF,
                                    uint32_t NH, uint32_t NKV, uint32_t HD, uint32_t B,
                                    uint32_t n_aux) {
    uint32_t tlayers[32];
    for (uint32_t i = 0; i < n_aux && i < 32u; i++) tlayers[i] = i + 1u;
    FILE *f = fopen(path, "wb");
    CHECK(f != NULL, "fopen drafter meta %s", path);
    fwrite("GGUF", 1, 4, f);
    w_u32(f, 3);
    w_u64(f, 0); /* 0 tensors -> stops after dimension validation at fc.weight pack */
    w_u64(f, 10);
    w_kv_str(f, "general.architecture", "dflash");
    w_kv_u32(f, "dflash.block_count", nl);
    w_kv_u32(f, "dflash.embedding_length", H);
    w_kv_u32(f, "dflash.feed_forward_length", FF);
    w_kv_u32(f, "dflash.attention.head_count", NH);
    w_kv_u32(f, "dflash.attention.head_count_kv", NKV);
    w_kv_u32(f, "dflash.attention.key_length", HD);
    w_kv_u32(f, "dflash.block_size", B);
    w_kv_u32(f, "dflash.mask_token_id", 10);
    w_kv_u32_arr(f, "dflash.target_layers", tlayers, n_aux);
    long pos = ftell(f);
    long pad = (32 - (pos % 32)) % 32;
    for (long p = 0; p < pad; p++) fputc(0, f);
    fclose(f);
}

static void write_synth_dflash2_pair(const char *target_path, const char *drafter_path,
                                     uint32_t H, uint32_t FF, uint32_t NH, uint32_t NKV,
                                     uint32_t HD, uint32_t B, uint32_t n_aux, uint32_t V) {
    /* Minimal target GGUF with token_embd.weight & output.weight */
    {
        GgufTensorSpec ts[4];
        int nt = 0;
        add_gguf_tensor(ts, &nt, "token_embd.weight", 2, H, V, 0, 0.05f, 0.0f);
        add_gguf_tensor(ts, &nt, "output.weight",     2, H, V, 0, 0.05f, 0.0f);
        uint64_t off = 0;
        for (int i = 0; i < nt; i++) {
            ts[i].offset = off;
            uint64_t nb = (uint64_t)ts[i].n_elems * 4u;
            off += (nb + 31u) & ~31ULL;
        }
        FILE *f = fopen(target_path, "wb");
        CHECK(f != NULL, "fopen synth target %s", target_path);
        fwrite("GGUF", 1, 4, f);
        w_u32(f, 3);
        w_u64(f, (uint64_t)nt);
        w_u64(f, 1);
        w_kv_str(f, "general.architecture", "muse-glimmer");
        for (int i = 0; i < nt; i++) {
            w_str(f, ts[i].name);
            w_u32(f, ts[i].ndims);
            for (uint32_t d = 0; d < ts[i].ndims; d++) w_u64(f, ts[i].dims[d]);
            w_u32(f, 0);
            w_u64(f, ts[i].offset);
        }
        long pos = ftell(f);
        long pad = (32 - (pos % 32)) % 32;
        for (long p = 0; p < pad; p++) fputc(0, f);
        uint8_t zpad[32] = {0};
        for (int i = 0; i < nt; i++) {
            fwrite(ts[i].data, sizeof(float), ts[i].n_elems, f);
            size_t nb = ts[i].n_elems * 4u;
            size_t rem = (32u - (nb % 32u)) % 32u;
            if (rem) fwrite(zpad, 1, rem, f);
            free(ts[i].data);
        }
        fclose(f);
    }

    /* Full 1-layer synthetic DFlash2 GGUF */
    {
        const uint32_t conv_g = 16u;
        const uint32_t conv_out = 4u * (H / conv_g);
        uint32_t tlayers[16];
        for (uint32_t i = 0; i < n_aux && i < 16u; i++) tlayers[i] = i + 1u;

        GgufTensorSpec ts[32];
        int nt = 0;
        add_gguf_tensor(ts, &nt, "dflash.fc.weight",          2, (uint64_t)n_aux * H, H, 0, 0.05f, 0.0f);
        add_gguf_tensor(ts, &nt, "dflash.hidden_norm.weight", 1, H, 0, 0, 0.01f, 1.0f);
        add_gguf_tensor(ts, &nt, "output_norm.weight",        1, H, 0, 0, 0.01f, 1.0f);
        add_gguf_tensor(ts, &nt, "blk.0.attn_norm.weight",    1, H, 0, 0, 0.01f, 1.0f);
        add_gguf_tensor(ts, &nt, "blk.0.ffn_norm.weight",     1, H, 0, 0, 0.01f, 1.0f);
        add_gguf_tensor(ts, &nt, "blk.0.attn_q_norm.weight",  1, HD, 0, 0, 0.01f, 1.0f);
        add_gguf_tensor(ts, &nt, "blk.0.attn_k_norm.weight",  1, HD, 0, 0, 0.01f, 1.0f);
        add_gguf_tensor(ts, &nt, "blk.0.attn_q.weight",       2, H, NH * HD, 0, 0.05f, 0.0f);
        add_gguf_tensor(ts, &nt, "blk.0.attn_k.weight",       2, H, NKV * HD, 0, 0.05f, 0.0f);
        add_gguf_tensor(ts, &nt, "blk.0.attn_v.weight",       2, H, NKV * HD, 0, 0.05f, 0.0f);
        add_gguf_tensor(ts, &nt, "blk.0.attn_output.weight",  2, NH * HD, H, 0, 0.05f, 0.0f);
        add_gguf_tensor(ts, &nt, "blk.0.ffn_gate.weight",     2, H, FF, 0, 0.05f, 0.0f);
        add_gguf_tensor(ts, &nt, "blk.0.ffn_up.weight",       2, H, FF, 0, 0.05f, 0.0f);
        add_gguf_tensor(ts, &nt, "blk.0.ffn_down.weight",     2, FF, H, 0, 0.05f, 0.0f);
        add_gguf_tensor(ts, &nt, "blk.0.attn_conv_base",      1, 4u * H, 0, 0, 0.02f, 0.0f);
        add_gguf_tensor(ts, &nt, "blk.0.ffn_conv_base",       1, 4u * H, 0, 0, 0.02f, 0.0f);
        add_gguf_tensor(ts, &nt, "blk.0.attn_conv_proj.weight", 2, H, conv_out, 0, 0.05f, 0.0f);
        add_gguf_tensor(ts, &nt, "blk.0.ffn_conv_proj.weight",  2, H, conv_out, 0, 0.05f, 0.0f);

        uint64_t off = 0;
        for (int i = 0; i < nt; i++) {
            ts[i].offset = off;
            uint64_t nb = (uint64_t)ts[i].n_elems * 4u;
            off += (nb + 31u) & ~31ULL;
        }
        FILE *f = fopen(drafter_path, "wb");
        CHECK(f != NULL, "fopen synth drafter %s", drafter_path);
        fwrite("GGUF", 1, 4, f);
        w_u32(f, 3);
        w_u64(f, (uint64_t)nt);
        w_u64(f, 11);
        w_kv_str(f, "general.architecture", "dflash");
        w_kv_u32(f, "dflash.block_count", 1);
        w_kv_u32(f, "dflash.embedding_length", H);
        w_kv_u32(f, "dflash.feed_forward_length", FF);
        w_kv_u32(f, "dflash.attention.head_count", NH);
        w_kv_u32(f, "dflash.attention.head_count_kv", NKV);
        w_kv_u32(f, "dflash.attention.key_length", HD);
        w_kv_u32(f, "dflash.block_size", B);
        w_kv_u32(f, "dflash.conv_group_size", conv_g);
        w_kv_u32(f, "dflash.mask_token_id", 10);
        w_kv_u32_arr(f, "dflash.target_layers", tlayers, n_aux);
        for (int i = 0; i < nt; i++) {
            w_str(f, ts[i].name);
            w_u32(f, ts[i].ndims);
            for (uint32_t d = 0; d < ts[i].ndims; d++) w_u64(f, ts[i].dims[d]);
            w_u32(f, 0);
            w_u64(f, ts[i].offset);
        }
        long pos = ftell(f);
        long pad = (32 - (pos % 32)) % 32;
        for (long p = 0; p < pad; p++) fputc(0, f);
        uint8_t zpad[32] = {0};
        for (int i = 0; i < nt; i++) {
            fwrite(ts[i].data, sizeof(float), ts[i].n_elems, f);
            size_t nb = ts[i].n_elems * 4u;
            size_t rem = (32u - (nb % 32u)) % 32u;
            if (rem) fwrite(zpad, 1, rem, f);
            free(ts[i].data);
        }
        fclose(f);
    }
}

static void test_drafter_dim_limits(const char *tmp_dir) {
    char gp[1024], tp[1024], err[256];

    /* 1. Exact Muse Glimmer 1.5 30B geometry: H=6656, n_aux=5 -> aux_dim=33280 (>32768, <=131072) */
    snprintf(gp, sizeof(gp), "%s/dr_glimmer_meta.gguf", tmp_dir);
    write_drafter_meta_gguf(gp, 5, 6656, 19968, 32, 2, 128, 8, 5);
    err[0] = '\0';
    CHECK(tripi_drafter_open(gp, NULL, NULL, NULL, 2048, 1, 1, 64, err, sizeof(err)) == NULL,
          "metadata-only Glimmer drafter stops after dim check");
    CHECK(strstr(err, "exceeds kernel limit") == NULL && strstr(err, "failed packing fc.weight") != NULL,
          "Glimmer 30B (5*6656=33280) must pass kernel limit check (err='%s')", err);

    /* 2. 40B-scale geometry: H=8192, n_aux=5 -> aux_dim=40960, and exact cap 16*8192=131072 */
    snprintf(gp, sizeof(gp), "%s/dr_40b_meta.gguf", tmp_dir);
    write_drafter_meta_gguf(gp, 5, 8192, 20480, 64, 8, 128, 16, 5);
    err[0] = '\0';
    CHECK(tripi_drafter_open(gp, NULL, NULL, NULL, 2048, 1, 1, 64, err, sizeof(err)) == NULL,
          "metadata-only 40B drafter stops after dim check");
    CHECK(strstr(err, "exceeds kernel limit") == NULL && strstr(err, "failed packing fc.weight") != NULL,
          "40B drafter (5*8192=40960) must pass kernel limit check (err='%s')", err);

    snprintf(gp, sizeof(gp), "%s/dr_maxcap_meta.gguf", tmp_dir);
    write_drafter_meta_gguf(gp, 1, 8192, 20480, 64, 8, 128, 8, 16);
    err[0] = '\0';
    CHECK(tripi_drafter_open(gp, NULL, NULL, NULL, 2048, 1, 1, 64, err, sizeof(err)) == NULL,
          "metadata-only maxcap drafter stops after dim check");
    CHECK(strstr(err, "exceeds kernel limit") == NULL && strstr(err, "failed packing fc.weight") != NULL,
          "exact 16*8192=131072 boundary must pass kernel limit check (err='%s')", err);

    /* 3. Over-limit NH*HD = 1025*128 = 131200 > 131072 must be rejected */
    snprintf(gp, sizeof(gp), "%s/dr_over_attn.gguf", tmp_dir);
    write_drafter_meta_gguf(gp, 1, 6656, 19968, 1025, 1, 128, 8, 5);
    err[0] = '\0';
    CHECK(tripi_drafter_open(gp, NULL, NULL, NULL, 2048, 1, 1, 64, err, sizeof(err)) == NULL,
          "over-limit NH*HD must be rejected");
    CHECK(strstr(err, "exceeds kernel limit (131072)") != NULL,
          "over-limit NH*HD error expected 131072 limit (got '%s')", err);

    /* 4. 32-bit multiplication overflow attack: NH=33554432, HD=128 (wraps to 0 in uint32/int32!) */
    snprintf(gp, sizeof(gp), "%s/dr_overflow_attn.gguf", tmp_dir);
    write_drafter_meta_gguf(gp, 1, 6656, 19968, 33554432u, 1, 128, 8, 5);
    err[0] = '\0';
    CHECK(tripi_drafter_open(gp, NULL, NULL, NULL, 2048, 1, 1, 64, err, sizeof(err)) == NULL,
          "overflowing NH*HD must be rejected");
    CHECK(strstr(err, "exceeds kernel limit (131072)") != NULL,
          "overflowing NH*HD must be caught by checked size_t arithmetic (got '%s')", err);

    /* 5. Over-limit n_aux = 17 must be rejected */
    snprintf(gp, sizeof(gp), "%s/dr_over_naux.gguf", tmp_dir);
    write_drafter_meta_gguf(gp, 1, 256, 512, 4, 2, 64, 8, 17);
    err[0] = '\0';
    CHECK(tripi_drafter_open(gp, NULL, NULL, NULL, 2048, 1, 1, 64, err, sizeof(err)) == NULL,
          "n_aux=17 must be rejected");
    CHECK(strstr(err, "target_layers") != NULL, "n_aux=17 msg (got '%s')", err);

    /* 6. End-to-end synthetic DFlash2 GGUF open + info + close under ASan+UBSan+LSan */
    snprintf(tp, sizeof(tp), "%s/dr_e2e_target.gguf", tmp_dir);
    snprintf(gp, sizeof(gp), "%s/dr_e2e_dflash2.gguf", tmp_dir);
    write_synth_dflash2_pair(tp, gp, 256, 512, 4, 2, 64, 8, 5, 64);
    TriPiGguf *tg = tripi_gguf_open(tp);
    CHECK(tg != NULL, "open synth target gguf");
    g_mock_df_calls = 0;
    err[0] = '\0';
    TriPiDrafter *dr = tripi_drafter_open(gp, tg, NULL, NULL, 1024, 1, 1, 64, err, sizeof(err));
    CHECK(dr != NULL, "tripi_drafter_open e2e failed: %s", err);
    CHECK(g_mock_df_calls == 1 && g_mock_df_nl == 1 && g_mock_df_H == 256 && g_mock_df_FF == 512 &&
          g_mock_df_NH == 4 && g_mock_df_NKV == 2 && g_mock_df_HD == 64 &&
          g_mock_df_B == 8 && g_mock_df_n_aux == 5 && g_mock_df_head_N == 64,
          "mock dflash2_init_ex received exact drafter dims");
    TriPiDrafterInfo di;
    tripi_drafter_info(dr, &di);
    CHECK(di.kind == TRIPI_DRAFTER_DFLASH2 && di.n_aux == 5 && di.H == 256 && di.head_N == 64,
          "tripi_drafter_info matches synthetic DFlash2");
    tripi_drafter_close(dr);
    tripi_gguf_close(tg);

    printf("[PASS] test_drafter_dim_limits\n");
    g_pass++;
}

static void write_synth_dspark_pair_ex(const char *target_path, const char *drafter_path,
                                       uint32_t H, uint32_t FF, uint32_t NH, uint32_t NKV,
                                       uint32_t HD, uint32_t B, uint32_t rank,
                                       uint32_t V_target, uint32_t V_mk1, uint32_t mask_id,
                                       uint32_t conf_len, const uint32_t tlayers_in[5]) {
    /* Minimal qwen35 target GGUF with qwen35.block_count=24, token_embd.weight & output.weight */
    {
        GgufTensorSpec ts[4];
        int nt = 0;
        add_gguf_tensor(ts, &nt, "token_embd.weight", 2, H, V_target, 0, 0.05f, 0.0f);
        add_gguf_tensor(ts, &nt, "output.weight",     2, H, V_target, 0, 0.05f, 0.0f);
        uint64_t off = 0;
        for (int i = 0; i < nt; i++) {
            ts[i].offset = off;
            uint64_t nb = (uint64_t)ts[i].n_elems * 4u;
            off += (nb + 31u) & ~31ULL;
        }
        FILE *f = fopen(target_path, "wb");
        CHECK(f != NULL, "fopen synth dspark target %s", target_path);
        fwrite("GGUF", 1, 4, f);
        w_u32(f, 3);
        w_u64(f, (uint64_t)nt);
        w_u64(f, 2);
        w_kv_str(f, "general.architecture", "qwen35");
        w_kv_u32(f, "qwen35.block_count", 24);
        for (int i = 0; i < nt; i++) {
            w_str(f, ts[i].name);
            w_u32(f, ts[i].ndims);
            for (uint32_t d = 0; d < ts[i].ndims; d++) w_u64(f, ts[i].dims[d]);
            w_u32(f, 0);
            w_u64(f, ts[i].offset);
        }
        long pos = ftell(f);
        long pad = (32 - (pos % 32)) % 32;
        for (long p = 0; p < pad; p++) fputc(0, f);
        uint8_t zpad[32] = {0};
        for (int i = 0; i < nt; i++) {
            fwrite(ts[i].data, sizeof(float), ts[i].n_elems, f);
            size_t nb = ts[i].n_elems * 4u;
            size_t rem = (32u - (nb % 32u)) % 32u;
            if (rem) fwrite(zpad, 1, rem, f);
            free(ts[i].data);
        }
        fclose(f);
    }

    /* Full-vocab 1-layer synthetic DSpark GGUF (MiniCPM-V-4.7-1B-DSpark layout: no d2t, no own output.weight) */
    {
        const uint32_t def_tlayers[5] = { 4u, 8u, 12u, 16u, 20u };
        const uint32_t *tlayers = tlayers_in ? tlayers_in : def_tlayers;
        const uint32_t n_aux = 5u;

        GgufTensorSpec ts[32];
        int nt = 0;
        add_gguf_tensor(ts, &nt, "fc.weight",               2, (uint64_t)n_aux * H, H, 0, 0.05f, 0.0f);
        add_gguf_tensor(ts, &nt, "enc.output_norm.weight",  1, H, 0, 0, 0.01f, 1.0f);
        add_gguf_tensor(ts, &nt, "output_norm.weight",      1, H, 0, 0, 0.01f, 1.0f);
        add_gguf_tensor(ts, &nt, "markov_w1.weight",        2, rank, V_mk1, 0, 0.05f, 0.0f);
        add_gguf_tensor(ts, &nt, "markov_w2.weight",        2, rank, V_target, 0, 0.05f, 0.0f);
        add_gguf_tensor(ts, &nt, "conf_proj.weight",        1, conf_len, 0, 0, 0.02f, 0.0f);
        add_gguf_tensor(ts, &nt, "conf_proj.bias",          1, 1, 0, 0, 0.01f, 0.0f);
        add_gguf_tensor(ts, &nt, "blk.0.attn_norm.weight",  1, H, 0, 0, 0.01f, 1.0f);
        add_gguf_tensor(ts, &nt, "blk.0.ffn_norm.weight",   1, H, 0, 0, 0.01f, 1.0f);
        add_gguf_tensor(ts, &nt, "blk.0.attn_q_norm.weight",1, HD, 0, 0, 0.01f, 1.0f);
        add_gguf_tensor(ts, &nt, "blk.0.attn_k_norm.weight",1, HD, 0, 0, 0.01f, 1.0f);
        add_gguf_tensor(ts, &nt, "blk.0.attn_q.weight",     2, H, NH * HD, 0, 0.05f, 0.0f);
        add_gguf_tensor(ts, &nt, "blk.0.attn_k.weight",     2, H, NKV * HD, 0, 0.05f, 0.0f);
        add_gguf_tensor(ts, &nt, "blk.0.attn_v.weight",     2, H, NKV * HD, 0, 0.05f, 0.0f);
        add_gguf_tensor(ts, &nt, "blk.0.attn_output.weight",2, NH * HD, H, 0, 0.05f, 0.0f);
        add_gguf_tensor(ts, &nt, "blk.0.ffn_gate.weight",   2, H, FF, 0, 0.05f, 0.0f);
        add_gguf_tensor(ts, &nt, "blk.0.ffn_up.weight",     2, H, FF, 0, 0.05f, 0.0f);
        add_gguf_tensor(ts, &nt, "blk.0.ffn_down.weight",   2, FF, H, 0, 0.05f, 0.0f);

        uint64_t off = 0;
        for (int i = 0; i < nt; i++) {
            ts[i].offset = off;
            uint64_t nb = (uint64_t)ts[i].n_elems * 4u;
            off += (nb + 31u) & ~31ULL;
        }
        FILE *f = fopen(drafter_path, "wb");
        CHECK(f != NULL, "fopen synth dspark %s", drafter_path);
        fwrite("GGUF", 1, 4, f);
        w_u32(f, 3);
        w_u64(f, (uint64_t)nt);
        w_u64(f, 11);
        w_kv_str(f, "general.architecture", "dflash");
        w_kv_u32(f, "dflash.block_count", 1);
        w_kv_u32(f, "dflash.embedding_length", H);
        w_kv_u32(f, "dflash.feed_forward_length", FF);
        w_kv_u32(f, "dflash.attention.head_count", NH);
        w_kv_u32(f, "dflash.attention.head_count_kv", NKV);
        w_kv_u32(f, "dflash.attention.key_length", HD);
        w_kv_u32(f, "dflash.block_size", B);
        w_kv_u32(f, "tokenizer.ggml.mask_token_id", mask_id);
        w_kv_u32_arr(f, "dflash.target_layers", tlayers, n_aux);
        w_kv_f32(f, "dflash.rope.freq_base", 10000000.0f);
        for (int i = 0; i < nt; i++) {
            w_str(f, ts[i].name);
            w_u32(f, ts[i].ndims);
            for (uint32_t d = 0; d < ts[i].ndims; d++) w_u64(f, ts[i].dims[d]);
            w_u32(f, 0);
            w_u64(f, ts[i].offset);
        }
        long pos = ftell(f);
        long pad = (32 - (pos % 32)) % 32;
        for (long p = 0; p < pad; p++) fputc(0, f);
        uint8_t zpad[32] = {0};
        for (int i = 0; i < nt; i++) {
            fwrite(ts[i].data, sizeof(float), ts[i].n_elems, f);
            size_t nb = ts[i].n_elems * 4u;
            size_t rem = (32u - (nb % 32u)) % 32u;
            if (rem) fwrite(zpad, 1, rem, f);
            free(ts[i].data);
        }
        fclose(f);
    }
}

static void write_synth_dspark_pair(const char *target_path, const char *drafter_path,
                                    uint32_t H, uint32_t FF, uint32_t NH, uint32_t NKV,
                                    uint32_t HD, uint32_t B, uint32_t rank,
                                    uint32_t V_target, uint32_t V_mk1, uint32_t mask_id,
                                    uint32_t conf_len) {
    write_synth_dspark_pair_ex(target_path, drafter_path, H, FF, NH, NKV, HD, B, rank,
                               V_target, V_mk1, mask_id, conf_len, NULL);
}

static void test_dspark_full_vocab_minicpmv47(const char *tmp_dir) {
    char tp[1024], gp[1024], err[256];
    /* 1. Happy path: full-vocab DSpark (MiniCPM-V-4.7-1B-DSpark layout: B=15, no d2t, shared target output.weight, full attn) */
    snprintf(tp, sizeof(tp), "%s/ds_qwen35_target.gguf", tmp_dir);
    snprintf(gp, sizeof(gp), "%s/ds_minicpmv47.gguf", tmp_dir);
    write_synth_dspark_pair(tp, gp, 256, 512, 4, 2, 64, 15, 32, 128, 128, 120, 256 + 32);
    TriPiGguf *tg = tripi_gguf_open(tp);
    CHECK(tg != NULL, "open synth dspark target");
    g_mock_ds_calls = 0;
    err[0] = '\0';
    TriPiDrafter *dr = tripi_drafter_open(gp, tg, NULL, NULL, 1024, 1, 1, 64, err, sizeof(err));
    CHECK(dr != NULL, "full-vocab DSpark open failed: %s", err);
    CHECK(g_mock_ds_calls == 1 && g_mock_ds_nl == 1 && g_mock_ds_H == 256 && g_mock_ds_FF == 512 &&
          g_mock_ds_B == 15 && g_mock_ds_n_aux == 5 && g_mock_ds_rank == 32 &&
          g_mock_ds_W_swa == 0 && g_mock_ds_swa_causal == 0 && g_mock_ds_is_swa0 == 0 &&
          g_mock_ds_mask_id == 120 && g_mock_ds_sample_anchor == 1 && g_mock_ds_head_N == 64 &&
          g_mock_ds_has_mk1 == 1 && g_mock_ds_has_mk2 == 1 && g_mock_ds_has_conf == 1,
          "full-vocab DSpark init args mismatch (calls=%d B=%d W_swa=%d causal=%d is_swa0=%d mask=%d sa=%d hN=%d mk=%d/%d conf=%d)",
          g_mock_ds_calls, g_mock_ds_B, g_mock_ds_W_swa, g_mock_ds_swa_causal, g_mock_ds_is_swa0,
          g_mock_ds_mask_id, g_mock_ds_sample_anchor, g_mock_ds_head_N,
          g_mock_ds_has_mk1, g_mock_ds_has_mk2, g_mock_ds_has_conf);
    TriPiDrafterInfo di;
    tripi_drafter_info(dr, &di);
    CHECK(di.kind == TRIPI_DRAFTER_DSPARK && di.B == 15 && di.sample_from_anchor == 1 &&
          di.capture_layers[0] == 4 && di.capture_layers[1] == 8 && di.capture_layers[2] == 12 &&
          di.capture_layers[3] == 16 && di.capture_layers[4] == 20 &&
          tripi_drafter_max_draft(dr) == 15 && !di.used_mmap_cache,
          "full-vocab DSpark capture_layers/max_draft mismatch");
    tripi_drafter_close(dr);

    /* 2. Negative: mask_token_id out of target vocab range must fail closed */
    snprintf(gp, sizeof(gp), "%s/ds_bad_mask.gguf", tmp_dir);
    write_synth_dspark_pair(tp, gp, 256, 512, 4, 2, 64, 15, 32, 128, 128, 128, 256 + 32);
    err[0] = '\0';
    CHECK(tripi_drafter_open(gp, tg, NULL, NULL, 1024, 1, 1, 64, err, sizeof(err)) == NULL &&
          strstr(err, "mask_token_id") != NULL,
          "OOB mask_token_id must be rejected (err='%s')", err);

    /* 3. Negative: markov_w1 vocab smaller than target vocab must fail closed */
    snprintf(gp, sizeof(gp), "%s/ds_bad_mk1.gguf", tmp_dir);
    write_synth_dspark_pair(tp, gp, 256, 512, 4, 2, 64, 15, 32, 128, 64, 120, 256 + 32);
    err[0] = '\0';
    CHECK(tripi_drafter_open(gp, tg, NULL, NULL, 1024, 1, 1, 64, err, sizeof(err)) == NULL &&
          strstr(err, "markov_w1") != NULL,
          "short markov_w1 must be rejected (err='%s')", err);

    /* 4. Negative: conf_proj.weight length mismatch must fail closed */
    snprintf(gp, sizeof(gp), "%s/ds_bad_conf.gguf", tmp_dir);
    write_synth_dspark_pair(tp, gp, 256, 512, 4, 2, 64, 15, 32, 128, 128, 120, 256);
    err[0] = '\0';
    CHECK(tripi_drafter_open(gp, tg, NULL, NULL, 1024, 1, 1, 64, err, sizeof(err)) == NULL &&
          strstr(err, "conf_proj.weight") != NULL,
          "wrong conf_proj.weight length must be rejected (err='%s')", err);

    /* 5. Negative (P0-01): rank not a multiple of 32 (e.g. rank=16) must fail closed */
    snprintf(gp, sizeof(gp), "%s/ds_bad_rank.gguf", tmp_dir);
    write_synth_dspark_pair(tp, gp, 256, 512, 4, 2, 64, 15, 16, 128, 128, 120, 256 + 16);
    err[0] = '\0';
    CHECK(tripi_drafter_open(gp, tg, NULL, NULL, 1024, 1, 1, 64, err, sizeof(err)) == NULL &&
          strstr(err, "invalid DSpark") != NULL,
          "non-32-aligned rank must be rejected (err='%s')", err);

    /* 6. Negative (P1-02): capture_layers >= target_nl (24) and duplicate layers must fail closed */
    {
        const uint32_t oob_layers[5] = { 4u, 8u, 12u, 16u, 24u };
        snprintf(gp, sizeof(gp), "%s/ds_bad_layer_oob.gguf", tmp_dir);
        write_synth_dspark_pair_ex(tp, gp, 256, 512, 4, 2, 64, 15, 32, 128, 128, 120, 256 + 32, oob_layers);
        err[0] = '\0';
        CHECK(tripi_drafter_open(gp, tg, NULL, NULL, 1024, 1, 1, 64, err, sizeof(err)) == NULL &&
              strstr(err, "target_layers") != NULL,
              "OOB capture_layer=24 must be rejected (err='%s')", err);

        const uint32_t dup_layers[5] = { 4u, 4u, 12u, 16u, 20u };
        snprintf(gp, sizeof(gp), "%s/ds_bad_layer_dup.gguf", tmp_dir);
        write_synth_dspark_pair_ex(tp, gp, 256, 512, 4, 2, 64, 15, 32, 128, 128, 120, 256 + 32, dup_layers);
        err[0] = '\0';
        CHECK(tripi_drafter_open(gp, tg, NULL, NULL, 1024, 1, 1, 64, err, sizeof(err)) == NULL &&
              strstr(err, "duplicate") != NULL,
              "duplicate capture_layers must be rejected (err='%s')", err);
    }

    /* 7. Negative (P0-03): foreign/mismatched prepacked tripi_packed/dspark_*.{json,bin} must be rejected & fall back to cold pack.
     * Construct a complete bundle with valid JSON keys ("offset"/"nbytes"), matching sizes for all tensors EXCEPT:
     *  (a) an out-of-range d2t_i32 entry (999 >= emb_vocab=128), and
     *  (b) a truncated emb_wq tensor (half of emb_vocab*H). */
    {
        char pdir[1060], pbin[1100], pjs[1100];
        snprintf(pdir, sizeof(pdir), "%s/tripi_packed", tmp_dir);
        CHECK(mkdir(pdir, 0755) == 0 || errno == EEXIST, "mkdir tripi_packed");
        snprintf(pbin, sizeof(pbin), "%s/dspark_foreign.bin", pdir);
        snprintf(pjs,  sizeof(pjs),  "%s/dspark_foreign.json", pdir);

        /* Packed byte sizes for Q8_g32 (fmt=0): (N/4)*(K/32)*136 */
        const size_t sz_d2t   = 64u * 4u;
        const size_t sz_fc    = (256u / 4u) * (1280u / 32u) * 136u;
        const size_t sz_norm  = 256u * 4u;
        const size_t sz_qkn   = 64u * 4u;
        const size_t sz_head  = (64u / 4u) * (256u / 32u) * 136u;
        const size_t sz_conf  = (256u + 32u) * 4u;
        const size_t sz_embq  = 128u * 256u;
        const size_t sz_embs  = 128u * (256u / 32u) * 2u;
        const size_t sz_mk1q  = 128u * 32u;
        const size_t sz_mk1s  = 128u * (32u / 32u) * 2u;
        const size_t sz_mk2q  = 64u * 32u;
        const size_t sz_mk2s  = 64u * (32u / 32u) * 2u;
        const size_t sz_qkv   = (512u / 4u) * (256u / 32u) * 136u;
        const size_t sz_o     = (256u / 4u) * (256u / 32u) * 136u;
        const size_t sz_gu    = (1024u / 4u) * (256u / 32u) * 136u;
        const size_t sz_dn    = (256u / 4u) * (512u / 32u) * 136u;
        const size_t bin_tot  = sz_d2t + sz_fc + sz_norm * 4u + sz_qkn * 2u + sz_head + sz_conf +
                                sz_embq + sz_embs + sz_mk1q + sz_mk1s + sz_mk2q + sz_mk2s +
                                sz_qkv + sz_o + sz_gu + sz_dn + 4096u;
        uint8_t *buf = (uint8_t *)calloc(1, bin_tot);
        CHECK(buf != NULL, "calloc prepacked bin");
        int32_t *d2t_p = (int32_t *)buf;
        for (int i = 0; i < 64; i++) d2t_p[i] = i;
        d2t_p[7] = 999; /* OOB target vocab id */

        FILE *fb = fopen(pbin, "wb");
        CHECK(fb != NULL, "fopen foreign bin");
        fwrite(buf, 1, bin_tot, fb);
        fclose(fb);

        for (int pass = 0; pass < 3; pass++) {
            size_t use_embq = (pass == 1) ? (sz_embq / 2u) : sz_embq;
            if (pass == 1) {
                d2t_p[7] = 7; /* Valid d2t, now test truncated emb_wq */
                fb = fopen(pbin, "wb");
                CHECK(fb != NULL, "reopen foreign bin");
                fwrite(buf, 1, bin_tot, fb);
                fclose(fb);
            }
            size_t o = 0;
            FILE *fj = fopen(pjs, "wb");
            CHECK(fj != NULL, "fopen foreign json");
            fprintf(fj, "{\"tensors\":{");
            fprintf(fj, "\"d2t_i32\":{\"offset\":%zu,\"nbytes\":%zu},", o, sz_d2t);   o += sz_d2t;
            fprintf(fj, "\"fc_w\":{\"offset\":%zu,\"nbytes\":%zu},", o, sz_fc);       o += sz_fc;
            fprintf(fj, "\"enc_norm\":{\"offset\":%zu,\"nbytes\":%zu},", o, sz_norm); o += sz_norm;
            fprintf(fj, "\"out_norm\":{\"offset\":%zu,\"nbytes\":%zu},", o, sz_norm); o += sz_norm;
            fprintf(fj, "\"head_w\":{\"offset\":%zu,\"nbytes\":%zu},", o, sz_head);   o += sz_head;
            fprintf(fj, "\"conf_w\":{\"offset\":%zu,\"nbytes\":%zu},", o, sz_conf);   o += sz_conf;
            fprintf(fj, "\"emb_wq\":{\"offset\":%zu,\"nbytes\":%zu},", o, use_embq);  o += sz_embq;
            fprintf(fj, "\"emb_ws\":{\"offset\":%zu,\"nbytes\":%zu},", o, sz_embs);   o += sz_embs;
            fprintf(fj, "\"mk1_wq\":{\"offset\":%zu,\"nbytes\":%zu},", o, sz_mk1q);   o += sz_mk1q;
            fprintf(fj, "\"mk1_ws\":{\"offset\":%zu,\"nbytes\":%zu},", o, sz_mk1s);   o += sz_mk1s;
            fprintf(fj, "\"mk2_wq\":{\"offset\":%zu,\"nbytes\":%zu},", o, sz_mk2q);   o += sz_mk2q;
            fprintf(fj, "\"mk2_ws\":{\"offset\":%zu,\"nbytes\":%zu},", o, sz_mk2s);   o += sz_mk2s;
            fprintf(fj, "\"L0_an\":{\"offset\":%zu,\"nbytes\":%zu},", o, sz_norm);    o += sz_norm;
            fprintf(fj, "\"L0_fn\":{\"offset\":%zu,\"nbytes\":%zu},", o, sz_norm);    o += sz_norm;
            fprintf(fj, "\"L0_qn\":{\"offset\":%zu,\"nbytes\":%zu},", o, sz_qkn);     o += sz_qkn;
            fprintf(fj, "\"L0_kn\":{\"offset\":%zu,\"nbytes\":%zu},", o, sz_qkn);     o += sz_qkn;
            fprintf(fj, "\"L0_qkv\":{\"offset\":%zu,\"nbytes\":%zu},", o, sz_qkv);    o += sz_qkv;
            fprintf(fj, "\"L0_o\":{\"offset\":%zu,\"nbytes\":%zu},", o, sz_o);        o += sz_o;
            fprintf(fj, "\"L0_gu\":{\"offset\":%zu,\"nbytes\":%zu},", o, sz_gu);      o += sz_gu;
            fprintf(fj, "\"L0_dn\":{\"offset\":%zu,\"nbytes\":%zu}", o, sz_dn);
            fprintf(fj, "}}\n");
            fclose(fj);

            snprintf(gp, sizeof(gp), "%s/ds_minicpmv47.gguf", tmp_dir);
            err[0] = '\0';
            TriPiDrafter *dr2 = tripi_drafter_open(gp, tg, NULL, NULL, 1024, 1, 1, 64, err, sizeof(err));
            CHECK(dr2 != NULL, "prepacked pass %d open failed: %s", pass, err);
            TriPiDrafterInfo di2;
            tripi_drafter_info(dr2, &di2);
            if (pass < 2) {
                CHECK(!di2.used_mmap_cache, "foreign prepacked pass %d must NOT be accepted as mmap cache", pass);
            } else {
                CHECK(di2.used_mmap_cache, "valid prepacked pass 2 must be accepted as mmap cache");
            }
            tripi_drafter_close(dr2);
        }
        free(buf);
    }

    tripi_gguf_close(tg);
    printf("[PASS] test_dspark_full_vocab_minicpmv47\n");
    g_pass++;
}

int main(void) {
    char tmp_tmpl[] = "/tmp/tripi_wire_models_XXXXXX";
    char *tmp_dir = mkdtemp(tmp_tmpl);
    CHECK(tmp_dir != NULL, "mkdtemp");

    test_registry_and_routing();
    test_cascade3_engine_e2e(tmp_dir);
    test_cascade3_ollama_xml_e2e();
    test_ideogram4_e2e(tmp_dir);
    test_drafter_dim_limits(tmp_dir);
    test_dspark_full_vocab_minicpmv47(tmp_dir);

    /* Cleanup temp files */
    char cmd[1280];
    snprintf(cmd, sizeof(cmd), "rm -rf '%s'", tmp_dir);
    int rm_rc = system(cmd);
    (void)rm_rc;

    printf("test_wire_models: ALL %d SUITES PASSED\n", g_pass);
    return 0;
}
