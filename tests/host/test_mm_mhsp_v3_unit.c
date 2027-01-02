/*
 * test_mm_mhsp_v3_unit.c - Portable host unit verification suite for Suite 3
 * Persistent Multimodal Memory (MHSP v3 + Arms A/B/C/D + P0/P1/P2 fixes).
 *
 * Exercises under BOTH ASan+UBSan+LSan AND TSan on x86_64 / ARM64:
 *   1. MHSP v3 (272 B) codec round-trip (fp32, int8_g32, bf16), tok_hist SHA-256
 *      verification, v1/v2 (228 B) backward compatibility, and fail-closed
 *      negative validation matrix (bad header_bytes, CHSP v3, flags, delta,
 *      mrope_sec, zero digest, Qwen4 HAS_CANVAS_MROPE reject, missing presence
 *      at dynamic offset 272).
 *   2. Live TriPiV4Moe (GDN + Full-Attn + Canvas M-RoPE) Arm D capture/restore
 *      parity vs cold full prefill (WY=0 bit-tight, WY=1, fp32/int8_g32/bf16),
 *      delta-only tripi_v4_moe_set_mrope(m, NULL, 0, delta, sec), v1/v2 reject
 *      of multimodal embeds, and DSpark verify_batch parity under active delta.
 *   3. Arm C warm-RAM TriPiV4MoeSlot M-RoPE preservation (slot_save, slot_copy,
 *      slot_load, slot_reset) with bit-tight parity vs cold multimodal prefill.
 *   4. Canonical 32-byte media_digest (sec 1.5) & full 32-byte mmproj SHA-256
 *      (fail-closed zero-hash, 1-byte raw change, 1-pixel RGB8 change, resize,
 *      multi-image reorder, mmproj change, zero-ViT digest parity).
 *   5. Arm A vision-cache bypass controls (TRIPI_MM_VISION_CACHE=0, runtime
 *      toggle, per-request disable_vision_cache) and Arm B per-item
 *      vision_cache_hits / vision_cache_misses accuracy on partial hits.
 *   6. Exact prefix boundary guard (is_mc_gap_marker, frame_end == n_pos) and
 *      sequential multi-image extension ([imgA] -> +[imgB, Q]) producing
 *      bit-identical IDs, embeddings, 3D M-RoPE positions, mrope_delta, and
 *      TriPiV4Moe next-token logits as cold [imgA, imgB, Q].
 *   7. Idempotent X-TriPi-Hybrid-Renew (tripi_hybrid_cache_lease_renew and
 *      tripi_hybrid_cache_put_renew): zero lease accumulation under repeated
 *      probes and clean LRU eviction when working set exceeds cache capacity.
 */
#define _GNU_SOURCE

#include "tripi_backend_bind.h"
#include "tripi_gguf.h"
#include "tripi_hash.h"
#include "tripi_hybrid_cache.h"
#include "tripi_json.h"
#include "tripi_mm.h"
#include "tripi_png.h"
#include "tripi_qwen4_mhsp.h"
#include "tripi_tokenizer.h"
#include "tripi_v4.h"
#include "tripi_v4_families.h"
#include "tripi_vision.h"

#include <errno.h>
#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define GGML_T_F32  0
#define GGML_T_Q8_0 8

static _Atomic int g_checks = 0;

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        exit(1); \
    } \
    atomic_fetch_add(&g_checks, 1); \
} while (0)

/* ============================================================================
 * Mock libtripi_vision.so + libtripi_vpu.so ops (content-sensitive embeddings)
 * ============================================================================ */
static _Atomic int g_mock_vis_calls = 0;

static int mock_vis_encode(const TriPiVisSpec *spec, const float *img_chw,
                           int img_w, int img_h, float *out_embeds, int max_out_tokens) {
    CHECK(spec != NULL && img_chw != NULL && out_embeds != NULL, "mock_vis_encode args");
    CHECK(spec->arch == TRIPI_VIS_ARCH_MINICPMV47, "mock_vis_encode arch=%d", spec->arch);
    const int step = spec->patch_size * spec->n_merge;
    CHECK(step > 0 && (img_w % step) == 0 && (img_h % step) == 0, "mock_vis_encode dims");
    const int n_out = (img_w / step) * (img_h / step);
    CHECK(n_out > 0 && n_out <= max_out_tokens, "mock_vis_encode n_out=%d", n_out);

    /* Deterministic content-dependent embedding derived solely from pixel values
     * (never from call count!) so cold vs sequential-extension produce identical
     * embeddings regardless of call order. */
    const size_t plane = (size_t)img_w * (size_t)img_h;
    float mean_rgb[3] = { 0.0f, 0.0f, 0.0f };
    for (int c = 0; c < 3; c++) {
        double acc = 0.0;
        for (size_t i = 0; i < plane; i += 17u) {
            acc += (double)img_chw[(size_t)c * plane + i];
        }
        mean_rgb[c] = (float)(acc / (double)((plane + 16u) / 17u));
    }
    for (int t = 0; t < n_out; t++) {
        for (int d = 0; d < spec->proj_dim; d++) {
            float v = 0.15f * mean_rgb[d % 3]
                    + 0.01f * sinf((float)(t * 3 + d) * 0.17f)
                    + 0.005f * cosf((float)(t + d * 5) * 0.13f);
            out_embeds[(size_t)t * (size_t)spec->proj_dim + (size_t)d] = v;
        }
    }
    atomic_fetch_add(&g_mock_vis_calls, 1);
    return n_out;
}

static void mock_rgb8_to_chw_f32(const uint8_t *rgb, int src_w, int src_h, int src_stride,
                                 float *dst_chw, int dst_w, int dst_h,
                                 const float mean[3], const float std[3]) {
    CHECK(rgb && dst_chw && src_w == dst_w && src_h == dst_h, "mock_rgb8_to_chw_f32 dims");
    const size_t plane = (size_t)dst_w * (size_t)dst_h;
    for (int y = 0; y < dst_h; y++) {
        const uint8_t *row = rgb + (size_t)y * (size_t)src_stride;
        for (int x = 0; x < dst_w; x++) {
            size_t idx = (size_t)y * (size_t)dst_w + (size_t)x;
            for (int c = 0; c < 3; c++) {
                dst_chw[(size_t)c * plane + idx] = ((float)row[x * 3 + c] / 255.0f - mean[c]) / std[c];
            }
        }
    }
}

int tripi_bind_vision_ops(const char *lib_dir_opt, TriPiVisionOps *out, char *err, size_t err_cap) {
    (void)lib_dir_opt; (void)err; (void)err_cap;
    memset(out, 0, sizeof(*out));
    out->abi_version = TRIPI_VISION_ABI_VERSION;
    out->encode      = mock_vis_encode;
    return 0;
}

int tripi_bind_vpu_ops(const char *lib_dir_opt, TriPiVpuOps *out, char *err, size_t err_cap) {
    (void)lib_dir_opt; (void)err; (void)err_cap;
    memset(out, 0, sizeof(*out));
    out->abi_version     = 0x00010000u;
    out->rgb8_to_chw_f32 = mock_rgb8_to_chw_f32;
    return 0;
}

/* ============================================================================
 * Deterministic PRNG, Allocator Bag, and Synthetic TriPiV4Moe Builder
 * ============================================================================ */
static uint64_t rng_next(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 2685821657736338717ULL;
}

static float rng_f32(uint64_t *s, float scale) {
    uint32_t u = (uint32_t)(rng_next(s) >> 40);
    return (((float)u / (float)(1u << 24)) * 2.0f - 1.0f) * scale;
}

static uint16_t f32_to_fp16(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

typedef struct TestAllocNode {
    struct TestAllocNode *next;
    void                 *ptr;
} TestAllocNode;

typedef struct {
    TestAllocNode *head;
} TestBag;

static void *bag_calloc(TestBag *bag, size_t nbytes) {
    size_t sz = nbytes ? nbytes : 64u;
    void *p = NULL;
    CHECK(posix_memalign(&p, 64u, sz) == 0 && p != NULL, "posix_memalign %zu", sz);
    memset(p, 0, sz);
    TestAllocNode *node = (TestAllocNode *)malloc(sizeof(*node));
    CHECK(node != NULL, "alloc node");
    node->ptr  = p;
    node->next = bag->head;
    bag->head  = node;
    return p;
}

static void bag_free(TestBag *bag) {
    TestAllocNode *cur = bag->head;
    while (cur) {
        TestAllocNode *nx = cur->next;
        free(cur->ptr);
        free(cur);
        cur = nx;
    }
    bag->head = NULL;
}

static float *mk_ones(TestBag *bag, size_t n, float v) {
    float *p = (float *)bag_calloc(bag, n * sizeof(float));
    for (size_t i = 0; i < n; i++) p[i] = v;
    return p;
}

static float *mk_f32(TestBag *bag, uint64_t *rng, size_t n, float scale) {
    float *p = (float *)bag_calloc(bag, n * sizeof(float));
    for (size_t i = 0; i < n; i++) p[i] = rng_f32(rng, scale);
    return p;
}

static uint8_t *mk_q8_0(TestBag *bag, uint64_t *rng, int N, int K, float scale) {
    CHECK((K % 32) == 0, "q8_0 K=%d", K);
    const int nb = K / 32;
    uint8_t *buf = (uint8_t *)bag_calloc(bag, (size_t)N * (size_t)nb * 34u);
    for (int r = 0; r < N; r++) {
        for (int b = 0; b < nb; b++) {
            float tmp[32];
            float amax = 0.0f;
            for (int k = 0; k < 32; k++) {
                tmp[k] = rng_f32(rng, scale);
                float a = fabsf(tmp[k]);
                if (a > amax) amax = a;
            }
            float d = (amax > 1e-8f) ? (amax / 127.0f) : 1e-8f;
            uint8_t *blk = buf + ((size_t)r * (size_t)nb + (size_t)b) * 34u;
            uint16_t dh = f32_to_fp16(d);
            memcpy(blk, &dh, 2u);
            for (int k = 0; k < 32; k++) {
                int q = (int)lrintf(tmp[k] / d);
                if (q < -127) q = -127;
                if (q > 127)  q = 127;
                ((int8_t *)(blk + 2u))[k] = (int8_t)q;
            }
        }
    }
    return buf;
}

static float max_abs_diff(const float *a, const float *b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static int argmax_f32(const float *x, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) {
        if (x[i] > x[best]) best = i;
    }
    return best;
}

static TriPiRuntime *mk_runtime(uint32_t nt) {
    TriPiRuntimeConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.abi_version  = TRIPI_V4_ABI_VERSION;
    cfg.struct_size  = sizeof(cfg);
    cfg.worker_count = nt;
    for (int i = 0; i < TRIPI_V4_MAX_THREADS; i++) cfg.cpu_ids[i] = -1;
    TriPiRuntime *rt = NULL;
    CHECK(tripi_runtime_create(&cfg, &rt) == TRIPI_OK && rt != NULL, "tripi_runtime_create");
    return rt;
}

/* Builds a MiniCPM-V-4.7-shaped linear GDN + Full-Attn TriPiV4Moe with
 * H=64, HD=64, rope_dim=64 (eff_rot/2 == 32 == 11+11+10), V=32, tmax=256. */
static TriPiV4Moe *build_minicpm_hybrid_moe(TestBag *bag, TriPiRuntime *rt,
                                            uint64_t seed, int kv_type, int tmax,
                                            const uint8_t **out_tok_embd) {
    uint64_t rng = seed;
    const int nl = 2, H = 64, NH = 4, NKV = 2, HD = 64, FF = 128, V = 32;
    const int q_dim = NH * HD, kv_dim = NKV * HD;
    const int gdn_nk = 2, gdn_nv = 4, gdn_dk = 16, gdn_dv = 16, gdn_dconv = 4;
    const int gdn_c = 2 * gdn_nk * gdn_dk + gdn_nv * gdn_dv;
    const int gdn_z = gdn_nv * gdn_dv;

    TriPiV4MoeLayer *layers = (TriPiV4MoeLayer *)bag_calloc(bag, (size_t)nl * sizeof(*layers));
    for (int l = 0; l < nl; l++) {
        TriPiV4MoeLayer *L = &layers[l];
        L->attn_norm    = mk_ones(bag, (size_t)H, 1.0f);
        L->ffn_norm     = mk_ones(bag, (size_t)H, 1.0f);
        L->use_rope     = 1;
        L->is_dense_ffn = 1;
        L->ff_exp       = FF;
        if (l == 0) {
            L->is_conv     = 2; /* GDN */
            L->wq          = mk_q8_0(bag, &rng, gdn_c, H, 0.08f); L->tq = GGML_T_Q8_0;
            L->wk          = mk_q8_0(bag, &rng, gdn_z, H, 0.08f); L->tk = GGML_T_Q8_0;
            L->wo          = mk_q8_0(bag, &rng, H, gdn_z, 0.08f); L->to = GGML_T_Q8_0;
            L->conv_w      = mk_f32(bag, &rng, (size_t)gdn_c * (size_t)gdn_dconv, 0.15f);
            L->ssm_alpha_w = (const uint8_t *)mk_f32(bag, &rng, (size_t)gdn_nv * (size_t)H, 0.08f);
            L->ssm_beta_w  = (const uint8_t *)mk_f32(bag, &rng, (size_t)gdn_nv * (size_t)H, 0.08f);
            L->t_alpha     = GGML_T_F32;
            L->t_beta      = GGML_T_F32;
            L->ssm_a       = mk_ones(bag, (size_t)gdn_nv, -0.25f);
            L->ssm_dt_bias = mk_f32(bag, &rng, (size_t)gdn_nv, 0.2f);
            L->ssm_norm    = mk_ones(bag, (size_t)gdn_dv, 1.0f);
        } else {
            L->is_conv = 0; /* Gated GQA Full-Attn */
            L->wq      = mk_q8_0(bag, &rng, 2 * q_dim, H, 0.08f); L->tq = GGML_T_Q8_0;
            L->wk      = mk_q8_0(bag, &rng, kv_dim,    H, 0.08f); L->tk = GGML_T_Q8_0;
            L->wv      = mk_q8_0(bag, &rng, kv_dim,    H, 0.08f); L->tv = GGML_T_Q8_0;
            L->wo      = mk_q8_0(bag, &rng, H,     q_dim, 0.08f); L->to = GGML_T_Q8_0;
            L->q_norm  = mk_ones(bag, (size_t)HD, 1.0f);
            L->k_norm  = mk_ones(bag, (size_t)HD, 1.0f);
        }
        L->wgate_exps = mk_q8_0(bag, &rng, FF, H, 0.08f); L->tgate = GGML_T_Q8_0;
        L->wup_exps   = mk_q8_0(bag, &rng, FF, H, 0.08f); L->tup   = GGML_T_Q8_0;
        L->wdown_exps = mk_q8_0(bag, &rng, H, FF, 0.08f); L->tdown = GGML_T_Q8_0;
    }

    TriPiV4MoeSpec sp;
    memset(&sp, 0, sizeof(sp));
    sp.nl = nl; sp.H = H; sp.NH = NH; sp.NKV = NKV; sp.HD = HD;
    sp.FF = FF; sp.vocab = V; sp.tmax = tmax;
    sp.rope_type    = 1;
    sp.rope_dim     = 64; /* eff_rot/2 = 32 = 11 + 11 + 10 */
    sp.attn_q_gated = 1;
    sp.gdn_nk = gdn_nk; sp.gdn_nv = gdn_nv;
    sp.gdn_dk = gdn_dk; sp.gdn_dv = gdn_dv; sp.gdn_dconv = gdn_dconv;
    sp.eps        = 1e-5f;
    sp.rope_theta = 10000.0f;
    sp.tok_embd      = mk_q8_0(bag, &rng, V, H, 0.25f);
    if (out_tok_embd) *out_tok_embd = sp.tok_embd;
    sp.tok_embd_type = GGML_T_Q8_0;
    sp.out_norm      = mk_ones(bag, (size_t)H, 1.0f);
    sp.output_w      = mk_q8_0(bag, &rng, V, H, 0.15f);
    sp.output_type   = GGML_T_Q8_0;
    sp.layers        = layers;

    TriPiV4Moe *m = NULL;
    CHECK(tripi_v4_moe_create_kv(rt, &sp, kv_type, 0, 0, &m) == 0 && m != NULL, "tripi_v4_moe_create_kv");
    const int32_t def_sec[3] = { 11, 11, 10 };
    CHECK(tripi_v4_moe_set_default_mrope_sec(m, def_sec) == 0, "set_default_mrope_sec");
    CHECK(tripi_v4_moe_supports_mhsp(m) == 1, "supports_mhsp");
    return m;
}

/* ============================================================================
 * Minimal GGUF v3 synthetic writer (for MiniCPM mmproj & tokenizer fixtures)
 * ============================================================================ */
typedef struct {
    uint8_t *data;
    size_t   len;
    size_t   cap;
} Buf;

static void buf_grow(Buf *b, size_t need) {
    if (b->len + need <= b->cap) return;
    size_t nc = b->cap ? b->cap * 2u : 4096u;
    while (nc < b->len + need) nc *= 2u;
    uint8_t *p = (uint8_t *)realloc(b->data, nc);
    CHECK(p != NULL, "buf_grow");
    b->data = p;
    b->cap  = nc;
}
static void buf_put(Buf *b, const void *src, size_t n) { buf_grow(b, n); memcpy(b->data + b->len, src, n); b->len += n; }
static void buf_u8(Buf *b, uint8_t v)   { buf_put(b, &v, 1u); }
static void buf_u32(Buf *b, uint32_t v) { buf_put(b, &v, 4u); }
static void buf_i32(Buf *b, int32_t v)  { buf_put(b, &v, 4u); }
static void buf_u64(Buf *b, uint64_t v) { buf_put(b, &v, 8u); }
static void buf_f32(Buf *b, float v)    { buf_put(b, &v, 4u); }
static void buf_str(Buf *b, const char *s) { uint64_t l = (uint64_t)strlen(s); buf_u64(b, l); buf_put(b, s, (size_t)l); }
static void buf_align32(Buf *b) {
    size_t rem = b->len & 31u;
    if (rem) { uint8_t z[32] = {0}; buf_put(b, z, 32u - rem); }
}
static void kv_str(Buf *b, const char *k, const char *v) { buf_str(b, k); buf_u32(b, 8u); buf_str(b, v); }
static void kv_u32(Buf *b, const char *k, uint32_t v)    { buf_str(b, k); buf_u32(b, 4u); buf_u32(b, v); }
static void kv_f32(Buf *b, const char *k, float v)       { buf_str(b, k); buf_u32(b, 6u); buf_f32(b, v); }
static void kv_bool(Buf *b, const char *k, bool v)       { buf_str(b, k); buf_u32(b, 7u); buf_u8(b, v ? 1u : 0u); }
static void kv_i32_arr(Buf *b, const char *k, const int32_t *vals, size_t n) {
    buf_str(b, k); buf_u32(b, 9u); buf_u32(b, 5u); buf_u64(b, (uint64_t)n);
    for (size_t i = 0; i < n; i++) buf_i32(b, vals[i]);
}
static void kv_f32_arr(Buf *b, const char *k, const float *vals, size_t n) {
    buf_str(b, k); buf_u32(b, 9u); buf_u32(b, 6u); buf_u64(b, (uint64_t)n);
    for (size_t i = 0; i < n; i++) buf_f32(b, vals[i]);
}
static void kv_str_arr(Buf *b, const char *k, const char *const *vals, size_t n) {
    buf_str(b, k); buf_u32(b, 9u); buf_u32(b, 8u); buf_u64(b, (uint64_t)n);
    for (size_t i = 0; i < n; i++) buf_str(b, vals[i]);
}

typedef struct {
    char     name[96];
    uint32_t ndims;
    uint64_t dims[4];
    float   *f32;
    size_t   ne;
} SynTensor;

typedef struct {
    SynTensor *items;
    size_t     len;
    size_t     cap;
} SynTensorList;

static void stl_add(SynTensorList *l, const char *name, uint32_t ndims,
                    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, float fill) {
    if (l->len == l->cap) {
        size_t nc = l->cap ? l->cap * 2u : 64u;
        l->items = (SynTensor *)realloc(l->items, nc * sizeof(SynTensor));
        CHECK(l->items != NULL, "stl_add realloc");
        l->cap = nc;
    }
    SynTensor *t = &l->items[l->len++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->ndims = ndims; t->dims[0] = d0; t->dims[1] = d1; t->dims[2] = d2; t->dims[3] = d3;
    size_t ne = 1u;
    for (uint32_t i = 0; i < ndims; i++) ne *= (size_t)t->dims[i];
    t->ne = ne;
    t->f32 = (float *)malloc(ne * sizeof(float));
    CHECK(t->f32 != NULL, "stl_add f32");
    for (size_t i = 0; i < ne; i++) t->f32[i] = fill;
}
static void stl_free(SynTensorList *l) {
    for (size_t i = 0; i < l->len; i++) free(l->items[i].f32);
    free(l->items);
    memset(l, 0, sizeof(*l));
}

static void write_gguf_file(const char *path, uint64_t n_kv, const Buf *kv_buf, const SynTensorList *tl) {
    Buf hdr = {0};
    buf_put(&hdr, "GGUF", 4u);
    buf_u32(&hdr, 3u);
    buf_u64(&hdr, (uint64_t)tl->len);
    buf_u64(&hdr, n_kv);
    buf_put(&hdr, kv_buf->data, kv_buf->len);
    uint64_t off = 0u;
    for (size_t i = 0; i < tl->len; i++) {
        const SynTensor *t = &tl->items[i];
        buf_str(&hdr, t->name);
        buf_u32(&hdr, t->ndims);
        for (uint32_t d = 0; d < t->ndims; d++) buf_u64(&hdr, t->dims[d]);
        buf_u32(&hdr, 0u); /* F32 */
        buf_u64(&hdr, off);
        size_t nb = t->ne * sizeof(float);
        off += (uint64_t)((nb + 31u) & ~(size_t)31u);
    }
    buf_align32(&hdr);
    FILE *fp = fopen(path, "wb");
    CHECK(fp != NULL, "fopen %s", path);
    CHECK(fwrite(hdr.data, 1u, hdr.len, fp) == hdr.len, "write hdr");
    uint8_t pad[32] = {0};
    for (size_t i = 0; i < tl->len; i++) {
        const SynTensor *t = &tl->items[i];
        size_t nb = t->ne * sizeof(float);
        CHECK(fwrite(t->f32, 1u, nb, fp) == nb, "write tensor");
        size_t rem = nb & 31u;
        if (rem) CHECK(fwrite(pad, 1u, 32u - rem, fp) == 32u - rem, "write pad");
    }
    fclose(fp);
    free(hdr.data);
}

static void build_syn_mmproj_file(const char *path, int pdim, float weight_fill) {
    const int H = 32, FF = 64, nh = 4, nl = 2, ps = 14, vm_ff = 64;
    const float mean3[3] = { 0.5f, 0.5f, 0.5f };
    const float std3[3]  = { 0.5f, 0.5f, 0.5f };
    const int32_t wa[1]  = { 0 };

    Buf kv = {0};
    uint64_t n_kv = 0u;
    kv_str(&kv, "general.architecture", "clip"); n_kv++;
    kv_bool(&kv, "clip.has_vision_encoder", true); n_kv++;
    kv_str(&kv, "clip.projector_type", "minicpmv4_7"); n_kv++;
    kv_bool(&kv, "clip.use_gelu", true); n_kv++;
    kv_u32(&kv, "clip.vision.image_size", 448u); n_kv++;
    kv_u32(&kv, "clip.vision.patch_size", (uint32_t)ps); n_kv++;
    kv_u32(&kv, "clip.vision.embedding_length", (uint32_t)H); n_kv++;
    kv_u32(&kv, "clip.vision.feed_forward_length", (uint32_t)FF); n_kv++;
    kv_u32(&kv, "clip.vision.projection_dim", (uint32_t)pdim); n_kv++;
    kv_u32(&kv, "clip.vision.block_count", (uint32_t)nl); n_kv++;
    kv_u32(&kv, "clip.vision.attention.head_count", (uint32_t)nh); n_kv++;
    kv_f32(&kv, "clip.vision.attention.layer_norm_epsilon", 1e-6f); n_kv++;
    kv_u32(&kv, "clip.vision.projector.scale_factor", 4u); n_kv++;
    kv_u32(&kv, "clip.vision.max_slice_nums", 9u); n_kv++;
    kv_i32_arr(&kv, "clip.vision.wa_layer_indexes", wa, 1u); n_kv++;
    kv_f32_arr(&kv, "clip.vision.image_mean", mean3, 3u); n_kv++;
    kv_f32_arr(&kv, "clip.vision.image_std", std3, 3u); n_kv++;

    SynTensorList tl = {0};
    stl_add(&tl, "v.patch_embd.weight", 4, ps, ps, 3, H, weight_fill);
    stl_add(&tl, "v.patch_embd.bias", 1, H, 0, 0, 0, 0.0f);
    stl_add(&tl, "v.position_embd.weight", 2, H, 16, 0, 0, 0.0f);
    for (int l = 0; l < nl; l++) {
        char nm[96];
        snprintf(nm, sizeof(nm), "v.blk.%d.ln1.weight", l);      stl_add(&tl, nm, 1, H, 0, 0, 0, 1.0f);
        snprintf(nm, sizeof(nm), "v.blk.%d.ln1.bias", l);        stl_add(&tl, nm, 1, H, 0, 0, 0, 0.0f);
        snprintf(nm, sizeof(nm), "v.blk.%d.ln2.weight", l);      stl_add(&tl, nm, 1, H, 0, 0, 0, 1.0f);
        snprintf(nm, sizeof(nm), "v.blk.%d.ln2.bias", l);        stl_add(&tl, nm, 1, H, 0, 0, 0, 0.0f);
        snprintf(nm, sizeof(nm), "v.blk.%d.attn_q.weight", l);   stl_add(&tl, nm, 2, H, H, 0, 0, weight_fill);
        snprintf(nm, sizeof(nm), "v.blk.%d.attn_k.weight", l);   stl_add(&tl, nm, 2, H, H, 0, 0, weight_fill);
        snprintf(nm, sizeof(nm), "v.blk.%d.attn_v.weight", l);   stl_add(&tl, nm, 2, H, H, 0, 0, weight_fill);
        snprintf(nm, sizeof(nm), "v.blk.%d.attn_out.weight", l); stl_add(&tl, nm, 2, H, H, 0, 0, weight_fill);
        snprintf(nm, sizeof(nm), "v.blk.%d.ffn_up.weight", l);   stl_add(&tl, nm, 2, H, FF, 0, 0, weight_fill);
        snprintf(nm, sizeof(nm), "v.blk.%d.ffn_down.weight", l); stl_add(&tl, nm, 2, FF, H, 0, 0, weight_fill);
    }
    stl_add(&tl, "v.post_ln.weight", 1, H, 0, 0, 0, 1.0f);
    stl_add(&tl, "v.post_ln.bias", 1, H, 0, 0, 0, 0.0f);
    stl_add(&tl, "v.vit_merger.ln1.weight", 1, H, 0, 0, 0, 1.0f);
    stl_add(&tl, "v.vit_merger.ln1.bias", 1, H, 0, 0, 0, 0.0f);
    stl_add(&tl, "v.vit_merger.attn_q.weight", 2, H, H, 0, 0, weight_fill);
    stl_add(&tl, "v.vit_merger.attn_k.weight", 2, H, H, 0, 0, weight_fill);
    stl_add(&tl, "v.vit_merger.attn_v.weight", 2, H, H, 0, 0, weight_fill);
    stl_add(&tl, "v.vit_merger.attn_out.weight", 2, H, H, 0, 0, weight_fill);
    stl_add(&tl, "v.vit_merger.ds_ln.weight", 1, 4 * H, 0, 0, 0, 1.0f);
    stl_add(&tl, "v.vit_merger.ds_ln.bias", 1, 4 * H, 0, 0, 0, 0.0f);
    stl_add(&tl, "v.vit_merger.ds_ffn_up.weight", 2, 4 * H, vm_ff, 0, 0, weight_fill);
    stl_add(&tl, "v.vit_merger.ds_ffn_up.bias", 1, vm_ff, 0, 0, 0, 0.0f);
    stl_add(&tl, "v.vit_merger.ds_ffn_down.weight", 2, vm_ff, H, 0, 0, weight_fill);
    stl_add(&tl, "v.vit_merger.ds_ffn_down.bias", 1, H, 0, 0, 0, 0.0f);
    stl_add(&tl, "mm.input_norm.weight", 1, 4 * H, 0, 0, 0, 1.0f);
    stl_add(&tl, "mm.input_norm.bias", 1, 4 * H, 0, 0, 0, 0.0f);
    stl_add(&tl, "mm.up.weight", 2, 4 * H, 4 * H, 0, 0, weight_fill);
    stl_add(&tl, "mm.down.weight", 2, 4 * H, pdim, 0, 0, weight_fill);

    write_gguf_file(path, n_kv, &kv, &tl);
    free(kv.data);
    stl_free(&tl);
}

static void build_syn_minicpm_tok_gguf(const char *path, int H) {
    static const char *const vocab[] = {
        "<|im_start|>",   /* 0 */
        "u",              /* 1 */
        "Ċ",              /* 2 = '\n' */
        "<image_id>",     /* 3 */
        "0",              /* 4 */
        "1",              /* 5 */
        "</image_id>",    /* 6 */
        "<image>",        /* 7 */
        "<|image_pad|>",  /* 8 */
        "</image>",       /* 9 */
        "<slice>",        /* 10 */
        "</slice>",       /* 11 */
        "<|video_pad|>",  /* 12 */
        "A",              /* 13 */
        "B",              /* 14 */
        "a",              /* 15 */
        "<|im_end|>",     /* 16 */
        "<think>",        /* 17 */
        "</think>",       /* 18 */
        "Q",              /* 19 */
        "?",              /* 20 */
    };
    static const int32_t ttypes[] = {
        3, 1, 1, 3, 1, 1, 3, 3, 3, 3, 3, 3, 3,
        1, 1, 1, 3, 3, 3, 1, 1
    };
    const size_t V = sizeof(vocab) / sizeof(vocab[0]);

    Buf kv = {0};
    uint64_t n_kv = 0u;
    kv_str(&kv, "general.architecture", "qwen35"); n_kv++;
    kv_str(&kv, "tokenizer.ggml.model", "gpt2"); n_kv++;
    kv_str_arr(&kv, "tokenizer.ggml.tokens", vocab, V); n_kv++;
    kv_i32_arr(&kv, "tokenizer.ggml.token_type", ttypes, V); n_kv++;
    kv_u32(&kv, "tokenizer.ggml.eos_token_id", 16u); n_kv++;

    SynTensorList tl = {0};
    stl_add(&tl, "token_embd.weight", 2, (uint64_t)H, (uint64_t)V, 0, 0, 0.0f);
    for (size_t r = 0; r < V; r++) {
        for (int j = 0; j < H; j++) {
            tl.items[0].f32[r * (size_t)H + (size_t)j] =
                0.05f * sinf((float)(r * 7u + (size_t)j) * 0.21f);
        }
    }
    write_gguf_file(path, n_kv, &kv, &tl);
    free(kv.data);
    stl_free(&tl);
}

static char *make_png_data_url(int w, int h, uint8_t r0, uint8_t g0, uint8_t b0,
                               bool flip_one_pixel, bool append_trailing_byte) {
    uint8_t *rgb = (uint8_t *)malloc((size_t)w * (size_t)h * 3u);
    CHECK(rgb != NULL, "alloc rgb");
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            size_t p = ((size_t)y * (size_t)w + (size_t)x) * 3u;
            rgb[p + 0] = (uint8_t)((r0 + x * 3 + y) & 0xFF);
            rgb[p + 1] = (uint8_t)((g0 + y * 5) & 0xFF);
            rgb[p + 2] = (uint8_t)((b0 + x + y) & 0xFF);
        }
    }
    if (flip_one_pixel) rgb[0] ^= 1u;

    uint8_t *png = NULL;
    size_t png_len = 0u;
    CHECK(tripi_png_encode_mem(rgb, w, h, 3, &png, &png_len) == 0 && png && png_len > 8u,
          "tripi_png_encode_mem");
    free(rgb);
    if (append_trailing_byte) {
        uint8_t *png2 = (uint8_t *)realloc(png, png_len + 1u);
        CHECK(png2 != NULL, "realloc png");
        png2[png_len] = 0x5Au;
        png = png2;
        png_len += 1u;
    }
    size_t b64_len = 0u;
    char *b64 = tripi_base64_encode(png, png_len, &b64_len);
    free(png);
    CHECK(b64 != NULL && b64_len > 0u, "base64_encode");
    const char *pfx = "data:image/png;base64,";
    size_t pfx_len = strlen(pfx);
    char *url = (char *)malloc(pfx_len + b64_len + 1u);
    CHECK(url != NULL, "alloc data url");
    memcpy(url, pfx, pfx_len);
    memcpy(url + pfx_len, b64, b64_len + 1u);
    free(b64);
    return url;
}

static TriPiJson *parse_json_strict(const char *s) {
    char err[192] = {0};
    TriPiJson *j = tripi_json_parse_ex(s, strlen(s), TRIPI_JSON_PARSE_STRICT, err, sizeof(err));
    CHECK(j != NULL, "json parse failed: %s", err);
    return j;
}

/* ============================================================================
 * Suite 1: MHSP v3 (272 B) Codec & Fail-Closed Validation Matrix
 * ============================================================================ */
static void wr_u16_le(uint8_t *p, uint16_t v) { p[0] = (uint8_t)(v & 0xFFu); p[1] = (uint8_t)(v >> 8); }
static void wr_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu); p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu); p[3] = (uint8_t)(v >> 24);
}
static void wr_i32_le(uint8_t *p, int32_t v) { wr_u32_le(p, (uint32_t)v); }

static void test_suite_1_mhsp_v3_codec_and_negatives(void) {
    TestBag bag = {0};
    TriPiRuntime *rt = mk_runtime(2u);
    TriPiV4Moe *m = build_minicpm_hybrid_moe(&bag, rt, 0x31001ULL, TRIPI_KV_Q8_0, 128, NULL);

    const int32_t toks[12] = { 0, 1, 2, 3, 4, 6, 7, 8, 8, 9, 2, 13 };
    float embeds[12 * 64];
    for (int i = 0; i < 12 * 64; i++) embeds[i] = 0.05f * sinf((float)i * 0.11f);
    int32_t mpos[3 * 12];
    for (int i = 0; i < 12; i++) {
        mpos[i]      = (i < 6) ? i : 6;
        mpos[12 + i] = (i < 6) ? i : 6 + (i - 6);
        mpos[24 + i] = (i < 6) ? i : 6;
    }
    const int32_t sec[3] = { 11, 11, 10 };
    CHECK(tripi_v4_moe_set_mrope(m, mpos, 12, -4, sec) == 0, "set_mrope");
    tripi_v4_moe_reset_kv(m);
    (void)tripi_v4_moe_prefill_embeds(m, toks, embeds, 12, 0, NULL, 0);

    uint8_t mfp[32], tfp[32], afp[32], psha[32], mdig[32];
    memset(mfp, 0x11, 32u); memset(tfp, 0x22, 32u); memset(afp, 0x00, 32u);
    memset(mdig, 0xAB, 32u);
    tripi_hybrid_prefix_token_sha256(toks, 12u, psha);

    /* v1/v2 MUST fail closed on BOTH size_ex and serialize_ex when multimodal embeds/M-RoPE are active! */
    char err[256] = {0};
    {
        size_t sz1 = tripi_v4_moe_mhsp_size_ex(m, 12, TRIPI_HYBRID_RECURRENT_FP32);
        CHECK(sz1 == 0u, "v1/v2 size_ex MUST return 0 on multimodal/M-RoPE state (got %zu)", sz1);
        uint8_t b1[4096];
        size_t w1 = 0u;
        CHECK(tripi_v4_moe_mhsp_serialize_ex(m, 12, TRIPI_HYBRID_RECURRENT_FP32,
                                             mfp, tfp, afp, psha, b1, sizeof(b1), &w1, err, sizeof(err)) != 0,
              "v1/v2 MUST reject multimodal embeds");
    }

    TriPiHybridMmMeta mm;
    memset(&mm, 0, sizeof(mm));
    mm.present        = true;
    mm.mrope_delta    = -4;
    mm.mrope_sec[0]   = 11u; mm.mrope_sec[1] = 11u; mm.mrope_sec[2] = 10u;
    mm.mm_flags       = (uint8_t)(TRIPI_HYBRID_MM_FLAG_HAS_MEDIA | TRIPI_HYBRID_MM_FLAG_HAS_CANVAS_MROPE);
    mm.next_image_idx = 1u;
    memcpy(mm.media_digest, mdig, 32u);

    const TriPiHybridRecurrentQuant rqs[3] = {
        TRIPI_HYBRID_RECURRENT_FP32,
        TRIPI_HYBRID_RECURRENT_INT8_G32,
        TRIPI_HYBRID_RECURRENT_BF16
    };
    uint8_t *saved_v3 = NULL;
    size_t   saved_len = 0u;

    for (int qi = 0; qi < 3; qi++) {
        size_t need = tripi_v4_moe_mhsp_size_v3(m, 12, rqs[qi], &mm);
        CHECK(need > TRIPI_HYBRID_MHSP_V3_HEADER_BYTES, "v3 need=%zu", need);
        uint8_t *page = (uint8_t *)bag_calloc(&bag, need);
        size_t written = 0u;
        err[0] = '\0';
        CHECK(tripi_v4_moe_mhsp_serialize_v3(m, 12, rqs[qi], &mm, mfp, tfp, afp, psha,
                                             page, need, &written, err, sizeof(err)) == 0 &&
              written == need, "serialize_v3 rq=%d: %s", (int)rqs[qi], err);

        /* Verify envelope parse returns version=3, header_bytes=272, exact mm_meta */
        TriPiHybridEnvelope env;
        memset(&env, 0, sizeof(env));
        CHECK(tripi_hybrid_envelope_parse(page, written, &env, err, sizeof(err)) == TRIPI_HYBRID_OK,
              "envelope_parse v3 rq=%d: %s", (int)rqs[qi], err);
        CHECK(env.version == TRIPI_HYBRID_VERSION_V3 &&
              env.header_bytes == TRIPI_HYBRID_MHSP_V3_HEADER_BYTES &&
              env.mm_meta.present &&
              env.mm_meta.mrope_delta == -4 &&
              env.mm_meta.mrope_sec[0] == 11u &&
              env.mm_meta.mrope_sec[1] == 11u &&
              env.mm_meta.mrope_sec[2] == 10u &&
              env.mm_meta.mm_flags == mm.mm_flags &&
              env.mm_meta.next_image_idx == 1u &&
              memcmp(env.mm_meta.media_digest, mdig, 32u) == 0,
              "v3 envelope fields mismatch");

        /* Verify O(n_pos) tok_hist extraction + cryptographic SHA-256 verification */
        int32_t out_ids[16];
        uint32_t out_n = 0u;
        CHECK(tripi_q4_mhsp_read_tok_hist(page, written, out_ids, 16u, &out_n, err, sizeof(err)) == 0 &&
              out_n == 12u && memcmp(out_ids, toks, sizeof(toks)) == 0,
              "read_tok_hist rq=%d: %s", (int)rqs[qi], err);

        /* Validate against TriPiV4Moe */
        CHECK(tripi_v4_moe_mhsp_validate(m, page, written, mfp, tfp, afp, err, sizeof(err)) == 0,
              "v4_moe_mhsp_validate v3 rq=%d: %s", (int)rqs[qi], err);

        if (qi == 0) { saved_v3 = page; saved_len = written; }
    }

    /* Fail-closed negative matrix on cloned v3 page */
    uint8_t *mut = (uint8_t *)malloc(saved_len);
    CHECK(mut != NULL, "alloc mut");
    TriPiHybridEnvelope env;

    /* (a) v3 with header_bytes = 228 -> reject */
    memcpy(mut, saved_v3, saved_len);
    wr_u32_le(mut + 8u, TRIPI_Q4_MHSP_HEADER_BYTES);
    CHECK(tripi_hybrid_envelope_parse(mut, saved_len, &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_INVALID,
          "v3 header_bytes=228 rejected");

    /* (b) CHSP with version = 3 -> reject */
    memcpy(mut, saved_v3, saved_len);
    memcpy(mut, "CHSP", 4u);
    CHECK(tripi_hybrid_envelope_parse(mut, saved_len, &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_INVALID,
          "CHSP v3 rejected");

    /* (c) Unknown reserved mm_flags bit (0x04) -> reject */
    memcpy(mut, saved_v3, saved_len);
    mut[228u + 10u] = 0x07u;
    CHECK(tripi_hybrid_envelope_parse(mut, saved_len, &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_INVALID,
          "unknown mm_flags rejected");

    /* (d) HAS_MEDIA with next_image_idx == 0 or 17 -> reject */
    memcpy(mut, saved_v3, saved_len);
    mut[228u + 11u] = 0u;
    CHECK(tripi_hybrid_envelope_parse(mut, saved_len, &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_INVALID,
          "HAS_MEDIA next_image_idx=0 rejected");
    mut[228u + 11u] = 17u;
    CHECK(tripi_hybrid_envelope_parse(mut, saved_len, &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_INVALID,
          "HAS_MEDIA next_image_idx=17 rejected");

    /* (e) HAS_MEDIA with all-zero media_digest -> reject */
    memcpy(mut, saved_v3, saved_len);
    memset(mut + 228u + 12u, 0, 32u);
    CHECK(tripi_hybrid_envelope_parse(mut, saved_len, &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_INVALID,
          "HAS_MEDIA all-zero digest rejected");

    /* (f) !HAS_MEDIA with non-zero next_image_idx or non-zero digest -> reject */
    memcpy(mut, saved_v3, saved_len);
    mut[228u + 10u] = TRIPI_HYBRID_MM_FLAG_HAS_CANVAS_MROPE;
    CHECK(tripi_hybrid_envelope_parse(mut, saved_len, &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_INVALID,
          "!HAS_MEDIA nonzero next_image_idx rejected");
    mut[228u + 11u] = 0u;
    CHECK(tripi_hybrid_envelope_parse(mut, saved_len, &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_INVALID,
          "!HAS_MEDIA nonzero digest rejected");

    /* (g) Out-of-bounds mrope_delta (< -n_pos or > tmax) -> reject */
    memcpy(mut, saved_v3, saved_len);
    wr_i32_le(mut + 228u, -13);
    CHECK(tripi_hybrid_envelope_parse(mut, saved_len, &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_INVALID,
          "mrope_delta < -n_pos rejected");
    wr_i32_le(mut + 228u, 129);
    CHECK(tripi_hybrid_envelope_parse(mut, saved_len, &env, err, sizeof(err)) == TRIPI_HYBRID_ERR_INVALID,
          "mrope_delta > tmax rejected");

    /* (h) mrope_sec mismatch against TriPiV4Moe default_mrope_sec [11,11,10] -> reject */
    memcpy(mut, saved_v3, saved_len);
    wr_u16_le(mut + 228u + 4u, 8u);
    wr_u16_le(mut + 228u + 6u, 8u);
    wr_u16_le(mut + 228u + 8u, 8u);
    /* Recompute payload CRC/SHA not needed for header fail; header still parses, model validator rejects! */
    CHECK(tripi_hybrid_envelope_parse(mut, saved_len, &env, err, sizeof(err)) == TRIPI_HYBRID_OK,
          "alternate mrope_sec envelope parses");
    CHECK(tripi_v4_moe_mhsp_validate(m, mut, saved_len, mfp, tfp, afp, err, sizeof(err)) != 0,
          "v4_moe rejects mismatched mrope_sec [8,8,8]");

    /* (i) Qwen4-mode check_mrope_sec=1 with expected_mrope_sec={0,0,0} rejects HAS_CANVAS_MROPE */
    {
        TriPiQ4MhspExpect qexp;
        memset(&qexp, 0, sizeof(qexp));
        qexp.geom.hidden = 64u; qexp.geom.n_layers = 2u; qexp.geom.n_qsa = 1u; qexp.geom.n_gdn = 1u;
        qexp.geom.n_kv_heads = 2u; qexp.geom.head_dim = 64u; qexp.geom.hc = 1u;
        qexp.geom.gdn_nk = 2u; qexp.geom.gdn_nv = 4u; qexp.geom.gdn_dk = 16u; qexp.geom.gdn_dv = 16u;
        qexp.geom.gdn_dconv = 4u; qexp.geom.ple_conv_k = 1u; qexp.geom.vocab = 32u;
        qexp.geom.kv_type = TRIPI_Q4_MHSP_KV_TYPE_Q8_0;
        qexp.tmax = 128u;
        qexp.check_mrope_sec = 1;
        memcpy(qexp.model_fingerprint, mfp, 32u);
        memcpy(qexp.tokenizer_fingerprint, tfp, 32u);
        memcpy(qexp.adapter_fingerprint, afp, 32u);
        CHECK(tripi_q4_mhsp_validate(saved_v3, saved_len, &qexp, err, sizeof(err)) != 0,
              "Qwen4-mode check_mrope_sec rejects HAS_CANVAS_MROPE v3");
    }

    /* (j) Missing required layer presence in v3 (dynamic offset 272!) -> MUST fail closed! */
    {
        /* Craft a valid-CRC v3 page with layer 0 presence = 0 (missing CONV|GDN) */
        TriPiQ4MhspLayer bad_l[2];
        memset(bad_l, 0, sizeof(bad_l));
        bad_l[0].layer_id = 0u; bad_l[0].layer_type = TRIPI_Q4_MHSP_LAYER_TYPE_GDN; bad_l[0].pool_stride = 1u;
        bad_l[0].presence = 0u; /* MISSING! */
        bad_l[1].layer_id = 1u; bad_l[1].layer_type = TRIPI_Q4_MHSP_LAYER_TYPE_QSA; bad_l[1].pool_stride = 1u;
        bad_l[1].presence = TRIPI_Q4_MHSP_PRESENCE_KV;
        /* Q8_0 KV bytes per pos = n_kv_heads * (head_dim/32) * 34 = 2 * 2 * 34 = 136 -> 12 * 136 = 1632 */
        uint8_t zkv[12 * 136];
        memset(zkv, 0, sizeof(zkv));
        bad_l[1].k_bytes = zkv;
        bad_l[1].v_bytes = zkv;
        float zple = 0.0f, znextn[64] = {0};
        TriPiQ4MhspView bv;
        memset(&bv, 0, sizeof(bv));
        bv.geom.hidden = 64u; bv.geom.n_layers = 2u; bv.geom.n_qsa = 1u; bv.geom.n_gdn = 1u;
        bv.geom.n_kv_heads = 2u; bv.geom.head_dim = 64u; bv.geom.hc = 1u;
        bv.geom.gdn_nk = 2u; bv.geom.gdn_nv = 4u; bv.geom.gdn_dk = 16u; bv.geom.gdn_dv = 16u;
        bv.geom.gdn_dconv = 4u; bv.geom.ple_conv_k = 1u; bv.geom.vocab = 32u;
        bv.geom.kv_type = TRIPI_Q4_MHSP_KV_TYPE_Q8_0;
        bv.n_pos = 12u; bv.tmax = 128u; bv.mtp_pos = 12u; bv.kv_cap = 128u; bv.n_rows = 2u;
        bv.layers = bad_l; bv.ple_conv = &zple; bv.tok_hist = (int32_t *)toks; bv.last_h_nextn = znextn;
        bv.mm_ext = mm;
        memcpy(bv.model_fingerprint, mfp, 32u);
        memcpy(bv.tokenizer_fingerprint, tfp, 32u);
        memcpy(bv.adapter_fingerprint, afp, 32u);
        memcpy(bv.prefix_token_sha256, psha, 32u);
        size_t bsz = tripi_q4_mhsp_size_ex(&bv, TRIPI_HYBRID_RECURRENT_FP32, NULL, 0u);
        CHECK(bsz > TRIPI_HYBRID_MHSP_V3_HEADER_BYTES, "bad presence v3 size=%zu", bsz);
        uint8_t *bbuf = (uint8_t *)bag_calloc(&bag, bsz);
        size_t bw = 0u;
        CHECK(tripi_q4_mhsp_serialize_ex(&bv, TRIPI_HYBRID_RECURRENT_FP32, bbuf, bsz, &bw, err, sizeof(err)) == 0,
              "serialize bad presence v3: %s", err);
        CHECK(tripi_v4_moe_mhsp_validate(m, bbuf, bw, mfp, tfp, afp, err, sizeof(err)) != 0,
              "v4_moe_mhsp_validate rejects missing GDN presence in v3 (dynamic header_bytes=272)");
    }

    /* (k) Corrupted prefix_token_sha256 (offset 120) fails read_tok_hist SHA-256 check */
    memcpy(mut, saved_v3, saved_len);
    mut[120u] ^= 0x01u; /* flip byte inside prefix_token_sha256 [120..152) */
    {
        int32_t out_ids[16];
        uint32_t out_n = 0u;
        CHECK(tripi_q4_mhsp_read_tok_hist(mut, saved_len, out_ids, 16u, &out_n, err, sizeof(err)) != 0,
              "read_tok_hist rejects corrupted prefix_token_sha256");
    }

    /* (l) P2-2: Pure-text TriPiV4Moe (without set_default_mrope_sec) MUST reject HAS_CANVAS_MROPE v3,
     *     and pure-text prefill followed by set_mrope without re-prefilling MUST NOT forge v3! */
    {
        TriPiV4Moe *m_text = build_minicpm_hybrid_moe(&bag, rt, 0x31002ULL, TRIPI_KV_Q8_0, 128, NULL);
        /* Build a fresh non-M-RoPE handle directly without calling set_default_mrope_sec:
         * verify provenance forgery check on m first: prefill pure text, then attach M-RoPE -> MUST reject! */
        tripi_v4_moe_clear_mrope(m_text);
        tripi_v4_moe_reset_kv(m_text);
        (void)tripi_v4_moe_prefill(m_text, toks, 12, 0, NULL, 0);
        CHECK(tripi_v4_moe_set_mrope(m_text, mpos, 12, -4, sec) == 0, "attach mrope after pure-text prefill");
        CHECK(tripi_v4_moe_mhsp_size_v3(m_text, 12, TRIPI_HYBRID_RECURRENT_FP32, &mm) == 0u,
              "forged M-RoPE after pure-text prefill MUST fail closed on size_v3");
        uint8_t fbuf[4096];
        size_t fw = 0u;
        CHECK(tripi_v4_moe_mhsp_serialize_v3(m_text, 12, TRIPI_HYBRID_RECURRENT_FP32, &mm,
                                             mfp, tfp, afp, psha, fbuf, sizeof(fbuf), &fw, err, sizeof(err)) != 0,
              "forged M-RoPE after pure-text prefill MUST fail closed on serialize_v3");
        /* Also prefill pure text WITH active M-RoPE (no embeds): HAS_MEDIA MUST fail closed! */
        tripi_v4_moe_reset_kv(m_text);
        CHECK(tripi_v4_moe_set_mrope(m_text, mpos, 12, -4, sec) == 0, "set_mrope before pure-text prefill");
        (void)tripi_v4_moe_prefill(m_text, toks, 12, 0, NULL, 0);
        CHECK(tripi_v4_moe_mhsp_size_v3(m_text, 12, TRIPI_HYBRID_RECURRENT_FP32, &mm) == 0u,
              "HAS_MEDIA without multimodal embeds MUST fail closed on size_v3");
        tripi_v4_moe_destroy(m_text);

        /* Non-M-RoPE TriPiV4Moe (has_default_mrope_sec == 0) MUST reject HAS_CANVAS_MROPE v3 */
        uint64_t trng = 0x31003ULL;
        TriPiV4MoeLayer *tl = (TriPiV4MoeLayer *)bag_calloc(&bag, 2u * sizeof(*tl));
        const int gdn_c = 2 * 2 * 16 + 4 * 16, gdn_z = 4 * 16;
        for (int l = 0; l < 2; l++) {
            tl[l].attn_norm = mk_ones(&bag, 64u, 1.0f);
            tl[l].ffn_norm  = mk_ones(&bag, 64u, 1.0f);
            tl[l].use_rope = 1; tl[l].is_dense_ffn = 1; tl[l].ff_exp = 128;
            if (l == 0) {
                tl[l].is_conv = 2;
                tl[l].wq = mk_q8_0(&bag, &trng, gdn_c, 64, 0.08f); tl[l].tq = GGML_T_Q8_0;
                tl[l].wk = mk_q8_0(&bag, &trng, gdn_z, 64, 0.08f); tl[l].tk = GGML_T_Q8_0;
                tl[l].wo = mk_q8_0(&bag, &trng, 64, gdn_z, 0.08f); tl[l].to = GGML_T_Q8_0;
                tl[l].conv_w = mk_f32(&bag, &trng, (size_t)gdn_c * 4u, 0.15f);
                tl[l].ssm_alpha_w = (const uint8_t *)mk_f32(&bag, &trng, 4u * 64u, 0.08f);
                tl[l].ssm_beta_w  = (const uint8_t *)mk_f32(&bag, &trng, 4u * 64u, 0.08f);
                tl[l].t_alpha = GGML_T_F32; tl[l].t_beta = GGML_T_F32;
                tl[l].ssm_a = mk_ones(&bag, 4u, -0.25f);
                tl[l].ssm_dt_bias = mk_f32(&bag, &trng, 4u, 0.2f);
                tl[l].ssm_norm = mk_ones(&bag, 16u, 1.0f);
            } else {
                tl[l].is_conv = 0;
                tl[l].wq = mk_q8_0(&bag, &trng, 2 * 4 * 64, 64, 0.08f); tl[l].tq = GGML_T_Q8_0;
                tl[l].wk = mk_q8_0(&bag, &trng, 2 * 64, 64, 0.08f);     tl[l].tk = GGML_T_Q8_0;
                tl[l].wv = mk_q8_0(&bag, &trng, 2 * 64, 64, 0.08f);     tl[l].tv = GGML_T_Q8_0;
                tl[l].wo = mk_q8_0(&bag, &trng, 64, 4 * 64, 0.08f);     tl[l].to = GGML_T_Q8_0;
                tl[l].q_norm = mk_ones(&bag, 64u, 1.0f);
                tl[l].k_norm = mk_ones(&bag, 64u, 1.0f);
            }
            tl[l].wgate_exps = mk_q8_0(&bag, &trng, 128, 64, 0.08f); tl[l].tgate = GGML_T_Q8_0;
            tl[l].wup_exps   = mk_q8_0(&bag, &trng, 128, 64, 0.08f); tl[l].tup   = GGML_T_Q8_0;
            tl[l].wdown_exps = mk_q8_0(&bag, &trng, 64, 128, 0.08f); tl[l].tdown = GGML_T_Q8_0;
        }
        TriPiV4MoeSpec tsp;
        memset(&tsp, 0, sizeof(tsp));
        tsp.nl = 2; tsp.H = 64; tsp.NH = 4; tsp.NKV = 2; tsp.HD = 64;
        tsp.FF = 128; tsp.vocab = 32; tsp.tmax = 128;
        tsp.rope_type = 1; tsp.rope_dim = 64; tsp.attn_q_gated = 1;
        tsp.gdn_nk = 2; tsp.gdn_nv = 4; tsp.gdn_dk = 16; tsp.gdn_dv = 16; tsp.gdn_dconv = 4;
        tsp.eps = 1e-5f; tsp.rope_theta = 10000.0f;
        tsp.tok_embd = mk_q8_0(&bag, &trng, 32, 64, 0.25f); tsp.tok_embd_type = GGML_T_Q8_0;
        tsp.out_norm = mk_ones(&bag, 64u, 1.0f);
        tsp.output_w = mk_q8_0(&bag, &trng, 32, 64, 0.15f); tsp.output_type = GGML_T_Q8_0;
        tsp.layers   = tl;
        TriPiV4Moe *m_nomrope = NULL;
        CHECK(tripi_v4_moe_create_kv(rt, &tsp, TRIPI_KV_Q8_0, 0, 0, &m_nomrope) == 0 && m_nomrope != NULL,
              "create non-M-RoPE v4_moe");
        CHECK(tripi_v4_moe_mhsp_validate(m_nomrope, saved_v3, saved_len, mfp, tfp, afp, err, sizeof(err)) != 0,
              "non-M-RoPE TriPiV4Moe MUST reject HAS_CANVAS_MROPE v3 page");
        tripi_v4_moe_destroy(m_nomrope);
    }

    free(mut);
    tripi_v4_moe_destroy(m);
    tripi_runtime_destroy(rt);
    bag_free(&bag);
    printf("  [PASS] Suite 1: MHSP v3 (272 B) codec, tok_hist SHA-256 & 14 fail-closed negative checks\n");
}

/* ============================================================================
 * Suite 2 & 3: Arm D MHSP v3 Parity + Delta-Only M-RoPE + DSpark + Arm C Slot
 * ============================================================================ */
static void test_suite_2_3_arm_d_and_arm_c_parity(void) {
    const int n_pre = 24;
    const int n_suf = 6;
    const int n_tot = n_pre + n_suf;
    const int32_t delta = -14;
    const int32_t sec[3] = { 11, 11, 10 };

    int32_t full_ids[30];
    for (int i = 0; i < n_tot; i++) full_ids[i] = (i * 5 + 3) % 32;

    int32_t full_mpos[3 * 30];
    for (int i = 0; i < n_pre; i++) {
        if (i < 4) {
            full_mpos[i] = full_mpos[n_tot + i] = full_mpos[2 * n_tot + i] = i;
        } else if (i < 20) {
            int g = i - 4;
            full_mpos[i]             = 4;
            full_mpos[n_tot + i]     = 4 + (g / 4);
            full_mpos[2 * n_tot + i] = 4 + (g % 4);
        } else {
            full_mpos[i] = full_mpos[n_tot + i] = full_mpos[2 * n_tot + i] = 4;
        }
    }
    /* Text suffix at [24..30) has 1D logical pos = i + delta = 10..15 */
    for (int i = n_pre; i < n_tot; i++) {
        int lp = i + delta;
        full_mpos[i] = full_mpos[n_tot + i] = full_mpos[2 * n_tot + i] = lp;
    }

    /* Prefix-only mrope_pos [3, 24] */
    int32_t pre_mpos[3 * 24];
    for (int d = 0; d < 3; d++) {
        memcpy(pre_mpos + d * n_pre, full_mpos + d * n_tot, (size_t)n_pre * sizeof(int32_t));
    }

    /* Test BOTH TRIPI_GDN_WY=0 (sequential bit-tight) and TRIPI_GDN_WY=1 (chunked WY),
     * setting TRIPI_GDN_WY strictly BEFORE creating runtime/model (TSan-safe, latches knob). */
    for (int wy = 0; wy <= 1; wy++) {
        setenv("TRIPI_GDN_WY", wy ? "1" : "0", 1);
        TestBag bag = {0};
        TriPiRuntime *rt = mk_runtime(2u);
        const uint8_t *tok_embd = NULL;
        TriPiV4Moe *m = build_minicpm_hybrid_moe(&bag, rt, 0x32001ULL, TRIPI_KV_F16, 128, &tok_embd);

        float full_emb[30 * 64];
        tripi_v4_dequant_rows_f32(rt, tok_embd, GGML_T_Q8_0, full_ids, n_tot, 64, full_emb);
        for (int i = 4; i < 20; i++) {
            for (int d = 0; d < 64; d++) {
                full_emb[i * 64 + d] = 0.2f * sinf((float)(i * 11 + d) * 0.13f);
            }
        }

        /* Cold Reference: full prefill [0..30) + 3 greedy decode steps */
        float h_ref[64], lg_ref[32];
        int32_t ref_dec[3] = { -1, -1, -1 };
        tripi_v4_moe_reset_kv(m);
        CHECK(tripi_v4_moe_set_mrope(m, full_mpos, n_tot, delta, sec) == 0, "cold set_mrope");
        int32_t ref_tok = tripi_v4_moe_prefill_embeds(m, full_ids, full_emb, n_tot, 0, h_ref, 1);
        tripi_v4_moe_logits(m, h_ref, lg_ref);
        CHECK(ref_tok == argmax_f32(lg_ref, 32), "cold argmax");
        int32_t cur = ref_tok;
        for (int s = 0; s < 3; s++) {
            float hs[64], lgs[32], bv = 0.0f;
            cur = tripi_v4_moe_step(m, cur, n_tot + s, hs, 0, 32, &bv);
            tripi_v4_moe_logits(m, hs, lgs);
            ref_dec[s] = cur;
        }
        tripi_v4_moe_clear_mrope(m);

        /* Capture Prefix [0..24) */
        tripi_v4_moe_reset_kv(m);
        CHECK(tripi_v4_moe_set_mrope(m, pre_mpos, n_pre, delta, sec) == 0, "pre set_mrope");
        (void)tripi_v4_moe_prefill_embeds(m, full_ids, full_emb, n_pre, 0, NULL, 0);

        /* Arm C: Save live multimodal prefix into Slot 0 -> Copy to Slot 1 -> Reset -> Load Slot 1 */
        CHECK(tripi_v4_moe_slot_save(m, 0, n_pre) == 0, "arm C slot_save");
        CHECK(tripi_v4_moe_slot_copy(m, 1, 0) == 0, "arm C slot_copy");
        CHECK(tripi_v4_moe_slot_reset(m, 0) == 0, "arm C slot_reset 0");

        /* Arm D: Serialize MHSP v3 across fp32, int8_g32, bf16 */
        uint8_t mfp[32], tfp[32], afp[32], psha[32], mdig[32];
        memset(mfp, 0x31, 32u); memset(tfp, 0x32, 32u); memset(afp, 0x00, 32u);
        memset(mdig, 0xCD, 32u);
        tripi_hybrid_prefix_token_sha256(full_ids, (uint32_t)n_pre, psha);

        TriPiHybridMmMeta mm;
        memset(&mm, 0, sizeof(mm));
        mm.present = true; mm.mrope_delta = delta;
        mm.mrope_sec[0] = 11u; mm.mrope_sec[1] = 11u; mm.mrope_sec[2] = 10u;
        mm.mm_flags = (uint8_t)(TRIPI_HYBRID_MM_FLAG_HAS_MEDIA | TRIPI_HYBRID_MM_FLAG_HAS_CANVAS_MROPE);
        mm.next_image_idx = 1u;
        memcpy(mm.media_digest, mdig, 32u);

        const TriPiHybridRecurrentQuant rqs[3] = {
            TRIPI_HYBRID_RECURRENT_FP32,
            TRIPI_HYBRID_RECURRENT_INT8_G32,
            TRIPI_HYBRID_RECURRENT_BF16
        };
        size_t szs[3] = {0, 0, 0};
        for (int qi = 0; qi < 3; qi++) {
            /* Re-capture cleanly before each serialize */
            tripi_v4_moe_clear_mrope(m);
            tripi_v4_moe_reset_kv(m);
            CHECK(tripi_v4_moe_set_mrope(m, pre_mpos, n_pre, delta, sec) == 0, "recap set_mrope");
            (void)tripi_v4_moe_prefill_embeds(m, full_ids, full_emb, n_pre, 0, NULL, 0);

            size_t need = tripi_v4_moe_mhsp_size_v3(m, n_pre, rqs[qi], &mm);
            szs[qi] = need;
            uint8_t *buf = (uint8_t *)bag_calloc(&bag, need);
            size_t written = 0u;
            char err[256] = {0};
            CHECK(tripi_v4_moe_mhsp_serialize_v3(m, n_pre, rqs[qi], &mm, mfp, tfp, afp, psha,
                                                 buf, need, &written, err, sizeof(err)) == 0 &&
                  written == need, "arm D serialize wy=%d rq=%d: %s", wy, (int)rqs[qi], err);

            /* Wipe ALL live state + M-RoPE, then restore ONLY via MHSP v3! */
            tripi_v4_moe_clear_mrope(m);
            tripi_v4_moe_reset_kv(m);
            int restored_pos = 0;
            CHECK(tripi_v4_moe_mhsp_restore(m, buf, written, mfp, tfp, afp, NULL, &restored_pos,
                                            err, sizeof(err)) == 0 &&
                  restored_pos == n_pre, "arm D restore wy=%d rq=%d: %s", wy, (int)rqs[qi], err);

            /* Text-only suffix prefill at pos0 = n_pre using restored mrope_delta = -14! */
            float h_res[64], lg_res[32];
            int32_t res_tok = tripi_v4_moe_prefill(m, full_ids + n_pre, n_suf, n_pre, h_res, 1);
            tripi_v4_moe_logits(m, h_res, lg_res);
            float diff = max_abs_diff(lg_res, lg_ref, 32u);
            float tol = (rqs[qi] == TRIPI_HYBRID_RECURRENT_FP32) ? (wy ? 5e-3f : 1e-4f) : 8e-2f;
            CHECK(diff < tol && res_tok == ref_tok,
                  "arm D wy=%d rq=%d diff=%g tok=(%d vs %d)", wy, (int)rqs[qi], diff, res_tok, ref_tok);

            /* Decode 3 steps and verify greedy parity on FP32 */
            int32_t cur_d = res_tok;
            for (int s = 0; s < 3; s++) {
                float hs[64], bv = 0.0f;
                cur_d = tripi_v4_moe_step(m, cur_d, n_tot + s, hs, 0, 32, &bv);
                if (rqs[qi] == TRIPI_HYBRID_RECURRENT_FP32) {
                    CHECK(cur_d == ref_dec[s], "arm D decode step %d mismatch (%d vs %d)", s, cur_d, ref_dec[s]);
                }
            }

            /* DSpark verify_batch under restored mrope_delta (only once for wy==0, fp32) */
            if (wy == 0 && qi == 0) {
                tripi_v4_moe_clear_mrope(m);
                tripi_v4_moe_reset_kv(m);
                CHECK(tripi_v4_moe_mhsp_restore(m, buf, written, mfp, tfp, afp, NULL, &restored_pos,
                                                err, sizeof(err)) == 0, "restore for dspark");
                (void)tripi_v4_moe_prefill(m, full_ids + n_pre, n_suf, n_pre, NULL, 0);
                int32_t draft[3] = { ref_tok, ref_dec[0], ref_dec[1] };
                int32_t ver_ids[3] = { -1, -1, -1 };
                float h_ver[3 * 64];
                tripi_v4_moe_verify_batch(m, draft, 3, n_tot, ver_ids, h_ver);
                float lg_v[32];
                tripi_v4_moe_logits(m, h_ver + 2 * 64, lg_v);
                CHECK(ver_ids[2] == ref_dec[2] && argmax_f32(lg_v, 32) == ref_dec[2],
                      "DSpark verify_batch parity under active mrope_delta (%d vs %d)", ver_ids[2], ref_dec[2]);
            }
        }
        CHECK(szs[1] < szs[0] && szs[2] < szs[0], "v3 quant shrinks size (%zu,%zu < %zu)", szs[1], szs[2], szs[0]);

        /* Arm C verification: wipe live state + M-RoPE -> slot_load(slot 1) -> suffix prefill -> exact parity! */
        tripi_v4_moe_clear_mrope(m);
        tripi_v4_moe_reset_kv(m);
        int loaded_pos = 0;
        CHECK(tripi_v4_moe_slot_load(m, 1, &loaded_pos) == 0 && loaded_pos == n_pre, "arm C slot_load");
        float h_c[64], lg_c[32];
        int32_t c_tok = tripi_v4_moe_prefill(m, full_ids + n_pre, n_suf, n_pre, h_c, 1);
        tripi_v4_moe_logits(m, h_c, lg_c);
        float diff_c = max_abs_diff(lg_c, lg_ref, 32u);
        CHECK(diff_c < (wy ? 5e-3f : 1e-4f) && c_tok == ref_tok,
              "arm C slot_load wy=%d diff=%g tok=(%d vs %d)", wy, diff_c, c_tok, ref_tok);

        /* Delta-only set_mrope(NULL, 0, delta, sec) and clear(NULL, 0, 0, NULL) */
        CHECK(tripi_v4_moe_set_mrope(m, NULL, 0, -14, sec) == 0, "delta-only set_mrope");
        CHECK(tripi_v4_moe_set_mrope(m, NULL, 0, 0, NULL) == 0, "clear set_mrope");
        CHECK(tripi_v4_moe_set_mrope(m, NULL, 0, -14, (const int32_t[3]){ 20, 20, 20 }) != 0,
              "delta-only set_mrope rejects sum > eff_rot/2");

        tripi_v4_moe_destroy(m);
        tripi_runtime_destroy(rt);
        bag_free(&bag);
    }
    unsetenv("TRIPI_GDN_WY");
    printf("  [PASS] Suite 2 & 3: Arm D MHSP v3 (WY=0/1, fp32/int8_g32/bf16, DSpark) + Arm C Slot M-RoPE parity\n");
}

/* ============================================================================
 * Suite 4, 5 & 6: Canonical media_digest, Arm A/B Cache, Boundary & Extension
 * ============================================================================ */
static void test_suite_4_5_6_mm_digest_cache_and_extension(const char *tmp_dir) {
    const int H = 64;
    char mm_path_a[256], mm_path_b[256], tok_path[256], err[256];
    snprintf(mm_path_a, sizeof(mm_path_a), "%s/mm_a.gguf", tmp_dir);
    snprintf(mm_path_b, sizeof(mm_path_b), "%s/mm_b.gguf", tmp_dir);
    snprintf(tok_path,  sizeof(tok_path),  "%s/tok.gguf",  tmp_dir);

    build_syn_mmproj_file(mm_path_a, H, 0.01f);
    build_syn_mmproj_file(mm_path_b, H, 0.02f); /* distinct mmproj bytes -> distinct SHA-256 */
    build_syn_minicpm_tok_gguf(tok_path, H);

    /* 4a. Full 32-byte mmproj SHA-256 matches tripi_sha256_file_full() */
    char file_sha_hex[TRIPI_SHA256_HEX] = {0};
    CHECK(tripi_sha256_file_full(mm_path_a, file_sha_hex) == 0, "sha256_file_full");

    TriPiMmContext *mm_a = tripi_mm_open(mm_path_a, NULL, NULL, 0, NULL, 1, 0.0f, 1, 0, err, sizeof(err));
    CHECK(mm_a != NULL, "tripi_mm_open A: %s", err);
    TriPiMmInfo info_a;
    tripi_mm_info(mm_a, &info_a);
    CHECK(strlen(info_a.mmproj_sha256_hex) == 64u &&
          strcmp(info_a.mmproj_sha256_hex, file_sha_hex) == 0,
          "mmproj_sha256_hex matches full file SHA-256");

    /* Fail closed on all-zero mmproj_sha256 and invalid n_tiles (P2-3) in canonical digest helper */
    {
        uint8_t zsha[32] = {0}, oksha[32], outd[32] = {0};
        memset(oksha, 0x42, 32u);
        TriPiMmDigestItem dummy;
        memset(&dummy, 0, sizeof(dummy));
        dummy.raw_len = 10u; dummy.decoded_w = 32; dummy.decoded_h = 32;
        const float m3[3] = { 0.5f, 0.5f, 0.5f }, s3[3] = { 0.5f, 0.5f, 0.5f };
        CHECK(tripi_mm_compute_canonical_media_digest(zsha, TRIPI_VIS_ARCH_MINICPMV47, 448, 9, 14, 4,
                                                      m3, s3, &dummy, 1, outd) != 0,
              "canonical media_digest rejects all-zero mmproj_sha256");
        dummy.n_tiles = -1;
        CHECK(tripi_mm_compute_canonical_media_digest(oksha, TRIPI_VIS_ARCH_MINICPMV47, 448, 9, 14, 4,
                                                      m3, s3, &dummy, 1, outd) != 0,
              "canonical media_digest rejects negative n_tiles");
        dummy.n_tiles = TRIPI_MM_MAX_TILES + 1;
        CHECK(tripi_mm_compute_canonical_media_digest(oksha, TRIPI_VIS_ARCH_MINICPMV47, 448, 9, 14, 4,
                                                      m3, s3, &dummy, 1, outd) != 0,
              "canonical media_digest rejects n_tiles > TRIPI_MM_MAX_TILES");
    }

    /* 4b. Create test images (PNG data URLs): imgA, imgA_raw1b (+1 trailing byte), imgA_pix1 (1 pixel changed), imgB */
    char *url_a      = make_png_data_url(32, 32, 20, 40, 80, false, false);
    char *url_a_1b   = make_png_data_url(32, 32, 20, 40, 80, false, true);
    char *url_a_1px  = make_png_data_url(32, 32, 20, 40, 80, true,  false);
    char *url_b      = make_png_data_url(32, 32, 180, 90, 30, false, false);

    size_t jcap = strlen(url_a) + strlen(url_b) + 1024u;
    char *jbuf = (char *)malloc(jcap);
    CHECK(jbuf != NULL, "alloc jbuf");

    /* Helper: prepare messages and return digest */
    uint8_t dig_a[32], dig_a_1b[32], dig_a_1px[32], dig_a_resz[32], dig_ab[32], dig_ba[32], dig_a_mmb[32];

    snprintf(jbuf, jcap,
             "[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"%s\"}}]}]",
             url_a);
    TriPiJson *j_a = parse_json_strict(jbuf);
    TriPiMmPrepared p_a;
    atomic_store(&g_mock_vis_calls, 0);
    CHECK(tripi_mm_prepare_messages_ex(mm_a, j_a, H, false, &p_a, err, sizeof(err)) == 0, "prep A: %s", err);
    CHECK(p_a.has_media_digest_v3 && strlen(p_a.media_digest_v3_hex) == 64u && strlen(p_a.media_digest) == 24u,
          "prep A digest lengths");
    CHECK(memcmp(p_a.media_digest, p_a.media_digest_v3_hex, 24u) == 0, "24-hex compat prefix");
    CHECK(p_a.vision_cache_hits == 0 && p_a.vision_cache_misses == 1 && !p_a.any_cache_hit, "cold miss counters");
    memcpy(dig_a, p_a.media_digest_v3, 32u);

    /* Zero-ViT tripi_mm_compute_messages_media_digest matches prepare_messages_ex BIT-FOR-BIT with ZERO ViT calls! */
    {
        int before_calls = atomic_load(&g_mock_vis_calls);
        uint8_t zdig[32] = {0};
        int nchk = 0, ntot = 0;
        CHECK(tripi_mm_compute_messages_media_digest(mm_a, j_a, 1, zdig, &nchk, &ntot, err, sizeof(err)) == 0,
              "zero-ViT digest: %s", err);
        CHECK(atomic_load(&g_mock_vis_calls) == before_calls, "zero-ViT digest MUST make 0 ViT calls");
        CHECK(nchk == 1 && ntot == 1 && memcmp(zdig, dig_a, 32u) == 0, "zero-ViT digest bit-exact match");
    }

    /* 4c. Sensitivity checks: 1-byte raw, 1-pixel RGB8, resize, [A,B] vs [B,A], mmproj B */
    snprintf(jbuf, jcap, "[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"%s\"}}]}]", url_a_1b);
    TriPiJson *j_tmp = parse_json_strict(jbuf);
    int nchk = 0, ntot = 0;
    CHECK(tripi_mm_compute_messages_media_digest(mm_a, j_tmp, 0, dig_a_1b, &nchk, &ntot, err, sizeof(err)) == 0, "dig 1b");
    tripi_json_free(j_tmp);
    CHECK(memcmp(dig_a, dig_a_1b, 32u) != 0, "1-byte raw change alters media_digest");

    snprintf(jbuf, jcap, "[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"%s\"}}]}]", url_a_1px);
    j_tmp = parse_json_strict(jbuf);
    CHECK(tripi_mm_compute_messages_media_digest(mm_a, j_tmp, 0, dig_a_1px, &nchk, &ntot, err, sizeof(err)) == 0, "dig 1px");
    tripi_json_free(j_tmp);
    CHECK(memcmp(dig_a, dig_a_1px, 32u) != 0, "1-pixel RGB8 change alters media_digest");

    snprintf(jbuf, jcap, "[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"%s\",\"width\":224,\"height\":224}}]}]", url_a);
    j_tmp = parse_json_strict(jbuf);
    CHECK(tripi_mm_compute_messages_media_digest(mm_a, j_tmp, 0, dig_a_resz, &nchk, &ntot, err, sizeof(err)) == 0, "dig resz");
    tripi_json_free(j_tmp);
    CHECK(memcmp(dig_a, dig_a_resz, 32u) != 0, "target resize change alters media_digest");

    snprintf(jbuf, jcap,
             "[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"%s\"}},"
             "{\"type\":\"image_url\",\"image_url\":{\"url\":\"%s\"}},{\"type\":\"text\",\"text\":\"Q?\"}]}]",
             url_a, url_b);
    TriPiJson *j_ab = parse_json_strict(jbuf);
    CHECK(tripi_mm_compute_messages_media_digest(mm_a, j_ab, 0, dig_ab, &nchk, &ntot, err, sizeof(err)) == 0, "dig AB");

    snprintf(jbuf, jcap,
             "[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"%s\"}},"
             "{\"type\":\"image_url\",\"image_url\":{\"url\":\"%s\"}},{\"type\":\"text\",\"text\":\"Q?\"}]}]",
             url_b, url_a);
    TriPiJson *j_ba = parse_json_strict(jbuf);
    CHECK(tripi_mm_compute_messages_media_digest(mm_a, j_ba, 0, dig_ba, &nchk, &ntot, err, sizeof(err)) == 0, "dig BA");
    CHECK(memcmp(dig_ab, dig_ba, 32u) != 0, "[A,B] vs [B,A] reorder alters media_digest");

    TriPiMmContext *mm_b = tripi_mm_open(mm_path_b, NULL, NULL, 0, NULL, 1, 0.0f, 1, 0, err, sizeof(err));
    CHECK(mm_b != NULL, "tripi_mm_open B");
    CHECK(tripi_mm_compute_messages_media_digest(mm_b, j_a, 0, dig_a_mmb, &nchk, &ntot, err, sizeof(err)) == 0, "dig mmB");
    CHECK(memcmp(dig_a, dig_a_mmb, 32u) != 0, "different mmproj SHA-256 alters media_digest");
    tripi_mm_close(mm_b);

    /* 5a. Arm B: partial multi-image hit accuracy (imgA warm, imgB cold -> hits=1, misses=1) */
    TriPiMmPrepared p_ab;
    atomic_store(&g_mock_vis_calls, 0);
    CHECK(tripi_mm_prepare_messages_ex(mm_a, j_ab, H, false, &p_ab, err, sizeof(err)) == 0, "prep AB partial");
    CHECK(p_ab.vision_cache_hits == 1 && p_ab.vision_cache_misses == 1 && p_ab.any_cache_hit,
          "Arm B partial multi-image hit (hits=%d misses=%d)", p_ab.vision_cache_hits, p_ab.vision_cache_misses);
    CHECK(atomic_load(&g_mock_vis_calls) == 1, "only cold imgB ran ViT");
    CHECK(memcmp(p_ab.media_digest_v3, dig_ab, 32u) == 0, "AB prepare digest matches zero-ViT digest");

    /* Second AB call -> both warm (hits=2, misses=0, 0 ViT calls) */
    TriPiMmPrepared p_ab2;
    atomic_store(&g_mock_vis_calls, 0);
    CHECK(tripi_mm_prepare_messages_ex(mm_a, j_ab, H, false, &p_ab2, err, sizeof(err)) == 0, "prep AB full warm");
    CHECK(p_ab2.vision_cache_hits == 2 && p_ab2.vision_cache_misses == 0 && p_ab2.any_cache_hit,
          "Arm B full warm hit");
    CHECK(atomic_load(&g_mock_vis_calls) == 0, "0 ViT calls when both warm");
    tripi_mm_prepared_free(&p_ab2);

    /* 5b. Arm A: per-request disable_vision_cache=true forces cold ViT even when warm */
    TriPiMmPrepared p_cold_req;
    atomic_store(&g_mock_vis_calls, 0);
    CHECK(tripi_mm_prepare_messages_ex(mm_a, j_ab, H, true, &p_cold_req, err, sizeof(err)) == 0, "Arm A per-req bypass");
    CHECK(p_cold_req.vision_cache_hits == 0 && p_cold_req.vision_cache_misses == 2 && !p_cold_req.any_cache_hit,
          "Arm A per-req bypass hits=0 misses=2");
    CHECK(atomic_load(&g_mock_vis_calls) == 2, "Arm A per-req ran ViT on both images");
    tripi_mm_prepared_free(&p_cold_req);

    /* 5c. Arm A: runtime toggle (--no-vision-cache) + TRIPI_MM_VISION_CACHE=0 env var */
    CHECK(tripi_mm_vision_cache_enabled(mm_a) == true, "cache default enabled");
    tripi_mm_set_vision_cache_enabled(mm_a, false);
    CHECK(tripi_mm_vision_cache_enabled(mm_a) == false, "cache disabled via setter");
    atomic_store(&g_mock_vis_calls, 0);
    CHECK(tripi_mm_prepare_messages_ex(mm_a, j_a, H, false, &p_cold_req, err, sizeof(err)) == 0, "Arm A toggle bypass");
    CHECK(p_cold_req.vision_cache_hits == 0 && p_cold_req.vision_cache_misses == 1 && !p_cold_req.any_cache_hit,
          "Arm A toggle forced miss");
    CHECK(atomic_load(&g_mock_vis_calls) == 1, "Arm A toggle ran ViT");
    tripi_mm_prepared_free(&p_cold_req);
    tripi_mm_set_vision_cache_enabled(mm_a, true);

    setenv("TRIPI_MM_VISION_CACHE", "0", 1);
    TriPiMmContext *mm_env = tripi_mm_open(mm_path_a, NULL, NULL, 0, NULL, 1, 0.0f, 1, 0, err, sizeof(err));
    unsetenv("TRIPI_MM_VISION_CACHE");
    CHECK(mm_env != NULL && tripi_mm_vision_cache_enabled(mm_env) == false, "TRIPI_MM_VISION_CACHE=0 honored");
    tripi_mm_close(mm_env);

    /* 6. Boundary Guard + Sequential Multi-Image Extension ([imgA] -> +[imgB, Q?]) */
    TriPiGguf *gg = tripi_gguf_open(tok_path);
    CHECK(gg != NULL, "gguf_open tok");
    TriPiTokenizer *tok = tripi_tok_from_gguf(gg);
    CHECK(tok != NULL, "tok_from_gguf");

    /* Verify is_minicpm_gap_marker classification + real GPT-2 BPE Guard B merges (P1-3) + overflow (P2-4) */
    CHECK(tripi_mm_is_minicpm_gap_marker(tok, 2)  == true,  "nl is gap marker");
    CHECK(tripi_mm_is_minicpm_gap_marker(tok, 7)  == true,  "<image> is gap marker");
    CHECK(tripi_mm_is_minicpm_gap_marker(tok, 9)  == true,  "</image> is gap marker");
    CHECK(tripi_mm_is_minicpm_gap_marker(tok, 10) == true,  "<slice> is gap marker");
    CHECK(tripi_mm_is_minicpm_gap_marker(tok, 11) == true,  "</slice> is gap marker");
    CHECK(tripi_mm_is_minicpm_gap_marker(tok, 3)  == false, "<image_id> is NOT gap marker");
    CHECK(tripi_mm_is_minicpm_gap_marker(tok, 13) == false, "'A' is NOT gap marker");
    CHECK(tripi_mm_is_minicpm_gap_marker(tok, 19) == false, "'Q' is NOT gap marker");

    {
        /* Build a real GPT-2 BPE tokenizer with merges "Ċ Ċ" -> "ĊĊ" and "Ċ ĊĊ" -> "ĊĊĊ"
         * (mirroring real Qwen3.5 / MiniCPM-V-4.7 newline BPE merges from Audit §1.3!)
         * plus "Q ?" -> "Q?" for general text-seam verification. */
        char bpe_path[256];
        snprintf(bpe_path, sizeof(bpe_path), "%s/bpe_guard.gguf", tmp_dir);
        static const char *const bvoc[] = { "Ċ", "A", "Q", "?", "ĊĊ", "ĊĊĊ", "QA" };
        static const int32_t     btt[]  = {  1,   1,   1,   1,    1,     1,    1  };
        static const char *const bmrg[] = { "Ċ Ċ", "Ċ ĊĊ", "Q A" };
        Buf bkv = {0};
        uint64_t bn = 0u;
        kv_str(&bkv, "general.architecture", "qwen35"); bn++;
        kv_str(&bkv, "tokenizer.ggml.model", "gpt2"); bn++;
        kv_str_arr(&bkv, "tokenizer.ggml.tokens", bvoc, 7u); bn++;
        kv_i32_arr(&bkv, "tokenizer.ggml.token_type", btt, 7u); bn++;
        kv_str_arr(&bkv, "tokenizer.ggml.merges", bmrg, 3u); bn++;
        SynTensorList btl = {0};
        write_gguf_file(bpe_path, bn, &bkv, &btl);
        free(bkv.data);
        stl_free(&btl);

        TriPiGguf *bg = tripi_gguf_open(bpe_path);
        CHECK(bg != NULL, "open bpe_guard.gguf");
        TriPiTokenizer *btok = tripi_tok_from_gguf(bg);
        CHECK(btok != NULL, "tok from bpe_guard.gguf");
        const int32_t nl_tok = 0; /* "Ċ" == '\n' */
        const int32_t q_tok  = 2; /* "Q" */
        int32_t *s_ids = NULL;
        int32_t n_s = tripi_tok_encode(btok, "Q?", 2u, 0, true, &s_ids);
        CHECK(n_s == 2 && tripi_mm_boundary_bpe_clean(btok, nl_tok, "Q?", 2u, s_ids, n_s) == true,
              "Guard B accepts clean suffix 'Q?' after '\\n'");
        free(s_ids);
        n_s = tripi_tok_encode(btok, "\nQ?", 3u, 0, true, &s_ids);
        CHECK(n_s > 0 && tripi_mm_boundary_bpe_clean(btok, nl_tok, "\nQ?", 3u, s_ids, n_s) == false,
              "Guard B rejects '\\n'+'\\n' -> 'ĊĊ' BPE merge across boundary");
        free(s_ids);
        n_s = tripi_tok_encode(btok, "\n\nQ?", 4u, 0, true, &s_ids);
        CHECK(n_s > 0 && s_ids[0] == 4 /* ĊĊ */ &&
              tripi_mm_boundary_bpe_clean(btok, nl_tok, "\n\nQ?", 4u, s_ids, n_s) == false,
              "Guard B rejects '\\n'+'\\n\\n' -> 'ĊĊĊ' BPE merge (real Qwen3.5 double-newline hazard)");
        free(s_ids);
        n_s = tripi_tok_encode(btok, "A?", 2u, 0, true, &s_ids);
        CHECK(n_s == 2 && tripi_mm_boundary_bpe_clean(btok, q_tok, "A?", 2u, s_ids, n_s) == false,
              "Guard B rejects 'Q'+'A' -> 'QA' BPE merge across text boundary");
        free(s_ids);
        tripi_tok_free(btok);
        tripi_gguf_close(bg);
        unlink(bpe_path);
    }

    /* Build Cold [imgA, imgB, "Q?"] */
    char cold_rendered[512];
    snprintf(cold_rendered, sizeof(cold_rendered),
             "<|im_start|>u\n%s\n%s\nQ?<|im_end|>\n<|im_start|>a\n",
             p_ab.markers[0], p_ab.markers[1]);
    int32_t *cold_ids = NULL, n_cold = 0, *cold_mpos = NULL, cold_delta = 0;
    float   *cold_emb = NULL;
    CHECK(tripi_mm_splice_prompt_ex("qwen35", gg, tok, cold_rendered, strlen(cold_rendered),
                                    &p_ab, 0, H, 256, &cold_ids, &cold_emb, &n_cold, err, sizeof(err)) == 0,
          "cold splice AB: %s", err);
    CHECK(tripi_mm_compute_canvas_mrope(tok, &p_ab, cold_ids, n_cold, &cold_mpos, &cold_delta) == 0,
          "cold mrope AB");

    /* Build Captured Prefix [imgA] + canonical trailing '\n' */
    char pfx_rendered[256];
    snprintf(pfx_rendered, sizeof(pfx_rendered), "<|im_start|>u\n%s\n", p_a.markers[0]);
    int32_t *pfx_ids = NULL, n_pfx = 0, *pfx_mpos = NULL, pfx_delta = 0, pfx_frame_end = 0;
    float   *pfx_emb = NULL;
    CHECK(tripi_mm_splice_prompt_ex("qwen35", gg, tok, pfx_rendered, strlen(pfx_rendered),
                                    &p_a, 0, H, 256, &pfx_ids, &pfx_emb, &n_pfx, err, sizeof(err)) == 0,
          "prefix splice A: %s", err);
    CHECK(tripi_mm_compute_canvas_mrope_ex(tok, &p_a, pfx_ids, n_pfx, 0, 0,
                                           &pfx_mpos, &pfx_delta, &pfx_frame_end) == 0,
          "prefix mrope A");
    CHECK(pfx_frame_end == n_pfx && pfx_delta == -58,
          "canonical prefix boundary frame_end==n_pfx (%d==%d) delta=%d", pfx_frame_end, n_pfx, pfx_delta);

    /* Sequential Multi-Image Extension: skip_media_items=1 -> ONLY imgB encoded -> splice from img_local_idx=1 */
    TriPiMmPrepared p_tail;
    atomic_store(&g_mock_vis_calls, 0);
    CHECK(tripi_mm_prepare_messages_tail(mm_a, j_ab, H, true /* cold to verify ONLY imgB encodes */, 1,
                                         &p_tail, err, sizeof(err)) == 0,
          "prepare_messages_tail: %s", err);
    CHECK(atomic_load(&g_mock_vis_calls) == 1 && p_tail.n_items == 1,
          "extension skipped imgA ViT and encoded only imgB (calls=%d items=%d)",
          atomic_load(&g_mock_vis_calls), p_tail.n_items);

    char suf_rendered[256];
    snprintf(suf_rendered, sizeof(suf_rendered), "%s<|im_end|>\n<|im_start|>a\n",
             p_tail.text_msgs[p_tail.n_messages - 1].content);
    int32_t *suf_ids = NULL, n_suf = 0, *suf_mpos = NULL, ext_delta = 0;
    float   *suf_emb = NULL;
    CHECK(tripi_mm_splice_prompt_from_idx("qwen35", gg, tok, suf_rendered, strlen(suf_rendered),
                                          &p_tail, 0, 1 /* start_image_local_idx */, H, 256 - n_pfx,
                                          &suf_ids, &suf_emb, &n_suf, err, sizeof(err)) == 0,
          "splice_prompt_from_idx: %s", err);
    CHECK(!tripi_mm_is_minicpm_gap_marker(tok, suf_ids[0]), "extension suffix[0] is not gap marker");
    CHECK(tripi_mm_compute_canvas_mrope_ex(tok, &p_tail, suf_ids, n_suf,
                                           n_pfx + pfx_delta, n_pfx,
                                           &suf_mpos, &ext_delta, NULL) == 0,
          "compute_canvas_mrope_ex extension");

    /* P2-4: int32_t overflow in start_logical_pos / prefix_token_offset MUST fail closed */
    {
        int32_t *ov_pos = NULL, ov_delta = 0;
        CHECK(tripi_mm_compute_canvas_mrope_ex(tok, &p_tail, suf_ids, n_suf,
                                               INT32_MAX, 0, &ov_pos, &ov_delta, NULL) != 0 && !ov_pos,
              "start_logical_pos overflow fails closed");
        CHECK(tripi_mm_compute_canvas_mrope_ex(tok, &p_tail, suf_ids, n_suf,
                                               0, INT32_MAX, &ov_pos, &ov_delta, NULL) != 0 && !ov_pos,
              "prefix_token_offset overflow fails closed");
    }

    /* Verify BIT-FOR-BIT identity of IDs, embeddings, 3D M-RoPE positions, and rope_delta! */
    CHECK(n_pfx + n_suf == n_cold, "token count match (%d+%d == %d)", n_pfx, n_suf, n_cold);
    CHECK(memcmp(cold_ids, pfx_ids, (size_t)n_pfx * sizeof(int32_t)) == 0, "prefix IDs bit-identical");
    CHECK(memcmp(cold_ids + n_pfx, suf_ids, (size_t)n_suf * sizeof(int32_t)) == 0, "suffix IDs bit-identical");
    CHECK(max_abs_diff(cold_emb, pfx_emb, (size_t)n_pfx * (size_t)H) == 0.0f, "prefix embeds bit-identical");
    CHECK(max_abs_diff(cold_emb + (size_t)n_pfx * (size_t)H, suf_emb, (size_t)n_suf * (size_t)H) == 0.0f,
          "suffix embeds bit-identical");
    CHECK(ext_delta == cold_delta, "ext_delta == cold_delta (%d == %d)", ext_delta, cold_delta);
    for (int d = 0; d < 3; d++) {
        CHECK(memcmp(cold_mpos + d * n_cold, pfx_mpos + d * n_pfx, (size_t)n_pfx * sizeof(int32_t)) == 0,
              "prefix M-RoPE dim %d bit-identical", d);
        CHECK(memcmp(cold_mpos + d * n_cold + n_pfx, suf_mpos + d * n_suf, (size_t)n_suf * sizeof(int32_t)) == 0,
              "suffix M-RoPE dim %d bit-identical", d);
    }

    /* End-to-End TriPiV4Moe parity: MHSP v3 restore [imgA] + prefill_embeds [imgB, Q?] vs Cold [imgA, imgB, Q?]
     * Tested for BOTH WY=0 (bit-tight sequential) and WY=1 (chunked WY), setting env strictly before runtime creation. */
    for (int wy = 0; wy <= 1; wy++) {
        setenv("TRIPI_GDN_WY", wy ? "1" : "0", 1);
        TestBag bag = {0};
        TriPiRuntime *rt = mk_runtime(2u);
        TriPiV4Moe *m = build_minicpm_hybrid_moe(&bag, rt, 0x36001ULL, TRIPI_KV_F16, 256, NULL);
        const int32_t sec[3] = { 11, 11, 10 };

        /* Cold full [imgA, imgB, Q?] */
        float h_cold[64], lg_cold[32];
        tripi_v4_moe_reset_kv(m);
        CHECK(tripi_v4_moe_set_mrope(m, cold_mpos, n_cold, cold_delta, sec) == 0, "cold AB set_mrope");
        int32_t tok_cold = tripi_v4_moe_prefill_embeds(m, cold_ids, cold_emb, n_cold, 0, h_cold, 1);
        tripi_v4_moe_logits(m, h_cold, lg_cold);

        /* Capture [imgA] into MHSP v3 */
        tripi_v4_moe_clear_mrope(m);
        tripi_v4_moe_reset_kv(m);
        CHECK(tripi_v4_moe_set_mrope(m, pfx_mpos, n_pfx, pfx_delta, sec) == 0, "pfx A set_mrope");
        (void)tripi_v4_moe_prefill_embeds(m, pfx_ids, pfx_emb, n_pfx, 0, NULL, 0);

        uint8_t mfp[32], tfp[32], afp[32], psha[32];
        memset(mfp, 0x61, 32u); memset(tfp, 0x62, 32u); memset(afp, 0x00, 32u);
        tripi_hybrid_prefix_token_sha256(pfx_ids, (uint32_t)n_pfx, psha);
        TriPiHybridMmMeta mm;
        memset(&mm, 0, sizeof(mm));
        mm.present = true; mm.mrope_delta = pfx_delta;
        mm.mrope_sec[0] = 11u; mm.mrope_sec[1] = 11u; mm.mrope_sec[2] = 10u;
        mm.mm_flags = (uint8_t)(TRIPI_HYBRID_MM_FLAG_HAS_MEDIA | TRIPI_HYBRID_MM_FLAG_HAS_CANVAS_MROPE);
        mm.next_image_idx = 1u;
        memcpy(mm.media_digest, dig_a, 32u);

        size_t need = tripi_v4_moe_mhsp_size_v3(m, n_pfx, TRIPI_HYBRID_RECURRENT_FP32, &mm);
        uint8_t *v3buf = (uint8_t *)bag_calloc(&bag, need);
        size_t written = 0u;
        CHECK(tripi_v4_moe_mhsp_serialize_v3(m, n_pfx, TRIPI_HYBRID_RECURRENT_FP32, &mm,
                                             mfp, tfp, afp, psha, v3buf, need, &written, err, sizeof(err)) == 0,
              "ext serialize A wy=%d: %s", wy, err);

        /* Reset -> restore [imgA] -> set full-indexed extension M-RoPE -> prefill_embeds [imgB, Q?] at pos0 = n_pfx */
        tripi_v4_moe_clear_mrope(m);
        tripi_v4_moe_reset_kv(m);
        int rpos = 0;
        CHECK(tripi_v4_moe_mhsp_restore(m, v3buf, written, mfp, tfp, afp, NULL, &rpos, err, sizeof(err)) == 0 &&
              rpos == n_pfx, "ext restore A wy=%d: %s", wy, err);

        int32_t *ext_full_mpos = (int32_t *)calloc(3u * (size_t)n_cold, sizeof(int32_t));
        CHECK(ext_full_mpos != NULL, "alloc ext_full_mpos");
        for (int d = 0; d < 3; d++) {
            memcpy(ext_full_mpos + d * n_cold + n_pfx, suf_mpos + d * n_suf, (size_t)n_suf * sizeof(int32_t));
        }
        CHECK(tripi_v4_moe_set_mrope(m, ext_full_mpos, n_cold, ext_delta, sec) == 0, "ext set_mrope");
        free(ext_full_mpos);

        float h_ext[64], lg_ext[32];
        int32_t tok_ext = tripi_v4_moe_prefill_embeds(m, suf_ids, suf_emb, n_suf, n_pfx, h_ext, 1);
        tripi_v4_moe_logits(m, h_ext, lg_ext);
        float diff = max_abs_diff(lg_ext, lg_cold, 32u);
        CHECK(diff < (wy ? 5e-3f : 1e-4f) && tok_ext == tok_cold,
              "sequential multi-image extension parity wy=%d diff=%g tok=(%d vs %d)", wy, diff, tok_ext, tok_cold);

        tripi_v4_moe_destroy(m);
        tripi_runtime_destroy(rt);
        bag_free(&bag);
    }
    unsetenv("TRIPI_GDN_WY");

    free(cold_ids); free(cold_emb); free(cold_mpos);
    free(pfx_ids);  free(pfx_emb);  free(pfx_mpos);
    free(suf_ids);  free(suf_emb);  free(suf_mpos);
    tripi_mm_prepared_free(&p_tail);
    tripi_mm_prepared_free(&p_ab);
    tripi_mm_prepared_free(&p_a);
    tripi_tok_free(tok);
    tripi_gguf_close(gg);
    tripi_mm_close(mm_a);
    tripi_json_free(j_a);
    tripi_json_free(j_ab);
    tripi_json_free(j_ba);
    free(jbuf);
    free(url_a); free(url_a_1b); free(url_a_1px); free(url_b);
    printf("  [PASS] Suite 4, 5 & 6: Canonical media_digest, Arm A/B cache, boundary guard & multi-image extension parity\n");
}

/* ============================================================================
 * Suite 7: Idempotent X-TriPi-Hybrid-Renew & Working-Set > Cache Capacity
 * ============================================================================ */
static void make_v3_envelope_page(uint8_t *buf, size_t total_len,
                                  const uint8_t mfp[32], const uint8_t tfp[32],
                                  uint8_t digest_seed) {
    memset(buf, 0, total_len);
    memcpy(buf, "MHSP", 4u);
    wr_u16_le(buf + 4u, TRIPI_HYBRID_VERSION_V3);
    wr_u16_le(buf + 6u, TRIPI_HYBRID_FLAG_RECURRENT_INT8_G32);
    wr_u32_le(buf + 8u, TRIPI_HYBRID_MHSP_V3_HEADER_BYTES);
    wr_u32_le(buf + 12u, (uint32_t)(total_len - TRIPI_HYBRID_MHSP_V3_HEADER_BYTES)); /* payload_bytes */
    wr_u32_le(buf + 16u, 73u);   /* n_pos */
    wr_u32_le(buf + 20u, 4096u); /* tmax */
    memcpy(buf + 24u, mfp, 32u);
    memcpy(buf + 56u, tfp, 32u);
    memset(buf + 120u, digest_seed, 32u);
    TriPiHybridMmMeta mm;
    memset(&mm, 0, sizeof(mm));
    mm.present = true; mm.mrope_delta = -58;
    mm.mrope_sec[0] = 11u; mm.mrope_sec[1] = 11u; mm.mrope_sec[2] = 10u;
    mm.mm_flags = (uint8_t)(TRIPI_HYBRID_MM_FLAG_HAS_MEDIA | TRIPI_HYBRID_MM_FLAG_HAS_CANVAS_MROPE);
    mm.next_image_idx = 1u;
    memset(mm.media_digest, digest_seed, 32u);
    tripi_hybrid_mhsp_v3_write_mm_ext(&mm, buf + TRIPI_Q4_MHSP_HEADER_BYTES);
    /* Non-zero payload byte so distinct digest_seeds have distinct page SHA-256 */
    buf[total_len - 1u] = digest_seed;
}

typedef struct {
    TriPiV4Moe    *m;
    const uint8_t *mfp;
    const uint8_t *tfp;
    const uint8_t *afp;
} Suite7MoeValCtx;

static int suite7_v4_moe_validator_cb(void *user, const uint8_t *page, size_t len, char *err, size_t err_cap) {
    Suite7MoeValCtx *c = (Suite7MoeValCtx *)user;
    return tripi_v4_moe_mhsp_validate(c->m, page, len, c->mfp, c->tfp, c->afp, err, err_cap);
}

static void test_suite_7_idempotent_renew_and_working_set_eviction(void) {
    const size_t page_len = 512u;
    uint8_t mfp[32], tfp[32];
    memset(mfp, 0x71, 32u); memset(tfp, 0x72, 32u);
    char mfp_hex[65], tfp_hex[65], err[256];
    tripi_sha256_hex(mfp, mfp_hex);
    tripi_sha256_hex(tfp, tfp_hex);
    TriPiHybridFingerprintPolicy pol = { mfp_hex, tfp_hex, NULL };

    /* Cache capacity = 3 pages; working set = 8 distinct images! */
    TriPiHybridCache *c = tripi_hybrid_cache_create(page_len * 3u, 8u);
    CHECK(c != NULL, "cache create");

    uint8_t page0[512];
    make_v3_envelope_page(page0, page_len, mfp, tfp, 0xA0u);
    TriPiHybridPageInfo info;
    bool reused = false;

    /* Put with renew -> lease_count == 1, reused == false, mm_meta preserved */
    CHECK(tripi_hybrid_cache_put_renew(c, "tenant1", "img_0", page0, page_len,
                                       TRIPI_HYBRID_FAMILY_QWEN4, &pol, true, true,
                                       &info, &reused, err, sizeof(err)) == TRIPI_HYBRID_OK,
          "put_renew initial: %s", err);
    CHECK(!reused && info.lease_count == 1u && info.version == 3u &&
          info.mm_meta.present && info.mm_meta.mrope_delta == -58 &&
          info.mm_meta.next_image_idx == 1u, "put_renew info mismatch");

    /* 25 repeated empty-body renew probes -> lease_count MUST stay 1 (no leak!) */
    for (int i = 0; i < 25; i++) {
        CHECK(tripi_hybrid_cache_lease_renew(c, "tenant1", "img_0", TRIPI_HYBRID_FAMILY_QWEN4,
                                             &pol, &info, err, sizeof(err)) == TRIPI_HYBRID_OK,
              "lease_renew #%d: %s", i, err);
        CHECK(info.lease_count == 1u, "lease_renew #%d kept lease_count==1 (got %u)", i, info.lease_count);
    }

    /* Repeated full-body put_renew on identical page -> reused == true, lease_count STAYS 1! */
    CHECK(tripi_hybrid_cache_put_renew(c, "tenant1", "img_0", page0, page_len,
                                       TRIPI_HYBRID_FAMILY_QWEN4, &pol, true, true,
                                       &info, &reused, err, sizeof(err)) == TRIPI_HYBRID_OK,
          "put_renew repeat: %s", err);
    CHECK(reused && info.lease_count == 1u, "put_renew repeat kept lease_count==1");

    /* Single release drops lease_count 1 -> 0 (deleting/releasing cleanly without 25 leaked leases!) */
    TriPiHybridDeleteResult dres;
    CHECK(tripi_hybrid_cache_release_or_delete_family(c, "tenant1", "img_0",
                                                      TRIPI_HYBRID_FAMILY_QWEN4, false, &dres) == TRIPI_HYBRID_OK,
          "single release after 26 renews");
    CHECK(dres.deleted && dres.remaining_leases == 0u, "deleted cleanly on single release");

    /* Working set (8 images) > cache capacity (3 pages): unleased LRU eviction -> 0 HTTP 507s! */
    for (int round = 0; round < 3; round++) {
        for (int idx = 0; idx < 8; idx++) {
            char hdl[32];
            snprintf(hdl, sizeof(hdl), "ws_img_%d", idx);
            uint8_t pg[512];
            make_v3_envelope_page(pg, page_len, mfp, tfp, (uint8_t)(0x10u + idx));
            TriPiHybridStatus st = tripi_hybrid_cache_put_renew(c, "tenant1", hdl, pg, page_len,
                                                                TRIPI_HYBRID_FAMILY_QWEN4, &pol, false, true,
                                                                &info, &reused, err, sizeof(err));
            CHECK(st == TRIPI_HYBRID_OK && info.lease_count == 0u,
                  "unleased working-set round=%d idx=%d st=%d err=%s", round, idx, (int)st, err);
        }
    }

    /* Leased working set (8 images) > cache capacity (3 pages) with idempotent renew + single-release eviction */
    char leased_ring[3][32];
    int ring_len = 0;
    for (int idx = 0; idx < 8; idx++) {
        char hdl[32];
        snprintf(hdl, sizeof(hdl), "ls_img_%d", idx);
        uint8_t pg[512];
        make_v3_envelope_page(pg, page_len, mfp, tfp, (uint8_t)(0x40u + idx));
        TriPiHybridStatus st = tripi_hybrid_cache_put_renew(c, "tenant1", hdl, pg, page_len,
                                                            TRIPI_HYBRID_FAMILY_QWEN4, &pol, true, true,
                                                            &info, &reused, err, sizeof(err));
        if (st == TRIPI_HYBRID_ERR_FULL && ring_len > 0) {
            /* Single non-forced release evicts oldest leased entry cleanly even after multiple renews! */
            CHECK(tripi_hybrid_cache_release_or_delete_family(
                      c, "tenant1", leased_ring[0], TRIPI_HYBRID_FAMILY_QWEN4, false, &dres) == TRIPI_HYBRID_OK &&
                  dres.deleted && dres.remaining_leases == 0u, "evict oldest leased entry");
            memmove(leased_ring[0], leased_ring[1], (size_t)(ring_len - 1) * sizeof(leased_ring[0]));
            ring_len--;
            st = tripi_hybrid_cache_put_renew(c, "tenant1", hdl, pg, page_len,
                                              TRIPI_HYBRID_FAMILY_QWEN4, &pol, true, true,
                                              &info, &reused, err, sizeof(err));
        }
        CHECK(st == TRIPI_HYBRID_OK && info.lease_count == 1u,
              "leased working-set idx=%d st=%d err=%s", idx, (int)st, err);
        /* Repeated renew probes on resident entry keep lease_count == 1 */
        for (int p = 0; p < 5; p++) {
            CHECK(tripi_hybrid_cache_lease_renew(c, "tenant1", hdl, TRIPI_HYBRID_FAMILY_QWEN4,
                                                 &pol, &info, err, sizeof(err)) == TRIPI_HYBRID_OK &&
                  info.lease_count == 1u, "leased ws renew idx=%d p=%d", idx, p);
        }
        snprintf(leased_ring[ring_len++], sizeof(leased_ring[0]), "%s", hdl);
    }

    tripi_hybrid_cache_destroy(c);

    /* P2-6: Admit a REAL serialized TriPiV4Moe MHSP v3 page via tripi_hybrid_admit_page + put_renew! */
    {
        TestBag bag = {0};
        TriPiRuntime *rt = mk_runtime(2u);
        TriPiV4Moe *m = build_minicpm_hybrid_moe(&bag, rt, 0x37001ULL, TRIPI_KV_Q8_0, 128, NULL);
        const int32_t rtoks[8] = { 0, 1, 2, 3, 4, 6, 7, 8 };
        float rembs[8 * 64];
        for (int i = 0; i < 8 * 64; i++) rembs[i] = 0.04f * cosf((float)i * 0.09f);
        int32_t rmpos[3 * 8];
        for (int i = 0; i < 8; i++) rmpos[i] = rmpos[8 + i] = rmpos[16 + i] = (i < 4) ? i : 4;
        const int32_t rsec[3] = { 11, 11, 10 };
        CHECK(tripi_v4_moe_set_mrope(m, rmpos, 8, -3, rsec) == 0, "suite7 real set_mrope");
        tripi_v4_moe_reset_kv(m);
        (void)tripi_v4_moe_prefill_embeds(m, rtoks, rembs, 8, 0, NULL, 0);

        uint8_t afp[32] = {0}, psha[32] = {0};
        tripi_hybrid_prefix_token_sha256(rtoks, 8u, psha);
        TriPiHybridMmMeta mm;
        memset(&mm, 0, sizeof(mm));
        mm.present = true; mm.mrope_delta = -3;
        mm.mrope_sec[0] = 11u; mm.mrope_sec[1] = 11u; mm.mrope_sec[2] = 10u;
        mm.mm_flags = (uint8_t)(TRIPI_HYBRID_MM_FLAG_HAS_MEDIA | TRIPI_HYBRID_MM_FLAG_HAS_CANVAS_MROPE);
        mm.next_image_idx = 1u;
        memset(mm.media_digest, 0xEE, 32u);

        size_t need = tripi_v4_moe_mhsp_size_v3(m, 8, TRIPI_HYBRID_RECURRENT_INT8_G32, &mm);
        CHECK(need > TRIPI_HYBRID_MHSP_V3_HEADER_BYTES, "suite7 real v3 size");
        uint8_t *real_v3 = (uint8_t *)bag_calloc(&bag, need);
        size_t written = 0u;
        CHECK(tripi_v4_moe_mhsp_serialize_v3(m, 8, TRIPI_HYBRID_RECURRENT_INT8_G32, &mm,
                                             mfp, tfp, afp, psha, real_v3, need, &written, err, sizeof(err)) == 0,
              "suite7 real serialize_v3: %s", err);

        Suite7MoeValCtx vctx = { m, mfp, tfp, afp };
        TriPiHybridPageValidator val = { suite7_v4_moe_validator_cb, &vctx };
        TriPiHybridEnvelope aenv;
        memset(&aenv, 0, sizeof(aenv));
        CHECK(tripi_hybrid_admit_page(real_v3, written, TRIPI_HYBRID_FAMILY_QWEN4, &pol, &val, &aenv, err, sizeof(err)) == TRIPI_HYBRID_OK,
              "suite7 real admit_page with v4_moe validator: %s", err);
        TriPiHybridCache *rc = tripi_hybrid_cache_create(written * 2u, 4u);
        CHECK(rc != NULL, "suite7 real cache create");
        TriPiHybridPageInfo rinfo;
        memset(&rinfo, 0, sizeof(rinfo));
        bool rreused = false;
        CHECK(tripi_hybrid_cache_put_renew(rc, "tenant1", "real_v3_page", real_v3, written,
                                           TRIPI_HYBRID_FAMILY_QWEN4, &pol, true, true,
                                           &rinfo, &rreused, err, sizeof(err)) == TRIPI_HYBRID_OK,
              "suite7 real put_renew: %s", err);
        CHECK(!rreused && rinfo.version == 3u && rinfo.lease_count == 1u &&
              rinfo.mm_meta.present && rinfo.mm_meta.mrope_delta == -3, "suite7 real put_renew info");
        CHECK(tripi_hybrid_cache_lease_renew(rc, "tenant1", "real_v3_page", TRIPI_HYBRID_FAMILY_QWEN4,
                                             &pol, &rinfo, err, sizeof(err)) == TRIPI_HYBRID_OK &&
              rinfo.lease_count == 1u, "suite7 real lease_renew idempotent");
        tripi_hybrid_cache_destroy(rc);
        tripi_v4_moe_destroy(m);
        tripi_runtime_destroy(rt);
        bag_free(&bag);
    }

    printf("  [PASS] Suite 7: Idempotent X-TriPi-Hybrid-Renew, real MHSP v3 admit & working-set LRU eviction\n");
}

int main(void) {
    char tmp_dir[] = "/tmp/tripi_mm_mhsp_v3_XXXXXX";
    CHECK(mkdtemp(tmp_dir) != NULL, "mkdtemp");

    test_suite_1_mhsp_v3_codec_and_negatives();
    test_suite_2_3_arm_d_and_arm_c_parity();
    test_suite_4_5_6_mm_digest_cache_and_extension(tmp_dir);
    test_suite_7_idempotent_renew_and_working_set_eviction();

    /* Clean up temp files */
    char p[320];
    snprintf(p, sizeof(p), "%s/mm_a.gguf", tmp_dir); unlink(p);
    snprintf(p, sizeof(p), "%s/mm_b.gguf", tmp_dir); unlink(p);
    snprintf(p, sizeof(p), "%s/tok.gguf",  tmp_dir); unlink(p);
    rmdir(tmp_dir);

    printf("test_mm_mhsp_v3_unit: %d checks passed, 0 failures\n", atomic_load(&g_checks));
    return 0;
}
