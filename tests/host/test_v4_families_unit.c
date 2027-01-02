/*
 * test_v4_families_unit.c - Permanent portable host verification suite for libtripi_v4.
 *
 * Exercises EVERY migrated libtripi_v4 model family, kernel, packer, quantized KV
 * attention path, speculative rollback / tree commit, MHSP v1, continuous batching,
 * and concurrent dual-TriPiRuntime execution on x86_64 AND ARM64 under:
 *   - ASan + UBSan + LSan (detect_leaks=1, 0 leaks, 0 errors)
 *   - ThreadSanitizer     (halt_on_error=1, 0 data races)
 *
 * Suites:
 *   1. Packers (Q4_g32, Q8_i8mm4, Q3K_FAST, IQ1M_FAST), MatVec/MatMul, BF16 linear,
 *      dequant rows, FWHT involution, and batched stochastic speculative verify (F32/F16)
 *   2. Attention & Flash-Decode across F16, Q8_0, Q4_0, HAD4, K8V4_HAD, SWA+sinks,
 *      bounded ring KV, custom block masks, and paged M=1 attention
 *   3. Family 1: Dense GQA (TriPiV4Dense) — prefill/step parity, LoRA, head_slice, logits
 *   4. Family 2A: Standard MoE + Shared Expert + Q8_0 KV + Ring KV + Continuous Batching
 *   5. Family 2B: Pre-Attn ReLU MoE + SWA (SmallThinker)
 *   6. Family 2C: ShortConv 3-tap & 7-tap + LFM3 gated Q + sandwich norms (LFM2/LFM3)
 *   7. Family 2D: GDN + Hadamard Rotation + Aux + Spec Rollback + Tree Commit (Qwen3.5/Bonsai)
 *   8. Family 2E: LoopRes Recurrent-Depth Routing (Sabi-Noema-1.5)
 *   9. Family 2F: Relay + Multi-Loop + Glimmer (embd_rms_norm, logit_scale, softcap)
 *  10. Family 2G: ZAYA1.5 (CCA conv + EDA router + res_scale_in + canvas commit)
 *  11. Family 3: Qwen4 (4-stream HC + GDN + QSA + MoE + Native MTP + MHSP v1 + B=2 batching)
 *  12. Family 4 & 5: GPT-OSS (MXFP4 + SWA/Full + Sinks + YaRN + biases) + Eagle3 Drafter
 *  13. Concurrent Dual TriPiRuntime Stress: two independent TriPiRuntime instances
 *      running parallel matmul, Flash-Decode attention, and multi-family forward passes
 *      (Dense, MoE, Qwen4, GPT-OSS) simultaneously with exact golden parity (TSan + ASan).
 */
#define _GNU_SOURCE

#include "tripi_v4.h"
#include "tripi_v4_families.h"
#include "tripi_executor.h"
#include "tripi_hybrid_cache.h"
#include "tripi_qwen4_mhsp.h"
#include "tripi_kv.h"
#include "tripi_kv_hadamard.h"
#include "tripi_mkkv.h"
#include "tripi_mkkv_cache.h"
#include "tripi_quant_common.h"

#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* GGML type codes used by libtripi_v4 */
#define GGML_T_F32   0
#define GGML_T_F16   1
#define GGML_T_Q8_0  8
#define GGML_T_Q3_K  11
#define GGML_T_Q4_K  12
#define GGML_T_Q5_K  13
#define GGML_T_Q6_K  14
#define GGML_T_IQ1_M 29
#define GGML_T_BF16  30
#define GGML_T_MXFP4 39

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
 * Deterministic PRNG, FP16/BF16 Helpers, and Leak-Free Test Allocator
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

static uint16_t f32_to_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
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

static float fp16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            float v = ldexpf((float)mant, -24);
            return sign ? -v : v;
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* Simple tracking allocator so every suite frees 100% of synthetic buffers cleanly */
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
    if (posix_memalign(&p, 64u, sz) != 0 || !p) {
        fprintf(stderr, "OOM allocating %zu bytes\n", sz);
        exit(1);
    }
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
        TestAllocNode *nxt = cur->next;
        free(cur->ptr);
        free(cur);
        cur = nxt;
    }
    bag->head = NULL;
}

static float *mk_f32(TestBag *bag, uint64_t *rng, size_t n, float scale) {
    float *p = (float *)bag_calloc(bag, n * sizeof(float));
    for (size_t i = 0; i < n; i++) p[i] = rng_f32(rng, scale);
    return p;
}

static float *mk_ones(TestBag *bag, size_t n, float val) {
    float *p = (float *)bag_calloc(bag, n * sizeof(float));
    for (size_t i = 0; i < n; i++) p[i] = val;
    return p;
}

static uint16_t *mk_bf16(TestBag *bag, uint64_t *rng, size_t n, float scale) {
    uint16_t *p = (uint16_t *)bag_calloc(bag, n * sizeof(uint16_t));
    for (size_t i = 0; i < n; i++) p[i] = f32_to_bf16(rng_f32(rng, scale));
    return p;
}

/* Build valid Q8_0 weight matrix [N, K] (K % 32 == 0) */
static uint8_t *mk_q8_0(TestBag *bag, uint64_t *rng, int N, int K, float scale) {
    CHECK((K % 32) == 0, "Q8_0 K=%d", K);
    size_t rb = tripi_ggml_row_bytes(GGML_T_Q8_0, K);
    uint8_t *buf = (uint8_t *)bag_calloc(bag, (size_t)N * rb);
    const int nb = K / 32;
    for (int r = 0; r < N; r++) {
        uint8_t *row = buf + (size_t)r * rb;
        for (int b = 0; b < nb; b++) {
            float vals[32];
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) {
                vals[i] = rng_f32(rng, scale);
                float a = fabsf(vals[i]);
                if (a > amax) amax = a;
            }
            uint16_t dh = f32_to_fp16(amax / 127.0f);
            float df = fp16_to_f32(dh);
            float inv = (df > 0.0f) ? (1.0f / df) : 0.0f;
            uint8_t *blk = row + (size_t)b * 34u;
            memcpy(blk, &dh, 2u);
            for (int i = 0; i < 32; i++) {
                int q = (int)lrintf(vals[i] * inv);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                ((int8_t *)(blk + 2))[i] = (int8_t)q;
            }
        }
    }
    return buf;
}

/* Build valid MXFP4 weight matrix [N, K] (K % 32 == 0, 17 bytes per 32-elem block) */
static uint8_t *mk_mxfp4(TestBag *bag, uint64_t *rng, int N, int K) {
    CHECK((K % 32) == 0, "MXFP4 K=%d", K);
    size_t rb = tripi_ggml_row_bytes(GGML_T_MXFP4, K);
    CHECK(rb == (size_t)(K / 32) * 17u, "MXFP4 row bytes %zu", rb);
    uint8_t *buf = (uint8_t *)bag_calloc(bag, (size_t)N * rb);
    const int nb = K / 32;
    for (int r = 0; r < N; r++) {
        uint8_t *row = buf + (size_t)r * rb;
        for (int b = 0; b < nb; b++) {
            uint8_t *blk = row + (size_t)b * 17u;
            /* E8M0 exponent ~ 121..124 -> small finite scales ~ 2^-6 .. 2^-3 */
            blk[0] = (uint8_t)(121u + (rng_next(rng) & 3u));
            for (int i = 0; i < 16; i++) {
                blk[1 + i] = (uint8_t)(rng_next(rng) & 0xFFu);
            }
        }
    }
    return buf;
}

/* Build valid Q4_K / Q5_K / Q6_K / Q3_K / IQ1_M superblock matrices (K % 256 == 0) */
static uint8_t *mk_superblocks(TestBag *bag, uint64_t *rng, int ggml_type, int N, int K) {
    CHECK((K % 256) == 0, "superblock K=%d", K);
    size_t rb = tripi_ggml_row_bytes(ggml_type, K);
    CHECK(rb > 0u, "row_bytes type=%d K=%d", ggml_type, K);
    uint8_t *buf = (uint8_t *)bag_calloc(bag, (size_t)N * rb);
    const int nb = K / 256;
    const size_t sb = rb / (size_t)nb;
    for (int r = 0; r < N; r++) {
        uint8_t *row = buf + (size_t)r * rb;
        for (int b = 0; b < nb; b++) {
            uint8_t *blk = row + (size_t)b * sb;
            for (size_t i = 0; i < sb; i++) blk[i] = (uint8_t)(rng_next(rng) & 0xFFu);
            /* Force finite small FP16 scale fields so dequant never produces NaN/Inf */
            uint16_t d1 = f32_to_fp16(0.02f + 0.01f * (float)(b & 3));
            uint16_t d2 = f32_to_fp16(0.01f + 0.005f * (float)(r & 3));
            if (ggml_type == GGML_T_Q4_K || ggml_type == GGML_T_Q5_K) {
                memcpy(blk + 0, &d1, 2u);
                memcpy(blk + 2, &d2, 2u);
            } else if (ggml_type == GGML_T_Q6_K) {
                memcpy(blk + 208, &d1, 2u);
            } else if (ggml_type == GGML_T_Q3_K) {
                memcpy(blk + 108, &d1, 2u);
            } else if (ggml_type == GGML_T_IQ1_M) {
                /* IQ1_M packs scales inside uint16_t scales[4] at offset 48..55 */
                for (int s = 0; s < 4; s++) {
                    uint16_t sv = (uint16_t)(0x1111u + (uint16_t)((rng_next(rng) & 0x0333u)));
                    memcpy(blk + 48 + s * 2, &sv, 2u);
                }
            }
        }
    }
    return buf;
}

static TriPiRuntime *mk_runtime(uint32_t workers) {
    TriPiRuntimeConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.abi_version  = TRIPI_V4_ABI_VERSION;
    cfg.struct_size  = sizeof(cfg);
    cfg.worker_count = workers;
    for (int i = 0; i < TRIPI_V4_MAX_THREADS; i++) cfg.cpu_ids[i] = -1;
    TriPiRuntime *rt = NULL;
    CHECK(tripi_runtime_create(&cfg, &rt) == TRIPI_OK && rt != NULL, "tripi_runtime_create(%u)", workers);
    return rt;
}

static float max_abs_diff(const float *a, const float *b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; i++) {
        CHECK(isfinite(a[i]) && isfinite(b[i]), "non-finite at idx=%zu (a=%g b=%g)", i, a[i], b[i]);
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static int32_t argmax_f32(const float *x, int n) {
    int32_t best = 0;
    float bv = x[0];
    for (int i = 1; i < n; i++) {
        if (x[i] > bv) { bv = x[i]; best = i; }
    }
    return best;
}

/* ============================================================================
 * Suite 1: Packers, Linear Kernels, Row Dequant, FWHT & Stochastic Verify
 * ============================================================================ */
static void test_suite_1_packers_linear_and_verify(void) {
    TestBag bag = {0};
    uint64_t rng = 0x1111222233334444ULL;

    CHECK(tripi_v4_abi_version() == TRIPI_V4_ABI_VERSION, "v4 ABI version");
    TriPiRuntime *rt = mk_runtime(2u);
    CHECK(tripi_runtime_get_spawned_threads(rt) == 2, "spawned threads");
    CHECK(tripi_runtime_get_active_threads(rt) == 2, "active threads");
    CHECK(tripi_runtime_set_active_threads(rt, 1) == 1, "set active=1");
    CHECK(tripi_runtime_set_active_threads(rt, 2) == 2, "set active=2");
    TriPiRuntimeStats rstats;
    CHECK(tripi_runtime_stats(rt, &rstats) == TRIPI_OK && rstats.worker_count == 2u, "runtime stats");

    CHECK(tripi_v4_row_type_supported(GGML_T_Q8_0, 64) == 1, "Q8_0 supported");
    CHECK(tripi_v4_row_type_supported(GGML_T_Q4_K, 256) == 1, "Q4_K supported");
    CHECK(tripi_v4_row_type_supported(GGML_T_MXFP4, 64) == 1, "MXFP4 supported");

    const int N = 32, K = 256, M = 4;
    float *x = mk_f32(&bag, &rng, (size_t)M * (size_t)K, 0.5f);
    float *y_mv = (float *)bag_calloc(&bag, (size_t)N * sizeof(float));
    float *y_mm = (float *)bag_calloc(&bag, (size_t)M * (size_t)N * sizeof(float));
    float *w_ref = (float *)bag_calloc(&bag, (size_t)N * (size_t)K * sizeof(float));
    int32_t rids[32];
    for (int i = 0; i < N; i++) rids[i] = i;

    /* Helper lambda-style loop over packed formats */
    const int src_types[5] = { GGML_T_Q4_K, GGML_T_Q8_0, GGML_T_Q5_K, GGML_T_Q6_K, GGML_T_Q3_K };
    const int dst_fmts[5]  = {
        TRIPI_V4_FMT_Q4_G32, TRIPI_V4_FMT_Q8_I8MM4, TRIPI_V4_FMT_Q8_I8MM4,
        TRIPI_V4_FMT_Q8_I8MM4, TRIPI_V4_FMT_Q3K_FAST
    };
    for (int tc = 0; tc < 5; tc++) {
        uint8_t *w_raw = (src_types[tc] == GGML_T_Q8_0)
            ? mk_q8_0(&bag, &rng, N, K, 0.25f)
            : mk_superblocks(&bag, &rng, src_types[tc], N, K);

        /* Reference FP32 weights via tripi_v4_dequant_rows_f32 */
        tripi_v4_dequant_rows_f32(rt, w_raw, src_types[tc], rids, N, K, w_ref);

        size_t packed_sz = 0;
        if (dst_fmts[tc] == TRIPI_V4_FMT_Q4_G32)       packed_sz = (size_t)(N / 4) * (size_t)(K / 64) * 160u;
        else if (dst_fmts[tc] == TRIPI_V4_FMT_Q8_I8MM4) packed_sz = (size_t)(N / 4) * (size_t)(K / 64) * 272u;
        else if (dst_fmts[tc] == TRIPI_V4_FMT_Q3K_FAST) packed_sz = (size_t)(N / 4) * (size_t)(K / 256) * 464u;
        uint8_t *w_pk = (uint8_t *)bag_calloc(&bag, packed_sz);

        if (src_types[tc] == GGML_T_Q4_K)      tripi_v4_pack_q4k_to_q4g32(w_raw, N, K, w_pk);
        else if (src_types[tc] == GGML_T_Q8_0) tripi_v4_pack_q8_0_to_q8i8mm4(w_raw, N, K, w_pk);
        else if (src_types[tc] == GGML_T_Q5_K) tripi_v4_pack_q5k_to_q8i8mm4(w_raw, N, K, w_pk);
        else if (src_types[tc] == GGML_T_Q6_K) tripi_v4_pack_q6k_to_q8i8mm4(w_raw, N, K, w_pk);
        else if (src_types[tc] == GGML_T_Q3_K) tripi_v4_pack_q3k_to_q3kfast(w_raw, N, K, w_pk);

        CHECK(tripi_v4_test_matvec(rt, w_pk, dst_fmts[tc], N, K, x, y_mv, 1) >= 0.0, "matvec fmt=%d", dst_fmts[tc]);
        CHECK(tripi_v4_test_matmul(rt, w_pk, dst_fmts[tc], N, K, M, x, y_mm, 1) >= 0.0, "matmul fmt=%d", dst_fmts[tc]);

        for (int m = 0; m < M; m++) {
            for (int r = 0; r < N; r++) {
                double ref = 0.0, wn2 = 0.0, xn2 = 0.0;
                for (int k = 0; k < K; k++) {
                    double wk = (double)w_ref[(size_t)r * K + k];
                    double xk = (double)x[(size_t)m * K + k];
                    ref += wk * xk;
                    wn2 += wk * wk;
                    xn2 += xk * xk;
                }
                float got = y_mm[(size_t)m * N + r];
                float err = fabsf(got - (float)ref);
                float tol = 0.02f * (float)sqrt(wn2 * xn2) + 0.05f;
                CHECK(isfinite(got) && err <= tol, "pack mm tc=%d m=%d r=%d got=%g ref=%g err=%g tol=%g",
                      tc, m, r, got, (float)ref, err, tol);
                if (m == 0) {
                    float mv_err = fabsf(y_mv[r] - (float)ref);
                    CHECK(isfinite(y_mv[r]) && mv_err <= tol, "pack mv tc=%d r=%d err=%g tol=%g", tc, r, mv_err, tol);
                }
            }
        }
    }

    /* IQ1_M -> IQ1M_FAST pack + matvec/matmul */
    {
        uint8_t *w_iq = mk_superblocks(&bag, &rng, GGML_T_IQ1_M, N, K);
        uint8_t *w_pk = (uint8_t *)bag_calloc(&bag, (size_t)(N / 4) * (size_t)(K / 256) * 304u);
        tripi_v4_pack_iq1m_to_iq1mfast(w_iq, N, K, w_pk);
        tripi_v4_dequant_rows_f32(rt, w_iq, GGML_T_IQ1_M, rids, N, K, w_ref);
        CHECK(tripi_v4_test_matvec(rt, w_pk, TRIPI_V4_FMT_IQ1M_FAST, N, K, x, y_mv, 1) >= 0.0, "iq1m mv");
        CHECK(tripi_v4_test_matmul(rt, w_pk, TRIPI_V4_FMT_IQ1M_FAST, N, K, M, x, y_mm, 1) >= 0.0, "iq1m mm");
        for (int r = 0; r < N; r++) {
            double ref = 0.0, wn2 = 0.0, xn2 = 0.0;
            for (int k = 0; k < K; k++) {
                double wk = (double)w_ref[(size_t)r * K + k];
                double xk = (double)x[k];
                ref += wk * xk; wn2 += wk * wk; xn2 += xk * xk;
            }
            float tol = 0.03f * (float)sqrt(wn2 * xn2) + 0.05f;
            CHECK(isfinite(y_mv[r]) && fabsf(y_mv[r] - (float)ref) <= tol,
                  "iq1m mv r=%d got=%g ref=%g err=%g tol=%g", r, y_mv[r], (float)ref, fabsf(y_mv[r] - (float)ref), tol);
        }
    }

    /* BF16 linear + dequant_rows_to_q8 / f32s / bf16_to_q8 */
    {
        uint16_t *w_bf = mk_bf16(&bag, &rng, (size_t)N * (size_t)K, 0.2f);
        tripi_v4_bf16_linear(rt, w_bf, N, K, M, x, y_mm);
        for (int m = 0; m < M; m++) {
            for (int r = 0; r < N; r++) {
                double ref = 0.0;
                for (int k = 0; k < K; k++) {
                    uint32_t u = (uint32_t)w_bf[(size_t)r * K + k] << 16;
                    float wf;
                    memcpy(&wf, &u, sizeof(wf));
                    ref += (double)wf * (double)x[(size_t)m * K + k];
                }
                CHECK(fabsf(y_mm[(size_t)m * N + r] - (float)ref) < 1e-3f, "bf16 linear parity");
            }
        }
        int8_t   *q8_out = (int8_t *)bag_calloc(&bag, (size_t)N * (size_t)K);
        uint16_t *d_f16  = (uint16_t *)bag_calloc(&bag, (size_t)N * (size_t)(K / 32) * sizeof(uint16_t));
        float    *d_f32  = (float *)bag_calloc(&bag, (size_t)N * (size_t)(K / 32) * sizeof(float));
        uint8_t  *w_q8   = mk_q8_0(&bag, &rng, N, K, 0.25f);
        CHECK(tripi_v4_dequant_rows_to_q8(rt, w_q8, GGML_T_Q8_0, rids, N, K, q8_out, d_f16) == 0, "dequant to q8");
        CHECK(tripi_v4_dequant_rows_to_q8_f32s(rt, w_q8, GGML_T_Q8_0, rids, N, K, q8_out, d_f32) == 0, "dequant to q8 f32s");
        CHECK(tripi_v4_bf16_to_q8(rt, w_bf, rids, N, K, q8_out, d_f16) == 0, "bf16 to q8");
    }

    /* FWHT involution: FWHT(FWHT(v)) == v (with & without signs) */
    {
        float *v0 = mk_f32(&bag, &rng, (size_t)4 * 64u, 1.0f);
        float *v1 = (float *)bag_calloc(&bag, (size_t)4 * 64u * sizeof(float));
        float *signs = (float *)bag_calloc(&bag, 64u * sizeof(float));
        for (int i = 0; i < 64; i++) signs[i] = (i & 1) ? -1.0f : 1.0f;
        memcpy(v1, v0, 4u * 64u * sizeof(float));
        tripi_v4_fwht_rows_f32(rt, v1, 4, 64, 32, NULL);
        tripi_v4_fwht_rows_f32(rt, v1, 4, 64, 32, NULL);
        CHECK(max_abs_diff(v0, v1, 4u * 64u) < 1e-4f, "FWHT involution");

        memcpy(v1, v0, 4u * 64u * sizeof(float));
        tripi_v4_fwht_rows_f32(rt, v1, 4, 64, 32, signs);
        /* Inverse of diag(s)*H is H*diag(s) -> apply FWHT then multiply by signs */
        tripi_v4_fwht_rows_f32(rt, v1, 4, 64, 32, NULL);
        for (int r = 0; r < 4; r++) {
            for (int c = 0; c < 64; c++) v1[r * 64 + c] *= signs[c];
        }
        CHECK(max_abs_diff(v0, v1, 4u * 64u) < 1e-4f, "FWHT signed involution");
    }

    /* Batched Stochastic Speculative Verify (F32 + F16) */
    {
        const int B = 2, V = 32, Ks = 4, Km = 3;
        float    *lg32 = mk_f32(&bag, &rng, (size_t)B * (size_t)Ks * (size_t)V, 1.5f);
        uint16_t *lg16 = (uint16_t *)bag_calloc(&bag, (size_t)B * (size_t)Ks * (size_t)V * sizeof(uint16_t));
        for (size_t i = 0; i < (size_t)B * Ks * V; i++) lg16[i] = f32_to_fp16(lg32[i]);
        /* Make batch 0 greedy match draft[0..1], reject draft[2] */
        lg32[0 * Ks * V + 0 * V + 5] = 20.0f; lg16[0 * Ks * V + 0 * V + 5] = f32_to_fp16(20.0f);
        lg32[0 * Ks * V + 1 * V + 9] = 20.0f; lg16[0 * Ks * V + 1 * V + 9] = f32_to_fp16(20.0f);
        lg32[0 * Ks * V + 2 * V + 12] = 20.0f; lg16[0 * Ks * V + 2 * V + 12] = f32_to_fp16(20.0f);

        int32_t k_draft[2]    = { 3, 2 };
        int32_t draft_toks[6] = { 5, 9, 3,  1, 2, 0 };
        float   temps[2]      = { 0.0f, 0.8f };
        int32_t top_ks[2]     = { 0, 8 };
        float   top_ps[2]     = { 1.0f, 0.9f };
        uint64_t rng32[2]     = { 12345ULL, 67890ULL };
        uint64_t rng16[2]     = { 12345ULL, 67890ULL };
        int32_t acc32[2] = {0}, bonus32[2] = {0};
        int32_t acc16[2] = {0}, bonus16[2] = {0};

        CHECK(tripi_v4_verify_stochastic_batch_f32(
                  rt, B, V, Ks, Km, 0, lg32, k_draft, draft_toks, NULL, NULL,
                  temps, top_ks, top_ps, rng32, acc32, bonus32) == 0, "verify f32");
        CHECK(acc32[0] == 2 && bonus32[0] == 12, "greedy verify f32 acc=%d bonus=%d", acc32[0], bonus32[0]);
        CHECK(acc32[1] >= 0 && acc32[1] <= 2 && bonus32[1] >= 0 && bonus32[1] < V, "stochastic verify f32");

        CHECK(tripi_v4_verify_stochastic_batch_f16(
                  rt, B, V, Ks, Km, 0, lg16, k_draft, draft_toks, NULL, NULL,
                  temps, top_ks, top_ps, rng16, acc16, bonus16) == 0, "verify f16");
        CHECK(acc16[0] == 2 && bonus16[0] == 12, "greedy verify f16 acc=%d bonus=%d", acc16[0], bonus16[0]);
        CHECK(acc16[1] >= 0 && acc16[1] <= 2 && bonus16[1] >= 0 && bonus16[1] < V, "stochastic verify f16");

        /* Small-batch stack fast-path (rt=NULL, B=1, total_rows=4 <= 64) + exact boundary (B=16, total_rows=64)
         * + dynamic heap fallback (B=17, total_rows=68 > 64) */
        {
            float sm_lg[4 * 32];
            for (int i = 0; i < 4 * 32; i++) sm_lg[i] = (float)(i % 17) * 0.1f;
            sm_lg[0 * 32 + 5] = 20.0f;
            sm_lg[1 * 32 + 6] = 20.0f;
            sm_lg[2 * 32 + 7] = 20.0f;
            sm_lg[3 * 32 + 11] = 20.0f;
            int32_t kd1[1] = { 3 }, dt1[3] = { 5, 6, 7 }, tk1[1] = { 16 }, acc1[1] = {0}, bon1[1] = {0};
            float tp1[1] = { 0.0f }, pp1[1] = { 0.9f };
            uint64_t rn1[1] = { 77ULL };
            CHECK(tripi_v4_verify_stochastic_batch_f32(
                      NULL, 1, 32, 4, 3, 0, sm_lg, kd1, dt1, NULL, NULL,
                      tp1, tk1, pp1, rn1, acc1, bon1) == 0, "small-batch verify f32 (rt=NULL)");
            CHECK(acc1[0] == 3 && bon1[0] == 11, "small-batch greedy f32 acc=%d bonus=%d", acc1[0], bon1[0]);

            const int B_cases[2] = { 16, 17 };
            for (int ci = 0; ci < 2; ci++) {
                const int Bc = B_cases[ci];
                float *blg = (float *)bag_calloc(&bag, (size_t)Bc * 4u * 32u * sizeof(float));
                int32_t kd_b[17], dt_b[17 * 3], tk_b[17], acc_b[17], bon_b[17];
                float tp_b[17], pp_b[17];
                uint64_t rn_b[17];
                for (int b = 0; b < Bc; b++) {
                    kd_b[b] = 3;
                    tk_b[b] = 8;
                    tp_b[b] = 0.0f;
                    pp_b[b] = 1.0f;
                    rn_b[b] = (uint64_t)(100 + b);
                    int32_t t0 = (b + 1) % 32, t1 = (b + 2) % 32, t2 = (b + 3) % 32, tb = (b + 4) % 32;
                    dt_b[b * 3 + 0] = t0;
                    dt_b[b * 3 + 1] = t1;
                    dt_b[b * 3 + 2] = (t2 + 1) % 32; /* force reject at j=2 */
                    blg[(b * 4 + 0) * 32 + t0] = 15.0f;
                    blg[(b * 4 + 1) * 32 + t1] = 15.0f;
                    blg[(b * 4 + 2) * 32 + t2] = 15.0f;
                    blg[(b * 4 + 3) * 32 + tb] = 15.0f;
                }
                CHECK(tripi_v4_verify_stochastic_batch_f32(
                          rt, Bc, 32, 4, 3, 0, blg, kd_b, dt_b, NULL, NULL,
                          tp_b, tk_b, pp_b, rn_b, acc_b, bon_b) == 0,
                      "verify batch B=%d", Bc);
                for (int b = 0; b < Bc; b++) {
                    CHECK(acc_b[b] == 2 && bon_b[b] == ((b + 3) % 32),
                          "verify batch B=%d b=%d acc=%d bon=%d", Bc, b, acc_b[b], bon_b[b]);
                }
            }
        }
    }

    tripi_runtime_destroy(rt);
    bag_free(&bag);
    printf("  [PASS] Suite 1: Packers, Linear, Dequant, FWHT & Stochastic Verify\n");
}

/* ============================================================================
 * Suite 2: Attention & Flash-Decode (F16, Q8_0, Q4_0, HAD4, K8V4_HAD, Ring, Paged)
 * ============================================================================ */
static void ref_attn_f64(
    const float *q, const float *k_f32, const float *v_f32, float *out,
    int NH, int NKV, int HD, int M, int pos0, int swa_window, int kv_sinks,
    float scale, int attn_mode, const uint8_t *block_mask
) {
    const int n_rep = NH / NKV;
    const int tot_len = pos0 + M;
    for (int m = 0; m < M; m++) {
        const int cur_pos = pos0 + m;
        for (int h = 0; h < NH; h++) {
            const int kvh = h / n_rep;
            const float *qh = q + ((size_t)m * NH + h) * HD;
            double scores[512];
            double mx = -1e300;
            for (int p = 0; p < tot_len; p++) {
                int vis = 0;
                if (attn_mode == 0) {
                    vis = (p <= cur_pos);
                } else if (attn_mode == 1) {
                    vis = 1;
                } else {
                    if (p < pos0) vis = 1;
                    else vis = (block_mask[m * M + (p - pos0)] != 0);
                }
                if (vis && swa_window > 0 && (cur_pos + 1) > swa_window) {
                    int s_eff = (kv_sinks > 0 && kv_sinks < swa_window) ? kv_sinks : 0;
                    int t0 = cur_pos + 1 - (swa_window - s_eff);
                    if (p >= s_eff && p < t0) vis = 0;
                }
                if (!vis) { scores[p] = -1e300; continue; }
                const float *kh = k_f32 + ((size_t)p * NKV + kvh) * HD;
                double dot = 0.0;
                for (int d = 0; d < HD; d++) dot += (double)qh[d] * (double)kh[d];
                scores[p] = dot * (double)scale;
                if (scores[p] > mx) mx = scores[p];
            }
            double sum = 0.0;
            for (int p = 0; p < tot_len; p++) {
                if (scores[p] > -1e200) { scores[p] = exp(scores[p] - mx); sum += scores[p]; }
                else scores[p] = 0.0;
            }
            double inv = (sum > 0.0) ? (1.0 / sum) : 0.0;
            float *oh = out + ((size_t)m * NH + h) * HD;
            for (int d = 0; d < HD; d++) {
                double acc = 0.0;
                for (int p = 0; p < tot_len; p++) {
                    if (scores[p] > 0.0) acc += (scores[p] * inv) * (double)v_f32[((size_t)p * NKV + kvh) * HD + d];
                }
                oh[d] = (float)acc;
            }
        }
    }
}

static void test_suite_2_attention_and_flash_decode(void) {
    TestBag bag = {0};
    uint64_t rng = 0x2222333344445555ULL;
    TriPiRuntime *rt = mk_runtime(2u);

    const int NH = 4, NKV = 2, HD = 32, TMAX = 350;
    const float scale = 1.0f / sqrtf((float)HD);
    float *k_f32 = mk_f32(&bag, &rng, (size_t)TMAX * NKV * HD, 0.5f);
    float *v_f32 = mk_f32(&bag, &rng, (size_t)TMAX * NKV * HD, 0.5f);
    uint16_t *k_f16 = (uint16_t *)bag_calloc(&bag, (size_t)TMAX * NKV * HD * sizeof(uint16_t));
    uint16_t *v_f16 = (uint16_t *)bag_calloc(&bag, (size_t)TMAX * NKV * HD * sizeof(uint16_t));
    for (size_t i = 0; i < (size_t)TMAX * NKV * HD; i++) {
        k_f16[i] = f32_to_fp16(k_f32[i]);
        v_f16[i] = f32_to_fp16(v_f32[i]);
        k_f32[i] = fp16_to_f32(k_f16[i]);
        v_f32[i] = fp16_to_f32(v_f16[i]);
    }

    /* 2A: Causal M=4, All-visible M=4, Custom Block-Mask M=4, SWA+sinks, and M=1 Flash-Decode (pos0=320) */
    {
        float *q4   = mk_f32(&bag, &rng, (size_t)4 * NH * HD, 0.5f);
        float *got  = (float *)bag_calloc(&bag, (size_t)4 * NH * HD * sizeof(float));
        float *ref  = (float *)bag_calloc(&bag, (size_t)4 * NH * HD * sizeof(float));

        CHECK(tripi_v4_attn_f16_run(rt, q4, k_f16, v_f16, got, NH, NKV, HD, 4, 24, 0, scale, 0, 0) == 0, "attn f16 causal");
        ref_attn_f64(q4, k_f32, v_f32, ref, NH, NKV, HD, 4, 24, 0, 0, scale, 0, NULL);
        CHECK(max_abs_diff(got, ref, (size_t)4 * NH * HD) < 2e-3f, "attn f16 causal parity");

        /* SWA + sinks */
        CHECK(tripi_v4_attn_f16_run(rt, q4, k_f16, v_f16, got, NH, NKV, HD, 4, 24, 8, scale, 2, 0) == 0, "attn f16 swa");
        ref_attn_f64(q4, k_f32, v_f32, ref, NH, NKV, HD, 4, 24, 8, 2, scale, 0, NULL);
        CHECK(max_abs_diff(got, ref, (size_t)4 * NH * HD) < 2e-3f, "attn f16 swa+sinks parity");

        /* Custom tree block mask */
        uint8_t bm[16] = {
            1, 0, 0, 0,
            1, 1, 0, 0,
            1, 0, 1, 0,
            1, 1, 0, 1
        };
        CHECK(tripi_v4_attn_f16_run_masked(rt, q4, k_f16, v_f16, got, NH, NKV, HD, 4, 20, 0, scale, 0, 0, 2, bm) == 0,
              "attn f16 custom mask");
        ref_attn_f64(q4, k_f32, v_f32, ref, NH, NKV, HD, 4, 20, 0, 0, scale, 2, bm);
        CHECK(max_abs_diff(got, ref, (size_t)4 * NH * HD) < 2e-3f, "attn f16 custom mask parity");

        /* Long-context M=1 Flash-Decode split-K (pos0=320) */
        CHECK(tripi_v4_attn_f16_run(rt, q4, k_f16, v_f16, got, NH, NKV, HD, 1, 320, 0, scale, 0, 0) == 0, "attn FD m1");
        ref_attn_f64(q4, k_f32, v_f32, ref, NH, NKV, HD, 1, 320, 0, 0, scale, 0, NULL);
        CHECK(max_abs_diff(got, ref, (size_t)NH * HD) < 2e-3f, "attn FD m1 parity");

        /* kv_min_pos skips prefix KV rows; default 0 keeps full causal attention. */
        {
            TriPiV4AttnParams ap;
            memset(&ap, 0, sizeof(ap));
            ap.q_all = q4;
            ap.k_cache = k_f16;
            ap.v_cache = v_f16;
            ap.out_all = got;
            ap.NH = NH; ap.NKV = NKV; ap.HD = HD; ap.M = 1; ap.pos0 = 24;
            ap.scale = scale; ap.kv_type = 0; ap.v_kv_type = -1;
            ap.kv_min_pos = 16;
            CHECK(tripi_v4_attn_run(rt, &ap) == 0, "attn kv_min_pos run");
            float *q_tail = q4;
            uint16_t *k_shift = k_f16 + (size_t)16 * NKV * HD;
            uint16_t *v_shift = v_f16 + (size_t)16 * NKV * HD;
            float *k_shift_f32 = k_f32 + (size_t)16 * NKV * HD;
            float *v_shift_f32 = v_f32 + (size_t)16 * NKV * HD;
            CHECK(tripi_v4_attn_f16_run(rt, q_tail, k_shift, v_shift, ref, NH, NKV, HD, 1, 8, 0, scale, 0, 0) == 0,
                  "attn kv_min_pos reference");
            (void)k_shift_f32;
            (void)v_shift_f32;
            CHECK(max_abs_diff(got, ref, (size_t)NH * HD) < 2e-3f, "attn kv_min_pos skips prefix");
        }
    }

    /* 2B: Quantized KV formats (Q8_0, Q4_0, HAD4, K8V4_HAD) + Ring KV + Paged M=1 */
    {
        const int L = 64;
        float *q1  = mk_f32(&bag, &rng, (size_t)NH * HD, 0.5f);
        float *ref = (float *)bag_calloc(&bag, (size_t)NH * HD * sizeof(float));
        float *got = (float *)bag_calloc(&bag, (size_t)NH * HD * sizeof(float));
        ref_attn_f64(q1, k_f32, v_f32, ref, NH, NKV, HD, 1, L - 1, 0, 0, scale, 0, NULL);

        const int fmts[4][2] = {
            { TRIPI_KV_Q8_0, TRIPI_KV_Q8_0 },
            { TRIPI_KV_Q4_0, TRIPI_KV_Q4_0 },
            { TRIPI_KV_HAD4, TRIPI_KV_HAD4 },
            { TRIPI_KV_Q8_0, TRIPI_KV_HAD4 }, /* K8V4_HAD! */
        };
        const float tols[4] = { 0.02f, 0.08f, 0.08f, 0.08f };
        for (int fc = 0; fc < 4; fc++) {
            int kt = fmts[fc][0], vt = fmts[fc][1];
            size_t kb = tripi_kv_had_head_bytes((uint32_t)HD, (TriPiKvFormat)kt);
            size_t vb = tripi_kv_had_head_bytes((uint32_t)HD, (TriPiKvFormat)vt);
            uint8_t *kc = (uint8_t *)bag_calloc(&bag, (size_t)L * NKV * kb);
            uint8_t *vc = (uint8_t *)bag_calloc(&bag, (size_t)L * NKV * vb);
            for (int p = 0; p < L; p++) {
                for (int h = 0; h < NKV; h++) {
                    const float *kf = k_f32 + ((size_t)p * NKV + h) * HD;
                    const float *vf = v_f32 + ((size_t)p * NKV + h) * HD;
                    uint8_t *kd = kc + ((size_t)p * NKV + h) * kb;
                    uint8_t *vd = vc + ((size_t)p * NKV + h) * vb;
                    CHECK(tripi_kv_had_quant_head(kf, HD, (TriPiKvFormat)kt, kd) == 0, "quant k");
                    CHECK(tripi_kv_had_quant_head(vf, HD, (TriPiKvFormat)vt, vd) == 0, "quant v");
                }
            }
            TriPiV4AttnParams ap;
            memset(&ap, 0, sizeof(ap));
            ap.q_all     = q1;
            ap.k_cache   = kc;
            ap.v_cache   = vc;
            ap.out_all   = got;
            ap.NH        = NH;
            ap.NKV       = NKV;
            ap.HD        = HD;
            ap.M         = 1;
            ap.pos0      = L - 1;
            ap.scale     = scale;
            ap.kv_type   = kt;
            ap.v_kv_type = vt;
            CHECK(tripi_v4_attn_run(rt, &ap) == 0, "attn_run kv=(%d,%d)", kt, vt);
            float err = max_abs_diff(got, ref, (size_t)NH * HD);
            CHECK(err < tols[fc], "attn kv=(%d,%d) err=%g tol=%g", kt, vt, err, tols[fc]);
        }

        /* Ring KV wrapping + Paged M=1 */
        {
            const int ring_cap = 20, ring_sinks = 4, logical_pos = 35;
            uint16_t *rk = (uint16_t *)bag_calloc(&bag, (size_t)ring_cap * NKV * HD * sizeof(uint16_t));
            uint16_t *rv = (uint16_t *)bag_calloc(&bag, (size_t)ring_cap * NKV * HD * sizeof(uint16_t));
            const int ring_tail = ring_cap - ring_sinks;
            for (int p = 0; p <= logical_pos; p++) {
                int slot = (p < ring_sinks) ? p : (ring_sinks + ((p - ring_sinks) % ring_tail));
                memcpy(rk + (size_t)slot * NKV * HD, k_f16 + (size_t)p * NKV * HD, (size_t)NKV * HD * sizeof(uint16_t));
                memcpy(rv + (size_t)slot * NKV * HD, v_f16 + (size_t)p * NKV * HD, (size_t)NKV * HD * sizeof(uint16_t));
            }
            TriPiV4AttnParams rp;
            memset(&rp, 0, sizeof(rp));
            rp.q_all         = q1;
            rp.k_cache       = rk;
            rp.v_cache       = rv;
            rp.out_all       = got;
            rp.NH            = NH;
            rp.NKV           = NKV;
            rp.HD            = HD;
            rp.M             = 1;
            rp.pos0          = logical_pos;
            rp.scale         = scale;
            rp.kv_type       = TRIPI_KV_F16;
            rp.v_kv_type     = -1;
            rp.kv_ring_cap   = ring_cap;
            rp.kv_ring_sinks = ring_sinks;
            CHECK(tripi_v4_attn_run(rt, &rp) == 0, "ring kv attn");
            for (int i = 0; i < NH * HD; i++) CHECK(isfinite(got[i]), "ring kv finite");

            /* Paged M=1 on linear F16 KV (select pages 0 and 1 out of 4) */
            TriPiV4AttnParams pp;
            memset(&pp, 0, sizeof(pp));
            pp.q_all     = q1;
            pp.k_cache   = k_f16;
            pp.v_cache   = v_f16;
            pp.out_all   = got;
            pp.NH        = NH;
            pp.NKV       = NKV;
            pp.HD        = HD;
            pp.M         = 1;
            pp.pos0      = 63;
            pp.scale     = scale;
            pp.kv_type   = TRIPI_KV_F16;
            pp.v_kv_type = -1;
            const uint32_t sel_pages[2] = { 0u, 1u };
            CHECK(tripi_v4_attn_run_m1_paged(rt, &pp, sel_pages, 2u) == 0, "paged m1 attn");
            for (int i = 0; i < NH * HD; i++) CHECK(isfinite(got[i]), "paged m1 finite");
        }
    }

    tripi_runtime_destroy(rt);
    bag_free(&bag);
    printf("  [PASS] Suite 2: Attention & Flash-Decode (F16/Q8_0/Q4_0/HAD4/K8V4_HAD/Ring/Paged)\n");
}

/* ============================================================================
 * Synthetic Family Builders (reused by Suites 3..12 and Suite 13 Dual-Runtime!)
 * ============================================================================ */

static TriPiV4Dense *build_dense_model(TestBag *bag, TriPiRuntime *rt, uint64_t seed) {
    uint64_t rng = seed;
    const int nl = 2, H = 64, NH = 4, NKV = 2, HD = 16, FF = 64, V = 32, tmax = 64;
    TriPiV4DenseLayer *layers = (TriPiV4DenseLayer *)bag_calloc(bag, (size_t)nl * sizeof(*layers));
    for (int l = 0; l < nl; l++) {
        layers[l].attn_norm = mk_ones(bag, (size_t)H, 1.0f);
        layers[l].ffn_norm  = mk_ones(bag, (size_t)H, 1.0f);
        layers[l].q_norm    = mk_ones(bag, (size_t)HD, 1.0f);
        layers[l].k_norm    = mk_ones(bag, (size_t)HD, 1.0f);
        layers[l].wq    = mk_q8_0(bag, &rng, NH * HD, H, 0.12f);  layers[l].tq = GGML_T_Q8_0;
        layers[l].wk    = mk_q8_0(bag, &rng, NKV * HD, H, 0.12f); layers[l].tk = GGML_T_Q8_0;
        layers[l].wv    = mk_q8_0(bag, &rng, NKV * HD, H, 0.12f); layers[l].tv = GGML_T_Q8_0;
        layers[l].wo    = mk_q8_0(bag, &rng, H, NH * HD, 0.12f);  layers[l].to = GGML_T_Q8_0;
        layers[l].wgate = mk_q8_0(bag, &rng, FF, H, 0.12f);       layers[l].tgate = GGML_T_Q8_0;
        layers[l].wup   = mk_q8_0(bag, &rng, FF, H, 0.12f);       layers[l].tup = GGML_T_Q8_0;
        layers[l].wdown = mk_q8_0(bag, &rng, H, FF, 0.12f);       layers[l].tdown = GGML_T_Q8_0;
    }
    TriPiV4DenseSpec spec;
    memset(&spec, 0, sizeof(spec));
    spec.nl = nl; spec.H = H; spec.NH = NH; spec.NKV = NKV; spec.HD = HD;
    spec.FF = FF; spec.vocab = V; spec.tmax = tmax;
    spec.rope_type = 1;
    spec.eps = 1e-5f;
    spec.rope_theta = 10000.0f;
    spec.tok_embd = mk_q8_0(bag, &rng, V, H, 0.25f);
    spec.tok_embd_type = GGML_T_Q8_0;
    spec.out_norm = mk_ones(bag, (size_t)H, 1.0f);
    spec.output_w = mk_q8_0(bag, &rng, V, H, 0.15f);
    spec.output_type = GGML_T_Q8_0;
    spec.layers = layers;

    TriPiV4Dense *d = NULL;
    CHECK(tripi_v4_dense_create(rt, &spec, &d) == 0 && d != NULL, "tripi_v4_dense_create");
    return d;
}

typedef enum {
    MOE_KIND_STANDARD = 0,
    MOE_KIND_PREATTN_RELU_SWA,
    MOE_KIND_SHORTCONV_LFM3,
    MOE_KIND_GDN_HDMD,
    MOE_KIND_LOOPRES,
    MOE_KIND_RELAY_GLIMMER,
    MOE_KIND_ZAYA15,
} MoeTestKind;

static TriPiV4Moe *build_moe_variant(
    TestBag *bag, TriPiRuntime *rt, uint64_t seed, MoeTestKind kind,
    int kv_type, int kv_window, int kv_sinks, int shortconv_l_cache
) {
    uint64_t rng = seed;
    const int nl  = (kind == MOE_KIND_LOOPRES) ? 4 : 2;
    const int H   = 64;
    const int NH  = 4, NKV = 2, HD = 32;
    const int NE  = 4, TOPK = (kind == MOE_KIND_ZAYA15) ? 1 : 2;
    const int FF  = 64;
    const int V   = 32, tmax = 64;
    const int q_dim  = NH * HD;
    const int kv_dim = NKV * HD;
    const int gdn_nk = 2, gdn_nv = 4, gdn_dk = 16, gdn_dv = 16, gdn_dconv = 4;
    const int gdn_c  = 2 * gdn_nk * gdn_dk + gdn_nv * gdn_dv;
    const int gdn_z  = gdn_nv * gdn_dv;

    TriPiV4MoeLayer *layers = (TriPiV4MoeLayer *)bag_calloc(bag, (size_t)nl * sizeof(*layers));
    const size_t gate_rb = tripi_ggml_row_bytes(GGML_T_Q8_0, H);
    const size_t down_rb = tripi_ggml_row_bytes(GGML_T_Q8_0, FF);

    for (int l = 0; l < nl; l++) {
        TriPiV4MoeLayer *L = &layers[l];
        L->attn_norm = mk_ones(bag, (size_t)H, 1.0f);
        L->ffn_norm  = mk_ones(bag, (size_t)H, 1.0f);
        L->use_rope  = 1;
        L->ff_exp    = FF;

        if (kind == MOE_KIND_SHORTCONV_LFM3 || kind == MOE_KIND_RELAY_GLIMMER) {
            L->post_attn_norm = mk_ones(bag, (size_t)H, 1.0f);
            L->post_ffw_norm  = mk_ones(bag, (size_t)H, 1.0f);
        }

        if (kind == MOE_KIND_SHORTCONV_LFM3 && l == 0) {
            L->is_conv = 1;
            L->wq = mk_q8_0(bag, &rng, 3 * H, H, 0.1f); L->tq = GGML_T_Q8_0;
            L->wo = mk_q8_0(bag, &rng, H, H, 0.1f);     L->to = GGML_T_Q8_0;
            L->conv_w = mk_f32(bag, &rng, (size_t)shortconv_l_cache * (size_t)H, 0.25f);
        } else if (kind == MOE_KIND_GDN_HDMD && l == 0) {
            L->is_conv = 2;
            L->wq = mk_q8_0(bag, &rng, gdn_c, H, 0.1f); L->tq = GGML_T_Q8_0;
            L->wk = mk_q8_0(bag, &rng, gdn_z, H, 0.1f); L->tk = GGML_T_Q8_0;
            L->wo = mk_q8_0(bag, &rng, H, gdn_z, 0.1f); L->to = GGML_T_Q8_0;
            L->conv_w      = mk_f32(bag, &rng, (size_t)gdn_c * (size_t)gdn_dconv, 0.2f);
            L->ssm_alpha_w = mk_q8_0(bag, &rng, gdn_nv, H, 0.1f); L->t_alpha = GGML_T_Q8_0;
            L->ssm_beta_w  = mk_q8_0(bag, &rng, gdn_nv, H, 0.1f); L->t_beta  = GGML_T_Q8_0;
            L->ssm_a       = mk_ones(bag, (size_t)gdn_nv, -0.5f);
            L->ssm_dt_bias = mk_ones(bag, (size_t)gdn_nv, 0.1f);
            L->ssm_norm    = mk_ones(bag, (size_t)gdn_dv, 1.0f);
        } else if (kind == MOE_KIND_ZAYA15 && l == 0) {
            const int n_qk = q_dim + kv_dim;
            const int n_group = NH + NKV;
            L->is_conv = 3;
            L->wq = mk_q8_0(bag, &rng, q_dim, H, 0.1f);  L->tq = GGML_T_Q8_0;
            L->wk = mk_q8_0(bag, &rng, kv_dim, H, 0.1f); L->tk = GGML_T_Q8_0;
            L->wv = mk_q8_0(bag, &rng, kv_dim, H, 0.1f); L->tv = GGML_T_Q8_0;
            L->wo = mk_q8_0(bag, &rng, H, q_dim, 0.1f);  L->to = GGML_T_Q8_0;
            L->conv_w         = mk_f32(bag, &rng, 2u * (size_t)n_qk, 0.2f);
            L->cca_conv_dw_b  = mk_f32(bag, &rng, (size_t)n_qk, 0.05f);
            L->cca_conv_grp_w = mk_f32(bag, &rng, 2u * (size_t)n_group * (size_t)HD * (size_t)HD, 0.05f);
            L->cca_conv_grp_b = mk_f32(bag, &rng, (size_t)n_qk, 0.02f);
            L->cca_temp       = mk_ones(bag, (size_t)NH, 1.0f);
        } else {
            L->is_conv = 0;
            int q_out = (kind == MOE_KIND_GDN_HDMD) ? (2 * q_dim) : q_dim;
            L->wq = mk_q8_0(bag, &rng, q_out, H, 0.1f);  L->tq = GGML_T_Q8_0;
            L->wk = mk_q8_0(bag, &rng, kv_dim, H, 0.1f); L->tk = GGML_T_Q8_0;
            L->wv = mk_q8_0(bag, &rng, kv_dim, H, 0.1f); L->tv = GGML_T_Q8_0;
            L->wo = mk_q8_0(bag, &rng, H, q_dim, 0.1f);  L->to = GGML_T_Q8_0;
            L->q_norm = mk_ones(bag, (size_t)HD, 1.0f);
            L->k_norm = mk_ones(bag, (size_t)HD, 1.0f);
            if (kind == MOE_KIND_SHORTCONV_LFM3) {
                L->wattn_gate = mk_q8_0(bag, &rng, NH, H, 0.1f);
                L->tattn_gate = GGML_T_Q8_0;
            }
            if (kind == MOE_KIND_PREATTN_RELU_SWA && l == 0) {
                L->is_swa = 1;
            }
        }

        if (kind == MOE_KIND_ZAYA15) {
            const int RH = 16;
            L->attn_res_hs = mk_ones(bag, (size_t)H, 1.0f);
            L->attn_res_s  = mk_ones(bag, (size_t)H, 1.0f);
            L->attn_res_b  = mk_f32(bag, &rng, (size_t)H, 0.02f);
            L->ffn_res_hs  = mk_ones(bag, (size_t)H, 1.0f);
            L->ffn_res_s   = mk_ones(bag, (size_t)H, 1.0f);
            L->ffn_res_b   = mk_f32(bag, &rng, (size_t)H, 0.02f);
            L->router_w     = mk_f32(bag, &rng, (size_t)RH * H, 0.15f);
            L->router_inp_b = mk_f32(bag, &rng, (size_t)RH, 0.05f);
            L->router_eda   = mk_ones(bag, (size_t)RH, 0.25f);
            L->router_norm  = mk_ones(bag, (size_t)RH, 1.0f);
            L->router_fc1_w = mk_f32(bag, &rng, (size_t)RH * RH, 0.15f);
            L->router_fc1_b = mk_f32(bag, &rng, (size_t)RH, 0.02f);
            L->router_fc2_w = mk_f32(bag, &rng, (size_t)RH * RH, 0.15f);
            L->router_fc2_b = mk_f32(bag, &rng, (size_t)RH, 0.02f);
            L->router_out_w = mk_f32(bag, &rng, (size_t)(NE + 1) * RH, 0.15f);
            L->router_bias  = mk_f32(bag, &rng, (size_t)(NE + 1), 0.05f);
            /* Bias skip class negative so an expert is normally selected */
            ((float *)L->router_bias)[NE] = -2.0f;
        } else {
            L->router_w = mk_f32(bag, &rng, (size_t)NE * H, 0.15f);
            if (kind == MOE_KIND_SHORTCONV_LFM3) {
                L->router_bias = mk_f32(bag, &rng, (size_t)NE, 0.05f);
            }
        }

        if (kind == MOE_KIND_LOOPRES && l == 0) {
            /* Mix dense FFN + MoE layers in LoopRes */
            L->is_dense_ffn = 1;
            L->wgate_exps = mk_q8_0(bag, &rng, FF, H, 0.1f); L->tgate = GGML_T_Q8_0;
            L->wup_exps   = mk_q8_0(bag, &rng, FF, H, 0.1f); L->tup   = GGML_T_Q8_0;
            L->wdown_exps = mk_q8_0(bag, &rng, H, FF, 0.1f); L->tdown = GGML_T_Q8_0;
        } else {
            L->is_dense_ffn = 0;
            L->gate_stride = (uint64_t)FF * (uint64_t)gate_rb;
            L->up_stride   = (uint64_t)FF * (uint64_t)gate_rb;
            L->down_stride = (uint64_t)H  * (uint64_t)down_rb;
            L->wgate_exps = mk_q8_0(bag, &rng, NE * FF, H, 0.1f); L->tgate = GGML_T_Q8_0;
            L->wup_exps   = mk_q8_0(bag, &rng, NE * FF, H, 0.1f); L->tup   = GGML_T_Q8_0;
            L->wdown_exps = mk_q8_0(bag, &rng, NE * H, FF, 0.1f); L->tdown = GGML_T_Q8_0;
        }

        if (kind == MOE_KIND_STANDARD || kind == MOE_KIND_GDN_HDMD) {
            L->shexp_ff       = 32;
            L->shexp_gate_inp = mk_f32(bag, &rng, (size_t)H, 0.1f);
            L->wshexp_gate    = mk_q8_0(bag, &rng, 32, H, 0.1f); L->tshexp_gate = GGML_T_Q8_0;
            L->wshexp_up      = mk_q8_0(bag, &rng, 32, H, 0.1f); L->tshexp_up   = GGML_T_Q8_0;
            L->wshexp_down    = mk_q8_0(bag, &rng, H, 32, 0.1f); L->tshexp_down = GGML_T_Q8_0;
        }
    }

    TriPiV4MoeSpec spec;
    memset(&spec, 0, sizeof(spec));
    spec.nl = nl; spec.H = H; spec.NH = NH; spec.NKV = NKV; spec.HD = HD;
    spec.NE = NE; spec.TOPK = TOPK; spec.FF = FF; spec.vocab = V; spec.tmax = tmax;
    spec.rope_type = 1;
    spec.eps = 1e-5f;
    spec.rope_theta = 10000.0f;
    spec.rope_theta_swa = 10000.0f;
    spec.norm_topk_prob = 1;
    spec.tok_embd = mk_q8_0(bag, &rng, V, H, 0.25f);
    spec.tok_embd_type = GGML_T_Q8_0;
    spec.out_norm = mk_ones(bag, (size_t)H, 1.0f);
    spec.output_w = mk_q8_0(bag, &rng, V, H, 0.15f);
    spec.output_type = GGML_T_Q8_0;
    spec.layers = layers;

    if (kind == MOE_KIND_PREATTN_RELU_SWA) {
        spec.pre_attn_router = 1;
        spec.act_type        = 1; /* ReLU */
        spec.router_func     = 1; /* Sigmoid */
        spec.swa_window      = 4;
    } else if (kind == MOE_KIND_SHORTCONV_LFM3) {
        spec.attn_q_gated      = 3;
        spec.shortconv_l_cache = shortconv_l_cache;
        spec.rope_freq_factors = mk_ones(bag, (size_t)(HD / 2), 1.0f);
    } else if (kind == MOE_KIND_GDN_HDMD) {
        spec.attn_q_gated = 1;
        spec.gdn_nk = gdn_nk; spec.gdn_nv = gdn_nv;
        spec.gdn_dk = gdn_dk; spec.gdn_dv = gdn_dv;
        spec.gdn_dconv = gdn_dconv;
    } else if (kind == MOE_KIND_RELAY_GLIMMER) {
        spec.relay_after_layer       = 0;
        spec.relay_w                 = mk_q8_0(bag, &rng, H, H, 0.1f);
        spec.relay_type              = GGML_T_Q8_0;
        spec.relay_b                 = mk_f32(bag, &rng, (size_t)H, 0.02f);
        spec.num_loops               = 2;
        spec.embd_rms_norm           = 1;
        spec.post_norm_eps           = 1e-5f;
        spec.logit_scale             = 0.85f;
        spec.final_logit_softcapping = 30.0f;
    } else if (kind == MOE_KIND_ZAYA15) {
        spec.router_type    = 1;
        spec.router_hidden  = 16;
        spec.res_scale_in_w = mk_ones(bag, (size_t)H, 1.0f);
        spec.res_scale_in_b = mk_f32(bag, &rng, (size_t)H, 0.02f);
    }

    TriPiV4Moe *m = NULL;
    CHECK(tripi_v4_moe_create_kv(rt, &spec, kv_type, kv_window, kv_sinks, &m) == 0 && m != NULL,
          "tripi_v4_moe_create_kv kind=%d", (int)kind);
    return m;
}

static TriPiV4Q4 *build_qwen4_model(TestBag *bag, TriPiRuntime *rt, uint64_t seed, int kv_type) {
    uint64_t rng = seed;
    const int nl = 2, has_mtp = 1, n_all = nl + has_mtp;
    const int H = 64, HC = 4, HC_LR = 16, D = HC * H;
    const int NH = 4, NKV = 2, HD = 32, rope_dim = 16;
    const int NE = 4, TOPK = 2, FF = 64, V = 32, tmax = 64;
    const int gdn_nk = 2, gdn_nv = 4, gdn_dk = 16, gdn_dv = 16, gdn_dconv = 4;
    const int gdn_c = 2 * gdn_nk * gdn_dk + gdn_nv * gdn_dv;
    const int gdn_z = gdn_nv * gdn_dv;
    const int q_dim = NH * HD, kv_dim = NKV * HD;

    TriPiV4Q4Layer *layers = (TriPiV4Q4Layer *)bag_calloc(bag, (size_t)n_all * sizeof(*layers));
    const size_t gate_rb = tripi_ggml_row_bytes(GGML_T_Q8_0, H);
    const size_t down_rb = tripi_ggml_row_bytes(GGML_T_Q8_0, FF);

    for (int l = 0; l < n_all; l++) {
        TriPiV4Q4Layer *L = &layers[l];
        L->hc_attn_norm   = mk_ones(bag, (size_t)D, 1.0f);
        L->hc_attn_di     = mk_q8_0(bag, &rng, HC_LR + HC, D, 0.08f); L->t_hc_attn_di = GGML_T_Q8_0;
        L->hc_attn_down   = mk_q8_0(bag, &rng, HC_LR, D, 0.08f);      L->t_hc_attn_down = GGML_T_Q8_0;
        L->hc_attn_inject = mk_q8_0(bag, &rng, HC, D, 0.08f);         L->t_hc_attn_inject = GGML_T_Q8_0;
        L->hc_attn_up     = (const uint8_t *)mk_f32(bag, &rng, (size_t)D * HC_LR, 0.08f); L->t_hc_attn_up = GGML_T_F32;

        L->hc_ffn_norm   = mk_ones(bag, (size_t)D, 1.0f);
        L->hc_ffn_di     = mk_q8_0(bag, &rng, HC_LR + HC, D, 0.08f); L->t_hc_ffn_di = GGML_T_Q8_0;
        L->hc_ffn_down   = mk_q8_0(bag, &rng, HC_LR, D, 0.08f);      L->t_hc_ffn_down = GGML_T_Q8_0;
        L->hc_ffn_inject = mk_q8_0(bag, &rng, HC, D, 0.08f);         L->t_hc_ffn_inject = GGML_T_Q8_0;
        L->hc_ffn_up     = (const uint8_t *)mk_f32(bag, &rng, (size_t)D * HC_LR, 0.08f); L->t_hc_ffn_up = GGML_T_F32;

        if (l == 0) {
            /* GDN recurrent layer */
            L->is_recr = 1;
            L->wqkv_z      = mk_q8_0(bag, &rng, gdn_c + gdn_z, H, 0.1f); L->t_qkv_z   = GGML_T_Q8_0;
            L->wba         = mk_q8_0(bag, &rng, 2 * gdn_nv, H, 0.1f);    L->t_ba      = GGML_T_Q8_0;
            L->ssm_out     = mk_q8_0(bag, &rng, H, gdn_z, 0.1f);         L->t_ssm_out = GGML_T_Q8_0;
            L->conv_w      = mk_f32(bag, &rng, (size_t)gdn_c * (size_t)gdn_dconv, 0.2f);
            L->ssm_a       = mk_ones(bag, (size_t)gdn_nv, -0.5f);
            L->ssm_dt_bias = mk_ones(bag, (size_t)gdn_nv, 0.1f);
            L->ssm_norm    = mk_ones(bag, (size_t)gdn_dv, 1.0f);
        } else {
            /* QSA Gated Full Attention (layer 1 AND MTP layer 2) */
            L->is_recr = 0;
            L->wq = mk_q8_0(bag, &rng, 2 * q_dim, H, 0.1f); L->tq = GGML_T_Q8_0;
            L->wk = mk_q8_0(bag, &rng, kv_dim, H, 0.1f);    L->tk = GGML_T_Q8_0;
            L->wv = mk_q8_0(bag, &rng, kv_dim, H, 0.1f);    L->tv = GGML_T_Q8_0;
            L->wo = mk_q8_0(bag, &rng, H, q_dim, 0.1f);     L->to = GGML_T_Q8_0;
            L->q_norm = mk_ones(bag, (size_t)HD, 1.0f);
            L->k_norm = mk_ones(bag, (size_t)HD, 1.0f);
        }

        L->router_w    = mk_f32(bag, &rng, (size_t)NE * H, 0.15f);
        L->gate_stride = (uint64_t)FF * (uint64_t)gate_rb;
        L->up_stride   = (uint64_t)FF * (uint64_t)gate_rb;
        L->down_stride = (uint64_t)H  * (uint64_t)down_rb;
        L->wgate_exps  = mk_q8_0(bag, &rng, NE * FF, H, 0.1f); L->tgate = GGML_T_Q8_0;
        L->wup_exps    = mk_q8_0(bag, &rng, NE * FF, H, 0.1f); L->tup   = GGML_T_Q8_0;
        L->wdown_exps  = mk_q8_0(bag, &rng, NE * H, FF, 0.1f); L->tdown = GGML_T_Q8_0;

        L->shexp_ff       = 32;
        L->shexp_gate_inp = mk_f32(bag, &rng, (size_t)H, 0.1f);
        L->wshexp_gate    = mk_q8_0(bag, &rng, 32, H, 0.1f); L->tshexp_gate = GGML_T_Q8_0;
        L->wshexp_up      = mk_q8_0(bag, &rng, 32, H, 0.1f); L->tshexp_up   = GGML_T_Q8_0;
        L->wshexp_down    = mk_q8_0(bag, &rng, H, 32, 0.1f); L->tshexp_down = GGML_T_Q8_0;
    }

    TriPiV4Q4Spec spec;
    memset(&spec, 0, sizeof(spec));
    spec.nl = nl; spec.has_mtp = has_mtp;
    spec.H = H; spec.HC = HC; spec.HC_LR = HC_LR;
    spec.NH = NH; spec.NKV = NKV; spec.HD = HD; spec.rope_dim = rope_dim;
    spec.NE = NE; spec.TOPK = TOPK; spec.FF = FF; spec.vocab = V; spec.tmax = tmax;
    spec.gdn_nk = gdn_nk; spec.gdn_nv = gdn_nv;
    spec.gdn_dk = gdn_dk; spec.gdn_dv = gdn_dv; spec.gdn_dconv = gdn_dconv;
    spec.eps = 1e-5f;
    spec.rope_theta = 10000.0f;
    spec.ple_fd = -1;
    spec.ple_conv_k = 2;
    spec.ple_ngram  = 2;
    spec.tok_embd = mk_q8_0(bag, &rng, V, H, 0.25f); spec.tok_embd_type = GGML_T_Q8_0;
    spec.hc_head_norm = mk_ones(bag, (size_t)D, 1.0f);
    spec.hc_head_down = mk_q8_0(bag, &rng, HC_LR, D, 0.08f); spec.t_hc_head_down = GGML_T_Q8_0;
    spec.hc_head_up   = (const uint8_t *)mk_f32(bag, &rng, (size_t)D * HC_LR, 0.08f); spec.t_hc_head_up = GGML_T_F32;
    spec.output_w     = mk_q8_0(bag, &rng, V, H, 0.15f); spec.output_type = GGML_T_Q8_0;

    /* Native MTP projection + head norm */
    spec.mtp_eh_proj      = mk_q8_0(bag, &rng, H, 2 * H, 0.1f); spec.t_mtp_eh_proj = GGML_T_Q8_0;
    spec.mtp_enorm        = mk_ones(bag, (size_t)H, 1.0f);
    spec.mtp_hnorm        = mk_ones(bag, (size_t)D, 1.0f);
    spec.mtp_hc_head_norm = mk_ones(bag, (size_t)D, 1.0f);
    spec.mtp_hc_head_down = mk_q8_0(bag, &rng, HC_LR, D, 0.08f); spec.t_mtp_hc_head_down = GGML_T_Q8_0;
    spec.mtp_hc_head_up   = (const uint8_t *)mk_f32(bag, &rng, (size_t)D * HC_LR, 0.08f); spec.t_mtp_hc_head_up = GGML_T_F32;
    spec.layers = layers;

    TriPiV4Q4 *q4 = NULL;
    CHECK(tripi_v4_q4_create_kv(rt, &spec, kv_type, &q4) == 0 && q4 != NULL, "tripi_v4_q4_create_kv");
    return q4;
}

static TriPiV4GptOss *build_gptoss_model(TestBag *bag, TriPiRuntime *rt, uint64_t seed) {
    uint64_t rng = seed;
    const int nl = 3, H = 64, NH = 4, NKV = 2, HD = 16, NE = 4, TOPK = 2, FF = 64, V = 32, tmax = 64;
    const int q_dim = NH * HD, kv_dim = NKV * HD;
    const size_t mx_rb_h  = tripi_ggml_row_bytes(GGML_T_MXFP4, H);
    const size_t mx_rb_ff = tripi_ggml_row_bytes(GGML_T_MXFP4, FF);

    TriPiV4GptOssLayer *layers = (TriPiV4GptOssLayer *)bag_calloc(bag, (size_t)nl * sizeof(*layers));
    for (int l = 0; l < nl; l++) {
        TriPiV4GptOssLayer *L = &layers[l];
        L->attn_norm      = mk_ones(bag, (size_t)H, 1.0f);
        L->post_attn_norm = mk_ones(bag, (size_t)H, 1.0f);
        L->wq = mk_q8_0(bag, &rng, q_dim, H, 0.1f);  L->tq = GGML_T_Q8_0; L->bq = mk_f32(bag, &rng, (size_t)q_dim, 0.05f);
        L->wk = mk_q8_0(bag, &rng, kv_dim, H, 0.1f); L->tk = GGML_T_Q8_0; L->bk = mk_f32(bag, &rng, (size_t)kv_dim, 0.05f);
        L->wv = mk_q8_0(bag, &rng, kv_dim, H, 0.1f); L->tv = GGML_T_Q8_0; L->bv = mk_f32(bag, &rng, (size_t)kv_dim, 0.05f);
        L->wo = mk_q8_0(bag, &rng, H, q_dim, 0.1f);  L->to = GGML_T_Q8_0; L->bo = mk_f32(bag, &rng, (size_t)H, 0.05f);
        L->attn_sinks = mk_f32(bag, &rng, (size_t)NH, 0.5f);
        L->router_w   = mk_f32(bag, &rng, (size_t)NE * H, 0.15f);
        L->router_b   = mk_f32(bag, &rng, (size_t)NE, 0.05f);
        L->is_swa     = (l == 1) ? 0 : 1;
        L->tgate      = GGML_T_MXFP4;
        L->tup        = GGML_T_MXFP4;
        L->tdown      = GGML_T_MXFP4;
        L->gate_stride = (size_t)FF * mx_rb_h;
        L->up_stride   = (size_t)FF * mx_rb_h;
        L->down_stride = (size_t)H  * mx_rb_ff;
        L->wgate_exps = mk_mxfp4(bag, &rng, NE * FF, H);
        L->wup_exps   = mk_mxfp4(bag, &rng, NE * FF, H);
        L->wdown_exps = mk_mxfp4(bag, &rng, NE * H, FF);
        L->bgate_exps = mk_f32(bag, &rng, (size_t)NE * FF, 0.05f);
        L->bup_exps   = mk_f32(bag, &rng, (size_t)NE * FF, 0.05f);
        L->bdown_exps = mk_f32(bag, &rng, (size_t)NE * H,  0.05f);
    }

    TriPiV4GptOssSpec spec;
    memset(&spec, 0, sizeof(spec));
    spec.nl = nl; spec.H = H; spec.NH = NH; spec.NKV = NKV; spec.HD = HD;
    spec.NE = NE; spec.TOPK = TOPK; spec.FF = FF; spec.vocab = V; spec.tmax = tmax;
    spec.swa_window = 4;
    spec.eps = 1e-5f;
    spec.rope_theta = 150000.0f;
    spec.rope_factor = 2.0f;
    spec.rope_orig_ctx = 32;
    spec.yarn_beta_fast = 32.0f;
    spec.yarn_beta_slow = 1.0f;
    spec.yarn_attn_factor = 1.0f;
    spec.yarn_log_mul = 0.1f;
    spec.tok_embd = mk_q8_0(bag, &rng, V, H, 0.25f); spec.tok_embd_type = GGML_T_Q8_0;
    spec.output_norm = mk_ones(bag, (size_t)H, 1.0f);
    spec.output_w = mk_q8_0(bag, &rng, V, H, 0.15f); spec.output_type = GGML_T_Q8_0;
    spec.tap_layers[0] = 0; spec.tap_layers[1] = 1; spec.tap_layers[2] = 2;
    spec.layers = layers;

    TriPiV4GptOss *go = NULL;
    CHECK(tripi_v4_gptoss_create(rt, &spec, &go) == TRIPI_OK && go != NULL, "tripi_v4_gptoss_create");
    return go;
}

static TriPiV4Eagle3 *build_eagle3_model(TestBag *bag, TriPiRuntime *rt, uint64_t seed) {
    uint64_t rng = seed;
    const int H = 64, H_in_enc = 3 * H, FF = 64, NH = 4, NKV = 2, HD = 16, V = 32, tmax = 64;
    const int q_dim = NH * HD, kv_dim = NKV * HD;

    TriPiV4Eagle3Spec spec;
    memset(&spec, 0, sizeof(spec));
    spec.H = H; spec.H_in_enc = H_in_enc; spec.FF = FF;
    spec.NH = NH; spec.NKV = NKV; spec.HD = HD; spec.vocab = V; spec.tmax = tmax;
    spec.norm_before_fc = 1;
    spec.norm_before_residual = 1;
    spec.eps = 1e-5f;
    spec.rope_theta = 150000.0f;
    spec.rope_factor = 2.0f;
    spec.rope_orig_ctx = 32;
    spec.yarn_beta_fast = 32.0f;
    spec.yarn_beta_slow = 1.0f;
    spec.yarn_attn_factor = 1.0f;
    spec.yarn_log_mul = 0.1f;
    spec.tok_embd    = mk_q8_0(bag, &rng, V, H, 0.25f);       spec.tok_embd_type = GGML_T_Q8_0;
    spec.enc_norm    = mk_ones(bag, (size_t)H_in_enc, 1.0f);
    spec.fc_w        = mk_q8_0(bag, &rng, H, H_in_enc, 0.1f); spec.t_fc = GGML_T_Q8_0;
    spec.attn_norm   = mk_ones(bag, (size_t)H, 1.0f);
    spec.attn_norm_2 = mk_ones(bag, (size_t)H, 1.0f);
    spec.wq = mk_q8_0(bag, &rng, q_dim,  2 * H, 0.1f); spec.tq = GGML_T_Q8_0;
    spec.wk = mk_q8_0(bag, &rng, kv_dim, 2 * H, 0.1f); spec.tk = GGML_T_Q8_0;
    spec.wv = mk_q8_0(bag, &rng, kv_dim, 2 * H, 0.1f); spec.tv = GGML_T_Q8_0;
    spec.wo = mk_q8_0(bag, &rng, H, q_dim, 0.1f);      spec.to = GGML_T_Q8_0;
    spec.ffn_norm    = mk_ones(bag, (size_t)H, 1.0f);
    spec.wgate = mk_q8_0(bag, &rng, FF, H, 0.1f); spec.tgate = GGML_T_Q8_0;
    spec.wup   = mk_q8_0(bag, &rng, FF, H, 0.1f); spec.tup   = GGML_T_Q8_0;
    spec.wdown = mk_q8_0(bag, &rng, H, FF, 0.1f); spec.tdown = GGML_T_Q8_0;
    spec.output_norm = mk_ones(bag, (size_t)H, 1.0f);
    spec.output_w    = mk_q8_0(bag, &rng, V, H, 0.15f); spec.t_output = GGML_T_Q8_0;

    TriPiV4Eagle3 *e3 = NULL;
    CHECK(tripi_v4_eagle3_create(rt, &spec, &e3) == TRIPI_OK && e3 != NULL, "tripi_v4_eagle3_create");
    return e3;
}

/* ============================================================================
 * Suite 3: Dense GQA
 * ============================================================================ */
static void test_suite_3_dense_gqa(void) {
    TestBag bag = {0};
    TriPiRuntime *rt = mk_runtime(2u);
    TriPiV4Dense *d = build_dense_model(&bag, rt, 0x33330001ULL);

    const int32_t toks[6] = { 1, 5, 9, 13, 17, 21 };
    float h_pf[64], h_st[64], lg_pf[32], lg_st[32];

    int32_t t_pf = tripi_v4_dense_prefill(d, toks, 6, 0, h_pf, 1);
    CHECK(t_pf >= 0 && t_pf < 32, "dense prefill tok=%d", t_pf);
    tripi_v4_dense_logits(d, h_pf, lg_pf);
    CHECK(argmax_f32(lg_pf, 32) == t_pf, "dense prefill argmax match");

    /* Token-by-token step replay must match prefill */
    tripi_v4_dense_reset_kv(d);
    int32_t t_st = -1;
    for (int i = 0; i < 6; i++) {
        float bv = 0.0f;
        t_st = tripi_v4_dense_step(d, toks[i], i, h_st, 0, 32, &bv);
    }
    tripi_v4_dense_logits(d, h_st, lg_st);
    CHECK(max_abs_diff(lg_pf, lg_st, 32u) < 5e-3f, "dense prefill vs step logits parity");
    CHECK(t_st == t_pf, "dense prefill vs step token parity");

    /* body_step + head_slice */
    tripi_v4_dense_reset_kv(d);
    CHECK(tripi_v4_dense_prefill(d, toks, 5, 0, NULL, 0) == -1, "dense prefill do_head=0");
    float x_raw[64], h_nrm[64];
    tripi_v4_dense_body_step(d, toks[5], 5, x_raw, h_nrm);
    float hv = 0.0f; int32_t hid = -1;
    tripi_v4_dense_head_slice(d, h_nrm, 0, 32, &hv, &hid);
    CHECK(hid == t_pf && isfinite(hv), "dense body_step + head_slice parity");

    /* LoRA attach + scale delta + scale=0 restoration */
    uint64_t lrng = 0x33339999ULL;
    TriPiLoraLayer ll[2];
    memset(ll, 0, sizeof(ll));
    for (int l = 0; l < 2; l++) {
        TriPiLoraMatrix *mq = &ll[l].slot[TRIPI_LORA_Q];
        mq->rank    = 4;
        mq->in_dim  = 64;
        mq->out_dim = 64;
        mq->fmt     = 0; /* F32 */
        mq->a       = (const uint8_t *)mk_f32(&bag, &lrng, 4u * 64u, 0.25f);
        mq->b       = (const uint8_t *)mk_f32(&bag, &lrng, 64u * 4u, 0.25f);
    }
    TriPiLoraSpec lspec;
    memset(&lspec, 0, sizeof(lspec));
    lspec.nl               = 2;
    lspec.active_slot_mask = (1u << TRIPI_LORA_Q);
    lspec.layers           = ll;
    CHECK(tripi_v4_dense_set_lora(d, &lspec) == 0, "dense set_lora");
    tripi_v4_dense_reset_kv(d);
    float h_lora[64], lg_lora[32];
    (void)tripi_v4_dense_prefill(d, toks, 6, 0, h_lora, 1);
    tripi_v4_dense_logits(d, h_lora, lg_lora);
    CHECK(max_abs_diff(lg_pf, lg_lora, 32u) > 1e-4f, "dense LoRA changes logits");

    CHECK(tripi_v4_dense_set_lora_scale(d, 0.0f) == 0, "dense lora scale=0");
    tripi_v4_dense_reset_kv(d);
    (void)tripi_v4_dense_prefill(d, toks, 6, 0, h_lora, 1);
    tripi_v4_dense_logits(d, h_lora, lg_lora);
    CHECK(max_abs_diff(lg_pf, lg_lora, 32u) < 1e-4f, "dense LoRA scale=0 restores baseline");

    /* Head-only fixture (tok_embd == NULL, matching test_quant.c): create + head_slice/logits succeed;
     * token-ID prefill/step return -1 cleanly without NULL dereference. */
    {
        uint64_t hrng = 0x3333CAFEULL;
        TriPiV4DenseLayer dummy_layer;
        memset(&dummy_layer, 0, sizeof(dummy_layer));
        TriPiV4DenseSpec ho_spec;
        memset(&ho_spec, 0, sizeof(ho_spec));
        ho_spec.nl = 1; ho_spec.H = 64; ho_spec.NH = 4; ho_spec.NKV = 2; ho_spec.HD = 16;
        ho_spec.FF = 64; ho_spec.vocab = 32; ho_spec.tmax = 16;
        ho_spec.eps = 1e-5f; ho_spec.rope_theta = 10000.0f;
        ho_spec.tok_embd = NULL;
        ho_spec.tok_embd_type = 0;
        ho_spec.out_norm = mk_ones(&bag, 64u, 1.0f);
        ho_spec.output_w = mk_q8_0(&bag, &hrng, 32, 64, 0.15f);
        ho_spec.output_type = GGML_T_Q8_0;
        ho_spec.layers = &dummy_layer;

        TriPiV4Dense *d_ho = NULL;
        CHECK(tripi_v4_dense_create(rt, &ho_spec, &d_ho) == 0 && d_ho != NULL,
              "dense create with tok_embd == NULL");
        float lg_ho[32];
        tripi_v4_dense_logits(d_ho, h_pf, lg_ho);
        float hv_ho = -1e30f;
        int32_t hid_ho = -1;
        tripi_v4_dense_head_slice(d_ho, h_pf, 0, 32, &hv_ho, &hid_ho);
        CHECK(hid_ho == argmax_f32(lg_ho, 32) && isfinite(hv_ho), "head-only dense logits/head_slice parity");
        CHECK(tripi_v4_dense_step(d_ho, 0, 0, NULL, 0, 32, NULL) == -1,
              "dense step returns -1 when tok_embd == NULL");
        CHECK(tripi_v4_dense_prefill(d_ho, toks, 1, 0, NULL, 1) == -1,
              "dense prefill returns -1 when tok_embd == NULL");
        CHECK(tripi_v4_dense_prefill_embeds(d_ho, toks, NULL, 1, 0, NULL, 1) == -1,
              "dense prefill_embeds(NULL embeds) returns -1 when tok_embd == NULL");
        tripi_v4_dense_body_step(d_ho, 0, 0, NULL, NULL);
        tripi_v4_dense_destroy(d_ho);
    }

    tripi_v4_dense_destroy(d);
    tripi_runtime_destroy(rt);
    bag_free(&bag);
    printf("  [PASS] Suite 3: Dense GQA (TriPiV4Dense)\n");
}

/* ============================================================================
 * Suite 4: Standard MoE + Shared Expert + Q8_0 KV + Ring KV + Continuous Batching
 * ============================================================================ */
static void test_suite_4_standard_moe_and_batching(void) {
    TestBag bag = {0};
    TriPiRuntime *rt = mk_runtime(2u);
    /* Q8_0 KV (kv_type=1) + Ring KV (window=24, sinks=4) */
    TriPiV4Moe *m = build_moe_variant(&bag, rt, 0x44440001ULL, MOE_KIND_STANDARD, 1, 24, 4, 3);
    CHECK(tripi_v4_moe_get_kv_type(m) == 1, "moe kv_type == Q8_0");
    CHECK(tripi_v4_moe_get_kv_bytes(m) > 0u, "moe kv_bytes > 0");

    const int32_t toks[6] = { 2, 4, 6, 8, 10, 12 };
    float h_pf[64], h_st[64], lg_pf[32], lg_st[32];

    int32_t t_pf = tripi_v4_moe_prefill(m, toks, 6, 0, h_pf, 1);
    CHECK(t_pf >= 0 && t_pf < 32, "moe prefill tok");
    tripi_v4_moe_logits(m, h_pf, lg_pf);
    CHECK(argmax_f32(lg_pf, 32) == t_pf, "moe prefill argmax");

    tripi_v4_moe_reset_kv(m);
    int32_t t_st = -1;
    for (int i = 0; i < 6; i++) {
        t_st = tripi_v4_moe_step(m, toks[i], i, h_st, 0, 32, NULL);
    }
    tripi_v4_moe_logits(m, h_st, lg_st);
    CHECK(max_abs_diff(lg_pf, lg_st, 32u) < 2e-2f, "moe Q8_0 KV prefill vs step parity");
    CHECK(t_st == t_pf, "moe Q8_0 KV tok parity");

    /* Speculative verify_batch + snapshot/restore/commit */
    tripi_v4_moe_snapshot_state(m);
    const int32_t draft[3] = { t_pf, 3, 7 };
    int32_t ver_ids[3] = { -1, -1, -1 };
    float ver_h[3 * 64];
    tripi_v4_moe_verify_batch(m, draft, 3, 6, ver_ids, ver_h);
    for (int i = 0; i < 3; i++) CHECK(ver_ids[i] >= 0 && ver_ids[i] < 32, "moe verify id");
    tripi_v4_moe_restore_state(m);
    int32_t t_after_restore = tripi_v4_moe_step(m, t_pf, 6, h_st, 0, 32, NULL);
    CHECK(t_after_restore == ver_ids[0], "moe restore matches verify[0]");

    /* Head batch APIs */
    int32_t hb_ids[3], tk_ids[3 * 4];
    float   tk_lp[3 * 4], tk_lse[3];
    uint16_t hb_f16[3 * 32];
    tripi_v4_moe_head_batch_argmax(m, ver_h, 3, hb_ids);
    tripi_v4_moe_head_batch_topk(m, ver_h, 3, 4, -1, tk_ids, tk_lp, tk_lse);
    tripi_v4_moe_head_batch_logits_f16(m, ver_h, 3, hb_f16);
    for (int i = 0; i < 3; i++) CHECK(hb_ids[i] == ver_ids[i] && tk_ids[i * 4] == ver_ids[i], "moe head batch match");

    /* Continuous batching B=2 multi-slot + serialize/deserialize + snapshot/commit */
    TriPiV4Moe *mb = build_moe_variant(&bag, rt, 0x44440002ULL, MOE_KIND_STANDARD, 0, 0, 0, 3);
    CHECK(tripi_v4_moe_slot_ensure(mb, 0, 32, 1) == 0, "slot_ensure 0");
    CHECK(tripi_v4_moe_slot_ensure(mb, 1, 32, 1) == 0, "slot_ensure 1");
    CHECK(tripi_v4_moe_slot_reset(mb, 0) == 0 && tripi_v4_moe_slot_reset(mb, 1) == 0, "slot_reset");

    const int32_t p0[4] = { 1, 2, 3, 4 };
    const int32_t p1[3] = { 9, 10, 11 };
    int32_t flat_pf[7] = { 1, 2, 3, 4, 9, 10, 11 };
    int32_t sids[2] = { 0, 1 }, pos0s[2] = { 0, 0 }, lens[2] = { 4, 3 };
    int32_t b_arg[7] = { -1, -1, -1, -1, -1, -1, -1 };
    float   b_h[7 * 64];
    CHECK(tripi_v4_moe_batch_forward(mb, 2, sids, pos0s, lens, flat_pf, 0, b_arg, b_h) == 0, "moe batch prefill");
    CHECK(tripi_v4_moe_slot_get_pos(mb, 0) == 4 && tripi_v4_moe_slot_get_pos(mb, 1) == 3, "slot_get_pos");

    /* Compare batch slot 0 (last tok idx 3) and slot 1 (last tok idx 6) against serial prefill */
    tripi_v4_moe_reset_kv(mb);
    int32_t ref0 = tripi_v4_moe_prefill(mb, p0, 4, 0, h_pf, 1);
    tripi_v4_moe_reset_kv(mb);
    int32_t ref1 = tripi_v4_moe_prefill(mb, p1, 3, 0, h_st, 1);
    CHECK(b_arg[3] == ref0 && b_arg[6] == ref1, "moe B=2 batch vs serial parity (%d/%d vs %d/%d)",
          b_arg[3], b_arg[6], ref0, ref1);

    /* Slot serialize -> deserialize into slot 2 + copy + batch snapshot/commit */
    CHECK(tripi_v4_moe_slot_ensure(mb, 2, 32, 1) == 0, "slot_ensure 2");
    size_t ser_cap = tripi_v4_moe_slot_serialized_size(mb, 0);
    CHECK(ser_cap > 0u, "slot_serialized_size");
    uint8_t *blob = (uint8_t *)bag_calloc(&bag, ser_cap);
    size_t ser_len = 0;
    CHECK(tripi_v4_moe_slot_serialize(mb, 0, blob, ser_cap, &ser_len) == 0 && ser_len > 0u, "slot_serialize");
    int out_pos = 0;
    CHECK(tripi_v4_moe_slot_deserialize(mb, 2, blob, ser_len, &out_pos) == 0 && out_pos == 4, "slot_deserialize");

    int32_t dec_sids[2] = { 0, 2 }, dec_pos[2] = { 4, 4 }, dec_lens[2] = { 1, 1 }, dec_ids[2] = { ref0, ref0 };
    int32_t dec_arg[2] = { -1, -1 };
    CHECK(tripi_v4_moe_batch_snapshot(mb, 2, dec_sids) == 0, "batch_snapshot");
    CHECK(tripi_v4_moe_batch_forward(mb, 2, dec_sids, dec_pos, dec_lens, dec_ids, 0, dec_arg, b_h) == 0, "batch decode");
    CHECK(dec_arg[0] == dec_arg[1], "deserialized slot 2 matches slot 0");
    int32_t n_accs[2] = { 1, 1 }, m_vers[2] = { 1, 1 };
    CHECK(tripi_v4_moe_batch_commit(mb, 2, dec_sids, dec_pos, n_accs, m_vers) == 0, "batch_commit");
    tripi_v4_moe_slot_free_all(mb);

    tripi_v4_moe_destroy(mb);
    tripi_v4_moe_destroy(m);
    tripi_runtime_destroy(rt);
    bag_free(&bag);
    printf("  [PASS] Suite 4: Standard MoE + Shared Expert + Q8_0/Ring KV + B=2 Continuous Batching\n");
}

/* ============================================================================
 * Suites 5..10: MoE Architecture Variants (SmallThinker, LFM2/3, GDN+Hdmd,
 *               LoopRes, Relay/Loop/Glimmer, ZAYA1.5)
 * ============================================================================ */
static void verify_moe_prefill_vs_step(TriPiV4Moe *m, const char *label, float tol) {
    const int32_t toks[6] = { 3, 7, 11, 15, 19, 23 };
    float h_pf[64], h_st[64], lg_pf[32], lg_st[32];
    tripi_v4_moe_reset_kv(m);
    int32_t t_pf = tripi_v4_moe_prefill(m, toks, 6, 0, h_pf, 1);
    CHECK(t_pf >= 0 && t_pf < 32, "%s prefill tok=%d", label, t_pf);
    tripi_v4_moe_logits(m, h_pf, lg_pf);

    tripi_v4_moe_reset_kv(m);
    int32_t t_st = -1;
    for (int i = 0; i < 6; i++) {
        t_st = tripi_v4_moe_step(m, toks[i], i, h_st, 0, 32, NULL);
    }
    tripi_v4_moe_logits(m, h_st, lg_st);
    float diff = max_abs_diff(lg_pf, lg_st, 32u);
    CHECK(diff < tol && t_st == t_pf, "%s prefill vs step diff=%g tok=(%d,%d)", label, diff, t_pf, t_st);
}

static void test_suite_5_preattn_relu_swa(void) {
    TestBag bag = {0};
    TriPiRuntime *rt = mk_runtime(2u);
    TriPiV4Moe *m = build_moe_variant(&bag, rt, 0x55550001ULL, MOE_KIND_PREATTN_RELU_SWA, 0, 0, 0, 3);
    tripi_v4_moe_reset_prof(m);
    verify_moe_prefill_vs_step(m, "PreAttn-ReLU-SWA", 5e-3f);
    TriPiV4MoeProf prof;
    tripi_v4_moe_get_prof(m, &prof);
    CHECK(prof.layers_exec > 0u && prof.tokens_exec > 0u, "prof counters populated");
    tripi_v4_moe_destroy(m);
    tripi_runtime_destroy(rt);
    bag_free(&bag);
    printf("  [PASS] Suite 5: Pre-Attn ReLU MoE + SWA (SmallThinker)\n");
}

static void test_suite_6_shortconv_lfm(void) {
    TestBag bag = {0};
    TriPiRuntime *rt = mk_runtime(2u);
    for (int lc = 0; lc < 2; lc++) {
        int l_cache = (lc == 0) ? 3 : 7;
        TriPiV4Moe *m = build_moe_variant(&bag, rt, 0x66660001ULL + (uint64_t)lc,
                                          MOE_KIND_SHORTCONV_LFM3, 0, 0, 0, l_cache);
        verify_moe_prefill_vs_step(m, (lc == 0) ? "ShortConv-3tap" : "ShortConv-7tap", 5e-3f);

        /* Snapshot + verify_batch + rollback parity */
        tripi_v4_moe_snapshot_state(m);
        const int32_t dtoks[3] = { 4, 8, 12 };
        int32_t gids[3] = { -1, -1, -1 };
        tripi_v4_moe_verify_batch(m, dtoks, 3, 6, gids, NULL);
        tripi_v4_moe_restore_state(m);
        int32_t s0 = tripi_v4_moe_step(m, dtoks[0], 6, NULL, 0, 32, NULL);
        CHECK(s0 == gids[0], "ShortConv l_cache=%d rollback parity", l_cache);
        tripi_v4_moe_destroy(m);
    }
    tripi_runtime_destroy(rt);
    bag_free(&bag);
    printf("  [PASS] Suite 6: ShortConv (3-tap & 7-tap) + LFM3 Gated Q + Sandwich Norms\n");
}

static void test_suite_7_gdn_hadamard_and_tree(void) {
    TestBag bag = {0};
    uint64_t rng = 0x77770001ULL;
    TriPiRuntime *rt = mk_runtime(2u);
    TriPiV4Moe *m = build_moe_variant(&bag, rt, 0x77770001ULL, MOE_KIND_GDN_HDMD, 0, 0, 0, 3);

    /* Enable Hadamard activation rotation + aux layer capture */
    float *signs64 = (float *)bag_calloc(&bag, 64u * sizeof(float));
    for (int i = 0; i < 64; i++) signs64[i] = (rng_next(&rng) & 1u) ? 1.0f : -1.0f;
    const int32_t s_widths[1] = { 64 };
    const float *s_ptrs[1] = { signs64 };
    const uint32_t lmasks[2] = { TRIPI_V4_HDMD_WQ | TRIPI_V4_HDMD_GATE, TRIPI_V4_HDMD_WQ | TRIPI_V4_HDMD_UP };
    tripi_v4_moe_set_hadamard(m, 32, 0, TRIPI_V4_HDMD_OUTPUT, lmasks, 2, 1, s_widths, s_ptrs);

    const int32_t aux_ls[1] = { 1 };
    tripi_v4_moe_set_aux_layers(m, aux_ls, 1);

    verify_moe_prefill_vs_step(m, "GDN+Hadamard", 5e-3f);

    float aux_out[64];
    int got_aux = tripi_v4_moe_get_aux(m, aux_out, 1);
    CHECK(got_aux == 1, "GDN get_aux=%d", got_aux);

    /* Speculative partial accept + commit_spec_state vs exact step */
    tripi_v4_moe_snapshot_state(m);
    const int32_t draft[3] = { 2, 5, 8 };
    int32_t vids[3] = { -1, -1, -1 };
    tripi_v4_moe_verify_batch(m, draft, 3, 6, vids, NULL);
    tripi_v4_moe_commit_spec_state(m, draft, 6, 2, 3);
    int32_t after_commit = tripi_v4_moe_step(m, 14, 8, NULL, 0, 32, NULL);

    /* Replay from scratch to pos 8 + token 14 */
    const int32_t full[9] = { 3, 7, 11, 15, 19, 23, 2, 5, 14 };
    tripi_v4_moe_reset_kv(m);
    int32_t ref_tok = tripi_v4_moe_prefill(m, full, 9, 0, NULL, 1);
    CHECK(after_commit == ref_tok, "GDN partial commit parity (%d vs %d)", after_commit, ref_tok);

    /* SoloSpec tree mask + commit_spec_path */
    tripi_v4_moe_reset_kv(m);
    (void)tripi_v4_moe_prefill(m, full, 6, 0, NULL, 1);
    tripi_v4_moe_snapshot_state(m);
    const uint8_t tbm[9] = { 1, 0, 0,  1, 1, 0,  1, 0, 1 };
    const int32_t tpos[3] = { 0, 1, 1 };
    const int32_t tpar[3] = { -1, 0, 0 };
    CHECK(tripi_v4_moe_set_solospec_mask(m, 2, 3, tbm, tpos, tpar) == 0, "set_solospec_mask");
    const int32_t ttoks[3] = { 2, 5, 9 };
    (void)tripi_v4_moe_prefill(m, ttoks, 3, 6, NULL, 0);
    CHECK(tripi_v4_moe_set_solospec_mask(m, 0, 0, NULL, NULL, NULL) == 0, "clear solospec_mask");
    const int32_t path[2] = { 0, 1 }; /* accepts nodes 0 (tok 2) and 1 (tok 5) */
    tripi_v4_moe_commit_spec_path(m, path, 6, 2);
    int32_t after_tree = tripi_v4_moe_step(m, 14, 8, NULL, 0, 32, NULL);
    CHECK(after_tree == ref_tok, "GDN tree commit_spec_path parity (%d vs %d)", after_tree, ref_tok);

    tripi_v4_moe_destroy(m);
    tripi_runtime_destroy(rt);
    bag_free(&bag);
    printf("  [PASS] Suite 7: GDN + Hadamard + Aux + Spec Rollback + Tree Commit\n");
}

static void test_suite_8_loopres(void) {
    TestBag bag = {0};
    uint64_t rng = 0x88880001ULL;
    TriPiRuntime *rt = mk_runtime(2u);
    TriPiV4Moe *m = build_moe_variant(&bag, rt, 0x88880001ULL, MOE_KIND_LOOPRES, 0, 0, 0, 3);

    const int H = 64, R = 2, max_loops = 2, num_sb = 1, num_sites = 2, nh = 2, qrank = 8;
    const int num_key_ids   = 1 + max_loops * num_sb;
    const int num_rel_slots = 1 + max_loops * num_sb;
    const int num_pass_slots = max_loops - 1;

    TriPiV4LoopResSpec lrs;
    memset(&lrs, 0, sizeof(lrs));
    lrs.num_loops       = R;
    lrs.max_loops       = max_loops;
    lrs.loop_start      = 0;
    lrs.loop_end        = 4; /* core_len = 4 (% 4 == 0) */
    lrs.window          = 0;
    lrs.include_prelude = 1;
    lrs.query_rank      = qrank;
    lrs.exit_attn       = 1;
    lrs.num_heads       = nh;
    lrs.granularity_loop = 0;
    lrs.norm_key        = mk_ones(&bag, (size_t)H, 1.0f);
    lrs.norm_query      = mk_ones(&bag, (size_t)H, 1.0f);
    lrs.k_loop          = mk_f32(&bag, &rng, (size_t)num_key_ids * H, 0.1f);
    lrs.w_pseudo        = mk_f32(&bag, &rng, (size_t)num_pass_slots * num_sites * H, 0.1f);
    lrs.rel_bias        = mk_f32(&bag, &rng, (size_t)num_sites * nh * num_rel_slots, 0.1f);
    lrs.a_q             = mk_f32(&bag, &rng, (size_t)num_sites * qrank * H, 0.1f);
    lrs.b_q             = mk_f32(&bag, &rng, (size_t)num_sites * H * qrank, 0.1f);

    CHECK(tripi_v4_moe_set_loopres(m, &lrs) == 0, "set_loopres");
    TriPiV4LoopResInfo lri;
    tripi_v4_moe_get_loopres_info(m, &lri);
    CHECK(lri.active == 1 && lri.num_loops == 2 && lri.nl_mem == 8, "loopres info nl_mem=%d", lri.nl_mem);

    verify_moe_prefill_vs_step(m, "LoopRes", 5e-3f);

    /* Explicit store_bank + route call */
    const int32_t toks[2] = { 1, 2 };
    tripi_v4_moe_embed_batch(m, toks, 2);
    CHECK(tripi_v4_moe_loopres_store_bank(m, 0, 2) == 0, "loopres store_bank 0");
    CHECK(tripi_v4_moe_loopres_store_bank(m, 1, 2) == 0, "loopres store_bank 1");
    CHECK(tripi_v4_moe_loopres_route(m, 2, 0, 2) == 0, "loopres route pass=2 site=0");

    tripi_v4_moe_destroy(m);
    tripi_runtime_destroy(rt);
    bag_free(&bag);
    printf("  [PASS] Suite 8: LoopRes Recurrent-Depth Routing (Sabi-Noema-1.5)\n");
}

static void test_suite_9_relay_loop_glimmer(void) {
    TestBag bag = {0};
    TriPiRuntime *rt = mk_runtime(2u);
    TriPiV4Moe *m = build_moe_variant(&bag, rt, 0x99990001ULL, MOE_KIND_RELAY_GLIMMER, 0, 0, 0, 3);
    CHECK(tripi_v4_moe_num_loops(m) == 2, "relay num_loops == 2");
    CHECK(tripi_v4_moe_skip_loop_final_norm(m) == 0, "skip_loop_final_norm == 0");

    verify_moe_prefill_vs_step(m, "Relay+Loop+Glimmer", 5e-3f);

    /* Verify softcapping bounds logits within (-30, 30) */
    float h_out[64], lg[32];
    const int32_t toks[4] = { 1, 4, 7, 10 };
    tripi_v4_moe_reset_kv(m);
    (void)tripi_v4_moe_prefill(m, toks, 4, 0, h_out, 1);
    tripi_v4_moe_logits(m, h_out, lg);
    for (int i = 0; i < 32; i++) CHECK(isfinite(lg[i]) && fabsf(lg[i]) <= 30.001f, "glimmer softcap");

    tripi_v4_moe_destroy(m);
    tripi_runtime_destroy(rt);
    bag_free(&bag);
    printf("  [PASS] Suite 9: Relay + Inter-Loop + Glimmer (embd_rms_norm, softcap)\n");
}

static void test_suite_10_zaya15(void) {
    TestBag bag = {0};
    TriPiRuntime *rt = mk_runtime(2u);
    TriPiV4Moe *m = build_moe_variant(&bag, rt, 0xAAAA0001ULL, MOE_KIND_ZAYA15, 0, 0, 0, 3);

    verify_moe_prefill_vs_step(m, "ZAYA1.5", 5e-3f);

    /* Canvas speculative verify + zaya_commit_cca */
    const int32_t pfx[4] = { 1, 3, 5, 7 };
    tripi_v4_moe_reset_kv(m);
    (void)tripi_v4_moe_prefill(m, pfx, 4, 0, NULL, 1);
    tripi_v4_moe_snapshot_state(m);
    const uint8_t bm[16] = {
        1, 0, 0, 0,
        1, 1, 0, 0,
        1, 1, 1, 0,
        1, 1, 1, 1
    };
    const int32_t pos_arr[4] = { 0, 1, 2, 3 };
    const int32_t ctoks[4] = { 2, 4, 6, 8 };
    CHECK(tripi_v4_moe_set_solospec_mask(m, 2, 4, bm, pos_arr, NULL) == 0, "zaya mask");
    tripi_v4_moe_set_zaya_canvas(m, 2, 2, 1);
    (void)tripi_v4_moe_prefill(m, ctoks, 4, 4, NULL, 0);
    tripi_v4_moe_set_zaya_canvas(m, 0, 0, 0);
    CHECK(tripi_v4_moe_set_solospec_mask(m, 0, 0, NULL, NULL, NULL) == 0, "zaya clear mask");
    float h_all[4 * 64];
    tripi_v4_moe_get_all_h_norm(m, 4, h_all);
    for (int i = 0; i < 4 * 64; i++) CHECK(isfinite(h_all[i]), "zaya canvas h finite");
    tripi_v4_moe_zaya_commit_cca(m, 2);
    int32_t next_t = tripi_v4_moe_step(m, 9, 6, NULL, 0, 32, NULL);
    CHECK(next_t >= 0 && next_t < 32, "zaya post-commit step tok=%d", next_t);

    tripi_v4_moe_destroy(m);
    tripi_runtime_destroy(rt);
    bag_free(&bag);
    printf("  [PASS] Suite 10: ZAYA1.5 (CCA + EDA Router + Residual Scaling + Canvas)\n");
}

/* ============================================================================
 * Suite 11: Qwen4 (4-Stream HC + GDN + QSA + MoE + Native MTP + MHSP v1 + B=2)
 * ============================================================================ */
static void test_suite_11_qwen4_mtp_mhsp_batching(void) {
    TestBag bag = {0};
    TriPiRuntime *rt = mk_runtime(2u);
    TriPiV4Q4 *q4 = build_qwen4_model(&bag, rt, 0xBBBB0001ULL, 1 /* Q8_0 KV */);
    CHECK(tripi_v4_q4_get_kv_type(q4) == 1 && tripi_v4_q4_get_kv_bytes(q4) > 0u, "q4 Q8_0 KV");

    const int32_t toks[6] = { 1, 4, 7, 10, 13, 16 };
    float h_pf[64], h_st[64], lg_pf[32], lg_st[32];

    int32_t t_pf = tripi_v4_q4_prefill(q4, toks, 6, 0, h_pf, 1);
    CHECK(t_pf >= 0 && t_pf < 32, "q4 prefill tok=%d", t_pf);
    tripi_v4_q4_logits(q4, h_pf, lg_pf);
    CHECK(argmax_f32(lg_pf, 32) == t_pf, "q4 prefill argmax");

    tripi_v4_q4_reset_kv(q4);
    int32_t t_st = -1;
    for (int i = 0; i < 6; i++) {
        t_st = tripi_v4_q4_step(q4, toks[i], i, h_st, 0, 32, NULL);
    }
    tripi_v4_q4_logits(q4, h_st, lg_st);
    CHECK(max_abs_diff(lg_pf, lg_st, 32u) < 2e-2f && t_st == t_pf, "q4 prefill vs step parity");

    /* Native MTP (blk.nl) feed_batch + mtp_step_ex */
    float h_nextn[4 * 64], h_mtp_next[4 * 64], h_mtp_fin[64];
    tripi_v4_q4_get_h_nextn(q4, 0, h_nextn);
    tripi_v4_q4_mtp_reset(q4);
    float mtp_val = 0.0f, mtp_margin = 0.0f;
    int32_t mtp_tok = tripi_v4_q4_mtp_step_ex(q4, t_pf, 5, h_nextn, h_mtp_next, h_mtp_fin,
                                              0, 32, &mtp_val, &mtp_margin);
    CHECK(mtp_tok >= 0 && mtp_tok < 32 && isfinite(mtp_val) && isfinite(mtp_margin),
          "q4 mtp_step_ex tok=%d val=%g margin=%g", mtp_tok, mtp_val, mtp_margin);

    /* Speculative verify_batch + snapshot + restore + partial commit */
    tripi_v4_q4_snapshot_state(q4);
    const int32_t draft[3] = { t_pf, mtp_tok, 5 };
    int32_t vids[3] = { -1, -1, -1 };
    tripi_v4_q4_verify_batch(q4, draft, 3, 6, vids, NULL);
    tripi_v4_q4_restore_state(q4);
    int32_t t_rest = tripi_v4_q4_step(q4, t_pf, 6, NULL, 0, 32, NULL);
    CHECK(t_rest == vids[0], "q4 snapshot/restore parity (%d vs %d)", t_rest, vids[0]);

    /* MHSP v1 serialize -> validate -> restore -> parity */
    CHECK(tripi_v4_q4_slot_save(q4, 0, 7, h_nextn) == 0, "q4 slot_save 0");
    size_t mhsp_sz = tripi_v4_q4_slot_mhsp_size(q4, 0);
    CHECK(mhsp_sz > 0u, "q4 slot_mhsp_size=%zu", mhsp_sz);
    uint8_t *mhsp_buf = (uint8_t *)bag_calloc(&bag, mhsp_sz);
    uint8_t mfp[32], tfp[32], afp[32], psha[32], bad_psha[32], out_psha[32];
    memset(mfp, 0xA1, 32); memset(tfp, 0xB2, 32); memset(afp, 0xC3, 32);
    const int32_t q4_hist7[7] = { toks[0], toks[1], toks[2], toks[3], toks[4], toks[5], t_pf };
    tripi_hybrid_prefix_token_sha256(q4_hist7, 7u, psha);
    memcpy(bad_psha, psha, 32); bad_psha[0] ^= 0xFFu;
    size_t mhsp_written = 0;
    /* Mismatched prefix_token_sha256 MUST fail closed on serialize */
    CHECK(tripi_v4_q4_slot_mhsp_serialize(q4, 0, mfp, tfp, afp, bad_psha, mhsp_buf, mhsp_sz, &mhsp_written) != 0,
          "q4 mhsp_serialize rejects mismatched prefix_sha");
    /* NULL prefix_sha_opt auto-computes canonical SHA256(le32(tok_hist)) */
    CHECK(tripi_v4_q4_slot_mhsp_serialize(q4, 0, mfp, tfp, afp, NULL, mhsp_buf, mhsp_sz, &mhsp_written) == 0
          && mhsp_written > 0u && memcmp(mhsp_buf + 120u, psha, 32u) == 0,
          "q4 mhsp_serialize NULL prefix_sha auto-computes canonical digest");
    CHECK(tripi_v4_q4_slot_mhsp_serialize(q4, 0, mfp, tfp, afp, psha, mhsp_buf, mhsp_sz, &mhsp_written) == 0
          && mhsp_written > 0u, "q4 mhsp_serialize");
    /* Verify ple_index in family header (offset 152 + 32 = 184): 0 when model has no is_ple layer */
    {
        uint32_t wire_ple_idx = (uint32_t)mhsp_buf[184] | ((uint32_t)mhsp_buf[185] << 8) |
                                ((uint32_t)mhsp_buf[186] << 16) | ((uint32_t)mhsp_buf[187] << 24);
        CHECK(wire_ple_idx == 0u, "q4 mhsp header ple_index=%u (0 when no is_ple layer)", wire_ple_idx);
    }
    char err[128] = {0};
    CHECK(tripi_v4_q4_mhsp_validate(q4, mhsp_buf, mhsp_written, mfp, tfp, afp, err, sizeof(err)) == 0,
          "q4 mhsp_validate: %s", err);
    /* Wrong model fingerprint must fail validation! */
    uint8_t bad_mfp[32];
    memcpy(bad_mfp, mfp, 32); bad_mfp[0] ^= 0xFFu;
    CHECK(tripi_v4_q4_mhsp_validate(q4, mhsp_buf, mhsp_written, bad_mfp, tfp, afp, err, sizeof(err)) != 0,
          "q4 mhsp_validate rejects bad mfp");

    int restored_pos = 0;
    CHECK(tripi_v4_q4_slot_mhsp_restore(q4, 1, mhsp_buf, mhsp_written, mfp, tfp, out_psha, &restored_pos) == 0
          && restored_pos == 7 && memcmp(out_psha, psha, 32) == 0, "q4 mhsp_restore");
    CHECK(tripi_v4_q4_slot_mhsp_restore_qsa_only(q4, 2, mhsp_buf, mhsp_written, mfp, tfp, out_psha, &restored_pos) == 0
          && restored_pos == 7, "q4 mhsp_restore_qsa_only");

    /* B=2 continuous batching + batch_mtp_step on slots 0 and 1 (which are identical from MHSP restore!) */
    int32_t sids[2] = { 0, 1 }, pos0s[2] = { 7, 7 }, lens[2] = { 1, 1 }, fids[2] = { t_rest, t_rest };
    int32_t barg[2] = { -1, -1 };
    float   bh[2 * 64], bhn[2 * 4 * 64];
    CHECK(tripi_v4_q4_batch_snapshot(q4, 2, sids) == 0, "q4 batch_snapshot");
    CHECK(tripi_v4_q4_batch_forward(q4, 2, sids, pos0s, lens, fids, 0, barg, bh, bhn) == 0, "q4 batch_forward");
    CHECK(barg[0] == barg[1] && barg[0] >= 0 && barg[0] < 32, "q4 MHSP-restored slot 1 == slot 0 (%d vs %d)",
          barg[0], barg[1]);
    int32_t n_accs[2] = { 1, 1 }, m_vers[2] = { 1, 1 };
    CHECK(tripi_v4_q4_batch_commit(q4, 2, sids, pos0s, n_accs, m_vers) == 0, "q4 batch_commit");

    float bmtp_next[2 * 4 * 64], bmtp_fin[2 * 64], bmtp_vals[2];
    int32_t bmtp_ids[2] = { -1, -1 };
    int32_t mpos[2] = { 7, 7 };
    CHECK(tripi_v4_q4_batch_mtp_step(q4, 2, sids, mpos, barg, bhn, bmtp_next, bmtp_fin,
                                     0, 32, bmtp_ids, bmtp_vals) == 0, "q4 batch_mtp_step");
    CHECK(bmtp_ids[0] == bmtp_ids[1] && bmtp_ids[0] >= 0, "q4 batch_mtp_step parity");

    /* Also verify q4_mhsp_geom_from_spec emits ple_index == 1 when layer 1 sets is_ple = 1:
     * flip ple_index=1 in a copy of mhsp_buf -> q4 (ple_index=0) rejects, q4_ple (ple_index=1)
     * validates, restores, and re-serializes with header ple_index == 1! */
    {
        TriPiV4Q4Layer pl[3];
        memset(pl, 0, sizeof(pl));
        pl[0].is_recr = 1;
        pl[1].is_recr = 0;
        pl[1].is_ple  = 1;
        pl[2].is_recr = 0; /* MTP */
        TriPiV4Q4Spec ps;
        memset(&ps, 0, sizeof(ps));
        ps.nl = 2; ps.has_mtp = 1;
        ps.H = 64; ps.HC = 4; ps.HC_LR = 16;
        ps.NH = 4; ps.NKV = 2; ps.HD = 32; ps.rope_dim = 16;
        ps.NE = 4; ps.TOPK = 2; ps.FF = 64; ps.vocab = 32; ps.tmax = 64;
        ps.gdn_nk = 2; ps.gdn_nv = 4; ps.gdn_dk = 16; ps.gdn_dv = 16; ps.gdn_dconv = 4;
        ps.eps = 1e-5f; ps.rope_theta = 10000.0f;
        ps.ple_fd = -1; ps.ple_conv_k = 2; ps.ple_ngram = 2;
        ps.ple_hpn = 1; ps.ple_head_dim = 16; ps.ple_row_bytes = 32;
        ps.layers = pl;
        TriPiV4Q4 *q4_ple = NULL;
        CHECK(tripi_v4_q4_create_kv(rt, &ps, 1 /* Q8_0 KV */, &q4_ple) == 0 && q4_ple != NULL, "q4_ple create");
        uint8_t *ple_page = (uint8_t *)bag_calloc(&bag, mhsp_written);
        memcpy(ple_page, mhsp_buf, mhsp_written);
        ple_page[184] = 1u; ple_page[185] = 0u; ple_page[186] = 0u; ple_page[187] = 0u;
        CHECK(tripi_v4_q4_mhsp_validate(q4, ple_page, mhsp_written, mfp, tfp, afp, err, sizeof(err)) != 0,
              "q4 (ple_index=0) rejects ple_index=1 page");
        CHECK(tripi_v4_q4_mhsp_validate(q4_ple, ple_page, mhsp_written, mfp, tfp, afp, err, sizeof(err)) == 0,
              "q4_ple (ple_index=1) accepts ple_index=1 page: %s", err);
        int ple_pos = 0;
        CHECK(tripi_v4_q4_slot_mhsp_restore(q4_ple, 0, ple_page, mhsp_written, mfp, tfp, NULL, &ple_pos) == 0 &&
              ple_pos == 7, "q4_ple slot_mhsp_restore");
        size_t psz = tripi_v4_q4_slot_mhsp_size(q4_ple, 0);
        CHECK(psz == mhsp_written, "q4_ple slot_mhsp_size=%zu", psz);
        uint8_t *pbuf = (uint8_t *)bag_calloc(&bag, psz);
        size_t pwr = 0u;
        CHECK(tripi_v4_q4_slot_mhsp_serialize(q4_ple, 0, mfp, tfp, afp, NULL, pbuf, psz, &pwr) == 0 && pwr == psz,
              "q4_ple mhsp_serialize");
        uint32_t wire_ple_idx = (uint32_t)pbuf[184] | ((uint32_t)pbuf[185] << 8) |
                                ((uint32_t)pbuf[186] << 16) | ((uint32_t)pbuf[187] << 24);
        CHECK(wire_ple_idx == 1u, "q4_ple mhsp header ple_index=%u == 1", wire_ple_idx);
        tripi_v4_q4_slot_free_all(q4_ple);
        tripi_v4_q4_destroy(q4_ple);
    }

    tripi_v4_q4_slot_free_all(q4);
    tripi_v4_q4_destroy(q4);
    tripi_runtime_destroy(rt);
    bag_free(&bag);
    printf("  [PASS] Suite 11: Qwen4 (4-Stream HC + GDN + QSA + MTP + MHSP v1 + B=2 Batching)\n");
}

/* ============================================================================
 * Suite 12: GPT-OSS (MXFP4 + SWA/Full + Sinks + YaRN) + Eagle3 Drafter
 * ============================================================================ */
static void test_suite_12_gptoss_and_eagle3(void) {
    TestBag bag = {0};
    TriPiRuntime *rt = mk_runtime(2u);
    TriPiV4GptOss *go = build_gptoss_model(&bag, rt, 0xCCCC0001ULL);
    TriPiV4Eagle3 *e3 = build_eagle3_model(&bag, rt, 0xCCCC0002ULL);

    const int32_t toks[6] = { 2, 5, 8, 11, 14, 17 };
    float h_pf[64], h_st[64], lg_pf[32], lg_st[32];

    int32_t t_pf = tripi_v4_gptoss_prefill(go, toks, 6, 0, h_pf, 1);
    CHECK(t_pf >= 0 && t_pf < 32, "gptoss prefill tok=%d", t_pf);
    tripi_v4_gptoss_logits(go, h_pf, lg_pf);
    CHECK(argmax_f32(lg_pf, 32) == t_pf, "gptoss prefill argmax");

    tripi_v4_gptoss_reset_kv(go);
    int32_t t_st = -1;
    for (int i = 0; i < 6; i++) {
        t_st = tripi_v4_gptoss_step(go, toks[i], i, h_st, 0, 32, NULL);
    }
    tripi_v4_gptoss_logits(go, h_st, lg_st);
    CHECK(max_abs_diff(lg_pf, lg_st, 32u) < 5e-3f && t_st == t_pf, "gptoss prefill vs step parity");

    /* Eagle3 feature tap -> encode -> feed_batch -> step */
    float feats_3h[3 * 64], g_enc[64], h_e3[64];
    CHECK(tripi_v4_gptoss_get_eagle3_feats(go, 0, feats_3h) == 0, "gptoss get_eagle3_feats");
    for (int i = 0; i < 3 * 64; i++) CHECK(isfinite(feats_3h[i]), "eagle3 feats finite");

    tripi_v4_eagle3_reset_kv(e3);
    tripi_v4_eagle3_encode(e3, feats_3h, 1, g_enc);
    tripi_v4_eagle3_feed_batch(e3, &toks[5], g_enc, 1, 0);
    float e3_val = 0.0f;
    int32_t e3_t1 = tripi_v4_eagle3_step(e3, t_pf, 1, g_enc, h_e3, 0, 32, &e3_val);
    CHECK(e3_t1 >= 0 && e3_t1 < 32 && isfinite(e3_val), "eagle3 step tok=%d val=%g", e3_t1, e3_val);

    /* Verify deterministic Eagle3 replay after reset_kv */
    tripi_v4_eagle3_reset_kv(e3);
    tripi_v4_eagle3_feed_batch(e3, &toks[5], g_enc, 1, 0);
    float h_e3_b[64];
    int32_t e3_t2 = tripi_v4_eagle3_step(e3, t_pf, 1, g_enc, h_e3_b, 0, 32, NULL);
    CHECK(e3_t2 == e3_t1 && max_abs_diff(h_e3, h_e3_b, 64u) < 1e-6f, "eagle3 deterministic replay");

    /* GPT-OSS verify_batch */
    const int32_t vtoks[3] = { t_pf, e3_t1, 4 };
    int32_t vids[3] = { -1, -1, -1 };
    tripi_v4_gptoss_verify_batch(go, vtoks, 3, 6, vids, NULL);
    for (int i = 0; i < 3; i++) CHECK(vids[i] >= 0 && vids[i] < 32, "gptoss verify_batch id");

    tripi_v4_eagle3_destroy(e3);
    tripi_v4_gptoss_destroy(go);
    tripi_runtime_destroy(rt);
    bag_free(&bag);
    printf("  [PASS] Suite 12: GPT-OSS (MXFP4 + SWA + Sinks + YaRN) + Eagle3 Drafter\n");
}

/* ============================================================================
 * Suite 13: Concurrent Dual TriPiRuntime Multi-Family & Kernel Stress
 *   (Zero races under TSan, zero leaks under ASan+UBSan+LSan!)
 * ============================================================================ */
typedef struct {
    int               lane_id;
    pthread_barrier_t *barrier;
    TriPiRuntime      *rt;
    TriPiV4Dense      *dense;
    TriPiV4Moe        *moe;
    TriPiV4Q4         *q4;
    TriPiV4GptOss     *go;
    const uint8_t     *w_q4g32;
    const float       *x_mm;
    const float       *q_attn;
    const uint16_t    *k_attn;
    const uint16_t    *v_attn;
    int32_t            prompt[5];
    /* Precomputed serial goldens */
    float              ref_mm[4 * 32];
    float              ref_attn[4 * 32];
    float              ref_dense_lg[32];
    float              ref_moe_lg[32];
    float              ref_q4_lg[32];
    float              ref_go_lg[32];
    int32_t            ref_dense_tok;
    int32_t            ref_moe_tok;
    int32_t            ref_q4_tok;
    int32_t            ref_go_tok;
    int                iters;
} DualLaneCtx;

static void run_lane_once(DualLaneCtx *c, bool capture_golden) {
    float mm_out[4 * 32];
    float attn_out[4 * 32];
    float h_d[64], lg_d[32], h_m[64], lg_m[32], h_q[64], lg_q[32], h_g[64], lg_g[32];

    /* 1. Parallel quantized MatMul (Q4_g32) */
    CHECK(tripi_v4_test_matmul(c->rt, c->w_q4g32, TRIPI_V4_FMT_Q4_G32, 32, 256, 4, c->x_mm, mm_out, 1) >= 0.0,
          "dual lane %d matmul", c->lane_id);

    /* 2. Parallel Flash-Decode Attention (M=1, pos0=280 -> triggers Flash-Decode split-K!) */
    TriPiV4AttnParams ap;
    memset(&ap, 0, sizeof(ap));
    ap.q_all     = c->q_attn;
    ap.k_cache   = c->k_attn;
    ap.v_cache   = c->v_attn;
    ap.out_all   = attn_out;
    ap.NH        = 4;
    ap.NKV       = 2;
    ap.HD        = 32;
    ap.M         = 1;
    ap.pos0      = 280;
    ap.scale     = 1.0f / sqrtf(32.0f);
    ap.kv_type   = TRIPI_KV_F16;
    ap.v_kv_type = -1;
    CHECK(tripi_v4_attn_run(c->rt, &ap) == 0, "dual lane %d Flash-Decode", c->lane_id);

    /* 3. Dense GQA prefill + step + logits */
    tripi_v4_dense_reset_kv(c->dense);
    int32_t td0 = tripi_v4_dense_prefill(c->dense, c->prompt, 4, 0, NULL, 1);
    int32_t td1 = tripi_v4_dense_step(c->dense, c->prompt[4], 4, h_d, 0, 32, NULL);
    tripi_v4_dense_logits(c->dense, h_d, lg_d);
    CHECK(td0 >= 0 && td1 >= 0, "dual dense");

    /* 4. MoE prefill + step + logits */
    tripi_v4_moe_reset_kv(c->moe);
    int32_t tm0 = tripi_v4_moe_prefill(c->moe, c->prompt, 4, 0, NULL, 1);
    int32_t tm1 = tripi_v4_moe_step(c->moe, c->prompt[4], 4, h_m, 0, 32, NULL);
    tripi_v4_moe_logits(c->moe, h_m, lg_m);
    CHECK(tm0 >= 0 && tm1 >= 0, "dual moe");

    /* 5. Qwen4 prefill + step + logits */
    tripi_v4_q4_reset_kv(c->q4);
    int32_t tq0 = tripi_v4_q4_prefill(c->q4, c->prompt, 4, 0, NULL, 1);
    int32_t tq1 = tripi_v4_q4_step(c->q4, c->prompt[4], 4, h_q, 0, 32, NULL);
    tripi_v4_q4_logits(c->q4, h_q, lg_q);
    CHECK(tq0 >= 0 && tq1 >= 0, "dual q4");

    /* 6. GPT-OSS prefill + step + logits */
    tripi_v4_gptoss_reset_kv(c->go);
    int32_t tg0 = tripi_v4_gptoss_prefill(c->go, c->prompt, 4, 0, NULL, 1);
    int32_t tg1 = tripi_v4_gptoss_step(c->go, c->prompt[4], 4, h_g, 0, 32, NULL);
    tripi_v4_gptoss_logits(c->go, h_g, lg_g);
    CHECK(tg0 >= 0 && tg1 >= 0, "dual gptoss");

    if (capture_golden) {
        memcpy(c->ref_mm, mm_out, sizeof(mm_out));
        memcpy(c->ref_attn, attn_out, sizeof(attn_out));
        memcpy(c->ref_dense_lg, lg_d, sizeof(lg_d)); c->ref_dense_tok = td1;
        memcpy(c->ref_moe_lg,   lg_m, sizeof(lg_m)); c->ref_moe_tok   = tm1;
        memcpy(c->ref_q4_lg,    lg_q, sizeof(lg_q)); c->ref_q4_tok    = tq1;
        memcpy(c->ref_go_lg,    lg_g, sizeof(lg_g)); c->ref_go_tok    = tg1;
    } else {
        CHECK(max_abs_diff(mm_out, c->ref_mm, 4u * 32u) < 1e-5f, "lane %d concurrent mm parity", c->lane_id);
        CHECK(max_abs_diff(attn_out, c->ref_attn, 4u * 32u) < 1e-5f, "lane %d concurrent FD parity", c->lane_id);
        CHECK(td1 == c->ref_dense_tok && max_abs_diff(lg_d, c->ref_dense_lg, 32u) < 1e-4f,
              "lane %d concurrent dense parity", c->lane_id);
        CHECK(tm1 == c->ref_moe_tok && max_abs_diff(lg_m, c->ref_moe_lg, 32u) < 1e-4f,
              "lane %d concurrent moe parity", c->lane_id);
        CHECK(tq1 == c->ref_q4_tok && max_abs_diff(lg_q, c->ref_q4_lg, 32u) < 1e-4f,
              "lane %d concurrent q4 parity", c->lane_id);
        CHECK(tg1 == c->ref_go_tok && max_abs_diff(lg_g, c->ref_go_lg, 32u) < 1e-4f,
              "lane %d concurrent gptoss parity", c->lane_id);
    }
}

static void *dual_lane_thread(void *arg) {
    DualLaneCtx *c = (DualLaneCtx *)arg;
    pthread_barrier_wait(c->barrier);
    for (int it = 0; it < c->iters; it++) {
        run_lane_once(c, false);
    }
    return NULL;
}

static void test_suite_13_concurrent_dual_runtimes(void) {
    TestBag bag = {0};
    DualLaneCtx lanes[2];
    memset(lanes, 0, sizeof(lanes));

    pthread_barrier_t bar;
    CHECK(pthread_barrier_init(&bar, NULL, 2) == 0, "barrier init");

    for (int i = 0; i < 2; i++) {
        uint64_t rng = 0xDDDD0000ULL + (uint64_t)(i + 1) * 0x10001ULL;
        lanes[i].lane_id = i;
        lanes[i].barrier = &bar;
        lanes[i].iters   = 4;
        lanes[i].rt      = mk_runtime(2u);
        lanes[i].dense   = build_dense_model(&bag, lanes[i].rt, rng + 1u);
        lanes[i].moe     = build_moe_variant(&bag, lanes[i].rt, rng + 2u, MOE_KIND_GDN_HDMD, 0, 0, 0, 3);
        lanes[i].q4      = build_qwen4_model(&bag, lanes[i].rt, rng + 3u, 0);
        lanes[i].go      = build_gptoss_model(&bag, lanes[i].rt, rng + 4u);

        uint8_t *w_raw = mk_superblocks(&bag, &rng, GGML_T_Q4_K, 32, 256);
        uint8_t *w_pk  = (uint8_t *)bag_calloc(&bag, (size_t)(32 / 4) * (size_t)(256 / 64) * 160u);
        tripi_v4_pack_q4k_to_q4g32(w_raw, 32, 256, w_pk);
        lanes[i].w_q4g32 = w_pk;
        lanes[i].x_mm    = mk_f32(&bag, &rng, 4u * 256u, 0.4f);

        lanes[i].q_attn = mk_f32(&bag, &rng, 4u * 32u, 0.4f);
        uint16_t *ka = (uint16_t *)bag_calloc(&bag, 288u * 2u * 32u * sizeof(uint16_t));
        uint16_t *va = (uint16_t *)bag_calloc(&bag, 288u * 2u * 32u * sizeof(uint16_t));
        for (size_t j = 0; j < 288u * 2u * 32u; j++) {
            ka[j] = f32_to_fp16(rng_f32(&rng, 0.4f));
            va[j] = f32_to_fp16(rng_f32(&rng, 0.4f));
        }
        lanes[i].k_attn = ka;
        lanes[i].v_attn = va;

        for (int t = 0; t < 5; t++) lanes[i].prompt[t] = (int32_t)((i * 7 + t * 3 + 1) % 31);

        /* Capture serial baseline goldens before spawning concurrent threads */
        run_lane_once(&lanes[i], true);
    }

    pthread_t th[2];
    CHECK(pthread_create(&th[0], NULL, dual_lane_thread, &lanes[0]) == 0, "spawn lane 0");
    CHECK(pthread_create(&th[1], NULL, dual_lane_thread, &lanes[1]) == 0, "spawn lane 1");
    CHECK(pthread_join(th[0], NULL) == 0, "join lane 0");
    CHECK(pthread_join(th[1], NULL) == 0, "join lane 1");

    pthread_barrier_destroy(&bar);
    for (int i = 0; i < 2; i++) {
        tripi_v4_gptoss_destroy(lanes[i].go);
        tripi_v4_q4_destroy(lanes[i].q4);
        tripi_v4_moe_destroy(lanes[i].moe);
        tripi_v4_dense_destroy(lanes[i].dense);
        tripi_runtime_destroy(lanes[i].rt);
    }
    bag_free(&bag);
    printf("  [PASS] Suite 13: Concurrent Dual TriPiRuntime (MatMul + Flash-Decode + 4 Families x 4 iters)\n");
}

/* ============================================================================
 * Suite 14: RC #1/#2/#3 Regression Guard Suite (ASan + UBSan + LSan + TSan)
 *   (a) Static slice==worker_tid determinism & zero caller stealing on fixed-width dispatches
 *   (b) Concurrent multi-caller static + range dispatches on a shared executor (deadlock/TSan)
 *   (c) tripi_runtime_create/destroy caller pinning & LIFO/FIFO/TRIPI_NO_PIN affinity restore
 *   (d) tripi_v4_moe_merge_npu_delta_layer (& NPU merge helpers) parity across n=1 and n>1
 * ============================================================================ */

typedef struct {
    pthread_t   caller_thread;
    pthread_t   slice_owner[TRIPI_EXEC_MAX_THREADS];
    int         slice_runs[TRIPI_EXEC_MAX_THREADS];
    _Atomic int caller_extra_steals;
    int         delay_workers;
} StaticPinProbeCtx;

static void static_pin_probe_fn(int tid, int nt, void *p) {
    StaticPinProbeCtx *c = (StaticPinProbeCtx *)p;
    CHECK(tid >= 0 && tid < nt && nt <= TRIPI_EXEC_MAX_THREADS, "static probe tid=%d nt=%d", tid, nt);
    pthread_t self = pthread_self();
    if (tid > 0 && c->delay_workers) {
        /* Delay workers so caller finishes tid==0 first; caller MUST NOT steal tid>0! */
        volatile uint64_t spin = 0;
        for (int k = 0; k < 20000; k++) spin += (uint64_t)(k ^ tid);
        (void)spin;
        if (tid == 2) usleep(150);
    }
    if (tid > 0 && pthread_equal(self, c->caller_thread)) {
        atomic_fetch_add_explicit(&c->caller_extra_steals, 1, memory_order_relaxed);
    }
    c->slice_owner[tid] = self;
    c->slice_runs[tid]++;
}

typedef struct {
    TriPiExecutor *ex;
    _Atomic int    inner_runs;
} Suite14NestedCtx;

static void suite14_nested_inner_fn(int tid, int nt, void *p) {
    (void)tid; (void)nt;
    _Atomic int *cnt = (_Atomic int *)p;
    atomic_fetch_add_explicit(cnt, 1, memory_order_relaxed);
}

static void suite14_nested_outer_fn(int tid, int nt, void *p) {
    (void)tid; (void)nt;
    Suite14NestedCtx *nc = (Suite14NestedCtx *)p;
    tripi_executor_dispatch(nc->ex, suite14_nested_inner_fn, &nc->inner_runs);
}

static void test_suite_14a_static_slice_tid_and_no_caller_steal(void) {
    TriPiExecutorConfig cfg;
    tripi_executor_config_default(&cfg);
    cfg.n_threads  = 4;
    cfg.spin_limit = 64;
    cfg.pin_caller = false;
    TriPiExecutor *ex = tripi_executor_create(&cfg);
    CHECK(ex != NULL, "14a create executor");

    /* AGENTS.md §2: callback-supplied nt<=1 must short-circuit to [0, total) */
    int lo = -1, hi = -1;
    tripi_executor_split_range(ex, 0, 1, 137, 4, &lo, &hi);
    CHECK(lo == 0 && hi == 137, "14a split_range nt=1 short-circuit");

    /* Warmup dispatch establishes the deterministic thread identity for each slice 0..3 */
    StaticPinProbeCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.caller_thread = pthread_self();
    atomic_init(&ctx.caller_extra_steals, 0);
    tripi_executor_dispatch(ex, static_pin_probe_fn, &ctx);

    pthread_t expected[4];
    CHECK(pthread_equal(ctx.slice_owner[0], ctx.caller_thread), "14a slice 0 must run on caller");
    for (int s = 0; s < 4; s++) {
        CHECK(ctx.slice_runs[s] == 1, "14a warmup slice %d runs=%d", s, ctx.slice_runs[s]);
        expected[s] = ctx.slice_owner[s];
        for (int prev = 0; prev < s; prev++) {
            CHECK(!pthread_equal(expected[s], expected[prev]),
                  "14a slices %d and %d must run on distinct threads", prev, s);
        }
    }
    CHECK(atomic_load(&ctx.caller_extra_steals) == 0, "14a warmup zero caller steals");

    /* 40 fixed-width dispatches with worker delays: slice k MUST stay pinned to expected[k] */
    for (int round = 0; round < 40; round++) {
        memset(ctx.slice_runs, 0, sizeof(ctx.slice_runs));
        ctx.delay_workers = (round < 6) ? 1 : 0;
        tripi_executor_dispatch(ex, static_pin_probe_fn, &ctx);
        for (int s = 0; s < 4; s++) {
            CHECK(ctx.slice_runs[s] == 1, "14a round %d slice %d runs=%d", round, s, ctx.slice_runs[s]);
            CHECK(pthread_equal(ctx.slice_owner[s], expected[s]),
                  "14a round %d slice %d drifted off static worker thread", round, s);
        }
    }
    CHECK(atomic_load(&ctx.caller_extra_steals) == 0, "14a zero caller steals across 40 rounds");

    /* Coarse dispatch preserves exact static slice==worker_tid too */
    memset(ctx.slice_runs, 0, sizeof(ctx.slice_runs));
    ctx.delay_workers = 0;
    TriPiExecTaskItem items[3] = {
        { static_pin_probe_fn, &ctx },
        { static_pin_probe_fn, &ctx },
        { static_pin_probe_fn, &ctx },
    };
    tripi_executor_dispatch_coarse(ex, items, 3);
    for (int s = 0; s < 4; s++) {
        CHECK(ctx.slice_runs[s] == 3, "14a coarse slice %d runs=%d", s, ctx.slice_runs[s]);
        CHECK(pthread_equal(ctx.slice_owner[s], expected[s]), "14a coarse static mapping");
    }

    /* Active-thread scaling down to 2 preserves static slice==worker_tid for 0..1 */
    CHECK(tripi_executor_set_active_threads(ex, 2) == 2, "14a scale to 2");
    for (int round = 0; round < 10; round++) {
        memset(ctx.slice_runs, 0, sizeof(ctx.slice_runs));
        tripi_executor_dispatch(ex, static_pin_probe_fn, &ctx);
        CHECK(ctx.slice_runs[0] == 1 && ctx.slice_runs[1] == 1 &&
              ctx.slice_runs[2] == 0 && ctx.slice_runs[3] == 0, "14a act=2 runs");
        CHECK(pthread_equal(ctx.slice_owner[0], expected[0]) &&
              pthread_equal(ctx.slice_owner[1], expected[1]), "14a act=2 static owners");
    }
    CHECK(tripi_executor_set_active_threads(ex, 4) == 4, "14a restore to 4");

    /* Nested dispatch inside static workers falls back to dynamic stealing without deadlock */
    Suite14NestedCtx nc = { .ex = ex };
    atomic_init(&nc.inner_runs, 0);
    tripi_executor_dispatch(ex, suite14_nested_outer_fn, &nc);
    CHECK(atomic_load(&nc.inner_runs) == 16, "14a nested dispatch ran 4x4=16 slices");

    tripi_executor_destroy(ex);
    printf("  [PASS] Suite 14a: Static slice==worker_tid determinism, zero caller stealing & nested fallback\n");
}

typedef struct {
    TriPiExecutor *ex;
    pthread_t      caller_tid;
    int            total;
    int           *hits;
    _Atomic int    caller_steals;
} MixedStaticJobCtx;

static void mixed_static_fn(int tid, int nt, void *p) {
    MixedStaticJobCtx *c = (MixedStaticJobCtx *)p;
    if (tid > 0 && pthread_equal(pthread_self(), c->caller_tid)) {
        atomic_fetch_add_explicit(&c->caller_steals, 1, memory_order_relaxed);
    }
    int lo = 0, hi = 0;
    tripi_executor_split_range(c->ex, tid, nt, c->total, 4, &lo, &hi);
    for (int i = lo; i < hi; i++) c->hits[i] += 1;
}

typedef struct {
    int        *hits;
    int         max_nt;
    _Atomic int bad_tid;
} MixedRangeJobCtx;

static void mixed_range_fn(int start, int end, int worker_tid, void *p) {
    MixedRangeJobCtx *c = (MixedRangeJobCtx *)p;
    if (worker_tid < 0 || worker_tid >= c->max_nt) {
        atomic_fetch_add_explicit(&c->bad_tid, 1, memory_order_relaxed);
    }
    for (int i = start; i < end; i++) c->hits[i] += 1;
}

typedef struct {
    TriPiExecutor     *ex;
    pthread_barrier_t *bar;
    int                is_range_lane;
    int                rounds;
    _Atomic int       *failures;
} MixedLaneArg;

static void *mixed_lane_thread(void *arg) {
    MixedLaneArg *a = (MixedLaneArg *)arg;
    pthread_barrier_wait(a->bar);
    if (!a->is_range_lane) {
        int hits[256];
        for (int r = 0; r < a->rounds; r++) {
            memset(hits, 0, sizeof(hits));
            MixedStaticJobCtx jc = { a->ex, pthread_self(), 256, hits, 0 };
            tripi_executor_dispatch(a->ex, mixed_static_fn, &jc);
            if (atomic_load(&jc.caller_steals) != 0) {
                atomic_fetch_add(a->failures, 1);
            }
            for (int i = 0; i < 256; i++) {
                if (hits[i] != 1) {
                    atomic_fetch_add(a->failures, 1);
                    break;
                }
            }
        }
    } else {
        int hits[512];
        for (int r = 0; r < a->rounds; r++) {
            memset(hits, 0, sizeof(hits));
            MixedRangeJobCtx rc = { hits, 4, 0 };
            tripi_executor_dispatch_parallel(a->ex, 512, 16, mixed_range_fn, &rc);
            if (atomic_load(&rc.bad_tid) != 0) {
                atomic_fetch_add(a->failures, 1);
            }
            for (int i = 0; i < 512; i++) {
                if (hits[i] != 1) {
                    atomic_fetch_add(a->failures, 1);
                    break;
                }
            }
        }
    }
    return NULL;
}

static void test_suite_14b_concurrent_static_and_range_stress(void) {
    TriPiExecutorConfig cfg;
    tripi_executor_config_default(&cfg);
    cfg.n_threads  = 4;
    cfg.spin_limit = 32;
    cfg.pin_caller = false;
    TriPiExecutor *ex = tripi_executor_create(&cfg);
    CHECK(ex != NULL, "14b create shared executor");

    pthread_barrier_t bar;
    CHECK(pthread_barrier_init(&bar, NULL, 4) == 0, "14b barrier init");
    _Atomic int failures = 0;
    MixedLaneArg args[4] = {
        { ex, &bar, 0, 80, &failures },
        { ex, &bar, 0, 80, &failures },
        { ex, &bar, 1, 80, &failures },
        { ex, &bar, 1, 80, &failures },
    };
    pthread_t th[4];
    for (int i = 0; i < 4; i++) {
        CHECK(pthread_create(&th[i], NULL, mixed_lane_thread, &args[i]) == 0, "14b spawn %d", i);
    }
    for (int i = 0; i < 4; i++) {
        CHECK(pthread_join(th[i], NULL) == 0, "14b join %d", i);
    }
    pthread_barrier_destroy(&bar);
    CHECK(atomic_load(&failures) == 0, "14b concurrent static+range failures=%d", atomic_load(&failures));

    tripi_executor_destroy(ex);
    printf("  [PASS] Suite 14b: Concurrent multi-caller static + range dispatch stress (4 callers x 80 rounds)\n");
}

static TriPiRuntime *mk_pinned_runtime(uint32_t workers, int c0, int c1) {
    TriPiRuntimeConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.abi_version  = TRIPI_V4_ABI_VERSION;
    cfg.struct_size  = sizeof(cfg);
    cfg.worker_count = workers;
    for (int i = 0; i < TRIPI_V4_MAX_THREADS; i++) cfg.cpu_ids[i] = -1;
    cfg.cpu_ids[0] = c0;
    if (workers > 1u) cfg.cpu_ids[1] = c1;
    TriPiRuntime *rt = NULL;
    CHECK(tripi_runtime_create(&cfg, &rt) == TRIPI_OK && rt != NULL, "mk_pinned_runtime");
    return rt;
}

static void test_suite_14c_runtime_caller_pin_and_restore(void) {
    cpu_set_t orig;
    CPU_ZERO(&orig);
    if (pthread_getaffinity_np(pthread_self(), sizeof(orig), &orig) != 0) {
        printf("  [PASS] Suite 14c: TriPiRuntime caller pin/restore (skipped: getaffinity unavailable)\n");
        return;
    }
    int avail[2] = { -1, -1 };
    int n_avail = 0;
    for (int c = 0; c < CPU_SETSIZE && n_avail < 2; c++) {
        if (CPU_ISSET(c, &orig)) avail[n_avail++] = c;
    }
    CHECK(n_avail >= 1, "14c at least 1 CPU available");
    int c0 = avail[0];
    int c1 = (n_avail >= 2) ? avail[1] : avail[0];
    unsetenv("TRIPI_NO_PIN");

    /* 1. Single runtime create pins caller to cpu_ids[0]; destroy restores orig */
    TriPiRuntime *rt = mk_pinned_runtime(2u, c0, c1);
    cpu_set_t cur;
    CPU_ZERO(&cur);
    CHECK(pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) == 0, "14c getaffinity pinned");
    CHECK(CPU_COUNT(&cur) == 1 && CPU_ISSET(c0, &cur), "14c create must pin caller to cpu_ids[0]=%d", c0);
    tripi_runtime_destroy(rt);

    CPU_ZERO(&cur);
    CHECK(pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) == 0, "14c getaffinity restored");
    CHECK(CPU_EQUAL(&orig, &cur), "14c destroy must restore original affinity");

    /* 2. Explicit tripi_runtime_restore_caller_affinity (server tripi_scheduler pattern) */
    rt = mk_pinned_runtime(2u, c0, c1);
    tripi_runtime_restore_caller_affinity(rt);
    CPU_ZERO(&cur);
    CHECK(pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) == 0, "14c explicit restore");
    CHECK(CPU_EQUAL(&orig, &cur), "14c explicit restore returns orig");
    tripi_runtime_restore_caller_affinity(rt); /* idempotent second call */
    tripi_runtime_destroy(rt);
    CPU_ZERO(&cur);
    CHECK(pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) == 0 && CPU_EQUAL(&orig, &cur),
          "14c destroy after explicit restore keeps orig");

    /* 3. Multi-instance LIFO and FIFO destroy order (requires >= 2 distinct CPUs) */
    if (n_avail >= 2) {
        /* LIFO: create(rt1: c0), create(rt2: c1), destroy(rt2) -> c0, destroy(rt1) -> orig */
        TriPiRuntime *rt1 = mk_pinned_runtime(2u, c0, c1);
        TriPiRuntime *rt2 = mk_pinned_runtime(2u, c1, c0);
        CPU_ZERO(&cur);
        CHECK(pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) == 0 &&
              CPU_COUNT(&cur) == 1 && CPU_ISSET(c1, &cur), "14c LIFO rt2 pinned to c1");
        tripi_runtime_destroy(rt2);
        CPU_ZERO(&cur);
        CHECK(pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) == 0 &&
              CPU_COUNT(&cur) == 1 && CPU_ISSET(c0, &cur), "14c LIFO after destroy(rt2) pinned to c0");
        tripi_runtime_destroy(rt1);
        CPU_ZERO(&cur);
        CHECK(pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) == 0 &&
              CPU_EQUAL(&orig, &cur), "14c LIFO after destroy(rt1) restored to orig");

        /* FIFO: create(rt1: c0), create(rt2: c1), destroy(rt1) -> stays c1, destroy(rt2) -> orig */
        rt1 = mk_pinned_runtime(2u, c0, c1);
        rt2 = mk_pinned_runtime(2u, c1, c0);
        tripi_runtime_destroy(rt1);
        CPU_ZERO(&cur);
        CHECK(pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) == 0 &&
              CPU_COUNT(&cur) == 1 && CPU_ISSET(c1, &cur), "14c FIFO after destroy(rt1) stays on c1");
        tripi_runtime_destroy(rt2);
        CPU_ZERO(&cur);
        CHECK(pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) == 0 &&
              CPU_EQUAL(&orig, &cur), "14c FIFO after destroy(rt2) restored to orig");
    }

    /* 4. TRIPI_NO_PIN=1 opt-out preserves caller affinity untouched */
    CHECK(setenv("TRIPI_NO_PIN", "1", 1) == 0, "14c setenv TRIPI_NO_PIN");
    rt = mk_pinned_runtime(2u, c0, c1);
    CPU_ZERO(&cur);
    CHECK(pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) == 0 &&
          CPU_EQUAL(&orig, &cur), "14c TRIPI_NO_PIN=1 must skip caller pin");
    tripi_runtime_destroy(rt);
    unsetenv("TRIPI_NO_PIN");
    CPU_ZERO(&cur);
    CHECK(pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) == 0 &&
          CPU_EQUAL(&orig, &cur), "14c post-TRIPI_NO_PIN orig");

    printf("  [PASS] Suite 14c: TriPiRuntime caller pin & LIFO/FIFO/explicit/TRIPI_NO_PIN restore\n");
}

static void test_suite_14d_merge_npu_delta_layer_parity(void) {
    TestBag bag = {0};
    uint64_t rng = 0x14D0CAFEBEEF0001ULL;
    TriPiRuntime *rt = mk_runtime(4u);

    /* Build 3-layer MoE with H=256 (so N=17 -> 4352 >= 4096 exercises all parallel NPU merge paths):
     *   layer 0: ffn_res_hs + ffn_res_s + ffn_res_b (ZAYA1.5 with bias)
     *   layer 1: ffn_res_hs + ffn_res_s, ffn_res_b == NULL (ZAYA1.5 without bias)
     *   layer 2: no ffn_res_hs/s (delegates to tripi_v4_moe_merge_npu_delta) */
    const int nl = 3, H = 256, NH = 4, NKV = 2, HD = 64, NE = 2, TOPK = 1, FF = 64, V = 16, tmax = 32;
    const int q_dim = NH * HD, kv_dim = NKV * HD;
    const size_t gate_rb = tripi_ggml_row_bytes(GGML_T_Q8_0, H);
    const size_t down_rb = tripi_ggml_row_bytes(GGML_T_Q8_0, FF);

    TriPiV4MoeLayer *layers = (TriPiV4MoeLayer *)bag_calloc(&bag, (size_t)nl * sizeof(*layers));
    for (int l = 0; l < nl; l++) {
        TriPiV4MoeLayer *L = &layers[l];
        L->attn_norm = mk_ones(&bag, (size_t)H, 1.0f);
        L->ffn_norm  = mk_ones(&bag, (size_t)H, 1.0f);
        L->use_rope  = 1;
        L->ff_exp    = FF;
        L->wq = mk_q8_0(&bag, &rng, q_dim, H, 0.08f);  L->tq = GGML_T_Q8_0;
        L->wk = mk_q8_0(&bag, &rng, kv_dim, H, 0.08f); L->tk = GGML_T_Q8_0;
        L->wv = mk_q8_0(&bag, &rng, kv_dim, H, 0.08f); L->tv = GGML_T_Q8_0;
        L->wo = mk_q8_0(&bag, &rng, H, q_dim, 0.08f);  L->to = GGML_T_Q8_0;
        L->router_w    = mk_f32(&bag, &rng, (size_t)NE * (size_t)H, 0.1f);
        L->gate_stride = (uint64_t)FF * (uint64_t)gate_rb;
        L->up_stride   = (uint64_t)FF * (uint64_t)gate_rb;
        L->down_stride = (uint64_t)H  * (uint64_t)down_rb;
        L->wgate_exps  = mk_q8_0(&bag, &rng, NE * FF, H, 0.08f); L->tgate = GGML_T_Q8_0;
        L->wup_exps    = mk_q8_0(&bag, &rng, NE * FF, H, 0.08f); L->tup   = GGML_T_Q8_0;
        L->wdown_exps  = mk_q8_0(&bag, &rng, NE * H, FF, 0.08f); L->tdown = GGML_T_Q8_0;
        if (l == 0 || l == 1) {
            L->ffn_res_hs = mk_f32(&bag, &rng, (size_t)H, 1.25f);
            L->ffn_res_s  = mk_f32(&bag, &rng, (size_t)H, 1.25f);
            if (l == 0) L->ffn_res_b = mk_f32(&bag, &rng, (size_t)H, 0.25f);
        }
    }
    TriPiV4MoeSpec spec;
    memset(&spec, 0, sizeof(spec));
    spec.nl = nl; spec.H = H; spec.NH = NH; spec.NKV = NKV; spec.HD = HD;
    spec.NE = NE; spec.TOPK = TOPK; spec.FF = FF; spec.vocab = V; spec.tmax = tmax;
    spec.rope_type = 1; spec.eps = 1e-5f; spec.rope_theta = 10000.0f;
    spec.tok_embd = mk_q8_0(&bag, &rng, V, H, 0.2f); spec.tok_embd_type = GGML_T_Q8_0;
    spec.out_norm = mk_ones(&bag, (size_t)H, 1.0f);
    spec.output_w = mk_q8_0(&bag, &rng, V, H, 0.1f); spec.output_type = GGML_T_Q8_0;
    spec.layers   = layers;

    TriPiV4Moe *m = NULL;
    CHECK(tripi_v4_moe_create_kv(rt, &spec, 0, 0, 0, &m) == TRIPI_OK && m != NULL, "14d moe create");

    /* Capture raw x_buf rows via final aux hook */
    const int32_t aux_id = nl;
    tripi_v4_moe_set_aux_layers(m, &aux_id, 1);

    const int N = 17; /* odd prime > nt=4; N*H = 4352 >= 4096 */
    float *x_init    = mk_f32(&bag, &rng, (size_t)N * (size_t)H, 2.0f);
    float *npu_delta = mk_f32(&bag, &rng, (size_t)N * (size_t)H, 1.5f);
    float *ref_rows  = (float *)bag_calloc(&bag, (size_t)N * (size_t)H * sizeof(float));
    float *got_rows  = (float *)bag_calloc(&bag, (size_t)N * (size_t)H * sizeof(float));
    int32_t top_ids[17];
    float   top_wts[17];
    for (int t = 0; t < N; t++) { top_ids[t] = t & 1; top_wts[t] = 1.0f; }

    /* Part 1: exact n=1 vs n=17 parity (and analytic formula check) across layers 0, 1, 2
     *         with both npu_delta != NULL and npu_delta == NULL */
    for (int l = 0; l < nl; l++) {
        for (int with_npu = 0; with_npu <= 1; with_npu++) {
            const float *nd = with_npu ? npu_delta : NULL;

            /* Run n=1 row-by-row (single-row fast path) with zero cpu moe_out */
            for (int t = 0; t < N; t++) {
                tripi_v4_moe_embed_override(m, x_init + (size_t)t * (size_t)H, 1);
                tripi_v4_moe_run_cpu_exps_cur(m, l, 1, &top_ids[t], &top_wts[t], 0, 0);
                tripi_v4_moe_merge_npu_delta_layer(m, l, 1, nd ? (nd + (size_t)t * (size_t)H) : NULL);
                tripi_v4_moe_capture_final_aux(m, 1);
                CHECK(tripi_v4_moe_get_aux(m, ref_rows + (size_t)t * (size_t)H, 1) == 1, "14d get_aux n=1");
            }

            /* Run n=17 in one parallel call (nt=4) */
            tripi_v4_moe_embed_override(m, x_init, N);
            tripi_v4_moe_run_cpu_exps_cur(m, l, N, top_ids, top_wts, 0, 0);
            tripi_v4_moe_merge_npu_delta_layer(m, l, N, nd);
            tripi_v4_moe_capture_final_aux(m, N);
            CHECK(tripi_v4_moe_get_aux(m, got_rows, N) == N, "14d get_aux n=17");

            CHECK(max_abs_diff(got_rows, ref_rows, (size_t)N * (size_t)H) < 1e-6f,
                  "14d layer=%d with_npu=%d n=1 vs n=17 mismatch", l, with_npu);

            /* Analytic closed-form check */
            for (int t = 0; t < N; t++) {
                const float *x0 = x_init + (size_t)t * (size_t)H;
                const float *d0 = nd ? (nd + (size_t)t * (size_t)H) : NULL;
                const float *g0 = got_rows + (size_t)t * (size_t)H;
                for (int i = 0; i < H; i++) {
                    float exp_v;
                    if (layers[l].ffn_res_hs && layers[l].ffn_res_s) {
                        float mv = d0 ? d0[i] : 0.0f;
                        exp_v = mv * layers[l].ffn_res_hs[i] + x0[i] * layers[l].ffn_res_s[i];
                        if (layers[l].ffn_res_b) exp_v += layers[l].ffn_res_b[i];
                    } else {
                        exp_v = x0[i] + (d0 ? d0[i] : 0.0f);
                    }
                    CHECK(fabsf(g0[i] - exp_v) < 1e-5f,
                          "14d analytic l=%d npu=%d t=%d i=%d got=%g exp=%g", l, with_npu, t, i, g0[i], exp_v);
                }
            }
        }
    }

    /* Part 2: non-zero cpu moe_out parity between nt=1 fast path and nt=4 parallel path */
    for (int l = 0; l < 2; l++) {
        CHECK(tripi_runtime_set_active_threads(rt, 1) == 1, "14d set nt=1");
        tripi_v4_moe_embed_override(m, x_init, N);
        tripi_v4_moe_dense_attn_start(m, l, N, 0, NULL);
        tripi_v4_moe_run_cpu_exps_cur(m, l, N, top_ids, top_wts, 0, NE);
        tripi_v4_moe_merge_npu_delta_layer(m, l, N, npu_delta);
        tripi_v4_moe_capture_final_aux(m, N);
        CHECK(tripi_v4_moe_get_aux(m, ref_rows, N) == N, "14d get_aux nt=1");

        CHECK(tripi_runtime_set_active_threads(rt, 4) == 4, "14d set nt=4");
        tripi_v4_moe_embed_override(m, x_init, N);
        tripi_v4_moe_dense_attn_start(m, l, N, 0, NULL);
        tripi_v4_moe_run_cpu_exps_cur(m, l, N, top_ids, top_wts, 0, NE);
        tripi_v4_moe_merge_npu_delta_layer(m, l, N, npu_delta);
        tripi_v4_moe_capture_final_aux(m, N);
        CHECK(tripi_v4_moe_get_aux(m, got_rows, N) == N, "14d get_aux nt=4");

        CHECK(max_abs_diff(got_rows, ref_rows, (size_t)N * (size_t)H) < 1e-5f,
              "14d non-zero moe_out layer=%d nt=1 vs nt=4 parity", l);
    }

    /* Part 3: folded merge (g_fold=3) & npu_xb parity across nt=1 vs nt=4 */
    float *folded = mk_f32(&bag, &rng, 3u * (size_t)N * (size_t)H, 0.75f);
    CHECK(tripi_runtime_set_active_threads(rt, 1) == 1, "14d fold nt=1");
    tripi_v4_moe_embed_override(m, x_init, N);
    tripi_v4_moe_run_cpu_exps_cur(m, 0, N, top_ids, top_wts, 0, 0);
    tripi_v4_moe_merge_npu_delta_folded(m, N, 3, folded);
    tripi_v4_moe_capture_final_aux(m, N);
    CHECK(tripi_v4_moe_get_aux(m, ref_rows, N) == N, "14d fold ref");

    CHECK(tripi_runtime_set_active_threads(rt, 4) == 4, "14d fold nt=4");
    tripi_v4_moe_embed_override(m, x_init, N);
    tripi_v4_moe_run_cpu_exps_cur(m, 0, N, top_ids, top_wts, 0, 0);
    tripi_v4_moe_merge_npu_delta_folded(m, N, 3, folded);
    tripi_v4_moe_capture_final_aux(m, N);
    CHECK(tripi_v4_moe_get_aux(m, got_rows, N) == N, "14d fold got");
    CHECK(max_abs_diff(got_rows, ref_rows, (size_t)N * (size_t)H) < 1e-6f, "14d folded merge parity");

    tripi_v4_moe_destroy(m);
    tripi_runtime_destroy(rt);
    bag_free(&bag);
    printf("  [PASS] Suite 14d: tripi_v4_moe_merge_npu_delta_layer (& folded) n=1 vs n>1 & nt=1 vs nt=4 parity\n");
}

typedef struct {
    _Atomic int cnt;
    _Atomic int sense;
} __attribute__((aligned(64))) Suite14eBarrier;

static void suite14e_barrier(Suite14eBarrier *bar, int *ls, int nt) {
    if (nt <= 1) return;
    int s = (*ls) ^ 1;
    *ls = s;
    if (atomic_fetch_add_explicit(&bar->cnt, 1, memory_order_acq_rel) + 1 == nt) {
        atomic_store_explicit(&bar->cnt, 0, memory_order_relaxed);
        atomic_store_explicit(&bar->sense, s, memory_order_release);
    } else {
        while (atomic_load_explicit(&bar->sense, memory_order_acquire) != s) {
            sched_yield();
        }
    }
}

typedef struct {
    Suite14eBarrier bar;
    int             n_phases;
    int             expected_cix_cpu;
    pthread_t       caller_thread;
    int             phase_buf[TRIPI_EXEC_MAX_THREADS];
    _Atomic int     mismatch;
    _Atomic int     aff_ok;
    _Atomic int     steals;
} Suite14eDfCtx;

static void suite14e_df_barrier_fn(int tid, int nt, void *p) {
    Suite14eDfCtx *c = (Suite14eDfCtx *)p;
    int ls = 0;
    if (tid > 0 && pthread_equal(pthread_self(), c->caller_thread)) {
        atomic_fetch_add_explicit(&c->steals, 1, memory_order_relaxed);
    }
    if (tid == 0 && c->expected_cix_cpu >= 0) {
        cpu_set_t cur;
        CPU_ZERO(&cur);
        if (pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) == 0 &&
            CPU_COUNT(&cur) == 1 && CPU_ISSET(c->expected_cix_cpu, &cur)) {
            atomic_store_explicit(&c->aff_ok, 1, memory_order_relaxed);
        }
    }
    for (int ph = 0; ph < c->n_phases; ph++) {
        c->phase_buf[tid] = (ph + 1) * 100 + tid;
        suite14e_barrier(&c->bar, &ls, nt);
        if (tid == 0) {
            for (int t = 0; t < nt; t++) {
                if (c->phase_buf[t] != (ph + 1) * 100 + t) {
                    atomic_fetch_add_explicit(&c->mismatch, 1, memory_order_relaxed);
                }
            }
        }
        suite14e_barrier(&c->bar, &ls, nt);
    }
}

typedef struct {
    TriPiExecutor *cix_exec;
    int            cix_cpu;
    int            rt_cpu;
    _Atomic int    nested_ok;
} Suite14eCrossExecCtx;

static void suite14e_cross_exec_outer_fn(int tid, int nt, void *p) {
    (void)nt;
    if (tid != 0) return;
    Suite14eCrossExecCtx *cc = (Suite14eCrossExecCtx *)p;
    Suite14eDfCtx dfc;
    memset(&dfc, 0, sizeof(dfc));
    atomic_init(&dfc.bar.cnt, 0);
    atomic_init(&dfc.bar.sense, 0);
    dfc.n_phases         = 65;
    dfc.expected_cix_cpu = cc->cix_cpu;
    dfc.caller_thread    = pthread_self();
    atomic_init(&dfc.mismatch, 0);
    atomic_init(&dfc.aff_ok, 0);
    atomic_init(&dfc.steals, 0);

    TriPiExecAffGuard guard;
    int g_rc = tripi_executor_aff_guard_enter(cc->cix_cpu, &guard);
    tripi_executor_dispatch(cc->cix_exec, suite14e_df_barrier_fn, &dfc);
    (void)tripi_executor_aff_guard_leave(&guard);

    cpu_set_t cur;
    CPU_ZERO(&cur);
    int aff_back = (pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) == 0 &&
                    CPU_COUNT(&cur) == 1 && CPU_ISSET(cc->rt_cpu, &cur));
    if (g_rc == 0 && aff_back &&
        atomic_load(&dfc.aff_ok) == 1 &&
        atomic_load(&dfc.mismatch) == 0 &&
        atomic_load(&dfc.steals) == 0) {
        atomic_store_explicit(&cc->nested_ok, 1, memory_order_release);
    }
}

static void suite14e_destroy_exec_preserve_aff(TriPiExecutor *ex) {
    cpu_set_t cur;
    CPU_ZERO(&cur);
    int have = (pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) == 0);
    tripi_executor_destroy(ex);
    if (have) (void)pthread_setaffinity_np(pthread_self(), sizeof(cur), &cur);
}

static void test_suite_14e_cross_slice_cix_dflash_and_affinity_handoff(void) {
    cpu_set_t orig;
    CPU_ZERO(&orig);
    if (pthread_getaffinity_np(pthread_self(), sizeof(orig), &orig) != 0) {
        printf("  [PASS] Suite 14e: Cross-slice RC #2/#3/#4 handoff (skipped: getaffinity unavailable)\n");
        return;
    }
    int avail[2] = { -1, -1 };
    int n_avail = 0;
    for (int c = 0; c < CPU_SETSIZE && n_avail < 2; c++) {
        if (CPU_ISSET(c, &orig)) avail[n_avail++] = c;
    }
    CHECK(n_avail >= 1, "14e at least 1 CPU available");
    int c0 = avail[0];
    int c1 = (n_avail >= 2) ? avail[1] : avail[0];
    unsetenv("TRIPI_NO_PIN");

    /* 1. RC #2 (V4TlsPinState -> c0) x RC #4 (scoped TriPiExecAffGuard -> c1) x RC #3 (static DfBarrier):
     *    both direct dispatch and cross-executor nested dispatch (g_exec_tls_frame != NULL on rt->exec). */
    TriPiRuntime *rt = mk_pinned_runtime(2u, c0, c1);
    TriPiExecutorConfig ccfg;
    tripi_executor_config_default(&ccfg);
    ccfg.n_threads  = 4;
    ccfg.spin_limit = 64;
    ccfg.pin_caller = false;
    TriPiExecutor *cix_exec = tripi_executor_create(&ccfg);
    CHECK(cix_exec != NULL, "14e create cix_exec");
    CHECK(tripi_executor_get_spawned_threads(cix_exec) == 4 &&
          tripi_executor_get_active_threads(cix_exec) == 4, "14e cix_exec thread counts");

    cpu_set_t cur;
    CPU_ZERO(&cur);
    CHECK(pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) == 0 &&
          CPU_COUNT(&cur) == 1 && CPU_ISSET(c0, &cur), "14e rt pinned to c0");

    /* Direct 65-phase DfBarrier dispatch under scoped TriPiExecAffGuard(c1) */
    Suite14eDfCtx dfc;
    memset(&dfc, 0, sizeof(dfc));
    atomic_init(&dfc.bar.cnt, 0);
    atomic_init(&dfc.bar.sense, 0);
    dfc.n_phases         = 65;
    dfc.expected_cix_cpu = c1;
    dfc.caller_thread    = pthread_self();
    atomic_init(&dfc.mismatch, 0);
    atomic_init(&dfc.aff_ok, 0);
    atomic_init(&dfc.steals, 0);

    TriPiExecAffGuard guard;
    CHECK(tripi_executor_aff_guard_enter(c1, &guard) == 0, "14e guard enter c1");
    tripi_executor_dispatch(cix_exec, suite14e_df_barrier_fn, &dfc);
    CHECK(tripi_executor_aff_guard_leave(&guard) == 0, "14e guard leave");
    CHECK(atomic_load(&dfc.aff_ok) == 1, "14e caller pinned to c1 inside cix_exec dispatch");
    CHECK(atomic_load(&dfc.mismatch) == 0, "14e 65-phase DfBarrier zero phase mismatch");
    CHECK(atomic_load(&dfc.steals) == 0, "14e static dispatch zero caller steals");

    CPU_ZERO(&cur);
    CHECK(pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) == 0 &&
          CPU_COUNT(&cur) == 1 && CPU_ISSET(c0, &cur),
          "14e guard leave must restore rt pin c0 without leaking c1 or orig");

    /* Cross-executor nested dispatch: inside an outer TriPiExecutor callback
     * (g_exec_tls_frame != NULL, f->ex == outer_exec != cix_exec), dispatching onto
     * cix_exec must stay static and never deadlock DfBarrier while preserving rt's c0 pin! */
    TriPiExecutor *outer_exec = tripi_executor_create(&ccfg);
    CHECK(outer_exec != NULL, "14e create outer_exec");
    Suite14eCrossExecCtx cc = { .cix_exec = cix_exec, .cix_cpu = c1, .rt_cpu = c0 };
    atomic_init(&cc.nested_ok, 0);
    tripi_executor_dispatch(outer_exec, suite14e_cross_exec_outer_fn, &cc);
    CHECK(atomic_load(&cc.nested_ok) == 1,
          "14e cross-executor nested DfBarrier + scoped affinity handoff succeeded");
    suite14e_destroy_exec_preserve_aff(outer_exec);
    CPU_ZERO(&cur);
    CHECK(pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) == 0 &&
          CPU_COUNT(&cur) == 1 && CPU_ISSET(c0, &cur),
          "14e outer_exec destroy preserved live rt pin c0");

    /* Teardown Order A: destroy(rt) -> orig, then destroy(cix_exec) must keep orig (no stale c0 leak!) */
    tripi_runtime_destroy(rt);
    CPU_ZERO(&cur);
    CHECK(pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) == 0 &&
          CPU_EQUAL(&orig, &cur), "14e Order A after destroy(rt) restored orig");
    suite14e_destroy_exec_preserve_aff(cix_exec);
    CPU_ZERO(&cur);
    CHECK(pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) == 0 &&
          CPU_EQUAL(&orig, &cur), "14e Order A after destroy(cix_exec) kept orig");

    /* Teardown Order B: create(cix_exec) while orig -> create(rt: c0) -> destroy(cix_exec) keeps c0 -> destroy(rt) restores orig */
    cix_exec = tripi_executor_create(&ccfg);
    CHECK(cix_exec != NULL, "14e Order B create cix_exec");
    rt = mk_pinned_runtime(2u, c0, c1);
    suite14e_destroy_exec_preserve_aff(cix_exec);
    CPU_ZERO(&cur);
    CHECK(pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) == 0 &&
          CPU_COUNT(&cur) == 1 && CPU_ISSET(c0, &cur),
          "14e Order B destroy(cix_exec) must preserve live rt pin c0");
    tripi_runtime_destroy(rt);
    CPU_ZERO(&cur);
    CHECK(pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) == 0 &&
          CPU_EQUAL(&orig, &cur), "14e Order B destroy(rt) restored orig");

    /* 2. Pinned rt1(c0) + unpinned rt2(-1) FIFO teardown must NEVER clobber orig back to stale c0 */
    TriPiRuntime *rt1 = mk_pinned_runtime(2u, c0, c1);
    TriPiRuntime *rt2 = mk_runtime(2u); /* cpu_ids[0] = -1 (unpinned) */
    tripi_runtime_destroy(rt1);
    CPU_ZERO(&cur);
    CHECK(pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) == 0 &&
          CPU_EQUAL(&orig, &cur), "14e FIFO pinned+unpinned after destroy(rt1) restored orig");
    tripi_runtime_restore_caller_affinity(rt2);
    CPU_ZERO(&cur);
    CHECK(pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) == 0 &&
          CPU_EQUAL(&orig, &cur), "14e restore on unpinned rt2 must keep orig");
    tripi_runtime_destroy(rt2);
    CPU_ZERO(&cur);
    CHECK(pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) == 0 &&
          CPU_EQUAL(&orig, &cur), "14e destroy(unpinned rt2) must keep orig (no stale c0 clobber)");

    printf("  [PASS] Suite 14e: Cross-slice RC #2/#3/#4 DfBarrier + V4TlsPinState/AffGuard handoff & teardown isolation\n");
}

static void test_suite_14_rc123_guards(void) {
    test_suite_14a_static_slice_tid_and_no_caller_steal();
    test_suite_14b_concurrent_static_and_range_stress();
    test_suite_14c_runtime_caller_pin_and_restore();
    test_suite_14d_merge_npu_delta_layer_parity();
    test_suite_14e_cross_slice_cix_dflash_and_affinity_handoff();
}

static void test_suite_15_moe_qwen35_mhsp(void) {
    TestBag bag = {0};
    TriPiRuntime *rt = mk_runtime(2u);

    /* Positive gate: linear-KV GDN + Full-Attn hybrid (qwen35 / MiniCPM-V-4.7-1B layout) */
    TriPiV4Moe *m = build_moe_variant(&bag, rt, 0x15150001ULL, MOE_KIND_GDN_HDMD, 0, 0, 0, 3);
    CHECK(tripi_v4_moe_supports_mhsp(m) == 1, "GDN+FullAttn v4_moe supports MHSP");

    /* Negative gates: SWA, ShortConv, and bounded KV ring must all fail closed */
    TriPiV4Moe *m_swa = build_moe_variant(&bag, rt, 0x15150002ULL, MOE_KIND_PREATTN_RELU_SWA, 0, 0, 0, 3);
    TriPiV4Moe *m_sc  = build_moe_variant(&bag, rt, 0x15150003ULL, MOE_KIND_SHORTCONV_LFM3, 0, 0, 0, 3);
    TriPiV4Moe *m_win = build_moe_variant(&bag, rt, 0x15150004ULL, MOE_KIND_GDN_HDMD, 0, 16, 4, 3);
    CHECK(tripi_v4_moe_supports_mhsp(m_swa) == 0, "SWA v4_moe rejects MHSP");
    CHECK(tripi_v4_moe_supports_mhsp(m_sc)  == 0, "ShortConv v4_moe rejects MHSP");
    CHECK(tripi_v4_moe_supports_mhsp(m_win) == 0, "bounded-KV v4_moe rejects MHSP");
    tripi_v4_moe_destroy(m_swa);
    tripi_v4_moe_destroy(m_sc);
    tripi_v4_moe_destroy(m_win);

    /* Full cold reference over 9 tokens */
    const int32_t full[9] = { 3, 7, 11, 15, 19, 23, 2, 5, 14 };
    float h_ref[64], lg_ref[32];
    tripi_v4_moe_reset_kv(m);
    int32_t ref_tok = tripi_v4_moe_prefill(m, full, 9, 0, h_ref, 1);
    CHECK(ref_tok >= 0 && ref_tok < 32, "moe mhsp ref_tok=%d", ref_tok);
    tripi_v4_moe_logits(m, h_ref, lg_ref);

    /* Capture prefix [0..6) */
    uint8_t mfp[32], tfp[32], afp[32], psha[32], bad_mfp[32], bad_afp[32];
    memset(mfp, 0xA1, 32);
    memset(tfp, 0xB2, 32);
    memset(afp, 0x00, 32);
    memset(bad_mfp, 0xEE, 32);
    memset(bad_afp, 0xDD, 32);
    tripi_hybrid_prefix_token_sha256(full, 6u, psha);

    tripi_v4_moe_reset_kv(m);
    (void)tripi_v4_moe_prefill(m, full, 6, 0, NULL, 0);

    const TriPiHybridRecurrentQuant quants[3] = {
        TRIPI_HYBRID_RECURRENT_FP32,
        TRIPI_HYBRID_RECURRENT_INT8_G32,
        TRIPI_HYBRID_RECURRENT_BF16
    };
    size_t sizes[3] = { 0, 0, 0 };
    for (int qi = 0; qi < 3; qi++) {
        TriPiHybridRecurrentQuant rq = quants[qi];
        /* Re-prefill prefix cleanly in two chunks ([0..3) then [3..6)) before each serialize */
        tripi_v4_moe_reset_kv(m);
        (void)tripi_v4_moe_prefill(m, full, 3, 0, NULL, 0);
        (void)tripi_v4_moe_prefill(m, full + 3, 3, 3, NULL, 0);

        size_t sz = tripi_v4_moe_mhsp_size_ex(m, 6, rq);
        CHECK(sz > TRIPI_Q4_MHSP_HEADER_BYTES, "moe mhsp rq=%d size=%zu", (int)rq, sz);
        sizes[qi] = sz;
        uint8_t *buf = (uint8_t *)bag_calloc(&bag, sz);
        size_t written = 0u;
        char err[256] = {0};
        CHECK(tripi_v4_moe_mhsp_serialize_ex(m, 6, rq, mfp, tfp, afp, psha, buf, sz, &written, err, sizeof(err)) == 0 &&
              written == sz, "moe mhsp rq=%d serialize: %s", (int)rq, err);
        CHECK(tripi_v4_moe_mhsp_validate(m, buf, written, mfp, tfp, afp, err, sizeof(err)) == 0,
              "moe mhsp rq=%d validate: %s", (int)rq, err);
        CHECK(tripi_v4_moe_mhsp_validate(m, buf, written, bad_mfp, tfp, afp, err, sizeof(err)) != 0,
              "moe mhsp rq=%d rejects bad model_fp", (int)rq);
        CHECK(tripi_v4_moe_mhsp_validate(m, buf, written, mfp, tfp, bad_afp, err, sizeof(err)) != 0,
              "moe mhsp rq=%d rejects bad adapter_fp", (int)rq);

        /* Reset, restore, run continuation [6..9), verify logit/token parity */
        tripi_v4_moe_reset_kv(m);
        uint8_t out_psha[32] = {0};
        int restored_pos = 0;
        CHECK(tripi_v4_moe_mhsp_restore(m, buf, written, mfp, tfp, afp, out_psha, &restored_pos, err, sizeof(err)) == 0 &&
              restored_pos == 6 && memcmp(out_psha, psha, 32) == 0,
              "moe mhsp rq=%d restore: %s", (int)rq, err);

        /* Rejected restore after valid restore must leave live state untouched */
        CHECK(tripi_v4_moe_mhsp_restore(m, buf, written, bad_mfp, tfp, afp, NULL, &restored_pos, err, sizeof(err)) != 0,
              "moe mhsp rq=%d bad restore fails closed", (int)rq);

        float h_res[64], lg_res[32];
        int32_t res_tok = tripi_v4_moe_prefill(m, full + 6, 3, 6, h_res, 1);
        tripi_v4_moe_logits(m, h_res, lg_res);
        float diff = max_abs_diff(lg_res, lg_ref, 32u);
        float tol = (rq == TRIPI_HYBRID_RECURRENT_FP32) ? 1e-4f : 5e-2f;
        CHECK(diff < tol && res_tok == ref_tok,
              "moe mhsp rq=%d parity diff=%g tok=(%d vs %d)", (int)rq, diff, res_tok, ref_tok);

        if (qi == 0) {
            /* QSA-only restore succeeds and resets recorded history */
            CHECK(tripi_v4_moe_mhsp_restore_qsa_only(m, buf, written, mfp, tfp, afp, NULL, &restored_pos, err, sizeof(err)) == 0 &&
                  restored_pos == 6, "moe mhsp restore_qsa_only");
        }
    }
    CHECK(sizes[1] < sizes[0] && sizes[2] < sizes[0],
          "v2 recurrent quant shrinks MHSP page (%zu, %zu < %zu)", sizes[1], sizes[2], sizes[0]);

    /* Negative gate (P1-03): valid-CRC MHSP page missing required GDN or KV presence MUST fail closed */
    for (int drop_layer = 0; drop_layer < 2; drop_layer++) {
        TriPiQ4MhspLayer bad_layers[2];
        memset(bad_layers, 0, sizeof(bad_layers));
        bad_layers[0].layer_id    = 0u;
        bad_layers[0].layer_type  = TRIPI_Q4_MHSP_LAYER_TYPE_GDN;
        bad_layers[0].pool_stride = 1u;
        bad_layers[1].layer_id    = 1u;
        bad_layers[1].layer_type  = TRIPI_Q4_MHSP_LAYER_TYPE_QSA;
        bad_layers[1].pool_stride = 1u;
        float dummy_ple = 0.0f;
        float zero_nextn[64] = {0};
        uint8_t dummy_kv[6 * 2 * 32 * 2] = {0};
        float dummy_conv[3 * (2 * 2 * 16 + 4 * 16)] = {0};
        float dummy_gdn[4 * 16 * 16] = {0};
        if (drop_layer == 0) {
            /* Drop CONV|GDN on GDN layer 0 while keeping KV on Full-Attn layer 1 */
            bad_layers[0].presence = 0u;
            bad_layers[1].presence = TRIPI_Q4_MHSP_PRESENCE_KV;
            bad_layers[1].k_bytes  = dummy_kv;
            bad_layers[1].v_bytes  = dummy_kv;
        } else {
            /* Keep CONV|GDN on layer 0 while dropping KV on Full-Attn layer 1 */
            bad_layers[0].presence   = (uint8_t)(TRIPI_Q4_MHSP_PRESENCE_CONV | TRIPI_Q4_MHSP_PRESENCE_GDN);
            bad_layers[0].conv_state = dummy_conv;
            bad_layers[0].gdn_state  = dummy_gdn;
            bad_layers[1].presence   = 0u;
        }
        TriPiQ4MhspView bv;
        memset(&bv, 0, sizeof(bv));
        bv.geom.hidden = 64u; bv.geom.n_layers = 2u; bv.geom.n_qsa = 1u; bv.geom.n_gdn = 1u;
        bv.geom.n_kv_heads = 2u; bv.geom.head_dim = 32u; bv.geom.hc = 1u;
        bv.geom.gdn_nk = 2u; bv.geom.gdn_nv = 4u; bv.geom.gdn_dk = 16u; bv.geom.gdn_dv = 16u;
        bv.geom.gdn_dconv = 4u; bv.geom.ple_conv_k = 1u; bv.geom.vocab = 32u;
        bv.geom.kv_type = TRIPI_Q4_MHSP_KV_TYPE_F16; bv.geom.has_mtp = 0u;
        bv.n_pos = 6u; bv.tmax = 64u; bv.mtp_pos = 6u; bv.kv_cap = 64u; bv.n_rows = 2u;
        bv.layers = bad_layers; bv.ple_conv = &dummy_ple; bv.tok_hist = (int32_t *)full;
        bv.last_h_nextn = zero_nextn;
        memcpy(bv.model_fingerprint, mfp, 32u);
        memcpy(bv.tokenizer_fingerprint, tfp, 32u);
        memcpy(bv.adapter_fingerprint, afp, 32u);
        memcpy(bv.prefix_token_sha256, psha, 32u);

        size_t bsz = tripi_q4_mhsp_size_ex(&bv, TRIPI_HYBRID_RECURRENT_FP32, NULL, 0u);
        CHECK(bsz > TRIPI_Q4_MHSP_HEADER_BYTES, "crafted missing-presence size=%zu", bsz);
        uint8_t *bbuf = (uint8_t *)bag_calloc(&bag, bsz);
        size_t bw = 0u;
        char berr[256] = {0};
        CHECK(tripi_q4_mhsp_serialize_ex(&bv, TRIPI_HYBRID_RECURRENT_FP32, bbuf, bsz, &bw, berr, sizeof(berr)) == 0 && bw == bsz,
              "crafted missing-presence serialize: %s", berr);
        CHECK(tripi_v4_moe_mhsp_validate(m, bbuf, bw, mfp, tfp, afp, berr, sizeof(berr)) != 0,
              "v4_moe validate MUST reject missing presence on layer %d", drop_layer);
        int bad_pos = 0;
        CHECK(tripi_v4_moe_mhsp_restore(m, bbuf, bw, mfp, tfp, afp, NULL, &bad_pos, berr, sizeof(berr)) != 0,
              "v4_moe restore MUST reject missing presence on layer %d", drop_layer);
    }

    tripi_v4_moe_destroy(m);
    tripi_runtime_destroy(rt);
    bag_free(&bag);
    printf("  [PASS] Suite 15: TriPiV4Moe Linear GDN+Full-Attn MHSP v1/v2 Capture/Restore Parity\n");
}

/* ============================================================================
 * Suite 16: PP512 Tier 1 / Tier 2 / Tier 3 Optimization Parity Suite
 *   15a: Chunked WY GDN (TRIPI_GDN_WY=1) vs sequential (TRIPI_GDN_WY=0) across
 *        n = 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 129, 247,
 *        multi-chunk continuation, S_in != S_out verify snapshot, M-RoPE,
 *        positive-a stability fallback, packed Q8_I8MM4 dense FFN, F32 alpha/beta,
 *        and Qwen4 GDN WY parity.
 *   15b: GQA-shared blocked SDPA (TRIPI_ATTN_GQA_BLOCK=1) vs legacy 4-query
 *        SDPA (TRIPI_ATTN_GQA_BLOCK=0) across F16 & Q8_0 KV, G=4/2/1,
 *        HD=64/72/128/256, M=8..129, pos0=0 and pos0>0, strided Q, and ring KV.
 *   15c: Tier 2 M=32/64 outer-panel Q8_I8MM4 & raw Q8_0 matmul parity vs M=1
 *        matvec reference + tripi_executor_set_profiling toggle verification.
 * ============================================================================ */

static uint8_t *pack_q8_i8mm4_alloc(TestBag *bag, const uint8_t *w_raw, int N, int K) {
    CHECK((N % 4) == 0 && (K % 64) == 0, "pack_q8_i8mm4 dims N=%d K=%d", N, K);
    size_t sz = (size_t)(N / 4) * (size_t)(K / 64) * 272u;
    uint8_t *pk = (uint8_t *)bag_calloc(bag, sz);
    tripi_v4_pack_q8_0_to_q8i8mm4(w_raw, N, K, pk);
    return pk;
}

static void build_pp512_qwen35_spec(
    TestBag *bag, uint64_t seed, float ssm_a_val, TriPiV4MoeSpec *spec_out
) {
    uint64_t rng = seed;
    const int nl = 2, H = 128, NH = 8, NKV = 2, HD = 64, FF = 192, V = 32, tmax = 300;
    const int q_dim = NH * HD, kv_dim = NKV * HD;
    const int gdn_nk = 4, gdn_nv = 8, gdn_dk = 32, gdn_dv = 32, gdn_dconv = 4;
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
            /* Layer 0: GDN with packed Q8_I8MM4 projections + F32 alpha/beta + packed dense FFN */
            L->is_conv = 2;
            L->wq    = mk_q8_0(bag, &rng, gdn_c, H, 0.08f);     L->tq    = GGML_T_Q8_0;
            L->wk    = mk_q8_0(bag, &rng, gdn_z, H, 0.08f);     L->tk    = GGML_T_Q8_0;
            L->wo    = mk_q8_0(bag, &rng, H, gdn_z, 0.08f);     L->to    = GGML_T_Q8_0;
            L->wq_pf = pack_q8_i8mm4_alloc(bag, L->wq, gdn_c, H); L->tq_pf = TRIPI_V4_FMT_Q8_I8MM4;
            L->wk_pf = pack_q8_i8mm4_alloc(bag, L->wk, gdn_z, H); L->tk_pf = TRIPI_V4_FMT_Q8_I8MM4;
            L->wo_pf = pack_q8_i8mm4_alloc(bag, L->wo, H, gdn_z); L->to_pf = TRIPI_V4_FMT_Q8_I8MM4;
            L->conv_w      = mk_f32(bag, &rng, (size_t)gdn_c * (size_t)gdn_dconv, 0.15f);
            L->ssm_alpha_w = (const uint8_t *)mk_f32(bag, &rng, (size_t)gdn_nv * (size_t)H, 0.08f);
            L->ssm_beta_w  = (const uint8_t *)mk_f32(bag, &rng, (size_t)gdn_nv * (size_t)H, 0.08f);
            L->t_alpha     = GGML_T_F32;
            L->t_beta      = GGML_T_F32;
            L->ssm_a       = mk_ones(bag, (size_t)gdn_nv, ssm_a_val);
            L->ssm_dt_bias = mk_f32(bag, &rng, (size_t)gdn_nv, 0.3f);
            L->ssm_norm    = mk_ones(bag, (size_t)gdn_dv, 1.0f);

            L->wgate_exps    = mk_q8_0(bag, &rng, FF, H, 0.08f); L->tgate = GGML_T_Q8_0;
            L->wup_exps      = mk_q8_0(bag, &rng, FF, H, 0.08f); L->tup   = GGML_T_Q8_0;
            L->wdown_exps    = mk_q8_0(bag, &rng, H, FF, 0.08f); L->tdown = GGML_T_Q8_0;
            L->wgate_pf_exps = pack_q8_i8mm4_alloc(bag, L->wgate_exps, FF, H); L->tgate_pf = TRIPI_V4_FMT_Q8_I8MM4;
            L->wup_pf_exps   = pack_q8_i8mm4_alloc(bag, L->wup_exps,   FF, H); L->tup_pf   = TRIPI_V4_FMT_Q8_I8MM4;
            L->wdown_pf_exps = pack_q8_i8mm4_alloc(bag, L->wdown_exps, H, FF); L->tdown_pf = TRIPI_V4_FMT_Q8_I8MM4;
        } else {
            /* Layer 1: Gated GQA Full-Attn with packed Q8_I8MM4 Q/K/V/O + raw Q8_0 dense FFN */
            L->is_conv = 0;
            L->wq    = mk_q8_0(bag, &rng, 2 * q_dim, H, 0.08f); L->tq    = GGML_T_Q8_0;
            L->wk    = mk_q8_0(bag, &rng, kv_dim,    H, 0.08f); L->tk    = GGML_T_Q8_0;
            L->wv    = mk_q8_0(bag, &rng, kv_dim,    H, 0.08f); L->tv    = GGML_T_Q8_0;
            L->wo    = mk_q8_0(bag, &rng, H,     q_dim, 0.08f); L->to    = GGML_T_Q8_0;
            L->wq_pf = pack_q8_i8mm4_alloc(bag, L->wq, 2 * q_dim, H); L->tq_pf = TRIPI_V4_FMT_Q8_I8MM4;
            L->wk_pf = pack_q8_i8mm4_alloc(bag, L->wk, kv_dim,    H); L->tk_pf = TRIPI_V4_FMT_Q8_I8MM4;
            L->wv_pf = pack_q8_i8mm4_alloc(bag, L->wv, kv_dim,    H); L->tv_pf = TRIPI_V4_FMT_Q8_I8MM4;
            L->wo_pf = pack_q8_i8mm4_alloc(bag, L->wo, H,     q_dim); L->to_pf = TRIPI_V4_FMT_Q8_I8MM4;
            L->q_norm = mk_ones(bag, (size_t)HD, 1.0f);
            L->k_norm = mk_ones(bag, (size_t)HD, 1.0f);

            L->wgate_exps = mk_q8_0(bag, &rng, FF, H, 0.08f); L->tgate = GGML_T_Q8_0;
            L->wup_exps   = mk_q8_0(bag, &rng, FF, H, 0.08f); L->tup   = GGML_T_Q8_0;
            L->wdown_exps = mk_q8_0(bag, &rng, H, FF, 0.08f); L->tdown = GGML_T_Q8_0;
        }
    }

    memset(spec_out, 0, sizeof(*spec_out));
    spec_out->nl = nl; spec_out->H = H; spec_out->NH = NH; spec_out->NKV = NKV;
    spec_out->HD = HD; spec_out->FF = FF; spec_out->vocab = V; spec_out->tmax = tmax;
    spec_out->rope_type    = 1;
    spec_out->rope_dim     = 32;
    spec_out->attn_q_gated = 1;
    spec_out->gdn_nk = gdn_nk; spec_out->gdn_nv = gdn_nv;
    spec_out->gdn_dk = gdn_dk; spec_out->gdn_dv = gdn_dv; spec_out->gdn_dconv = gdn_dconv;
    spec_out->eps          = 1e-5f;
    spec_out->rope_theta   = 10000.0f;
    spec_out->tok_embd     = mk_q8_0(bag, &rng, V, H, 0.25f);
    spec_out->tok_embd_type = GGML_T_Q8_0;
    spec_out->out_norm     = mk_ones(bag, (size_t)H, 1.0f);
    spec_out->output_w     = mk_q8_0(bag, &rng, V, H, 0.15f);
    spec_out->output_type  = GGML_T_Q8_0;
    spec_out->layers       = layers;
}

static void test_suite_15a_gdn_wy_and_qwen35_pipeline(void) {
    TestBag bag = {0};
    TriPiRuntime *rt = mk_runtime(4u);

    TriPiV4MoeSpec spec;
    build_pp512_qwen35_spec(&bag, 0x15A00001ULL, -0.35f, &spec);

    /* Create WY-enabled (m_wy) vs sequential-only (m_ref) sharing identical weights */
    setenv("TRIPI_GDN_WY", "1", 1);
    TriPiV4Moe *m_wy = NULL;
    CHECK(tripi_v4_moe_create_kv(rt, &spec, TRIPI_KV_F16, 0, 0, &m_wy) == 0 && m_wy != NULL, "15a create m_wy");

    setenv("TRIPI_GDN_WY", "0", 1);
    TriPiV4Moe *m_ref = NULL;
    CHECK(tripi_v4_moe_create_kv(rt, &spec, TRIPI_KV_F16, 0, 0, &m_ref) == 0 && m_ref != NULL, "15a create m_ref");
    unsetenv("TRIPI_GDN_WY");

    int32_t prompt[256];
    for (int i = 0; i < 256; i++) prompt[i] = (int32_t)((i * 7 + 3) % 32);

    /* 1. Exact parity across critical prompt lengths (single chunk, boundary, multi-chunk, odd tails) */
    const int lens[] = { 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 129, 247 };
    const int n_lens = (int)(sizeof(lens) / sizeof(lens[0]));
    float h_wy[128], h_ref[128], lg_wy[32], lg_ref[32];

    for (int li = 0; li < n_lens; li++) {
        const int n = lens[li];
        setenv("TRIPI_ATTN_GQA_BLOCK", "1", 1);
        tripi_v4_moe_reset_kv(m_wy);
        int32_t t_wy = tripi_v4_moe_prefill(m_wy, prompt, n, 0, h_wy, 1);
        tripi_v4_moe_logits(m_wy, h_wy, lg_wy);

        setenv("TRIPI_ATTN_GQA_BLOCK", "0", 1);
        tripi_v4_moe_reset_kv(m_ref);
        int32_t t_ref = tripi_v4_moe_prefill(m_ref, prompt, n, 0, h_ref, 1);
        tripi_v4_moe_logits(m_ref, h_ref, lg_ref);
        unsetenv("TRIPI_ATTN_GQA_BLOCK");

        float diff = max_abs_diff(lg_wy, lg_ref, 32u);
        CHECK(diff < 1e-4f && t_wy == t_ref,
              "15a WY+GQA vs seq parity n=%d diff=%g tok=(%d,%d)", n, diff, t_wy, t_ref);
    }

    /* 2. Multi-chunk stateful continuation: prefill(100) + prefill(47) + step(1) == prefill(148) */
    {
        float h_a[128], h_b[128], lg_a[32], lg_b[32];
        tripi_v4_moe_reset_kv(m_wy);
        (void)tripi_v4_moe_prefill(m_wy, prompt, 100, 0, NULL, 0);
        (void)tripi_v4_moe_prefill(m_wy, prompt + 100, 47, 100, NULL, 0);
        int32_t tok_a = tripi_v4_moe_step(m_wy, prompt[147], 147, h_a, 0, 32, NULL);
        tripi_v4_moe_logits(m_wy, h_a, lg_a);

        tripi_v4_moe_reset_kv(m_wy);
        int32_t tok_b = tripi_v4_moe_prefill(m_wy, prompt, 148, 0, h_b, 1);
        tripi_v4_moe_logits(m_wy, h_b, lg_b);

        float diff = max_abs_diff(lg_a, lg_b, 32u);
        CHECK(diff < 1e-4f && tok_a == tok_b,
              "15a multi-chunk continuation diff=%g tok=(%d,%d)", diff, tok_a, tok_b);
    }

    /* 3. Snapshot / S_in != S_out verify_batch at n=20 (>= 16 so WY exercises snapshot mode!) */
    {
        tripi_v4_moe_reset_kv(m_wy);
        (void)tripi_v4_moe_prefill(m_wy, prompt, 33, 0, NULL, 0);
        tripi_v4_moe_snapshot_state(m_wy);
        int32_t ver_ids[20];
        float   ver_h[20 * 128];
        tripi_v4_moe_verify_batch(m_wy, prompt + 33, 20, 33, ver_ids, ver_h);
        tripi_v4_moe_restore_state(m_wy);

        float h_st[128], lg_st[32], lg_ver[32];
        int32_t st_tok = tripi_v4_moe_step(m_wy, prompt[33], 33, h_st, 0, 32, NULL);
        tripi_v4_moe_logits(m_wy, h_st, lg_st);
        tripi_v4_moe_logits(m_wy, ver_h, lg_ver);
        float diff = max_abs_diff(lg_st, lg_ver, 32u);
        CHECK(st_tok == ver_ids[0] && diff < 1e-4f,
              "15a WY snapshot S_in!=S_out verify diff=%g tok=(%d,%d)", diff, st_tok, ver_ids[0]);
    }

    /* 3b. TRIPI_GDN_TILE=1 regression guard: n=7 (WY=1, below n>=16 threshold) and n=33 (WY=0),
     *     including S_in != S_out snapshot verify at n=7 (must match m_ref on both x86_64 and AArch64). */
    {
        setenv("TRIPI_GDN_TILE", "1", 1);
        setenv("TRIPI_GDN_WY",   "1", 1);
        TriPiV4Moe *mt1_wy = NULL;
        CHECK(tripi_v4_moe_create_kv(rt, &spec, TRIPI_KV_F16, 0, 0, &mt1_wy) == 0 && mt1_wy != NULL, "15a tile1 wy");
        setenv("TRIPI_GDN_WY",   "0", 1);
        TriPiV4Moe *mt1_seq = NULL;
        CHECK(tripi_v4_moe_create_kv(rt, &spec, TRIPI_KV_F16, 0, 0, &mt1_seq) == 0 && mt1_seq != NULL, "15a tile1 seq");
        unsetenv("TRIPI_GDN_TILE");
        unsetenv("TRIPI_GDN_WY");

        int32_t t_a7 = tripi_v4_moe_prefill(mt1_wy, prompt, 7, 0, h_wy, 1);
        tripi_v4_moe_logits(mt1_wy, h_wy, lg_wy);
        tripi_v4_moe_reset_kv(m_ref);
        int32_t t_b7 = tripi_v4_moe_prefill(m_ref, prompt, 7, 0, h_ref, 1);
        tripi_v4_moe_logits(m_ref, h_ref, lg_ref);
        CHECK(t_a7 == t_b7 && max_abs_diff(lg_wy, lg_ref, 32u) < 1e-4f, "15a TRIPI_GDN_TILE=1 n=7 parity");

        /* Snapshot verify at n=7 (S_in != S_out) under TRIPI_GDN_TILE=1 */
        tripi_v4_moe_snapshot_state(mt1_wy);
        int32_t v7_ids[7];
        float   v7_h[7 * 128];
        tripi_v4_moe_verify_batch(mt1_wy, prompt + 7, 7, 7, v7_ids, v7_h);
        tripi_v4_moe_restore_state(mt1_wy);
        int32_t st7 = tripi_v4_moe_step(mt1_wy, prompt[7], 7, h_wy, 0, 32, NULL);
        CHECK(st7 == v7_ids[0], "15a TRIPI_GDN_TILE=1 snapshot verify n=7 parity");

        int32_t t_a33 = tripi_v4_moe_prefill(mt1_seq, prompt, 33, 0, h_wy, 1);
        tripi_v4_moe_logits(mt1_seq, h_wy, lg_wy);
        tripi_v4_moe_reset_kv(m_ref);
        int32_t t_b33 = tripi_v4_moe_prefill(m_ref, prompt, 33, 0, h_ref, 1);
        tripi_v4_moe_logits(m_ref, h_ref, lg_ref);
        CHECK(t_a33 == t_b33 && max_abs_diff(lg_wy, lg_ref, 32u) < 1e-4f, "15a TRIPI_GDN_TILE=1 n=33 parity");

        tripi_v4_moe_destroy(mt1_wy);
        tripi_v4_moe_destroy(mt1_seq);
    }

    /* 4. Canvas M-RoPE 3D position_ids parity (WY+GQA vs seq, and vs step) */
    {
        const int n_mr = 65;
        int32_t mpos[3 * 65];
        for (int t = 0; t < n_mr; t++) {
            if (t < 10) {
                mpos[0 * n_mr + t] = t; mpos[1 * n_mr + t] = t; mpos[2 * n_mr + t] = t;
            } else if (t < 42) {
                int idx = t - 10;
                mpos[0 * n_mr + t] = 10;
                mpos[1 * n_mr + t] = 10 + (idx / 8);
                mpos[2 * n_mr + t] = 10 + (idx % 8);
            } else {
                int p = 18 + (t - 42);
                mpos[0 * n_mr + t] = p; mpos[1 * n_mr + t] = p; mpos[2 * n_mr + t] = p;
            }
        }
        const int32_t sec[3] = { 6, 5, 5 }; /* sum = 16 = rope_dim / 2 */
        CHECK(tripi_v4_moe_set_mrope(m_wy,  mpos, n_mr, -24, sec) == 0, "15a set_mrope wy");
        CHECK(tripi_v4_moe_set_mrope(m_ref, mpos, n_mr, -24, sec) == 0, "15a set_mrope ref");

        setenv("TRIPI_ATTN_GQA_BLOCK", "1", 1);
        tripi_v4_moe_reset_kv(m_wy);
        int32_t t_a = tripi_v4_moe_prefill(m_wy, prompt, n_mr, 0, h_wy, 1);
        tripi_v4_moe_logits(m_wy, h_wy, lg_wy);

        setenv("TRIPI_ATTN_GQA_BLOCK", "0", 1);
        tripi_v4_moe_reset_kv(m_ref);
        int32_t t_b = tripi_v4_moe_prefill(m_ref, prompt, n_mr, 0, h_ref, 1);
        tripi_v4_moe_logits(m_ref, h_ref, lg_ref);
        unsetenv("TRIPI_ATTN_GQA_BLOCK");

        float diff = max_abs_diff(lg_wy, lg_ref, 32u);
        CHECK(diff < 1e-4f && t_a == t_b,
              "15a M-RoPE parity diff=%g tok=(%d,%d)", diff, t_a, t_b);

        /* Follow-up decode step with rope_delta=-24 */
        int32_t d_a = tripi_v4_moe_step(m_wy,  t_a, n_mr, h_wy,  0, 32, NULL);
        int32_t d_b = tripi_v4_moe_step(m_ref, t_b, n_mr, h_ref, 0, 32, NULL);
        tripi_v4_moe_logits(m_wy,  h_wy,  lg_wy);
        tripi_v4_moe_logits(m_ref, h_ref, lg_ref);
        CHECK(d_a == d_b && max_abs_diff(lg_wy, lg_ref, 32u) < 1e-4f,
              "15a M-RoPE decode follow-up parity");
    }

    tripi_v4_moe_destroy(m_wy);
    tripi_v4_moe_destroy(m_ref);

    /* 5. Positive ssm_a fallback stability guard (a_val > 0 must fall back safely) */
    {
        TriPiV4MoeSpec pos_spec;
        build_pp512_qwen35_spec(&bag, 0x15A00002ULL, +0.02f, &pos_spec);
        setenv("TRIPI_GDN_WY", "1", 1);
        TriPiV4Moe *mp_wy = NULL;
        CHECK(tripi_v4_moe_create_kv(rt, &pos_spec, TRIPI_KV_F16, 0, 0, &mp_wy) == 0, "15a pos_a wy");
        setenv("TRIPI_GDN_WY", "0", 1);
        TriPiV4Moe *mp_ref = NULL;
        CHECK(tripi_v4_moe_create_kv(rt, &pos_spec, TRIPI_KV_F16, 0, 0, &mp_ref) == 0, "15a pos_a ref");
        unsetenv("TRIPI_GDN_WY");

        (void)tripi_v4_moe_prefill(mp_wy,  prompt, 40, 0, h_wy,  1);
        (void)tripi_v4_moe_prefill(mp_ref, prompt, 40, 0, h_ref, 1);
        tripi_v4_moe_logits(mp_wy,  h_wy,  lg_wy);
        tripi_v4_moe_logits(mp_ref, h_ref, lg_ref);
        CHECK(max_abs_diff(lg_wy, lg_ref, 32u) < 1e-4f, "15a positive-a fallback parity");
        tripi_v4_moe_destroy(mp_wy);
        tripi_v4_moe_destroy(mp_ref);
    }

    /* 6. Qwen4 (Sigmoid GDN gate) Chunked WY parity at n=37 (32 + 5 tail) */
    {
        setenv("TRIPI_GDN_WY", "1", 1);
        TriPiV4Q4 *q4_wy = build_qwen4_model(&bag, rt, 0x15A00003ULL, 0);
        setenv("TRIPI_GDN_WY", "0", 1);
        TriPiV4Q4 *q4_ref = build_qwen4_model(&bag, rt, 0x15A00003ULL, 0);
        unsetenv("TRIPI_GDN_WY");

        float qh_a[64], qh_b[64], qlg_a[32], qlg_b[32];
        int32_t qt_a = tripi_v4_q4_prefill(q4_wy,  prompt, 37, 0, qh_a, 1);
        int32_t qt_b = tripi_v4_q4_prefill(q4_ref, prompt, 37, 0, qh_b, 1);
        tripi_v4_q4_logits(q4_wy,  qh_a, qlg_a);
        tripi_v4_q4_logits(q4_ref, qh_b, qlg_b);
        float diff = max_abs_diff(qlg_a, qlg_b, 32u);
        CHECK(diff < 1e-4f && qt_a == qt_b, "15a Qwen4 GDN WY parity diff=%g tok=(%d,%d)", diff, qt_a, qt_b);
        tripi_v4_q4_destroy(q4_wy);
        tripi_v4_q4_destroy(q4_ref);
    }

    tripi_runtime_destroy(rt);
    bag_free(&bag);
    printf("  [PASS] Suite 15a: Chunked WY GDN (n=1..247, continuation, snapshot, M-RoPE, pos-a, Qwen4)\n");
}

static void test_suite_15b_gqa_blocked_sdpa_parity(void) {
    TestBag bag = {0};
    uint64_t rng = 0x15B00001ULL;
    TriPiRuntime *rt = mk_runtime(4u);

    typedef struct {
        int NH, NKV, HD, M, pos0, kv_type, q_extra_stride, ring_cap, ring_sinks;
    } AttnCase;

    const AttnCase cases[] = {
        /* MiniCPM-V-4.7 exact GQA geometry (NH=8, NKV=2, G=4, HD=256) */
        { 8, 2, 256,   8,  0, TRIPI_KV_F16,   0,  0, 0 },
        { 8, 2, 256,  16,  0, TRIPI_KV_F16,   0,  0, 0 },
        { 8, 2, 256,  17,  0, TRIPI_KV_F16,   0,  0, 0 },
        { 8, 2, 256,  31,  0, TRIPI_KV_F16,   0,  0, 0 },
        { 8, 2, 256,  33,  0, TRIPI_KV_F16,   0,  0, 0 },
        { 8, 2, 256,  65,  0, TRIPI_KV_F16,   0,  0, 0 },
        { 8, 2, 256, 129,  0, TRIPI_KV_F16,   0,  0, 0 },
        /* Q8_0 KV with G=4, HD=64/128/256, pos0 > 0 continuation, strided Q */
        { 8, 2, 256,  65,  0, TRIPI_KV_Q8_0,  0,  0, 0 },
        { 8, 2, 128,  33, 41, TRIPI_KV_Q8_0, 32,  0, 0 },
        { 8, 2,  64,  23, 19, TRIPI_KV_Q8_0,  0,  0, 0 },
        /* G=2 and G=1 geometries + non-16-multiple HD=72 (F16) */
        { 6, 3, 128,  33, 11, TRIPI_KV_F16,  16,  0, 0 },
        { 4, 4,  72,  17,  7, TRIPI_KV_F16,   0,  0, 0 },
        /* Bounded ring KV wrapping with permanent sinks */
        { 8, 2,  64,  25, 40, TRIPI_KV_F16,   0, 48, 4 },
        { 8, 2,  64,  25, 40, TRIPI_KV_Q8_0,  0, 48, 4 },
    };
    const int n_cases = (int)(sizeof(cases) / sizeof(cases[0]));

    for (int ci = 0; ci < n_cases; ci++) {
        const AttnCase *tc = &cases[ci];
        const int kv_total = tc->pos0 + tc->M;
        const int kv_rows  = (tc->ring_cap > 0) ? tc->ring_cap : kv_total;
        const int q_stride = tc->NH * tc->HD + tc->q_extra_stride;
        const size_t hb    = tripi_kv_had_head_bytes((uint32_t)tc->HD, (TriPiKvFormat)tc->kv_type);

        float   *q_all = mk_f32(&bag, &rng, (size_t)tc->M * (size_t)q_stride, 0.45f);
        uint8_t *kc    = (uint8_t *)bag_calloc(&bag, (size_t)kv_rows * (size_t)tc->NKV * hb);
        uint8_t *vc    = (uint8_t *)bag_calloc(&bag, (size_t)kv_rows * (size_t)tc->NKV * hb);
        float   *tmp   = (float *)bag_calloc(&bag, (size_t)tc->HD * sizeof(float));

        for (int p = 0; p < kv_rows; p++) {
            for (int h = 0; h < tc->NKV; h++) {
                for (int d = 0; d < tc->HD; d++) tmp[d] = rng_f32(&rng, 0.45f);
                CHECK(tripi_kv_had_quant_head(tmp, tc->HD, (TriPiKvFormat)tc->kv_type,
                                              kc + ((size_t)p * (size_t)tc->NKV + (size_t)h) * hb) == 0,
                      "15b quant k");
                for (int d = 0; d < tc->HD; d++) tmp[d] = rng_f32(&rng, 0.45f);
                CHECK(tripi_kv_had_quant_head(tmp, tc->HD, (TriPiKvFormat)tc->kv_type,
                                              vc + ((size_t)p * (size_t)tc->NKV + (size_t)h) * hb) == 0,
                      "15b quant v");
            }
        }

        const size_t out_n = (size_t)tc->M * (size_t)tc->NH * (size_t)tc->HD;
        float *o_blk = (float *)bag_calloc(&bag, out_n * sizeof(float));
        float *o_leg = (float *)bag_calloc(&bag, out_n * sizeof(float));

        TriPiV4AttnParams ap;
        memset(&ap, 0, sizeof(ap));
        ap.q_all         = q_all;
        ap.k_cache       = kc;
        ap.v_cache       = vc;
        ap.NH            = tc->NH;
        ap.NKV           = tc->NKV;
        ap.HD            = tc->HD;
        ap.M             = tc->M;
        ap.pos0          = tc->pos0;
        ap.scale         = 1.0f / sqrtf((float)tc->HD);
        ap.q_stride      = tc->q_extra_stride ? q_stride : 0;
        ap.kv_type       = tc->kv_type;
        ap.v_kv_type     = -1;
        ap.kv_ring_cap   = tc->ring_cap;
        ap.kv_ring_sinks = tc->ring_sinks;

        setenv("TRIPI_ATTN_GQA_BLOCK", "1", 1);
        ap.out_all = o_blk;
        CHECK(tripi_v4_attn_run(rt, &ap) == 0, "15b blocked ci=%d", ci);

        setenv("TRIPI_ATTN_GQA_BLOCK", "0", 1);
        ap.out_all = o_leg;
        CHECK(tripi_v4_attn_run(rt, &ap) == 0, "15b legacy ci=%d", ci);
        unsetenv("TRIPI_ATTN_GQA_BLOCK");

        float diff = max_abs_diff(o_blk, o_leg, out_n);
        CHECK(diff < 1e-4f, "15b GQA blocked vs legacy ci=%d (NH=%d NKV=%d HD=%d M=%d pos0=%d kv=%d) diff=%g",
              ci, tc->NH, tc->NKV, tc->HD, tc->M, tc->pos0, tc->kv_type, diff);
    }

    tripi_runtime_destroy(rt);
    bag_free(&bag);
    printf("  [PASS] Suite 15b: GQA-Shared Blocked SDPA vs Legacy (F16 & Q8_0, G=4/2/1, HD=64..256, Ring)\n");
}

static void test_suite_15c_q8_panels_and_exec_profiling(void) {
    TestBag bag = {0};
    uint64_t rng = 0x15C00001ULL;
    TriPiRuntime *rt = mk_runtime(4u);

    const int N = 160, K = 256;
    uint8_t *w_raw = mk_q8_0(&bag, &rng, N, K, 0.2f);
    uint8_t *w_pk  = pack_q8_i8mm4_alloc(&bag, w_raw, N, K);

    const int ms[] = { 9, 17, 32, 33, 64, 65 };
    const int n_ms = (int)(sizeof(ms) / sizeof(ms[0]));
    float *x_all = mk_f32(&bag, &rng, 65u * (size_t)K, 0.5f);
    float *y_mm  = (float *)bag_calloc(&bag, 65u * (size_t)N * sizeof(float));
    float *y_ref = (float *)bag_calloc(&bag, 65u * (size_t)N * sizeof(float));

    const int fmts[2] = { TRIPI_V4_FMT_Q8_I8MM4, GGML_T_Q8_0 };
    const uint8_t *ws[2] = { w_pk, w_raw };

    for (int fi = 0; fi < 2; fi++) {
        for (int row = 0; row < 65; row++) {
            CHECK(tripi_v4_test_matvec(rt, ws[fi], fmts[fi], N, K,
                                       x_all + (size_t)row * (size_t)K,
                                       y_ref + (size_t)row * (size_t)N, 1) >= 0.0,
                  "15c matvec ref fi=%d row=%d", fi, row);
        }
        for (int mi = 0; mi < n_ms; mi++) {
            const int M = ms[mi];
            memset(y_mm, 0, (size_t)M * (size_t)N * sizeof(float));
            CHECK(tripi_v4_test_matmul(rt, ws[fi], fmts[fi], N, K, M, x_all, y_mm, 1) >= 0.0,
                  "15c matmul panel fi=%d M=%d", fi, M);
            float diff = max_abs_diff(y_mm, y_ref, (size_t)M * (size_t)N);
            CHECK(diff < 1e-4f, "15c panel vs matvec fi=%d M=%d diff=%g", fi, M, diff);
        }
    }

    /* Executor profiling gate toggle (off => 0 ns, on => > 0 ns) */
    TriPiExecutorConfig ecfg;
    tripi_executor_config_default(&ecfg);
    ecfg.n_threads  = 4;
    ecfg.pin_caller = false;
    TriPiExecutor *ex = tripi_executor_create(&ecfg);
    CHECK(ex != NULL, "15c create exec");
    _Atomic int dummy_runs = 0;
    tripi_executor_set_profiling(ex, false);
    tripi_executor_reset_stats(ex);
    tripi_executor_dispatch(ex, suite14_nested_inner_fn, &dummy_runs);
    TriPiExecutorStats st;
    tripi_executor_get_stats(ex, &st);
    CHECK(atomic_load(&dummy_runs) == 4 && st.dispatch_calls == 1u && st.total_exec_ns == 0u,
          "15c profiling off: runs=%d dispatches=%llu ns=%llu",
          atomic_load(&dummy_runs), (unsigned long long)st.dispatch_calls, (unsigned long long)st.total_exec_ns);

    tripi_executor_set_profiling(ex, true);
    tripi_executor_reset_stats(ex);
    tripi_executor_dispatch(ex, suite14_nested_inner_fn, &dummy_runs);
    tripi_executor_get_stats(ex, &st);
    CHECK(atomic_load(&dummy_runs) == 8 && st.dispatch_calls == 1u && st.total_exec_ns > 0u,
          "15c profiling on: runs=%d dispatches=%llu ns=%llu",
          atomic_load(&dummy_runs), (unsigned long long)st.dispatch_calls, (unsigned long long)st.total_exec_ns);
    tripi_executor_destroy(ex);

    tripi_runtime_destroy(rt);
    bag_free(&bag);
    printf("  [PASS] Suite 15c: M=32/64 Q8_I8MM4 & Q8_0 Outer Panels + Executor Profiling Gate\n");
}

static void test_suite_16_pp512_tier123_parity(void) {
    test_suite_15a_gdn_wy_and_qwen35_pipeline();
    test_suite_15b_gqa_blocked_sdpa_parity();
    test_suite_15c_q8_panels_and_exec_profiling();
}

/* ============================================================================
 * Suite 17: libtripi_v4 Runtime 8T Prefill / 4T Decode Active-Thread Parity
 * (Kernel/executor parity for 8T -> 4T -> 8T switching on MoE GDN + Qwen4;
 *  engine/generate override wiring is verified in test_multi_instance & test_gen_compat_unit.)
 * ============================================================================ */
static void test_suite_17_phase_thread_switching_parity(void) {
    TestBag bag = {0};
    TriPiRuntime *rt = mk_runtime(8u);
    CHECK(tripi_runtime_get_spawned_threads(rt) == 8 &&
          tripi_runtime_get_active_threads(rt) == 8,
          "runtime spawns 8 workers");

    /* 17a. Qwen3.5-style GDN+Full-Attn MoE: 8T/8T reference vs 8T prefill / 4T decode / 8T restore */
    {
        TriPiV4Moe *m = build_moe_variant(&bag, rt, 0x16160001ULL, MOE_KIND_GDN_HDMD, 1, 0, 0, 3);
        const int32_t prompt[6] = { 1, 3, 5, 7, 9, 11 };
        float h_ref[64], lg_ref[32], h_spl[64], lg_spl[32];
        int32_t ref_toks[5] = {0}, spl_toks[5] = {0};

        /* Baseline: constant 8T prefill + 8T decode */
        CHECK(tripi_runtime_set_active_threads(rt, 8) == 8, "set 8T baseline");
        tripi_v4_moe_reset_kv(m);
        ref_toks[0] = tripi_v4_moe_prefill(m, prompt, 6, 0, h_ref, 1);
        CHECK(ref_toks[0] >= 0 && ref_toks[0] < 32, "8T ref prefill tok");
        for (int s = 0; s < 4; s++) {
            ref_toks[1 + s] = tripi_v4_moe_step(m, ref_toks[s], 6 + s, h_ref, 0, 32, NULL);
            CHECK(ref_toks[1 + s] >= 0 && ref_toks[1 + s] < 32, "8T ref step %d", s);
        }
        tripi_v4_moe_logits(m, h_ref, lg_ref);

        /* Split-phase: 8T prefill -> 4T decode -> 8T restore */
        CHECK(tripi_runtime_set_active_threads(rt, 8) == 8, "set 8T prefill");
        CHECK(tripi_runtime_get_active_threads(rt) == 8, "active==8 prefill");
        tripi_v4_moe_reset_kv(m);
        spl_toks[0] = tripi_v4_moe_prefill(m, prompt, 6, 0, h_spl, 1);
        CHECK(spl_toks[0] == ref_toks[0], "split 8T prefill matches ref");

        CHECK(tripi_runtime_set_active_threads(rt, 4) == 4, "switch to 4T decode");
        CHECK(tripi_runtime_get_active_threads(rt) == 4, "active==4 decode");
        for (int s = 0; s < 4; s++) {
            spl_toks[1 + s] = tripi_v4_moe_step(m, spl_toks[s], 6 + s, h_spl, 0, 32, NULL);
            CHECK(spl_toks[1 + s] == ref_toks[1 + s],
                  "split 4T decode step %d parity (got %d expected %d)", s, spl_toks[1 + s], ref_toks[1 + s]);
        }
        tripi_v4_moe_logits(m, h_spl, lg_spl);
        for (int v = 0; v < 32; v++) {
            CHECK(fabsf(lg_spl[v] - lg_ref[v]) < 1e-3f,
                  "split 4T logits[%d] drift: got=%g ref=%g", v, (double)lg_spl[v], (double)lg_ref[v]);
        }

        /* Restore cleanly to 8T for subsequent prefill */
        CHECK(tripi_runtime_set_active_threads(rt, 8) == 8 &&
              tripi_runtime_get_active_threads(rt) == 8, "restore 8T for turn 2");
        tripi_v4_moe_reset_kv(m);
        int32_t t2 = tripi_v4_moe_prefill(m, prompt, 6, 0, h_spl, 1);
        CHECK(t2 == ref_toks[0], "restored 8T prefill matches ref");

        tripi_v4_moe_destroy(m);
    }

    /* 17b. Qwen4 HC+PLE+GDN+QSA: 8T prefill / 4T decode parity */
    {
        TriPiV4Q4 *q4 = build_qwen4_model(&bag, rt, 0x16160002ULL, 1);
        const int32_t prompt[5] = { 2, 4, 6, 8, 10 };
        float h_ref[256], h_spl[256], lg_ref[32], lg_spl[32];
        int32_t ref_t[4] = {0}, spl_t[4] = {0};

        CHECK(tripi_runtime_set_active_threads(rt, 8) == 8, "q4 8T baseline");
        tripi_v4_q4_reset_kv(q4);
        ref_t[0] = tripi_v4_q4_prefill(q4, prompt, 5, 0, h_ref, 1);
        for (int s = 0; s < 3; s++) {
            ref_t[1 + s] = tripi_v4_q4_step(q4, ref_t[s], 5 + s, h_ref, 0, 32, NULL);
        }
        tripi_v4_q4_logits(q4, h_ref, lg_ref);

        CHECK(tripi_runtime_set_active_threads(rt, 8) == 8, "q4 8T prefill");
        tripi_v4_q4_reset_kv(q4);
        spl_t[0] = tripi_v4_q4_prefill(q4, prompt, 5, 0, h_spl, 1);
        CHECK(spl_t[0] == ref_t[0], "q4 split 8T prefill parity");

        CHECK(tripi_runtime_set_active_threads(rt, 4) == 4 &&
              tripi_runtime_get_active_threads(rt) == 4, "q4 switch to 4T decode");
        for (int s = 0; s < 3; s++) {
            spl_t[1 + s] = tripi_v4_q4_step(q4, spl_t[s], 5 + s, h_spl, 0, 32, NULL);
            CHECK(spl_t[1 + s] == ref_t[1 + s], "q4 split 4T decode step %d parity", s);
        }
        tripi_v4_q4_logits(q4, h_spl, lg_spl);
        for (int v = 0; v < 32; v++) {
            CHECK(fabsf(lg_spl[v] - lg_ref[v]) < 1e-3f,
                  "q4 split 4T logits[%d] drift: got=%g ref=%g", v, (double)lg_spl[v], (double)lg_ref[v]);
        }

        CHECK(tripi_runtime_set_active_threads(rt, 8) == 8 &&
              tripi_runtime_get_active_threads(rt) == 8, "q4 restore 8T");
        tripi_v4_q4_destroy(q4);
    }

    tripi_runtime_destroy(rt);
    bag_free(&bag);
    printf("  [PASS] Suite 17: Real 8T Prefill / 4T Decode Active-Thread Switching Parity (MoE GDN + Qwen4)\n");
}

static TriPiV4Moe *build_muse_like_moe_kv(TestBag *bag, TriPiRuntime *rt, uint64_t seed, int nl, int kv_type) {
    uint64_t rng = seed;
    const int H = 64, NH = 4, NKV = 2, HD = 32;
    const int NE = 4, TOPK = 2, FF = 64, V = 32, tmax = 64;
    const int q_dim = NH * HD, kv_dim = NKV * HD;
    TriPiV4MoeLayer *layers = (TriPiV4MoeLayer *)bag_calloc(bag, (size_t)nl * sizeof(*layers));
    const size_t gate_rb = tripi_ggml_row_bytes(GGML_T_Q8_0, H);
    const size_t down_rb = tripi_ggml_row_bytes(GGML_T_Q8_0, FF);
    for (int l = 0; l < nl; l++) {
        TriPiV4MoeLayer *L = &layers[l];
        L->attn_norm = mk_ones(bag, (size_t)H, 1.0f);
        L->ffn_norm  = mk_ones(bag, (size_t)H, 1.0f);
        L->is_conv = 0;
        L->is_swa = ((l % 4) != 3) ? 1 : 0;
        L->use_rope = L->is_swa;
        L->ff_exp = FF;
        L->wq = mk_q8_0(bag, &rng, q_dim, H, 0.1f);  L->tq = GGML_T_Q8_0;
        L->wk = mk_q8_0(bag, &rng, kv_dim, H, 0.1f); L->tk = GGML_T_Q8_0;
        L->wv = mk_q8_0(bag, &rng, kv_dim, H, 0.1f); L->tv = GGML_T_Q8_0;
        L->wo = mk_q8_0(bag, &rng, H, q_dim, 0.1f);  L->to = GGML_T_Q8_0;
        L->q_norm = mk_ones(bag, (size_t)HD, 1.0f);
        L->k_norm = mk_ones(bag, (size_t)HD, 1.0f);
        L->router_w = mk_f32(bag, &rng, (size_t)NE * H, 0.15f);
        L->gate_stride = (uint64_t)FF * (uint64_t)gate_rb;
        L->up_stride   = (uint64_t)FF * (uint64_t)gate_rb;
        L->down_stride = (uint64_t)H  * (uint64_t)down_rb;
        L->wgate_exps = mk_q8_0(bag, &rng, NE * FF, H, 0.1f); L->tgate = GGML_T_Q8_0;
        L->wup_exps   = mk_q8_0(bag, &rng, NE * FF, H, 0.1f); L->tup   = GGML_T_Q8_0;
        L->wdown_exps = mk_q8_0(bag, &rng, NE * H, FF, 0.1f); L->tdown = GGML_T_Q8_0;
    }
    TriPiV4MoeSpec spec;
    memset(&spec, 0, sizeof(spec));
    spec.nl = nl; spec.H = H; spec.NH = NH; spec.NKV = NKV; spec.HD = HD;
    spec.NE = NE; spec.TOPK = TOPK; spec.FF = FF; spec.vocab = V; spec.tmax = tmax;
    spec.rope_type = 0;
    spec.eps = 1e-5f;
    spec.rope_theta = 10000.0f;
    spec.rope_theta_swa = 500000.0f;
    spec.swa_window = 16;
    spec.norm_topk_prob = 1;
    spec.tok_embd = mk_q8_0(bag, &rng, V, H, 0.25f);
    spec.tok_embd_type = GGML_T_Q8_0;
    spec.out_norm = mk_ones(bag, (size_t)H, 1.0f);
    spec.output_w = mk_q8_0(bag, &rng, V, H, 0.15f);
    spec.output_type = GGML_T_Q8_0;
    spec.layers = layers;
    spec.embd_rms_norm = 1;
    spec.post_norm_eps = 1e-8f;
    TriPiV4Moe *m = NULL;
    CHECK(tripi_v4_moe_create_kv(rt, &spec, kv_type, 0, 0, &m) == 0 && m != NULL, "muse-like moe create");
    CHECK(tripi_v4_moe_set_mkkv_model_fp(m, "muse-glimmer-test-fp") == 0, "bind muse fingerprint");
    return m;
}

static TriPiV4Moe *build_muse_like_moe(TestBag *bag, TriPiRuntime *rt, uint64_t seed, int nl) {
    return build_muse_like_moe_kv(bag, rt, seed, nl, 0);
}

static int kv_rows_are_zero(TriPiV4Moe *m, int layer, int n) {
    const int kv_dim = 2 * 32;
    uint16_t *k = (uint16_t *)calloc((size_t)n * (size_t)kv_dim, sizeof(uint16_t));
    uint16_t *v = (uint16_t *)calloc((size_t)n * (size_t)kv_dim, sizeof(uint16_t));
    int ok = 0;
    if (k && v && tripi_v4_moe_get_kv_f16_checked(m, layer, 0, n, k, v) == 0) {
        ok = 1;
        for (int i = 0; i < n * kv_dim; i++) {
            if (k[i] != 0 || v[i] != 0) { ok = 0; break; }
        }
    }
    free(k);
    free(v);
    return ok;
}

static void test_suite_18_muse_mkkv_scope8(void) {
    TestBag bag = {0};
    TriPiRuntime *rt = mk_runtime(2u);
    const int nl = 8;
    const int n_tok = 8;
    const int32_t prefix[8] = { 1, 3, 5, 7, 9, 11, 13, 15 };
    uint8_t quants[2] = { 1, 1 };
    char err[256];

    CHECK(tripi_v4_moe_get_kv_f16_checked(NULL, 0, 0, 1, NULL, NULL) != 0, "checked get rejects null");

    TriPiV4Moe *src = build_muse_like_moe(&bag, rt, 0x51510001ULL, nl);
    CHECK(tripi_v4_moe_get_kv_type(src) == 0, "muse-like F16 KV");
    tripi_v4_moe_reset_kv(src);
    CHECK(tripi_v4_moe_prefill(src, prefix, n_tok, 0, NULL, 0) == -1, "muse prefill no head");
    CHECK(tripi_v4_moe_seq_pos(src) == n_tok, "seq_pos after prefill");

    uint8_t *blob = NULL;
    size_t blob_len = 0;
    CHECK(tripi_v4_moe_capture_mkkv_v2(src, 8, quants, n_tok, &blob, &blob_len, err, sizeof(err)) == 0,
          "muse capture scope8: %s", err);
    CHECK(blob != NULL && blob_len > 0u, "capture blob nonempty");
    TriPiMkkvParsed parsed;
    CHECK(tripi_mkkv_parse(blob, blob_len, &parsed, err, sizeof(err)) == 0, "parse captured page");
    CHECK(parsed.scope_id == 8 && parsed.n_layers == 2 && parsed.n_tokens == (uint32_t)n_tok,
          "captured generic_global geometry");
    CHECK(parsed.layers[0].layer_id == 3 && parsed.layers[1].layer_id == 7, "global layers 3 and 7");

    uint16_t src_k[8 * 2 * 32], src_v[8 * 2 * 32];
    CHECK(tripi_v4_moe_get_kv_f16_checked(src, 3, 0, n_tok, src_k, src_v) == 0, "read source global KV");
    uint16_t deq_k[8 * 2 * 32], deq_v[8 * 2 * 32];
    CHECK(tripi_mkkv_dequant_layer_to_f16(&parsed.layers[0], parsed.n_tokens, parsed.n_kv_heads,
                                          deq_k, deq_v, n_tok, 0, 0, 0, 10000.0,
                                          err, sizeof(err)) == 0, "dequant captured global layer 3");

    TriPiV4Moe *dst = build_muse_like_moe(&bag, rt, 0x51510001ULL, nl);
    TriPiV4MoeMkkvInjectStats st;
    CHECK(tripi_v4_moe_inject_mkkv_v2_ex(dst, blob, blob_len, 0, 0, "muse-glimmer-test-fp",
                                         &st, err, sizeof(err)) == 0, "inject raw: %s", err);
    CHECK(st.injected_tokens == n_tok && st.n_layers_written == 2, "inject stats");
    CHECK(tripi_v4_moe_kv_min_pos(dst) == n_tok, "kv_min_pos after inject");
    CHECK(tripi_v4_moe_seq_pos(dst) == n_tok, "seq_pos after inject");
    uint16_t dst_k[8 * 2 * 32], dst_v[8 * 2 * 32];
    CHECK(tripi_v4_moe_get_kv_f16_checked(dst, 3, 0, n_tok, dst_k, dst_v) == 0, "read injected global KV");
    CHECK(memcmp(deq_k, dst_k, sizeof(deq_k)) == 0 && memcmp(deq_v, dst_v, sizeof(deq_v)) == 0,
          "global KV inject matches dequantized capture");
    {
        float max_d = 0.0f;
        for (int i = 0; i < 8 * 2 * 32; i++) {
            float dk = fabsf(fp16_to_f32(src_k[i]) - fp16_to_f32(dst_k[i]));
            float dv = fabsf(fp16_to_f32(src_v[i]) - fp16_to_f32(dst_v[i]));
            if (dk > max_d) max_d = dk;
            if (dv > max_d) max_d = dv;
        }
        CHECK(max_d < 5e-2f, "BF16 capture/inject stays close to source KV (max_d=%g)", max_d);
    }
    CHECK(kv_rows_are_zero(dst, 0, n_tok), "sliding layer prefix remains empty after inject");

    /* Hydrated path */
    TriPiMkkvHydratedPage hp;
    memset(&hp, 0, sizeof(hp));
    memcpy(hp.model_fp, "muse-glimmer-test-fp", 21);
    hp.scope_id = 8;
    hp.n_kv_heads = 2;
    hp.n_tokens = (uint32_t)n_tok;
    hp.n_layers = 2;
    hp.has_local = false;
    hp.delta_pos = 0;
    uint16_t hyd_k[2][8 * 2 * 32];
    uint16_t hyd_v[2][8 * 2 * 32];
    for (int i = 0; i < 2; i++) {
        CHECK(tripi_mkkv_dequant_layer_to_f16(&parsed.layers[i], parsed.n_tokens, parsed.n_kv_heads,
                                              hyd_k[i], hyd_v[i], n_tok, 0, 0, 0, 10000.0,
                                              err, sizeof(err)) == 0, "dequant hydrated layer");
        hp.layers[i].layer_id = parsed.layers[i].layer_id;
        hp.layers[i].head_dim = parsed.layers[i].head_dim;
        hp.layers[i].is_global = true;
        hp.layers[i].k_f16 = hyd_k[i];
        hp.layers[i].v_f16 = hyd_v[i];
        hp.layers[i].layer_bytes = (size_t)n_tok * 2u * 32u * sizeof(uint16_t);
    }
    TriPiV4Moe *hyd = build_muse_like_moe(&bag, rt, 0x51510001ULL, nl);
    CHECK(tripi_v4_moe_inject_mkkv_hydrated(hyd, &hp, 0, &st, err, sizeof(err)) == 0,
          "hydrated inject: %s", err);
    CHECK(tripi_v4_moe_get_kv_f16_checked(hyd, 7, 0, n_tok, dst_k, dst_v) == 0, "hydrated global read");
    CHECK(tripi_v4_moe_kv_min_pos(hyd) == n_tok, "hydrated kv_min_pos");

    /* Sliding layers ignore poisoned prefix; global layers attend to injected KV. */
    float lg_base[32], lg_swa[32], lg_glb[32];
    tripi_v4_moe_reset_kv(dst);
    CHECK(tripi_v4_moe_inject_mkkv_v2(dst, blob, blob_len, 0, "muse-glimmer-test-fp",
                                      NULL, err, sizeof(err)) == 0, "reinject base");
    float h_base[64];
    (void)tripi_v4_moe_step(dst, 17, n_tok, h_base, 0, 32, NULL);
    tripi_v4_moe_logits(dst, h_base, lg_base);

    uint16_t poison_k[8 * 2 * 32], poison_v[8 * 2 * 32];
    for (int i = 0; i < 8 * 2 * 32; i++) {
        poison_k[i] = 0x3C00; /* 1.0 */
        poison_v[i] = 0x3C00;
    }
    CHECK(tripi_v4_moe_set_kv_f16_checked(dst, 0, 0, n_tok, poison_k, poison_v) == 0, "poison SWA prefix");
    float h_swa[64];
    (void)tripi_v4_moe_step(dst, 17, n_tok, h_swa, 0, 32, NULL);
    tripi_v4_moe_logits(dst, h_swa, lg_swa);
    CHECK(max_abs_diff(lg_base, lg_swa, 32u) < 1e-5f, "SWA ignores positions < kv_min_pos");

    tripi_v4_moe_reset_kv(dst);
    CHECK(tripi_v4_moe_inject_mkkv_v2(dst, blob, blob_len, 0, "muse-glimmer-test-fp",
                                      NULL, err, sizeof(err)) == 0, "reinject global poison");
    CHECK(tripi_v4_moe_set_kv_f16_checked(dst, 3, 0, n_tok, poison_k, poison_v) == 0, "poison global prefix");
    float h_glb[64];
    (void)tripi_v4_moe_step(dst, 17, n_tok, h_glb, 0, 32, NULL);
    tripi_v4_moe_logits(dst, h_glb, lg_glb);
    CHECK(max_abs_diff(lg_base, lg_glb, 32u) > 1e-4f, "global layers attend to injected KV");

    /* Wrong fingerprint and bad geometry reject with clean reset. */
    CHECK(tripi_v4_moe_inject_mkkv_v2_ex(dst, blob, blob_len, 0, 0, "wrong-fingerprint",
                                         NULL, err, sizeof(err)) != 0, "wrong fingerprint rejected");
    CHECK(tripi_v4_moe_kv_min_pos(dst) == 0 && tripi_v4_moe_seq_pos(dst) == 0, "fp reject resets pos");
    CHECK(kv_rows_are_zero(dst, 3, n_tok), "fp reject clears global KV");

    uint8_t *bad = (uint8_t *)malloc(blob_len);
    CHECK(bad != NULL, "bad blob alloc");
    memcpy(bad, blob, blob_len);
    bad[10] = 1; /* n_kv_heads = 1, mismatches NKV=2 */
    bad[11] = 0;
    CHECK(tripi_v4_moe_inject_mkkv_v2_ex(dst, bad, blob_len, 0, 0, "muse-glimmer-test-fp",
                                         NULL, err, sizeof(err)) != 0, "bad geometry rejected");
    CHECK(tripi_v4_moe_kv_min_pos(dst) == 0 && kv_rows_are_zero(dst, 3, n_tok), "bad geometry resets");
    free(bad);

    /* Reset isolation: no stale KV or kv_min_pos after reset. */
    CHECK(tripi_v4_moe_inject_mkkv_v2(dst, blob, blob_len, 0, "muse-glimmer-test-fp",
                                      NULL, err, sizeof(err)) == 0, "inject before reset isolation");
    tripi_v4_moe_reset_kv(dst);
    CHECK(tripi_v4_moe_kv_min_pos(dst) == 0 && tripi_v4_moe_seq_pos(dst) == 0, "reset clears prefix tracking");
    CHECK(kv_rows_are_zero(dst, 3, n_tok) && kv_rows_are_zero(dst, 0, n_tok), "reset clears KV");

    /* 4-layer synthetic Muse schedule also captures the single global layer. */
    TriPiV4Moe *m4 = build_muse_like_moe(&bag, rt, 0x51510002ULL, 4);
    tripi_v4_moe_reset_kv(m4);
    CHECK(tripi_v4_moe_prefill(m4, prefix, n_tok, 0, NULL, 0) == -1, "4L prefill");
    uint8_t q1[1] = { 1 };
    uint8_t *blob4 = NULL;
    size_t blob4_len = 0;
    CHECK(tripi_v4_moe_capture_mkkv_v2(m4, 8, q1, n_tok, &blob4, &blob4_len, err, sizeof(err)) == 0,
          "4L capture: %s", err);
    CHECK(tripi_mkkv_parse(blob4, blob4_len, &parsed, err, sizeof(err)) == 0 && parsed.n_layers == 1 &&
          parsed.layers[0].layer_id == 3, "4L global layer 3");

    /* Continuation from injected position N, then clean reset so a follow-up
     * unpaged prefill does not see stale KV or kv_min_pos. */
    const int32_t tail[3] = { 19, 21, 23 };
    CHECK(tripi_v4_moe_inject_mkkv_v2(m4, blob4, blob4_len, 0, "muse-glimmer-test-fp",
                                      NULL, err, sizeof(err)) == 0, "4L inject for continuation: %s", err);
    CHECK(tripi_v4_moe_kv_min_pos(m4) == n_tok && tripi_v4_moe_seq_pos(m4) == n_tok,
          "injected prefix owns [0,N)");
    CHECK(tripi_v4_moe_prefill(m4, tail, 3, n_tok, NULL, 0) == -1, "continue prefill from N");
    CHECK(tripi_v4_moe_seq_pos(m4) == n_tok + 3, "seq_pos after continuation");
    CHECK(tripi_v4_moe_kv_min_pos(m4) == n_tok, "kv_min_pos stays N during continuation");
    float h_cont[64];
    (void)tripi_v4_moe_step(m4, 25, n_tok + 3, h_cont, 0, 32, NULL);
    CHECK(tripi_v4_moe_seq_pos(m4) == n_tok + 4, "decode step after continuation");
    tripi_v4_moe_reset_kv(m4);
    CHECK(tripi_v4_moe_kv_min_pos(m4) == 0 && tripi_v4_moe_seq_pos(m4) == 0,
          "reset after continuation clears prefix");
    CHECK(kv_rows_are_zero(m4, 3, n_tok) && kv_rows_are_zero(m4, 0, n_tok),
          "reset after continuation clears KV");
    CHECK(tripi_v4_moe_prefill(m4, prefix, n_tok, 0, NULL, 0) == -1, "unpaged follow-up prefill");
    CHECK(tripi_v4_moe_kv_min_pos(m4) == 0 && tripi_v4_moe_seq_pos(m4) == n_tok,
          "follow-up unpaged request starts at position 0");

    /* Hydrated inject then continuation uses the same prefix contract. */
    CHECK(tripi_v4_moe_inject_mkkv_hydrated(hyd, &hp, 0, &st, err, sizeof(err)) == 0,
          "hydrated reinject: %s", err);
    CHECK(tripi_v4_moe_prefill(hyd, tail, 3, n_tok, NULL, 0) == -1, "hydrated continuation prefill");
    CHECK(tripi_v4_moe_seq_pos(hyd) == n_tok + 3 && tripi_v4_moe_kv_min_pos(hyd) == n_tok,
          "hydrated continuation keeps kv_min_pos=N");
    tripi_v4_moe_reset_kv(hyd);
    CHECK(tripi_v4_moe_kv_min_pos(hyd) == 0 && kv_rows_are_zero(hyd, 7, n_tok),
          "hydrated reset clears injected KV");

    /* MongrelKV v1.2.0/v1.3.0 FWHT (layer_quant_id 4 & 5) mixed capture/inject/hydrated/Q8_0 KV parity. */
    {
        uint8_t q_fwht[2] = { 4, 5 }; /* k_int8_v_int4_g32_fwht + k_int4_v_int4_g32_fwht */
        uint8_t *fblob = NULL;
        size_t fblob_len = 0u;
        CHECK(tripi_v4_moe_capture_mkkv_v2(src, 8, q_fwht, n_tok, &fblob, &fblob_len, err, sizeof(err)) == 0,
              "muse FWHT capture scope8: %s", err);
        TriPiMkkvParsed fparsed;
        CHECK(tripi_mkkv_parse(fblob, fblob_len, &fparsed, err, sizeof(err)) == 0 &&
              tripi_mkkv_validate_numeric(&fparsed, err, sizeof(err)) == 0, "parse/validate FWHT page");
        CHECK(fparsed.n_layers == 2 &&
              fparsed.layers[0].quant == TRIPI_MKKV_QUANT_K_INT8_V_INT4_G32_FWHT &&
              fparsed.layers[1].quant == TRIPI_MKKV_QUANT_K_INT4_V_INT4_G32_FWHT,
              "FWHT layer quant IDs preserved");

        /* Direct FWHT inject vs hydrated FP16 FWHT inject must produce identical continuation logits. */
        CHECK(tripi_v4_moe_inject_mkkv_v2(dst, fblob, fblob_len, 0, "muse-glimmer-test-fp",
                                          &st, err, sizeof(err)) == 0, "direct FWHT inject: %s", err);
        float h_fw_dir[64], lg_fw_dir[32];
        (void)tripi_v4_moe_prefill(dst, tail, 3, n_tok, h_fw_dir, 0);
        tripi_v4_moe_logits(dst, h_fw_dir, lg_fw_dir);

        uint16_t fk0[8 * 2 * 32], fv0[8 * 2 * 32], fk1[8 * 2 * 32], fv1[8 * 2 * 32];
        CHECK(tripi_mkkv_dequant_layer_to_f16(&fparsed.layers[0], fparsed.n_tokens, fparsed.n_kv_heads,
                                              fk0, fv0, n_tok, 0, 0, 0, 10000.0, err, sizeof(err)) == 0,
              "dequant FWHT layer 3");
        CHECK(tripi_mkkv_dequant_layer_to_f16(&fparsed.layers[1], fparsed.n_tokens, fparsed.n_kv_heads,
                                              fk1, fv1, n_tok, 0, 0, 0, 10000.0, err, sizeof(err)) == 0,
              "dequant FWHT layer 7");
        TriPiMkkvHydratedPage fhp;
        memset(&fhp, 0, sizeof(fhp));
        snprintf(fhp.model_fp, sizeof(fhp.model_fp), "muse-glimmer-test-fp");
        fhp.scope_id = 8;
        fhp.n_kv_heads = 2;
        fhp.n_tokens = (uint32_t)n_tok;
        fhp.n_layers = 2;
        fhp.layers[0].layer_id = 3; fhp.layers[0].head_dim = 32; fhp.layers[0].is_global = true;
        fhp.layers[0].quant = TRIPI_MKKV_QUANT_K_INT8_V_INT4_G32_FWHT;
        fhp.layers[0].k_f16 = fk0; fhp.layers[0].v_f16 = fv0; fhp.layers[0].layer_bytes = sizeof(fk0);
        fhp.layers[1].layer_id = 7; fhp.layers[1].head_dim = 32; fhp.layers[1].is_global = true;
        fhp.layers[1].quant = TRIPI_MKKV_QUANT_K_INT4_V_INT4_G32_FWHT;
        fhp.layers[1].k_f16 = fk1; fhp.layers[1].v_f16 = fv1; fhp.layers[1].layer_bytes = sizeof(fk1);
        CHECK(tripi_v4_moe_inject_mkkv_hydrated(hyd, &fhp, 0, &st, err, sizeof(err)) == 0,
              "hydrated FWHT inject: %s", err);
        float h_fw_hyd[64], lg_fw_hyd[32];
        (void)tripi_v4_moe_prefill(hyd, tail, 3, n_tok, h_fw_hyd, 0);
        tripi_v4_moe_logits(hyd, h_fw_hyd, lg_fw_hyd);
        CHECK(max_abs_diff(lg_fw_dir, lg_fw_hyd, 32u) < 1e-6f, "direct vs hydrated FWHT logits match");

        /* Q8_0 KV target accepts FWHT Muse inject + continuation and resets cleanly. */
        TriPiV4Moe *q8_dst = build_muse_like_moe_kv(&bag, rt, 0x51510001ULL, nl, 1);
        CHECK(tripi_v4_moe_get_kv_type(q8_dst) == 1, "muse-like Q8_0 KV");
        CHECK(tripi_v4_moe_inject_mkkv_v2(q8_dst, fblob, fblob_len, 0, "muse-glimmer-test-fp",
                                          &st, err, sizeof(err)) == 0, "Q8_0 KV FWHT inject: %s", err);
        CHECK(tripi_v4_moe_kv_min_pos(q8_dst) == n_tok && tripi_v4_moe_seq_pos(q8_dst) == n_tok,
              "Q8_0 KV FWHT sets prefix tracking");
        CHECK(tripi_v4_moe_prefill(q8_dst, tail, 3, n_tok, NULL, 0) == -1, "Q8_0 KV FWHT continuation");
        CHECK(tripi_v4_moe_seq_pos(q8_dst) == n_tok + 3, "Q8_0 KV seq_pos after continuation");
        tripi_v4_moe_reset_kv(q8_dst);
        CHECK(tripi_v4_moe_kv_min_pos(q8_dst) == 0 && kv_rows_are_zero(q8_dst, 3, n_tok),
              "Q8_0 KV reset clears injected KV");
        tripi_v4_moe_destroy(q8_dst);

        /* Scope 9 (generic_mla, K-only) must fail closed on 2-plane Muse MoE inject. */
        uint16_t mla_ids[1] = { 3u };
        uint16_t mla_hds[1] = { 32u };
        uint8_t  mla_q[1]   = { 6u }; /* mla_int4_g32_fwht */
        const uint16_t *mla_k[1] = { fk0 };
        uint8_t *mblob = NULL;
        size_t mblob_len = 0u;
        CHECK(tripi_mkkv_encode_v2_generic_mla_from_f16_layers(
                  mla_ids, mla_hds, 1u, mla_q, 2u, (uint32_t)n_tok, mla_k,
                  &mblob, &mblob_len, err, sizeof(err)) == 0, "encode generic_mla negative fixture");
        CHECK(tripi_v4_moe_inject_mkkv_v2(dst, mblob, mblob_len, 0, "muse-glimmer-test-fp",
                                          NULL, err, sizeof(err)) != 0, "generic_mla rejected by Muse MoE");
        CHECK(tripi_v4_moe_kv_min_pos(dst) == 0 && kv_rows_are_zero(dst, 3, n_tok),
              "generic_mla reject resets Muse MoE state");
        free(mblob);
        free(fblob);
    }

    /* M >= 16 swa_window == 0 attention with kv_min_pos > 0 must ignore poisoned [0, kv_min_pos). */
    {
        const int M = 16, NH = 4, NKV = 2, HD = 32, kv_min = 8, seq = kv_min + M;
        float q[16 * 4 * 32], out_clean[16 * 4 * 32], out_poison[16 * 4 * 32];
        uint16_t k_clean[24 * 2 * 32], v_clean[24 * 2 * 32];
        uint16_t k_poison[24 * 2 * 32], v_poison[24 * 2 * 32];
        for (int i = 0; i < M * NH * HD; i++) q[i] = 0.05f * (float)((i % 13) - 6);
        for (int i = 0; i < seq * NKV * HD; i++) {
            float fv = 0.03f * (float)((i % 11) - 5);
            k_clean[i] = tripi_mkkv_f32_to_f16_bits(fv);
            v_clean[i] = tripi_mkkv_f32_to_f16_bits(-fv);
            k_poison[i] = k_clean[i];
            v_poison[i] = v_clean[i];
        }
        for (int i = 0; i < kv_min * NKV * HD; i++) {
            k_poison[i] = tripi_mkkv_f32_to_f16_bits(12.5f);
            v_poison[i] = tripi_mkkv_f32_to_f16_bits(-12.5f);
        }
        TriPiV4AttnParams ap;
        memset(&ap, 0, sizeof(ap));
        ap.q_all = q; ap.M = M; ap.pos0 = kv_min;
        ap.NH = NH; ap.NKV = NKV; ap.HD = HD;
        ap.swa_window = 0; ap.scale = 1.0f / sqrtf((float)HD);
        ap.kv_type = 0; ap.v_kv_type = -1; ap.kv_min_pos = kv_min;
        ap.k_cache = k_clean; ap.v_cache = v_clean; ap.out_all = out_clean;
        CHECK(tripi_v4_attn_run(rt, &ap) == 0, "M=16 kv_min_pos clean attn");
        ap.k_cache = k_poison; ap.v_cache = v_poison; ap.out_all = out_poison;
        CHECK(tripi_v4_attn_run(rt, &ap) == 0, "M=16 kv_min_pos poisoned attn");
        CHECK(max_abs_diff(out_clean, out_poison, (size_t)(M * NH * HD)) == 0.0f,
              "M=16 swa=0 kv_min_pos strictly masks [0, kv_min_pos)");
    }

    free(blob4);
    free(blob);
    tripi_v4_moe_destroy(m4);
    tripi_v4_moe_destroy(hyd);
    tripi_v4_moe_destroy(dst);
    tripi_v4_moe_destroy(src);
    tripi_runtime_destroy(rt);
    bag_free(&bag);
    printf("  [PASS] Suite 18: Muse Glimmer scope_id=8 MongrelKV capture/inject/mask/reset\n");
}

int main(void) {
    printf("=== TriPi libtripi_v4 Comprehensive Families & Concurrency Suite ===\n");
    test_suite_1_packers_linear_and_verify();
    test_suite_2_attention_and_flash_decode();
    test_suite_3_dense_gqa();
    test_suite_4_standard_moe_and_batching();
    test_suite_5_preattn_relu_swa();
    test_suite_6_shortconv_lfm();
    test_suite_7_gdn_hadamard_and_tree();
    test_suite_8_loopres();
    test_suite_9_relay_loop_glimmer();
    test_suite_10_zaya15();
    test_suite_11_qwen4_mtp_mhsp_batching();
    test_suite_12_gptoss_and_eagle3();
    test_suite_13_concurrent_dual_runtimes();
    test_suite_14_rc123_guards();
    test_suite_15_moe_qwen35_mhsp();
    test_suite_16_pp512_tier123_parity();
    test_suite_17_phase_thread_switching_parity();
    test_suite_18_muse_mkkv_scope8();
    printf("test_v4_families_unit: ALL 18 SUITES PASS (%d checks)\n", atomic_load(&g_checks));
    return 0;
}
