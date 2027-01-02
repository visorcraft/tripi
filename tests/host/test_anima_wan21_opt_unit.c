/*
 * test_anima_wan21_opt_unit.c - Deterministic Kernel Parity & Concurrency Suite
 * for Anima-Gem-2.9B and Wan 2.1 1.3B Tier 1/2/3 Optimizations.
 *
 * Compiled in 5 isolated parts (-DTEST_PART_ANIMA_DIT, -DTEST_PART_ANIMA_TEXT,
 * -DTEST_PART_ANIMA_VAE, -DTEST_PART_WAN21, -DTEST_PART_WAN21_VAE) via
 * tests/host/run_anima_wan21_opt_unit.sh under:
 *   1. Host x86_64 ASan+UBSan+LSan
 *   2. Host x86_64 TSan
 *   3. AArch64 Cortex-A720 (BFMMLA + I8MM + NEON) executed via qemu-aarch64
 */
#define _GNU_SOURCE

#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_opt_checks = 0;
static int g_opt_fails  = 0;

#define OPT_CHECK(cond, msg) do {                                                \
    g_opt_checks++;                                                              \
    if (!(cond)) {                                                               \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);          \
        g_opt_fails++;                                                           \
    }                                                                            \
} while (0)

static __attribute__((unused)) float opt_det(uint64_t seed, size_t idx, float scale) {
    uint64_t x = seed ^ ((uint64_t)idx * 0x9E3779B97F4A7C15ULL);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x ^= (x >> 31);
    double u = (double)(x & 0xFFFFFFu) / (double)0x800000u - 1.0;
    return (float)(u * (double)scale);
}

static __attribute__((unused)) double opt_cos(const float *a, const float *b, size_t n) {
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

static __attribute__((unused)) double opt_max_abs(const float *a, const float *b, size_t n) {
    double mx = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static __attribute__((unused)) uint16_t opt_f32_to_bf16(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static __attribute__((unused)) float opt_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* ============================================================================
 * PART 1: Anima DiT + NPU Auto-Gating & Kernels
 * ============================================================================ */
#ifdef TEST_PART_ANIMA_DIT

#include "tripi_anima_dit.c"

/* Minimal link stubs for unrelated external runtime/NPU/PNG symbols only referenced
 * by tripi_anima_dit_open/run_linear paths not executed in kernel unit tests. */
int tripi_runtime_create(const TriPiRuntimeConfig *cfg, TriPiRuntime **out) {
    (void)cfg; if (out) *out = NULL; return TRIPI_EUNSUPPORTED;
}
void tripi_runtime_destroy(TriPiRuntime *rt) { (void)rt; }
void tripi_v4_bf16_linear(TriPiRuntime *rt, const uint16_t *w, int N, int K, int M,
                          const float *x, float *y) {
    (void)rt;
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float s = 0.0f;
            for (int k = 0; k < K; k++) {
                s += x[(size_t)m * (size_t)K + (size_t)k] *
                     opt_bf16_to_f32(w[(size_t)n * (size_t)K + (size_t)k]);
            }
            y[(size_t)m * (size_t)N + (size_t)n] = s;
        }
    }
}
double tripi_v4_test_matmul(TriPiRuntime *rt, const uint8_t *w, int fmt, int N, int K, int M,
                            const float *x, float *y, int reps) {
    (void)rt; (void)w; (void)fmt; (void)N; (void)K; (void)M; (void)x; (void)y; (void)reps;
    return 0.0;
}
void tripi_v4_pack_q8_0_to_q8i8mm4(const uint8_t *q8, int N, int K, uint8_t *out) {
    (void)q8; (void)N; (void)K; (void)out;
}
TriPiNpuAnima *tripi_npu_anima_open(const char *d, char *e, size_t c) {
    (void)d; (void)e; (void)c; return NULL;
}
void tripi_npu_anima_close(TriPiNpuAnima *n) { (void)n; }
void tripi_npu_anima_info(const TriPiNpuAnima *n, TriPiNpuAnimaInfo *i) {
    (void)n; if (i) memset(i, 0, sizeof(*i));
}
int tripi_npu_anima_validate_dir(const char *d, TriPiAnimaBundleHeader *h, char *e, size_t c) {
    (void)d; (void)h; (void)e; (void)c; return -1;
}
int tripi_npu_anima_is_quarantined(const TriPiNpuAnima *n) { (void)n; return 1; }
int tripi_npu_anima_prefetch_async(TriPiNpuAnima *n, int l) { (void)n; (void)l; return -1; }
int tripi_npu_anima_submit_async_ex(TriPiNpuAnima *n, int l, int m, int t, int vm, int f) {
    (void)n; (void)l; (void)m; (void)t; (void)vm; (void)f; return -1;
}
double tripi_npu_anima_wait_ex(TriPiNpuAnima *n, int skip) { (void)n; (void)skip; return -1.0; }
int tripi_bind_cix_ops(const char *so_path, TriPiCixOps *out, char *err, size_t err_cap) {
    (void)so_path; if (out) memset(out, 0, sizeof(*out)); (void)err; (void)err_cap; return -1;
}
int tripi_png_write_rgb8(const char *p, const uint8_t *rgb, int w, int h) {
    (void)p; (void)rgb; (void)w; (void)h; return -1;
}

static void ref_flash_attn(const float *q, const uint16_t *k_hm, const uint16_t *v_hm,
                           int M_q, int M_k, int is_bf16, float scale, float *out) {
    for (int h = 0; h < ANIMA_NH; h++) {
        for (int i = 0; i < M_q; i++) {
            const float *qi = q + (size_t)i * ANIMA_H + (size_t)h * ANIMA_HD;
            double *sc = (double *)malloc((size_t)M_k * sizeof(double));
            double mx = -1e300;
            for (int j = 0; j < M_k; j++) {
                const uint16_t *kj = k_hm + ((size_t)h * (size_t)M_k + (size_t)j) * ANIMA_HD;
                double dot = 0.0;
                for (int d = 0; d < ANIMA_HD; d++) {
                    float kv = is_bf16 ? opt_bf16_to_f32(kj[d]) : f16_bits_to_f32(kj[d]);
                    dot += (double)qi[d] * (double)kv;
                }
                sc[j] = dot * (double)scale;
                if (j == 0 || sc[j] > mx) mx = sc[j];
            }
            double lsum = 0.0;
            for (int j = 0; j < M_k; j++) { sc[j] = exp(sc[j] - mx); lsum += sc[j]; }
            float *oh = out + (size_t)i * ANIMA_H + (size_t)h * ANIMA_HD;
            for (int d = 0; d < ANIMA_HD; d++) {
                double acc = 0.0;
                for (int j = 0; j < M_k; j++) {
                    const uint16_t *vj = v_hm + ((size_t)h * (size_t)M_k + (size_t)j) * ANIMA_HD;
                    float vv = is_bf16 ? opt_bf16_to_f32(vj[d]) : f16_bits_to_f32(vj[d]);
                    acc += (sc[j] / lsum) * (double)vv;
                }
                oh[d] = (float)acc;
            }
            free(sc);
        }
    }
}

static void ref_q4t_gemm(const uint8_t *wp, int N, int K, int M, const float *x, float *y) {
    /* Exact scalar reference reading packed Q4_t weights wp + per-group Q8 activation quant */
    const int nb_k = K / 128;
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            int g = n / 4, r = n % 4;
            double acc = 0.0;
            for (int bk = 0; bk < nb_k; bk++) {
                const uint8_t *blk = wp + ((size_t)g * (size_t)nb_k + (size_t)bk) * Q4T_BLK_BYTES;
                const uint16_t *sc = (const uint16_t *)blk;
                const uint8_t *qrow = blk + 8u + (size_t)r * 64u;
                float ws = f16_bits_to_f32(sc[r]);
                const float *xr = x + (size_t)m * (size_t)K + (size_t)bk * 128u;
                float xmax = 0.0f;
                for (int i = 0; i < 128; i++) if (fabsf(xr[i]) > xmax) xmax = fabsf(xr[i]);
                float xs = (xmax > 1e-12f) ? (xmax / 127.0f) : 0.0f;
                float inv_xs = (xs > 1e-12f) ? (1.0f / xs) : 0.0f;
                int32_t dot = 0;
                for (int j = 0; j < 64; j++) {
                    int w0 = (int)(qrow[j] & 0x0Fu) - 8;
                    int w1 = (int)(qrow[j] >> 4) - 8;
                    int x0 = (int)lrintf(xr[2 * j] * inv_xs);
                    int x1 = (int)lrintf(xr[2 * j + 1] * inv_xs);
                    if (x0 < -127) x0 = -127; else if (x0 > 127) x0 = 127;
                    if (x1 < -127) x1 = -127; else if (x1 > 127) x1 = 127;
                    dot += w0 * x0 + w1 * x1;
                }
                acc += (double)dot * (double)(ws * xs);
            }
            y[(size_t)m * (size_t)N + (size_t)n] = (float)acc;
        }
    }
}

int main(void) {
    int cpus[4] = { 0, 1, 2, 3 };
    AnimaPool *pool = anima_pool_create(4, cpus);
    OPT_CHECK(pool != NULL, "AnimaDiT: create 4-thread pool");

    /* 1. Exact GELU parity over 100,000 points including zeros & tails */
    {
        const size_t N = 100003u;
        float *got = (float *)anima_alloc64(N * sizeof(float));
        float *ref = (float *)malloc(N * sizeof(float));
        for (size_t i = 0u; i < N; i++) {
            float v;
            if (i < 99900u) v = -12.0f + 24.0f * ((float)i / 99899.0f);
            else if (i < 99950u) v = -100.0f + 4.0f * (float)(i - 99900u);
            else v = (i == 99950u) ? 0.0f : opt_det(101, i, 50.0f);
            got[i] = v;
            ref[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f));
        }
        GeluCtx gc = { got, N, pool->exec };
        anima_pool_run(pool, gelu_exact_task, &gc);
        double md = opt_max_abs(got, ref, N);
        double cs = opt_cos(got, ref, N);
        OPT_CHECK(md < 5e-6 && cs >= 0.9999999, "AnimaDiT: gelu_exact_task matches erff (<5e-6, cos>=0.9999999)");
        free(got); free(ref);

        /* Extreme negative & positive saturation parity (NEON 4-wide + scalar tail) */
        float ext[9] = { -1e30f, -1e10f, -50.0f, -8.5f, 0.0f, 8.5f, 50.0f, 1e10f, 1e30f };
        GeluCtx gce = { ext, 9u, NULL };
        gelu_exact_task(0, 1, &gce);
        OPT_CHECK(ext[0] == 0.0f && ext[1] == 0.0f && ext[2] == 0.0f && ext[3] == 0.0f &&
                  ext[4] == 0.0f && ext[5] == 8.5f && ext[6] == 50.0f &&
                  ext[7] == 1e10f && ext[8] == 1e30f,
                  "AnimaDiT: gelu_exact_task saturates extreme negative/positive inputs cleanly");

        /* IEEE-754 FP16 subnormal round-to-nearest-even parity (portable & NEON) */
        OPT_CHECK(f32_to_f16_bits(ldexpf(1.0f, -25)) == 0x0000u &&
                  f32_to_f16_bits(ldexpf(1.0f, -25) + ldexpf(1.0f, -48)) == 0x0001u &&
                  f32_to_f16_bits(ldexpf(3.0f, -25)) == 0x0002u &&
                  f32_to_f16_bits(ldexpf(5.0f, -25)) == 0x0002u &&
                  f32_to_f16_bits(-ldexpf(1.0f, -25)) == 0x8000u &&
                  f32_to_f16_bits(ldexpf(1.0f, -14) - ldexpf(1.0f, -25)) == 0x0400u,
                  "AnimaDiT: f32_to_f16_bits uses IEEE-754 round-to-nearest-even for subnormals");
    }

    /* 2. Fused qkv_prep_task direct head-major emit (FP16 + BF16) vs GPU FP32 path */
    {
        const int B = 2, M = 19;
        float *qkv = (float *)anima_alloc64((size_t)(B * M) * 3u * ANIMA_H * sizeof(float));
        float *qn  = (float *)anima_alloc64(ANIMA_HD * sizeof(float));
        float *kn  = (float *)anima_alloc64(ANIMA_HD * sizeof(float));
        float *rc  = (float *)anima_alloc64((size_t)M * ANIMA_HD * sizeof(float));
        float *rs  = (float *)anima_alloc64((size_t)M * ANIMA_HD * sizeof(float));
        for (size_t i = 0u; i < (size_t)(B * M) * 3u * ANIMA_H; i++) qkv[i] = opt_det(202, i, 1.5f);
        for (int i = 0; i < ANIMA_HD; i++) { qn[i] = 0.8f + opt_det(203, (size_t)i, 0.3f); kn[i] = 1.1f + opt_det(204, (size_t)i, 0.3f); }
        tripi_anima_cosmos_rope(1, 1, M, rc, rs);

        float *q_ref = (float *)anima_alloc64((size_t)(B * M) * ANIMA_H * sizeof(float));
        float *k_ref = (float *)anima_alloc64((size_t)(B * M) * ANIMA_H * sizeof(float));
        float *v_ref = (float *)anima_alloc64((size_t)(B * M) * ANIMA_H * sizeof(float));
        QkvPrepCtx rctx = { qkv, qn, kn, rc, rs, q_ref, k_ref, v_ref, NULL, NULL, 0, B, M, pool->exec };
        anima_pool_run(pool, qkv_prep_task, &rctx);

        for (int as_bf16 = 0; as_bf16 <= 1; as_bf16++) {
            float *q_hm = (float *)anima_alloc64((size_t)(B * M) * ANIMA_H * sizeof(float));
            uint16_t *k_hm = (uint16_t *)anima_alloc64((size_t)(B * M) * ANIMA_H * sizeof(uint16_t));
            uint16_t *v_hm = (uint16_t *)anima_alloc64((size_t)(B * M) * ANIMA_H * sizeof(uint16_t));
            QkvPrepCtx dctx = { qkv, qn, kn, rc, rs, q_hm, NULL, NULL, k_hm, v_hm, as_bf16, B, M, pool->exec };
            anima_pool_run(pool, qkv_prep_task, &dctx);

            uint16_t *k_hm2 = (uint16_t *)anima_alloc64((size_t)(B * M) * ANIMA_H * sizeof(uint16_t));
            uint16_t *v_hm2 = (uint16_t *)anima_alloc64((size_t)(B * M) * ANIMA_H * sizeof(uint16_t));
            for (int b = 0; b < B; b++) {
                KvTransposeCtx tc = {
                    k_ref + (size_t)b * (size_t)M * ANIMA_H,
                    v_ref + (size_t)b * (size_t)M * ANIMA_H,
                    k_hm2 + (size_t)b * (size_t)M * ANIMA_H,
                    v_hm2 + (size_t)b * (size_t)M * ANIMA_H,
                    M, as_bf16
                };
                anima_pool_run(pool, kv_transpose_hm_task, &tc);
            }
            OPT_CHECK(opt_max_abs(q_ref, q_hm, (size_t)(B * M) * ANIMA_H) == 0.0,
                      "AnimaDiT: qkv_prep_task direct Q is bit-exact");
            OPT_CHECK(memcmp(k_hm, k_hm2, (size_t)(B * M) * ANIMA_H * sizeof(uint16_t)) == 0 &&
                      memcmp(v_hm, v_hm2, (size_t)(B * M) * ANIMA_H * sizeof(uint16_t)) == 0,
                      "AnimaDiT: qkv_prep_task direct head-major K/V matches transpose bit-for-bit");
            free(q_hm); free(k_hm); free(v_hm); free(k_hm2); free(v_hm2);
        }
        free(qkv); free(qn); free(kn); free(rc); free(rs); free(q_ref); free(k_ref); free(v_ref);
    }

    /* 3. 2D-blocked Flash-Attention (FP32 + BFMMLA on AArch64) on odd shapes + spiky logits */
    {
        const int cases[3][3] = {
            { 73, 73, 0 }, /* self-attn odd > BK=64 */
            { 53, 37, 0 }, /* cross-attn odd */
            { 37, 71, 1 }, /* spiky logits */
        };
        const float scale = 1.0f / sqrtf((float)ANIMA_HD);
        for (int ci = 0; ci < 3; ci++) {
            int M_q = cases[ci][0], M_k = cases[ci][1], spiky = cases[ci][2];
            float *q = (float *)anima_alloc64((size_t)M_q * ANIMA_H * sizeof(float));
            uint16_t *k_fp16 = (uint16_t *)anima_alloc64((size_t)M_k * ANIMA_H * sizeof(uint16_t));
            uint16_t *v_fp16 = (uint16_t *)anima_alloc64((size_t)M_k * ANIMA_H * sizeof(uint16_t));
            uint16_t *k_bf16 = (uint16_t *)anima_alloc64((size_t)M_k * ANIMA_H * sizeof(uint16_t));
            uint16_t *v_bf16 = (uint16_t *)anima_alloc64((size_t)M_k * ANIMA_H * sizeof(uint16_t));
            float *out_f32 = (float *)anima_alloc64((size_t)M_q * ANIMA_H * sizeof(float));
            float *ref_f16 = (float *)anima_alloc64((size_t)M_q * ANIMA_H * sizeof(float));
            float *ref_bf  = (float *)anima_alloc64((size_t)M_q * ANIMA_H * sizeof(float));

            float qsc = spiky ? 3.5f : 0.8f;
            for (size_t i = 0u; i < (size_t)M_q * ANIMA_H; i++) q[i] = opt_det(300u + (uint64_t)ci, i, qsc);
            for (size_t i = 0u; i < (size_t)M_k * ANIMA_H; i++) {
                float kv = opt_det(400u + (uint64_t)ci, i, spiky ? 2.5f : 0.8f);
                float vv = opt_det(500u + (uint64_t)ci, i, 1.0f);
                k_fp16[i] = f32_to_f16_bits(kv); v_fp16[i] = f32_to_f16_bits(vv);
                k_bf16[i] = opt_f32_to_bf16(kv); v_bf16[i] = opt_f32_to_bf16(vv);
            }
            ref_flash_attn(q, k_fp16, v_fp16, M_q, M_k, 0, scale, ref_f16);
            FlashAttnHmCtx fa0 = { q, k_fp16, v_fp16, out_f32, M_q, M_k, 0, ANIMA_NH, 0, scale, NULL, pool->exec };
            anima_pool_run(pool, flash_attn_hm_f32_task, &fa0);
            double c0 = opt_cos(out_f32, ref_f16, (size_t)M_q * ANIMA_H);
            double m0 = opt_max_abs(out_f32, ref_f16, (size_t)M_q * ANIMA_H);
            OPT_CHECK(c0 >= 0.99999 && m0 < 1e-4, "AnimaDiT: flash_attn_hm_f32_task FP16 parity");

            ref_flash_attn(q, k_bf16, v_bf16, M_q, M_k, 1, scale, ref_bf);
            FlashAttnHmCtx fa1 = { q, k_bf16, v_bf16, out_f32, M_q, M_k, 0, ANIMA_NH, 1, scale, NULL, pool->exec };
            anima_pool_run(pool, flash_attn_hm_f32_task, &fa1);
            double c1 = opt_cos(out_f32, ref_bf, (size_t)M_q * ANIMA_H);
            OPT_CHECK(c1 >= 0.99999, "AnimaDiT: flash_attn_hm_f32_task BF16 parity");

#if ANIMA_DIT_HAS_BFMMLA
            /* Verify pre-transpose v_transpose_bk64_task layout & zero-padding on odd M_k (73, 37, 71) */
            size_t n_kb = ((size_t)M_k + (size_t)ANIMA_FA_BK - 1u) / (size_t)ANIMA_FA_BK;
            uint16_t *v_t_hm = (uint16_t *)anima_alloc64(n_kb * (size_t)ANIMA_FA_BK * ANIMA_H * sizeof(uint16_t));
            memset(v_t_hm, 0xA5, n_kb * (size_t)ANIMA_FA_BK * ANIMA_H * sizeof(uint16_t));
            VTransposeBk64Ctx vtc = { v_bf16, v_t_hm, M_k, 0, ANIMA_NH, pool->exec };
            anima_pool_run(pool, v_transpose_bk64_task, &vtc);
            bool vt_ok = true;
            for (int h = 0; h < ANIMA_NH && vt_ok; h++) {
                for (size_t kbi = 0u; kbi < n_kb && vt_ok; kbi++) {
                    int kb = (int)kbi * ANIMA_FA_BK;
                    int cnt = (M_k - kb < ANIMA_FA_BK) ? (M_k - kb) : ANIMA_FA_BK;
                    int cnt4 = (cnt + 3) & ~3;
                    const uint16_t *vt_blk = v_t_hm + ((size_t)h * n_kb + kbi) * ((size_t)ANIMA_HD * ANIMA_FA_BK);
                    for (int d = 0; d < ANIMA_HD && vt_ok; d++) {
                        for (int j = 0; j < cnt; j++) {
                            uint16_t exp = v_bf16[((size_t)h * (size_t)M_k + (size_t)(kb + j)) * ANIMA_HD + (size_t)d];
                            if (vt_blk[(size_t)d * ANIMA_FA_BK + (size_t)j] != exp) vt_ok = false;
                        }
                        for (int j = cnt; j < cnt4; j++) {
                            if (vt_blk[(size_t)d * ANIMA_FA_BK + (size_t)j] != 0u) vt_ok = false;
                        }
                    }
                }
            }
            OPT_CHECK(vt_ok, "AnimaDiT: v_transpose_bk64_task transposes V and zeroes cnt..cnt4 tail cleanly");

            float *out_bf = (float *)anima_alloc64((size_t)M_q * ANIMA_H * sizeof(float));
            float *out_bf_vt = (float *)anima_alloc64((size_t)M_q * ANIMA_H * sizeof(float));
            FlashAttnHmCtx fab = { q, k_bf16, v_bf16, out_bf, M_q, M_k, 0, ANIMA_NH, 1, scale, NULL, pool->exec };
            anima_pool_run(pool, flash_attn_hm_bf16_task, &fab);
            double cb = opt_cos(out_bf, ref_bf, (size_t)M_q * ANIMA_H);
            double mb = opt_max_abs(out_bf, ref_bf, (size_t)M_q * ANIMA_H);
            if (cb < 0.9999) {
                fprintf(stderr, "AnimaDiT BF16 FA case %d: cos=%.6f max_abs=%.6f\n", ci, cb, mb);
            }
            OPT_CHECK(cb >= 0.9999 && mb < 5e-2, "AnimaDiT: flash_attn_hm_bf16_task AArch64 8x8 BFMMLA parity");

            FlashAttnHmCtx fab_vt = { q, k_bf16, v_bf16, out_bf_vt, M_q, M_k, 0, ANIMA_NH, 1, scale, v_t_hm, pool->exec };
            anima_pool_run(pool, flash_attn_hm_bf16_task, &fab_vt);
            OPT_CHECK(opt_max_abs(out_bf, out_bf_vt, (size_t)M_q * ANIMA_H) == 0.0,
                      "AnimaDiT: flash_attn_hm_bf16_task pre-transposed v_t_hm is bit-identical to fallback");
            free(out_bf); free(out_bf_vt); free(v_t_hm);
#endif
            free(q); free(k_fp16); free(v_fp16); free(k_bf16); free(v_bf16);
            free(out_f32); free(ref_f16); free(ref_bf);
        }
    }

    /* 4. Q4_t M-panel L2-tiled GEMM + whole-M prequant + strided store parity */
    {
        const int ms[4] = { 1, 7, 35, 73 };
        const int N = 64, K = 256, y_stride = 96;
        float *wf = (float *)anima_alloc64((size_t)N * (size_t)K * sizeof(float));
        for (size_t i = 0u; i < (size_t)N * (size_t)K; i++) wf[i] = opt_det(601, i, 0.7f);
        uint8_t *wp = (uint8_t *)anima_alloc64(q4t_matrix_bytes(N, K));
        quant_pack_q4t_f32(wf, N, K, wp);

        for (int mi = 0; mi < 4; mi++) {
            int M = ms[mi];
            int m_even = (M + 1) & ~1;
            float *x   = (float *)anima_alloc64((size_t)M * (size_t)K * sizeof(float));
            float *ref = (float *)anima_alloc64((size_t)M * (size_t)N * sizeof(float));
            float *got = (float *)anima_alloc64((size_t)M * (size_t)y_stride * sizeof(float));
            int8_t  *xq = (int8_t *)anima_alloc64((size_t)m_even * (size_t)K);
            float   *xs = (float *)anima_alloc64((size_t)m_even * (size_t)(K / 128) * sizeof(float));
            int32_t *xsum = (int32_t *)anima_alloc64((size_t)m_even * (size_t)(K / 128) * sizeof(int32_t));
            for (size_t i = 0u; i < (size_t)M * (size_t)K; i++) x[i] = opt_det(700u + (uint64_t)mi, i, 1.2f);
            for (size_t i = 0u; i < (size_t)M * (size_t)y_stride; i++) got[i] = -999.0f;

            ref_q4t_gemm(wp, N, K, M, x, ref);
            anima_q4t_quant_all(pool, K, M, x, xq, xs, xsum);
            /* Split across two tiles with even boundary to test pair_off > 0 and y_stride */
            int split = (M >= 6) ? 4 : M;
            anima_q4t_gemm_prequant(pool, wp, N, K, split, 0, got + 16, y_stride, xq, xs, xsum);
            if (split < M) {
                anima_q4t_gemm_prequant(pool, wp, N, K, M - split, split / 2,
                                        got + (size_t)split * (size_t)y_stride + 16, y_stride,
                                        xq, xs, xsum);
            }
            float *packed_got = (float *)malloc((size_t)M * (size_t)N * sizeof(float));
            bool guard_ok = true;
            for (int m = 0; m < M; m++) {
                for (int c = 0; c < 16; c++) if (got[(size_t)m * (size_t)y_stride + (size_t)c] != -999.0f) guard_ok = false;
                for (int c = 16 + N; c < y_stride; c++) if (got[(size_t)m * (size_t)y_stride + (size_t)c] != -999.0f) guard_ok = false;
                memcpy(packed_got + (size_t)m * (size_t)N, got + (size_t)m * (size_t)y_stride + 16, (size_t)N * sizeof(float));
            }
            double cs = opt_cos(packed_got, ref, (size_t)M * (size_t)N);
            double md = opt_max_abs(packed_got, ref, (size_t)M * (size_t)N);
            OPT_CHECK(guard_ok && cs >= 0.99999 && md < 1e-3,
                      "AnimaDiT: Q4_t M-panel GEMM + prequant + strided store exact parity");
            free(packed_got); free(x); free(ref); free(got); free(xq); free(xs); free(xsum);
        }
        free(wf); free(wp);
    }

    /* 5. NPU auto-gating policy + parallel X clean / Y scatter helpers */
    {
        TriPiAnimaBundleHeader h_q8_low;
        memset(&h_q8_low, 0, sizeof(h_q8_low));
        h_q8_low.fmt = TRIPI_NPU_ANIMA_FMT_Q8;
        h_q8_low.n_tiles = 2; h_q8_low.tiles[0] = 128; h_q8_low.tiles[1] = 256;
        uint32_t kdims[4] = { 2048, 2048, 2048, 8192 };
        uint32_t ntot[4]  = { 6144, 2048, 8192, 2048 };
        uint32_t nnpu_low[4] = { 768, 256, 1024, 256 }; /* 12.5% MAC share */
        for (int s = 0; s < 4; s++) {
            h_q8_low.k_dim[s] = kdims[s];
            h_q8_low.n_npu[s] = nnpu_low[s];
            h_q8_low.n_cpu[s] = ntot[s] - nnpu_low[s];
        }
        OPT_CHECK(anima_npu_should_enable(&h_q8_low, NULL) == 0, "AnimaDiT: auto gates off low-share Q8 sync-tile bundle");
        OPT_CHECK(anima_npu_should_enable(&h_q8_low, "auto") == 0, "AnimaDiT: auto env gates off low-share Q8");
        OPT_CHECK(anima_npu_should_enable(&h_q8_low, "on") == 1, "AnimaDiT: explicit 'on' enables Q8 bundle");
        OPT_CHECK(anima_npu_should_enable(&h_q8_low, "off") == 0, "AnimaDiT: explicit 'off' disables bundle");

        TriPiAnimaBundleHeader h_q8_high = h_q8_low;
        for (int s = 0; s < 4; s++) { h_q8_high.n_npu[s] = ntot[s] / 2; h_q8_high.n_cpu[s] = ntot[s] / 2; }
        OPT_CHECK(anima_npu_should_enable(&h_q8_high, "auto") == 1, "AnimaDiT: auto enables high-share Q8 (>=25%)");

        TriPiAnimaBundleHeader h_q8_bigtile = h_q8_low;
        h_q8_bigtile.tiles[1] = 512;
        OPT_CHECK(anima_npu_should_enable(&h_q8_bigtile, "auto") == 1, "AnimaDiT: auto enables large-tile Q8 (>=512)");

        TriPiAnimaBundleHeader h_q4 = h_q8_low;
        h_q4.fmt = TRIPI_NPU_ANIMA_FMT_Q4T;
        OPT_CHECK(anima_npu_should_enable(&h_q4, "auto") == 1, "AnimaDiT: auto enables Q4_t bundle");

        /* Test parallel npu_copy_clean_x_task & npu_scatter_y_task */
        const int mc = 29, tm = 32, K = 64, N_npu = 32, N_cpu = 48, N_tot = 80;
        float *x_src = (float *)anima_alloc64((size_t)mc * (size_t)K * sizeof(float));
        float *x_npu = (float *)anima_alloc64((size_t)tm * (size_t)K * sizeof(float));
        for (size_t i = 0u; i < (size_t)mc * (size_t)K; i++) x_src[i] = opt_det(801, i, 1.0f);
        for (size_t i = 0u; i < (size_t)tm * (size_t)K; i++) x_npu[i] = 77.0f;
        NpuCopyCleanXCtx xc = { x_src, x_npu, mc, tm, K };
        anima_pool_run(pool, npu_copy_clean_x_task, &xc);
        bool xok = (memcmp(x_src, x_npu, (size_t)mc * (size_t)K * sizeof(float)) == 0);
        for (int r = mc; r < tm; r++)
            for (int k = 0; k < K; k++)
                if (x_npu[(size_t)r * (size_t)K + (size_t)k] != 0.0f) xok = false;
        OPT_CHECK(xok, "AnimaDiT: npu_copy_clean_x_task copies mc rows and zero-pads tail");

        float *y_dst = (float *)anima_alloc64((size_t)mc * (size_t)N_tot * sizeof(float));
        float *y_npu = (float *)anima_alloc64((size_t)mc * (size_t)N_npu * sizeof(float));
        float *y_cpu = (float *)anima_alloc64((size_t)mc * (size_t)N_cpu * sizeof(float));
        for (size_t i = 0u; i < (size_t)mc * (size_t)N_npu; i++) y_npu[i] = opt_det(802, i, 2.0f);
        for (size_t i = 0u; i < (size_t)mc * (size_t)N_cpu; i++) y_cpu[i] = opt_det(803, i, 2.0f);
        NpuScatterYCtx sc = { y_dst, y_npu, y_cpu, mc, N_npu, N_cpu, N_tot, 0 };
        anima_pool_run(pool, npu_scatter_y_task, &sc);
        bool yok = true;
        for (int r = 0; r < mc; r++) {
            if (memcmp(y_dst + (size_t)r * (size_t)N_tot, y_npu + (size_t)r * (size_t)N_npu, (size_t)N_npu * sizeof(float)) != 0 ||
                memcmp(y_dst + (size_t)r * (size_t)N_tot + N_npu, y_cpu + (size_t)r * (size_t)N_cpu, (size_t)N_cpu * sizeof(float)) != 0)
                yok = false;
        }
        OPT_CHECK(yok, "AnimaDiT: npu_scatter_y_task scatters NPU and CPU halves accurately");
        free(x_src); free(x_npu); free(y_dst); free(y_npu); free(y_cpu);
    }

    /* 6. AdaLN precomp, 4-row matvec, parallel matmul, patchify/unpatchify */
    {
        float *silu_t = (float *)anima_alloc64(ANIMA_H * sizeof(float));
        float *temb   = (float *)anima_alloc64(3u * ANIMA_H * sizeof(float));
        float *w1     = (float *)anima_alloc64((size_t)ANIMA_ADALN * ANIMA_H * sizeof(float));
        float *w2     = (float *)anima_alloc64((size_t)(3 * ANIMA_H) * ANIMA_ADALN * sizeof(float));
        float *got    = (float *)anima_alloc64(3u * ANIMA_H * sizeof(float));
        float *ref    = (float *)anima_alloc64(3u * ANIMA_H * sizeof(float));
        for (int i = 0; i < ANIMA_H; i++) silu_t[i] = opt_det(901, (size_t)i, 0.5f);
        for (int i = 0; i < 3 * ANIMA_H; i++) temb[i] = opt_det(902, (size_t)i, 0.5f);
        for (size_t i = 0u; i < (size_t)ANIMA_ADALN * ANIMA_H; i++) w1[i] = opt_det(903, i, 0.05f);
        for (size_t i = 0u; i < (size_t)(3 * ANIMA_H) * ANIMA_ADALN; i++) w2[i] = opt_det(904, i, 0.05f);
        anima_adaln_mod_precomp(silu_t, temb, w1, w2, 3 * ANIMA_H, got);
        float mid[ANIMA_ADALN];
        for (int r = 0; r < ANIMA_ADALN; r++) {
            double s = 0.0;
            for (int k = 0; k < ANIMA_H; k++) s += (double)w1[(size_t)r * ANIMA_H + (size_t)k] * (double)silu_t[k];
            mid[r] = (float)s;
        }
        for (int r = 0; r < 3 * ANIMA_H; r++) {
            double s = (double)temb[r];
            for (int k = 0; k < ANIMA_ADALN; k++) s += (double)w2[(size_t)r * ANIMA_ADALN + (size_t)k] * (double)mid[k];
            ref[r] = (float)s;
        }
        OPT_CHECK(opt_max_abs(got, ref, 3u * ANIMA_H) < 1e-4 && opt_cos(got, ref, 3u * ANIMA_H) >= 0.999999,
                  "AnimaDiT: anima_adaln_mod_precomp + 4-row NEON matvec exact parity");
        free(silu_t); free(temb); free(w1); free(w2); free(got); free(ref);
    }

    /* 7. Zero-context cross-attention detection + patchify/unpatchify parity */
    {
        TriPiAnimaDit mock_dit;
        memset(&mock_dit, 0, sizeof(mock_dit));
        mock_dit.pool = pool;
        mock_dit.use_bf16_attn = 0;
        const int ctx_len = 8;
        float *z_ctx = (float *)anima_alloc64((size_t)ctx_len * ANIMA_TX * sizeof(float));
        AnimaCrossKvCache kv;
        OPT_CHECK(anima_cross_kv_build(&mock_dit, z_ctx, z_ctx, 2, ctx_len, &kv) == 0,
                  "AnimaDiT: anima_cross_kv_build handles all-zero cond+uncond cleanly");
        OPT_CHECK(kv.b_is_zero[0] == 1 && kv.b_is_zero[1] == 1 &&
                  kv.k_cache[0][0] == NULL && kv.k_cache[0][1] == NULL,
                  "AnimaDiT: all-zero context branches marked b_is_zero=1 and skip KV alloc");
        anima_cross_kv_free(&kv);
        free(z_ctx);

        const int B = 2, lat_h = 8, lat_w = 10, h_p = 4, w_p = 5, M = h_p * w_p;
        float *lat = (float *)anima_alloc64((size_t)B * 16u * (size_t)lat_h * (size_t)lat_w * sizeof(float));
        float *pat = (float *)anima_alloc64((size_t)(B * M) * 68u * sizeof(float));
        float *proj = (float *)anima_alloc64((size_t)(B * M) * 64u * sizeof(float));
        float *vel  = (float *)anima_alloc64((size_t)B * 16u * (size_t)lat_h * (size_t)lat_w * sizeof(float));
        for (size_t i = 0u; i < (size_t)B * 16u * (size_t)lat_h * (size_t)lat_w; i++) lat[i] = opt_det(950, i, 2.0f);
        AnimaPatchifyCtx pc = { lat, pat, B, h_p, w_p, lat_h, lat_w };
        anima_pool_run(pool, anima_patchify_task, &pc);
        bool pok = true;
        for (int idx = 0; idx < B * M; idx++) {
            const float *p = pat + (size_t)idx * 68u;
            if (p[64] != 0.0f || p[65] != 0.0f || p[66] != 0.0f || p[67] != 0.0f) pok = false;
            /* Reorder [16, 2, 2] -> [2, 2, 16] to test unpatchify round-trip */
            float *o = proj + (size_t)idx * 64u;
            for (int dy = 0; dy < 2; dy++)
                for (int dx = 0; dx < 2; dx++)
                    for (int ch = 0; ch < 16; ch++)
                        o[(dy * 2 + dx) * 16 + ch] = p[ch * 4 + dy * 2 + dx];
        }
        AnimaUnpatchifyCtx uc = { proj, vel, B, h_p, w_p, lat_h, lat_w };
        anima_pool_run(pool, anima_unpatchify_task, &uc);
        OPT_CHECK(pok && opt_max_abs(lat, vel, (size_t)B * 16u * (size_t)lat_h * (size_t)lat_w) == 0.0,
                  "AnimaDiT: parallel patchify/unpatchify round-trip is bit-exact");
        free(lat); free(pat); free(proj); free(vel);
    }

    anima_pool_destroy(pool);
    printf("part_anima_dit: %d checks, %d failures\n", g_opt_checks, g_opt_fails);
    return g_opt_fails == 0 ? 0 : 1;
}

/* ============================================================================
 * PART 2: Anima Text Encoder (Persistent Pool, BFMMLA Linear, Parallel Attn)
 * ============================================================================ */
#elif defined(TEST_PART_ANIMA_TEXT)

#include "tripi_anima_text.c"

typedef struct {
    TriPiExecutor  *exec;
    const uint16_t *W;
    const uint16_t *B;
    int             M, N, K;
    const float    *X;
    const float    *ref_Y;
    int             ok;
} AtxtStressArg;

static void *atxt_stress_thread(void *arg) {
    AtxtStressArg *a = (AtxtStressArg *)arg;
    float *Y = (float *)malloc((size_t)a->M * (size_t)a->N * sizeof(float));
    void *xp = NULL;
#if ANIMA_TEXT_HAS_BFMMLA
    xp = atxt_alloc64((size_t)((a->M + 7) / 8) * 4u * (size_t)(a->K / 4) * 8u * sizeof(bfloat16_t));
#endif
    int ok = 1;
    for (int it = 0; it < 6; it++) {
        linear_f32_bf16w(a->exec, xp, Y, a->X, a->W, a->B, a->M, a->N, a->K);
        if (opt_cos(Y, a->ref_Y, (size_t)a->M * (size_t)a->N) < 0.99995) ok = 0;
    }
    a->ok = ok;
    free(xp);
    free(Y);
    return NULL;
}

int main(void) {
    TriPiExecutorConfig ecfg;
    tripi_executor_config_default(&ecfg);
    ecfg.n_threads  = 4;
    ecfg.pin_caller = false;
    TriPiExecutor *exec = tripi_executor_create(&ecfg);
    OPT_CHECK(exec != NULL, "AnimaText: create persistent TriPiExecutor");

    /* 1. BFMMLA / 4-row NEON linear_f32_bf16w + shared prepacked X across K<=2048 & K>2048 */
    {
        const int cfgs[3][3] = {
            { 1,  37,   64 },
            { 19, 128, 256 },
            { 35, 35, 2112 }, /* >2048 M-panel + N%4!=0 + M%8!=0 */
        };
        for (int ci = 0; ci < 3; ci++) {
            int M = cfgs[ci][0], N = cfgs[ci][1], K = cfgs[ci][2];
            float *X = (float *)malloc((size_t)M * (size_t)K * sizeof(float));
            uint16_t *W = (uint16_t *)malloc((size_t)N * (size_t)K * sizeof(uint16_t));
            uint16_t *B = (uint16_t *)malloc((size_t)N * sizeof(uint16_t));
            float *Y1 = (float *)malloc((size_t)M * (size_t)N * sizeof(float));
            float *Y2 = (float *)malloc((size_t)M * (size_t)N * sizeof(float));
            float *ref = (float *)malloc((size_t)M * (size_t)N * sizeof(float));
            for (size_t i = 0u; i < (size_t)M * (size_t)K; i++) X[i] = opt_det(1001u + (uint64_t)ci, i, 0.7f);
            for (size_t i = 0u; i < (size_t)N * (size_t)K; i++) W[i] = opt_f32_to_bf16(opt_det(1101u + (uint64_t)ci, i, 0.3f));
            for (int n = 0; n < N; n++) B[n] = opt_f32_to_bf16(opt_det(1201u + (uint64_t)ci, (size_t)n, 0.2f));
            for (int m = 0; m < M; m++) {
                for (int n = 0; n < N; n++) {
                    double s = (double)opt_bf16_to_f32(B[n]);
                    for (int k = 0; k < K; k++) {
                        s += (double)opt_bf16_to_f32(opt_f32_to_bf16(X[(size_t)m * (size_t)K + (size_t)k])) *
                             (double)opt_bf16_to_f32(W[(size_t)n * (size_t)K + (size_t)k]);
                    }
                    ref[(size_t)m * (size_t)N + (size_t)n] = (float)s;
                }
            }
            void *xp = NULL;
#if ANIMA_TEXT_HAS_BFMMLA
            xp = atxt_alloc64((size_t)((M + 7) / 8) * 4u * (size_t)(K / 4) * 8u * sizeof(bfloat16_t));
#endif
            linear_f32_bf16w(exec, xp, Y1, X, W, B, M, N, K);
            linear_f32_bf16w_prepacked(exec, Y2, X, xp, W, B, M, N, K);
            OPT_CHECK(opt_cos(Y1, ref, (size_t)M * (size_t)N) >= 0.99995,
                      "AnimaText: linear_f32_bf16w matches reference (cos>=0.99995)");
            OPT_CHECK(opt_max_abs(Y1, Y2, (size_t)M * (size_t)N) == 0.0,
                      "AnimaText: linear_f32_bf16w_prepacked matches linear_f32_bf16w bit-for-bit");
            free(xp); free(X); free(W); free(B); free(Y1); free(Y2); free(ref);
        }
    }

    /* 2. Exact GELU & SwiGLU parallel NEON workers */
    {
        const size_t N = 100007u;
        float *g = (float *)malloc(N * sizeof(float));
        float *u = (float *)malloc(N * sizeof(float));
        float *rg = (float *)malloc(N * sizeof(float));
        float *rs = (float *)malloc(N * sizeof(float));
        for (size_t i = 0u; i < N; i++) {
            float v = (i < 99900u) ? (-12.0f + 24.0f * (float)i / 99899.0f) : opt_det(1300, i, 40.0f);
            g[i] = v;
            u[i] = opt_det(1301, i, 1.5f);
            rg[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f));
            rs[i] = (v / (1.0f + expf(-v))) * u[i];
        }
        float *g_sw = (float *)malloc(N * sizeof(float));
        memcpy(g_sw, g, N * sizeof(float));
        AtxtActCtx ag = { g, NULL, N, 1 };
        tripi_executor_dispatch(exec, atxt_act_worker, &ag);
        OPT_CHECK(opt_max_abs(g, rg, N) < 5e-6 && opt_cos(g, rg, N) >= 0.9999999,
                  "AnimaText: parallel exact GELU matches erff (<5e-6)");

        float ext[9] = { -1e30f, -1e10f, -50.0f, -8.5f, 0.0f, 8.5f, 50.0f, 1e10f, 1e30f };
        AtxtActCtx age = { ext, NULL, 9u, 1 };
        atxt_act_worker(0, 1, &age);
        OPT_CHECK(ext[0] == 0.0f && ext[1] == 0.0f && ext[2] == 0.0f && ext[3] == 0.0f &&
                  ext[4] == 0.0f && ext[5] == 8.5f && ext[6] == 50.0f &&
                  ext[7] == 1e10f && ext[8] == 1e30f,
                  "AnimaText: exact GELU saturates extreme negative/positive inputs cleanly");

        AtxtActCtx asw = { g_sw, u, N, 0 };
        tripi_executor_dispatch(exec, atxt_act_worker, &asw);
        OPT_CHECK(opt_max_abs(g_sw, rs, N) < 5e-5 && opt_cos(g_sw, rs, N) >= 0.999999,
                  "AnimaText: parallel SwiGLU matches exact silu*up");
        free(g); free(u); free(rg); free(rs); free(g_sw);
    }

    /* 3. Parallel Qwen3 causal GQA & Adapter bidirectional cross-attention */
    {
        const int cfgs[2][6] = {
            { 73, 73, 16, 8, 128, 1 }, /* Qwen3 causal GQA */
            { 37, 73, 16, 16, 64, 0 }, /* Adapter cross-attn */
        };
        for (int ci = 0; ci < 2; ci++) {
            int Tq = cfgs[ci][0], Tk = cfgs[ci][1], nh = cfgs[ci][2];
            int nkv = cfgs[ci][3], hd = cfgs[ci][4], causal = cfgs[ci][5];
            float scale = 1.0f / sqrtf((float)hd);
            float *Q = (float *)malloc((size_t)Tq * (size_t)(nh * hd) * sizeof(float));
            float *K = (float *)malloc((size_t)Tk * (size_t)(nkv * hd) * sizeof(float));
            float *V = (float *)malloc((size_t)Tk * (size_t)(nkv * hd) * sizeof(float));
            float *O = (float *)malloc((size_t)Tq * (size_t)(nh * hd) * sizeof(float));
            float *R = (float *)malloc((size_t)Tq * (size_t)(nh * hd) * sizeof(float));
            for (size_t i = 0u; i < (size_t)Tq * (size_t)(nh * hd); i++) Q[i] = opt_det(1400u + (uint64_t)ci, i, 2.0f);
            for (size_t i = 0u; i < (size_t)Tk * (size_t)(nkv * hd); i++) {
                K[i] = opt_det(1500u + (uint64_t)ci, i, 2.0f);
                V[i] = opt_det(1600u + (uint64_t)ci, i, 1.0f);
            }
            AtxtAttnCtx ac = { Q, K, V, O, Tq, Tk, nh, nkv, hd, causal, scale };
            tripi_executor_dispatch(exec, atxt_attn_worker, &ac);
            int kv_rep = nh / nkv;
            for (int t = 0; t < Tq; t++) {
                int kend = causal ? (t + 1) : Tk;
                for (int h = 0; h < nh; h++) {
                    int kvh = h / kv_rep;
                    const float *qh = Q + (size_t)t * (size_t)(nh * hd) + (size_t)h * (size_t)hd;
                    double *sc = (double *)malloc((size_t)kend * sizeof(double));
                    double mx = -1e300;
                    for (int j = 0; j < kend; j++) {
                        const float *kh = K + (size_t)j * (size_t)(nkv * hd) + (size_t)kvh * (size_t)hd;
                        double d = 0.0;
                        for (int k = 0; k < hd; k++) d += (double)qh[k] * (double)kh[k];
                        sc[j] = d * (double)scale;
                        if (j == 0 || sc[j] > mx) mx = sc[j];
                    }
                    double ls = 0.0;
                    for (int j = 0; j < kend; j++) { sc[j] = exp(sc[j] - mx); ls += sc[j]; }
                    float *rh = R + (size_t)t * (size_t)(nh * hd) + (size_t)h * (size_t)hd;
                    for (int k = 0; k < hd; k++) {
                        double a = 0.0;
                        for (int j = 0; j < kend; j++) {
                            a += (sc[j] / ls) * (double)V[(size_t)j * (size_t)(nkv * hd) + (size_t)kvh * (size_t)hd + (size_t)k];
                        }
                        rh[k] = (float)a;
                    }
                    free(sc);
                }
            }
            OPT_CHECK(opt_cos(O, R, (size_t)Tq * (size_t)(nh * hd)) >= 0.99999 &&
                      opt_max_abs(O, R, (size_t)Tq * (size_t)(nh * hd)) < 1e-4,
                      "AnimaText: parallel tiled attention matches exact FP32 ref");
            free(Q); free(K); free(V); free(O); free(R);
        }
    }

    /* 4. Concurrent multi-thread stress test on shared persistent TriPiExecutor */
    {
        const int M = 17, N = 64, K = 128;
        float *X = (float *)malloc((size_t)M * (size_t)K * sizeof(float));
        uint16_t *W = (uint16_t *)malloc((size_t)N * (size_t)K * sizeof(uint16_t));
        float *ref = (float *)malloc((size_t)M * (size_t)N * sizeof(float));
        for (size_t i = 0u; i < (size_t)M * (size_t)K; i++) X[i] = opt_det(1701, i, 0.8f);
        for (size_t i = 0u; i < (size_t)N * (size_t)K; i++) W[i] = opt_f32_to_bf16(opt_det(1702, i, 0.3f));
        for (int m = 0; m < M; m++)
            for (int n = 0; n < N; n++) {
                double s = 0.0;
                for (int k = 0; k < K; k++)
                    s += (double)X[(size_t)m * (size_t)K + (size_t)k] * (double)opt_bf16_to_f32(W[(size_t)n * (size_t)K + (size_t)k]);
                ref[(size_t)m * (size_t)N + (size_t)n] = (float)s;
            }
        pthread_t th[4];
        AtxtStressArg args[4];
        for (int i = 0; i < 4; i++) {
            args[i].exec = exec; args[i].W = W; args[i].B = NULL;
            args[i].M = M; args[i].N = N; args[i].K = K;
            args[i].X = X; args[i].ref_Y = ref; args[i].ok = 0;
            pthread_create(&th[i], NULL, atxt_stress_thread, &args[i]);
        }
        int all_ok = 1;
        for (int i = 0; i < 4; i++) { pthread_join(th[i], NULL); if (!args[i].ok) all_ok = 0; }
        OPT_CHECK(all_ok, "AnimaText: concurrent 4-thread persistent executor stress test clean");
        free(X); free(W); free(ref);
    }

    tripi_executor_destroy(exec);
    printf("part_anima_text: %d checks, %d failures\n", g_opt_checks, g_opt_fails);
    return g_opt_fails == 0 ? 0 : 1;
}

/* ============================================================================
 * PART 3: Anima VAE (Direct-Pack 1x1/3x3 Conv2d, Parallel Mid-Attn, Upsample)
 * ============================================================================ */
#elif defined(TEST_PART_ANIMA_VAE)

#include "tripi_anima_vae.c"

static void build_avae_conv(AnimaConv2dW *c, int cout, int cin, int kh, int kw, uint64_t seed) {
    memset(c, 0, sizeof(*c));
    c->cout = cout; c->cin = cin; c->kh = kh; c->kw = kw;
    int K = cin * kh * kw;
    c->k_pad = (K + 3) & ~3;
    c->b = avae_alloc_f32_aligned((size_t)cout);
    for (int oc = 0; oc < cout; oc++) c->b[oc] = opt_det(seed + 1u, (size_t)oc, 0.2f);
    float *wf = avae_alloc_f32_aligned((size_t)cout * (size_t)K);
    for (size_t i = 0u; i < (size_t)cout * (size_t)K; i++) wf[i] = opt_det(seed, i, 0.25f);
#if AVAE_HAS_BFMMLA
    void *raw = NULL;
    if (posix_memalign(&raw, 64u, (size_t)cout * (size_t)c->k_pad * sizeof(bfloat16_t)) == 0) {
        bfloat16_t *wb = (bfloat16_t *)raw;
        memset(wb, 0, (size_t)cout * (size_t)c->k_pad * sizeof(bfloat16_t));
        for (int oc = 0; oc < cout; oc++)
            for (int k = 0; k < K; k++)
                wb[(size_t)oc * (size_t)c->k_pad + (size_t)k] = vcvth_bf16_f32(wf[(size_t)oc * (size_t)K + (size_t)k]);
        c->w_bf16 = wb;
    }
    c->w = wf; /* Keep FP32 weights for reference check */
#else
    c->w = wf;
#endif
}

static void ref_conv2d_f32(float *Y, const float *X, const float *W, const float *b,
                           int Cin, int Cout, int H, int Ww, int kh, int kw, int stride) {
    int out_H = (stride == 2) ? (H / 2) : H;
    int out_W = (stride == 2) ? (Ww / 2) : Ww;
    size_t in_HW = (size_t)H * (size_t)Ww, out_HW = (size_t)out_H * (size_t)out_W;
    int K = Cin * kh * kw;
    for (int oc = 0; oc < Cout; oc++) {
        for (int oy = 0; oy < out_H; oy++) {
            for (int ox = 0; ox < out_W; ox++) {
                double acc = b ? (double)b[oc] : 0.0;
                for (int ic = 0; ic < Cin; ic++) {
                    for (int ky = 0; ky < kh; ky++) {
                        int iy = (stride == 2) ? (oy * 2 + ky) : (oy + ky - kh / 2);
                        for (int kx = 0; kx < kw; kx++) {
                            int ix = (stride == 2) ? (ox * 2 + kx) : (ox + kx - kw / 2);
                            if ((unsigned)iy < (unsigned)H && (unsigned)ix < (unsigned)Ww) {
                                int kidx = (ic * kh + ky) * kw + kx;
                                acc += (double)W[(size_t)oc * (size_t)K + (size_t)kidx] *
                                       (double)X[(size_t)ic * in_HW + (size_t)iy * (size_t)Ww + (size_t)ix];
                            }
                        }
                    }
                }
                Y[(size_t)oc * out_HW + (size_t)oy * (size_t)out_W + (size_t)ox] = (float)acc;
            }
        }
    }
}

int main(void) {
    TriPiAnimaVae vae;
    memset(&vae, 0, sizeof(vae));
    TriPiExecutorConfig ecfg;
    tripi_executor_config_default(&ecfg);
    ecfg.n_threads = 4; ecfg.pin_caller = false;
    vae.exec = tripi_executor_create(&ecfg);
    vae.n_threads = 4;
    OPT_CHECK(vae.exec != NULL, "AnimaVAE: create executor");

    /* 1. Conv2d 1x1, 3x3 (fast-interior + border + odd W=19), C_in%4!=0 (k_pad>K), large k_pad>1536, and stride-2 */
    {
        const int cfgs[7][6] = {
            { 16, 19, 17, 19, 1, 1 }, /* 1x1 */
            { 16, 19, 17, 19, 3, 1 }, /* 3x3 fast-interior + border + odd W */
            { 192, 7, 9,  11, 3, 1 }, /* k_pad=1728 > 1536 adaptive tile_m=32 */
            { 16, 19, 18, 20, 3, 2 }, /* stride-2 ZeroPad2d((0,1,0,1)) */
            { 5,  19, 17, 19, 1, 1 }, /* C_in%4!=0 1x1: K=5, k_pad=8 */
            { 7,  19, 17, 19, 3, 1 }, /* C_in%4!=0 3x3: K=63, k_pad=64 (interior + border) */
            { 5,  19, 18, 20, 3, 2 }, /* C_in%4!=0 stride-2: K=45, k_pad=48 */
        };
        for (int ci = 0; ci < 7; ci++) {
            int cin = cfgs[ci][0], cout = cfgs[ci][1], H = cfgs[ci][2], W = cfgs[ci][3];
            int ksz = cfgs[ci][4], stride = cfgs[ci][5];
            int oH = (stride == 2) ? H / 2 : H, oW = (stride == 2) ? W / 2 : W;
            AnimaConv2dW conv;
            build_avae_conv(&conv, cout, cin, ksz, ksz, 2000u + (uint64_t)ci * 10u);
            float *X   = avae_alloc_f32_aligned((size_t)cin * (size_t)H * (size_t)W);
            float *Y   = avae_alloc_f32_aligned((size_t)cout * (size_t)oH * (size_t)oW);
            float *Ref = avae_alloc_f32_aligned((size_t)cout * (size_t)oH * (size_t)oW);
            for (size_t i = 0u; i < (size_t)cin * (size_t)H * (size_t)W; i++) X[i] = opt_det(2100u + (uint64_t)ci, i, 0.8f);
            int rc = (stride == 2) ? avae_run_conv2d_downsample2x(&vae, Y, X, &conv, H, W)
                                   : avae_run_conv2d(&vae, Y, X, &conv, H, W);
            ref_conv2d_f32(Ref, X, conv.w, conv.b, cin, cout, H, W, ksz, ksz, stride);
            double cs = opt_cos(Y, Ref, (size_t)cout * (size_t)oH * (size_t)oW);
            OPT_CHECK(rc == 0 && cs >= 0.9999,
                      "AnimaVAE: Conv2d direct-pack / adaptive-tile / k_pad>K matches FP32 ref (cos>=0.9999)");
            free(X); free(Y); free(Ref);
            free(conv.w); free(conv.b);
#if AVAE_HAS_BFMMLA
            free(conv.w_bf16);
#endif
        }
    }

    /* 2. Parallel 2D-blocked Mid-Attention (FP32 + BFMMLA on AArch64) */
    {
        const int cfgs[3][3] = {
            { 73, 64, 0 },  /* odd N > BK=64 */
            { 40, 384, 0 }, /* real VAE C=384 */
            { 37, 64, 1 },  /* spiky logits */
        };
        for (int ci = 0; ci < 3; ci++) {
            size_t N = (size_t)cfgs[ci][0]; int C = cfgs[ci][1], spiky = cfgs[ci][2];
            float scale = 1.0f / sqrtf((float)C);
            float *Q = avae_alloc_f32_aligned(N * (size_t)C);
            float *K = avae_alloc_f32_aligned(N * (size_t)C);
            float *V = avae_alloc_f32_aligned(N * (size_t)C);
            float *O = avae_alloc_f32_aligned(N * (size_t)C);
            float *R = avae_alloc_f32_aligned(N * (size_t)C);
            for (size_t i = 0u; i < N * (size_t)C; i++) {
                Q[i] = opt_det(2200u + (uint64_t)ci, i, spiky ? 3.0f : 0.7f);
                K[i] = opt_det(2300u + (uint64_t)ci, i, spiky ? 2.5f : 0.7f);
                V[i] = opt_det(2400u + (uint64_t)ci, i, 1.0f);
            }
            for (size_t i = 0u; i < N; i++) {
                double *sc = (double *)malloc(N * sizeof(double));
                double mx = -1e300;
                for (size_t j = 0u; j < N; j++) {
                    double d = 0.0;
                    for (int c = 0; c < C; c++) d += (double)Q[i * (size_t)C + (size_t)c] * (double)K[j * (size_t)C + (size_t)c];
                    sc[j] = d * (double)scale;
                    if (j == 0u || sc[j] > mx) mx = sc[j];
                }
                double ls = 0.0;
                for (size_t j = 0u; j < N; j++) { sc[j] = exp(sc[j] - mx); ls += sc[j]; }
                for (int c = 0; c < C; c++) {
                    double a = 0.0;
                    for (size_t j = 0u; j < N; j++) a += (sc[j] / ls) * (double)V[j * (size_t)C + (size_t)c];
                    R[(size_t)c * N + i] = (float)a;
                }
                free(sc);
            }
            _Atomic int attn_oom = 0;
            AvaeMidAttnCtx actx;
            memset(&actx, 0, sizeof(actx));
            actx.Q = Q; actx.K = K; actx.V = V; actx.out_chw = O; actx.C = C; actx.N = N; actx.scale = scale;
            actx.oom = &attn_oom; actx.exec = vae.exec;
            tripi_executor_dispatch(vae.exec, avae_mid_attn_f32_worker, &actx);
            OPT_CHECK(atomic_load_explicit(&attn_oom, memory_order_relaxed) == 0 &&
                      opt_cos(O, R, N * (size_t)C) >= 0.99999 && opt_max_abs(O, R, N * (size_t)C) < 1e-4,
                      "AnimaVAE: avae_mid_attn_f32_worker matches scalar FP32 ref");
#if AVAE_HAS_BFMMLA
            bfloat16_t *Kb = (bfloat16_t *)malloc(N * (size_t)C * sizeof(bfloat16_t));
            bfloat16_t *Vb = (bfloat16_t *)malloc(N * (size_t)C * sizeof(bfloat16_t));
            for (size_t i = 0u; i < N * (size_t)C; i++) { Kb[i] = vcvth_bf16_f32(K[i]); Vb[i] = vcvth_bf16_f32(V[i]); }
            actx.K_bf16 = Kb; actx.V_bf16 = Vb;
            tripi_executor_dispatch(vae.exec, avae_mid_attn_bf16_worker, &actx);
            OPT_CHECK(atomic_load_explicit(&attn_oom, memory_order_relaxed) == 0 &&
                      opt_cos(O, R, N * (size_t)C) >= 0.9999 &&
                      opt_max_abs(O, R, N * (size_t)C) < 5e-2,
                      "AnimaVAE: avae_mid_attn_bf16_worker AArch64 BFMMLA matches FP32 ref (cos>=0.9999, max<5e-2)");
            free(Kb); free(Vb);
#endif
            free(Q); free(K); free(V); free(O); free(R);
        }
    }

    /* 3. Parallel NEON Upsample 2x + Residual Add */
    {
        const int C = 19, H = 17, W = 19;
        float *src = avae_alloc_f32_aligned((size_t)C * (size_t)H * (size_t)W);
        float *dst = avae_alloc_f32_aligned((size_t)C * (size_t)(2 * H) * (size_t)(2 * W));
        for (size_t i = 0u; i < (size_t)C * (size_t)H * (size_t)W; i++) src[i] = opt_det(2500, i, 3.0f);
        avae_upsample_nearest_2x(&vae, dst, src, C, H, W);
        bool uok = true;
        for (int c = 0; c < C; c++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++) {
                    float v = src[((size_t)c * (size_t)H + (size_t)y) * (size_t)W + (size_t)x];
                    const float *dp = dst + (size_t)c * (size_t)(2 * H) * (size_t)(2 * W);
                    if (dp[(size_t)(2 * y) * (size_t)(2 * W) + (size_t)(2 * x)] != v ||
                        dp[(size_t)(2 * y) * (size_t)(2 * W) + (size_t)(2 * x + 1)] != v ||
                        dp[(size_t)(2 * y + 1) * (size_t)(2 * W) + (size_t)(2 * x)] != v ||
                        dp[(size_t)(2 * y + 1) * (size_t)(2 * W) + (size_t)(2 * x + 1)] != v) uok = false;
                }
        OPT_CHECK(uok, "AnimaVAE: avae_upsample_nearest_2x bit-exact on odd W=19");
        free(src); free(dst);
    }

    tripi_executor_destroy(vae.exec);
    printf("part_anima_vae: %d checks, %d failures\n", g_opt_checks, g_opt_fails);
    return g_opt_fails == 0 ? 0 : 1;
}

/* ============================================================================
 * PART 4: Wan 2.1 DiT + UMT5 (3-Level L2 BFMMLA, GELU-tanh, 2D SDPA, UMT5 Attn)
 * ============================================================================ */
#elif defined(TEST_PART_WAN21)

#include "tripi_wan21.c"

/* Minimal stubs for cross-module symbols not exercised in Wan21 kernel tests */
TriPiHfTokenizer *tripi_hf_tok_load(const char *p, char *e, size_t c) { (void)p; (void)e; (void)c; return NULL; }
void tripi_hf_tok_free(TriPiHfTokenizer *t) { (void)t; }
int32_t tripi_hf_tok_encode(const TriPiHfTokenizer *t, const char *s, size_t l, int32_t *o, int32_t m) {
    (void)t; (void)s; (void)l; (void)o; (void)m; return 0;
}
int32_t tripi_hf_tok_eos_id(const TriPiHfTokenizer *t) { (void)t; return 1; }
TriPiWan21Vae *tripi_wan21_vae_load(const char *p, int nt, char *e, size_t c) { (void)p; (void)nt; (void)e; (void)c; return NULL; }
void tripi_wan21_vae_free(TriPiWan21Vae *v) { (void)v; }
uint64_t tripi_wan21_vae_weight_bytes(const TriPiWan21Vae *v) { (void)v; return 0u; }
void tripi_wan21_vae_decode_opts_default(TriPiWan21VaeDecodeOpts *o) { if (o) memset(o, 0, sizeof(*o)); }
int tripi_wan21_vae_output_frames(const TriPiWan21Vae *v, int lt) { (void)v; return lt; }
TriPiVideoError tripi_wan21_vae_decode(const TriPiWan21Vae *v, const float *l, int lt, int lh, int lw,
                                       const TriPiWan21VaeDecodeOpts *o, float *rf, uint8_t *ru,
                                       char *e, size_t c) {
    (void)v; (void)l; (void)lt; (void)lh; (void)lw; (void)o; (void)rf; (void)ru; (void)e; (void)c;
    return TRIPI_VIDEO_ERR_BACKEND_FAILED;
}

int main(void) {
    TriPiExecutorConfig ecfg;
    tripi_executor_config_default(&ecfg);
    ecfg.n_threads = 4; ecfg.pin_caller = false;
    TriPiExecutor *exec = tripi_executor_create(&ecfg);
    OPT_CHECK(exec != NULL, "Wan21: create 4-thread executor");

    /* 1. Fast NEON GELU-tanh (standalone + gated) over 100,000 points */
    {
        const size_t N = 100003u;
        float *a1 = (float *)w21_alloc64(N * sizeof(float));
        float *a2 = (float *)w21_alloc64(N * sizeof(float));
        float *b  = (float *)w21_alloc64(N * sizeof(float));
        float *r1 = (float *)malloc(N * sizeof(float));
        float *r2 = (float *)malloc(N * sizeof(float));
        for (size_t i = 0u; i < N; i++) {
            float v = (i < 99900u) ? (-50.0f + 100.0f * (float)i / 99899.0f) : ((i == 99900u) ? 0.0f : opt_det(3001, i, 20.0f));
            a1[i] = v; a2[i] = v; b[i] = opt_det(3002, i, 1.5f);
            float g = w21_gelu_tanh(v);
            r1[i] = g; r2[i] = g * b[i];
        }
        run_w21_gelu_tanh(exec, a1, NULL, N);
        run_w21_gelu_tanh(exec, a2, b, N);
        OPT_CHECK(opt_max_abs(a1, r1, N) < 3e-6 && opt_cos(a1, r1, N) >= 0.9999999,
                  "Wan21: parallel NEON gelu_tanh matches exact tanhf (<3e-6)");
        OPT_CHECK(opt_max_abs(a2, r2, N) < 5e-6 && opt_cos(a2, r2, N) >= 0.9999999,
                  "Wan21: parallel NEON gated gelu_tanh matches exact (<5e-6)");
        free(a1); free(a2); free(b); free(r1); free(r2);
    }

    /* 2. Parallel LayerNorm (plain, affine, AdaLN modulated) vs FP64 ref */
    {
        const int N = 37, D = 131;
        float *x   = (float *)w21_alloc64((size_t)N * (size_t)D * sizeof(float));
        float *w   = (float *)w21_alloc64((size_t)D * sizeof(float));
        float *b   = (float *)w21_alloc64((size_t)D * sizeof(float));
        float *sc  = (float *)w21_alloc64((size_t)D * sizeof(float));
        float *sh  = (float *)w21_alloc64((size_t)D * sizeof(float));
        float *got = (float *)w21_alloc64((size_t)N * (size_t)D * sizeof(float));
        float *ref = (float *)w21_alloc64((size_t)N * (size_t)D * sizeof(float));
        for (size_t i = 0u; i < (size_t)N * (size_t)D; i++) x[i] = opt_det(3100, i, 5.0f) + 2.0f;
        for (int d = 0; d < D; d++) {
            w[d] = 1.0f + opt_det(3101, (size_t)d, 0.3f); b[d] = opt_det(3102, (size_t)d, 0.3f);
            sc[d] = opt_det(3103, (size_t)d, 0.4f); sh[d] = opt_det(3104, (size_t)d, 0.4f);
        }
        run_w21_layernorm_rows(exec, got, x, w, b, sc, sh, N, D, 1e-6f);
        for (int n = 0; n < N; n++) {
            double mean = 0.0, var = 0.0;
            for (int d = 0; d < D; d++) mean += (double)x[(size_t)n * (size_t)D + (size_t)d];
            mean /= (double)D;
            for (int d = 0; d < D; d++) { double t = (double)x[(size_t)n * (size_t)D + (size_t)d] - mean; var += t * t; }
            double inv = 1.0 / sqrt(var / (double)D + 1e-6);
            for (int d = 0; d < D; d++) {
                double xn = ((double)x[(size_t)n * (size_t)D + (size_t)d] - mean) * inv * (double)w[d] + (double)b[d];
                ref[(size_t)n * (size_t)D + (size_t)d] = (float)(xn * (1.0 + (double)sc[d]) + (double)sh[d]);
            }
        }
        OPT_CHECK(opt_max_abs(got, ref, (size_t)N * (size_t)D) < 1e-5,
                  "Wan21: parallel NEON AdaLN LayerNorm matches FP64 ref (<1e-5)");
        free(x); free(w); free(b); free(sc); free(sh); free(got); free(ref);
    }

    /* 3. BF16 Linear: single-pass W-outer 8x8 (K<=2048 or M<=8) + 3-level L1D/L2 8x8 (K>2048 & M>8)
     *    + bf16_linear_load_w allow_borrow=true zero-copy BF16 shard borrowing */
    {
        const int cfgs[6][3] = {
            { 19, 35, 259  }, /* K<=2048, M>8, odd K padding, N%4!=0, M%8!=0 */
            { 73, 37, 259  }, /* K<=2048, M>64, single-pass W-outer 8x8 BFMMLA */
            { 7,  37, 4100 }, /* K>2048, M<=8, single-pass W-outer 8x8 BFMMLA */
            { 19, 37, 4100 }, /* K>2048, M>8 (UMT5-style multi-block), 3-level L1D/L2 8x8 BFMMLA */
            { 35, 37, 4100 }, /* K>2048, M>8, N%8=5 tail */
            { 73, 35, 8960 }, /* K>2048 & M>64: real Wan21 FF-down K=8960 3-level L1D/L2 8x8 BFMMLA + zero-copy load! */
        };
        for (int ci = 0; ci < 6; ci++) {
            int M = cfgs[ci][0], N = cfgs[ci][1], K = cfgs[ci][2];
            int k_pad = (K + 3) & ~3;
            WanBf16Linear lin;
            memset(&lin, 0, sizeof(lin));
            uint16_t *w_backing = (uint16_t *)w21_alloc64((size_t)N * (size_t)k_pad * sizeof(uint16_t));
            for (int n = 0; n < N; n++) {
                for (int k = 0; k < K; k++) {
                    w_backing[(size_t)n * (size_t)k_pad + (size_t)k] =
                        opt_f32_to_bf16(opt_det(3300u + (uint64_t)ci, (size_t)n * (size_t)K + (size_t)k, 0.2f));
                }
            }
            uint16_t expected_w0 = w_backing[0];
            uint16_t expected_wlast = w_backing[(size_t)N * (size_t)k_pad - 1u];
            if (ci == 5) {
                /* Exercise real bf16_linear_load_w(..., allow_borrow=true, &keep_shard, ...) on TRIPI_ST_BF16 */
                TriPiStTensor synth;
                memset(&synth, 0, sizeof(synth));
                synth.name    = (char *)"synthetic.ff_2.weight";
                synth.dtype   = TRIPI_ST_BF16;
                synth.ndims   = 2;
                synth.dims[0] = (uint64_t)N;
                synth.dims[1] = (uint64_t)K;
                synth.n_elems = (uint64_t)N * (uint64_t)K;
                synth.nbytes  = (uint64_t)N * (uint64_t)K * sizeof(uint16_t);
                synth.ptr     = (const uint8_t *)w_backing;
                bool keep_shard = false;
                uint64_t bytes_acc = 0u;
                char lerr[128] = {0};
                int lrc = bf16_linear_load_w(exec, &lin, &synth, N, K, true, &keep_shard,
                                             &bytes_acc, lerr, sizeof(lerr));
                OPT_CHECK(lrc == 0 && lin.w_borrowed && keep_shard && lin.w_bf16 == w_backing &&
                          bytes_acc == synth.nbytes,
                          "Wan21: bf16_linear_load_w(allow_borrow=true) borrows aligned TRIPI_ST_BF16 zero-copy");
            } else {
                lin.out_dim = N; lin.in_dim = K; lin.k_pad = k_pad;
                lin.w_bf16 = w_backing;
                lin.w_borrowed = false;
            }
            lin.b_f32  = (float *)w21_alloc64((size_t)N * sizeof(float));
            float *X   = (float *)w21_alloc64((size_t)M * (size_t)K * sizeof(float));
            float *Y1  = (float *)w21_alloc64((size_t)M * (size_t)N * sizeof(float));
            float *Y2  = (float *)w21_alloc64((size_t)M * (size_t)N * sizeof(float));
            float *Ref = (float *)w21_alloc64((size_t)M * (size_t)N * sizeof(float));
            for (int n = 0; n < N; n++) {
                lin.b_f32[n] = opt_det(3200u + (uint64_t)ci, (size_t)n, 0.3f);
            }
            for (size_t i = 0u; i < (size_t)M * (size_t)K; i++) X[i] = opt_det(3400u + (uint64_t)ci, i, 0.6f);
            for (int m = 0; m < M; m++) {
                for (int n = 0; n < N; n++) {
                    double s = (double)lin.b_f32[n];
                    for (int k = 0; k < K; k++) {
                        s += (double)opt_bf16_to_f32(opt_f32_to_bf16(X[(size_t)m * (size_t)K + (size_t)k])) *
                             (double)opt_bf16_to_f32(w_backing[(size_t)n * (size_t)k_pad + (size_t)k]);
                    }
                    Ref[(size_t)m * (size_t)N + (size_t)n] = (float)s;
                }
            }
            void *xp = NULL;
#if WAN21_HAS_BFMMLA
            xp = w21_alloc64_uninit(w21_x_pack_bytes(M, K));
#endif
            run_bf16_linear_ws(exec, &lin, X, M, Y1, N, xp, false);
            run_bf16_linear_ws(exec, &lin, X, M, Y2, N, xp, true);
            double cs = opt_cos(Y1, Ref, (size_t)M * (size_t)N);
            OPT_CHECK(cs >= 0.99995, "Wan21: BF16 linear (W-outer 8x8 + K=8960 M=73 3-level L1D/L2) matches ref");
            OPT_CHECK(opt_max_abs(Y1, Y2, (size_t)M * (size_t)N) == 0.0,
                      "Wan21: x_already_packed reuse is bit-identical");
            free(xp);
            bf16_linear_free(&lin);
            if (ci == 5) {
                /* Must still be readable with original values after bf16_linear_free when w_borrowed=true! */
                OPT_CHECK(w_backing[0] == expected_w0 &&
                          w_backing[(size_t)N * (size_t)k_pad - 1u] == expected_wlast &&
                          lin.w_bf16 == NULL && !lin.w_borrowed,
                          "Wan21: bf16_linear_free preserves borrowed weight buffer intact");
                free(w_backing);
            }
            free(X); free(Y1); free(Y2); free(Ref);
        }
    }

    /* 4. Head-major 2D-blocked SDPA across hd=128, odd hd=13, large hd=160, spiky logits */
    {
        const int cfgs[4][5] = {
            { 37, 73, 4, 128, 0 }, /* Real hd=128 cross-attn */
            { 19, 29, 3, 13,  0 }, /* Odd hd=13 non-multiple of 4/8 */
            { 11, 71, 2, 160, 0 }, /* hd=160 > 128 heap fallback */
            { 23, 75, 4, 128, 1 }, /* Spiky logits */
        };
        for (int ci = 0; ci < 4; ci++) {
            int Nq = cfgs[ci][0], Nk = cfgs[ci][1], nh = cfgs[ci][2], hd = cfgs[ci][3], spiky = cfgs[ci][4];
            int dim = nh * hd;
            float scale = 1.0f / sqrtf((float)hd);
            float *Q    = (float *)w21_alloc64((size_t)Nq * (size_t)dim * sizeof(float));
            float *K    = (float *)w21_alloc64((size_t)Nk * (size_t)dim * sizeof(float));
            float *V    = (float *)w21_alloc64((size_t)Nk * (size_t)dim * sizeof(float));
            float *K_hm = (float *)w21_alloc64((size_t)Nk * (size_t)dim * sizeof(float));
            float *V_hm = (float *)w21_alloc64((size_t)Nk * (size_t)dim * sizeof(float));
            float *O    = (float *)w21_alloc64((size_t)Nq * (size_t)dim * sizeof(float));
            float *Ref  = (float *)w21_alloc64((size_t)Nq * (size_t)dim * sizeof(float));
            for (size_t i = 0u; i < (size_t)Nq * (size_t)dim; i++) Q[i] = opt_det(3500u + (uint64_t)ci, i, spiky ? 3.5f : 0.8f);
            for (size_t i = 0u; i < (size_t)Nk * (size_t)dim; i++) {
                K[i] = opt_det(3600u + (uint64_t)ci, i, spiky ? 2.5f : 0.8f);
                V[i] = opt_det(3700u + (uint64_t)ci, i, 1.0f);
            }
            run_w21_kv_transpose_hm(exec, K, V, K_hm, V_hm, Nk, nh, hd);
            OPT_CHECK(run_wan_sdpa_hm(exec, Q, K_hm, V_hm, O, Nq, Nk, nh, hd) == 0,
                      "Wan21: run_wan_sdpa_hm returns 0");
            for (int h = 0; h < nh; h++) {
                for (int i = 0; i < Nq; i++) {
                    const float *qi = Q + (size_t)i * (size_t)dim + (size_t)h * (size_t)hd;
                    double *sc = (double *)malloc((size_t)Nk * sizeof(double));
                    double mx = -1e300;
                    for (int j = 0; j < Nk; j++) {
                        const float *kj = K + (size_t)j * (size_t)dim + (size_t)h * (size_t)hd;
                        double d = 0.0;
                        for (int k = 0; k < hd; k++) d += (double)qi[k] * (double)kj[k];
                        sc[j] = d * (double)scale;
                        if (j == 0 || sc[j] > mx) mx = sc[j];
                    }
                    double ls = 0.0;
                    for (int j = 0; j < Nk; j++) { sc[j] = exp(sc[j] - mx); ls += sc[j]; }
                    float *ro = Ref + (size_t)i * (size_t)dim + (size_t)h * (size_t)hd;
                    for (int k = 0; k < hd; k++) {
                        double a = 0.0;
                        for (int j = 0; j < Nk; j++) a += (sc[j] / ls) * (double)V[(size_t)j * (size_t)dim + (size_t)h * (size_t)hd + (size_t)k];
                        ro[k] = (float)a;
                    }
                    free(sc);
                }
            }
            OPT_CHECK(opt_cos(O, Ref, (size_t)Nq * (size_t)dim) >= 0.99999 &&
                      opt_max_abs(O, Ref, (size_t)Nq * (size_t)dim) < 1e-4,
                      "Wan21: 2D-blocked head-major SDPA matches exact FP32 ref");
            free(Q); free(K); free(V); free(K_hm); free(V_hm); free(O); free(Ref);
        }
    }

    /* 5. Parallel UMT5 Attention (unscaled + relative_attention_bias, seq>64, dkv=64 & 144) */
    {
        const int dkvs[2] = { 64, 144 };
        for (int ci = 0; ci < 2; ci++) {
            int seq = 73, nh = 4, dkv = dkvs[ci], inner = nh * dkv, nbkt = 32;
            float *Q  = (float *)w21_alloc64((size_t)seq * (size_t)inner * sizeof(float));
            float *K  = (float *)w21_alloc64((size_t)seq * (size_t)inner * sizeof(float));
            float *V  = (float *)w21_alloc64((size_t)seq * (size_t)inner * sizeof(float));
            float *rb = (float *)w21_alloc64((size_t)nbkt * (size_t)nh * sizeof(float));
            int   *bkt = (int *)malloc((size_t)seq * (size_t)seq * sizeof(int));
            float *O   = (float *)w21_alloc64((size_t)seq * (size_t)inner * sizeof(float));
            float *Ref = (float *)w21_alloc64((size_t)seq * (size_t)inner * sizeof(float));
            for (size_t i = 0u; i < (size_t)seq * (size_t)inner; i++) {
                Q[i] = opt_det(3800u + (uint64_t)ci, i, 0.25f);
                K[i] = opt_det(3900u + (uint64_t)ci, i, 0.25f);
                V[i] = opt_det(4000u + (uint64_t)ci, i, 1.0f);
            }
            for (int i = 0; i < nbkt * nh; i++) rb[i] = opt_det(4100u + (uint64_t)ci, (size_t)i, 0.5f);
            for (int i = 0; i < seq; i++)
                for (int j = 0; j < seq; j++)
                    bkt[i * seq + j] = umt5_rel_pos_bucket(j - i, nbkt, 128);
            _Atomic int attn_oom = 0;
            W21Umt5AttnCtx ac = { Q, K, V, rb, bkt, O, seq, nh, dkv, inner, &attn_oom, exec };
            tripi_executor_dispatch(exec, w21_umt5_attn_task, &ac);
            OPT_CHECK(atomic_load_explicit(&attn_oom, memory_order_relaxed) == 0,
                      "Wan21: w21_umt5_attn_task oom flag stays 0");
            for (int h = 0; h < nh; h++) {
                for (int i = 0; i < seq; i++) {
                    const float *qi = Q + (size_t)i * (size_t)inner + (size_t)h * (size_t)dkv;
                    double *sc = (double *)malloc((size_t)seq * sizeof(double));
                    double mx = -1e300;
                    for (int j = 0; j < seq; j++) {
                        const float *kj = K + (size_t)j * (size_t)inner + (size_t)h * (size_t)dkv;
                        double d = 0.0;
                        for (int k = 0; k < dkv; k++) d += (double)qi[k] * (double)kj[k];
                        d += (double)rb[(size_t)bkt[i * seq + j] * (size_t)nh + (size_t)h];
                        sc[j] = d;
                        if (j == 0 || sc[j] > mx) mx = sc[j];
                    }
                    double ls = 0.0;
                    for (int j = 0; j < seq; j++) { sc[j] = exp(sc[j] - mx); ls += sc[j]; }
                    float *ro = Ref + (size_t)i * (size_t)inner + (size_t)h * (size_t)dkv;
                    for (int k = 0; k < dkv; k++) {
                        double a = 0.0;
                        for (int j = 0; j < seq; j++) a += (sc[j] / ls) * (double)V[(size_t)j * (size_t)inner + (size_t)h * (size_t)dkv + (size_t)k];
                        ro[k] = (float)a;
                    }
                    free(sc);
                }
            }
            OPT_CHECK(opt_cos(O, Ref, (size_t)seq * (size_t)inner) >= 0.99999 &&
                      opt_max_abs(O, Ref, (size_t)seq * (size_t)inner) < 1e-4,
                      "Wan21: parallel tiled UMT5 attention matches exact FP32 ref");
            free(Q); free(K); free(V); free(rb); free(bkt); free(O); free(Ref);
        }
    }

    /* 6. Timestep sinusoidal odd freq_dim tail zeroing */
    {
        float ts[17];
        for (int i = 0; i < 17; i++) ts[i] = -777.0f;
        wan_timestep_sinusoidal(500.0f, 17, ts);
        OPT_CHECK(ts[16] == 0.0f && isfinite(ts[0]) && isfinite(ts[15]),
                  "Wan21: wan_timestep_sinusoidal zeroes trailing odd freq_dim element");
    }

    tripi_executor_destroy(exec);
    printf("part_wan21: %d checks, %d failures\n", g_opt_checks, g_opt_fails);
    return g_opt_fails == 0 ? 0 : 1;
}

/* ============================================================================
 * PART 5: Wan 2.1 Causal 3D VAE (Fused 3-Slice Conv3d, Slot Reuse, Mid-Attn)
 * ============================================================================ */
#elif defined(TEST_PART_WAN21_VAE)

#include "tripi_wan21_vae.c"

static void build_wvae_conv3d(WanConv3dW *c, int cout, int cin, int kt, int kh, int kw, uint64_t seed) {
    memset(c, 0, sizeof(*c));
    c->cout = cout; c->cin = cin; c->kt = kt; c->kh = kh; c->kw = kw;
    int K = cin * kh * kw;
    int k_pad = (K + 3) & ~3;
    c->b = wvae_alloc_f32((size_t)cout);
    for (int oc = 0; oc < cout; oc++) c->b[oc] = opt_det(seed + 1u, (size_t)oc, 0.2f);
    for (int dt = 0; dt < kt; dt++) {
        WanConv2dSlice *sl = &c->t_slice[dt];
        sl->cout = cout; sl->cin = cin; sl->kh = kh; sl->kw = kw; sl->k_pad = k_pad;
        float *wf = wvae_alloc_f32((size_t)cout * (size_t)K);
        for (size_t i = 0u; i < (size_t)cout * (size_t)K; i++) {
            wf[i] = opt_det(seed + (uint64_t)(dt + 2) * 100u, i, 0.2f);
        }
        sl->w = wf;
#if WAN_VAE_HAS_BFMMLA
        void *raw = NULL;
        if (posix_memalign(&raw, 64u, (size_t)cout * (size_t)k_pad * sizeof(bfloat16_t)) == 0) {
            bfloat16_t *wb = (bfloat16_t *)raw;
            memset(wb, 0, (size_t)cout * (size_t)k_pad * sizeof(bfloat16_t));
            for (int oc = 0; oc < cout; oc++)
                for (int k = 0; k < K; k++)
                    wb[(size_t)oc * (size_t)k_pad + (size_t)k] = vcvth_bf16_f32(wf[(size_t)oc * (size_t)K + (size_t)k]);
            sl->w_bf16 = wb;
        }
#endif
    }
}

static void ref_causal_conv3d_f32(float *out, const float *x, const WanConv3dW *conv,
                                  int T, int H, int W) {
    size_t HW = (size_t)H * (size_t)W;
    size_t in_fr = (size_t)conv->cin * HW, out_fr = (size_t)conv->cout * HW;
    int K = conv->cin * conv->kh * conv->kw;
    for (int t = 0; t < T; t++) {
        float *yt = out + (size_t)t * out_fr;
        for (int oc = 0; oc < conv->cout; oc++) {
            for (int y = 0; y < H; y++) {
                for (int x0 = 0; x0 < W; x0++) {
                    double acc = (double)conv->b[oc];
                    for (int dt = 0; dt < conv->kt; dt++) {
                        int st = t + dt - (conv->kt - 1);
                        if (st < 0) continue;
                        const float *xs = x + (size_t)st * in_fr;
                        const float *ws = conv->t_slice[dt].w + (size_t)oc * (size_t)K;
                        for (int ic = 0; ic < conv->cin; ic++) {
                            for (int ky = 0; ky < conv->kh; ky++) {
                                int iy = y + ky - conv->kh / 2;
                                for (int kx = 0; kx < conv->kw; kx++) {
                                    int ix = x0 + kx - conv->kw / 2;
                                    if ((unsigned)iy < (unsigned)H && (unsigned)ix < (unsigned)W) {
                                        int kidx = (ic * conv->kh + ky) * conv->kw + kx;
                                        acc += (double)ws[kidx] * (double)xs[(size_t)ic * HW + (size_t)iy * (size_t)W + (size_t)ix];
                                    }
                                }
                            }
                        }
                    }
                    yt[(size_t)oc * HW + (size_t)y * (size_t)W + (size_t)x0] = (float)acc;
                }
            }
        }
    }
}

int main(void) {
    TriPiExecutorConfig ecfg;
    tripi_executor_config_default(&ecfg);
    ecfg.n_threads = 4; ecfg.pin_caller = false;
    TriPiExecutor *exec = tripi_executor_create(&ecfg);
    OPT_CHECK(exec != NULL, "Wan21VAE: create 4-thread executor");

    /* 1. Fused Causal Conv3d (1/2/3 slices, 3x3x3 + 3x1x1 + 1x3x3 + C_in%4!=0 k_pad>K + large k_pad>1536)
     *    + chunked WanFeatCache slot reuse (T=1,1,1,2,1 testing memmove overlap!) */
    {
        const int cfgs[6][6] = {
            { 16, 19, 3, 3, 17, 19 }, /* 3x3x3 odd W=19, Cout%4!=0, 1/2/3 slices */
            { 16, 32, 3, 1, 13, 15 }, /* 3x1x1 time_conv */
            { 16, 19, 1, 3, 17, 19 }, /* 1x3x3 upsample_conv */
            { 192, 7, 3, 3, 7,  9  }, /* k_pad=1728 > 1536 adaptive tile_m=32 */
            { 7,  19, 3, 3, 17, 19 }, /* C_in%4!=0 3x3x3: K=63, k_pad=64 */
            { 5,  19, 3, 1, 13, 15 }, /* C_in%4!=0 3x1x1: K=5, k_pad=8 */
        };
        for (int ci = 0; ci < 6; ci++) {
            int cin = cfgs[ci][0], cout = cfgs[ci][1], kt = cfgs[ci][2];
            int ksp = cfgs[ci][3], H = cfgs[ci][4], W = cfgs[ci][5];
            int T = (ci == 3) ? 3 : 6;
            WanConv3dW conv;
            build_wvae_conv3d(&conv, cout, cin, kt, ksp, ksp, 5000u + (uint64_t)ci * 1000u);
            size_t HW = (size_t)H * (size_t)W;
            float *X    = wvae_alloc_f32((size_t)T * (size_t)cin * HW);
            float *Y    = wvae_alloc_f32((size_t)T * (size_t)cout * HW);
            float *Ychk = wvae_alloc_f32((size_t)T * (size_t)cout * HW);
            float *Ref  = wvae_alloc_f32((size_t)T * (size_t)cout * HW);
            for (size_t i = 0u; i < (size_t)T * (size_t)cin * HW; i++) X[i] = opt_det(5500u + (uint64_t)ci, i, 0.7f);

            OPT_CHECK(run_causal_conv3d(exec, Y, X, &conv, T, H, W, NULL) == 0,
                      "Wan21VAE: fused run_causal_conv3d full clip succeeds");
            ref_causal_conv3d_f32(Ref, X, &conv, T, H, W);
            OPT_CHECK(opt_cos(Y, Ref, (size_t)T * (size_t)cout * HW) >= 0.9999,
                      "Wan21VAE: fused run_causal_conv3d matches exact FP32 ref (cos>=0.9999)");

            if (kt == 3 && T == 6) {
                /* Chunk sequence: 1, 1, 1, 2, 1 (exercises 1->2 alloc, 2->2 memmove reuse, T=2 reuse, 2->2 reuse) */
                const int chunks[5] = { 1, 1, 1, 2, 1 };
                WanFeatCache fc;
                OPT_CHECK(feat_cache_init(&fc, 1) == 0, "Wan21VAE: init feat_cache");
                int t_off = 0;
                const float *slot_ptr_after_2 = NULL;
                bool ptr_reused = true;
                for (int k = 0; k < 5; k++) {
                    fc.cursor = 0;
                    OPT_CHECK(run_causal_conv3d(exec,
                                                Ychk + (size_t)t_off * (size_t)cout * HW,
                                                X    + (size_t)t_off * (size_t)cin  * HW,
                                                &conv, chunks[k], H, W, &fc) == 0,
                              "Wan21VAE: chunked fused conv3d succeeds");
                    if (k == 1) slot_ptr_after_2 = fc.slots[0].data;
                    if (k >= 2 && fc.slots[0].data != slot_ptr_after_2) ptr_reused = false;
                    t_off += chunks[k];
                }
                OPT_CHECK(ptr_reused, "Wan21VAE: feat_slot_update reuses buffer in place without realloc");
                OPT_CHECK(opt_max_abs(Y, Ychk, (size_t)T * (size_t)cout * HW) < 1e-5,
                          "Wan21VAE: chunked fused conv3d with slot reuse matches full clip (<1e-5)");
                feat_cache_free(&fc);
            }
            free(X); free(Y); free(Ychk); free(Ref); conv3d_free(&conv);
        }

        /* Shape-change guard in feat_slot_update: growing H/W on T=1 must reset cache without over-read */
        {
            WanFeatCache fc;
            OPT_CHECK(feat_cache_init(&fc, 1) == 0, "Wan21VAE: init feat_cache for shape-change guard");
            float *small_x = wvae_alloc_f32(2u * 4u * 4u * 4u);
            float *large_x = wvae_alloc_f32(1u * 4u * 8u * 8u);
            for (size_t i = 0u; i < 2u * 4u * 4u * 4u; i++) small_x[i] = opt_det(6050, i, 1.0f);
            for (size_t i = 0u; i < 1u * 4u * 8u * 8u; i++) large_x[i] = opt_det(6060, i, 1.0f);
            OPT_CHECK(feat_slot_update(&fc.slots[0], small_x, 2, 4, 4, 4) == 0 &&
                      fc.slots[0].n_frames == 2,
                      "Wan21VAE: feat_slot_update caches initial 4x4 frames");
            OPT_CHECK(feat_slot_update(&fc.slots[0], large_x, 1, 4, 8, 8) == 0 &&
                      fc.slots[0].n_frames == 1 && fc.slots[0].H == 8 && fc.slots[0].W == 8 &&
                      memcmp(fc.slots[0].data, large_x, 4u * 8u * 8u * sizeof(float)) == 0,
                      "Wan21VAE: feat_slot_update safely resets on spatial shape change without over-read");
            feat_cache_free(&fc);
            free(small_x); free(large_x);
        }
    }

    /* 2. Parallel 2D-blocked Mid-Attention (FP32 + BFMMLA on AArch64, odd C=37, real C=384, spiky) */
    {
        const int cfgs[4][3] = {
            { 73, 64,  0 },
            { 40, 384, 0 },
            { 35, 37,  0 }, /* odd C non-multiple of 4 */
            { 37, 64,  1 }, /* spiky */
        };
        for (int ci = 0; ci < 4; ci++) {
            size_t N = (size_t)cfgs[ci][0]; int C = cfgs[ci][1], spiky = cfgs[ci][2];
            float scale = 1.0f / sqrtf((float)C);
            float *Q = wvae_alloc_f32(N * (size_t)C);
            float *K = wvae_alloc_f32(N * (size_t)C);
            float *V = wvae_alloc_f32(N * (size_t)C);
            float *O = wvae_alloc_f32(N * (size_t)C);
            float *R = wvae_alloc_f32(N * (size_t)C);
            for (size_t i = 0u; i < N * (size_t)C; i++) {
                Q[i] = opt_det(6100u + (uint64_t)ci, i, spiky ? 3.0f : 0.7f);
                K[i] = opt_det(6200u + (uint64_t)ci, i, spiky ? 2.5f : 0.7f);
                V[i] = opt_det(6300u + (uint64_t)ci, i, 1.0f);
            }
            for (size_t i = 0u; i < N; i++) {
                double *sc = (double *)malloc(N * sizeof(double));
                double mx = -1e300;
                for (size_t j = 0u; j < N; j++) {
                    double d = 0.0;
                    for (int c = 0; c < C; c++) d += (double)Q[i * (size_t)C + (size_t)c] * (double)K[j * (size_t)C + (size_t)c];
                    sc[j] = d * (double)scale;
                    if (j == 0u || sc[j] > mx) mx = sc[j];
                }
                double ls = 0.0;
                for (size_t j = 0u; j < N; j++) { sc[j] = exp(sc[j] - mx); ls += sc[j]; }
                for (int c = 0; c < C; c++) {
                    double a = 0.0;
                    for (size_t j = 0u; j < N; j++) a += (sc[j] / ls) * (double)V[j * (size_t)C + (size_t)c];
                    R[(size_t)c * N + i] = (float)a;
                }
                free(sc);
            }
            _Atomic int attn_oom = 0;
            WvaeMidAttnCtx actx = { Q, K, V, O, C, N, scale, &attn_oom, exec };
            tripi_executor_dispatch(exec, wvae_mid_attn_f32_task, &actx);
            OPT_CHECK(atomic_load_explicit(&attn_oom, memory_order_relaxed) == 0 &&
                      opt_cos(O, R, N * (size_t)C) >= 0.99999 && opt_max_abs(O, R, N * (size_t)C) < 1e-4,
                      "Wan21VAE: wvae_mid_attn_f32_task matches exact FP32 ref");
            if (ci == 1) {
                /* Verify exact BQ=16 ranged FP32 fallback (used on BF16 worker OOM) on N=40: [0,16), [16,32), [32,40) */
                memset(O, 0, N * (size_t)C * sizeof(float));
                wvae_mid_attn_f32_range(&actx, 0u, 16u);
                wvae_mid_attn_f32_range(&actx, 16u, 32u);
                wvae_mid_attn_f32_range(&actx, 32u, N);
                OPT_CHECK(atomic_load_explicit(&attn_oom, memory_order_relaxed) == 0 &&
                          opt_cos(O, R, N * (size_t)C) >= 0.99999 && opt_max_abs(O, R, N * (size_t)C) < 1e-4,
                          "Wan21VAE: wvae_mid_attn_f32_range BQ=16 fallback ranges match exact FP32 ref");
            }
#if WAN_VAE_HAS_BFMMLA
            tripi_executor_dispatch(exec, wvae_mid_attn_bf16_task, &actx);
            OPT_CHECK(atomic_load_explicit(&attn_oom, memory_order_relaxed) == 0 &&
                      opt_cos(O, R, N * (size_t)C) >= 0.9999 &&
                      opt_max_abs(O, R, N * (size_t)C) < 5e-2,
                      "Wan21VAE: wvae_mid_attn_bf16_task AArch64 BFMMLA matches exact FP32 ref (cos>=0.9999, max<5e-2)");
#endif
            free(Q); free(K); free(V); free(O); free(R);
        }
    }

    /* 3. Parallel NEON Upsample 2x + Residual Add */
    {
        const int C = 19, H = 17, W = 19;
        float *src = wvae_alloc_f32((size_t)C * (size_t)H * (size_t)W);
        float *dst = wvae_alloc_f32((size_t)C * (size_t)(2 * H) * (size_t)(2 * W));
        for (size_t i = 0u; i < (size_t)C * (size_t)H * (size_t)W; i++) src[i] = opt_det(6400, i, 2.0f);
        upsample_nearest_2x_frame(exec, dst, src, C, H, W);
        bool uok = true;
        for (int c = 0; c < C; c++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++) {
                    float v = src[((size_t)c * (size_t)H + (size_t)y) * (size_t)W + (size_t)x];
                    const float *dp = dst + (size_t)c * (size_t)(2 * H) * (size_t)(2 * W);
                    if (dp[(size_t)(2 * y) * (size_t)(2 * W) + (size_t)(2 * x)] != v ||
                        dp[(size_t)(2 * y) * (size_t)(2 * W) + (size_t)(2 * x + 1)] != v ||
                        dp[(size_t)(2 * y + 1) * (size_t)(2 * W) + (size_t)(2 * x)] != v ||
                        dp[(size_t)(2 * y + 1) * (size_t)(2 * W) + (size_t)(2 * x + 1)] != v) uok = false;
                }
        OPT_CHECK(uok, "Wan21VAE: parallel NEON upsample_nearest_2x_frame bit-exact");
        free(src); free(dst);
    }

    tripi_executor_destroy(exec);
    printf("part_wan21_vae: %d checks, %d failures\n", g_opt_checks, g_opt_fails);
    return g_opt_fails == 0 ? 0 : 1;
}

/* ============================================================================
 * PART 6: Anima NPU O(1) Graph LUT, submit_async_ex & wait_ex Partial Bounds
 * ============================================================================ */
#elif defined(TEST_PART_ANIMA_NPU)

#include "tripi_npu.c"

int main(void) {
    TriPiNpuAnima npu;
    memset(&npu, 0, sizeof(npu));
    tripi_npu_dev_init(&npu.dev, NULL);
    pthread_mutex_init(&npu.mu, NULL);
    pthread_cond_init(&npu.cv_go, NULL);
    pthread_cond_init(&npu.cv_done, NULL);

    npu.hdr.nl = 4;
    npu.hdr.n_tiles = 2;
    npu.hdr.tiles[0] = 32;
    npu.hdr.tiles[1] = 64;
    npu.hdr.bid_x_in = 0;
    npu.hdr.bid_y_out = 1;
    for (int s = 0; s < 4; s++) {
        npu.hdr.k_dim[s] = 16;
        npu.hdr.n_npu[s] = 16;
    }
    npu.info.max_tile = 64;
    npu.info.n_tiles = 2;
    npu.info.tiles[0] = 32;
    npu.info.tiles[1] = 64;

    /* Populate graphs for 2 slots x 6 mats x 2 tiles = 24 graphs */
    TriPiAnimaGraphDesc graphs[24];
    memset(graphs, 0, sizeof(graphs));
    int gi = 0;
    for (int sl = 0; sl < 2; sl++) {
        for (int mat = 0; mat < TRIPI_ANIMA_MAT_COUNT; mat++) {
            for (int ti = 0; ti < 2; ti++) {
                graphs[gi].par       = sl;
                graphs[gi].mat_idx   = mat;
                graphs[gi].tile_m    = npu.hdr.tiles[ti];
                graphs[gi].job_first = (uint32_t)gi;
                graphs[gi].n_jobs    = 1u;
                gi++;
            }
        }
    }
    npu.graphs = graphs;
    npu.n_graphs = 24;

    /* 1. Build O(1) LUT via real anima_build_graph_lut() and verify exact entries */
    anima_build_graph_lut(&npu);
    OPT_CHECK(npu.graph_lut_ready, "AnimaNPU: anima_build_graph_lut marks LUT ready");

    bool lut_exact = true;
    for (int sl = 0; sl < 2; sl++) {
        for (int mat = 0; mat < TRIPI_ANIMA_MAT_COUNT; mat++) {
            for (int ti = 0; ti < 2; ti++) {
                int32_t idx = npu.graph_lut[sl][mat][ti];
                if (idx < 0 || (uint32_t)idx >= npu.n_graphs ||
                    graphs[idx].par != sl || graphs[idx].mat_idx != mat ||
                    graphs[idx].tile_m != npu.hdr.tiles[ti]) {
                    lut_exact = false;
                }
            }
            for (int ti = 2; ti < TRIPI_NPU_ANIMA_MAX_TILES; ti++) {
                if (npu.graph_lut[sl][mat][ti] != -1) lut_exact = false;
            }
        }
    }
    OPT_CHECK(lut_exact, "AnimaNPU: O(1) graph_lut maps every (par, mat, tile_idx) accurately");

    /* 3. submit_async_ex & wait_ex partial valid_m + flags validation */
    float xbuf[64 * 16], ybuf[64 * 16];
    memset(xbuf, 0, sizeof(xbuf));
    memset(ybuf, 0, sizeof(ybuf));
    npu.info.va_x_in  = xbuf;
    npu.info.va_y_out = ybuf;
    NpuBuf dev_bufs[2];
    memset(dev_bufs, 0, sizeof(dev_bufs));
    dev_bufs[0].va = (uint8_t *)xbuf; dev_bufs[0].nbytes = sizeof(xbuf);
    dev_bufs[1].va = (uint8_t *)ybuf; dev_bufs[1].nbytes = sizeof(ybuf);
    npu.dev.bufs   = dev_bufs;
    npu.dev.n_bufs = 2;

    OPT_CHECK(tripi_npu_anima_submit_async_ex(&npu, 0, TRIPI_ANIMA_MAT_QKV, 64, 33,
                                              TRIPI_ANIMA_NPU_FLAG_X_CLEANED) == 0,
              "AnimaNPU: submit_async_ex accepts valid partial valid_m=33 + X_CLEANED flag");
    OPT_CHECK(npu.task_valid_m == 33 && npu.task_tile == 64 && npu.task_kind == 2 && npu.busy,
              "AnimaNPU: submit_async_ex records task_valid_m and task_tile accurately");
    npu.busy = false;
    npu.task_kind = 0;

    OPT_CHECK(tripi_npu_anima_submit_async_ex(&npu, 0, TRIPI_ANIMA_MAT_QKV, 65, 33, 0) == -1,
              "AnimaNPU: submit_async_ex rejects tile_m > max_tile");
    OPT_CHECK(tripi_npu_anima_submit_async_ex(&npu, 0, TRIPI_ANIMA_MAT_QKV, 32, 33, 0) == -1,
              "AnimaNPU: submit_async_ex rejects valid_m > tile_m");

    /* wait_ex with skip_inval=1 and valid partial done_valid_m */
    npu.done_kind    = 2;
    npu.done_mat     = TRIPI_ANIMA_MAT_QKV;
    npu.done_tile    = 64;
    npu.done_valid_m = 33;
    npu.last_dt      = 0.0015;
    OPT_CHECK(tripi_npu_anima_wait_ex(&npu, 1) > 0.0,
              "AnimaNPU: wait_ex(skip_inval=1) succeeds with valid partial done_valid_m");

    /* wait_ex with skip_inval=0 and partial done_valid_m=33 */
    npu.done_kind    = 2;
    npu.done_mat     = TRIPI_ANIMA_MAT_QKV;
    npu.done_tile    = 64;
    npu.done_valid_m = 33;
    npu.last_dt      = 0.0015;
    OPT_CHECK(tripi_npu_anima_wait_ex(&npu, 0) > 0.0,
              "AnimaNPU: wait_ex(skip_inval=0) invalidates partial done_valid_m cleanly");

    /* wait_ex with done_valid_m==0 falls back to done_tile safely (backward compat) */
    npu.done_kind    = 2;
    npu.done_mat     = TRIPI_ANIMA_MAT_QKV;
    npu.done_tile    = 64;
    npu.done_valid_m = 0;
    npu.last_dt      = 0.0020;
    OPT_CHECK(tripi_npu_anima_wait_ex(&npu, 0) > 0.0,
              "AnimaNPU: wait_ex handles done_valid_m==0 backward-compatibly");

    /* wait_ex rejects corrupted done_tile > max_tile */
    npu.done_kind    = 2;
    npu.done_mat     = TRIPI_ANIMA_MAT_QKV;
    npu.done_tile    = 96;
    npu.done_valid_m = 32;
    npu.last_dt      = 0.0020;
    OPT_CHECK(tripi_npu_anima_wait_ex(&npu, 0) < 0.0,
              "AnimaNPU: wait_ex rejects done_tile > max_tile");

    npu.graphs = NULL;
    npu.dev.bufs = NULL;
    npu.dev.n_bufs = 0;
    pthread_mutex_destroy(&npu.mu);
    pthread_cond_destroy(&npu.cv_go);
    pthread_cond_destroy(&npu.cv_done);
    tripi_npu_dev_close(&npu.dev);
    printf("part_anima_npu: %d checks, %d failures\n", g_opt_checks, g_opt_fails);
    return g_opt_fails == 0 ? 0 : 1;
}

#else
#error "Define one of TEST_PART_ANIMA_DIT, TEST_PART_ANIMA_TEXT, TEST_PART_ANIMA_VAE, TEST_PART_WAN21, TEST_PART_WAN21_VAE, TEST_PART_ANIMA_NPU"
#endif
