/*
 * test_whisper_kernels_parity.c - Direct kernel-level reference parity tests for
 * TriPi Whisper Tier 1/2/3 optimizations (blocked GEMM F32/F16/Q8_0/BF16,
 * hoisted Q8_0 quant + I8MM/SDOT, fused 3-way QKV, blocked Conv1d stem,
 * parallel LayerNorm, Flash-style blocked encoder attention, head-parallel
 * decoder MHA, SIMD GELU/expf, and bit-exact zero-window log-mel extraction).
 *
 * Designed to compile & run on:
 *   1. Host x86_64 with ASan+UBSan+LSan
 *   2. Host x86_64 with TSan
 *   3. AArch64 Cortex-A720 (NEON + FP16 + BFMMLA + DOTPROD + I8MM) via qemu-aarch64
 */
#define _GNU_SOURCE

#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Include implementation directly to exercise static kernels without exporting ABI symbols. */
#include "tripi_whisper.c"

static int g_checks = 0;
static int g_fails  = 0;

#define CHECK(cond, msg) do { \
    g_checks++; \
    if (!(cond)) { \
        g_fails++; \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
    } \
} while (0)

static uint64_t rng_next(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *st = x;
    return x * 2685821657736338717ULL;
}

static float rng_f32(uint64_t *st, float scale) {
    double u = (double)(rng_next(st) >> 11) * (1.0 / 9007199254740992.0);
    return (float)((u * 2.0 - 1.0) * (double)scale);
}

static void fill_rand(float *buf, size_t n, float scale, uint64_t *st) {
    for (size_t i = 0; i < n; i++) buf[i] = rng_f32(st, scale);
}

typedef struct {
    double max_abs;
    double cos_sim;
    double rel_l2;
} ParityMetrics;

static ParityMetrics compare_vec(const float *a, const float *b, size_t n) {
    ParityMetrics m = { 0.0, 1.0, 0.0 };
    double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0;
    for (size_t i = 0; i < n; i++) {
        double da = (double)a[i];
        double db = (double)b[i];
        if (!isfinite(da) || !isfinite(db)) {
            m.max_abs = 1e30;
            m.cos_sim = -1.0;
            m.rel_l2  = 1e30;
            return m;
        }
        double d = fabs(da - db);
        if (d > m.max_abs) m.max_abs = d;
        dot   += da * db;
        na    += da * da;
        nb    += db * db;
        diff2 += d * d;
    }
    if (na > 1e-24 && nb > 1e-24) {
        m.cos_sim = dot / (sqrt(na) * sqrt(nb));
    } else if (diff2 == 0.0) {
        m.cos_sim = 1.0;
    } else {
        m.cos_sim = 0.0;
    }
    m.rel_l2 = (nb > 1e-24) ? sqrt(diff2 / nb) : sqrt(diff2);
    return m;
}

static void test_quantize_row_q8_0(const float *src, uint32_t K, uint8_t *dst) {
    uint32_t nb = K / 32u;
    for (uint32_t b = 0u; b < nb; b++) {
        const float *xb = src + (size_t)b * 32u;
        uint8_t *blk = dst + (size_t)b * 34u;
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float a = fabsf(xb[j]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        uint16_t dh = wh_f32_to_fp16(d);
        memcpy(blk, &dh, 2u);
        int8_t *qs = (int8_t *)(blk + 2u);
        if (amax == 0.0f) {
            memset(qs, 0, 32u);
        } else {
            float inv = 127.0f / amax;
            for (int j = 0; j < 32; j++) {
                long q = lrintf(xb[j] * inv);
                if (q > 127L) q = 127L;
                if (q < -127L) q = -127L;
                qs[j] = (int8_t)q;
            }
        }
    }
}

/* Textbook unoptimized reference helpers */
static float ref_gelu_exact(float x) {
    return 0.5f * x * (1.0f + erff(x * (float)M_SQRT1_2));
}

static void ref_gemm_f32(const float *W, const float *X, size_t x_stride,
                         uint32_t M, uint32_t N, uint32_t K,
                         const float *bias, float *Y, WhEpilogue epi) {
    for (uint32_t m = 0u; m < M; m++) {
        const float *xm = X + (size_t)m * x_stride;
        float *ym = Y + (size_t)m * N;
        for (uint32_t n = 0u; n < N; n++) {
            double acc = 0.0;
            const float *wn = W + (size_t)n * K;
            for (uint32_t k = 0u; k < K; k++) acc += (double)wn[k] * (double)xm[k];
            float v = (float)acc + (bias ? bias[n] : 0.0f);
            if (epi == WH_EPI_ADD) ym[n] += v;
            else if (epi == WH_EPI_GELU) ym[n] = ref_gelu_exact(v);
            else ym[n] = v;
        }
    }
}

static void ref_gemm_f16(const uint16_t *W, const float *X, size_t x_stride,
                         uint32_t M, uint32_t N, uint32_t K,
                         const float *bias, float *Y, WhEpilogue epi) {
    for (uint32_t m = 0u; m < M; m++) {
        const float *xm = X + (size_t)m * x_stride;
        float *ym = Y + (size_t)m * N;
        for (uint32_t n = 0u; n < N; n++) {
            double acc = 0.0;
            const uint16_t *wn = W + (size_t)n * K;
            for (uint32_t k = 0u; k < K; k++) acc += (double)wh_fp16_to_f32(wn[k]) * (double)xm[k];
            float v = (float)acc + (bias ? bias[n] : 0.0f);
            if (epi == WH_EPI_ADD) ym[n] += v;
            else if (epi == WH_EPI_GELU) ym[n] = ref_gelu_exact(v);
            else ym[n] = v;
        }
    }
}

/* Unoptimized Q8_0 reference matching baseline row-by-row activation quantization */
static void ref_gemm_q8_0(const uint8_t *W, const float *X, size_t x_stride,
                          uint32_t M, uint32_t N, uint32_t K,
                          const float *bias, float *Y, WhEpilogue epi) {
    const uint32_t nb = K / 32u;
    const size_t rb = (size_t)nb * 34u;
    for (uint32_t m = 0u; m < M; m++) {
        const float *xm = X + (size_t)m * x_stride;
        float *ym = Y + (size_t)m * N;
        for (uint32_t n = 0u; n < N; n++) {
            const uint8_t *wr = W + (size_t)n * rb;
            float sum = 0.0f;
            for (uint32_t b = 0u; b < nb; b++) {
                const uint8_t *blk = wr + (size_t)b * 34u;
                uint16_t dh = 0u;
                memcpy(&dh, blk, 2u);
                float dw = wh_fp16_to_f32(dh);
                const int8_t *wq = (const int8_t *)(blk + 2u);
                const float *xb = xm + (size_t)b * 32u;
                float amax = 0.0f;
                for (int j = 0; j < 32; j++) {
                    float a = fabsf(xb[j]);
                    if (a > amax) amax = a;
                }
                if (amax == 0.0f || dw == 0.0f) continue;
                float dx = amax / 127.0f;
                float inv = 127.0f / amax;
                int32_t idot = 0;
                for (int j = 0; j < 32; j++) {
                    long q = lrintf(xb[j] * inv);
                    if (q > 127L) q = 127L;
                    if (q < -127L) q = -127L;
                    idot += (int32_t)wq[j] * (int32_t)q;
                }
                sum += (float)idot * (dw * dx);
            }
            float v = sum + (bias ? bias[n] : 0.0f);
            if (epi == WH_EPI_ADD) ym[n] += v;
            else if (epi == WH_EPI_GELU) ym[n] = ref_gelu_exact(v);
            else ym[n] = v;
        }
    }
}

static void ref_conv1d_k3_gelu(const float *X, uint32_t T_in, uint32_t C_in,
                               const float *W, const float *b, uint32_t C_out,
                               uint32_t stride, float *Y, uint32_t T_out) {
    for (uint32_t t = 0u; t < T_out; t++) {
        int64_t center = (int64_t)t * (int64_t)stride;
        float *yt = Y + (size_t)t * C_out;
        for (uint32_t oc = 0u; oc < C_out; oc++) {
            double acc = b ? (double)b[oc] : 0.0;
            const float *w_oc = W + (size_t)oc * (3u * C_in);
            for (int k = 0; k < 3; k++) {
                int64_t ti = center + (int64_t)k - 1;
                if (ti < 0 || ti >= (int64_t)T_in) continue;
                const float *xi = X + (size_t)ti * C_in;
                const float *wk = w_oc + (size_t)k * C_in;
                for (uint32_t ic = 0u; ic < C_in; ic++) acc += (double)xi[ic] * (double)wk[ic];
            }
            yt[oc] = ref_gelu_exact((float)acc);
        }
    }
}

static void ref_enc_attn(const float *Q, const float *K, const float *V, float *O,
                         uint32_t T, uint32_t D, uint32_t nh) {
    uint32_t hd = D / nh;
    float scale = 1.0f / sqrtf((float)hd);
    float *sc = (float *)malloc((size_t)T * sizeof(float));
    for (uint32_t h = 0u; h < nh; h++) {
        uint32_t hoff = h * hd;
        for (uint32_t qi = 0u; qi < T; qi++) {
            const float *qh = Q + (size_t)qi * D + hoff;
            float mx = -1e30f;
            for (uint32_t ki = 0u; ki < T; ki++) {
                const float *kh = K + (size_t)ki * D + hoff;
                double d = 0.0;
                for (uint32_t i = 0u; i < hd; i++) d += (double)qh[i] * (double)kh[i];
                sc[ki] = (float)d * scale;
                if (sc[ki] > mx) mx = sc[ki];
            }
            double se = 0.0;
            for (uint32_t ki = 0u; ki < T; ki++) {
                sc[ki] = expf(sc[ki] - mx);
                se += (double)sc[ki];
            }
            float inv = (se > 0.0) ? (float)(1.0 / se) : 0.0f;
            float *oh = O + (size_t)qi * D + hoff;
            for (uint32_t i = 0u; i < hd; i++) {
                double acc = 0.0;
                for (uint32_t ki = 0u; ki < T; ki++) {
                    acc += (double)(sc[ki] * inv) * (double)V[(size_t)ki * D + hoff + i];
                }
                oh[i] = (float)acc;
            }
        }
    }
    free(sc);
}

static void ref_layer_norm(const float *x, const float *w, const float *b,
                           float *y, uint32_t rows, uint32_t d, float eps) {
    for (uint32_t r = 0u; r < rows; r++) {
        const float *xr = x + (size_t)r * d;
        float *yr = y + (size_t)r * d;
        double mean = 0.0;
        for (uint32_t i = 0u; i < d; i++) mean += (double)xr[i];
        mean /= (double)d;
        double var = 0.0;
        for (uint32_t i = 0u; i < d; i++) { double t = (double)xr[i] - mean; var += t * t; }
        var /= (double)d;
        float inv = (float)(1.0 / sqrt(var + (double)eps));
        for (uint32_t i = 0u; i < d; i++) {
            float v = (xr[i] - (float)mean) * inv;
            if (w) v *= w[i];
            if (b) v += b[i];
            yr[i] = v;
        }
    }
}

/* ============================================================================
 * 1. SIMD Math Primitives Parity (expf + GELU)
 * ============================================================================ */
static void test_math_primitives(void) {
    double max_exp_rel = 0.0;
    double max_gelu_abs = 0.0;
    for (int i = -2000; i <= 2000; i++) {
        float x = (float)i * 0.01f; /* [-20, 20] */
#if defined(__aarch64__) && defined(__ARM_NEON)
        float32x4_t vx = vdupq_n_f32(x);
        float fe = vgetq_lane_f32(wh_fast_exp_f32x4(vx), 0);
        float fg = vgetq_lane_f32(wh_gelu_f32x4(vx), 0);
#else
        float fe = wh_fast_exp_f32(x);
        float fg = wh_gelu_fast_f32(x);
#endif
        float re = expf(x);
        float rg = ref_gelu_exact(x);
        if (re > 1e-6f && x < 20.0f) {
            double rel = fabs((double)fe - (double)re) / (double)re;
            if (rel > max_exp_rel) max_exp_rel = rel;
        }
        double gd = fabs((double)fg - (double)rg);
        if (gd > max_gelu_abs) max_gelu_abs = gd;
    }
    CHECK(max_exp_rel < 2e-6, "wh_fast_exp relative error < 2e-6 on [-20, 20]");
    CHECK(max_gelu_abs < 3e-6, "wh_gelu_fast absolute error < 3e-6 on [-20, 20]");

    /* Clamp & underflow extremes for wh_fast_exp */
    {
        const float extremes[4] = { -100.0f, -88.0f, 89.0f, 100.0f };
        float out[4];
#if defined(__aarch64__) && defined(__ARM_NEON)
        vst1q_f32(out, wh_fast_exp_f32x4(vld1q_f32(extremes)));
#else
        for (int i = 0; i < 4; i++) out[i] = wh_fast_exp_f32(extremes[i]);
#endif
        CHECK(out[0] == 0.0f && out[1] == 0.0f, "wh_fast_exp underflows cleanly to 0.0f for x < -87.34");
        CHECK(isfinite(out[2]) && out[2] > 1e37f && isfinite(out[3]) && out[3] == out[2],
              "wh_fast_exp clamps overflow cleanly to finite max");
    }
}

/* ============================================================================
 * 2. Blocked GEMM Parity (F32, F16, Q8_0, BF16, all epilogues, odd/large shapes)
 * ============================================================================ */
static void test_gemm_parity(TriPiExecutor *ex) {
    uint64_t rng = 0x123456789ABCDEF1ULL;
    const uint32_t shapes[][3] = {
        { 1u,   1u,  32u },
        { 1u,   7u,  32u },
        { 1u,  33u,  64u },
        { 1u, 128u, 256u },
        { 2u,   7u,  32u },
        { 3u,  15u,  64u },
        { 7u,  31u,  96u },
        { 8u,  32u, 128u },
        { 9u,  35u, 128u },
        { 17u, 65u, 288u },
        { 33u, 64u, 256u },
        { 65u, 71u, 544u },
        { 260u, 40u, 64u },
        /* Non-multiple-of-32 K for F32/F16/BF16 */
        { 9u,  19u,  13u },
        { 17u, 37u,  67u },
        { 33u, 41u, 261u }
    };
    const size_t n_shapes = sizeof(shapes) / sizeof(shapes[0]);
    const WhEpilogue epis[3] = { WH_EPI_NONE, WH_EPI_ADD, WH_EPI_GELU };

    WhGemmScratch scr;
    memset(&scr, 0, sizeof(scr));

    for (size_t si = 0; si < n_shapes; si++) {
        uint32_t M = shapes[si][0], N = shapes[si][1], K = shapes[si][2];
        size_t x_stride = K + ((si & 1u) ? 5u : 0u); /* Test both contiguous and strided X! */
        float *Wf = (float *)malloc((size_t)N * K * sizeof(float));
        float *X  = (float *)malloc((size_t)M * x_stride * sizeof(float));
        float *b  = (float *)malloc((size_t)N * sizeof(float));
        float *Y0 = (float *)malloc((size_t)M * N * sizeof(float));
        float *Y1 = (float *)malloc((size_t)M * N * sizeof(float));
        float *Y4 = (float *)malloc((size_t)M * N * sizeof(float));
        float *Yr = (float *)malloc((size_t)M * N * sizeof(float));
        fill_rand(Wf, (size_t)N * K, 0.25f, &rng);
        fill_rand(X,  (size_t)M * x_stride, 0.5f, &rng);
        fill_rand(b,  (size_t)N, 0.1f, &rng);
        fill_rand(Y0, (size_t)M * N, 0.3f, &rng);

        /* F32 weights: FP32 1T, FP32 4T, and BF16 4T */
        WhMat mf32;
        memset(&mf32, 0, sizeof(mf32));
        mf32.dtype = TRIPI_WHISPER_DTYPE_F32;
        mf32.rows = N; mf32.cols = K; mf32.f32 = Wf;

        for (int ei = 0; ei < 3; ei++) {
            WhEpilogue epi = epis[ei];
            const float *bias = ((si + (size_t)ei) & 1u) ? b : NULL;
            memcpy(Yr, Y0, (size_t)M * N * sizeof(float));
            memcpy(Y1, Y0, (size_t)M * N * sizeof(float));
            memcpy(Y4, Y0, (size_t)M * N * sizeof(float));
            ref_gemm_f32(Wf, X, x_stride, M, N, K, bias, Yr, epi);
            wh_gemm_ex(NULL, &mf32, X, x_stride, M, bias, Y1, epi, false, &scr);
            wh_gemm_ex(ex,   &mf32, X, x_stride, M, bias, Y4, epi, false, &scr);

            ParityMetrics m1 = compare_vec(Y1, Yr, (size_t)M * N);
            ParityMetrics m4 = compare_vec(Y4, Yr, (size_t)M * N);
            ParityMetrics md = compare_vec(Y1, Y4, (size_t)M * N);
            CHECK(m1.cos_sim >= 0.999999 && m1.max_abs < 2e-4, "wh_gemm_ex F32 1T parity");
            CHECK(m4.cos_sim >= 0.999999 && m4.max_abs < 2e-4, "wh_gemm_ex F32 4T parity");
            CHECK(md.max_abs < 1e-6, "wh_gemm_ex F32 1T vs 4T determinism");

            /* BF16 path (exercises real BFMMLA on AArch64, falls back to FP32 on x86_64) */
            memcpy(Y4, Y0, (size_t)M * N * sizeof(float));
            wh_gemm_ex(ex, &mf32, X, x_stride, M, bias, Y4, epi, true, &scr);
            ParityMetrics mb = compare_vec(Y4, Yr, (size_t)M * N);
            CHECK(mb.cos_sim >= 0.9999 && mb.rel_l2 < 1.5e-2, "wh_gemm_ex F32->BF16 parity (cos >= 0.9999)");
        }

        /* F16 weights: FP32 1T, FP32 4T, BF16 4T */
        uint16_t *Wh16 = (uint16_t *)malloc((size_t)N * K * sizeof(uint16_t));
        for (size_t i = 0; i < (size_t)N * K; i++) Wh16[i] = wh_f32_to_fp16(Wf[i]);
        WhMat mf16;
        memset(&mf16, 0, sizeof(mf16));
        mf16.dtype = TRIPI_WHISPER_DTYPE_F16;
        mf16.rows = N; mf16.cols = K; mf16.f16 = Wh16;

        memcpy(Yr, Y0, (size_t)M * N * sizeof(float));
        memcpy(Y1, Y0, (size_t)M * N * sizeof(float));
        memcpy(Y4, Y0, (size_t)M * N * sizeof(float));
        ref_gemm_f16(Wh16, X, x_stride, M, N, K, b, Yr, WH_EPI_ADD);
        wh_gemm_ex(NULL, &mf16, X, x_stride, M, b, Y1, WH_EPI_ADD, false, &scr);
        wh_gemm_ex(ex,   &mf16, X, x_stride, M, b, Y4, WH_EPI_ADD, false, &scr);
        ParityMetrics mh1 = compare_vec(Y1, Yr, (size_t)M * N);
        ParityMetrics mh4 = compare_vec(Y4, Yr, (size_t)M * N);
        CHECK(mh1.cos_sim >= 0.999999 && mh1.max_abs < 2e-4, "wh_gemm_ex F16 1T parity");
        CHECK(mh4.cos_sim >= 0.999999 && mh4.max_abs < 2e-4, "wh_gemm_ex F16 4T parity");

        memcpy(Y4, Y0, (size_t)M * N * sizeof(float));
        wh_gemm_ex(ex, &mf16, X, x_stride, M, b, Y4, WH_EPI_ADD, true, &scr);
        ParityMetrics mhb = compare_vec(Y4, Yr, (size_t)M * N);
        CHECK(mhb.cos_sim >= 0.9999 && mhb.rel_l2 < 1.5e-2, "wh_gemm_ex F16->BF16 parity (cos >= 0.9999)");
        free(Wh16);

        /* Q8_0 weights (when K % 32 == 0): exercises hoisted X quant + I8MM SMMLA + SDOT */
        if ((K % 32u) == 0u) {
            size_t rb = (size_t)(K / 32u) * 34u;
            uint8_t *Wq = (uint8_t *)malloc((size_t)N * rb);
            for (uint32_t r = 0u; r < N; r++) {
                test_quantize_row_q8_0(Wf + (size_t)r * K, K, Wq + (size_t)r * rb);
            }
            WhMat mq8;
            memset(&mq8, 0, sizeof(mq8));
            mq8.dtype = TRIPI_WHISPER_DTYPE_Q8_0;
            mq8.rows = N; mq8.cols = K; mq8.q8_0 = Wq;

            for (int ei = 0; ei < 3; ei++) {
                WhEpilogue epi = epis[ei];
                memcpy(Yr, Y0, (size_t)M * N * sizeof(float));
                memcpy(Y1, Y0, (size_t)M * N * sizeof(float));
                memcpy(Y4, Y0, (size_t)M * N * sizeof(float));
                ref_gemm_q8_0(Wq, X, x_stride, M, N, K, b, Yr, epi);
                wh_gemm_ex(NULL, &mq8, X, x_stride, M, b, Y1, epi, false, &scr);
                wh_gemm_ex(ex,   &mq8, X, x_stride, M, b, Y4, epi, false, &scr);
                ParityMetrics mq1 = compare_vec(Y1, Yr, (size_t)M * N);
                ParityMetrics mq4 = compare_vec(Y4, Yr, (size_t)M * N);
                ParityMetrics mqd = compare_vec(Y1, Y4, (size_t)M * N);
                CHECK(mq1.cos_sim >= 0.99999 && mq1.max_abs < 5e-4, "wh_gemm_ex Q8_0 1T parity vs naive Q8_0");
                CHECK(mq4.cos_sim >= 0.99999 && mq4.max_abs < 5e-4, "wh_gemm_ex Q8_0 4T parity vs naive Q8_0");
                CHECK(mqd.max_abs < 1e-6, "wh_gemm_ex Q8_0 1T vs 4T determinism");
            }
            free(Wq);
        }

        free(Wf); free(X); free(b); free(Y0); free(Y1); free(Y4); free(Yr);
    }

    wh_gemm_scratch_free(&scr);
}

/* ============================================================================
 * 3. Fused 3-Way M=1 QKV GEMV Parity (F32, F16, Q8_0)
 * ============================================================================ */
static void test_qkv_3way_parity(TriPiExecutor *ex) {
    uint64_t rng = 0x5555AAAA11112222ULL;
    const uint32_t dims[] = { 32u, 64u, 192u, 384u };
    WhGemmScratch scr;
    memset(&scr, 0, sizeof(scr));

    for (size_t di = 0; di < sizeof(dims) / sizeof(dims[0]); di++) {
        uint32_t D = dims[di];
        float *x  = (float *)malloc((size_t)D * sizeof(float));
        float *wq = (float *)malloc((size_t)D * D * sizeof(float));
        float *wk = (float *)malloc((size_t)D * D * sizeof(float));
        float *wv = (float *)malloc((size_t)D * D * sizeof(float));
        float *bq = (float *)malloc((size_t)D * sizeof(float));
        float *bv = (float *)malloc((size_t)D * sizeof(float));
        float *yq = (float *)malloc((size_t)D * sizeof(float));
        float *yk = (float *)malloc((size_t)D * sizeof(float));
        float *yv = (float *)malloc((size_t)D * sizeof(float));
        float *rq = (float *)malloc((size_t)D * sizeof(float));
        float *rk = (float *)malloc((size_t)D * sizeof(float));
        float *rv = (float *)malloc((size_t)D * sizeof(float));
        fill_rand(x, D, 1.0f, &rng);
        fill_rand(wq, (size_t)D * D, 0.2f, &rng);
        fill_rand(wk, (size_t)D * D, 0.2f, &rng);
        fill_rand(wv, (size_t)D * D, 0.2f, &rng);
        fill_rand(bq, D, 0.1f, &rng);
        fill_rand(bv, D, 0.1f, &rng);

        /* F32 */
        WhMat mq = { .rows = D, .cols = D, .dtype = TRIPI_WHISPER_DTYPE_F32, .f32 = wq };
        WhMat mk = { .rows = D, .cols = D, .dtype = TRIPI_WHISPER_DTYPE_F32, .f32 = wk };
        WhMat mv = { .rows = D, .cols = D, .dtype = TRIPI_WHISPER_DTYPE_F32, .f32 = wv };
        ref_gemm_f32(wq, x, D, 1u, D, D, bq, rq, WH_EPI_NONE);
        ref_gemm_f32(wk, x, D, 1u, D, D, NULL, rk, WH_EPI_NONE);
        ref_gemm_f32(wv, x, D, 1u, D, D, bv, rv, WH_EPI_NONE);
        wh_gemv_qkv_3way(ex, &mq, bq, yq, &mk, NULL, yk, &mv, bv, yv, x, D, &scr);
        CHECK(compare_vec(yq, rq, D).max_abs < 1e-4 &&
              compare_vec(yk, rk, D).max_abs < 1e-4 &&
              compare_vec(yv, rv, D).max_abs < 1e-4, "wh_gemv_qkv_3way F32 parity");

        /* F16 */
        uint16_t *hq = (uint16_t *)malloc((size_t)D * D * sizeof(uint16_t));
        uint16_t *hk = (uint16_t *)malloc((size_t)D * D * sizeof(uint16_t));
        uint16_t *hv = (uint16_t *)malloc((size_t)D * D * sizeof(uint16_t));
        for (size_t i = 0; i < (size_t)D * D; i++) {
            hq[i] = wh_f32_to_fp16(wq[i]);
            hk[i] = wh_f32_to_fp16(wk[i]);
            hv[i] = wh_f32_to_fp16(wv[i]);
        }
        WhMat mq16 = { .rows = D, .cols = D, .dtype = TRIPI_WHISPER_DTYPE_F16, .f16 = hq };
        WhMat mk16 = { .rows = D, .cols = D, .dtype = TRIPI_WHISPER_DTYPE_F16, .f16 = hk };
        WhMat mv16 = { .rows = D, .cols = D, .dtype = TRIPI_WHISPER_DTYPE_F16, .f16 = hv };
        ref_gemm_f16(hq, x, D, 1u, D, D, bq, rq, WH_EPI_NONE);
        ref_gemm_f16(hk, x, D, 1u, D, D, NULL, rk, WH_EPI_NONE);
        ref_gemm_f16(hv, x, D, 1u, D, D, bv, rv, WH_EPI_NONE);
        wh_gemv_qkv_3way(ex, &mq16, bq, yq, &mk16, NULL, yk, &mv16, bv, yv, x, D, &scr);
        CHECK(compare_vec(yq, rq, D).max_abs < 1e-4 &&
              compare_vec(yk, rk, D).max_abs < 1e-4 &&
              compare_vec(yv, rv, D).max_abs < 1e-4, "wh_gemv_qkv_3way F16 parity");
        free(hq); free(hk); free(hv);

        /* Q8_0 */
        size_t rb = (size_t)(D / 32u) * 34u;
        uint8_t *qq = (uint8_t *)malloc((size_t)D * rb);
        uint8_t *qk = (uint8_t *)malloc((size_t)D * rb);
        uint8_t *qv = (uint8_t *)malloc((size_t)D * rb);
        for (uint32_t r = 0u; r < D; r++) {
            test_quantize_row_q8_0(wq + (size_t)r * D, D, qq + (size_t)r * rb);
            test_quantize_row_q8_0(wk + (size_t)r * D, D, qk + (size_t)r * rb);
            test_quantize_row_q8_0(wv + (size_t)r * D, D, qv + (size_t)r * rb);
        }
        WhMat mq8 = { .rows = D, .cols = D, .dtype = TRIPI_WHISPER_DTYPE_Q8_0, .q8_0 = qq };
        WhMat mk8 = { .rows = D, .cols = D, .dtype = TRIPI_WHISPER_DTYPE_Q8_0, .q8_0 = qk };
        WhMat mv8 = { .rows = D, .cols = D, .dtype = TRIPI_WHISPER_DTYPE_Q8_0, .q8_0 = qv };
        ref_gemm_q8_0(qq, x, D, 1u, D, D, bq, rq, WH_EPI_NONE);
        ref_gemm_q8_0(qk, x, D, 1u, D, D, NULL, rk, WH_EPI_NONE);
        ref_gemm_q8_0(qv, x, D, 1u, D, D, bv, rv, WH_EPI_NONE);
        wh_gemv_qkv_3way(ex, &mq8, bq, yq, &mk8, NULL, yk, &mv8, bv, yv, x, D, &scr);
        CHECK(compare_vec(yq, rq, D).max_abs < 5e-4 &&
              compare_vec(yk, rk, D).max_abs < 5e-4 &&
              compare_vec(yv, rv, D).max_abs < 5e-4, "wh_gemv_qkv_3way Q8_0 parity");
        free(qq); free(qk); free(qv);
        free(x); free(wq); free(wk); free(wv); free(bq); free(bv);
        free(yq); free(yk); free(yv); free(rq); free(rk); free(rv);
    }
    wh_gemm_scratch_free(&scr);
}

/* ============================================================================
 * 4. Blocked Conv1d K=3 + Fused GELU Stem Parity (stride=1 & stride=2, edge T)
 * ============================================================================ */
static void test_conv1d_stem_parity(TriPiExecutor *ex) {
    uint64_t rng = 0xCAFEBABE10203040ULL;
    const uint32_t cases[][4] = {
        /* T_in, C_in, C_out, stride */
        { 1u,  16u, 32u, 1u },
        { 2u,  16u, 32u, 1u },
        { 3u,  16u, 32u, 1u },
        { 17u, 24u, 35u, 1u },
        { 64u, 80u, 64u, 1u },
        { 1u,  16u, 32u, 2u },
        { 2u,  16u, 32u, 2u },
        { 3u,  16u, 32u, 2u },
        { 4u,  16u, 32u, 2u },
        { 18u, 32u, 48u, 2u },
        { 64u, 64u, 64u, 2u }
    };
    WhGemmScratch scr;
    memset(&scr, 0, sizeof(scr));

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        uint32_t T_in = cases[ci][0], C_in = cases[ci][1], C_out = cases[ci][2], st = cases[ci][3];
        uint32_t T_out = (st == 1u) ? T_in : ((T_in + 1u) / 2u);
        float *X  = (float *)malloc((size_t)T_in * C_in * sizeof(float));
        float *W  = (float *)malloc((size_t)C_out * 3u * C_in * sizeof(float));
        float *b  = (float *)malloc((size_t)C_out * sizeof(float));
        float *Yr = (float *)malloc((size_t)T_out * C_out * sizeof(float));
        float *Y1 = (float *)malloc((size_t)T_out * C_out * sizeof(float));
        float *Y4 = (float *)malloc((size_t)T_out * C_out * sizeof(float));
        fill_rand(X, (size_t)T_in * C_in, 0.5f, &rng);
        fill_rand(W, (size_t)C_out * 3u * C_in, 0.2f, &rng);
        fill_rand(b, (size_t)C_out, 0.1f, &rng);

        ref_conv1d_k3_gelu(X, T_in, C_in, W, b, C_out, st, Yr, T_out);
        wh_conv1d_k3_gelu(NULL, X, T_in, C_in, W, b, C_out, st, Y1, T_out, false, &scr);
        wh_conv1d_k3_gelu(ex,   X, T_in, C_in, W, b, C_out, st, Y4, T_out, false, &scr);
        ParityMetrics m1 = compare_vec(Y1, Yr, (size_t)T_out * C_out);
        ParityMetrics m4 = compare_vec(Y4, Yr, (size_t)T_out * C_out);
        CHECK(m1.cos_sim >= 0.999999 && m1.max_abs < 1e-4, "wh_conv1d_k3_gelu FP32 1T parity");
        CHECK(m4.cos_sim >= 0.999999 && m4.max_abs < 1e-4, "wh_conv1d_k3_gelu FP32 4T parity");

        wh_conv1d_k3_gelu(ex, X, T_in, C_in, W, b, C_out, st, Y4, T_out, true, &scr);
        ParityMetrics mb = compare_vec(Y4, Yr, (size_t)T_out * C_out);
        CHECK(mb.cos_sim >= 0.9999 && mb.rel_l2 < 1.5e-2, "wh_conv1d_k3_gelu BF16 parity");

        free(X); free(W); free(b); free(Yr); free(Y1); free(Y4);
    }
    wh_gemm_scratch_free(&scr);
}

/* ============================================================================
 * 5. Parallel LayerNorm & Flash-Style Encoder Attention Parity
 * ============================================================================ */
static void test_ln_and_flash_attn_parity(TriPiExecutor *ex) {
    uint64_t rng = 0xDEADBEEF87654321ULL;

    /* LayerNorm edge & large shapes */
    const uint32_t ln_shapes[][2] = { {1u, 1u}, {3u, 7u}, {16u, 65u}, {128u, 384u}, {257u, 768u} };
    for (size_t i = 0; i < sizeof(ln_shapes) / sizeof(ln_shapes[0]); i++) {
        uint32_t R = ln_shapes[i][0], D = ln_shapes[i][1];
        float *x  = (float *)malloc((size_t)R * D * sizeof(float));
        float *w  = (float *)malloc((size_t)D * sizeof(float));
        float *b  = (float *)malloc((size_t)D * sizeof(float));
        float *yr = (float *)malloc((size_t)R * D * sizeof(float));
        float *y4 = (float *)malloc((size_t)R * D * sizeof(float));
        fill_rand(x, (size_t)R * D, 2.0f, &rng);
        fill_rand(w, D, 1.5f, &rng);
        fill_rand(b, D, 0.5f, &rng);

        ref_layer_norm(x, w, b, yr, R, D, 1e-5f);
        wh_layer_norm_par(ex, x, w, b, y4, R, D, 1e-5f);
        ParityMetrics m = compare_vec(y4, yr, (size_t)R * D);
        CHECK(m.cos_sim >= 0.999999 && m.max_abs < 2e-5, "wh_layer_norm_par parity");
        free(x); free(w); free(b); free(yr); free(y4);
    }

    /* Flash-style blocked encoder attention across edge T, multi-tile K (BK=128), and odd hd */
    const uint32_t attn_shapes[][3] = {
        /* T, D, nh */
        { 1u,   16u, 2u },
        { 3u,   24u, 3u },
        { 15u,  32u, 4u },
        { 16u,  64u, 4u },
        { 17u,  72u, 4u }, /* hd=18 (non-multiple-of-4 and >16!) */
        { 128u, 64u, 2u },
        { 131u, 128u, 2u }, /* T > BK=128 -> multi-tile online softmax rescaling! */
        { 260u, 256u, 4u }, /* 3 K-tiles + 17 Q-blocks across 4 heads! */
        { 19u,  576u, 2u }  /* hd=288 > WH_ATTN_STACK_HD (256) -> exercises o_scratch! */
    };
    for (size_t i = 0; i < sizeof(attn_shapes) / sizeof(attn_shapes[0]); i++) {
        uint32_t T = attn_shapes[i][0], D = attn_shapes[i][1], nh = attn_shapes[i][2];
        uint32_t hd = D / nh;
        float *Q  = (float *)wh_aligned_alloc((size_t)T * D * sizeof(float));
        float *K  = (float *)wh_aligned_alloc((size_t)T * D * sizeof(float));
        float *V  = (float *)wh_aligned_alloc((size_t)T * D * sizeof(float));
        float *Kp = (float *)wh_aligned_alloc((size_t)T * D * sizeof(float));
        float *Vp = (float *)wh_aligned_alloc((size_t)T * D * sizeof(float));
        float *Or = (float *)wh_aligned_alloc((size_t)T * D * sizeof(float));
        float *O1 = (float *)wh_aligned_alloc((size_t)T * D * sizeof(float));
        float *O4 = (float *)wh_aligned_alloc((size_t)T * D * sizeof(float));
        float *oscr = (hd > WH_ATTN_STACK_HD)
                          ? (float *)wh_aligned_alloc((size_t)TRIPI_EXEC_MAX_THREADS * 4u * hd * sizeof(float))
                          : NULL;
        if (hd > WH_ATTN_STACK_HD) {
            CHECK(oscr != NULL, "wh_enc_attn o_scratch allocated for hd > WH_ATTN_STACK_HD");
        }
        fill_rand(Q, (size_t)T * D, 1.5f, &rng);
        fill_rand(K, (size_t)T * D, 1.5f, &rng);
        fill_rand(V, (size_t)T * D, 1.0f, &rng);

        ref_enc_attn(Q, K, V, Or, T, D, nh);

        WhPackKvTask pkv = { K, V, Kp, Vp, T, D, nh, ex };
        tripi_executor_dispatch(ex, wh_pack_kv_worker, &pkv);

        WhEncAttnTask t1 = { Q, Kp, Vp, O1, oscr, T, D, nh, 0, NULL };
        wh_enc_attn_worker(0, 1, &t1);
        WhEncAttnTask t4 = { Q, Kp, Vp, O4, oscr, T, D, nh, 0, ex };
        tripi_executor_dispatch(ex, wh_enc_attn_worker, &t4);
        CHECK(atomic_load_explicit(&t1.oom, memory_order_relaxed) == 0 &&
              atomic_load_explicit(&t4.oom, memory_order_relaxed) == 0,
              "wh_enc_attn oom flag stays clear");

        ParityMetrics m1 = compare_vec(O1, Or, (size_t)T * D);
        ParityMetrics m4 = compare_vec(O4, Or, (size_t)T * D);
        ParityMetrics md = compare_vec(O1, O4, (size_t)T * D);
        CHECK(m1.cos_sim >= 0.999999 && m1.max_abs < 5e-5, "wh_enc_attn Flash-style 1T parity");
        CHECK(m4.cos_sim >= 0.999999 && m4.max_abs < 5e-5, "wh_enc_attn Flash-style 4T parity");
        CHECK(md.max_abs < 1e-6, "wh_enc_attn 1T vs 4T determinism");

        free(Q); free(K); free(V); free(Kp); free(Vp); free(Or); free(O1); free(O4); free(oscr);
    }
}

/* ============================================================================
 * 6. Bit-Exact Zero-Window Whisper Log-Mel Parity
 * ============================================================================ */
static void test_zero_window_mel_parity(void) {
    uint64_t rng = 0x778899AABBCCDDEEULL;
    const size_t lengths[] = { 1u, 160u, 360u, 1600u, 16001u, 80000u, 240000u, 479640u, 480000u };
    const uint32_t mels[]  = { 80u, 128u };

    for (size_t mi = 0; mi < 2u; mi++) {
        uint32_t n_mels = mels[mi];
        for (size_t li = 0; li < sizeof(lengths) / sizeof(lengths[0]); li++) {
            size_t ns = lengths[li];
            float *pcm = (float *)malloc(ns * sizeof(float));
            if (li == 1u) {
                memset(pcm, 0, ns * sizeof(float)); /* Pure silence edge case! */
            } else {
                fill_rand(pcm, ns, 0.8f, &rng);
            }
            TriPiLogMelSpec ref_mel, fast_mel;
            memset(&ref_mel, 0, sizeof(ref_mel));
            memset(&fast_mel, 0, sizeof(fast_mel));
            char err[128] = {0};
            TriPiAudioError r1 = tripi_audio_extract_whisper_log_mel(pcm, ns, n_mels, 3000u, NULL, &ref_mel, err, sizeof(err));
            TriPiAudioError r2 = wh_extract_whisper_log_mel_fast(pcm, ns, n_mels, 3000u, NULL, &fast_mel, err, sizeof(err));
            CHECK(r1 == TRIPI_AUDIO_OK && r2 == TRIPI_AUDIO_OK, "log-mel ref & fast succeed");
            if (r1 == TRIPI_AUDIO_OK && r2 == TRIPI_AUDIO_OK) {
                CHECK(ref_mel.n_mels == fast_mel.n_mels && ref_mel.n_frames == fast_mel.n_frames,
                      "log-mel dimensions match");
                ParityMetrics pm = compare_vec(fast_mel.data, ref_mel.data, (size_t)n_mels * 3000u);
                CHECK(pm.max_abs == 0.0, "wh_extract_whisper_log_mel_fast is bit-exact (0.0 max diff)");
            }
            tripi_audio_log_mel_free(&ref_mel);
            tripi_audio_log_mel_free(&fast_mel);
            free(pcm);
        }
    }
    /* Error-path zero-init check on wh_extract_whisper_log_mel_fast */
    {
        TriPiLogMelSpec bad_mel;
        memset(&bad_mel, 0xA5, sizeof(bad_mel));
        float dummy_pcm[4] = { 0.1f, -0.1f, 0.2f, -0.2f };
        char err[128] = {0};
        TriPiAudioError rbad = wh_extract_whisper_log_mel_fast(dummy_pcm, 4u, 77u, 3000u, NULL, &bad_mel, err, sizeof(err));
        CHECK(rbad == TRIPI_AUDIO_ERR_INVALID_ARG && bad_mel.data == NULL && bad_mel.n_frames == 0u,
              "wh_extract_whisper_log_mel_fast zeroes out_spec cleanly on error");
        tripi_audio_log_mel_free(&bad_mel);
    }
}

int main(void) {
    TriPiExecutorConfig ecfg;
    tripi_executor_config_default(&ecfg);
    ecfg.n_threads = 4;
    TriPiExecutor *ex = tripi_executor_create(&ecfg);
    CHECK(ex != NULL, "create 4-thread TriPiExecutor");
    if (!ex) return 1;

    test_math_primitives();
    test_gemm_parity(ex);
    test_qkv_3way_parity(ex);
    test_conv1d_stem_parity(ex);
    test_ln_and_flash_attn_parity(ex);
    test_zero_window_mel_parity();

    tripi_executor_destroy(ex);
    printf("test_whisper_kernels_parity: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails ? 1 : 0;
}
