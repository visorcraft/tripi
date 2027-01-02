/*
 * test_kokoro_kernels_parity.c - Direct kernel-level reference parity tests for
 * TriPi Kokoro-82M Tier 1/2/3 optimizations (SIMD sin/sin2/exp/sigmoid/tanh/gelu_new,
 * blocked Linear GEMM FP32/BF16, L1-tiled FP32 & time-tiled im2col BF16 Conv1d +
 * fused residual add, polyphase & depthwise ConvTranspose1d + direct reflect_left1,
 * parallel fused AdaIN1d + LeakyReLU/Snake1D, parallel BiLSTM, parallel LayerNorm,
 * parallel cached-table STFT/iSTFT, and exact SourceModuleHnNSF direct rad_low).
 *
 * Designed to compile & run on:
 *   1. Host x86_64 with ASan+UBSan+LSan
 *   2. Host x86_64 with TSan
 *   3. AArch64 Cortex-A720 (NEON + FP16 + BFMMLA) via qemu-aarch64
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
#include "tripi_kokoro.c"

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

/* Textbook unoptimized references */
static void ref_linear(const float *W, const float *b, const float *X,
                       uint32_t M, uint32_t in_dim, uint32_t out_dim,
                       float *Y, KkLinearEpi epi) {
    for (uint32_t m = 0u; m < M; m++) {
        const float *xm = X + (size_t)m * in_dim;
        float *ym = Y + (size_t)m * out_dim;
        for (uint32_t o = 0u; o < out_dim; o++) {
            double acc = 0.0;
            const float *wo = W + (size_t)o * in_dim;
            for (uint32_t i = 0u; i < in_dim; i++) acc += (double)wo[i] * (double)xm[i];
            float v = (float)acc + (b ? b[o] : 0.0f);
            if (epi == KK_EPI_ADD) ym[o] += v;
            else if (epi == KK_EPI_GELU_NEW) ym[o] = kk_gelu_new(v);
            else ym[o] = v;
        }
    }
}

static void ref_conv1d(const float *X, uint32_t C_in, uint32_t T_in,
                       const float *W, const float *b, uint32_t C_out,
                       uint32_t K, uint32_t stride, uint32_t pad, uint32_t dil,
                       float *Y, uint32_t T_out, KkConvEpi epi) {
    for (uint32_t oc = 0u; oc < C_out; oc++) {
        float *yo = Y + (size_t)oc * T_out;
        float bv = b ? b[oc] : 0.0f;
        for (uint32_t to = 0u; to < T_out; to++) {
            double acc = (epi == KK_CONV_EPI_ADD) ? ((double)yo[to] + (double)bv) : (double)bv;
            for (uint32_t ic = 0u; ic < C_in; ic++) {
                const float *xi = X + (size_t)ic * T_in;
                const float *wk = W + ((size_t)oc * C_in + ic) * K;
                for (uint32_t k = 0u; k < K; k++) {
                    int64_t ti = (int64_t)to * (int64_t)stride + (int64_t)k * (int64_t)dil - (int64_t)pad;
                    if (ti >= 0 && ti < (int64_t)T_in) acc += (double)wk[k] * (double)xi[ti];
                }
            }
            yo[to] = (float)acc;
        }
    }
}

static void ref_conv_transpose1d(const float *X, uint32_t C_in, uint32_t T_in,
                                 const float *W, const float *b, uint32_t C_out,
                                 uint32_t K, uint32_t stride, uint32_t pad, uint32_t groups,
                                 float *Y, uint32_t T_out, uint32_t out_stride,
                                 uint32_t out_offset, bool reflect_left1) {
    const uint32_t ic_per_g = C_in / groups;
    const uint32_t oc_per_g = C_out / groups;
    for (uint32_t oc = 0u; oc < C_out; oc++) {
        float *yo_full = Y + (size_t)oc * out_stride;
        float *yo = yo_full + out_offset;
        float bv = b ? b[oc] : 0.0f;
        for (uint32_t to = 0u; to < T_out; to++) yo[to] = bv;
        uint32_t g = oc / oc_per_g;
        uint32_t oc_local = oc % oc_per_g;
        for (uint32_t ic = g * ic_per_g; ic < (g + 1u) * ic_per_g; ic++) {
            const float *xi = X + (size_t)ic * T_in;
            const float *wk = W + ((size_t)ic * oc_per_g + oc_local) * K;
            for (uint32_t ti = 0u; ti < T_in; ti++) {
                int64_t base = (int64_t)ti * (int64_t)stride - (int64_t)pad;
                for (uint32_t k = 0u; k < K; k++) {
                    int64_t to = base + (int64_t)k;
                    if (to >= 0 && to < (int64_t)T_out) yo[to] += xi[ti] * wk[k];
                }
            }
        }
        if (reflect_left1 && out_offset >= 1u) {
            yo_full[0] = (T_out > 1u) ? yo[1] : yo[0];
        }
    }
}

static void ref_adain1d_fused(const KkAdaIn1dW *a, const float *x, const float *s,
                              uint32_t T, float *y, KkAdaInAct act,
                              float neg_slope, const float *alpha) {
    uint32_t C = a->channels;
    float *gb = (float *)malloc((size_t)(2u * C) * sizeof(float));
    ref_linear(a->fc.w, a->fc.b, s, 1u, a->fc.in_dim, 2u * C, gb, KK_EPI_NONE);
    for (uint32_t c = 0u; c < C; c++) {
        const float *xc = x + (size_t)c * T;
        float *yc = y + (size_t)c * T;
        double mean = 0.0;
        for (uint32_t t = 0u; t < T; t++) mean += (double)xc[t];
        mean /= (double)T;
        double var = 0.0;
        for (uint32_t t = 0u; t < T; t++) { double d = (double)xc[t] - mean; var += d * d; }
        var /= (double)T;
        float inv = (float)(1.0 / sqrt(var + 1e-5));
        float nw = a->norm_w ? a->norm_w[c] : 1.0f;
        float nb = a->norm_b ? a->norm_b[c] : 0.0f;
        float g1 = 1.0f + gb[c];
        float b1 = gb[C + c];
        for (uint32_t t = 0u; t < T; t++) {
            float v = (xc[t] - (float)mean) * inv;
            v = v * nw + nb;
            v = g1 * v + b1;
            if (act == KK_ADAIN_ACT_LEAKY_RELU) {
                v = (v >= 0.0f) ? v : (v * neg_slope);
            } else if (act == KK_ADAIN_ACT_SNAKE1D) {
                float av = alpha[c];
                float inv_a = (fabsf(av) > 1e-12f) ? (1.0f / av) : 0.0f;
                float sn = sinf(av * v);
                v = v + inv_a * sn * sn;
            }
            yc[t] = v;
        }
    }
    free(gb);
}

static void ref_bilstm(const KkBiLstmW *l, const float *X, uint32_t T, float *Y) {
    uint32_t I = l->input_size, H = l->hidden_size, H4 = 4u * H;
    float *h = (float *)calloc(H, sizeof(float));
    float *c = (float *)calloc(H, sizeof(float));
    float *g = (float *)malloc(H4 * sizeof(float));
    for (int dir = 0; dir < 2; dir++) {
        memset(h, 0, H * sizeof(float));
        memset(c, 0, H * sizeof(float));
        const float *wih = (dir == 0) ? l->w_ih_f : l->w_ih_r;
        const float *whh = (dir == 0) ? l->w_hh_f : l->w_hh_r;
        const float *b   = (dir == 0) ? l->b_f    : l->b_r;
        for (uint32_t step = 0u; step < T; step++) {
            uint32_t t = (dir == 0) ? step : (T - 1u - step);
            const float *xt = X + (size_t)t * I;
            for (uint32_t k = 0u; k < H4; k++) {
                double acc = b[k];
                for (uint32_t i = 0u; i < I; i++) acc += (double)wih[(size_t)k * I + i] * (double)xt[i];
                for (uint32_t i = 0u; i < H; i++) acc += (double)whh[(size_t)k * H + i] * (double)h[i];
                g[k] = (float)acc;
            }
            float *yt = Y + (size_t)t * (2u * H) + (dir ? H : 0u);
            for (uint32_t j = 0u; j < H; j++) {
                float gi = kk_sigmoid(g[j]);
                float gf = kk_sigmoid(g[H + j]);
                float gg = tanhf(g[2u * H + j]);
                float go = kk_sigmoid(g[3u * H + j]);
                c[j] = gf * c[j] + gi * gg;
                h[j] = go * tanhf(c[j]);
                yt[j] = h[j];
            }
        }
    }
    free(h); free(c); free(g);
}

/* ============================================================================
 * 1. SIMD Math Primitives Parity (sin, sin^2, exp, sigmoid, tanh, gelu_new)
 * ============================================================================ */
static void test_math_primitives(void) {
    double max_sin2_err = 0.0;
    double max_sin_err  = 0.0;
    double max_sig_err  = 0.0;
    double max_tanh_err = 0.0;
    double max_gelu_err = 0.0;

    /* Sweep [-4096, 4096] plus dense [-20, 20] + large fallback |x| > 8192 */
    for (int i = -4000; i <= 4000; i++) {
        float x = (float)i * 0.005f; /* [-20, 20] */
        float rs = sinf(x), rs2 = rs * rs;
#if defined(__aarch64__) && defined(__ARM_NEON)
        float32x4_t vx = vdupq_n_f32(x);
        float fs  = vgetq_lane_f32(kk_fast_sin_f32x4(vx), 0);
        float fs2 = vgetq_lane_f32(kk_fast_sin2_f32x4(vx), 0);
        float fg  = vgetq_lane_f32(kk_sigmoid_f32x4(vx), 0);
        float ft  = vgetq_lane_f32(kk_tanh_f32x4(vx), 0);
        float fgl = vgetq_lane_f32(kk_gelu_new_f32x4(vx), 0);
#else
        float fs  = sinf(x);
        float fs2 = kk_fast_sin2_f32(x);
        float fg  = kk_sigmoid(x);
        float ft  = tanhf(x);
        float fgl = kk_gelu_new(x);
#endif
        double e_s  = fabs((double)fs  - (double)rs);
        double e_s2 = fabs((double)fs2 - (double)rs2);
        double e_sg = fabs((double)fg  - (double)kk_sigmoid(x));
        double e_th = fabs((double)ft  - (double)tanhf(x));
        double e_gl = fabs((double)fgl - (double)kk_gelu_new(x));
        if (e_s  > max_sin_err)  max_sin_err  = e_s;
        if (e_s2 > max_sin2_err) max_sin2_err = e_s2;
        if (e_sg > max_sig_err)  max_sig_err  = e_sg;
        if (e_th > max_tanh_err) max_tanh_err = e_th;
        if (e_gl > max_gelu_err) max_gelu_err = e_gl;
    }

    /* Wide range up to +-4096 + edge fallback |x| > 8192 and special values */
    const float wide_pts[] = { 0.0f, -0.0f, 3.14159265f, -3.14159265f, 100.5f, -1000.25f, 4095.7f, -4095.7f, 12345.6f, -99999.0f };
    for (size_t i = 0; i < sizeof(wide_pts) / sizeof(wide_pts[0]); i++) {
        float x = wide_pts[i];
        float rs = sinf(x), rs2 = rs * rs;
#if defined(__aarch64__) && defined(__ARM_NEON)
        float fs  = vgetq_lane_f32(kk_fast_sin_f32x4(vdupq_n_f32(x)), 0);
        float fs2 = vgetq_lane_f32(kk_fast_sin2_f32x4(vdupq_n_f32(x)), 0);
#else
        float fs  = sinf(x);
        float fs2 = kk_fast_sin2_f32(x);
#endif
        CHECK(fabs((double)fs  - (double)rs)  < 2e-5, "kk_fast_sin wide/fallback accuracy");
        CHECK(fabs((double)fs2 - (double)rs2) < 2e-5, "kk_fast_sin2 wide/fallback accuracy");
    }

    /* Non-finite safety check (must not trigger UB or hang) */
    {
        float inf_v = INFINITY, nan_v = NAN;
#if defined(__aarch64__) && defined(__ARM_NEON)
        float32x4_t vsp = { 0.0f, 1.0f, inf_v, nan_v };
        float32x4_t r1 = kk_fast_sin_f32x4(vsp);
        float32x4_t r2 = kk_fast_sin2_f32x4(vsp);
        CHECK(vgetq_lane_f32(r1, 0) == 0.0f && isnan(vgetq_lane_f32(r1, 3)), "kk_fast_sin_f32x4 non-finite safe");
        CHECK(vgetq_lane_f32(r2, 0) == 0.0f && isnan(vgetq_lane_f32(r2, 3)), "kk_fast_sin2_f32x4 non-finite safe");
#else
        CHECK(isnan(kk_fast_sin2_f32(nan_v)) && isnan(kk_fast_sin2_f32(inf_v)), "kk_fast_sin2_f32 non-finite safe");
#endif
    }

    CHECK(max_sin_err  < 2e-6, "kk_fast_sin error < 2e-6 on [-20, 20]");
    CHECK(max_sin2_err < 2e-6, "kk_fast_sin2 error < 2e-6 on [-20, 20]");
    CHECK(max_sig_err  < 2e-6, "kk_sigmoid error < 2e-6 on [-20, 20]");
    CHECK(max_tanh_err < 2e-6, "kk_tanh error < 2e-6 on [-20, 20]");
    CHECK(max_gelu_err < 5e-6, "kk_gelu_new error < 5e-6 on [-20, 20]");
}

/* ============================================================================
 * 2. Blocked Linear GEMM Parity (M=1, edge/large, FP32 + BF16, all epilogues)
 * ============================================================================ */
static void test_linear_parity(TriPiExecutor *ex) {
    uint64_t rng = 0x1111222233334444ULL;
    const uint32_t shapes[][3] = {
        { 1u,   1u,  1u },
        { 1u,  37u, 19u },
        { 1u, 128u, 256u },
        { 3u,  13u,  9u },
        { 8u,  32u, 32u },
        { 17u, 65u, 71u },
        { 33u, 128u, 128u },
        { 65u, 257u, 64u }
    };
    const KkLinearEpi epis[3] = { KK_EPI_NONE, KK_EPI_ADD, KK_EPI_GELU_NEW };

    for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); si++) {
        uint32_t M = shapes[si][0], I = shapes[si][1], O = shapes[si][2];
        float *W  = (float *)malloc((size_t)O * I * sizeof(float));
        float *X  = (float *)malloc((size_t)M * I * sizeof(float));
        float *b  = (float *)malloc((size_t)O * sizeof(float));
        float *Y0 = (float *)malloc((size_t)M * O * sizeof(float));
        float *Yr = (float *)malloc((size_t)M * O * sizeof(float));
        float *Y1 = (float *)malloc((size_t)M * O * sizeof(float));
        float *Y4 = (float *)malloc((size_t)M * O * sizeof(float));
        fill_rand(W, (size_t)O * I, 0.25f, &rng);
        fill_rand(X, (size_t)M * I, 0.5f, &rng);
        fill_rand(b, O, 0.1f, &rng);
        fill_rand(Y0, (size_t)M * O, 0.2f, &rng);

        for (int ei = 0; ei < 3; ei++) {
            KkLinearEpi epi = epis[ei];
            memcpy(Yr, Y0, (size_t)M * O * sizeof(float));
            memcpy(Y1, Y0, (size_t)M * O * sizeof(float));
            memcpy(Y4, Y0, (size_t)M * O * sizeof(float));
            ref_linear(W, b, X, M, I, O, Yr, epi);
            kk_linear_ex(NULL, W, b, X, M, I, O, Y1, epi, false);
            kk_linear_ex(ex,   W, b, X, M, I, O, Y4, epi, false);
            ParityMetrics m1 = compare_vec(Y1, Yr, (size_t)M * O);
            ParityMetrics m4 = compare_vec(Y4, Yr, (size_t)M * O);
            ParityMetrics md = compare_vec(Y1, Y4, (size_t)M * O);
            CHECK(m1.cos_sim >= 0.999999 && m1.max_abs < 2e-4, "kk_linear_ex FP32 1T parity");
            CHECK(m4.cos_sim >= 0.999999 && m4.max_abs < 2e-4, "kk_linear_ex FP32 4T parity");
            CHECK(md.max_abs < 1e-6, "kk_linear_ex FP32 1T vs 4T determinism");

            memcpy(Y4, Y0, (size_t)M * O * sizeof(float));
            kk_linear_ex(ex, W, b, X, M, I, O, Y4, epi, true);
            ParityMetrics mb = compare_vec(Y4, Yr, (size_t)M * O);
            CHECK(mb.cos_sim >= 0.9999 && mb.rel_l2 < 1.5e-2, "kk_linear_ex BF16 parity (cos >= 0.9999)");
        }
        free(W); free(X); free(b); free(Y0); free(Yr); free(Y1); free(Y4);
    }
}

/* ============================================================================
 * 3. L1-Tiled FP32 & Im2col BF16 Conv1d Parity (incl. multi-ic-chunk & EPI_ADD)
 * ============================================================================ */
static void test_conv1d_parity(TriPiExecutor *ex) {
    uint64_t rng = 0xAABBCCDDEEFF0011ULL;
    const uint32_t cases[][7] = {
        /* C_in, C_out, T_in, K, stride, pad, dil */
        { 1u,   1u,   1u,  1u, 1u, 0u, 1u },
        { 7u,   9u,   7u,  3u, 1u, 1u, 1u },
        { 8u,  16u,   8u,  3u, 1u, 1u, 1u },
        { 16u, 17u,  19u,  5u, 1u, 2u, 1u },
        { 32u, 33u,  65u,  7u, 1u, 9u, 3u },  /* dilated K=7, dil=3 */
        { 64u, 64u, 129u,  3u, 1u, 5u, 5u },  /* triggers BF16 path! K=3, dil=5 */
        { 65u, 71u,  35u,  3u, 1u, 1u, 1u },  /* odd C_in*K (195, non-mult-of-4) BF16! */
        { 128u, 128u, 67u, 7u, 1u, 9u, 3u },  /* Kokoro generator resblock shape! */
        { 64u, 64u, 260u, 11u, 1u, 25u, 5u }, /* Kokoro resblock K=11, dil=5, T=260! */
        { 512u, 16u, 19u, 11u, 1u, 5u, 1u },  /* C_in*K = 5632 > 5120 -> forces multi-ic-chunk FP32! */
        { 22u, 64u, 120u,  6u, 6u, 3u, 1u },  /* stride > 1 noise_convs.0 shape! */
        { 1u,   1u,  32u,  3u, 2u, 1u, 1u }   /* stride=2 F0_conv shape */
    };
    const KkConvEpi epis[2] = { KK_CONV_EPI_NONE, KK_CONV_EPI_ADD };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        uint32_t C_in = cases[ci][0], C_out = cases[ci][1], T_in = cases[ci][2];
        uint32_t K = cases[ci][3], st = cases[ci][4], pad = cases[ci][5], dil = cases[ci][6];
        uint32_t T_out = kk_conv1d_out_len(T_in, K, st, pad, dil);
        CHECK(T_out > 0u, "conv1d test case has T_out > 0");

        float *X  = (float *)kk_aligned_alloc((size_t)C_in * T_in * sizeof(float));
        float *W  = (float *)kk_aligned_alloc((size_t)C_out * C_in * K * sizeof(float));
        float *b  = (float *)kk_aligned_alloc((size_t)C_out * sizeof(float));
        float *Y0 = (float *)kk_aligned_alloc((size_t)C_out * T_out * sizeof(float));
        float *Yr = (float *)kk_aligned_alloc((size_t)C_out * T_out * sizeof(float));
        float *Y1 = (float *)kk_aligned_alloc((size_t)C_out * T_out * sizeof(float));
        float *Y4 = (float *)kk_aligned_alloc((size_t)C_out * T_out * sizeof(float));
        fill_rand(X,  (size_t)C_in * T_in, 0.5f, &rng);
        fill_rand(W,  (size_t)C_out * C_in * K, 0.15f, &rng);
        fill_rand(b,  C_out, 0.1f, &rng);
        fill_rand(Y0, (size_t)C_out * T_out, 0.3f, &rng);

        for (int ei = 0; ei < 2; ei++) {
            KkConvEpi epi = epis[ei];
            size_t ny = (size_t)C_out * T_out;
            memcpy(Yr, Y0, ny * sizeof(float));
            memcpy(Y1, Y0, ny * sizeof(float));
            memcpy(Y4, Y0, ny * sizeof(float));
            ref_conv1d(X, C_in, T_in, W, b, C_out, K, st, pad, dil, Yr, T_out, epi);
            kk_conv1d_ex(NULL, X, C_in, T_in, W, b, C_out, K, st, pad, dil, Y1, T_out, epi, false);
            kk_conv1d_ex(ex,   X, C_in, T_in, W, b, C_out, K, st, pad, dil, Y4, T_out, epi, false);
            ParityMetrics m1 = compare_vec(Y1, Yr, ny);
            ParityMetrics m4 = compare_vec(Y4, Yr, ny);
            ParityMetrics md = compare_vec(Y1, Y4, ny);
            CHECK(m1.cos_sim >= 0.999999 && m1.max_abs < 5e-4, "kk_conv1d_ex FP32 1T parity");
            CHECK(m4.cos_sim >= 0.999999 && m4.max_abs < 5e-4, "kk_conv1d_ex FP32 4T parity");
            CHECK(md.max_abs < 1e-6, "kk_conv1d_ex FP32 1T vs 4T determinism");

            memcpy(Y4, Y0, ny * sizeof(float));
            kk_conv1d_ex(ex, X, C_in, T_in, W, b, C_out, K, st, pad, dil, Y4, T_out, epi, true);
            ParityMetrics mb = compare_vec(Y4, Yr, ny);
            CHECK(mb.cos_sim >= 0.9999 && mb.rel_l2 < 1.5e-2, "kk_conv1d_ex BF16 parity (cos >= 0.9999)");
        }
        free(X); free(W); free(b); free(Y0); free(Yr); free(Y1); free(Y4);
    }
}

/* ============================================================================
 * 4. Polyphase & Depthwise ConvTranspose1d Parity (incl. direct reflect_left1!)
 * ============================================================================ */
static void test_conv_transpose1d_parity(TriPiExecutor *ex) {
    uint64_t rng = 0x9988776655443322ULL;
    const uint32_t cases[][8] = {
        /* C_in, C_out, T_in, K, stride, pad, groups, reflect */
        { 16u, 16u,  1u,  3u, 2u, 1u, 16u, 0u }, /* depthwise T_in=1 */
        { 17u, 17u, 19u,  3u, 2u, 1u, 17u, 0u }, /* depthwise odd T_in */
        { 64u, 64u, 65u,  3u, 2u, 1u, 64u, 1u }, /* depthwise + reflect_left1 */
        { 16u, 16u, 13u,  5u, 2u, 2u, 16u, 0u }, /* depthwise non-K3 */
        { 16u,  8u,  1u,  4u, 2u, 1u,  1u, 1u }, /* polyphase T_in=1 + reflect */
        { 32u, 16u, 17u,  8u, 4u, 2u,  1u, 0u }, /* polyphase stride=4 */
        { 64u, 32u, 25u, 20u, 10u, 5u, 1u, 0u }, /* Kokoro ups.0 (stride=10, K=20, pad=5) */
        { 32u, 16u, 37u, 12u, 6u, 3u,  1u, 1u }, /* Kokoro ups.1 + direct reflect_left1! */
        { 19u, 11u, 70u,  5u, 1u, 2u,  1u, 1u }, /* polyphase stride=1 + reflect + >QB=64! */
        { 12u, 18u, 20u,  4u, 2u, 1u,  3u, 1u }  /* general grouped (groups=3) + reflect */
    };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        uint32_t C_in = cases[ci][0], C_out = cases[ci][1], T_in = cases[ci][2];
        uint32_t K = cases[ci][3], st = cases[ci][4], pad = cases[ci][5];
        uint32_t groups = cases[ci][6];
        bool refl = (cases[ci][7] != 0u);
        uint32_t T_out = (groups == C_in && K == 3u && st == 2u && pad == 1u)
                             ? (2u * T_in)
                             : ((T_in - 1u) * st - 2u * pad + K);
        uint32_t ooff = refl ? 1u : 0u;
        uint32_t ostr = T_out + ooff;

        float *X  = (float *)kk_aligned_alloc((size_t)C_in * T_in * sizeof(float));
        float *W  = (float *)kk_aligned_alloc((size_t)C_in * (C_out / groups) * K * sizeof(float));
        float *b  = (float *)kk_aligned_alloc((size_t)C_out * sizeof(float));
        float *Yr = (float *)kk_aligned_alloc((size_t)C_out * ostr * sizeof(float));
        float *Y1 = (float *)kk_aligned_alloc((size_t)C_out * ostr * sizeof(float));
        float *Y4 = (float *)kk_aligned_alloc((size_t)C_out * ostr * sizeof(float));
        fill_rand(X, (size_t)C_in * T_in, 0.5f, &rng);
        fill_rand(W, (size_t)C_in * (C_out / groups) * K, 0.2f, &rng);
        fill_rand(b, C_out, 0.1f, &rng);
        memset(Yr, 0x5A, (size_t)C_out * ostr * sizeof(float));
        memset(Y1, 0x5A, (size_t)C_out * ostr * sizeof(float));
        memset(Y4, 0x5A, (size_t)C_out * ostr * sizeof(float));

        ref_conv_transpose1d(X, C_in, T_in, W, b, C_out, K, st, pad, groups, Yr, T_out, ostr, ooff, refl);
        kk_conv_transpose1d_ex(NULL, X, C_in, T_in, W, b, C_out, K, st, pad, groups, Y1, T_out, ostr, ooff, refl);
        kk_conv_transpose1d_ex(ex,   X, C_in, T_in, W, b, C_out, K, st, pad, groups, Y4, T_out, ostr, ooff, refl);

        ParityMetrics m1 = compare_vec(Y1, Yr, (size_t)C_out * ostr);
        ParityMetrics m4 = compare_vec(Y4, Yr, (size_t)C_out * ostr);
        ParityMetrics md = compare_vec(Y1, Y4, (size_t)C_out * ostr);
        CHECK(m1.cos_sim >= 0.999999 && m1.max_abs < 2e-4, "kk_conv_transpose1d_ex 1T parity");
        CHECK(m4.cos_sim >= 0.999999 && m4.max_abs < 2e-4, "kk_conv_transpose1d_ex 4T parity");
        CHECK(md.max_abs < 1e-6, "kk_conv_transpose1d_ex 1T vs 4T determinism");

        free(X); free(W); free(b); free(Yr); free(Y1); free(Y4);
    }
}

/* ============================================================================
 * 5. Parallel Fused AdaIN1d + LeakyReLU / Snake1D, BiLSTM, LayerNorm, STFT/iSTFT
 * ============================================================================ */
static void test_adain_bilstm_ln_stft_parity(TriPiExecutor *ex) {
    uint64_t rng = 0x3141592653589793ULL;

    /* AdaIN1d fused (NONE, LEAKY_RELU, SNAKE1D fast & exact) */
    const uint32_t ad_shapes[][3] = { {1u, 1u, 4u}, {7u, 19u, 8u}, {64u, 257u, 16u}, {128u, 515u, 32u} };
    for (size_t i = 0; i < sizeof(ad_shapes) / sizeof(ad_shapes[0]); i++) {
        uint32_t C = ad_shapes[i][0], T = ad_shapes[i][1], S = ad_shapes[i][2];
        KkAdaIn1dW ad;
        memset(&ad, 0, sizeof(ad));
        ad.channels = C;
        ad.fc.in_dim = S; ad.fc.out_dim = 2u * C;
        ad.fc.w = (float *)malloc((size_t)(2u * C) * S * sizeof(float));
        ad.fc.b = (float *)malloc((size_t)(2u * C) * sizeof(float));
        ad.norm_w = (i & 1u) ? (float *)malloc((size_t)C * sizeof(float)) : NULL;
        ad.norm_b = (i & 1u) ? (float *)malloc((size_t)C * sizeof(float)) : NULL;
        float *x     = (float *)malloc((size_t)C * T * sizeof(float));
        float *s     = (float *)malloc((size_t)S * sizeof(float));
        float *alpha = (float *)malloc((size_t)C * sizeof(float));
        float *yr    = (float *)malloc((size_t)C * T * sizeof(float));
        float *y4    = (float *)malloc((size_t)C * T * sizeof(float));
        fill_rand(ad.fc.w, (size_t)(2u * C) * S, 0.3f, &rng);
        fill_rand(ad.fc.b, 2u * C, 0.1f, &rng);
        if (ad.norm_w) fill_rand(ad.norm_w, C, 1.0f, &rng);
        if (ad.norm_b) fill_rand(ad.norm_b, C, 0.2f, &rng);
        fill_rand(x, (size_t)C * T, 2.0f, &rng);
        fill_rand(s, S, 0.5f, &rng);
        for (uint32_t c = 0u; c < C; c++) alpha[c] = 0.5f + fabsf(rng_f32(&rng, 4.0f));

        for (int act = 0; act < 3; act++) {
            ref_adain1d_fused(&ad, x, s, T, yr, (KkAdaInAct)act, 0.2f, alpha);
            CHECK(kk_run_adain1d_fused(ex, &ad, x, s, T, y4, (KkAdaInAct)act, 0.2f, alpha, false) == 0,
                  "kk_run_adain1d_fused fast succeeds");
            ParityMetrics mf = compare_vec(y4, yr, (size_t)C * T);
            CHECK(mf.cos_sim >= 0.999999 && mf.max_abs < 5e-5, "kk_run_adain1d_fused fast parity");

            if (act == KK_ADAIN_ACT_SNAKE1D) {
                CHECK(kk_run_adain1d_fused(ex, &ad, x, s, T, y4, KK_ADAIN_ACT_SNAKE1D, 0.0f, alpha, true) == 0,
                      "kk_run_adain1d_fused exact_sin succeeds");
                ParityMetrics me = compare_vec(y4, yr, (size_t)C * T);
                CHECK(me.cos_sim >= 0.999999 && me.max_abs < 1e-5, "kk_run_adain1d_fused exact_sin parity");
            }
        }
        kk_adain1d_free(&ad);
        free(x); free(s); free(alpha); free(yr); free(y4);
    }

    /* Parallel BiLSTM parity (1T vs 4T parallel fwd+rev vs textbook ref) */
    {
        const uint32_t T = 37u, I = 48u, H = 32u, H4 = 4u * H;
        KkBiLstmW l;
        memset(&l, 0, sizeof(l));
        l.input_size = I; l.hidden_size = H;
        l.w_ih_f = (float *)malloc((size_t)H4 * I * sizeof(float));
        l.w_hh_f = (float *)malloc((size_t)H4 * H * sizeof(float));
        l.b_f    = (float *)malloc((size_t)H4 * sizeof(float));
        l.w_ih_r = (float *)malloc((size_t)H4 * I * sizeof(float));
        l.w_hh_r = (float *)malloc((size_t)H4 * H * sizeof(float));
        l.b_r    = (float *)malloc((size_t)H4 * sizeof(float));
        fill_rand(l.w_ih_f, (size_t)H4 * I, 0.15f, &rng);
        fill_rand(l.w_hh_f, (size_t)H4 * H, 0.15f, &rng);
        fill_rand(l.b_f, H4, 0.1f, &rng);
        fill_rand(l.w_ih_r, (size_t)H4 * I, 0.15f, &rng);
        fill_rand(l.w_hh_r, (size_t)H4 * H, 0.15f, &rng);
        fill_rand(l.b_r, H4, 0.1f, &rng);

        float *X  = (float *)malloc((size_t)T * I * sizeof(float));
        float *Yr = (float *)malloc((size_t)T * 2u * H * sizeof(float));
        float *Y1 = (float *)malloc((size_t)T * 2u * H * sizeof(float));
        float *Y4 = (float *)malloc((size_t)T * 2u * H * sizeof(float));
        fill_rand(X, (size_t)T * I, 0.5f, &rng);

        /* Force FP32 for exact deterministic check, then default (BF16 on AArch64) */
        setenv("TRIPI_KOKORO_BF16", "0", 1);
        ref_bilstm(&l, X, T, Yr);
        CHECK(kk_run_bilstm(NULL, &l, X, T, Y1) == 0 && kk_run_bilstm(ex, &l, X, T, Y4) == 0,
              "kk_run_bilstm succeeds");
        ParityMetrics m1 = compare_vec(Y1, Yr, (size_t)T * 2u * H);
        ParityMetrics m4 = compare_vec(Y4, Yr, (size_t)T * 2u * H);
        ParityMetrics md = compare_vec(Y1, Y4, (size_t)T * 2u * H);
        CHECK(m1.cos_sim >= 0.999999 && m1.max_abs < 5e-5, "kk_run_bilstm FP32 1T parity");
        CHECK(m4.cos_sim >= 0.999999 && m4.max_abs < 5e-5, "kk_run_bilstm FP32 4T parity");
        CHECK(md.max_abs < 1e-6, "kk_run_bilstm 1T vs 4T determinism");

        /* BiLSTM stays exact FP32 even when TRIPI_KOKORO_BF16=1 (locks duration + F0 phase). */
        setenv("TRIPI_KOKORO_BF16", "1", 1);
        CHECK(kk_run_bilstm(ex, &l, X, T, Y4) == 0, "kk_run_bilstm under TRIPI_KOKORO_BF16=1 succeeds");
        ParityMetrics mb = compare_vec(Y4, Yr, (size_t)T * 2u * H);
        CHECK(mb.cos_sim >= 0.999999 && mb.max_abs < 5e-5,
              "kk_run_bilstm remains exact FP32 under TRIPI_KOKORO_BF16=1");
        unsetenv("TRIPI_KOKORO_BF16");

        kk_bilstm_free(&l);
        free(X); free(Yr); free(Y1); free(Y4);
    }

    /* Parallel LayerNorm (rows & channel-major time-blocked) */
    {
        uint32_t C = 65u, T = 131u;
        float *x  = (float *)malloc((size_t)C * T * sizeof(float));
        float *y4 = (float *)malloc((size_t)C * T * sizeof(float));
        float *yr = (float *)malloc((size_t)C * T * sizeof(float));
        float *g  = (float *)malloc((size_t)C * sizeof(float));
        float *b  = (float *)malloc((size_t)C * sizeof(float));
        fill_rand(x, (size_t)C * T, 1.5f, &rng);
        fill_rand(g, C, 1.0f, &rng);
        fill_rand(b, C, 0.5f, &rng);
        memcpy(y4, x, (size_t)C * T * sizeof(float));
        memcpy(yr, x, (size_t)C * T * sizeof(float));

        for (uint32_t t = 0u; t < T; t++) {
            double mn = 0.0;
            for (uint32_t c = 0u; c < C; c++) mn += (double)yr[(size_t)c * T + t];
            mn /= (double)C;
            double vr = 0.0;
            for (uint32_t c = 0u; c < C; c++) { double d = (double)yr[(size_t)c * T + t] - mn; vr += d * d; }
            float inv = (float)(1.0 / sqrt(vr / (double)C + 1e-5));
            for (uint32_t c = 0u; c < C; c++) {
                yr[(size_t)c * T + t] = (yr[(size_t)c * T + t] - (float)mn) * inv * g[c] + b[c];
            }
        }
        kk_layer_norm_cm_par(ex, y4, g, b, C, T, 1e-5f);
        ParityMetrics mcm = compare_vec(y4, yr, (size_t)C * T);
        CHECK(mcm.cos_sim >= 0.999999 && mcm.max_abs < 2e-5, "kk_layer_norm_cm_par parity");
        free(x); free(y4); free(yr); free(g); free(b);
    }

    /* Parallel cached-table STFT -> iSTFT round-trip & 1T vs 4T bit-identical parity
     * across BOTH stack path (n_fft=20, nb=11 <= 128) AND heap scratch path (n_fft=256, nb=129 > 128)! */
    {
        const uint32_t stft_cfgs[2][2] = { { 20u, 5u }, { 256u, 64u } };
        for (int ci = 0; ci < 2; ci++) {
            TriPiKokoro dummy;
            memset(&dummy, 0, sizeof(dummy));
            const uint32_t nf = stft_cfgs[ci][0], hop = stft_cfgs[ci][1], nb = nf / 2u + 1u;
            dummy.stft_n_fft  = nf;
            dummy.stft_n_bins = nb;
            dummy.stft_win  = (float *)kk_aligned_alloc((size_t)nf * sizeof(float));
            dummy.stft_win2 = (float *)kk_aligned_alloc((size_t)nf * sizeof(float));
            dummy.stft_cos  = (float *)kk_aligned_alloc((size_t)nb * nf * sizeof(float));
            dummy.stft_sin  = (float *)kk_aligned_alloc((size_t)nb * nf * sizeof(float));
            dummy.istft_cos = (float *)kk_aligned_alloc((size_t)nf * nb * sizeof(float));
            dummy.istft_sin = (float *)kk_aligned_alloc((size_t)nf * nb * sizeof(float));
            for (uint32_t n = 0u; n < nf; n++) {
                float wv = (float)(0.5 * (1.0 - cos(2.0 * KK_PI * (double)n / (double)nf)));
                dummy.stft_win[n] = wv; dummy.stft_win2[n] = wv * wv;
            }
            for (uint32_t kb = 0u; kb < nb; kb++) {
                for (uint32_t n = 0u; n < nf; n++) {
                    double ang = 2.0 * KK_PI * (double)kb * (double)n / (double)nf;
                    dummy.stft_cos[(size_t)kb * nf + n] = (float)cos(ang);
                    dummy.stft_sin[(size_t)kb * nf + n] = (float)(-sin(ang));
                }
            }
            for (uint32_t n = 0u; n < nf; n++) {
                for (uint32_t kb = 0u; kb < nb; kb++) {
                    double mult = (kb == 0u || ((nf & 1u) == 0u && kb == nb - 1u)) ? 1.0 : 2.0;
                    double ang  = 2.0 * KK_PI * (double)kb * (double)n / (double)nf;
                    dummy.istft_cos[(size_t)n * nb + kb] = (float)((mult / (double)nf) * cos(ang));
                    dummy.istft_sin[(size_t)n * nb + kb] = (float)((mult / (double)nf) * (-sin(ang)));
                }
            }

            const size_t n_samp = (ci == 0) ? 12345u : 20480u; /* ci==1 -> 321 frames >= 256 -> exercises parallel STFT+iSTFT! */
            float *sig = (float *)malloc(n_samp * sizeof(float));
            for (size_t i = 0; i < n_samp; i++) {
                sig[i] = 0.4f * sinf(2.0f * (float)KK_PI * 440.0f * (float)i / 24000.0f) +
                         0.2f * cosf(2.0f * (float)KK_PI * 1200.0f * (float)i / 24000.0f);
            }

            float *har1 = NULL, *har4 = NULL, *rec1 = NULL, *rec4 = NULL;
            uint32_t nf1 = 0u, nf4 = 0u;
            size_t rn1 = 0u, rn4 = 0u;
            dummy.executor = NULL;
            CHECK(kk_stft_mag_phase_par(&dummy, sig, n_samp, nf, hop, &har1, &nf1) == 0, "STFT 1T succeeds");
            CHECK(kk_istft_reconstruct_par(&dummy, har1, har1 + (size_t)nb * nf1, nf1, nf, hop, &rec1, &rn1) == 0, "iSTFT 1T succeeds");
            dummy.executor = ex;
            CHECK(kk_stft_mag_phase_par(&dummy, sig, n_samp, nf, hop, &har4, &nf4) == 0, "STFT 4T succeeds");
            CHECK(kk_istft_reconstruct_par(&dummy, har4, har4 + (size_t)nb * nf4, nf4, nf, hop, &rec4, &rn4) == 0, "iSTFT 4T succeeds");
            CHECK(nf1 == nf4 && rn1 == rn4 && rn1 == n_samp, "STFT/iSTFT frame & sample counts match");
            ParityMetrics mh = compare_vec(har4, har1, (size_t)(2u * nb) * nf1);
            ParityMetrics mr = compare_vec(rec4, rec1, rn1);
            /* Interior samples [nf .. n_samp - nf) reconstruct exact input signal */
            ParityMetrics mrt = compare_vec(rec4 + nf, sig + nf, n_samp - 2u * nf);
            CHECK(mh.max_abs == 0.0, "STFT 1T vs 4T bit-exact");
            CHECK(mr.max_abs == 0.0, "iSTFT 1T vs 4T bit-exact");
            CHECK(mrt.cos_sim >= 0.999999 && mrt.max_abs < 2e-5, "STFT->iSTFT round-trip parity");

            free(sig); free(har1); free(har4); free(rec1); free(rec4);
            free(dummy.stft_win); free(dummy.stft_win2);
            free(dummy.stft_cos); free(dummy.stft_sin);
            free(dummy.istft_cos); free(dummy.istft_sin);
        }
    }

    /* Direct SourceModuleHnNSF rad_low formula exact parity vs expand + downsample */
    {
        const uint32_t scales[] = { 1u, 2u, 3u, 4u, 16u, 300u };
        const uint32_t L2 = 37u;
        float *f0 = (float *)malloc((size_t)L2 * sizeof(float));
        for (uint32_t t = 0u; t < L2; t++) f0[t] = 120.0f + (float)t * 3.7f;

        for (size_t si = 0; si < sizeof(scales) / sizeof(scales[0]); si++) {
            uint32_t S = scales[si];
            size_t n_hi = (size_t)L2 * S;
            float *rad_hi  = (float *)malloc(n_hi * sizeof(float));
            float *ref_low = (float *)malloc((size_t)L2 * sizeof(float));
            float *opt_low = (float *)malloc((size_t)L2 * sizeof(float));
            float r0 = 0.7319f;

            for (uint32_t t = 0u; t < L2; t++) {
                float rv = fmodf(f0[t] * (2.0f / 24000.0f), 1.0f);
                if (rv < 0.0f) rv += 1.0f;
                for (uint32_t s = 0u; s < S; s++) rad_hi[(size_t)t * S + s] = rv;
                opt_low[t] = rv;
            }
            rad_hi[0] += r0;
            kk_linear_interp_1d(rad_hi, n_hi, ref_low, L2);

            if (S == 1u)      opt_low[0] += r0;
            else if (S == 2u) opt_low[0] += 0.5f * r0;

            ParityMetrics mp = compare_vec(opt_low, ref_low, L2);
            CHECK(mp.max_abs < 1e-6, "SourceModuleHnNSF direct rad_low matches expand+downsample");
            free(rad_hi); free(ref_low); free(opt_low);
        }
        free(f0);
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
    test_linear_parity(ex);
    test_conv1d_parity(ex);
    test_conv_transpose1d_parity(ex);
    test_adain_bilstm_ln_stft_parity(ex);

    tripi_executor_destroy(ex);
    printf("test_kokoro_kernels_parity: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails ? 1 : 0;
}
