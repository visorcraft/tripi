/*
 * Host unit test for Hadamard-rotated KV quantization (HAD3, HAD4, K8V4_HAD)
 * and exact BF16 recent-token ring hybrid KV cache (TriPiKvHybridCache).
 */
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#include "tripi_anon_kv.h"
#include "tripi_kv.h"
#include "tripi_kv_hadamard.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__linux__)
#include <sys/mman.h>
#endif

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { \
        fprintf(stderr, "FAIL %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        g_fail++; \
    } \
} while (0)

// Deterministic xorshift64* PRNG + Box-Muller Gaussian
static uint64_t rng_next(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 2685821657736338717ULL;
}

static float rng_uniform(uint64_t *state) {
    return (float)((rng_next(state) >> 40) + 1ULL) * (1.0f / 16777217.0f);
}

static float rng_gauss(uint64_t *state) {
    float u1 = rng_uniform(state);
    float u2 = rng_uniform(state);
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530717958647692f * u2);
}

static float vec_dot(const float *a, const float *b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += (double)a[i] * (double)b[i];
    return (float)s;
}

static float vec_cosine(const float *a, const float *b, int n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; i++) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0f;
    return (float)(dot / sqrt(na * nb));
}

static float compute_snr_db(const float *ref, const float *approx, int n) {
    double sig = 0.0, err = 0.0;
    for (int i = 0; i < n; i++) {
        double r = (double)ref[i];
        double d = r - (double)approx[i];
        sig += r * r;
        err += d * d;
    }
    if (err <= 1e-30) return 100.0f;
    return (float)(10.0 * log10(sig / err));
}

static void ref_attn_head(
    const float *k_all, const float *v_all,
    uint32_t len, uint32_t kv_heads, uint32_t kv_head, uint32_t D,
    const float *q, float scale, float *out
) {
    double *scores = (double *)malloc((size_t)len * sizeof(double));
    double max_s = -1e300;
    for (uint32_t t = 0; t < len; t++) {
        const float *kt = k_all + ((size_t)t * kv_heads + kv_head) * D;
        double dot = 0.0;
        for (uint32_t d = 0; d < D; d++) dot += (double)q[d] * (double)kt[d];
        scores[t] = (double)scale * dot;
        if (scores[t] > max_s) max_s = scores[t];
    }
    double sum_w = 0.0;
    double *acc = (double *)calloc((size_t)D, sizeof(double));
    for (uint32_t t = 0; t < len; t++) {
        double w = exp(scores[t] - max_s);
        sum_w += w;
        const float *vt = v_all + ((size_t)t * kv_heads + kv_head) * D;
        for (uint32_t d = 0; d < D; d++) acc[d] += w * (double)vt[d];
    }
    for (uint32_t d = 0; d < D; d++) out[d] = (float)(acc[d] / sum_w);
    free(scores);
    free(acc);
}

static void test_enums_and_sizes(void) {
    CHECK(TRIPI_KV_F16 == 0, "TRIPI_KV_F16 must be 0");
    CHECK(TRIPI_KV_Q8_0 == 1, "TRIPI_KV_Q8_0 must be 1");
    CHECK(TRIPI_KV_Q4_0 == 2, "TRIPI_KV_Q4_0 must be 2");
    CHECK(TRIPI_KV_HAD4 == 3, "TRIPI_KV_HAD4 must be 3");
    CHECK(TRIPI_KV_HAD3 == 4, "TRIPI_KV_HAD3 must be 4");
    CHECK(TRIPI_KV_K8V4_HAD == 5, "TRIPI_KV_K8V4_HAD must be 5");

    CHECK(tripi_kv_had_head_bytes(128, TRIPI_KV_F16) == 256u, "F16 D=128 == 256B");
    CHECK(tripi_kv_had_head_bytes(128, TRIPI_KV_Q8_0) == 136u, "Q8_0 D=128 == 136B");
    CHECK(tripi_kv_had_head_bytes(128, TRIPI_KV_Q4_0) == 72u, "Q4_0 D=128 == 72B");
    CHECK(tripi_kv_had_head_bytes(128, TRIPI_KV_HAD4) == 72u, "HAD4 D=128 == 72B");
    CHECK(tripi_kv_had_head_bytes(128, TRIPI_KV_HAD3) == 50u, "HAD3 D=128 == 50B");
    CHECK(tripi_kv_had_head_bytes(128, TRIPI_KV_K8V4_HAD) == 0u, "composite K8V4_HAD head_bytes == 0");
    CHECK(tripi_kv_had_head_bytes(96, TRIPI_KV_HAD3) == 0u, "non-pow2 HAD3 rejected");
    CHECK(tripi_kv_had_head_bytes(96, TRIPI_KV_HAD4) == 0u, "non-pow2 HAD4 rejected");

    TriPiKvFormat kf = TRIPI_KV_F16, vf = TRIPI_KV_F16;
    CHECK(tripi_kv_had_resolve_formats(TRIPI_KV_K8V4_HAD, &kf, &vf) == 0 &&
          kf == TRIPI_KV_Q8_0 && vf == TRIPI_KV_HAD4,
          "K8V4_HAD resolves to K=Q8_0, V=HAD4");
    CHECK(tripi_kv_had_resolve_formats(TRIPI_KV_HAD3, &kf, &vf) == 0 &&
          kf == TRIPI_KV_HAD3 && vf == TRIPI_KV_HAD3,
          "HAD3 resolves to K=HAD3, V=HAD3");
    CHECK(tripi_kv_had_resolve_formats(TRIPI_KV_HAD3, NULL, &vf) < 0, "NULL resolve rejected");
}

static void test_fwht_properties(void) {
    uint64_t rng = 0x123456789ABCDEF0ULL;
    const int dims[] = { 32, 64, 128, 256, 512 };
    for (size_t di = 0; di < sizeof(dims) / sizeof(dims[0]); di++) {
        int D = dims[di];
        float a[512], b[512], a_orig[512], b_orig[512];
        for (int i = 0; i < D; i++) {
            a[i] = a_orig[i] = rng_gauss(&rng);
            b[i] = b_orig[i] = rng_gauss(&rng);
        }
        float dot_before = vec_dot(a_orig, b_orig, D);

        CHECK(tripi_fwht_inplace(a, D) == 0, "FWHT(a, D=%d) ok", D);
        CHECK(tripi_fwht_inplace(b, D) == 0, "FWHT(b, D=%d) ok", D);
        float dot_after = vec_dot(a, b, D);
        float dot_err = fabsf(dot_before - dot_after);
        CHECK(dot_err < 1e-5f, "FWHT D=%d dot preservation err=%.3e", D, dot_err);

        // Self-inverse
        CHECK(tripi_fwht_inplace(a, D) == 0, "FWHT(FWHT(a), D=%d) ok", D);
        float max_inv_err = 0.0f;
        for (int i = 0; i < D; i++) {
            float e = fabsf(a[i] - a_orig[i]);
            if (e > max_inv_err) max_inv_err = e;
        }
        CHECK(max_inv_err < 1e-5f, "FWHT D=%d self-inverse max_err=%.3e", D, max_inv_err);
    }

    // Invalid FWHT args
    float tmp[8] = { 0 };
    CHECK(tripi_fwht_inplace(NULL, 32) < 0, "FWHT NULL rejected");
    CHECK(tripi_fwht_inplace(tmp, 0) < 0, "FWHT D=0 rejected");
    CHECK(tripi_fwht_inplace(tmp, -16) < 0, "FWHT D<0 rejected");
    CHECK(tripi_fwht_inplace(tmp, 12) < 0, "FWHT non-pow2 rejected");
}

static void test_rotated_domain_kernels(void) {
    uint64_t rng = 0xCAFEBABE11223344ULL;
    const int D = 128;
    float q[128], q_rot[128], k[128], v[128], k_dq[128], v_dq[128];
    for (int i = 0; i < D; i++) {
        q[i] = q_rot[i] = rng_gauss(&rng);
        k[i] = rng_gauss(&rng);
        v[i] = rng_gauss(&rng);
    }
    tripi_kv_had_rot_fwd(q_rot, D);

    const TriPiKvFormat fmts[] = {
        TRIPI_KV_HAD3, TRIPI_KV_HAD4, TRIPI_KV_Q8_0, TRIPI_KV_Q4_0, TRIPI_KV_F16
    };
    for (size_t fi = 0; fi < sizeof(fmts) / sizeof(fmts[0]); fi++) {
        TriPiKvFormat fmt = fmts[fi];
        uint8_t k_buf[256], v_buf[256];
        CHECK(tripi_kv_had_quant_head(k, D, fmt, k_buf) == 0, "quant k fmt=%d", fmt);
        CHECK(tripi_kv_had_quant_head(v, D, fmt, v_buf) == 0, "quant v fmt=%d", fmt);
        CHECK(tripi_kv_had_dequant_head(k_buf, D, fmt, k_dq) == 0, "dequant k fmt=%d", fmt);
        CHECK(tripi_kv_had_dequant_head(v_buf, D, fmt, v_dq) == 0, "dequant v fmt=%d", fmt);

        int is_rot = (fmt == TRIPI_KV_HAD3 || fmt == TRIPI_KV_HAD4);
        float direct_dot = tripi_kv_had_dot_q_k(is_rot ? q_rot : q, k_buf, D, fmt);
        float ref_dot = vec_dot(q, k_dq, D);
        CHECK(fabsf(direct_dot - ref_dot) < 1e-4f,
              "fmt=%d rotated dot mismatch: direct=%.6f ref=%.6f", fmt, direct_dot, ref_dot);

        float o_direct[128];
        memset(o_direct, 0, sizeof(o_direct));
        float w = 0.37f;
        tripi_kv_had_axpy_v(o_direct, w, v_buf, D, fmt);
        if (is_rot) tripi_kv_had_rot_inv(o_direct, D);
        float max_v_err = 0.0f;
        for (int i = 0; i < D; i++) {
            float e = fabsf(o_direct[i] - w * v_dq[i]);
            if (e > max_v_err) max_v_err = e;
        }
        CHECK(max_v_err < 1e-5f, "fmt=%d rotated axpy max_err=%.3e", fmt, max_v_err);
    }
}

static void test_heavy_outlier_snr(void) {
    // Heavy-outlier channel stress test: Gaussian N(0,1) + 50x outlier channel.
    // Measure SNR on the non-outlier Gaussian signal channels (the channels crushed by
    // plain Q4_0 block scaling when a 50x outlier shares the 32-element block) AND full-vector SNR.
    uint64_t rng = 0xDEADBEEF42424242ULL;
    const int D = 128;
    const int n_trials = 64;

    double q4_nonout_sig = 0.0, q4_nonout_err = 0.0;
    double had3_nonout_sig = 0.0, had3_nonout_err = 0.0;
    double had4_nonout_sig = 0.0, had4_nonout_err = 0.0;

    // Also test a query sensitive to the non-outlier channels vs full vector with outlier
    double q4_full_sig = 0.0, q4_full_err = 0.0;
    double had3_full_sig = 0.0, had3_full_err = 0.0;
    double had4_full_sig = 0.0, had4_full_err = 0.0;

    for (int t = 0; t < n_trials; t++) {
        float x[128], dq_q4[128], dq_had3[128], dq_had4[128];
        uint8_t buf_q4[128], buf_had3[128], buf_had4[128];
        for (int i = 0; i < D; i++) {
            x[i] = rng_gauss(&rng);
        }
        // Inject a 50x outlier channel in block 0 (plus asymmetric secondary outlier in block 0
        // or single 50x outlier in channel 3).
        const int out_idx = 3;
        x[out_idx] = (t & 1) ? 50.0f : -50.0f;

        tripi_kv_had_quant_head(x, D, TRIPI_KV_Q4_0, buf_q4);
        tripi_kv_had_dequant_head(buf_q4, D, TRIPI_KV_Q4_0, dq_q4);

        tripi_kv_had_quant_head(x, D, TRIPI_KV_HAD3, buf_had3);
        tripi_kv_had_dequant_head(buf_had3, D, TRIPI_KV_HAD3, dq_had3);

        tripi_kv_had_quant_head(x, D, TRIPI_KV_HAD4, buf_had4);
        tripi_kv_had_dequant_head(buf_had4, D, TRIPI_KV_HAD4, dq_had4);

        for (int i = 0; i < 32; i++) {
            double r = x[i];
            if (i != out_idx) {
                double e_q4   = r - dq_q4[i];
                double e_had3 = r - dq_had3[i];
                double e_had4 = r - dq_had4[i];
                q4_nonout_sig   += r * r; q4_nonout_err   += e_q4 * e_q4;
                had3_nonout_sig += r * r; had3_nonout_err += e_had3 * e_had3;
                had4_nonout_sig += r * r; had4_nonout_err += e_had4 * e_had4;
            }
        }
        for (int i = 0; i < D; i++) {
            double r = x[i];
            double e_q4   = r - dq_q4[i];
            double e_had3 = r - dq_had3[i];
            double e_had4 = r - dq_had4[i];
            q4_full_sig   += r * r; q4_full_err   += e_q4 * e_q4;
            had3_full_sig += r * r; had3_full_err += e_had3 * e_had3;
            had4_full_sig += r * r; had4_full_err += e_had4 * e_had4;
        }
    }

    float snr_q4_block   = (float)(10.0 * log10(q4_nonout_sig / q4_nonout_err));
    float snr_had3_block = (float)(10.0 * log10(had3_nonout_sig / had3_nonout_err));
    float snr_had4_block = (float)(10.0 * log10(had4_nonout_sig / had4_nonout_err));

    float snr_q4_full   = (float)(10.0 * log10(q4_full_sig / q4_full_err));
    float snr_had3_full = (float)(10.0 * log10(had3_full_sig / had3_full_err));
    float snr_had4_full = (float)(10.0 * log10(had4_full_sig / had4_full_err));

    printf("[outlier-50x] outlier-block non-outlier SNR (dB): Q4_0=%.2f  HAD3=%.2f  HAD4=%.2f\n",
           snr_q4_block, snr_had3_block, snr_had4_block);
    printf("[outlier-50x] full-vector SNR (dB):               Q4_0=%.2f  HAD3=%.2f  HAD4=%.2f\n",
           snr_q4_full, snr_had3_full, snr_had4_full);

    // Also test a 50x outlier pair (+50, +37) in block 0 so Q4_0 suffers full-vector quantization loss too
    float x_pair[128], dq_p_q4[128], dq_p_had3[128], dq_p_had4[128];
    uint8_t bp_q4[128], bp_had3[128], bp_had4[128];
    double p_q4_snr = 0.0, p_had3_snr = 0.0, p_had4_snr = 0.0;
    for (int t = 0; t < n_trials; t++) {
        for (int i = 0; i < D; i++) x_pair[i] = rng_gauss(&rng);
        x_pair[0] = 50.0f;
        x_pair[1] = -47.0f; // opposite sign near-50x outlier in same 32-elem block
        tripi_kv_had_quant_head(x_pair, D, TRIPI_KV_Q4_0, bp_q4);
        tripi_kv_had_dequant_head(bp_q4, D, TRIPI_KV_Q4_0, dq_p_q4);
        tripi_kv_had_quant_head(x_pair, D, TRIPI_KV_HAD3, bp_had3);
        tripi_kv_had_dequant_head(bp_had3, D, TRIPI_KV_HAD3, dq_p_had3);
        tripi_kv_had_quant_head(x_pair, D, TRIPI_KV_HAD4, bp_had4);
        tripi_kv_had_dequant_head(bp_had4, D, TRIPI_KV_HAD4, dq_p_had4);
        p_q4_snr   += compute_snr_db(x_pair, dq_p_q4, D);
        p_had3_snr += compute_snr_db(x_pair, dq_p_had3, D);
        p_had4_snr += compute_snr_db(x_pair, dq_p_had4, D);
    }
    p_q4_snr /= n_trials;
    p_had3_snr /= n_trials;
    p_had4_snr /= n_trials;
    printf("[outlier-pair] full-vector SNR (dB):              Q4_0=%.2f  HAD3=%.2f  HAD4=%.2f\n",
           p_q4_snr, p_had3_snr, p_had4_snr);

    // Also verify pure Gaussian N(0,1) SQNR matches theoretical 3-bit Lloyd-Max (~14.62 dB)
    double g_had3_sig = 0.0, g_had3_err = 0.0;
    double g_had4_sig = 0.0, g_had4_err = 0.0;
    for (int t = 0; t < n_trials; t++) {
        float x[128], dq3[128], dq4[128];
        uint8_t b3[128], b4[128];
        for (int i = 0; i < D; i++) x[i] = rng_gauss(&rng);
        tripi_kv_had_quant_head(x, D, TRIPI_KV_HAD3, b3);
        tripi_kv_had_dequant_head(b3, D, TRIPI_KV_HAD3, dq3);
        tripi_kv_had_quant_head(x, D, TRIPI_KV_HAD4, b4);
        tripi_kv_had_dequant_head(b4, D, TRIPI_KV_HAD4, dq4);
        for (int i = 0; i < D; i++) {
            double r = x[i];
            g_had3_sig += r * r; g_had3_err += (r - dq3[i]) * (r - dq3[i]);
            g_had4_sig += r * r; g_had4_err += (r - dq4[i]) * (r - dq4[i]);
        }
    }
    float snr_gauss_had3 = (float)(10.0 * log10(g_had3_sig / g_had3_err));
    float snr_gauss_had4 = (float)(10.0 * log10(g_had4_sig / g_had4_err));
    printf("[gaussian-D128] SQNR (dB):                        HAD3=%.2f  HAD4=%.2f\n",
           snr_gauss_had3, snr_gauss_had4);

    CHECK(snr_gauss_had3 >= 14.0f,
          "HAD3 Gaussian SQNR %.2f dB must be near 14.62 dB Lloyd-Max optimum", snr_gauss_had3);
    CHECK(snr_gauss_had4 >= 18.0f,
          "HAD4 Gaussian SQNR %.2f dB must be >= 18.0 dB", snr_gauss_had4);
    CHECK(snr_had4_block > snr_q4_block + 10.0f,
          "HAD4 must beat Q4_0 by >10 dB on 50x-outlier block (HAD4=%.2f, Q4_0=%.2f)",
          snr_had4_block, snr_q4_block);
    CHECK(snr_had3_block > snr_q4_block + 2.0f,
          "HAD3 must beat Q4_0 on 50x-outlier block despite 3-bit storage (HAD3=%.2f, Q4_0=%.2f)",
          snr_had3_block, snr_q4_block);
    CHECK(snr_had4_full > snr_q4_full + 5.0f,
          "HAD4 full-vector SNR must beat Q4_0 by >5 dB (HAD4=%.2f, Q4_0=%.2f)",
          snr_had4_full, snr_q4_full);
}

static void test_hybrid_cache_3000_tokens(void) {
    uint64_t rng = 0x9876543210FEDCBAULL;
    const uint32_t T = 3000u;
    const uint32_t kv_heads = 2u;
    const uint32_t D = 128u;
    const uint32_t recent_cap = 256u;
    const float scale = 1.0f / sqrtf((float)D);

    float *k_all = (float *)malloc((size_t)T * kv_heads * D * sizeof(float));
    float *v_all = (float *)malloc((size_t)T * kv_heads * D * sizeof(float));
    CHECK(k_all != NULL && v_all != NULL, "alloc test KV arrays");
    if (!k_all || !v_all) {
        free(k_all);
        free(v_all);
        return;
    }

    // Generate realistic KV trajectories: low-rank topic drift + Gaussian + persistent channel bias
    float chan_bias_k[128], chan_bias_v[128];
    for (uint32_t d = 0; d < D; d++) {
        chan_bias_k[d] = 0.25f * rng_gauss(&rng);
        chan_bias_v[d] = 0.20f * rng_gauss(&rng);
    }
    for (uint32_t t = 0; t < T; t++) {
        float phase = (float)t * 0.01f;
        for (uint32_t h = 0; h < kv_heads; h++) {
            float *kt = k_all + ((size_t)t * kv_heads + h) * D;
            float *vt = v_all + ((size_t)t * kv_heads + h) * D;
            for (uint32_t d = 0; d < D; d++) {
                kt[d] = chan_bias_k[d] + 0.5f * rng_gauss(&rng) + 0.3f * sinf(phase + (float)d * 0.1f);
                vt[d] = chan_bias_v[d] + 0.5f * rng_gauss(&rng) + 0.25f * cosf(phase + (float)d * 0.07f);
            }
        }
    }

    // Query vector
    float q[128];
    for (uint32_t d = 0; d < D; d++) q[d] = rng_gauss(&rng);

    // Exact FP32 reference attention at T = 3000 for head 0 and head 1
    float ref_out0[128], ref_out1[128];
    ref_attn_head(k_all, v_all, T, kv_heads, 0u, D, q, scale, ref_out0);
    ref_attn_head(k_all, v_all, T, kv_heads, 1u, D, q, scale, ref_out1);

    // Test HAD3, HAD4, and K8V4_HAD
    struct {
        const char   *name;
        TriPiKvFormat k_fmt;
        TriPiKvFormat v_fmt;
        float         min_cos;
    } modes[3] = {
        { "HAD3",     TRIPI_KV_HAD3,     TRIPI_KV_HAD3,     0.995f },
        { "HAD4",     TRIPI_KV_HAD4,     TRIPI_KV_HAD4,     0.998f },
        { "K8V4_HAD", TRIPI_KV_K8V4_HAD, TRIPI_KV_K8V4_HAD, 0.998f }
    };

    for (int m = 0; m < 3; m++) {
        TriPiKvHybridCache cache;
        int rc = tripi_kv_hybrid_init(&cache, kv_heads, D, T + 16u, recent_cap,
                                      modes[m].k_fmt, modes[m].v_fmt);
        CHECK(rc == 0, "%s hybrid_init rc=%d", modes[m].name, rc);

        for (uint32_t t = 0; t < T; t++) {
            rc = tripi_kv_hybrid_write_row(
                &cache, t,
                k_all + (size_t)t * kv_heads * D,
                v_all + (size_t)t * kv_heads * D
            );
            if (rc != 0) {
                CHECK(0, "%s write_row failed at t=%u rc=%d", modes[m].name, t, rc);
                break;
            }
        }
        CHECK(cache.len == T, "%s len == %u (got %u)", modes[m].name, T, cache.len);
        CHECK(cache.cold_cap == (T + 16u) - recent_cap,
              "%s legacy init preserves sink_cap=0 cold_cap=%u (got %u)",
              modes[m].name, (T + 16u) - recent_cap, cache.cold_cap);
        CHECK(cache.cold_len == T - recent_cap, "%s cold_len == %u (got %u)",
              modes[m].name, T - recent_cap, cache.cold_len);

        float out0[128], out1[128];
        CHECK(tripi_kv_hybrid_attn_head(&cache, 0u, q, scale, out0) == 0, "%s attn head 0", modes[m].name);
        CHECK(tripi_kv_hybrid_attn_head(&cache, 1u, q, scale, out1) == 0, "%s attn head 1", modes[m].name);

        float cos0 = vec_cosine(ref_out0, out0, (int)D);
        float cos1 = vec_cosine(ref_out1, out1, (int)D);
        printf("[3000-tok %s] cos_head0=%.6f cos_head1=%.6f mem=%zu B\n",
               modes[m].name, cos0, cos1, tripi_kv_hybrid_memory_bytes(&cache));
        CHECK(cos0 >= modes[m].min_cos, "%s head0 cos=%.6f < %.4f", modes[m].name, cos0, modes[m].min_cos);
        CHECK(cos1 >= modes[m].min_cos, "%s head1 cos=%.6f < %.4f", modes[m].name, cos1, modes[m].min_cos);

        // Speculative rollback inside hot ring: 3000 -> 2990
        CHECK(tripi_kv_hybrid_rollback(&cache, 2990u) == 0, "%s rollback 3000->2990", modes[m].name);
        CHECK(cache.len == 2990u && cache.cold_len == T - recent_cap,
              "%s rollback hot state ok", modes[m].name);
        float ref_2990[128], out_2990[128];
        ref_attn_head(k_all, v_all, 2990u, kv_heads, 0u, D, q, scale, ref_2990);
        CHECK(tripi_kv_hybrid_attn_head(&cache, 0u, q, scale, out_2990) == 0, "%s attn after rollback", modes[m].name);
        float cos_rb = vec_cosine(ref_2990, out_2990, (int)D);
        CHECK(cos_rb >= modes[m].min_cos, "%s rollback-2990 cos=%.6f", modes[m].name, cos_rb);

        // Re-append 10 tokens (2990..2999) and verify tree-verify compaction on [2992..2999]
        for (uint32_t t = 2990u; t < T; t++) {
            CHECK(tripi_kv_hybrid_write_row(
                &cache, t,
                k_all + (size_t)t * kv_heads * D,
                v_all + (size_t)t * kv_heads * D
            ) == 0, "%s re-append t=%u", modes[m].name, t);
        }
        // Snapshot exact BF16 rows at {2992, 2994, 2997, 2999} before compaction
        float snap_k[4][256], snap_v[4][256];
        const int32_t keep_offs[4] = { 0, 2, 5, 7 };
        for (int i = 0; i < 4; i++) {
            CHECK(tripi_kv_hybrid_read_row(&cache, 2992u + (uint32_t)keep_offs[i],
                                           snap_k[i], snap_v[i]) == 0,
                  "%s read snap %d", modes[m].name, i);
        }
        CHECK(tripi_kv_hybrid_compact_rows(&cache, 2992u, keep_offs, 4u) == 0,
              "%s compact_rows", modes[m].name);
        CHECK(cache.len == 2996u, "%s compacted len == 2996 (got %u)", modes[m].name, cache.len);
        for (int i = 0; i < 4; i++) {
            float rk[256], rv[256];
            CHECK(tripi_kv_hybrid_read_row(&cache, 2992u + (uint32_t)i, rk, rv) == 0,
                  "%s read compacted %d", modes[m].name, i);
            CHECK(memcmp(rk, snap_k[i], (size_t)kv_heads * D * sizeof(float)) == 0 &&
                  memcmp(rv, snap_v[i], (size_t)kv_heads * D * sizeof(float)) == 0,
                  "%s compacted row %d exact bit-for-bit BF16 match", modes[m].name, i);
        }

        // Rollback across hot/cold boundary: 2996 -> 1500 (strictly inside cold archive)
        CHECK(tripi_kv_hybrid_rollback(&cache, 1500u) == 0, "%s rollback 2996->1500", modes[m].name);
        CHECK(cache.len == 1500u && cache.cold_len == 1500u,
              "%s rollback across boundary cold_len==1500 (got %u)",
              modes[m].name, cache.cold_len);
        float ref_1500[128], out_1500[128];
        ref_attn_head(k_all, v_all, 1500u, kv_heads, 0u, D, q, scale, ref_1500);
        CHECK(tripi_kv_hybrid_attn_head(&cache, 0u, q, scale, out_1500) == 0, "%s attn at 1500", modes[m].name);
        float cos_1500 = vec_cosine(ref_1500, out_1500, (int)D);
        CHECK(cos_1500 >= modes[m].min_cos - 0.002f, "%s rollback-1500 cos=%.6f", modes[m].name, cos_1500);

        tripi_kv_hybrid_free(&cache);
    }

    // Memory compression ratios (pure cold recent_cap=0 vs FP16 baseline)
    const size_t fp16_bytes = (size_t)T * kv_heads * D * 2u * 2u; // K + V in FP16
    TriPiKvHybridCache c_had3, c_had4;
    CHECK(tripi_kv_hybrid_init(&c_had3, kv_heads, D, T, 0u, TRIPI_KV_HAD3, TRIPI_KV_HAD3) == 0,
          "pure-cold HAD3 init");
    CHECK(tripi_kv_hybrid_init(&c_had4, kv_heads, D, T, 0u, TRIPI_KV_HAD4, TRIPI_KV_HAD4) == 0,
          "pure-cold HAD4 init");
    double ratio_had3 = (double)fp16_bytes / (double)tripi_kv_hybrid_memory_bytes(&c_had3);
    double ratio_had4 = (double)fp16_bytes / (double)tripi_kv_hybrid_memory_bytes(&c_had4);
    printf("[compression D=128 T=3000] FP16=%zu B | HAD3=%zu B (%.2fx) | HAD4=%zu B (%.2fx)\n",
           fp16_bytes,
           tripi_kv_hybrid_memory_bytes(&c_had3), ratio_had3,
           tripi_kv_hybrid_memory_bytes(&c_had4), ratio_had4);
    CHECK(ratio_had3 >= 5.0, "HAD3 compression ratio %.2fx >= 5.0x", ratio_had3);
    CHECK(ratio_had4 >= 3.5, "HAD4 compression ratio %.2fx >= 3.5x", ratio_had4);
    tripi_kv_hybrid_free(&c_had3);
    tripi_kv_hybrid_free(&c_had4);

    free(k_all);
    free(v_all);
}

static void test_error_handling(void) {
    TriPiKvHybridCache cache;
    memset(&cache, 0, sizeof(cache));

    CHECK(tripi_kv_hybrid_init(NULL, 2, 128, 64, 16, TRIPI_KV_HAD3, TRIPI_KV_HAD3) < 0, "NULL cache rejected");
    CHECK(tripi_kv_hybrid_init(&cache, 0, 128, 64, 16, TRIPI_KV_HAD3, TRIPI_KV_HAD3) < 0, "0 heads rejected");
    CHECK(tripi_kv_hybrid_init(&cache, 2, 96, 64, 16, TRIPI_KV_HAD3, TRIPI_KV_HAD3) < 0, "non-pow2 HAD3 rejected");
    CHECK(tripi_kv_hybrid_init(&cache, 2, 128, 64, 16, TRIPI_KV_K8V4_HAD, TRIPI_KV_HAD3) < 0, "mismatched K8V4_HAD rejected");

    CHECK(tripi_kv_hybrid_init(&cache, 1, 64, 16, 4, TRIPI_KV_HAD4, TRIPI_KV_HAD4) == 0, "small cache init");
    float row[64];
    for (int i = 0; i < 64; i++) row[i] = (float)i * 0.01f;

    // Empty attention should zero output and succeed
    float out[64];
    for (int i = 0; i < 64; i++) out[i] = 123.0f;
    CHECK(tripi_kv_hybrid_attn_head(&cache, 0, row, 0.125f, out) == 0, "empty attn ok");
    CHECK(out[0] == 0.0f && out[63] == 0.0f, "empty attn zeroes output");

    // Non-sequential write beyond len rejected
    CHECK(tripi_kv_hybrid_write_row(&cache, 1, row, row) < 0, "gap write rejected");
    CHECK(tripi_kv_hybrid_write_row(&cache, 0, row, row) == 0, "write pos 0 ok");
    CHECK(tripi_kv_hybrid_read_row(&cache, 1, out, NULL) < 0, "read beyond len rejected");
    CHECK(tripi_kv_hybrid_rollback(&cache, 2) < 0, "rollback > len rejected");

    // Compact with invalid offset must not mutate cache->len
    int32_t bad_offs[2] = { 0, 5 };
    CHECK(tripi_kv_hybrid_compact_rows(&cache, 0, bad_offs, 2) < 0, "compact bad offset rejected");
    CHECK(cache.len == 1u, "failed compact preserved len");

    // Compact n_keep == 0 truncates to base_pos
    CHECK(tripi_kv_hybrid_compact_rows(&cache, 0, NULL, 0) == 0 && cache.len == 0u,
          "compact n_keep=0 truncates cleanly");

    tripi_kv_hybrid_reset(&cache);
    CHECK(cache.len == 0u && cache.cold_len == 0u, "reset ok");
    CHECK(tripi_kv_hybrid_memory_bytes(NULL) == 0u, "memory_bytes(NULL) == 0");
    tripi_kv_hybrid_free(&cache);
    tripi_kv_hybrid_free(NULL);
}

static void test_had3_norm_matching(void) {
    uint64_t rng = 0x13572468ABCDE001ULL;
    const int D = 128;
    float x[128], dq[128];
    uint8_t buf[64];

    // 1. All-zero vector -> exact zero output (no NaN / div-by-zero)
    memset(x, 0, sizeof(x));
    CHECK(tripi_kv_had_quant_head(x, D, TRIPI_KV_HAD3, buf) == 0, "HAD3 zero quant");
    CHECK(tripi_kv_had_dequant_head(buf, D, TRIPI_KV_HAD3, dq) == 0, "HAD3 zero dequant");
    float zero_err = 0.0f;
    for (int i = 0; i < D; i++) zero_err += fabsf(dq[i]);
    CHECK(zero_err == 0.0f, "HAD3 zero vector exact 0.0 (err=%g)", zero_err);

    // 2. Norm preservation across Gaussian, heavy-tailed, and constant-outlier inputs
    float max_rel_norm_err = 0.0f;
    for (int t = 0; t < 40; t++) {
        for (int i = 0; i < D; i++) {
            float v = rng_gauss(&rng);
            if (t % 3 == 1 && i == (t % D)) v *= 40.0f;       // sharp outlier
            else if (t % 3 == 2)            v = 0.5f + 0.1f * v; // biased non-zero-mean
            x[i] = v;
        }
        CHECK(tripi_kv_had_quant_head(x, D, TRIPI_KV_HAD3, buf) == 0, "HAD3 norm quant t=%d", t);
        CHECK(tripi_kv_had_dequant_head(buf, D, TRIPI_KV_HAD3, dq) == 0, "HAD3 norm dequant t=%d", t);
        float n_in = sqrtf(vec_dot(x, x, D));
        float n_out = sqrtf(vec_dot(dq, dq, D));
        float rel = fabsf(n_out - n_in) / (n_in + 1e-12f);
        if (rel > max_rel_norm_err) max_rel_norm_err = rel;
    }
    printf("[HAD3 norm-match D=128] max_rel_l2_err=%.5f\n", max_rel_norm_err);
    CHECK(max_rel_norm_err < 0.005f, "HAD3 norm-match L2 preservation rel_err=%.5f >= 0.005", max_rel_norm_err);

    // Extreme finite rotated-domain spike where sigma / rms(c) exceeds FP16 max (65504.0f):
    // y[0] = 500000 -> sigma ~ 44194, rms(c) ~ 0.31 -> sigma / rms(c) ~ 142792 > 65504.
    // Must clamp cleanly to FP16 max without producing +/-Inf or NaN on dequant.
    memset(x, 0, sizeof(x));
    x[0] = 500000.0f;
    CHECK(tripi_kv_had_rot_inv(x, D) == 0, "HAD3 overflow rot_inv prep");
    CHECK(tripi_kv_had_quant_head(x, D, TRIPI_KV_HAD3, buf) == 0, "HAD3 overflow quant");
    CHECK(tripi_kv_had_dequant_head(buf, D, TRIPI_KV_HAD3, dq) == 0, "HAD3 overflow dequant");
    float max_abs = 0.0f;
    for (int i = 0; i < D; i++) {
        CHECK(isfinite(dq[i]), "HAD3 large-scale dequant produced non-finite dq[%d]=%g", i, dq[i]);
        if (fabsf(dq[i]) > max_abs) max_abs = fabsf(dq[i]);
    }
    CHECK(max_abs > 1000.0f, "HAD3 large-scale dequant unexpectedly collapsed: max_abs=%g", max_abs);
}

static void test_had4_symmetric_no_clip(void) {
    // Construct a rotated-domain vector with symmetric +/-amax extremes in every 32-elem block.
    // Under asymmetric Q4_0 (d = vmax_signed / -8), the opposite tail clips at +7 (12.5% error!).
    // Under symmetric HAD4 (d = amax / 7, q in [-7, +7]), BOTH +amax and -amax recover with < 0.2% error!
    const int D = 128;
    float y_target[128], x[128], dq[128], y_dq[128];
    uint8_t buf[128];

    for (int i = 0; i < D; i++) {
        y_target[i] = 0.15f * sinf((float)i * 0.31f);
    }
    // Put exact +4.0f and -4.0f extremes inside each 32-element block in rotated domain
    for (int b = 0; b < D / 32; b++) {
        y_target[b * 32 + 0]  = +4.0f;
        y_target[b * 32 + 17] = -4.0f;
    }
    // Inverse-rotate to get input x such that R_fwd(x) == y_target
    memcpy(x, y_target, sizeof(x));
    CHECK(tripi_kv_had_rot_inv(x, D) == 0, "HAD4 rot_inv prep");

    CHECK(tripi_kv_had_quant_head(x, D, TRIPI_KV_HAD4, buf) == 0, "HAD4 quant symmetric extremes");
    CHECK(tripi_kv_had_dequant_head(buf, D, TRIPI_KV_HAD4, dq) == 0, "HAD4 dequant symmetric extremes");
    memcpy(y_dq, dq, sizeof(y_dq));
    CHECK(tripi_kv_had_rot_fwd(y_dq, D) == 0, "HAD4 rot_fwd check");

    float max_pos_err = 0.0f, max_neg_err = 0.0f;
    for (int b = 0; b < D / 32; b++) {
        float ep = fabsf(y_dq[b * 32 + 0]  - 4.0f);
        float en = fabsf(y_dq[b * 32 + 17] - (-4.0f));
        if (ep > max_pos_err) max_pos_err = ep;
        if (en > max_neg_err) max_neg_err = en;
    }
    printf("[HAD4 symmetric +/-4.0] max_pos_err=%.5f max_neg_err=%.5f\n", max_pos_err, max_neg_err);
    CHECK(max_pos_err < 0.01f && max_neg_err < 0.01f,
          "HAD4 symmetric extremes clipped: pos_err=%.5f neg_err=%.5f", max_pos_err, max_neg_err);
}

static void test_sign_flip_and_walsh_outliers(void) {
    uint64_t rng = 0x55AA33CC77EE1199ULL;
    const int dims[] = { 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048 };
    for (size_t di = 0; di < sizeof(dims) / sizeof(dims[0]); di++) {
        int D = dims[di];
        float *a = (float *)malloc((size_t)D * sizeof(float));
        float *b = (float *)malloc((size_t)D * sizeof(float));
        float *a0 = (float *)malloc((size_t)D * sizeof(float));
        CHECK(a && b && a0, "alloc D=%d", D);
        if (!a || !b || !a0) { free(a); free(b); free(a0); continue; }
        for (int i = 0; i < D; i++) {
            a[i] = a0[i] = rng_gauss(&rng);
            b[i] = rng_gauss(&rng);
        }
        float dot_before = vec_dot(a, b, D);
        CHECK(tripi_kv_had_rot_fwd(a, D) == 0, "rot_fwd D=%d", D);
        CHECK(tripi_kv_had_rot_fwd(b, D) == 0, "rot_fwd b D=%d", D);
        float dot_after = vec_dot(a, b, D);
        CHECK(fabsf(dot_after - dot_before) < 1e-3f * (float)D,
              "rot_fwd inner product D=%d: %.5f vs %.5f", D, dot_before, dot_after);
        CHECK(tripi_kv_had_rot_inv(a, D) == 0, "rot_inv D=%d", D);
        float max_err = 0.0f;
        for (int i = 0; i < D; i++) {
            float e = fabsf(a[i] - a0[i]);
            if (e > max_err) max_err = e;
        }
        CHECK(max_err < 1e-5f, "rot_inv(rot_fwd(x)) D=%d max_err=%.3e", D, max_err);
        free(a); free(b); free(a0);
    }

    // Constant vector [1, 1, ..., 1]: plain FWHT concentrates ALL energy into index 0 (= sqrt(128) = 11.31).
    // With deterministic +/-1 sign flip before FWHT, energy spreads evenly (max |y_i| <= 3.5) and
    // both HAD3 and HAD4 achieve high round-trip cosine fidelity!
    const int D = 128;
    float ones[128], y[128], dq3[128], dq4[128];
    uint8_t buf[128];
    for (int i = 0; i < D; i++) ones[i] = 1.0f;
    memcpy(y, ones, sizeof(ones));
    CHECK(tripi_kv_had_rot_fwd(y, D) == 0, "rot_fwd constant vector");
    float max_peak = 0.0f;
    for (int i = 0; i < D; i++) {
        if (fabsf(y[i]) > max_peak) max_peak = fabsf(y[i]);
    }
    CHECK(tripi_kv_had_quant_head(ones, D, TRIPI_KV_HAD3, buf) == 0 &&
          tripi_kv_had_dequant_head(buf, D, TRIPI_KV_HAD3, dq3) == 0, "HAD3 constant roundtrip");
    CHECK(tripi_kv_had_quant_head(ones, D, TRIPI_KV_HAD4, buf) == 0 &&
          tripi_kv_had_dequant_head(buf, D, TRIPI_KV_HAD4, dq4) == 0, "HAD4 constant roundtrip");
    float cos3 = vec_cosine(ones, dq3, D);
    float cos4 = vec_cosine(ones, dq4, D);
    printf("[Walsh constant D=128] signed_peak=%.2f (vs plain 11.31) | HAD3_cos=%.5f | HAD4_cos=%.5f\n",
           max_peak, cos3, cos4);
    CHECK(max_peak < 3.5f, "signed Hadamard peak %.2f >= 3.5", max_peak);
    CHECK(cos3 > 0.985f, "HAD3 constant vector cos=%.5f <= 0.985", cos3);
    CHECK(cos4 > 0.995f, "HAD4 constant vector cos=%.5f <= 0.995", cos4);

    // Invalid args
    float tmp[8] = { 0 };
    CHECK(tripi_kv_had_sign_flip_inplace(NULL, 8) < 0, "sign_flip NULL rejected");
    CHECK(tripi_kv_had_sign_flip_inplace(tmp, 0) < 0, "sign_flip D=0 rejected");
    CHECK(tripi_kv_had_rot_fwd(tmp, 12) < 0, "rot_fwd non-pow2 rejected");
    CHECK(tripi_kv_had_rot_inv(tmp, 12) < 0, "rot_inv non-pow2 rejected");
}

static void test_hybrid_pinned_sinks(void) {
    uint64_t rng = 0x778899AABBCCDDEEULL;
    const uint32_t kv_heads = 2u, D = 64u, sink_cap = 32u, recent_cap = 64u, T = 512u;
    const float scale = 1.0f / sqrtf((float)D);

    float *k_all = (float *)malloc((size_t)T * kv_heads * D * sizeof(float));
    float *v_all = (float *)malloc((size_t)T * kv_heads * D * sizeof(float));
    CHECK(k_all && v_all, "alloc sink test");
    if (!k_all || !v_all) { free(k_all); free(v_all); return; }

    for (uint32_t t = 0u; t < T; t++) {
        for (uint32_t h = 0u; h < kv_heads; h++) {
            float *kt = k_all + ((size_t)t * kv_heads + h) * D;
            float *vt = v_all + ((size_t)t * kv_heads + h) * D;
            for (uint32_t d = 0u; d < D; d++) {
                kt[d] = rng_gauss(&rng) * (t < 4u ? 4.0f : 0.4f); // strong attention sinks at pos 0..3
                vt[d] = rng_gauss(&rng) * (t < 4u ? 3.0f : 0.4f);
            }
        }
    }

    TriPiKvHybridCache cache;
    CHECK(tripi_kv_hybrid_init_ex(&cache, kv_heads, D, T, sink_cap, recent_cap,
                                  TRIPI_KV_HAD3, TRIPI_KV_HAD3) == 0, "init_ex sink=32");
    CHECK(cache.recent_cap == recent_cap &&
          cache.cold_cap == T - sink_cap - recent_cap, "init_ex partition ok");
    const size_t expected_sink_bytes = (size_t)sink_cap * kv_heads * D * sizeof(uint16_t) * 2u;
    CHECK(tripi_kv_hybrid_memory_bytes(&cache) ==
          expected_sink_bytes + cache.k_cold_bytes + cache.v_cold_bytes + cache.k_hot_bytes + cache.v_hot_bytes,
          "memory_bytes includes side-state sink storage");

    for (uint32_t t = 0u; t < T; t++) {
        CHECK(tripi_kv_hybrid_write_row(&cache, t,
                                        k_all + (size_t)t * kv_heads * D,
                                        v_all + (size_t)t * kv_heads * D) == 0,
              "write sink test t=%u", t);
    }
    CHECK(cache.len == T && cache.cold_len == T - sink_cap - recent_cap,
          "sink test counts: len=%u cold_len=%u", cache.len, cache.cold_len);

    // Verify pinned BF16 attention-sink tokens [0..sink_cap) survived T appends unquantized
    for (uint32_t s = 0u; s < sink_cap; s++) {
        float rk[128], rv[128];
        CHECK(tripi_kv_hybrid_read_row(&cache, s, rk, rv) == 0, "read pinned sink %u", s);
        const float *ek = k_all + (size_t)s * kv_heads * D;
        const float *ev = v_all + (size_t)s * kv_heads * D;
        float max_err = 0.0f;
        for (uint32_t j = 0u; j < kv_heads * D; j++) {
            float e1 = fabsf(rk[j] - ek[j]);
            float e2 = fabsf(rv[j] - ev[j]);
            if (e1 > max_err) max_err = e1;
            if (e2 > max_err) max_err = e2;
        }
        CHECK(max_err < 0.06f, "pinned sink %u stayed exact BF16 (max_err=%.4f)", s, max_err);
    }

    // Query aligned with sink token 0 -> attention dominated by pinned BF16 sink must be near-exact!
    float q[64], ref_out[64], out[64];
    memcpy(q, k_all, sizeof(q));
    ref_attn_head(k_all, v_all, T, kv_heads, 0u, D, q, scale, ref_out);
    CHECK(tripi_kv_hybrid_attn_head(&cache, 0u, q, scale, out) == 0, "sink-dominated attn");
    float cos_sink = vec_cosine(ref_out, out, (int)D);
    printf("[pinned-sink P=32 HAD3] sink_dominated_cos=%.6f\n", cos_sink);
    CHECK(cos_sink > 0.9995f, "pinned BF16 sink attention cos=%.6f <= 0.9995", cos_sink);

    // Rollback inside sink region (< sink_cap) and verify cold_len == 0
    CHECK(tripi_kv_hybrid_rollback(&cache, 10u) == 0, "rollback into sink region");
    CHECK(cache.len == 10u && cache.cold_len == 0u, "rollback into sink zeroes cold_len");
    tripi_kv_hybrid_free(&cache);

    // Also verify sink_cap > 0 with recent_cap == 0 (sinks BF16 + everything else directly cold)
    CHECK(tripi_kv_hybrid_init_ex(&cache, kv_heads, D, 128u, 16u, 0u,
                                  TRIPI_KV_HAD3, TRIPI_KV_HAD3) == 0, "init_ex sink=16 recent=0");
    for (uint32_t t = 0u; t < 128u; t++) {
        CHECK(tripi_kv_hybrid_write_row(&cache, t,
                                        k_all + (size_t)t * kv_heads * D,
                                        v_all + (size_t)t * kv_heads * D) == 0,
              "write sink+pure-cold t=%u", t);
    }
    CHECK(cache.len == 128u && cache.cold_len == 112u, "sink=16 recent=0 -> cold_len=112");
    tripi_kv_hybrid_free(&cache);

    free(k_all);
    free(v_all);
}

static void test_lazy_anon_kv_rss_and_dontneed(void) {
    const size_t nbytes = 16u * 1024u * 1024u; // 16 MiB
    size_t map_bytes = 0u;
    uint8_t *buf = (uint8_t *)tripi_anon_kv_alloc(nbytes, &map_bytes);
    CHECK(buf != NULL && map_bytes >= nbytes, "tripi_anon_kv_alloc 16 MiB");
    if (!buf) return;

#if defined(__linux__)
    size_t ps = tripi_anon_kv_page_size();
    size_t npages = map_bytes / ps;
    unsigned char *vec = (unsigned char *)calloc(npages, 1u);
    CHECK(vec != NULL, "alloc mincore vec");
    if (vec) {
        // 1. Fresh lazy mapping must have 0 resident pages
        if (mincore(buf, map_bytes, vec) == 0) {
            size_t res0 = 0u;
            for (size_t i = 0u; i < npages; i++) res0 += (vec[i] & 1u);
            CHECK(res0 == 0u, "fresh anon kv alloc must have 0 resident pages (got %zu)", res0);
        }

        // 2. Touch only first 16 pages (64 KiB on 4K pages): untouched tail stays non-resident
        size_t touch_pages = 16u;
        for (size_t p = 0u; p < touch_pages; p++) {
            buf[p * ps] = (uint8_t)(0xA0u + (p & 0x0Fu));
        }
        if (mincore(buf, map_bytes, vec) == 0) {
            size_t res_touched = 0u, res_tail = 0u;
            for (size_t i = 0u; i < touch_pages; i++) res_touched += (vec[i] & 1u);
            for (size_t i = touch_pages + 16u; i < npages; i++) res_tail += (vec[i] & 1u);
            CHECK(res_touched == touch_pages,
                  "touched pages resident (%zu/%zu)", res_touched, touch_pages);
            CHECK(res_tail == 0u,
                  "untouched tail pages stayed non-resident (got %zu)", res_tail);
        }

        // 3. MADV_DONTNEED releases physical pages back to OS AND returns fresh zero pages
        tripi_anon_kv_dontneed(buf, map_bytes);
        if (mincore(buf, map_bytes, vec) == 0) {
            size_t res_after = 0u;
            for (size_t i = 0u; i < npages; i++) res_after += (vec[i] & 1u);
            CHECK(res_after == 0u, "MADV_DONTNEED released all pages (got %zu resident)", res_after);
        }
        // Verify zero-fill after MADV_DONTNEED
        int nonzero = 0;
        for (size_t p = 0u; p < touch_pages; p++) {
            if (buf[p * ps] != 0u) nonzero++;
        }
        CHECK(nonzero == 0, "MADV_DONTNEED zero-filled %d nonzero pages", nonzero);
        free(vec);
    }
#endif
    tripi_anon_kv_free(buf, map_bytes);
}

static void test_abi_layout_and_legacy_no_sink_theft(void) {
#if defined(__LP64__) || defined(_LP64)
    CHECK(sizeof(TriPiKvHybridCache) == 152u,
          "TriPiKvHybridCache ABI size must be 152 bytes on LP64 (got %zu)",
          sizeof(TriPiKvHybridCache));
#endif

    /* R2 canary guard: verify init/write/read/attn/reset/free never write past 152-byte v2.0 struct! */
    struct {
        TriPiKvHybridCache cache;
        uint8_t            canary[128];
    } guarded;
    memset(&guarded, 0xA5, sizeof(guarded));

    /* R7(b): legacy tripi_kv_hybrid_init(cap=16, recent=4) must preserve sink_cap=0
     * (recent_cap=4, cold_cap=12) and never silently steal 16 tokens as sinks! */
    CHECK(tripi_kv_hybrid_init(&guarded.cache, 1u, 64u, 16u, 4u,
                               TRIPI_KV_HAD4, TRIPI_KV_HAD4) == 0,
          "legacy init(cap=16, recent=4) succeeds");
    CHECK(guarded.cache.recent_cap == 4u && guarded.cache.cold_cap == 12u,
          "R7(b): legacy init did not steal 16 tokens (recent=%u cold=%u)",
          guarded.cache.recent_cap, guarded.cache.cold_cap);

    float row[64], out[64];
    for (int i = 0; i < 64; i++) row[i] = 0.25f * sinf((float)(i + 1));
    for (uint32_t t = 0u; t < 16u; t++) {
        CHECK(tripi_kv_hybrid_write_row(&guarded.cache, t, row, row) == 0, "guarded write %u", t);
    }
    CHECK(guarded.cache.len == 16u && guarded.cache.cold_len == 12u,
          "legacy init filled 12 cold + 4 hot (len=%u cold=%u)",
          guarded.cache.len, guarded.cache.cold_len);
    CHECK(tripi_kv_hybrid_read_row(&guarded.cache, 0u, out, NULL) == 0, "guarded read");
    CHECK(tripi_kv_hybrid_attn_head(&guarded.cache, 0u, row, 0.125f, out) == 0, "guarded attn");
    tripi_kv_hybrid_reset(&guarded.cache);
    tripi_kv_hybrid_free(&guarded.cache);

    int canary_corrupt = 0;
    for (size_t i = 0u; i < sizeof(guarded.canary); i++) {
        if (guarded.canary[i] != 0xA5u) canary_corrupt++;
    }
    CHECK(canary_corrupt == 0,
          "v2.0 152-byte TriPiKvHybridCache tail canary corrupted (%d bytes)", canary_corrupt);

    /* Exercise internal side-state open-addressed hash table growth, rehash, and backward-shift delete */
    enum { N_CHURN = 200 };
    TriPiKvHybridCache *arr = (TriPiKvHybridCache *)calloc(N_CHURN, sizeof(*arr));
    CHECK(arr != NULL, "alloc side-state churn array");
    if (arr) {
        for (int i = 0; i < N_CHURN; i++) {
            uint32_t sc = (uint32_t)(i % 5);
            CHECK(tripi_kv_hybrid_init_ex(&arr[i], 1u, 32u, 16u, sc, 4u,
                                          TRIPI_KV_HAD4, TRIPI_KV_HAD4) == 0,
                  "churn init_ex %d", i);
            CHECK(tripi_kv_hybrid_write_row(&arr[i], 0u, row, row) == 0, "churn write %d", i);
        }
        /* Free in scrambled stride order (coprime to 200) to stress backward-shift probing */
        for (int k = 0; k < N_CHURN; k++) {
            int idx = (k * 73) % N_CHURN;
            CHECK(tripi_kv_hybrid_read_row(&arr[idx], 0u, out, NULL) == 0, "churn read %d", idx);
            tripi_kv_hybrid_free(&arr[idx]);
        }
        free(arr);
    }
}

static void test_had4_fp16_clamp_nonfinite_and_subnormal_rounding(void) {
    const int D = 128;
    float x[128], dq[128];
    uint8_t buf[256];

    /* 1. R5: HAD4 large finite rotated-domain spikes (> 7 * 65504 = 458528 and 1e30f):
     *    scale must clamp cleanly to <= 65504.0f and saturate before lrintf() with zero NaN/Inf/UB! */
    const float spikes[2] = { 500000.0f, 1.0e30f };
    for (int s = 0; s < 2; s++) {
        memset(x, 0, sizeof(x));
        x[0] = spikes[s];
        x[17] = -spikes[s] * 0.5f;
        CHECK(tripi_kv_had_rot_inv(x, D) == 0, "HAD4 spike %d rot_inv", s);
        CHECK(tripi_kv_had_quant_head(x, D, TRIPI_KV_HAD4, buf) == 0, "HAD4 spike %d quant", s);
        CHECK(tripi_kv_had_dequant_head(buf, D, TRIPI_KV_HAD4, dq) == 0, "HAD4 spike %d dequant", s);
        float max_abs = 0.0f;
        for (int i = 0; i < D; i++) {
            CHECK(isfinite(dq[i]), "HAD4 spike %d produced nonfinite dq[%d]=%g", s, i, dq[i]);
            if (fabsf(dq[i]) > max_abs) max_abs = fabsf(dq[i]);
        }
        CHECK(max_abs > 1000.0f, "HAD4 spike %d collapsed unexpectedly (max_abs=%g)", s, max_abs);
    }

    /* 2. R5: HAD4 nonfinite inputs (NaN, +Inf, -Inf) must produce identical finite zero output */
    const float bad_vals[3] = { NAN, INFINITY, -INFINITY };
    for (int b = 0; b < 3; b++) {
        for (int i = 0; i < D; i++) x[i] = (float)(i + 1) * 0.01f;
        x[5] = bad_vals[b];
        CHECK(tripi_kv_had_quant_head(x, D, TRIPI_KV_HAD4, buf) == 0, "HAD4 nonfinite %d quant", b);
        CHECK(tripi_kv_had_dequant_head(buf, D, TRIPI_KV_HAD4, dq) == 0, "HAD4 nonfinite %d dequant", b);
        for (int i = 0; i < D; i++) {
            CHECK(isfinite(dq[i]) && dq[i] == 0.0f,
                  "HAD4 nonfinite %d expected finite 0.0 at [%d], got %g", b, i, dq[i]);
        }
    }

    /* 3. Codex New #2: kv_fp32_to_fp16 IEEE-754 subnormal rounding at unbiased exponent -25 */
    const float min_sub = ldexpf(1.0f, -24); /* 2^-24 == FP16 0x0001 */
    float f_in[8] = {
        0.75f * min_sub,                     /* > 0.5*2^-24 -> 0x0001 */
        -0.75f * min_sub,                    /* < -0.5*2^-24 -> 0x8001 */
        nextafterf(0.5f * min_sub, 1.0f),    /* smallest float strictly > 2^-25 -> 0x0001 */
        0.5f * min_sub,                      /* exact halfway tie to even 0 -> 0x0000 */
        -0.5f * min_sub,                     /* exact negative tie to even -0 -> 0x8000 */
        0.25f * min_sub,                     /* unbiased -26 < -25 -> 0x0000 */
        1.0f * min_sub,                      /* exact min subnormal -> 0x0001 */
        1.5f * min_sub                       /* tie between 1 (odd) and 2 (even) -> 0x0002 */
    };
    const uint16_t expected_h[8] = {
        0x0001u, 0x8001u, 0x0001u, 0x0000u, 0x8000u, 0x0000u, 0x0001u, 0x0002u
    };
    uint16_t h_out[8];
    CHECK(tripi_kv_had_quant_head(f_in, 8, TRIPI_KV_F16, h_out) == 0, "F16 subnormal quant");
    for (int i = 0; i < 8; i++) {
        CHECK(h_out[i] == expected_h[i],
              "FP16 subnormal case %d: got 0x%04x want 0x%04x", i, h_out[i], expected_h[i]);
    }
}

static int count_self_maps_lines(void) {
#if defined(__linux__)
    FILE *fp = fopen("/proc/self/maps", "r");
    if (!fp) return -1;
    int lines = 0;
    char buf[512];
    while (fgets(buf, sizeof(buf), fp) != NULL) lines++;
    fclose(fp);
    return lines;
#else
    return -1;
#endif
}

static void test_m5_reinit_transactional_and_oom_preserves_cache(void) {
    /* 1. Repeated in-place re-init on same address must unmap ALL 6 old buffers
     *    (k/v_sink + k/v_cold + k/v_hot) with zero VMA/anon-mmap leak! */
    TriPiKvHybridCache cache;
    memset(&cache, 0, sizeof(cache));
    float row_k[2 * 64], row_v[2 * 64], out_k[2 * 64], out_v[2 * 64];
    for (int i = 0; i < 2 * 64; i++) {
        row_k[i] = 0.05f * (float)(i + 1);
        row_v[i] = -0.04f * (float)(i + 1);
    }

    /* Warm up once so any initial runtime mappings settle */
    CHECK(tripi_kv_hybrid_init_ex(&cache, 2u, 64u, 64u, 8u, 16u,
                                  TRIPI_KV_HAD4, TRIPI_KV_HAD4) == 0,
          "M5: initial init_ex");
    int maps_before = count_self_maps_lines();

    for (int iter = 0; iter < 50; iter++) {
        uint32_t cap = (iter % 2 == 0) ? 96u : 64u;
        uint32_t sc  = (iter % 3 == 0) ? 8u  : 4u;
        uint32_t rc  = (iter % 2 == 0) ? 24u : 16u;
        CHECK(tripi_kv_hybrid_init_ex(&cache, 2u, 64u, cap, sc, rc,
                                      TRIPI_KV_HAD4, TRIPI_KV_HAD4) == 0,
              "M5: re-init iteration %d", iter);
        CHECK(tripi_kv_hybrid_write_row(&cache, 0u, row_k, row_v) == 0,
              "M5: write after re-init %d", iter);
    }
    int maps_after = count_self_maps_lines();
    if (maps_before > 0 && maps_after > 0) {
        /* Without unmapping cold+hot on re-init, 50 iterations leak ~200 VMAs. */
        CHECK(maps_after - maps_before < 20,
              "M5: re-init leaked anon-mmap VMAs (before=%d after=%d delta=%d)",
              maps_before, maps_after, maps_after - maps_before);
    }

    /* 2. Transactional preservation on invalid args (-1) AND OOM (-2) [B-E4]:
     *    Populate sink [0..3], cold [4..7], hot [8..11], then fail re-init! */
    CHECK(tripi_kv_hybrid_init_ex(&cache, 2u, 64u, 16u, 4u, 4u,
                                  TRIPI_KV_Q8_0, TRIPI_KV_Q8_0) == 0,
          "M5/B-E4: init populated cache");
    for (uint32_t pos = 0u; pos < 12u; pos++) {
        for (int i = 0; i < 2 * 64; i++) {
            row_k[i] = (float)(pos + 1u) + 0.01f * (float)i;
            row_v[i] = -((float)(pos + 1u) + 0.02f * (float)i);
        }
        CHECK(tripi_kv_hybrid_write_row(&cache, pos, row_k, row_v) == 0,
              "M5/B-E4: populate row %u", pos);
    }
    const TriPiKvHybridCache saved_hdr = cache;
    const size_t saved_mem = tripi_kv_hybrid_memory_bytes(&cache);
    CHECK(cache.len == 12u && cache.cold_len == 4u, "M5/B-E4: pre-failure len/cold_len");

    /* Invalid-arg re-init must return -1 and leave existing *cache & side-state untouched */
    CHECK(tripi_kv_hybrid_init_ex(&cache, 2u, 0u, 16u, 4u, 4u,
                                  TRIPI_KV_Q8_0, TRIPI_KV_Q8_0) == -1,
          "M5: invalid-arg re-init returns -1");
    CHECK(memcmp(&cache, &saved_hdr, sizeof(cache)) == 0 &&
          tripi_kv_hybrid_memory_bytes(&cache) == saved_mem,
          "M5: invalid-arg re-init leaves cache & side-state untouched");

    /* B-E4 OOM case A: cold allocation fails mmap -> returns -2, preserves old cache */
    CHECK(tripi_kv_hybrid_init_ex(&cache, 1u << 18, 128u, 1u << 26, 0u, 0u,
                                  TRIPI_KV_Q8_0, TRIPI_KV_Q8_0) == -2,
          "B-E4: huge cold anon-mmap triggers OOM (-2)");
    CHECK(memcmp(&cache, &saved_hdr, sizeof(cache)) == 0 &&
          tripi_kv_hybrid_memory_bytes(&cache) == saved_mem,
          "B-E4: cold OOM preserves existing cache struct & side-state");

    /* B-E4 OOM case B: cold alloc succeeds (1 token), hot alloc fails mmap -> unwinds new cold & preserves old cache! */
    CHECK(tripi_kv_hybrid_init_ex(&cache, 1u << 16, 64u, (1u << 26) + 2u, 1u, 1u << 26,
                                  TRIPI_KV_Q8_0, TRIPI_KV_Q8_0) == -2,
          "B-E4: partial alloc (cold ok, hot huge) triggers OOM (-2)");
    CHECK(memcmp(&cache, &saved_hdr, sizeof(cache)) == 0 &&
          tripi_kv_hybrid_memory_bytes(&cache) == saved_mem,
          "B-E4: partial OOM preserves existing cache struct & side-state");

    /* Verify ALL 12 rows (sink 0..3, cold 4..7, hot 8..11) still read back accurately! */
    for (uint32_t pos = 0u; pos < 12u; pos++) {
        CHECK(tripi_kv_hybrid_read_row(&cache, pos, out_k, out_v) == 0,
              "B-E4: read preserved row %u after failed re-inits", pos);
        float exp_k0 = (float)(pos + 1u);
        float exp_v0 = -(float)(pos + 1u);
        CHECK(fabsf(out_k[0] - exp_k0) < 0.25f && fabsf(out_v[0] - exp_v0) < 0.25f,
              "B-E4: preserved row %u values intact (got k=%.3f v=%.3f want %.1f/%.1f)",
              pos, out_k[0], out_v[0], exp_k0, exp_v0);
    }

    tripi_kv_hybrid_free(&cache);
    CHECK(cache.k_cold_data == NULL && cache.k_hot_data == NULL && cache.len == 0u,
          "M5: final free zeroes cache cleanly");
}

int main(void) {
    test_enums_and_sizes();
    test_fwht_properties();
    test_rotated_domain_kernels();
    test_heavy_outlier_snr();
    test_had3_norm_matching();
    test_had4_symmetric_no_clip();
    test_sign_flip_and_walsh_outliers();
    test_hybrid_cache_3000_tokens();
    test_hybrid_pinned_sinks();
    test_abi_layout_and_legacy_no_sink_theft();
    test_had4_fp16_clamp_nonfinite_and_subnormal_rounding();
    test_lazy_anon_kv_rss_and_dontneed();
    test_m5_reinit_transactional_and_oom_preserves_cache();
    test_error_handling();

    printf("test_kv_hadamard_unit: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
