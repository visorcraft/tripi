/*
 * Host unit test for Hadamard-rotated KV quantization (HAD3, HAD4, K8V4_HAD)
 * and exact BF16 recent-token ring hybrid KV cache (TriPiKvHybridCache).
 */
#include "tripi_kv.h"
#include "tripi_kv_hadamard.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    tripi_fwht_inplace(q_rot, D);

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
        if (is_rot) tripi_fwht_inplace(o_direct, D);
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

        // Rollback across hot/cold boundary: 2996 -> 2000
        CHECK(tripi_kv_hybrid_rollback(&cache, 2000u) == 0, "%s rollback 2996->2000", modes[m].name);
        CHECK(cache.len == 2000u && cache.cold_len == 2000u,
              "%s rollback across boundary cold_len==2000", modes[m].name);
        float ref_2000[128], out_2000[128];
        ref_attn_head(k_all, v_all, 2000u, kv_heads, 0u, D, q, scale, ref_2000);
        CHECK(tripi_kv_hybrid_attn_head(&cache, 0u, q, scale, out_2000) == 0, "%s attn at 2000", modes[m].name);
        float cos_2000 = vec_cosine(ref_2000, out_2000, (int)D);
        CHECK(cos_2000 >= modes[m].min_cos - 0.002f, "%s rollback-2000 cos=%.6f", modes[m].name, cos_2000);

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

int main(void) {
    test_enums_and_sizes();
    test_fwht_properties();
    test_rotated_domain_kernels();
    test_heavy_outlier_snr();
    test_hybrid_cache_3000_tokens();
    test_error_handling();

    printf("test_kv_hadamard_unit: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
