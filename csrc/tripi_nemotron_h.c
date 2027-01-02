/*
 * tripi_nemotron_h.c - Native C11 implementation of NVIDIA Nemotron-H MoE
 * (nvidia/Nemotron-Labs-Cascade-3-30B-A3B, general.architecture = nemotron_h_moe).
 *
 * Verified GGUF tensor mapping (Cha0tikdxv/Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_M-GGUF):
 *   Global:
 *     token_embd.weight             [H, V]
 *     output_norm.weight            [H]
 *     output.weight                 [H, V]
 *   Mamba-2 SSM layer ('M', blk.{i}.*):
 *     blk.{i}.attn_norm.weight      [H]
 *     blk.{i}.ssm_in.weight         [H, 2*inner + 2*n_groups*state + ssm_n_heads]
 *     blk.{i}.ssm_conv1d.weight     [d_conv, conv_dim]   (conv_dim = inner + 2*n_groups*state)
 *     blk.{i}.ssm_conv1d.bias       [conv_dim]
 *     blk.{i}.ssm_dt.bias           [ssm_n_heads]
 *     blk.{i}.ssm_a                 [1, ssm_n_heads]     (stored negative: -exp(A_log))
 *     blk.{i}.ssm_d                 [1, ssm_n_heads]
 *     blk.{i}.ssm_norm.weight       [inner/n_groups, n_groups]
 *     blk.{i}.ssm_out.weight        [inner, H]
 *   Sparse MoE layer ('E', blk.{i}.*):
 *     blk.{i}.attn_norm.weight      [H]
 *     blk.{i}.ffn_gate_inp.weight   [H, n_experts]
 *     blk.{i}.exp_probs_b.bias      [n_experts]          (e_score_correction_bias)
 *     blk.{i}.ffn_up_exps.weight    [H, moe_ff, n_experts]
 *     blk.{i}.ffn_down_exps.weight  [moe_ff, H, n_experts]
 *     blk.{i}.ffn_up_shexp.weight   [H, shared_ff]
 *     blk.{i}.ffn_down_shexp.weight [shared_ff, H]
 *   GQA Attention layer ('*', blk.{i}.*):
 *     blk.{i}.attn_norm.weight      [H]
 *     blk.{i}.attn_q.weight         [H, n_heads * head_dim]
 *     blk.{i}.attn_k.weight         [H, n_kv_heads * head_dim]
 *     blk.{i}.attn_v.weight         [H, n_kv_heads * head_dim]
 *     blk.{i}.attn_output.weight    [n_heads * head_dim, H]
 */
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "tripi_nemotron_h.h"
#include "tripi_anon_kv.h"

#include "tripi_executor.h"
#include "tripi_hybrid_cache.h"
#include "tripi_math_neon.h"

#include <ctype.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <immintrin.h>
#endif
#if !defined(__ARM_NEON) && !defined(__SSE2__)
/* Portable scalar fallback when neither NEON nor SSE2 is available. */
#endif
#if defined(__ARM_NEON) || defined(__SSE2__)
#define NH_KQUANT_SIMD 1
#else
#define NH_KQUANT_SIMD 0
#endif

/* ============================================================================
 * Utilities & Timing
 * ============================================================================ */

static void nh_set_err(char *err_buf, size_t err_cap, const char *fmt, ...) {
    if (!err_buf || err_cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err_buf, err_cap, fmt, ap);
    va_end(ap);
}

static double nh_now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline float nh_silu(float x) {
    return x / (1.0f + expf(-x));
}

static inline float nh_sigmoid(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + expf(-x));
    }
    float e = expf(x);
    return e / (1.0f + e);
}

static inline float nh_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

/* IEEE 754 binary16 <-> float32 conversions */
static inline float nh_fp16_to_f32(uint16_t h) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    float16_t hf;
    memcpy(&hf, &h, sizeof(hf));
    return (float)hf;
#else
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
#endif
}

static inline uint16_t nh_f32_to_fp16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t absx = x & 0x7FFFFFFFu;
    if (absx >= 0x47800000u) {
        if (absx > 0x7F800000u) return (uint16_t)(sign | 0x7E00u); /* NaN */
        return (uint16_t)(sign | 0x7C00u); /* Inf */
    }
    if (absx < 0x38800000u) {
        if (absx < 0x33000000u) return (uint16_t)sign; /* underflow to 0 */
        uint32_t e = (absx >> 23);
        uint32_t m = (absx & 0x007FFFFFu) | 0x00800000u;
        uint32_t shift = 126u - e;
        uint32_t h_m = (m + (1u << (shift - 1u))) >> shift;
        return (uint16_t)(sign | h_m);
    }
    uint32_t h_e = ((absx >> 23) - 112u) << 10;
    uint32_t h_m = ((absx & 0x007FFFFFu) + 0x00001000u) >> 13;
    return (uint16_t)(sign | (h_e + h_m));
}

static inline float nh_bf16_to_f32(uint16_t b) {
    uint32_t bits = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline uint16_t nh_rd_u16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint32_t nh_rd_u32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

/* ============================================================================
 * Owned TriPiExecutor Worker Pool Adapter
 * ============================================================================ */

typedef void (*TriPiNhWorkFn)(void *arg, int32_t start, int32_t end, int32_t tid);

typedef struct {
    int32_t        n_threads;
    TriPiExecutor *exec;
} TriPiNhPool;

typedef struct {
    TriPiNhWorkFn fn;
    void         *arg;
    int32_t       n_items;
} TriPiNhExecCtx;

static void nh_pool_exec_adapter(int tid, int nt, void *raw) {
    const TriPiNhExecCtx *c = (const TriPiNhExecCtx *)raw;
    int32_t chunk = (c->n_items + nt - 1) / nt;
    int32_t s = tid * chunk;
    int32_t e = s + chunk;
    if (e > c->n_items) e = c->n_items;
    if (s < e) {
        c->fn(c->arg, s, e, tid);
    }
}

static TriPiNhPool *nh_pool_create(int32_t n_threads) {
    if (n_threads <= 1) return NULL;
    if (n_threads > TRIPI_EXEC_MAX_THREADS) n_threads = TRIPI_EXEC_MAX_THREADS;
    TriPiNhPool *p = (TriPiNhPool *)calloc(1, sizeof(*p));
    if (!p) return NULL;

    TriPiExecutorConfig cfg;
    tripi_executor_config_default(&cfg);
    cfg.n_threads  = (int)n_threads;
    cfg.pin_caller = false;

    p->exec = tripi_executor_create(&cfg);
    if (!p->exec) {
        free(p);
        return NULL;
    }
    p->n_threads = (int32_t)tripi_executor_get_spawned_threads(p->exec);
    return p;
}

static void nh_pool_destroy(TriPiNhPool *p) {
    if (!p) return;
    tripi_executor_destroy(p->exec);
    free(p);
}

static void nh_pool_run(TriPiNhPool *p, TriPiNhWorkFn fn, void *arg, int32_t n_items) {
    if (n_items <= 0) return;
    if (!p || !p->exec || p->n_threads <= 1 || n_items < p->n_threads * 2) {
        fn(arg, 0, n_items, 0);
        return;
    }
    TriPiNhExecCtx ctx = { fn, arg, n_items };
    tripi_executor_dispatch(p->exec, nh_pool_exec_adapter, &ctx);
}

/* ============================================================================
 * Quantized Row Dot-Product & Dequantization (NEON + Portable C11)
 * ============================================================================ */

static inline float nh_dot_f32(const float *a, const float *b, int32_t n) {
    int32_t i = 0;
#if defined(__ARM_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; i + 8 <= n; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i),     vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i]     * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float sum = (s0 + s1) + (s2 + s3);
#endif
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
}

static float nh_dot_f16_row(const uint8_t *row, const float *x, int32_t n) {
    float sum = 0.0f;
    for (int32_t i = 0; i < n; i++) {
        sum += nh_fp16_to_f32(nh_rd_u16(row + (size_t)i * 2)) * x[i];
    }
    return sum;
}

static float nh_dot_bf16_row(const uint8_t *row, const float *x, int32_t n) {
    float sum = 0.0f;
    for (int32_t i = 0; i < n; i++) {
        sum += nh_bf16_to_f32(nh_rd_u16(row + (size_t)i * 2)) * x[i];
    }
    return sum;
}

/* GGML Q4_0: 32 elems / 18 bytes */
static float nh_dot_q4_0_row(const uint8_t *row, const float *x, int32_t n) {
    const int32_t nb = n / 32;
    float sum = 0.0f;
    for (int32_t b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * 18;
        const float d = nh_fp16_to_f32(nh_rd_u16(blk));
        const uint8_t *qs = blk + 2;
        const float *xb = x + b * 32;
        float bsum = 0.0f;
        for (int j = 0; j < 16; j++) {
            int q0 = (int)(qs[j] & 0x0Fu) - 8;
            int q1 = (int)(qs[j] >> 4)    - 8;
            bsum += (float)q0 * xb[j] + (float)q1 * xb[j + 16];
        }
        sum += d * bsum;
    }
    return sum;
}

/* GGML Q5_0: 32 elems / 22 bytes */
static float nh_dot_q5_0_row(const uint8_t *row, const float *x, int32_t n) {
    const int32_t nb = n / 32;
    float sum = 0.0f;
    for (int32_t b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * 22;
        const float d = nh_fp16_to_f32(nh_rd_u16(blk));
        const uint32_t qh = nh_rd_u32(blk + 2);
        const uint8_t *qs = blk + 6;
        const float *xb = x + b * 32;
        float bsum = 0.0f;
        for (int j = 0; j < 16; j++) {
            uint32_t xh0 = ((qh >> j) & 1u) << 4;
            uint32_t xh1 = ((qh >> (j + 16)) & 1u) << 4;
            int q0 = (int)((qs[j] & 0x0Fu) | xh0) - 16;
            int q1 = (int)((qs[j] >> 4)    | xh1) - 16;
            bsum += (float)q0 * xb[j] + (float)q1 * xb[j + 16];
        }
        sum += d * bsum;
    }
    return sum;
}

/* GGML Q8_0: 32 elems / 34 bytes */
static float nh_dot_q8_0_row(const uint8_t *row, const float *x, int32_t n) {
    const int32_t nb = n / 32;
    float sum = 0.0f;
    for (int32_t b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * 34;
        const float d = nh_fp16_to_f32(nh_rd_u16(blk));
        const int8_t *qs = (const int8_t *)(blk + 2);
        const float *xb = x + b * 32;
#if defined(__ARM_NEON)
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (int j = 0; j < 32; j += 8) {
            int8x8_t q8 = vld1_s8(qs + j);
            int16x8_t q16 = vmovl_s8(q8);
            float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
            float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
            acc = vfmaq_f32(acc, f0, vld1q_f32(xb + j));
            acc = vfmaq_f32(acc, f1, vld1q_f32(xb + j + 4));
        }
        sum += d * vaddvq_f32(acc);
#else
        float bsum = 0.0f;
        for (int j = 0; j < 32; j++) {
            bsum += (float)qs[j] * xb[j];
        }
        sum += d * bsum;
#endif
    }
    return sum;
}

static inline void nh_get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)  | ((q[j]     >> 6) << 4));
    }
}

#include "tripi_nh_quant.inc"

static float nh_dot_q4_k_row_scalar(const uint8_t *row, const float *x, int32_t n) {
    const int32_t nb = n / 256;
    float sum = 0.0f;
    for (int32_t b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * 144;
        const float d    = nh_fp16_to_f32(nh_rd_u16(blk));
        const float dmin = nh_fp16_to_f32(nh_rd_u16(blk + 2));
        const uint8_t *scales = blk + 4;
        const uint8_t *qs = blk + 16;
        const float *xb = x + b * 256;

        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc0, m0, sc1, m1;
            nh_get_scale_min_k4(is + 0, scales, &sc0, &m0);
            nh_get_scale_min_k4(is + 1, scales, &sc1, &m1);
            const float d1 = d * (float)sc0, min1 = dmin * (float)m0;
            const float d2 = d * (float)sc1, min2 = dmin * (float)m1;
            float s1 = 0.0f, x1 = 0.0f, s2 = 0.0f, x2 = 0.0f;
            for (int l = 0; l < 32; l++) {
                float xv0 = xb[j + l];
                float xv1 = xb[j + 32 + l];
                s1 += (float)(qs[l] & 0x0Fu) * xv0;
                x1 += xv0;
                s2 += (float)(qs[l] >> 4) * xv1;
                x2 += xv1;
            }
            sum += d1 * s1 - min1 * x1 + d2 * s2 - min2 * x2;
            qs += 32;
            is += 2;
        }
    }
    return sum;
}

/* GGML Q4_K: 256 elems / 144 bytes. SIMD path keeps the scalar f32 math. */
static float nh_dot_q4_k_row(const uint8_t *row, const float *x, int32_t n) {
#if !NH_KQUANT_SIMD
    return nh_dot_q4_k_row_scalar(row, x, n);
#else
    const int32_t nb = n / 256;
    float sum = 0.0f;
    for (int32_t b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * 144;
        const float d    = nh_fp16_to_f32(nh_rd_u16(blk));
        const float dmin = nh_fp16_to_f32(nh_rd_u16(blk + 2));
        const uint8_t *scales = blk + 4;
        const uint8_t *qs = blk + 16;
        const float *xb = x + b * 256;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc0, m0, sc1, m1;
            nh_get_scale_min_k4(is + 0, scales, &sc0, &m0);
            nh_get_scale_min_k4(is + 1, scales, &sc1, &m1);
            const float d1 = d * (float)sc0, min1 = dmin * (float)m0;
            const float d2 = d * (float)sc1, min2 = dmin * (float)m1;
            float s1 = 0.0f, x1 = 0.0f, s2 = 0.0f, x2 = 0.0f;
#if defined(__ARM_NEON)
            float32x4_t vs1 = vdupq_n_f32(0.0f), vx1 = vdupq_n_f32(0.0f);
            float32x4_t vs2 = vdupq_n_f32(0.0f), vx2 = vdupq_n_f32(0.0f);
            for (int l = 0; l < 32; l += 8) {
                uint8x8_t q8 = vld1_u8(qs + l);
                uint16x8_t qlo = vmovl_u8(vand_u8(q8, vdup_n_u8(0x0F)));
                uint16x8_t qhi = vmovl_u8(vshr_n_u8(q8, 4));
                float32x4_t q0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(qlo)));
                float32x4_t q1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(qlo)));
                float32x4_t q2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(qhi)));
                float32x4_t q3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(qhi)));
                float32x4_t x0 = vld1q_f32(xb + j + l);
                float32x4_t x1v = vld1q_f32(xb + j + l + 4);
                float32x4_t x2v = vld1q_f32(xb + j + 32 + l);
                float32x4_t x3 = vld1q_f32(xb + j + 32 + l + 4);
                vs1 = vfmaq_f32(vs1, q0, x0);
                vs1 = vfmaq_f32(vs1, q1, x1v);
                vx1 = vaddq_f32(vx1, vaddq_f32(x0, x1v));
                vs2 = vfmaq_f32(vs2, q2, x2v);
                vs2 = vfmaq_f32(vs2, q3, x3);
                vx2 = vaddq_f32(vx2, vaddq_f32(x2v, x3));
            }
            s1 = vaddvq_f32(vs1); x1 = vaddvq_f32(vx1);
            s2 = vaddvq_f32(vs2); x2 = vaddvq_f32(vx2);
#else
            __m128 vs1 = _mm_setzero_ps(), vx1 = _mm_setzero_ps();
            __m128 vs2 = _mm_setzero_ps(), vx2 = _mm_setzero_ps();
            for (int l = 0; l < 32; l += 4) {
                float q0[4] = {
                    (float)(qs[l] & 0x0F), (float)(qs[l + 1] & 0x0F),
                    (float)(qs[l + 2] & 0x0F), (float)(qs[l + 3] & 0x0F)
                };
                float q1[4] = {
                    (float)(qs[l] >> 4), (float)(qs[l + 1] >> 4),
                    (float)(qs[l + 2] >> 4), (float)(qs[l + 3] >> 4)
                };
                __m128 x0 = _mm_loadu_ps(xb + j + l);
                __m128 x1v = _mm_loadu_ps(xb + j + 32 + l);
                vs1 = _mm_add_ps(vs1, _mm_mul_ps(_mm_loadu_ps(q0), x0));
                vx1 = _mm_add_ps(vx1, x0);
                vs2 = _mm_add_ps(vs2, _mm_mul_ps(_mm_loadu_ps(q1), x1v));
                vx2 = _mm_add_ps(vx2, x1v);
            }
            float t1[4], t2[4], t3[4], t4[4];
            _mm_storeu_ps(t1, vs1); _mm_storeu_ps(t2, vx1);
            _mm_storeu_ps(t3, vs2); _mm_storeu_ps(t4, vx2);
            s1 = t1[0] + t1[1] + t1[2] + t1[3];
            x1 = t2[0] + t2[1] + t2[2] + t2[3];
            s2 = t3[0] + t3[1] + t3[2] + t3[3];
            x2 = t4[0] + t4[1] + t4[2] + t4[3];
#endif
            sum += d1 * s1 - min1 * x1 + d2 * s2 - min2 * x2;
            qs += 32;
            is += 2;
        }
    }
    return sum;
#endif
}

static float nh_dot_q5_k_row_scalar(const uint8_t *row, const float *x, int32_t n) {
    const int32_t nb = n / 256;
    float sum = 0.0f;
    for (int32_t b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * 176;
        const float d    = nh_fp16_to_f32(nh_rd_u16(blk));
        const float dmin = nh_fp16_to_f32(nh_rd_u16(blk + 2));
        const uint8_t *scales = blk + 4;
        const uint8_t *qh = blk + 16;
        const uint8_t *qs = blk + 48;
        const float *xb = x + b * 256;

        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc0, m0, sc1, m1;
            nh_get_scale_min_k4(is + 0, scales, &sc0, &m0);
            nh_get_scale_min_k4(is + 1, scales, &sc1, &m1);
            const float d1 = d * (float)sc0, min1 = dmin * (float)m0;
            const float d2 = d * (float)sc1, min2 = dmin * (float)m1;
            float s1 = 0.0f, x1 = 0.0f, s2 = 0.0f, x2 = 0.0f;
            for (int l = 0; l < 32; l++) {
                float xv0 = xb[j + l];
                float xv1 = xb[j + 32 + l];
                int q0 = (int)(qs[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0);
                int q1 = (int)(qs[l] >> 4)    + ((qh[l] & u2) ? 16 : 0);
                s1 += (float)q0 * xv0;
                x1 += xv0;
                s2 += (float)q1 * xv1;
                x2 += xv1;
            }
            sum += d1 * s1 - min1 * x1 + d2 * s2 - min2 * x2;
            qs += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    return sum;
}

static inline float nh_dot32_f32(const float *q, const float *x, float *xsum) {
    float s = 0.0f, xs = 0.0f;
    int l = 0;
#if defined(__ARM_NEON)
    float32x4_t vs = vdupq_n_f32(0.0f), vx = vdupq_n_f32(0.0f);
    for (; l < 32; l += 4) {
        float32x4_t vq = vld1q_f32(q + l);
        float32x4_t xx = vld1q_f32(x + l);
        vs = vfmaq_f32(vs, vq, xx);
        vx = vaddq_f32(vx, xx);
    }
    s = vaddvq_f32(vs);
    xs = vaddvq_f32(vx);
#elif defined(__SSE2__)
    __m128 vs = _mm_setzero_ps(), vx = _mm_setzero_ps();
    for (; l < 32; l += 4) {
        __m128 vq = _mm_loadu_ps(q + l);
        __m128 xx = _mm_loadu_ps(x + l);
        vs = _mm_add_ps(vs, _mm_mul_ps(vq, xx));
        vx = _mm_add_ps(vx, xx);
    }
    float ts[4], tx[4];
    _mm_storeu_ps(ts, vs);
    _mm_storeu_ps(tx, vx);
    s = ts[0] + ts[1] + ts[2] + ts[3];
    xs = tx[0] + tx[1] + tx[2] + tx[3];
#else
    for (; l < 32; l++) {
        s += q[l] * x[l];
        xs += x[l];
    }
#endif
    if (xsum) *xsum = xs;
    return s;
}

/* GGML Q5_K: 256 elems / 176 bytes */
static float nh_dot_q5_k_row(const uint8_t *row, const float *x, int32_t n) {
#if !NH_KQUANT_SIMD
    return nh_dot_q5_k_row_scalar(row, x, n);
#else
    const int32_t nb = n / 256;
    float sum = 0.0f;
    for (int32_t b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * 176;
        const float d    = nh_fp16_to_f32(nh_rd_u16(blk));
        const float dmin = nh_fp16_to_f32(nh_rd_u16(blk + 2));
        const uint8_t *scales = blk + 4;
        const uint8_t *qh = blk + 16;
        const uint8_t *qs = blk + 48;
        const float *xb = x + b * 256;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc0, m0, sc1, m1;
            nh_get_scale_min_k4(is + 0, scales, &sc0, &m0);
            nh_get_scale_min_k4(is + 1, scales, &sc1, &m1);
            const float d1 = d * (float)sc0, min1 = dmin * (float)m0;
            const float d2 = d * (float)sc1, min2 = dmin * (float)m1;
            float q0[32], q1[32];
            for (int l = 0; l < 32; l++) {
                q0[l] = (float)((int)(qs[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0));
                q1[l] = (float)((int)(qs[l] >> 4)    + ((qh[l] & u2) ? 16 : 0));
            }
            float x1 = 0.0f, x2 = 0.0f;
            float s1 = nh_dot32_f32(q0, xb + j, &x1);
            float s2 = nh_dot32_f32(q1, xb + j + 32, &x2);
            sum += d1 * s1 - min1 * x1 + d2 * s2 - min2 * x2;
            qs += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    return sum;
#endif
}

static float nh_dot_q6_k_row_scalar(const uint8_t *row, const float *x, int32_t n) {
    const int32_t nb = n / 256;
    float sum = 0.0f;
    for (int32_t b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * 210;
        const uint8_t *ql = blk;
        const uint8_t *qh = blk + 128;
        const int8_t  *sc = (const int8_t *)(blk + 192);
        const float d = nh_fp16_to_f32(nh_rd_u16(blk + 208));
        const float *xb = x + b * 256;

        float bsum = 0.0f;
        for (int n128 = 0; n128 < 256; n128 += 128) {
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = (int8_t)((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = (int8_t)((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                bsum += (float)(sc[is + 0] * q1) * xb[n128 + l +  0]
                      + (float)(sc[is + 2] * q2) * xb[n128 + l + 32]
                      + (float)(sc[is + 4] * q3) * xb[n128 + l + 64]
                      + (float)(sc[is + 6] * q4) * xb[n128 + l + 96];
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
        sum += d * bsum;
    }
    return sum;
}

/* GGML Q6_K: 256 elems / 210 bytes */
static float nh_dot_q6_k_row(const uint8_t *row, const float *x, int32_t n) {
#if !NH_KQUANT_SIMD
    return nh_dot_q6_k_row_scalar(row, x, n);
#else
    const int32_t nb = n / 256;
    float sum = 0.0f;
    for (int32_t b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * 210;
        const uint8_t *ql = blk;
        const uint8_t *qh = blk + 128;
        const int8_t  *sc = (const int8_t *)(blk + 192);
        const float d = nh_fp16_to_f32(nh_rd_u16(blk + 208));
        const float *xb = x + b * 256;
        float bsum = 0.0f;
        for (int n128 = 0; n128 < 256; n128 += 128) {
            float q1[32], q2[32], q3[32], q4[32];
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                q1[l] = (float)(sc[is + 0] * ((int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32));
                q2[l] = (float)(sc[is + 2] * ((int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32));
                q3[l] = (float)(sc[is + 4] * ((int8_t)((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32));
                q4[l] = (float)(sc[is + 6] * ((int8_t)((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32));
            }
            bsum += nh_dot32_f32(q1, xb + n128 +  0, NULL);
            bsum += nh_dot32_f32(q2, xb + n128 + 32, NULL);
            bsum += nh_dot32_f32(q3, xb + n128 + 64, NULL);
            bsum += nh_dot32_f32(q4, xb + n128 + 96, NULL);
            ql += 64;
            qh += 32;
            sc += 8;
        }
        sum += d * bsum;
    }
    return sum;
#endif
}

float tripi_nh_dot_kquant_row(const uint8_t *row, int32_t ggml_type, const float *x, int32_t n) {
    if (ggml_type == 12) return nh_dot_q4_k_row(row, x, n);
    if (ggml_type == 13) return nh_dot_q5_k_row(row, x, n);
    if (ggml_type == 14) return nh_dot_q6_k_row(row, x, n);
    return 0.0f;
}

float tripi_nh_dot_kquant_row_scalar(const uint8_t *row, int32_t ggml_type, const float *x, int32_t n) {
    if (ggml_type == 12) return nh_dot_q4_k_row_scalar(row, x, n);
    if (ggml_type == 13) return nh_dot_q5_k_row_scalar(row, x, n);
    if (ggml_type == 14) return nh_dot_q6_k_row_scalar(row, x, n);
    return 0.0f;
}

static bool nh_type_uses_q8k(int32_t gt, int32_t cols) {
    return (gt == 12 || gt == 13 || gt == 14) && (cols > 0) && ((cols % 256) == 0);
}

static bool nh_type_uses_q80(int32_t gt, int32_t cols) {
    return (gt == 2 || gt == 6 || gt == 8) && (cols > 0) && ((cols % 32) == 0);
}

float tripi_nh_dot_quant_act_row(const uint8_t *row, int32_t ggml_type, const float *x, int32_t n) {
    if (nh_type_uses_q8k(ggml_type, n)) {
        int32_t nb = n / 256;
        NhQ8KBlock *q = (NhQ8KBlock *)calloc((size_t)nb, sizeof(NhQ8KBlock));
        if (!q) return 0.0f;
        nh_quant_row_q8_k(x, n, q);
        float r = 0.0f;
        if (ggml_type == 12)      r = nh_dot_q4k_q8k_1row(row, q, nb);
        else if (ggml_type == 13) r = nh_dot_q5k_q8k_1row(row, q, nb);
        else if (ggml_type == 14) r = nh_dot_q6k_q8k_1row(row, q, nb);
        free(q);
        return r;
    }
    if (nh_type_uses_q80(ggml_type, n)) {
        int32_t nb = n / 32;
        NhQ80Block *q = (NhQ80Block *)calloc((size_t)nb, sizeof(NhQ80Block));
        if (!q) return 0.0f;
        nh_quant_row_q8_0(x, n, q);
        float r = 0.0f;
        if (ggml_type == 2)      r = nh_dot_q4_0_q80_1row(row, q, nb);
        else if (ggml_type == 6) r = nh_dot_q5_0_q80_1row(row, q, nb);
        else if (ggml_type == 8) r = nh_dot_q8_0_q80_1row(row, q, nb);
        free(q);
        return r;
    }
    return 0.0f;
}

float tripi_nh_dot_quant_act_row_scalar(const uint8_t *row, int32_t ggml_type, const float *x, int32_t n) {
    if (nh_type_uses_q8k(ggml_type, n)) {
        int32_t nb = n / 256;
        NhQ8KBlock *q = (NhQ8KBlock *)calloc((size_t)nb, sizeof(NhQ8KBlock));
        if (!q) return 0.0f;
        nh_quant_row_q8_k_scalar(x, n, q);
        float r = 0.0f;
        if (ggml_type == 12)      r = nh_dot_q4k_q8k_scalar(row, q, nb);
        else if (ggml_type == 13) r = nh_dot_q5k_q8k_scalar(row, q, nb);
        else if (ggml_type == 14) r = nh_dot_q6k_q8k_scalar(row, q, nb);
        free(q);
        return r;
    }
    if (nh_type_uses_q80(ggml_type, n)) {
        int32_t nb = n / 32;
        NhQ80Block *q = (NhQ80Block *)calloc((size_t)nb, sizeof(NhQ80Block));
        if (!q) return 0.0f;
        nh_quant_row_q8_0_scalar(x, n, q);
        float r = 0.0f;
        if (ggml_type == 2)      r = nh_dot_q4_0_q80_scalar(row, q, nb);
        else if (ggml_type == 6) r = nh_dot_q5_0_q80_scalar(row, q, nb);
        else if (ggml_type == 8) r = nh_dot_q8_0_q80_scalar(row, q, nb);
        free(q);
        return r;
    }
    return 0.0f;
}

void tripi_nh_dot_quant_act_4rows(const uint8_t *rows_base, size_t row_bytes, int32_t ggml_type,
                                  const float *x, int32_t n, float out4[4]) {
    out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
    const uint8_t *w0 = rows_base;
    const uint8_t *w1 = rows_base + row_bytes;
    const uint8_t *w2 = rows_base + 2u * row_bytes;
    const uint8_t *w3 = rows_base + 3u * row_bytes;
    if (nh_type_uses_q8k(ggml_type, n)) {
        int32_t nb = n / 256;
        NhQ8KBlock *q = (NhQ8KBlock *)calloc((size_t)nb, sizeof(NhQ8KBlock));
        if (!q) return;
        nh_quant_row_q8_k(x, n, q);
        if (ggml_type == 12)      nh_dot_q4k_q8k_4rows(w0, w1, w2, w3, q, nb, out4);
        else if (ggml_type == 13) nh_dot_q5k_q8k_4rows(w0, w1, w2, w3, q, nb, out4);
        else if (ggml_type == 14) nh_dot_q6k_q8k_4rows(w0, w1, w2, w3, q, nb, out4);
        free(q);
    } else if (nh_type_uses_q80(ggml_type, n)) {
        int32_t nb = n / 32;
        NhQ80Block *q = (NhQ80Block *)calloc((size_t)nb, sizeof(NhQ80Block));
        if (!q) return;
        nh_quant_row_q8_0(x, n, q);
        if (ggml_type == 2)      nh_dot_q4_0_q80_4rows(w0, w1, w2, w3, q, nb, out4);
        else if (ggml_type == 6) nh_dot_q5_0_q80_4rows(w0, w1, w2, w3, q, nb, out4);
        else if (ggml_type == 8) nh_dot_q8_0_q80_4rows(w0, w1, w2, w3, q, nb, out4);
        free(q);
    }
}

static float nh_dot_row(const uint8_t *row, int32_t ggml_type, const float *x, int32_t n) {
    switch (ggml_type) {
        case 0:  return nh_dot_f32((const float *)row, x, n);
        case 1:  return nh_dot_f16_row(row, x, n);
        case 2:  return nh_dot_q4_0_row(row, x, n);
        case 6:  return nh_dot_q5_0_row(row, x, n);
        case 8:  return nh_dot_q8_0_row(row, x, n);
        case 12: return nh_dot_q4_k_row(row, x, n);
        case 13: return nh_dot_q5_k_row(row, x, n);
        case 14: return nh_dot_q6_k_row(row, x, n);
        case 30: return nh_dot_bf16_row(row, x, n);
        default: return 0.0f;
    }
}

static void nh_dequant_row(const uint8_t *row, int32_t ggml_type, float *out, int32_t n) {
    switch (ggml_type) {
        case 0:
            memcpy(out, row, (size_t)n * sizeof(float));
            return;
        case 1:
            for (int32_t i = 0; i < n; i++) out[i] = nh_fp16_to_f32(nh_rd_u16(row + (size_t)i * 2));
            return;
        case 30:
            for (int32_t i = 0; i < n; i++) out[i] = nh_bf16_to_f32(nh_rd_u16(row + (size_t)i * 2));
            return;
        case 2: { /* Q4_0 */
            int32_t nb = n / 32;
            for (int32_t b = 0; b < nb; b++) {
                const uint8_t *blk = row + (size_t)b * 18;
                float d = nh_fp16_to_f32(nh_rd_u16(blk));
                const uint8_t *qs = blk + 2;
                for (int j = 0; j < 16; j++) {
                    out[b * 32 + j]      = d * (float)((int)(qs[j] & 0x0Fu) - 8);
                    out[b * 32 + j + 16] = d * (float)((int)(qs[j] >> 4)    - 8);
                }
            }
            return;
        }
        case 6: { /* Q5_0 */
            int32_t nb = n / 32;
            for (int32_t b = 0; b < nb; b++) {
                const uint8_t *blk = row + (size_t)b * 22;
                float d = nh_fp16_to_f32(nh_rd_u16(blk));
                uint32_t qh = nh_rd_u32(blk + 2);
                const uint8_t *qs = blk + 6;
                for (int j = 0; j < 16; j++) {
                    uint32_t xh0 = ((qh >> j) & 1u) << 4;
                    uint32_t xh1 = ((qh >> (j + 16)) & 1u) << 4;
                    out[b * 32 + j]      = d * (float)((int)((qs[j] & 0x0Fu) | xh0) - 16);
                    out[b * 32 + j + 16] = d * (float)((int)((qs[j] >> 4)    | xh1) - 16);
                }
            }
            return;
        }
        case 8: { /* Q8_0 */
            int32_t nb = n / 32;
            for (int32_t b = 0; b < nb; b++) {
                const uint8_t *blk = row + (size_t)b * 34;
                float d = nh_fp16_to_f32(nh_rd_u16(blk));
                const int8_t *qs = (const int8_t *)(blk + 2);
                for (int j = 0; j < 32; j++) out[b * 32 + j] = d * (float)qs[j];
            }
            return;
        }
        case 12: { /* Q4_K */
            int32_t nb = n / 256;
            for (int32_t b = 0; b < nb; b++) {
                const uint8_t *blk = row + (size_t)b * 144;
                float d = nh_fp16_to_f32(nh_rd_u16(blk));
                float dmin = nh_fp16_to_f32(nh_rd_u16(blk + 2));
                const uint8_t *scales = blk + 4;
                const uint8_t *qs = blk + 16;
                float *o = out + b * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc0, m0, sc1, m1;
                    nh_get_scale_min_k4(is + 0, scales, &sc0, &m0);
                    nh_get_scale_min_k4(is + 1, scales, &sc1, &m1);
                    float d1 = d * (float)sc0, min1 = dmin * (float)m0;
                    float d2 = d * (float)sc1, min2 = dmin * (float)m1;
                    for (int l = 0; l < 32; l++) {
                        o[j + l]      = d1 * (float)(qs[l] & 0x0Fu) - min1;
                        o[j + 32 + l] = d2 * (float)(qs[l] >> 4)    - min2;
                    }
                    qs += 32;
                    is += 2;
                }
            }
            return;
        }
        case 13: { /* Q5_K */
            int32_t nb = n / 256;
            for (int32_t b = 0; b < nb; b++) {
                const uint8_t *blk = row + (size_t)b * 176;
                float d = nh_fp16_to_f32(nh_rd_u16(blk));
                float dmin = nh_fp16_to_f32(nh_rd_u16(blk + 2));
                const uint8_t *scales = blk + 4;
                const uint8_t *qh = blk + 16;
                const uint8_t *qs = blk + 48;
                float *o = out + b * 256;
                int is = 0;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc0, m0, sc1, m1;
                    nh_get_scale_min_k4(is + 0, scales, &sc0, &m0);
                    nh_get_scale_min_k4(is + 1, scales, &sc1, &m1);
                    float d1 = d * (float)sc0, min1 = dmin * (float)m0;
                    float d2 = d * (float)sc1, min2 = dmin * (float)m1;
                    for (int l = 0; l < 32; l++) {
                        o[j + l]      = d1 * (float)((int)(qs[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0)) - min1;
                        o[j + 32 + l] = d2 * (float)((int)(qs[l] >> 4)    + ((qh[l] & u2) ? 16 : 0)) - min2;
                    }
                    qs += 32;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            return;
        }
        case 14: { /* Q6_K */
            int32_t nb = n / 256;
            for (int32_t b = 0; b < nb; b++) {
                const uint8_t *blk = row + (size_t)b * 210;
                const uint8_t *ql = blk;
                const uint8_t *qh = blk + 128;
                const int8_t  *sc = (const int8_t *)(blk + 192);
                float d = nh_fp16_to_f32(nh_rd_u16(blk + 208));
                float *o = out + b * 256;
                for (int n128 = 0; n128 < 256; n128 += 128) {
                    for (int l = 0; l < 32; l++) {
                        int is = l / 16;
                        int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        int8_t q3 = (int8_t)((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        int8_t q4 = (int8_t)((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        o[n128 + l +  0] = d * (float)(sc[is + 0] * q1);
                        o[n128 + l + 32] = d * (float)(sc[is + 2] * q2);
                        o[n128 + l + 64] = d * (float)(sc[is + 4] * q3);
                        o[n128 + l + 96] = d * (float)(sc[is + 6] * q4);
                    }
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            return;
        }
        default:
            memset(out, 0, (size_t)n * sizeof(float));
            return;
    }
}

typedef struct {
    const uint8_t *data;
    int32_t        ggml_type;
    int32_t        rows;        /* output dim */
    int32_t        cols;        /* input dim */
    size_t         row_bytes;
    size_t         expert_stride; /* non-zero for 3D [cols, rows, n_experts] */
} TriPiNhWeight;

typedef struct {
    const float      *x;
    const NhQ8KBlock *q8k;
    const NhQ80Block *q80;
    int32_t           cols;
    bool              has_q8k;
    bool              has_q80;
} NhActivation;

typedef struct {
    const TriPiNhWeight *w;
    const uint8_t       *base;
    const NhActivation  *act;
    float               *y;
} TriPiNhMatvecJob;

static void nh_matvec_worker(void *raw, int32_t start, int32_t end, int32_t tid) {
    (void)tid;
    TriPiNhMatvecJob *j = (TriPiNhMatvecJob *)raw;
    const uint8_t *base = j->base;
    const size_t rb = j->w->row_bytes;
    const int32_t gt = j->w->ggml_type;
    const int32_t cols = j->w->cols;
    const NhActivation *act = j->act;
    int32_t r = start;

    if (act->has_q8k && nh_type_uses_q8k(gt, cols)) {
        const int32_t nb = cols / 256;
        for (; r + 4 <= end; r += 4) {
            const uint8_t *w0 = base + (size_t)r * rb;
            float out4[4];
            if (gt == 12)      nh_dot_q4k_q8k_4rows(w0, w0 + rb, w0 + 2u * rb, w0 + 3u * rb, act->q8k, nb, out4);
            else if (gt == 13) nh_dot_q5k_q8k_4rows(w0, w0 + rb, w0 + 2u * rb, w0 + 3u * rb, act->q8k, nb, out4);
            else               nh_dot_q6k_q8k_4rows(w0, w0 + rb, w0 + 2u * rb, w0 + 3u * rb, act->q8k, nb, out4);
            j->y[r + 0] = out4[0];
            j->y[r + 1] = out4[1];
            j->y[r + 2] = out4[2];
            j->y[r + 3] = out4[3];
        }
        for (; r < end; r++) {
            const uint8_t *wr = base + (size_t)r * rb;
            if (gt == 12)      j->y[r] = nh_dot_q4k_q8k_1row(wr, act->q8k, nb);
            else if (gt == 13) j->y[r] = nh_dot_q5k_q8k_1row(wr, act->q8k, nb);
            else               j->y[r] = nh_dot_q6k_q8k_1row(wr, act->q8k, nb);
        }
        return;
    }

    if (act->has_q80 && nh_type_uses_q80(gt, cols)) {
        const int32_t nb = cols / 32;
        for (; r + 4 <= end; r += 4) {
            const uint8_t *w0 = base + (size_t)r * rb;
            float out4[4];
            if (gt == 2)      nh_dot_q4_0_q80_4rows(w0, w0 + rb, w0 + 2u * rb, w0 + 3u * rb, act->q80, nb, out4);
            else if (gt == 6) nh_dot_q5_0_q80_4rows(w0, w0 + rb, w0 + 2u * rb, w0 + 3u * rb, act->q80, nb, out4);
            else              nh_dot_q8_0_q80_4rows(w0, w0 + rb, w0 + 2u * rb, w0 + 3u * rb, act->q80, nb, out4);
            j->y[r + 0] = out4[0];
            j->y[r + 1] = out4[1];
            j->y[r + 2] = out4[2];
            j->y[r + 3] = out4[3];
        }
        for (; r < end; r++) {
            const uint8_t *wr = base + (size_t)r * rb;
            if (gt == 2)      j->y[r] = nh_dot_q4_0_q80_1row(wr, act->q80, nb);
            else if (gt == 6) j->y[r] = nh_dot_q5_0_q80_1row(wr, act->q80, nb);
            else              j->y[r] = nh_dot_q8_0_q80_1row(wr, act->q80, nb);
        }
        return;
    }

    for (; r < end; r++) {
        j->y[r] = nh_dot_row(base + (size_t)r * rb, gt, act->x, cols);
    }
}

static void nh_matvec_act(TriPiNhPool *pool, float *y, const TriPiNhWeight *w, const NhActivation *act) {
    TriPiNhMatvecJob job = { w, w->data, act, y };
    nh_pool_run(pool, nh_matvec_worker, &job, w->rows);
}

static void nh_matvec_expert_act(
    TriPiNhPool *pool,
    float *y,
    const TriPiNhWeight *w,
    int32_t expert_idx,
    const NhActivation *act
) {
    const uint8_t *ebase = w->data + (size_t)expert_idx * w->expert_stride;
    TriPiNhMatvecJob job = { w, ebase, act, y };
    nh_pool_run(pool, nh_matvec_worker, &job, w->rows);
}

/* ============================================================================
 * Exported Low-Level Math Kernels
 * ============================================================================ */

void tripi_nh_rms_norm(float *out, const float *x, const float *w, int32_t n, float eps) {
    if (n <= 0) return;
    tripi_rmsnorm_f32(out, x, w, (size_t)n, eps);
}

void tripi_nh_gated_rms_norm_grouped(
    float *out,
    const float *y,
    const float *z,
    const float *w,
    int32_t inner_size,
    int32_t n_groups,
    float eps
) {
    int32_t gsize = inner_size / n_groups;
    for (int32_t g = 0; g < n_groups; g++) {
        int32_t base = g * gsize;
        float ss = 0.0f;
        for (int32_t i = 0; i < gsize; i++) {
            float v = y[base + i] * nh_silu(z[base + i]);
            out[base + i] = v;
            ss += v * v;
        }
        float inv_rms = 1.0f / sqrtf(ss / (float)gsize + eps);
        for (int32_t i = 0; i < gsize; i++) {
            out[base + i] = out[base + i] * inv_rms * (w ? w[base + i] : 1.0f);
        }
    }
}

void tripi_nh_mamba2_conv1d_step(
    float *xbc_out,
    float *conv_state,
    const float *xbc_in,
    const float *conv_w,
    const float *conv_b,
    int32_t conv_dim,
    int32_t d_conv
) {
    const int32_t hist = d_conv - 1;
    for (int32_t c = 0; c < conv_dim; c++) {
        const float *wc = conv_w + (size_t)c * (size_t)d_conv;
        float acc = conv_b ? conv_b[c] : 0.0f;
        for (int32_t k = 0; k < hist; k++) {
            acc += conv_state[(size_t)k * (size_t)conv_dim + (size_t)c] * wc[k];
        }
        acc += xbc_in[c] * wc[hist];
        xbc_out[c] = nh_silu(acc);
    }
    if (hist > 1) {
        memmove(conv_state, conv_state + conv_dim, (size_t)(hist - 1) * (size_t)conv_dim * sizeof(float));
    }
    if (hist > 0) {
        memcpy(conv_state + (size_t)(hist - 1) * (size_t)conv_dim, xbc_in, (size_t)conv_dim * sizeof(float));
    }
}

typedef struct {
    float       *y_out;
    float       *ssm_state;
    const float *x;
    const float *B;
    const float *C;
    const float *dt_raw;
    const float *dt_bias;
    const float *ssm_a;
    const float *ssm_d;
    int32_t      n_heads;
    int32_t      head_dim;
    int32_t      state_size;
    int32_t      n_groups;
    float        dt_min;
    float        dt_max;
} TriPiNhSsmJob;

static void nh_ssm_heads_worker(void *raw, int32_t h_start, int32_t h_end, int32_t tid) {
    (void)tid;
    TriPiNhSsmJob *j = (TriPiNhSsmJob *)raw;
    const int32_t P = j->head_dim;
    const int32_t N = j->state_size;
    const int32_t heads_per_group = j->n_heads / j->n_groups;

    for (int32_t h = h_start; h < h_end; h++) {
        const int32_t g = h / heads_per_group;
        float dt = nh_softplus(j->dt_raw[h] + (j->dt_bias ? j->dt_bias[h] : 0.0f));
        if (j->dt_min > 0.0f && dt < j->dt_min) dt = j->dt_min;
        if (j->dt_max > 0.0f && dt > j->dt_max) dt = j->dt_max;

        /* ssm_a is stored negative (-exp(A_log)) in GGUF */
        const float dA = expf(dt * j->ssm_a[h]);
        const float D  = j->ssm_d ? j->ssm_d[h] : 0.0f;
        const float *Bg = j->B + (size_t)g * (size_t)N;
        const float *Cg = j->C + (size_t)g * (size_t)N;
        const float *xh = j->x + (size_t)h * (size_t)P;
        float *yh = j->y_out + (size_t)h * (size_t)P;
        float *Sh = j->ssm_state + (size_t)h * (size_t)P * (size_t)N;

        for (int32_t p = 0; p < P; p++) {
            const float xp = xh[p];
            const float dtx = dt * xp;
            float *Srow = Sh + (size_t)p * (size_t)N;
            int32_t n = 0;
#if defined(__ARM_NEON)
            float32x4_t vdA  = vdupq_n_f32(dA);
            float32x4_t vdtx = vdupq_n_f32(dtx);
            float32x4_t vacc = vdupq_n_f32(0.0f);
            for (; n + 4 <= N; n += 4) {
                float32x4_t vs = vld1q_f32(Srow + n);
                float32x4_t vb = vld1q_f32(Bg + n);
                float32x4_t vc = vld1q_f32(Cg + n);
                vs = vfmaq_f32(vmulq_f32(vs, vdA), vdtx, vb);
                vst1q_f32(Srow + n, vs);
                vacc = vfmaq_f32(vacc, vs, vc);
            }
            float acc = vaddvq_f32(vacc);
#else
            float acc = 0.0f;
#endif
            for (; n < N; n++) {
                float s = dA * Srow[n] + dtx * Bg[n];
                Srow[n] = s;
                acc += s * Cg[n];
            }
            yh[p] = acc + D * xp;
        }
    }
}

void tripi_nh_mamba2_ssm_step(
    float *y_out,
    float *ssm_state,
    const float *x,
    const float *B,
    const float *C,
    const float *dt_raw,
    const float *dt_bias,
    const float *ssm_a,
    const float *ssm_d,
    int32_t n_heads,
    int32_t head_dim,
    int32_t state_size,
    int32_t n_groups,
    float dt_min,
    float dt_max
) {
    TriPiNhSsmJob job = {
        y_out, ssm_state, x, B, C, dt_raw, dt_bias, ssm_a, ssm_d,
        n_heads, head_dim, state_size, n_groups, dt_min, dt_max
    };
    nh_ssm_heads_worker(&job, 0, n_heads, 0);
}

void tripi_nh_moe_route_sigmoid(
    const float *logits,
    const float *e_score_bias,
    int32_t n_experts,
    int32_t top_k,
    bool norm_topk_prob,
    float scaling_factor,
    int32_t *out_indices,
    float *out_weights
) {
    if (top_k > n_experts) top_k = n_experts;
    float sel_scores[256];
    float raw_scores[256];
    float *sel = (n_experts <= 256) ? sel_scores : (float *)malloc((size_t)n_experts * sizeof(float));
    float *raw = (n_experts <= 256) ? raw_scores : (float *)malloc((size_t)n_experts * sizeof(float));

    for (int32_t e = 0; e < n_experts; e++) {
        float s = nh_sigmoid(logits[e]);
        raw[e] = s;
        sel[e] = s + (e_score_bias ? e_score_bias[e] : 0.0f);
    }

    /* Partial selection sort for top-k by sel[e] descending (tie-break: lower index) */
    for (int32_t k = 0; k < top_k; k++) {
        int32_t best = -1;
        float best_val = -FLT_MAX;
        for (int32_t e = 0; e < n_experts; e++) {
            bool used = false;
            for (int32_t p = 0; p < k; p++) {
                if (out_indices[p] == e) { used = true; break; }
            }
            if (used) continue;
            if (sel[e] > best_val) {
                best_val = sel[e];
                best = e;
            }
        }
        out_indices[k] = best;
        out_weights[k] = raw[best];
    }

    if (norm_topk_prob) {
        float sum = 0.0f;
        for (int32_t k = 0; k < top_k; k++) sum += out_weights[k];
        float inv = 1.0f / (sum + 1e-20f);
        for (int32_t k = 0; k < top_k; k++) out_weights[k] *= inv;
    }
    for (int32_t k = 0; k < top_k; k++) {
        out_weights[k] *= scaling_factor;
    }

    if (n_experts > 256) {
        free(sel);
        free(raw);
    }
}

void tripi_nh_relu2_inplace(float *x, int32_t n) {
    int32_t i = 0;
#if defined(__ARM_NEON)
    float32x4_t zero = vdupq_n_f32(0.0f);
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vmaxq_f32(vld1q_f32(x + i), zero);
        vst1q_f32(x + i, vmulq_f32(v, v));
    }
#endif
    for (; i < n; i++) {
        float v = x[i] > 0.0f ? x[i] : 0.0f;
        x[i] = v * v;
    }
}

void tripi_nh_apply_partial_rope(
    float *vec,
    int32_t n_heads,
    int32_t head_dim,
    int32_t rope_dim,
    int32_t pos,
    float rope_theta
) {
    if (!vec || n_heads <= 0 || head_dim <= 0 || rope_dim <= 0) return;
    if (rope_dim > head_dim) rope_dim = head_dim;
    const int32_t half = rope_dim / 2;
    if (half <= 0) return;
    const float fpos = (float)pos;

    float cs_stack[256], sn_stack[256];
    float *cs = cs_stack;
    float *sn = sn_stack;
    if (half > 256) {
        cs = (float *)malloc((size_t)half * sizeof(float));
        sn = (float *)malloc((size_t)half * sizeof(float));
        if (!cs || !sn) {
            free(cs);
            free(sn);
            for (int32_t j = 0; j < half; j++) {
                float inv_freq = 1.0f / powf(rope_theta, (float)(2 * j) / (float)rope_dim);
                float angle = fpos * inv_freq;
                float c = cosf(angle), s = sinf(angle);
                for (int32_t h = 0; h < n_heads; h++) {
                    float *vh = vec + (size_t)h * (size_t)head_dim;
                    float x0 = vh[j], x1 = vh[j + half];
                    vh[j]        = x0 * c - x1 * s;
                    vh[j + half] = x0 * s + x1 * c;
                }
            }
            return;
        }
    }
    for (int32_t j = 0; j < half; j++) {
        float inv_freq = 1.0f / powf(rope_theta, (float)(2 * j) / (float)rope_dim);
        float angle = fpos * inv_freq;
        cs[j] = cosf(angle);
        sn[j] = sinf(angle);
    }
    tripi_rope_f32(vec, (size_t)n_heads, (size_t)head_dim, (size_t)rope_dim, cs, sn, TRIPI_ROPE_NEOX);
    if (cs != cs_stack) {
        free(cs);
        free(sn);
    }
}

void tripi_nh_gqa_attn_step(
    float *out,
    const float *q,
    const float *k_cache,
    const float *v_cache,
    int32_t seq_len,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim
) {
    const float scale = 1.0f / sqrtf((float)head_dim);
    const int32_t gqa = n_heads / n_kv_heads;
    float *scores = (float *)malloc((size_t)seq_len * sizeof(float));
    if (!scores) return;

    for (int32_t h = 0; h < n_heads; h++) {
        const int32_t kvh = h / gqa;
        const float *qh = q + (size_t)h * (size_t)head_dim;
        float max_s = -FLT_MAX;
        for (int32_t t = 0; t < seq_len; t++) {
            const float *kt = k_cache + ((size_t)t * (size_t)n_kv_heads + (size_t)kvh) * (size_t)head_dim;
            float s = nh_dot_f32(qh, kt, head_dim) * scale;
            scores[t] = s;
            if (s > max_s) max_s = s;
        }
        float sum_e = 0.0f;
        for (int32_t t = 0; t < seq_len; t++) {
            float e = expf(scores[t] - max_s);
            scores[t] = e;
            sum_e += e;
        }
        float inv_e = 1.0f / sum_e;
        float *oh = out + (size_t)h * (size_t)head_dim;
        memset(oh, 0, (size_t)head_dim * sizeof(float));
        for (int32_t t = 0; t < seq_len; t++) {
            float w = scores[t] * inv_e;
            const float *vt = v_cache + ((size_t)t * (size_t)n_kv_heads + (size_t)kvh) * (size_t)head_dim;
            for (int32_t d = 0; d < head_dim; d++) {
                oh[d] += w * vt[d];
            }
        }
    }
    free(scores);
}

/* ============================================================================
 * Config & Layer Pattern Detection
 * ============================================================================ */

static const char *CASCADE3_DEFAULT_PATTERN =
    "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";

void tripi_nh_config_cascade3_default(TriPiNemotronHConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_layers              = 52;
    cfg->hidden_size           = 2688;
    cfg->vocab_size            = 131072;
    cfg->max_context           = 1048576;
    cfg->rms_norm_eps          = 1e-5f;

    cfg->n_heads               = 32;
    cfg->n_kv_heads            = 2;
    cfg->head_dim              = 128;
    /* Nemotron-H / Cascade-3 attention is pure NoPE (no RoPE applied to Q/K). */
    cfg->rope_dim              = 0;
    cfg->rope_theta            = 10000.0f;

    cfg->ssm_conv_kernel       = 4;
    cfg->ssm_state_size        = 128;
    cfg->ssm_n_groups          = 8;
    cfg->ssm_inner_size        = 4096;
    cfg->ssm_n_heads           = 64;
    cfg->ssm_head_dim          = 64;
    cfg->ssm_dt_min            = 0.0f;
    cfg->ssm_dt_max            = 0.0f;

    cfg->n_experts             = 128;
    cfg->n_experts_used        = 6;
    cfg->moe_ff_size           = 1856;
    cfg->shared_ff_size        = 3712;
    cfg->n_shared_experts      = 1;
    cfg->norm_topk_prob        = true;
    cfg->routed_scaling_factor = 2.5f;

    tripi_nh_detect_layer_types(NULL, NULL, cfg->n_layers, CASCADE3_DEFAULT_PATTERN, cfg->layer_types);
    for (int32_t i = 0; i < cfg->n_layers; i++) {
        if (cfg->layer_types[i] == TRIPI_NH_LAYER_MAMBA2) cfg->n_mamba_layers++;
        else if (cfg->layer_types[i] == TRIPI_NH_LAYER_MOE) cfg->n_moe_layers++;
        else cfg->n_attn_layers++;
    }
}

int tripi_nh_detect_layer_types(
    const int32_t *ff_lens,
    const int32_t *kv_heads,
    int32_t n_layers,
    const char *pattern_opt,
    TriPiNemotronHLayerType *out_types
) {
    if (!out_types || n_layers <= 0 || n_layers > TRIPI_NH_MAX_LAYERS) return -1;

    if (pattern_opt && (int32_t)strlen(pattern_opt) == n_layers) {
        for (int32_t i = 0; i < n_layers; i++) {
            char c = pattern_opt[i];
            if (c == 'M') out_types[i] = TRIPI_NH_LAYER_MAMBA2;
            else if (c == 'E') out_types[i] = TRIPI_NH_LAYER_MOE;
            else if (c == '*') out_types[i] = TRIPI_NH_LAYER_ATTN;
            else return -2;
        }
        return 0;
    }

    if (!ff_lens && !kv_heads) return -3;

    for (int32_t i = 0; i < n_layers; i++) {
        if (kv_heads && kv_heads[i] > 0) {
            out_types[i] = TRIPI_NH_LAYER_ATTN;
        } else if (ff_lens && ff_lens[i] > 0) {
            out_types[i] = TRIPI_NH_LAYER_MOE;
        } else {
            out_types[i] = TRIPI_NH_LAYER_MAMBA2;
        }
    }
    return 0;
}

int tripi_nh_config_from_gguf(
    const TriPiGguf *g,
    TriPiNemotronHConfig *cfg,
    char *err_buf,
    size_t err_cap
) {
    if (!g || !cfg) {
        nh_set_err(err_buf, err_cap, "NULL argument to tripi_nh_config_from_gguf");
        return -1;
    }
    const char *arch = tripi_gguf_arch(g);
    if (!arch || (strcmp(arch, "nemotron_h_moe") != 0 && strcmp(arch, "nemotron_h") != 0)) {
        nh_set_err(err_buf, err_cap, "Unsupported GGUF architecture '%s' (expected nemotron_h_moe)", arch ? arch : "");
        return -2;
    }

    tripi_nh_config_cascade3_default(cfg);
    cfg->n_mamba_layers = 0;
    cfg->n_moe_layers   = 0;
    cfg->n_attn_layers  = 0;

    cfg->n_layers     = (int32_t)tripi_gguf_arch_i64(g, "block_count", cfg->n_layers);
    cfg->hidden_size  = (int32_t)tripi_gguf_arch_i64(g, "embedding_length", cfg->hidden_size);
    cfg->vocab_size   = (int32_t)tripi_gguf_arch_i64(g, "vocab_size", cfg->vocab_size);
    cfg->max_context  = (int32_t)tripi_gguf_arch_i64(g, "context_length", cfg->max_context);
    cfg->rms_norm_eps = (float)tripi_gguf_arch_f64(g, "attention.layer_norm_rms_epsilon", cfg->rms_norm_eps);

    if (cfg->n_layers <= 0 || cfg->n_layers > TRIPI_NH_MAX_LAYERS) {
        nh_set_err(err_buf, err_cap, "Invalid block_count=%d", cfg->n_layers);
        return -3;
    }

    cfg->n_heads    = (int32_t)tripi_gguf_arch_i64(g, "attention.head_count", cfg->n_heads);
    cfg->head_dim   = (int32_t)tripi_gguf_arch_i64(g, "attention.key_length", cfg->head_dim);
    /* Nemotron-H / Nemotron-H-MoE uses pure NoPE attention (matching HF
     * NemotronHAttention and llama.cpp nemotron-h). convert_hf_to_gguf.py emits
     * an unused legacy rope.dimension_count (e.g. 84); ignore it so Q/K are
     * never spuriously rotated and CHSP headers record rope_dim = 0. */
    cfg->rope_dim   = 0;
    cfg->rope_theta = (float)tripi_gguf_arch_f64(g, "rope.freq_base", cfg->rope_theta);

    cfg->ssm_conv_kernel = (int32_t)tripi_gguf_arch_i64(g, "ssm.conv_kernel", cfg->ssm_conv_kernel);
    cfg->ssm_state_size  = (int32_t)tripi_gguf_arch_i64(g, "ssm.state_size", cfg->ssm_state_size);
    cfg->ssm_n_groups    = (int32_t)tripi_gguf_arch_i64(g, "ssm.group_count", cfg->ssm_n_groups);
    cfg->ssm_inner_size  = (int32_t)tripi_gguf_arch_i64(g, "ssm.inner_size", cfg->ssm_inner_size);
    cfg->ssm_n_heads     = (int32_t)tripi_gguf_arch_i64(g, "ssm.time_step_rank", cfg->ssm_n_heads);
    if (cfg->ssm_n_heads > 0) {
        cfg->ssm_head_dim = cfg->ssm_inner_size / cfg->ssm_n_heads;
    }

    cfg->n_experts             = (int32_t)tripi_gguf_arch_i64(g, "expert_count", cfg->n_experts);
    cfg->n_experts_used        = (int32_t)tripi_gguf_arch_i64(g, "expert_used_count", cfg->n_experts_used);
    cfg->moe_ff_size           = (int32_t)tripi_gguf_arch_i64(g, "expert_feed_forward_length", cfg->moe_ff_size);
    cfg->shared_ff_size        = (int32_t)tripi_gguf_arch_i64(g, "expert_shared_feed_forward_length", cfg->shared_ff_size);
    cfg->n_shared_experts      = (int32_t)tripi_gguf_arch_i64(g, "expert_shared_count", cfg->n_shared_experts);
    cfg->norm_topk_prob        = tripi_gguf_arch_bool(g, "expert_weights_norm", cfg->norm_topk_prob);
    cfg->routed_scaling_factor = (float)tripi_gguf_arch_f64(g, "expert_weights_scale", cfg->routed_scaling_factor);

    /* Extract per-layer feed_forward_length & attention.head_count_kv arrays */
    int32_t ff_arr[TRIPI_NH_MAX_LAYERS] = {0};
    int32_t kv_arr[TRIPI_NH_MAX_LAYERS] = {0};
    bool has_arrays = false;

    const TriPiGgufKv *kv_ff = tripi_gguf_arch_kv(g, "feed_forward_length");
    if (kv_ff && kv_ff->vtype == TRIPI_GGUF_TYPE_ARRAY && (int32_t)kv_ff->v.arr.count >= cfg->n_layers) {
        has_arrays = true;
        for (int32_t i = 0; i < cfg->n_layers; i++) {
            ff_arr[i] = (int32_t)tripi_gguf_arr_i64(&kv_ff->v.arr, (uint64_t)i);
        }
    }

    const TriPiGgufKv *kv_nkv = tripi_gguf_arch_kv(g, "attention.head_count_kv");
    if (kv_nkv && kv_nkv->vtype == TRIPI_GGUF_TYPE_ARRAY && (int32_t)kv_nkv->v.arr.count >= cfg->n_layers) {
        has_arrays = true;
        for (int32_t i = 0; i < cfg->n_layers; i++) {
            kv_arr[i] = (int32_t)tripi_gguf_arr_i64(&kv_nkv->v.arr, (uint64_t)i);
            if (kv_arr[i] > 0) cfg->n_kv_heads = kv_arr[i];
        }
    } else if (kv_nkv) {
        cfg->n_kv_heads = (int32_t)tripi_gguf_arch_i64(g, "attention.head_count_kv", cfg->n_kv_heads);
    }

    if (has_arrays) {
        tripi_nh_detect_layer_types(ff_arr, kv_arr, cfg->n_layers, NULL, cfg->layer_types);
    } else {
        /* Fallback: detect per-layer type directly from tensor presence */
        for (int32_t i = 0; i < cfg->n_layers; i++) {
            if (tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_q.weight", i)) {
                cfg->layer_types[i] = TRIPI_NH_LAYER_ATTN;
            } else if (tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_gate_inp.weight", i)) {
                cfg->layer_types[i] = TRIPI_NH_LAYER_MOE;
            } else {
                cfg->layer_types[i] = TRIPI_NH_LAYER_MAMBA2;
            }
        }
    }

    for (int32_t i = 0; i < cfg->n_layers; i++) {
        if (cfg->layer_types[i] == TRIPI_NH_LAYER_MAMBA2) cfg->n_mamba_layers++;
        else if (cfg->layer_types[i] == TRIPI_NH_LAYER_MOE) cfg->n_moe_layers++;
        else cfg->n_attn_layers++;
    }

    return 0;
}

/* ============================================================================
 * Model Runtime Structures & KV Cache
 * ============================================================================ */

typedef struct {
    TriPiNemotronHLayerType type;
    int32_t state_idx; /* index into mamba_states (for M) or kv_caches (for *) */

    float *attn_norm; /* [H] */

    /* Mamba-2 weights */
    TriPiNhWeight ssm_in;       /* [in_proj_dim, H] */
    TriPiNhWeight ssm_out;      /* [H, inner_size] */
    float        *ssm_conv_w;   /* [conv_dim, d_conv] */
    float        *ssm_conv_b;   /* [conv_dim] */
    float        *ssm_dt_bias;  /* [ssm_n_heads] */
    float        *ssm_a;        /* [ssm_n_heads] (negative) */
    float        *ssm_d;        /* [ssm_n_heads] */
    float        *ssm_norm;     /* [inner_size] */

    /* Sparse MoE weights */
    TriPiNhWeight ffn_gate_inp;   /* [n_experts, H] */
    float        *exp_probs_bias; /* [n_experts] (optional) */
    TriPiNhWeight ffn_up_exps;    /* [moe_ff, H] x n_experts */
    TriPiNhWeight ffn_down_exps;  /* [H, moe_ff] x n_experts */
    TriPiNhWeight ffn_up_shexp;   /* [shared_ff, H] */
    TriPiNhWeight ffn_down_shexp; /* [H, shared_ff] */

    /* GQA Attention weights */
    TriPiNhWeight attn_q;       /* [n_heads * head_dim, H] */
    TriPiNhWeight attn_k;       /* [n_kv_heads * head_dim, H] */
    TriPiNhWeight attn_v;       /* [n_kv_heads * head_dim, H] */
    TriPiNhWeight attn_output;  /* [H, n_heads * head_dim] */
} TriPiNhLayer;

typedef struct {
    float *conv_state; /* [(d_conv - 1) * conv_dim] */
    float *ssm_state;  /* [ssm_n_heads * ssm_head_dim * ssm_state_size] */
} TriPiNhMambaState;

typedef struct {
    uint8_t *k_data; /* [max_seq_len * n_kv_heads * head_bytes] */
    uint8_t *v_data;
    size_t   head_bytes;
    size_t   data_map_bytes;
} TriPiNhKvCache;

struct TriPiNemotronH {
    TriPiNemotronHConfig cfg;
    TriPiNemotronHOpts   opts;
    TriPiNemotronHStats  stats;

    TriPiNhPool *pool;
    int32_t      pos;
    int32_t      conv_dim;
    int32_t      ssm_in_dim;

    /* Global weights */
    TriPiNhWeight token_embd;
    float        *output_norm;
    TriPiNhWeight output_w;
    bool          output_tied;
    bool          use_quant_act;

    TriPiNhLayer      *layers;
    TriPiNhMambaState *mamba_states; /* [n_mamba_layers] */
    TriPiNhKvCache    *kv_caches;    /* [n_attn_layers] */

    /* Owned allocations (for FP32 dequantized small tensors or synthetic weights) */
    void **owned_ptrs;
    size_t n_owned;
    size_t cap_owned;

    /* Scratch buffers (reused across calls, zero malloc in hot loop) */
    float *scratch_h;       /* [chunk_size * H] */
    float *last_hidden;     /* [H] final pre-norm hidden state from last prefill/decode */
    bool   last_hidden_valid;
    float *scratch_norm;    /* [H] */
    float *scratch_zxbcdt;  /* [ssm_in_dim] */
    float *scratch_xbc;     /* [conv_dim] */
    float *scratch_ssm_y;   /* [ssm_inner_size] */
    float *scratch_ssm_yn;  /* [ssm_inner_size] */
    float *scratch_q;       /* [n_heads * head_dim] */
    float *scratch_k;       /* [n_kv_heads * head_dim] */
    float *scratch_v;       /* [n_kv_heads * head_dim] */
    float *scratch_attn_o;  /* [n_heads * head_dim] */
    float *scratch_proj_o;  /* [H] */
    float *scratch_router;  /* [n_experts] */
    float *scratch_moe_h;   /* [max(moe_ff, shared_ff)] */
    float *scratch_moe_acc; /* [H] */
    float *scratch_scores;  /* [n_threads * max_seq_len] */
    NhQ8KBlock *scratch_q8k;
    NhQ80Block *scratch_q80;
    NhQ8KBlock *scratch_q8k_moe;
    NhQ80Block *scratch_q80_moe;
    int32_t     max_q_cols;
};

struct TriPiNemotronHState {
    int32_t pos;
    int32_t n_mamba;
    int32_t n_attn;
    size_t  conv_bytes;
    size_t  ssm_bytes;
    size_t  kv_layer_bytes;
    uint8_t *mamba_blob;
    uint8_t *kv_blob;
};

static int nh_track_owned(TriPiNemotronH *m, void *ptr) {
    if (!ptr) return 0;
    if (m->n_owned == m->cap_owned) {
        size_t nc = m->cap_owned ? m->cap_owned * 2 : 256;
        void **np = (void **)realloc(m->owned_ptrs, nc * sizeof(void *));
        if (!np) return -1;
        m->owned_ptrs = np;
        m->cap_owned = nc;
    }
    m->owned_ptrs[m->n_owned++] = ptr;
    return 0;
}

static size_t nh_kv_head_bytes(TriPiNemotronHKvType kv_type, int32_t head_dim) {
    if (kv_type == TRIPI_NH_KV_F32) return (size_t)head_dim * sizeof(float);
    if (kv_type == TRIPI_NH_KV_Q8_0 && (head_dim % 32 == 0)) return (size_t)(head_dim / 32) * 34;
    return (size_t)head_dim * sizeof(uint16_t); /* F16 default/fallback */
}

static void nh_kv_store_vec(uint8_t *dst, const float *src, int32_t head_dim, TriPiNemotronHKvType kv_type) {
    if (kv_type == TRIPI_NH_KV_F32) {
        memcpy(dst, src, (size_t)head_dim * sizeof(float));
        return;
    }
    if (kv_type == TRIPI_NH_KV_Q8_0 && (head_dim % 32 == 0)) {
        int32_t nb = head_dim / 32;
        for (int32_t b = 0; b < nb; b++) {
            const float *sb = src + b * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; j++) {
                float a = fabsf(sb[j]);
                if (a > amax) amax = a;
            }
            uint8_t *blk = dst + (size_t)b * 34;
            if (amax == 0.0f) {
                memset(blk, 0, 34u);
                continue;
            }
            uint16_t dh = nh_f32_to_fp16(amax / 127.0f);
            float s_eff = nh_fp16_to_f32(dh);
            if (s_eff == 0.0f) {
                dh = 0x0001u; /* smallest positive FP16 subnormal 2^-24 per CHSP-v2.md §4 */
                s_eff = nh_fp16_to_f32(dh);
            }
            memcpy(blk, &dh, 2);
            int8_t *qs = (int8_t *)(blk + 2);
            for (int j = 0; j < 32; j++) {
                qs[j] = (int8_t)tripi_hs_round_ties_even_clamp_i8(sb[j] / s_eff);
            }
        }
        return;
    }
    /* F16 */
    uint16_t *h = (uint16_t *)dst;
    for (int32_t i = 0; i < head_dim; i++) h[i] = nh_f32_to_fp16(src[i]);
}

static float nh_kv_dot(const float *q, const uint8_t *k_raw, int32_t head_dim, TriPiNemotronHKvType kv_type) {
    if (kv_type == TRIPI_NH_KV_F32) return nh_dot_f32(q, (const float *)k_raw, head_dim);
    if (kv_type == TRIPI_NH_KV_Q8_0 && (head_dim % 32 == 0)) return nh_dot_q8_0_row(k_raw, q, head_dim);
    return nh_dot_f16_row(k_raw, q, head_dim);
}

static void nh_kv_accum_v(float *out, float w, const uint8_t *v_raw, int32_t head_dim, TriPiNemotronHKvType kv_type) {
    if (kv_type == TRIPI_NH_KV_F32) {
        const float *vf = (const float *)v_raw;
        for (int32_t d = 0; d < head_dim; d++) out[d] += w * vf[d];
        return;
    }
    if (kv_type == TRIPI_NH_KV_Q8_0 && (head_dim % 32 == 0)) {
        int32_t nb = head_dim / 32;
        for (int32_t b = 0; b < nb; b++) {
            const uint8_t *blk = v_raw + (size_t)b * 34;
            float wd = w * nh_fp16_to_f32(nh_rd_u16(blk));
            const int8_t *qs = (const int8_t *)(blk + 2);
            float *ob = out + b * 32;
            for (int j = 0; j < 32; j++) ob[j] += wd * (float)qs[j];
        }
        return;
    }
    const uint16_t *vh = (const uint16_t *)v_raw;
    for (int32_t d = 0; d < head_dim; d++) out[d] += w * nh_fp16_to_f32(vh[d]);
}

/* Allocate runtime states & scratch buffers */
static int nh_alloc_runtime(TriPiNemotronH *m, char *err_buf, size_t err_cap) {
    const TriPiNemotronHConfig *c = &m->cfg;
    m->conv_dim   = c->ssm_inner_size + 2 * c->ssm_n_groups * c->ssm_state_size;
    m->ssm_in_dim = c->ssm_inner_size + m->conv_dim + c->ssm_n_heads;

    if (m->opts.max_seq_len <= 0) m->opts.max_seq_len = 8192;
    if (m->opts.chunk_size  <= 0) m->opts.chunk_size  = 128;
    if (m->opts.n_threads   <= 0) m->opts.n_threads   = 1;

    m->pool = nh_pool_create(m->opts.n_threads);
    int32_t nt = m->pool ? m->pool->n_threads : 1;

    /* Mamba-2 states */
    if (c->n_mamba_layers > 0) {
        m->mamba_states = (TriPiNhMambaState *)calloc((size_t)c->n_mamba_layers, sizeof(TriPiNhMambaState));
        if (!m->mamba_states) { nh_set_err(err_buf, err_cap, "OOM allocating mamba_states"); return -1; }
        size_t conv_ne = (size_t)(c->ssm_conv_kernel - 1) * (size_t)m->conv_dim;
        size_t ssm_ne  = (size_t)c->ssm_n_heads * (size_t)c->ssm_head_dim * (size_t)c->ssm_state_size;
        for (int32_t i = 0; i < c->n_mamba_layers; i++) {
            m->mamba_states[i].conv_state = (float *)calloc(conv_ne, sizeof(float));
            m->mamba_states[i].ssm_state  = (float *)calloc(ssm_ne, sizeof(float));
            if (!m->mamba_states[i].conv_state || !m->mamba_states[i].ssm_state) {
                nh_set_err(err_buf, err_cap, "OOM allocating Mamba-2 state %d", i);
                return -1;
            }
        }
        m->stats.ssm_state_bytes = (size_t)c->n_mamba_layers * (conv_ne + ssm_ne) * sizeof(float);
    }

    /* Attention KV caches */
    if (c->n_attn_layers > 0) {
        m->kv_caches = (TriPiNhKvCache *)calloc((size_t)c->n_attn_layers, sizeof(TriPiNhKvCache));
        if (!m->kv_caches) { nh_set_err(err_buf, err_cap, "OOM allocating kv_caches"); return -1; }
        size_t hb = nh_kv_head_bytes(m->opts.kv_type, c->head_dim);
        size_t layer_bytes = (size_t)m->opts.max_seq_len * (size_t)c->n_kv_heads * hb;
        for (int32_t i = 0; i < c->n_attn_layers; i++) {
            size_t mb_k = 0u, mb_v = 0u;
            m->kv_caches[i].head_bytes = hb;
            m->kv_caches[i].k_data = (uint8_t *)tripi_anon_kv_alloc(layer_bytes, &mb_k);
            m->kv_caches[i].v_data = (uint8_t *)tripi_anon_kv_alloc(layer_bytes, &mb_v);
            m->kv_caches[i].data_map_bytes = mb_k ? mb_k : mb_v;
            if (!m->kv_caches[i].k_data || !m->kv_caches[i].v_data) {
                nh_set_err(err_buf, err_cap, "OOM allocating KV cache %d", i);
                return -1;
            }
        }
        m->stats.kv_cache_bytes = (size_t)c->n_attn_layers * layer_bytes * 2;
    }

    /* Scratch buffers */
    int32_t max_ff = c->moe_ff_size > c->shared_ff_size ? c->moe_ff_size : c->shared_ff_size;
    if (max_ff < 1) max_ff = 1;
    int32_t q_dim  = c->n_heads * c->head_dim;
    int32_t kv_dim = c->n_kv_heads * c->head_dim;

    m->scratch_h       = (float *)calloc((size_t)m->opts.chunk_size * (size_t)c->hidden_size, sizeof(float));
    m->last_hidden     = (float *)calloc((size_t)c->hidden_size, sizeof(float));
    m->scratch_norm    = (float *)calloc((size_t)c->hidden_size, sizeof(float));
    m->scratch_zxbcdt  = (float *)calloc((size_t)(m->ssm_in_dim > 0 ? m->ssm_in_dim : 1), sizeof(float));
    m->scratch_xbc     = (float *)calloc((size_t)(m->conv_dim > 0 ? m->conv_dim : 1), sizeof(float));
    m->scratch_ssm_y   = (float *)calloc((size_t)(c->ssm_inner_size > 0 ? c->ssm_inner_size : 1), sizeof(float));
    m->scratch_ssm_yn  = (float *)calloc((size_t)(c->ssm_inner_size > 0 ? c->ssm_inner_size : 1), sizeof(float));
    m->scratch_q       = (float *)calloc((size_t)(q_dim > 0 ? q_dim : 1), sizeof(float));
    m->scratch_k       = (float *)calloc((size_t)(kv_dim > 0 ? kv_dim : 1), sizeof(float));
    m->scratch_v       = (float *)calloc((size_t)(kv_dim > 0 ? kv_dim : 1), sizeof(float));
    m->scratch_attn_o  = (float *)calloc((size_t)(q_dim > 0 ? q_dim : 1), sizeof(float));
    m->scratch_proj_o  = (float *)calloc((size_t)c->hidden_size, sizeof(float));
    m->scratch_router  = (float *)calloc((size_t)(c->n_experts > 0 ? c->n_experts : 1), sizeof(float));
    m->scratch_moe_h   = (float *)calloc((size_t)max_ff, sizeof(float));
    m->scratch_moe_acc = (float *)calloc((size_t)c->hidden_size, sizeof(float));
    m->scratch_scores  = (float *)calloc((size_t)nt * (size_t)m->opts.max_seq_len, sizeof(float));

    int32_t max_cols = c->hidden_size;
    if (c->ssm_inner_size > max_cols) max_cols = c->ssm_inner_size;
    if (q_dim > max_cols) max_cols = q_dim;
    if (max_ff > max_cols) max_cols = max_ff;
    if (max_cols < 256) max_cols = 256;
    m->max_q_cols = max_cols;
    size_t n_q8k = (size_t)((max_cols + 255) / 256);
    size_t n_q80 = (size_t)((max_cols + 31) / 32);
    m->scratch_q8k = (NhQ8KBlock *)calloc(n_q8k, sizeof(NhQ8KBlock));
    m->scratch_q80 = (NhQ80Block *)calloc(n_q80, sizeof(NhQ80Block));
    m->scratch_q8k_moe = (NhQ8KBlock *)calloc(n_q8k, sizeof(NhQ8KBlock));
    m->scratch_q80_moe = (NhQ80Block *)calloc(n_q80, sizeof(NhQ80Block));

    /* Quantized-activation SDOT path: default ON on ARMv9.2 dotprod (3.14x-3.49x speedup on
     * Cascade-3-30B-A3B); set TRIPI_NH_QUANT_ACT=0/off/false for strict FP32 reference mode.
     * On non-SDOT hosts, defaults OFF unless explicitly enabled via TRIPI_NH_QUANT_ACT=1. */
    const char *qa_env = getenv("TRIPI_NH_QUANT_ACT");
    if (qa_env && qa_env[0]) {
        m->use_quant_act = !(qa_env[0] == '0' || qa_env[0] == 'f' || qa_env[0] == 'F' ||
                             qa_env[0] == 'n' || qa_env[0] == 'N' ||
                             ((qa_env[0] == 'o' || qa_env[0] == 'O') && (qa_env[1] == 'f' || qa_env[1] == 'F')));
    } else {
        m->use_quant_act = (NH_HAS_SDOT != 0);
    }

    if (!m->scratch_h || !m->last_hidden || !m->scratch_norm || !m->scratch_zxbcdt || !m->scratch_xbc ||
        !m->scratch_ssm_y || !m->scratch_ssm_yn || !m->scratch_q || !m->scratch_k ||
        !m->scratch_v || !m->scratch_attn_o || !m->scratch_proj_o || !m->scratch_router ||
        !m->scratch_moe_h || !m->scratch_moe_acc || !m->scratch_scores ||
        !m->scratch_q8k || !m->scratch_q80 || !m->scratch_q8k_moe || !m->scratch_q80_moe) {
        nh_set_err(err_buf, err_cap, "OOM allocating scratch buffers");
        return -1;
    }
    return 0;
}

static int nh_bind_weight_2d(
    const TriPiGguf *g,
    const char *name,
    int32_t expect_cols,
    int32_t expect_rows,
    TriPiNhWeight *out,
    char *err_buf,
    size_t err_cap
) {
    const TriPiGgufTensor *t = tripi_gguf_find_tensor(g, name);
    if (!t) {
        nh_set_err(err_buf, err_cap, "Missing required GGUF tensor '%s'", name);
        return -1;
    }
    if (expect_cols <= 0 || expect_rows <= 0 ||
        !tripi_gguf_tensor_match_2d(t, (uint64_t)expect_cols, (uint64_t)expect_rows)) {
        nh_set_err(err_buf, err_cap, "Tensor '%s' shape ndims=%u [%llu,%llu] != expected [%d,%d]",
                   name, t->ndims, (unsigned long long)t->dims[0],
                   (unsigned long long)tripi_gguf_tensor_dim(t, 1u),
                   expect_cols, expect_rows);
        return -2;
    }
    uint64_t need_bytes = (uint64_t)expect_rows * (uint64_t)t->row_bytes;
    if (!t->ptr || t->row_bytes == 0 || t->nbytes < need_bytes) {
        nh_set_err(err_buf, err_cap, "Tensor '%s' truncated (%llu < %llu bytes)",
                   name, (unsigned long long)t->nbytes, (unsigned long long)need_bytes);
        return -3;
    }
    out->data          = t->ptr;
    out->ggml_type     = t->ggml_type;
    out->cols          = expect_cols;
    out->rows          = expect_rows;
    out->row_bytes     = (size_t)t->row_bytes;
    out->expert_stride = 0;
    return 0;
}

static int nh_bind_weight_3d(
    const TriPiGguf *g,
    const char *name,
    int32_t expect_cols,
    int32_t expect_rows,
    int32_t expect_exps,
    TriPiNhWeight *out,
    char *err_buf,
    size_t err_cap
) {
    const TriPiGgufTensor *t = tripi_gguf_find_tensor(g, name);
    if (!t) {
        nh_set_err(err_buf, err_cap, "Missing required 3D GGUF tensor '%s'", name);
        return -1;
    }
    if (expect_cols <= 0 || expect_rows <= 0 || expect_exps <= 0 ||
        !tripi_gguf_tensor_match_3d(t, (uint64_t)expect_cols, (uint64_t)expect_rows, (uint64_t)expect_exps)) {
        nh_set_err(err_buf, err_cap, "Tensor '%s' shape ndims=%u [%llu,%llu,%llu] != expected [%d,%d,%d]",
                   name, t->ndims, (unsigned long long)t->dims[0],
                   (unsigned long long)tripi_gguf_tensor_dim(t, 1u),
                   (unsigned long long)tripi_gguf_tensor_dim(t, 2u),
                   expect_cols, expect_rows, expect_exps);
        return -2;
    }
    uint64_t need_bytes = (uint64_t)expect_exps * (uint64_t)expect_rows * (uint64_t)t->row_bytes;
    if (!t->ptr || t->row_bytes == 0 || t->nbytes < need_bytes) {
        nh_set_err(err_buf, err_cap, "3D tensor '%s' truncated (%llu < %llu bytes)",
                   name, (unsigned long long)t->nbytes, (unsigned long long)need_bytes);
        return -3;
    }
    out->data          = t->ptr;
    out->ggml_type     = t->ggml_type;
    out->cols          = expect_cols;
    out->rows          = expect_rows;
    out->row_bytes     = (size_t)t->row_bytes;
    out->expert_stride = (size_t)expect_rows * (size_t)t->row_bytes;
    return 0;
}

static float *nh_load_f32(
    TriPiNemotronH *m,
    const TriPiGguf *g,
    const char *name,
    size_t expect_ne,
    bool required,
    bool *out_err,
    char *err_buf,
    size_t err_cap
) {
    if (out_err) *out_err = false;
    const TriPiGgufTensor *t = tripi_gguf_find_tensor(g, name);
    if (!t) {
        if (required) {
            nh_set_err(err_buf, err_cap, "Missing required FP32 tensor '%s'", name);
            if (out_err) *out_err = true;
        }
        return NULL;
    }
    size_t ne = 0;
    float *p = tripi_gguf_alloc_f32(g, name, &ne);
    if (!p) {
        nh_set_err(err_buf, err_cap, "Failed to decode FP32 tensor '%s'", name);
        if (out_err) *out_err = true;
        return NULL;
    }
    if (expect_ne > 0 && ne != expect_ne) {
        free(p);
        nh_set_err(err_buf, err_cap, "Tensor '%s' element count %zu != expected %zu", name, ne, expect_ne);
        if (out_err) *out_err = true;
        return NULL;
    }
    if (nh_track_owned(m, p) != 0) {
        free(p);
        nh_set_err(err_buf, err_cap, "OOM tracking tensor '%s'", name);
        if (out_err) *out_err = true;
        return NULL;
    }
    return p;
}

TriPiNemotronH *tripi_nh_open_gguf(
    const TriPiGguf *g,
    const TriPiNemotronHOpts *opts,
    char *err_buf,
    size_t err_cap
) {
    TriPiNemotronH *m = (TriPiNemotronH *)calloc(1, sizeof(*m));
    if (!m) { nh_set_err(err_buf, err_cap, "OOM"); return NULL; }
    if (opts) m->opts = *opts;

    if (tripi_nh_config_from_gguf(g, &m->cfg, err_buf, err_cap) != 0) {
        tripi_nh_close(m);
        return NULL;
    }

    const TriPiNemotronHConfig *c = &m->cfg;
    if (nh_alloc_runtime(m, err_buf, err_cap) != 0) {
        tripi_nh_close(m);
        return NULL;
    }

    if (nh_bind_weight_2d(g, "token_embd.weight", c->hidden_size, c->vocab_size, &m->token_embd, err_buf, err_cap) != 0) {
        tripi_nh_close(m);
        return NULL;
    }
    bool f32_err = false;
    m->output_norm = nh_load_f32(m, g, "output_norm.weight", (size_t)c->hidden_size, true, &f32_err, err_buf, err_cap);
    if (!m->output_norm || f32_err) { tripi_nh_close(m); return NULL; }
    if (tripi_gguf_find_tensor(g, "output.weight")) {
        if (nh_bind_weight_2d(g, "output.weight", c->hidden_size, c->vocab_size, &m->output_w, err_buf, err_cap) != 0) {
            tripi_nh_close(m);
            return NULL;
        }
        m->output_tied = false;
    } else {
        m->output_w = m->token_embd; /* tied embeddings fallback */
        m->output_tied = true;
    }

    m->layers = (TriPiNhLayer *)calloc((size_t)c->n_layers, sizeof(TriPiNhLayer));
    if (!m->layers) { nh_set_err(err_buf, err_cap, "OOM allocating layers"); tripi_nh_close(m); return NULL; }

    int32_t m_idx = 0, a_idx = 0;
    char tname[128];
    for (int32_t l = 0; l < c->n_layers; l++) {
        TriPiNhLayer *L = &m->layers[l];
        L->type = c->layer_types[l];

        snprintf(tname, sizeof(tname), "blk.%d.attn_norm.weight", l);
        L->attn_norm = nh_load_f32(m, g, tname, (size_t)c->hidden_size, true, &f32_err, err_buf, err_cap);
        if (!L->attn_norm || f32_err) { tripi_nh_close(m); return NULL; }

        if (L->type == TRIPI_NH_LAYER_MAMBA2) {
            L->state_idx = m_idx++;
            snprintf(tname, sizeof(tname), "blk.%d.ssm_in.weight", l);
            if (nh_bind_weight_2d(g, tname, c->hidden_size, m->ssm_in_dim, &L->ssm_in, err_buf, err_cap) != 0) goto fail;
            snprintf(tname, sizeof(tname), "blk.%d.ssm_out.weight", l);
            if (nh_bind_weight_2d(g, tname, c->ssm_inner_size, c->hidden_size, &L->ssm_out, err_buf, err_cap) != 0) goto fail;

            snprintf(tname, sizeof(tname), "blk.%d.ssm_conv1d.weight", l);
            L->ssm_conv_w = nh_load_f32(m, g, tname, (size_t)c->ssm_conv_kernel * (size_t)m->conv_dim, true, &f32_err, err_buf, err_cap);
            if (!L->ssm_conv_w || f32_err) goto fail;
            snprintf(tname, sizeof(tname), "blk.%d.ssm_conv1d.bias", l);
            L->ssm_conv_b = nh_load_f32(m, g, tname, (size_t)m->conv_dim, false, &f32_err, err_buf, err_cap);
            if (f32_err) goto fail;
            snprintf(tname, sizeof(tname), "blk.%d.ssm_dt.bias", l);
            L->ssm_dt_bias = nh_load_f32(m, g, tname, (size_t)c->ssm_n_heads, false, &f32_err, err_buf, err_cap);
            if (f32_err) goto fail;
            snprintf(tname, sizeof(tname), "blk.%d.ssm_a", l);
            L->ssm_a = nh_load_f32(m, g, tname, (size_t)c->ssm_n_heads, true, &f32_err, err_buf, err_cap);
            if (!L->ssm_a || f32_err) goto fail;
            snprintf(tname, sizeof(tname), "blk.%d.ssm_d", l);
            L->ssm_d = nh_load_f32(m, g, tname, (size_t)c->ssm_n_heads, false, &f32_err, err_buf, err_cap);
            if (f32_err) goto fail;
            snprintf(tname, sizeof(tname), "blk.%d.ssm_norm.weight", l);
            L->ssm_norm = nh_load_f32(m, g, tname, (size_t)c->ssm_inner_size, true, &f32_err, err_buf, err_cap);
            if (!L->ssm_norm || f32_err) goto fail;

        } else if (L->type == TRIPI_NH_LAYER_MOE) {
            L->state_idx = -1;
            snprintf(tname, sizeof(tname), "blk.%d.ffn_gate_inp.weight", l);
            if (nh_bind_weight_2d(g, tname, c->hidden_size, c->n_experts, &L->ffn_gate_inp, err_buf, err_cap) != 0) goto fail;
            snprintf(tname, sizeof(tname), "blk.%d.exp_probs_b.bias", l);
            L->exp_probs_bias = nh_load_f32(m, g, tname, (size_t)c->n_experts, false, &f32_err, err_buf, err_cap);
            if (f32_err) goto fail;
            snprintf(tname, sizeof(tname), "blk.%d.ffn_up_exps.weight", l);
            if (nh_bind_weight_3d(g, tname, c->hidden_size, c->moe_ff_size, c->n_experts, &L->ffn_up_exps, err_buf, err_cap) != 0) goto fail;
            snprintf(tname, sizeof(tname), "blk.%d.ffn_down_exps.weight", l);
            if (nh_bind_weight_3d(g, tname, c->moe_ff_size, c->hidden_size, c->n_experts, &L->ffn_down_exps, err_buf, err_cap) != 0) goto fail;

            if (c->n_shared_experts > 0 && c->shared_ff_size > 0) {
                snprintf(tname, sizeof(tname), "blk.%d.ffn_up_shexp.weight", l);
                if (nh_bind_weight_2d(g, tname, c->hidden_size, c->shared_ff_size, &L->ffn_up_shexp, err_buf, err_cap) != 0) goto fail;
                snprintf(tname, sizeof(tname), "blk.%d.ffn_down_shexp.weight", l);
                if (nh_bind_weight_2d(g, tname, c->shared_ff_size, c->hidden_size, &L->ffn_down_shexp, err_buf, err_cap) != 0) goto fail;
            }

        } else { /* TRIPI_NH_LAYER_ATTN */
            L->state_idx = a_idx++;
            int32_t q_dim  = c->n_heads * c->head_dim;
            int32_t kv_dim = c->n_kv_heads * c->head_dim;
            snprintf(tname, sizeof(tname), "blk.%d.attn_q.weight", l);
            if (nh_bind_weight_2d(g, tname, c->hidden_size, q_dim, &L->attn_q, err_buf, err_cap) != 0) goto fail;
            snprintf(tname, sizeof(tname), "blk.%d.attn_k.weight", l);
            if (nh_bind_weight_2d(g, tname, c->hidden_size, kv_dim, &L->attn_k, err_buf, err_cap) != 0) goto fail;
            snprintf(tname, sizeof(tname), "blk.%d.attn_v.weight", l);
            if (nh_bind_weight_2d(g, tname, c->hidden_size, kv_dim, &L->attn_v, err_buf, err_cap) != 0) goto fail;
            snprintf(tname, sizeof(tname), "blk.%d.attn_output.weight", l);
            if (nh_bind_weight_2d(g, tname, q_dim, c->hidden_size, &L->attn_output, err_buf, err_cap) != 0) goto fail;
        }
    }
    return m;

fail:
    tripi_nh_close(m);
    return NULL;
}

/* Deterministic SplitMix64 PRNG for synthetic test model creation */
static uint64_t nh_sm64(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static float *nh_synth_vec(TriPiNemotronH *m, size_t n, float scale, float bias, uint64_t *rng) {
    float *p = (float *)malloc(n * sizeof(float));
    if (!p) return NULL;
    for (size_t i = 0; i < n; i++) {
        uint64_t r = nh_sm64(rng);
        float u = (float)((double)(r >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f;
        p[i] = u * scale + bias;
    }
    if (nh_track_owned(m, p) != 0) { free(p); return NULL; }
    return p;
}

static int nh_synth_weight(
    TriPiNemotronH *m,
    int32_t cols,
    int32_t rows,
    int32_t exps,
    float scale,
    uint64_t *rng,
    TriPiNhWeight *out
) {
    size_t total = (size_t)cols * (size_t)rows * (size_t)(exps > 0 ? exps : 1);
    float *buf = nh_synth_vec(m, total, scale, 0.0f, rng);
    if (!buf) return -1;
    out->data          = (const uint8_t *)buf;
    out->ggml_type     = 0; /* F32 */
    out->cols          = cols;
    out->rows          = rows;
    out->row_bytes     = (size_t)cols * sizeof(float);
    out->expert_stride = (exps > 1) ? (size_t)rows * out->row_bytes : 0;
    return 0;
}

TriPiNemotronH *tripi_nh_create_synthetic(
    const TriPiNemotronHConfig *cfg,
    const TriPiNemotronHOpts *opts,
    uint64_t seed,
    char *err_buf,
    size_t err_cap
) {
    if (!cfg || cfg->n_layers <= 0 || cfg->n_layers > TRIPI_NH_MAX_LAYERS) {
        nh_set_err(err_buf, err_cap, "Invalid synthetic config");
        return NULL;
    }
    TriPiNemotronH *m = (TriPiNemotronH *)calloc(1, sizeof(*m));
    if (!m) { nh_set_err(err_buf, err_cap, "OOM"); return NULL; }
    m->cfg = *cfg;
    m->cfg.n_mamba_layers = 0;
    m->cfg.n_moe_layers   = 0;
    m->cfg.n_attn_layers  = 0;
    for (int32_t i = 0; i < m->cfg.n_layers; i++) {
        if (m->cfg.layer_types[i] == TRIPI_NH_LAYER_MAMBA2) m->cfg.n_mamba_layers++;
        else if (m->cfg.layer_types[i] == TRIPI_NH_LAYER_MOE) m->cfg.n_moe_layers++;
        else m->cfg.n_attn_layers++;
    }
    if (m->cfg.ssm_n_heads > 0) m->cfg.ssm_head_dim = m->cfg.ssm_inner_size / m->cfg.ssm_n_heads;
    if (opts) m->opts = *opts;

    if (nh_alloc_runtime(m, err_buf, err_cap) != 0) {
        tripi_nh_close(m);
        return NULL;
    }

    const TriPiNemotronHConfig *c = &m->cfg;
    uint64_t rng = seed ? seed : 0xC0FFEE123456789ULL;
    float sc = 0.08f;

    if (nh_synth_weight(m, c->hidden_size, c->vocab_size, 1, sc, &rng, &m->token_embd) != 0) goto fail;
    m->output_norm = nh_synth_vec(m, (size_t)c->hidden_size, 0.05f, 1.0f, &rng);
    if (!m->output_norm) goto fail;
    if (nh_synth_weight(m, c->hidden_size, c->vocab_size, 1, sc, &rng, &m->output_w) != 0) goto fail;

    m->layers = (TriPiNhLayer *)calloc((size_t)c->n_layers, sizeof(TriPiNhLayer));
    if (!m->layers) goto fail;

    int32_t m_idx = 0, a_idx = 0;
    for (int32_t l = 0; l < c->n_layers; l++) {
        TriPiNhLayer *L = &m->layers[l];
        L->type = c->layer_types[l];
        L->attn_norm = nh_synth_vec(m, (size_t)c->hidden_size, 0.05f, 1.0f, &rng);
        if (!L->attn_norm) goto fail;

        if (L->type == TRIPI_NH_LAYER_MAMBA2) {
            L->state_idx = m_idx++;
            if (nh_synth_weight(m, c->hidden_size, m->ssm_in_dim, 1, sc, &rng, &L->ssm_in) != 0) goto fail;
            if (nh_synth_weight(m, c->ssm_inner_size, c->hidden_size, 1, sc, &rng, &L->ssm_out) != 0) goto fail;
            L->ssm_conv_w  = nh_synth_vec(m, (size_t)m->conv_dim * (size_t)c->ssm_conv_kernel, 0.15f, 0.0f, &rng);
            L->ssm_conv_b  = nh_synth_vec(m, (size_t)m->conv_dim, 0.05f, 0.0f, &rng);
            L->ssm_dt_bias = nh_synth_vec(m, (size_t)c->ssm_n_heads, 0.2f, -1.0f, &rng);
            L->ssm_a       = nh_synth_vec(m, (size_t)c->ssm_n_heads, 0.5f, -1.5f, &rng); /* negative A */
            L->ssm_d       = nh_synth_vec(m, (size_t)c->ssm_n_heads, 0.1f, 1.0f, &rng);
            L->ssm_norm    = nh_synth_vec(m, (size_t)c->ssm_inner_size, 0.05f, 1.0f, &rng);
            if (!L->ssm_conv_w || !L->ssm_conv_b || !L->ssm_dt_bias || !L->ssm_a || !L->ssm_d || !L->ssm_norm) goto fail;
        } else if (L->type == TRIPI_NH_LAYER_MOE) {
            L->state_idx = -1;
            if (nh_synth_weight(m, c->hidden_size, c->n_experts, 1, sc, &rng, &L->ffn_gate_inp) != 0) goto fail;
            L->exp_probs_bias = nh_synth_vec(m, (size_t)c->n_experts, 0.02f, 0.0f, &rng);
            if (!L->exp_probs_bias) goto fail;
            if (nh_synth_weight(m, c->hidden_size, c->moe_ff_size, c->n_experts, sc, &rng, &L->ffn_up_exps) != 0) goto fail;
            if (nh_synth_weight(m, c->moe_ff_size, c->hidden_size, c->n_experts, sc, &rng, &L->ffn_down_exps) != 0) goto fail;
            if (c->n_shared_experts > 0 && c->shared_ff_size > 0) {
                if (nh_synth_weight(m, c->hidden_size, c->shared_ff_size, 1, sc, &rng, &L->ffn_up_shexp) != 0) goto fail;
                if (nh_synth_weight(m, c->shared_ff_size, c->hidden_size, 1, sc, &rng, &L->ffn_down_shexp) != 0) goto fail;
            }
        } else {
            L->state_idx = a_idx++;
            int32_t q_dim  = c->n_heads * c->head_dim;
            int32_t kv_dim = c->n_kv_heads * c->head_dim;
            if (nh_synth_weight(m, c->hidden_size, q_dim, 1, sc, &rng, &L->attn_q) != 0) goto fail;
            if (nh_synth_weight(m, c->hidden_size, kv_dim, 1, sc, &rng, &L->attn_k) != 0) goto fail;
            if (nh_synth_weight(m, c->hidden_size, kv_dim, 1, sc, &rng, &L->attn_v) != 0) goto fail;
            if (nh_synth_weight(m, q_dim, c->hidden_size, 1, sc, &rng, &L->attn_output) != 0) goto fail;
        }
    }
    return m;

fail:
    nh_set_err(err_buf, err_cap, "OOM creating synthetic model");
    tripi_nh_close(m);
    return NULL;
}

void tripi_nh_close(TriPiNemotronH *m) {
    if (!m) return;
    nh_pool_destroy(m->pool);

    if (m->mamba_states) {
        for (int32_t i = 0; i < m->cfg.n_mamba_layers; i++) {
            free(m->mamba_states[i].conv_state);
            free(m->mamba_states[i].ssm_state);
        }
        free(m->mamba_states);
    }
    if (m->kv_caches) {
        for (int32_t i = 0; i < m->cfg.n_attn_layers; i++) {
            tripi_anon_kv_free(m->kv_caches[i].k_data, m->kv_caches[i].data_map_bytes);
            tripi_anon_kv_free(m->kv_caches[i].v_data, m->kv_caches[i].data_map_bytes);
        }
        free(m->kv_caches);
    }
    free(m->layers);
    for (size_t i = 0; i < m->n_owned; i++) free(m->owned_ptrs[i]);
    free(m->owned_ptrs);

    free(m->scratch_h);
    free(m->last_hidden);
    free(m->scratch_norm);
    free(m->scratch_zxbcdt);
    free(m->scratch_xbc);
    free(m->scratch_ssm_y);
    free(m->scratch_ssm_yn);
    free(m->scratch_q);
    free(m->scratch_k);
    free(m->scratch_v);
    free(m->scratch_attn_o);
    free(m->scratch_proj_o);
    free(m->scratch_router);
    free(m->scratch_moe_h);
    free(m->scratch_moe_acc);
    free(m->scratch_scores);
    free(m->scratch_q8k);
    free(m->scratch_q80);
    free(m->scratch_q8k_moe);
    free(m->scratch_q80_moe);
    free(m);
}

const TriPiNemotronHConfig *tripi_nh_config(const TriPiNemotronH *m) {
    return m ? &m->cfg : NULL;
}

void tripi_nh_stats(const TriPiNemotronH *m, TriPiNemotronHStats *out) {
    if (!m || !out) return;
    *out = m->stats;
}

int32_t tripi_nh_pos(const TriPiNemotronH *m) {
    return m ? m->pos : 0;
}

void tripi_nh_reset(TriPiNemotronH *m) {
    if (!m) return;
    const TriPiNemotronHConfig *c = &m->cfg;
    m->pos = 0;
    m->last_hidden_valid = false;
    if (m->mamba_states) {
        size_t conv_b = (size_t)(c->ssm_conv_kernel - 1) * (size_t)m->conv_dim * sizeof(float);
        size_t ssm_b  = (size_t)c->ssm_n_heads * (size_t)c->ssm_head_dim * (size_t)c->ssm_state_size * sizeof(float);
        for (int32_t i = 0; i < c->n_mamba_layers; i++) {
            memset(m->mamba_states[i].conv_state, 0, conv_b);
            memset(m->mamba_states[i].ssm_state,  0, ssm_b);
        }
    }
    if (m->kv_caches) {
        for (int32_t i = 0; i < c->n_attn_layers; i++) {
            tripi_anon_kv_dontneed(m->kv_caches[i].k_data, m->kv_caches[i].data_map_bytes);
            tripi_anon_kv_dontneed(m->kv_caches[i].v_data, m->kv_caches[i].data_map_bytes);
        }
    }
}

TriPiNemotronHState *tripi_nh_state_save(const TriPiNemotronH *m) {
    if (!m) return NULL;
    const TriPiNemotronHConfig *c = &m->cfg;
    TriPiNemotronHState *st = (TriPiNemotronHState *)calloc(1, sizeof(*st));
    if (!st) return NULL;

    st->pos     = m->pos;
    st->n_mamba = c->n_mamba_layers;
    st->n_attn  = c->n_attn_layers;
    st->conv_bytes = (size_t)(c->ssm_conv_kernel - 1) * (size_t)m->conv_dim * sizeof(float);
    st->ssm_bytes  = (size_t)c->ssm_n_heads * (size_t)c->ssm_head_dim * (size_t)c->ssm_state_size * sizeof(float);

    if (st->n_mamba > 0) {
        size_t per = st->conv_bytes + st->ssm_bytes;
        st->mamba_blob = (uint8_t *)malloc((size_t)st->n_mamba * per);
        if (!st->mamba_blob) { tripi_nh_state_free(st); return NULL; }
        for (int32_t i = 0; i < st->n_mamba; i++) {
            uint8_t *dst = st->mamba_blob + (size_t)i * per;
            memcpy(dst, m->mamba_states[i].conv_state, st->conv_bytes);
            memcpy(dst + st->conv_bytes, m->mamba_states[i].ssm_state, st->ssm_bytes);
        }
    }
    if (st->n_attn > 0 && m->pos > 0) {
        size_t hb = m->kv_caches[0].head_bytes;
        st->kv_layer_bytes = (size_t)m->pos * (size_t)c->n_kv_heads * hb;
        st->kv_blob = (uint8_t *)malloc((size_t)st->n_attn * st->kv_layer_bytes * 2);
        if (!st->kv_blob) { tripi_nh_state_free(st); return NULL; }
        for (int32_t i = 0; i < st->n_attn; i++) {
            uint8_t *dst = st->kv_blob + (size_t)i * st->kv_layer_bytes * 2;
            memcpy(dst, m->kv_caches[i].k_data, st->kv_layer_bytes);
            memcpy(dst + st->kv_layer_bytes, m->kv_caches[i].v_data, st->kv_layer_bytes);
        }
    }
    return st;
}

int tripi_nh_state_restore(TriPiNemotronH *m, const TriPiNemotronHState *st) {
    if (!m || !st) return -1;
    if (st->n_mamba != m->cfg.n_mamba_layers || st->n_attn != m->cfg.n_attn_layers) return -2;
    if (st->pos > m->opts.max_seq_len) return -3;

    m->pos = st->pos;
    if (st->n_mamba > 0 && st->mamba_blob) {
        size_t per = st->conv_bytes + st->ssm_bytes;
        for (int32_t i = 0; i < st->n_mamba; i++) {
            const uint8_t *src = st->mamba_blob + (size_t)i * per;
            memcpy(m->mamba_states[i].conv_state, src, st->conv_bytes);
            memcpy(m->mamba_states[i].ssm_state, src + st->conv_bytes, st->ssm_bytes);
        }
    }
    if (st->n_attn > 0 && st->pos > 0 && st->kv_blob) {
        for (int32_t i = 0; i < st->n_attn; i++) {
            const uint8_t *src = st->kv_blob + (size_t)i * st->kv_layer_bytes * 2;
            memcpy(m->kv_caches[i].k_data, src, st->kv_layer_bytes);
            memcpy(m->kv_caches[i].v_data, src + st->kv_layer_bytes, st->kv_layer_bytes);
        }
    }
    return 0;
}

void tripi_nh_state_free(TriPiNemotronHState *st) {
    if (!st) return;
    free(st->mamba_blob);
    free(st->kv_blob);
    free(st);
}

/* ============================================================================
 * Forward Pass Layers (Mamba-2, Sparse MoE, NoPE GQA)
 * ============================================================================ */

static void nh_prepare_act(
    TriPiNemotronH *m,
    const float *x,
    int32_t cols,
    bool need_q8k,
    bool need_q80,
    NhActivation *out
) {
    out->x = x;
    out->q8k = m->scratch_q8k;
    out->q80 = m->scratch_q80;
    out->cols = cols;
    out->has_q8k = false;
    out->has_q80 = false;
    if (!m->use_quant_act || cols <= 0 || cols > m->max_q_cols) return;
    if (need_q8k && (cols % 256) == 0 && m->scratch_q8k) {
        nh_quant_row_q8_k(x, cols, m->scratch_q8k);
        out->has_q8k = true;
    }
    if (need_q80 && (cols % 32) == 0 && m->scratch_q80) {
        nh_quant_row_q8_0(x, cols, m->scratch_q80);
        out->has_q80 = true;
    }
}

static void nh_matvec(TriPiNemotronH *m, float *y, const TriPiNhWeight *w, const float *x) {
    NhActivation act;
    nh_prepare_act(m, x, w->cols,
                   nh_type_uses_q8k(w->ggml_type, w->cols),
                   nh_type_uses_q80(w->ggml_type, w->cols),
                   &act);
    nh_matvec_act(m->pool, y, w, &act);
}

static void nh_matvec_expert(
    TriPiNemotronH *m,
    float *y,
    const TriPiNhWeight *w,
    int32_t expert_idx,
    const float *x
) {
    NhActivation act;
    nh_prepare_act(m, x, w->cols,
                   nh_type_uses_q8k(w->ggml_type, w->cols),
                   nh_type_uses_q80(w->ggml_type, w->cols),
                   &act);
    nh_matvec_expert_act(m->pool, y, w, expert_idx, &act);
}

static void nh_forward_mamba2_token(TriPiNemotronH *m, const TriPiNhLayer *L, float *h) {
    const TriPiNemotronHConfig *c = &m->cfg;
    TriPiNhMambaState *st = &m->mamba_states[L->state_idx];

    tripi_nh_rms_norm(m->scratch_norm, h, L->attn_norm, c->hidden_size, c->rms_norm_eps);
    nh_matvec(m, m->scratch_zxbcdt, &L->ssm_in, m->scratch_norm);

    const float *z      = m->scratch_zxbcdt;
    const float *xbc_in = m->scratch_zxbcdt + c->ssm_inner_size;
    const float *dt_raw = m->scratch_zxbcdt + c->ssm_inner_size + m->conv_dim;

    tripi_nh_mamba2_conv1d_step(
        m->scratch_xbc, st->conv_state, xbc_in,
        L->ssm_conv_w, L->ssm_conv_b, m->conv_dim, c->ssm_conv_kernel
    );

    const float *x = m->scratch_xbc;
    const float *B = m->scratch_xbc + c->ssm_inner_size;
    const float *C = B + c->ssm_n_groups * c->ssm_state_size;

    TriPiNhSsmJob sjob = {
        m->scratch_ssm_y, st->ssm_state, x, B, C, dt_raw,
        L->ssm_dt_bias, L->ssm_a, L->ssm_d,
        c->ssm_n_heads, c->ssm_head_dim, c->ssm_state_size, c->ssm_n_groups,
        c->ssm_dt_min, c->ssm_dt_max
    };
    nh_pool_run(m->pool, nh_ssm_heads_worker, &sjob, c->ssm_n_heads);

    tripi_nh_gated_rms_norm_grouped(
        m->scratch_ssm_yn, m->scratch_ssm_y, z, L->ssm_norm,
        c->ssm_inner_size, c->ssm_n_groups, c->rms_norm_eps
    );

    nh_matvec(m, m->scratch_proj_o, &L->ssm_out, m->scratch_ssm_yn);
    for (int32_t i = 0; i < c->hidden_size; i++) h[i] += m->scratch_proj_o[i];
}

static void nh_forward_moe_token(TriPiNemotronH *m, const TriPiNhLayer *L, float *h) {
    const TriPiNemotronHConfig *c = &m->cfg;
    tripi_nh_rms_norm(m->scratch_norm, h, L->attn_norm, c->hidden_size, c->rms_norm_eps);

    /* Prepare normalized input activation ONCE into dedicated MoE scratch and reuse across
     * router + all K routed up-projections + shared expert up-projection (down-projs use scratch_q8k/q80). */
    bool need_q8k = nh_type_uses_q8k(L->ffn_gate_inp.ggml_type, c->hidden_size) ||
                    nh_type_uses_q8k(L->ffn_up_exps.ggml_type, c->hidden_size) ||
                    (L->ffn_up_shexp.data && nh_type_uses_q8k(L->ffn_up_shexp.ggml_type, c->hidden_size));
    bool need_q80 = nh_type_uses_q80(L->ffn_gate_inp.ggml_type, c->hidden_size) ||
                    nh_type_uses_q80(L->ffn_up_exps.ggml_type, c->hidden_size) ||
                    (L->ffn_up_shexp.data && nh_type_uses_q80(L->ffn_up_shexp.ggml_type, c->hidden_size));
    NhActivation norm_act;
    norm_act.x = m->scratch_norm;
    norm_act.q8k = m->scratch_q8k_moe;
    norm_act.q80 = m->scratch_q80_moe;
    norm_act.cols = c->hidden_size;
    norm_act.has_q8k = false;
    norm_act.has_q80 = false;
    if (m->use_quant_act && c->hidden_size > 0 && c->hidden_size <= m->max_q_cols) {
        if (need_q8k && (c->hidden_size % 256) == 0 && m->scratch_q8k_moe) {
            nh_quant_row_q8_k(m->scratch_norm, c->hidden_size, m->scratch_q8k_moe);
            norm_act.has_q8k = true;
        }
        if (need_q80 && (c->hidden_size % 32) == 0 && m->scratch_q80_moe) {
            nh_quant_row_q8_0(m->scratch_norm, c->hidden_size, m->scratch_q80_moe);
            norm_act.has_q80 = true;
        }
    }

    /* Router logits -> sigmoid + e_score_correction_bias top-k */
    nh_matvec_act(m->pool, m->scratch_router, &L->ffn_gate_inp, &norm_act);

    int32_t top_idx[32];
    float   top_w[32];
    int32_t K = c->n_experts_used < 32 ? c->n_experts_used : 32;
    tripi_nh_moe_route_sigmoid(
        m->scratch_router, L->exp_probs_bias,
        c->n_experts, K, c->norm_topk_prob, c->routed_scaling_factor,
        top_idx, top_w
    );

    memset(m->scratch_moe_acc, 0, (size_t)c->hidden_size * sizeof(float));

    /* Routed experts: non-gated ReLU2 MLP: down(relu2(up(x))) */
    for (int32_t k = 0; k < K; k++) {
        int32_t e = top_idx[k];
        float wk  = top_w[k];
        nh_matvec_expert_act(m->pool, m->scratch_moe_h, &L->ffn_up_exps, e, &norm_act);
        tripi_nh_relu2_inplace(m->scratch_moe_h, c->moe_ff_size);
        nh_matvec_expert(m, m->scratch_proj_o, &L->ffn_down_exps, e, m->scratch_moe_h);
        for (int32_t i = 0; i < c->hidden_size; i++) {
            m->scratch_moe_acc[i] += wk * m->scratch_proj_o[i];
        }
    }

    /* Shared expert: non-gated ReLU2 MLP (reuses norm_act directly!) */
    if (c->n_shared_experts > 0 && c->shared_ff_size > 0 && L->ffn_up_shexp.data) {
        nh_matvec_act(m->pool, m->scratch_moe_h, &L->ffn_up_shexp, &norm_act);
        tripi_nh_relu2_inplace(m->scratch_moe_h, c->shared_ff_size);
        nh_matvec(m, m->scratch_proj_o, &L->ffn_down_shexp, m->scratch_moe_h);
        for (int32_t i = 0; i < c->hidden_size; i++) {
            m->scratch_moe_acc[i] += m->scratch_proj_o[i];
        }
    }

    for (int32_t i = 0; i < c->hidden_size; i++) h[i] += m->scratch_moe_acc[i];
}

typedef struct {
    const TriPiNemotronH *m;
    const TriPiNhKvCache *kv;
    int32_t               seq_len;
} TriPiNhAttnJob;

static void nh_attn_heads_worker(void *raw, int32_t h_start, int32_t h_end, int32_t tid) {
    TriPiNhAttnJob *j = (TriPiNhAttnJob *)raw;
    const TriPiNemotronH *m = j->m;
    const TriPiNemotronHConfig *c = &m->cfg;
    const TriPiNhKvCache *kv = j->kv;
    const int32_t seq_len = j->seq_len;
    const int32_t hd = c->head_dim;
    const int32_t nkv = c->n_kv_heads;
    const int32_t gqa = c->n_heads / nkv;
    const float scale = 1.0f / sqrtf((float)hd);
    float *scores = m->scratch_scores + (size_t)tid * (size_t)m->opts.max_seq_len;

    for (int32_t h = h_start; h < h_end; h++) {
        const int32_t kvh = h / gqa;
        const float *qh = m->scratch_q + (size_t)h * (size_t)hd;
        float max_s = -FLT_MAX;
        for (int32_t t = 0; t < seq_len; t++) {
            const uint8_t *kt = kv->k_data + ((size_t)t * (size_t)nkv + (size_t)kvh) * kv->head_bytes;
            float s = nh_kv_dot(qh, kt, hd, m->opts.kv_type) * scale;
            scores[t] = s;
            if (s > max_s) max_s = s;
        }
        float sum_e = 0.0f;
        for (int32_t t = 0; t < seq_len; t++) {
            float e = expf(scores[t] - max_s);
            scores[t] = e;
            sum_e += e;
        }
        float inv_e = 1.0f / sum_e;
        float *oh = m->scratch_attn_o + (size_t)h * (size_t)hd;
        memset(oh, 0, (size_t)hd * sizeof(float));
        for (int32_t t = 0; t < seq_len; t++) {
            float w = scores[t] * inv_e;
            const uint8_t *vt = kv->v_data + ((size_t)t * (size_t)nkv + (size_t)kvh) * kv->head_bytes;
            nh_kv_accum_v(oh, w, vt, hd, m->opts.kv_type);
        }
    }
}

static void nh_forward_attn_token(TriPiNemotronH *m, const TriPiNhLayer *L, float *h, int32_t pos) {
    const TriPiNemotronHConfig *c = &m->cfg;
    TriPiNhKvCache *kv = &m->kv_caches[L->state_idx];

    tripi_nh_rms_norm(m->scratch_norm, h, L->attn_norm, c->hidden_size, c->rms_norm_eps);

    /* Prepare normalized attention input ONCE and reuse across Q, K, V projections! */
    bool need_q8k = nh_type_uses_q8k(L->attn_q.ggml_type, c->hidden_size) ||
                    nh_type_uses_q8k(L->attn_k.ggml_type, c->hidden_size) ||
                    nh_type_uses_q8k(L->attn_v.ggml_type, c->hidden_size);
    bool need_q80 = nh_type_uses_q80(L->attn_q.ggml_type, c->hidden_size) ||
                    nh_type_uses_q80(L->attn_k.ggml_type, c->hidden_size) ||
                    nh_type_uses_q80(L->attn_v.ggml_type, c->hidden_size);
    NhActivation qkv_act;
    nh_prepare_act(m, m->scratch_norm, c->hidden_size, need_q8k, need_q80, &qkv_act);

    nh_matvec_act(m->pool, m->scratch_q, &L->attn_q, &qkv_act);
    nh_matvec_act(m->pool, m->scratch_k, &L->attn_k, &qkv_act);
    nh_matvec_act(m->pool, m->scratch_v, &L->attn_v, &qkv_act);

    /* Nemotron-H / Cascade-3 attention is pure NoPE (rope_dim == 0); only apply
     * partial NeoX RoPE if a synthetic/custom config explicitly sets rope_dim > 0. */
    if (c->rope_dim > 0) {
        tripi_nh_apply_partial_rope(m->scratch_q, c->n_heads,    c->head_dim, c->rope_dim, pos, c->rope_theta);
        tripi_nh_apply_partial_rope(m->scratch_k, c->n_kv_heads, c->head_dim, c->rope_dim, pos, c->rope_theta);
    }

    /* Append K, V to KV cache at position `pos` */
    for (int32_t kvh = 0; kvh < c->n_kv_heads; kvh++) {
        size_t off = ((size_t)pos * (size_t)c->n_kv_heads + (size_t)kvh) * kv->head_bytes;
        nh_kv_store_vec(kv->k_data + off, m->scratch_k + (size_t)kvh * (size_t)c->head_dim, c->head_dim, m->opts.kv_type);
        nh_kv_store_vec(kv->v_data + off, m->scratch_v + (size_t)kvh * (size_t)c->head_dim, c->head_dim, m->opts.kv_type);
    }

    TriPiNhAttnJob ajob = { m, kv, pos + 1 };
    nh_pool_run(m->pool, nh_attn_heads_worker, &ajob, c->n_heads);

    nh_matvec(m, m->scratch_proj_o, &L->attn_output, m->scratch_attn_o);
    for (int32_t i = 0; i < c->hidden_size; i++) h[i] += m->scratch_proj_o[i];
}

typedef struct {
    const TriPiNhWeight *w;
    const NhActivation  *act;
    int32_t              r0;
    float                best_v[64];
    int32_t              best_i[64];
} TriPiNhHeadSliceJob;

static void nh_head_slice_worker(void *raw, int32_t start, int32_t end, int32_t tid) {
    TriPiNhHeadSliceJob *j = (TriPiNhHeadSliceJob *)raw;
    const uint8_t *base = j->w->data;
    const size_t rb = j->w->row_bytes;
    const int32_t gt = j->w->ggml_type;
    const int32_t cols = j->w->cols;
    const NhActivation *act = j->act;
    const int32_t r0 = j->r0;

    float bv = -FLT_MAX;
    int32_t bi = -1;
    int32_t r = start;

    if (act->has_q8k && nh_type_uses_q8k(gt, cols)) {
        const int32_t nb = cols / 256;
        for (; r + 4 <= end; r += 4) {
            const uint8_t *w0 = base + (size_t)(r0 + r) * rb;
            float out4[4];
            if (gt == 12)      nh_dot_q4k_q8k_4rows(w0, w0 + rb, w0 + 2u * rb, w0 + 3u * rb, act->q8k, nb, out4);
            else if (gt == 13) nh_dot_q5k_q8k_4rows(w0, w0 + rb, w0 + 2u * rb, w0 + 3u * rb, act->q8k, nb, out4);
            else               nh_dot_q6k_q8k_4rows(w0, w0 + rb, w0 + 2u * rb, w0 + 3u * rb, act->q8k, nb, out4);
            for (int k = 0; k < 4; k++) {
                int32_t gid = r0 + r + k;
                if (bi < 0 || out4[k] > bv || (out4[k] == bv && gid < bi)) { bv = out4[k]; bi = gid; }
            }
        }
        for (; r < end; r++) {
            const uint8_t *wr = base + (size_t)(r0 + r) * rb;
            float v = (gt == 12) ? nh_dot_q4k_q8k_1row(wr, act->q8k, nb)
                    : ((gt == 13) ? nh_dot_q5k_q8k_1row(wr, act->q8k, nb)
                                  : nh_dot_q6k_q8k_1row(wr, act->q8k, nb));
            int32_t gid = r0 + r;
            if (bi < 0 || v > bv || (v == bv && gid < bi)) { bv = v; bi = gid; }
        }
    } else if (act->has_q80 && nh_type_uses_q80(gt, cols)) {
        const int32_t nb = cols / 32;
        for (; r + 4 <= end; r += 4) {
            const uint8_t *w0 = base + (size_t)(r0 + r) * rb;
            float out4[4];
            if (gt == 2)      nh_dot_q4_0_q80_4rows(w0, w0 + rb, w0 + 2u * rb, w0 + 3u * rb, act->q80, nb, out4);
            else if (gt == 6) nh_dot_q5_0_q80_4rows(w0, w0 + rb, w0 + 2u * rb, w0 + 3u * rb, act->q80, nb, out4);
            else              nh_dot_q8_0_q80_4rows(w0, w0 + rb, w0 + 2u * rb, w0 + 3u * rb, act->q80, nb, out4);
            for (int k = 0; k < 4; k++) {
                int32_t gid = r0 + r + k;
                if (bi < 0 || out4[k] > bv || (out4[k] == bv && gid < bi)) { bv = out4[k]; bi = gid; }
            }
        }
        for (; r < end; r++) {
            const uint8_t *wr = base + (size_t)(r0 + r) * rb;
            float v = (gt == 2) ? nh_dot_q4_0_q80_1row(wr, act->q80, nb)
                    : ((gt == 6) ? nh_dot_q5_0_q80_1row(wr, act->q80, nb)
                                 : nh_dot_q8_0_q80_1row(wr, act->q80, nb));
            int32_t gid = r0 + r;
            if (bi < 0 || v > bv || (v == bv && gid < bi)) { bv = v; bi = gid; }
        }
    } else {
        for (; r < end; r++) {
            float v = nh_dot_row(base + (size_t)(r0 + r) * rb, gt, act->x, cols);
            int32_t gid = r0 + r;
            if (bi < 0 || v > bv || (v == bv && gid < bi)) { bv = v; bi = gid; }
        }
    }
    j->best_v[tid] = bv;
    j->best_i[tid] = bi;
}

const char *tripi_nh_output_tensor_name(const TriPiNemotronH *m) {
    if (!m) return "output.weight";
    return m->output_tied ? "token_embd.weight" : "output.weight";
}

int tripi_nh_normalize_output(const TriPiNemotronH *m, const float *h, float *out_norm) {
    if (!m || !h || !out_norm) return -1;
    tripi_nh_rms_norm(out_norm, h, m->output_norm, m->cfg.hidden_size, m->cfg.rms_norm_eps);
    return 0;
}

int tripi_nh_head_slice(
    TriPiNemotronH *m,
    const float *h_norm,
    int32_t r0,
    int32_t r1,
    float *out_best_val,
    int32_t *out_best_id
) {
    if (!m || !h_norm || r0 < 0 || r1 <= r0 || r1 > m->cfg.vocab_size) return -1;
    NhActivation act;
    nh_prepare_act(m, h_norm, m->output_w.cols,
                   nh_type_uses_q8k(m->output_w.ggml_type, m->output_w.cols),
                   nh_type_uses_q80(m->output_w.ggml_type, m->output_w.cols),
                   &act);
    TriPiNhHeadSliceJob job;
    job.w   = &m->output_w;
    job.act = &act;
    job.r0  = r0;
    int32_t nt = m->pool ? m->pool->n_threads : 1;
    if (nt > 64) nt = 64;
    for (int32_t t = 0; t < nt; t++) {
        job.best_v[t] = -FLT_MAX;
        job.best_i[t] = -1;
    }
    nh_pool_run(m->pool, nh_head_slice_worker, &job, r1 - r0);
    float bv = -FLT_MAX;
    int32_t bi = -1;
    for (int32_t t = 0; t < nt; t++) {
        if (job.best_i[t] < 0) continue;
        if (bi < 0 || job.best_v[t] > bv || (job.best_v[t] == bv && job.best_i[t] < bi)) {
            bv = job.best_v[t];
            bi = job.best_i[t];
        }
    }
    if (out_best_val) *out_best_val = bv;
    if (out_best_id)  *out_best_id  = bi;
    return (bi >= 0) ? 0 : -1;
}

static void nh_compute_logits(
    TriPiNemotronH *m,
    const float *last_h,
    float *out_logits_opt,
    int32_t *out_argmax_opt
) {
    if (!out_logits_opt && !out_argmax_opt) return;
    const TriPiNemotronHConfig *c = &m->cfg;
    tripi_nh_rms_norm(m->scratch_norm, last_h, m->output_norm, c->hidden_size, c->rms_norm_eps);

    if (!out_logits_opt) {
        /* Zero-allocation parallel argmax slice */
        (void)tripi_nh_head_slice(m, m->scratch_norm, 0, c->vocab_size, NULL, out_argmax_opt);
        return;
    }

    nh_matvec(m, out_logits_opt, &m->output_w, m->scratch_norm);

    if (out_argmax_opt) {
        int32_t best = 0;
        float best_v = out_logits_opt[0];
        for (int32_t v = 1; v < c->vocab_size; v++) {
            if (out_logits_opt[v] > best_v) {
                best_v = out_logits_opt[v];
                best = v;
            }
        }
        *out_argmax_opt = best;
    }
}

int tripi_nh_prefill(
    TriPiNemotronH *m,
    const int32_t *tokens,
    int32_t n_tokens,
    float *out_logits_opt,
    int32_t *out_argmax_opt
) {
    if (!m || !tokens || n_tokens <= 0) return -1;
    if (m->pos + n_tokens > m->opts.max_seq_len) return -2;

    const TriPiNemotronHConfig *c = &m->cfg;
    const int32_t H = c->hidden_size;
    double t0 = nh_now_s();

    int32_t offset = 0;
    while (offset < n_tokens) {
        int32_t cur = n_tokens - offset;
        if (cur > m->opts.chunk_size) cur = m->opts.chunk_size;
        int32_t pos0 = m->pos;

        /* Embed chunk tokens */
        for (int32_t t = 0; t < cur; t++) {
            int32_t tok = tokens[offset + t];
            if (tok < 0 || tok >= c->vocab_size) return -3;
            const uint8_t *erow = m->token_embd.data + (size_t)tok * m->token_embd.row_bytes;
            nh_dequant_row(erow, m->token_embd.ggml_type, m->scratch_h + (size_t)t * (size_t)H, H);
        }

        /* Layer-major chunked forward pass (keeps layer weights hot in cache, exact M=1 parity) */
        for (int32_t l = 0; l < c->n_layers; l++) {
            const TriPiNhLayer *L = &m->layers[l];
            if (L->type == TRIPI_NH_LAYER_MAMBA2) {
                for (int32_t t = 0; t < cur; t++) {
                    nh_forward_mamba2_token(m, L, m->scratch_h + (size_t)t * (size_t)H);
                }
            } else if (L->type == TRIPI_NH_LAYER_MOE) {
                for (int32_t t = 0; t < cur; t++) {
                    nh_forward_moe_token(m, L, m->scratch_h + (size_t)t * (size_t)H);
                }
            } else {
                for (int32_t t = 0; t < cur; t++) {
                    nh_forward_attn_token(m, L, m->scratch_h + (size_t)t * (size_t)H, pos0 + t);
                }
            }
        }

        m->pos += cur;
        offset += cur;

        if (offset == n_tokens) {
            const float *last_h = m->scratch_h + (size_t)(cur - 1) * (size_t)H;
            if (m->last_hidden) {
                memcpy(m->last_hidden, last_h, (size_t)H * sizeof(float));
                m->last_hidden_valid = true;
            }
            nh_compute_logits(m, last_h, out_logits_opt, out_argmax_opt);
        }
    }

    m->stats.tokens_prefilled += (uint64_t)n_tokens;
    m->stats.prefill_s += nh_now_s() - t0;
    return 0;
}

int tripi_nh_decode_step(
    TriPiNemotronH *m,
    int32_t token,
    float *out_logits_opt,
    int32_t *out_argmax_opt
) {
    if (!m) return -1;
    if (m->pos >= m->opts.max_seq_len) return -2;
    if (token < 0 || token >= m->cfg.vocab_size) return -3;

    const TriPiNemotronHConfig *c = &m->cfg;
    double t0 = nh_now_s();

    float *h = m->scratch_h;
    const uint8_t *erow = m->token_embd.data + (size_t)token * m->token_embd.row_bytes;
    nh_dequant_row(erow, m->token_embd.ggml_type, h, c->hidden_size);

    for (int32_t l = 0; l < c->n_layers; l++) {
        const TriPiNhLayer *L = &m->layers[l];
        if (L->type == TRIPI_NH_LAYER_MAMBA2) {
            nh_forward_mamba2_token(m, L, h);
        } else if (L->type == TRIPI_NH_LAYER_MOE) {
            nh_forward_moe_token(m, L, h);
        } else {
            nh_forward_attn_token(m, L, h, m->pos);
        }
    }

    m->pos++;
    if (m->last_hidden) {
        memcpy(m->last_hidden, h, (size_t)c->hidden_size * sizeof(float));
        m->last_hidden_valid = true;
    }
    nh_compute_logits(m, h, out_logits_opt, out_argmax_opt);

    m->stats.tokens_decoded++;
    m->stats.decode_s += nh_now_s() - t0;
    return 0;
}

const float *tripi_nh_last_hidden(const TriPiNemotronH *m) {
    if (!m || !m->last_hidden || !m->last_hidden_valid) return NULL;
    return m->last_hidden;
}

int tripi_nh_logits_from_hidden(
    TriPiNemotronH *m,
    const float *h,
    float *out_logits
) {
    if (!m || !h || !out_logits) return -1;
    nh_compute_logits(m, h, out_logits, NULL);
    return 0;
}

/* ============================================================================
 * Cascade-3 Chat Template & <think> / <tool_call> XML Parser
 * ============================================================================ */

static int nh_buf_append(char *buf, size_t cap, size_t *pos, const char *s, size_t len) {
    if (*pos + len + 1 > cap) return -1;
    if (len > 0) memcpy(buf + *pos, s, len);
    *pos += len;
    buf[*pos] = '\0';
    return 0;
}

static int nh_buf_append_str(char *buf, size_t cap, size_t *pos, const char *s) {
    return nh_buf_append(buf, cap, pos, s, strlen(s));
}

int tripi_nh_format_chat(
    const TriPiNhChatMsg *msgs,
    int32_t n_msgs,
    const char *tools_xml_opt,
    bool enable_thinking,
    bool add_generation_prompt,
    char *out_buf,
    size_t out_cap
) {
    if (!out_buf || out_cap == 0 || (!msgs && n_msgs > 0)) return -1;
    size_t pos = 0;
    out_buf[0] = '\0';

    int32_t start_idx = 0;
    const char *sys_content = NULL;
    if (n_msgs > 0 && msgs[0].role && strcmp(msgs[0].role, "system") == 0) {
        sys_content = msgs[0].content ? msgs[0].content : "";
        start_idx = 1;
    }

    if (sys_content || (tools_xml_opt && tools_xml_opt[0])) {
        if (nh_buf_append_str(out_buf, out_cap, &pos, "<|im_start|>system\n") != 0) return -2;
        if (sys_content && sys_content[0]) {
            if (nh_buf_append_str(out_buf, out_cap, &pos, sys_content) != 0) return -2;
        }
        if (tools_xml_opt && tools_xml_opt[0]) {
            if (sys_content && sys_content[0]) {
                if (nh_buf_append_str(out_buf, out_cap, &pos, "\n\n") != 0) return -2;
            }
            if (nh_buf_append_str(out_buf, out_cap, &pos,
                "# Tools\n\nYou have access to the following functions:\n\n<tools>\n") != 0) return -2;
            if (nh_buf_append_str(out_buf, out_cap, &pos, tools_xml_opt) != 0) return -2;
            if (nh_buf_append_str(out_buf, out_cap, &pos, "\n</tools>") != 0) return -2;
        }
        if (nh_buf_append_str(out_buf, out_cap, &pos, "<|im_end|>\n") != 0) return -2;
    }

    for (int32_t i = start_idx; i < n_msgs; i++) {
        const char *role = msgs[i].role ? msgs[i].role : "user";
        const char *content = msgs[i].content ? msgs[i].content : "";
        if (strcmp(role, "tool") == 0) {
            if (nh_buf_append_str(out_buf, out_cap, &pos, "<|im_start|>user\n<tool_response>\n") != 0) return -2;
            if (nh_buf_append_str(out_buf, out_cap, &pos, content) != 0) return -2;
            if (nh_buf_append_str(out_buf, out_cap, &pos, "\n</tool_response><|im_end|>\n") != 0) return -2;
        } else {
            if (nh_buf_append_str(out_buf, out_cap, &pos, "<|im_start|>") != 0) return -2;
            if (nh_buf_append_str(out_buf, out_cap, &pos, role) != 0) return -2;
            if (nh_buf_append_str(out_buf, out_cap, &pos, "\n") != 0) return -2;
            if (nh_buf_append_str(out_buf, out_cap, &pos, content) != 0) return -2;
            if (nh_buf_append_str(out_buf, out_cap, &pos, "<|im_end|>\n") != 0) return -2;
        }
    }

    if (add_generation_prompt) {
        if (nh_buf_append_str(out_buf, out_cap, &pos, "<|im_start|>assistant\n") != 0) return -2;
        if (enable_thinking) {
            if (nh_buf_append_str(out_buf, out_cap, &pos, "<think>\n") != 0) return -2;
        } else {
            if (nh_buf_append_str(out_buf, out_cap, &pos, "<think>\n</think>\n") != 0) return -2;
        }
    }

    return (int)pos;
}

static void nh_trim_span(const char **p, size_t *len) {
    const char *s = *p;
    size_t n = *len;
    while (n > 0 && (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n')) { s++; n--; }
    while (n > 0 && (s[n - 1] == ' ' || s[n - 1] == '\t' || s[n - 1] == '\r' || s[n - 1] == '\n')) { n--; }
    *p = s;
    *len = n;
}

static int nh_strbuf_append(char **dst, size_t *len, size_t *cap, const char *src, size_t n) {
    if (n == 0) return 0;
    if (*len + n + 1 > *cap) {
        size_t nc = *cap ? *cap * 2 : 256;
        while (nc < *len + n + 1) nc *= 2;
        char *nb = (char *)realloc(*dst, nc);
        if (!nb) return -1;
        *dst = nb;
        *cap = nc;
    }
    memcpy(*dst + *len, src, n);
    *len += n;
    (*dst)[*len] = '\0';
    return 0;
}

static void nh_parse_single_tool_call(const char *block, size_t len, TriPiNhToolCall *tc) {
    memset(tc, 0, sizeof(*tc));
    const char *end = block + len;
    const char *fn = strstr(block, "<function=");
    if (!fn || fn >= end) return;
    fn += strlen("<function=");
    const char *fn_gt = memchr(fn, '>', (size_t)(end - fn));
    if (!fn_gt) return;

    size_t fn_len = (size_t)(fn_gt - fn);
    nh_trim_span(&fn, &fn_len);
    if (fn_len >= sizeof(tc->function_name)) fn_len = sizeof(tc->function_name) - 1;
    memcpy(tc->function_name, fn, fn_len);
    tc->function_name[fn_len] = '\0';

    const char *fn_end = strstr(fn_gt + 1, "</function>");
    if (!fn_end || fn_end > end) fn_end = end;

    const char *cur = fn_gt + 1;
    while (cur < fn_end && tc->n_params < TRIPI_NH_MAX_TOOL_PARAMS) {
        const char *p = strstr(cur, "<parameter=");
        if (!p || p >= fn_end) break;
        p += strlen("<parameter=");
        const char *p_gt = memchr(p, '>', (size_t)(fn_end - p));
        if (!p_gt) break;

        const char *p_close = strstr(p_gt + 1, "</parameter>");
        if (!p_close || p_close > fn_end) break;

        TriPiNhToolParam *param = &tc->params[tc->n_params++];
        size_t nlen = (size_t)(p_gt - p);
        const char *nptr = p;
        nh_trim_span(&nptr, &nlen);
        if (nlen >= sizeof(param->name)) nlen = sizeof(param->name) - 1;
        memcpy(param->name, nptr, nlen);
        param->name[nlen] = '\0';

        const char *vptr = p_gt + 1;
        size_t vlen = (size_t)(p_close - vptr);
        /* Strip single leading/trailing newline per Cascade-3 XML format */
        if (vlen > 0 && vptr[0] == '\n') { vptr++; vlen--; }
        if (vlen > 0 && vptr[vlen - 1] == '\n') { vlen--; }
        if (vlen >= sizeof(param->value)) vlen = sizeof(param->value) - 1;
        memcpy(param->value, vptr, vlen);
        param->value[vlen] = '\0';

        cur = p_close + strlen("</parameter>");
    }
}

int tripi_nh_parse_response(const char *text, TriPiNhParsedResponse *out) {
    if (!text || !out) return -1;
    memset(out, 0, sizeof(*out));

    size_t t_cap = 0, c_cap = 0;
    const char *cur = text;
    const char *end = text + strlen(text);

    while (cur < end) {
        const char *th = strstr(cur, "<think>");
        const char *tc = strstr(cur, "<tool_call>");

        const char *next = NULL;
        int kind = 0; /* 1 = think, 2 = tool_call */
        if (th && (!tc || th < tc)) { next = th; kind = 1; }
        else if (tc)                { next = tc; kind = 2; }

        if (!next) {
            if (nh_strbuf_append(&out->content, &out->content_len, &c_cap, cur, (size_t)(end - cur)) != 0) goto oom;
            break;
        }

        if (next > cur) {
            if (nh_strbuf_append(&out->content, &out->content_len, &c_cap, cur, (size_t)(next - cur)) != 0) goto oom;
        }

        if (kind == 1) {
            const char *body = next + strlen("<think>");
            const char *close = strstr(body, "</think>");
            if (!close) {
                out->has_unclosed_think = true;
                if (nh_strbuf_append(&out->thinking, &out->thinking_len, &t_cap, body, (size_t)(end - body)) != 0) goto oom;
                break;
            }
            if (nh_strbuf_append(&out->thinking, &out->thinking_len, &t_cap, body, (size_t)(close - body)) != 0) goto oom;
            cur = close + strlen("</think>");
        } else {
            const char *body = next + strlen("<tool_call>");
            const char *close = strstr(body, "</tool_call>");
            if (!close) {
                out->has_unclosed_tool_call = true;
                break;
            }
            if (out->n_tool_calls < TRIPI_NH_MAX_TOOL_CALLS) {
                nh_parse_single_tool_call(body, (size_t)(close - body), &out->tool_calls[out->n_tool_calls]);
                if (out->tool_calls[out->n_tool_calls].function_name[0] != '\0') {
                    out->n_tool_calls++;
                }
            }
            cur = close + strlen("</tool_call>");
        }
    }

    /* Trim leading/trailing whitespace on thinking and content */
    if (out->thinking && out->thinking_len > 0) {
        const char *p = out->thinking;
        size_t n = out->thinking_len;
        nh_trim_span(&p, &n);
        if (p != out->thinking) memmove(out->thinking, p, n);
        out->thinking[n] = '\0';
        out->thinking_len = n;
    }
    if (out->content && out->content_len > 0) {
        const char *p = out->content;
        size_t n = out->content_len;
        nh_trim_span(&p, &n);
        if (p != out->content) memmove(out->content, p, n);
        out->content[n] = '\0';
        out->content_len = n;
    }
    return 0;

oom:
    tripi_nh_parsed_response_free(out);
    return -2;
}

void tripi_nh_parsed_response_free(TriPiNhParsedResponse *out) {
    if (!out) return;
    free(out->thinking);
    free(out->content);
    memset(out, 0, sizeof(*out));
}

/* ============================================================================
 * CHSP v1 self-describing hybrid-state page codec (Cascade family)
 * ============================================================================ */

#define NH_CHSP_FAMILY_FIXED_BYTES 58u /* 13 * u32 + kv_type + last_hidden_valid + 2 * u16 */
#define NH_CHSP_KV_F16             0u
#define NH_CHSP_KV_Q8_0            1u
#define NH_CHSP_KV_F32_REJECTED    2u

typedef struct {
    uint32_t hidden;
    uint32_t n_mamba;
    uint32_t n_attn;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t rope_dim;
    uint32_t ssm_conv_kernel;
    uint32_t ssm_inner_size;
    uint32_t ssm_n_groups;
    uint32_t ssm_state_size;
    uint32_t ssm_n_heads;
    uint32_t ssm_head_dim;
    uint8_t  kv_type;
} NhChspGeom;

typedef struct {
    size_t conv_dim;
    size_t conv_elems;
    size_t ssm_elems;
    size_t ssm_wire_bytes;
    size_t head_bytes;
    size_t attn_row_bytes;
    size_t attn_tensor_bytes;
    size_t mamba_layer_bytes;
    size_t family_header_bytes;
    size_t payload_bytes;
    size_t expanded_v1_payload_bytes;
} NhChspLayout;

static inline uint16_t nh_chsp_rd16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | (uint16_t)((uint16_t)p[1] << 8));
}

static inline uint32_t nh_chsp_rd32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline void nh_chsp_wr16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static inline void nh_chsp_wr32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline void nh_chsp_wr_f32(uint8_t *p, float v) {
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    nh_chsp_wr32(p, bits);
}

static inline float nh_chsp_rd_f32(const uint8_t *p) {
    uint32_t bits = nh_chsp_rd32(p);
    float v;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

static int nh_chsp_mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > (SIZE_MAX / a)) return -1;
    *out = a * b;
    return 0;
}

static int nh_chsp_add_size(size_t a, size_t b, size_t *out) {
    if (b > (SIZE_MAX - a)) return -1;
    *out = a + b;
    return 0;
}

/* Fill the wire geometry from the live model. Fails closed on a negative or
 * zero field that the wire format cannot represent. */
static int nh_chsp_geom_from_model(const TriPiNemotronH *m, NhChspGeom *g,
                                   char *err, size_t err_cap) {
    const TriPiNemotronHConfig *c = &m->cfg;
    if (c->hidden_size <= 0 || c->n_mamba_layers < 0 || c->n_attn_layers < 0 ||
        c->n_heads <= 0 || c->n_kv_heads <= 0 || c->head_dim <= 0 || c->rope_dim < 0 ||
        c->ssm_conv_kernel <= 0 || c->ssm_inner_size <= 0 || c->ssm_n_groups < 0 ||
        c->ssm_state_size <= 0 || c->ssm_n_heads <= 0 || c->ssm_head_dim <= 0) {
        nh_set_err(err, err_cap, "CHSP: model geometry is not representable on the wire");
        return -1;
    }
    g->hidden           = (uint32_t)c->hidden_size;
    g->n_mamba          = (uint32_t)c->n_mamba_layers;
    g->n_attn           = (uint32_t)c->n_attn_layers;
    g->n_heads          = (uint32_t)c->n_heads;
    g->n_kv_heads       = (uint32_t)c->n_kv_heads;
    g->head_dim         = (uint32_t)c->head_dim;
    g->rope_dim         = (uint32_t)c->rope_dim;
    g->ssm_conv_kernel  = (uint32_t)c->ssm_conv_kernel;
    g->ssm_inner_size   = (uint32_t)c->ssm_inner_size;
    g->ssm_n_groups     = (uint32_t)c->ssm_n_groups;
    g->ssm_state_size   = (uint32_t)c->ssm_state_size;
    g->ssm_n_heads      = (uint32_t)c->ssm_n_heads;
    g->ssm_head_dim     = (uint32_t)c->ssm_head_dim;
    g->kv_type          = (uint8_t)m->opts.kv_type;
    return 0;
}

/* Validate CHSP position_contract (printable ASCII 0x20..=0x7E) and layer_pattern
 * (closed grammar {'M','A','*','E','-'}; when non-empty, count('M')==n_mamba and
 * count('A')+count('*')==n_attn) per CHSP-v2.md §3. */
static int nh_chsp_validate_contract_and_pattern(const uint8_t *pc, size_t pc_len,
                                                 const uint8_t *lp, size_t lp_len,
                                                 uint32_t n_mamba, uint32_t n_attn,
                                                 char *err, size_t err_cap) {
    for (size_t i = 0u; i < pc_len; i++) {
        if (pc[i] < 0x20u || pc[i] > 0x7Eu) {
            nh_set_err(err, err_cap, "CHSP: position_contract contains non-printable or NUL byte");
            return -1;
        }
    }
    uint32_t m_cnt = 0u, a_cnt = 0u;
    for (size_t i = 0u; i < lp_len; i++) {
        uint8_t ch = lp[i];
        if (ch == 'M') {
            m_cnt++;
        } else if (ch == 'A' || ch == '*') {
            a_cnt++;
        } else if (ch != 'E' && ch != '-') {
            nh_set_err(err, err_cap, "CHSP: layer_pattern contains invalid character");
            return -1;
        }
    }
    if (lp_len > 0u && (m_cnt != n_mamba || a_cnt != n_attn)) {
        nh_set_err(err, err_cap, "CHSP: layer_pattern counts (M=%u, A/*=%u) do not match (n_mamba=%u, n_attn=%u)",
                   m_cnt, a_cnt, n_mamba, n_attn);
        return -1;
    }
    return 0;
}

size_t tripi_nh_chsp_layer_pattern(const TriPiNemotronH *m, char *out, size_t cap) {
    if (out && cap > 0u) out[0] = '\0';
    if (!m || m->cfg.n_layers <= 0 || m->cfg.n_layers > TRIPI_NH_MAX_LAYERS) return 0u;
    const size_t n = (size_t)m->cfg.n_layers;
    if (out) {
        if (cap <= n) return 0u;
        for (size_t i = 0u; i < n; i++) {
            TriPiNemotronHLayerType lt = m->cfg.layer_types[i];
            if (lt == TRIPI_NH_LAYER_MAMBA2) out[i] = 'M';
            else if (lt == TRIPI_NH_LAYER_ATTN) out[i] = '*';
            else out[i] = 'E';
        }
        out[n] = '\0';
    }
    return n;
}

/* Derive every section length with overflow-safe math (for v1 FP32 or v2 disk-quantized SSM).
 * Fails closed on F32 KV, on Q8_0 with head_dim % 32 != 0, and on contract/pattern > u16. */
static int nh_chsp_layout(const NhChspGeom *g, size_t n_pos, size_t pc_len, size_t lp_len,
                          TriPiHybridRecurrentQuant rq,
                          NhChspLayout *out, char *err, size_t err_cap) {
    if (g->hidden == 0u || g->head_dim == 0u || g->n_kv_heads == 0u) {
        nh_set_err(err, err_cap, "CHSP: hidden, head_dim, and n_kv_heads must be >= 1");
        return -1;
    }
    if (g->n_mamba > 65536u || g->n_attn > 65536u) {
        nh_set_err(err, err_cap, "CHSP: n_mamba or n_attn exceeds 65536");
        return -1;
    }
    if (g->rope_dim > 0u && ((g->rope_dim % 2u) != 0u || g->rope_dim > g->head_dim)) {
        nh_set_err(err, err_cap, "CHSP: non-zero rope_dim must be even and <= head_dim");
        return -1;
    }
    if (g->ssm_conv_kernel == 0u) {
        nh_set_err(err, err_cap, "CHSP: ssm_conv_kernel must be >= 1");
        return -1;
    }
    if (g->n_mamba > 0u) {
        if (g->ssm_inner_size == 0u || g->ssm_state_size == 0u ||
            g->ssm_n_heads == 0u || g->ssm_head_dim == 0u) {
            nh_set_err(err, err_cap, "CHSP: Mamba geometry dimensions must be >= 1 when n_mamba > 0");
            return -1;
        }
        if ((uint64_t)g->ssm_n_heads * (uint64_t)g->ssm_head_dim != (uint64_t)g->ssm_inner_size) {
            nh_set_err(err, err_cap, "CHSP: ssm_inner_size must equal ssm_n_heads * ssm_head_dim");
            return -1;
        }
    }
    if (pc_len > 0xFFFFu || lp_len > 0xFFFFu) {
        nh_set_err(err, err_cap, "CHSP: position contract / layer pattern exceeds the u16 length field");
        return -1;
    }

    size_t head_bytes = 0u;
    if (g->kv_type == NH_CHSP_KV_F16) {
        if (nh_chsp_mul_size((size_t)g->head_dim, 2u, &head_bytes) != 0) {
            nh_set_err(err, err_cap, "CHSP: F16 head byte length overflow");
            return -1;
        }
    } else if (g->kv_type == NH_CHSP_KV_Q8_0) {
        if ((g->head_dim % 32u) != 0u) {
            nh_set_err(err, err_cap, "CHSP: Q8_0 head_dim (%u) must be a multiple of 32", g->head_dim);
            return -1;
        }
        if (nh_chsp_mul_size((size_t)(g->head_dim / 32u), 34u, &head_bytes) != 0) {
            nh_set_err(err, err_cap, "CHSP: Q8_0 head byte length overflow");
            return -1;
        }
    } else if (g->kv_type == NH_CHSP_KV_F32_REJECTED) {
        nh_set_err(err, err_cap, "CHSP: kv_type 2 (F32) is rejected");
        return -1;
    } else {
        nh_set_err(err, err_cap, "CHSP: unknown kv_type %u", (unsigned)g->kv_type);
        return -1;
    }

    size_t group_term = 0u, conv_dim = 0u, conv_elems = 0u, ssm_elems = 0u;
    if (nh_chsp_mul_size((size_t)g->ssm_n_groups, (size_t)g->ssm_state_size, &group_term) != 0 ||
        nh_chsp_mul_size(group_term, 2u, &group_term) != 0 ||
        nh_chsp_add_size((size_t)g->ssm_inner_size, group_term, &conv_dim) != 0) {
        nh_set_err(err, err_cap, "CHSP: conv_dim overflow");
        return -1;
    }
    if (nh_chsp_mul_size((size_t)(g->ssm_conv_kernel - 1u), conv_dim, &conv_elems) != 0) {
        nh_set_err(err, err_cap, "CHSP: conv state length overflow");
        return -1;
    }
    if (nh_chsp_mul_size((size_t)g->ssm_n_heads, (size_t)g->ssm_head_dim, &ssm_elems) != 0 ||
        nh_chsp_mul_size(ssm_elems, (size_t)g->ssm_state_size, &ssm_elems) != 0) {
        nh_set_err(err, err_cap, "CHSP: SSM state length overflow");
        return -1;
    }

    uint64_t ssm_wire64 = 0u;
    if (tripi_hybrid_recurrent_wire_bytes((uint64_t)ssm_elems, rq, &ssm_wire64) != 0 ||
        ssm_wire64 > (uint64_t)SIZE_MAX) {
        nh_set_err(err, err_cap, "CHSP: SSM wire state length overflow");
        return -1;
    }
    size_t ssm_wire_bytes = (size_t)ssm_wire64;

    size_t conv_bytes = 0u, ssm_v1_bytes = 0u, mamba_layer = 0u, mamba_total = 0u;
    size_t mamba_v1_layer = 0u, mamba_v1_total = 0u;
    if (nh_chsp_mul_size(conv_elems, sizeof(float), &conv_bytes) != 0 ||
        nh_chsp_mul_size(ssm_elems, sizeof(float), &ssm_v1_bytes) != 0 ||
        nh_chsp_add_size(conv_bytes, ssm_wire_bytes, &mamba_layer) != 0 ||
        nh_chsp_mul_size((size_t)g->n_mamba, mamba_layer, &mamba_total) != 0 ||
        nh_chsp_add_size(conv_bytes, ssm_v1_bytes, &mamba_v1_layer) != 0 ||
        nh_chsp_mul_size((size_t)g->n_mamba, mamba_v1_layer, &mamba_v1_total) != 0) {
        nh_set_err(err, err_cap, "CHSP: Mamba payload length overflow");
        return -1;
    }

    size_t row = 0u, tensor = 0u, attn_layer = 0u, attn_total = 0u;
    size_t row_f32 = 0u, tensor_f32 = 0u, attn_layer_f32 = 0u, attn_total_f32 = 0u;
    if (nh_chsp_mul_size((size_t)g->n_kv_heads, head_bytes, &row) != 0 ||
        nh_chsp_mul_size(n_pos, row, &tensor) != 0 ||
        nh_chsp_mul_size(tensor, 2u, &attn_layer) != 0 ||
        nh_chsp_mul_size((size_t)g->n_attn, attn_layer, &attn_total) != 0 ||
        nh_chsp_mul_size((size_t)g->head_dim, sizeof(float), &row_f32) != 0 ||
        nh_chsp_mul_size((size_t)g->n_kv_heads, row_f32, &row_f32) != 0 ||
        nh_chsp_mul_size(n_pos, row_f32, &tensor_f32) != 0 ||
        nh_chsp_mul_size(tensor_f32, 2u, &attn_layer_f32) != 0 ||
        nh_chsp_mul_size((size_t)g->n_attn, attn_layer_f32, &attn_total_f32) != 0) {
        nh_set_err(err, err_cap, "CHSP: attention payload length overflow");
        return -1;
    }

    size_t hidden_bytes = 0u, payload = 0u, expanded_payload = 0u, variable = 0u, family_header = 0u;
    if (nh_chsp_mul_size((size_t)g->hidden, sizeof(float), &hidden_bytes) != 0 ||
        nh_chsp_add_size(mamba_total, attn_total, &payload) != 0 ||
        nh_chsp_add_size(payload, hidden_bytes, &payload) != 0 ||
        nh_chsp_add_size(mamba_v1_total, attn_total_f32, &expanded_payload) != 0 ||
        nh_chsp_add_size(expanded_payload, hidden_bytes, &expanded_payload) != 0) {
        nh_set_err(err, err_cap, "CHSP: payload length overflow");
        return -1;
    }
    if (nh_chsp_add_size(pc_len, lp_len, &variable) != 0 ||
        nh_chsp_add_size((size_t)NH_CHSP_FAMILY_FIXED_BYTES, variable, &family_header) != 0) {
        nh_set_err(err, err_cap, "CHSP: header length overflow");
        return -1;
    }

    out->conv_dim                  = conv_dim;
    out->conv_elems                = conv_elems;
    out->ssm_elems                 = ssm_elems;
    out->ssm_wire_bytes            = ssm_wire_bytes;
    out->head_bytes                = head_bytes;
    out->attn_row_bytes            = row;
    out->attn_tensor_bytes         = tensor;
    out->mamba_layer_bytes         = mamba_layer;
    out->family_header_bytes       = family_header;
    out->payload_bytes             = payload;
    out->expanded_v1_payload_bytes = expanded_payload;
    return 0;
}

static int nh_chsp_total_bytes(const NhChspLayout *lay, size_t *out_total,
                               char *err, size_t err_cap) {
    size_t max_blob = 0u, max_decoded = 0u;
    if (tripi_hybrid_resolve_max_blob_bytes(&max_blob, err, err_cap) != 0 ||
        tripi_hybrid_resolve_max_decoded_bytes(&max_decoded, err, err_cap) != 0) {
        return -1;
    }
    size_t header = 0u, total = 0u, expanded_total = 0u;
    if (nh_chsp_add_size((size_t)TRIPI_HYBRID_ENVELOPE_BYTES, lay->family_header_bytes, &header) != 0 ||
        nh_chsp_add_size(header, lay->payload_bytes, &total) != 0 ||
        nh_chsp_add_size(header, lay->expanded_v1_payload_bytes, &expanded_total) != 0) {
        nh_set_err(err, err_cap, "CHSP: page length overflow");
        return -1;
    }
    if (tripi_hybrid_check_blob_cap((uint64_t)total, max_blob, "CHSP", err, err_cap) != 0) {
        return -1;
    }
    if (tripi_hybrid_check_decoded_cap((uint64_t)expanded_total, max_decoded, "CHSP", err, err_cap) != 0) {
        return -1;
    }
    *out_total = total;
    return 0;
}

static int nh_chsp_f32_all_finite(const float *v, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(v[i])) return 0;
    }
    return 1;
}

size_t tripi_nh_chsp_size_ex(const TriPiNemotronH *m,
                             int recurrent_quant,
                             size_t position_contract_len,
                             size_t layer_pattern_len) {
    if (!m || m->pos < 1 || m->opts.max_seq_len < 1) return 0u;
    if (recurrent_quant < (int)TRIPI_HYBRID_RECURRENT_FP32 ||
        recurrent_quant > (int)TRIPI_HYBRID_RECURRENT_BF16) return 0u;
    NhChspGeom g;
    NhChspLayout lay;
    size_t total = 0u;
    if (nh_chsp_geom_from_model(m, &g, NULL, 0) != 0) return 0u;
    if (nh_chsp_layout(&g, (size_t)m->pos, position_contract_len, layer_pattern_len,
                       (TriPiHybridRecurrentQuant)recurrent_quant, &lay, NULL, 0) != 0) return 0u;
    if (nh_chsp_total_bytes(&lay, &total, NULL, 0) != 0) return 0u;
    return total;
}

size_t tripi_nh_chsp_size(const TriPiNemotronH *m,
                          size_t position_contract_len,
                          size_t layer_pattern_len) {
    return tripi_nh_chsp_size_ex(m, (int)TRIPI_HYBRID_RECURRENT_FP32,
                                 position_contract_len, layer_pattern_len);
}

int tripi_nh_chsp_serialize_ex(const TriPiNemotronH *m,
                               int recurrent_quant,
                               const uint8_t model_fp[32],
                               const uint8_t tok_fp[32],
                               const uint8_t adapter_fp[32],
                               const uint8_t prefix_sha[32],
                               const char *position_contract,
                               const char *layer_pattern,
                               uint8_t *out_buf,
                               size_t out_cap,
                               size_t *out_len,
                               char *err,
                               size_t err_cap) {
    if (out_len) *out_len = 0u;
    if (err && err_cap > 0u) err[0] = '\0';
    if (!m || !model_fp || !tok_fp || !prefix_sha || !out_buf || !out_len) {
        nh_set_err(err, err_cap, "CHSP: null argument to serialize");
        return -1;
    }
    if (!position_contract || !layer_pattern) {
        nh_set_err(err, err_cap, "CHSP: null position_contract or layer_pattern");
        return -1;
    }
    if (recurrent_quant < (int)TRIPI_HYBRID_RECURRENT_FP32 ||
        recurrent_quant > (int)TRIPI_HYBRID_RECURRENT_BF16) {
        nh_set_err(err, err_cap, "CHSP: unsupported recurrent quantization mode %d", recurrent_quant);
        return -1;
    }
    const TriPiHybridRecurrentQuant rq = (TriPiHybridRecurrentQuant)recurrent_quant;
    if (m->pos < 1) {
        nh_set_err(err, err_cap, "CHSP: model position must be >= 1");
        return -2;
    }
    if (m->opts.max_seq_len < 1) {
        nh_set_err(err, err_cap, "CHSP: model max_seq_len must be >= 1");
        return -2;
    }
    if ((size_t)m->pos > (size_t)m->opts.max_seq_len) {
        nh_set_err(err, err_cap, "CHSP: model position exceeds max_seq_len");
        return -2;
    }
    if (!m->last_hidden || !m->last_hidden_valid) {
        nh_set_err(err, err_cap, "CHSP: last_hidden is not valid");
        return -3;
    }

    const size_t n_pos = (size_t)m->pos;
    const size_t pc_len = strlen(position_contract);
    const size_t lp_len = strlen(layer_pattern);

    NhChspGeom g;
    NhChspLayout lay;
    size_t total = 0u;
    if (nh_chsp_geom_from_model(m, &g, err, err_cap) != 0) return -4;
    if (nh_chsp_validate_contract_and_pattern((const uint8_t *)position_contract, pc_len,
                                              (const uint8_t *)layer_pattern, lp_len,
                                              g.n_mamba, g.n_attn, err, err_cap) != 0) return -4;
    if (nh_chsp_layout(&g, n_pos, pc_len, lp_len, rq, &lay, err, err_cap) != 0) return -4;
    if (nh_chsp_total_bytes(&lay, &total, err, err_cap) != 0) return -4;
    if (total > out_cap) {
        nh_set_err(err, err_cap, "CHSP: output buffer too small (need %zu bytes)", total);
        return -5;
    }

    if (lay.conv_dim != (size_t)m->conv_dim) {
        nh_set_err(err, err_cap, "CHSP: derived conv_dim does not match model");
        return -4;
    }
    if (g.n_mamba > 0u && !m->mamba_states) {
        nh_set_err(err, err_cap, "CHSP: model has no Mamba state");
        return -4;
    }
    if (g.n_attn > 0u && !m->kv_caches) {
        nh_set_err(err, err_cap, "CHSP: model has no attention KV cache");
        return -4;
    }

    /* Validate every FP32 & KV section before a single byte is written. */
    for (uint32_t i = 0; i < g.n_mamba; i++) {
        if (!m->mamba_states[i].conv_state || !m->mamba_states[i].ssm_state) {
            nh_set_err(err, err_cap, "CHSP: Mamba layer %u state buffer missing", i);
            return -4;
        }
        if (!nh_chsp_f32_all_finite(m->mamba_states[i].conv_state, lay.conv_elems)) {
            nh_set_err(err, err_cap, "CHSP: non-finite FP32 in Mamba layer %u conv state", i);
            return -6;
        }
        if (!nh_chsp_f32_all_finite(m->mamba_states[i].ssm_state, lay.ssm_elems)) {
            nh_set_err(err, err_cap, "CHSP: non-finite FP32 in Mamba layer %u SSM state", i);
            return -6;
        }
    }
    if (!nh_chsp_f32_all_finite(m->last_hidden, (size_t)g.hidden)) {
        nh_set_err(err, err_cap, "CHSP: non-finite FP32 in last_hidden");
        return -6;
    }
    for (uint32_t i = 0; i < g.n_attn; i++) {
        if (!m->kv_caches[i].k_data || !m->kv_caches[i].v_data) {
            nh_set_err(err, err_cap, "CHSP: attention layer %u KV buffer missing", i);
            return -4;
        }
        if (m->kv_caches[i].head_bytes != lay.head_bytes) {
            nh_set_err(err, err_cap, "CHSP: attention layer %u KV head_bytes mismatch", i);
            return -4;
        }
        if (tripi_hybrid_kv_validate_finite(m->kv_caches[i].k_data, lay.attn_tensor_bytes, g.kv_type, err, err_cap) != 0 ||
            tripi_hybrid_kv_validate_finite(m->kv_caches[i].v_data, lay.attn_tensor_bytes, g.kv_type, err, err_cap) != 0) {
            return -6;
        }
    }

    uint8_t *p = out_buf;
    memcpy(p, "CHSP", 4u);
    p += 4;
    nh_chsp_wr16(p, tripi_hybrid_recurrent_version(rq));
    p += 2;
    nh_chsp_wr16(p, tripi_hybrid_recurrent_flags(rq));
    p += 2;
    nh_chsp_wr32(p, (uint32_t)((size_t)TRIPI_HYBRID_ENVELOPE_BYTES + lay.family_header_bytes));
    p += 4;
    nh_chsp_wr32(p, (uint32_t)lay.payload_bytes);
    p += 4;
    nh_chsp_wr32(p, (uint32_t)n_pos);
    p += 4;
    nh_chsp_wr32(p, (uint32_t)m->opts.max_seq_len);
    p += 4;
    memcpy(p, model_fp, 32u);
    p += 32;
    memcpy(p, tok_fp, 32u);
    p += 32;
    if (adapter_fp) memcpy(p, adapter_fp, 32u);
    else            memset(p, 0, 32u);
    p += 32;
    memcpy(p, prefix_sha, 32u);
    p += 32;

    /* Family header */
    nh_chsp_wr32(p + 0,  g.hidden);
    nh_chsp_wr32(p + 4,  g.n_mamba);
    nh_chsp_wr32(p + 8,  g.n_attn);
    nh_chsp_wr32(p + 12, g.n_heads);
    nh_chsp_wr32(p + 16, g.n_kv_heads);
    nh_chsp_wr32(p + 20, g.head_dim);
    nh_chsp_wr32(p + 24, g.rope_dim);
    nh_chsp_wr32(p + 28, g.ssm_conv_kernel);
    nh_chsp_wr32(p + 32, g.ssm_inner_size);
    nh_chsp_wr32(p + 36, g.ssm_n_groups);
    nh_chsp_wr32(p + 40, g.ssm_state_size);
    nh_chsp_wr32(p + 44, g.ssm_n_heads);
    nh_chsp_wr32(p + 48, g.ssm_head_dim);
    p[52] = g.kv_type;
    p[53] = 1u; /* last_hidden_valid */
    nh_chsp_wr16(p + 54, (uint16_t)pc_len);
    nh_chsp_wr16(p + 56, (uint16_t)lp_len);
    p += NH_CHSP_FAMILY_FIXED_BYTES;
    if (pc_len > 0u) memcpy(p, position_contract, pc_len);
    p += pc_len;
    if (lp_len > 0u) memcpy(p, layer_pattern, lp_len);
    p += lp_len;

    /* Payload: Mamba conv then SSM (FP32 / Int8Group32 / Bf16), attention K then V, then last_hidden. */
    for (uint32_t i = 0; i < g.n_mamba; i++) {
        const float *conv = m->mamba_states[i].conv_state;
        const float *ssm  = m->mamba_states[i].ssm_state;
        for (size_t e = 0; e < lay.conv_elems; e++) {
            nh_chsp_wr_f32(p, conv[e]);
            p += sizeof(float);
        }
        size_t ssm_written = 0u;
        if (tripi_hybrid_recurrent_encode_f32(ssm, (uint64_t)lay.ssm_elems, rq,
                                              p, lay.ssm_wire_bytes, &ssm_written, err, err_cap) != 0) {
            return -6;
        }
        if (ssm_written != lay.ssm_wire_bytes) {
            nh_set_err(err, err_cap, "CHSP: Mamba layer %u recurrent encode size mismatch", i);
            return -6;
        }
        p += ssm_written;
    }
    for (uint32_t i = 0; i < g.n_attn; i++) {
        memcpy(p, m->kv_caches[i].k_data, lay.attn_tensor_bytes);
        p += lay.attn_tensor_bytes;
        memcpy(p, m->kv_caches[i].v_data, lay.attn_tensor_bytes);
        p += lay.attn_tensor_bytes;
    }
    for (uint32_t e = 0; e < g.hidden; e++) {
        nh_chsp_wr_f32(p, m->last_hidden[e]);
        p += sizeof(float);
    }

    if ((size_t)(p - out_buf) != total) {
        nh_set_err(err, err_cap, "CHSP: internal serialized page length mismatch");
        return -7;
    }
    *out_len = total;
    return 0;
}

int tripi_nh_chsp_serialize(const TriPiNemotronH *m,
                            const uint8_t model_fp[32],
                            const uint8_t tok_fp[32],
                            const uint8_t adapter_fp[32],
                            const uint8_t prefix_sha[32],
                            const char *position_contract,
                            const char *layer_pattern,
                            uint8_t *out_buf,
                            size_t out_cap,
                            size_t *out_len) {
    return tripi_nh_chsp_serialize_ex(m, (int)TRIPI_HYBRID_RECURRENT_FP32,
                                      model_fp, tok_fp, adapter_fp, prefix_sha,
                                      position_contract, layer_pattern, out_buf, out_cap, out_len,
                                      NULL, 0u);
}

typedef struct {
    NhChspGeom                pg;
    NhChspLayout              lay;
    TriPiHybridRecurrentQuant rquant;
    uint32_t                  n_pos;
    uint32_t                  tmax;
    uint32_t                  header_bytes;
    const uint8_t            *payload;
} NhChspParsed;

/* Pure CHSP page validation against the served model: envelope, page tmax, model /
 * tokenizer / adapter fingerprints, served geometry, derived section lengths, and FP32
 * finiteness. Never mutates the model, so it is safe on the control plane before a page
 * is admitted into a cache. Returns 0 and fills *out only when every invariant holds. */
static int nh_chsp_parse_and_check(const TriPiNemotronH *m,
                                   const uint8_t *buf,
                                   size_t len,
                                   const uint8_t *expected_model_fp,
                                   const uint8_t *expected_tok_fp,
                                   const uint8_t *expected_adapter_fp,
                                   NhChspParsed *out,
                                   char *err,
                                   size_t err_cap) {
    if (!m || !buf || !expected_model_fp || !expected_tok_fp || !out) {
        nh_set_err(err, err_cap, "CHSP: null model, page, or expected fingerprint");
        return -1;
    }
    if (len < (size_t)TRIPI_HYBRID_ENVELOPE_BYTES) {
        nh_set_err(err, err_cap, "CHSP: page shorter than the 152-byte common envelope");
        return -1;
    }
    size_t max_blob = 0u;
    if (tripi_hybrid_resolve_max_blob_bytes(&max_blob, err, err_cap) != 0) {
        return -1;
    }
    if (tripi_hybrid_check_blob_cap((uint64_t)len, max_blob, "CHSP", err, err_cap) != 0) {
        return -1;
    }
    if (memcmp(buf, "CHSP", 4u) != 0) {
        nh_set_err(err, err_cap, "CHSP: page magic is not CHSP");
        return -1;
    }
    const uint16_t version = nh_chsp_rd16(buf + 4);
    const uint16_t flags   = nh_chsp_rd16(buf + 6);
    TriPiHybridRecurrentQuant rq = TRIPI_HYBRID_RECURRENT_FP32;
    if (tripi_hybrid_envelope_recurrent_quant(version, flags, &rq, err, err_cap) != 0) {
        return -1;
    }

    const uint32_t header_bytes  = nh_chsp_rd32(buf + 8);
    const uint32_t payload_bytes = nh_chsp_rd32(buf + 12);
    const uint64_t declared = (uint64_t)header_bytes + (uint64_t)payload_bytes;
    if (declared != (uint64_t)len) {
        nh_set_err(err, err_cap, "CHSP: header_bytes + payload_bytes does not equal the page length");
        return -1;
    }
    if (tripi_hybrid_check_blob_cap(declared, max_blob, "CHSP", err, err_cap) != 0) {
        return -1;
    }

    const uint32_t n_pos = nh_chsp_rd32(buf + 16);
    const uint32_t tmax  = nh_chsp_rd32(buf + 20);
    if (n_pos < 1u) {
        nh_set_err(err, err_cap, "CHSP: n_pos must be >= 1");
        return -1;
    }
    if (tmax < 1u) {
        nh_set_err(err, err_cap, "CHSP: tmax must be >= 1");
        return -1;
    }
    if (n_pos > tmax) {
        nh_set_err(err, err_cap, "CHSP: n_pos exceeds tmax");
        return -1;
    }
    /* The page tmax must equal the served max_seq_len exactly: a page recorded against a
     * different position budget can never be replayed into this slot. */
    if (m->opts.max_seq_len < 1 || tmax != (uint32_t)m->opts.max_seq_len) {
        nh_set_err(err, err_cap, "CHSP: page tmax does not match the served max_seq_len");
        return -1;
    }
    if (n_pos > (uint32_t)m->opts.max_seq_len) {
        nh_set_err(err, err_cap, "CHSP: n_pos exceeds the served max_seq_len");
        return -1;
    }
    if (!tripi_hybrid_ct_eq32(buf + 24, expected_model_fp)) {
        nh_set_err(err, err_cap, "CHSP: model fingerprint mismatch");
        return -1;
    }
    if (!tripi_hybrid_ct_eq32(buf + 56, expected_tok_fp)) {
        nh_set_err(err, err_cap, "CHSP: tokenizer fingerprint mismatch");
        return -1;
    }
    if (expected_adapter_fp && !tripi_hybrid_ct_eq32(buf + 88, expected_adapter_fp)) {
        nh_set_err(err, err_cap, "CHSP: adapter fingerprint mismatch");
        return -1;
    }

    if (header_bytes < (uint32_t)TRIPI_HYBRID_ENVELOPE_BYTES + NH_CHSP_FAMILY_FIXED_BYTES) {
        nh_set_err(err, err_cap, "CHSP: header_bytes smaller than the envelope plus family header");
        return -1;
    }
    const uint8_t *fam = buf + TRIPI_HYBRID_ENVELOPE_BYTES;
    const size_t fam_len = (size_t)header_bytes - (size_t)TRIPI_HYBRID_ENVELOPE_BYTES;

    NhChspGeom pg;
    pg.hidden          = nh_chsp_rd32(fam + 0);
    pg.n_mamba         = nh_chsp_rd32(fam + 4);
    pg.n_attn          = nh_chsp_rd32(fam + 8);
    pg.n_heads         = nh_chsp_rd32(fam + 12);
    pg.n_kv_heads      = nh_chsp_rd32(fam + 16);
    pg.head_dim        = nh_chsp_rd32(fam + 20);
    pg.rope_dim        = nh_chsp_rd32(fam + 24);
    pg.ssm_conv_kernel = nh_chsp_rd32(fam + 28);
    pg.ssm_inner_size  = nh_chsp_rd32(fam + 32);
    pg.ssm_n_groups    = nh_chsp_rd32(fam + 36);
    pg.ssm_state_size  = nh_chsp_rd32(fam + 40);
    pg.ssm_n_heads     = nh_chsp_rd32(fam + 44);
    pg.ssm_head_dim    = nh_chsp_rd32(fam + 48);
    pg.kv_type         = fam[52];
    const uint8_t last_hidden_valid = fam[53];
    const size_t pc_len = (size_t)nh_chsp_rd16(fam + 54);
    const size_t lp_len = (size_t)nh_chsp_rd16(fam + 56);

    if (pc_len + lp_len + (size_t)NH_CHSP_FAMILY_FIXED_BYTES != fam_len) {
        nh_set_err(err, err_cap, "CHSP: family header length does not match header_bytes");
        return -1;
    }
    if (nh_chsp_validate_contract_and_pattern(fam + NH_CHSP_FAMILY_FIXED_BYTES, pc_len,
                                              fam + NH_CHSP_FAMILY_FIXED_BYTES + pc_len, lp_len,
                                              pg.n_mamba, pg.n_attn, err, err_cap) != 0) {
        return -1;
    }
    if (pg.kv_type == NH_CHSP_KV_F32_REJECTED) {
        nh_set_err(err, err_cap, "CHSP: kv_type 2 (F32) is rejected");
        return -1;
    }
    if (pg.kv_type != NH_CHSP_KV_F16 && pg.kv_type != NH_CHSP_KV_Q8_0) {
        nh_set_err(err, err_cap, "CHSP: unknown kv_type %u", (unsigned)pg.kv_type);
        return -1;
    }
    if (last_hidden_valid != 1u) {
        nh_set_err(err, err_cap, "CHSP: last_hidden_valid must be 1");
        return -1;
    }

    NhChspGeom mg;
    if (nh_chsp_geom_from_model(m, &mg, err, err_cap) != 0) return -1;
    if (pg.hidden != mg.hidden || pg.n_mamba != mg.n_mamba || pg.n_attn != mg.n_attn ||
        pg.n_heads != mg.n_heads || pg.n_kv_heads != mg.n_kv_heads || pg.head_dim != mg.head_dim ||
        pg.rope_dim != mg.rope_dim || pg.ssm_conv_kernel != mg.ssm_conv_kernel ||
        pg.ssm_inner_size != mg.ssm_inner_size || pg.ssm_n_groups != mg.ssm_n_groups ||
        pg.ssm_state_size != mg.ssm_state_size || pg.ssm_n_heads != mg.ssm_n_heads ||
        pg.ssm_head_dim != mg.ssm_head_dim) {
        nh_set_err(err, err_cap, "CHSP: page geometry does not match the served model");
        return -1;
    }
    if (pg.kv_type != mg.kv_type) {
        nh_set_err(err, err_cap, "CHSP: page kv_type does not match the served kv_type");
        return -1;
    }

    NhChspLayout lay;
    size_t checked_total = 0u;
    if (nh_chsp_layout(&pg, (size_t)n_pos, pc_len, lp_len, rq, &lay, err, err_cap) != 0) return -1;
    if (nh_chsp_total_bytes(&lay, &checked_total, err, err_cap) != 0) return -1;
    if (lay.payload_bytes != (size_t)payload_bytes) {
        nh_set_err(err, err_cap, "CHSP: payload_bytes does not match the derived section lengths");
        return -1;
    }
    if (lay.conv_dim != (size_t)m->conv_dim) {
        nh_set_err(err, err_cap, "CHSP: derived conv_dim does not match the served model");
        return -1;
    }
    if (!m->last_hidden) {
        nh_set_err(err, err_cap, "CHSP: model has no last_hidden buffer");
        return -1;
    }
    if (mg.n_mamba > 0u && !m->mamba_states) {
        nh_set_err(err, err_cap, "CHSP: model has no Mamba state");
        return -1;
    }
    if (mg.n_attn > 0u && !m->kv_caches) {
        nh_set_err(err, err_cap, "CHSP: model has no attention KV cache");
        return -1;
    }
    for (uint32_t i = 0; i < pg.n_mamba; i++) {
        if (!m->mamba_states[i].conv_state || !m->mamba_states[i].ssm_state) {
            nh_set_err(err, err_cap, "CHSP: Mamba layer %u state buffer missing", i);
            return -1;
        }
    }
    for (uint32_t i = 0; i < pg.n_attn; i++) {
        if (m->kv_caches[i].head_bytes != lay.head_bytes ||
            !m->kv_caches[i].k_data || !m->kv_caches[i].v_data) {
            nh_set_err(err, err_cap, "CHSP: attention layer %u KV geometry mismatch", i);
            return -1;
        }
    }

    const uint8_t *payload = buf + (size_t)header_bytes;
    const uint8_t *p = payload;

    /* Validate every FP32, recurrent v2, and attention KV (F16 / Q8_0) section before mutating. */
    for (uint32_t i = 0; i < pg.n_mamba; i++) {
        for (size_t e = 0; e < lay.conv_elems; e++) {
            if (!isfinite(nh_chsp_rd_f32(p + e * sizeof(float)))) {
                nh_set_err(err, err_cap, "CHSP: non-finite FP32 in Mamba layer %u conv state", i);
                return -1;
            }
        }
        p += lay.conv_elems * sizeof(float);
        if (tripi_hybrid_recurrent_validate(p, (uint64_t)lay.ssm_elems, rq, err, err_cap) != 0) {
            return -1;
        }
        p += lay.ssm_wire_bytes;
    }
    for (uint32_t i = 0; i < pg.n_attn; i++) {
        if (tripi_hybrid_kv_validate_finite(p, lay.attn_tensor_bytes, pg.kv_type, err, err_cap) != 0) {
            return -1;
        }
        p += lay.attn_tensor_bytes;
        if (tripi_hybrid_kv_validate_finite(p, lay.attn_tensor_bytes, pg.kv_type, err, err_cap) != 0) {
            return -1;
        }
        p += lay.attn_tensor_bytes;
    }
    for (uint32_t e = 0; e < pg.hidden; e++) {
        if (!isfinite(nh_chsp_rd_f32(p + (size_t)e * sizeof(float)))) {
            nh_set_err(err, err_cap, "CHSP: non-finite FP32 in last_hidden");
            return -1;
        }
    }

    out->pg           = pg;
    out->lay          = lay;
    out->rquant       = rq;
    out->n_pos        = n_pos;
    out->tmax         = tmax;
    out->header_bytes = header_bytes;
    out->payload      = payload;
    return 0;
}

int tripi_nh_chsp_validate(const TriPiNemotronH *m,
                           const uint8_t *buf,
                           size_t len,
                           const uint8_t expected_model_fp[32],
                           const uint8_t expected_tok_fp[32],
                           const uint8_t expected_adapter_fp[32],
                           char *err,
                           size_t err_cap) {
    NhChspParsed pp;
    return nh_chsp_parse_and_check(m, buf, len, expected_model_fp, expected_tok_fp,
                                   expected_adapter_fp, &pp, err, err_cap);
}

static int nh_chsp_restore_impl(TriPiNemotronH *m,
                                const uint8_t *buf,
                                size_t len,
                                const uint8_t *expected_model_fp,
                                const uint8_t *expected_tok_fp,
                                const uint8_t *expected_adapter_fp,
                                bool attn_only,
                                char *err,
                                size_t err_cap) {
    NhChspParsed pp;
    if (nh_chsp_parse_and_check(m, buf, len, expected_model_fp, expected_tok_fp,
                                expected_adapter_fp, &pp, err, err_cap) != 0) {
        return -1;
    }

    /* Every invariant passed: mutate the model. */
    const uint8_t *p = pp.payload;
    for (uint32_t i = 0; i < pp.pg.n_mamba; i++) {
        float *conv = m->mamba_states[i].conv_state;
        float *ssm  = m->mamba_states[i].ssm_state;
        if (attn_only) {
            memset(conv, 0, pp.lay.conv_elems * sizeof(float));
            memset(ssm, 0, pp.lay.ssm_elems * sizeof(float));
        } else {
            for (size_t e = 0; e < pp.lay.conv_elems; e++) conv[e] = nh_chsp_rd_f32(p + e * sizeof(float));
            (void)tripi_hybrid_recurrent_decode_f32(p + pp.lay.conv_elems * sizeof(float),
                                                    (uint64_t)pp.lay.ssm_elems, pp.rquant,
                                                    ssm, NULL, 0u);
        }
        p += pp.lay.mamba_layer_bytes;
    }

    for (uint32_t i = 0; i < pp.pg.n_attn; i++) {
        memcpy(m->kv_caches[i].k_data, p, pp.lay.attn_tensor_bytes);
        p += pp.lay.attn_tensor_bytes;
        memcpy(m->kv_caches[i].v_data, p, pp.lay.attn_tensor_bytes);
        p += pp.lay.attn_tensor_bytes;
    }

    for (uint32_t e = 0; e < pp.pg.hidden; e++) {
        m->last_hidden[e] = nh_chsp_rd_f32(p + (size_t)e * sizeof(float));
    }

    m->pos = (int32_t)pp.n_pos;
    m->last_hidden_valid = true;
    return 0;
}

int tripi_nh_chsp_restore(TriPiNemotronH *m,
                          const uint8_t *buf,
                          size_t len,
                          const uint8_t expected_model_fp[32],
                          const uint8_t expected_tok_fp[32],
                          const uint8_t expected_adapter_fp[32],
                          char *err,
                          size_t err_cap) {
    return nh_chsp_restore_impl(m, buf, len, expected_model_fp, expected_tok_fp,
                                expected_adapter_fp, false, err, err_cap);
}

int tripi_nh_chsp_restore_attn_only(TriPiNemotronH *m,
                                    const uint8_t *buf,
                                    size_t len,
                                    const uint8_t expected_model_fp[32],
                                    const uint8_t expected_tok_fp[32],
                                    const uint8_t expected_adapter_fp[32],
                                    char *err,
                                    size_t err_cap) {
    return nh_chsp_restore_impl(m, buf, len, expected_model_fp, expected_tok_fp,
                                expected_adapter_fp, true, err, err_cap);
}
