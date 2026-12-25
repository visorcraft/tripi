/*
 * tripi_math_neon.h - Shared ARMv9.2 NEON + portable scalar fallback math primitives.
 *
 * Pure-C11 header-only implementation with zero extra link dependencies (-lm only).
 * Consolidates fast_exp, SiLU/sigmoid, RMSNorm (FP32 and BF16 weights), and
 * NeoX (rotate-half) + Interleaved RoPE helpers across TriPi model backends.
 */
#ifndef TRIPI_MATH_NEON_H
#define TRIPI_MATH_NEON_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define TRIPI_MATH_HAS_NEON 1
#else
#define TRIPI_MATH_HAS_NEON 0
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. Fast Exponential (6th-degree Cephes minimax on [-ln2/2, ln2/2], < 2e-7 rel err)
 * ============================================================================ */

#if TRIPI_MATH_HAS_NEON
static inline float32x4_t tripi_fast_exp_f32x4(float32x4_t x) {
    /* Clamp so n = round(x * log2(e)) lies strictly in [-127, 127], keeping
     * emm = n + 127 in [0, 254] (exact 0.0 on deep underflow, finite normal on overflow). */
    x = vmaxq_f32(x, vdupq_n_f32(-88.0f));
    x = vminq_f32(x, vdupq_n_f32( 88.37625f));
    const float32x4_t ln2_inv = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi  = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo  = vdupq_n_f32(-2.12194440e-4f);
    float32x4_t n = vrndnq_f32(vmulq_f32(x, ln2_inv));
    float32x4_t r = vfmsq_f32(vfmsq_f32(x, n, ln2_hi), n, ln2_lo);
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    int32x4_t emm = vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127));
    float32x4_t pow2n = vreinterpretq_f32_s32(vshlq_n_s32(emm, 23));
    return vmulq_f32(p, pow2n);
}

static inline float32x4_t tripi_sigmoid_f32x4(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    return vdivq_f32(one, vaddq_f32(one, tripi_fast_exp_f32x4(vnegq_f32(x))));
}

static inline float32x4_t tripi_silu_f32x4(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    return vdivq_f32(x, vaddq_f32(one, tripi_fast_exp_f32x4(vnegq_f32(x))));
}
#endif /* TRIPI_MATH_HAS_NEON */

static inline float tripi_fast_exp_f32(float x) {
    if (isnan(x)) return x;
    if (x < -88.0f) x = -88.0f;
    if (x >  88.37625f) x = 88.37625f;
    const float ln2_inv = 1.44269504088896341f;
    const float ln2_hi  = 0.693359375f;
    const float ln2_lo  = -2.12194440e-4f;
    float nf = floorf(x * ln2_inv + 0.5f);
    int32_t ni = (int32_t)nf;
    if (ni < -127) { ni = -127; nf = -127.0f; }
    if (ni >  127) { ni =  127; nf =  127.0f; }
    float r = (x - nf * ln2_hi) - nf * ln2_lo;
    float p = 1.9875691500e-4f;
    p = fmaf(p, r, 1.3981999507e-3f);
    p = fmaf(p, r, 8.3334519073e-3f);
    p = fmaf(p, r, 4.1665795894e-2f);
    p = fmaf(p, r, 1.6666665459e-1f);
    p = fmaf(p, r, 5.0000001201e-1f);
    p = fmaf(p, r, 1.0f);
    p = fmaf(p, r, 1.0f);
    uint32_t bits = (uint32_t)(ni + 127) << 23;
    float pow2n = 0.0f;
    memcpy(&pow2n, &bits, sizeof(pow2n));
    return p * pow2n;
}

static inline float tripi_sigmoid_f32(float x) {
    return 1.0f / (1.0f + tripi_fast_exp_f32(-x));
}

static inline float tripi_silu_f32(float x) {
    return x / (1.0f + tripi_fast_exp_f32(-x));
}

/* ============================================================================
 * 2. RMSNorm (FP32 and BF16 weights, out-of-place & in-place)
 * ============================================================================ */

static inline float tripi_sum_sq_f32(const float *x, size_t n) {
    if (!x || n == 0u) return 0.0f;
    size_t i = 0u;
    float ss = 0.0f;
#if TRIPI_MATH_HAS_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; i + 8u <= n; i += 8u) {
        float32x4_t a = vld1q_f32(x + i);
        float32x4_t b = vld1q_f32(x + i + 4u);
        acc0 = vfmaq_f32(acc0, a, a);
        acc1 = vfmaq_f32(acc1, b, b);
    }
    for (; i + 4u <= n; i += 4u) {
        float32x4_t a = vld1q_f32(x + i);
        acc0 = vfmaq_f32(acc0, a, a);
    }
    ss = vaddvq_f32(vaddq_f32(acc0, acc1));
#endif
    for (; i < n; i++) {
        ss += x[i] * x[i];
    }
    return ss;
}

/* RMSNorm: out[i] = x[i] * rsqrt(mean(x^2) + eps) * (w ? w[i] : 1.0f).
 * Safe when out == x (in-place) and for arbitrary n (including non-multiples of 4/8). */
static inline void tripi_rmsnorm_f32(float *out, const float *x, const float *w,
                                     size_t n, float eps) {
    if (!out || !x || n == 0u) return;
    float ss = tripi_sum_sq_f32(x, n);
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    size_t i = 0u;
    if (w) {
#if TRIPI_MATH_HAS_NEON
        float32x4_t vinv = vdupq_n_f32(inv);
        for (; i + 8u <= n; i += 8u) {
            float32x4_t a = vmulq_f32(vld1q_f32(x + i),      vinv);
            float32x4_t b = vmulq_f32(vld1q_f32(x + i + 4u), vinv);
            vst1q_f32(out + i,      vmulq_f32(a, vld1q_f32(w + i)));
            vst1q_f32(out + i + 4u, vmulq_f32(b, vld1q_f32(w + i + 4u)));
        }
        for (; i + 4u <= n; i += 4u) {
            vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i)));
        }
#endif
        for (; i < n; i++) {
            out[i] = (x[i] * inv) * w[i];
        }
    } else {
#if TRIPI_MATH_HAS_NEON
        float32x4_t vinv = vdupq_n_f32(inv);
        for (; i + 8u <= n; i += 8u) {
            vst1q_f32(out + i,      vmulq_f32(vld1q_f32(x + i),      vinv));
            vst1q_f32(out + i + 4u, vmulq_f32(vld1q_f32(x + i + 4u), vinv));
        }
        for (; i + 4u <= n; i += 4u) {
            vst1q_f32(out + i, vmulq_f32(vld1q_f32(x + i), vinv));
        }
#endif
        for (; i < n; i++) {
            out[i] = x[i] * inv;
        }
    }
}

static inline void tripi_rmsnorm_f32_inplace(float *x, const float *w,
                                             size_t n, float eps) {
    tripi_rmsnorm_f32(x, x, w, n, eps);
}

static inline float tripi_bf16_bits_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* RMSNorm with BF16 weights (w_bf16 may be NULL). Safe when out == x. */
static inline void tripi_rmsnorm_f32_bf16w(float *out, const float *x,
                                           const uint16_t *w_bf16,
                                           size_t n, float eps) {
    if (!out || !x || n == 0u) return;
    if (!w_bf16) {
        tripi_rmsnorm_f32(out, x, NULL, n, eps);
        return;
    }
    float ss = tripi_sum_sq_f32(x, n);
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    size_t i = 0u;
#if TRIPI_MATH_HAS_NEON
    float32x4_t vinv = vdupq_n_f32(inv);
    for (; i + 4u <= n; i += 4u) {
        uint16x4_t wb = vld1_u16(w_bf16 + i);
        uint32x4_t wu = vshll_n_u16(wb, 16);
        float32x4_t wf = vreinterpretq_f32_u32(wu);
        vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), wf));
    }
#endif
    for (; i < n; i++) {
        out[i] = (x[i] * inv) * tripi_bf16_bits_to_f32(w_bf16[i]);
    }
}

/* ============================================================================
 * 3. Rotary Position Embeddings (NeoX / rotate-half & Interleaved)
 * ============================================================================ */

typedef enum {
    TRIPI_ROPE_INTERLEAVED = 0, /* (v[2i], v[2i+1]) pairs (Llama/NORM style) */
    TRIPI_ROPE_NEOX        = 1, /* (v[i], v[i + rot_dim/2]) halves (GPT-NeoX/Qwen/HF style) */
} TriPiRopeLayout;

/* Apply NeoX (rotate-half) RoPE in-place to a single head vector v[0..rot_dim).
 * cos_row and sin_row must hold at least rot_dim/2 elements. */
static inline void tripi_rope_neox_head_f32(float *v, const float *cos_row,
                                            const float *sin_row, size_t rot_dim) {
    if (!v || !cos_row || !sin_row || rot_dim < 2u) return;
    const size_t half = rot_dim / 2u;
    size_t i = 0u;
#if TRIPI_MATH_HAS_NEON
    for (; i + 4u <= half; i += 4u) {
        float32x4_t x0 = vld1q_f32(v + i);
        float32x4_t x1 = vld1q_f32(v + i + half);
        float32x4_t c  = vld1q_f32(cos_row + i);
        float32x4_t s  = vld1q_f32(sin_row + i);
        vst1q_f32(v + i,        vfmsq_f32(vmulq_f32(x0, c), x1, s));
        vst1q_f32(v + i + half, vfmaq_f32(vmulq_f32(x1, c), x0, s));
    }
#endif
    for (; i < half; i++) {
        float x0 = v[i];
        float x1 = v[i + half];
        float c  = cos_row[i];
        float s  = sin_row[i];
        v[i]        = x0 * c - x1 * s;
        v[i + half] = x1 * c + x0 * s;
    }
}

/* Apply Interleaved (even/odd pair) RoPE in-place to a single head vector v[0..rot_dim).
 * cos_row and sin_row must hold at least rot_dim/2 elements. */
static inline void tripi_rope_interleaved_head_f32(float *v, const float *cos_row,
                                                   const float *sin_row, size_t rot_dim) {
    if (!v || !cos_row || !sin_row || rot_dim < 2u) return;
    const size_t half = rot_dim / 2u;
    size_t i = 0u;
#if TRIPI_MATH_HAS_NEON
    for (; i + 4u <= half; i += 4u) {
        float32x4x2_t pair = vld2q_f32(v + 2u * i);
        float32x4_t c = vld1q_f32(cos_row + i);
        float32x4_t s = vld1q_f32(sin_row + i);
        float32x4x2_t out;
        out.val[0] = vfmsq_f32(vmulq_f32(pair.val[0], c), pair.val[1], s);
        out.val[1] = vfmaq_f32(vmulq_f32(pair.val[1], c), pair.val[0], s);
        vst2q_f32(v + 2u * i, out);
    }
#endif
    for (; i < half; i++) {
        float x0 = v[2u * i];
        float x1 = v[2u * i + 1u];
        float c  = cos_row[i];
        float s  = sin_row[i];
        v[2u * i]      = x0 * c - x1 * s;
        v[2u * i + 1u] = x0 * s + x1 * c;
    }
}

/* Apply RoPE in-place across n_heads vectors separated by head_stride floats,
 * rotating the leading rot_dim elements of each head using cos_row/sin_row [rot_dim/2]. */
static inline void tripi_rope_f32(float *vec, size_t n_heads, size_t head_stride,
                                  size_t rot_dim, const float *cos_row, const float *sin_row,
                                  TriPiRopeLayout layout) {
    if (!vec || !cos_row || !sin_row || n_heads == 0u || rot_dim < 2u) return;
    if (layout == TRIPI_ROPE_INTERLEAVED) {
        for (size_t h = 0u; h < n_heads; h++) {
            tripi_rope_interleaved_head_f32(vec + h * head_stride, cos_row, sin_row, rot_dim);
        }
    } else {
        for (size_t h = 0u; h < n_heads; h++) {
            tripi_rope_neox_head_f32(vec + h * head_stride, cos_row, sin_row, rot_dim);
        }
    }
}

/* Precompute standard RoPE cos/sin tables [max_pos, rot_dim/2] in FP64 phase precision. */
static inline void tripi_rope_precompute_f32(float *cos_tbl, float *sin_tbl,
                                             size_t max_pos, size_t rot_dim, double theta) {
    if (!cos_tbl || !sin_tbl || max_pos == 0u || rot_dim < 2u) return;
    const size_t half = rot_dim / 2u;
    for (size_t i = 0u; i < half; i++) {
        double inv_freq = 1.0 / pow(theta, (double)(2u * i) / (double)rot_dim);
        for (size_t p = 0u; p < max_pos; p++) {
            double ang = (double)p * inv_freq;
            cos_tbl[p * half + i] = (float)cos(ang);
            sin_tbl[p * half + i] = (float)sin(ang);
        }
    }
}

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_MATH_NEON_H */
