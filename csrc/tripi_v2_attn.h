#ifndef TRIPI_V2_ATTN_H
#define TRIPI_V2_ATTN_H

#include <arm_neon.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "tripi_v2_internal.h"

static inline float32x4_t v2_fast_exp_f32x4(float32x4_t x) {
    x = vmaxq_f32(x, vdupq_n_f32(-88.0f));
    x = vminq_f32(x, vdupq_n_f32(88.0f));
    const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
    float32x4_t fx = vrndaq_f32(vmulq_f32(x, log2e));
    float32x4_t r  = vfmsq_f32(vfmsq_f32(x, fx, ln2_hi), fx, ln2_lo);
    // Degree-5 minimax polynomial for exp(r), r in [-ln2/2, ln2/2]
    float32x4_t p = vdupq_n_f32(1.3888889e-3f);
    p = vfmaq_f32(vdupq_n_f32(8.3333333e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1666667e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666667e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000000e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0000000e+0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0000000e+0f), p, r);
    int32x4_t emm = vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127));
    float32x4_t pow2n = vreinterpretq_f32_s32(vshlq_n_s32(emm, 23));
    return vmulq_f32(p, pow2n);
}

static inline void v2_rmsnorm(const float *x, const float *w, int H, float eps, float *out) {
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    for (int i = 0; i < H; i += 8) {
        float32x4_t a = vld1q_f32(x + i);
        float32x4_t b = vld1q_f32(x + i + 4);
        acc0 = vfmaq_f32(acc0, a, a);
        acc1 = vfmaq_f32(acc1, b, b);
    }
    float ss = vaddvq_f32(vaddq_f32(acc0, acc1));
    float inv = 1.0f / sqrtf(ss / (float)H + eps);
    float32x4_t vinv = vdupq_n_f32(inv);
    if (w) {
        for (int i = 0; i < H; i += 8) {
            vst1q_f32(out + i,     vmulq_f32(vmulq_f32(vld1q_f32(x + i),     vinv), vld1q_f32(w + i)));
            vst1q_f32(out + i + 4, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv), vld1q_f32(w + i + 4)));
        }
    } else {
        for (int i = 0; i < H; i += 8) {
            vst1q_f32(out + i,     vmulq_f32(vld1q_f32(x + i),     vinv));
            vst1q_f32(out + i + 4, vmulq_f32(vld1q_f32(x + i + 4), vinv));
        }
    }
}

static inline void v2_rope_apply(float *x, int n_heads, int HD, int pos, int rope_type, const float *cos_tab, const float *sin_tab) {
    const int half = HD / 2;
    const float *cs = cos_tab + (size_t)pos * half;
    const float *sn = sin_tab + (size_t)pos * half;
    if (rope_type == 0) {
        // NORM (interleaved consecutive pairs: ERNIE-4.5, Llama) - NEON vld2q/vst2q vectorized!
        for (int h = 0; h < n_heads; h++) {
            float *xh = x + (size_t)h * HD;
            int i = 0;
            for (; i + 4 <= half; i += 4) {
                float32x4x2_t xp = vld2q_f32(xh + 2 * i);
                float32x4_t c = vld1q_f32(cs + i);
                float32x4_t s = vld1q_f32(sn + i);
                float32x4x2_t res;
                res.val[0] = vfmsq_f32(vmulq_f32(xp.val[0], c), xp.val[1], s);
                res.val[1] = vfmaq_f32(vmulq_f32(xp.val[1], c), xp.val[0], s);
                vst2q_f32(xh + 2 * i, res);
            }
            for (; i < half; i++) {
                float x0 = xh[2 * i], x1 = xh[2 * i + 1];
                float c = cs[i], s = sn[i];
                xh[2 * i]     = x0 * c - x1 * s;
                xh[2 * i + 1] = x0 * s + x1 * c;
            }
        }
    } else {
        // NEOX (split-half: Qwen3, SmallThinker)
        for (int h = 0; h < n_heads; h++) {
            float *xh = x + (size_t)h * HD;
            for (int i = 0; i < half; i += 4) {
                float32x4_t x0 = vld1q_f32(xh + i);
                float32x4_t x1 = vld1q_f32(xh + half + i);
                float32x4_t c  = vld1q_f32(cs + i);
                float32x4_t s  = vld1q_f32(sn + i);
                vst1q_f32(xh + i,        vfmsq_f32(vmulq_f32(x0, c), x1, s));
                vst1q_f32(xh + half + i, vfmaq_f32(vmulq_f32(x1, c), x0, s));
            }
        }
    }
}

static inline void v2_rope_apply_partial(float *x, int n_heads, int HD, int rot_dim, int pos, int rope_type, const float *cos_tab, const float *sin_tab) {
    if (rot_dim <= 0 || rot_dim >= HD) {
        v2_rope_apply(x, n_heads, HD, pos, rope_type, cos_tab, sin_tab);
        return;
    }
    const int half = rot_dim / 2;
    const float *cs = cos_tab + (size_t)pos * half;
    const float *sn = sin_tab + (size_t)pos * half;
    if (rope_type == 0) {
        for (int h = 0; h < n_heads; h++) {
            float *xh = x + (size_t)h * HD;
            for (int i = 0; i < half; i++) {
                float x0 = xh[2 * i], x1 = xh[2 * i + 1];
                float c = cs[i], s = sn[i];
                xh[2 * i]     = x0 * c - x1 * s;
                xh[2 * i + 1] = x0 * s + x1 * c;
            }
        }
    } else {
        for (int h = 0; h < n_heads; h++) {
            float *xh = x + (size_t)h * HD;
            for (int i = 0; i < half; i += 4) {
                float32x4_t x0 = vld1q_f32(xh + i);
                float32x4_t x1 = vld1q_f32(xh + half + i);
                float32x4_t c  = vld1q_f32(cs + i);
                float32x4_t s  = vld1q_f32(sn + i);
                vst1q_f32(xh + i,        vfmsq_f32(vmulq_f32(x0, c), x1, s));
                vst1q_f32(xh + half + i, vfmaq_f32(vmulq_f32(x1, c), x0, s));
            }
        }
    }
}

static inline void v2_build_rope_table_ex(int tmax, int HD, float theta, const float *freq_factors, float *cos_tab, float *sin_tab) {
    const int half = HD / 2;
    double inv[256];
    for (int i = 0; i < half; i++) {
        double f = pow((double)theta, -2.0 * (double)i / (double)HD);
        if (freq_factors) {
            float ff = freq_factors[i];
            f = (ff > 1e10f || ff <= 0.0f) ? 0.0 : (f / (double)ff);
        }
        inv[i] = f;
    }
    for (int p = 0; p < tmax; p++) {
        float *cs = cos_tab + (size_t)p * half;
        float *sn = sin_tab + (size_t)p * half;
        for (int i = 0; i < half; i++) {
            double ang = (double)p * inv[i];
            cs[i] = (float)cos(ang);
            sn[i] = (float)sin(ang);
        }
    }
}

static inline void v2_build_rope_table(int tmax, int HD, float theta, float *cos_tab, float *sin_tab) {
    v2_build_rope_table_ex(tmax, HD, theta, NULL, cos_tab, sin_tab);
}

static inline void v2_f32_to_f16_vec(const float * restrict src, __fp16 * restrict dst, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        float16x4_t a = vcvt_f16_f32(vld1q_f32(src + i));
        float16x4_t b = vcvt_f16_f32(vld1q_f32(src + i + 4));
        vst1q_f16(dst + i, vcombine_f16(a, b));
    }
    for (; i < n; i++) dst[i] = (__fp16)src[i];
}

static inline float v2_dot_f32_f16(const float * restrict q, const __fp16 * restrict k, int HD) {
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    for (int d = 0; d < HD; d += 8) {
        float16x8_t kh = vld1q_f16(k + d);
        acc0 = vfmaq_f32(acc0, vld1q_f32(q + d),     vcvt_f32_f16(vget_low_f16(kh)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(q + d + 4), vcvt_f32_f16(vget_high_f16(kh)));
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
}

static inline void v2_axpy_f32_f16(float * restrict o, const __fp16 * restrict v, float w, int HD) {
    float32x4_t vw = vdupq_n_f32(w);
    for (int d = 0; d < HD; d += 8) {
        float16x8_t vh = vld1q_f16(v + d);
        vst1q_f32(o + d,     vfmaq_f32(vld1q_f32(o + d),     vcvt_f32_f16(vget_low_f16(vh)),  vw));
        vst1q_f32(o + d + 4, vfmaq_f32(vld1q_f32(o + d + 4), vcvt_f32_f16(vget_high_f16(vh)), vw));
    }
}

static inline size_t v2_kv_head_bytes(int HD, int kv_type) {
    return (kv_type == 1) ? ((size_t)(HD / 32) * 34u) : ((size_t)HD * sizeof(__fp16));
}

static inline size_t v2_kv_row_bytes(int NKV, int HD, int kv_type) {
    return (size_t)NKV * v2_kv_head_bytes(HD, kv_type);
}

static inline int v2_kv_phys_pos(int logical_pos, int ring_cap, int ring_sinks) {
    if (ring_cap <= 0 || logical_pos < ring_sinks) return logical_pos;
    const int ring_len = ring_cap - ring_sinks;
    if (ring_len <= 0) return logical_pos;
    return ring_sinks + ((logical_pos - ring_sinks) % ring_len);
}

static inline void v2_kv_quant_head_q8_0(const float *src, int HD, uint8_t *dst) {
    const int nb = HD / 32;
    for (int b = 0; b < nb; b++) {
        const float *x = src + (size_t)b * 32u;
        float32x4_t vmax = vdupq_n_f32(0.0f);
        for (int i = 0; i < 32; i += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(x + i)));
        float amax = vmaxvq_f32(vmax);
        float d = amax / 127.0f;
        float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        __fp16 dh = (__fp16)d;
        memcpy(dst, &dh, 2);
        int8_t *qs = (int8_t *)(dst + 2);
        for (int i = 0; i < 32; i++) {
            int v = (int)lrintf(x[i] * id);
            if (v > 127) v = 127;
            else if (v < -127) v = -127;
            qs[i] = (int8_t)v;
        }
        dst += 34u;
    }
}

static inline void v2_kv_dequant_head_q8_0(const uint8_t *src, int HD, float *dst) {
    const int nb = HD / 32;
    for (int b = 0; b < nb; b++) {
        __fp16 dh;
        memcpy(&dh, src, 2);
        float32x4_t vd = vdupq_n_f32((float)dh);
        const int8_t *qs = (const int8_t *)(src + 2);
        float *o = dst + (size_t)b * 32u;
        for (int i = 0; i < 32; i += 8) {
            int16x8_t q16 = vmovl_s8(vld1_s8(qs + i));
            vst1q_f32(o + i,     vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16))),  vd));
            vst1q_f32(o + i + 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16))), vd));
        }
        src += 34u;
    }
}

static inline float v2_dot_f32_q8_0(const float *q, const uint8_t *k_head, int HD) {
    const int nb = HD / 32;
    float total = 0.0f;
    for (int b = 0; b < nb; b++) {
        __fp16 dh;
        memcpy(&dh, k_head, 2);
        const int8_t *qs = (const int8_t *)(k_head + 2);
        const float *qb = q + (size_t)b * 32u;
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
        for (int i = 0; i < 32; i += 8) {
            int16x8_t q16 = vmovl_s8(vld1_s8(qs + i));
            s0 = vfmaq_f32(s0, vld1q_f32(qb + i),     vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16))));
            s1 = vfmaq_f32(s1, vld1q_f32(qb + i + 4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16))));
        }
        total += (float)dh * vaddvq_f32(vaddq_f32(s0, s1));
        k_head += 34u;
    }
    return total;
}

static inline void v2_axpy_f32_q8_0(float *o, const uint8_t *v_head, float w, int HD) {
    const int nb = HD / 32;
    for (int b = 0; b < nb; b++) {
        __fp16 dh;
        memcpy(&dh, v_head, 2);
        float32x4_t vwd = vdupq_n_f32(w * (float)dh);
        const int8_t *qs = (const int8_t *)(v_head + 2);
        float *ob = o + (size_t)b * 32u;
        for (int i = 0; i < 32; i += 8) {
            int16x8_t q16 = vmovl_s8(vld1_s8(qs + i));
            vst1q_f32(ob + i,     vfmaq_f32(vld1q_f32(ob + i),     vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16))),  vwd));
            vst1q_f32(ob + i + 4, vfmaq_f32(vld1q_f32(ob + i + 4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16))), vwd));
        }
        v_head += 34u;
    }
}

/* F22: Grouped GQA KV-reuse helpers (unpack each K/V row ONCE across G=2/4/8 query heads,
 * preserving exact Q8_0 dh * sum(q * float(qs)) and fma(float(qs), w * dh, o) arithmetic!) */
static inline void v2_dot2_f32_q8_0(
    const float * restrict q0, const float * restrict q1,
    const uint8_t * restrict k_head, int HD, float out[2]
) {
    const int nb = HD / 32;
    float t0 = 0.0f, t1 = 0.0f;
    for (int b = 0; b < nb; b++) {
        __fp16 dh;
        memcpy(&dh, k_head, 2);
        const float d = (float)dh;
        const int8_t *qs = (const int8_t *)(k_head + 2);
        const size_t bo = (size_t)b * 32u;
        float32x4_t s00 = vdupq_n_f32(0.0f), s01 = vdupq_n_f32(0.0f);
        float32x4_t s10 = vdupq_n_f32(0.0f), s11 = vdupq_n_f32(0.0f);
        for (int i = 0; i < 32; i += 8) {
            int16x8_t q16 = vmovl_s8(vld1_s8(qs + i));
            float32x4_t k0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
            float32x4_t k1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
            s00 = vfmaq_f32(s00, vld1q_f32(q0 + bo + i), k0); s01 = vfmaq_f32(s01, vld1q_f32(q0 + bo + i + 4), k1);
            s10 = vfmaq_f32(s10, vld1q_f32(q1 + bo + i), k0); s11 = vfmaq_f32(s11, vld1q_f32(q1 + bo + i + 4), k1);
        }
        t0 += d * vaddvq_f32(vaddq_f32(s00, s01));
        t1 += d * vaddvq_f32(vaddq_f32(s10, s11));
        k_head += 34u;
    }
    out[0] = t0; out[1] = t1;
}

static inline void v2_dot4_f32_q8_0(
    const float * restrict q0, const float * restrict q1,
    const float * restrict q2, const float * restrict q3,
    const uint8_t * restrict k_head, int HD, float out[4]
) {
    const int nb = HD / 32;
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    for (int b = 0; b < nb; b++) {
        __fp16 dh;
        memcpy(&dh, k_head, 2);
        const float d = (float)dh;
        const int8_t *qs = (const int8_t *)(k_head + 2);
        const size_t bo = (size_t)b * 32u;
        float32x4_t s00 = vdupq_n_f32(0.0f), s01 = vdupq_n_f32(0.0f);
        float32x4_t s10 = vdupq_n_f32(0.0f), s11 = vdupq_n_f32(0.0f);
        float32x4_t s20 = vdupq_n_f32(0.0f), s21 = vdupq_n_f32(0.0f);
        float32x4_t s30 = vdupq_n_f32(0.0f), s31 = vdupq_n_f32(0.0f);
        for (int i = 0; i < 32; i += 8) {
            int16x8_t q16 = vmovl_s8(vld1_s8(qs + i));
            float32x4_t k0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
            float32x4_t k1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
            s00 = vfmaq_f32(s00, vld1q_f32(q0 + bo + i), k0); s01 = vfmaq_f32(s01, vld1q_f32(q0 + bo + i + 4), k1);
            s10 = vfmaq_f32(s10, vld1q_f32(q1 + bo + i), k0); s11 = vfmaq_f32(s11, vld1q_f32(q1 + bo + i + 4), k1);
            s20 = vfmaq_f32(s20, vld1q_f32(q2 + bo + i), k0); s21 = vfmaq_f32(s21, vld1q_f32(q2 + bo + i + 4), k1);
            s30 = vfmaq_f32(s30, vld1q_f32(q3 + bo + i), k0); s31 = vfmaq_f32(s31, vld1q_f32(q3 + bo + i + 4), k1);
        }
        t0 += d * vaddvq_f32(vaddq_f32(s00, s01));
        t1 += d * vaddvq_f32(vaddq_f32(s10, s11));
        t2 += d * vaddvq_f32(vaddq_f32(s20, s21));
        t3 += d * vaddvq_f32(vaddq_f32(s30, s31));
        k_head += 34u;
    }
    out[0] = t0; out[1] = t1; out[2] = t2; out[3] = t3;
}

static inline void v2_dot8_f32_q8_0(
    const float * const qs_ptrs[8], const uint8_t * restrict k_head, int HD, float out[8]
) {
    const int nb = HD / 32;
    float t[8] = {0};
    for (int b = 0; b < nb; b++) {
        __fp16 dh;
        memcpy(&dh, k_head, 2);
        const float d = (float)dh;
        const int8_t *qs = (const int8_t *)(k_head + 2);
        const size_t bo = (size_t)b * 32u;
        float k32[32] __attribute__((aligned(64)));
        for (int i = 0; i < 32; i += 8) {
            int16x8_t q16 = vmovl_s8(vld1_s8(qs + i));
            vst1q_f32(k32 + i,     vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16))));
            vst1q_f32(k32 + i + 4, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16))));
        }
        for (int g = 0; g < 8; g += 4) {
            const float *q0 = qs_ptrs[g + 0] + bo, *q1 = qs_ptrs[g + 1] + bo;
            const float *q2 = qs_ptrs[g + 2] + bo, *q3 = qs_ptrs[g + 3] + bo;
            float32x4_t s00 = vdupq_n_f32(0.0f), s01 = vdupq_n_f32(0.0f);
            float32x4_t s10 = vdupq_n_f32(0.0f), s11 = vdupq_n_f32(0.0f);
            float32x4_t s20 = vdupq_n_f32(0.0f), s21 = vdupq_n_f32(0.0f);
            float32x4_t s30 = vdupq_n_f32(0.0f), s31 = vdupq_n_f32(0.0f);
            for (int i = 0; i < 32; i += 8) {
                float32x4_t k0 = vld1q_f32(k32 + i);
                float32x4_t k1 = vld1q_f32(k32 + i + 4);
                s00 = vfmaq_f32(s00, vld1q_f32(q0 + i), k0); s01 = vfmaq_f32(s01, vld1q_f32(q0 + i + 4), k1);
                s10 = vfmaq_f32(s10, vld1q_f32(q1 + i), k0); s11 = vfmaq_f32(s11, vld1q_f32(q1 + i + 4), k1);
                s20 = vfmaq_f32(s20, vld1q_f32(q2 + i), k0); s21 = vfmaq_f32(s21, vld1q_f32(q2 + i + 4), k1);
                s30 = vfmaq_f32(s30, vld1q_f32(q3 + i), k0); s31 = vfmaq_f32(s31, vld1q_f32(q3 + i + 4), k1);
            }
            t[g + 0] += d * vaddvq_f32(vaddq_f32(s00, s01));
            t[g + 1] += d * vaddvq_f32(vaddq_f32(s10, s11));
            t[g + 2] += d * vaddvq_f32(vaddq_f32(s20, s21));
            t[g + 3] += d * vaddvq_f32(vaddq_f32(s30, s31));
        }
        k_head += 34u;
    }
    for (int g = 0; g < 8; g++) out[g] = t[g];
}

static inline void v2_axpyG_f32_q8_0(
    float * const os[8], const float ws[8], int G, const uint8_t * restrict v_head, int HD
) {
    int active[8], na = 0;
    for (int g = 0; g < G; g++) {
        if (ws[g] >= 1e-12f) active[na++] = g;
    }
    if (na == 0) return;
    if (na == 1) {
        int g = active[0];
        v2_axpy_f32_q8_0(os[g], v_head, ws[g], HD);
        return;
    }
    const int nb = HD / 32;
    for (int b = 0; b < nb; b++) {
        __fp16 dh;
        memcpy(&dh, v_head, 2);
        const float d = (float)dh;
        const int8_t *qs = (const int8_t *)(v_head + 2);
        const size_t bo = (size_t)b * 32u;
        if (na == 2) {
            float *o0 = os[active[0]] + bo, *o1 = os[active[1]] + bo;
            float32x4_t vw0 = vdupq_n_f32(ws[active[0]] * d), vw1 = vdupq_n_f32(ws[active[1]] * d);
            for (int i = 0; i < 32; i += 8) {
                int16x8_t q16 = vmovl_s8(vld1_s8(qs + i));
                float32x4_t v0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
                float32x4_t v1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
                vst1q_f32(o0 + i,     vfmaq_f32(vld1q_f32(o0 + i),     v0, vw0));
                vst1q_f32(o0 + i + 4, vfmaq_f32(vld1q_f32(o0 + i + 4), v1, vw0));
                vst1q_f32(o1 + i,     vfmaq_f32(vld1q_f32(o1 + i),     v0, vw1));
                vst1q_f32(o1 + i + 4, vfmaq_f32(vld1q_f32(o1 + i + 4), v1, vw1));
            }
        } else {
            float v32[32] __attribute__((aligned(64)));
            for (int i = 0; i < 32; i += 8) {
                int16x8_t q16 = vmovl_s8(vld1_s8(qs + i));
                vst1q_f32(v32 + i,     vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16))));
                vst1q_f32(v32 + i + 4, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16))));
            }
            for (int k = 0; k < na; k++) {
                float *ob = os[active[k]] + bo;
                float32x4_t vwd = vdupq_n_f32(ws[active[k]] * d);
                for (int i = 0; i < 32; i += 8) {
                    vst1q_f32(ob + i,     vfmaq_f32(vld1q_f32(ob + i),     vld1q_f32(v32 + i),     vwd));
                    vst1q_f32(ob + i + 4, vfmaq_f32(vld1q_f32(ob + i + 4), vld1q_f32(v32 + i + 4), vwd));
                }
            }
        }
        v_head += 34u;
    }
}

static inline void v2_dotG_f32_f16(
    const float * const qs_ptrs[8], int G, const __fp16 * restrict k, int HD, float out[8]
) {
    if (G == 2) {
        const float *q0 = qs_ptrs[0], *q1 = qs_ptrs[1];
        float32x4_t a00 = vdupq_n_f32(0.0f), a01 = vdupq_n_f32(0.0f);
        float32x4_t a10 = vdupq_n_f32(0.0f), a11 = vdupq_n_f32(0.0f);
        for (int d = 0; d < HD; d += 8) {
            float16x8_t kh = vld1q_f16(k + d);
            float32x4_t k0 = vcvt_f32_f16(vget_low_f16(kh));
            float32x4_t k1 = vcvt_f32_f16(vget_high_f16(kh));
            a00 = vfmaq_f32(a00, vld1q_f32(q0 + d), k0); a01 = vfmaq_f32(a01, vld1q_f32(q0 + d + 4), k1);
            a10 = vfmaq_f32(a10, vld1q_f32(q1 + d), k0); a11 = vfmaq_f32(a11, vld1q_f32(q1 + d + 4), k1);
        }
        out[0] = vaddvq_f32(vaddq_f32(a00, a01));
        out[1] = vaddvq_f32(vaddq_f32(a10, a11));
        return;
    }
    if (G == 4) {
        const float *q0 = qs_ptrs[0], *q1 = qs_ptrs[1], *q2 = qs_ptrs[2], *q3 = qs_ptrs[3];
        float32x4_t a00 = vdupq_n_f32(0.0f), a01 = vdupq_n_f32(0.0f);
        float32x4_t a10 = vdupq_n_f32(0.0f), a11 = vdupq_n_f32(0.0f);
        float32x4_t a20 = vdupq_n_f32(0.0f), a21 = vdupq_n_f32(0.0f);
        float32x4_t a30 = vdupq_n_f32(0.0f), a31 = vdupq_n_f32(0.0f);
        for (int d = 0; d < HD; d += 8) {
            float16x8_t kh = vld1q_f16(k + d);
            float32x4_t k0 = vcvt_f32_f16(vget_low_f16(kh));
            float32x4_t k1 = vcvt_f32_f16(vget_high_f16(kh));
            a00 = vfmaq_f32(a00, vld1q_f32(q0 + d), k0); a01 = vfmaq_f32(a01, vld1q_f32(q0 + d + 4), k1);
            a10 = vfmaq_f32(a10, vld1q_f32(q1 + d), k0); a11 = vfmaq_f32(a11, vld1q_f32(q1 + d + 4), k1);
            a20 = vfmaq_f32(a20, vld1q_f32(q2 + d), k0); a21 = vfmaq_f32(a21, vld1q_f32(q2 + d + 4), k1);
            a30 = vfmaq_f32(a30, vld1q_f32(q3 + d), k0); a31 = vfmaq_f32(a31, vld1q_f32(q3 + d + 4), k1);
        }
        out[0] = vaddvq_f32(vaddq_f32(a00, a01));
        out[1] = vaddvq_f32(vaddq_f32(a10, a11));
        out[2] = vaddvq_f32(vaddq_f32(a20, a21));
        out[3] = vaddvq_f32(vaddq_f32(a30, a31));
        return;
    }
    float kf[512] __attribute__((aligned(64)));
    for (int d = 0; d < HD; d += 8) {
        float16x8_t kh = vld1q_f16(k + d);
        vst1q_f32(kf + d,     vcvt_f32_f16(vget_low_f16(kh)));
        vst1q_f32(kf + d + 4, vcvt_f32_f16(vget_high_f16(kh)));
    }
    for (int g = 0; g < G; g += 4) {
        const float *q0 = qs_ptrs[g + 0], *q1 = qs_ptrs[g + 1], *q2 = qs_ptrs[g + 2], *q3 = qs_ptrs[g + 3];
        float32x4_t a00 = vdupq_n_f32(0.0f), a01 = vdupq_n_f32(0.0f);
        float32x4_t a10 = vdupq_n_f32(0.0f), a11 = vdupq_n_f32(0.0f);
        float32x4_t a20 = vdupq_n_f32(0.0f), a21 = vdupq_n_f32(0.0f);
        float32x4_t a30 = vdupq_n_f32(0.0f), a31 = vdupq_n_f32(0.0f);
        for (int d = 0; d < HD; d += 8) {
            float32x4_t k0 = vld1q_f32(kf + d);
            float32x4_t k1 = vld1q_f32(kf + d + 4);
            a00 = vfmaq_f32(a00, vld1q_f32(q0 + d), k0); a01 = vfmaq_f32(a01, vld1q_f32(q0 + d + 4), k1);
            a10 = vfmaq_f32(a10, vld1q_f32(q1 + d), k0); a11 = vfmaq_f32(a11, vld1q_f32(q1 + d + 4), k1);
            a20 = vfmaq_f32(a20, vld1q_f32(q2 + d), k0); a21 = vfmaq_f32(a21, vld1q_f32(q2 + d + 4), k1);
            a30 = vfmaq_f32(a30, vld1q_f32(q3 + d), k0); a31 = vfmaq_f32(a31, vld1q_f32(q3 + d + 4), k1);
        }
        out[g + 0] = vaddvq_f32(vaddq_f32(a00, a01));
        out[g + 1] = vaddvq_f32(vaddq_f32(a10, a11));
        out[g + 2] = vaddvq_f32(vaddq_f32(a20, a21));
        out[g + 3] = vaddvq_f32(vaddq_f32(a30, a31));
    }
}

static inline void v2_axpyG_f32_f16(
    float * const os[8], const float ws[8], int G, const __fp16 * restrict v, int HD
) {
    int active[8], na = 0;
    for (int g = 0; g < G; g++) {
        if (ws[g] >= 1e-12f) active[na++] = g;
    }
    if (na == 0) return;
    if (na == 1) {
        v2_axpy_f32_f16(os[active[0]], v, ws[active[0]], HD);
        return;
    }
    float vf[512] __attribute__((aligned(64)));
    for (int d = 0; d < HD; d += 8) {
        float16x8_t vh = vld1q_f16(v + d);
        vst1q_f32(vf + d,     vcvt_f32_f16(vget_low_f16(vh)));
        vst1q_f32(vf + d + 4, vcvt_f32_f16(vget_high_f16(vh)));
    }
    for (int k = 0; k < na; k++) {
        float *ob = os[active[k]];
        float32x4_t vw = vdupq_n_f32(ws[active[k]]);
        for (int d = 0; d < HD; d += 8) {
            vst1q_f32(ob + d,     vfmaq_f32(vld1q_f32(ob + d),     vld1q_f32(vf + d),     vw));
            vst1q_f32(ob + d + 4, vfmaq_f32(vld1q_f32(ob + d + 4), vld1q_f32(vf + d + 4), vw));
        }
    }
}

static inline void v2_kv_store_row(
    uint8_t *k_base, uint8_t *v_base, int phys_pos,
    const float *kt, const float *vt, int NKV, int HD, int kv_type
) {
    if (kv_type == 0) {
        const size_t kv_dim = (size_t)NKV * HD;
        v2_f32_to_f16_vec(kt, (__fp16 *)k_base + (size_t)phys_pos * kv_dim, (int)kv_dim);
        v2_f32_to_f16_vec(vt, (__fp16 *)v_base + (size_t)phys_pos * kv_dim, (int)kv_dim);
    } else {
        const size_t hb = (size_t)(HD / 32) * 34u;
        const size_t rb = (size_t)NKV * hb;
        uint8_t *kd = k_base + (size_t)phys_pos * rb;
        uint8_t *vd = v_base + (size_t)phys_pos * rb;
        for (int h = 0; h < NKV; h++) {
            v2_kv_quant_head_q8_0(kt + (size_t)h * HD, HD, kd + (size_t)h * hb);
            v2_kv_quant_head_q8_0(vt + (size_t)h * HD, HD, vd + (size_t)h * hb);
        }
    }
}

#define V2_ATTN_TILE 128

static inline void v2_scale_f32_vec(float *dst, float s, int n) {
    float32x4_t vs = vdupq_n_f32(s);
    int d = 0;
    for (; d + 8 <= n; d += 8) {
        vst1q_f32(dst + d,     vmulq_f32(vld1q_f32(dst + d),     vs));
        vst1q_f32(dst + d + 4, vmulq_f32(vld1q_f32(dst + d + 4), vs));
    }
    for (; d + 4 <= n; d += 4) vst1q_f32(dst + d, vmulq_f32(vld1q_f32(dst + d), vs));
    for (; d < n; d++) dst[d] *= s;
}

/* Wave 7B opt-in paged M=1 CPU decode attention over linear full F16/Q8_0 KV.
 * Attends strictly over strictly ascending full 16-token pages in
 * selected_full_pages[0..n_selected_full) plus the unconditionally dense trailing
 * partial page [(seq_len / 16) * 16 .. seq_len), where seq_len = ac->pos0 + 1.
 * Never reads padding slots >= seq_len.
 * Fails closed (returns -1 without modifying out_all) if any precondition fails. */
int v2_run_attn_m1_paged(
    const V2AttnCtx *ac,
    const uint32_t  *selected_full_pages,
    uint32_t         n_selected_full
);

#endif /* TRIPI_V2_ATTN_H */
