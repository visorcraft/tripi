// TriPi v4 Quantized KV Cache Storage & NEON Kernels (FP16, Q8_0, Q4_0 + mixed K/V)
#ifndef TRIPI_KV_INC
#define TRIPI_KV_INC

#include "tripi_kv.h"

#include <arm_neon.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static inline void *v4_kv_aligned_alloc(size_t nbytes) {
    if (nbytes == 0) nbytes = 64;
    size_t sz = (nbytes + 63u) & ~63u;
    void *p = NULL;
    if (posix_memalign(&p, 64, sz) != 0) return NULL;
    return p;
}

#ifdef TRIPI_KV_DEFINE_IMPL
size_t tripi_kv_head_bytes(uint32_t head_dim, TriPiKvFormat fmt) {
    if (head_dim == 0) return 0;
    switch (fmt) {
        case TRIPI_KV_F16:
            return (size_t)head_dim * 2u;
        case TRIPI_KV_Q8_0:
            if ((head_dim % 32u) != 0) return 0;
            return (size_t)(head_dim / 32u) * 34u;
        case TRIPI_KV_Q4_0:
            if ((head_dim % 32u) != 0) return 0;
            return (size_t)(head_dim / 32u) * 18u;
        default:
            return 0;
    }
}
#endif

static inline void v4_kv_quant_head_f16(const float *src, uint32_t hd, void *dst) {
    __fp16 *out = (__fp16 *)dst;
    uint32_t d = 0;
    for (; d + 8 <= hd; d += 8) {
        float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + d));
        float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + d + 4));
        vst1q_f16(out + d, vcombine_f16(lo, hi));
    }
    for (; d < hd; d++) out[d] = (__fp16)src[d];
}

static inline void v4_kv_dequant_head_f16(const void *src, uint32_t hd, float *dst) {
    const __fp16 *in = (const __fp16 *)src;
    uint32_t d = 0;
    for (; d + 8 <= hd; d += 8) {
        float16x8_t v = vld1q_f16(in + d);
        vst1q_f32(dst + d,     vcvt_f32_f16(vget_low_f16(v)));
        vst1q_f32(dst + d + 4, vcvt_f32_f16(vget_high_f16(v)));
    }
    for (; d < hd; d++) dst[d] = (float)in[d];
}

static inline void v4_kv_quant_head_q8_0(const float *src, uint32_t hd, void *dst) {
    uint8_t *out = (uint8_t *)dst;
    const uint32_t nb = hd / 32u;
    for (uint32_t b = 0; b < nb; b++) {
        const float *x = src + (size_t)b * 32u;
        float32x4_t vmax = vdupq_n_f32(0.0f);
        for (int i = 0; i < 32; i += 4) {
            vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(x + i)));
        }
        float amax = vmaxvq_f32(vmax);
        float d = amax / 127.0f;
        float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        __fp16 dh = (__fp16)d;
        memcpy(out, &dh, 2);
        int8_t *qs = (int8_t *)(out + 2);
        for (int i = 0; i < 32; i++) {
            int v = (int)lrintf(x[i] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            qs[i] = (int8_t)v;
        }
        out += 34u;
    }
}

static inline void v4_kv_dequant_head_q8_0(const void *src, uint32_t hd, float *dst) {
    const uint8_t *in = (const uint8_t *)src;
    const uint32_t nb = hd / 32u;
    for (uint32_t b = 0; b < nb; b++) {
        __fp16 dh;
        memcpy(&dh, in, 2);
        float32x4_t vd = vdupq_n_f32((float)dh);
        const int8_t *qs = (const int8_t *)(in + 2);
        float *o = dst + (size_t)b * 32u;
        for (int i = 0; i < 32; i += 8) {
            int8x8_t q8 = vld1_s8(qs + i);
            int16x8_t q16 = vmovl_s8(q8);
            float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
            float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
            vst1q_f32(o + i,     vmulq_f32(f0, vd));
            vst1q_f32(o + i + 4, vmulq_f32(f1, vd));
        }
        in += 34u;
    }
}

// Exact ggml Q4_0 layout: 2B fp16 scale d + 16B packed nibbles (low nibble = elem 0..15, high nibble = elem 16..31, bias -8)
static inline void v4_kv_quant_head_q4_0(const float *src, uint32_t hd, void *dst) {
    uint8_t *out = (uint8_t *)dst;
    const uint32_t nb = hd / 32u;
    for (uint32_t b = 0; b < nb; b++) {
        const float *x = src + (size_t)b * 32u;
        float amax = 0.0f;
        float vmax_signed = 0.0f;
        for (int i = 0; i < 32; i++) {
            float ax = fabsf(x[i]);
            if (ax > amax) { amax = ax; vmax_signed = x[i]; }
        }
        float d = vmax_signed / -8.0f;
        float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        __fp16 dh = (__fp16)d;
        memcpy(out, &dh, 2);
        uint8_t *qs = out + 2;
        for (int j = 0; j < 16; j++) {
            int q0 = (int)floorf(x[j]      * id + 8.5f);
            int q1 = (int)floorf(x[j + 16] * id + 8.5f);
            if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
            if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
            qs[j] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
        out += 18u;
    }
}

static inline void v4_kv_dequant_head_q4_0(const void *src, uint32_t hd, float *dst) {
    const uint8_t *in = (const uint8_t *)src;
    const uint32_t nb = hd / 32u;
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const int8x16_t bias = vdupq_n_s8(-8);
    for (uint32_t b = 0; b < nb; b++) {
        __fp16 dh;
        memcpy(&dh, in, 2);
        float32x4_t vd = vdupq_n_f32((float)dh);
        uint8x16_t raw = vld1q_u8(in + 2);
        int8x16_t lo8 = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask)), bias);
        int8x16_t hi8 = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), bias);
        float *o = dst + (size_t)b * 32u;

        int16x8_t l0 = vmovl_s8(vget_low_s8(lo8));
        int16x8_t l1 = vmovl_s8(vget_high_s8(lo8));
        int16x8_t h0 = vmovl_s8(vget_low_s8(hi8));
        int16x8_t h1 = vmovl_s8(vget_high_s8(hi8));

        vst1q_f32(o +  0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0))),  vd));
        vst1q_f32(o +  4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(l0))), vd));
        vst1q_f32(o +  8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l1))),  vd));
        vst1q_f32(o + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(l1))), vd));
        vst1q_f32(o + 16, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))),  vd));
        vst1q_f32(o + 20, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0))), vd));
        vst1q_f32(o + 24, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))),  vd));
        vst1q_f32(o + 28, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h1))), vd));
        in += 18u;
    }
}

// Register-resident NEON dot product: float32 q[hd] . kv_head(fmt) (ZERO buffer materialization!)
static inline float v4_kv_dot_f32(const float *q, const void *k_head, uint32_t hd, TriPiKvFormat fmt) {
    if (fmt == TRIPI_KV_F16) {
        const __fp16 *kh = (const __fp16 *)k_head;
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        uint32_t d = 0;
        for (; d + 8 <= hd; d += 8) {
            float16x8_t h8 = vld1q_f16(kh + d);
            a0 = vfmaq_f32(a0, vld1q_f32(q + d),     vcvt_f32_f16(vget_low_f16(h8)));
            a1 = vfmaq_f32(a1, vld1q_f32(q + d + 4), vcvt_f32_f16(vget_high_f16(h8)));
        }
        float sum = vaddvq_f32(vaddq_f32(a0, a1));
        for (; d < hd; d++) sum += q[d] * (float)kh[d];
        return sum;
    } else if (fmt == TRIPI_KV_Q8_0) {
        const uint8_t *in = (const uint8_t *)k_head;
        const uint32_t nb = hd / 32u;
        float total = 0.0f;
        for (uint32_t b = 0; b < nb; b++) {
            __fp16 dh;
            memcpy(&dh, in, 2);
            const int8_t *qs = (const int8_t *)(in + 2);
            const float *qb = q + (size_t)b * 32u;
            float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
            for (int i = 0; i < 32; i += 8) {
                int16x8_t q16 = vmovl_s8(vld1_s8(qs + i));
                s0 = vfmaq_f32(s0, vld1q_f32(qb + i),     vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16))));
                s1 = vfmaq_f32(s1, vld1q_f32(qb + i + 4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16))));
            }
            total += (float)dh * vaddvq_f32(vaddq_f32(s0, s1));
            in += 34u;
        }
        return total;
    } else { // TRIPI_KV_Q4_0
        const uint8_t *in = (const uint8_t *)k_head;
        const uint32_t nb = hd / 32u;
        const uint8x16_t mask = vdupq_n_u8(0x0F);
        const int8x16_t bias = vdupq_n_s8(-8);
        float total = 0.0f;
        for (uint32_t b = 0; b < nb; b++) {
            __fp16 dh;
            memcpy(&dh, in, 2);
            uint8x16_t raw = vld1q_u8(in + 2);
            int8x16_t lo8 = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask)), bias);
            int8x16_t hi8 = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), bias);
            const float *qb = q + (size_t)b * 32u;
            int16x8_t l0 = vmovl_s8(vget_low_s8(lo8)), l1 = vmovl_s8(vget_high_s8(lo8));
            int16x8_t h0 = vmovl_s8(vget_low_s8(hi8)), h1 = vmovl_s8(vget_high_s8(hi8));
            float32x4_t a0 = vmulq_f32(vld1q_f32(qb +  0), vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0))));
            float32x4_t a1 = vmulq_f32(vld1q_f32(qb +  4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(l0))));
            a0 = vfmaq_f32(a0, vld1q_f32(qb +  8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(l1))));
            a1 = vfmaq_f32(a1, vld1q_f32(qb + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(l1))));
            a0 = vfmaq_f32(a0, vld1q_f32(qb + 16), vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))));
            a1 = vfmaq_f32(a1, vld1q_f32(qb + 20), vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0))));
            a0 = vfmaq_f32(a0, vld1q_f32(qb + 24), vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))));
            a1 = vfmaq_f32(a1, vld1q_f32(qb + 28), vcvtq_f32_s32(vmovl_s16(vget_high_s16(h1))));
            total += (float)dh * vaddvq_f32(vaddq_f32(a0, a1));
            in += 18u;
        }
        return total;
    }
}

// Register-resident NEON weighted accumulation: o[hd] += w * v_head(fmt)
static inline void v4_kv_axpy_f32(float *o, const void *v_head, float w, uint32_t hd, TriPiKvFormat fmt) {
    if (fmt == TRIPI_KV_F16) {
        const __fp16 *vh = (const __fp16 *)v_head;
        float32x4_t vw = vdupq_n_f32(w);
        uint32_t d = 0;
        for (; d + 8 <= hd; d += 8) {
            float16x8_t h8 = vld1q_f16(vh + d);
            vst1q_f32(o + d,     vfmaq_f32(vld1q_f32(o + d),     vcvt_f32_f16(vget_low_f16(h8)),  vw));
            vst1q_f32(o + d + 4, vfmaq_f32(vld1q_f32(o + d + 4), vcvt_f32_f16(vget_high_f16(h8)), vw));
        }
        for (; d < hd; d++) o[d] += w * (float)vh[d];
    } else if (fmt == TRIPI_KV_Q8_0) {
        const uint8_t *in = (const uint8_t *)v_head;
        const uint32_t nb = hd / 32u;
        for (uint32_t b = 0; b < nb; b++) {
            __fp16 dh;
            memcpy(&dh, in, 2);
            float32x4_t vwd = vdupq_n_f32(w * (float)dh);
            const int8_t *qs = (const int8_t *)(in + 2);
            float *ob = o + (size_t)b * 32u;
            for (int i = 0; i < 32; i += 8) {
                int16x8_t q16 = vmovl_s8(vld1_s8(qs + i));
                vst1q_f32(ob + i,     vfmaq_f32(vld1q_f32(ob + i),     vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16))),  vwd));
                vst1q_f32(ob + i + 4, vfmaq_f32(vld1q_f32(ob + i + 4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16))), vwd));
            }
            in += 34u;
        }
    } else { // TRIPI_KV_Q4_0
        const uint8_t *in = (const uint8_t *)v_head;
        const uint32_t nb = hd / 32u;
        const uint8x16_t mask = vdupq_n_u8(0x0F);
        const int8x16_t bias = vdupq_n_s8(-8);
        for (uint32_t b = 0; b < nb; b++) {
            __fp16 dh;
            memcpy(&dh, in, 2);
            float32x4_t vwd = vdupq_n_f32(w * (float)dh);
            uint8x16_t raw = vld1q_u8(in + 2);
            int8x16_t lo8 = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask)), bias);
            int8x16_t hi8 = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), bias);
            float *ob = o + (size_t)b * 32u;
            int16x8_t l0 = vmovl_s8(vget_low_s8(lo8)), l1 = vmovl_s8(vget_high_s8(lo8));
            int16x8_t h0 = vmovl_s8(vget_low_s8(hi8)), h1 = vmovl_s8(vget_high_s8(hi8));
            vst1q_f32(ob +  0, vfmaq_f32(vld1q_f32(ob +  0), vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0))),  vwd));
            vst1q_f32(ob +  4, vfmaq_f32(vld1q_f32(ob +  4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(l0))), vwd));
            vst1q_f32(ob +  8, vfmaq_f32(vld1q_f32(ob +  8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(l1))),  vwd));
            vst1q_f32(ob + 12, vfmaq_f32(vld1q_f32(ob + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(l1))), vwd));
            vst1q_f32(ob + 16, vfmaq_f32(vld1q_f32(ob + 16), vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))),  vwd));
            vst1q_f32(ob + 20, vfmaq_f32(vld1q_f32(ob + 20), vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0))), vwd));
            vst1q_f32(ob + 24, vfmaq_f32(vld1q_f32(ob + 24), vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))),  vwd));
            vst1q_f32(ob + 28, vfmaq_f32(vld1q_f32(ob + 28), vcvtq_f32_s32(vmovl_s16(vget_high_s16(h1))), vwd));
            in += 18u;
        }
    }
}

#ifdef TRIPI_KV_DEFINE_IMPL
int tripi_kv_cache_init(
    TriPiKvCache *kv, uint32_t kv_heads, uint32_t head_dim,
    uint32_t capacity_tokens, TriPiKvFormat k_fmt, TriPiKvFormat v_fmt
) {
    if (!kv || kv_heads == 0 || head_dim == 0 || capacity_tokens == 0) return -1;
    size_t kh_b = tripi_kv_head_bytes(head_dim, k_fmt);
    size_t vh_b = tripi_kv_head_bytes(head_dim, v_fmt);
    if (kh_b == 0 || vh_b == 0) return -1;

    memset(kv, 0, sizeof(*kv));
    kv->k.kv_heads = kv_heads;
    kv->k.head_dim = head_dim;
    kv->k.capacity_tokens = capacity_tokens;
    kv->k.format = k_fmt;
    kv->k.head_stride = kh_b;
    kv->k.token_stride = (size_t)kv_heads * kh_b;
    kv->k.capacity_bytes = (size_t)capacity_tokens * kv->k.token_stride;
    kv->k.data = v4_kv_aligned_alloc(kv->k.capacity_bytes);

    kv->v.kv_heads = kv_heads;
    kv->v.head_dim = head_dim;
    kv->v.capacity_tokens = capacity_tokens;
    kv->v.format = v_fmt;
    kv->v.head_stride = vh_b;
    kv->v.token_stride = (size_t)kv_heads * vh_b;
    kv->v.capacity_bytes = (size_t)capacity_tokens * kv->v.token_stride;
    kv->v.data = v4_kv_aligned_alloc(kv->v.capacity_bytes);

    if (!kv->k.data || !kv->v.data) {
        tripi_kv_cache_free(kv);
        return -2;
    }
    return 0;
}

void tripi_kv_cache_free(TriPiKvCache *kv) {
    if (!kv) return;
    free(kv->k.data);
    free(kv->v.data);
    memset(kv, 0, sizeof(*kv));
}

void tripi_kv_cache_reset(TriPiKvCache *kv) {
    if (!kv) return;
    kv->position = 0;
    kv->ring_start = 0;
}

int tripi_kv_cache_copy_prefix(TriPiKvCache *dst, const TriPiKvCache *src, uint32_t n_tokens) {
    return tripi_kv_copy_prefix_rows(dst, src, n_tokens);
}

int tripi_kv_cache_write_row(
    TriPiKvCache *kv, uint32_t pos, const float *k_f32, const float *v_f32
) {
    if (!kv || !k_f32 || !v_f32 || pos >= kv->k.capacity_tokens) return -1;
    uint8_t *kp = (uint8_t *)kv->k.data + (size_t)pos * kv->k.token_stride;
    uint8_t *vp = (uint8_t *)kv->v.data + (size_t)pos * kv->v.token_stride;
    const uint32_t nkv = kv->k.kv_heads, hd = kv->k.head_dim;
    for (uint32_t h = 0; h < nkv; h++) {
        const float *kh = k_f32 + (size_t)h * hd;
        const float *vh = v_f32 + (size_t)h * hd;
        uint8_t *kd = kp + (size_t)h * kv->k.head_stride;
        uint8_t *vd = vp + (size_t)h * kv->v.head_stride;
        if (kv->k.format == TRIPI_KV_F16)       v4_kv_quant_head_f16(kh, hd, kd);
        else if (kv->k.format == TRIPI_KV_Q8_0) v4_kv_quant_head_q8_0(kh, hd, kd);
        else                                    v4_kv_quant_head_q4_0(kh, hd, kd);

        if (kv->v.format == TRIPI_KV_F16)       v4_kv_quant_head_f16(vh, hd, vd);
        else if (kv->v.format == TRIPI_KV_Q8_0) v4_kv_quant_head_q8_0(vh, hd, vd);
        else                                    v4_kv_quant_head_q4_0(vh, hd, vd);
    }
    if (pos + 1 > kv->position) kv->position = pos + 1;
    return 0;
}

int tripi_kv_cache_read_row(
    const TriPiKvCache *kv, uint32_t pos, float *k_out, float *v_out
) {
    if (!kv || pos >= kv->k.capacity_tokens) return -1;
    const uint8_t *kp = (const uint8_t *)kv->k.data + (size_t)pos * kv->k.token_stride;
    const uint8_t *vp = (const uint8_t *)kv->v.data + (size_t)pos * kv->v.token_stride;
    const uint32_t nkv = kv->k.kv_heads, hd = kv->k.head_dim;
    for (uint32_t h = 0; h < nkv; h++) {
        if (k_out) {
            const uint8_t *ks = kp + (size_t)h * kv->k.head_stride;
            float *kd = k_out + (size_t)h * hd;
            if (kv->k.format == TRIPI_KV_F16)       v4_kv_dequant_head_f16(ks, hd, kd);
            else if (kv->k.format == TRIPI_KV_Q8_0) v4_kv_dequant_head_q8_0(ks, hd, kd);
            else                                    v4_kv_dequant_head_q4_0(ks, hd, kd);
        }
        if (v_out) {
            const uint8_t *vs = vp + (size_t)h * kv->v.head_stride;
            float *vd = v_out + (size_t)h * hd;
            if (kv->v.format == TRIPI_KV_F16)       v4_kv_dequant_head_f16(vs, hd, vd);
            else if (kv->v.format == TRIPI_KV_Q8_0) v4_kv_dequant_head_q8_0(vs, hd, vd);
            else                                    v4_kv_dequant_head_q4_0(vs, hd, vd);
        }
    }
    return 0;
}

int tripi_kv_cache_compact_rows(
    TriPiKvCache *kv, uint32_t base_pos, const int32_t *src_offsets, uint32_t n_keep
) {
    return tripi_kv_compact_rows_inplace(kv, base_pos, src_offsets, n_keep);
}
#endif

#endif // TRIPI_KV_INC
