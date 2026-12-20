/*
 * tripi_nh_quant.inc - Self-contained strict-C11 ARMv9.2 SDOT 1-row & 4-row
 * quantized-activation (Q8_K / Q8_0) matvec kernels for TriPiNemotronH.
 *
 * Included only by csrc/tripi_nemotron_h.c (after nh_fp16_to_f32 / nh_rd_u16 /
 * nh_rd_u32 / nh_get_scale_min_k4). Compiles cleanly under -std=c11 -Wall
 * -Wextra -Werror on both x86_64 host and ARM64 Cortex-A720.
 */
#ifndef TRIPI_NH_QUANT_INC
#define TRIPI_NH_QUANT_INC

#include <math.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    float   d;
    int8_t  qs[256];
    int16_t bsums[16];  /* sum of each 16-elem chunk */
    int32_t bsum32[8];  /* sum of each 32-elem chunk */
} NhQ8KBlock;

typedef struct {
    float  d;
    int8_t qs[32];
} NhQ80Block;

static inline void nh_q4k_unpack_sc(const uint8_t *sc12, uint8_t s[8], uint8_t m[8]) {
    s[0] = sc12[0] & 63u; m[0] = sc12[4] & 63u;
    s[1] = sc12[1] & 63u; m[1] = sc12[5] & 63u;
    s[2] = sc12[2] & 63u; m[2] = sc12[6] & 63u;
    s[3] = sc12[3] & 63u; m[3] = sc12[7] & 63u;
    s[4] = (uint8_t)((sc12[8]  & 0x0Fu) | ((sc12[0] >> 6) << 4));
    m[4] = (uint8_t)((sc12[8]  >> 4)    | ((sc12[4] >> 6) << 4));
    s[5] = (uint8_t)((sc12[9]  & 0x0Fu) | ((sc12[1] >> 6) << 4));
    m[5] = (uint8_t)((sc12[9]  >> 4)    | ((sc12[5] >> 6) << 4));
    s[6] = (uint8_t)((sc12[10] & 0x0Fu) | ((sc12[2] >> 6) << 4));
    m[6] = (uint8_t)((sc12[10] >> 4)    | ((sc12[6] >> 6) << 4));
    s[7] = (uint8_t)((sc12[11] & 0x0Fu) | ((sc12[3] >> 6) << 4));
    m[7] = (uint8_t)((sc12[11] >> 4)    | ((sc12[7] >> 6) << 4));
}

/* ============================================================================
 * Portable Scalar Activation Quantizers & Integer-Dot Reference Kernels
 * ============================================================================ */

static inline void nh_quant_row_q8_k_scalar(const float *x, int32_t K, NhQ8KBlock *out) {
    const int32_t nb = K / 256;
    for (int32_t b = 0; b < nb; b++) {
        const float *xb = x + (size_t)b * 256u;
        float max_v = 0.0f;
        float amax = 0.0f;
        for (int i = 0; i < 256; i++) {
            float ax = fabsf(xb[i]);
            if (ax > amax) { amax = ax; max_v = xb[i]; }
        }
        if (amax == 0.0f) {
            out[b].d = 0.0f;
            memset(out[b].qs, 0, sizeof(out[b].qs));
            memset(out[b].bsums, 0, sizeof(out[b].bsums));
            memset(out[b].bsum32, 0, sizeof(out[b].bsum32));
            continue;
        }
        const float iscale = -127.0f / max_v;
        out[b].d = 1.0f / iscale;
        for (int g = 0; g < 16; g++) {
            int32_t s16 = 0;
            for (int i = 0; i < 16; i++) {
                int v = (int)lrintf(xb[g * 16 + i] * iscale);
                if (v > 127) v = 127;
                if (v < -128) v = -128;
                out[b].qs[g * 16 + i] = (int8_t)v;
                s16 += v;
            }
            out[b].bsums[g] = (int16_t)s16;
        }
        for (int g = 0; g < 8; g++) {
            out[b].bsum32[g] = (int32_t)out[b].bsums[2 * g] + (int32_t)out[b].bsums[2 * g + 1];
        }
    }
}

static inline void nh_quant_row_q8_0_scalar(const float *x, int32_t K, NhQ80Block *out) {
    const int32_t nb = K / 32;
    for (int32_t b = 0; b < nb; b++) {
        const float *xb = x + (size_t)b * 32u;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) {
            float ax = fabsf(xb[i]);
            if (ax > amax) amax = ax;
        }
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        out[b].d = d;
        for (int i = 0; i < 32; i++) {
            int v = (int)lrintf(xb[i] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            out[b].qs[i] = (int8_t)v;
        }
    }
}

static inline float nh_dot_q4k_q8k_scalar(const uint8_t *w, const NhQ8KBlock *x, int32_t nb) {
    float sumf = 0.0f;
    for (int32_t b = 0; b < nb; b++) {
        const uint8_t *wb = w + (size_t)b * 144u;
        const float d  = nh_fp16_to_f32(nh_rd_u16(wb))     * x[b].d;
        const float dm = nh_fp16_to_f32(nh_rd_u16(wb + 2)) * x[b].d;
        uint8_t s[8], m[8];
        nh_q4k_unpack_sc(wb + 4, s, m);
        const uint8_t *qs = wb + 16;
        const int8_t  *qx = x[b].qs;
        int32_t isum = 0, msum = 0;
        for (int g = 0; g < 4; g++) {
            int32_t alo = 0, ahi = 0;
            for (int l = 0; l < 32; l++) {
                uint8_t q = qs[g * 32 + l];
                alo += (int32_t)(q & 0x0Fu) * (int32_t)qx[g * 64 + l];
                ahi += (int32_t)(q >> 4)    * (int32_t)qx[g * 64 + 32 + l];
            }
            isum += (int32_t)s[2 * g] * alo + (int32_t)s[2 * g + 1] * ahi;
            msum += (int32_t)m[2 * g] * x[b].bsum32[2 * g] + (int32_t)m[2 * g + 1] * x[b].bsum32[2 * g + 1];
        }
        sumf += d * (float)isum - dm * (float)msum;
    }
    return sumf;
}

static inline float nh_dot_q5k_q8k_scalar(const uint8_t *w, const NhQ8KBlock *x, int32_t nb) {
    float sumf = 0.0f;
    for (int32_t b = 0; b < nb; b++) {
        const uint8_t *wb = w + (size_t)b * 176u;
        const float d  = nh_fp16_to_f32(nh_rd_u16(wb))     * x[b].d;
        const float dm = nh_fp16_to_f32(nh_rd_u16(wb + 2)) * x[b].d;
        uint8_t s[8], m[8];
        nh_q4k_unpack_sc(wb + 4, s, m);
        const uint8_t *qh = wb + 16;
        const uint8_t *qs = wb + 48;
        const int8_t  *qx = x[b].qs;
        int32_t isum = 0, msum = 0;
        uint8_t u1 = 1u, u2 = 2u;
        for (int g = 0; g < 4; g++) {
            int32_t alo = 0, ahi = 0;
            for (int l = 0; l < 32; l++) {
                uint8_t q = qs[g * 32 + l];
                int32_t q0 = (int32_t)(q & 0x0Fu) + ((qh[l] & u1) ? 16 : 0);
                int32_t q1 = (int32_t)(q >> 4)    + ((qh[l] & u2) ? 16 : 0);
                alo += q0 * (int32_t)qx[g * 64 + l];
                ahi += q1 * (int32_t)qx[g * 64 + 32 + l];
            }
            isum += (int32_t)s[2 * g] * alo + (int32_t)s[2 * g + 1] * ahi;
            msum += (int32_t)m[2 * g] * x[b].bsum32[2 * g] + (int32_t)m[2 * g + 1] * x[b].bsum32[2 * g + 1];
            u1 <<= 2;
            u2 <<= 2;
        }
        sumf += d * (float)isum - dm * (float)msum;
    }
    return sumf;
}

static inline float nh_dot_q6k_q8k_scalar(const uint8_t *w, const NhQ8KBlock *x, int32_t nb) {
    float sumf = 0.0f;
    for (int32_t b = 0; b < nb; b++) {
        const uint8_t *wb = w + (size_t)b * 210u;
        const uint8_t *ql = wb;
        const uint8_t *qh = wb + 128;
        const int8_t  *sc = (const int8_t *)(wb + 192);
        const float d = nh_fp16_to_f32(nh_rd_u16(wb + 208)) * x[b].d;
        const int8_t  *qx = x[b].qs;
        int32_t isum = 0;
        for (int n128 = 0; n128 < 256; n128 += 128) {
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int32_t q1 = (int32_t)((ql[l +  0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                int32_t q2 = (int32_t)((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                int32_t q3 = (int32_t)((ql[l +  0] >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32;
                int32_t q4 = (int32_t)((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;
                isum += (int32_t)sc[is + 0] * q1 * (int32_t)qx[n128 + l +  0]
                      + (int32_t)sc[is + 2] * q2 * (int32_t)qx[n128 + l + 32]
                      + (int32_t)sc[is + 4] * q3 * (int32_t)qx[n128 + l + 64]
                      + (int32_t)sc[is + 6] * q4 * (int32_t)qx[n128 + l + 96];
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
        sumf += d * (float)isum;
    }
    return sumf;
}

static inline float nh_dot_q5_0_q80_scalar(const uint8_t *w, const NhQ80Block *x, int32_t nb) {
    float sumf = 0.0f;
    for (int32_t b = 0; b < nb; b++) {
        const uint8_t *wb = w + (size_t)b * 22u;
        const float d = nh_fp16_to_f32(nh_rd_u16(wb)) * x[b].d;
        const uint32_t qh = nh_rd_u32(wb + 2);
        const uint8_t *qs = wb + 6;
        const int8_t  *qx = x[b].qs;
        int32_t acc = 0;
        for (int j = 0; j < 16; j++) {
            uint32_t xh0 = ((qh >> j) & 1u) << 4;
            uint32_t xh1 = ((qh >> (j + 16)) & 1u) << 4;
            int32_t q0 = (int32_t)((qs[j] & 0x0Fu) | xh0) - 16;
            int32_t q1 = (int32_t)((qs[j] >> 4)    | xh1) - 16;
            acc += q0 * (int32_t)qx[j] + q1 * (int32_t)qx[j + 16];
        }
        sumf += d * (float)acc;
    }
    return sumf;
}

static inline float nh_dot_q4_0_q80_scalar(const uint8_t *w, const NhQ80Block *x, int32_t nb) {
    float sumf = 0.0f;
    for (int32_t b = 0; b < nb; b++) {
        const uint8_t *wb = w + (size_t)b * 18u;
        const float d = nh_fp16_to_f32(nh_rd_u16(wb)) * x[b].d;
        const uint8_t *qs = wb + 2;
        const int8_t  *qx = x[b].qs;
        int32_t acc = 0;
        for (int j = 0; j < 16; j++) {
            int32_t q0 = (int32_t)(qs[j] & 0x0Fu) - 8;
            int32_t q1 = (int32_t)(qs[j] >> 4)    - 8;
            acc += q0 * (int32_t)qx[j] + q1 * (int32_t)qx[j + 16];
        }
        sumf += d * (float)acc;
    }
    return sumf;
}

static inline float nh_dot_q8_0_q80_scalar(const uint8_t *w, const NhQ80Block *x, int32_t nb) {
    float sumf = 0.0f;
    for (int32_t b = 0; b < nb; b++) {
        const uint8_t *wb = w + (size_t)b * 34u;
        const float d = nh_fp16_to_f32(nh_rd_u16(wb)) * x[b].d;
        const int8_t *qs = (const int8_t *)(wb + 2);
        const int8_t *qx = x[b].qs;
        int32_t acc = 0;
        for (int j = 0; j < 32; j++) {
            acc += (int32_t)qs[j] * (int32_t)qx[j];
        }
        sumf += d * (float)acc;
    }
    return sumf;
}

/* ============================================================================
 * ARMv9.2 SDOT 1-Row & 4-Row Kernels (matching csrc/tripi_quant.inc math)
 * ============================================================================ */

#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
#define NH_HAS_SDOT 1

static inline void nh_quant_row_q8_k(const float * restrict x, int32_t K, NhQ8KBlock * restrict out) {
    const int32_t nb = K / 256;
    for (int32_t b = 0; b < nb; b++) {
        const float *xb = x + (size_t)b * 256u;
        float max_v = 0.0f, amax = 0.0f;
        float32x4_t vmax = vdupq_n_f32(0.0f);
        for (int i = 0; i < 256; i += 4) {
            vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(xb + i)));
        }
        amax = vmaxvq_f32(vmax);
        if (amax == 0.0f) {
            out[b].d = 0.0f;
            memset(out[b].qs, 0, sizeof(out[b].qs));
            memset(out[b].bsums, 0, sizeof(out[b].bsums));
            memset(out[b].bsum32, 0, sizeof(out[b].bsum32));
            continue;
        }
        for (int i = 0; i < 256; i++) {
            if (fabsf(xb[i]) == amax) { max_v = xb[i]; break; }
        }
        const float iscale = -127.0f / max_v;
        out[b].d = 1.0f / iscale;
        const float32x4_t vsc = vdupq_n_f32(iscale);
        for (int g = 0; g < 16; g++) {
            const float *xg = xb + g * 16;
            int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg +  0), vsc));
            int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg +  4), vsc));
            int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg +  8), vsc));
            int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg + 12), vsc));
            int16x8_t q01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            int16x8_t q23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
            int8x16_t q8  = vcombine_s8(vqmovn_s16(q01), vqmovn_s16(q23));
            vst1q_s8(out[b].qs + g * 16, q8);
            out[b].bsums[g] = vaddlvq_s8(q8);
        }
        for (int g = 0; g < 8; g++) {
            out[b].bsum32[g] = (int32_t)out[b].bsums[2 * g] + (int32_t)out[b].bsums[2 * g + 1];
        }
    }
}

static inline void nh_quant_row_q8_0(const float * restrict x, int32_t K, NhQ80Block * restrict out) {
    const int32_t nb = K / 32;
    for (int32_t b = 0; b < nb; b++) {
        const float *xb = x + (size_t)b * 32u;
        float32x4_t vm0 = vabsq_f32(vld1q_f32(xb +  0));
        float32x4_t vm1 = vabsq_f32(vld1q_f32(xb +  4));
        vm0 = vmaxq_f32(vm0, vabsq_f32(vld1q_f32(xb +  8)));
        vm1 = vmaxq_f32(vm1, vabsq_f32(vld1q_f32(xb + 12)));
        vm0 = vmaxq_f32(vm0, vabsq_f32(vld1q_f32(xb + 16)));
        vm1 = vmaxq_f32(vm1, vabsq_f32(vld1q_f32(xb + 20)));
        vm0 = vmaxq_f32(vm0, vabsq_f32(vld1q_f32(xb + 24)));
        vm1 = vmaxq_f32(vm1, vabsq_f32(vld1q_f32(xb + 28)));
        float amax = vmaxvq_f32(vmaxq_f32(vm0, vm1));
        float d = amax / 127.0f;
        float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        out[b].d = d;
        float32x4_t vid = vdupq_n_f32(id);
        for (int g = 0; g < 2; g++) {
            const float *xg = xb + g * 16;
            int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg +  0), vid));
            int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg +  4), vid));
            int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg +  8), vid));
            int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg + 12), vid));
            int16x8_t q01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            int16x8_t q23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
            int8x16_t q8  = vcombine_s8(vqmovn_s16(q01), vqmovn_s16(q23));
            vst1q_s8(out[b].qs + g * 16, q8);
        }
    }
}

static inline float nh_dot_q4k_q8k_1row(const uint8_t * restrict w, const NhQ8KBlock * restrict x, int32_t nb) {
    const uint8x16_t mask = vdupq_n_u8(0x0Fu);
    float sumf = 0.0f;
    for (int32_t b = 0; b < nb; b++) {
        const uint8_t *wb = w + (size_t)b * 144u;
        __builtin_prefetch(wb + 288, 0, 1);
        const float d  = nh_fp16_to_f32(nh_rd_u16(wb))     * x[b].d;
        const float dm = nh_fp16_to_f32(nh_rd_u16(wb + 2)) * x[b].d;
        uint8_t s[8], m[8];
        nh_q4k_unpack_sc(wb + 4, s, m);
        const uint8_t *qs = wb + 16;
        const int8_t  *qx = x[b].qs;
        int32x4_t vs = vdupq_n_s32(0);
        int32_t msum = 0;
        for (int g = 0; g < 4; g++) {
            uint8x16_t q0 = vld1q_u8(qs + g * 32);
            uint8x16_t q1 = vld1q_u8(qs + g * 32 + 16);
            int8x16_t lo0 = vreinterpretq_s8_u8(vandq_u8(q0, mask));
            int8x16_t lo1 = vreinterpretq_s8_u8(vandq_u8(q1, mask));
            int8x16_t hi0 = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
            int8x16_t hi1 = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));
            int32x4_t alo = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo0, vld1q_s8(qx + g * 64 +  0)),
                                      lo1, vld1q_s8(qx + g * 64 + 16));
            int32x4_t ahi = vdotq_s32(vdotq_s32(vdupq_n_s32(0), hi0, vld1q_s8(qx + g * 64 + 32)),
                                      hi1, vld1q_s8(qx + g * 64 + 48));
            vs = vmlaq_n_s32(vs, alo, (int32_t)s[2 * g]);
            vs = vmlaq_n_s32(vs, ahi, (int32_t)s[2 * g + 1]);
            msum += (int32_t)m[2 * g] * x[b].bsum32[2 * g] + (int32_t)m[2 * g + 1] * x[b].bsum32[2 * g + 1];
        }
        sumf += d * (float)vaddvq_s32(vs) - dm * (float)msum;
    }
    return sumf;
}

static inline void nh_dot_q4k_q8k_4rows(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    const uint8_t * restrict w2, const uint8_t * restrict w3,
    const NhQ8KBlock * restrict x, int32_t nb, float out[4]
) {
    const uint8x16_t mask = vdupq_n_u8(0x0Fu);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int32_t b = 0; b < nb; b++) {
        const size_t off = (size_t)b * 144u;
        const uint8_t *wb0 = w0 + off, *wb1 = w1 + off, *wb2 = w2 + off, *wb3 = w3 + off;
        __builtin_prefetch(wb0 + 432, 0, 1); __builtin_prefetch(wb1 + 432, 0, 1);
        __builtin_prefetch(wb2 + 432, 0, 1); __builtin_prefetch(wb3 + 432, 0, 1);
        const float dx = x[b].d;
        const int8_t *qx = x[b].qs;
        const int32_t *bm = x[b].bsum32;
        uint8_t sc0[8], mn0[8], sc1[8], mn1[8], sc2[8], mn2[8], sc3[8], mn3[8];
        nh_q4k_unpack_sc(wb0 + 4, sc0, mn0); nh_q4k_unpack_sc(wb1 + 4, sc1, mn1);
        nh_q4k_unpack_sc(wb2 + 4, sc2, mn2); nh_q4k_unpack_sc(wb3 + 4, sc3, mn3);
        int32x4_t vs0 = vdupq_n_s32(0), vs1 = vdupq_n_s32(0), vs2 = vdupq_n_s32(0), vs3 = vdupq_n_s32(0);
        int32_t ms0 = 0, ms1 = 0, ms2 = 0, ms3 = 0;
        for (int g = 0; g < 4; g++) {
            int8x16_t x0 = vld1q_s8(qx + g * 64 +  0), x1 = vld1q_s8(qx + g * 64 + 16);
            int8x16_t x2 = vld1q_s8(qx + g * 64 + 32), x3 = vld1q_s8(qx + g * 64 + 48);
            const int g2 = 2 * g;
            const int32_t bm_a = bm[g2], bm_b = bm[g2 + 1];
            #define NH_Q4K_ONE(WB, SC, MN, VS, MS) do { \
                uint8x16_t q0_ = vld1q_u8((WB) + 16 + g * 32); \
                uint8x16_t q1_ = vld1q_u8((WB) + 16 + g * 32 + 16); \
                int32x4_t alo_ = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q0_, mask)), x0), \
                                           vreinterpretq_s8_u8(vandq_u8(q1_, mask)), x1); \
                int32x4_t ahi_ = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vshrq_n_u8(q0_, 4)), x2), \
                                           vreinterpretq_s8_u8(vshrq_n_u8(q1_, 4)), x3); \
                (VS) = vmlaq_n_s32((VS), alo_, (int32_t)(SC)[g2]); \
                (VS) = vmlaq_n_s32((VS), ahi_, (int32_t)(SC)[g2 + 1]); \
                (MS) += (int32_t)(MN)[g2] * bm_a + (int32_t)(MN)[g2 + 1] * bm_b; \
            } while (0)
            NH_Q4K_ONE(wb0, sc0, mn0, vs0, ms0); NH_Q4K_ONE(wb1, sc1, mn1, vs1, ms1);
            NH_Q4K_ONE(wb2, sc2, mn2, vs2, ms2); NH_Q4K_ONE(wb3, sc3, mn3, vs3, ms3);
            #undef NH_Q4K_ONE
        }
        s0 += dx * (nh_fp16_to_f32(nh_rd_u16(wb0)) * (float)vaddvq_s32(vs0) - nh_fp16_to_f32(nh_rd_u16(wb0 + 2)) * (float)ms0);
        s1 += dx * (nh_fp16_to_f32(nh_rd_u16(wb1)) * (float)vaddvq_s32(vs1) - nh_fp16_to_f32(nh_rd_u16(wb1 + 2)) * (float)ms1);
        s2 += dx * (nh_fp16_to_f32(nh_rd_u16(wb2)) * (float)vaddvq_s32(vs2) - nh_fp16_to_f32(nh_rd_u16(wb2 + 2)) * (float)ms2);
        s3 += dx * (nh_fp16_to_f32(nh_rd_u16(wb3)) * (float)vaddvq_s32(vs3) - nh_fp16_to_f32(nh_rd_u16(wb3 + 2)) * (float)ms3);
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

static inline float nh_dot_q5k_q8k_1row(const uint8_t * restrict w, const NhQ8KBlock * restrict x, int32_t nb) {
    const uint8x16_t mask = vdupq_n_u8(0x0Fu);
    const uint8x16_t v16  = vdupq_n_u8(16u);
    float sumf = 0.0f;
    for (int32_t b = 0; b < nb; b++) {
        const uint8_t *wb = w + (size_t)b * 176u;
        __builtin_prefetch(wb + 352, 0, 1);
        const float d  = nh_fp16_to_f32(nh_rd_u16(wb))     * x[b].d;
        const float dm = nh_fp16_to_f32(nh_rd_u16(wb + 2)) * x[b].d;
        uint8_t s[8], m[8];
        nh_q4k_unpack_sc(wb + 4, s, m);
        const uint8_t *qh = wb + 16;
        const uint8_t *qs = wb + 48;
        const int8_t  *qx = x[b].qs;
        int32x4_t vs = vdupq_n_s32(0);
        int32_t msum = 0;
        const uint8x16_t h0 = vld1q_u8(qh + 0), h1 = vld1q_u8(qh + 16);
        uint8_t u1 = 1u, u2 = 2u;
        for (int g = 0; g < 4; g++) {
            uint8x16_t q0 = vld1q_u8(qs + g * 32), q1 = vld1q_u8(qs + g * 32 + 16);
            uint8x16_t vu1 = vdupq_n_u8(u1), vu2 = vdupq_n_u8(u2);
            int8x16_t lo0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q0, mask), vandq_u8(vtstq_u8(h0, vu1), v16)));
            int8x16_t lo1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q1, mask), vandq_u8(vtstq_u8(h1, vu1), v16)));
            int8x16_t hi0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q0, 4),  vandq_u8(vtstq_u8(h0, vu2), v16)));
            int8x16_t hi1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q1, 4),  vandq_u8(vtstq_u8(h1, vu2), v16)));
            int32x4_t alo = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo0, vld1q_s8(qx + g * 64 +  0)),
                                      lo1, vld1q_s8(qx + g * 64 + 16));
            int32x4_t ahi = vdotq_s32(vdotq_s32(vdupq_n_s32(0), hi0, vld1q_s8(qx + g * 64 + 32)),
                                      hi1, vld1q_s8(qx + g * 64 + 48));
            vs = vmlaq_n_s32(vs, alo, (int32_t)s[2 * g]);
            vs = vmlaq_n_s32(vs, ahi, (int32_t)s[2 * g + 1]);
            msum += (int32_t)m[2 * g] * x[b].bsum32[2 * g] + (int32_t)m[2 * g + 1] * x[b].bsum32[2 * g + 1];
            u1 <<= 2; u2 <<= 2;
        }
        sumf += d * (float)vaddvq_s32(vs) - dm * (float)msum;
    }
    return sumf;
}

static inline void nh_dot_q5k_q8k_4rows(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    const uint8_t * restrict w2, const uint8_t * restrict w3,
    const NhQ8KBlock * restrict x, int32_t nb, float out[4]
) {
    const uint8x16_t mask = vdupq_n_u8(0x0Fu);
    const uint8x16_t v16  = vdupq_n_u8(16u);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int32_t b = 0; b < nb; b++) {
        const size_t off = (size_t)b * 176u;
        const uint8_t *wb0 = w0 + off, *wb1 = w1 + off, *wb2 = w2 + off, *wb3 = w3 + off;
        __builtin_prefetch(wb0 + 528, 0, 1); __builtin_prefetch(wb1 + 528, 0, 1);
        __builtin_prefetch(wb2 + 528, 0, 1); __builtin_prefetch(wb3 + 528, 0, 1);
        const float dx = x[b].d;
        const int8_t *qx = x[b].qs;
        const int32_t *bm = x[b].bsum32;
        uint8_t sc0[8], mn0[8], sc1[8], mn1[8], sc2[8], mn2[8], sc3[8], mn3[8];
        nh_q4k_unpack_sc(wb0 + 4, sc0, mn0); nh_q4k_unpack_sc(wb1 + 4, sc1, mn1);
        nh_q4k_unpack_sc(wb2 + 4, sc2, mn2); nh_q4k_unpack_sc(wb3 + 4, sc3, mn3);
        int32x4_t vs0 = vdupq_n_s32(0), vs1 = vdupq_n_s32(0), vs2 = vdupq_n_s32(0), vs3 = vdupq_n_s32(0);
        int32_t ms0 = 0, ms1 = 0, ms2 = 0, ms3 = 0;
        const uint8x16_t h0_0 = vld1q_u8(wb0 + 16), h1_0 = vld1q_u8(wb0 + 32);
        const uint8x16_t h0_1 = vld1q_u8(wb1 + 16), h1_1 = vld1q_u8(wb1 + 32);
        const uint8x16_t h0_2 = vld1q_u8(wb2 + 16), h1_2 = vld1q_u8(wb2 + 32);
        const uint8x16_t h0_3 = vld1q_u8(wb3 + 16), h1_3 = vld1q_u8(wb3 + 32);
        uint8_t u1 = 1u, u2 = 2u;
        for (int g = 0; g < 4; g++) {
            int8x16_t x0 = vld1q_s8(qx + g * 64 +  0), x1 = vld1q_s8(qx + g * 64 + 16);
            int8x16_t x2 = vld1q_s8(qx + g * 64 + 32), x3 = vld1q_s8(qx + g * 64 + 48);
            const uint8x16_t vu1 = vdupq_n_u8(u1), vu2 = vdupq_n_u8(u2);
            const int g2 = 2 * g;
            const int32_t bm_a = bm[g2], bm_b = bm[g2 + 1];
            #define NH_Q5K_ONE(WB, H0, H1, SC, MN, VS, MS) do { \
                uint8x16_t q0_ = vld1q_u8((WB) + 48 + g * 32), q1_ = vld1q_u8((WB) + 48 + g * 32 + 16); \
                int8x16_t lo0_ = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q0_, mask), vandq_u8(vtstq_u8((H0), vu1), v16))); \
                int8x16_t lo1_ = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q1_, mask), vandq_u8(vtstq_u8((H1), vu1), v16))); \
                int8x16_t hi0_ = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q0_, 4),  vandq_u8(vtstq_u8((H0), vu2), v16))); \
                int8x16_t hi1_ = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q1_, 4),  vandq_u8(vtstq_u8((H1), vu2), v16))); \
                (VS) = vmlaq_n_s32((VS), vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo0_, x0), lo1_, x1), (int32_t)(SC)[g2]); \
                (VS) = vmlaq_n_s32((VS), vdotq_s32(vdotq_s32(vdupq_n_s32(0), hi0_, x2), hi1_, x3), (int32_t)(SC)[g2 + 1]); \
                (MS) += (int32_t)(MN)[g2] * bm_a + (int32_t)(MN)[g2 + 1] * bm_b; \
            } while (0)
            NH_Q5K_ONE(wb0, h0_0, h1_0, sc0, mn0, vs0, ms0); NH_Q5K_ONE(wb1, h0_1, h1_1, sc1, mn1, vs1, ms1);
            NH_Q5K_ONE(wb2, h0_2, h1_2, sc2, mn2, vs2, ms2); NH_Q5K_ONE(wb3, h0_3, h1_3, sc3, mn3, vs3, ms3);
            #undef NH_Q5K_ONE
            u1 <<= 2; u2 <<= 2;
        }
        s0 += dx * (nh_fp16_to_f32(nh_rd_u16(wb0)) * (float)vaddvq_s32(vs0) - nh_fp16_to_f32(nh_rd_u16(wb0 + 2)) * (float)ms0);
        s1 += dx * (nh_fp16_to_f32(nh_rd_u16(wb1)) * (float)vaddvq_s32(vs1) - nh_fp16_to_f32(nh_rd_u16(wb1 + 2)) * (float)ms1);
        s2 += dx * (nh_fp16_to_f32(nh_rd_u16(wb2)) * (float)vaddvq_s32(vs2) - nh_fp16_to_f32(nh_rd_u16(wb2 + 2)) * (float)ms2);
        s3 += dx * (nh_fp16_to_f32(nh_rd_u16(wb3)) * (float)vaddvq_s32(vs3) - nh_fp16_to_f32(nh_rd_u16(wb3 + 2)) * (float)ms3);
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

static inline float nh_dot_q6k_q8k_1row(const uint8_t * restrict w, const NhQ8KBlock * restrict x, int32_t nb) {
    const uint8x16_t m4 = vdupq_n_u8(0x0Fu);
    const uint8x16_t m2 = vdupq_n_u8(0x03u);
    float sumf = 0.0f;
    for (int32_t b = 0; b < nb; b++) {
        const uint8_t *wb = w + (size_t)b * 210u;
        __builtin_prefetch(wb + 420, 0, 1);
        const uint8_t *ql = wb;
        const uint8_t *qh = wb + 128;
        const int8_t  *sc = (const int8_t *)(wb + 192);
        const float d = nh_fp16_to_f32(nh_rd_u16(wb + 208)) * x[b].d;
        const int8_t  *qx = x[b].qs;
        const int16_t *bs = x[b].bsums;
        int32_t isum = 0;
        for (int n = 0; n < 2; n++) {
            const uint8_t *qln = ql + n * 64;
            const uint8_t *qhn = qh + n * 32;
            const int8_t  *scn = sc + n * 8;
            const int8_t  *qxn = qx + n * 128;
            const int16_t *bsn = bs + n * 8;
            for (int half = 0; half < 2; half++) {
                uint8x16_t l0 = vld1q_u8(qln +  0 + half * 16);
                uint8x16_t l1 = vld1q_u8(qln + 32 + half * 16);
                uint8x16_t h  = vld1q_u8(qhn +  0 + half * 16);
                int8x16_t u1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l0, m4), vshlq_n_u8(vandq_u8(h, m2), 4)));
                int8x16_t u2 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l1, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 2), m2), 4)));
                int8x16_t u3 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 4), m2), 4)));
                int8x16_t u4 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l1, 4), vshlq_n_u8(vshrq_n_u8(h, 6), 4)));
                int32_t d1 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), u1, vld1q_s8(qxn +  0 + half * 16))) - 32 * (int32_t)bsn[0 + half];
                int32_t d2 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), u2, vld1q_s8(qxn + 32 + half * 16))) - 32 * (int32_t)bsn[2 + half];
                int32_t d3 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), u3, vld1q_s8(qxn + 64 + half * 16))) - 32 * (int32_t)bsn[4 + half];
                int32_t d4 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), u4, vld1q_s8(qxn + 96 + half * 16))) - 32 * (int32_t)bsn[6 + half];
                isum += (int32_t)scn[0 + half] * d1 + (int32_t)scn[2 + half] * d2
                      + (int32_t)scn[4 + half] * d3 + (int32_t)scn[6 + half] * d4;
            }
        }
        sumf += d * (float)isum;
    }
    return sumf;
}

static inline void nh_dot_q6k_q8k_4rows(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    const uint8_t * restrict w2, const uint8_t * restrict w3,
    const NhQ8KBlock * restrict x, int32_t nb, float out[4]
) {
    const uint8x16_t m4 = vdupq_n_u8(0x0Fu);
    const uint8x16_t m2 = vdupq_n_u8(0x03u);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int32_t b = 0; b < nb; b++) {
        const size_t off = (size_t)b * 210u;
        const uint8_t *wb0 = w0 + off, *wb1 = w1 + off, *wb2 = w2 + off, *wb3 = w3 + off;
        __builtin_prefetch(wb0 + 630, 0, 1); __builtin_prefetch(wb1 + 630, 0, 1);
        __builtin_prefetch(wb2 + 630, 0, 1); __builtin_prefetch(wb3 + 630, 0, 1);
        const float dx = x[b].d;
        const int8_t  *qx = x[b].qs;
        const int16_t *bs = x[b].bsums;
        int32x4_t vs0 = vdupq_n_s32(0), vs1 = vdupq_n_s32(0), vs2 = vdupq_n_s32(0), vs3 = vdupq_n_s32(0);
        int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        for (int n = 0; n < 2; n++) {
            const int8_t  *qxn = qx + n * 128;
            const int16_t *bsn = bs + n * 8;
            for (int half = 0; half < 2; half++) {
                int8x16_t x1 = vld1q_s8(qxn +  0 + half * 16);
                int8x16_t x2 = vld1q_s8(qxn + 32 + half * 16);
                int8x16_t x3 = vld1q_s8(qxn + 64 + half * 16);
                int8x16_t x4 = vld1q_s8(qxn + 96 + half * 16);
                const int32_t b1 = (int32_t)bsn[0 + half], b2 = (int32_t)bsn[2 + half];
                const int32_t b3 = (int32_t)bsn[4 + half], b4 = (int32_t)bsn[6 + half];
                #define NH_Q6K_ONE(WB, VS, C) do { \
                    const uint8_t *qln_ = (WB) + n * 64; \
                    const uint8_t *qhn_ = (WB) + 128 + n * 32; \
                    const int8_t  *scn_ = (const int8_t *)((WB) + 192 + n * 8); \
                    uint8x16_t l0_ = vld1q_u8(qln_ +  0 + half * 16); \
                    uint8x16_t l1_ = vld1q_u8(qln_ + 32 + half * 16); \
                    uint8x16_t h_  = vld1q_u8(qhn_ +  0 + half * 16); \
                    int8x16_t u1_ = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l0_, m4), vshlq_n_u8(vandq_u8(h_, m2), 4))); \
                    int8x16_t u2_ = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l1_, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h_, 2), m2), 4))); \
                    int8x16_t u3_ = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l0_, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h_, 4), m2), 4))); \
                    int8x16_t u4_ = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l1_, 4), vshlq_n_u8(vshrq_n_u8(h_, 6), 4))); \
                    int32_t sc0_ = (int32_t)scn_[0 + half], sc1_ = (int32_t)scn_[2 + half]; \
                    int32_t sc2_ = (int32_t)scn_[4 + half], sc3_ = (int32_t)scn_[6 + half]; \
                    (VS) = vmlaq_n_s32((VS), vdotq_s32(vdupq_n_s32(0), u1_, x1), sc0_); \
                    (VS) = vmlaq_n_s32((VS), vdotq_s32(vdupq_n_s32(0), u2_, x2), sc1_); \
                    (VS) = vmlaq_n_s32((VS), vdotq_s32(vdupq_n_s32(0), u3_, x3), sc2_); \
                    (VS) = vmlaq_n_s32((VS), vdotq_s32(vdupq_n_s32(0), u4_, x4), sc3_); \
                    (C) += sc0_ * b1 + sc1_ * b2 + sc2_ * b3 + sc3_ * b4; \
                } while (0)
                NH_Q6K_ONE(wb0, vs0, c0); NH_Q6K_ONE(wb1, vs1, c1);
                NH_Q6K_ONE(wb2, vs2, c2); NH_Q6K_ONE(wb3, vs3, c3);
                #undef NH_Q6K_ONE
            }
        }
        s0 += dx * nh_fp16_to_f32(nh_rd_u16(wb0 + 208)) * (float)(vaddvq_s32(vs0) - 32 * c0);
        s1 += dx * nh_fp16_to_f32(nh_rd_u16(wb1 + 208)) * (float)(vaddvq_s32(vs1) - 32 * c1);
        s2 += dx * nh_fp16_to_f32(nh_rd_u16(wb2 + 208)) * (float)(vaddvq_s32(vs2) - 32 * c2);
        s3 += dx * nh_fp16_to_f32(nh_rd_u16(wb3 + 208)) * (float)(vaddvq_s32(vs3) - 32 * c3);
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

static inline void nh_q5_0_unpack32(const uint8_t *wb, int8x16_t *wlo, int8x16_t *whi) {
    static const uint8_t kBitMask[16] = {
        1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u,
        1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u
    };
    static const uint8_t kIdxLo[16] = {
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
        1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u
    };
    static const uint8_t kIdxHi[16] = {
        2u, 2u, 2u, 2u, 2u, 2u, 2u, 2u,
        3u, 3u, 3u, 3u, 3u, 3u, 3u, 3u
    };
    const uint8x16_t mask = vdupq_n_u8(0x0Fu);
    const uint8x16_t v16  = vdupq_n_u8(16u);
    const int8x16_t  s16  = vdupq_n_s8(16);
    const uint8x16_t bmask = vld1q_u8(kBitMask);
    uint8x8_t qh8 = vld1_dup_u8(wb + 2);
    qh8 = vset_lane_u8(wb[3], qh8, 1);
    qh8 = vset_lane_u8(wb[4], qh8, 2);
    qh8 = vset_lane_u8(wb[5], qh8, 3);
    uint8x16_t qh16 = vcombine_u8(qh8, qh8);
    uint8x16_t hb0 = vandq_u8(vtstq_u8(vqtbl1q_u8(qh16, vld1q_u8(kIdxLo)), bmask), v16);
    uint8x16_t hb1 = vandq_u8(vtstq_u8(vqtbl1q_u8(qh16, vld1q_u8(kIdxHi)), bmask), v16);
    uint8x16_t q = vld1q_u8(wb + 6);
    *wlo = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q, mask), hb0)), s16);
    *whi = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q, 4),  hb1)), s16);
}

static inline float nh_dot_q5_0_q80_1row(const uint8_t * restrict w, const NhQ80Block * restrict x, int32_t nb) {
    float sumf = 0.0f;
    for (int32_t b = 0; b < nb; b++) {
        const uint8_t *wb = w + (size_t)b * 22u;
        int8x16_t wlo, whi;
        nh_q5_0_unpack32(wb, &wlo, &whi);
        int32x4_t acc = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wlo, vld1q_s8(x[b].qs)),
                                  whi, vld1q_s8(x[b].qs + 16));
        sumf += nh_fp16_to_f32(nh_rd_u16(wb)) * x[b].d * (float)vaddvq_s32(acc);
    }
    return sumf;
}

static inline void nh_dot_q5_0_q80_4rows(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    const uint8_t * restrict w2, const uint8_t * restrict w3,
    const NhQ80Block * restrict x, int32_t nb, float out[4]
) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int32_t b = 0; b < nb; b++) {
        const size_t off = (size_t)b * 22u;
        const uint8_t *wb0 = w0 + off, *wb1 = w1 + off, *wb2 = w2 + off, *wb3 = w3 + off;
        int8x16_t xa = vld1q_s8(x[b].qs), xb = vld1q_s8(x[b].qs + 16);
        const float dx = x[b].d;
        #define NH_Q50_ONE(WB, S) do { \
            int8x16_t wl_, wh_; nh_q5_0_unpack32((WB), &wl_, &wh_); \
            int32x4_t a_ = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wl_, xa), wh_, xb); \
            (S) += dx * nh_fp16_to_f32(nh_rd_u16((WB))) * (float)vaddvq_s32(a_); \
        } while (0)
        NH_Q50_ONE(wb0, s0); NH_Q50_ONE(wb1, s1); NH_Q50_ONE(wb2, s2); NH_Q50_ONE(wb3, s3);
        #undef NH_Q50_ONE
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

static inline float nh_dot_q4_0_q80_1row(const uint8_t * restrict w, const NhQ80Block * restrict x, int32_t nb) {
    const uint8x16_t mask = vdupq_n_u8(0x0Fu);
    const int8x16_t  s8   = vdupq_n_s8(8);
    float sumf = 0.0f;
    for (int32_t b = 0; b < nb; b++) {
        const uint8_t *wb = w + (size_t)b * 18u;
        uint8x16_t q = vld1q_u8(wb + 2);
        int8x16_t wlo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, mask)), s8);
        int8x16_t whi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), s8);
        int32x4_t acc = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wlo, vld1q_s8(x[b].qs)),
                                  whi, vld1q_s8(x[b].qs + 16));
        sumf += nh_fp16_to_f32(nh_rd_u16(wb)) * x[b].d * (float)vaddvq_s32(acc);
    }
    return sumf;
}

static inline void nh_dot_q4_0_q80_4rows(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    const uint8_t * restrict w2, const uint8_t * restrict w3,
    const NhQ80Block * restrict x, int32_t nb, float out[4]
) {
    const uint8x16_t mask = vdupq_n_u8(0x0Fu);
    const int8x16_t  s8   = vdupq_n_s8(8);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int32_t b = 0; b < nb; b++) {
        const size_t off = (size_t)b * 18u;
        const uint8_t *wb0 = w0 + off, *wb1 = w1 + off, *wb2 = w2 + off, *wb3 = w3 + off;
        int8x16_t xa = vld1q_s8(x[b].qs), xb = vld1q_s8(x[b].qs + 16);
        const float dx = x[b].d;
        #define NH_Q40_ONE(WB, S) do { \
            uint8x16_t q_ = vld1q_u8((WB) + 2); \
            int8x16_t wl_ = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q_, mask)), s8); \
            int8x16_t wh_ = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q_, 4)), s8); \
            int32x4_t a_ = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wl_, xa), wh_, xb); \
            (S) += dx * nh_fp16_to_f32(nh_rd_u16((WB))) * (float)vaddvq_s32(a_); \
        } while (0)
        NH_Q40_ONE(wb0, s0); NH_Q40_ONE(wb1, s1); NH_Q40_ONE(wb2, s2); NH_Q40_ONE(wb3, s3);
        #undef NH_Q40_ONE
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

static inline float nh_dot_q8_0_q80_1row(const uint8_t * restrict w, const NhQ80Block * restrict x, int32_t nb) {
    float sumf = 0.0f;
    for (int32_t b = 0; b < nb; b++) {
        const uint8_t *wb = w + (size_t)b * 34u;
        int32x4_t acc = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8((const int8_t *)(wb + 2)), vld1q_s8(x[b].qs)),
                                  vld1q_s8((const int8_t *)(wb + 18)), vld1q_s8(x[b].qs + 16));
        sumf += nh_fp16_to_f32(nh_rd_u16(wb)) * x[b].d * (float)vaddvq_s32(acc);
    }
    return sumf;
}

static inline void nh_dot_q8_0_q80_4rows(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    const uint8_t * restrict w2, const uint8_t * restrict w3,
    const NhQ80Block * restrict x, int32_t nb, float out[4]
) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int32_t b = 0; b < nb; b++) {
        const size_t off = (size_t)b * 34u;
        const uint8_t *wb0 = w0 + off, *wb1 = w1 + off, *wb2 = w2 + off, *wb3 = w3 + off;
        int8x16_t xa = vld1q_s8(x[b].qs), xb = vld1q_s8(x[b].qs + 16);
        const float dx = x[b].d;
        int32x4_t a0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8((const int8_t *)(wb0 + 2)), xa), vld1q_s8((const int8_t *)(wb0 + 18)), xb);
        int32x4_t a1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8((const int8_t *)(wb1 + 2)), xa), vld1q_s8((const int8_t *)(wb1 + 18)), xb);
        int32x4_t a2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8((const int8_t *)(wb2 + 2)), xa), vld1q_s8((const int8_t *)(wb2 + 18)), xb);
        int32x4_t a3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8((const int8_t *)(wb3 + 2)), xa), vld1q_s8((const int8_t *)(wb3 + 18)), xb);
        s0 += dx * nh_fp16_to_f32(nh_rd_u16(wb0)) * (float)vaddvq_s32(a0);
        s1 += dx * nh_fp16_to_f32(nh_rd_u16(wb1)) * (float)vaddvq_s32(a1);
        s2 += dx * nh_fp16_to_f32(nh_rd_u16(wb2)) * (float)vaddvq_s32(a2);
        s3 += dx * nh_fp16_to_f32(nh_rd_u16(wb3)) * (float)vaddvq_s32(a3);
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

#else
#define NH_HAS_SDOT 0

static inline void nh_quant_row_q8_k(const float *x, int32_t K, NhQ8KBlock *out) {
    nh_quant_row_q8_k_scalar(x, K, out);
}
static inline void nh_quant_row_q8_0(const float *x, int32_t K, NhQ80Block *out) {
    nh_quant_row_q8_0_scalar(x, K, out);
}
static inline float nh_dot_q4k_q8k_1row(const uint8_t *w, const NhQ8KBlock *x, int32_t nb) {
    return nh_dot_q4k_q8k_scalar(w, x, nb);
}
static inline void nh_dot_q4k_q8k_4rows(
    const uint8_t *w0, const uint8_t *w1, const uint8_t *w2, const uint8_t *w3,
    const NhQ8KBlock *x, int32_t nb, float out[4]
) {
    out[0] = nh_dot_q4k_q8k_scalar(w0, x, nb);
    out[1] = nh_dot_q4k_q8k_scalar(w1, x, nb);
    out[2] = nh_dot_q4k_q8k_scalar(w2, x, nb);
    out[3] = nh_dot_q4k_q8k_scalar(w3, x, nb);
}
static inline float nh_dot_q5k_q8k_1row(const uint8_t *w, const NhQ8KBlock *x, int32_t nb) {
    return nh_dot_q5k_q8k_scalar(w, x, nb);
}
static inline void nh_dot_q5k_q8k_4rows(
    const uint8_t *w0, const uint8_t *w1, const uint8_t *w2, const uint8_t *w3,
    const NhQ8KBlock *x, int32_t nb, float out[4]
) {
    out[0] = nh_dot_q5k_q8k_scalar(w0, x, nb);
    out[1] = nh_dot_q5k_q8k_scalar(w1, x, nb);
    out[2] = nh_dot_q5k_q8k_scalar(w2, x, nb);
    out[3] = nh_dot_q5k_q8k_scalar(w3, x, nb);
}
static inline float nh_dot_q6k_q8k_1row(const uint8_t *w, const NhQ8KBlock *x, int32_t nb) {
    return nh_dot_q6k_q8k_scalar(w, x, nb);
}
static inline void nh_dot_q6k_q8k_4rows(
    const uint8_t *w0, const uint8_t *w1, const uint8_t *w2, const uint8_t *w3,
    const NhQ8KBlock *x, int32_t nb, float out[4]
) {
    out[0] = nh_dot_q6k_q8k_scalar(w0, x, nb);
    out[1] = nh_dot_q6k_q8k_scalar(w1, x, nb);
    out[2] = nh_dot_q6k_q8k_scalar(w2, x, nb);
    out[3] = nh_dot_q6k_q8k_scalar(w3, x, nb);
}
static inline float nh_dot_q5_0_q80_1row(const uint8_t *w, const NhQ80Block *x, int32_t nb) {
    return nh_dot_q5_0_q80_scalar(w, x, nb);
}
static inline void nh_dot_q5_0_q80_4rows(
    const uint8_t *w0, const uint8_t *w1, const uint8_t *w2, const uint8_t *w3,
    const NhQ80Block *x, int32_t nb, float out[4]
) {
    out[0] = nh_dot_q5_0_q80_scalar(w0, x, nb);
    out[1] = nh_dot_q5_0_q80_scalar(w1, x, nb);
    out[2] = nh_dot_q5_0_q80_scalar(w2, x, nb);
    out[3] = nh_dot_q5_0_q80_scalar(w3, x, nb);
}
static inline float nh_dot_q4_0_q80_1row(const uint8_t *w, const NhQ80Block *x, int32_t nb) {
    return nh_dot_q4_0_q80_scalar(w, x, nb);
}
static inline void nh_dot_q4_0_q80_4rows(
    const uint8_t *w0, const uint8_t *w1, const uint8_t *w2, const uint8_t *w3,
    const NhQ80Block *x, int32_t nb, float out[4]
) {
    out[0] = nh_dot_q4_0_q80_scalar(w0, x, nb);
    out[1] = nh_dot_q4_0_q80_scalar(w1, x, nb);
    out[2] = nh_dot_q4_0_q80_scalar(w2, x, nb);
    out[3] = nh_dot_q4_0_q80_scalar(w3, x, nb);
}
static inline float nh_dot_q8_0_q80_1row(const uint8_t *w, const NhQ80Block *x, int32_t nb) {
    return nh_dot_q8_0_q80_scalar(w, x, nb);
}
static inline void nh_dot_q8_0_q80_4rows(
    const uint8_t *w0, const uint8_t *w1, const uint8_t *w2, const uint8_t *w3,
    const NhQ80Block *x, int32_t nb, float out[4]
) {
    out[0] = nh_dot_q8_0_q80_scalar(w0, x, nb);
    out[1] = nh_dot_q8_0_q80_scalar(w1, x, nb);
    out[2] = nh_dot_q8_0_q80_scalar(w2, x, nb);
    out[3] = nh_dot_q8_0_q80_scalar(w3, x, nb);
}
#endif

#endif /* TRIPI_NH_QUANT_INC */
