// Silicon-native ARMv9.2 (SDOT / USMMLA / TBL) zero-copy GGUF block quant kernels
// for TriPi CIX P1 Engine (Cortex-A720 @ 2.2-2.6 GHz).
// Supports: Q4_K (12), Q6_K (14), Q8_0 (8), Q3_K (11), IQ4_NL (20), F16 (1), F32 (0).
#pragma once

#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#if defined(TRIPI_QUANT_USE_COMMON) && !defined(TRIPI_QUANT_COMMON_IMPL)
#include "tripi_quant_common.h"
#else
#if defined(TRIPI_QUANT_COMMON_IMPL)
#define TRIPI_QTAB_LINK
#else
#define TRIPI_QTAB_LINK static
#endif
#include "tripi_iq2_tables.inc"
#endif

#define TRIPI_GGML_F32     0
#define TRIPI_GGML_F16     1
#define TRIPI_GGML_Q4_0    2
#define TRIPI_GGML_Q4_1    3
#define TRIPI_GGML_Q5_0    6
#define TRIPI_GGML_Q5_1    7
#define TRIPI_GGML_Q8_0    8
#define TRIPI_GGML_Q2_K    10
#define TRIPI_GGML_Q3_K    11
#define TRIPI_GGML_Q4_K    12
#define TRIPI_GGML_Q5_K    13
#define TRIPI_GGML_Q6_K    14
#define TRIPI_GGML_IQ2_XXS 16
#define TRIPI_GGML_IQ2_XS  17
#define TRIPI_GGML_IQ3_XXS 18
#define TRIPI_GGML_IQ4_NL  20
#define TRIPI_GGML_IQ3_S   21
#define TRIPI_GGML_IQ2_S   22
#define TRIPI_GGML_IQ4_XS  23
#define TRIPI_GGML_IQ1_M   29
#define TRIPI_GGML_BF16    30
#define TRIPI_GGML_TQ1_0   34
#define TRIPI_GGML_MXFP4   39
#define TRIPI_GGML_Q2_0    42
#define TRIPI_GGML_PQ2_0   142

static const int8_t TRIPI_KVALUES_MXFP4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

static inline float tripi_e8m0_to_fp32_half(uint8_t x) {
    uint32_t bits;
    if (x == 255u) return 0.0f;
    if (x < 2u) bits = 0x00200000u << x;
    else bits = ((uint32_t)(x - 1u)) << 23;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static inline float tripi_dot_mxfp4_f32_1row(const uint8_t * restrict w, const float * restrict x, int K) {
    const int nb = K / 32;
    const int8x16_t lut = vld1q_s8(TRIPI_KVALUES_MXFP4);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float total = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = w + (size_t)b * 17u;
        const float d = tripi_e8m0_to_fp32_half(blk[0]);
        uint8x16_t raw = vld1q_u8(blk + 1);
        int8x16_t lo8 = vqtbl1q_s8(lut, vandq_u8(raw, mask));
        int8x16_t hi8 = vqtbl1q_s8(lut, vshrq_n_u8(raw, 4));
        const float *xb = x + (size_t)b * 32u;
        int16x8_t l0 = vmovl_s8(vget_low_s8(lo8)), l1 = vmovl_s8(vget_high_s8(lo8));
        int16x8_t h0 = vmovl_s8(vget_low_s8(hi8)), h1 = vmovl_s8(vget_high_s8(hi8));
        float32x4_t a0 = vmulq_f32(vld1q_f32(xb +  0), vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0))));
        float32x4_t a1 = vmulq_f32(vld1q_f32(xb +  4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(l0))));
        a0 = vfmaq_f32(a0, vld1q_f32(xb +  8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(l1))));
        a1 = vfmaq_f32(a1, vld1q_f32(xb + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(l1))));
        a0 = vfmaq_f32(a0, vld1q_f32(xb + 16), vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))));
        a1 = vfmaq_f32(a1, vld1q_f32(xb + 20), vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0))));
        a0 = vfmaq_f32(a0, vld1q_f32(xb + 24), vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))));
        a1 = vfmaq_f32(a1, vld1q_f32(xb + 28), vcvtq_f32_s32(vmovl_s16(vget_high_s16(h1))));
        total += d * vaddvq_f32(vaddq_f32(a0, a1));
    }
    return total;
}

static inline float tripi_bf16_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline void tripi_iq2xxs_unpack64(const uint8_t * restrict q2_bytes, int8x16_t w4[4], int32_t *sc0, int32_t *sc1);
static inline void tripi_iq3xxs_unpack64(const uint8_t * restrict q3, const uint8_t * restrict gas, int8x16_t w4[4], int32_t *sc0, int32_t *sc1);
static inline void tripi_iq3s_unpack64(
    const uint8_t * restrict qs, const uint8_t * restrict qh, const uint8_t * restrict signs_b,
    uint8_t sc_byte, int8x16_t w4[4], int32_t *sc0, int32_t *sc1
);
static inline void tripi_iq2s_unpack64(
    const uint8_t * restrict qs, const uint8_t * restrict qh, const uint8_t * restrict signs_b,
    const uint8_t * restrict scales, int8x16_t w4[4], int32_t sc4[4]
);
static inline void tripi_iq2xs_unpack64(
    const uint8_t * restrict qs_bytes, const uint8_t * restrict scales,
    int8x16_t w4[4], int32_t sc4[4]
);
static inline void tripi_iq1m_unpack64(
    const uint8_t * restrict qs, const uint8_t * restrict qh, uint16_t sc_word,
    int8x16_t w4[4], int32_t sc4[4]
);

static inline float tripi_fp16_to_f32(uint16_t h) {
    __fp16 f;
    memcpy(&f, &h, 2);
    return (float)f;
}

static inline uint16_t tripi_f32_to_fp16(float x) {
    __fp16 f = (__fp16)x;
    uint16_t h;
    memcpy(&h, &f, 2);
    return h;
}

// ============================================================================
// Quantized activation formats: Q8_K (256-elem super-block) & Q8_0 (32-elem)
// ============================================================================
typedef struct __attribute__((aligned(64))) {
    float   d;
    int8_t  qs[256];
    int16_t bsums[16];  // sum of each 16-elem chunk
    int32_t bsum32[8];  // sum of each 32-elem chunk
} TriPiQ8KBlock;

typedef struct __attribute__((aligned(64))) {
    float  d;
    int8_t qs[32];
} TriPiQ80Block;

static inline void tripi_quant_row_q8_k(const float * restrict x, int K, TriPiQ8KBlock * restrict out) {
    const int nb = K / 256;
    for (int b = 0; b < nb; b++) {
        const float *xb = x + b * 256;
        float32x4_t vmax0 = vdupq_n_f32(0.0f);
        float32x4_t vmax1 = vdupq_n_f32(0.0f);
        for (int i = 0; i < 256; i += 8) {
            vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(xb + i)));
            vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(xb + i + 4)));
        }
        float amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
        if (amax == 0.0f) {
            out[b].d = 0.0f;
            memset(out[b].qs, 0, 256);
            memset(out[b].bsums, 0, sizeof(out[b].bsums));
            memset(out[b].bsum32, 0, sizeof(out[b].bsum32));
            continue;
        }
        const float id = 127.0f / amax;
        out[b].d = amax / 127.0f;
        const float32x4_t vid = vdupq_n_f32(id);
        for (int j = 0; j < 16; j++) {
            const float *xj = xb + j * 16;
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj + 0), vid));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj + 4), vid));
            int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj + 8), vid));
            int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj + 12), vid));
            int16x8_t h0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            int16x8_t h1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            int8x16_t qv = vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1));
            vst1q_s8(out[b].qs + j * 16, qv);
            int16x8_t s16 = vpaddlq_s8(qv);
            out[b].bsums[j] = (int16_t)vaddvq_s16(s16);
        }
        for (int g = 0; g < 8; g++) {
            out[b].bsum32[g] = (int32_t)out[b].bsums[2 * g] + (int32_t)out[b].bsums[2 * g + 1];
        }
    }
}

static inline void tripi_quant_row_q8_0(const float * restrict x, int K, TriPiQ80Block * restrict out) {
    const int nb = K / 32;
    for (int b = 0; b < nb; b++) {
        const float *xb = x + b * 32;
        float32x4_t v0 = vabsq_f32(vld1q_f32(xb + 0));
        float32x4_t v1 = vabsq_f32(vld1q_f32(xb + 4));
        float32x4_t v2 = vabsq_f32(vld1q_f32(xb + 8));
        float32x4_t v3 = vabsq_f32(vld1q_f32(xb + 12));
        float32x4_t v4 = vabsq_f32(vld1q_f32(xb + 16));
        float32x4_t v5 = vabsq_f32(vld1q_f32(xb + 20));
        float32x4_t v6 = vabsq_f32(vld1q_f32(xb + 24));
        float32x4_t v7 = vabsq_f32(vld1q_f32(xb + 28));
        float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vmaxq_f32(v0, v1), vmaxq_f32(v2, v3)),
                                          vmaxq_f32(vmaxq_f32(v4, v5), vmaxq_f32(v6, v7))));
        if (amax == 0.0f) {
            out[b].d = 0.0f;
            memset(out[b].qs, 0, 32);
            continue;
        }
        const float id = 127.0f / amax;
        out[b].d = amax / 127.0f;
        const float32x4_t vid = vdupq_n_f32(id);
        for (int j = 0; j < 2; j++) {
            const float *xj = xb + j * 16;
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj + 0), vid));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj + 4), vid));
            int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj + 8), vid));
            int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj + 12), vid));
            int16x8_t h0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            int16x8_t h1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            vst1q_s8(out[b].qs + j * 16, vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)));
        }
    }
}

// ============================================================================
// Q4_K (144 B / 256 weights): 1-row and 4-row simultaneous SDOT microkernels
// ============================================================================
static inline void tripi_q4k_unpack_sc(const uint8_t * restrict sc, uint8_t s[8], uint8_t m[8]) {
    s[0] = sc[0] & 63; m[0] = sc[4] & 63;
    s[1] = sc[1] & 63; m[1] = sc[5] & 63;
    s[2] = sc[2] & 63; m[2] = sc[6] & 63;
    s[3] = sc[3] & 63; m[3] = sc[7] & 63;
    s[4] = (sc[8]  & 0x0F) | ((sc[0] >> 6) << 4);
    m[4] = (sc[8]  >> 4)   | ((sc[4] >> 6) << 4);
    s[5] = (sc[9]  & 0x0F) | ((sc[1] >> 6) << 4);
    m[5] = (sc[9]  >> 4)   | ((sc[5] >> 6) << 4);
    s[6] = (sc[10] & 0x0F) | ((sc[2] >> 6) << 4);
    m[6] = (sc[10] >> 4)   | ((sc[6] >> 6) << 4);
    s[7] = (sc[11] & 0x0F) | ((sc[3] >> 6) << 4);
    m[7] = (sc[11] >> 4)   | ((sc[7] >> 6) << 4);
}

static inline float tripi_dot_q4k_q8k_1row(const uint8_t * restrict w, const TriPiQ8KBlock * restrict x, int nb) {
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float sumf = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb = w + (size_t)b * 144;
        __builtin_prefetch(wb + 288, 0, 1);
        uint16_t hd, hdm;
        memcpy(&hd, wb, 2);
        memcpy(&hdm, wb + 2, 2);
        const float d = tripi_fp16_to_f32(hd) * x[b].d;
        const float dmin = tripi_fp16_to_f32(hdm) * x[b].d;
        uint8_t s[8], m[8];
        tripi_q4k_unpack_sc(wb + 4, s, m);
        const uint8_t *qs = wb + 16;
        const int8_t *qx = x[b].qs;
        int32_t isum = 0;
        int32_t msum = 0;
        for (int g = 0; g < 4; g++) {
            uint8x16_t q0 = vld1q_u8(qs + g * 32);
            uint8x16_t q1 = vld1q_u8(qs + g * 32 + 16);
            int8x16_t lo0 = vreinterpretq_s8_u8(vandq_u8(q0, mask));
            int8x16_t lo1 = vreinterpretq_s8_u8(vandq_u8(q1, mask));
            int8x16_t hi0 = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
            int8x16_t hi1 = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));
            int32x4_t acc_lo = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo0, vld1q_s8(qx + g * 64 + 0)),
                                         lo1, vld1q_s8(qx + g * 64 + 16));
            int32x4_t acc_hi = vdotq_s32(vdotq_s32(vdupq_n_s32(0), hi0, vld1q_s8(qx + g * 64 + 32)),
                                         hi1, vld1q_s8(qx + g * 64 + 48));
            isum += (int32_t)s[2 * g] * vaddvq_s32(acc_lo) + (int32_t)s[2 * g + 1] * vaddvq_s32(acc_hi);
            msum += (int32_t)m[2 * g] * x[b].bsum32[2 * g] + (int32_t)m[2 * g + 1] * x[b].bsum32[2 * g + 1];
        }
        sumf += d * (float)isum - dmin * (float)msum;
    }
    return sumf;
}

static inline void tripi_dot_q4k_q8k_4rows(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    const uint8_t * restrict w2, const uint8_t * restrict w3,
    const TriPiQ8KBlock * restrict x, int nb, float out[4]
) {
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int b = 0; b < nb; b++) {
        const size_t off = (size_t)b * 144;
        const uint8_t *wb0 = w0 + off, *wb1 = w1 + off, *wb2 = w2 + off, *wb3 = w3 + off;
        __builtin_prefetch(wb0 + 432, 0, 1);
        __builtin_prefetch(wb1 + 432, 0, 1);
        __builtin_prefetch(wb2 + 432, 0, 1);
        __builtin_prefetch(wb3 + 432, 0, 1);
        const float dx = x[b].d;
        const int8_t *qx = x[b].qs;
        const int32_t *bm = x[b].bsum32;
        uint8_t sc0[8], mn0[8], sc1[8], mn1[8], sc2[8], mn2[8], sc3[8], mn3[8];
        tripi_q4k_unpack_sc(wb0 + 4, sc0, mn0);
        tripi_q4k_unpack_sc(wb1 + 4, sc1, mn1);
        tripi_q4k_unpack_sc(wb2 + 4, sc2, mn2);
        tripi_q4k_unpack_sc(wb3 + 4, sc3, mn3);
        int32x4_t vs0 = vdupq_n_s32(0), vs1 = vdupq_n_s32(0), vs2 = vdupq_n_s32(0), vs3 = vdupq_n_s32(0);
        int32_t ms0 = 0, ms1 = 0, ms2 = 0, ms3 = 0;
        for (int g = 0; g < 4; g++) {
            int8x16_t x0 = vld1q_s8(qx + g * 64 + 0);
            int8x16_t x1 = vld1q_s8(qx + g * 64 + 16);
            int8x16_t x2 = vld1q_s8(qx + g * 64 + 32);
            int8x16_t x3 = vld1q_s8(qx + g * 64 + 48);
            const int g2 = 2 * g;
            const int32_t bm_a = bm[g2], bm_b = bm[g2 + 1];
            #define Q4K_ONE(WB, SC, MN, VS, MS) do { \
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
            Q4K_ONE(wb0, sc0, mn0, vs0, ms0);
            Q4K_ONE(wb1, sc1, mn1, vs1, ms1);
            Q4K_ONE(wb2, sc2, mn2, vs2, ms2);
            Q4K_ONE(wb3, sc3, mn3, vs3, ms3);
            #undef Q4K_ONE
        }
        uint16_t d0, m0, d1, m1, d2, m2, d3, m3;
        memcpy(&d0, wb0, 2); memcpy(&m0, wb0 + 2, 2);
        memcpy(&d1, wb1, 2); memcpy(&m1, wb1 + 2, 2);
        memcpy(&d2, wb2, 2); memcpy(&m2, wb2 + 2, 2);
        memcpy(&d3, wb3, 2); memcpy(&m3, wb3 + 2, 2);
        s0 += dx * (tripi_fp16_to_f32(d0) * (float)vaddvq_s32(vs0) - tripi_fp16_to_f32(m0) * (float)ms0);
        s1 += dx * (tripi_fp16_to_f32(d1) * (float)vaddvq_s32(vs1) - tripi_fp16_to_f32(m1) * (float)ms1);
        s2 += dx * (tripi_fp16_to_f32(d2) * (float)vaddvq_s32(vs2) - tripi_fp16_to_f32(m2) * (float)ms2);
        s3 += dx * (tripi_fp16_to_f32(d3) * (float)vaddvq_s32(vs3) - tripi_fp16_to_f32(m3) * (float)ms3);
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

// ============================================================================
// Q6_K (210 B / 256 weights): 1-row & 4-row simultaneous zero-sub SDOT
// ============================================================================
static inline float tripi_dot_q6k_q8k_1row(const uint8_t * restrict w, const TriPiQ8KBlock * restrict x, int nb) {
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const uint8x16_t m2 = vdupq_n_u8(0x03);
    float sumf = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb = w + (size_t)b * 210;
        __builtin_prefetch(wb + 420, 0, 1);
        const uint8_t *ql = wb;
        const uint8_t *qh = wb + 128;
        const int8_t  *sc = (const int8_t *)(wb + 192);
        uint16_t hd;
        memcpy(&hd, wb + 208, 2);
        const float d = tripi_fp16_to_f32(hd) * x[b].d;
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
                uint8x16_t ql_a = vld1q_u8(qln + half * 16);
                uint8x16_t ql_b = vld1q_u8(qln + 32 + half * 16);
                uint8x16_t qhv  = vld1q_u8(qhn + half * 16);
                int8x16_t u1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql_a, m4), vshlq_n_u8(vandq_u8(qhv, m2), 4)));
                int8x16_t u2 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql_b, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), m2), 4)));
                int8x16_t u3 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql_a, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), m2), 4)));
                int8x16_t u4 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql_b, 4), vshlq_n_u8(vshrq_n_u8(qhv, 6), 4)));
                int32_t d1 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), u1, vld1q_s8(qxn + 0  + half * 16))) - 32 * (int32_t)bsn[0 + half];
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

static inline void tripi_dot_q6k_q8k_4rows(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    const uint8_t * restrict w2, const uint8_t * restrict w3,
    const TriPiQ8KBlock * restrict x, int nb, float out[4]
) {
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const uint8x16_t m2 = vdupq_n_u8(0x03);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int b = 0; b < nb; b++) {
        const size_t off = (size_t)b * 210;
        const uint8_t *wb0 = w0 + off, *wb1 = w1 + off, *wb2 = w2 + off, *wb3 = w3 + off;
        __builtin_prefetch(wb0 + 630, 0, 1);
        __builtin_prefetch(wb1 + 630, 0, 1);
        __builtin_prefetch(wb2 + 630, 0, 1);
        __builtin_prefetch(wb3 + 630, 0, 1);
        const float dx = x[b].d;
        const int8_t  *qx = x[b].qs;
        const int16_t *bs = x[b].bsums;
        int32x4_t vs0 = vdupq_n_s32(0), vs1 = vdupq_n_s32(0), vs2 = vdupq_n_s32(0), vs3 = vdupq_n_s32(0);
        int32_t bs0 = 0, bs1 = 0, bs2 = 0, bs3 = 0;
        for (int n = 0; n < 2; n++) {
            const int8_t  *qxn = qx + n * 128;
            const int16_t *bsn = bs + n * 8;
            for (int half = 0; half < 2; half++) {
                int8x16_t x1 = vld1q_s8(qxn + 0  + half * 16);
                int8x16_t x2 = vld1q_s8(qxn + 32 + half * 16);
                int8x16_t x3 = vld1q_s8(qxn + 64 + half * 16);
                int8x16_t x4 = vld1q_s8(qxn + 96 + half * 16);
                const int32_t b1 = 32 * (int32_t)bsn[0 + half];
                const int32_t b2 = 32 * (int32_t)bsn[2 + half];
                const int32_t b3 = 32 * (int32_t)bsn[4 + half];
                const int32_t b4 = 32 * (int32_t)bsn[6 + half];
                #define Q6K_ONE(WB, VS, BS) do { \
                    const uint8_t *qln_ = (WB) + n * 64; \
                    const uint8_t *qhn_ = (WB) + 128 + n * 32; \
                    const int8_t  *scn_ = (const int8_t *)((WB) + 192 + n * 8); \
                    uint8x16_t qla_ = vld1q_u8(qln_ + half * 16); \
                    uint8x16_t qlb_ = vld1q_u8(qln_ + 32 + half * 16); \
                    uint8x16_t qhv_ = vld1q_u8(qhn_ + half * 16); \
                    int8x16_t u1_ = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qla_, m4), vshlq_n_u8(vandq_u8(qhv_, m2), 4))); \
                    int8x16_t u2_ = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qlb_, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv_, 2), m2), 4))); \
                    int8x16_t u3_ = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qla_, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv_, 4), m2), 4))); \
                    int8x16_t u4_ = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qlb_, 4), vshlq_n_u8(vshrq_n_u8(qhv_, 6), 4))); \
                    int32_t sc0_ = (int32_t)scn_[0 + half], sc1_ = (int32_t)scn_[2 + half]; \
                    int32_t sc2_ = (int32_t)scn_[4 + half], sc3_ = (int32_t)scn_[6 + half]; \
                    (VS) = vmlaq_n_s32((VS), vdotq_s32(vdupq_n_s32(0), u1_, x1), sc0_); \
                    (VS) = vmlaq_n_s32((VS), vdotq_s32(vdupq_n_s32(0), u2_, x2), sc1_); \
                    (VS) = vmlaq_n_s32((VS), vdotq_s32(vdupq_n_s32(0), u3_, x3), sc2_); \
                    (VS) = vmlaq_n_s32((VS), vdotq_s32(vdupq_n_s32(0), u4_, x4), sc3_); \
                    (BS) += sc0_ * b1 + sc1_ * b2 + sc2_ * b3 + sc3_ * b4; \
                } while (0)
                Q6K_ONE(wb0, vs0, bs0);
                Q6K_ONE(wb1, vs1, bs1);
                Q6K_ONE(wb2, vs2, bs2);
                Q6K_ONE(wb3, vs3, bs3);
                #undef Q6K_ONE
            }
        }
        uint16_t d0, d1, d2, d3;
        memcpy(&d0, wb0 + 208, 2); memcpy(&d1, wb1 + 208, 2);
        memcpy(&d2, wb2 + 208, 2); memcpy(&d3, wb3 + 208, 2);
        s0 += dx * tripi_fp16_to_f32(d0) * (float)(vaddvq_s32(vs0) - bs0);
        s1 += dx * tripi_fp16_to_f32(d1) * (float)(vaddvq_s32(vs1) - bs1);
        s2 += dx * tripi_fp16_to_f32(d2) * (float)(vaddvq_s32(vs2) - bs2);
        s3 += dx * tripi_fp16_to_f32(d3) * (float)(vaddvq_s32(vs3) - bs3);
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

// ============================================================================
// Q8_0 (34 B / 32 weights): 1-row & 4-row simultaneous SDOT
// ============================================================================
static inline float tripi_dot_q8_0_1row(const uint8_t * restrict w, const TriPiQ80Block * restrict x, int nb) {
    float sumf = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb = w + (size_t)b * 34;
        uint16_t hd;
        memcpy(&hd, wb, 2);
        const int8_t *wq = (const int8_t *)(wb + 2);
        int32x4_t acc = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(wq), vld1q_s8(x[b].qs)),
                                  vld1q_s8(wq + 16), vld1q_s8(x[b].qs + 16));
        sumf += tripi_fp16_to_f32(hd) * x[b].d * (float)vaddvq_s32(acc);
    }
    return sumf;
}

static inline void tripi_dot_q8_0_4rows(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    const uint8_t * restrict w2, const uint8_t * restrict w3,
    const TriPiQ80Block * restrict x, int nb, float out[4]
) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int b = 0; b < nb; b++) {
        const size_t off = (size_t)b * 34;
        const uint8_t *wb0 = w0 + off, *wb1 = w1 + off, *wb2 = w2 + off, *wb3 = w3 + off;
        __builtin_prefetch(wb0 + 272, 0, 1);
        __builtin_prefetch(wb1 + 272, 0, 1);
        __builtin_prefetch(wb2 + 272, 0, 1);
        __builtin_prefetch(wb3 + 272, 0, 1);
        int8x16_t xa = vld1q_s8(x[b].qs);
        int8x16_t xb = vld1q_s8(x[b].qs + 16);
        const float dx = x[b].d;
        uint16_t d0, d1, d2, d3;
        memcpy(&d0, wb0, 2); memcpy(&d1, wb1, 2);
        memcpy(&d2, wb2, 2); memcpy(&d3, wb3, 2);
        int32x4_t a0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8((const int8_t *)(wb0 + 2)), xa), vld1q_s8((const int8_t *)(wb0 + 18)), xb);
        int32x4_t a1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8((const int8_t *)(wb1 + 2)), xa), vld1q_s8((const int8_t *)(wb1 + 18)), xb);
        int32x4_t a2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8((const int8_t *)(wb2 + 2)), xa), vld1q_s8((const int8_t *)(wb2 + 18)), xb);
        int32x4_t a3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8((const int8_t *)(wb3 + 2)), xa), vld1q_s8((const int8_t *)(wb3 + 18)), xb);
        s0 += dx * tripi_fp16_to_f32(d0) * (float)vaddvq_s32(a0);
        s1 += dx * tripi_fp16_to_f32(d1) * (float)vaddvq_s32(a1);
        s2 += dx * tripi_fp16_to_f32(d2) * (float)vaddvq_s32(a2);
        s3 += dx * tripi_fp16_to_f32(d3) * (float)vaddvq_s32(a3);
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

// ============================================================================
// IQ4_NL (18 B / 32 weights): 1-cycle ARM NEON vqtbl1q_s8 + SDOT
// ============================================================================
static const int8_t TRIPI_IQ4NL_LUT[16] __attribute__((aligned(16))) = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static inline float tripi_dot_iq4nl_1row(const uint8_t * restrict w, const TriPiQ80Block * restrict x, int nb) {
    const int8x16_t lut = vld1q_s8(TRIPI_IQ4NL_LUT);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float sumf = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb = w + (size_t)b * 18;
        uint16_t hd;
        memcpy(&hd, wb, 2);
        uint8x16_t q = vld1q_u8(wb + 2);
        int8x16_t wlo = vqtbl1q_s8(lut, vandq_u8(q, mask));
        int8x16_t whi = vqtbl1q_s8(lut, vshrq_n_u8(q, 4));
        int32x4_t acc = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wlo, vld1q_s8(x[b].qs)),
                                  whi, vld1q_s8(x[b].qs + 16));
        sumf += tripi_fp16_to_f32(hd) * x[b].d * (float)vaddvq_s32(acc);
    }
    return sumf;
}

static inline void tripi_dot_iq4nl_4rows(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    const uint8_t * restrict w2, const uint8_t * restrict w3,
    const TriPiQ80Block * restrict x, int nb, float out[4]
) {
    const int8x16_t lut = vld1q_s8(TRIPI_IQ4NL_LUT);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float32x4_t vout = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; b++) {
        const size_t off = (size_t)b * 18;
        const uint8_t *wb0 = w0 + off, *wb1 = w1 + off, *wb2 = w2 + off, *wb3 = w3 + off;
        int8x16_t xa = vld1q_s8(x[b].qs);
        int8x16_t xb = vld1q_s8(x[b].qs + 16);
        const float dx = x[b].d;
        __fp16 d4[4];
        memcpy(&d4[0], wb0, 2); memcpy(&d4[1], wb1, 2);
        memcpy(&d4[2], wb2, 2); memcpy(&d4[3], wb3, 2);
        float32x4_t vd = vcvt_f32_f16(vld1_f16(d4));
        uint8x16_t q0 = vld1q_u8(wb0 + 2);
        int32x4_t a0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(q0, mask)), xa),
                                 vqtbl1q_s8(lut, vshrq_n_u8(q0, 4)), xb);
        uint8x16_t q1 = vld1q_u8(wb1 + 2);
        int32x4_t a1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(q1, mask)), xa),
                                 vqtbl1q_s8(lut, vshrq_n_u8(q1, 4)), xb);
        uint8x16_t q2 = vld1q_u8(wb2 + 2);
        int32x4_t a2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(q2, mask)), xa),
                                 vqtbl1q_s8(lut, vshrq_n_u8(q2, 4)), xb);
        uint8x16_t q3 = vld1q_u8(wb3 + 2);
        int32x4_t a3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(q3, mask)), xa),
                                 vqtbl1q_s8(lut, vshrq_n_u8(q3, 4)), xb);
        int32x4_t sums = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
        vout = vfmaq_f32(vout, vcvtq_f32_s32(sums), vmulq_n_f32(vd, dx));
    }
    vst1q_f32(out, vout);
}

// ============================================================================
// Q3_K (110 B / 256 weights): 1-row, 4-row, and M=8 batched SDOT (SmallThinker)
// ============================================================================
static inline void tripi_q3k_unpack_sc(const uint8_t * restrict sc_raw, int8_t scales[16]) {
    uint32_t aux[4];
    memcpy(aux, sc_raw, 12);
    const uint32_t kmask1 = 0x03030303u;
    const uint32_t kmask2 = 0x0f0f0f0fu;
    uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    memcpy(scales, aux, 16);
}

static inline float tripi_dot_q3k_q8k_1row(const uint8_t * restrict w, const TriPiQ8KBlock * restrict x, int nb) {
    const uint8x16_t m2 = vdupq_n_u8(0x03);
    const int8x16_t  v4 = vdupq_n_s8(4);
    float sumf = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb = w + (size_t)b * 110;
        __builtin_prefetch(wb + 220, 0, 1);
        const uint8_t *hm = wb;
        const uint8_t *qs = wb + 32;
        uint16_t hd;
        memcpy(&hd, wb + 108, 2);
        const float d = tripi_fp16_to_f32(hd) * x[b].d;
        int8_t scales[16];
        tripi_q3k_unpack_sc(wb + 96, scales);

        int32_t isum = 0;
        int is = 0;
        uint8_t mbit = 1;
        const int8_t *qx = x[b].qs;
        for (int n = 0; n < 2; n++) {
            const uint8_t *qsn = qs + n * 32;
            const int8_t  *qxn = qx + n * 128;
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                const uint8x16_t vm = vdupq_n_u8(mbit);
                for (int half = 0; half < 2; half++) {
                    uint8x16_t qv = vandq_u8(vshlq_u8(vld1q_u8(qsn + half * 16), vdupq_n_s8((int8_t)(-shift))), m2);
                    uint8x16_t hv = vtstq_u8(vld1q_u8(hm + half * 16), vm);
                    int8x16_t sub4 = vreinterpretq_s8_u8(vbicq_u8(vreinterpretq_u8_s8(v4), hv));
                    int8x16_t wv = vsubq_s8(vreinterpretq_s8_u8(qv), sub4);
                    int32_t dp = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), wv, vld1q_s8(qxn + j * 32 + half * 16)));
                    isum += (int32_t)(scales[is++] - 32) * dp;
                }
                shift += 2;
                mbit <<= 1;
            }
        }
        sumf += d * (float)isum;
    }
    return sumf;
}

// Hoisted half-outer fast native Q3_K 4-row SDOT: loads hmask 1x & qs 1x per half, NEON lane-scaled MLA!
static inline void tripi_dot_q3k_q8k_4rows(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    const uint8_t * restrict w2, const uint8_t * restrict w3,
    const TriPiQ8KBlock * restrict x, int nb, float out[4]
) {
    const uint8x16_t m2 = vdupq_n_u8(0x03);
    const uint8x16_t v4 = vdupq_n_u8(4);
    const int8x16_t v32 = vdupq_n_s8(32);
    float32x4_t vout = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; b++) {
        const size_t off = (size_t)b * 110;
        const uint8_t *wb0 = w0 + off, *wb1 = w1 + off, *wb2 = w2 + off, *wb3 = w3 + off;
        __builtin_prefetch(wb0 + 220, 0, 1);
        __builtin_prefetch(wb1 + 220, 0, 1);
        __builtin_prefetch(wb2 + 220, 0, 1);
        __builtin_prefetch(wb3 + 220, 0, 1);
        int8_t sc0[16], sc1[16], sc2[16], sc3[16];
        tripi_q3k_unpack_sc(wb0 + 96, sc0);
        tripi_q3k_unpack_sc(wb1 + 96, sc1);
        tripi_q3k_unpack_sc(wb2 + 96, sc2);
        tripi_q3k_unpack_sc(wb3 + 96, sc3);
        // Subtract 32 in SIMD and deinterleave even (half=0) / odd (half=1) scales!
        int8x16_t s8_0 = vsubq_s8(vld1q_s8(sc0), v32), s8_1 = vsubq_s8(vld1q_s8(sc1), v32);
        int8x16_t s8_2 = vsubq_s8(vld1q_s8(sc2), v32), s8_3 = vsubq_s8(vld1q_s8(sc3), v32);
        int8x16_t de0 = vuzp1q_s8(s8_0, vdupq_n_s8(0)), do0 = vuzp2q_s8(s8_0, vdupq_n_s8(0));
        int8x16_t de1 = vuzp1q_s8(s8_1, vdupq_n_s8(0)), do1 = vuzp2q_s8(s8_1, vdupq_n_s8(0));
        int8x16_t de2 = vuzp1q_s8(s8_2, vdupq_n_s8(0)), do2 = vuzp2q_s8(s8_2, vdupq_n_s8(0));
        int8x16_t de3 = vuzp1q_s8(s8_3, vdupq_n_s8(0)), do3 = vuzp2q_s8(s8_3, vdupq_n_s8(0));

        int32x4_t vs0 = vdupq_n_s32(0), vs1 = vdupq_n_s32(0), vs2 = vdupq_n_s32(0), vs3 = vdupq_n_s32(0);
        const int8_t *qx = x[b].qs;

        #define Q3K_SUB(QV, SUB, XV, SVEC, LANE, VS) do { \
            int8x16_t wv_ = vsubq_s8(vreinterpretq_s8_u8((QV)), vreinterpretq_s8_u8((SUB))); \
            (VS) = vmlaq_laneq_s32((VS), vdotq_s32(vdupq_n_s32(0), wv_, (XV)), (SVEC), (LANE)); \
        } while (0)

        for (int half = 0; half < 2; half++) {
            uint8x16_t hm0 = vmvnq_u8(vld1q_u8(wb0 + half * 16));
            uint8x16_t hm1 = vmvnq_u8(vld1q_u8(wb1 + half * 16));
            uint8x16_t hm2 = vmvnq_u8(vld1q_u8(wb2 + half * 16));
            uint8x16_t hm3 = vmvnq_u8(vld1q_u8(wb3 + half * 16));
            int16x8_t sh0 = vmovl_s8(vget_low_s8(half == 0 ? de0 : do0));
            int16x8_t sh1 = vmovl_s8(vget_low_s8(half == 0 ? de1 : do1));
            int16x8_t sh2 = vmovl_s8(vget_low_s8(half == 0 ? de2 : do2));
            int16x8_t sh3 = vmovl_s8(vget_low_s8(half == 0 ? de3 : do3));
            // n = 0 (bits 0..3 of hm, qs + 32)
            {
                int32x4_t sv0 = vmovl_s16(vget_low_s16(sh0)), sv1 = vmovl_s16(vget_low_s16(sh1));
                int32x4_t sv2 = vmovl_s16(vget_low_s16(sh2)), sv3 = vmovl_s16(vget_low_s16(sh3));
                uint8x16_t q0 = vld1q_u8(wb0 + 32 + half * 16), q1 = vld1q_u8(wb1 + 32 + half * 16);
                uint8x16_t q2 = vld1q_u8(wb2 + 32 + half * 16), q3 = vld1q_u8(wb3 + 32 + half * 16);
                int8x16_t xv;
                xv = vld1q_s8(qx + 0 + half * 16);
                Q3K_SUB(vandq_u8(q0, m2), vandq_u8(vshlq_n_u8(hm0, 2), v4), xv, sv0, 0, vs0);
                Q3K_SUB(vandq_u8(q1, m2), vandq_u8(vshlq_n_u8(hm1, 2), v4), xv, sv1, 0, vs1);
                Q3K_SUB(vandq_u8(q2, m2), vandq_u8(vshlq_n_u8(hm2, 2), v4), xv, sv2, 0, vs2);
                Q3K_SUB(vandq_u8(q3, m2), vandq_u8(vshlq_n_u8(hm3, 2), v4), xv, sv3, 0, vs3);
                xv = vld1q_s8(qx + 32 + half * 16);
                Q3K_SUB(vandq_u8(vshrq_n_u8(q0, 2), m2), vandq_u8(vshlq_n_u8(hm0, 1), v4), xv, sv0, 1, vs0);
                Q3K_SUB(vandq_u8(vshrq_n_u8(q1, 2), m2), vandq_u8(vshlq_n_u8(hm1, 1), v4), xv, sv1, 1, vs1);
                Q3K_SUB(vandq_u8(vshrq_n_u8(q2, 2), m2), vandq_u8(vshlq_n_u8(hm2, 1), v4), xv, sv2, 1, vs2);
                Q3K_SUB(vandq_u8(vshrq_n_u8(q3, 2), m2), vandq_u8(vshlq_n_u8(hm3, 1), v4), xv, sv3, 1, vs3);
                xv = vld1q_s8(qx + 64 + half * 16);
                Q3K_SUB(vandq_u8(vshrq_n_u8(q0, 4), m2), vandq_u8(hm0, v4), xv, sv0, 2, vs0);
                Q3K_SUB(vandq_u8(vshrq_n_u8(q1, 4), m2), vandq_u8(hm1, v4), xv, sv1, 2, vs1);
                Q3K_SUB(vandq_u8(vshrq_n_u8(q2, 4), m2), vandq_u8(hm2, v4), xv, sv2, 2, vs2);
                Q3K_SUB(vandq_u8(vshrq_n_u8(q3, 4), m2), vandq_u8(hm3, v4), xv, sv3, 2, vs3);
                xv = vld1q_s8(qx + 96 + half * 16);
                Q3K_SUB(vshrq_n_u8(q0, 6), vandq_u8(vshrq_n_u8(hm0, 1), v4), xv, sv0, 3, vs0);
                Q3K_SUB(vshrq_n_u8(q1, 6), vandq_u8(vshrq_n_u8(hm1, 1), v4), xv, sv1, 3, vs1);
                Q3K_SUB(vshrq_n_u8(q2, 6), vandq_u8(vshrq_n_u8(hm2, 1), v4), xv, sv2, 3, vs2);
                Q3K_SUB(vshrq_n_u8(q3, 6), vandq_u8(vshrq_n_u8(hm3, 1), v4), xv, sv3, 3, vs3);
            }
            // n = 1 (bits 4..7 of hm, qs + 64)
            {
                int32x4_t sv0 = vmovl_s16(vget_high_s16(sh0)), sv1 = vmovl_s16(vget_high_s16(sh1));
                int32x4_t sv2 = vmovl_s16(vget_high_s16(sh2)), sv3 = vmovl_s16(vget_high_s16(sh3));
                uint8x16_t q0 = vld1q_u8(wb0 + 64 + half * 16), q1 = vld1q_u8(wb1 + 64 + half * 16);
                uint8x16_t q2 = vld1q_u8(wb2 + 64 + half * 16), q3 = vld1q_u8(wb3 + 64 + half * 16);
                int8x16_t xv;
                xv = vld1q_s8(qx + 128 + half * 16);
                Q3K_SUB(vandq_u8(q0, m2), vandq_u8(vshrq_n_u8(hm0, 2), v4), xv, sv0, 0, vs0);
                Q3K_SUB(vandq_u8(q1, m2), vandq_u8(vshrq_n_u8(hm1, 2), v4), xv, sv1, 0, vs1);
                Q3K_SUB(vandq_u8(q2, m2), vandq_u8(vshrq_n_u8(hm2, 2), v4), xv, sv2, 0, vs2);
                Q3K_SUB(vandq_u8(q3, m2), vandq_u8(vshrq_n_u8(hm3, 2), v4), xv, sv3, 0, vs3);
                xv = vld1q_s8(qx + 160 + half * 16);
                Q3K_SUB(vandq_u8(vshrq_n_u8(q0, 2), m2), vandq_u8(vshrq_n_u8(hm0, 3), v4), xv, sv0, 1, vs0);
                Q3K_SUB(vandq_u8(vshrq_n_u8(q1, 2), m2), vandq_u8(vshrq_n_u8(hm1, 3), v4), xv, sv1, 1, vs1);
                Q3K_SUB(vandq_u8(vshrq_n_u8(q2, 2), m2), vandq_u8(vshrq_n_u8(hm2, 3), v4), xv, sv2, 1, vs2);
                Q3K_SUB(vandq_u8(vshrq_n_u8(q3, 2), m2), vandq_u8(vshrq_n_u8(hm3, 3), v4), xv, sv3, 1, vs3);
                xv = vld1q_s8(qx + 192 + half * 16);
                Q3K_SUB(vandq_u8(vshrq_n_u8(q0, 4), m2), vandq_u8(vshrq_n_u8(hm0, 4), v4), xv, sv0, 2, vs0);
                Q3K_SUB(vandq_u8(vshrq_n_u8(q1, 4), m2), vandq_u8(vshrq_n_u8(hm1, 4), v4), xv, sv1, 2, vs1);
                Q3K_SUB(vandq_u8(vshrq_n_u8(q2, 4), m2), vandq_u8(vshrq_n_u8(hm2, 4), v4), xv, sv2, 2, vs2);
                Q3K_SUB(vandq_u8(vshrq_n_u8(q3, 4), m2), vandq_u8(vshrq_n_u8(hm3, 4), v4), xv, sv3, 2, vs3);
                xv = vld1q_s8(qx + 224 + half * 16);
                Q3K_SUB(vshrq_n_u8(q0, 6), vandq_u8(vshrq_n_u8(hm0, 5), v4), xv, sv0, 3, vs0);
                Q3K_SUB(vshrq_n_u8(q1, 6), vandq_u8(vshrq_n_u8(hm1, 5), v4), xv, sv1, 3, vs1);
                Q3K_SUB(vshrq_n_u8(q2, 6), vandq_u8(vshrq_n_u8(hm2, 5), v4), xv, sv2, 3, vs2);
                Q3K_SUB(vshrq_n_u8(q3, 6), vandq_u8(vshrq_n_u8(hm3, 5), v4), xv, sv3, 3, vs3);
            }
        }
        #undef Q3K_SUB

        uint16_t d0, d1, d2, d3;
        memcpy(&d0, wb0 + 108, 2); memcpy(&d1, wb1 + 108, 2);
        memcpy(&d2, wb2 + 108, 2); memcpy(&d3, wb3 + 108, 2);
        float ds[4] = { tripi_fp16_to_f32(d0), tripi_fp16_to_f32(d1), tripi_fp16_to_f32(d2), tripi_fp16_to_f32(d3) };
        int32x4_t sums = vpaddq_s32(vpaddq_s32(vs0, vs1), vpaddq_s32(vs2, vs3));
        vout = vfmaq_f32(vout, vcvtq_f32_s32(sums), vmulq_n_f32(vld1q_f32(ds), x[b].d));
    }
    vst1q_f32(out, vout);
}

// Compact 4-row interleaved Q3K_FAST (464 B / 4 rows x 256 weights = 116 B/row, +5.45% size, 100% bit-exact!)
// Layout per 464-byte quad-block:
//   [0..15]    float d[4]             (pre-converted FP32 superblock scales)
//   [16..79]   int8_t sc[4][16]       (pre-expanded signed scales: [half=0: 8B][half=1: 8B] per row!)
//   [80..207]  uint8_t hm_inv[4][32]  (pre-inverted ~hmask: [half=0: 16B][half=1: 16B] per row)
//   [208..463] uint8_t qs[4][64]      (raw 2-bit lows: [n=0,half=0:16][n=0,half=1:16][n=1,half=0:16][n=1,half=1:16])
static inline void tripi_dot_q3kf_q8k_4rows(
    const uint8_t * restrict quad_w, const TriPiQ8KBlock * restrict x, int nb, float out[4]
) {
    const uint8x16_t m2 = vdupq_n_u8(0x03);
    const uint8x16_t v4 = vdupq_n_u8(4);
    float32x4_t vout = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = quad_w + (size_t)b * 464;
        __builtin_prefetch(blk + 928, 0, 1);
        const float   *dp  = (const float *)blk;
        const int8_t  *scp = (const int8_t *)(blk + 16);
        const uint8_t *hmp = blk + 80;
        const uint8_t *qsp = blk + 208;
        int32x4_t vs0 = vdupq_n_s32(0), vs1 = vdupq_n_s32(0), vs2 = vdupq_n_s32(0), vs3 = vdupq_n_s32(0);
        const int8_t *qx = x[b].qs;

        #define Q3KF_SUB(QV, SUB, XV, SVEC, LANE, VS) do { \
            int8x16_t wv_ = vsubq_s8(vreinterpretq_s8_u8((QV)), vreinterpretq_s8_u8((SUB))); \
            (VS) = vmlaq_laneq_s32((VS), vdotq_s32(vdupq_n_s32(0), wv_, (XV)), (SVEC), (LANE)); \
        } while (0)

        for (int half = 0; half < 2; half++) {
            uint8x16_t hm0 = vld1q_u8(hmp +   0 + half * 16);
            uint8x16_t hm1 = vld1q_u8(hmp +  32 + half * 16);
            uint8x16_t hm2 = vld1q_u8(hmp +  64 + half * 16);
            uint8x16_t hm3 = vld1q_u8(hmp +  96 + half * 16);
            int16x8_t sh0 = vmovl_s8(vld1_s8(scp +  0 + half * 8));
            int16x8_t sh1 = vmovl_s8(vld1_s8(scp + 16 + half * 8));
            int16x8_t sh2 = vmovl_s8(vld1_s8(scp + 32 + half * 8));
            int16x8_t sh3 = vmovl_s8(vld1_s8(scp + 48 + half * 8));
            // n = 0
            {
                int32x4_t sv0 = vmovl_s16(vget_low_s16(sh0)), sv1 = vmovl_s16(vget_low_s16(sh1));
                int32x4_t sv2 = vmovl_s16(vget_low_s16(sh2)), sv3 = vmovl_s16(vget_low_s16(sh3));
                uint8x16_t q0 = vld1q_u8(qsp +   0 + half * 16), q1 = vld1q_u8(qsp +  64 + half * 16);
                uint8x16_t q2 = vld1q_u8(qsp + 128 + half * 16), q3 = vld1q_u8(qsp + 192 + half * 16);
                int8x16_t xv;
                xv = vld1q_s8(qx + 0 + half * 16);
                Q3KF_SUB(vandq_u8(q0, m2), vandq_u8(vshlq_n_u8(hm0, 2), v4), xv, sv0, 0, vs0);
                Q3KF_SUB(vandq_u8(q1, m2), vandq_u8(vshlq_n_u8(hm1, 2), v4), xv, sv1, 0, vs1);
                Q3KF_SUB(vandq_u8(q2, m2), vandq_u8(vshlq_n_u8(hm2, 2), v4), xv, sv2, 0, vs2);
                Q3KF_SUB(vandq_u8(q3, m2), vandq_u8(vshlq_n_u8(hm3, 2), v4), xv, sv3, 0, vs3);
                xv = vld1q_s8(qx + 32 + half * 16);
                Q3KF_SUB(vandq_u8(vshrq_n_u8(q0, 2), m2), vandq_u8(vshlq_n_u8(hm0, 1), v4), xv, sv0, 1, vs0);
                Q3KF_SUB(vandq_u8(vshrq_n_u8(q1, 2), m2), vandq_u8(vshlq_n_u8(hm1, 1), v4), xv, sv1, 1, vs1);
                Q3KF_SUB(vandq_u8(vshrq_n_u8(q2, 2), m2), vandq_u8(vshlq_n_u8(hm2, 1), v4), xv, sv2, 1, vs2);
                Q3KF_SUB(vandq_u8(vshrq_n_u8(q3, 2), m2), vandq_u8(vshlq_n_u8(hm3, 1), v4), xv, sv3, 1, vs3);
                xv = vld1q_s8(qx + 64 + half * 16);
                Q3KF_SUB(vandq_u8(vshrq_n_u8(q0, 4), m2), vandq_u8(hm0, v4), xv, sv0, 2, vs0);
                Q3KF_SUB(vandq_u8(vshrq_n_u8(q1, 4), m2), vandq_u8(hm1, v4), xv, sv1, 2, vs1);
                Q3KF_SUB(vandq_u8(vshrq_n_u8(q2, 4), m2), vandq_u8(hm2, v4), xv, sv2, 2, vs2);
                Q3KF_SUB(vandq_u8(vshrq_n_u8(q3, 4), m2), vandq_u8(hm3, v4), xv, sv3, 2, vs3);
                xv = vld1q_s8(qx + 96 + half * 16);
                Q3KF_SUB(vshrq_n_u8(q0, 6), vandq_u8(vshrq_n_u8(hm0, 1), v4), xv, sv0, 3, vs0);
                Q3KF_SUB(vshrq_n_u8(q1, 6), vandq_u8(vshrq_n_u8(hm1, 1), v4), xv, sv1, 3, vs1);
                Q3KF_SUB(vshrq_n_u8(q2, 6), vandq_u8(vshrq_n_u8(hm2, 1), v4), xv, sv2, 3, vs2);
                Q3KF_SUB(vshrq_n_u8(q3, 6), vandq_u8(vshrq_n_u8(hm3, 1), v4), xv, sv3, 3, vs3);
            }
            // n = 1
            {
                int32x4_t sv0 = vmovl_s16(vget_high_s16(sh0)), sv1 = vmovl_s16(vget_high_s16(sh1));
                int32x4_t sv2 = vmovl_s16(vget_high_s16(sh2)), sv3 = vmovl_s16(vget_high_s16(sh3));
                uint8x16_t q0 = vld1q_u8(qsp +  32 + half * 16), q1 = vld1q_u8(qsp +  96 + half * 16);
                uint8x16_t q2 = vld1q_u8(qsp + 160 + half * 16), q3 = vld1q_u8(qsp + 224 + half * 16);
                int8x16_t xv;
                xv = vld1q_s8(qx + 128 + half * 16);
                Q3KF_SUB(vandq_u8(q0, m2), vandq_u8(vshrq_n_u8(hm0, 2), v4), xv, sv0, 0, vs0);
                Q3KF_SUB(vandq_u8(q1, m2), vandq_u8(vshrq_n_u8(hm1, 2), v4), xv, sv1, 0, vs1);
                Q3KF_SUB(vandq_u8(q2, m2), vandq_u8(vshrq_n_u8(hm2, 2), v4), xv, sv2, 0, vs2);
                Q3KF_SUB(vandq_u8(q3, m2), vandq_u8(vshrq_n_u8(hm3, 2), v4), xv, sv3, 0, vs3);
                xv = vld1q_s8(qx + 160 + half * 16);
                Q3KF_SUB(vandq_u8(vshrq_n_u8(q0, 2), m2), vandq_u8(vshrq_n_u8(hm0, 3), v4), xv, sv0, 1, vs0);
                Q3KF_SUB(vandq_u8(vshrq_n_u8(q1, 2), m2), vandq_u8(vshrq_n_u8(hm1, 3), v4), xv, sv1, 1, vs1);
                Q3KF_SUB(vandq_u8(vshrq_n_u8(q2, 2), m2), vandq_u8(vshrq_n_u8(hm2, 3), v4), xv, sv2, 1, vs2);
                Q3KF_SUB(vandq_u8(vshrq_n_u8(q3, 2), m2), vandq_u8(vshrq_n_u8(hm3, 3), v4), xv, sv3, 1, vs3);
                xv = vld1q_s8(qx + 192 + half * 16);
                Q3KF_SUB(vandq_u8(vshrq_n_u8(q0, 4), m2), vandq_u8(vshrq_n_u8(hm0, 4), v4), xv, sv0, 2, vs0);
                Q3KF_SUB(vandq_u8(vshrq_n_u8(q1, 4), m2), vandq_u8(vshrq_n_u8(hm1, 4), v4), xv, sv1, 2, vs1);
                Q3KF_SUB(vandq_u8(vshrq_n_u8(q2, 4), m2), vandq_u8(vshrq_n_u8(hm2, 4), v4), xv, sv2, 2, vs2);
                Q3KF_SUB(vandq_u8(vshrq_n_u8(q3, 4), m2), vandq_u8(vshrq_n_u8(hm3, 4), v4), xv, sv3, 2, vs3);
                xv = vld1q_s8(qx + 224 + half * 16);
                Q3KF_SUB(vshrq_n_u8(q0, 6), vandq_u8(vshrq_n_u8(hm0, 5), v4), xv, sv0, 3, vs0);
                Q3KF_SUB(vshrq_n_u8(q1, 6), vandq_u8(vshrq_n_u8(hm1, 5), v4), xv, sv1, 3, vs1);
                Q3KF_SUB(vshrq_n_u8(q2, 6), vandq_u8(vshrq_n_u8(hm2, 5), v4), xv, sv2, 3, vs2);
                Q3KF_SUB(vshrq_n_u8(q3, 6), vandq_u8(vshrq_n_u8(hm3, 5), v4), xv, sv3, 3, vs3);
            }
        }
        #undef Q3KF_SUB

        int32x4_t sums = vpaddq_s32(vpaddq_s32(vs0, vs1), vpaddq_s32(vs2, vs3));
        vout = vfmaq_f32(vout, vcvtq_f32_s32(sums), vmulq_n_f32(vld1q_f32(dp), x[b].d));
    }
    vst1q_f32(out, vout);
}

static inline void tripi_gemm_q3k_m8(
    const uint8_t * restrict w_row, const TriPiQ8KBlock * restrict x_base,
    int x_stride_nb, int nb, int m_cur, float out_m[8]
) {
    const uint8x16_t m2 = vdupq_n_u8(0x03);
    const int8x16_t  v4 = vdupq_n_s8(4);
    float sm[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb = w_row + (size_t)b * 110;
        __builtin_prefetch(wb + 220, 0, 1);
        const uint8_t *hm = wb, *qs = wb + 32;
        uint16_t hd; memcpy(&hd, wb + 108, 2);
        const float wd = tripi_fp16_to_f32(hd);
        int8_t scales[16];
        tripi_q3k_unpack_sc(wb + 96, scales);
        int32x4_t vs[8] = {
            vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0),
            vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0)
        };
        int is = 0;
        uint8_t mbit = 1;
        for (int n = 0; n < 2; n++) {
            const uint8_t *qsn = qs + n * 32;
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                const uint8x16_t vm = vdupq_n_u8(mbit);
                for (int half = 0; half < 2; half++) {
                    uint8x16_t qv = vandq_u8(vshlq_u8(vld1q_u8(qsn + half * 16), vdupq_n_s8((int8_t)(-shift))), m2);
                    uint8x16_t hv = vtstq_u8(vld1q_u8(hm + half * 16), vm);
                    int8x16_t wv = vsubq_s8(vreinterpretq_s8_u8(qv), vreinterpretq_s8_u8(vbicq_u8(vreinterpretq_u8_s8(v4), hv)));
                    const int32_t sc = (int32_t)(scales[is++] - 32);
                    const int xoff = n * 128 + j * 32 + half * 16;
                    for (int t = 0; t < m_cur; t++) {
                        vs[t] = vmlaq_n_s32(vs[t], vdotq_s32(vdupq_n_s32(0), wv, vld1q_s8(x_base[t * x_stride_nb + b].qs + xoff)), sc);
                    }
                }
                shift += 2;
                mbit <<= 1;
            }
        }
        for (int t = 0; t < m_cur; t++) sm[t] += x_base[t * x_stride_nb + b].d * wd * (float)vaddvq_s32(vs[t]);
    }
    for (int t = 0; t < m_cur; t++) out_m[t] = sm[t];
}

// ============================================================================
// Multi-token M=8 batched Q4_K, Q6_K, Q8_0 GEMM (weight-stationary)
// Reads every weight block ONCE across up to 8 tokens simultaneously.
// ============================================================================
static inline void tripi_gemm_q4k_m8(
    const uint8_t * restrict w_row, const TriPiQ8KBlock * restrict x_base,
    int x_stride_nb, int nb, int m_cur, float out_m[8]
) {
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float sm[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb = w_row + (size_t)b * 144;
        __builtin_prefetch(wb + 288, 0, 1);
        uint16_t hd, hdm;
        memcpy(&hd, wb, 2); memcpy(&hdm, wb + 2, 2);
        const float wd = tripi_fp16_to_f32(hd);
        const float wdm = tripi_fp16_to_f32(hdm);
        uint8_t s[8], m[8];
        tripi_q4k_unpack_sc(wb + 4, s, m);
        const uint8_t *qs = wb + 16;

        int32_t isum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int32_t msum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int g = 0; g < 4; g++) {
            uint8x16_t q0 = vld1q_u8(qs + g * 32);
            uint8x16_t q1 = vld1q_u8(qs + g * 32 + 16);
            int8x16_t lo0 = vreinterpretq_s8_u8(vandq_u8(q0, mask));
            int8x16_t lo1 = vreinterpretq_s8_u8(vandq_u8(q1, mask));
            int8x16_t hi0 = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
            int8x16_t hi1 = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));
            const int32_t sa = s[2 * g], sb = s[2 * g + 1];
            const int32_t ma = m[2 * g], mb = m[2 * g + 1];
            for (int t = 0; t < m_cur; t++) {
                const TriPiQ8KBlock *xt = &x_base[t * x_stride_nb + b];
                const int8_t *qx = xt->qs + g * 64;
                int32x4_t alo = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo0, vld1q_s8(qx + 0)),  lo1, vld1q_s8(qx + 16));
                int32x4_t ahi = vdotq_s32(vdotq_s32(vdupq_n_s32(0), hi0, vld1q_s8(qx + 32)), hi1, vld1q_s8(qx + 48));
                isum[t] += sa * vaddvq_s32(alo) + sb * vaddvq_s32(ahi);
                msum[t] += ma * xt->bsum32[2 * g] + mb * xt->bsum32[2 * g + 1];
            }
        }
        for (int t = 0; t < m_cur; t++) {
            const float dx = x_base[t * x_stride_nb + b].d;
            sm[t] += dx * (wd * (float)isum[t] - wdm * (float)msum[t]);
        }
    }
    for (int t = 0; t < m_cur; t++) out_m[t] = sm[t];
}

static inline void tripi_gemm_q6k_m8(
    const uint8_t * restrict w_row, const TriPiQ8KBlock * restrict x_base,
    int x_stride_nb, int nb, int m_cur, float out_m[8]
) {
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const uint8x16_t m2 = vdupq_n_u8(0x03);
    float sm[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb = w_row + (size_t)b * 210;
        __builtin_prefetch(wb + 420, 0, 1);
        const uint8_t *ql = wb;
        const uint8_t *qh = wb + 128;
        const int8_t  *sc = (const int8_t *)(wb + 192);
        uint16_t hd;
        memcpy(&hd, wb + 208, 2);
        const float wd = tripi_fp16_to_f32(hd);
        int32x4_t vs[8] = {
            vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0),
            vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0)
        };
        int32_t bs_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int n = 0; n < 2; n++) {
            const uint8_t *qln = ql + n * 64;
            const uint8_t *qhn = qh + n * 32;
            const int8_t  *scn = sc + n * 8;
            for (int half = 0; half < 2; half++) {
                uint8x16_t qla = vld1q_u8(qln + half * 16);
                uint8x16_t qlb = vld1q_u8(qln + 32 + half * 16);
                uint8x16_t qhv = vld1q_u8(qhn + half * 16);
                int8x16_t u1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qla, m4), vshlq_n_u8(vandq_u8(qhv, m2), 4)));
                int8x16_t u2 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qlb, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), m2), 4)));
                int8x16_t u3 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qla, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), m2), 4)));
                int8x16_t u4 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qlb, 4), vshlq_n_u8(vshrq_n_u8(qhv, 6), 4)));
                const int32_t s0 = scn[0 + half], s1 = scn[2 + half], s2 = scn[4 + half], s3 = scn[6 + half];
                for (int t = 0; t < m_cur; t++) {
                    const TriPiQ8KBlock *xt = &x_base[t * x_stride_nb + b];
                    const int8_t  *qxn = xt->qs + n * 128 + half * 16;
                    const int16_t *bsn = xt->bsums + n * 8 + half;
                    vs[t] = vmlaq_n_s32(vs[t], vdotq_s32(vdupq_n_s32(0), u1, vld1q_s8(qxn + 0)),  s0);
                    vs[t] = vmlaq_n_s32(vs[t], vdotq_s32(vdupq_n_s32(0), u2, vld1q_s8(qxn + 32)), s1);
                    vs[t] = vmlaq_n_s32(vs[t], vdotq_s32(vdupq_n_s32(0), u3, vld1q_s8(qxn + 64)), s2);
                    vs[t] = vmlaq_n_s32(vs[t], vdotq_s32(vdupq_n_s32(0), u4, vld1q_s8(qxn + 96)), s3);
                    bs_acc[t] += s0 * (int32_t)bsn[0] + s1 * (int32_t)bsn[2] + s2 * (int32_t)bsn[4] + s3 * (int32_t)bsn[6];
                }
            }
        }
        for (int t = 0; t < m_cur; t++) {
            sm[t] += x_base[t * x_stride_nb + b].d * wd * (float)(vaddvq_s32(vs[t]) - 32 * bs_acc[t]);
        }
    }
    for (int t = 0; t < m_cur; t++) out_m[t] = sm[t];
}

// ============================================================================
// Exact single-row dequantization (for embedding table lookup)
// ============================================================================
#if !defined(TRIPI_QUANT_USE_COMMON) || defined(TRIPI_QUANT_COMMON_IMPL)
#if defined(TRIPI_QUANT_COMMON_IMPL)
void tripi_dequant_row(const uint8_t * restrict w_row, int ggml_type, int K, float * restrict out) {
#else
static inline void tripi_dequant_row(const uint8_t * restrict w_row, int ggml_type, int K, float * restrict out) {
#endif
    if (ggml_type == TRIPI_GGML_F32) {
        memcpy(out, w_row, (size_t)K * sizeof(float));
        return;
    }
    if (ggml_type == TRIPI_GGML_F16) {
        const uint16_t *h = (const uint16_t *)w_row;
        for (int i = 0; i < K; i++) out[i] = tripi_fp16_to_f32(h[i]);
        return;
    }
    if (ggml_type == TRIPI_GGML_Q8_0) {
        const int nb = K / 32;
        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = w_row + (size_t)b * 34;
            uint16_t hd; memcpy(&hd, wb, 2);
            const float d = tripi_fp16_to_f32(hd);
            const int8_t *qs = (const int8_t *)(wb + 2);
            for (int i = 0; i < 32; i++) out[b * 32 + i] = d * (float)qs[i];
        }
        return;
    }
    if (ggml_type == TRIPI_GGML_Q4_K) {
        const int nb = K / 256;
        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = w_row + (size_t)b * 144;
            uint16_t hd, hdm; memcpy(&hd, wb, 2); memcpy(&hdm, wb + 2, 2);
            const float d = tripi_fp16_to_f32(hd), dm = tripi_fp16_to_f32(hdm);
            uint8_t s[8], m[8]; tripi_q4k_unpack_sc(wb + 4, s, m);
            const uint8_t *qs = wb + 16;
            for (int g = 0; g < 4; g++) {
                const float d1 = d * (float)s[2 * g], m1 = dm * (float)m[2 * g];
                const float d2 = d * (float)s[2 * g + 1], m2 = dm * (float)m[2 * g + 1];
                for (int i = 0; i < 32; i++) {
                    uint8_t q = qs[g * 32 + i];
                    out[b * 256 + g * 64 + i]      = d1 * (float)(q & 0x0F) - m1;
                    out[b * 256 + g * 64 + 32 + i] = d2 * (float)(q >> 4)   - m2;
                }
            }
        }
        return;
    }
    if (ggml_type == TRIPI_GGML_Q5_K) {
        const int nb = K / 256;
        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = w_row + (size_t)b * 176;
            uint16_t hd, hdm; memcpy(&hd, wb, 2); memcpy(&hdm, wb + 2, 2);
            const float d = tripi_fp16_to_f32(hd), dm = tripi_fp16_to_f32(hdm);
            uint8_t s[8], m[8]; tripi_q4k_unpack_sc(wb + 4, s, m);
            const uint8_t *qh = wb + 16, *qs = wb + 48;
            uint8_t u1 = 1, u2 = 2;
            for (int g = 0; g < 4; g++) {
                const float d1 = d * (float)s[2 * g], m1 = dm * (float)m[2 * g];
                const float d2 = d * (float)s[2 * g + 1], m2 = dm * (float)m[2 * g + 1];
                for (int i = 0; i < 32; i++) {
                    uint8_t q = qs[g * 32 + i];
                    int q1 = (q & 0x0F) + ((qh[i] & u1) ? 16 : 0);
                    int q2 = (q >> 4)   + ((qh[i] & u2) ? 16 : 0);
                    out[b * 256 + g * 64 + i]      = d1 * (float)q1 - m1;
                    out[b * 256 + g * 64 + 32 + i] = d2 * (float)q2 - m2;
                }
                u1 <<= 2; u2 <<= 2;
            }
        }
        return;
    }
    if (ggml_type == TRIPI_GGML_Q6_K) {
        const int nb = K / 256;
        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = w_row + (size_t)b * 210;
            const uint8_t *ql = wb, *qh = wb + 128;
            const int8_t *sc = (const int8_t *)(wb + 192);
            uint16_t hd; memcpy(&hd, wb + 208, 2);
            const float d = tripi_fp16_to_f32(hd);
            for (int n = 0; n < 2; n++) {
                const uint8_t *qln = ql + n * 64, *qhn = qh + n * 32;
                const int8_t *scn = sc + n * 8;
                float *yn = out + b * 256 + n * 128;
                for (int l = 0; l < 32; l++) {
                    int is = l / 16;
                    int8_t q1 = (int8_t)((qln[l]      & 0x0F) | (((qhn[l] >> 0) & 3) << 4)) - 32;
                    int8_t q2 = (int8_t)((qln[l + 32] & 0x0F) | (((qhn[l] >> 2) & 3) << 4)) - 32;
                    int8_t q3 = (int8_t)((qln[l]      >> 4)   | (((qhn[l] >> 4) & 3) << 4)) - 32;
                    int8_t q4 = (int8_t)((qln[l + 32] >> 4)   | (((qhn[l] >> 6) & 3) << 4)) - 32;
                    yn[l + 0]  = d * (float)scn[is + 0] * (float)q1;
                    yn[l + 32] = d * (float)scn[is + 2] * (float)q2;
                    yn[l + 64] = d * (float)scn[is + 4] * (float)q3;
                    yn[l + 96] = d * (float)scn[is + 6] * (float)q4;
                }
            }
        }
        return;
    }
    if (ggml_type == TRIPI_GGML_Q3_K) {
        const int nb = K / 256;
        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = w_row + (size_t)b * 110;
            const uint8_t *hm = wb, *qs = wb + 32;
            uint16_t hd; memcpy(&hd, wb + 108, 2);
            const float d = tripi_fp16_to_f32(hd);
            int8_t scales[16];
            tripi_q3k_unpack_sc(wb + 96, scales);
            int is = 0;
            uint8_t mbit = 1;
            for (int n = 0; n < 2; n++) {
                const uint8_t *qsn = qs + n * 32;
                float *yn = out + b * 256 + n * 128;
                int shift = 0;
                for (int j = 0; j < 4; j++) {
                    for (int half = 0; half < 2; half++) {
                        const float dl = d * (float)(scales[is++] - 32);
                        for (int l = 0; l < 16; l++) {
                            int idx = half * 16 + l;
                            int8_t q = (int8_t)((qsn[idx] >> shift) & 3) - ((hm[idx] & mbit) ? 0 : 4);
                            yn[j * 32 + idx] = dl * (float)q;
                        }
                    }
                    shift += 2;
                    mbit <<= 1;
                }
            }
        }
        return;
    }
    if (ggml_type == TRIPI_GGML_BF16) {
        const uint16_t *h = (const uint16_t *)w_row;
        for (int i = 0; i < K; i++) out[i] = tripi_bf16_to_f32(h[i]);
        return;
    }
    if (ggml_type == TRIPI_GGML_IQ4_NL) {
        const int nb = K / 32;
        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = w_row + (size_t)b * 18;
            uint16_t hd; memcpy(&hd, wb, 2);
            const float d = tripi_fp16_to_f32(hd);
            for (int i = 0; i < 16; i++) {
                uint8_t q = wb[2 + i];
                out[b * 32 + i]      = d * (float)TRIPI_IQ4NL_LUT[q & 0x0F];
                out[b * 32 + 16 + i] = d * (float)TRIPI_IQ4NL_LUT[q >> 4];
            }
        }
        return;
    }
    if (ggml_type == TRIPI_GGML_IQ4_XS) {
        const int nb = K / 256;
        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = w_row + (size_t)b * 136;
            uint16_t hd, sh;
            memcpy(&hd, wb, 2);
            memcpy(&sh, wb + 2, 2);
            const float d = tripi_fp16_to_f32(hd);
            const uint8_t *sl = wb + 4;
            const uint8_t *qs = wb + 8;
            for (int g = 0; g < 8; g++) {
                int sc = ((sl[g >> 1] >> (4 * (g & 1))) & 0x0F) | (((sh >> (2 * g)) & 3) << 4);
                const float dl = d * (float)(sc - 32);
                const uint8_t *qg = qs + g * 16;
                float *yg = out + b * 256 + g * 32;
                for (int i = 0; i < 16; i++) {
                    uint8_t q = qg[i];
                    yg[i]      = dl * (float)TRIPI_IQ4NL_LUT[q & 0x0F];
                    yg[16 + i] = dl * (float)TRIPI_IQ4NL_LUT[q >> 4];
                }
            }
        }
        return;
    }
    if (ggml_type == TRIPI_GGML_IQ2_XXS) {
        const int nb = K / 256;
        int8_t tmp[64];
        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = w_row + (size_t)b * 66;
            uint16_t hd; memcpy(&hd, wb, 2);
            const float d = 0.125f * tripi_fp16_to_f32(hd);
            for (int g = 0; g < 4; g++) {
                int8x16_t w4[4]; int32_t sc0, sc1;
                tripi_iq2xxs_unpack64(wb + 2 + g * 16, w4, &sc0, &sc1);
                vst1q_s8(tmp + 0,  w4[0]); vst1q_s8(tmp + 16, w4[1]);
                vst1q_s8(tmp + 32, w4[2]); vst1q_s8(tmp + 48, w4[3]);
                const float d0 = d * (float)sc0, d1 = d * (float)sc1;
                float *yg = out + b * 256 + g * 64;
                for (int i = 0; i < 32; i++) yg[i]      = d0 * (float)tmp[i];
                for (int i = 0; i < 32; i++) yg[32 + i] = d1 * (float)tmp[32 + i];
            }
        }
        return;
    }
    if (ggml_type == TRIPI_GGML_IQ3_XXS) {
        const int nb = K / 256;
        int8_t tmp[64];
        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = w_row + (size_t)b * 98;
            uint16_t hd; memcpy(&hd, wb, 2);
            const float d = 0.25f * tripi_fp16_to_f32(hd);
            for (int g = 0; g < 4; g++) {
                int8x16_t w4[4]; int32_t sc0, sc1;
                tripi_iq3xxs_unpack64(wb + 2 + g * 16, wb + 66 + g * 8, w4, &sc0, &sc1);
                vst1q_s8(tmp + 0,  w4[0]); vst1q_s8(tmp + 16, w4[1]);
                vst1q_s8(tmp + 32, w4[2]); vst1q_s8(tmp + 48, w4[3]);
                const float d0 = d * (float)sc0, d1 = d * (float)sc1;
                float *yg = out + b * 256 + g * 64;
                for (int i = 0; i < 32; i++) yg[i]      = d0 * (float)tmp[i];
                for (int i = 0; i < 32; i++) yg[32 + i] = d1 * (float)tmp[32 + i];
            }
        }
        return;
    }
    if (ggml_type == TRIPI_GGML_IQ3_S) {
        const int nb = K / 256;
        int8_t tmp[64];
        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = w_row + (size_t)b * 110;
            uint16_t hd; memcpy(&hd, wb, 2);
            const float d = tripi_fp16_to_f32(hd);
            for (int g = 0; g < 4; g++) {
                int8x16_t w4[4]; int32_t sc0, sc1;
                tripi_iq3s_unpack64(wb + 2 + g * 16, wb + 66 + g * 2, wb + 74 + g * 8, wb[106 + g], w4, &sc0, &sc1);
                vst1q_s8(tmp + 0,  w4[0]); vst1q_s8(tmp + 16, w4[1]);
                vst1q_s8(tmp + 32, w4[2]); vst1q_s8(tmp + 48, w4[3]);
                const float d0 = d * (float)sc0, d1 = d * (float)sc1;
                float *yg = out + b * 256 + g * 64;
                for (int i = 0; i < 32; i++) yg[i]      = d0 * (float)tmp[i];
                for (int i = 0; i < 32; i++) yg[32 + i] = d1 * (float)tmp[32 + i];
            }
        }
        return;
    }
    if (ggml_type == TRIPI_GGML_IQ2_S) {
        const int nb = K / 256;
        int8_t tmp[64];
        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = w_row + (size_t)b * 82;
            uint16_t hd; memcpy(&hd, wb, 2);
            const float d = 0.125f * tripi_fp16_to_f32(hd);
            for (int g = 0; g < 4; g++) {
                int8x16_t w4[4]; int32_t sc4[4];
                tripi_iq2s_unpack64(wb + 2 + g * 8, wb + 66 + g * 2, wb + 34 + g * 8, wb + 74 + g * 2, w4, sc4);
                vst1q_s8(tmp + 0,  w4[0]); vst1q_s8(tmp + 16, w4[1]);
                vst1q_s8(tmp + 32, w4[2]); vst1q_s8(tmp + 48, w4[3]);
                float *yg = out + b * 256 + g * 64;
                for (int k = 0; k < 4; k++) {
                    const float dk = d * (float)sc4[k];
                    for (int i = 0; i < 16; i++) yg[k * 16 + i] = dk * (float)tmp[k * 16 + i];
                }
            }
        }
        return;
    }
    if (ggml_type == TRIPI_GGML_IQ2_XS) {
        const int nb = K / 256;
        int8_t tmp[64];
        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = w_row + (size_t)b * 74;
            uint16_t hd; memcpy(&hd, wb, 2);
            const float d = 0.125f * tripi_fp16_to_f32(hd);
            for (int g = 0; g < 4; g++) {
                int8x16_t w4[4]; int32_t sc4[4];
                tripi_iq2xs_unpack64(wb + 2 + g * 16, wb + 66 + g * 2, w4, sc4);
                vst1q_s8(tmp + 0,  w4[0]); vst1q_s8(tmp + 16, w4[1]);
                vst1q_s8(tmp + 32, w4[2]); vst1q_s8(tmp + 48, w4[3]);
                float *yg = out + b * 256 + g * 64;
                for (int k = 0; k < 4; k++) {
                    const float dk = d * (float)sc4[k];
                    for (int i = 0; i < 16; i++) yg[k * 16 + i] = dk * (float)tmp[k * 16 + i];
                }
            }
        }
        return;
    }
    if (ggml_type == TRIPI_GGML_IQ1_M) {
        const int nb = K / 256;
        int8_t tmp[64];
        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = w_row + (size_t)b * 56;
            uint16_t sc[4]; memcpy(sc, wb + 48, 8);
            uint16_t hd = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0u) |
                                     ((sc[2] >> 4) & 0x0f00u) | (sc[3] & 0xf000u));
            const float d = 0.125f * tripi_fp16_to_f32(hd);
            for (int g = 0; g < 4; g++) {
                int8x16_t w4[4]; int32_t sc4[4];
                tripi_iq1m_unpack64(wb + g * 8, wb + 32 + g * 4, sc[g], w4, sc4);
                vst1q_s8(tmp + 0,  w4[0]); vst1q_s8(tmp + 16, w4[1]);
                vst1q_s8(tmp + 32, w4[2]); vst1q_s8(tmp + 48, w4[3]);
                float *yg = out + b * 256 + g * 64;
                for (int k = 0; k < 4; k++) {
                    const float dk = d * (float)sc4[k];
                    for (int i = 0; i < 16; i++) yg[k * 16 + i] = dk * (float)tmp[k * 16 + i];
                }
            }
        }
        return;
    }
    if (ggml_type == TRIPI_GGML_Q4_0) {
        const int nb = K / 32;
        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = w_row + (size_t)b * 18;
            uint16_t hd; memcpy(&hd, wb, 2);
            const float d = tripi_fp16_to_f32(hd);
            const uint8_t *qs = wb + 2;
            float *y = out + b * 32;
            for (int j = 0; j < 16; j++) {
                y[j]      = d * (float)((int)(qs[j] & 0x0F) - 8);
                y[j + 16] = d * (float)((int)(qs[j] >> 4)   - 8);
            }
        }
        return;
    }
    if (ggml_type == TRIPI_GGML_Q5_0) {
        const int nb = K / 32;
        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = w_row + (size_t)b * 22u;
            uint16_t hd; memcpy(&hd, wb, 2);
            const float d = tripi_fp16_to_f32(hd);
            uint32_t qh; memcpy(&qh, wb + 2, 4);
            const uint8_t *qs = wb + 6;
            float *y = out + b * 32;
            for (int j = 0; j < 16; j++) {
                const uint8_t xh0 = (uint8_t)(((qh >> j) << 4) & 0x10u);
                const uint8_t xh1 = (uint8_t)((qh >> (j + 12)) & 0x10u);
                y[j]      = d * (float)((int)((qs[j] & 0x0Fu) | xh0) - 16);
                y[j + 16] = d * (float)((int)((qs[j] >> 4)   | xh1) - 16);
            }
        }
        return;
    }
    if (ggml_type == TRIPI_GGML_Q2_K) {
        const int nb = K / 256;
        float *y = out;
        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = w_row + (size_t)b * 84u;
            const uint8_t *scales = wb;
            const uint8_t *q = wb + 16;
            uint16_t hd, hm; memcpy(&hd, wb + 80, 2); memcpy(&hm, wb + 82, 2);
            const float d = tripi_fp16_to_f32(hd);
            const float dmin = tripi_fp16_to_f32(hm);
            int is = 0;
            for (int n = 0; n < 256; n += 128) {
                int shift = 0;
                for (int j = 0; j < 4; j++) {
                    uint8_t sc = scales[is++];
                    float dl = d * (float)(sc & 0x0Fu);
                    float ml = dmin * (float)(sc >> 4);
                    for (int l = 0; l < 16; l++) *y++ = dl * (float)((q[l] >> shift) & 3u) - ml;
                    sc = scales[is++];
                    dl = d * (float)(sc & 0x0Fu);
                    ml = dmin * (float)(sc >> 4);
                    for (int l = 0; l < 16; l++) *y++ = dl * (float)((q[l + 16] >> shift) & 3u) - ml;
                    shift += 2;
                }
                q += 32;
            }
        }
        return;
    }
    if (ggml_type == TRIPI_GGML_MXFP4) {
        const int nb = K / 32;
        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = w_row + (size_t)b * 17u;
            const float d = tripi_e8m0_to_fp32_half(wb[0]);
            const uint8_t *qs = wb + 1;
            float *y = out + b * 32;
            for (int j = 0; j < 16; j++) {
                y[j]      = d * (float)TRIPI_KVALUES_MXFP4[qs[j] & 0x0F];
                y[j + 16] = d * (float)TRIPI_KVALUES_MXFP4[qs[j] >> 4];
            }
        }
        return;
    }
    if (ggml_type == TRIPI_GGML_TQ1_0) {
        static const uint8_t pow3[5] = { 1, 3, 9, 27, 81 };
        const int nb = K / 256;
        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = w_row + (size_t)b * 54;
            const uint8_t *qs = wb;
            const uint8_t *qh = wb + 48;
            uint16_t hd; memcpy(&hd, wb + 52, 2);
            const float d = tripi_fp16_to_f32(hd);
            float *y = out + (size_t)b * 256;
            for (int r = 0; r < 160; r++) {
                uint8_t q = (uint8_t)(qs[r & 31] * pow3[r >> 5]);
                y[r] = d * (float)((int)(((uint32_t)q * 3u) >> 8) - 1);
            }
            for (int s = 0; s < 80; s++) {
                uint8_t q = (uint8_t)(qs[32 + (s & 15)] * pow3[s >> 4]);
                y[160 + s] = d * (float)((int)(((uint32_t)q * 3u) >> 8) - 1);
            }
            for (int s = 0; s < 16; s++) {
                uint8_t q = (uint8_t)(qh[s & 3] * pow3[s >> 2]);
                y[240 + s] = d * (float)((int)(((uint32_t)q * 3u) >> 8) - 1);
            }
        }
        return;
    }
    if (ggml_type == TRIPI_GGML_Q4_1) {
        const int nb = K / 32;
        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = w_row + (size_t)b * 20u;
            uint16_t hd, hm; memcpy(&hd, wb, 2); memcpy(&hm, wb + 2, 2);
            const float d = tripi_fp16_to_f32(hd), m = tripi_fp16_to_f32(hm);
            const uint8_t *qs = wb + 4;
            float *y = out + (size_t)b * 32u;
            for (int j = 0; j < 16; j++) {
                y[j]      = d * (float)(qs[j] & 0x0Fu) + m;
                y[j + 16] = d * (float)(qs[j] >> 4)    + m;
            }
        }
        return;
    }
    if (ggml_type == TRIPI_GGML_Q5_1) {
        const int nb = K / 32;
        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = w_row + (size_t)b * 24u;
            uint16_t hd, hm; uint32_t qh;
            memcpy(&hd, wb, 2); memcpy(&hm, wb + 2, 2); memcpy(&qh, wb + 4, 4);
            const float d = tripi_fp16_to_f32(hd), m = tripi_fp16_to_f32(hm);
            const uint8_t *qs = wb + 8;
            float *y = out + (size_t)b * 32u;
            for (int j = 0; j < 16; j++) {
                const uint8_t xh0 = (uint8_t)(((qh >> j) << 4) & 0x10u);
                const uint8_t xh1 = (uint8_t)((qh >> (j + 12)) & 0x10u);
                y[j]      = d * (float)((qs[j] & 0x0Fu) | xh0) + m;
                y[j + 16] = d * (float)((qs[j] >> 4)    | xh1) + m;
            }
        }
        return;
    }
    if (ggml_type == TRIPI_GGML_Q2_0 || ggml_type == TRIPI_GGML_PQ2_0) {
        const int qk = (ggml_type == TRIPI_GGML_PQ2_0) ? 128 : 64;
        const int bbytes = 2 + qk / 4;
        const int nb = K / qk;
        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = w_row + (size_t)b * bbytes;
            uint16_t hd; memcpy(&hd, wb, 2);
            const float d = tripi_fp16_to_f32(hd);
            const uint8_t *qs = wb + 2;
            float *y = out + b * qk;
            for (int j = 0; j < qk / 4; j++) {
                uint8_t v = qs[j];
                y[j * 4 + 0] = d * (float)((int)(v & 3) - 1);
                y[j * 4 + 1] = d * (float)((int)((v >> 2) & 3) - 1);
                y[j * 4 + 2] = d * (float)((int)((v >> 4) & 3) - 1);
                y[j * 4 + 3] = d * (float)((int)(v >> 6) - 1);
            }
        }
        return;
    }
}
#endif /* !TRIPI_QUANT_USE_COMMON || TRIPI_QUANT_COMMON_IMPL */

#ifndef TRIPI_FMT_Q3K_FAST
#define TRIPI_FMT_Q3K_FAST 104
#endif
#ifndef TRIPI_FMT_IQ1M_FAST
#define TRIPI_FMT_IQ1M_FAST 106
#endif

static inline int tripi_ggml_row_type_supported(int ggml_type, int K) {
    if (K <= 0) return 0;
    int be = 0;
    switch (ggml_type) {
        case TRIPI_GGML_F32:
        case TRIPI_GGML_F16:
        case TRIPI_GGML_BF16:    be = 1;   break;
        case TRIPI_GGML_Q4_0:
        case TRIPI_GGML_Q4_1:
        case TRIPI_GGML_Q5_0:
        case TRIPI_GGML_Q5_1:
        case TRIPI_GGML_Q8_0:
        case TRIPI_GGML_IQ4_NL:
        case TRIPI_GGML_MXFP4:   be = 32;  break;
        case TRIPI_GGML_Q2_0:    be = 64;  break;
        case TRIPI_GGML_PQ2_0:   be = 128; break;
        case TRIPI_GGML_Q2_K:
        case TRIPI_GGML_Q3_K:
        case TRIPI_GGML_Q4_K:
        case TRIPI_GGML_Q5_K:
        case TRIPI_GGML_Q6_K:
        case TRIPI_GGML_IQ2_XXS:
        case TRIPI_GGML_IQ2_XS:
        case TRIPI_GGML_IQ3_XXS:
        case TRIPI_GGML_IQ3_S:
        case TRIPI_GGML_IQ2_S:
        case TRIPI_GGML_IQ4_XS:
        case TRIPI_GGML_IQ1_M:
        case TRIPI_GGML_TQ1_0:   be = 256; break;
        default: return 0;
    }
    return (K % be) == 0 ? 1 : 0;
}

#if !defined(TRIPI_QUANT_USE_COMMON) || defined(TRIPI_QUANT_COMMON_IMPL)
#if defined(TRIPI_QUANT_COMMON_IMPL)
size_t tripi_ggml_row_bytes(int ggml_type, int K) {
#else
static inline size_t tripi_ggml_row_bytes(int ggml_type, int K) {
#endif
    switch (ggml_type) {
        case TRIPI_GGML_F32:     return (size_t)K * 4;
        case TRIPI_GGML_F16:     return (size_t)K * 2;
        case TRIPI_GGML_BF16:    return (size_t)K * 2;
        case TRIPI_GGML_Q4_0:    return (size_t)(K / 32) * 18;
        case TRIPI_GGML_Q4_1:    return (size_t)(K / 32) * 20;
        case TRIPI_GGML_Q5_0:    return (size_t)(K / 32) * 22;
        case TRIPI_GGML_Q5_1:    return (size_t)(K / 32) * 24;
        case TRIPI_GGML_Q8_0:    return (size_t)(K / 32) * 34;
        case TRIPI_GGML_Q2_K:    return (size_t)(K / 256) * 84;
        case TRIPI_GGML_Q3_K:    return (size_t)(K / 256) * 110;
        case TRIPI_FMT_Q3K_FAST: return (size_t)(K / 256) * 116;
        case TRIPI_GGML_Q4_K:    return (size_t)(K / 256) * 144;
        case TRIPI_GGML_Q5_K:    return (size_t)(K / 256) * 176;
        case TRIPI_GGML_Q6_K:    return (size_t)(K / 256) * 210;
        case TRIPI_GGML_IQ2_XXS: return (size_t)(K / 256) * 66;
        case TRIPI_GGML_IQ2_XS:  return (size_t)(K / 256) * 74;
        case TRIPI_GGML_IQ3_XXS: return (size_t)(K / 256) * 98;
        case TRIPI_GGML_IQ4_NL:  return (size_t)(K / 32) * 18;
        case TRIPI_GGML_IQ3_S:   return (size_t)(K / 256) * 110;
        case TRIPI_GGML_IQ2_S:   return (size_t)(K / 256) * 82;
        case TRIPI_GGML_IQ4_XS:  return (size_t)(K / 256) * 136;
        case TRIPI_GGML_IQ1_M:    return (size_t)(K / 256) * 56;
        case TRIPI_FMT_IQ1M_FAST: return (size_t)(K / 256) * 76;
        case TRIPI_GGML_MXFP4:   return (size_t)(K / 32) * 17;
        case TRIPI_GGML_TQ1_0:   return (size_t)(K / 256) * 54;
        case TRIPI_GGML_Q2_0:    return (size_t)(K / 64) * 18;
        case TRIPI_GGML_PQ2_0:   return (size_t)(K / 128) * 34;
        default: return 0;
    }
}
#endif /* !TRIPI_QUANT_USE_COMMON || TRIPI_QUANT_COMMON_IMPL */

// ============================================================================
// Q5_K (176 B / 256 weights): 1-row, 4-row, and M=8 batched SDOT (Qwen3.5!)
// ============================================================================
static inline float tripi_dot_q5k_q8k_1row(const uint8_t * restrict w, const TriPiQ8KBlock * restrict x, int nb) {
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const uint8x16_t v16  = vdupq_n_u8(16);
    float sumf = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb = w + (size_t)b * 176;
        __builtin_prefetch(wb + 352, 0, 1);
        uint16_t hd, hdm; memcpy(&hd, wb, 2); memcpy(&hdm, wb + 2, 2);
        const float d = tripi_fp16_to_f32(hd) * x[b].d;
        const float dm = tripi_fp16_to_f32(hdm) * x[b].d;
        uint8_t s[8], m[8]; tripi_q4k_unpack_sc(wb + 4, s, m);
        const uint8_t *qh = wb + 16;
        const uint8_t *qs = wb + 48;
        const int8_t  *qx = x[b].qs;
        int32x4_t vs = vdupq_n_s32(0);
        int32_t msum = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int g = 0; g < 4; g++) {
            uint8x16_t q0 = vld1q_u8(qs + g * 32), q1 = vld1q_u8(qs + g * 32 + 16);
            uint8x16_t h0 = vld1q_u8(qh + 0),      h1 = vld1q_u8(qh + 16);
            uint8x16_t b1_0 = vandq_u8(vtstq_u8(h0, vdupq_n_u8(u1)), v16);
            uint8x16_t b1_1 = vandq_u8(vtstq_u8(h1, vdupq_n_u8(u1)), v16);
            uint8x16_t b2_0 = vandq_u8(vtstq_u8(h0, vdupq_n_u8(u2)), v16);
            uint8x16_t b2_1 = vandq_u8(vtstq_u8(h1, vdupq_n_u8(u2)), v16);
            int8x16_t lo0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q0, mask), b1_0));
            int8x16_t lo1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q1, mask), b1_1));
            int8x16_t hi0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q0, 4),  b2_0));
            int8x16_t hi1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q1, 4),  b2_1));
            int32x4_t alo = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo0, vld1q_s8(qx + g * 64 + 0)),  lo1, vld1q_s8(qx + g * 64 + 16));
            int32x4_t ahi = vdotq_s32(vdotq_s32(vdupq_n_s32(0), hi0, vld1q_s8(qx + g * 64 + 32)), hi1, vld1q_s8(qx + g * 64 + 48));
            vs = vmlaq_n_s32(vs, alo, (int32_t)s[2 * g]);
            vs = vmlaq_n_s32(vs, ahi, (int32_t)s[2 * g + 1]);
            msum += (int32_t)m[2 * g] * x[b].bsum32[2 * g] + (int32_t)m[2 * g + 1] * x[b].bsum32[2 * g + 1];
            u1 <<= 2; u2 <<= 2;
        }
        sumf += d * (float)vaddvq_s32(vs) - dm * (float)msum;
    }
    return sumf;
}

static inline void tripi_dot_q5k_q8k_4rows(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    const uint8_t * restrict w2, const uint8_t * restrict w3,
    const TriPiQ8KBlock * restrict x, int nb, float out[4]
) {
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const uint8x16_t v16  = vdupq_n_u8(16);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int b = 0; b < nb; b++) {
        const size_t off = (size_t)b * 176;
        const uint8_t *wb0 = w0 + off, *wb1 = w1 + off, *wb2 = w2 + off, *wb3 = w3 + off;
        __builtin_prefetch(wb0 + 528, 0, 1); __builtin_prefetch(wb1 + 528, 0, 1);
        __builtin_prefetch(wb2 + 528, 0, 1); __builtin_prefetch(wb3 + 528, 0, 1);
        const float dx = x[b].d;
        const int8_t *qx = x[b].qs;
        const int32_t *bm = x[b].bsum32;
        uint8_t sc0[8], mn0[8], sc1[8], mn1[8], sc2[8], mn2[8], sc3[8], mn3[8];
        tripi_q4k_unpack_sc(wb0 + 4, sc0, mn0); tripi_q4k_unpack_sc(wb1 + 4, sc1, mn1);
        tripi_q4k_unpack_sc(wb2 + 4, sc2, mn2); tripi_q4k_unpack_sc(wb3 + 4, sc3, mn3);
        int32x4_t vs0 = vdupq_n_s32(0), vs1 = vdupq_n_s32(0), vs2 = vdupq_n_s32(0), vs3 = vdupq_n_s32(0);
        int32_t ms0 = 0, ms1 = 0, ms2 = 0, ms3 = 0;
        const uint8x16_t h0_0 = vld1q_u8(wb0 + 16), h1_0 = vld1q_u8(wb0 + 32);
        const uint8x16_t h0_1 = vld1q_u8(wb1 + 16), h1_1 = vld1q_u8(wb1 + 32);
        const uint8x16_t h0_2 = vld1q_u8(wb2 + 16), h1_2 = vld1q_u8(wb2 + 32);
        const uint8x16_t h0_3 = vld1q_u8(wb3 + 16), h1_3 = vld1q_u8(wb3 + 32);
        uint8_t u1 = 1, u2 = 2;
        for (int g = 0; g < 4; g++) {
            int8x16_t x0 = vld1q_s8(qx + g * 64 + 0),  x1 = vld1q_s8(qx + g * 64 + 16);
            int8x16_t x2 = vld1q_s8(qx + g * 64 + 32), x3 = vld1q_s8(qx + g * 64 + 48);
            const uint8x16_t vu1 = vdupq_n_u8(u1), vu2 = vdupq_n_u8(u2);
            const int g2 = 2 * g;
            const int32_t bm_a = bm[g2], bm_b = bm[g2 + 1];
            #define Q5K_ONE(WB, H0, H1, SC, MN, VS, MS) do { \
                uint8x16_t q0_ = vld1q_u8((WB) + 48 + g * 32), q1_ = vld1q_u8((WB) + 48 + g * 32 + 16); \
                int8x16_t lo0_ = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q0_, mask), vandq_u8(vtstq_u8((H0), vu1), v16))); \
                int8x16_t lo1_ = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q1_, mask), vandq_u8(vtstq_u8((H1), vu1), v16))); \
                int8x16_t hi0_ = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q0_, 4),  vandq_u8(vtstq_u8((H0), vu2), v16))); \
                int8x16_t hi1_ = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q1_, 4),  vandq_u8(vtstq_u8((H1), vu2), v16))); \
                (VS) = vmlaq_n_s32((VS), vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo0_, x0), lo1_, x1), (int32_t)(SC)[g2]); \
                (VS) = vmlaq_n_s32((VS), vdotq_s32(vdotq_s32(vdupq_n_s32(0), hi0_, x2), hi1_, x3), (int32_t)(SC)[g2 + 1]); \
                (MS) += (int32_t)(MN)[g2] * bm_a + (int32_t)(MN)[g2 + 1] * bm_b; \
            } while (0)
            Q5K_ONE(wb0, h0_0, h1_0, sc0, mn0, vs0, ms0); Q5K_ONE(wb1, h0_1, h1_1, sc1, mn1, vs1, ms1);
            Q5K_ONE(wb2, h0_2, h1_2, sc2, mn2, vs2, ms2); Q5K_ONE(wb3, h0_3, h1_3, sc3, mn3, vs3, ms3);
            #undef Q5K_ONE
            u1 <<= 2; u2 <<= 2;
        }
        uint16_t d0, m0, d1, m1, d2, m2, d3, m3;
        memcpy(&d0, wb0, 2); memcpy(&m0, wb0 + 2, 2); memcpy(&d1, wb1, 2); memcpy(&m1, wb1 + 2, 2);
        memcpy(&d2, wb2, 2); memcpy(&m2, wb2 + 2, 2); memcpy(&d3, wb3, 2); memcpy(&m3, wb3 + 2, 2);
        s0 += dx * (tripi_fp16_to_f32(d0) * (float)vaddvq_s32(vs0) - tripi_fp16_to_f32(m0) * (float)ms0);
        s1 += dx * (tripi_fp16_to_f32(d1) * (float)vaddvq_s32(vs1) - tripi_fp16_to_f32(m1) * (float)ms1);
        s2 += dx * (tripi_fp16_to_f32(d2) * (float)vaddvq_s32(vs2) - tripi_fp16_to_f32(m2) * (float)ms2);
        s3 += dx * (tripi_fp16_to_f32(d3) * (float)vaddvq_s32(vs3) - tripi_fp16_to_f32(m3) * (float)ms3);
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

static inline void tripi_gemm_q5k_m8(
    const uint8_t * restrict w_row, const TriPiQ8KBlock * restrict x_base,
    int x_stride_nb, int nb, int m_cur, float out_m[8]
) {
    const uint8x16_t mask = vdupq_n_u8(0x0F), v16 = vdupq_n_u8(16);
    float sm[8] = {0,0,0,0,0,0,0,0};
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb = w_row + (size_t)b * 176;
        __builtin_prefetch(wb + 352, 0, 1);
        uint16_t hd, hdm; memcpy(&hd, wb, 2); memcpy(&hdm, wb + 2, 2);
        const float wd = tripi_fp16_to_f32(hd), wdm = tripi_fp16_to_f32(hdm);
        uint8_t s[8], m[8]; tripi_q4k_unpack_sc(wb + 4, s, m);
        const uint8_t *qh = wb + 16, *qs = wb + 48;
        int32x4_t vs[8] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0),
                            vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
        int32_t msum[8] = {0,0,0,0,0,0,0,0};
        uint8_t u1 = 1, u2 = 2;
        uint8x16_t h0 = vld1q_u8(qh + 0), h1 = vld1q_u8(qh + 16);
        for (int g = 0; g < 4; g++) {
            uint8x16_t q0 = vld1q_u8(qs + g * 32), q1 = vld1q_u8(qs + g * 32 + 16);
            int8x16_t lo0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q0, mask), vandq_u8(vtstq_u8(h0, vdupq_n_u8(u1)), v16)));
            int8x16_t lo1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q1, mask), vandq_u8(vtstq_u8(h1, vdupq_n_u8(u1)), v16)));
            int8x16_t hi0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q0, 4),  vandq_u8(vtstq_u8(h0, vdupq_n_u8(u2)), v16)));
            int8x16_t hi1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q1, 4),  vandq_u8(vtstq_u8(h1, vdupq_n_u8(u2)), v16)));
            const int32_t sa = s[2 * g], sb = s[2 * g + 1], ma = m[2 * g], mb = m[2 * g + 1];
            for (int t = 0; t < m_cur; t++) {
                const TriPiQ8KBlock *xt = &x_base[t * x_stride_nb + b];
                const int8_t *qx = xt->qs + g * 64;
                vs[t] = vmlaq_n_s32(vs[t], vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo0, vld1q_s8(qx + 0)),  lo1, vld1q_s8(qx + 16)), sa);
                vs[t] = vmlaq_n_s32(vs[t], vdotq_s32(vdotq_s32(vdupq_n_s32(0), hi0, vld1q_s8(qx + 32)), hi1, vld1q_s8(qx + 48)), sb);
                msum[t] += ma * xt->bsum32[2 * g] + mb * xt->bsum32[2 * g + 1];
            }
            u1 <<= 2; u2 <<= 2;
        }
        for (int t = 0; t < m_cur; t++) sm[t] += x_base[t * x_stride_nb + b].d * (wd * (float)vaddvq_s32(vs[t]) - wdm * (float)msum[t]);
    }
    for (int t = 0; t < m_cur; t++) out_m[t] = sm[t];
}

// ============================================================================
// IQ2_XXS (66 B / 256 weights): 1-row, 4-row, and M=8 weight-stationary SDOT!
// ============================================================================
static inline void tripi_iq2xxs_unpack64(const uint8_t * restrict q2_bytes, int8x16_t w4[4], int32_t *sc0, int32_t *sc1) {
    const uint64_t *signs64 = (const uint64_t *)tripi_iq2_even_signs;
    uint32_t aux32[4];
    memcpy(aux32, q2_bytes, 16);
    const uint8_t *aux8 = (const uint8_t *)aux32;
    int8x16_t u0 = vcombine_s8(vld1_s8((const int8_t *)(tripi_iq2xxs_grid + aux8[0])),  vld1_s8((const int8_t *)(tripi_iq2xxs_grid + aux8[1])));
    int8x16_t u1 = vcombine_s8(vld1_s8((const int8_t *)(tripi_iq2xxs_grid + aux8[2])),  vld1_s8((const int8_t *)(tripi_iq2xxs_grid + aux8[3])));
    int8x16_t u2 = vcombine_s8(vld1_s8((const int8_t *)(tripi_iq2xxs_grid + aux8[8])),  vld1_s8((const int8_t *)(tripi_iq2xxs_grid + aux8[9])));
    int8x16_t u3 = vcombine_s8(vld1_s8((const int8_t *)(tripi_iq2xxs_grid + aux8[10])), vld1_s8((const int8_t *)(tripi_iq2xxs_grid + aux8[11])));
    int8x16_t s0 = vcombine_s8(vld1_s8((const int8_t *)(signs64 + ((aux32[1] >>  0) & 127))), vld1_s8((const int8_t *)(signs64 + ((aux32[1] >>  7) & 127))));
    int8x16_t s1 = vcombine_s8(vld1_s8((const int8_t *)(signs64 + ((aux32[1] >> 14) & 127))), vld1_s8((const int8_t *)(signs64 + ((aux32[1] >> 21) & 127))));
    int8x16_t s2 = vcombine_s8(vld1_s8((const int8_t *)(signs64 + ((aux32[3] >>  0) & 127))), vld1_s8((const int8_t *)(signs64 + ((aux32[3] >>  7) & 127))));
    int8x16_t s3 = vcombine_s8(vld1_s8((const int8_t *)(signs64 + ((aux32[3] >> 14) & 127))), vld1_s8((const int8_t *)(signs64 + ((aux32[3] >> 21) & 127))));
    w4[0] = vmulq_s8(u0, s0); w4[1] = vmulq_s8(u1, s1);
    w4[2] = vmulq_s8(u2, s2); w4[3] = vmulq_s8(u3, s3);
    *sc0 = 1 + 2 * (int32_t)(aux32[1] >> 28);
    *sc1 = 1 + 2 * (int32_t)(aux32[3] >> 28);
}

static inline float tripi_dot_iq2xxs_q8k_1row(const uint8_t * restrict w, const TriPiQ8KBlock * restrict x, int nb) {
    float sumf = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb = w + (size_t)b * 66;
        __builtin_prefetch(wb + 198, 0, 1);
        uint16_t hd; memcpy(&hd, wb, 2);
        const float d = tripi_fp16_to_f32(hd) * x[b].d;
        const int8_t *qx = x[b].qs;
        int32x4_t vs = vdupq_n_s32(0);
        for (int g = 0; g < 4; g++) {
            int8x16_t w4[4]; int32_t sc0, sc1;
            tripi_iq2xxs_unpack64(wb + 2 + g * 16, w4, &sc0, &sc1);
            vs = vmlaq_n_s32(vs, vdotq_s32(vdotq_s32(vdupq_n_s32(0), w4[0], vld1q_s8(qx + g * 64 + 0)),  w4[1], vld1q_s8(qx + g * 64 + 16)), sc0);
            vs = vmlaq_n_s32(vs, vdotq_s32(vdotq_s32(vdupq_n_s32(0), w4[2], vld1q_s8(qx + g * 64 + 32)), w4[3], vld1q_s8(qx + g * 64 + 48)), sc1);
        }
        sumf += d * (float)vaddvq_s32(vs);
    }
    return 0.125f * sumf;
}

static inline void tripi_dot_iq2xxs_q8k_4rows(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    const uint8_t * restrict w2, const uint8_t * restrict w3,
    const TriPiQ8KBlock * restrict x, int nb, float out[4]
) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int b = 0; b < nb; b++) {
        const size_t off = (size_t)b * 66;
        const uint8_t *wb0 = w0 + off, *wb1 = w1 + off, *wb2 = w2 + off, *wb3 = w3 + off;
        __builtin_prefetch(wb0 + 198, 0, 1); __builtin_prefetch(wb1 + 198, 0, 1);
        __builtin_prefetch(wb2 + 198, 0, 1); __builtin_prefetch(wb3 + 198, 0, 1);
        const float dx = x[b].d;
        const int8_t *qx = x[b].qs;
        int32x4_t vs0 = vdupq_n_s32(0), vs1 = vdupq_n_s32(0), vs2 = vdupq_n_s32(0), vs3 = vdupq_n_s32(0);
        for (int g = 0; g < 4; g++) {
            int8x16_t x0 = vld1q_s8(qx + g * 64 + 0),  x1 = vld1q_s8(qx + g * 64 + 16);
            int8x16_t x2 = vld1q_s8(qx + g * 64 + 32), x3 = vld1q_s8(qx + g * 64 + 48);
            #define IQ2XXS_ONE(WB, VS) do { \
                int8x16_t w4_[4]; int32_t ca_, cb_; \
                tripi_iq2xxs_unpack64((WB) + 2 + g * 16, w4_, &ca_, &cb_); \
                (VS) = vmlaq_n_s32((VS), vdotq_s32(vdotq_s32(vdupq_n_s32(0), w4_[0], x0), w4_[1], x1), ca_); \
                (VS) = vmlaq_n_s32((VS), vdotq_s32(vdotq_s32(vdupq_n_s32(0), w4_[2], x2), w4_[3], x3), cb_); \
            } while (0)
            IQ2XXS_ONE(wb0, vs0); IQ2XXS_ONE(wb1, vs1);
            IQ2XXS_ONE(wb2, vs2); IQ2XXS_ONE(wb3, vs3);
            #undef IQ2XXS_ONE
        }
        uint16_t d0, d1, d2, d3;
        memcpy(&d0, wb0, 2); memcpy(&d1, wb1, 2); memcpy(&d2, wb2, 2); memcpy(&d3, wb3, 2);
        s0 += dx * tripi_fp16_to_f32(d0) * (float)vaddvq_s32(vs0);
        s1 += dx * tripi_fp16_to_f32(d1) * (float)vaddvq_s32(vs1);
        s2 += dx * tripi_fp16_to_f32(d2) * (float)vaddvq_s32(vs2);
        s3 += dx * tripi_fp16_to_f32(d3) * (float)vaddvq_s32(vs3);
    }
    out[0] = 0.125f * s0; out[1] = 0.125f * s1; out[2] = 0.125f * s2; out[3] = 0.125f * s3;
}

static inline void tripi_gemm_iq2xxs_m8(
    const uint8_t * restrict w_row, const TriPiQ8KBlock * restrict x_base,
    int x_stride_nb, int nb, int m_cur, float out_m[8]
) {
    float sm[8] = {0,0,0,0,0,0,0,0};
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb = w_row + (size_t)b * 66;
        __builtin_prefetch(wb + 198, 0, 1);
        uint16_t hd; memcpy(&hd, wb, 2);
        const float wd = tripi_fp16_to_f32(hd);
        int32x4_t vs[8] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0),
                            vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
        for (int g = 0; g < 4; g++) {
            int8x16_t w4[4]; int32_t sc0, sc1;
            tripi_iq2xxs_unpack64(wb + 2 + g * 16, w4, &sc0, &sc1);
            for (int t = 0; t < m_cur; t++) {
                const int8_t *qx = x_base[t * x_stride_nb + b].qs + g * 64;
                vs[t] = vmlaq_n_s32(vs[t], vdotq_s32(vdotq_s32(vdupq_n_s32(0), w4[0], vld1q_s8(qx + 0)),  w4[1], vld1q_s8(qx + 16)), sc0);
                vs[t] = vmlaq_n_s32(vs[t], vdotq_s32(vdotq_s32(vdupq_n_s32(0), w4[2], vld1q_s8(qx + 32)), w4[3], vld1q_s8(qx + 48)), sc1);
            }
        }
        for (int t = 0; t < m_cur; t++) sm[t] += x_base[t * x_stride_nb + b].d * wd * (float)vaddvq_s32(vs[t]);
    }
    for (int t = 0; t < m_cur; t++) out_m[t] = 0.125f * sm[t];
}

// ============================================================================
// IQ3_XXS (98 B / 256 weights): 1-row, 4-row, and M=8 weight-stationary SDOT!
// ============================================================================
static inline void tripi_iq3xxs_unpack64(
    const uint8_t * restrict q3, const uint8_t * restrict gas,
    int8x16_t w4[4], int32_t *sc0, int32_t *sc1
) {
    const uint64_t *signs64 = (const uint64_t *)tripi_iq2_even_signs;
    uint32_t aux32[2];
    memcpy(aux32, gas, 8);
    uint32x4_t u0_32 = vld1q_dup_u32(&tripi_iq3xxs_grid[q3[ 0]]);
    u0_32 = vld1q_lane_u32(&tripi_iq3xxs_grid[q3[ 1]], u0_32, 1);
    u0_32 = vld1q_lane_u32(&tripi_iq3xxs_grid[q3[ 2]], u0_32, 2);
    u0_32 = vld1q_lane_u32(&tripi_iq3xxs_grid[q3[ 3]], u0_32, 3);
    uint32x4_t u1_32 = vld1q_dup_u32(&tripi_iq3xxs_grid[q3[ 4]]);
    u1_32 = vld1q_lane_u32(&tripi_iq3xxs_grid[q3[ 5]], u1_32, 1);
    u1_32 = vld1q_lane_u32(&tripi_iq3xxs_grid[q3[ 6]], u1_32, 2);
    u1_32 = vld1q_lane_u32(&tripi_iq3xxs_grid[q3[ 7]], u1_32, 3);
    uint32x4_t u2_32 = vld1q_dup_u32(&tripi_iq3xxs_grid[q3[ 8]]);
    u2_32 = vld1q_lane_u32(&tripi_iq3xxs_grid[q3[ 9]], u2_32, 1);
    u2_32 = vld1q_lane_u32(&tripi_iq3xxs_grid[q3[10]], u2_32, 2);
    u2_32 = vld1q_lane_u32(&tripi_iq3xxs_grid[q3[11]], u2_32, 3);
    uint32x4_t u3_32 = vld1q_dup_u32(&tripi_iq3xxs_grid[q3[12]]);
    u3_32 = vld1q_lane_u32(&tripi_iq3xxs_grid[q3[13]], u3_32, 1);
    u3_32 = vld1q_lane_u32(&tripi_iq3xxs_grid[q3[14]], u3_32, 2);
    u3_32 = vld1q_lane_u32(&tripi_iq3xxs_grid[q3[15]], u3_32, 3);
    int8x16_t s0 = vcombine_s8(vld1_s8((const int8_t *)(signs64 + ((aux32[0] >>  0) & 127))), vld1_s8((const int8_t *)(signs64 + ((aux32[0] >>  7) & 127))));
    int8x16_t s1 = vcombine_s8(vld1_s8((const int8_t *)(signs64 + ((aux32[0] >> 14) & 127))), vld1_s8((const int8_t *)(signs64 + ((aux32[0] >> 21) & 127))));
    int8x16_t s2 = vcombine_s8(vld1_s8((const int8_t *)(signs64 + ((aux32[1] >>  0) & 127))), vld1_s8((const int8_t *)(signs64 + ((aux32[1] >>  7) & 127))));
    int8x16_t s3 = vcombine_s8(vld1_s8((const int8_t *)(signs64 + ((aux32[1] >> 14) & 127))), vld1_s8((const int8_t *)(signs64 + ((aux32[1] >> 21) & 127))));
    w4[0] = vmulq_s8(vreinterpretq_s8_u32(u0_32), s0); w4[1] = vmulq_s8(vreinterpretq_s8_u32(u1_32), s1);
    w4[2] = vmulq_s8(vreinterpretq_s8_u32(u2_32), s2); w4[3] = vmulq_s8(vreinterpretq_s8_u32(u3_32), s3);
    *sc0 = 1 + 2 * (int32_t)(aux32[0] >> 28);
    *sc1 = 1 + 2 * (int32_t)(aux32[1] >> 28);
}

static inline float tripi_dot_iq3xxs_q8k_1row(const uint8_t * restrict w, const TriPiQ8KBlock * restrict x, int nb) {
    float sumf = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb = w + (size_t)b * 98;
        __builtin_prefetch(wb + 294, 0, 1);
        uint16_t hd; memcpy(&hd, wb, 2);
        const float d = tripi_fp16_to_f32(hd) * x[b].d;
        const int8_t *qx = x[b].qs;
        int32x4_t vs = vdupq_n_s32(0);
        for (int g = 0; g < 4; g++) {
            int8x16_t w4[4]; int32_t sc0, sc1;
            tripi_iq3xxs_unpack64(wb + 2 + g * 16, wb + 66 + g * 8, w4, &sc0, &sc1);
            vs = vmlaq_n_s32(vs, vdotq_s32(vdotq_s32(vdupq_n_s32(0), w4[0], vld1q_s8(qx + g * 64 + 0)),  w4[1], vld1q_s8(qx + g * 64 + 16)), sc0);
            vs = vmlaq_n_s32(vs, vdotq_s32(vdotq_s32(vdupq_n_s32(0), w4[2], vld1q_s8(qx + g * 64 + 32)), w4[3], vld1q_s8(qx + g * 64 + 48)), sc1);
        }
        sumf += d * (float)vaddvq_s32(vs);
    }
    return 0.25f * sumf;
}

static inline void tripi_dot_iq3xxs_q8k_4rows(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    const uint8_t * restrict w2, const uint8_t * restrict w3,
    const TriPiQ8KBlock * restrict x, int nb, float out[4]
) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int b = 0; b < nb; b++) {
        const size_t off = (size_t)b * 98;
        const uint8_t *wb0 = w0 + off, *wb1 = w1 + off, *wb2 = w2 + off, *wb3 = w3 + off;
        __builtin_prefetch(wb0 + 294, 0, 1); __builtin_prefetch(wb1 + 294, 0, 1);
        __builtin_prefetch(wb2 + 294, 0, 1); __builtin_prefetch(wb3 + 294, 0, 1);
        const float dx = x[b].d;
        const int8_t *qx = x[b].qs;
        int32x4_t vs0 = vdupq_n_s32(0), vs1 = vdupq_n_s32(0), vs2 = vdupq_n_s32(0), vs3 = vdupq_n_s32(0);
        for (int g = 0; g < 4; g++) {
            int8x16_t x0 = vld1q_s8(qx + g * 64 + 0),  x1 = vld1q_s8(qx + g * 64 + 16);
            int8x16_t x2 = vld1q_s8(qx + g * 64 + 32), x3 = vld1q_s8(qx + g * 64 + 48);
            #define IQ3XXS_ONE(WB, VS) do { \
                int8x16_t w4_[4]; int32_t ca_, cb_; \
                tripi_iq3xxs_unpack64((WB) + 2 + g * 16, (WB) + 66 + g * 8, w4_, &ca_, &cb_); \
                (VS) = vmlaq_n_s32((VS), vdotq_s32(vdotq_s32(vdupq_n_s32(0), w4_[0], x0), w4_[1], x1), ca_); \
                (VS) = vmlaq_n_s32((VS), vdotq_s32(vdotq_s32(vdupq_n_s32(0), w4_[2], x2), w4_[3], x3), cb_); \
            } while (0)
            IQ3XXS_ONE(wb0, vs0); IQ3XXS_ONE(wb1, vs1);
            IQ3XXS_ONE(wb2, vs2); IQ3XXS_ONE(wb3, vs3);
            #undef IQ3XXS_ONE
        }
        uint16_t d0, d1, d2, d3;
        memcpy(&d0, wb0, 2); memcpy(&d1, wb1, 2); memcpy(&d2, wb2, 2); memcpy(&d3, wb3, 2);
        s0 += dx * tripi_fp16_to_f32(d0) * (float)vaddvq_s32(vs0);
        s1 += dx * tripi_fp16_to_f32(d1) * (float)vaddvq_s32(vs1);
        s2 += dx * tripi_fp16_to_f32(d2) * (float)vaddvq_s32(vs2);
        s3 += dx * tripi_fp16_to_f32(d3) * (float)vaddvq_s32(vs3);
    }
    out[0] = 0.25f * s0; out[1] = 0.25f * s1; out[2] = 0.25f * s2; out[3] = 0.25f * s3;
}

static inline void tripi_gemm_iq3xxs_m8(
    const uint8_t * restrict w_row, const TriPiQ8KBlock * restrict x_base,
    int x_stride_nb, int nb, int m_cur, float out_m[8]
) {
    float sm[8] = {0,0,0,0,0,0,0,0};
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb = w_row + (size_t)b * 98;
        __builtin_prefetch(wb + 294, 0, 1);
        uint16_t hd; memcpy(&hd, wb, 2);
        const float wd = tripi_fp16_to_f32(hd);
        int32x4_t vs[8] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0),
                            vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
        for (int g = 0; g < 4; g++) {
            int8x16_t w4[4]; int32_t sc0, sc1;
            tripi_iq3xxs_unpack64(wb + 2 + g * 16, wb + 66 + g * 8, w4, &sc0, &sc1);
            for (int t = 0; t < m_cur; t++) {
                const int8_t *qx = x_base[t * x_stride_nb + b].qs + g * 64;
                vs[t] = vmlaq_n_s32(vs[t], vdotq_s32(vdotq_s32(vdupq_n_s32(0), w4[0], vld1q_s8(qx + 0)),  w4[1], vld1q_s8(qx + 16)), sc0);
                vs[t] = vmlaq_n_s32(vs[t], vdotq_s32(vdotq_s32(vdupq_n_s32(0), w4[2], vld1q_s8(qx + 32)), w4[3], vld1q_s8(qx + 48)), sc1);
            }
        }
        for (int t = 0; t < m_cur; t++) sm[t] += x_base[t * x_stride_nb + b].d * wd * (float)vaddvq_s32(vs[t]);
    }
    for (int t = 0; t < m_cur; t++) out_m[t] = 0.25f * sm[t];
}

// ============================================================================
// IQ3_S (110 B / 256 weights): 1-row, 4-row, and M=8 weight-stationary SDOT!
// ============================================================================
static inline void tripi_iq3s_unpack64(
    const uint8_t * restrict qs, const uint8_t * restrict qh, const uint8_t * restrict signs_b,
    uint8_t sc_byte, int8x16_t w4[4], int32_t *sc0, int32_t *sc1
) {
    static const uint8_t k_m1a[16] = {0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1};
    static const uint8_t k_m1b[16] = {2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3};
    static const uint8_t k_m2[16]  = {1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128};
    const uint8x16_t m1a = vld1q_u8(k_m1a), m1b = vld1q_u8(k_m1b), m2 = vld1q_u8(k_m2), one = vdupq_n_u8(1);
    const uint32_t h0 = (uint32_t)qh[0], h1 = (uint32_t)qh[1];
    uint32x4_t u0_32 = vld1q_dup_u32(&tripi_iq3s_grid[qs[ 0] | ((h0 << 8) & 256u)]);
    u0_32 = vld1q_lane_u32(&tripi_iq3s_grid[qs[ 1] | ((h0 << 7) & 256u)], u0_32, 1);
    u0_32 = vld1q_lane_u32(&tripi_iq3s_grid[qs[ 2] | ((h0 << 6) & 256u)], u0_32, 2);
    u0_32 = vld1q_lane_u32(&tripi_iq3s_grid[qs[ 3] | ((h0 << 5) & 256u)], u0_32, 3);
    uint32x4_t u1_32 = vld1q_dup_u32(&tripi_iq3s_grid[qs[ 4] | ((h0 << 4) & 256u)]);
    u1_32 = vld1q_lane_u32(&tripi_iq3s_grid[qs[ 5] | ((h0 << 3) & 256u)], u1_32, 1);
    u1_32 = vld1q_lane_u32(&tripi_iq3s_grid[qs[ 6] | ((h0 << 2) & 256u)], u1_32, 2);
    u1_32 = vld1q_lane_u32(&tripi_iq3s_grid[qs[ 7] | ((h0 << 1) & 256u)], u1_32, 3);
    uint32x4_t u2_32 = vld1q_dup_u32(&tripi_iq3s_grid[qs[ 8] | ((h1 << 8) & 256u)]);
    u2_32 = vld1q_lane_u32(&tripi_iq3s_grid[qs[ 9] | ((h1 << 7) & 256u)], u2_32, 1);
    u2_32 = vld1q_lane_u32(&tripi_iq3s_grid[qs[10] | ((h1 << 6) & 256u)], u2_32, 2);
    u2_32 = vld1q_lane_u32(&tripi_iq3s_grid[qs[11] | ((h1 << 5) & 256u)], u2_32, 3);
    uint32x4_t u3_32 = vld1q_dup_u32(&tripi_iq3s_grid[qs[12] | ((h1 << 4) & 256u)]);
    u3_32 = vld1q_lane_u32(&tripi_iq3s_grid[qs[13] | ((h1 << 3) & 256u)], u3_32, 1);
    u3_32 = vld1q_lane_u32(&tripi_iq3s_grid[qs[14] | ((h1 << 2) & 256u)], u3_32, 2);
    u3_32 = vld1q_lane_u32(&tripi_iq3s_grid[qs[15] | ((h1 << 1) & 256u)], u3_32, 3);
    int8x16_t u0 = vreinterpretq_s8_u32(u0_32);
    int8x16_t u1 = vreinterpretq_s8_u32(u1_32);
    int8x16_t u2 = vreinterpretq_s8_u32(u2_32);
    int8x16_t u3 = vreinterpretq_s8_u32(u3_32);

    uint32_t sg0, sg1;
    memcpy(&sg0, signs_b + 0, 4);
    memcpy(&sg1, signs_b + 4, 4);
    uint8x16_t vs0 = vreinterpretq_u8_u32(vdupq_n_u32(sg0));
    uint8x16_t vs1 = vreinterpretq_u8_u32(vdupq_n_u32(sg1));
    int8x16_t sn0 = vreinterpretq_s8_u8(vorrq_u8(vceqq_u8(vandq_u8(vqtbl1q_u8(vs0, m1a), m2), m2), one));
    int8x16_t sn1 = vreinterpretq_s8_u8(vorrq_u8(vceqq_u8(vandq_u8(vqtbl1q_u8(vs0, m1b), m2), m2), one));
    int8x16_t sn2 = vreinterpretq_s8_u8(vorrq_u8(vceqq_u8(vandq_u8(vqtbl1q_u8(vs1, m1a), m2), m2), one));
    int8x16_t sn3 = vreinterpretq_s8_u8(vorrq_u8(vceqq_u8(vandq_u8(vqtbl1q_u8(vs1, m1b), m2), m2), one));
    w4[0] = vmulq_s8(u0, sn0); w4[1] = vmulq_s8(u1, sn1);
    w4[2] = vmulq_s8(u2, sn2); w4[3] = vmulq_s8(u3, sn3);
    *sc0 = 1 + 2 * (int32_t)(sc_byte & 0x0F);
    *sc1 = 1 + 2 * (int32_t)(sc_byte >> 4);
}

static inline float tripi_dot_iq3s_q8k_1row(const uint8_t * restrict w, const TriPiQ8KBlock * restrict x, int nb) {
    float sumf = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb = w + (size_t)b * 110;
        __builtin_prefetch(wb + 330, 0, 1);
        uint16_t hd; memcpy(&hd, wb, 2);
        const float d = tripi_fp16_to_f32(hd) * x[b].d;
        const int8_t *qx = x[b].qs;
        int32x4_t vs = vdupq_n_s32(0);
        for (int g = 0; g < 4; g++) {
            int8x16_t w4[4]; int32_t sc0, sc1;
            tripi_iq3s_unpack64(wb + 2 + g * 16, wb + 66 + g * 2, wb + 74 + g * 8, wb[106 + g], w4, &sc0, &sc1);
            vs = vmlaq_n_s32(vs, vdotq_s32(vdotq_s32(vdupq_n_s32(0), w4[0], vld1q_s8(qx + g * 64 + 0)),  w4[1], vld1q_s8(qx + g * 64 + 16)), sc0);
            vs = vmlaq_n_s32(vs, vdotq_s32(vdotq_s32(vdupq_n_s32(0), w4[2], vld1q_s8(qx + g * 64 + 32)), w4[3], vld1q_s8(qx + g * 64 + 48)), sc1);
        }
        sumf += d * (float)vaddvq_s32(vs);
    }
    return sumf;
}

static inline void tripi_dot_iq3s_q8k_4rows(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    const uint8_t * restrict w2, const uint8_t * restrict w3,
    const TriPiQ8KBlock * restrict x, int nb, float out[4]
) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int b = 0; b < nb; b++) {
        const size_t off = (size_t)b * 110;
        const uint8_t *wb0 = w0 + off, *wb1 = w1 + off, *wb2 = w2 + off, *wb3 = w3 + off;
        __builtin_prefetch(wb0 + 330, 0, 1); __builtin_prefetch(wb1 + 330, 0, 1);
        __builtin_prefetch(wb2 + 330, 0, 1); __builtin_prefetch(wb3 + 330, 0, 1);
        const float dx = x[b].d;
        const int8_t *qx = x[b].qs;
        int32x4_t vs0 = vdupq_n_s32(0), vs1 = vdupq_n_s32(0), vs2 = vdupq_n_s32(0), vs3 = vdupq_n_s32(0);
        for (int g = 0; g < 4; g++) {
            int8x16_t x0 = vld1q_s8(qx + g * 64 + 0),  x1 = vld1q_s8(qx + g * 64 + 16);
            int8x16_t x2 = vld1q_s8(qx + g * 64 + 32), x3 = vld1q_s8(qx + g * 64 + 48);
            #define IQ3S_ONE(WB, VS) do { \
                int8x16_t w4_[4]; int32_t ca_, cb_; \
                tripi_iq3s_unpack64((WB) + 2 + g * 16, (WB) + 66 + g * 2, (WB) + 74 + g * 8, (WB)[106 + g], w4_, &ca_, &cb_); \
                (VS) = vmlaq_n_s32((VS), vdotq_s32(vdotq_s32(vdupq_n_s32(0), w4_[0], x0), w4_[1], x1), ca_); \
                (VS) = vmlaq_n_s32((VS), vdotq_s32(vdotq_s32(vdupq_n_s32(0), w4_[2], x2), w4_[3], x3), cb_); \
            } while (0)
            IQ3S_ONE(wb0, vs0); IQ3S_ONE(wb1, vs1);
            IQ3S_ONE(wb2, vs2); IQ3S_ONE(wb3, vs3);
            #undef IQ3S_ONE
        }
        uint16_t d0, d1, d2, d3;
        memcpy(&d0, wb0, 2); memcpy(&d1, wb1, 2); memcpy(&d2, wb2, 2); memcpy(&d3, wb3, 2);
        s0 += dx * tripi_fp16_to_f32(d0) * (float)vaddvq_s32(vs0);
        s1 += dx * tripi_fp16_to_f32(d1) * (float)vaddvq_s32(vs1);
        s2 += dx * tripi_fp16_to_f32(d2) * (float)vaddvq_s32(vs2);
        s3 += dx * tripi_fp16_to_f32(d3) * (float)vaddvq_s32(vs3);
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

static inline void tripi_gemm_iq3s_m8(
    const uint8_t * restrict w_row, const TriPiQ8KBlock * restrict x_base,
    int x_stride_nb, int nb, int m_cur, float out_m[8]
) {
    float sm[8] = {0,0,0,0,0,0,0,0};
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb = w_row + (size_t)b * 110;
        __builtin_prefetch(wb + 330, 0, 1);
        uint16_t hd; memcpy(&hd, wb, 2);
        const float wd = tripi_fp16_to_f32(hd);
        int32x4_t vs[8] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0),
                            vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
        for (int g = 0; g < 4; g++) {
            int8x16_t w4[4]; int32_t sc0, sc1;
            tripi_iq3s_unpack64(wb + 2 + g * 16, wb + 66 + g * 2, wb + 74 + g * 8, wb[106 + g], w4, &sc0, &sc1);
            for (int t = 0; t < m_cur; t++) {
                const int8_t *qx = x_base[t * x_stride_nb + b].qs + g * 64;
                vs[t] = vmlaq_n_s32(vs[t], vdotq_s32(vdotq_s32(vdupq_n_s32(0), w4[0], vld1q_s8(qx + 0)),  w4[1], vld1q_s8(qx + 16)), sc0);
                vs[t] = vmlaq_n_s32(vs[t], vdotq_s32(vdotq_s32(vdupq_n_s32(0), w4[2], vld1q_s8(qx + 32)), w4[3], vld1q_s8(qx + 48)), sc1);
            }
        }
        for (int t = 0; t < m_cur; t++) sm[t] += x_base[t * x_stride_nb + b].d * wd * (float)vaddvq_s32(vs[t]);
    }
    for (int t = 0; t < m_cur; t++) out_m[t] = sm[t];
}

// ============================================================================
// IQ2_S (82 B / 256 weights): 1-row, 4-row, and M=8 weight-stationary SDOT!
// ============================================================================
static inline void tripi_iq2s_unpack64(
    const uint8_t * restrict qs, const uint8_t * restrict qh, const uint8_t * restrict signs_b,
    const uint8_t * restrict scales, int8x16_t w4[4], int32_t sc4[4]
) {
    static const uint8_t k_m1a[16] = {0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1};
    static const uint8_t k_m1b[16] = {2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3};
    static const uint8_t k_m2[16]  = {1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128};
    const uint8x16_t m1a = vld1q_u8(k_m1a), m1b = vld1q_u8(k_m1b), m2 = vld1q_u8(k_m2), one = vdupq_n_u8(1);

    int8x16_t u0 = vcombine_s8(vld1_s8((const int8_t *)(tripi_iq2s_grid + (qs[0] | (((uint32_t)qh[0] << 8) & 0x300u)))),
                               vld1_s8((const int8_t *)(tripi_iq2s_grid + (qs[1] | (((uint32_t)qh[0] << 6) & 0x300u)))));
    int8x16_t u1 = vcombine_s8(vld1_s8((const int8_t *)(tripi_iq2s_grid + (qs[2] | (((uint32_t)qh[0] << 4) & 0x300u)))),
                               vld1_s8((const int8_t *)(tripi_iq2s_grid + (qs[3] | (((uint32_t)qh[0] << 2) & 0x300u)))));
    int8x16_t u2 = vcombine_s8(vld1_s8((const int8_t *)(tripi_iq2s_grid + (qs[4] | (((uint32_t)qh[1] << 8) & 0x300u)))),
                               vld1_s8((const int8_t *)(tripi_iq2s_grid + (qs[5] | (((uint32_t)qh[1] << 6) & 0x300u)))));
    int8x16_t u3 = vcombine_s8(vld1_s8((const int8_t *)(tripi_iq2s_grid + (qs[6] | (((uint32_t)qh[1] << 4) & 0x300u)))),
                               vld1_s8((const int8_t *)(tripi_iq2s_grid + (qs[7] | (((uint32_t)qh[1] << 2) & 0x300u)))));

    uint32_t sg0, sg1;
    memcpy(&sg0, signs_b + 0, 4);
    memcpy(&sg1, signs_b + 4, 4);
    uint8x16_t vs0 = vreinterpretq_u8_u32(vdupq_n_u32(sg0));
    uint8x16_t vs1 = vreinterpretq_u8_u32(vdupq_n_u32(sg1));
    int8x16_t sn0 = vreinterpretq_s8_u8(vorrq_u8(vceqq_u8(vandq_u8(vqtbl1q_u8(vs0, m1a), m2), m2), one));
    int8x16_t sn1 = vreinterpretq_s8_u8(vorrq_u8(vceqq_u8(vandq_u8(vqtbl1q_u8(vs0, m1b), m2), m2), one));
    int8x16_t sn2 = vreinterpretq_s8_u8(vorrq_u8(vceqq_u8(vandq_u8(vqtbl1q_u8(vs1, m1a), m2), m2), one));
    int8x16_t sn3 = vreinterpretq_s8_u8(vorrq_u8(vceqq_u8(vandq_u8(vqtbl1q_u8(vs1, m1b), m2), m2), one));
    w4[0] = vmulq_s8(u0, sn0); w4[1] = vmulq_s8(u1, sn1);
    w4[2] = vmulq_s8(u2, sn2); w4[3] = vmulq_s8(u3, sn3);
    sc4[0] = 1 + 2 * (int32_t)(scales[0] & 0x0F);
    sc4[1] = 1 + 2 * (int32_t)(scales[0] >> 4);
    sc4[2] = 1 + 2 * (int32_t)(scales[1] & 0x0F);
    sc4[3] = 1 + 2 * (int32_t)(scales[1] >> 4);
}

static inline float tripi_dot_iq2s_q8k_1row(const uint8_t * restrict w, const TriPiQ8KBlock * restrict x, int nb) {
    float sumf = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb = w + (size_t)b * 82;
        __builtin_prefetch(wb + 246, 0, 1);
        uint16_t hd; memcpy(&hd, wb, 2);
        const float d = tripi_fp16_to_f32(hd) * x[b].d;
        const int8_t *qx = x[b].qs;
        int32x4_t vs = vdupq_n_s32(0);
        for (int g = 0; g < 4; g++) {
            int8x16_t w4[4]; int32_t sc4[4];
            tripi_iq2s_unpack64(wb + 2 + g * 8, wb + 66 + g * 2, wb + 34 + g * 8, wb + 74 + g * 2, w4, sc4);
            vs = vmlaq_n_s32(vs, vdotq_s32(vdupq_n_s32(0), w4[0], vld1q_s8(qx + g * 64 + 0)),  sc4[0]);
            vs = vmlaq_n_s32(vs, vdotq_s32(vdupq_n_s32(0), w4[1], vld1q_s8(qx + g * 64 + 16)), sc4[1]);
            vs = vmlaq_n_s32(vs, vdotq_s32(vdupq_n_s32(0), w4[2], vld1q_s8(qx + g * 64 + 32)), sc4[2]);
            vs = vmlaq_n_s32(vs, vdotq_s32(vdupq_n_s32(0), w4[3], vld1q_s8(qx + g * 64 + 48)), sc4[3]);
        }
        sumf += d * (float)vaddvq_s32(vs);
    }
    return 0.125f * sumf;
}

static inline void tripi_dot_iq2s_q8k_4rows(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    const uint8_t * restrict w2, const uint8_t * restrict w3,
    const TriPiQ8KBlock * restrict x, int nb, float out[4]
) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int b = 0; b < nb; b++) {
        const size_t off = (size_t)b * 82;
        const uint8_t *wb0 = w0 + off, *wb1 = w1 + off, *wb2 = w2 + off, *wb3 = w3 + off;
        __builtin_prefetch(wb0 + 246, 0, 1); __builtin_prefetch(wb1 + 246, 0, 1);
        __builtin_prefetch(wb2 + 246, 0, 1); __builtin_prefetch(wb3 + 246, 0, 1);
        const float dx = x[b].d;
        const int8_t *qx = x[b].qs;
        int32x4_t vs0 = vdupq_n_s32(0), vs1 = vdupq_n_s32(0), vs2 = vdupq_n_s32(0), vs3 = vdupq_n_s32(0);
        for (int g = 0; g < 4; g++) {
            int8x16_t x0 = vld1q_s8(qx + g * 64 + 0),  x1 = vld1q_s8(qx + g * 64 + 16);
            int8x16_t x2 = vld1q_s8(qx + g * 64 + 32), x3 = vld1q_s8(qx + g * 64 + 48);
            #define IQ2S_ONE(WB, VS) do { \
                int8x16_t w4_[4]; int32_t sc_[4]; \
                tripi_iq2s_unpack64((WB) + 2 + g * 8, (WB) + 66 + g * 2, (WB) + 34 + g * 8, (WB) + 74 + g * 2, w4_, sc_); \
                (VS) = vmlaq_n_s32((VS), vdotq_s32(vdupq_n_s32(0), w4_[0], x0), sc_[0]); \
                (VS) = vmlaq_n_s32((VS), vdotq_s32(vdupq_n_s32(0), w4_[1], x1), sc_[1]); \
                (VS) = vmlaq_n_s32((VS), vdotq_s32(vdupq_n_s32(0), w4_[2], x2), sc_[2]); \
                (VS) = vmlaq_n_s32((VS), vdotq_s32(vdupq_n_s32(0), w4_[3], x3), sc_[3]); \
            } while (0)
            IQ2S_ONE(wb0, vs0); IQ2S_ONE(wb1, vs1);
            IQ2S_ONE(wb2, vs2); IQ2S_ONE(wb3, vs3);
            #undef IQ2S_ONE
        }
        uint16_t d0, d1, d2, d3;
        memcpy(&d0, wb0, 2); memcpy(&d1, wb1, 2); memcpy(&d2, wb2, 2); memcpy(&d3, wb3, 2);
        s0 += dx * tripi_fp16_to_f32(d0) * (float)vaddvq_s32(vs0);
        s1 += dx * tripi_fp16_to_f32(d1) * (float)vaddvq_s32(vs1);
        s2 += dx * tripi_fp16_to_f32(d2) * (float)vaddvq_s32(vs2);
        s3 += dx * tripi_fp16_to_f32(d3) * (float)vaddvq_s32(vs3);
    }
    out[0] = 0.125f * s0; out[1] = 0.125f * s1; out[2] = 0.125f * s2; out[3] = 0.125f * s3;
}

static inline void tripi_gemm_iq2s_m8(
    const uint8_t * restrict w_row, const TriPiQ8KBlock * restrict x_base,
    int x_stride_nb, int nb, int m_cur, float out_m[8]
) {
    float sm[8] = {0,0,0,0,0,0,0,0};
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb = w_row + (size_t)b * 82;
        __builtin_prefetch(wb + 246, 0, 1);
        uint16_t hd; memcpy(&hd, wb, 2);
        const float wd = tripi_fp16_to_f32(hd);
        int32x4_t vs[8] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0),
                            vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
        for (int g = 0; g < 4; g++) {
            int8x16_t w4[4]; int32_t sc4[4];
            tripi_iq2s_unpack64(wb + 2 + g * 8, wb + 66 + g * 2, wb + 34 + g * 8, wb + 74 + g * 2, w4, sc4);
            for (int t = 0; t < m_cur; t++) {
                const int8_t *qx = x_base[t * x_stride_nb + b].qs + g * 64;
                vs[t] = vmlaq_n_s32(vs[t], vdotq_s32(vdupq_n_s32(0), w4[0], vld1q_s8(qx + 0)),  sc4[0]);
                vs[t] = vmlaq_n_s32(vs[t], vdotq_s32(vdupq_n_s32(0), w4[1], vld1q_s8(qx + 16)), sc4[1]);
                vs[t] = vmlaq_n_s32(vs[t], vdotq_s32(vdupq_n_s32(0), w4[2], vld1q_s8(qx + 32)), sc4[2]);
                vs[t] = vmlaq_n_s32(vs[t], vdotq_s32(vdupq_n_s32(0), w4[3], vld1q_s8(qx + 48)), sc4[3]);
            }
        }
        for (int t = 0; t < m_cur; t++) sm[t] += x_base[t * x_stride_nb + b].d * wd * (float)vaddvq_s32(vs[t]);
    }
    for (int t = 0; t < m_cur; t++) out_m[t] = 0.125f * sm[t];
}

// ============================================================================
// IQ2_XS (74 B / 256 weights): 1-row, 4-row, and M=8 weight-stationary SDOT!
// ============================================================================
static inline void tripi_iq2xs_unpack64(
    const uint8_t * restrict qs_bytes, const uint8_t * restrict scales,
    int8x16_t w4[4], int32_t sc4[4]
) {
    const uint64_t *signs64 = (const uint64_t *)tripi_iq2_even_signs;
    uint16_t q[8];
    memcpy(q, qs_bytes, 16);
    int8x16_t u0 = vcombine_s8(vld1_s8((const int8_t *)(tripi_iq2xs_grid + (q[0] & 511u))),
                               vld1_s8((const int8_t *)(tripi_iq2xs_grid + (q[1] & 511u))));
    int8x16_t u1 = vcombine_s8(vld1_s8((const int8_t *)(tripi_iq2xs_grid + (q[2] & 511u))),
                               vld1_s8((const int8_t *)(tripi_iq2xs_grid + (q[3] & 511u))));
    int8x16_t u2 = vcombine_s8(vld1_s8((const int8_t *)(tripi_iq2xs_grid + (q[4] & 511u))),
                               vld1_s8((const int8_t *)(tripi_iq2xs_grid + (q[5] & 511u))));
    int8x16_t u3 = vcombine_s8(vld1_s8((const int8_t *)(tripi_iq2xs_grid + (q[6] & 511u))),
                               vld1_s8((const int8_t *)(tripi_iq2xs_grid + (q[7] & 511u))));
    int8x16_t s0 = vcombine_s8(vld1_s8((const int8_t *)(signs64 + (q[0] >> 9))),
                               vld1_s8((const int8_t *)(signs64 + (q[1] >> 9))));
    int8x16_t s1 = vcombine_s8(vld1_s8((const int8_t *)(signs64 + (q[2] >> 9))),
                               vld1_s8((const int8_t *)(signs64 + (q[3] >> 9))));
    int8x16_t s2 = vcombine_s8(vld1_s8((const int8_t *)(signs64 + (q[4] >> 9))),
                               vld1_s8((const int8_t *)(signs64 + (q[5] >> 9))));
    int8x16_t s3 = vcombine_s8(vld1_s8((const int8_t *)(signs64 + (q[6] >> 9))),
                               vld1_s8((const int8_t *)(signs64 + (q[7] >> 9))));
    w4[0] = vmulq_s8(u0, s0); w4[1] = vmulq_s8(u1, s1);
    w4[2] = vmulq_s8(u2, s2); w4[3] = vmulq_s8(u3, s3);
    sc4[0] = 1 + 2 * (int32_t)(scales[0] & 0x0F);
    sc4[1] = 1 + 2 * (int32_t)(scales[0] >> 4);
    sc4[2] = 1 + 2 * (int32_t)(scales[1] & 0x0F);
    sc4[3] = 1 + 2 * (int32_t)(scales[1] >> 4);
}

static inline float tripi_dot_iq2xs_q8k_1row(const uint8_t * restrict w, const TriPiQ8KBlock * restrict x, int nb) {
    float sumf = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb = w + (size_t)b * 74;
        __builtin_prefetch(wb + 222, 0, 1);
        uint16_t hd; memcpy(&hd, wb, 2);
        const float d = tripi_fp16_to_f32(hd) * x[b].d;
        const int8_t *qx = x[b].qs;
        int32x4_t vs = vdupq_n_s32(0);
        for (int g = 0; g < 4; g++) {
            int8x16_t w4[4]; int32_t sc4[4];
            tripi_iq2xs_unpack64(wb + 2 + g * 16, wb + 66 + g * 2, w4, sc4);
            vs = vmlaq_n_s32(vs, vdotq_s32(vdupq_n_s32(0), w4[0], vld1q_s8(qx + g * 64 + 0)),  sc4[0]);
            vs = vmlaq_n_s32(vs, vdotq_s32(vdupq_n_s32(0), w4[1], vld1q_s8(qx + g * 64 + 16)), sc4[1]);
            vs = vmlaq_n_s32(vs, vdotq_s32(vdupq_n_s32(0), w4[2], vld1q_s8(qx + g * 64 + 32)), sc4[2]);
            vs = vmlaq_n_s32(vs, vdotq_s32(vdupq_n_s32(0), w4[3], vld1q_s8(qx + g * 64 + 48)), sc4[3]);
        }
        sumf += d * (float)vaddvq_s32(vs);
    }
    return 0.125f * sumf;
}

static inline void tripi_dot_iq2xs_q8k_4rows(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    const uint8_t * restrict w2, const uint8_t * restrict w3,
    const TriPiQ8KBlock * restrict x, int nb, float out[4]
) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int b = 0; b < nb; b++) {
        const size_t off = (size_t)b * 74;
        const uint8_t *wb0 = w0 + off, *wb1 = w1 + off, *wb2 = w2 + off, *wb3 = w3 + off;
        __builtin_prefetch(wb0 + 222, 0, 1); __builtin_prefetch(wb1 + 222, 0, 1);
        __builtin_prefetch(wb2 + 222, 0, 1); __builtin_prefetch(wb3 + 222, 0, 1);
        const float dx = x[b].d;
        const int8_t *qx = x[b].qs;
        int32x4_t vs0 = vdupq_n_s32(0), vs1 = vdupq_n_s32(0), vs2 = vdupq_n_s32(0), vs3 = vdupq_n_s32(0);
        for (int g = 0; g < 4; g++) {
            int8x16_t x0 = vld1q_s8(qx + g * 64 + 0),  x1 = vld1q_s8(qx + g * 64 + 16);
            int8x16_t x2 = vld1q_s8(qx + g * 64 + 32), x3 = vld1q_s8(qx + g * 64 + 48);
            #define IQ2XS_ONE(WB, VS) do { \
                int8x16_t w4_[4]; int32_t sc_[4]; \
                tripi_iq2xs_unpack64((WB) + 2 + g * 16, (WB) + 66 + g * 2, w4_, sc_); \
                (VS) = vmlaq_n_s32((VS), vdotq_s32(vdupq_n_s32(0), w4_[0], x0), sc_[0]); \
                (VS) = vmlaq_n_s32((VS), vdotq_s32(vdupq_n_s32(0), w4_[1], x1), sc_[1]); \
                (VS) = vmlaq_n_s32((VS), vdotq_s32(vdupq_n_s32(0), w4_[2], x2), sc_[2]); \
                (VS) = vmlaq_n_s32((VS), vdotq_s32(vdupq_n_s32(0), w4_[3], x3), sc_[3]); \
            } while (0)
            IQ2XS_ONE(wb0, vs0); IQ2XS_ONE(wb1, vs1);
            IQ2XS_ONE(wb2, vs2); IQ2XS_ONE(wb3, vs3);
            #undef IQ2XS_ONE
        }
        uint16_t d0, d1, d2, d3;
        memcpy(&d0, wb0, 2); memcpy(&d1, wb1, 2); memcpy(&d2, wb2, 2); memcpy(&d3, wb3, 2);
        s0 += dx * tripi_fp16_to_f32(d0) * (float)vaddvq_s32(vs0);
        s1 += dx * tripi_fp16_to_f32(d1) * (float)vaddvq_s32(vs1);
        s2 += dx * tripi_fp16_to_f32(d2) * (float)vaddvq_s32(vs2);
        s3 += dx * tripi_fp16_to_f32(d3) * (float)vaddvq_s32(vs3);
    }
    out[0] = 0.125f * s0; out[1] = 0.125f * s1; out[2] = 0.125f * s2; out[3] = 0.125f * s3;
}

static inline void tripi_gemm_iq2xs_m8(
    const uint8_t * restrict w_row, const TriPiQ8KBlock * restrict x_base,
    int x_stride_nb, int nb, int m_cur, float out_m[8]
) {
    float sm[8] = {0,0,0,0,0,0,0,0};
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb = w_row + (size_t)b * 74;
        __builtin_prefetch(wb + 222, 0, 1);
        uint16_t hd; memcpy(&hd, wb, 2);
        const float wd = tripi_fp16_to_f32(hd);
        int32x4_t vs[8] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0),
                            vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
        for (int g = 0; g < 4; g++) {
            int8x16_t w4[4]; int32_t sc4[4];
            tripi_iq2xs_unpack64(wb + 2 + g * 16, wb + 66 + g * 2, w4, sc4);
            for (int t = 0; t < m_cur; t++) {
                const int8_t *qx = x_base[t * x_stride_nb + b].qs + g * 64;
                vs[t] = vmlaq_n_s32(vs[t], vdotq_s32(vdupq_n_s32(0), w4[0], vld1q_s8(qx + 0)),  sc4[0]);
                vs[t] = vmlaq_n_s32(vs[t], vdotq_s32(vdupq_n_s32(0), w4[1], vld1q_s8(qx + 16)), sc4[1]);
                vs[t] = vmlaq_n_s32(vs[t], vdotq_s32(vdupq_n_s32(0), w4[2], vld1q_s8(qx + 32)), sc4[2]);
                vs[t] = vmlaq_n_s32(vs[t], vdotq_s32(vdupq_n_s32(0), w4[3], vld1q_s8(qx + 48)), sc4[3]);
            }
        }
        for (int t = 0; t < m_cur; t++) sm[t] += x_base[t * x_stride_nb + b].d * wd * (float)vaddvq_s32(vs[t]);
    }
    for (int t = 0; t < m_cur; t++) out_m[t] = 0.125f * sm[t];
}

// ============================================================================
// IQ1_M (56 B / 256 weights) & lossless IQ1M_FAST (304 B / 4x256 = 2.375 bpw)
// ============================================================================
#if !defined(TRIPI_QUANT_USE_COMMON) || defined(TRIPI_QUANT_COMMON_IMPL)
#if defined(TRIPI_QUANT_COMMON_IMPL)
uint64_t tripi_iq1m_grid_w[4096] __attribute__((aligned(64)));
int32_t  tripi_iq1m_sc2_lut[64][2] __attribute__((aligned(64)));
#else
static uint64_t tripi_iq1m_grid_w[4096] __attribute__((aligned(64)));
static int32_t  tripi_iq1m_sc2_lut[64][2] __attribute__((aligned(64)));
#endif

static __attribute__((constructor)) void tripi_iq1m_init_tables(void) {
    for (int i = 0; i < 2048; i++) {
        uint64_t raw = tripi_iq1s_grid[i];
        uint8_t bp[8], bn[8];
        for (int k = 0; k < 8; k++) {
            int8_t g = (int8_t)((raw >> (k * 8)) & 0xFFu);
            bp[k] = (uint8_t)(int8_t)(g * 8 + 1);
            bn[k] = (uint8_t)(int8_t)(g * 8 - 1);
        }
        uint64_t vp, vn;
        memcpy(&vp, bp, 8);
        memcpy(&vn, bn, 8);
        tripi_iq1m_grid_w[i]        = vp;
        tripi_iq1m_grid_w[i + 2048] = vn;
    }
    for (int i = 0; i < 64; i++) {
        tripi_iq1m_sc2_lut[i][0] = 1 + 2 * (i & 7);
        tripi_iq1m_sc2_lut[i][1] = 1 + 2 * ((i >> 3) & 7);
    }
}
#endif /* !TRIPI_QUANT_USE_COMMON || TRIPI_QUANT_COMMON_IMPL */

static inline void tripi_iq1m_unpack64(
    const uint8_t * restrict qs, const uint8_t * restrict qh, uint16_t sc_word,
    int8x16_t w4[4], int32_t sc4[4]
) {
    const uint64_t * restrict gw = tripi_iq1m_grid_w;
    uint64_t qs64; memcpy(&qs64, qs, 8);
    uint32_t qh32; memcpy(&qh32, qh, 4);

    w4[0] = vreinterpretq_s8_u64(vcombine_u64(
        vld1_u64(gw + ((uint32_t)(qs64 & 0xFFu)         | ((qh32 << 8) & 0xF00u))),
        vld1_u64(gw + ((uint32_t)((qs64 >> 8) & 0xFFu)  | ((qh32 << 4) & 0xF00u)))));
    w4[1] = vreinterpretq_s8_u64(vcombine_u64(
        vld1_u64(gw + ((uint32_t)((qs64 >> 16) & 0xFFu) | (qh32 & 0xF00u))),
        vld1_u64(gw + ((uint32_t)((qs64 >> 24) & 0xFFu) | ((qh32 >> 4) & 0xF00u)))));
    w4[2] = vreinterpretq_s8_u64(vcombine_u64(
        vld1_u64(gw + ((uint32_t)((qs64 >> 32) & 0xFFu) | ((qh32 >> 8) & 0xF00u))),
        vld1_u64(gw + ((uint32_t)((qs64 >> 40) & 0xFFu) | ((qh32 >> 12) & 0xF00u)))));
    w4[3] = vreinterpretq_s8_u64(vcombine_u64(
        vld1_u64(gw + ((uint32_t)((qs64 >> 48) & 0xFFu) | ((qh32 >> 16) & 0xF00u))),
        vld1_u64(gw + ((uint32_t)((qs64 >> 56) & 0xFFu) | ((qh32 >> 20) & 0xF00u)))));

    sc4[0] = 1 + 2 * (int32_t)((sc_word >> 0) & 7u);
    sc4[1] = 1 + 2 * (int32_t)((sc_word >> 3) & 7u);
    sc4[2] = 1 + 2 * (int32_t)((sc_word >> 6) & 7u);
    sc4[3] = 1 + 2 * (int32_t)((sc_word >> 9) & 7u);
}

static inline float tripi_iq1m_block_d(const uint16_t sc[4]) {
    uint16_t hd = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0u) |
                             ((sc[2] >> 4) & 0x0f00u) | (sc[3] & 0xf000u));
    return tripi_fp16_to_f32(hd);
}

static inline float tripi_dot_iq1m_q8k_1row(const uint8_t * restrict w, const TriPiQ8KBlock * restrict x, int nb) {
    const uint64_t * restrict gw = tripi_iq1m_grid_w;
    float sumf = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb = w + (size_t)b * 56;
        __builtin_prefetch(wb + 168, 0, 1);
        uint16_t sc[4]; memcpy(sc, wb + 48, 8);
        const float d = tripi_iq1m_block_d(sc) * x[b].d;
        const int8_t *qx = x[b].qs;
        int32x4_t vs = vdupq_n_s32(0);
        for (int g = 0; g < 4; g++) {
            uint64_t qs64; memcpy(&qs64, wb + g * 8, 8);
            uint32_t qh32; memcpy(&qh32, wb + 32 + g * 4, 4);
            int8x16_t w0 = vreinterpretq_s8_u64(vcombine_u64(
                vld1_u64(gw + ((uint32_t)(qs64 & 0xFFu)         | ((qh32 << 8) & 0xF00u))),
                vld1_u64(gw + ((uint32_t)((qs64 >> 8) & 0xFFu)  | ((qh32 << 4) & 0xF00u)))));
            int8x16_t w1 = vreinterpretq_s8_u64(vcombine_u64(
                vld1_u64(gw + ((uint32_t)((qs64 >> 16) & 0xFFu) | (qh32 & 0xF00u))),
                vld1_u64(gw + ((uint32_t)((qs64 >> 24) & 0xFFu) | ((qh32 >> 4) & 0xF00u)))));
            int8x16_t w2 = vreinterpretq_s8_u64(vcombine_u64(
                vld1_u64(gw + ((uint32_t)((qs64 >> 32) & 0xFFu) | ((qh32 >> 8) & 0xF00u))),
                vld1_u64(gw + ((uint32_t)((qs64 >> 40) & 0xFFu) | ((qh32 >> 12) & 0xF00u)))));
            int8x16_t w3 = vreinterpretq_s8_u64(vcombine_u64(
                vld1_u64(gw + ((uint32_t)((qs64 >> 48) & 0xFFu) | ((qh32 >> 16) & 0xF00u))),
                vld1_u64(gw + ((uint32_t)((qs64 >> 56) & 0xFFu) | ((qh32 >> 20) & 0xF00u)))));
            int32x4_t p0 = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(qx + g * 64 + 0));
            int32x4_t p1 = vdotq_s32(vdupq_n_s32(0), w1, vld1q_s8(qx + g * 64 + 16));
            int32x4_t p2 = vdotq_s32(vdupq_n_s32(0), w2, vld1q_s8(qx + g * 64 + 32));
            int32x4_t p3 = vdotq_s32(vdupq_n_s32(0), w3, vld1q_s8(qx + g * 64 + 48));
            int32x4_t sm = vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3));
            uint32_t sw = sc[g];
            int32x4_t vsc = vcombine_s32(vld1_s32(tripi_iq1m_sc2_lut[sw & 63u]),
                                         vld1_s32(tripi_iq1m_sc2_lut[(sw >> 6) & 63u]));
            vs = vmlaq_s32(vs, sm, vsc);
        }
        sumf += d * (float)vaddvq_s32(vs);
    }
    return 0.125f * sumf;
}

static inline void tripi_dot_iq1m_q8k_4rows(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    const uint8_t * restrict w2, const uint8_t * restrict w3,
    const TriPiQ8KBlock * restrict x, int nb, float out[4]
) {
    const uint64_t * restrict gw = tripi_iq1m_grid_w;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int b = 0; b < nb; b++) {
        const size_t off = (size_t)b * 56;
        const uint8_t *wb0 = w0 + off, *wb1 = w1 + off, *wb2 = w2 + off, *wb3 = w3 + off;
        __builtin_prefetch(wb0 + 168, 0, 0); __builtin_prefetch(wb1 + 168, 0, 0);
        __builtin_prefetch(wb2 + 168, 0, 0); __builtin_prefetch(wb3 + 168, 0, 0);
        uint16_t sc0[4], sc1[4], sc2[4], sc3[4];
        memcpy(sc0, wb0 + 48, 8); memcpy(sc1, wb1 + 48, 8);
        memcpy(sc2, wb2 + 48, 8); memcpy(sc3, wb3 + 48, 8);
        const float dx = x[b].d;
        const int8_t *qx = x[b].qs;
        int32x4_t vs0 = vdupq_n_s32(0), vs1 = vdupq_n_s32(0), vs2 = vdupq_n_s32(0), vs3 = vdupq_n_s32(0);
        for (int g = 0; g < 4; g++) {
            int8x16_t x0 = vld1q_s8(qx + g * 64 + 0),  x1 = vld1q_s8(qx + g * 64 + 16);
            int8x16_t x2 = vld1q_s8(qx + g * 64 + 32), x3 = vld1q_s8(qx + g * 64 + 48);
            #define IQ1M_ONE(WB, SCW, VS) do { \
                uint64_t qs64_; memcpy(&qs64_, (WB) + g * 8, 8); \
                uint32_t qh32_; memcpy(&qh32_, (WB) + 32 + g * 4, 4); \
                uint64x2_t u0_ = vcombine_u64( \
                    vld1_u64(gw + ((uint32_t)(qs64_ & 0xFFu)         | ((qh32_ << 8) & 0xF00u))), \
                    vld1_u64(gw + ((uint32_t)((qs64_ >> 8) & 0xFFu)  | ((qh32_ << 4) & 0xF00u)))); \
                uint64x2_t u1_ = vcombine_u64( \
                    vld1_u64(gw + ((uint32_t)((qs64_ >> 16) & 0xFFu) | (qh32_ & 0xF00u))), \
                    vld1_u64(gw + ((uint32_t)((qs64_ >> 24) & 0xFFu) | ((qh32_ >> 4) & 0xF00u)))); \
                uint64x2_t u2_ = vcombine_u64( \
                    vld1_u64(gw + ((uint32_t)((qs64_ >> 32) & 0xFFu) | ((qh32_ >> 8) & 0xF00u))), \
                    vld1_u64(gw + ((uint32_t)((qs64_ >> 40) & 0xFFu) | ((qh32_ >> 12) & 0xF00u)))); \
                uint64x2_t u3_ = vcombine_u64( \
                    vld1_u64(gw + ((uint32_t)((qs64_ >> 48) & 0xFFu) | ((qh32_ >> 16) & 0xF00u))), \
                    vld1_u64(gw + ((uint32_t)((qs64_ >> 56) & 0xFFu) | ((qh32_ >> 20) & 0xF00u)))); \
                int32x4_t p0_ = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u64(u0_), x0); \
                int32x4_t p1_ = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u64(u1_), x1); \
                int32x4_t p2_ = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u64(u2_), x2); \
                int32x4_t p3_ = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u64(u3_), x3); \
                int32x4_t sm_ = vpaddq_s32(vpaddq_s32(p0_, p1_), vpaddq_s32(p2_, p3_)); \
                uint32_t sw_ = (SCW); \
                int32x4_t vsc_ = vcombine_s32(vld1_s32(tripi_iq1m_sc2_lut[sw_ & 63u]), \
                                              vld1_s32(tripi_iq1m_sc2_lut[(sw_ >> 6) & 63u])); \
                (VS) = vmlaq_s32((VS), sm_, vsc_); \
            } while (0)
            IQ1M_ONE(wb0, sc0[g], vs0); IQ1M_ONE(wb1, sc1[g], vs1);
            IQ1M_ONE(wb2, sc2[g], vs2); IQ1M_ONE(wb3, sc3[g], vs3);
            #undef IQ1M_ONE
        }
        s0 += dx * tripi_iq1m_block_d(sc0) * (float)vaddvq_s32(vs0);
        s1 += dx * tripi_iq1m_block_d(sc1) * (float)vaddvq_s32(vs1);
        s2 += dx * tripi_iq1m_block_d(sc2) * (float)vaddvq_s32(vs2);
        s3 += dx * tripi_iq1m_block_d(sc3) * (float)vaddvq_s32(vs3);
    }
    out[0] = 0.125f * s0; out[1] = 0.125f * s1; out[2] = 0.125f * s2; out[3] = 0.125f * s3;
}

// Lossless 4-row interleaved compact IQ1M_FAST (304 B / 4x256 weights = 2.375 bpw, 0.000e+00 bit-exact!)
typedef struct __attribute__((aligned(16))) {
    uint8_t  u[4][4][16]; // 256 B: 2-bit u=g+1 in {0,1,2}, row-contiguous 16w chunks
    uint8_t  dm[4][4];    //  16 B: 1 bit per 8w half-group (1 if delta==-1, 0 if +1)
    uint8_t  sc_p[4][6];  //  24 B: 4 x 12-bit sub-block scales packed into 48 bits/row
    uint16_t dh[4];       //   8 B: exact raw fp16 super-block scale d (0.125f applied once)
} TriPiIq1mFastBlk4;
_Static_assert(sizeof(TriPiIq1mFastBlk4) == 304, "TriPiIq1mFastBlk4 must be 304 bytes");

typedef struct __attribute__((aligned(64))) {
    int32_t clo[4][16][2]; // 512 B: delta-bias table for k=0,1
    int32_t chi[4][16][2]; // 512 B: delta-bias table for k=2,3
} TriPiIq1mCorr1;

static inline void tripi_prep_iq1m_corr1(const TriPiQ8KBlock * restrict q8k, int nb, TriPiIq1mCorr1 * restrict corr) {
    for (int b = 0; b < nb; b++) {
        const int8_t *qs = q8k[b].qs;
        int32_t s8[32];
        for (int j = 0; j < 32; j++) s8[j] = (int32_t)vaddlv_s8(vld1_s8(qs + j * 8));
        for (int g = 0; g < 4; g++) {
            const int32_t *sg = s8 + g * 8;
            for (int m = 0; m < 16; m++) {
                corr[b].clo[g][m][0] = ((m & 1) ? -9 : -7) * sg[0] + ((m & 2) ? -9 : -7) * sg[1];
                corr[b].clo[g][m][1] = ((m & 4) ? -9 : -7) * sg[2] + ((m & 8) ? -9 : -7) * sg[3];
                corr[b].chi[g][m][0] = ((m & 1) ? -9 : -7) * sg[4] + ((m & 2) ? -9 : -7) * sg[5];
                corr[b].chi[g][m][1] = ((m & 4) ? -9 : -7) * sg[6] + ((m & 8) ? -9 : -7) * sg[7];
            }
        }
    }
}

static inline void tripi_dot_iq1mf_q8k_4rows(
    const uint8_t * restrict quad_w, const TriPiQ8KBlock * restrict x,
    const TriPiIq1mCorr1 * restrict corr, int nb, float out[4]
) {
    const TriPiIq1mFastBlk4 * restrict blks = (const TriPiIq1mFastBlk4 *)quad_w;
    const uint8x16_t m3 = vdupq_n_u8(0x03);
    float32x4_t vsum = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; b++) {
        const TriPiIq1mFastBlk4 *B = &blks[b];
        if (b + 2 < nb) __builtin_prefetch(B + 2, 0, 0);
        const int8_t *qx = x[b].qs;
        const TriPiIq1mCorr1 *C = &corr[b];
        uint64_t sc64_0 = 0, sc64_1 = 0, sc64_2 = 0, sc64_3 = 0;
        memcpy(&sc64_0, B->sc_p[0], 6); memcpy(&sc64_1, B->sc_p[1], 6);
        memcpy(&sc64_2, B->sc_p[2], 6); memcpy(&sc64_3, B->sc_p[3], 6);
        uint32_t dm32_0, dm32_1, dm32_2, dm32_3;
        memcpy(&dm32_0, B->dm[0], 4); memcpy(&dm32_1, B->dm[1], 4);
        memcpy(&dm32_2, B->dm[2], 4); memcpy(&dm32_3, B->dm[3], 4);
        int32x4_t vs0 = vdupq_n_s32(0), vs1 = vdupq_n_s32(0), vs2 = vdupq_n_s32(0), vs3 = vdupq_n_s32(0);
        for (int g = 0; g < 4; g++) {
            int8x16_t x0 = vld1q_s8(qx + g * 64 +  0), x1 = vld1q_s8(qx + g * 64 + 16);
            int8x16_t x2 = vld1q_s8(qx + g * 64 + 32), x3 = vld1q_s8(qx + g * 64 + 48);
            const int32_t (*clo)[2] = C->clo[g];
            const int32_t (*chi)[2] = C->chi[g];
            #define IQ1MF_ROW(RI, SC64, DM32, VS) do { \
                uint8x16_t r_ = vld1q_u8(B->u[(RI)][g]); \
                int32x4_t p0_ = vusdotq_s32(vdupq_n_s32(0), vandq_u8(r_, m3), x0); \
                int32x4_t p1_ = vusdotq_s32(vdupq_n_s32(0), vandq_u8(vshrq_n_u8(r_, 2), m3), x1); \
                int32x4_t p2_ = vusdotq_s32(vdupq_n_s32(0), vandq_u8(vshrq_n_u8(r_, 4), m3), x2); \
                int32x4_t p3_ = vusdotq_s32(vdupq_n_s32(0), vshrq_n_u8(r_, 6), x3); \
                int32x4_t s_ = vshlq_n_s32(vpaddq_s32(vpaddq_s32(p0_, p1_), vpaddq_s32(p2_, p3_)), 3); \
                uint32_t dm_ = (DM32) & 0xFFu; (DM32) >>= 8; \
                int32x4_t dc_ = vcombine_s32(vld1_s32(clo[dm_ & 0xFu]), vld1_s32(chi[dm_ >> 4])); \
                uint32_t sw_ = (uint32_t)((SC64) & 0xFFFu); (SC64) >>= 12; \
                int32x4_t vsc_ = vcombine_s32(vld1_s32(tripi_iq1m_sc2_lut[sw_ & 63u]), \
                                              vld1_s32(tripi_iq1m_sc2_lut[(sw_ >> 6) & 63u])); \
                (VS) = vmlaq_s32((VS), vaddq_s32(s_, dc_), vsc_); \
            } while (0)
            IQ1MF_ROW(0, sc64_0, dm32_0, vs0); IQ1MF_ROW(1, sc64_1, dm32_1, vs1);
            IQ1MF_ROW(2, sc64_2, dm32_2, vs2); IQ1MF_ROW(3, sc64_3, dm32_3, vs3);
            #undef IQ1MF_ROW
        }
        int32x4_t sums = vpaddq_s32(vpaddq_s32(vs0, vs1), vpaddq_s32(vs2, vs3));
        float32x4_t dv = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(B->dh)));
        vsum = vfmaq_f32(vsum, vcvtq_f32_s32(sums), vmulq_n_f32(dv, 0.125f * x[b].d));
    }
    vst1q_f32(out, vsum);
}

static inline void tripi_gemm_iq1m_m8(
    const uint8_t * restrict w_row, const TriPiQ8KBlock * restrict x_base,
    int x_stride_nb, int nb, int m_cur, float out_m[8]
) {
    float sm[8] = {0,0,0,0,0,0,0,0};
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb = w_row + (size_t)b * 56;
        __builtin_prefetch(wb + 168, 0, 1);
        uint16_t sc[4]; memcpy(sc, wb + 48, 8);
        const float wd = tripi_iq1m_block_d(sc);
        int32x4_t vs[8] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0),
                            vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
        for (int g = 0; g < 4; g++) {
            int8x16_t w4[4]; int32_t sc4[4];
            tripi_iq1m_unpack64(wb + g * 8, wb + 32 + g * 4, sc[g], w4, sc4);
            for (int t = 0; t < m_cur; t++) {
                const int8_t *qx = x_base[t * x_stride_nb + b].qs + g * 64;
                vs[t] = vmlaq_n_s32(vs[t], vdotq_s32(vdupq_n_s32(0), w4[0], vld1q_s8(qx + 0)),  sc4[0]);
                vs[t] = vmlaq_n_s32(vs[t], vdotq_s32(vdupq_n_s32(0), w4[1], vld1q_s8(qx + 16)), sc4[1]);
                vs[t] = vmlaq_n_s32(vs[t], vdotq_s32(vdupq_n_s32(0), w4[2], vld1q_s8(qx + 32)), sc4[2]);
                vs[t] = vmlaq_n_s32(vs[t], vdotq_s32(vdupq_n_s32(0), w4[3], vld1q_s8(qx + 48)), sc4[3]);
            }
        }
        for (int t = 0; t < m_cur; t++) sm[t] += x_base[t * x_stride_nb + b].d * wd * (float)vaddvq_s32(vs[t]);
    }
    for (int t = 0; t < m_cur; t++) out_m[t] = 0.125f * sm[t];
}

// ============================================================================
// IQ4_XS (136 B / 256 weights): 1-row, 4-row, and M=8 weight-stationary SDOT!
// ============================================================================
static inline int32_t tripi_iq4xs_sc(const uint8_t *wb, int g) {
    uint16_t sh;
    memcpy(&sh, wb + 2, 2);
    int sc = ((wb[4 + (g >> 1)] >> (4 * (g & 1))) & 0x0F) | (((sh >> (2 * g)) & 3) << 4);
    return sc - 32;
}

static inline float tripi_dot_iq4xs_q8k_1row(const uint8_t * restrict w, const TriPiQ8KBlock * restrict x, int nb) {
    const int8x16_t lut = vld1q_s8(TRIPI_IQ4NL_LUT);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float sumf = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb = w + (size_t)b * 136;
        __builtin_prefetch(wb + 272, 0, 1);
        uint16_t hd; memcpy(&hd, wb, 2);
        const float d = tripi_fp16_to_f32(hd) * x[b].d;
        const int8_t *qx = x[b].qs;
        int32x4_t vs = vdupq_n_s32(0);
        for (int g = 0; g < 8; g++) {
            uint8x16_t q = vld1q_u8(wb + 8 + g * 16);
            int8x16_t lo = vqtbl1q_s8(lut, vandq_u8(q, mask));
            int8x16_t hi = vqtbl1q_s8(lut, vshrq_n_u8(q, 4));
            int32x4_t p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(qx + g * 32)), hi, vld1q_s8(qx + g * 32 + 16));
            vs = vmlaq_n_s32(vs, p, tripi_iq4xs_sc(wb, g));
        }
        sumf += d * (float)vaddvq_s32(vs);
    }
    return sumf;
}

static inline void tripi_dot_iq4xs_q8k_4rows(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    const uint8_t * restrict w2, const uint8_t * restrict w3,
    const TriPiQ8KBlock * restrict x, int nb, float out[4]
) {
    const int8x16_t lut = vld1q_s8(TRIPI_IQ4NL_LUT);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int b = 0; b < nb; b++) {
        const size_t off = (size_t)b * 136;
        const uint8_t *wb0 = w0 + off, *wb1 = w1 + off, *wb2 = w2 + off, *wb3 = w3 + off;
        __builtin_prefetch(wb0 + 408, 0, 1); __builtin_prefetch(wb1 + 408, 0, 1);
        __builtin_prefetch(wb2 + 408, 0, 1); __builtin_prefetch(wb3 + 408, 0, 1);
        const float dx = x[b].d;
        const int8_t *qx = x[b].qs;
        int32x4_t vs0 = vdupq_n_s32(0), vs1 = vdupq_n_s32(0), vs2 = vdupq_n_s32(0), vs3 = vdupq_n_s32(0);
        for (int g = 0; g < 8; g++) {
            int8x16_t xa = vld1q_s8(qx + g * 32), xb = vld1q_s8(qx + g * 32 + 16);
            #define IQ4XS_ONE(WB, VS) do { \
                uint8x16_t q_ = vld1q_u8((WB) + 8 + g * 16); \
                int8x16_t lo_ = vqtbl1q_s8(lut, vandq_u8(q_, mask)); \
                int8x16_t hi_ = vqtbl1q_s8(lut, vshrq_n_u8(q_, 4)); \
                int32x4_t p_  = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo_, xa), hi_, xb); \
                (VS) = vmlaq_n_s32((VS), p_, tripi_iq4xs_sc((WB), g)); \
            } while (0)
            IQ4XS_ONE(wb0, vs0); IQ4XS_ONE(wb1, vs1);
            IQ4XS_ONE(wb2, vs2); IQ4XS_ONE(wb3, vs3);
            #undef IQ4XS_ONE
        }
        uint16_t d0, d1, d2, d3;
        memcpy(&d0, wb0, 2); memcpy(&d1, wb1, 2); memcpy(&d2, wb2, 2); memcpy(&d3, wb3, 2);
        s0 += dx * tripi_fp16_to_f32(d0) * (float)vaddvq_s32(vs0);
        s1 += dx * tripi_fp16_to_f32(d1) * (float)vaddvq_s32(vs1);
        s2 += dx * tripi_fp16_to_f32(d2) * (float)vaddvq_s32(vs2);
        s3 += dx * tripi_fp16_to_f32(d3) * (float)vaddvq_s32(vs3);
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

static inline void tripi_gemm_iq4xs_m8(
    const uint8_t * restrict w_row, const TriPiQ8KBlock * restrict x_base,
    int x_stride_nb, int nb, int m_cur, float out_m[8]
) {
    const int8x16_t lut = vld1q_s8(TRIPI_IQ4NL_LUT);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float sm[8] = {0,0,0,0,0,0,0,0};
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb = w_row + (size_t)b * 136;
        __builtin_prefetch(wb + 272, 0, 1);
        uint16_t hd; memcpy(&hd, wb, 2);
        const float wd = tripi_fp16_to_f32(hd);
        int32x4_t vs[8] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0),
                            vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
        for (int g = 0; g < 8; g++) {
            uint8x16_t q = vld1q_u8(wb + 8 + g * 16);
            int8x16_t lo = vqtbl1q_s8(lut, vandq_u8(q, mask));
            int8x16_t hi = vqtbl1q_s8(lut, vshrq_n_u8(q, 4));
            const int32_t sc = tripi_iq4xs_sc(wb, g);
            for (int t = 0; t < m_cur; t++) {
                const int8_t *qx = x_base[t * x_stride_nb + b].qs + g * 32;
                int32x4_t p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(qx)), hi, vld1q_s8(qx + 16));
                vs[t] = vmlaq_n_s32(vs[t], p, sc);
            }
        }
        for (int t = 0; t < m_cur; t++) sm[t] += x_base[t * x_stride_nb + b].d * wd * (float)vaddvq_s32(vs[t]);
    }
    for (int t = 0; t < m_cur; t++) out_m[t] = sm[t];
}

// ============================================================================
// BF16 (2 B / weight): Exact NEON widening FP32 1-row, 4-row, and M=8 kernels!
// ============================================================================
static inline float tripi_dot_bf16_f32_1row(const uint16_t * restrict w, const float * restrict x, int K) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= K; i += 8) {
        uint16x8_t b = vld1q_u16(w + i);
        float32x4_t w0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16));
        float32x4_t w1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(b), 16));
        a0 = vfmaq_f32(a0, w0, vld1q_f32(x + i));
        a1 = vfmaq_f32(a1, w1, vld1q_f32(x + i + 4));
    }
    float s = vaddvq_f32(vaddq_f32(a0, a1));
    for (; i < K; i++) s += tripi_bf16_to_f32(w[i]) * x[i];
    return s;
}

static inline void tripi_dot_bf16_f32_4rows(
    const uint16_t * restrict w0, const uint16_t * restrict w1,
    const uint16_t * restrict w2, const uint16_t * restrict w3,
    const float * restrict x, int K, float out[4]
) {
    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
    float32x4_t b0 = vdupq_n_f32(0), b1 = vdupq_n_f32(0), b2 = vdupq_n_f32(0), b3 = vdupq_n_f32(0);
    int i = 0;
    for (; i + 8 <= K; i += 8) {
        float32x4_t x0 = vld1q_f32(x + i), x1 = vld1q_f32(x + i + 4);
        uint16x8_t u0 = vld1q_u16(w0 + i), u1 = vld1q_u16(w1 + i), u2 = vld1q_u16(w2 + i), u3 = vld1q_u16(w3 + i);
        a0 = vfmaq_f32(a0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u0),  16)), x0);
        b0 = vfmaq_f32(b0, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(u0), 16)), x1);
        a1 = vfmaq_f32(a1, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u1),  16)), x0);
        b1 = vfmaq_f32(b1, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(u1), 16)), x1);
        a2 = vfmaq_f32(a2, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u2),  16)), x0);
        b2 = vfmaq_f32(b2, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(u2), 16)), x1);
        a3 = vfmaq_f32(a3, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u3),  16)), x0);
        b3 = vfmaq_f32(b3, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(u3), 16)), x1);
    }
    out[0] = vaddvq_f32(vaddq_f32(a0, b0));
    out[1] = vaddvq_f32(vaddq_f32(a1, b1));
    out[2] = vaddvq_f32(vaddq_f32(a2, b2));
    out[3] = vaddvq_f32(vaddq_f32(a3, b3));
    for (; i < K; i++) {
        float xi = x[i];
        out[0] += tripi_bf16_to_f32(w0[i]) * xi;
        out[1] += tripi_bf16_to_f32(w1[i]) * xi;
        out[2] += tripi_bf16_to_f32(w2[i]) * xi;
        out[3] += tripi_bf16_to_f32(w3[i]) * xi;
    }
}

static inline void tripi_gemm_bf16_m8(
    const uint16_t * restrict w_row, const float * restrict x_base,
    int x_stride, int K, int m_cur, float out_m[8]
) {
    float32x4_t acc[8];
    for (int t = 0; t < m_cur; t++) acc[t] = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= K; i += 8) {
        uint16x8_t b = vld1q_u16(w_row + i);
        float32x4_t w0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16));
        float32x4_t w1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(b), 16));
        for (int t = 0; t < m_cur; t++) {
            const float *xt = x_base + (size_t)t * x_stride + i;
            acc[t] = vfmaq_f32(acc[t], w0, vld1q_f32(xt));
            acc[t] = vfmaq_f32(acc[t], w1, vld1q_f32(xt + 4));
        }
    }
    for (int t = 0; t < m_cur; t++) {
        float s = vaddvq_f32(acc[t]);
        for (int j = i; j < K; j++) s += tripi_bf16_to_f32(w_row[j]) * x_base[(size_t)t * x_stride + j];
        out_m[t] = s;
    }
}

// ============================================================================
// F16 (2 B / weight): Exact NEON widening FP32 1-row, 4-row, and M=8 kernels!
// ============================================================================
static inline float tripi_dot_f16_f32_1row(const __fp16 * restrict w, const float * restrict x, int K) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= K; i += 8) {
        float16x8_t h = vld1q_f16(w + i);
        a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(h)),  vld1q_f32(x + i));
        a1 = vfmaq_f32(a1, vcvt_f32_f16(vget_high_f16(h)), vld1q_f32(x + i + 4));
    }
    float s = vaddvq_f32(vaddq_f32(a0, a1));
    for (; i < K; i++) s += (float)w[i] * x[i];
    return s;
}

static inline void tripi_dot_f16_f32_4rows(
    const __fp16 * restrict w0, const __fp16 * restrict w1,
    const __fp16 * restrict w2, const __fp16 * restrict w3,
    const float * restrict x, int K, float out[4]
) {
    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
    float32x4_t b0 = vdupq_n_f32(0), b1 = vdupq_n_f32(0), b2 = vdupq_n_f32(0), b3 = vdupq_n_f32(0);
    int i = 0;
    for (; i + 8 <= K; i += 8) {
        float32x4_t x0 = vld1q_f32(x + i), x1 = vld1q_f32(x + i + 4);
        float16x8_t h0 = vld1q_f16(w0 + i), h1 = vld1q_f16(w1 + i), h2 = vld1q_f16(w2 + i), h3 = vld1q_f16(w3 + i);
        a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(h0)),  x0);
        b0 = vfmaq_f32(b0, vcvt_f32_f16(vget_high_f16(h0)), x1);
        a1 = vfmaq_f32(a1, vcvt_f32_f16(vget_low_f16(h1)),  x0);
        b1 = vfmaq_f32(b1, vcvt_f32_f16(vget_high_f16(h1)), x1);
        a2 = vfmaq_f32(a2, vcvt_f32_f16(vget_low_f16(h2)),  x0);
        b2 = vfmaq_f32(b2, vcvt_f32_f16(vget_high_f16(h2)), x1);
        a3 = vfmaq_f32(a3, vcvt_f32_f16(vget_low_f16(h3)),  x0);
        b3 = vfmaq_f32(b3, vcvt_f32_f16(vget_high_f16(h3)), x1);
    }
    out[0] = vaddvq_f32(vaddq_f32(a0, b0));
    out[1] = vaddvq_f32(vaddq_f32(a1, b1));
    out[2] = vaddvq_f32(vaddq_f32(a2, b2));
    out[3] = vaddvq_f32(vaddq_f32(a3, b3));
    for (; i < K; i++) {
        float xi = x[i];
        out[0] += (float)w0[i] * xi;
        out[1] += (float)w1[i] * xi;
        out[2] += (float)w2[i] * xi;
        out[3] += (float)w3[i] * xi;
    }
}

static inline void tripi_gemm_f16_m8(
    const __fp16 * restrict w_row, const float * restrict x_base,
    int x_stride, int K, int m_cur, float out_m[8]
) {
    float32x4_t acc[8];
    for (int t = 0; t < m_cur; t++) acc[t] = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= K; i += 8) {
        float16x8_t h = vld1q_f16(w_row + i);
        float32x4_t w0 = vcvt_f32_f16(vget_low_f16(h));
        float32x4_t w1 = vcvt_f32_f16(vget_high_f16(h));
        for (int t = 0; t < m_cur; t++) {
            const float *xt = x_base + (size_t)t * x_stride + i;
            acc[t] = vfmaq_f32(acc[t], w0, vld1q_f32(xt));
            acc[t] = vfmaq_f32(acc[t], w1, vld1q_f32(xt + 4));
        }
    }
    for (int t = 0; t < m_cur; t++) {
        float s = vaddvq_f32(acc[t]);
        for (int j = i; j < K; j++) s += (float)w_row[j] * x_base[(size_t)t * x_stride + j];
        out_m[t] = s;
    }
}

// ============================================================================
// IQ4_NL M=8 weight-stationary SDOT + F32 1-row/4-row/M=8 NEON kernels!
// ============================================================================
static inline void tripi_gemm_iq4nl_m8(
    const uint8_t * restrict w_row, const TriPiQ80Block * restrict x_base,
    int x_stride_nb, int nb, int m_cur, float out_m[8]
) {
    const int8x16_t lut = vld1q_s8(TRIPI_IQ4NL_LUT);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float sm[8] = {0,0,0,0,0,0,0,0};
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb = w_row + (size_t)b * 18;
        __builtin_prefetch(wb + 72, 0, 1);
        uint16_t hd; memcpy(&hd, wb, 2);
        const float wd = tripi_fp16_to_f32(hd);
        uint8x16_t q = vld1q_u8(wb + 2);
        int8x16_t lo = vqtbl1q_s8(lut, vandq_u8(q, mask));
        int8x16_t hi = vqtbl1q_s8(lut, vshrq_n_u8(q, 4));
        for (int t = 0; t < m_cur; t++) {
            const TriPiQ80Block *xt = &x_base[t * x_stride_nb + b];
            int32x4_t p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(xt->qs)), hi, vld1q_s8(xt->qs + 16));
            sm[t] += xt->d * wd * (float)vaddvq_s32(p);
        }
    }
    for (int t = 0; t < m_cur; t++) out_m[t] = sm[t];
}

static inline void tripi_gemm_q8_0_m8(
    const uint8_t * restrict w_row, const TriPiQ80Block * restrict x_base,
    int x_stride_nb, int nb, int m_cur, float out_m[8]
) {
    float sm[8] = {0,0,0,0,0,0,0,0};
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb = w_row + (size_t)b * 34;
        __builtin_prefetch(wb + 136, 0, 1);
        uint16_t hd; memcpy(&hd, wb, 2);
        const float wd = tripi_fp16_to_f32(hd);
        int8x16_t w0 = vld1q_s8((const int8_t *)(wb + 2));
        int8x16_t w1 = vld1q_s8((const int8_t *)(wb + 18));
        for (int t = 0; t < m_cur; t++) {
            const TriPiQ80Block *xt = &x_base[t * x_stride_nb + b];
            int32x4_t p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xt->qs)), w1, vld1q_s8(xt->qs + 16));
            sm[t] += xt->d * wd * (float)vaddvq_s32(p);
        }
    }
    for (int t = 0; t < m_cur; t++) out_m[t] = sm[t];
}

static inline float tripi_dot_f32_1row(const float * restrict w, const float * restrict x, int K) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= K; i += 8) {
        a0 = vfmaq_f32(a0, vld1q_f32(w + i),     vld1q_f32(x + i));
        a1 = vfmaq_f32(a1, vld1q_f32(w + i + 4), vld1q_f32(x + i + 4));
    }
    float s = vaddvq_f32(vaddq_f32(a0, a1));
    for (; i < K; i++) s += w[i] * x[i];
    return s;
}

static inline void tripi_dot_f32_4rows(
    const float * restrict w0, const float * restrict w1,
    const float * restrict w2, const float * restrict w3,
    const float * restrict x, int K, float out[4]
) {
    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
    int i = 0;
    for (; i + 4 <= K; i += 4) {
        float32x4_t xv = vld1q_f32(x + i);
        a0 = vfmaq_f32(a0, vld1q_f32(w0 + i), xv);
        a1 = vfmaq_f32(a1, vld1q_f32(w1 + i), xv);
        a2 = vfmaq_f32(a2, vld1q_f32(w2 + i), xv);
        a3 = vfmaq_f32(a3, vld1q_f32(w3 + i), xv);
    }
    out[0] = vaddvq_f32(a0); out[1] = vaddvq_f32(a1);
    out[2] = vaddvq_f32(a2); out[3] = vaddvq_f32(a3);
    for (; i < K; i++) {
        float xi = x[i];
        out[0] += w0[i] * xi; out[1] += w1[i] * xi;
        out[2] += w2[i] * xi; out[3] += w3[i] * xi;
    }
}

static inline void tripi_gemm_f32_m8(
    const float * restrict w_row, const float * restrict x_base,
    int x_stride, int K, int m_cur, float out_m[8]
) {
    float32x4_t acc[8];
    for (int t = 0; t < m_cur; t++) acc[t] = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= K; i += 4) {
        float32x4_t wv = vld1q_f32(w_row + i);
        for (int t = 0; t < m_cur; t++) {
            acc[t] = vfmaq_f32(acc[t], wv, vld1q_f32(x_base + (size_t)t * x_stride + i));
        }
    }
    for (int t = 0; t < m_cur; t++) {
        float s = vaddvq_f32(acc[t]);
        for (int j = i; j < K; j++) s += w_row[j] * x_base[(size_t)t * x_stride + j];
        out_m[t] = s;
    }
}

// ============================================================================
// Zero-Copy On-The-Fly ARMv9.2 SMMLA (vmmlaq_s32) 2-Row x M<=8 IQ GEMM Engine!
// Accelerates IQ3_S, IQ3_XXS, IQ2_XXS, IQ2_S, IQ2_XS, IQ1_M with 0 extra RAM
// and BIT-EXACT integer accumulation vs SDOT!
// ============================================================================
static inline int tripi_fmt_has_iq_smmla(int fmt) {
    return fmt == TRIPI_GGML_IQ3_S || fmt == TRIPI_GGML_IQ3_XXS || fmt == TRIPI_GGML_IQ2_XXS ||
           fmt == TRIPI_GGML_IQ2_S || fmt == TRIPI_GGML_IQ2_XS  || fmt == TRIPI_GGML_IQ1_M   ||
           fmt == TRIPI_GGML_IQ4_XS || fmt == TRIPI_GGML_Q3_K  || fmt == TRIPI_GGML_Q6_K    ||
           fmt == TRIPI_GGML_Q2_0  || fmt == TRIPI_GGML_PQ2_0  || fmt == TRIPI_GGML_Q4_0    ||
           fmt == TRIPI_FMT_Q3K_FAST;
}

static inline void tripi_iq3s_unpack32(
    const uint8_t * restrict qs, uint8_t qh_byte, const uint8_t * restrict signs_b,
    int8x16_t *w0, int8x16_t *w1
) {
    static const uint8_t k_m1a[16] = {0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1};
    static const uint8_t k_m1b[16] = {2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3};
    static const uint8_t k_m2[16]  = {1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128};
    const uint8x16_t m1a = vld1q_u8(k_m1a), m1b = vld1q_u8(k_m1b), m2 = vld1q_u8(k_m2), one = vdupq_n_u8(1);
    const uint32_t h0 = (uint32_t)qh_byte;
    uint32x4_t u0_32 = vld1q_dup_u32(&tripi_iq3s_grid[qs[0] | ((h0 << 8) & 256u)]);
    u0_32 = vld1q_lane_u32(&tripi_iq3s_grid[qs[1] | ((h0 << 7) & 256u)], u0_32, 1);
    u0_32 = vld1q_lane_u32(&tripi_iq3s_grid[qs[2] | ((h0 << 6) & 256u)], u0_32, 2);
    u0_32 = vld1q_lane_u32(&tripi_iq3s_grid[qs[3] | ((h0 << 5) & 256u)], u0_32, 3);
    uint32x4_t u1_32 = vld1q_dup_u32(&tripi_iq3s_grid[qs[4] | ((h0 << 4) & 256u)]);
    u1_32 = vld1q_lane_u32(&tripi_iq3s_grid[qs[5] | ((h0 << 3) & 256u)], u1_32, 1);
    u1_32 = vld1q_lane_u32(&tripi_iq3s_grid[qs[6] | ((h0 << 2) & 256u)], u1_32, 2);
    u1_32 = vld1q_lane_u32(&tripi_iq3s_grid[qs[7] | ((h0 << 1) & 256u)], u1_32, 3);
    uint32_t sg0; memcpy(&sg0, signs_b, 4);
    uint8x16_t vs0 = vreinterpretq_u8_u32(vdupq_n_u32(sg0));
    int8x16_t sn0 = vreinterpretq_s8_u8(vorrq_u8(vceqq_u8(vandq_u8(vqtbl1q_u8(vs0, m1a), m2), m2), one));
    int8x16_t sn1 = vreinterpretq_s8_u8(vorrq_u8(vceqq_u8(vandq_u8(vqtbl1q_u8(vs0, m1b), m2), m2), one));
    *w0 = vmulq_s8(vreinterpretq_s8_u32(u0_32), sn0);
    *w1 = vmulq_s8(vreinterpretq_s8_u32(u1_32), sn1);
}

static inline void tripi_iq3xxs_unpack32(
    const uint8_t * restrict q3, uint32_t aux32, int8x16_t *w0, int8x16_t *w1
) {
    const uint64_t *signs64 = (const uint64_t *)tripi_iq2_even_signs;
    uint32x4_t u0_32 = vld1q_dup_u32(&tripi_iq3xxs_grid[q3[0]]);
    u0_32 = vld1q_lane_u32(&tripi_iq3xxs_grid[q3[1]], u0_32, 1);
    u0_32 = vld1q_lane_u32(&tripi_iq3xxs_grid[q3[2]], u0_32, 2);
    u0_32 = vld1q_lane_u32(&tripi_iq3xxs_grid[q3[3]], u0_32, 3);
    uint32x4_t u1_32 = vld1q_dup_u32(&tripi_iq3xxs_grid[q3[4]]);
    u1_32 = vld1q_lane_u32(&tripi_iq3xxs_grid[q3[5]], u1_32, 1);
    u1_32 = vld1q_lane_u32(&tripi_iq3xxs_grid[q3[6]], u1_32, 2);
    u1_32 = vld1q_lane_u32(&tripi_iq3xxs_grid[q3[7]], u1_32, 3);
    int8x16_t s0 = vcombine_s8(vld1_s8((const int8_t *)(signs64 + ((aux32 >>  0) & 127))),
                               vld1_s8((const int8_t *)(signs64 + ((aux32 >>  7) & 127))));
    int8x16_t s1 = vcombine_s8(vld1_s8((const int8_t *)(signs64 + ((aux32 >> 14) & 127))),
                               vld1_s8((const int8_t *)(signs64 + ((aux32 >> 21) & 127))));
    *w0 = vmulq_s8(vreinterpretq_s8_u32(u0_32), s0);
    *w1 = vmulq_s8(vreinterpretq_s8_u32(u1_32), s1);
}

static inline void tripi_pack_q8k_smmla_m16(
    const TriPiQ8KBlock * restrict x_base, int x_stride_nb, int nb, int mc,
    int8_t * restrict xq_out, float * restrict xd_out
) {
    const int mpairs = (mc + 1) / 2;
    const int8x8_t zero8 = vdup_n_s8(0);
    for (int mp = 0; mp < mpairs; mp++) {
        const int m0 = mp * 2, m1 = m0 + 1;
        for (int b = 0; b < nb; b++) {
            const TriPiQ8KBlock *b0 = &x_base[m0 * x_stride_nb + b];
            const TriPiQ8KBlock *b1 = (m1 < mc) ? &x_base[m1 * x_stride_nb + b] : NULL;
            float *xd = xd_out + ((size_t)mp * nb + b) * 4;
            xd[0] = b0->d; xd[1] = b0->d;
            xd[2] = b1 ? b1->d : 0.0f; xd[3] = xd[2];
            int8_t *dst = xq_out + ((size_t)mp * nb + b) * 512;
            const int8_t *q0 = b0->qs;
            const int8_t *q1 = b1 ? b1->qs : NULL;
            if (q1) {
                for (int c = 0; c < 32; c += 2) {
                    int8x16_t a = vld1q_s8(q0 + c * 8);
                    int8x16_t e = vld1q_s8(q1 + c * 8);
                    vst1q_s8(dst + c * 16 +  0, vcombine_s8(vget_low_s8(a),  vget_low_s8(e)));
                    vst1q_s8(dst + c * 16 + 16, vcombine_s8(vget_high_s8(a), vget_high_s8(e)));
                }
            } else {
                for (int c = 0; c < 32; c += 2) {
                    int8x16_t a = vld1q_s8(q0 + c * 8);
                    vst1q_s8(dst + c * 16 +  0, vcombine_s8(vget_low_s8(a),  zero8));
                    vst1q_s8(dst + c * 16 + 16, vcombine_s8(vget_high_s8(a), zero8));
                }
            }
        }
    }
}

static inline void tripi_pack_q8k_smmla_bmaj_m16(
    const TriPiQ8KBlock * restrict x_base, int x_stride_nb, int nb, int mc,
    int8_t * restrict xq_out, float * restrict xd_out
) {
    const int mpairs = (mc + 1) / 2;
    const int8x8_t zero8 = vdup_n_s8(0);
    for (int b = 0; b < nb; b++) {
        for (int mp = 0; mp < mpairs; mp++) {
            const int m0 = mp * 2, m1 = m0 + 1;
            const TriPiQ8KBlock *b0 = &x_base[m0 * x_stride_nb + b];
            const TriPiQ8KBlock *b1 = (m1 < mc) ? &x_base[m1 * x_stride_nb + b] : NULL;
            float *xd = xd_out + ((size_t)b * mpairs + mp) * 4;
            xd[0] = b0->d; xd[1] = b0->d;
            xd[2] = b1 ? b1->d : 0.0f; xd[3] = xd[2];
            int8_t *dst = xq_out + ((size_t)b * mpairs + mp) * 512;
            const int8_t *q0 = b0->qs;
            const int8_t *q1 = b1 ? b1->qs : NULL;
            if (q1) {
                for (int c = 0; c < 32; c += 2) {
                    int8x16_t a = vld1q_s8(q0 + c * 8);
                    int8x16_t e = vld1q_s8(q1 + c * 8);
                    vst1q_s8(dst + c * 16 +  0, vcombine_s8(vget_low_s8(a),  vget_low_s8(e)));
                    vst1q_s8(dst + c * 16 + 16, vcombine_s8(vget_high_s8(a), vget_high_s8(e)));
                }
            } else {
                for (int c = 0; c < 32; c += 2) {
                    int8x16_t a = vld1q_s8(q0 + c * 8);
                    vst1q_s8(dst + c * 16 +  0, vcombine_s8(vget_low_s8(a),  zero8));
                    vst1q_s8(dst + c * 16 + 16, vcombine_s8(vget_high_s8(a), zero8));
                }
            }
        }
    }
}

#define TRIPI_IQ_SMMLA_STEP32(W0A, W0B, W1A, W1B, SC0, SC1, XOFF) do { \
    int8x16_t t0_ = vcombine_s8(vget_low_s8(W0A),  vget_low_s8(W1A)); \
    int8x16_t t1_ = vcombine_s8(vget_high_s8(W0A), vget_high_s8(W1A)); \
    int8x16_t t2_ = vcombine_s8(vget_low_s8(W0B),  vget_low_s8(W1B)); \
    int8x16_t t3_ = vcombine_s8(vget_high_s8(W0B), vget_high_s8(W1B)); \
    int32x2_t sc2_ = vset_lane_s32((SC1), vdup_n_s32((SC0)), 1); \
    int32x4_t vsc_ = vcombine_s32(sc2_, sc2_); \
    for (int mp_ = 0; mp_ < mpairs; mp_++) { \
        const int8_t *xp_ = xq + ((size_t)mp_ * nb + b) * 512 + (XOFF); \
        int32x4_t dp_ = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32( \
            vdupq_n_s32(0), vld1q_s8(xp_ + 0), t0_), vld1q_s8(xp_ + 16), t1_), \
            vld1q_s8(xp_ + 32), t2_), vld1q_s8(xp_ + 48), t3_); \
        vi[mp_] = vmlaq_s32(vi[mp_], dp_, vsc_); \
    } \
} while (0)

#define TRIPI_IQ_SMMLA_STEP16(W0, W1, SC0, SC1, XOFF) do { \
    int8x16_t t0_ = vcombine_s8(vget_low_s8(W0),  vget_low_s8(W1)); \
    int8x16_t t1_ = vcombine_s8(vget_high_s8(W0), vget_high_s8(W1)); \
    int32x2_t sc2_ = vset_lane_s32((SC1), vdup_n_s32((SC0)), 1); \
    int32x4_t vsc_ = vcombine_s32(sc2_, sc2_); \
    for (int mp_ = 0; mp_ < mpairs; mp_++) { \
        const int8_t *xp_ = xq + ((size_t)mp_ * nb + b) * 512 + (XOFF); \
        int32x4_t dp_ = vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), vld1q_s8(xp_ + 0), t0_), vld1q_s8(xp_ + 16), t1_); \
        vi[mp_] = vmlaq_s32(vi[mp_], dp_, vsc_); \
    } \
} while (0)

static inline void tripi_iq_smmla_store_m16(
    float32x4_t vf[8], int mpairs, float final_scale, float out0[16], float out1[16]
) {
    float32x4_t vs = vdupq_n_f32(final_scale);
    float tmp[4];
    for (int mp = 0; mp < mpairs; mp++) {
        vst1q_f32(tmp, vmulq_f32(vf[mp], vs));
        out0[mp * 2 + 0] = tmp[0]; out1[mp * 2 + 0] = tmp[1];
        out0[mp * 2 + 1] = tmp[2]; out1[mp * 2 + 1] = tmp[3];
    }
}

static inline void tripi_iq3s_smmla_2rows_m16(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int nb, int mc,
    const int8_t * restrict xq, const float * restrict xd, float out0[16], float out1[16]
) {
    const int mpairs = (mc + 1) / 2;
    float32x4_t vf[8];
    for (int mp = 0; mp < mpairs; mp++) vf[mp] = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb0 = w0 + (size_t)b * 110;
        const uint8_t *wb1 = w1 + (size_t)b * 110;
        __builtin_prefetch(wb0 + 330, 0, 1);
        __builtin_prefetch(wb1 + 330, 0, 1);
        uint16_t hd0, hd1; memcpy(&hd0, wb0, 2); memcpy(&hd1, wb1, 2);
        float32x2_t d01 = vset_lane_f32(tripi_fp16_to_f32(hd1), vdup_n_f32(tripi_fp16_to_f32(hd0)), 1);
        float32x4_t sw = vcombine_f32(d01, d01);
        int32x4_t vi[8];
        for (int mp = 0; mp < mpairs; mp++) vi[mp] = vdupq_n_s32(0);
        for (int g = 0; g < 4; g++) {
            int8x16_t a0, a1, b0, b1;
            int32_t as0 = 1 + 2 * (int32_t)(wb0[106 + g] & 0x0F);
            int32_t bs0 = 1 + 2 * (int32_t)(wb1[106 + g] & 0x0F);
            tripi_iq3s_unpack32(wb0 + 2 + g * 16, wb0[66 + g * 2], wb0 + 74 + g * 8, &a0, &a1);
            tripi_iq3s_unpack32(wb1 + 2 + g * 16, wb1[66 + g * 2], wb1 + 74 + g * 8, &b0, &b1);
            TRIPI_IQ_SMMLA_STEP32(a0, a1, b0, b1, as0, bs0, g * 128 + 0);

            int32_t as1 = 1 + 2 * (int32_t)(wb0[106 + g] >> 4);
            int32_t bs1 = 1 + 2 * (int32_t)(wb1[106 + g] >> 4);
            tripi_iq3s_unpack32(wb0 + 10 + g * 16, wb0[67 + g * 2], wb0 + 78 + g * 8, &a0, &a1);
            tripi_iq3s_unpack32(wb1 + 10 + g * 16, wb1[67 + g * 2], wb1 + 78 + g * 8, &b0, &b1);
            TRIPI_IQ_SMMLA_STEP32(a0, a1, b0, b1, as1, bs1, g * 128 + 64);
        }
        for (int mp = 0; mp < mpairs; mp++) {
            vf[mp] = vfmaq_f32(vf[mp], vcvtq_f32_s32(vi[mp]), vmulq_f32(vld1q_f32(xd + ((size_t)mp * nb + b) * 4), sw));
        }
    }
    tripi_iq_smmla_store_m16(vf, mpairs, 1.0f, out0, out1);
}

static inline void tripi_iq3xxs_smmla_2rows_m16(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int nb, int mc,
    const int8_t * restrict xq, const float * restrict xd, float out0[16], float out1[16]
) {
    const int mpairs = (mc + 1) / 2;
    float32x4_t vf[8];
    for (int mp = 0; mp < mpairs; mp++) vf[mp] = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb0 = w0 + (size_t)b * 98;
        const uint8_t *wb1 = w1 + (size_t)b * 98;
        __builtin_prefetch(wb0 + 294, 0, 1);
        __builtin_prefetch(wb1 + 294, 0, 1);
        uint16_t hd0, hd1; memcpy(&hd0, wb0, 2); memcpy(&hd1, wb1, 2);
        float32x2_t d01 = vset_lane_f32(tripi_fp16_to_f32(hd1), vdup_n_f32(tripi_fp16_to_f32(hd0)), 1);
        float32x4_t sw = vcombine_f32(d01, d01);
        int32x4_t vi[8];
        for (int mp = 0; mp < mpairs; mp++) vi[mp] = vdupq_n_s32(0);
        for (int g = 0; g < 4; g++) {
            uint32_t aux0[2], aux1[2];
            memcpy(aux0, wb0 + 66 + g * 8, 8);
            memcpy(aux1, wb1 + 66 + g * 8, 8);
            int8x16_t a0, a1, b0, b1;
            int32_t as0 = 1 + 2 * (int32_t)(aux0[0] >> 28);
            int32_t bs0 = 1 + 2 * (int32_t)(aux1[0] >> 28);
            tripi_iq3xxs_unpack32(wb0 + 2 + g * 16, aux0[0], &a0, &a1);
            tripi_iq3xxs_unpack32(wb1 + 2 + g * 16, aux1[0], &b0, &b1);
            TRIPI_IQ_SMMLA_STEP32(a0, a1, b0, b1, as0, bs0, g * 128 + 0);

            int32_t as1 = 1 + 2 * (int32_t)(aux0[1] >> 28);
            int32_t bs1 = 1 + 2 * (int32_t)(aux1[1] >> 28);
            tripi_iq3xxs_unpack32(wb0 + 10 + g * 16, aux0[1], &a0, &a1);
            tripi_iq3xxs_unpack32(wb1 + 10 + g * 16, aux1[1], &b0, &b1);
            TRIPI_IQ_SMMLA_STEP32(a0, a1, b0, b1, as1, bs1, g * 128 + 64);
        }
        for (int mp = 0; mp < mpairs; mp++) {
            vf[mp] = vfmaq_f32(vf[mp], vcvtq_f32_s32(vi[mp]), vmulq_f32(vld1q_f32(xd + ((size_t)mp * nb + b) * 4), sw));
        }
    }
    tripi_iq_smmla_store_m16(vf, mpairs, 0.25f, out0, out1);
}

static inline void tripi_iq2xxs_smmla_2rows_m16(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int nb, int mc,
    const int8_t * restrict xq, const float * restrict xd, float out0[16], float out1[16]
) {
    const int mpairs = (mc + 1) / 2;
    float32x4_t vf[8];
    for (int mp = 0; mp < mpairs; mp++) vf[mp] = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb0 = w0 + (size_t)b * 66;
        const uint8_t *wb1 = w1 + (size_t)b * 66;
        __builtin_prefetch(wb0 + 198, 0, 1);
        __builtin_prefetch(wb1 + 198, 0, 1);
        uint16_t hd0, hd1; memcpy(&hd0, wb0, 2); memcpy(&hd1, wb1, 2);
        float32x2_t d01 = vset_lane_f32(tripi_fp16_to_f32(hd1), vdup_n_f32(tripi_fp16_to_f32(hd0)), 1);
        float32x4_t sw = vcombine_f32(d01, d01);
        int32x4_t vi[8];
        for (int mp = 0; mp < mpairs; mp++) vi[mp] = vdupq_n_s32(0);
        for (int g = 0; g < 4; g++) {
            int8x16_t a4[4], b4[4]; int32_t as0, as1, bs0, bs1;
            tripi_iq2xxs_unpack64(wb0 + 2 + g * 16, a4, &as0, &as1);
            tripi_iq2xxs_unpack64(wb1 + 2 + g * 16, b4, &bs0, &bs1);
            TRIPI_IQ_SMMLA_STEP32(a4[0], a4[1], b4[0], b4[1], as0, bs0, g * 128 + 0);
            TRIPI_IQ_SMMLA_STEP32(a4[2], a4[3], b4[2], b4[3], as1, bs1, g * 128 + 64);
        }
        for (int mp = 0; mp < mpairs; mp++) {
            vf[mp] = vfmaq_f32(vf[mp], vcvtq_f32_s32(vi[mp]), vmulq_f32(vld1q_f32(xd + ((size_t)mp * nb + b) * 4), sw));
        }
    }
    tripi_iq_smmla_store_m16(vf, mpairs, 0.125f, out0, out1);
}

static inline void tripi_iq2s_smmla_2rows_m16(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int nb, int mc,
    const int8_t * restrict xq, const float * restrict xd, float out0[16], float out1[16]
) {
    const int mpairs = (mc + 1) / 2;
    float32x4_t vf[8];
    for (int mp = 0; mp < mpairs; mp++) vf[mp] = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb0 = w0 + (size_t)b * 82;
        const uint8_t *wb1 = w1 + (size_t)b * 82;
        __builtin_prefetch(wb0 + 246, 0, 1);
        __builtin_prefetch(wb1 + 246, 0, 1);
        uint16_t hd0, hd1; memcpy(&hd0, wb0, 2); memcpy(&hd1, wb1, 2);
        float32x2_t d01 = vset_lane_f32(tripi_fp16_to_f32(hd1), vdup_n_f32(tripi_fp16_to_f32(hd0)), 1);
        float32x4_t sw = vcombine_f32(d01, d01);
        int32x4_t vi[8];
        for (int mp = 0; mp < mpairs; mp++) vi[mp] = vdupq_n_s32(0);
        for (int g = 0; g < 4; g++) {
            int8x16_t a4[4], b4[4]; int32_t asc[4], bsc[4];
            tripi_iq2s_unpack64(wb0 + 2 + g * 8, wb0 + 66 + g * 2, wb0 + 34 + g * 8, wb0 + 74 + g * 2, a4, asc);
            tripi_iq2s_unpack64(wb1 + 2 + g * 8, wb1 + 66 + g * 2, wb1 + 34 + g * 8, wb1 + 74 + g * 2, b4, bsc);
            TRIPI_IQ_SMMLA_STEP16(a4[0], b4[0], asc[0], bsc[0], g * 128 +  0);
            TRIPI_IQ_SMMLA_STEP16(a4[1], b4[1], asc[1], bsc[1], g * 128 + 32);
            TRIPI_IQ_SMMLA_STEP16(a4[2], b4[2], asc[2], bsc[2], g * 128 + 64);
            TRIPI_IQ_SMMLA_STEP16(a4[3], b4[3], asc[3], bsc[3], g * 128 + 96);
        }
        for (int mp = 0; mp < mpairs; mp++) {
            vf[mp] = vfmaq_f32(vf[mp], vcvtq_f32_s32(vi[mp]), vmulq_f32(vld1q_f32(xd + ((size_t)mp * nb + b) * 4), sw));
        }
    }
    tripi_iq_smmla_store_m16(vf, mpairs, 0.125f, out0, out1);
}

static inline void tripi_iq2xs_smmla_2rows_m16(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int nb, int mc,
    const int8_t * restrict xq, const float * restrict xd, float out0[16], float out1[16]
) {
    const int mpairs = (mc + 1) / 2;
    float32x4_t vf[8];
    for (int mp = 0; mp < mpairs; mp++) vf[mp] = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb0 = w0 + (size_t)b * 74;
        const uint8_t *wb1 = w1 + (size_t)b * 74;
        __builtin_prefetch(wb0 + 222, 0, 1);
        __builtin_prefetch(wb1 + 222, 0, 1);
        uint16_t hd0, hd1; memcpy(&hd0, wb0, 2); memcpy(&hd1, wb1, 2);
        float32x2_t d01 = vset_lane_f32(tripi_fp16_to_f32(hd1), vdup_n_f32(tripi_fp16_to_f32(hd0)), 1);
        float32x4_t sw = vcombine_f32(d01, d01);
        int32x4_t vi[8];
        for (int mp = 0; mp < mpairs; mp++) vi[mp] = vdupq_n_s32(0);
        for (int g = 0; g < 4; g++) {
            int8x16_t a4[4], b4[4]; int32_t asc[4], bsc[4];
            tripi_iq2xs_unpack64(wb0 + 2 + g * 16, wb0 + 66 + g * 2, a4, asc);
            tripi_iq2xs_unpack64(wb1 + 2 + g * 16, wb1 + 66 + g * 2, b4, bsc);
            TRIPI_IQ_SMMLA_STEP16(a4[0], b4[0], asc[0], bsc[0], g * 128 +  0);
            TRIPI_IQ_SMMLA_STEP16(a4[1], b4[1], asc[1], bsc[1], g * 128 + 32);
            TRIPI_IQ_SMMLA_STEP16(a4[2], b4[2], asc[2], bsc[2], g * 128 + 64);
            TRIPI_IQ_SMMLA_STEP16(a4[3], b4[3], asc[3], bsc[3], g * 128 + 96);
        }
        for (int mp = 0; mp < mpairs; mp++) {
            vf[mp] = vfmaq_f32(vf[mp], vcvtq_f32_s32(vi[mp]), vmulq_f32(vld1q_f32(xd + ((size_t)mp * nb + b) * 4), sw));
        }
    }
    tripi_iq_smmla_store_m16(vf, mpairs, 0.125f, out0, out1);
}

static inline void tripi_iq1m_smmla_2rows_m16(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int nb, int mc,
    const int8_t * restrict xq, const float * restrict xd, float out0[16], float out1[16]
) {
    const uint64_t * restrict gw = tripi_iq1m_grid_w;
    const int mpairs = (mc + 1) / 2;
    const size_t x_nb = (size_t)nb * 512u;
    float32x4_t vf[8];
    for (int mp = 0; mp < mpairs; mp++) vf[mp] = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb0 = w0 + (size_t)b * 56;
        const uint8_t *wb1 = w1 + (size_t)b * 56;
        __builtin_prefetch(wb0 + 168, 0, 1);
        __builtin_prefetch(wb1 + 168, 0, 1);
        uint16_t sc0[4], sc1[4]; memcpy(sc0, wb0 + 48, 8); memcpy(sc1, wb1 + 48, 8);
        float32x2_t d01 = vset_lane_f32(tripi_iq1m_block_d(sc1), vdup_n_f32(tripi_iq1m_block_d(sc0)), 1);
        float32x4_t sw = vcombine_f32(d01, d01);
        int32x4_t vi[8];
        for (int mp = 0; mp < mpairs; mp++) vi[mp] = vdupq_n_s32(0);
        const int8_t *xp0 = xq + (size_t)b * 512u;
        for (int g = 0; g < 4; g++) {
            const uint8_t *qsa = wb0 + g * 8, *qha = wb0 + 32 + g * 4;
            const uint8_t *qsb = wb1 + g * 8, *qhb = wb1 + 32 + g * 4;
            uint32_t sca = sc0[g], scb = sc1[g];
            for (int k = 0; k < 4; k++) {
                uint32_t ha = qha[k], hb = qhb[k];
                int8x16_t t0 = vreinterpretq_s8_u64(vcombine_u64(
                    vld1_u64(gw + (qsa[2 * k]     | ((ha << 8) & 0xF00u))),
                    vld1_u64(gw + (qsb[2 * k]     | ((hb << 8) & 0xF00u)))));
                int8x16_t t1 = vreinterpretq_s8_u64(vcombine_u64(
                    vld1_u64(gw + (qsa[2 * k + 1] | ((ha << 4) & 0xF00u))),
                    vld1_u64(gw + (qsb[2 * k + 1] | ((hb << 4) & 0xF00u)))));
                int32x2_t sc2 = vset_lane_s32(1 + 2 * (int32_t)(scb & 7u), vdup_n_s32(1 + 2 * (int32_t)(sca & 7u)), 1);
                int32x4_t vsc = vcombine_s32(sc2, sc2);
                sca >>= 3; scb >>= 3;
                const int xoff = g * 128 + k * 32;
                for (int mp = 0; mp < mpairs; mp++) {
                    const int8_t *xp = xp0 + (size_t)mp * x_nb + xoff;
                    int32x4_t dp = vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), vld1q_s8(xp), t0), vld1q_s8(xp + 16), t1);
                    vi[mp] = vmlaq_s32(vi[mp], dp, vsc);
                }
            }
        }
        for (int mp = 0; mp < mpairs; mp++) {
            vf[mp] = vfmaq_f32(vf[mp], vcvtq_f32_s32(vi[mp]), vmulq_f32(vld1q_f32(xd + ((size_t)mp * nb + b) * 4), sw));
        }
    }
    tripi_iq_smmla_store_m16(vf, mpairs, 0.125f, out0, out1);
}

// IQ1M_FAST 4-row SMMLA M<=16 using block-major [b][mp][512] xq (zero 8KB L1D aliasing, 100% bit-exact!)
static inline __attribute__((always_inline)) void tripi_iq1mf_smmla_4rows_T(
    const uint8_t * restrict quad_w, int nb,
    const int8_t * restrict xq, const float * restrict xd,
    float out0[16], float out1[16], float out2[16], float out3[16], int mpairs
) {
    const TriPiIq1mFastBlk4 * restrict blks = (const TriPiIq1mFastBlk4 *)quad_w;
    const uint8x16_t m3 = vdupq_n_u8(0x03);
    float32x4_t vfA[8], vfB[8];
    for (int mp = 0; mp < mpairs; mp++) { vfA[mp] = vdupq_n_f32(0.0f); vfB[mp] = vdupq_n_f32(0.0f); }
    for (int b = 0; b < nb; b++) {
        const TriPiIq1mFastBlk4 *B = &blks[b];
        if (b + 2 < nb) __builtin_prefetch(B + 2, 0, 1);
        int32x4_t viA[8], viB[8];
        for (int mp = 0; mp < mpairs; mp++) { viA[mp] = vdupq_n_s32(0); viB[mp] = vdupq_n_s32(0); }
        const int8_t *xp_b = xq + (size_t)b * (size_t)mpairs * 512u;
        const float  *xd_b = xd + (size_t)b * (size_t)mpairs * 4u;
        uint64_t sc64_0 = 0, sc64_1 = 0, sc64_2 = 0, sc64_3 = 0;
        memcpy(&sc64_0, B->sc_p[0], 6); memcpy(&sc64_1, B->sc_p[1], 6);
        memcpy(&sc64_2, B->sc_p[2], 6); memcpy(&sc64_3, B->sc_p[3], 6);
        uint32_t dm32_0, dm32_1, dm32_2, dm32_3;
        memcpy(&dm32_0, B->dm[0], 4); memcpy(&dm32_1, B->dm[1], 4);
        memcpy(&dm32_2, B->dm[2], 4); memcpy(&dm32_3, B->dm[3], 4);
        for (int g = 0; g < 4; g++) {
            uint8x16_t r0 = vld1q_u8(B->u[0][g]), r1 = vld1q_u8(B->u[1][g]);
            uint8x16_t r2 = vld1q_u8(B->u[2][g]), r3 = vld1q_u8(B->u[3][g]);
            uint8x16_t rA_lo = vcombine_u8(vget_low_u8(r0),  vget_low_u8(r1));
            uint8x16_t rA_hi = vcombine_u8(vget_high_u8(r0), vget_high_u8(r1));
            uint8x16_t rB_lo = vcombine_u8(vget_low_u8(r2),  vget_low_u8(r3));
            uint8x16_t rB_hi = vcombine_u8(vget_high_u8(r2), vget_high_u8(r3));
            uint32_t dm0 = dm32_0 & 0xFFu; dm32_0 >>= 8;
            uint32_t dm1 = dm32_1 & 0xFFu; dm32_1 >>= 8;
            uint32_t dm2 = dm32_2 & 0xFFu; dm32_2 >>= 8;
            uint32_t dm3 = dm32_3 & 0xFFu; dm32_3 >>= 8;
            uint32_t s0 = (uint32_t)(sc64_0 & 0xFFFu); sc64_0 >>= 12;
            uint32_t s1 = (uint32_t)(sc64_1 & 0xFFFu); sc64_1 >>= 12;
            uint32_t s2 = (uint32_t)(sc64_2 & 0xFFFu); sc64_2 >>= 12;
            uint32_t s3 = (uint32_t)(sc64_3 & 0xFFFu); sc64_3 >>= 12;
            for (int k = 0; k < 4; k++) {
                int8x16_t cAa = vcombine_s8(vdup_n_s8((dm0 & 1u) ? (int8_t)-9 : (int8_t)-7),
                                            vdup_n_s8((dm1 & 1u) ? (int8_t)-9 : (int8_t)-7));
                int8x16_t cAb = vcombine_s8(vdup_n_s8((dm0 & 2u) ? (int8_t)-9 : (int8_t)-7),
                                            vdup_n_s8((dm1 & 2u) ? (int8_t)-9 : (int8_t)-7));
                int8x16_t cBa = vcombine_s8(vdup_n_s8((dm2 & 1u) ? (int8_t)-9 : (int8_t)-7),
                                            vdup_n_s8((dm3 & 1u) ? (int8_t)-9 : (int8_t)-7));
                int8x16_t cBb = vcombine_s8(vdup_n_s8((dm2 & 2u) ? (int8_t)-9 : (int8_t)-7),
                                            vdup_n_s8((dm3 & 2u) ? (int8_t)-9 : (int8_t)-7));
                dm0 >>= 2; dm1 >>= 2; dm2 >>= 2; dm3 >>= 2;
                int8x16_t wA0 = vaddq_s8(vreinterpretq_s8_u8(vshlq_n_u8(vandq_u8(rA_lo, m3), 3)), cAa);
                int8x16_t wA1 = vaddq_s8(vreinterpretq_s8_u8(vshlq_n_u8(vandq_u8(rA_hi, m3), 3)), cAb);
                int8x16_t wB0 = vaddq_s8(vreinterpretq_s8_u8(vshlq_n_u8(vandq_u8(rB_lo, m3), 3)), cBa);
                int8x16_t wB1 = vaddq_s8(vreinterpretq_s8_u8(vshlq_n_u8(vandq_u8(rB_hi, m3), 3)), cBb);
                rA_lo = vshrq_n_u8(rA_lo, 2); rA_hi = vshrq_n_u8(rA_hi, 2);
                rB_lo = vshrq_n_u8(rB_lo, 2); rB_hi = vshrq_n_u8(rB_hi, 2);
                int32x2_t sa2 = vset_lane_s32(1 + 2 * (int32_t)(s1 & 7u), vdup_n_s32(1 + 2 * (int32_t)(s0 & 7u)), 1);
                int32x4_t vscA = vcombine_s32(sa2, sa2);
                int32x2_t sb2 = vset_lane_s32(1 + 2 * (int32_t)(s3 & 7u), vdup_n_s32(1 + 2 * (int32_t)(s2 & 7u)), 1);
                int32x4_t vscB = vcombine_s32(sb2, sb2);
                s0 >>= 3; s1 >>= 3; s2 >>= 3; s3 >>= 3;
                const int xoff = g * 128 + k * 32;
                for (int mp = 0; mp < mpairs; mp++) {
                    const int8_t *p = xp_b + (size_t)mp * 512u + xoff;
                    int8x16_t xa = vld1q_s8(p), xb = vld1q_s8(p + 16);
                    int32x4_t dpA = vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), xa, wA0), xb, wA1);
                    int32x4_t dpB = vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), xa, wB0), xb, wB1);
                    viA[mp] = vmlaq_s32(viA[mp], dpA, vscA);
                    viB[mp] = vmlaq_s32(viB[mp], dpB, vscB);
                }
            }
        }
        float32x4_t dv = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(B->dh))), 0.125f);
        float32x4_t swA = vcombine_f32(vget_low_f32(dv),  vget_low_f32(dv));
        float32x4_t swB = vcombine_f32(vget_high_f32(dv), vget_high_f32(dv));
        for (int mp = 0; mp < mpairs; mp++) {
            float32x4_t xv = vld1q_f32(xd_b + (size_t)mp * 4u);
            vfA[mp] = vfmaq_f32(vfA[mp], vcvtq_f32_s32(viA[mp]), vmulq_f32(xv, swA));
            vfB[mp] = vfmaq_f32(vfB[mp], vcvtq_f32_s32(viB[mp]), vmulq_f32(xv, swB));
        }
    }
    tripi_iq_smmla_store_m16(vfA, mpairs, 1.0f, out0, out1);
    tripi_iq_smmla_store_m16(vfB, mpairs, 1.0f, out2, out3);
}

static __attribute__((noinline)) void tripi_iq1mf_smmla_mp8(
    const uint8_t * restrict quad_w, int nb, const int8_t * restrict xq, const float * restrict xd,
    float out0[16], float out1[16], float out2[16], float out3[16]
) { tripi_iq1mf_smmla_4rows_T(quad_w, nb, xq, xd, out0, out1, out2, out3, 8); }

static __attribute__((noinline)) void tripi_iq1mf_smmla_mp4(
    const uint8_t * restrict quad_w, int nb, const int8_t * restrict xq, const float * restrict xd,
    float out0[16], float out1[16], float out2[16], float out3[16]
) { tripi_iq1mf_smmla_4rows_T(quad_w, nb, xq, xd, out0, out1, out2, out3, 4); }

static inline void tripi_iq1mf_smmla_4rows_m16(
    const uint8_t * restrict quad_w, int nb, int mc,
    const int8_t * restrict xq, const float * restrict xd,
    float out0[16], float out1[16], float out2[16], float out3[16]
) {
    const int mpairs = (mc + 1) / 2;
    if (mpairs == 8) { tripi_iq1mf_smmla_mp8(quad_w, nb, xq, xd, out0, out1, out2, out3); return; }
    if (mpairs == 4) { tripi_iq1mf_smmla_mp4(quad_w, nb, xq, xd, out0, out1, out2, out3); return; }
    tripi_iq1mf_smmla_4rows_T(quad_w, nb, xq, xd, out0, out1, out2, out3, mpairs);
}

static inline void tripi_iq4xs_smmla_2rows_m16(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int nb, int mc,
    const int8_t * restrict xq, const float * restrict xd, float out0[16], float out1[16]
) {
    const int mpairs = (mc + 1) / 2;
    const int8x16_t lut = vld1q_s8(TRIPI_IQ4NL_LUT);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float32x4_t vf[8];
    for (int mp = 0; mp < mpairs; mp++) vf[mp] = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb0 = w0 + (size_t)b * 136;
        const uint8_t *wb1 = w1 + (size_t)b * 136;
        __builtin_prefetch(wb0 + 272, 0, 1);
        __builtin_prefetch(wb1 + 272, 0, 1);
        uint16_t hd0, hd1; memcpy(&hd0, wb0, 2); memcpy(&hd1, wb1, 2);
        float32x2_t d01 = vset_lane_f32(tripi_fp16_to_f32(hd1), vdup_n_f32(tripi_fp16_to_f32(hd0)), 1);
        float32x4_t sw = vcombine_f32(d01, d01);
        int32x4_t vi[8];
        for (int mp = 0; mp < mpairs; mp++) vi[mp] = vdupq_n_s32(0);
        for (int g = 0; g < 8; g++) {
            uint8x16_t qa = vld1q_u8(wb0 + 8 + g * 16);
            uint8x16_t qb = vld1q_u8(wb1 + 8 + g * 16);
            int8x16_t a0 = vqtbl1q_s8(lut, vandq_u8(qa, mask));
            int8x16_t a1 = vqtbl1q_s8(lut, vshrq_n_u8(qa, 4));
            int8x16_t b0 = vqtbl1q_s8(lut, vandq_u8(qb, mask));
            int8x16_t b1 = vqtbl1q_s8(lut, vshrq_n_u8(qb, 4));
            int32_t sc0 = tripi_iq4xs_sc(wb0, g);
            int32_t sc1 = tripi_iq4xs_sc(wb1, g);
            TRIPI_IQ_SMMLA_STEP32(a0, a1, b0, b1, sc0, sc1, g * 64);
        }
        for (int mp = 0; mp < mpairs; mp++) {
            vf[mp] = vfmaq_f32(vf[mp], vcvtq_f32_s32(vi[mp]), vmulq_f32(vld1q_f32(xd + ((size_t)mp * nb + b) * 4), sw));
        }
    }
    tripi_iq_smmla_store_m16(vf, mpairs, 1.0f, out0, out1);
}

static inline void tripi_q3k_smmla_2rows_m16(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int nb, int mc,
    const int8_t * restrict xq, const float * restrict xd, float out0[16], float out1[16]
) {
    const int mpairs = (mc + 1) / 2;
    const uint8x16_t m2 = vdupq_n_u8(0x03);
    const uint8x16_t v4 = vdupq_n_u8(4);
    float32x4_t vf[8];
    for (int mp = 0; mp < mpairs; mp++) vf[mp] = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb0 = w0 + (size_t)b * 110;
        const uint8_t *wb1 = w1 + (size_t)b * 110;
        __builtin_prefetch(wb0 + 220, 0, 1);
        __builtin_prefetch(wb1 + 220, 0, 1);
        uint16_t hd0, hd1; memcpy(&hd0, wb0 + 108, 2); memcpy(&hd1, wb1 + 108, 2);
        float32x2_t d01 = vset_lane_f32(tripi_fp16_to_f32(hd1), vdup_n_f32(tripi_fp16_to_f32(hd0)), 1);
        float32x4_t sw = vcombine_f32(d01, d01);
        int8_t sc0[16], sc1[16];
        tripi_q3k_unpack_sc(wb0 + 96, sc0);
        tripi_q3k_unpack_sc(wb1 + 96, sc1);
        int32x4_t vi[8];
        for (int mp = 0; mp < mpairs; mp++) vi[mp] = vdupq_n_s32(0);
        for (int half = 0; half < 2; half++) {
            uint8x16_t hm0 = vmvnq_u8(vld1q_u8(wb0 + half * 16));
            uint8x16_t hm1 = vmvnq_u8(vld1q_u8(wb1 + half * 16));
            uint8x16_t q0a = vld1q_u8(wb0 + 32 + half * 16), q1a = vld1q_u8(wb1 + 32 + half * 16);
            uint8x16_t q0b = vld1q_u8(wb0 + 64 + half * 16), q1b = vld1q_u8(wb1 + 64 + half * 16);
            #define Q3K_SM_STEP(QA, QB, SUBA, SUBB, ISX, XOFF) do { \
                int8x16_t wv0_ = vsubq_s8(vreinterpretq_s8_u8((QA)), vreinterpretq_s8_u8((SUBA))); \
                int8x16_t wv1_ = vsubq_s8(vreinterpretq_s8_u8((QB)), vreinterpretq_s8_u8((SUBB))); \
                TRIPI_IQ_SMMLA_STEP16(wv0_, wv1_, (int32_t)(sc0[(ISX)] - 32), (int32_t)(sc1[(ISX)] - 32), (XOFF)); \
            } while (0)
            Q3K_SM_STEP(vandq_u8(q0a, m2),                 vandq_u8(q1a, m2),                 vandq_u8(vshlq_n_u8(hm0, 2), v4), vandq_u8(vshlq_n_u8(hm1, 2), v4), 0 + half, (0 + half * 16) * 2);
            Q3K_SM_STEP(vandq_u8(vshrq_n_u8(q0a, 2), m2),  vandq_u8(vshrq_n_u8(q1a, 2), m2),  vandq_u8(vshlq_n_u8(hm0, 1), v4), vandq_u8(vshlq_n_u8(hm1, 1), v4), 2 + half, (32 + half * 16) * 2);
            Q3K_SM_STEP(vandq_u8(vshrq_n_u8(q0a, 4), m2),  vandq_u8(vshrq_n_u8(q1a, 4), m2),  vandq_u8(hm0, v4),                vandq_u8(hm1, v4),                4 + half, (64 + half * 16) * 2);
            Q3K_SM_STEP(vshrq_n_u8(q0a, 6),                vshrq_n_u8(q1a, 6),                vandq_u8(vshrq_n_u8(hm0, 1), v4), vandq_u8(vshrq_n_u8(hm1, 1), v4), 6 + half, (96 + half * 16) * 2);
            Q3K_SM_STEP(vandq_u8(q0b, m2),                 vandq_u8(q1b, m2),                 vandq_u8(vshrq_n_u8(hm0, 2), v4), vandq_u8(vshrq_n_u8(hm1, 2), v4), 8 + half, (128 + half * 16) * 2);
            Q3K_SM_STEP(vandq_u8(vshrq_n_u8(q0b, 2), m2),  vandq_u8(vshrq_n_u8(q1b, 2), m2),  vandq_u8(vshrq_n_u8(hm0, 3), v4), vandq_u8(vshrq_n_u8(hm1, 3), v4), 10 + half, (160 + half * 16) * 2);
            Q3K_SM_STEP(vandq_u8(vshrq_n_u8(q0b, 4), m2),  vandq_u8(vshrq_n_u8(q1b, 4), m2),  vandq_u8(vshrq_n_u8(hm0, 4), v4), vandq_u8(vshrq_n_u8(hm1, 4), v4), 12 + half, (192 + half * 16) * 2);
            Q3K_SM_STEP(vshrq_n_u8(q0b, 6),                vshrq_n_u8(q1b, 6),                vandq_u8(vshrq_n_u8(hm0, 5), v4), vandq_u8(vshrq_n_u8(hm1, 5), v4), 14 + half, (224 + half * 16) * 2);
            #undef Q3K_SM_STEP
        }
        for (int mp = 0; mp < mpairs; mp++) {
            vf[mp] = vfmaq_f32(vf[mp], vcvtq_f32_s32(vi[mp]), vmulq_f32(vld1q_f32(xd + ((size_t)mp * nb + b) * 4), sw));
        }
    }
    tripi_iq_smmla_store_m16(vf, mpairs, 1.0f, out0, out1);
}

// Q3K_FAST 4-row SMMLA M<=16 (reads 1 contiguous 464B block, 0 scale unpack, 0 fp16 cvt, 2x fewer xq loads!)
static inline void tripi_q3kf_smmla_4rows_m16(
    const uint8_t * restrict quad_w, int nb, int mc,
    const int8_t * restrict xq, const float * restrict xd,
    float out0[16], float out1[16], float out2[16], float out3[16]
) {
    const int mpairs = (mc + 1) / 2;
    const uint8x16_t m2 = vdupq_n_u8(0x03);
    const uint8x16_t v4 = vdupq_n_u8(4);
    float32x4_t vf_a[8], vf_b[8];
    for (int mp = 0; mp < mpairs; mp++) { vf_a[mp] = vdupq_n_f32(0.0f); vf_b[mp] = vdupq_n_f32(0.0f); }
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = quad_w + (size_t)b * 464;
        __builtin_prefetch(blk + 928, 0, 1);
        const float   *dp  = (const float *)blk;
        const int8_t  *scp = (const int8_t *)(blk + 16);
        const uint8_t *hmp = blk + 80;
        const uint8_t *qsp = blk + 208;
        float32x4_t dv = vld1q_f32(dp);
        float32x4_t sw_a = vcombine_f32(vget_low_f32(dv),  vget_low_f32(dv));
        float32x4_t sw_b = vcombine_f32(vget_high_f32(dv), vget_high_f32(dv));
        int32x4_t vi_a[8], vi_b[8];
        for (int mp = 0; mp < mpairs; mp++) { vi_a[mp] = vdupq_n_s32(0); vi_b[mp] = vdupq_n_s32(0); }

        for (int half = 0; half < 2; half++) {
            const int8_t *s0 = scp +  0 + half * 8, *s1 = scp + 16 + half * 8;
            const int8_t *s2 = scp + 32 + half * 8, *s3 = scp + 48 + half * 8;
            uint8x16_t hm0 = vld1q_u8(hmp +   0 + half * 16), hm1 = vld1q_u8(hmp +  32 + half * 16);
            uint8x16_t hm2 = vld1q_u8(hmp +  64 + half * 16), hm3 = vld1q_u8(hmp +  96 + half * 16);
            uint8x16_t q0a = vld1q_u8(qsp +   0 + half * 16), q1a = vld1q_u8(qsp +  64 + half * 16);
            uint8x16_t q2a = vld1q_u8(qsp + 128 + half * 16), q3a = vld1q_u8(qsp + 192 + half * 16);
            uint8x16_t q0b = vld1q_u8(qsp +  32 + half * 16), q1b = vld1q_u8(qsp +  96 + half * 16);
            uint8x16_t q2b = vld1q_u8(qsp + 160 + half * 16), q3b = vld1q_u8(qsp + 224 + half * 16);

            #define Q3KF_SM4_STEP(Q0, Q1, Q2, Q3, SUB0, SUB1, SUB2, SUB3, SI, XOFF) do { \
                int8x16_t w0_ = vsubq_s8(vreinterpretq_s8_u8((Q0)), vreinterpretq_s8_u8((SUB0))); \
                int8x16_t w1_ = vsubq_s8(vreinterpretq_s8_u8((Q1)), vreinterpretq_s8_u8((SUB1))); \
                int8x16_t w2_ = vsubq_s8(vreinterpretq_s8_u8((Q2)), vreinterpretq_s8_u8((SUB2))); \
                int8x16_t w3_ = vsubq_s8(vreinterpretq_s8_u8((Q3)), vreinterpretq_s8_u8((SUB3))); \
                int8x16_t ua0_ = vcombine_s8(vget_low_s8(w0_),  vget_low_s8(w1_)); \
                int8x16_t ua1_ = vcombine_s8(vget_high_s8(w0_), vget_high_s8(w1_)); \
                int8x16_t ub0_ = vcombine_s8(vget_low_s8(w2_),  vget_low_s8(w3_)); \
                int8x16_t ub1_ = vcombine_s8(vget_high_s8(w2_), vget_high_s8(w3_)); \
                int32x2_t sa_ = vset_lane_s32((int32_t)s1[(SI)], vdup_n_s32((int32_t)s0[(SI)]), 1); \
                int32x2_t sb_ = vset_lane_s32((int32_t)s3[(SI)], vdup_n_s32((int32_t)s2[(SI)]), 1); \
                int32x4_t vsa_ = vcombine_s32(sa_, sa_), vsb_ = vcombine_s32(sb_, sb_); \
                for (int mp_ = 0; mp_ < mpairs; mp_++) { \
                    const int8_t *xp_ = xq + ((size_t)mp_ * nb + b) * 512 + (XOFF); \
                    int8x16_t x0_ = vld1q_s8(xp_), x1_ = vld1q_s8(xp_ + 16); \
                    int32x4_t dpa_ = vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), x0_, ua0_), x1_, ua1_); \
                    int32x4_t dpb_ = vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), x0_, ub0_), x1_, ub1_); \
                    vi_a[mp_] = vmlaq_s32(vi_a[mp_], dpa_, vsa_); \
                    vi_b[mp_] = vmlaq_s32(vi_b[mp_], dpb_, vsb_); \
                } \
            } while (0)
            Q3KF_SM4_STEP(vandq_u8(q0a, m2), vandq_u8(q1a, m2), vandq_u8(q2a, m2), vandq_u8(q3a, m2),
                          vandq_u8(vshlq_n_u8(hm0, 2), v4), vandq_u8(vshlq_n_u8(hm1, 2), v4), vandq_u8(vshlq_n_u8(hm2, 2), v4), vandq_u8(vshlq_n_u8(hm3, 2), v4), 0, (0 + half * 16) * 2);
            Q3KF_SM4_STEP(vandq_u8(vshrq_n_u8(q0a, 2), m2), vandq_u8(vshrq_n_u8(q1a, 2), m2), vandq_u8(vshrq_n_u8(q2a, 2), m2), vandq_u8(vshrq_n_u8(q3a, 2), m2),
                          vandq_u8(vshlq_n_u8(hm0, 1), v4), vandq_u8(vshlq_n_u8(hm1, 1), v4), vandq_u8(vshlq_n_u8(hm2, 1), v4), vandq_u8(vshlq_n_u8(hm3, 1), v4), 1, (32 + half * 16) * 2);
            Q3KF_SM4_STEP(vandq_u8(vshrq_n_u8(q0a, 4), m2), vandq_u8(vshrq_n_u8(q1a, 4), m2), vandq_u8(vshrq_n_u8(q2a, 4), m2), vandq_u8(vshrq_n_u8(q3a, 4), m2),
                          vandq_u8(hm0, v4), vandq_u8(hm1, v4), vandq_u8(hm2, v4), vandq_u8(hm3, v4), 2, (64 + half * 16) * 2);
            Q3KF_SM4_STEP(vshrq_n_u8(q0a, 6), vshrq_n_u8(q1a, 6), vshrq_n_u8(q2a, 6), vshrq_n_u8(q3a, 6),
                          vandq_u8(vshrq_n_u8(hm0, 1), v4), vandq_u8(vshrq_n_u8(hm1, 1), v4), vandq_u8(vshrq_n_u8(hm2, 1), v4), vandq_u8(vshrq_n_u8(hm3, 1), v4), 3, (96 + half * 16) * 2);
            Q3KF_SM4_STEP(vandq_u8(q0b, m2), vandq_u8(q1b, m2), vandq_u8(q2b, m2), vandq_u8(q3b, m2),
                          vandq_u8(vshrq_n_u8(hm0, 2), v4), vandq_u8(vshrq_n_u8(hm1, 2), v4), vandq_u8(vshrq_n_u8(hm2, 2), v4), vandq_u8(vshrq_n_u8(hm3, 2), v4), 4, (128 + half * 16) * 2);
            Q3KF_SM4_STEP(vandq_u8(vshrq_n_u8(q0b, 2), m2), vandq_u8(vshrq_n_u8(q1b, 2), m2), vandq_u8(vshrq_n_u8(q2b, 2), m2), vandq_u8(vshrq_n_u8(q3b, 2), m2),
                          vandq_u8(vshrq_n_u8(hm0, 3), v4), vandq_u8(vshrq_n_u8(hm1, 3), v4), vandq_u8(vshrq_n_u8(hm2, 3), v4), vandq_u8(vshrq_n_u8(hm3, 3), v4), 5, (160 + half * 16) * 2);
            Q3KF_SM4_STEP(vandq_u8(vshrq_n_u8(q0b, 4), m2), vandq_u8(vshrq_n_u8(q1b, 4), m2), vandq_u8(vshrq_n_u8(q2b, 4), m2), vandq_u8(vshrq_n_u8(q3b, 4), m2),
                          vandq_u8(vshrq_n_u8(hm0, 4), v4), vandq_u8(vshrq_n_u8(hm1, 4), v4), vandq_u8(vshrq_n_u8(hm2, 4), v4), vandq_u8(vshrq_n_u8(hm3, 4), v4), 6, (192 + half * 16) * 2);
            Q3KF_SM4_STEP(vshrq_n_u8(q0b, 6), vshrq_n_u8(q1b, 6), vshrq_n_u8(q2b, 6), vshrq_n_u8(q3b, 6),
                          vandq_u8(vshrq_n_u8(hm0, 5), v4), vandq_u8(vshrq_n_u8(hm1, 5), v4), vandq_u8(vshrq_n_u8(hm2, 5), v4), vandq_u8(vshrq_n_u8(hm3, 5), v4), 7, (224 + half * 16) * 2);
            #undef Q3KF_SM4_STEP
        }
        for (int mp = 0; mp < mpairs; mp++) {
            float32x4_t xdv = vld1q_f32(xd + ((size_t)mp * nb + b) * 4);
            vf_a[mp] = vfmaq_f32(vf_a[mp], vcvtq_f32_s32(vi_a[mp]), vmulq_f32(xdv, sw_a));
            vf_b[mp] = vfmaq_f32(vf_b[mp], vcvtq_f32_s32(vi_b[mp]), vmulq_f32(xdv, sw_b));
        }
    }
    tripi_iq_smmla_store_m16(vf_a, mpairs, 1.0f, out0, out1);
    tripi_iq_smmla_store_m16(vf_b, mpairs, 1.0f, out2, out3);
}

static inline void tripi_q6k_smmla_2rows_m16(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int nb, int mc,
    const int8_t * restrict xq, const float * restrict xd, float out0[16], float out1[16]
) {
    const int mpairs = (mc + 1) / 2;
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const uint8x16_t m2 = vdupq_n_u8(0x03);
    const int8x16_t  v32 = vdupq_n_s8(32);
    float32x4_t vf[8];
    for (int mp = 0; mp < mpairs; mp++) vf[mp] = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb0 = w0 + (size_t)b * 210;
        const uint8_t *wb1 = w1 + (size_t)b * 210;
        __builtin_prefetch(wb0 + 420, 0, 1);
        __builtin_prefetch(wb1 + 420, 0, 1);
        uint16_t hd0, hd1; memcpy(&hd0, wb0 + 208, 2); memcpy(&hd1, wb1 + 208, 2);
        float32x2_t d01 = vset_lane_f32(tripi_fp16_to_f32(hd1), vdup_n_f32(tripi_fp16_to_f32(hd0)), 1);
        float32x4_t sw = vcombine_f32(d01, d01);
        const int8_t *sc0 = (const int8_t *)(wb0 + 192);
        const int8_t *sc1 = (const int8_t *)(wb1 + 192);
        int32x4_t vi[8];
        for (int mp = 0; mp < mpairs; mp++) vi[mp] = vdupq_n_s32(0);
        for (int n = 0; n < 2; n++) {
            const uint8_t *ql0 = wb0 + n * 64, *qh0 = wb0 + 128 + n * 32;
            const uint8_t *ql1 = wb1 + n * 64, *qh1 = wb1 + 128 + n * 32;
            const int8_t  *sn0 = sc0 + n * 8,  *sn1 = sc1 + n * 8;
            for (int half = 0; half < 2; half++) {
                uint8x16_t qla0 = vld1q_u8(ql0 + half * 16), qlb0 = vld1q_u8(ql0 + 32 + half * 16), qhv0 = vld1q_u8(qh0 + half * 16);
                uint8x16_t qla1 = vld1q_u8(ql1 + half * 16), qlb1 = vld1q_u8(ql1 + 32 + half * 16), qhv1 = vld1q_u8(qh1 + half * 16);
                int8x16_t a1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qla0, m4), vshlq_n_u8(vandq_u8(qhv0, m2), 4))), v32);
                int8x16_t b1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qla1, m4), vshlq_n_u8(vandq_u8(qhv1, m2), 4))), v32);
                TRIPI_IQ_SMMLA_STEP16(a1, b1, sn0[0 + half], sn1[0 + half], n * 256 +   0 + half * 32);

                int8x16_t a2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qlb0, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv0, 2), m2), 4))), v32);
                int8x16_t b2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qlb1, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv1, 2), m2), 4))), v32);
                TRIPI_IQ_SMMLA_STEP16(a2, b2, sn0[2 + half], sn1[2 + half], n * 256 +  64 + half * 32);

                int8x16_t a3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qla0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv0, 4), m2), 4))), v32);
                int8x16_t b3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qla1, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv1, 4), m2), 4))), v32);
                TRIPI_IQ_SMMLA_STEP16(a3, b3, sn0[4 + half], sn1[4 + half], n * 256 + 128 + half * 32);

                int8x16_t a4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qlb0, 4), vshlq_n_u8(vshrq_n_u8(qhv0, 6), 4))), v32);
                int8x16_t b4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qlb1, 4), vshlq_n_u8(vshrq_n_u8(qhv1, 6), 4))), v32);
                TRIPI_IQ_SMMLA_STEP16(a4, b4, sn0[6 + half], sn1[6 + half], n * 256 + 192 + half * 32);
            }
        }
        for (int mp = 0; mp < mpairs; mp++) {
            vf[mp] = vfmaq_f32(vf[mp], vcvtq_f32_s32(vi[mp]), vmulq_f32(vld1q_f32(xd + ((size_t)mp * nb + b) * 4), sw));
        }
    }
    tripi_iq_smmla_store_m16(vf, mpairs, 1.0f, out0, out1);
}

// ============================================================================
// Native Ternary Q2_0 (42, g64), Prism PQ2_0 (142, g128), Q4_0 (2, g32)
// ARMv9.2 NEON SDOT (1-row / 4-row) + SMMLA (2-row x M16) + Sylvester FWHT!
// ============================================================================
static inline void tripi_unpack64_2bit_ternary(const uint8_t * restrict qs, int8x16_t out[4]) {
    const uint8x16_t raw = vld1q_u8(qs);
    const uint8x16_t m3  = vdupq_n_u8(0x03);
    const int8x16_t  v1  = vdupq_n_s8(1);
    const uint8x16_t q0 = vandq_u8(raw, m3);
    const uint8x16_t q1 = vandq_u8(vshrq_n_u8(raw, 2), m3);
    const uint8x16_t q2 = vandq_u8(vshrq_n_u8(raw, 4), m3);
    const uint8x16_t q3 = vshrq_n_u8(raw, 6);
    const uint16x8_t a0 = vreinterpretq_u16_u8(vzip1q_u8(q0, q1));
    const uint16x8_t a1 = vreinterpretq_u16_u8(vzip2q_u8(q0, q1));
    const uint16x8_t b0 = vreinterpretq_u16_u8(vzip1q_u8(q2, q3));
    const uint16x8_t b1 = vreinterpretq_u16_u8(vzip2q_u8(q2, q3));
    out[0] = vsubq_s8(vreinterpretq_s8_u16(vzip1q_u16(a0, b0)), v1);
    out[1] = vsubq_s8(vreinterpretq_s8_u16(vzip2q_u16(a0, b0)), v1);
    out[2] = vsubq_s8(vreinterpretq_s8_u16(vzip1q_u16(a1, b1)), v1);
    out[3] = vsubq_s8(vreinterpretq_s8_u16(vzip2q_u16(a1, b1)), v1);
}

static inline float tripi_dot_pq2_0_q8k_1row(const uint8_t * restrict w, const TriPiQ8KBlock * restrict x, int nb) {
    const uint8x16_t m3 = vdupq_n_u8(0x03);
    float sumf = 0.0f;
    for (int b = 0; b < nb; b++) {
        const float xd = x[b].d;
        const int8_t *qx = x[b].qs;
        const int16_t *bs = x[b].bsums;
        for (int h = 0; h < 2; h++) {
            const uint8_t *wb = w + ((size_t)b * 2 + h) * 34;
            uint16_t hd; memcpy(&hd, wb, 2);
            const int8_t *qxh = qx + h * 128;
            int8x16x4_t xva = vld4q_s8(qxh +  0);
            int8x16x4_t xvb = vld4q_s8(qxh + 64);
            const int16_t *bsh = bs + h * 8;
            int32_t xsum = (int32_t)bsh[0] + bsh[1] + bsh[2] + bsh[3] + bsh[4] + bsh[5] + bsh[6] + bsh[7];
            uint8x16_t r0 = vld1q_u8(wb +  2);
            uint8x16_t r1 = vld1q_u8(wb + 18);
            int32x4_t acc = vusdotq_s32(vdupq_n_s32(0), vandq_u8(r0, m3),                xva.val[0]);
            acc = vusdotq_s32(acc,                      vandq_u8(vshrq_n_u8(r0, 2), m3), xva.val[1]);
            acc = vusdotq_s32(acc,                      vandq_u8(vshrq_n_u8(r0, 4), m3), xva.val[2]);
            acc = vusdotq_s32(acc,                      vshrq_n_u8(r0, 6),               xva.val[3]);
            acc = vusdotq_s32(acc,                      vandq_u8(r1, m3),                xvb.val[0]);
            acc = vusdotq_s32(acc,                      vandq_u8(vshrq_n_u8(r1, 2), m3), xvb.val[1]);
            acc = vusdotq_s32(acc,                      vandq_u8(vshrq_n_u8(r1, 4), m3), xvb.val[2]);
            acc = vusdotq_s32(acc,                      vshrq_n_u8(r1, 6),               xvb.val[3]);
            sumf += (tripi_fp16_to_f32(hd) * xd) * (float)(vaddvq_s32(acc) - xsum);
        }
    }
    return sumf;
}

static inline void tripi_dot_pq2_0_q8k_4rows(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    const uint8_t * restrict w2, const uint8_t * restrict w3,
    const TriPiQ8KBlock * restrict x, int nb, float out[4]
) {
    const uint8x16_t m3 = vdupq_n_u8(0x03);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int b = 0; b < nb; b++) {
        const float xd = x[b].d;
        const int8_t *qx = x[b].qs;
        const int16_t *bs = x[b].bsums;
        for (int h = 0; h < 2; h++) {
            const size_t off = ((size_t)b * 2 + h) * 34;
            const uint8_t *p0 = w0 + off, *p1 = w1 + off, *p2 = w2 + off, *p3 = w3 + off;
            __builtin_prefetch(p0 + 136, 0, 1); __builtin_prefetch(p1 + 136, 0, 1);
            __builtin_prefetch(p2 + 136, 0, 1); __builtin_prefetch(p3 + 136, 0, 1);
            const int8_t *qxh = qx + h * 128;
            int8x16x4_t xva = vld4q_s8(qxh +  0);
            int8x16x4_t xvb = vld4q_s8(qxh + 64);
            const int16_t *bsh = bs + h * 8;
            const int32_t xsum = (int32_t)bsh[0] + bsh[1] + bsh[2] + bsh[3] + bsh[4] + bsh[5] + bsh[6] + bsh[7];
            #define PQ2_ROW_DOT(P, S) do { \
                uint16_t hd_; memcpy(&hd_, (P), 2); \
                uint8x16_t r0_ = vld1q_u8((P) +  2); \
                uint8x16_t r1_ = vld1q_u8((P) + 18); \
                int32x4_t a_ = vusdotq_s32(vdupq_n_s32(0), vandq_u8(r0_, m3),                xva.val[0]); \
                a_ = vusdotq_s32(a_,                       vandq_u8(vshrq_n_u8(r0_, 2), m3), xva.val[1]); \
                a_ = vusdotq_s32(a_,                       vandq_u8(vshrq_n_u8(r0_, 4), m3), xva.val[2]); \
                a_ = vusdotq_s32(a_,                       vshrq_n_u8(r0_, 6),               xva.val[3]); \
                a_ = vusdotq_s32(a_,                       vandq_u8(r1_, m3),                xvb.val[0]); \
                a_ = vusdotq_s32(a_,                       vandq_u8(vshrq_n_u8(r1_, 2), m3), xvb.val[1]); \
                a_ = vusdotq_s32(a_,                       vandq_u8(vshrq_n_u8(r1_, 4), m3), xvb.val[2]); \
                a_ = vusdotq_s32(a_,                       vshrq_n_u8(r1_, 6),               xvb.val[3]); \
                (S) += (tripi_fp16_to_f32(hd_) * xd) * (float)(vaddvq_s32(a_) - xsum); \
            } while (0)
            PQ2_ROW_DOT(p0, s0); PQ2_ROW_DOT(p1, s1); PQ2_ROW_DOT(p2, s2); PQ2_ROW_DOT(p3, s3);
            #undef PQ2_ROW_DOT
        }
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

static inline float tripi_dot_q2_0_q8k_1row(const uint8_t * restrict w, const TriPiQ8KBlock * restrict x, int nb) {
    const uint8x16_t m3 = vdupq_n_u8(0x03);
    float sumf = 0.0f;
    for (int b = 0; b < nb; b++) {
        const float xd = x[b].d;
        const int8_t *qx = x[b].qs;
        const int16_t *bs = x[b].bsums;
        for (int g = 0; g < 4; g++) {
            const uint8_t *wb = w + ((size_t)b * 4 + g) * 18;
            uint16_t hd; memcpy(&hd, wb, 2);
            int8x16x4_t xv = vld4q_s8(qx + g * 64);
            const int16_t *bsg = bs + g * 4;
            int32_t xsum = (int32_t)bsg[0] + bsg[1] + bsg[2] + bsg[3];
            uint8x16_t r0 = vld1q_u8(wb + 2);
            int32x4_t acc = vusdotq_s32(vdupq_n_s32(0), vandq_u8(r0, m3),                xv.val[0]);
            acc = vusdotq_s32(acc,                      vandq_u8(vshrq_n_u8(r0, 2), m3), xv.val[1]);
            acc = vusdotq_s32(acc,                      vandq_u8(vshrq_n_u8(r0, 4), m3), xv.val[2]);
            acc = vusdotq_s32(acc,                      vshrq_n_u8(r0, 6),               xv.val[3]);
            sumf += (tripi_fp16_to_f32(hd) * xd) * (float)(vaddvq_s32(acc) - xsum);
        }
    }
    return sumf;
}

static inline void tripi_dot_q2_0_q8k_4rows(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    const uint8_t * restrict w2, const uint8_t * restrict w3,
    const TriPiQ8KBlock * restrict x, int nb, float out[4]
) {
    const uint8x16_t m3 = vdupq_n_u8(0x03);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int b = 0; b < nb; b++) {
        const float xd = x[b].d;
        const int8_t *qx = x[b].qs;
        const int16_t *bs = x[b].bsums;
        for (int g = 0; g < 4; g++) {
            const size_t off = ((size_t)b * 4 + g) * 18;
            const uint8_t *p0 = w0 + off, *p1 = w1 + off, *p2 = w2 + off, *p3 = w3 + off;
            __builtin_prefetch(p0 + 72, 0, 1); __builtin_prefetch(p1 + 72, 0, 1);
            __builtin_prefetch(p2 + 72, 0, 1); __builtin_prefetch(p3 + 72, 0, 1);
            int8x16x4_t xv = vld4q_s8(qx + g * 64);
            const int16_t *bsg = bs + g * 4;
            const int32_t xsum = (int32_t)bsg[0] + bsg[1] + bsg[2] + bsg[3];
            #define Q20_ROW_DOT(P, S) do { \
                uint16_t hd_; memcpy(&hd_, (P), 2); \
                uint8x16_t r0_ = vld1q_u8((P) + 2); \
                int32x4_t a_ = vusdotq_s32(vdupq_n_s32(0), vandq_u8(r0_, m3),                xv.val[0]); \
                a_ = vusdotq_s32(a_,                       vandq_u8(vshrq_n_u8(r0_, 2), m3), xv.val[1]); \
                a_ = vusdotq_s32(a_,                       vandq_u8(vshrq_n_u8(r0_, 4), m3), xv.val[2]); \
                a_ = vusdotq_s32(a_,                       vshrq_n_u8(r0_, 6),               xv.val[3]); \
                (S) += (tripi_fp16_to_f32(hd_) * xd) * (float)(vaddvq_s32(a_) - xsum); \
            } while (0)
            Q20_ROW_DOT(p0, s0); Q20_ROW_DOT(p1, s1); Q20_ROW_DOT(p2, s2); Q20_ROW_DOT(p3, s3);
            #undef Q20_ROW_DOT
        }
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

static inline float tripi_dot_q4_0_q8k_1row(const uint8_t * restrict w, const TriPiQ8KBlock * restrict x, int nb) {
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float sumf = 0.0f;
    for (int b = 0; b < nb; b++) {
        const float xd = x[b].d;
        const int8_t *qx = x[b].qs;
        const int16_t *bs = x[b].bsums;
        for (int g = 0; g < 8; g++) {
            const uint8_t *wb = w + ((size_t)b * 8 + g) * 18;
            uint16_t hd; memcpy(&hd, wb, 2);
            uint8x16_t q = vld1q_u8(wb + 2);
            int32_t xsum8 = 8 * ((int32_t)bs[g * 2] + (int32_t)bs[g * 2 + 1]);
            int32x4_t acc = vusdotq_s32(vusdotq_s32(vdupq_n_s32(0), vandq_u8(q, mask), vld1q_s8(qx + g * 32)),
                                        vshrq_n_u8(q, 4), vld1q_s8(qx + g * 32 + 16));
            sumf += (tripi_fp16_to_f32(hd) * xd) * (float)(vaddvq_s32(acc) - xsum8);
        }
    }
    return sumf;
}

static inline void tripi_dot_q4_0_q8k_4rows(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    const uint8_t * restrict w2, const uint8_t * restrict w3,
    const TriPiQ8KBlock * restrict x, int nb, float out[4]
) {
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int b = 0; b < nb; b++) {
        const float xd = x[b].d;
        const int8_t *qx = x[b].qs;
        const int16_t *bs = x[b].bsums;
        for (int g = 0; g < 8; g++) {
            const size_t off = ((size_t)b * 8 + g) * 18;
            const uint8_t *p0 = w0 + off, *p1 = w1 + off, *p2 = w2 + off, *p3 = w3 + off;
            __builtin_prefetch(p0 + 72, 0, 1); __builtin_prefetch(p1 + 72, 0, 1);
            __builtin_prefetch(p2 + 72, 0, 1); __builtin_prefetch(p3 + 72, 0, 1);
            int8x16_t x0 = vld1q_s8(qx + g * 32), x1 = vld1q_s8(qx + g * 32 + 16);
            const int32_t xsum8 = 8 * ((int32_t)bs[g * 2] + (int32_t)bs[g * 2 + 1]);
            #define Q40_ROW_DOT(P, S) do { \
                uint16_t hd_; memcpy(&hd_, (P), 2); \
                uint8x16_t q_ = vld1q_u8((P) + 2); \
                int32x4_t a_ = vusdotq_s32(vusdotq_s32(vdupq_n_s32(0), vandq_u8(q_, mask), x0), vshrq_n_u8(q_, 4), x1); \
                (S) += (tripi_fp16_to_f32(hd_) * xd) * (float)(vaddvq_s32(a_) - xsum8); \
            } while (0)
            Q40_ROW_DOT(p0, s0); Q40_ROW_DOT(p1, s1); Q40_ROW_DOT(p2, s2); Q40_ROW_DOT(p3, s3);
            #undef Q40_ROW_DOT
        }
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

// Pre-deinterleave M=1 Q8_K activation ONCE (eliminates per-4-row vld4q_s8 + bsums adds in PQ2_0 / Q2_0!)
static inline void tripi_prep_q8k_tern_m1(
    const TriPiQ8KBlock * restrict x, int nb, int is_pq2,
    int8_t * restrict x_deint, int32_t * restrict xsum_out
) {
    for (int b = 0; b < nb; b++) {
        const int8_t *qx = x[b].qs;
        const int16_t *bs = x[b].bsums;
        int8_t *dst = x_deint + (size_t)b * 256;
        for (int g = 0; g < 4; g++) {
            int8x16x4_t xv = vld4q_s8(qx + g * 64);
            vst1q_s8(dst + g * 64 +  0, xv.val[0]);
            vst1q_s8(dst + g * 64 + 16, xv.val[1]);
            vst1q_s8(dst + g * 64 + 32, xv.val[2]);
            vst1q_s8(dst + g * 64 + 48, xv.val[3]);
        }
        if (is_pq2) {
            xsum_out[b * 2 + 0] = (int32_t)bs[0] + bs[1] + bs[2] + bs[3] + bs[4] + bs[5] + bs[6] + bs[7];
            xsum_out[b * 2 + 1] = (int32_t)bs[8] + bs[9] + bs[10] + bs[11] + bs[12] + bs[13] + bs[14] + bs[15];
        } else {
            for (int g = 0; g < 4; g++) {
                xsum_out[b * 4 + g] = (int32_t)bs[g*4+0] + bs[g*4+1] + bs[g*4+2] + bs[g*4+3];
            }
        }
    }
}

static inline float tripi_dot_pq2_0_q8k_1row_pre(
    const uint8_t * restrict w, const TriPiQ8KBlock * restrict x,
    const int8_t * restrict x_deint, const int32_t * restrict xsum128, int nb
) {
    const uint8x16_t m3 = vdupq_n_u8(0x03);
    float sumf = 0.0f;
    for (int b = 0; b < nb; b++) {
        const float xd = x[b].d;
        const int8_t *xdp = x_deint + (size_t)b * 256;
        for (int h = 0; h < 2; h++) {
            const uint8_t *wb = w + ((size_t)b * 2 + h) * 34;
            uint16_t hd; memcpy(&hd, wb, 2);
            const int8_t *xp = xdp + h * 128;
            uint8x16_t r0 = vld1q_u8(wb +  2);
            uint8x16_t r1 = vld1q_u8(wb + 18);
            int32x4_t acc = vusdotq_s32(vdupq_n_s32(0), vandq_u8(r0, m3),                vld1q_s8(xp +   0));
            acc = vusdotq_s32(acc,                      vandq_u8(vshrq_n_u8(r0, 2), m3), vld1q_s8(xp +  16));
            acc = vusdotq_s32(acc,                      vandq_u8(vshrq_n_u8(r0, 4), m3), vld1q_s8(xp +  32));
            acc = vusdotq_s32(acc,                      vshrq_n_u8(r0, 6),               vld1q_s8(xp +  48));
            acc = vusdotq_s32(acc,                      vandq_u8(r1, m3),                vld1q_s8(xp +  64));
            acc = vusdotq_s32(acc,                      vandq_u8(vshrq_n_u8(r1, 2), m3), vld1q_s8(xp +  80));
            acc = vusdotq_s32(acc,                      vandq_u8(vshrq_n_u8(r1, 4), m3), vld1q_s8(xp +  96));
            acc = vusdotq_s32(acc,                      vshrq_n_u8(r1, 6),               vld1q_s8(xp + 112));
            sumf += (tripi_fp16_to_f32(hd) * xd) * (float)(vaddvq_s32(acc) - xsum128[b * 2 + h]);
        }
    }
    return sumf;
}

static inline void tripi_dot_pq2_0_q8k_4rows_pre(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    const uint8_t * restrict w2, const uint8_t * restrict w3,
    const TriPiQ8KBlock * restrict x,
    const int8_t * restrict x_deint, const int32_t * restrict xsum128,
    int nb, float out[4]
) {
    const uint8x16_t m3 = vdupq_n_u8(0x03);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int b = 0; b < nb; b++) {
        const float xd = x[b].d;
        const int8_t *xdp = x_deint + (size_t)b * 256;
        for (int h = 0; h < 2; h++) {
            const size_t off = ((size_t)b * 2 + h) * 34;
            const uint8_t *p0 = w0 + off, *p1 = w1 + off, *p2 = w2 + off, *p3 = w3 + off;
            __builtin_prefetch(p0 + 136, 0, 1); __builtin_prefetch(p1 + 136, 0, 1);
            __builtin_prefetch(p2 + 136, 0, 1); __builtin_prefetch(p3 + 136, 0, 1);
            const int8_t *xp = xdp + h * 128;
            int8x16_t x0 = vld1q_s8(xp +   0), x1 = vld1q_s8(xp +  16);
            int8x16_t x2 = vld1q_s8(xp +  32), x3 = vld1q_s8(xp +  48);
            int8x16_t x4 = vld1q_s8(xp +  64), x5 = vld1q_s8(xp +  80);
            int8x16_t x6 = vld1q_s8(xp +  96), x7 = vld1q_s8(xp + 112);
            const int32_t xsum = xsum128[b * 2 + h];
            #define PQ2_PRE_ROW(P, S) do { \
                uint16_t hd_; memcpy(&hd_, (P), 2); \
                uint8x16_t r0_ = vld1q_u8((P) +  2); \
                uint8x16_t r1_ = vld1q_u8((P) + 18); \
                int32x4_t a_ = vusdotq_s32(vdupq_n_s32(0), vandq_u8(r0_, m3),                x0); \
                a_ = vusdotq_s32(a_,                       vandq_u8(vshrq_n_u8(r0_, 2), m3), x1); \
                a_ = vusdotq_s32(a_,                       vandq_u8(vshrq_n_u8(r0_, 4), m3), x2); \
                a_ = vusdotq_s32(a_,                       vshrq_n_u8(r0_, 6),               x3); \
                a_ = vusdotq_s32(a_,                       vandq_u8(r1_, m3),                x4); \
                a_ = vusdotq_s32(a_,                       vandq_u8(vshrq_n_u8(r1_, 2), m3), x5); \
                a_ = vusdotq_s32(a_,                       vandq_u8(vshrq_n_u8(r1_, 4), m3), x6); \
                a_ = vusdotq_s32(a_,                       vshrq_n_u8(r1_, 6),               x7); \
                (S) += (tripi_fp16_to_f32(hd_) * xd) * (float)(vaddvq_s32(a_) - xsum); \
            } while (0)
            PQ2_PRE_ROW(p0, s0); PQ2_PRE_ROW(p1, s1); PQ2_PRE_ROW(p2, s2); PQ2_PRE_ROW(p3, s3);
            #undef PQ2_PRE_ROW
        }
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

static inline float tripi_dot_q2_0_q8k_1row_pre(
    const uint8_t * restrict w, const TriPiQ8KBlock * restrict x,
    const int8_t * restrict x_deint, const int32_t * restrict xsum64, int nb
) {
    const uint8x16_t m3 = vdupq_n_u8(0x03);
    float sumf = 0.0f;
    for (int b = 0; b < nb; b++) {
        const float xd = x[b].d;
        const int8_t *xdp = x_deint + (size_t)b * 256;
        for (int g = 0; g < 4; g++) {
            const uint8_t *wb = w + ((size_t)b * 4 + g) * 18;
            uint16_t hd; memcpy(&hd, wb, 2);
            const int8_t *xp = xdp + g * 64;
            uint8x16_t r0 = vld1q_u8(wb + 2);
            int32x4_t acc = vusdotq_s32(vdupq_n_s32(0), vandq_u8(r0, m3),                vld1q_s8(xp +  0));
            acc = vusdotq_s32(acc,                      vandq_u8(vshrq_n_u8(r0, 2), m3), vld1q_s8(xp + 16));
            acc = vusdotq_s32(acc,                      vandq_u8(vshrq_n_u8(r0, 4), m3), vld1q_s8(xp + 32));
            acc = vusdotq_s32(acc,                      vshrq_n_u8(r0, 6),               vld1q_s8(xp + 48));
            sumf += (tripi_fp16_to_f32(hd) * xd) * (float)(vaddvq_s32(acc) - xsum64[b * 4 + g]);
        }
    }
    return sumf;
}

static inline void tripi_dot_q2_0_q8k_4rows_pre(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    const uint8_t * restrict w2, const uint8_t * restrict w3,
    const TriPiQ8KBlock * restrict x,
    const int8_t * restrict x_deint, const int32_t * restrict xsum64,
    int nb, float out[4]
) {
    const uint8x16_t m3 = vdupq_n_u8(0x03);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int b = 0; b < nb; b++) {
        const float xd = x[b].d;
        const int8_t *xdp = x_deint + (size_t)b * 256;
        for (int g = 0; g < 4; g++) {
            const size_t off = ((size_t)b * 4 + g) * 18;
            const uint8_t *p0 = w0 + off, *p1 = w1 + off, *p2 = w2 + off, *p3 = w3 + off;
            __builtin_prefetch(p0 + 72, 0, 1); __builtin_prefetch(p1 + 72, 0, 1);
            __builtin_prefetch(p2 + 72, 0, 1); __builtin_prefetch(p3 + 72, 0, 1);
            const int8_t *xp = xdp + g * 64;
            int8x16_t x0 = vld1q_s8(xp +  0), x1 = vld1q_s8(xp + 16);
            int8x16_t x2 = vld1q_s8(xp + 32), x3 = vld1q_s8(xp + 48);
            const int32_t xsum = xsum64[b * 4 + g];
            #define Q20_PRE_ROW(P, S) do { \
                uint16_t hd_; memcpy(&hd_, (P), 2); \
                uint8x16_t r0_ = vld1q_u8((P) + 2); \
                int32x4_t a_ = vusdotq_s32(vdupq_n_s32(0), vandq_u8(r0_, m3),                x0); \
                a_ = vusdotq_s32(a_,                       vandq_u8(vshrq_n_u8(r0_, 2), m3), x1); \
                a_ = vusdotq_s32(a_,                       vandq_u8(vshrq_n_u8(r0_, 4), m3), x2); \
                a_ = vusdotq_s32(a_,                       vshrq_n_u8(r0_, 6),               x3); \
                (S) += (tripi_fp16_to_f32(hd_) * xd) * (float)(vaddvq_s32(a_) - xsum); \
            } while (0)
            Q20_PRE_ROW(p0, s0); Q20_PRE_ROW(p1, s1); Q20_PRE_ROW(p2, s2); Q20_PRE_ROW(p3, s3);
            #undef Q20_PRE_ROW
        }
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

// Per-pair worker-parallel zero-vzip stride-4 Q8_K -> USMMLA packer for PQ2_0 (precomputed 128-elem xsum) & Q2_0 (64-elem xsum)!
// When is_pq2 && pairs == 8, packs into (bh, mp) grouped panel layout for zero-stride L1-hot MP8 GEMM!
static inline void tripi_pack_q8k_tern_usmmla_pair(
    const TriPiQ8KBlock * restrict b0_base, const TriPiQ8KBlock * restrict b1_base,
    int nb, int mp, int is_pq2, int pairs,
    int8_t * restrict xq_out, float * restrict xd_out, int32_t * restrict xsum_out
) {
    const int8x8_t zero8 = vdup_n_s8(0);
    const int grouped8 = (is_pq2 && pairs == 8);
    for (int b = 0; b < nb; b++) {
        const TriPiQ8KBlock *b0 = &b0_base[b];
        const TriPiQ8KBlock *b1 = b1_base ? &b1_base[b] : NULL;
        float *xd = xd_out + (grouped8 ? ((size_t)b * 8 + mp) : ((size_t)mp * nb + b)) * 4;
        float d0 = b0->d, d1 = b1 ? b1->d : 0.0f;
        xd[0] = d0; xd[1] = d1; xd[2] = d0; xd[3] = d1;
        int8_t *dst_b = xq_out + ((size_t)mp * nb + b) * 512;
        int32_t s64_0[4], s64_1[4];
        for (int g = 0; g < 4; g++) {
            int8x16x4_t v0 = vld4q_s8(b0->qs + g * 64);
            int8_t *dst = grouped8
                ? (xq_out + ((size_t)(b * 2 + (g >> 1)) * 8 + mp) * 256 + (g & 1) * 128)
                : (dst_b + g * 128);
            if (b1) {
                int8x16x4_t v1 = vld4q_s8(b1->qs + g * 64);
                for (int p = 0; p < 4; p++) {
                    vst1q_s8(dst + p * 32 +  0, vcombine_s8(vget_low_s8(v0.val[p]),  vget_low_s8(v1.val[p])));
                    vst1q_s8(dst + p * 32 + 16, vcombine_s8(vget_high_s8(v0.val[p]), vget_high_s8(v1.val[p])));
                }
                s64_0[g] = (int32_t)b0->bsums[g*4+0] + b0->bsums[g*4+1] + b0->bsums[g*4+2] + b0->bsums[g*4+3];
                s64_1[g] = (int32_t)b1->bsums[g*4+0] + b1->bsums[g*4+1] + b1->bsums[g*4+2] + b1->bsums[g*4+3];
            } else {
                for (int p = 0; p < 4; p++) {
                    vst1q_s8(dst + p * 32 +  0, vcombine_s8(vget_low_s8(v0.val[p]),  zero8));
                    vst1q_s8(dst + p * 32 + 16, vcombine_s8(vget_high_s8(v0.val[p]), zero8));
                }
                s64_0[g] = (int32_t)b0->bsums[g*4+0] + b0->bsums[g*4+1] + b0->bsums[g*4+2] + b0->bsums[g*4+3];
                s64_1[g] = 0;
            }
        }
        if (is_pq2) {
            int32_t h0_0 = s64_0[0] + s64_0[1], h0_1 = s64_1[0] + s64_1[1];
            int32_t h1_0 = s64_0[2] + s64_0[3], h1_1 = s64_1[2] + s64_1[3];
            if (grouped8) {
                int32_t *p0 = xsum_out + ((size_t)b * 16 + mp) * 4;
                int32_t *p1 = xsum_out + ((size_t)b * 16 + 8 + mp) * 4;
                p0[0] = h0_0; p0[1] = h0_1; p0[2] = h0_0; p0[3] = h0_1;
                p1[0] = h1_0; p1[1] = h1_1; p1[2] = h1_0; p1[3] = h1_1;
            } else {
                int32_t *xs_b = xsum_out + ((size_t)mp * nb + b) * 8;
                xs_b[0] = h0_0; xs_b[1] = h0_1; xs_b[2] = h0_0; xs_b[3] = h0_1;
                xs_b[4] = h1_0; xs_b[5] = h1_1; xs_b[6] = h1_0; xs_b[7] = h1_1;
            }
        } else {
            int32_t *xs_b = xsum_out + ((size_t)mp * nb + b) * 16;
            for (int g = 0; g < 4; g++) {
                xs_b[g*4+0] = s64_0[g]; xs_b[g*4+1] = s64_1[g];
                xs_b[g*4+2] = s64_0[g]; xs_b[g*4+3] = s64_1[g];
            }
        }
    }
}

// Compile-time specialized 0-spill ARMv9.2 USMMLA PQ2_0 2-row kernel with zip-first unpack + grouped MP8 layout!
static inline __attribute__((always_inline)) void tripi_pq2_0_usmmla_2rows_T(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int nb,
    const int8_t * restrict xq, const float * restrict xd, const int32_t * restrict xsum128,
    float out0[16], float out1[16], const int MPAIRS
) {
    const uint8x16_t m3 = vdupq_n_u8(0x03);
    float32x4_t vf0 = vdupq_n_f32(0), vf1 = vdupq_n_f32(0), vf2 = vdupq_n_f32(0), vf3 = vdupq_n_f32(0);
    float32x4_t vf4 = vdupq_n_f32(0), vf5 = vdupq_n_f32(0), vf6 = vdupq_n_f32(0), vf7 = vdupq_n_f32(0);
    #define PQ2_BODY(B_VAR, H_VAR, BH_VAR) do { \
        const size_t off = ((size_t)(B_VAR) * 2 + (H_VAR)) * 34; \
        const uint8_t *wb0 = w0 + off, *wb1 = w1 + off; \
        __builtin_prefetch(wb0 + 136, 0, 1); __builtin_prefetch(wb1 + 136, 0, 1); \
        uint16_t hd0, hd1; memcpy(&hd0, wb0, 2); memcpy(&hd1, wb1, 2); \
        float32x4_t sw = vcombine_f32(vdup_n_f32(tripi_fp16_to_f32(hd0)), vdup_n_f32(tripi_fp16_to_f32(hd1))); \
        int32x4_t dp0 = vdupq_n_s32(0), dp1 = vdupq_n_s32(0), dp2 = vdupq_n_s32(0), dp3 = vdupq_n_s32(0); \
        int32x4_t dp4 = vdupq_n_s32(0), dp5 = vdupq_n_s32(0), dp6 = vdupq_n_s32(0), dp7 = vdupq_n_s32(0); \
        { \
            uint8x16_t ra = vld1q_u8(wb0 + 2), rb = vld1q_u8(wb1 + 2); \
            uint8x16_t p0 = vcombine_u8(vget_low_u8(ra),  vget_low_u8(rb)); \
            uint8x16_t p1 = vcombine_u8(vget_high_u8(ra), vget_high_u8(rb)); \
            uint8x16_t t0 = vandq_u8(p0, m3), t1 = vandq_u8(p1, m3); \
            uint8x16_t t2 = vandq_u8(vshrq_n_u8(p0, 2), m3), t3 = vandq_u8(vshrq_n_u8(p1, 2), m3); \
            uint8x16_t t4 = vandq_u8(vshrq_n_u8(p0, 4), m3), t5 = vandq_u8(vshrq_n_u8(p1, 4), m3); \
            uint8x16_t t6 = vshrq_n_u8(p0, 6),               t7 = vshrq_n_u8(p1, 6); \
            PQ2_PART1(0, dp0, B_VAR, H_VAR, BH_VAR); \
            if (MPAIRS >= 2) PQ2_PART1(1, dp1, B_VAR, H_VAR, BH_VAR); \
            if (MPAIRS >= 3) PQ2_PART1(2, dp2, B_VAR, H_VAR, BH_VAR); \
            if (MPAIRS >= 4) PQ2_PART1(3, dp3, B_VAR, H_VAR, BH_VAR); \
            if (MPAIRS >= 5) PQ2_PART1(4, dp4, B_VAR, H_VAR, BH_VAR); \
            if (MPAIRS >= 6) PQ2_PART1(5, dp5, B_VAR, H_VAR, BH_VAR); \
            if (MPAIRS >= 7) PQ2_PART1(6, dp6, B_VAR, H_VAR, BH_VAR); \
            if (MPAIRS >= 8) PQ2_PART1(7, dp7, B_VAR, H_VAR, BH_VAR); \
        } \
        { \
            uint8x16_t ra = vld1q_u8(wb0 + 18), rb = vld1q_u8(wb1 + 18); \
            uint8x16_t p0 = vcombine_u8(vget_low_u8(ra),  vget_low_u8(rb)); \
            uint8x16_t p1 = vcombine_u8(vget_high_u8(ra), vget_high_u8(rb)); \
            uint8x16_t t0 = vandq_u8(p0, m3), t1 = vandq_u8(p1, m3); \
            uint8x16_t t2 = vandq_u8(vshrq_n_u8(p0, 2), m3), t3 = vandq_u8(vshrq_n_u8(p1, 2), m3); \
            uint8x16_t t4 = vandq_u8(vshrq_n_u8(p0, 4), m3), t5 = vandq_u8(vshrq_n_u8(p1, 4), m3); \
            uint8x16_t t6 = vshrq_n_u8(p0, 6),               t7 = vshrq_n_u8(p1, 6); \
            PQ2_PART2(0, dp0, vf0, B_VAR, H_VAR, BH_VAR); \
            if (MPAIRS >= 2) PQ2_PART2(1, dp1, vf1, B_VAR, H_VAR, BH_VAR); \
            if (MPAIRS >= 3) PQ2_PART2(2, dp2, vf2, B_VAR, H_VAR, BH_VAR); \
            if (MPAIRS >= 4) PQ2_PART2(3, dp3, vf3, B_VAR, H_VAR, BH_VAR); \
            if (MPAIRS >= 5) PQ2_PART2(4, dp4, vf4, B_VAR, H_VAR, BH_VAR); \
            if (MPAIRS >= 6) PQ2_PART2(5, dp5, vf5, B_VAR, H_VAR, BH_VAR); \
            if (MPAIRS >= 7) PQ2_PART2(6, dp6, vf6, B_VAR, H_VAR, BH_VAR); \
            if (MPAIRS >= 8) PQ2_PART2(7, dp7, vf7, B_VAR, H_VAR, BH_VAR); \
        } \
    } while (0)
    #define PQ2_PART1(MP, DP, B_VAR, H_VAR, BH_VAR) do { \
        const int8_t *xp_ = xq + (MPAIRS == 8 ? ((size_t)((BH_VAR) * 8 + (MP))) * 256 : ((size_t)(MP) * nb + (B_VAR)) * 512 + ((H_VAR) * 2) * 128); \
        int32x4_t a_ = vusmmlaq_s32(vdupq_n_s32(0), t0, vld1q_s8(xp_ +   0)); \
        a_ = vusmmlaq_s32(a_, t1, vld1q_s8(xp_ +  16)); \
        a_ = vusmmlaq_s32(a_, t2, vld1q_s8(xp_ +  32)); \
        a_ = vusmmlaq_s32(a_, t3, vld1q_s8(xp_ +  48)); \
        a_ = vusmmlaq_s32(a_, t4, vld1q_s8(xp_ +  64)); \
        a_ = vusmmlaq_s32(a_, t5, vld1q_s8(xp_ +  80)); \
        a_ = vusmmlaq_s32(a_, t6, vld1q_s8(xp_ +  96)); \
        (DP) = vusmmlaq_s32(a_, t7, vld1q_s8(xp_ + 112)); \
    } while (0)
    #define PQ2_PART2(MP, DP, VF, B_VAR, H_VAR, BH_VAR) do { \
        const int8_t *xp_ = xq + (MPAIRS == 8 ? ((size_t)((BH_VAR) * 8 + (MP))) * 256 + 128 : ((size_t)(MP) * nb + (B_VAR)) * 512 + ((H_VAR) * 2 + 1) * 128); \
        int32x4_t a_ = vusmmlaq_s32((DP), t0, vld1q_s8(xp_ +   0)); \
        a_ = vusmmlaq_s32(a_, t1, vld1q_s8(xp_ +  16)); \
        a_ = vusmmlaq_s32(a_, t2, vld1q_s8(xp_ +  32)); \
        a_ = vusmmlaq_s32(a_, t3, vld1q_s8(xp_ +  48)); \
        a_ = vusmmlaq_s32(a_, t4, vld1q_s8(xp_ +  64)); \
        a_ = vusmmlaq_s32(a_, t5, vld1q_s8(xp_ +  80)); \
        a_ = vusmmlaq_s32(a_, t6, vld1q_s8(xp_ +  96)); \
        a_ = vusmmlaq_s32(a_, t7, vld1q_s8(xp_ + 112)); \
        a_ = vsubq_s32(a_, vld1q_s32(xsum128 + (MPAIRS == 8 ? ((size_t)((BH_VAR) * 8 + (MP))) * 4 : ((size_t)(MP) * nb + (B_VAR)) * 8 + (H_VAR) * 4))); \
        (VF) = vfmaq_f32((VF), vcvtq_f32_s32(a_), vmulq_f32(vld1q_f32(xd + (MPAIRS == 8 ? ((size_t)(B_VAR) * 8 + (MP)) : ((size_t)(MP) * nb + (B_VAR))) * 4), sw)); \
    } while (0)
    if (MPAIRS == 8) {
        for (int bh = 0; bh < 2 * nb; bh++) {
            const int b = bh >> 1, h = bh & 1;
            PQ2_BODY(b, h, bh);
        }
    } else {
        for (int b = 0; b < nb; b++) {
            for (int h = 0; h < 2; h++) {
                const int bh = (b << 1) | h;
                PQ2_BODY(b, h, bh);
            }
        }
    }
    #undef PQ2_PART1
    #undef PQ2_PART2
    #undef PQ2_BODY
    float tmp[4];
    #define PQ2_ST(MP, VF) do { \
        vst1q_f32(tmp, (VF)); \
        out0[(MP) * 2 + 0] = tmp[0]; out0[(MP) * 2 + 1] = tmp[1]; \
        out1[(MP) * 2 + 0] = tmp[2]; out1[(MP) * 2 + 1] = tmp[3]; \
    } while (0)
    PQ2_ST(0, vf0);
    if (MPAIRS >= 2) PQ2_ST(1, vf1);
    if (MPAIRS >= 3) PQ2_ST(2, vf2);
    if (MPAIRS >= 4) PQ2_ST(3, vf3);
    if (MPAIRS >= 5) PQ2_ST(4, vf4);
    if (MPAIRS >= 6) PQ2_ST(5, vf5);
    if (MPAIRS >= 7) PQ2_ST(6, vf6);
    if (MPAIRS >= 8) PQ2_ST(7, vf7);
    #undef PQ2_ST
}

static __attribute__((noinline)) void tripi_pq2_0_usmmla_2rows_mp1(const uint8_t *w0, const uint8_t *w1, int nb, const int8_t *xq, const float *xd, const int32_t *xs, float o0[16], float o1[16]) { tripi_pq2_0_usmmla_2rows_T(w0, w1, nb, xq, xd, xs, o0, o1, 1); }
static __attribute__((noinline)) void tripi_pq2_0_usmmla_2rows_mp2(const uint8_t *w0, const uint8_t *w1, int nb, const int8_t *xq, const float *xd, const int32_t *xs, float o0[16], float o1[16]) { tripi_pq2_0_usmmla_2rows_T(w0, w1, nb, xq, xd, xs, o0, o1, 2); }
static __attribute__((noinline)) void tripi_pq2_0_usmmla_2rows_mp3(const uint8_t *w0, const uint8_t *w1, int nb, const int8_t *xq, const float *xd, const int32_t *xs, float o0[16], float o1[16]) { tripi_pq2_0_usmmla_2rows_T(w0, w1, nb, xq, xd, xs, o0, o1, 3); }
static __attribute__((noinline)) void tripi_pq2_0_usmmla_2rows_mp4(const uint8_t *w0, const uint8_t *w1, int nb, const int8_t *xq, const float *xd, const int32_t *xs, float o0[16], float o1[16]) { tripi_pq2_0_usmmla_2rows_T(w0, w1, nb, xq, xd, xs, o0, o1, 4); }
#if defined(__GNUC__) && !defined(__clang__)
static __attribute__((noinline, optimize("no-schedule-insns"))) void tripi_pq2_0_usmmla_2rows_mp8(const uint8_t *w0, const uint8_t *w1, int nb, const int8_t *xq, const float *xd, const int32_t *xs, float o0[16], float o1[16]) { tripi_pq2_0_usmmla_2rows_T(w0, w1, nb, xq, xd, xs, o0, o1, 8); }
#else
static __attribute__((noinline)) void tripi_pq2_0_usmmla_2rows_mp8(const uint8_t *w0, const uint8_t *w1, int nb, const int8_t *xq, const float *xd, const int32_t *xs, float o0[16], float o1[16]) { tripi_pq2_0_usmmla_2rows_T(w0, w1, nb, xq, xd, xs, o0, o1, 8); }
#endif

static inline void tripi_pq2_0_usmmla_2rows_m16(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int nb, int mc,
    const int8_t * restrict xq, const float * restrict xd, const int32_t * restrict xsum128,
    float out0[16], float out1[16]
) {
    const int mpairs = (mc + 1) / 2;
    if (mpairs == 8)      { tripi_pq2_0_usmmla_2rows_mp8(w0, w1, nb, xq, xd, xsum128, out0, out1); return; }
    if (mpairs == 4)      { tripi_pq2_0_usmmla_2rows_mp4(w0, w1, nb, xq, xd, xsum128, out0, out1); return; }
    if (mpairs == 3)      { tripi_pq2_0_usmmla_2rows_mp3(w0, w1, nb, xq, xd, xsum128, out0, out1); return; }
    if (mpairs == 2)      { tripi_pq2_0_usmmla_2rows_mp2(w0, w1, nb, xq, xd, xsum128, out0, out1); return; }
    if (mpairs == 1)      { tripi_pq2_0_usmmla_2rows_mp1(w0, w1, nb, xq, xd, xsum128, out0, out1); return; }
    if (mpairs == 5)      { tripi_pq2_0_usmmla_2rows_T(w0, w1, nb, xq, xd, xsum128, out0, out1, 5); return; }
    if (mpairs == 6)      { tripi_pq2_0_usmmla_2rows_T(w0, w1, nb, xq, xd, xsum128, out0, out1, 6); return; }
    tripi_pq2_0_usmmla_2rows_T(w0, w1, nb, xq, xd, xsum128, out0, out1, 7);
}

static inline void tripi_q2_0_usmmla_2rows_m16(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int nb, int mc,
    const int8_t * restrict xq, const float * restrict xd, const int32_t * restrict xsum,
    float out0[16], float out1[16]
) {
    const int mpairs = (mc + 1) / 2;
    const uint8x16_t m3 = vdupq_n_u8(0x03);
    float32x4_t vf[8];
    for (int mp = 0; mp < mpairs; mp++) vf[mp] = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; b++) {
        for (int g = 0; g < 4; g++) {
            const size_t off = ((size_t)b * 4 + g) * 18;
            const uint8_t *wb0 = w0 + off, *wb1 = w1 + off;
            __builtin_prefetch(wb0 + 72, 0, 1); __builtin_prefetch(wb1 + 72, 0, 1);
            uint16_t hd0, hd1; memcpy(&hd0, wb0, 2); memcpy(&hd1, wb1, 2);
            float32x4_t sw = vcombine_f32(vdup_n_f32(tripi_fp16_to_f32(hd0)), vdup_n_f32(tripi_fp16_to_f32(hd1)));
            uint8x16_t ra = vld1q_u8(wb0 + 2), rb = vld1q_u8(wb1 + 2);
            uint8x16_t a0 = vandq_u8(ra, m3), b0 = vandq_u8(rb, m3);
            uint8x16_t a1 = vandq_u8(vshrq_n_u8(ra, 2), m3), b1 = vandq_u8(vshrq_n_u8(rb, 2), m3);
            uint8x16_t a2 = vandq_u8(vshrq_n_u8(ra, 4), m3), b2 = vandq_u8(vshrq_n_u8(rb, 4), m3);
            uint8x16_t a3 = vshrq_n_u8(ra, 6),               b3 = vshrq_n_u8(rb, 6);
            uint8x16_t t0 = vcombine_u8(vget_low_u8(a0),  vget_low_u8(b0));
            uint8x16_t t1 = vcombine_u8(vget_high_u8(a0), vget_high_u8(b0));
            uint8x16_t t2 = vcombine_u8(vget_low_u8(a1),  vget_low_u8(b1));
            uint8x16_t t3 = vcombine_u8(vget_high_u8(a1), vget_high_u8(b1));
            uint8x16_t t4 = vcombine_u8(vget_low_u8(a2),  vget_low_u8(b2));
            uint8x16_t t5 = vcombine_u8(vget_high_u8(a2), vget_high_u8(b2));
            uint8x16_t t6 = vcombine_u8(vget_low_u8(a3),  vget_low_u8(b3));
            uint8x16_t t7 = vcombine_u8(vget_high_u8(a3), vget_high_u8(b3));
            for (int mp = 0; mp < mpairs; mp++) {
                const int8_t *xp = xq + ((size_t)mp * nb + b) * 512 + g * 128;
                int32x4_t dp = vusmmlaq_s32(vdupq_n_s32(0), t0, vld1q_s8(xp +   0));
                dp = vusmmlaq_s32(dp, t1, vld1q_s8(xp +  16));
                dp = vusmmlaq_s32(dp, t2, vld1q_s8(xp +  32));
                dp = vusmmlaq_s32(dp, t3, vld1q_s8(xp +  48));
                dp = vusmmlaq_s32(dp, t4, vld1q_s8(xp +  64));
                dp = vusmmlaq_s32(dp, t5, vld1q_s8(xp +  80));
                dp = vusmmlaq_s32(dp, t6, vld1q_s8(xp +  96));
                dp = vusmmlaq_s32(dp, t7, vld1q_s8(xp + 112));
                dp = vsubq_s32(dp, vld1q_s32(xsum + ((size_t)mp * nb + b) * 16 + g * 4));
                vf[mp] = vfmaq_f32(vf[mp], vcvtq_f32_s32(dp), vmulq_f32(vld1q_f32(xd + ((size_t)mp * nb + b) * 4), sw));
            }
        }
    }
    for (int mp = 0; mp < mpairs; mp++) {
        float tmp[4]; vst1q_f32(tmp, vf[mp]);
        out0[mp * 2 + 0] = tmp[0]; out0[mp * 2 + 1] = tmp[1];
        out1[mp * 2 + 0] = tmp[2]; out1[mp * 2 + 1] = tmp[3];
    }
}

static inline void tripi_pq2_0_smmla_2rows_m16(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int nb, int mc,
    const int8_t * restrict xq, const float * restrict xd, float out0[16], float out1[16]
) {
    const int mpairs = (mc + 1) / 2;
    float32x4_t vf[8];
    for (int mp = 0; mp < mpairs; mp++) vf[mp] = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; b++) {
        for (int h = 0; h < 2; h++) {
            const size_t off = ((size_t)b * 2 + h) * 34;
            const uint8_t *wb0 = w0 + off, *wb1 = w1 + off;
            __builtin_prefetch(wb0 + 136, 0, 1); __builtin_prefetch(wb1 + 136, 0, 1);
            uint16_t hd0, hd1; memcpy(&hd0, wb0, 2); memcpy(&hd1, wb1, 2);
            float32x2_t d01 = vset_lane_f32(tripi_fp16_to_f32(hd1), vdup_n_f32(tripi_fp16_to_f32(hd0)), 1);
            float32x4_t sw = vcombine_f32(d01, d01);
            int8x16_t a0[4], a1[4], b0[4], b1[4];
            tripi_unpack64_2bit_ternary(wb0 + 2,  a0); tripi_unpack64_2bit_ternary(wb0 + 18, a1);
            tripi_unpack64_2bit_ternary(wb1 + 2,  b0); tripi_unpack64_2bit_ternary(wb1 + 18, b1);
            int8x16_t t[16];
            for (int k = 0; k < 4; k++) {
                t[k * 2 + 0]     = vcombine_s8(vget_low_s8(a0[k]),  vget_low_s8(b0[k]));
                t[k * 2 + 1]     = vcombine_s8(vget_high_s8(a0[k]), vget_high_s8(b0[k]));
                t[8 + k * 2 + 0] = vcombine_s8(vget_low_s8(a1[k]),  vget_low_s8(b1[k]));
                t[8 + k * 2 + 1] = vcombine_s8(vget_high_s8(a1[k]), vget_high_s8(b1[k]));
            }
            for (int mp = 0; mp < mpairs; mp++) {
                const int8_t *xp = xq + ((size_t)mp * nb + b) * 512 + h * 256;
                int32x4_t dp = vdupq_n_s32(0);
                for (int k = 0; k < 16; k++) dp = vmmlaq_s32(dp, vld1q_s8(xp + k * 16), t[k]);
                vf[mp] = vfmaq_f32(vf[mp], vcvtq_f32_s32(dp), vmulq_f32(vld1q_f32(xd + ((size_t)mp * nb + b) * 4), sw));
            }
        }
    }
    tripi_iq_smmla_store_m16(vf, mpairs, 1.0f, out0, out1);
}

static inline void tripi_q2_0_smmla_2rows_m16(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int nb, int mc,
    const int8_t * restrict xq, const float * restrict xd, float out0[16], float out1[16]
) {
    const int mpairs = (mc + 1) / 2;
    float32x4_t vf[8];
    for (int mp = 0; mp < mpairs; mp++) vf[mp] = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; b++) {
        for (int g = 0; g < 4; g++) {
            const size_t off = ((size_t)b * 4 + g) * 18;
            const uint8_t *wb0 = w0 + off, *wb1 = w1 + off;
            __builtin_prefetch(wb0 + 72, 0, 1); __builtin_prefetch(wb1 + 72, 0, 1);
            uint16_t hd0, hd1; memcpy(&hd0, wb0, 2); memcpy(&hd1, wb1, 2);
            float32x2_t d01 = vset_lane_f32(tripi_fp16_to_f32(hd1), vdup_n_f32(tripi_fp16_to_f32(hd0)), 1);
            float32x4_t sw = vcombine_f32(d01, d01);
            int8x16_t a[4], bb[4];
            tripi_unpack64_2bit_ternary(wb0 + 2, a);
            tripi_unpack64_2bit_ternary(wb1 + 2, bb);
            int8x16_t t[8];
            for (int k = 0; k < 4; k++) {
                t[k * 2 + 0] = vcombine_s8(vget_low_s8(a[k]),  vget_low_s8(bb[k]));
                t[k * 2 + 1] = vcombine_s8(vget_high_s8(a[k]), vget_high_s8(bb[k]));
            }
            for (int mp = 0; mp < mpairs; mp++) {
                const int8_t *xp = xq + ((size_t)mp * nb + b) * 512 + g * 128;
                int32x4_t dp = vdupq_n_s32(0);
                for (int k = 0; k < 8; k++) dp = vmmlaq_s32(dp, vld1q_s8(xp + k * 16), t[k]);
                vf[mp] = vfmaq_f32(vf[mp], vcvtq_f32_s32(dp), vmulq_f32(vld1q_f32(xd + ((size_t)mp * nb + b) * 4), sw));
            }
        }
    }
    tripi_iq_smmla_store_m16(vf, mpairs, 1.0f, out0, out1);
}

static inline void tripi_q4_0_smmla_2rows_m16(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int nb, int mc,
    const int8_t * restrict xq, const float * restrict xd, float out0[16], float out1[16]
) {
    const int mpairs = (mc + 1) / 2;
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const int8x16_t  v8   = vdupq_n_s8(8);
    float32x4_t vf[8];
    for (int mp = 0; mp < mpairs; mp++) vf[mp] = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; b++) {
        for (int g = 0; g < 8; g++) {
            const size_t off = ((size_t)b * 8 + g) * 18;
            const uint8_t *wb0 = w0 + off, *wb1 = w1 + off;
            __builtin_prefetch(wb0 + 72, 0, 1); __builtin_prefetch(wb1 + 72, 0, 1);
            uint16_t hd0, hd1; memcpy(&hd0, wb0, 2); memcpy(&hd1, wb1, 2);
            float32x2_t d01 = vset_lane_f32(tripi_fp16_to_f32(hd1), vdup_n_f32(tripi_fp16_to_f32(hd0)), 1);
            float32x4_t sw = vcombine_f32(d01, d01);
            uint8x16_t qa = vld1q_u8(wb0 + 2), qb = vld1q_u8(wb1 + 2);
            int8x16_t a0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qa, mask)), v8);
            int8x16_t a1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qa, 4)),  v8);
            int8x16_t b0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qb, mask)), v8);
            int8x16_t b1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qb, 4)),  v8);
            int8x16_t u0 = vcombine_s8(vget_low_s8(a0),  vget_low_s8(b0));
            int8x16_t u1 = vcombine_s8(vget_high_s8(a0), vget_high_s8(b0));
            int8x16_t u2 = vcombine_s8(vget_low_s8(a1),  vget_low_s8(b1));
            int8x16_t u3 = vcombine_s8(vget_high_s8(a1), vget_high_s8(b1));
            for (int mp = 0; mp < mpairs; mp++) {
                const int8_t *xp = xq + ((size_t)mp * nb + b) * 512 + g * 64;
                int32x4_t dp = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(
                    vdupq_n_s32(0), vld1q_s8(xp), u0), vld1q_s8(xp + 16), u1), vld1q_s8(xp + 32), u2), vld1q_s8(xp + 48), u3);
                vf[mp] = vfmaq_f32(vf[mp], vcvtq_f32_s32(dp), vmulq_f32(vld1q_f32(xd + ((size_t)mp * nb + b) * 4), sw));
            }
        }
    }
    tripi_iq_smmla_store_m16(vf, mpairs, 1.0f, out0, out1);
}

// Fast NEON in-place Normalized Sylvester Walsh-Hadamard Transform (block_size = power of 2, e.g. 1024)
static inline void tripi_fwht_f32_inplace(float * restrict x, int len, int block_size) {
    if (block_size <= 1) return;
    const float inv_s = 1.0f / sqrtf((float)block_size);
    const float32x4_t vinv = vdupq_n_f32(inv_s);
    for (int base = 0; base < len; base += block_size) {
        float *xb = x + base;
        // Stage 1 (h=1) & Stage 2 (h=2)
        for (int i = 0; i < block_size; i += 4) {
            float a = xb[i + 0], b = xb[i + 1], c = xb[i + 2], d = xb[i + 3];
            float t0 = a + b, t1 = a - b, t2 = c + d, t3 = c - d;
            xb[i + 0] = t0 + t2; xb[i + 1] = t1 + t3;
            xb[i + 2] = t0 - t2; xb[i + 3] = t1 - t3;
        }
        // Stages h = 4 .. block_size/2 (pure NEON float32x4 butterflies!)
        for (int h = 4; h < block_size; h <<= 1) {
            const int step = h << 1;
            for (int i = 0; i < block_size; i += step) {
                float *p0 = xb + i, *p1 = xb + i + h;
                for (int j = 0; j < h; j += 4) {
                    float32x4_t u = vld1q_f32(p0 + j);
                    float32x4_t v = vld1q_f32(p1 + j);
                    vst1q_f32(p0 + j, vaddq_f32(u, v));
                    vst1q_f32(p1 + j, vsubq_f32(u, v));
                }
            }
        }
        for (int i = 0; i < block_size; i += 4) {
            vst1q_f32(xb + i, vmulq_f32(vld1q_f32(xb + i), vinv));
        }
    }
}

static inline void tripi_iq_smmla_2rows_dispatch(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int fmt, int nb, int mc,
    const int8_t * restrict xq, const float * restrict xd, float out0[16], float out1[16]
) {
    if (fmt == TRIPI_GGML_IQ3_S)        tripi_iq3s_smmla_2rows_m16(w0, w1, nb, mc, xq, xd, out0, out1);
    else if (fmt == TRIPI_GGML_IQ3_XXS) tripi_iq3xxs_smmla_2rows_m16(w0, w1, nb, mc, xq, xd, out0, out1);
    else if (fmt == TRIPI_GGML_IQ2_XXS) tripi_iq2xxs_smmla_2rows_m16(w0, w1, nb, mc, xq, xd, out0, out1);
    else if (fmt == TRIPI_GGML_IQ2_S)   tripi_iq2s_smmla_2rows_m16(w0, w1, nb, mc, xq, xd, out0, out1);
    else if (fmt == TRIPI_GGML_IQ2_XS)  tripi_iq2xs_smmla_2rows_m16(w0, w1, nb, mc, xq, xd, out0, out1);
    else if (fmt == TRIPI_GGML_IQ1_M)   tripi_iq1m_smmla_2rows_m16(w0, w1, nb, mc, xq, xd, out0, out1);
    else if (fmt == TRIPI_GGML_IQ4_XS)  tripi_iq4xs_smmla_2rows_m16(w0, w1, nb, mc, xq, xd, out0, out1);
    else if (fmt == TRIPI_GGML_Q3_K)    tripi_q3k_smmla_2rows_m16(w0, w1, nb, mc, xq, xd, out0, out1);
    else if (fmt == TRIPI_GGML_PQ2_0)   tripi_pq2_0_smmla_2rows_m16(w0, w1, nb, mc, xq, xd, out0, out1);
    else if (fmt == TRIPI_GGML_Q2_0)    tripi_q2_0_smmla_2rows_m16(w0, w1, nb, mc, xq, xd, out0, out1);
    else if (fmt == TRIPI_GGML_Q4_0)    tripi_q4_0_smmla_2rows_m16(w0, w1, nb, mc, xq, xd, out0, out1);
    else                                tripi_q6k_smmla_2rows_m16(w0, w1, nb, mc, xq, xd, out0, out1);
}

// Zero-copy on-the-fly ARMv9.2 SMMLA (vmmlaq_s32) 2-row x M<=8 IQ4_NL (32-weight Q8_0 blocks)!
static inline void tripi_pack_q80_smmla_m8(
    const TriPiQ80Block * restrict x_base, int x_stride_nb, int nb32, int mc,
    int8_t * restrict xq_out, float * restrict xs_out
) {
    const int mpairs = (mc + 1) / 2;
    const int8x8_t zero8 = vdup_n_s8(0);
    for (int mp = 0; mp < mpairs; mp++) {
        const int m0 = mp * 2, m1 = m0 + 1;
        for (int b = 0; b < nb32; b++) {
            const TriPiQ80Block *b0 = &x_base[m0 * x_stride_nb + b];
            const TriPiQ80Block *b1 = (m1 < mc) ? &x_base[m1 * x_stride_nb + b] : NULL;
            float *xs = xs_out + ((size_t)mp * nb32 + b) * 4;
            xs[0] = b0->d; xs[1] = b0->d;
            xs[2] = b1 ? b1->d : 0.0f; xs[3] = xs[2];
            int8_t *dst = xq_out + ((size_t)mp * nb32 + b) * 64;
            int8x16_t a0 = vld1q_s8(b0->qs), a1 = vld1q_s8(b0->qs + 16);
            if (b1) {
                int8x16_t e0 = vld1q_s8(b1->qs), e1 = vld1q_s8(b1->qs + 16);
                vst1q_s8(dst +  0, vcombine_s8(vget_low_s8(a0),  vget_low_s8(e0)));
                vst1q_s8(dst + 16, vcombine_s8(vget_high_s8(a0), vget_high_s8(e0)));
                vst1q_s8(dst + 32, vcombine_s8(vget_low_s8(a1),  vget_low_s8(e1)));
                vst1q_s8(dst + 48, vcombine_s8(vget_high_s8(a1), vget_high_s8(e1)));
            } else {
                vst1q_s8(dst +  0, vcombine_s8(vget_low_s8(a0),  zero8));
                vst1q_s8(dst + 16, vcombine_s8(vget_high_s8(a0), zero8));
                vst1q_s8(dst + 32, vcombine_s8(vget_low_s8(a1),  zero8));
                vst1q_s8(dst + 48, vcombine_s8(vget_high_s8(a1), zero8));
            }
        }
    }
}

static inline __attribute__((always_inline)) void tripi_iq4nl_smmla_2rows_T(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int nb32,
    const int8_t * restrict xq, const float * restrict xs, float out0[16], float out1[16],
    const int MPAIRS
) {
    const int8x16_t lut = vld1q_s8(TRIPI_IQ4NL_LUT);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float32x4_t vf0 = vdupq_n_f32(0), vf1 = vdupq_n_f32(0), vf2 = vdupq_n_f32(0), vf3 = vdupq_n_f32(0);
    float32x4_t vf4 = vdupq_n_f32(0), vf5 = vdupq_n_f32(0), vf6 = vdupq_n_f32(0), vf7 = vdupq_n_f32(0);
    for (int b = 0; b < nb32; b++) {
        const uint8_t *wb0 = w0 + (size_t)b * 18;
        const uint8_t *wb1 = w1 + (size_t)b * 18;
        __builtin_prefetch(wb0 + 72, 0, 1);
        __builtin_prefetch(wb1 + 72, 0, 1);
        uint16_t hd0, hd1; memcpy(&hd0, wb0, 2); memcpy(&hd1, wb1, 2);
        float32x2_t d01 = vset_lane_f32(tripi_fp16_to_f32(hd1), vdup_n_f32(tripi_fp16_to_f32(hd0)), 1);
        float32x4_t sw = vcombine_f32(d01, d01);
        uint8x16_t qa = vld1q_u8(wb0 + 2), qb = vld1q_u8(wb1 + 2);
        int8x16_t a0 = vqtbl1q_s8(lut, vandq_u8(qa, mask)), a1 = vqtbl1q_s8(lut, vshrq_n_u8(qa, 4));
        int8x16_t b0 = vqtbl1q_s8(lut, vandq_u8(qb, mask)), b1 = vqtbl1q_s8(lut, vshrq_n_u8(qb, 4));
        int8x16_t u0 = vcombine_s8(vget_low_s8(a0),  vget_low_s8(b0));
        int8x16_t u1 = vcombine_s8(vget_high_s8(a0), vget_high_s8(b0));
        int8x16_t u2 = vcombine_s8(vget_low_s8(a1),  vget_low_s8(b1));
        int8x16_t u3 = vcombine_s8(vget_high_s8(a1), vget_high_s8(b1));
        #define IQ4_MP_STEP(MP, VF) do { \
            const int8_t *xp_ = xq + ((size_t)(MP) * nb32 + b) * 64; \
            int32x4_t dp_ = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32( \
                vdupq_n_s32(0), vld1q_s8(xp_), u0), vld1q_s8(xp_ + 16), u1), vld1q_s8(xp_ + 32), u2), vld1q_s8(xp_ + 48), u3); \
            float32x4_t sc_ = vmulq_f32(vld1q_f32(xs + ((size_t)(MP) * nb32 + b) * 4), sw); \
            (VF) = vfmaq_f32((VF), vcvtq_f32_s32(dp_), sc_); \
        } while (0)
        IQ4_MP_STEP(0, vf0);
        if (MPAIRS >= 2) IQ4_MP_STEP(1, vf1);
        if (MPAIRS >= 3) IQ4_MP_STEP(2, vf2);
        if (MPAIRS >= 4) IQ4_MP_STEP(3, vf3);
        if (MPAIRS >= 5) IQ4_MP_STEP(4, vf4);
        if (MPAIRS >= 6) IQ4_MP_STEP(5, vf5);
        if (MPAIRS >= 7) IQ4_MP_STEP(6, vf6);
        if (MPAIRS >= 8) IQ4_MP_STEP(7, vf7);
        #undef IQ4_MP_STEP
    }
    float tmp[4];
    #define IQ4_ST(MP, VF) do { vst1q_f32(tmp, (VF)); out0[(MP)*2]=tmp[0]; out1[(MP)*2]=tmp[1]; out0[(MP)*2+1]=tmp[2]; out1[(MP)*2+1]=tmp[3]; } while (0)
    IQ4_ST(0, vf0);
    if (MPAIRS >= 2) IQ4_ST(1, vf1);
    if (MPAIRS >= 3) IQ4_ST(2, vf2);
    if (MPAIRS >= 4) IQ4_ST(3, vf3);
    if (MPAIRS >= 5) IQ4_ST(4, vf4);
    if (MPAIRS >= 6) IQ4_ST(5, vf5);
    if (MPAIRS >= 7) IQ4_ST(6, vf6);
    if (MPAIRS >= 8) IQ4_ST(7, vf7);
    #undef IQ4_ST
}

static __attribute__((noinline)) void tripi_iq4nl_smmla_mp1(const uint8_t *w0, const uint8_t *w1, int nb32, const int8_t *xq, const float *xs, float o0[16], float o1[16]) { tripi_iq4nl_smmla_2rows_T(w0, w1, nb32, xq, xs, o0, o1, 1); }
static __attribute__((noinline)) void tripi_iq4nl_smmla_mp2(const uint8_t *w0, const uint8_t *w1, int nb32, const int8_t *xq, const float *xs, float o0[16], float o1[16]) { tripi_iq4nl_smmla_2rows_T(w0, w1, nb32, xq, xs, o0, o1, 2); }
static __attribute__((noinline)) void tripi_iq4nl_smmla_mp3(const uint8_t *w0, const uint8_t *w1, int nb32, const int8_t *xq, const float *xs, float o0[16], float o1[16]) { tripi_iq4nl_smmla_2rows_T(w0, w1, nb32, xq, xs, o0, o1, 3); }
static __attribute__((noinline)) void tripi_iq4nl_smmla_mp4(const uint8_t *w0, const uint8_t *w1, int nb32, const int8_t *xq, const float *xs, float o0[16], float o1[16]) { tripi_iq4nl_smmla_2rows_T(w0, w1, nb32, xq, xs, o0, o1, 4); }
static __attribute__((noinline)) void tripi_iq4nl_smmla_mp8(const uint8_t *w0, const uint8_t *w1, int nb32, const int8_t *xq, const float *xs, float o0[16], float o1[16]) { tripi_iq4nl_smmla_2rows_T(w0, w1, nb32, xq, xs, o0, o1, 8); }

static inline void tripi_iq4nl_smmla_2rows_m16(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int nb32, int mc,
    const int8_t * restrict xq, const float * restrict xs, float out0[16], float out1[16]
) {
    const int mp = (mc + 1) / 2;
    if (mp == 8) { tripi_iq4nl_smmla_mp8(w0, w1, nb32, xq, xs, out0, out1); return; }
    if (mp == 4) { tripi_iq4nl_smmla_mp4(w0, w1, nb32, xq, xs, out0, out1); return; }
    if (mp == 2) { tripi_iq4nl_smmla_mp2(w0, w1, nb32, xq, xs, out0, out1); return; }
    if (mp == 1) { tripi_iq4nl_smmla_mp1(w0, w1, nb32, xq, xs, out0, out1); return; }
    if (mp == 3) { tripi_iq4nl_smmla_mp3(w0, w1, nb32, xq, xs, out0, out1); return; }
    if (mp == 5) { tripi_iq4nl_smmla_2rows_T(w0, w1, nb32, xq, xs, out0, out1, 5); return; }
    if (mp == 6) { tripi_iq4nl_smmla_2rows_T(w0, w1, nb32, xq, xs, out0, out1, 6); return; }
    tripi_iq4nl_smmla_2rows_T(w0, w1, nb32, xq, xs, out0, out1, 7);
}
#undef TRIPI_IQ_SMMLA_STEP32
#undef TRIPI_IQ_SMMLA_STEP16

// ============================================================================
// MXFP4 (39, 17 B / 32 weights) x Q8_0: 1-row, 4-row, and M=8 SDOT kernels
// ============================================================================
static inline float tripi_dot_mxfp4_q80_1row(const uint8_t * restrict w, const TriPiQ80Block * restrict x, int nb) {
    const int8x16_t lut = vld1q_s8(TRIPI_KVALUES_MXFP4);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float sumf = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb = w + (size_t)b * 17u;
        const float wd = tripi_e8m0_to_fp32_half(wb[0]);
        uint8x16_t q = vld1q_u8(wb + 1);
        int8x16_t wlo = vqtbl1q_s8(lut, vandq_u8(q, mask));
        int8x16_t whi = vqtbl1q_s8(lut, vshrq_n_u8(q, 4));
        int32x4_t acc = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wlo, vld1q_s8(x[b].qs)),
                                  whi, vld1q_s8(x[b].qs + 16));
        sumf += wd * x[b].d * (float)vaddvq_s32(acc);
    }
    return sumf;
}

static inline void tripi_dot_mxfp4_q80_4rows(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    const uint8_t * restrict w2, const uint8_t * restrict w3,
    const TriPiQ80Block * restrict x, int nb, float out[4]
) {
    const int8x16_t lut = vld1q_s8(TRIPI_KVALUES_MXFP4);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int b = 0; b < nb; b++) {
        const size_t off = (size_t)b * 17u;
        const uint8_t *wb0 = w0 + off, *wb1 = w1 + off, *wb2 = w2 + off, *wb3 = w3 + off;
        __builtin_prefetch(wb0 + 68, 0, 1); __builtin_prefetch(wb1 + 68, 0, 1);
        __builtin_prefetch(wb2 + 68, 0, 1); __builtin_prefetch(wb3 + 68, 0, 1);
        int8x16_t xa = vld1q_s8(x[b].qs);
        int8x16_t xb = vld1q_s8(x[b].qs + 16);
        const float dx = x[b].d;
        #define MX4_ONE(WB, S) do { \
            uint8x16_t q_ = vld1q_u8((WB) + 1); \
            int32x4_t a_ = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(q_, mask)), xa), \
                                     vqtbl1q_s8(lut, vshrq_n_u8(q_, 4)), xb); \
            (S) += dx * tripi_e8m0_to_fp32_half((WB)[0]) * (float)vaddvq_s32(a_); \
        } while (0)
        MX4_ONE(wb0, s0); MX4_ONE(wb1, s1); MX4_ONE(wb2, s2); MX4_ONE(wb3, s3);
        #undef MX4_ONE
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

static inline void tripi_gemm_mxfp4_m8(
    const uint8_t * restrict w_row, const TriPiQ80Block * restrict x_base,
    int x_stride_nb, int nb, int m_cur, float out_m[8]
) {
    const int8x16_t lut = vld1q_s8(TRIPI_KVALUES_MXFP4);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float sm[8] = {0,0,0,0,0,0,0,0};
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb = w_row + (size_t)b * 17u;
        __builtin_prefetch(wb + 68, 0, 1);
        const float wd = tripi_e8m0_to_fp32_half(wb[0]);
        uint8x16_t q = vld1q_u8(wb + 1);
        int8x16_t lo = vqtbl1q_s8(lut, vandq_u8(q, mask));
        int8x16_t hi = vqtbl1q_s8(lut, vshrq_n_u8(q, 4));
        for (int t = 0; t < m_cur; t++) {
            const TriPiQ80Block *xt = &x_base[t * x_stride_nb + b];
            int32x4_t p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(xt->qs)), hi, vld1q_s8(xt->qs + 16));
            sm[t] += xt->d * wd * (float)vaddvq_s32(p);
        }
    }
    for (int t = 0; t < m_cur; t++) out_m[t] = sm[t];
}

// ============================================================================
// Q5_0 (6, 22 B / 32 weights) x Q8_0: 1-row, 4-row, and M=8 SDOT kernels
// ============================================================================
static inline void tripi_q5_0_unpack32(const uint8_t * restrict wb, int8x16_t *wlo, int8x16_t *whi) {
    static const uint8_t bitmask[16] = { 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128 };
    const uint8x16_t bm = vld1q_u8(bitmask);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const uint8x16_t b16 = vdupq_n_u8(0x10);
    const int8x16_t s16 = vdupq_n_s8(16);
    uint8x16_t q = vld1q_u8(wb + 6);
    // qh[0..3]: byte 0 -> bits 0..7, byte 1 -> bits 8..15, byte 2 -> bits 16..23, byte 3 -> bits 24..31
    uint8x16_t h0 = vcombine_u8(vdup_n_u8(wb[2]), vdup_n_u8(wb[3]));
    uint8x16_t h1 = vcombine_u8(vdup_n_u8(wb[4]), vdup_n_u8(wb[5]));
    uint8x16_t hb0 = vandq_u8(vtstq_u8(h0, bm), b16);
    uint8x16_t hb1 = vandq_u8(vtstq_u8(h1, bm), b16);
    *wlo = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q, mask), hb0)), s16);
    *whi = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q, 4),  hb1)), s16);
}

static inline float tripi_dot_q5_0_q80_1row(const uint8_t * restrict w, const TriPiQ80Block * restrict x, int nb) {
    float sumf = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb = w + (size_t)b * 22u;
        uint16_t hd; memcpy(&hd, wb, 2);
        int8x16_t wlo, whi;
        tripi_q5_0_unpack32(wb, &wlo, &whi);
        int32x4_t acc = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wlo, vld1q_s8(x[b].qs)),
                                  whi, vld1q_s8(x[b].qs + 16));
        sumf += tripi_fp16_to_f32(hd) * x[b].d * (float)vaddvq_s32(acc);
    }
    return sumf;
}

static inline void tripi_dot_q5_0_q80_4rows(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    const uint8_t * restrict w2, const uint8_t * restrict w3,
    const TriPiQ80Block * restrict x, int nb, float out[4]
) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int b = 0; b < nb; b++) {
        const size_t off = (size_t)b * 22u;
        const uint8_t *wb0 = w0 + off, *wb1 = w1 + off, *wb2 = w2 + off, *wb3 = w3 + off;
        int8x16_t xa = vld1q_s8(x[b].qs), xb = vld1q_s8(x[b].qs + 16);
        const float dx = x[b].d;
        #define Q50_ONE(WB, S) do { \
            uint16_t hd_; memcpy(&hd_, (WB), 2); \
            int8x16_t wl_, wh_; tripi_q5_0_unpack32((WB), &wl_, &wh_); \
            int32x4_t a_ = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wl_, xa), wh_, xb); \
            (S) += dx * tripi_fp16_to_f32(hd_) * (float)vaddvq_s32(a_); \
        } while (0)
        Q50_ONE(wb0, s0); Q50_ONE(wb1, s1); Q50_ONE(wb2, s2); Q50_ONE(wb3, s3);
        #undef Q50_ONE
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

static inline void tripi_gemm_q5_0_m8(
    const uint8_t * restrict w_row, const TriPiQ80Block * restrict x_base,
    int x_stride_nb, int nb, int m_cur, float out_m[8]
) {
    float sm[8] = {0,0,0,0,0,0,0,0};
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb = w_row + (size_t)b * 22u;
        uint16_t hd; memcpy(&hd, wb, 2);
        const float wd = tripi_fp16_to_f32(hd);
        int8x16_t lo, hi;
        tripi_q5_0_unpack32(wb, &lo, &hi);
        for (int t = 0; t < m_cur; t++) {
            const TriPiQ80Block *xt = &x_base[t * x_stride_nb + b];
            int32x4_t p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(xt->qs)), hi, vld1q_s8(xt->qs + 16));
            sm[t] += xt->d * wd * (float)vaddvq_s32(p);
        }
    }
    for (int t = 0; t < m_cur; t++) out_m[t] = sm[t];
}

// ============================================================================
// Q4_0 (2) & Q2_0 (42) x Q8_0 kernels: exact for any K%32==0 / K%64==0 (e.g. FF=640!)
// ============================================================================
static inline float tripi_dot_q4_0_q80_1row(const uint8_t * restrict w, const TriPiQ80Block * restrict x, int nb) {
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const int8x16_t s8 = vdupq_n_s8(8);
    float sumf = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb = w + (size_t)b * 18u;
        uint16_t hd; memcpy(&hd, wb, 2);
        uint8x16_t q = vld1q_u8(wb + 2);
        int8x16_t wlo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, mask)), s8);
        int8x16_t whi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), s8);
        int32x4_t acc = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wlo, vld1q_s8(x[b].qs)), whi, vld1q_s8(x[b].qs + 16));
        sumf += tripi_fp16_to_f32(hd) * x[b].d * (float)vaddvq_s32(acc);
    }
    return sumf;
}

static inline void tripi_dot_q4_0_q80_4rows(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    const uint8_t * restrict w2, const uint8_t * restrict w3,
    const TriPiQ80Block * restrict x, int nb, float out[4]
) {
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const int8x16_t s8 = vdupq_n_s8(8);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int b = 0; b < nb; b++) {
        const size_t off = (size_t)b * 18u;
        const uint8_t *wb0 = w0 + off, *wb1 = w1 + off, *wb2 = w2 + off, *wb3 = w3 + off;
        int8x16_t xa = vld1q_s8(x[b].qs), xb = vld1q_s8(x[b].qs + 16);
        const float dx = x[b].d;
        #define Q40_Q80_ONE(WB, S) do { \
            uint16_t hd_; memcpy(&hd_, (WB), 2); \
            uint8x16_t q_ = vld1q_u8((WB) + 2); \
            int8x16_t wl_ = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q_, mask)), s8); \
            int8x16_t wh_ = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q_, 4)), s8); \
            int32x4_t a_ = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wl_, xa), wh_, xb); \
            (S) += dx * tripi_fp16_to_f32(hd_) * (float)vaddvq_s32(a_); \
        } while (0)
        Q40_Q80_ONE(wb0, s0); Q40_Q80_ONE(wb1, s1); Q40_Q80_ONE(wb2, s2); Q40_Q80_ONE(wb3, s3);
        #undef Q40_Q80_ONE
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

static inline void tripi_gemm_q4_0_q80_m8(
    const uint8_t * restrict w_row, const TriPiQ80Block * restrict x_base,
    int x_stride_nb, int nb, int m_cur, float out_m[8]
) {
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const int8x16_t s8 = vdupq_n_s8(8);
    float sm[8] = {0,0,0,0,0,0,0,0};
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb = w_row + (size_t)b * 18u;
        uint16_t hd; memcpy(&hd, wb, 2);
        const float wd = tripi_fp16_to_f32(hd);
        uint8x16_t q = vld1q_u8(wb + 2);
        int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, mask)), s8);
        int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), s8);
        for (int t = 0; t < m_cur; t++) {
            const TriPiQ80Block *xt = &x_base[t * x_stride_nb + b];
            int32x4_t p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(xt->qs)), hi, vld1q_s8(xt->qs + 16));
            sm[t] += xt->d * wd * (float)vaddvq_s32(p);
        }
    }
    for (int t = 0; t < m_cur; t++) out_m[t] = sm[t];
}

// Q2_0 (64 elems = 18 B) x 2 Q8_0 blocks (32 elems each): works for any K % 64 == 0!
static inline float tripi_dot_q2_0_q80_1row(const uint8_t * restrict w, const TriPiQ80Block * restrict x, int nb64) {
    const uint8x8_t m3 = vdup_n_u8(0x03);
    const int8x8_t one = vdup_n_s8(1);
    float sumf = 0.0f;
    for (int b = 0; b < nb64; b++) {
        const uint8_t *wb = w + (size_t)b * 18u;
        uint16_t hd; memcpy(&hd, wb, 2);
        const float wd = tripi_fp16_to_f32(hd);
        // Half 0 (elems 0..31 -> qs[0..7]) vs x[2*b]
        uint8x8_t r0 = vld1_u8(wb + 2);
        int8x8x4_t x0 = vld4_s8(x[2 * b].qs);
        int32x2_t a0 = vdot_s32(vdup_n_s32(0), vsub_s8(vreinterpret_s8_u8(vand_u8(r0, m3)), one), x0.val[0]);
        a0 = vdot_s32(a0, vsub_s8(vreinterpret_s8_u8(vand_u8(vshr_n_u8(r0, 2), m3)), one), x0.val[1]);
        a0 = vdot_s32(a0, vsub_s8(vreinterpret_s8_u8(vand_u8(vshr_n_u8(r0, 4), m3)), one), x0.val[2]);
        a0 = vdot_s32(a0, vsub_s8(vreinterpret_s8_u8(vshr_n_u8(r0, 6)), one), x0.val[3]);
        // Half 1 (elems 32..63 -> qs[8..15]) vs x[2*b + 1]
        uint8x8_t r1 = vld1_u8(wb + 10);
        int8x8x4_t x1 = vld4_s8(x[2 * b + 1].qs);
        int32x2_t a1 = vdot_s32(vdup_n_s32(0), vsub_s8(vreinterpret_s8_u8(vand_u8(r1, m3)), one), x1.val[0]);
        a1 = vdot_s32(a1, vsub_s8(vreinterpret_s8_u8(vand_u8(vshr_n_u8(r1, 2), m3)), one), x1.val[1]);
        a1 = vdot_s32(a1, vsub_s8(vreinterpret_s8_u8(vand_u8(vshr_n_u8(r1, 4), m3)), one), x1.val[2]);
        a1 = vdot_s32(a1, vsub_s8(vreinterpret_s8_u8(vshr_n_u8(r1, 6)), one), x1.val[3]);
        sumf += wd * (x[2 * b].d * (float)vaddv_s32(a0) + x[2 * b + 1].d * (float)vaddv_s32(a1));
    }
    return sumf;
}

static inline void tripi_dot_q2_0_q80_4rows(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    const uint8_t * restrict w2, const uint8_t * restrict w3,
    const TriPiQ80Block * restrict x, int nb64, float out[4]
) {
    const uint8x8_t m3 = vdup_n_u8(0x03);
    const int8x8_t one = vdup_n_s8(1);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int b = 0; b < nb64; b++) {
        const size_t off = (size_t)b * 18u;
        const uint8_t *p0 = w0 + off, *p1 = w1 + off, *p2 = w2 + off, *p3 = w3 + off;
        __builtin_prefetch(p0 + 72, 0, 1); __builtin_prefetch(p1 + 72, 0, 1);
        __builtin_prefetch(p2 + 72, 0, 1); __builtin_prefetch(p3 + 72, 0, 1);
        int8x8x4_t x0 = vld4_s8(x[2 * b].qs);
        int8x8x4_t x1 = vld4_s8(x[2 * b + 1].qs);
        const float d0 = x[2 * b].d, d1 = x[2 * b + 1].d;
        #define Q20_Q80_ONE(P, S) do { \
            uint16_t hd_; memcpy(&hd_, (P), 2); \
            uint8x8_t r0_ = vld1_u8((P) + 2), r1_ = vld1_u8((P) + 10); \
            int32x2_t a0_ = vdot_s32(vdup_n_s32(0), vsub_s8(vreinterpret_s8_u8(vand_u8(r0_, m3)), one), x0.val[0]); \
            a0_ = vdot_s32(a0_, vsub_s8(vreinterpret_s8_u8(vand_u8(vshr_n_u8(r0_, 2), m3)), one), x0.val[1]); \
            a0_ = vdot_s32(a0_, vsub_s8(vreinterpret_s8_u8(vand_u8(vshr_n_u8(r0_, 4), m3)), one), x0.val[2]); \
            a0_ = vdot_s32(a0_, vsub_s8(vreinterpret_s8_u8(vshr_n_u8(r0_, 6)), one), x0.val[3]); \
            int32x2_t a1_ = vdot_s32(vdup_n_s32(0), vsub_s8(vreinterpret_s8_u8(vand_u8(r1_, m3)), one), x1.val[0]); \
            a1_ = vdot_s32(a1_, vsub_s8(vreinterpret_s8_u8(vand_u8(vshr_n_u8(r1_, 2), m3)), one), x1.val[1]); \
            a1_ = vdot_s32(a1_, vsub_s8(vreinterpret_s8_u8(vand_u8(vshr_n_u8(r1_, 4), m3)), one), x1.val[2]); \
            a1_ = vdot_s32(a1_, vsub_s8(vreinterpret_s8_u8(vshr_n_u8(r1_, 6)), one), x1.val[3]); \
            (S) += tripi_fp16_to_f32(hd_) * (d0 * (float)vaddv_s32(a0_) + d1 * (float)vaddv_s32(a1_)); \
        } while (0)
        Q20_Q80_ONE(p0, s0); Q20_Q80_ONE(p1, s1); Q20_Q80_ONE(p2, s2); Q20_Q80_ONE(p3, s3);
        #undef Q20_Q80_ONE
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

static inline void tripi_gemm_q2_0_q80_m8(
    const uint8_t * restrict w_row, const TriPiQ80Block * restrict x_base,
    int x_stride_nb32, int nb64, int m_cur, float out_m[8]
) {
    const uint8x8_t m3 = vdup_n_u8(0x03);
    const int8x8_t one = vdup_n_s8(1);
    float sm[8] = {0,0,0,0,0,0,0,0};
    for (int b = 0; b < nb64; b++) {
        const uint8_t *wb = w_row + (size_t)b * 18u;
        __builtin_prefetch(wb + 72, 0, 1);
        uint16_t hd; memcpy(&hd, wb, 2);
        const float wd = tripi_fp16_to_f32(hd);
        uint8x8_t r0 = vld1_u8(wb + 2), r1 = vld1_u8(wb + 10);
        int8x8_t w00 = vsub_s8(vreinterpret_s8_u8(vand_u8(r0, m3)), one);
        int8x8_t w01 = vsub_s8(vreinterpret_s8_u8(vand_u8(vshr_n_u8(r0, 2), m3)), one);
        int8x8_t w02 = vsub_s8(vreinterpret_s8_u8(vand_u8(vshr_n_u8(r0, 4), m3)), one);
        int8x8_t w03 = vsub_s8(vreinterpret_s8_u8(vshr_n_u8(r0, 6)), one);
        int8x8_t w10 = vsub_s8(vreinterpret_s8_u8(vand_u8(r1, m3)), one);
        int8x8_t w11 = vsub_s8(vreinterpret_s8_u8(vand_u8(vshr_n_u8(r1, 2), m3)), one);
        int8x8_t w12 = vsub_s8(vreinterpret_s8_u8(vand_u8(vshr_n_u8(r1, 4), m3)), one);
        int8x8_t w13 = vsub_s8(vreinterpret_s8_u8(vshr_n_u8(r1, 6)), one);
        for (int t = 0; t < m_cur; t++) {
            const TriPiQ80Block *xa = &x_base[t * x_stride_nb32 + 2 * b];
            const TriPiQ80Block *xb = xa + 1;
            int8x8x4_t x0 = vld4_s8(xa->qs);
            int8x8x4_t x1 = vld4_s8(xb->qs);
            int32x2_t a0 = vdot_s32(vdot_s32(vdot_s32(vdot_s32(vdup_n_s32(0), w00, x0.val[0]), w01, x0.val[1]), w02, x0.val[2]), w03, x0.val[3]);
            int32x2_t a1 = vdot_s32(vdot_s32(vdot_s32(vdot_s32(vdup_n_s32(0), w10, x1.val[0]), w11, x1.val[1]), w12, x1.val[2]), w13, x1.val[3]);
            sm[t] += wd * (xa->d * (float)vaddv_s32(a0) + xb->d * (float)vaddv_s32(a1));
        }
    }
    for (int t = 0; t < m_cur; t++) out_m[t] = sm[t];
}

// ============================================================================
// Q2_K (10, 84 B / 256 weights) x Q8_K: 1-row, 4-row, and M=8 USDOT kernels
// ============================================================================
static inline float tripi_dot_q2k_q8k_1row(const uint8_t * restrict w, const TriPiQ8KBlock * restrict x, int nb) {
    const uint8x16_t m3 = vdupq_n_u8(0x03);
    float sumf = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb = w + (size_t)b * 84u;
        __builtin_prefetch(wb + 168, 0, 1);
        const uint8_t *scales = wb;
        const uint8_t *q = wb + 16;
        uint16_t hd, hm; memcpy(&hd, wb + 80, 2); memcpy(&hm, wb + 82, 2);
        const float d = tripi_fp16_to_f32(hd) * x[b].d;
        const float dmin = tripi_fp16_to_f32(hm) * x[b].d;
        const int8_t *qx = x[b].qs;
        const int16_t *bs = x[b].bsums;
        int32_t sum_d = 0, sum_m = 0;
        int is = 0;
        for (int n = 0; n < 256; n += 128) {
            uint8x16_t q0 = vld1q_u8(q);
            uint8x16_t q1 = vld1q_u8(q + 16);
            for (int j = 0; j < 4; j++) {
                uint8x16_t u0 = vandq_u8(q0, m3);
                uint8x16_t u1 = vandq_u8(q1, m3);
                q0 = vshrq_n_u8(q0, 2);
                q1 = vshrq_n_u8(q1, 2);
                uint8_t sc0 = scales[is];
                int32_t p0 = vaddvq_s32(vusdotq_s32(vdupq_n_s32(0), u0, vld1q_s8(qx + is * 16)));
                sum_d += (int32_t)(sc0 & 0x0Fu) * p0;
                sum_m += (int32_t)(sc0 >> 4) * (int32_t)bs[is];
                is++;
                uint8_t sc1 = scales[is];
                int32_t p1 = vaddvq_s32(vusdotq_s32(vdupq_n_s32(0), u1, vld1q_s8(qx + is * 16)));
                sum_d += (int32_t)(sc1 & 0x0Fu) * p1;
                sum_m += (int32_t)(sc1 >> 4) * (int32_t)bs[is];
                is++;
            }
            q += 32;
        }
        sumf += d * (float)sum_d - dmin * (float)sum_m;
    }
    return sumf;
}

static inline void tripi_dot_q2k_q8k_4rows(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    const uint8_t * restrict w2, const uint8_t * restrict w3,
    const TriPiQ8KBlock * restrict x, int nb, float out[4]
) {
    const uint8x16_t m3 = vdupq_n_u8(0x03);
    const uint8x16_t mf = vdupq_n_u8(0x0F);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int b = 0; b < nb; b++) {
        const size_t off = (size_t)b * 84u;
        const uint8_t *wb0 = w0 + off, *wb1 = w1 + off, *wb2 = w2 + off, *wb3 = w3 + off;
        if (b + 3 < nb) {
            __builtin_prefetch(wb0 + 252, 0, 0); __builtin_prefetch(wb1 + 252, 0, 0);
            __builtin_prefetch(wb2 + 252, 0, 0); __builtin_prefetch(wb3 + 252, 0, 0);
        }
        const float dx = x[b].d;
        const int8_t *qx = x[b].qs;
        const int16_t *bs = x[b].bsums;
        int16x8_t bs_lo = vld1q_s16(bs), bs_hi = vld1q_s16(bs + 8);
        int32x4_t vd0 = vdupq_n_s32(0), vd1 = vdupq_n_s32(0), vd2 = vdupq_n_s32(0), vd3 = vdupq_n_s32(0);
        for (int n = 0; n < 2; n++) {
            const int8_t *qxn = qx + n * 128;
            int8x16_t x0 = vld1q_s8(qxn +   0), x1 = vld1q_s8(qxn +  16);
            int8x16_t x2 = vld1q_s8(qxn +  32), x3 = vld1q_s8(qxn +  48);
            int8x16_t x4 = vld1q_s8(qxn +  64), x5 = vld1q_s8(qxn +  80);
            int8x16_t x6 = vld1q_s8(qxn +  96), x7 = vld1q_s8(qxn + 112);
            #define Q2K_HALF_ONE(WB, VD) do { \
                const uint8_t *sc_ = (WB) + n * 8; \
                uint8x8_t sv8_ = vand_u8(vld1_u8(sc_), vget_low_u8(mf)); \
                uint16x8_t sv16_ = vmovl_u8(sv8_); \
                int32x4_t sc_a_ = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sv16_))); \
                int32x4_t sc_b_ = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(sv16_))); \
                uint8x16_t qa_ = vld1q_u8((WB) + 16 + n * 32); \
                uint8x16_t qb_ = vld1q_u8((WB) + 32 + n * 32); \
                int32x4_t p0_ = vusdotq_s32(vdupq_n_s32(0), vandq_u8(qa_, m3), x0); \
                int32x4_t p1_ = vusdotq_s32(vdupq_n_s32(0), vandq_u8(qb_, m3), x1); \
                int32x4_t p2_ = vusdotq_s32(vdupq_n_s32(0), vandq_u8(vshrq_n_u8(qa_, 2), m3), x2); \
                int32x4_t p3_ = vusdotq_s32(vdupq_n_s32(0), vandq_u8(vshrq_n_u8(qb_, 2), m3), x3); \
                int32x4_t p4_ = vusdotq_s32(vdupq_n_s32(0), vandq_u8(vshrq_n_u8(qa_, 4), m3), x4); \
                int32x4_t p5_ = vusdotq_s32(vdupq_n_s32(0), vandq_u8(vshrq_n_u8(qb_, 4), m3), x5); \
                int32x4_t p6_ = vusdotq_s32(vdupq_n_s32(0), vshrq_n_u8(qa_, 6), x6); \
                int32x4_t p7_ = vusdotq_s32(vdupq_n_s32(0), vshrq_n_u8(qb_, 6), x7); \
                int32x4_t s_a_ = vpaddq_s32(vpaddq_s32(p0_, p1_), vpaddq_s32(p2_, p3_)); \
                int32x4_t s_b_ = vpaddq_s32(vpaddq_s32(p4_, p5_), vpaddq_s32(p6_, p7_)); \
                (VD) = vmlaq_s32(vmlaq_s32((VD), s_a_, sc_a_), s_b_, sc_b_); \
            } while (0)
            Q2K_HALF_ONE(wb0, vd0); Q2K_HALF_ONE(wb1, vd1);
            Q2K_HALF_ONE(wb2, vd2); Q2K_HALF_ONE(wb3, vd3);
            #undef Q2K_HALF_ONE
        }
        #define Q2K_FIN(WB, VD, S) do { \
            uint8x16_t mv_ = vshrq_n_u8(vld1q_u8((WB)), 4); \
            int16x8_t m_lo_ = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(mv_))); \
            int16x8_t m_hi_ = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(mv_))); \
            int32_t sm_ = vaddvq_s32(vmlal_s16(vmull_s16(vget_low_s16(m_lo_), vget_low_s16(bs_lo)), vget_high_s16(m_lo_), vget_high_s16(bs_lo))) \
                        + vaddvq_s32(vmlal_s16(vmull_s16(vget_low_s16(m_hi_), vget_low_s16(bs_hi)), vget_high_s16(m_hi_), vget_high_s16(bs_hi))); \
            uint16_t hd_, hm_; memcpy(&hd_, (WB) + 80, 2); memcpy(&hm_, (WB) + 82, 2); \
            (S) += dx * (tripi_fp16_to_f32(hd_) * (float)vaddvq_s32((VD)) - tripi_fp16_to_f32(hm_) * (float)sm_); \
        } while (0)
        Q2K_FIN(wb0, vd0, s0); Q2K_FIN(wb1, vd1, s1);
        Q2K_FIN(wb2, vd2, s2); Q2K_FIN(wb3, vd3, s3);
        #undef Q2K_FIN
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

// Q2_K 2-row ARMv9.2 USMMLA M<=16 (2.69x faster than tripi_gemm_q2k_m8!)
static inline void tripi_q2k_usmmla_2rows_m16(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int nb, int mc,
    const int8_t * restrict xq, const float * restrict xd,
    const TriPiQ8KBlock * restrict q8k, int q8_stride,
    float out0[16], float out1[16]
) {
    const int mpairs = (mc + 1) / 2;
    const uint8x16_t m3 = vdupq_n_u8(0x03);
    const size_t x_nb = (size_t)nb * 512u;
    float32x4_t vf[8];
    for (int mp = 0; mp < mpairs; mp++) vf[mp] = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb0 = w0 + (size_t)b * 84u;
        const uint8_t *wb1 = w1 + (size_t)b * 84u;
        if (b + 2 < nb) {
            __builtin_prefetch(wb0 + 168, 0, 1);
            __builtin_prefetch(wb1 + 168, 0, 1);
        }
        uint16_t hd0, hm0, hd1, hm1;
        memcpy(&hd0, wb0 + 80, 2); memcpy(&hm0, wb0 + 82, 2);
        memcpy(&hd1, wb1 + 80, 2); memcpy(&hm1, wb1 + 82, 2);
        const uint8_t *sc0 = wb0, *sc1 = wb1;
        const uint8_t *q0p = wb0 + 16, *q1p = wb1 + 16;
        int32x4_t vi[8];
        for (int mp = 0; mp < mpairs; mp++) vi[mp] = vdupq_n_s32(0);
        const int8_t *xp0 = xq + (size_t)b * 512u;
        int is = 0;
        for (int n = 0; n < 2; n++) {
            uint8x16_t a0 = vld1q_u8(q0p + n * 32), a1 = vld1q_u8(q0p + n * 32 + 16);
            uint8x16_t b0 = vld1q_u8(q1p + n * 32), b1 = vld1q_u8(q1p + n * 32 + 16);
            for (int j = 0; j < 4; j++) {
                uint8x16_t ua0 = vandq_u8(a0, m3), ub0 = vandq_u8(b0, m3);
                uint8x16_t ua1 = vandq_u8(a1, m3), ub1 = vandq_u8(b1, m3);
                a0 = vshrq_n_u8(a0, 2); b0 = vshrq_n_u8(b0, 2);
                a1 = vshrq_n_u8(a1, 2); b1 = vshrq_n_u8(b1, 2);
                uint8x16_t t0_lo = vcombine_u8(vget_low_u8(ua0),  vget_low_u8(ub0));
                uint8x16_t t0_hi = vcombine_u8(vget_high_u8(ua0), vget_high_u8(ub0));
                int32x4_t vsc0 = vcombine_s32(vdup_n_s32((int32_t)(sc0[is] & 0x0Fu)),
                                              vdup_n_s32((int32_t)(sc1[is] & 0x0Fu)));
                int xoff0 = is * 32;
                for (int mp = 0; mp < mpairs; mp++) {
                    const int8_t *p = xp0 + (size_t)mp * x_nb + xoff0;
                    int32x4_t dp = vusmmlaq_s32(vusmmlaq_s32(vdupq_n_s32(0), t0_lo, vld1q_s8(p)), t0_hi, vld1q_s8(p + 16));
                    vi[mp] = vmlaq_s32(vi[mp], dp, vsc0);
                }
                is++;
                uint8x16_t t1_lo = vcombine_u8(vget_low_u8(ua1),  vget_low_u8(ub1));
                uint8x16_t t1_hi = vcombine_u8(vget_high_u8(ua1), vget_high_u8(ub1));
                int32x4_t vsc1 = vcombine_s32(vdup_n_s32((int32_t)(sc0[is] & 0x0Fu)),
                                              vdup_n_s32((int32_t)(sc1[is] & 0x0Fu)));
                int xoff1 = is * 32;
                for (int mp = 0; mp < mpairs; mp++) {
                    const int8_t *p = xp0 + (size_t)mp * x_nb + xoff1;
                    int32x4_t dp = vusmmlaq_s32(vusmmlaq_s32(vdupq_n_s32(0), t1_lo, vld1q_s8(p)), t1_hi, vld1q_s8(p + 16));
                    vi[mp] = vmlaq_s32(vi[mp], dp, vsc1);
                }
                is++;
            }
        }
        uint8x16_t m0v = vshrq_n_u8(vld1q_u8(sc0), 4);
        uint8x16_t m1v = vshrq_n_u8(vld1q_u8(sc1), 4);
        int16x8_t m0_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(m0v)));
        int16x8_t m0_hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(m0v)));
        int16x8_t m1_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(m1v)));
        int16x8_t m1_hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(m1v)));
        float32x4_t wd = vcombine_f32(vdup_n_f32(tripi_fp16_to_f32(hd0)), vdup_n_f32(tripi_fp16_to_f32(hd1)));
        float32x4_t wm = vcombine_f32(vdup_n_f32(tripi_fp16_to_f32(hm0)), vdup_n_f32(tripi_fp16_to_f32(hm1)));
        for (int mp = 0; mp < mpairs; mp++) {
            const int m0 = mp * 2, m1 = m0 + 1;
            const int16_t *bs0 = q8k[(size_t)m0 * q8_stride + b].bsums;
            int16x8_t b0_lo = vld1q_s16(bs0), b0_hi = vld1q_s16(bs0 + 8);
            int32_t sm00 = vaddvq_s32(vmlal_s16(vmull_s16(vget_low_s16(m0_lo), vget_low_s16(b0_lo)), vget_high_s16(m0_lo), vget_high_s16(b0_lo)))
                         + vaddvq_s32(vmlal_s16(vmull_s16(vget_low_s16(m0_hi), vget_low_s16(b0_hi)), vget_high_s16(m0_hi), vget_high_s16(b0_hi)));
            int32_t sm10 = vaddvq_s32(vmlal_s16(vmull_s16(vget_low_s16(m1_lo), vget_low_s16(b0_lo)), vget_high_s16(m1_lo), vget_high_s16(b0_lo)))
                         + vaddvq_s32(vmlal_s16(vmull_s16(vget_low_s16(m1_hi), vget_low_s16(b0_hi)), vget_high_s16(m1_hi), vget_high_s16(b0_hi)));
            int32_t sm01 = 0, sm11 = 0;
            if (m1 < mc) {
                const int16_t *bs1 = q8k[(size_t)m1 * q8_stride + b].bsums;
                int16x8_t b1_lo = vld1q_s16(bs1), b1_hi = vld1q_s16(bs1 + 8);
                sm01 = vaddvq_s32(vmlal_s16(vmull_s16(vget_low_s16(m0_lo), vget_low_s16(b1_lo)), vget_high_s16(m0_lo), vget_high_s16(b1_lo)))
                     + vaddvq_s32(vmlal_s16(vmull_s16(vget_low_s16(m0_hi), vget_low_s16(b1_hi)), vget_high_s16(m0_hi), vget_high_s16(b1_hi)));
                sm11 = vaddvq_s32(vmlal_s16(vmull_s16(vget_low_s16(m1_lo), vget_low_s16(b1_lo)), vget_high_s16(m1_lo), vget_high_s16(b1_lo)))
                     + vaddvq_s32(vmlal_s16(vmull_s16(vget_low_s16(m1_hi), vget_low_s16(b1_hi)), vget_high_s16(m1_hi), vget_high_s16(b1_hi)));
            }
            int32_t sm_arr[4] = { sm00, sm01, sm10, sm11 };
            int32x4_t vsm = vld1q_s32(sm_arr);
            const float *xdp = xd + ((size_t)mp * nb + b) * 4;
            float32x2_t x2 = vset_lane_f32(xdp[2], vdup_n_f32(xdp[0]), 1);
            float32x4_t xv = vcombine_f32(x2, x2);
            float32x4_t term = vfmsq_f32(vmulq_f32(wd, vcvtq_f32_s32(vi[mp])), wm, vcvtq_f32_s32(vsm));
            vf[mp] = vfmaq_f32(vf[mp], term, xv);
        }
    }
    for (int mp = 0; mp < mpairs; mp++) {
        float t[4]; vst1q_f32(t, vf[mp]);
        out0[mp * 2] = t[0]; out0[mp * 2 + 1] = t[1];
        out1[mp * 2] = t[2]; out1[mp * 2 + 1] = t[3];
    }
}

static inline void tripi_gemm_q2k_m8(
    const uint8_t * restrict w_row, const TriPiQ8KBlock * restrict x_base,
    int x_stride_nb, int nb, int m_cur, float out_m[8]
) {
    const uint8x16_t m3 = vdupq_n_u8(0x03);
    float sm[8] = {0,0,0,0,0,0,0,0};
    for (int b = 0; b < nb; b++) {
        const uint8_t *wb = w_row + (size_t)b * 84u;
        __builtin_prefetch(wb + 168, 0, 1);
        const uint8_t *scales = wb;
        const uint8_t *q = wb + 16;
        uint16_t hd, hm; memcpy(&hd, wb + 80, 2); memcpy(&hm, wb + 82, 2);
        const float wd = tripi_fp16_to_f32(hd);
        const float wm = tripi_fp16_to_f32(hm);
        uint8x16_t u_vec[16];
        int is = 0;
        for (int n = 0; n < 256; n += 128) {
            uint8x16_t q0 = vld1q_u8(q);
            uint8x16_t q1 = vld1q_u8(q + 16);
            for (int j = 0; j < 4; j++) {
                u_vec[is++] = vandq_u8(q0, m3);
                u_vec[is++] = vandq_u8(q1, m3);
                q0 = vshrq_n_u8(q0, 2);
                q1 = vshrq_n_u8(q1, 2);
            }
            q += 32;
        }
        for (int t = 0; t < m_cur; t++) {
            const TriPiQ8KBlock *xt = &x_base[t * x_stride_nb + b];
            int32_t sd = 0, smin = 0;
            for (int k = 0; k < 16; k++) {
                uint8_t sc = scales[k];
                int32_t p = vaddvq_s32(vusdotq_s32(vdupq_n_s32(0), u_vec[k], vld1q_s8(xt->qs + k * 16)));
                sd   += (int32_t)(sc & 0x0Fu) * p;
                smin += (int32_t)(sc >> 4) * (int32_t)xt->bsums[k];
            }
            sm[t] += xt->d * (wd * (float)sd - wm * (float)smin);
        }
    }
    for (int t = 0; t < m_cur; t++) out_m[t] = sm[t];
}
