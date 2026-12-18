#ifndef TRIPI_ARM_BFMMLA_H
#define TRIPI_ARM_BFMMLA_H

#include <stddef.h>

#ifdef __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
#include <arm_neon.h>

static inline void tripi_bfmmla_4rows_m8(
    const bfloat16_t * restrict w0, const bfloat16_t * restrict w1,
    const bfloat16_t * restrict w2, const bfloat16_t * restrict w3,
    const bfloat16_t * restrict x_pairs, int nk4, int mpairs,
    float out0[8], float out1[8], float out2[8], float out3[8]
) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f), b2 = vdupq_n_f32(0.0f), b3 = vdupq_n_f32(0.0f);
    const bfloat16_t *xp0 = x_pairs;
    const bfloat16_t *xp1 = (mpairs >= 2) ? (x_pairs + (size_t)1 * nk4 * 8) : xp0;
    const bfloat16_t *xp2 = (mpairs >= 3) ? (x_pairs + (size_t)2 * nk4 * 8) : xp0;
    const bfloat16_t *xp3 = (mpairs >= 4) ? (x_pairs + (size_t)3 * nk4 * 8) : xp0;
    int g = 0;
    for (; g + 2 <= nk4; g += 2) {
        bfloat16x8_t rw0 = vld1q_bf16(w0 + g * 4), rw1 = vld1q_bf16(w1 + g * 4);
        bfloat16x8_t rw2 = vld1q_bf16(w2 + g * 4), rw3 = vld1q_bf16(w3 + g * 4);
        bfloat16x8_t alo0 = vcombine_bf16(vget_low_bf16(rw0),  vget_low_bf16(rw1));
        bfloat16x8_t ahi0 = vcombine_bf16(vget_high_bf16(rw0), vget_high_bf16(rw1));
        bfloat16x8_t alo1 = vcombine_bf16(vget_low_bf16(rw2),  vget_low_bf16(rw3));
        bfloat16x8_t ahi1 = vcombine_bf16(vget_high_bf16(rw2), vget_high_bf16(rw3));
        bfloat16x8_t x0l = vld1q_bf16(xp0 + (size_t)g * 8), x0h = vld1q_bf16(xp0 + (size_t)(g + 1) * 8);
        a0 = vbfmmlaq_f32(a0, alo0, x0l); a0 = vbfmmlaq_f32(a0, ahi0, x0h);
        b0 = vbfmmlaq_f32(b0, alo1, x0l); b0 = vbfmmlaq_f32(b0, ahi1, x0h);
        if (mpairs >= 2) {
            bfloat16x8_t x1l = vld1q_bf16(xp1 + (size_t)g * 8), x1h = vld1q_bf16(xp1 + (size_t)(g + 1) * 8);
            a1 = vbfmmlaq_f32(a1, alo0, x1l); a1 = vbfmmlaq_f32(a1, ahi0, x1h);
            b1 = vbfmmlaq_f32(b1, alo1, x1l); b1 = vbfmmlaq_f32(b1, ahi1, x1h);
        }
        if (mpairs >= 3) {
            bfloat16x8_t x2l = vld1q_bf16(xp2 + (size_t)g * 8), x2h = vld1q_bf16(xp2 + (size_t)(g + 1) * 8);
            a2 = vbfmmlaq_f32(a2, alo0, x2l); a2 = vbfmmlaq_f32(a2, ahi0, x2h);
            b2 = vbfmmlaq_f32(b2, alo1, x2l); b2 = vbfmmlaq_f32(b2, ahi1, x2h);
        }
        if (mpairs >= 4) {
            bfloat16x8_t x3l = vld1q_bf16(xp3 + (size_t)g * 8), x3h = vld1q_bf16(xp3 + (size_t)(g + 1) * 8);
            a3 = vbfmmlaq_f32(a3, alo0, x3l); a3 = vbfmmlaq_f32(a3, ahi0, x3h);
            b3 = vbfmmlaq_f32(b3, alo1, x3l); b3 = vbfmmlaq_f32(b3, ahi1, x3h);
        }
    }
    for (; g < nk4; g++) {
        bfloat16x8_t aa = vcombine_bf16(vld1_bf16(w0 + g * 4), vld1_bf16(w1 + g * 4));
        bfloat16x8_t bb = vcombine_bf16(vld1_bf16(w2 + g * 4), vld1_bf16(w3 + g * 4));
        bfloat16x8_t x0 = vld1q_bf16(xp0 + (size_t)g * 8);
        a0 = vbfmmlaq_f32(a0, aa, x0); b0 = vbfmmlaq_f32(b0, bb, x0);
        if (mpairs >= 2) { bfloat16x8_t x1 = vld1q_bf16(xp1 + (size_t)g * 8); a1 = vbfmmlaq_f32(a1, aa, x1); b1 = vbfmmlaq_f32(b1, bb, x1); }
        if (mpairs >= 3) { bfloat16x8_t x2 = vld1q_bf16(xp2 + (size_t)g * 8); a2 = vbfmmlaq_f32(a2, aa, x2); b2 = vbfmmlaq_f32(b2, bb, x2); }
        if (mpairs >= 4) { bfloat16x8_t x3 = vld1q_bf16(xp3 + (size_t)g * 8); a3 = vbfmmlaq_f32(a3, aa, x3); b3 = vbfmmlaq_f32(b3, bb, x3); }
    }
    float t[4];
    vst1q_f32(t, a0); out0[0] = t[0]; out0[1] = t[1]; out1[0] = t[2]; out1[1] = t[3];
    vst1q_f32(t, b0); out2[0] = t[0]; out2[1] = t[1]; out3[0] = t[2]; out3[1] = t[3];
    if (mpairs >= 2) {
        vst1q_f32(t, a1); out0[2] = t[0]; out0[3] = t[1]; out1[2] = t[2]; out1[3] = t[3];
        vst1q_f32(t, b1); out2[2] = t[0]; out2[3] = t[1]; out3[2] = t[2]; out3[3] = t[3];
    }
    if (mpairs >= 3) {
        vst1q_f32(t, a2); out0[4] = t[0]; out0[5] = t[1]; out1[4] = t[2]; out1[5] = t[3];
        vst1q_f32(t, b2); out2[4] = t[0]; out2[5] = t[1]; out3[4] = t[2]; out3[5] = t[3];
    }
    if (mpairs >= 4) {
        vst1q_f32(t, a3); out0[6] = t[0]; out0[7] = t[1]; out1[6] = t[2]; out1[7] = t[3];
        vst1q_f32(t, b3); out2[6] = t[0]; out2[7] = t[1]; out3[6] = t[2]; out3[7] = t[3];
    }
}

#endif /* __ARM_FEATURE_BF16_VECTOR_ARITHMETIC */
#endif /* TRIPI_ARM_BFMMLA_H */
