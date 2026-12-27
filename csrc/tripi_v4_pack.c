/*
 * tripi_v4_pack.c - Explicit-Runtime Weight Packers, Row Dequantizers,
 *                   BF16 Linear, FWHT, NPU Cache Bridge & Stochastic Verify.
 *
 * Dual-platform:
 *   - AArch64 Cortex-A720: full ARMv9.2 NEON / FP16 / USMMLA / SMMLA / SDOT
 *     and ARMv8 DC CIVAC/CVAC cache maintenance.
 *   - x86_64 / portable C11: full scalar parity fallbacks + single-definition
 *     portable implementations of tripi_dequant_row(), tripi_ggml_row_bytes(),
 *     and IQ lookup tables (matching csrc/tripi_quant_common.c on AArch64).
 *
 * ZERO mutable file-scope state, ZERO TLS bindings, ZERO abort()/exit().
 */
#define _GNU_SOURCE

#if !defined(__aarch64__)
#include "tripi_quant_common.h"
#endif

#define TRIPI_V4_PACK_IMPL 1
#include "tripi_v4_kernels.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * 1. Portable Non-AArch64 Quant Tables & GGML Row Dequantizers
 *    (On AArch64, csrc/tripi_quant_common.c provides these exact symbols.)
 * ============================================================================ */
#if !defined(__aarch64__)

#define TRIPI_QTAB_LINK
#include "tripi_iq2_tables.inc"

uint64_t tripi_iq1m_grid_w[4096] __attribute__((aligned(64)));
int32_t  tripi_iq1m_sc2_lut[64][2] __attribute__((aligned(64)));

static __attribute__((constructor)) void v4_iq1m_init_tables_portable(void) {
    for (int i = 0; i < 2048; i++) {
        uint64_t raw = tripi_iq1s_grid[i];
        uint8_t bp[8], bn[8];
        for (int k = 0; k < 8; k++) {
            int8_t g = (int8_t)((raw >> (k * 8)) & 0xFFu);
            bp[k] = (uint8_t)(int8_t)(g * 8 + 1);
            bn[k] = (uint8_t)(int8_t)(g * 8 - 1);
        }
        uint64_t vp = 0, vn = 0;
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

static inline void v4_iq2xxs_unpack64_scalar(
    const uint8_t * restrict q2_bytes, int8_t out[64], int32_t *sc0, int32_t *sc1
) {
    uint32_t aux32[4];
    memcpy(aux32, q2_bytes, 16);
    const uint8_t *aux8 = (const uint8_t *)aux32;
    const uint64_t *signs64 = (const uint64_t *)tripi_iq2_even_signs;
    const int idx_map[8] = { 0, 1, 2, 3, 8, 9, 10, 11 };
    const uint32_t sw[2] = { aux32[1], aux32[3] };
    for (int j = 0; j < 8; j++) {
        uint64_t g = tripi_iq2xxs_grid[aux8[idx_map[j]]];
        uint64_t s = signs64[(sw[j >> 2] >> (7 * (j & 3))) & 127u];
        for (int k = 0; k < 8; k++) {
            int8_t gv = (int8_t)((g >> (k * 8)) & 0xFFu);
            int8_t sv = (int8_t)((s >> (k * 8)) & 0xFFu);
            out[j * 8 + k] = (int8_t)(gv * sv);
        }
    }
    *sc0 = 1 + 2 * (int32_t)(aux32[1] >> 28);
    *sc1 = 1 + 2 * (int32_t)(aux32[3] >> 28);
}

static inline void v4_iq3xxs_unpack64_scalar(
    const uint8_t * restrict q3, const uint8_t * restrict gas,
    int8_t out[64], int32_t *sc0, int32_t *sc1
) {
    uint32_t aux32[2];
    memcpy(aux32, gas, 8);
    const uint64_t *signs64 = (const uint64_t *)tripi_iq2_even_signs;
    for (int j = 0; j < 8; j++) {
        uint32_t g0 = tripi_iq3xxs_grid[q3[2 * j + 0]];
        uint32_t g1 = tripi_iq3xxs_grid[q3[2 * j + 1]];
        uint64_t s  = signs64[(aux32[j >> 2] >> (7 * (j & 3))) & 127u];
        for (int k = 0; k < 4; k++) {
            int8_t gv0 = (int8_t)((g0 >> (k * 8)) & 0xFFu);
            int8_t gv1 = (int8_t)((g1 >> (k * 8)) & 0xFFu);
            int8_t sv0 = (int8_t)((s >> (k * 8)) & 0xFFu);
            int8_t sv1 = (int8_t)((s >> ((k + 4) * 8)) & 0xFFu);
            out[j * 8 + k]     = (int8_t)(gv0 * sv0);
            out[j * 8 + 4 + k] = (int8_t)(gv1 * sv1);
        }
    }
    *sc0 = 1 + 2 * (int32_t)(aux32[0] >> 28);
    *sc1 = 1 + 2 * (int32_t)(aux32[1] >> 28);
}

static inline void v4_iq3s_unpack64_scalar(
    const uint8_t * restrict qs, const uint8_t * restrict qh,
    const uint8_t * restrict signs_b, uint8_t sc_byte,
    int8_t out[64], int32_t *sc0, int32_t *sc1
) {
    const uint32_t h[2] = { (uint32_t)qh[0], (uint32_t)qh[1] };
    for (int j = 0; j < 16; j++) {
        uint32_t hi = (h[j >> 3] << (8 - (j & 7))) & 256u;
        uint32_t g  = tripi_iq3s_grid[(uint32_t)qs[j] | hi];
        for (int k = 0; k < 4; k++) {
            int bit_idx = j * 4 + k;
            int8_t gv = (int8_t)((g >> (k * 8)) & 0xFFu);
            int8_t sv = (signs_b[bit_idx >> 3] & (uint8_t)(1u << (bit_idx & 7))) ? (int8_t)-1 : (int8_t)1;
            out[bit_idx] = (int8_t)(gv * sv);
        }
    }
    *sc0 = 1 + 2 * (int32_t)(sc_byte & 0x0Fu);
    *sc1 = 1 + 2 * (int32_t)(sc_byte >> 4);
}

static inline void v4_iq2s_unpack64_scalar(
    const uint8_t * restrict qs, const uint8_t * restrict qh,
    const uint8_t * restrict signs_b, const uint8_t * restrict scales,
    int8_t out[64], int32_t sc4[4]
) {
    const uint32_t h[2] = { (uint32_t)qh[0], (uint32_t)qh[1] };
    for (int j = 0; j < 8; j++) {
        uint32_t shift = (uint32_t)(8 - 2 * (j & 3));
        uint32_t idx   = (uint32_t)qs[j] | ((h[j >> 2] << shift) & 0x300u);
        uint64_t g     = tripi_iq2s_grid[idx];
        uint8_t  sb    = signs_b[j];
        for (int k = 0; k < 8; k++) {
            int8_t gv = (int8_t)((g >> (k * 8)) & 0xFFu);
            int8_t sv = (sb & (uint8_t)(1u << k)) ? (int8_t)-1 : (int8_t)1;
            out[j * 8 + k] = (int8_t)(gv * sv);
        }
    }
    sc4[0] = 1 + 2 * (int32_t)(scales[0] & 0x0Fu);
    sc4[1] = 1 + 2 * (int32_t)(scales[0] >> 4);
    sc4[2] = 1 + 2 * (int32_t)(scales[1] & 0x0Fu);
    sc4[3] = 1 + 2 * (int32_t)(scales[1] >> 4);
}

static inline void v4_iq2xs_unpack64_scalar(
    const uint8_t * restrict qs_bytes, const uint8_t * restrict scales,
    int8_t out[64], int32_t sc4[4]
) {
    const uint64_t *signs64 = (const uint64_t *)tripi_iq2_even_signs;
    uint16_t q[8];
    memcpy(q, qs_bytes, 16);
    for (int j = 0; j < 8; j++) {
        uint64_t g = tripi_iq2xs_grid[q[j] & 511u];
        uint64_t s = signs64[q[j] >> 9];
        for (int k = 0; k < 8; k++) {
            int8_t gv = (int8_t)((g >> (k * 8)) & 0xFFu);
            int8_t sv = (int8_t)((s >> (k * 8)) & 0xFFu);
            out[j * 8 + k] = (int8_t)(gv * sv);
        }
    }
    sc4[0] = 1 + 2 * (int32_t)(scales[0] & 0x0Fu);
    sc4[1] = 1 + 2 * (int32_t)(scales[0] >> 4);
    sc4[2] = 1 + 2 * (int32_t)(scales[1] & 0x0Fu);
    sc4[3] = 1 + 2 * (int32_t)(scales[1] >> 4);
}

static inline void v4_iq1m_unpack64_scalar(
    const uint8_t * restrict qs, const uint8_t * restrict qh, uint16_t sc_word,
    int8_t out[64], int32_t sc4[4]
) {
    uint64_t qs64 = 0;
    uint32_t qh32 = 0;
    memcpy(&qs64, qs, 8);
    memcpy(&qh32, qh, 4);
    for (int j = 0; j < 8; j++) {
        uint32_t lo = (uint32_t)((qs64 >> (j * 8)) & 0xFFu);
        uint32_t hi = (j < 2) ? ((qh32 << (8 - 4 * j)) & 0xF00u)
                              : ((qh32 >> (4 * (j - 2))) & 0xF00u);
        uint64_t gw = tripi_iq1m_grid_w[lo | hi];
        memcpy(out + j * 8, &gw, 8);
    }
    sc4[0] = 1 + 2 * (int32_t)((sc_word >> 0) & 7u);
    sc4[1] = 1 + 2 * (int32_t)((sc_word >> 3) & 7u);
    sc4[2] = 1 + 2 * (int32_t)((sc_word >> 6) & 7u);
    sc4[3] = 1 + 2 * (int32_t)((sc_word >> 9) & 7u);
}

size_t tripi_ggml_row_bytes(int ggml_type, int K) {
    switch (ggml_type) {
        case TRIPI_GGML_F32:      return (size_t)K * 4u;
        case TRIPI_GGML_F16:      return (size_t)K * 2u;
        case TRIPI_GGML_BF16:     return (size_t)K * 2u;
        case TRIPI_GGML_Q4_0:     return (size_t)(K / 32) * 18u;
        case TRIPI_GGML_Q4_1:     return (size_t)(K / 32) * 20u;
        case TRIPI_GGML_Q5_0:     return (size_t)(K / 32) * 22u;
        case TRIPI_GGML_Q5_1:     return (size_t)(K / 32) * 24u;
        case TRIPI_GGML_Q8_0:     return (size_t)(K / 32) * 34u;
        case TRIPI_GGML_Q2_K:     return (size_t)(K / 256) * 84u;
        case TRIPI_GGML_Q3_K:     return (size_t)(K / 256) * 110u;
        case TRIPI_FMT_Q3K_FAST:  return (size_t)(K / 256) * 116u;
        case TRIPI_GGML_Q4_K:     return (size_t)(K / 256) * 144u;
        case TRIPI_GGML_Q5_K:     return (size_t)(K / 256) * 176u;
        case TRIPI_GGML_Q6_K:     return (size_t)(K / 256) * 210u;
        case TRIPI_GGML_IQ2_XXS:  return (size_t)(K / 256) * 66u;
        case TRIPI_GGML_IQ2_XS:   return (size_t)(K / 256) * 74u;
        case TRIPI_GGML_IQ3_XXS:  return (size_t)(K / 256) * 98u;
        case TRIPI_GGML_IQ4_NL:   return (size_t)(K / 32) * 18u;
        case TRIPI_GGML_IQ3_S:    return (size_t)(K / 256) * 110u;
        case TRIPI_GGML_IQ2_S:    return (size_t)(K / 256) * 82u;
        case TRIPI_GGML_IQ4_XS:   return (size_t)(K / 256) * 136u;
        case TRIPI_GGML_IQ1_M:    return (size_t)(K / 256) * 56u;
        case TRIPI_FMT_IQ1M_FAST: return (size_t)(K / 256) * 76u;
        case TRIPI_GGML_MXFP4:    return (size_t)(K / 32) * 17u;
        case TRIPI_GGML_TQ1_0:    return (size_t)(K / 256) * 54u;
        case TRIPI_GGML_Q2_0:     return (size_t)(K / 64) * 18u;
        case TRIPI_GGML_PQ2_0:    return (size_t)(K / 128) * 34u;
        default: return 0;
    }
}

void tripi_dequant_row(const uint8_t * restrict w_row, int ggml_type, int K, float * restrict out) {
    if (!w_row || !out || K <= 0) return;
    if (ggml_type == TRIPI_GGML_F32) {
        memcpy(out, w_row, (size_t)K * sizeof(float));
        return;
    }
    if (ggml_type == TRIPI_GGML_F16) {
        const uint16_t *h = (const uint16_t *)w_row;
        for (int i = 0; i < K; i++) out[i] = tripi_fp16_to_f32(h[i]);
        return;
    }
    if (ggml_type == TRIPI_GGML_BF16) {
        const uint16_t *h = (const uint16_t *)w_row;
        for (int i = 0; i < K; i++) out[i] = tripi_bf16_to_f32(h[i]);
        return;
    }
    if (ggml_type == TRIPI_GGML_Q8_0) {
        const int nb = K / 32;
        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = w_row + (size_t)b * 34u;
            uint16_t hd;
            memcpy(&hd, wb, 2);
            const float d = tripi_fp16_to_f32(hd);
            const int8_t *qs = (const int8_t *)(wb + 2);
            for (int i = 0; i < 32; i++) out[b * 32 + i] = d * (float)qs[i];
        }
        return;
    }
    if (ggml_type == TRIPI_GGML_Q4_K) {
        const int nb = K / 256;
        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = w_row + (size_t)b * 144u;
            uint16_t hd, hdm;
            memcpy(&hd, wb, 2);
            memcpy(&hdm, wb + 2, 2);
            const float d = tripi_fp16_to_f32(hd), dm = tripi_fp16_to_f32(hdm);
            uint8_t s[8], m[8];
            tripi_q4k_unpack_sc(wb + 4, s, m);
            const uint8_t *qs = wb + 16;
            for (int g = 0; g < 4; g++) {
                const float d1 = d * (float)s[2 * g], m1 = dm * (float)m[2 * g];
                const float d2 = d * (float)s[2 * g + 1], m2 = dm * (float)m[2 * g + 1];
                for (int i = 0; i < 32; i++) {
                    uint8_t q = qs[g * 32 + i];
                    out[b * 256 + g * 64 + i]      = d1 * (float)(q & 0x0Fu) - m1;
                    out[b * 256 + g * 64 + 32 + i] = d2 * (float)(q >> 4)    - m2;
                }
            }
        }
        return;
    }
    if (ggml_type == TRIPI_GGML_Q5_K) {
        const int nb = K / 256;
        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = w_row + (size_t)b * 176u;
            uint16_t hd, hdm;
            memcpy(&hd, wb, 2);
            memcpy(&hdm, wb + 2, 2);
            const float d = tripi_fp16_to_f32(hd), dm = tripi_fp16_to_f32(hdm);
            uint8_t s[8], m[8];
            tripi_q4k_unpack_sc(wb + 4, s, m);
            const uint8_t *qh = wb + 16, *qs = wb + 48;
            uint8_t u1 = 1, u2 = 2;
            for (int g = 0; g < 4; g++) {
                const float d1 = d * (float)s[2 * g], m1 = dm * (float)m[2 * g];
                const float d2 = d * (float)s[2 * g + 1], m2 = dm * (float)m[2 * g + 1];
                for (int i = 0; i < 32; i++) {
                    uint8_t q = qs[g * 32 + i];
                    int q1 = (int)(q & 0x0Fu) + ((qh[i] & u1) ? 16 : 0);
                    int q2 = (int)(q >> 4)    + ((qh[i] & u2) ? 16 : 0);
                    out[b * 256 + g * 64 + i]      = d1 * (float)q1 - m1;
                    out[b * 256 + g * 64 + 32 + i] = d2 * (float)q2 - m2;
                }
                u1 = (uint8_t)(u1 << 2);
                u2 = (uint8_t)(u2 << 2);
            }
        }
        return;
    }
    if (ggml_type == TRIPI_GGML_Q6_K) {
        const int nb = K / 256;
        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = w_row + (size_t)b * 210u;
            const uint8_t *ql = wb, *qh = wb + 128;
            const int8_t *sc = (const int8_t *)(wb + 192);
            uint16_t hd;
            memcpy(&hd, wb + 208, 2);
            const float d = tripi_fp16_to_f32(hd);
            for (int n = 0; n < 2; n++) {
                const uint8_t *qln = ql + n * 64, *qhn = qh + n * 32;
                const int8_t *scn = sc + n * 8;
                float *yn = out + b * 256 + n * 128;
                for (int l = 0; l < 32; l++) {
                    int is = l / 16;
                    int8_t q1 = (int8_t)(((qln[l]      & 0x0Fu) | (((qhn[l] >> 0) & 3u) << 4)) - 32u);
                    int8_t q2 = (int8_t)(((qln[l + 32] & 0x0Fu) | (((qhn[l] >> 2) & 3u) << 4)) - 32u);
                    int8_t q3 = (int8_t)(((qln[l]      >> 4)    | (((qhn[l] >> 4) & 3u) << 4)) - 32u);
                    int8_t q4 = (int8_t)(((qln[l + 32] >> 4)    | (((qhn[l] >> 6) & 3u) << 4)) - 32u);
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
            const uint8_t *wb = w_row + (size_t)b * 110u;
            const uint8_t *hm = wb, *qs = wb + 32;
            uint16_t hd;
            memcpy(&hd, wb + 108, 2);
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
                        const float dl = d * (float)((int)scales[is++] - 32);
                        for (int l = 0; l < 16; l++) {
                            int idx = half * 16 + l;
                            int q = (int)((qsn[idx] >> shift) & 3u) - ((hm[idx] & mbit) ? 0 : 4);
                            yn[j * 32 + idx] = dl * (float)q;
                        }
                    }
                    shift += 2;
                    mbit = (uint8_t)(mbit << 1);
                }
            }
        }
        return;
    }
    if (ggml_type == TRIPI_GGML_IQ4_NL) {
        const int nb = K / 32;
        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = w_row + (size_t)b * 18u;
            uint16_t hd;
            memcpy(&hd, wb, 2);
            const float d = tripi_fp16_to_f32(hd);
            for (int i = 0; i < 16; i++) {
                uint8_t q = wb[2 + i];
                out[b * 32 + i]      = d * (float)TRIPI_IQ4NL_LUT[q & 0x0Fu];
                out[b * 32 + 16 + i] = d * (float)TRIPI_IQ4NL_LUT[q >> 4];
            }
        }
        return;
    }
    if (ggml_type == TRIPI_GGML_IQ4_XS) {
        const int nb = K / 256;
        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = w_row + (size_t)b * 136u;
            uint16_t hd, sh;
            memcpy(&hd, wb, 2);
            memcpy(&sh, wb + 2, 2);
            const float d = tripi_fp16_to_f32(hd);
            const uint8_t *sl = wb + 4, *qs = wb + 8;
            for (int g = 0; g < 8; g++) {
                int sc = (int)(((sl[g >> 1] >> (4 * (g & 1))) & 0x0Fu) | (((sh >> (2 * g)) & 3u) << 4));
                const float dl = d * (float)(sc - 32);
                const uint8_t *qg = qs + g * 16;
                float *yg = out + b * 256 + g * 32;
                for (int i = 0; i < 16; i++) {
                    uint8_t q = qg[i];
                    yg[i]      = dl * (float)TRIPI_IQ4NL_LUT[q & 0x0Fu];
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
            const uint8_t *wb = w_row + (size_t)b * 66u;
            uint16_t hd;
            memcpy(&hd, wb, 2);
            const float d = 0.125f * tripi_fp16_to_f32(hd);
            for (int g = 0; g < 4; g++) {
                int32_t sc0 = 0, sc1 = 0;
                v4_iq2xxs_unpack64_scalar(wb + 2 + g * 16, tmp, &sc0, &sc1);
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
            const uint8_t *wb = w_row + (size_t)b * 98u;
            uint16_t hd;
            memcpy(&hd, wb, 2);
            const float d = 0.25f * tripi_fp16_to_f32(hd);
            for (int g = 0; g < 4; g++) {
                int32_t sc0 = 0, sc1 = 0;
                v4_iq3xxs_unpack64_scalar(wb + 2 + g * 16, wb + 66 + g * 8, tmp, &sc0, &sc1);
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
            const uint8_t *wb = w_row + (size_t)b * 110u;
            uint16_t hd;
            memcpy(&hd, wb, 2);
            const float d = tripi_fp16_to_f32(hd);
            for (int g = 0; g < 4; g++) {
                int32_t sc0 = 0, sc1 = 0;
                v4_iq3s_unpack64_scalar(wb + 2 + g * 16, wb + 66 + g * 2, wb + 74 + g * 8, wb[106 + g], tmp, &sc0, &sc1);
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
            const uint8_t *wb = w_row + (size_t)b * 82u;
            uint16_t hd;
            memcpy(&hd, wb, 2);
            const float d = 0.125f * tripi_fp16_to_f32(hd);
            for (int g = 0; g < 4; g++) {
                int32_t sc4[4];
                v4_iq2s_unpack64_scalar(wb + 2 + g * 8, wb + 66 + g * 2, wb + 34 + g * 8, wb + 74 + g * 2, tmp, sc4);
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
            const uint8_t *wb = w_row + (size_t)b * 74u;
            uint16_t hd;
            memcpy(&hd, wb, 2);
            const float d = 0.125f * tripi_fp16_to_f32(hd);
            for (int g = 0; g < 4; g++) {
                int32_t sc4[4];
                v4_iq2xs_unpack64_scalar(wb + 2 + g * 16, wb + 66 + g * 2, tmp, sc4);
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
            const uint8_t *wb = w_row + (size_t)b * 56u;
            uint16_t sc[4];
            memcpy(sc, wb + 48, 8);
            uint16_t hd = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                                     ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
            const float d = 0.125f * tripi_fp16_to_f32(hd);
            for (int g = 0; g < 4; g++) {
                int32_t sc4[4];
                v4_iq1m_unpack64_scalar(wb + g * 8, wb + 32 + g * 4, sc[g], tmp, sc4);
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
            const uint8_t *wb = w_row + (size_t)b * 18u;
            uint16_t hd;
            memcpy(&hd, wb, 2);
            const float d = tripi_fp16_to_f32(hd);
            const uint8_t *qs = wb + 2;
            float *y = out + b * 32;
            for (int j = 0; j < 16; j++) {
                y[j]      = d * (float)((int)(qs[j] & 0x0Fu) - 8);
                y[j + 16] = d * (float)((int)(qs[j] >> 4)    - 8);
            }
        }
        return;
    }
    if (ggml_type == TRIPI_GGML_Q5_0) {
        const int nb = K / 32;
        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = w_row + (size_t)b * 22u;
            uint16_t hd;
            uint32_t qh;
            memcpy(&hd, wb, 2);
            memcpy(&qh, wb + 2, 4);
            const float d = tripi_fp16_to_f32(hd);
            const uint8_t *qs = wb + 6;
            float *y = out + b * 32;
            for (int j = 0; j < 16; j++) {
                const uint8_t xh0 = (uint8_t)(((qh >> j) << 4) & 0x10u);
                const uint8_t xh1 = (uint8_t)((qh >> (j + 12)) & 0x10u);
                y[j]      = d * (float)((int)((qs[j] & 0x0Fu) | xh0) - 16);
                y[j + 16] = d * (float)((int)((qs[j] >> 4)    | xh1) - 16);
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
            uint16_t hd, hm;
            memcpy(&hd, wb + 80, 2);
            memcpy(&hm, wb + 82, 2);
            const float d = tripi_fp16_to_f32(hd), dmin = tripi_fp16_to_f32(hm);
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
                y[j]      = d * (float)TRIPI_KVALUES_MXFP4[qs[j] & 0x0Fu];
                y[j + 16] = d * (float)TRIPI_KVALUES_MXFP4[qs[j] >> 4];
            }
        }
        return;
    }
    if (ggml_type == TRIPI_GGML_TQ1_0) {
        static const uint8_t pow3[5] = { 1, 3, 9, 27, 81 };
        const int nb = K / 256;
        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = w_row + (size_t)b * 54u;
            const uint8_t *qs = wb, *qh = wb + 48;
            uint16_t hd;
            memcpy(&hd, wb + 52, 2);
            const float d = tripi_fp16_to_f32(hd);
            float *y = out + (size_t)b * 256u;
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
            uint16_t hd, hm;
            memcpy(&hd, wb, 2);
            memcpy(&hm, wb + 2, 2);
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
            uint16_t hd, hm;
            uint32_t qh;
            memcpy(&hd, wb, 2);
            memcpy(&hm, wb + 2, 2);
            memcpy(&qh, wb + 4, 4);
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
        const size_t bbytes = 2u + (size_t)(qk / 4);
        const int nb = K / qk;
        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = w_row + (size_t)b * bbytes;
            uint16_t hd;
            memcpy(&hd, wb, 2);
            const float d = tripi_fp16_to_f32(hd);
            const uint8_t *qs = wb + 2;
            float *y = out + (size_t)b * (size_t)qk;
            for (int j = 0; j < qk / 4; j++) {
                uint8_t v = qs[j];
                y[j * 4 + 0] = d * (float)((int)(v & 3u) - 1);
                y[j * 4 + 1] = d * (float)((int)((v >> 2) & 3u) - 1);
                y[j * 4 + 2] = d * (float)((int)((v >> 4) & 3u) - 1);
                y[j * 4 + 3] = d * (float)((int)(v >> 6) - 1);
            }
        }
        return;
    }
    memset(out, 0, (size_t)K * sizeof(float));
}
#endif /* !defined(__aarch64__) */

/* ============================================================================
 * 2. Stateless Weight Layout Packers (zero large stack frames)
 * ============================================================================ */

void tripi_v4_pack_q4k_to_q4g32(const uint8_t *q4k_src, int N, int K, uint8_t *dst) {
    if (!q4k_src || !dst || N < 4 || K <= 0 || (K % 256) != 0) return;
    const int nb256 = K / 256;
    const int n_b2  = K / 64;
    const size_t row_bytes = (size_t)nb256 * 144u;
    uint8_t u4[4][256];
    uint16_t a16[4][8], b16[4][8];

    for (int q = 0; q < N / 4; q++) {
        uint8_t *dp = dst + (size_t)q * (size_t)n_b2 * 160u;
        for (int blk = 0; blk < nb256; blk++) {
            for (int r = 0; r < 4; r++) {
                const uint8_t *wb = q4k_src + (size_t)(q * 4 + r) * row_bytes + (size_t)blk * 144u;
                uint16_t hd, hdm;
                memcpy(&hd, wb, 2);
                memcpy(&hdm, wb + 2, 2);
                const float d = tripi_fp16_to_f32(hd), dm = tripi_fp16_to_f32(hdm);
                uint8_t sc[8], mn[8];
                tripi_q4k_unpack_sc(wb + 4, sc, mn);
                for (int g = 0; g < 8; g++) {
                    a16[r][g] = tripi_f32_to_fp16(d * (float)sc[g]);
                    b16[r][g] = tripi_f32_to_fp16(-dm * (float)mn[g]);
                }
                const uint8_t *qs = wb + 16;
                for (int g = 0; g < 4; g++) {
                    for (int i = 0; i < 32; i++) {
                        uint8_t byte = qs[g * 32 + i];
                        u4[r][g * 64 + i]      = byte & 0x0Fu;
                        u4[r][g * 64 + 32 + i] = byte >> 4;
                    }
                }
            }
            for (int g = 0; g < 4; g++) {
                uint8_t *out = dp + (size_t)(blk * 4 + g) * 160u;
                for (int sub = 0; sub < 2; sub++) {
                    uint8_t *po = out + sub * 64;
                    const int k0 = g * 64 + sub * 32;
                    for (int pair = 0; pair < 2; pair++) {
                        const uint8_t *ra = u4[pair * 2] + k0;
                        const uint8_t *rb = u4[pair * 2 + 1] + k0;
                        uint8_t *pp = po + pair * 32;
                        for (int k = 0; k < 8; k++) {
                            pp[0  + k] = (uint8_t)(ra[0  + k] | (ra[8  + k] << 4));
                            pp[8  + k] = (uint8_t)(rb[0  + k] | (rb[8  + k] << 4));
                            pp[16 + k] = (uint8_t)(ra[16 + k] | (ra[24 + k] << 4));
                            pp[24 + k] = (uint8_t)(rb[16 + k] | (rb[24 + k] << 4));
                        }
                    }
                }
                uint16_t *pa = (uint16_t *)(out + 128);
                uint16_t *pb = (uint16_t *)(out + 144);
                for (int r = 0; r < 4; r++) {
                    pa[r]     = a16[r][2 * g];
                    pa[4 + r] = a16[r][2 * g + 1];
                    pb[r]     = b16[r][2 * g];
                    pb[4 + r] = b16[r][2 * g + 1];
                }
            }
        }
    }
}

static inline void v4_pack_q8_4rows_b2(const int8_t q[4][64], const uint16_t sc[4][2], uint8_t *out) {
    for (int sub = 0; sub < 2; sub++) {
        for (int pair = 0; pair < 2; pair++) {
            int8_t *dst = (int8_t *)(out + sub * 128 + pair * 64);
            const int8_t *ra = q[pair * 2] + sub * 32;
            const int8_t *rb = q[pair * 2 + 1] + sub * 32;
            for (int c = 0; c < 4; c++) {
                memcpy(dst + c * 16 + 0, ra + c * 8, 8);
                memcpy(dst + c * 16 + 8, rb + c * 8, 8);
            }
        }
    }
    uint16_t *ps = (uint16_t *)(out + 256);
    for (int r = 0; r < 4; r++) {
        ps[r]     = sc[r][0];
        ps[4 + r] = sc[r][1];
    }
}

void tripi_v4_pack_q8_0_to_q8i8mm4(const uint8_t *q8_src, int N, int K, uint8_t *dst) {
    if (!q8_src || !dst || N < 4 || K <= 0 || (K % 64) != 0) return;
    const int nb32 = K / 32;
    const int n_b2 = K / 64;
    const size_t row_bytes = (size_t)nb32 * 34u;
    int8_t q4[4][64];
    uint16_t s4[4][2];
    for (int q = 0; q < N / 4; q++) {
        uint8_t *dp = dst + (size_t)q * (size_t)n_b2 * 272u;
        for (int b2 = 0; b2 < n_b2; b2++) {
            for (int r = 0; r < 4; r++) {
                const uint8_t *w0 = q8_src + (size_t)(q * 4 + r) * row_bytes + (size_t)(b2 * 2) * 34u;
                const uint8_t *w1 = w0 + 34u;
                memcpy(&s4[r][0], w0, 2);
                memcpy(&s4[r][1], w1, 2);
                memcpy(q4[r] + 0,  w0 + 2, 32);
                memcpy(q4[r] + 32, w1 + 2, 32);
            }
            v4_pack_q8_4rows_b2(q4, s4, dp + (size_t)b2 * 272u);
        }
    }
}

void tripi_v4_pack_ggml_to_q8i8mm4(const uint8_t *src, int ggml_type, int N, int K, uint8_t *dst) {
    if (!src || !dst || N < 4 || K <= 0 || (K % 64) != 0 ||
        !tripi_ggml_row_type_supported(ggml_type, K)) return;
    const int n_b2 = K / 64;
    const size_t row_bytes = tripi_ggml_row_bytes(ggml_type, K);
    float *tmp = (float *)malloc(4u * (size_t)K * sizeof(float));
    if (!tmp) return;
    int8_t q4[4][64];
    uint16_t s4[4][2];
    for (int q = 0; q < N / 4; q++) {
        for (int r = 0; r < 4; r++) {
            tripi_dequant_row(src + (size_t)(q * 4 + r) * row_bytes, ggml_type, K, tmp + (size_t)r * (size_t)K);
        }
        uint8_t *dp = dst + (size_t)q * (size_t)n_b2 * 272u;
        for (int b2 = 0; b2 < n_b2; b2++) {
            for (int r = 0; r < 4; r++) {
                const float *row_r = tmp + (size_t)r * (size_t)K;
                for (int sub = 0; sub < 2; sub++) {
                    const float *x = row_r + (size_t)b2 * 64u + (size_t)sub * 32u;
                    float amax = 0.0f;
                    for (int i = 0; i < 32; i++) {
                        float a = fabsf(x[i]);
                        if (a > amax) amax = a;
                    }
                    float d  = amax / 127.0f;
                    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    s4[r][sub] = tripi_f32_to_fp16(d);
                    for (int i = 0; i < 32; i++) {
                        int v = (int)lrintf(x[i] * id);
                        if (v > 127) v = 127;
                        else if (v < -127) v = -127;
                        q4[r][sub * 32 + i] = (int8_t)v;
                    }
                }
            }
            v4_pack_q8_4rows_b2(q4, s4, dp + (size_t)b2 * 272u);
        }
    }
    free(tmp);
}

void tripi_v4_pack_q5k_to_q8i8mm4(const uint8_t *q5k_src, int N, int K, uint8_t *dst) {
    tripi_v4_pack_ggml_to_q8i8mm4(q5k_src, TRIPI_GGML_Q5_K, N, K, dst);
}

void tripi_v4_pack_q6k_to_q8i8mm4(const uint8_t *q6k_src, int N, int K, uint8_t *dst) {
    tripi_v4_pack_ggml_to_q8i8mm4(q6k_src, TRIPI_GGML_Q6_K, N, K, dst);
}

void tripi_v4_pack_q3k_to_q3kfast(const uint8_t *q3k_src, int N, int K, uint8_t *dst) {
    if (!q3k_src || !dst || N < 4 || K <= 0 || (K % 256) != 0) return;
    const int nb = K / 256;
    const size_t row_bytes = (size_t)nb * 110u;
    for (int q = 0; q < N / 4; q++) {
        uint8_t *qdst = dst + (size_t)q * (size_t)nb * 464u;
        for (int b = 0; b < nb; b++) {
            uint8_t *blk = qdst + (size_t)b * 464u;
            float   *dp  = (float *)blk;
            int8_t  *scp = (int8_t *)(blk + 16);
            uint8_t *hmp = blk + 80;
            uint8_t *qsp = blk + 208;
            for (int r = 0; r < 4; r++) {
                const uint8_t *wb = q3k_src + (size_t)(q * 4 + r) * row_bytes + (size_t)b * 110u;
                uint16_t hd;
                memcpy(&hd, wb + 108, 2);
                dp[r] = tripi_fp16_to_f32(hd);
                int8_t sc_raw[16];
                tripi_q3k_unpack_sc(wb + 96, sc_raw);
                int8_t *sd = scp + r * 16;
                for (int k = 0; k < 8; k++) {
                    sd[k]     = (int8_t)(sc_raw[2 * k]     - 32);
                    sd[8 + k] = (int8_t)(sc_raw[2 * k + 1] - 32);
                }
                uint8_t *hdst = hmp + r * 32;
                for (int i = 0; i < 32; i++) hdst[i] = (uint8_t)(~wb[i]);
                memcpy(qsp + r * 64, wb + 32, 64);
            }
        }
    }
}

void tripi_v4_pack_iq1m_to_iq1mfast(const uint8_t *iq1m_src, int N, int K, uint8_t *dst) {
    if (!iq1m_src || !dst || N < 4 || K <= 0 || (K % 256) != 0) return;
    const int nb = K / 256;
    const size_t row_bytes = (size_t)nb * 56u;
    TriPiIq1mFastBlk4 *out_blks = (TriPiIq1mFastBlk4 *)dst;
    for (int q = 0; q < N / 4; q++) {
        for (int b = 0; b < nb; b++) {
            TriPiIq1mFastBlk4 *out = &out_blks[(size_t)q * (size_t)nb + (size_t)b];
            memset(out, 0, sizeof(*out));
            for (int ri = 0; ri < 4; ri++) {
                const uint8_t *wb = iq1m_src + (size_t)(q * 4 + ri) * row_bytes + (size_t)b * 56u;
                uint16_t sc[4];
                memcpy(sc, wb + 48, 8);
                out->dh[ri] = (uint16_t)(((sc[0] >> 12) & 0xFu) | (((sc[1] >> 12) & 0xFu) << 4) |
                                         (((sc[2] >> 12) & 0xFu) << 8) | (((sc[3] >> 12) & 0xFu) << 12));
                uint64_t p48 = (uint64_t)(sc[0] & 0xFFFu) | ((uint64_t)(sc[1] & 0xFFFu) << 12) |
                               ((uint64_t)(sc[2] & 0xFFFu) << 24) | ((uint64_t)(sc[3] & 0xFFFu) << 36);
                memcpy(out->sc_p[ri], &p48, 6);
                for (int g = 0; g < 4; g++) {
                    const uint8_t *qs = wb + g * 8;
                    const uint8_t *qh = wb + 32 + g * 4;
                    uint8_t dm = 0;
                    uint8_t tmp[4][16];
                    for (int k = 0; k < 4; k++) {
                        uint32_t h = qh[k];
                        uint32_t i0 = qs[2 * k]     | ((h << 8) & 0x700u);
                        uint32_t i1 = qs[2 * k + 1] | ((h << 4) & 0x700u);
                        if (h & 0x08u) dm |= (uint8_t)(1u << (2 * k + 0));
                        if (h & 0x80u) dm |= (uint8_t)(1u << (2 * k + 1));
                        uint64_t g0 = tripi_iq1s_grid[i0];
                        uint64_t g1 = tripi_iq1s_grid[i1];
                        for (int e = 0; e < 8; e++) {
                            tmp[k][e]     = (uint8_t)((int8_t)((g0 >> (e * 8)) & 0xFFu) + 1);
                            tmp[k][8 + e] = (uint8_t)((int8_t)((g1 >> (e * 8)) & 0xFFu) + 1);
                        }
                    }
                    out->dm[ri][g] = dm;
                    for (int e = 0; e < 16; e++) {
                        out->u[ri][g][e] = (uint8_t)(tmp[0][e] | (tmp[1][e] << 2) | (tmp[2][e] << 4) | (tmp[3][e] << 6));
                    }
                }
            }
        }
    }
}

/* ============================================================================
 * 3. Runtime-Parameterized BF16 Linear, Test MatVec/MatMul, Row Dequant & FWHT
 * ============================================================================ */

void tripi_v4_bf16_linear(
    TriPiRuntime *rt, const uint16_t *w_bf16, int N, int K, int M, const float *x, float *y
) {
    if (!w_bf16 || !x || !y || N <= 0 || K <= 0 || M <= 0 || K > TRIPI_V4_MAX_K) return;
    TriPiV4ActBuf *abuf = (TriPiV4ActBuf *)v4_aligned_calloc(sizeof(TriPiV4ActBuf));
    if (!abuf) return;
    v4_linear_batch(rt, abuf, (const uint8_t *)w_bf16, TRIPI_GGML_BF16, N, K, M, x, y, N);
    free(abuf);
}

double tripi_v4_test_matvec(
    TriPiRuntime *rt, const uint8_t *w, int w_fmt, int N, int K, const float *x, float *y, int reps
) {
    if (!w || !x || !y || N <= 0 || K <= 0 || K > TRIPI_V4_MAX_K || reps <= 0) return -1.0;
    TriPiV4ActBuf *abuf = (TriPiV4ActBuf *)v4_aligned_calloc(sizeof(TriPiV4ActBuf));
    if (!abuf) return -1.0;
    double t0 = v4_now_ms();
    for (int i = 0; i < reps; i++) {
        v4_linear_batch(rt, abuf, w, w_fmt, N, K, 1, x, y, N);
    }
    double dt = (v4_now_ms() - t0) / (double)reps;
    free(abuf);
    return dt;
}

double tripi_v4_test_matmul(
    TriPiRuntime *rt, const uint8_t *w, int w_fmt, int N, int K, int M, const float *x, float *y, int reps
) {
    if (!w || !x || !y || N <= 0 || K <= 0 || K > TRIPI_V4_MAX_K || M <= 0 || reps <= 0) return -1.0;
    TriPiV4ActBuf *abuf = (TriPiV4ActBuf *)v4_aligned_calloc(sizeof(TriPiV4ActBuf));
    if (!abuf) return -1.0;
    double t0 = v4_now_ms();
    for (int i = 0; i < reps; i++) {
        v4_linear_batch(rt, abuf, w, w_fmt, N, K, M, x, y, N);
    }
    double dt = (v4_now_ms() - t0) / (double)reps;
    free(abuf);
    return dt;
}

int tripi_v4_row_type_supported(int ggml_type, int K) {
    return tripi_ggml_row_type_supported(ggml_type, K);
}

static inline void v4_f32_row_to_q8_0(const float *x, int K, int8_t *q_out, uint16_t *d_out) {
    const int nb = K / 32;
    for (int b = 0; b < nb; b++) {
        const float *xb = x + (size_t)b * 32u;
        float amax = 0.0f;
#if defined(__aarch64__)
        float32x4_t vm = vdupq_n_f32(0.0f);
        for (int i = 0; i < 32; i += 4) vm = vmaxq_f32(vm, vabsq_f32(vld1q_f32(xb + i)));
        amax = vmaxvq_f32(vm);
#else
        for (int i = 0; i < 32; i++) {
            float a = fabsf(xb[i]);
            if (a > amax) amax = a;
        }
#endif
        uint16_t du = tripi_f32_to_fp16(amax / 127.0f);
        float df = tripi_fp16_to_f32(du);
        float inv = (df > 0.0f) ? (1.0f / df) : 0.0f;
        d_out[b] = du;
        int8_t *qb = q_out + (size_t)b * 32u;
        for (int i = 0; i < 32; i++) {
            int v = (int)lrintf(xb[i] * inv);
            if (v > 127) v = 127;
            else if (v < -127) v = -127;
            qb[i] = (int8_t)v;
        }
    }
}

static inline void v4_f32_row_to_q8_0_f32s(const float *x, int K, int8_t *q_out, float *d_out) {
    const int nb = K / 32;
    for (int b = 0; b < nb; b++) {
        const float *xb = x + (size_t)b * 32u;
        float amax = 0.0f;
#if defined(__aarch64__)
        float32x4_t vm = vdupq_n_f32(0.0f);
        for (int i = 0; i < 32; i += 4) vm = vmaxq_f32(vm, vabsq_f32(vld1q_f32(xb + i)));
        amax = vmaxvq_f32(vm);
#else
        for (int i = 0; i < 32; i++) {
            float a = fabsf(xb[i]);
            if (a > amax) amax = a;
        }
#endif
        float df = amax / 127.0f;
        float inv = (df > 1e-30f) ? (1.0f / df) : 0.0f;
        d_out[b] = df;
        int8_t *qb = q_out + (size_t)b * 32u;
        for (int i = 0; i < 32; i++) {
            int v = (int)lrintf(xb[i] * inv);
            if (v > 127) v = 127;
            else if (v < -127) v = -127;
            qb[i] = (int8_t)v;
        }
    }
}

typedef struct {
    const uint8_t  *src;
    const uint16_t *bf16_src;
    const int32_t  *row_ids;
    int             type, n_rows, K, mode; /* 0=f32, 1=ggml->q8(f16s), 2=bf16->q8(f16s), 3=ggml->q8(f32s) */
    size_t          rb;
    float          *out_f32;
    int8_t         *out_q;
    uint16_t       *out_d;
    float          *out_d_f32;
    _Atomic int     err;
} TriPiV4RowConvCtx;

static void v4_row_conv_task(int tid, int nt, void *p) {
    TriPiV4RowConvCtx *c = (TriPiV4RowConvCtx *)p;
    const int K = c->K, nb = K / 32;
    int r0 = (int)(((int64_t)c->n_rows * tid) / nt);
    int r1 = (int)(((int64_t)c->n_rows * (tid + 1)) / nt);
    if (r0 >= r1) return;
    float stk_tmp[4096];
    float *heap_tmp = NULL;
    float *tmp = NULL;
    if (c->mode != 0) {
        if (K <= 4096) {
            tmp = stk_tmp;
        } else {
            heap_tmp = (float *)malloc((size_t)K * sizeof(float));
            if (!heap_tmp) {
                atomic_store_explicit(&c->err, -1, memory_order_relaxed);
                return;
            }
            tmp = heap_tmp;
        }
    }
    for (int i = r0; i < r1; i++) {
        int sr = c->row_ids ? c->row_ids[i] : i;
        if (c->mode == 0) {
            tripi_dequant_row(c->src + (size_t)sr * c->rb, c->type, K, c->out_f32 + (size_t)i * (size_t)K);
        } else if (c->mode == 1) {
            tripi_dequant_row(c->src + (size_t)sr * c->rb, c->type, K, tmp);
            v4_f32_row_to_q8_0(tmp, K, c->out_q + (size_t)i * (size_t)K, c->out_d + (size_t)i * (size_t)nb);
        } else if (c->mode == 3) {
            tripi_dequant_row(c->src + (size_t)sr * c->rb, c->type, K, tmp);
            v4_f32_row_to_q8_0_f32s(tmp, K, c->out_q + (size_t)i * (size_t)K, c->out_d_f32 + (size_t)i * (size_t)nb);
        } else {
            const uint16_t *bs = c->bf16_src + (size_t)sr * (size_t)K;
            for (int j = 0; j < K; j++) tmp[j] = tripi_bf16_to_f32(bs[j]);
            v4_f32_row_to_q8_0(tmp, K, c->out_q + (size_t)i * (size_t)K, c->out_d + (size_t)i * (size_t)nb);
        }
    }
    free(heap_tmp);
}

void tripi_v4_dequant_rows_f32(
    TriPiRuntime *rt, const uint8_t *src, int type,
    const int32_t *row_ids, int n_rows, int K, float *out_f32
) {
    if (!src || !out_f32 || n_rows <= 0 || K <= 0 || !tripi_ggml_row_type_supported(type, K)) return;
    TriPiV4RowConvCtx c = {
        src, NULL, row_ids, type, n_rows, K, 0,
        tripi_ggml_row_bytes(type, K), out_f32, NULL, NULL, NULL, 0
    };
    if (n_rows >= 32 && rt && tripi_runtime_get_active_threads(rt) > 1) {
        tripi_v4_parallel(rt, v4_row_conv_task, &c);
    } else {
        v4_row_conv_task(0, 1, &c);
    }
}

int tripi_v4_dequant_rows_to_q8(
    TriPiRuntime *rt, const uint8_t *src, int type,
    const int32_t *row_ids, int n_rows, int K, int8_t *out_q, uint16_t *out_d
) {
    if (!src || !out_q || !out_d || n_rows <= 0 || K <= 0 || (K % 32) != 0 ||
        !tripi_ggml_row_type_supported(type, K)) return -1;
    TriPiV4RowConvCtx c = {
        src, NULL, row_ids, type, n_rows, K, 1,
        tripi_ggml_row_bytes(type, K), NULL, out_q, out_d, NULL, 0
    };
    if (n_rows >= 32 && rt && tripi_runtime_get_active_threads(rt) > 1) {
        tripi_v4_parallel(rt, v4_row_conv_task, &c);
    } else {
        v4_row_conv_task(0, 1, &c);
    }
    return atomic_load_explicit(&c.err, memory_order_relaxed);
}

int tripi_v4_dequant_rows_to_q8_f32s(
    TriPiRuntime *rt, const uint8_t *src, int type,
    const int32_t *row_ids, int n_rows, int K, int8_t *out_q, float *out_d
) {
    if (!src || !out_q || !out_d || n_rows <= 0 || K <= 0 || (K % 32) != 0 ||
        !tripi_ggml_row_type_supported(type, K)) return -1;
    TriPiV4RowConvCtx c = {
        src, NULL, row_ids, type, n_rows, K, 3,
        tripi_ggml_row_bytes(type, K), NULL, out_q, NULL, out_d, 0
    };
    if (n_rows >= 32 && rt && tripi_runtime_get_active_threads(rt) > 1) {
        tripi_v4_parallel(rt, v4_row_conv_task, &c);
    } else {
        v4_row_conv_task(0, 1, &c);
    }
    return atomic_load_explicit(&c.err, memory_order_relaxed);
}

int tripi_v4_bf16_to_q8(
    TriPiRuntime *rt, const uint16_t *src,
    const int32_t *row_ids, int n_rows, int K, int8_t *out_q, uint16_t *out_d
) {
    if (!src || !out_q || !out_d || n_rows <= 0 || K <= 0 || (K % 32) != 0) return -1;
    TriPiV4RowConvCtx c = {
        NULL, src, row_ids, 0, n_rows, K, 2,
        0, NULL, out_q, out_d, NULL, 0
    };
    if (n_rows >= 32 && rt && tripi_runtime_get_active_threads(rt) > 1) {
        tripi_v4_parallel(rt, v4_row_conv_task, &c);
    } else {
        v4_row_conv_task(0, 1, &c);
    }
    return atomic_load_explicit(&c.err, memory_order_relaxed);
}

typedef struct {
    float       *x;
    const float *signs;
    int          n_rows, K, bs;
} TriPiV4FwhtCtx;

static void v4_fwht_rows_task(int tid, int nt, void *p) {
    TriPiV4FwhtCtx *c = (TriPiV4FwhtCtx *)p;
    const int K = c->K, bs = c->bs;
    for (int t = tid; t < c->n_rows; t += nt) {
        float *dr = c->x + (size_t)t * (size_t)K;
        if (c->signs) {
            int i = 0;
#if defined(__aarch64__)
            for (; i + 4 <= K; i += 4) {
                vst1q_f32(dr + i, vmulq_f32(vld1q_f32(dr + i), vld1q_f32(c->signs + i)));
            }
#endif
            for (; i < K; i++) dr[i] *= c->signs[i];
        }
        tripi_fwht_f32_inplace(dr, K, bs);
    }
}

void tripi_v4_fwht_rows_f32(
    TriPiRuntime *rt, float *x, int n_rows, int K, int block_size, const float *signs_opt
) {
    if (!x || block_size <= 1 || n_rows <= 0 || K <= 0) return;
    TriPiV4FwhtCtx c = { x, signs_opt, n_rows, K, block_size };
    if (n_rows >= 4 && rt && tripi_runtime_get_active_threads(rt) > 1) {
        tripi_v4_parallel(rt, v4_fwht_rows_task, &c);
    } else {
        v4_fwht_rows_task(0, 1, &c);
    }
}

/* ============================================================================
 * 4. Zhouyi V3 NPU DDR <-> Cortex-A720 Cache-Coherent Bridge
 * ============================================================================ */

#if defined(__aarch64__)
typedef struct {
    uintptr_t base;
    size_t    n_lines;
    int       is_clean;
} TriPiV4CacheCtx;

static void v4_cache_task(int tid, int nt, void *p) {
    TriPiV4CacheCtx *c = (TriPiV4CacheCtx *)p;
    size_t l0 = (c->n_lines * (size_t)tid) / (size_t)nt;
    size_t l1 = (c->n_lines * (size_t)(tid + 1)) / (size_t)nt;
    uintptr_t a = c->base + l0 * 64u;
    uintptr_t end = c->base + l1 * 64u;
    if (!c->is_clean) {
        for (; a < end; a += 64u) __asm__ volatile("dc civac, %0" :: "r"(a) : "memory");
    } else {
        for (; a < end; a += 64u) __asm__ volatile("dc cvac, %0" :: "r"(a) : "memory");
    }
    __asm__ volatile("dsb sy" ::: "memory");
}
#endif

void tripi_v4_npu_inval(TriPiRuntime *rt, void *ptr, size_t nbytes) {
    if (!ptr || nbytes == 0) return;
#if defined(__aarch64__)
    uintptr_t a = (uintptr_t)ptr & ~(uintptr_t)63u;
    uintptr_t end = ((uintptr_t)ptr + nbytes + 63u) & ~(uintptr_t)63u;
    size_t n_lines = (end - a) / 64u;
    if (n_lines >= 512u && rt && tripi_runtime_get_active_threads(rt) > 1) {
        TriPiV4CacheCtx c = { a, n_lines, 0 };
        tripi_v4_parallel(rt, v4_cache_task, &c);
    } else {
        for (; a < end; a += 64u) __asm__ volatile("dc civac, %0" :: "r"(a) : "memory");
        __asm__ volatile("dsb sy" ::: "memory");
    }
#else
    (void)rt;
#endif
}

void tripi_v4_npu_clean(TriPiRuntime *rt, void *ptr, size_t nbytes) {
    if (!ptr || nbytes == 0) return;
#if defined(__aarch64__)
    uintptr_t a = (uintptr_t)ptr & ~(uintptr_t)63u;
    uintptr_t end = ((uintptr_t)ptr + nbytes + 63u) & ~(uintptr_t)63u;
    size_t n_lines = (end - a) / 64u;
    if (n_lines >= 512u && rt && tripi_runtime_get_active_threads(rt) > 1) {
        TriPiV4CacheCtx c = { a, n_lines, 1 };
        tripi_v4_parallel(rt, v4_cache_task, &c);
    } else {
        for (; a < end; a += 64u) __asm__ volatile("dc cvac, %0" :: "r"(a) : "memory");
        __asm__ volatile("dsb sy" ::: "memory");
    }
#else
    (void)rt;
#endif
}

typedef struct {
    float       *npu_va;
    const float *cpu_src;
    int          n_elems;
} TriPiV4NpuAddCtx;

static void v4_npu_add_task(int tid, int nt, void *p) {
    TriPiV4NpuAddCtx *c = (TriPiV4NpuAddCtx *)p;
    int i0 = (((c->n_elems / 16) * tid) / nt) * 16;
    int i1 = (tid == nt - 1) ? c->n_elems : ((((c->n_elems / 16) * (tid + 1)) / nt) * 16);
    if (i0 >= i1) return;
#if defined(__aarch64__)
    uintptr_t a = (uintptr_t)(c->npu_va + i0) & ~(uintptr_t)63u;
    uintptr_t end = ((uintptr_t)(c->npu_va + i1) + 63u) & ~(uintptr_t)63u;
    for (uintptr_t p0 = a; p0 < end; p0 += 64u) __asm__ volatile("dc civac, %0" :: "r"(p0) : "memory");
    __asm__ volatile("dsb sy" ::: "memory");
    int i = i0;
    for (; i + 16 <= i1; i += 16) {
        float32x4x4_t n4 = vld1q_f32_x4(c->npu_va + i);
        float32x4x4_t s4 = vld1q_f32_x4(c->cpu_src + i);
        n4.val[0] = vaddq_f32(n4.val[0], s4.val[0]);
        n4.val[1] = vaddq_f32(n4.val[1], s4.val[1]);
        n4.val[2] = vaddq_f32(n4.val[2], s4.val[2]);
        n4.val[3] = vaddq_f32(n4.val[3], s4.val[3]);
        vst1q_f32_x4(c->npu_va + i, n4);
    }
    for (; i + 4 <= i1; i += 4) {
        vst1q_f32(c->npu_va + i, vaddq_f32(vld1q_f32(c->npu_va + i), vld1q_f32(c->cpu_src + i)));
    }
    for (; i < i1; i++) c->npu_va[i] += c->cpu_src[i];
    for (uintptr_t p0 = a; p0 < end; p0 += 64u) __asm__ volatile("dc cvac, %0" :: "r"(p0) : "memory");
    __asm__ volatile("dsb sy" ::: "memory");
#else
    for (int i = i0; i < i1; i++) c->npu_va[i] += c->cpu_src[i];
#endif
}

void tripi_v4_npu_add_f32(TriPiRuntime *rt, float *npu_va, const float *cpu_src, int n_elems) {
    if (!npu_va || !cpu_src || n_elems <= 0) return;
    TriPiV4NpuAddCtx c = { npu_va, cpu_src, n_elems };
    if (n_elems >= 4096 && rt && tripi_runtime_get_active_threads(rt) > 1) {
        tripi_v4_parallel(rt, v4_npu_add_task, &c);
    } else {
        v4_npu_add_task(0, 1, &c);
    }
}

/* ============================================================================
 * 5. Vectorized Batched Stochastic Speculative Verify (oMLX PR #6203 analog)
 * ============================================================================ */

#define TRIPI_V4_STOCH_MAX_SUP 256

typedef struct {
    int     n_sup;
    int     exact;
    float   row_max;
    float   inv_sum_exp;
    float   z_cut;
    float   nuc_inv;
    int32_t ids[TRIPI_V4_STOCH_MAX_SUP];
    float   probs[TRIPI_V4_STOCH_MAX_SUP];
} TriPiV4StochRowSup;

typedef struct {
    int                 is_f16;
    const void         *logits;
    int                 V, K_stride, total_rows;
    const int32_t      *row_req;
    const int32_t      *row_pos;
    const float        *temps;
    const int32_t      *top_ks;
    const float        *top_ps;
    TriPiV4StochRowSup *sups;
    _Atomic int         next_row;
} TriPiV4StochPrepCtx;

static inline int v4_cand_worse(float va, int32_t ia, float vb, int32_t ib) {
    int na = isnan(va), nb = isnan(vb);
    if (na != nb) return na;
    if (na) return ia > ib;
    return (va < vb) || (va == vb && ia > ib);
}

static inline void v4_minheap_down(float *vals, int32_t *ids, int k, int idx) {
    while (1) {
        int l = 2 * idx + 1, r = l + 1, sm = idx;
        if (l < k && v4_cand_worse(vals[l], ids[l], vals[sm], ids[sm])) sm = l;
        if (r < k && v4_cand_worse(vals[r], ids[r], vals[sm], ids[sm])) sm = r;
        if (sm == idx) break;
        float tv = vals[idx]; vals[idx] = vals[sm]; vals[sm] = tv;
        int32_t ti = ids[idx]; ids[idx] = ids[sm]; ids[sm] = ti;
        idx = sm;
    }
}

static inline float v4_xorshift_f32(uint64_t *st) {
    uint64_t x = *st;
    if (x == 0) x = 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return (float)((x * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f);
}

static inline float v4_row_logit(int is_f16, const void *logits, int row_idx, int V, int tok) {
    if (is_f16) {
        return tripi_fp16_to_f32(((const uint16_t *)logits)[(size_t)row_idx * (size_t)V + (size_t)tok]);
    }
    return ((const float *)logits)[(size_t)row_idx * (size_t)V + (size_t)tok];
}

static void v4_find_exact_nucleus_cut(
    int is_f16, const void *logits, int row_idx, int V,
    float rmax, float inv_t, float inv_sum_exp, float top_p,
    float hi_init, float *out_zcut, float *out_nuc_inv
) {
    if (top_p <= 0.0f || top_p >= 1.0f) {
        *out_zcut = -1e30f;
        *out_nuc_inv = 1.0f;
        return;
    }
    float lo = rmax - 40.0f / inv_t;
    float hi = hi_init;
    float best_cut = lo, best_mass = 1.0f;
    for (int it = 0; it < 20; it++) {
        float mid = 0.5f * (lo + hi);
        double mass = 0.0;
        if (is_f16) {
            const uint16_t *row = ((const uint16_t *)logits) + (size_t)row_idx * (size_t)V;
            for (int i = 0; i < V; i++) {
                float fv = tripi_fp16_to_f32(row[i]);
                if (fv >= mid) mass += (double)expf((fv - rmax) * inv_t) * (double)inv_sum_exp;
            }
        } else {
            const float *row = ((const float *)logits) + (size_t)row_idx * (size_t)V;
            for (int i = 0; i < V; i++) {
                if (row[i] >= mid) mass += (double)expf((row[i] - rmax) * inv_t) * (double)inv_sum_exp;
            }
        }
        if (mass >= (double)top_p) {
            best_cut = mid;
            best_mass = (float)mass;
            lo = mid;
        } else {
            hi = mid;
        }
    }
    *out_zcut = best_cut;
    *out_nuc_inv = (best_mass > 1e-12f) ? (1.0f / best_mass) : 1.0f;
}

static void v4_stoch_prep_task(int tid, int nt, void *p) {
    TriPiV4StochPrepCtx *c = (TriPiV4StochPrepCtx *)p;
    const int V = c->V;
    (void)tid;
    (void)nt;
    float   h_vals[TRIPI_V4_STOCH_MAX_SUP];
    int32_t h_ids[TRIPI_V4_STOCH_MAX_SUP];

    while (1) {
        int r = atomic_fetch_add_explicit(&c->next_row, 1, memory_order_relaxed);
        if (r >= c->total_rows) break;
        const int b = c->row_req[r];
        const int k_pos = c->row_pos[r];
        const int row_idx = b * c->K_stride + k_pos;
        const float temp = (c->temps[b] > 1e-5f) ? c->temps[b] : 1e-5f;
        const float inv_t = 1.0f / temp;
        const int tk_in = c->top_ks[b];
        const float top_p = c->top_ps[b];
        const int is_topk = (tk_in > 0 && tk_in <= TRIPI_V4_STOCH_MAX_SUP);
        const int K = is_topk ? tk_in : TRIPI_V4_STOCH_MAX_SUP;
        const int k_eff = (K < V) ? K : V;

        /* 1. Single-pass Top-K extraction */
        if (c->is_f16) {
#if defined(__aarch64__)
            const __fp16 *row = ((const __fp16 *)c->logits) + (size_t)row_idx * (size_t)V;
            for (int i = 0; i < k_eff; i++) { h_vals[i] = (float)row[i]; h_ids[i] = i; }
            for (int i = k_eff / 2 - 1; i >= 0; i--) v4_minheap_down(h_vals, h_ids, k_eff, i);
            float thresh = h_vals[0];
            __fp16 thresh16 = (__fp16)thresh;
            int i = k_eff;
            for (; i + 16 <= V; i += 16) {
                float16x8_t v0 = vld1q_f16(row + i);
                float16x8_t v1 = vld1q_f16(row + i + 8);
                __fp16 bmax = vmaxvq_f16(vmaxq_f16(v0, v1));
                if (bmax <= thresh16) continue;
                for (int j = 0; j < 16; j++) {
                    float val = (float)row[i + j];
                    if (v4_cand_worse(h_vals[0], h_ids[0], val, i + j)) {
                        h_vals[0] = val; h_ids[0] = i + j;
                        v4_minheap_down(h_vals, h_ids, k_eff, 0);
                        thresh = h_vals[0]; thresh16 = (__fp16)thresh;
                    }
                }
            }
            for (; i < V; i++) {
                float val = (float)row[i];
                if (v4_cand_worse(h_vals[0], h_ids[0], val, i)) {
                    h_vals[0] = val; h_ids[0] = i;
                    v4_minheap_down(h_vals, h_ids, k_eff, 0);
                    thresh = h_vals[0];
                }
            }
#else
            const uint16_t *row = ((const uint16_t *)c->logits) + (size_t)row_idx * (size_t)V;
            for (int i = 0; i < k_eff; i++) { h_vals[i] = tripi_fp16_to_f32(row[i]); h_ids[i] = i; }
            for (int i = k_eff / 2 - 1; i >= 0; i--) v4_minheap_down(h_vals, h_ids, k_eff, i);
            for (int i = k_eff; i < V; i++) {
                float val = tripi_fp16_to_f32(row[i]);
                if (v4_cand_worse(h_vals[0], h_ids[0], val, i)) {
                    h_vals[0] = val; h_ids[0] = i;
                    v4_minheap_down(h_vals, h_ids, k_eff, 0);
                }
            }
#endif
        } else {
            const float *row = ((const float *)c->logits) + (size_t)row_idx * (size_t)V;
            for (int i = 0; i < k_eff; i++) { h_vals[i] = row[i]; h_ids[i] = i; }
            for (int i = k_eff / 2 - 1; i >= 0; i--) v4_minheap_down(h_vals, h_ids, k_eff, i);
            int i = k_eff;
#if defined(__aarch64__)
            float thresh = h_vals[0];
            for (; i + 16 <= V; i += 16) {
                float32x4_t m0 = vmaxq_f32(vld1q_f32(row + i),      vld1q_f32(row + i + 4));
                float32x4_t m1 = vmaxq_f32(vld1q_f32(row + i + 8),  vld1q_f32(row + i + 12));
                if (vmaxvq_f32(vmaxq_f32(m0, m1)) <= thresh) continue;
                for (int j = 0; j < 16; j++) {
                    float val = row[i + j];
                    if (v4_cand_worse(h_vals[0], h_ids[0], val, i + j)) {
                        h_vals[0] = val; h_ids[0] = i + j;
                        v4_minheap_down(h_vals, h_ids, k_eff, 0);
                        thresh = h_vals[0];
                    }
                }
            }
#endif
            for (; i < V; i++) {
                float val = row[i];
                if (v4_cand_worse(h_vals[0], h_ids[0], val, i)) {
                    h_vals[0] = val; h_ids[0] = i;
                    v4_minheap_down(h_vals, h_ids, k_eff, 0);
                }
            }
        }

        /* 2. Sort top k_eff descending via heap extraction */
        for (int end = k_eff - 1; end > 0; end--) {
            float tv = h_vals[0]; h_vals[0] = h_vals[end]; h_vals[end] = tv;
            int32_t ti = h_ids[0]; h_ids[0] = h_ids[end]; h_ids[end] = ti;
            v4_minheap_down(h_vals, h_ids, end, 0);
        }

        TriPiV4StochRowSup *sup = &c->sups[r];
        const float rmax = h_vals[0];
        sup->row_max = rmax;
        sup->z_cut = -1e30f;
        sup->nuc_inv = 1.0f;

        if (!isfinite(rmax)) {
            sup->ids[0] = h_ids[0];
            sup->probs[0] = 1.0f;
            sup->n_sup = 1;
            sup->exact = 1;
            sup->inv_sum_exp = 1.0f;
            continue;
        }

        if (is_topk) {
            float sum = 0.0f;
            for (int i = 0; i < k_eff; i++) {
                float e = isnan(h_vals[i]) ? 0.0f : expf((h_vals[i] - rmax) * inv_t);
                if (!isfinite(e)) e = 0.0f;
                sup->ids[i] = h_ids[i];
                sup->probs[i] = e;
                sum += e;
            }
            if (!(sum > 0.0f) || !isfinite(sum)) {
                sup->ids[0] = h_ids[0];
                sup->probs[0] = 1.0f;
                sup->n_sup = 1;
                sup->exact = 1;
                sup->inv_sum_exp = 1.0f;
                continue;
            }
            float inv = 1.0f / sum;
            for (int i = 0; i < k_eff; i++) sup->probs[i] *= inv;

            int keep = k_eff;
            if (top_p > 0.0f && top_p < 1.0f) {
                float cum = 0.0f;
                keep = 0;
                for (int i = 0; i < k_eff; i++) {
                    cum += sup->probs[i];
                    keep = i + 1;
                    if (cum >= top_p) break;
                }
                float rinv = 1.0f / (cum > 0.0f ? cum : 1.0f);
                for (int i = 0; i < keep; i++) sup->probs[i] *= rinv;
            }
            sup->n_sup = keep;
            sup->exact = 1;
            sup->inv_sum_exp = inv;
        } else {
            float tot = 0.0f;
#if defined(__aarch64__)
            float32x4_t vrm = vdupq_n_f32(rmax);
            float32x4_t vit = vdupq_n_f32(inv_t);
            float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
            float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f);
            int i = 0;
            if (c->is_f16) {
                const __fp16 *row = ((const __fp16 *)c->logits) + (size_t)row_idx * (size_t)V;
                for (; i + 16 <= V; i += 16) {
                    float16x8_t h0 = vld1q_f16(row + i);
                    float16x8_t h1 = vld1q_f16(row + i + 8);
                    acc0 = vaddq_f32(acc0, tripi_fast_exp_f32x4(vmulq_f32(vsubq_f32(vcvt_f32_f16(vget_low_f16(h0)),  vrm), vit)));
                    acc1 = vaddq_f32(acc1, tripi_fast_exp_f32x4(vmulq_f32(vsubq_f32(vcvt_f32_f16(vget_high_f16(h0)), vrm), vit)));
                    acc2 = vaddq_f32(acc2, tripi_fast_exp_f32x4(vmulq_f32(vsubq_f32(vcvt_f32_f16(vget_low_f16(h1)),  vrm), vit)));
                    acc3 = vaddq_f32(acc3, tripi_fast_exp_f32x4(vmulq_f32(vsubq_f32(vcvt_f32_f16(vget_high_f16(h1)), vrm), vit)));
                }
                tot = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
                for (; i < V; i++) tot += expf(((float)row[i] - rmax) * inv_t);
                if (!(tot > 0.0f) || !isfinite(tot)) {
                    tot = 0.0f;
                    for (int j = 0; j < V; j++) {
                        float fv = (float)row[j];
                        if (!isnan(fv)) {
                            float e = expf((fv - rmax) * inv_t);
                            if (isfinite(e)) tot += e;
                        }
                    }
                }
            } else {
                const float *row = ((const float *)c->logits) + (size_t)row_idx * (size_t)V;
                for (; i + 16 <= V; i += 16) {
                    acc0 = vaddq_f32(acc0, tripi_fast_exp_f32x4(vmulq_f32(vsubq_f32(vld1q_f32(row + i),      vrm), vit)));
                    acc1 = vaddq_f32(acc1, tripi_fast_exp_f32x4(vmulq_f32(vsubq_f32(vld1q_f32(row + i + 4),  vrm), vit)));
                    acc2 = vaddq_f32(acc2, tripi_fast_exp_f32x4(vmulq_f32(vsubq_f32(vld1q_f32(row + i + 8),  vrm), vit)));
                    acc3 = vaddq_f32(acc3, tripi_fast_exp_f32x4(vmulq_f32(vsubq_f32(vld1q_f32(row + i + 12), vrm), vit)));
                }
                tot = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
                for (; i < V; i++) tot += expf((row[i] - rmax) * inv_t);
                if (!(tot > 0.0f) || !isfinite(tot)) {
                    tot = 0.0f;
                    for (int j = 0; j < V; j++) {
                        float fv = row[j];
                        if (!isnan(fv)) {
                            float e = expf((fv - rmax) * inv_t);
                            if (isfinite(e)) tot += e;
                        }
                    }
                }
            }
#else
            if (c->is_f16) {
                const uint16_t *row = ((const uint16_t *)c->logits) + (size_t)row_idx * (size_t)V;
                for (int j = 0; j < V; j++) {
                    float fv = tripi_fp16_to_f32(row[j]);
                    if (!isnan(fv)) {
                        float e = expf((fv - rmax) * inv_t);
                        if (isfinite(e)) tot += e;
                    }
                }
            } else {
                const float *row = ((const float *)c->logits) + (size_t)row_idx * (size_t)V;
                for (int j = 0; j < V; j++) {
                    float fv = row[j];
                    if (!isnan(fv)) {
                        float e = expf((fv - rmax) * inv_t);
                        if (isfinite(e)) tot += e;
                    }
                }
            }
#endif
            if (!(tot > 0.0f) || !isfinite(tot)) {
                sup->ids[0] = h_ids[0];
                sup->probs[0] = 1.0f;
                sup->n_sup = 1;
                sup->exact = 1;
                sup->inv_sum_exp = 1.0f;
                continue;
            }
            sup->inv_sum_exp = 1.0f / tot;
            float cum = 0.0f;
            int keep = 0;
            const float tp = (top_p > 0.0f && top_p < 1.0f) ? top_p : 1.0f;
            for (int k = 0; k < k_eff; k++) {
                float e = isnan(h_vals[k]) ? 0.0f : expf((h_vals[k] - rmax) * inv_t);
                if (!isfinite(e)) e = 0.0f;
                float p_val = e * sup->inv_sum_exp;
                sup->ids[k] = h_ids[k];
                sup->probs[k] = p_val;
                cum += p_val;
                keep = k + 1;
                if (tp < 1.0f && cum >= tp) break;
            }
            if ((tp < 1.0f && cum >= tp) || k_eff == V) {
                sup->exact = 1;
                float rinv = 1.0f / (cum > 0.0f ? cum : 1.0f);
                for (int k = 0; k < keep; k++) sup->probs[k] *= rinv;
                sup->n_sup = keep;
            } else {
                sup->exact = 0;
                sup->n_sup = k_eff;
                v4_find_exact_nucleus_cut(c->is_f16, c->logits, row_idx, V, rmax, inv_t,
                                          sup->inv_sum_exp, tp, h_vals[k_eff - 1], &sup->z_cut, &sup->nuc_inv);
            }
        }
    }
}

static float v4_lookup_q(
    int32_t tok, int32_t draft_tok, const int32_t *q_ids, const float *q_probs, int Q_width
) {
    if (!q_ids || !q_probs || Q_width <= 0) return (tok == draft_tok) ? 1.0f : 0.0f;
    float qv = 0.0f;
    for (int m = 0; m < Q_width; m++) {
        if (q_ids[m] == tok) qv += q_probs[m];
    }
    return qv;
}

static int32_t v4_sample_full_vocab_exact(
    int is_f16, const void *logits, int row_idx, int V,
    const TriPiV4StochRowSup *sup, float inv_t,
    int subtract_q, int32_t draft_tok, const int32_t *q_ids, const float *q_probs, int Q_width,
    uint64_t *rng_st
) {
    double rsum = 0.0;
    for (int v = 0; v < V; v++) {
        float z = v4_row_logit(is_f16, logits, row_idx, V, v);
        if (isnan(z) || z < sup->z_cut) continue;
        float pv = expf((z - sup->row_max) * inv_t) * sup->inv_sum_exp * sup->nuc_inv;
        if (!isfinite(pv)) continue;
        if (subtract_q) {
            pv -= v4_lookup_q(v, draft_tok, q_ids, q_probs, Q_width);
            if (pv < 0.0f) pv = 0.0f;
        }
        rsum += (double)pv;
    }
    if (!(rsum > 1e-12) || !isfinite(rsum)) return sup->ids[0];
    double target = (double)v4_xorshift_f32(rng_st) * rsum;
    double acc = 0.0;
    int32_t last_ok = sup->ids[0];
    for (int v = 0; v < V; v++) {
        float z = v4_row_logit(is_f16, logits, row_idx, V, v);
        if (isnan(z) || z < sup->z_cut) continue;
        float pv = expf((z - sup->row_max) * inv_t) * sup->inv_sum_exp * sup->nuc_inv;
        if (!isfinite(pv)) continue;
        if (subtract_q) {
            pv -= v4_lookup_q(v, draft_tok, q_ids, q_probs, Q_width);
            if (pv < 0.0f) pv = 0.0f;
        }
        if (pv > 0.0f) {
            last_ok = v;
            acc += (double)pv;
            if (acc >= target) return v;
        }
    }
    return last_ok;
}

static int v4_verify_stochastic_batch_impl(
    TriPiRuntime *rt,
    int is_f16, int B, int V, int K_stride, int K_max, int Q_width,
    const void *logits,
    const int32_t *k_draft, const int32_t *draft_toks,
    const int32_t *draft_q_ids_opt, const float *draft_q_probs_opt,
    const float *temps, const int32_t *top_ks, const float *top_ps,
    uint64_t *rng_states, int32_t *out_n_accepted, int32_t *out_bonus_tok
) {
    if (B <= 0 || V <= 0 || K_stride <= 0 || K_max < 0 || !logits || !k_draft || !draft_toks ||
        !temps || !top_ks || !top_ps || !rng_states || !out_n_accepted || !out_bonus_tok) {
        return -1;
    }
    if ((draft_q_ids_opt != NULL) != (draft_q_probs_opt != NULL)) return -2;
    if (B > INT_MAX - 1) return -5;
    int total_rows = 0;
    for (int b = 0; b < B; b++) {
        if (k_draft[b] < 0 || k_draft[b] > K_max || k_draft[b] >= K_stride) return -3;
        if (top_ks[b] < 0 || top_ks[b] > TRIPI_V4_STOCH_MAX_SUP) return -4;
        if (k_draft[b] > INT_MAX - 1 - total_rows) return -5;
        total_rows += (k_draft[b] + 1);
    }
    int32_t row_req_s[64], row_pos_s[64], req_off_s[17];
    TriPiV4StochRowSup sups_s[64];
    const int use_heap = (total_rows > 64 || B > 16);
    int32_t *row_req = row_req_s;
    int32_t *row_pos = row_pos_s;
    int32_t *req_off = req_off_s;
    TriPiV4StochRowSup *sups = sups_s;
    if (use_heap) {
        const size_t n_rows = (size_t)total_rows;
        const size_t n_off  = (size_t)B + 1u;
        if (n_rows > SIZE_MAX / sizeof(TriPiV4StochRowSup) ||
            n_rows > SIZE_MAX / sizeof(int32_t) ||
            n_off  > SIZE_MAX / sizeof(int32_t)) {
            return -5;
        }
        row_req = (int32_t *)malloc(n_rows * sizeof(int32_t));
        row_pos = (int32_t *)malloc(n_rows * sizeof(int32_t));
        req_off = (int32_t *)malloc(n_off  * sizeof(int32_t));
        sups    = (TriPiV4StochRowSup *)malloc(n_rows * sizeof(TriPiV4StochRowSup));
        if (!row_req || !row_pos || !req_off || !sups) {
            free(row_req);
            free(row_pos);
            free(req_off);
            free(sups);
            return -5;
        }
    }
    int cur = 0;
    for (int b = 0; b < B; b++) {
        req_off[b] = cur;
        for (int j = 0; j <= k_draft[b]; j++) {
            row_req[cur] = b;
            row_pos[cur] = j;
            cur++;
        }
    }
    req_off[B] = cur;

    TriPiV4StochPrepCtx pc;
    pc.is_f16     = is_f16;
    pc.logits     = logits;
    pc.V          = V;
    pc.K_stride   = K_stride;
    pc.total_rows = total_rows;
    pc.row_req    = row_req;
    pc.row_pos    = row_pos;
    pc.temps      = temps;
    pc.top_ks     = top_ks;
    pc.top_ps     = top_ps;
    pc.sups       = sups;
    atomic_store_explicit(&pc.next_row, 0, memory_order_relaxed);
    if (total_rows >= 2 && rt && tripi_runtime_get_active_threads(rt) > 1) {
        tripi_v4_parallel(rt, v4_stoch_prep_task, &pc);
    } else {
        v4_stoch_prep_task(0, 1, &pc);
    }

    for (int b = 0; b < B; b++) {
        const int kd = k_draft[b];
        const int base_r = req_off[b];
        const float temp = (temps[b] > 1e-5f) ? temps[b] : 1e-5f;
        const float inv_t = 1.0f / temp;
        const int32_t *dtoks = draft_toks + (size_t)b * (size_t)K_max;
        int n_acc = 0;
        int32_t bonus = sups[base_r].ids[0];
        int rejected = 0;
        for (int j = 0; j < kd; j++) {
            const TriPiV4StochRowSup *sup = &sups[base_r + j];
            const int row_idx = b * K_stride + j;
            const int32_t x = dtoks[j];
            const int32_t *q_ids = (draft_q_ids_opt && Q_width > 0)
                ? (draft_q_ids_opt + ((size_t)b * (size_t)K_max + (size_t)j) * (size_t)Q_width) : NULL;
            const float *q_prb = (draft_q_probs_opt && Q_width > 0)
                ? (draft_q_probs_opt + ((size_t)b * (size_t)K_max + (size_t)j) * (size_t)Q_width) : NULL;
            const float qx = v4_lookup_q(x, x, q_ids, q_prb, Q_width);

            float px = 0.0f;
            if (sup->exact) {
                for (int k = 0; k < sup->n_sup; k++) {
                    if (sup->ids[k] == x) { px = sup->probs[k]; break; }
                }
            } else if (x >= 0 && x < V) {
                float zx = v4_row_logit(is_f16, logits, row_idx, V, x);
                if (zx >= sup->z_cut) px = expf((zx - sup->row_max) * inv_t) * sup->inv_sum_exp * sup->nuc_inv;
            }

            const float u = v4_xorshift_f32(&rng_states[b]);
            if (px > 0.0f && (qx <= 0.0f || px >= qx || u * qx < px)) {
                n_acc++;
            } else {
                if (sup->exact) {
                    float rsum = 0.0f;
                    float rprob[TRIPI_V4_STOCH_MAX_SUP];
                    for (int k = 0; k < sup->n_sup; k++) {
                        float rp = sup->probs[k] - v4_lookup_q(sup->ids[k], x, q_ids, q_prb, Q_width);
                        if (rp < 0.0f) rp = 0.0f;
                        rprob[k] = rp;
                        rsum += rp;
                    }
                    const float u2 = v4_xorshift_f32(&rng_states[b]);
                    if (rsum > 1e-12f) {
                        float target = u2 * rsum, acc = 0.0f;
                        bonus = sup->ids[sup->n_sup - 1];
                        for (int k = 0; k < sup->n_sup; k++) {
                            acc += rprob[k];
                            if (acc >= target) { bonus = sup->ids[k]; break; }
                        }
                    } else {
                        bonus = sup->ids[0];
                    }
                } else {
                    bonus = v4_sample_full_vocab_exact(
                        is_f16, logits, row_idx, V, sup, inv_t,
                        1, x, q_ids, q_prb, Q_width, &rng_states[b]
                    );
                }
                rejected = 1;
                break;
            }
        }
        if (!rejected) {
            const TriPiV4StochRowSup *sup = &sups[base_r + kd];
            const int row_idx = b * K_stride + kd;
            if (sup->exact) {
                const float u2 = v4_xorshift_f32(&rng_states[b]);
                float acc = 0.0f;
                bonus = sup->ids[sup->n_sup - 1];
                for (int k = 0; k < sup->n_sup; k++) {
                    acc += sup->probs[k];
                    if (acc >= u2) { bonus = sup->ids[k]; break; }
                }
            } else {
                bonus = v4_sample_full_vocab_exact(
                    is_f16, logits, row_idx, V, sup, inv_t,
                    0, -1, NULL, NULL, 0, &rng_states[b]
                );
            }
        }
        out_n_accepted[b] = n_acc;
        out_bonus_tok[b]  = bonus;
    }

    if (use_heap) {
        free(row_req);
        free(row_pos);
        free(req_off);
        free(sups);
    }
    return 0;
}

int tripi_v4_verify_stochastic_batch_f16(
    TriPiRuntime   *rt,
    int B, int V, int K_stride, int K_max, int Q_width,
    const uint16_t *logits_f16,
    const int32_t  *k_draft,
    const int32_t  *draft_toks,
    const int32_t  *draft_q_ids_opt,
    const float    *draft_q_probs_opt,
    const float    *temps,
    const int32_t  *top_ks,
    const float    *top_ps,
    uint64_t       *rng_states,
    int32_t        *out_n_accepted,
    int32_t        *out_bonus_tok
) {
    return v4_verify_stochastic_batch_impl(
        rt, 1, B, V, K_stride, K_max, Q_width, logits_f16,
        k_draft, draft_toks, draft_q_ids_opt, draft_q_probs_opt,
        temps, top_ks, top_ps, rng_states, out_n_accepted, out_bonus_tok
    );
}

int tripi_v4_verify_stochastic_batch_f32(
    TriPiRuntime   *rt,
    int B, int V, int K_stride, int K_max, int Q_width,
    const float    *logits_f32,
    const int32_t  *k_draft,
    const int32_t  *draft_toks,
    const int32_t  *draft_q_ids_opt,
    const float    *draft_q_probs_opt,
    const float    *temps,
    const int32_t  *top_ks,
    const float    *top_ps,
    uint64_t       *rng_states,
    int32_t        *out_n_accepted,
    int32_t        *out_bonus_tok
) {
    return v4_verify_stochastic_batch_impl(
        rt, 0, B, V, K_stride, K_max, Q_width, logits_f32,
        k_draft, draft_toks, draft_q_ids_opt, draft_q_probs_opt,
        temps, top_ks, top_ps, rng_states, out_n_accepted, out_bonus_tok
    );
}
