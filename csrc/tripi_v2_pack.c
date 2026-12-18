// TriPi v2 Stateless Weight Packers:
//   - Q4_K -> Q4_g32 (USMMLA)
//   - Q8_0 / Q5_K / Q6_K / generic GGML -> Q8_i8mm4 (SMMLA)
//   - Q3_K -> Q3K_FAST (4-row interleaved SDOT/SMMLA)
//   - IQ1_M -> IQ1M_FAST (4-row 2-bit table-free SMMLA)
#define _GNU_SOURCE
#include "tripi_v2.h"
#include "tripi_quant.inc"

#include <math.h>
#include <string.h>

#define V2_MAX_K 20480

void tripi_v2_pack_q4k_to_q4g32(const uint8_t *q4k_src, int N, int K, uint8_t *dst) {
    // Q4_g32 layout: [N/4, K/64, 160B]:
    //   0..63   : ba (first 32 K): 4 cols x 4 chunks of 8 -> 2 pairs (row0/1, row2/3), each 32 bytes (64 nibbles)
    //             For each c=0..3: byte[pair*32 + c*8 + k] = (u(r_even, c*8+k) & 0xF) | (u(r_odd, c*8+k) << 4)?
    //             WAIT: match exact df_gemm_q4_g32_T USMMLA layout!
    //             Let's use the exact USMMLA 2x8 block order:
    //               pair 0 (r0, r1): bytes[0..31] = 32 bytes where low nibble = even k? No, USMMLA takes uint8x16_t:
    //               For 2 rows (r0, r1) x 8 cols (c*8..c*8+7): u0 = [r0[0..7], r1[0..7]] (16 unsigned uint8 in 0..15).
    //               We pack two chunks (c=0,2 in lo nibble; c=1,3 in hi nibble) -> 32 bytes for 64 nibbles = 2 rows x 32 K!
    //   64..127 : bb (second 32 K)
    //   128..143: fp16 a[8] = {a(r0,ba), a(r1,ba), a(r2,ba), a(r3,ba), a(r0,bb), a(r1,bb), a(r2,bb), a(r3,bb)}
    //   144..159: fp16 b[8] = {b(r0,ba), b(r1,ba), b(r2,ba), b(r3,ba), b(r0,bb), b(r1,bb), b(r2,bb), b(r3,bb)}
    //             where w = a * u + b (so b = -dmin * m)
    const int nb256 = K / 256;
    const int n_b2  = K / 64;
    const size_t row_bytes = (size_t)nb256 * 144;
    uint8_t u4[4][256];
    uint16_t a16[4][8], b16[4][8];

    for (int q = 0; q < N / 4; q++) {
        uint8_t *dp = dst + (size_t)q * n_b2 * 160;
        for (int blk = 0; blk < nb256; blk++) {
            for (int r = 0; r < 4; r++) {
                const uint8_t *wb = q4k_src + (size_t)(q * 4 + r) * row_bytes + (size_t)blk * 144;
                uint16_t hd, hdm;
                memcpy(&hd, wb, 2); memcpy(&hdm, wb + 2, 2);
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
                        u4[r][g * 64 + i]      = byte & 0x0F;
                        u4[r][g * 64 + 32 + i] = byte >> 4;
                    }
                }
            }
            // Emit 4 b2-blocks (each 64 K = 2 sub-blocks of 32 K)
            for (int g = 0; g < 4; g++) {
                uint8_t *out = dp + (size_t)(blk * 4 + g) * 160;
                for (int sub = 0; sub < 2; sub++) {
                    uint8_t *po = out + sub * 64;
                    const int k0 = g * 64 + sub * 32;
                    // pair 0: rows (0, 1); pair 1: rows (2, 3)
                    for (int pair = 0; pair < 2; pair++) {
                        const uint8_t *ra = u4[pair * 2] + k0;
                        const uint8_t *rb = u4[pair * 2 + 1] + k0;
                        uint8_t *pp = po + pair * 32;
                        // c=0 (lo) & c=1 (hi) in bytes 0..15; c=2 (lo) & c=3 (hi) in bytes 16..31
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

static inline void v2_pack_q8_4rows_b2(const int8_t q[4][64], const uint16_t sc[4][2], uint8_t *out) {
    // Matches Q8_i8mm4 layout [272B]:
    //   0..63   : ba pair0 (r0, r1) 4x16
    //   64..127 : ba pair1 (r2, r3) 4x16
    //   128..191: bb pair0 (r0, r1) 4x16
    //   192..255: bb pair1 (r2, r3) 4x16
    //   256..271: fp16 scales[8] = {sc[0..3][0], sc[0..3][1]}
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

void tripi_v2_pack_q8_0_to_q8i8mm4(const uint8_t *q8_src, int N, int K, uint8_t *dst) {
    const int nb32 = K / 32;
    const int n_b2 = K / 64;
    const size_t row_bytes = (size_t)nb32 * 34;
    int8_t q4[4][64];
    uint16_t s4[4][2];
    for (int q = 0; q < N / 4; q++) {
        uint8_t *dp = dst + (size_t)q * n_b2 * 272;
        for (int b2 = 0; b2 < n_b2; b2++) {
            for (int r = 0; r < 4; r++) {
                const uint8_t *w0 = q8_src + (size_t)(q * 4 + r) * row_bytes + (size_t)(b2 * 2) * 34;
                const uint8_t *w1 = w0 + 34;
                memcpy(&s4[r][0], w0, 2);
                memcpy(&s4[r][1], w1, 2);
                memcpy(q4[r] + 0,  w0 + 2, 32);
                memcpy(q4[r] + 32, w1 + 2, 32);
            }
            v2_pack_q8_4rows_b2(q4, s4, dp + (size_t)b2 * 272);
        }
    }
}

void tripi_v2_pack_q5k_to_q8i8mm4(const uint8_t *q5k_src, int N, int K, uint8_t *dst) {
    const int n_b2 = K / 64;
    const size_t row_bytes = (size_t)(K / 256) * 176;
    float tmp[4][V2_MAX_K];
    int8_t q4[4][64];
    uint16_t s4[4][2];
    for (int q = 0; q < N / 4; q++) {
        for (int r = 0; r < 4; r++) {
            tripi_dequant_row(q5k_src + (size_t)(q * 4 + r) * row_bytes, TRIPI_GGML_Q5_K, K, tmp[r]);
        }
        uint8_t *dp = dst + (size_t)q * n_b2 * 272;
        for (int b2 = 0; b2 < n_b2; b2++) {
            for (int r = 0; r < 4; r++) {
                for (int sub = 0; sub < 2; sub++) {
                    const float *x = tmp[r] + b2 * 64 + sub * 32;
                    float amax = 0.0f;
                    for (int i = 0; i < 32; i++) { float a = fabsf(x[i]); if (a > amax) amax = a; }
                    float d = amax / 127.0f;
                    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    s4[r][sub] = tripi_f32_to_fp16(d);
                    for (int i = 0; i < 32; i++) {
                        int v = (int)lrintf(x[i] * id);
                        if (v > 127) v = 127;
                        if (v < -127) v = -127;
                        q4[r][sub * 32 + i] = (int8_t)v;
                    }
                }
            }
            v2_pack_q8_4rows_b2(q4, s4, dp + (size_t)b2 * 272);
        }
    }
}

void tripi_v2_pack_q6k_to_q8i8mm4(const uint8_t *q6k_src, int N, int K, uint8_t *dst) {
    const int n_b2 = K / 64;
    const size_t row_bytes = (size_t)(K / 256) * 210;
    float tmp[4][V2_MAX_K];
    int8_t q4[4][64];
    uint16_t s4[4][2];
    for (int q = 0; q < N / 4; q++) {
        for (int r = 0; r < 4; r++) {
            tripi_dequant_row(q6k_src + (size_t)(q * 4 + r) * row_bytes, TRIPI_GGML_Q6_K, K, tmp[r]);
        }
        uint8_t *dp = dst + (size_t)q * n_b2 * 272;
        for (int b2 = 0; b2 < n_b2; b2++) {
            for (int r = 0; r < 4; r++) {
                for (int sub = 0; sub < 2; sub++) {
                    const float *x = tmp[r] + b2 * 64 + sub * 32;
                    float amax = 0.0f;
                    for (int i = 0; i < 32; i++) {
                        float a = fabsf(x[i]);
                        if (a > amax) amax = a;
                    }
                    float d = amax / 127.0f;
                    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    s4[r][sub] = tripi_f32_to_fp16(d);
                    for (int i = 0; i < 32; i++) {
                        int v = (int)lrintf(x[i] * id);
                        if (v > 127) v = 127;
                        if (v < -127) v = -127;
                        q4[r][sub * 32 + i] = (int8_t)v;
                    }
                }
            }
            v2_pack_q8_4rows_b2(q4, s4, dp + (size_t)b2 * 272);
        }
    }
}

void tripi_v2_pack_ggml_to_q8i8mm4(const uint8_t *src, int ggml_type, int N, int K, uint8_t *dst) {
    const int n_b2 = K / 64;
    const size_t row_bytes = tripi_ggml_row_bytes(ggml_type, K);
    float tmp[4][V2_MAX_K];
    int8_t q4[4][64];
    uint16_t s4[4][2];
    for (int q = 0; q < N / 4; q++) {
        for (int r = 0; r < 4; r++) {
            tripi_dequant_row(src + (size_t)(q * 4 + r) * row_bytes, ggml_type, K, tmp[r]);
        }
        uint8_t *dp = dst + (size_t)q * n_b2 * 272;
        for (int b2 = 0; b2 < n_b2; b2++) {
            for (int r = 0; r < 4; r++) {
                for (int sub = 0; sub < 2; sub++) {
                    const float *x = tmp[r] + b2 * 64 + sub * 32;
                    float amax = 0.0f;
                    for (int i = 0; i < 32; i++) {
                        float a = fabsf(x[i]);
                        if (a > amax) amax = a;
                    }
                    float d = amax / 127.0f;
                    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    s4[r][sub] = tripi_f32_to_fp16(d);
                    for (int i = 0; i < 32; i++) {
                        int v = (int)lrintf(x[i] * id);
                        if (v > 127) v = 127;
                        if (v < -127) v = -127;
                        q4[r][sub * 32 + i] = (int8_t)v;
                    }
                }
            }
            v2_pack_q8_4rows_b2(q4, s4, dp + (size_t)b2 * 272);
        }
    }
}

void tripi_v2_pack_q3k_to_q3kfast(const uint8_t *q3k_src, int N, int K, uint8_t *dst) {
    const int nb = K / 256;
    const size_t row_bytes = (size_t)nb * 110;
    for (int q = 0; q < N / 4; q++) {
        uint8_t *qdst = dst + (size_t)q * (size_t)nb * 464;
        for (int b = 0; b < nb; b++) {
            uint8_t *blk = qdst + (size_t)b * 464;
            float   *dp  = (float *)blk;
            int8_t  *scp = (int8_t *)(blk + 16);
            uint8_t *hmp = blk + 80;
            uint8_t *qsp = blk + 208;
            for (int r = 0; r < 4; r++) {
                const uint8_t *wb = q3k_src + (size_t)(q * 4 + r) * row_bytes + (size_t)b * 110;
                uint16_t hd;
                memcpy(&hd, wb + 108, 2);
                dp[r] = tripi_fp16_to_f32(hd);
                int8_t sc_raw[16];
                tripi_q3k_unpack_sc(wb + 96, sc_raw);
                // Deinterleave signed scales into [half=0: 8B][half=1: 8B] for single-load half-outer SDOT/SMMLA!
                int8_t *sd = scp + r * 16;
                for (int k = 0; k < 8; k++) {
                    sd[k]     = (int8_t)(sc_raw[2 * k]     - 32);
                    sd[8 + k] = (int8_t)(sc_raw[2 * k + 1] - 32);
                }
                // Pre-invert hmask (~hmask) so bit=1 means subtract 4!
                uint8_t *hdst = hmp + r * 32;
                for (int i = 0; i < 32; i++) hdst[i] = (uint8_t)(~wb[i]);
                memcpy(qsp + r * 64, wb + 32, 64);
            }
        }
    }
}

void tripi_v2_pack_iq1m_to_iq1mfast(const uint8_t *iq1m_src, int N, int K, uint8_t *dst) {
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
