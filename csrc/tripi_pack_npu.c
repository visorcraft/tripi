/*
 * tripi_pack_npu.c - Unified Pure-C Multi-Threaded Zhouyi V3 NPU Weight Packer (Zero Python!).
 *
 * Supported modes (--mode):
 *   moe-q4m     : MoE experts [0..split_e) -> q4m (per-32 affine 4-bit, NS=3, KS=32) [default]
 *   dense-q4t   : Dense-27B partial FFN + attn + wo -> q4t (per-128 MSE-clipped 4-bit, 4.125 bpw)
 *   dense-tern  : Ternary-Bonsai-2.5-27B PQ2_0 -> lossless tern (per-128 {-1,0,+1}, 2.125 bpw)
 *                 with exact PrismML Hadamard sign/scale folding on up & down
 *   gemma4-q4t  : Gemma-4 E2B fast profile (q4t linears + q4t head + q8 PLE)
 *   gemma4-rco  : Gemma-4 E2B balanced mixed-precision profile (--recipe <json> or built-in RCO)
 *   gemma4-q8   : Gemma-4 E2B lossless Q8_0 profile (q8 linears + q8 head + q8 PLE)
 */
#define _GNU_SOURCE

#include <dirent.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "tripi_gguf.h"
#include "tripi_safetensors.h"
#include "tripi_cpu_topo.h"
#include "tripi_hash.h"
#include "tripi_io.h"
#include "tripi_json.h"
#include "tripi_time.h"
#include "tripi_v4_families.h"
#include "tripi_version.h"

#define NPU_NS 3
#define NPU_KS 32
#define TRIPI_GGML_Q8_0  8
#define TRIPI_GGML_TQ1_0 34
#define TRIPI_GGML_PQ2_0 142

static inline uint16_t f32_to_f16_rne(float x) {
    __fp16 h = (__fp16)x;
    uint16_t bits;
    memcpy(&bits, &h, 2);
    return bits;
}

static inline float f16_to_f32_val(uint16_t bits) {
    __fp16 h;
    memcpy(&h, &bits, 2);
    return (float)h;
}

/* ============================================================================
 * 1. Exact Zhouyi V3 Bit-Packers: q4m, q4t, tern, q8
 * ============================================================================ */

/* q4m: per-32 affine 4-bit (NS=3, KS=32), 3840 bytes/slice */
static size_t pack_q4m_from_arrays(const uint8_t *u, const uint16_t *a, const uint16_t *b,
                                   int N, int K, uint8_t *out) {
    const int ng  = (N + 16 * NPU_NS - 1) / (16 * NPU_NS);
    const int nsl = K / 128;
    const int nbk = K / 32;
    const size_t slice_nib_bytes = (size_t)NPU_NS * 16u * 4u * 4u * 4u; /* 3072 */
    const size_t slice_a_bytes   = (size_t)NPU_NS * 64u * 2u;          /* 384 */
    const size_t slice_b_bytes   = (size_t)NPU_NS * 64u * 2u;          /* 384 */
    const size_t slice_bytes     = slice_nib_bytes + slice_a_bytes + slice_b_bytes; /* 3840 */

    uint8_t *dst = out;
    for (int g = 0; g < ng; g++) {
        int r0 = 16 * NPU_NS * g;
        for (int sl = 0; sl < nsl; sl++) {
            uint8_t  *nib_out = dst;
            uint16_t *a_out   = (uint16_t *)(dst + slice_nib_bytes);
            uint16_t *b_out   = (uint16_t *)(dst + slice_nib_bytes + slice_a_bytes);

            size_t ni = 0;
            for (int s = 0; s < NPU_NS; s++) {
                for (int k2 = 0; k2 < 16; k2++) {
                    for (int j = 0; j < 4; j++) {
                        for (int n = 0; n < 4; n++) {
                            int row = r0 + s * 16 + j * 4 + n;
                            if (row < N) {
                                const uint8_t *ur = u + (size_t)row * (size_t)K + sl * 128 + k2 * 8;
                                for (int c = 0; c < 4; c++) {
                                    nib_out[ni++] = (uint8_t)(ur[c] | (ur[4 + c] << 4));
                                }
                            } else {
                                nib_out[ni++] = 0; nib_out[ni++] = 0;
                                nib_out[ni++] = 0; nib_out[ni++] = 0;
                            }
                        }
                    }
                }
            }
            size_t ai = 0;
            for (int s = 0; s < NPU_NS; s++) {
                for (int sb = 0; sb < 4; sb++) {
                    for (int col = 0; col < 16; col++) {
                        int row = r0 + s * 16 + col;
                        a_out[ai++] = (row < N) ? a[(size_t)row * (size_t)nbk + (size_t)(sl * 4 + sb)] : 0;
                    }
                }
            }
            size_t bi = 0;
            for (int s = 0; s < NPU_NS; s++) {
                for (int j = 0; j < 4; j++) {
                    for (int n = 0; n < 4; n++) {
                        int row = r0 + s * 16 + j * 4 + n;
                        for (int sb = 0; sb < 4; sb++) {
                            b_out[bi++] = (row < N) ? b[(size_t)row * (size_t)nbk + (size_t)(sl * 4 + sb)] : 0;
                        }
                    }
                }
            }
            dst += slice_bytes;
        }
    }
    return (size_t)ng * (size_t)nsl * slice_bytes;
}

static size_t pack_q4m_matrix(const float *w, int N, int K, uint8_t *out) {
    const int nbk = K / 32;
    uint8_t  *u = (uint8_t  *)malloc((size_t)N * (size_t)K);
    uint16_t *a = (uint16_t *)malloc((size_t)N * (size_t)nbk * sizeof(uint16_t));
    uint16_t *b = (uint16_t *)malloc((size_t)N * (size_t)nbk * sizeof(uint16_t));
    if (!u || !a || !b) {
        free(u); free(a); free(b);
        return 0;
    }
    for (int r = 0; r < N; r++) {
        const float *wr = w + (size_t)r * (size_t)K;
        uint8_t *ur     = u + (size_t)r * (size_t)K;
        for (int blk = 0; blk < nbk; blk++) {
            const float *wb = wr + blk * 32;
            float lo = wb[0], hi = wb[0];
            for (int k = 1; k < 32; k++) {
                if (wb[k] < lo) lo = wb[k];
                if (wb[k] > hi) hi = wb[k];
            }
            float sc = (hi - lo) / 15.0f;
            if (sc == 0.0f) sc = 1.0f;
            float inv = 1.0f / sc;
            a[(size_t)r * (size_t)nbk + (size_t)blk] = f32_to_f16_rne(sc);
            b[(size_t)r * (size_t)nbk + (size_t)blk] = f32_to_f16_rne(lo);
            for (int k = 0; k < 32; k++) {
                int q = (int)lrintf((wb[k] - lo) * inv);
                if (q < 0) q = 0;
                if (q > 15) q = 15;
                ur[blk * 32 + k] = (uint8_t)q;
            }
        }
    }
    size_t sz = pack_q4m_from_arrays(u, a, b, N, K, out);
    free(u); free(a); free(b);
    return sz;
}

/* Quantize [N, K] FP32 -> q4t arrays: u [N, K] in [1..15], scale_f16 [N, K/128] */
static void quant_f32_to_q4t(const float *w, int N, int K, bool mse_clip, float max_scale,
                             uint8_t *out_u, uint16_t *out_sc_f16, float *out_max_sc) {
    static const float ALPHAS[5] = { 1.00f, 0.92f, 0.85f, 0.78f, 0.72f };
    const int nb = K / 128;
    float max_seen = 0.0f;
    for (int r = 0; r < N; r++) {
        const float *wr = w + (size_t)r * (size_t)K;
        uint8_t *ur     = out_u + (size_t)r * (size_t)K;
        for (int blk = 0; blk < nb; blk++) {
            const float *wb = wr + (size_t)blk * 128u;
            float amax = 0.0f;
            for (int k = 0; k < 128; k++) {
                float av = fabsf(wb[k]);
                if (av > amax) amax = av;
            }
            uint16_t best_sh = 0;
            if (!mse_clip) {
                float sc = amax / 7.0f;
                if (sc > max_scale) sc = max_scale;
                best_sh = f32_to_f16_rne(sc);
            } else {
                float best_err = INFINITY;
                for (int ai = 0; ai < 5; ai++) {
                    float st = (amax * ALPHAS[ai]) / 7.0f;
                    if (st > max_scale) st = max_scale;
                    uint16_t sh = f32_to_f16_rne(st);
                    float sf = f16_to_f32_val(sh);
                    float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
                    float err = 0.0f;
                    for (int k = 0; k < 128; k++) {
                        float q = rintf(wb[k] * inv);
                        if (q < -7.0f) q = -7.0f;
                        if (q >  7.0f) q =  7.0f;
                        float d = wb[k] - q * sf;
                        err += d * d;
                    }
                    if (err < best_err) {
                        best_err = err;
                        best_sh  = sh;
                    }
                }
            }
            float sf = f16_to_f32_val(best_sh);
            if (fabsf(sf) > max_seen) max_seen = fabsf(sf);
            float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
            out_sc_f16[(size_t)r * (size_t)nb + (size_t)blk] = best_sh;
            for (int k = 0; k < 128; k++) {
                int q = (int)lrintf(wb[k] * inv);
                if (q < -7) q = -7;
                if (q >  7) q =  7;
                ur[blk * 128 + k] = (uint8_t)(q + 8);
            }
        }
    }
    if (out_max_sc && max_seen > *out_max_sc) *out_max_sc = max_seen;
}

/* q4t stream packer (exact match to gemm_fp16.pack_b_group_q4t, NS=3, KS=32).
 * tscale_f16=true  -> 3072 + 96  = 3168 bytes/slice (s * 2^17 as fp16, interleaved lane 2i/2i+1 = col i / 8+i)
 * tscale_f16=false -> 3072 + 192 = 3264 bytes/slice (s * 2^20 as fp32)
 */
static size_t pack_q4t_from_arrays(const uint8_t *u, const uint16_t *sc_f16, int N, int K,
                                   bool tscale_f16, uint8_t *out) {
    const int ng  = (N + 16 * NPU_NS - 1) / (16 * NPU_NS);
    const int nsl = K / 128;
    const size_t code_bytes = (size_t)NPU_NS * (size_t)NPU_KS * 32u; /* 3072 */
    const size_t sc_bytes   = tscale_f16 ? ((size_t)NPU_NS * 32u) : ((size_t)NPU_NS * 64u);
    const size_t sl_bytes   = code_bytes + sc_bytes;

    uint8_t *dst = out;
    for (int g = 0; g < ng; g++) {
        int r0 = 16 * NPU_NS * g;
        for (int sl = 0; sl < nsl; sl++) {
            uint8_t *cout = dst;
            size_t ci = 0;
            /* [s=0..2][q=0..15][unit=0..1][h=0..1][n=0..3][k=0..3] */
            for (int s = 0; s < NPU_NS; s++) {
                for (int q = 0; q < 16; q++) {
                    for (int unit = 0; unit < 2; unit++) {
                        int j0 = unit * 2;
                        int j1 = j0 + 1;
                        for (int h = 0; h < 2; h++) {
                            int k0 = sl * 128 + (q * 2 + h) * 4;
                            for (int n = 0; n < 4; n++) {
                                int row0 = r0 + s * 16 + j0 * 4 + n;
                                int row1 = r0 + s * 16 + j1 * 4 + n;
                                const uint8_t *u0 = (row0 < N) ? (u + (size_t)row0 * (size_t)K + k0) : NULL;
                                const uint8_t *u1 = (row1 < N) ? (u + (size_t)row1 * (size_t)K + k0) : NULL;
                                for (int k = 0; k < 4; k++) {
                                    uint8_t c0 = u0 ? u0[k] : 8u;
                                    uint8_t c1 = u1 ? u1[k] : 8u;
                                    cout[ci++] = (uint8_t)((c0 & 0x0Fu) | ((c1 & 0x0Fu) << 4));
                                }
                            }
                        }
                    }
                }
            }

            if (tscale_f16) {
                uint16_t *sout = (uint16_t *)(dst + code_bytes);
                size_t si = 0;
                /* [s=0..2][i=0..7][half=0..1] where col = half*8 + i, val = scale * 2^17 */
                for (int s = 0; s < NPU_NS; s++) {
                    for (int i = 0; i < 8; i++) {
                        for (int half = 0; half < 2; half++) {
                            int row = r0 + s * 16 + half * 8 + i;
                            float v = (row < N) ? (f16_to_f32_val(sc_f16[(size_t)row * (size_t)nsl + (size_t)sl]) * 131072.0f) : 0.0f;
                            sout[si++] = f32_to_f16_rne(v);
                        }
                    }
                }
            } else {
                float *sout = (float *)(dst + code_bytes);
                size_t si = 0;
                for (int s = 0; s < NPU_NS; s++) {
                    for (int col = 0; col < 16; col++) {
                        int row = r0 + s * 16 + col;
                        sout[si++] = (row < N) ? (f16_to_f32_val(sc_f16[(size_t)row * (size_t)nsl + (size_t)sl]) * 1048576.0f) : 0.0f;
                    }
                }
            }
            dst += sl_bytes;
        }
    }
    return (size_t)ng * (size_t)nsl * sl_bytes;
}

/* tern stream packer (exact match to gemm_fp16.pack_b_group_tern, NS=3, KS=32).
 * w_i8 [N, K] in {-1,0,+1}, scale_f32 [N, K/128].
 * tscale_f16=true  -> 1536 + 96  = 1632 bytes/slice (s * 2^15 as fp16, lane 2i/2i+1 = col i / 8+i)
 * tscale_f16=false -> 1536 + 192 = 1728 bytes/slice (s * 2^18 as fp32)
 */
static size_t pack_tern_from_arrays(const int8_t *w_i8, const float *sc_f32, int N, int K,
                                    bool tscale_f16, uint8_t *out) {
    const int ng  = (N + 16 * NPU_NS - 1) / (16 * NPU_NS);
    const int nsl = K / 128;
    const size_t code_bytes = (size_t)NPU_NS * (size_t)NPU_KS * 16u; /* 1536 */
    const size_t sc_bytes   = tscale_f16 ? ((size_t)NPU_NS * 32u) : ((size_t)NPU_NS * 64u);
    const size_t sl_bytes   = code_bytes + sc_bytes;

    uint8_t *dst = out;
    for (int g = 0; g < ng; g++) {
        int r0 = 16 * NPU_NS * g;
        for (int sl = 0; sl < nsl; sl++) {
            uint8_t *cout = dst;
            size_t ci = 0;
            /* [s=0..2][q=0..15][h=0..1][n=0..3][k=0..3]: (c0<<6)|(c1<<4)|(c2<<2)|c3, c = w + 1 */
            for (int s = 0; s < NPU_NS; s++) {
                for (int q = 0; q < 16; q++) {
                    for (int h = 0; h < 2; h++) {
                        int k0 = sl * 128 + (q * 2 + h) * 4;
                        for (int n = 0; n < 4; n++) {
                            int row0 = r0 + s * 16 + 0 * 4 + n;
                            int row1 = r0 + s * 16 + 1 * 4 + n;
                            int row2 = r0 + s * 16 + 2 * 4 + n;
                            int row3 = r0 + s * 16 + 3 * 4 + n;
                            const int8_t *p0 = (row0 < N) ? (w_i8 + (size_t)row0 * (size_t)K + k0) : NULL;
                            const int8_t *p1 = (row1 < N) ? (w_i8 + (size_t)row1 * (size_t)K + k0) : NULL;
                            const int8_t *p2 = (row2 < N) ? (w_i8 + (size_t)row2 * (size_t)K + k0) : NULL;
                            const int8_t *p3 = (row3 < N) ? (w_i8 + (size_t)row3 * (size_t)K + k0) : NULL;
                            for (int k = 0; k < 4; k++) {
                                uint8_t c0 = p0 ? (uint8_t)(p0[k] + 1) : 1u;
                                uint8_t c1 = p1 ? (uint8_t)(p1[k] + 1) : 1u;
                                uint8_t c2 = p2 ? (uint8_t)(p2[k] + 1) : 1u;
                                uint8_t c3 = p3 ? (uint8_t)(p3[k] + 1) : 1u;
                                cout[ci++] = (uint8_t)((c0 << 6) | (c1 << 4) | (c2 << 2) | c3);
                            }
                        }
                    }
                }
            }
            if (tscale_f16) {
                uint16_t *sout = (uint16_t *)(dst + code_bytes);
                size_t si = 0;
                for (int s = 0; s < NPU_NS; s++) {
                    for (int i = 0; i < 8; i++) {
                        for (int half = 0; half < 2; half++) {
                            int row = r0 + s * 16 + half * 8 + i;
                            float v = (row < N) ? (sc_f32[(size_t)row * (size_t)nsl + (size_t)sl] * 32768.0f) : 0.0f;
                            sout[si++] = f32_to_f16_rne(v);
                        }
                    }
                }
            } else {
                float *sout = (float *)(dst + code_bytes);
                size_t si = 0;
                for (int s = 0; s < NPU_NS; s++) {
                    for (int col = 0; col < 16; col++) {
                        int row = r0 + s * 16 + col;
                        sout[si++] = (row < N) ? (sc_f32[(size_t)row * (size_t)nsl + (size_t)sl] * 262144.0f) : 0.0f;
                    }
                }
            }
            dst += sl_bytes;
        }
    }
    return (size_t)ng * (size_t)nsl * sl_bytes;
}

/* Deadzone ternary quantizer for Gemma-4 RCO (when source isn't native PQ2_0) */
static void quant_f32_to_tern(const float *w, int N, int K, int8_t *out_t, float *out_sc_f32) {
    static const float TAUS[7] = { 0.50f, 0.62f, 0.72f, 0.82f, 0.92f, 1.04f, 1.18f };
    const int nb = K / 128;
    for (int r = 0; r < N; r++) {
        const float *wr = w + (size_t)r * (size_t)K;
        int8_t *tr      = out_t + (size_t)r * (size_t)K;
        for (int blk = 0; blk < nb; blk++) {
            const float *wb = wr + (size_t)blk * 128u;
            float am = 0.0f;
            for (int k = 0; k < 128; k++) am += fabsf(wb[k]);
            am = am / 128.0f + 1e-12f;

            float best_err = INFINITY;
            float best_sc  = 0.0f;
            int8_t best_t[128];
            memset(best_t, 0, sizeof(best_t));

            for (int ti = 0; ti < 7; ti++) {
                float thr = am * TAUS[ti];
                int8_t cur_t[128];
                float num = 0.0f, den = 0.0f;
                for (int k = 0; k < 128; k++) {
                    float v = wb[k];
                    if (fabsf(v) >= thr) {
                        int8_t sgn = (v >= 0.0f) ? 1 : -1;
                        cur_t[k] = sgn;
                        num += v * (float)sgn;
                        den += 1.0f;
                    } else {
                        cur_t[k] = 0;
                    }
                }
                if (den < 1.0f) den = 1.0f;
                float sf = f16_to_f32_val(f32_to_f16_rne(num / den));
                float err = 0.0f;
                for (int k = 0; k < 128; k++) {
                    float d = wb[k] - (float)cur_t[k] * sf;
                    err += d * d;
                }
                if (err < best_err) {
                    best_err = err;
                    best_sc  = sf;
                    memcpy(best_t, cur_t, sizeof(best_t));
                }
            }
            if (best_sc >  1.99f) best_sc =  1.99f;
            if (best_sc < -1.99f) best_sc = -1.99f;
            out_sc_f32[(size_t)r * (size_t)nb + (size_t)blk] = best_sc;
            memcpy(tr + blk * 128, best_t, 128);
        }
    }
}

/* q8 stream packer (exact match to gemm_fp16.pack_b_group_q8, NS=3, KS=8).
 * q_i8 [N, K], d_f32 [N, K/32] -> 1536 + 96 = 1632 bytes/slice (d * 1024 as fp16).
 */
static size_t pack_q8_from_arrays(const int8_t *q_i8, const float *d_f32, int N, int K, uint8_t *out) {
    const int ng  = (N + 16 * NPU_NS - 1) / (16 * NPU_NS);
    const int nsl = K / 32;
    const size_t code_bytes = (size_t)NPU_NS * 8u * 64u; /* 1536 */
    const size_t sc_bytes   = (size_t)NPU_NS * 32u;      /* 96 */
    const size_t sl_bytes   = code_bytes + sc_bytes;     /* 1632 */

    uint8_t *dst = out;
    for (int g = 0; g < ng; g++) {
        int r0 = 16 * NPU_NS * g;
        for (int sl = 0; sl < nsl; sl++) {
            uint8_t *cout = dst;
            size_t ci = 0;
            /* [s=0..2][kk=0..7][j=0..3][n=0..3][k=0..3]: u = q + 128 */
            for (int s = 0; s < NPU_NS; s++) {
                for (int kk = 0; kk < 8; kk++) {
                    int k0 = sl * 32 + kk * 4;
                    for (int j = 0; j < 4; j++) {
                        for (int n = 0; n < 4; n++) {
                            int row = r0 + s * 16 + j * 4 + n;
                            if (row < N) {
                                const int8_t *qr = q_i8 + (size_t)row * (size_t)K + k0;
                                for (int k = 0; k < 4; k++) cout[ci++] = (uint8_t)((int)qr[k] + 128);
                            } else {
                                cout[ci++] = 128u; cout[ci++] = 128u;
                                cout[ci++] = 128u; cout[ci++] = 128u;
                            }
                        }
                    }
                }
            }
            uint16_t *sout = (uint16_t *)(dst + code_bytes);
            size_t si = 0;
            for (int s = 0; s < NPU_NS; s++) {
                for (int col = 0; col < 16; col++) {
                    int row = r0 + s * 16 + col;
                    float v = 0.0f;
                    if (row < N) {
                        float raw_d = d_f32[(size_t)row * (size_t)nsl + (size_t)sl];
                        if (!isfinite(raw_d)) {
                            fprintf(stderr, "error: non-finite Q8 block scale at row=%d sl=%d\n", row, sl);
                            return 0;
                        }
                        v = raw_d * 1024.0f;
                        if (!isfinite(v) || fabsf(v) > 65504.0f) {
                            fprintf(stderr, "error: Q8 scaled FP16 overflow (d*1024=%.6g > 65504) at row=%d sl=%d\n",
                                    (double)v, row, sl);
                            return 0;
                        }
                    }
                    sout[si++] = f32_to_f16_rne(v);
                }
            }
            dst += sl_bytes;
        }
    }
    return (size_t)ng * (size_t)nsl * sl_bytes;
}

static void unpack_pq2_0_sub(const uint8_t *raw, int N, int K_full, int K_use,
                             int8_t *out_w, float *out_sc) {
    const int nb_full = K_full / 128;
    const int nb_use  = K_use / 128;
    const size_t row_bytes = (size_t)nb_full * 34u;
    for (int r = 0; r < N; r++) {
        const uint8_t *rr = raw + (size_t)r * row_bytes;
        int8_t *wr        = out_w + (size_t)r * (size_t)K_use;
        float  *sr        = out_sc + (size_t)r * (size_t)nb_use;
        for (int b = 0; b < nb_use; b++) {
            const uint8_t *blk = rr + (size_t)b * 34u;
            uint16_t sh = 0;
            memcpy(&sh, blk, 2);
            sr[b] = f16_to_f32_val(sh);
            const uint8_t *qs = blk + 2;
            int8_t *wb = wr + b * 128;
            for (int j = 0; j < 32; j++) {
                uint8_t byte = qs[j];
                wb[4 * j + 0] = (int8_t)((byte & 0x03u) - 1);
                wb[4 * j + 1] = (int8_t)(((byte >> 2) & 0x03u) - 1);
                wb[4 * j + 2] = (int8_t)(((byte >> 4) & 0x03u) - 1);
                wb[4 * j + 3] = (int8_t)(((byte >> 6) & 0x03u) - 1);
            }
        }
    }
}

/* Exact GGML TQ1_0 (256 trits in 54B: qs[48] + qh[4] + fp16 d) unpacker with optional explicit-post sign folding. */
static void unpack_tq1_0_sub(const uint8_t *raw, int N, int K_full, int K_use,
                             const int8_t *post_signs, int8_t *out_w, float *out_sc) {
    static const uint8_t pow3[5] = { 1, 3, 9, 27, 81 };
    const int nb256_full = K_full / 256;
    const int nb256_use  = K_use / 256;
    const int nb128_use  = K_use / 128;
    const size_t row_bytes = (size_t)nb256_full * 54u;
    for (int r = 0; r < N; r++) {
        const uint8_t *rr = raw + (size_t)r * row_bytes;
        int8_t *wr        = out_w + (size_t)r * (size_t)K_use;
        float  *sr        = out_sc + (size_t)r * (size_t)nb128_use;
        for (int b = 0; b < nb256_use; b++) {
            const uint8_t *blk = rr + (size_t)b * 54u;
            const uint8_t *qs  = blk;
            const uint8_t *qh  = blk + 48;
            uint16_t sh = 0;
            memcpy(&sh, blk + 52, 2);
            float d = f16_to_f32_val(sh);
            sr[2 * b + 0] = d;
            sr[2 * b + 1] = d;
            int8_t *wb = wr + (size_t)b * 256u;
            for (int i = 0; i < 160; i++) {
                uint8_t q = (uint8_t)(qs[i & 31] * pow3[i >> 5]);
                wb[i] = (int8_t)((int)(((uint32_t)q * 3u) >> 8) - 1);
            }
            for (int s = 0; s < 80; s++) {
                uint8_t q = (uint8_t)(qs[32 + (s & 15)] * pow3[s >> 4]);
                wb[160 + s] = (int8_t)((int)(((uint32_t)q * 3u) >> 8) - 1);
            }
            for (int s = 0; s < 16; s++) {
                uint8_t q = (uint8_t)(qh[s & 3] * pow3[s >> 2]);
                wb[240 + s] = (int8_t)((int)(((uint32_t)q * 3u) >> 8) - 1);
            }
            if (post_signs) {
                const int8_t *ps = post_signs + (size_t)b * 256u;
                for (int i = 0; i < 256; i++) wb[i] = (int8_t)(wb[i] * ps[i]);
            }
        }
    }
}

/* Returns 0 on success (*out_signs allocated), 1 if width not present, -1 on corrupt metadata or OOM. */
static int load_hdmd_post_signs(const TriPiGguf *g, int want_width, int8_t **out_signs) {
    *out_signs = NULL;
    const TriPiGgufKv *kv_sw = tripi_gguf_find_kv(g, "prism.hadamard.sign_widths");
    const TriPiGgufKv *kv_sv = tripi_gguf_find_kv(g, "prism.hadamard.sign_values");
    if (!kv_sw || !kv_sv || kv_sw->vtype != TRIPI_GGUF_TYPE_ARRAY || kv_sv->vtype != TRIPI_GGUF_TYPE_ARRAY) {
        return 1;
    }
    uint64_t off = 0;
    for (uint64_t i = 0; i < kv_sw->v.arr.count; i++) {
        int w = (int)tripi_gguf_arr_i64(&kv_sw->v.arr, i);
        if (w <= 0) return -1;
        if (w == want_width) {
            if (off + (uint64_t)w > kv_sv->v.arr.count) return -1;
            int8_t *arr = (int8_t *)malloc((size_t)w);
            if (!arr) return -1;
            for (int k = 0; k < w; k++) {
                double v = tripi_gguf_arr_f64(&kv_sv->v.arr, off + (uint64_t)k);
                arr[k] = (v < 0.0) ? (int8_t)-1 : (int8_t)1;
            }
            *out_signs = arr;
            return 0;
        }
        off += (uint64_t)w;
    }
    return 1;
}

static int unpack_q8_0_rows(const uint8_t *raw, int r0, int n_rows, int K,
                            int8_t *out_q, float *out_d) {
    const int nb = K / 32;
    const size_t row_bytes = (size_t)nb * 34u;
    for (int r = 0; r < n_rows; r++) {
        const uint8_t *rr = raw + (size_t)(r0 + r) * row_bytes;
        int8_t *qr        = out_q + (size_t)r * (size_t)K;
        float  *dr        = out_d + (size_t)r * (size_t)nb;
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = rr + (size_t)b * 34u;
            uint16_t sh = 0;
            memcpy(&sh, blk, 2);
            float d = f16_to_f32_val(sh);
            if (!isfinite(d) || fabsf(d) * 1024.0f > 65504.0f) {
                fprintf(stderr, "error: invalid or overflowing Q8_0 source scale (d=%.6g) at row=%d blk=%d\n",
                        (double)d, r0 + r, b);
                return -1;
            }
            dr[b] = d;
            memcpy(qr + b * 32, blk + 2, 32);
        }
    }
    return 0;
}

static int quant_f32_to_q8_0(const float *w, int N, int K, int8_t *out_q, float *out_d) {
    const int nb = K / 32;
    for (int r = 0; r < N; r++) {
        const float *wr = w + (size_t)r * (size_t)K;
        int8_t *qr      = out_q + (size_t)r * (size_t)K;
        float  *dr      = out_d + (size_t)r * (size_t)nb;
        for (int b = 0; b < nb; b++) {
            const float *wb = wr + b * 32;
            float amax = 0.0f;
            for (int k = 0; k < 32; k++) {
                if (!isfinite(wb[k])) {
                    fprintf(stderr, "error: non-finite F32 weight at row=%d col=%d\n", r, b * 32 + k);
                    return -1;
                }
                float av = fabsf(wb[k]);
                if (av > amax) amax = av;
            }
            float raw_d = amax / 127.0f;
            if (!isfinite(raw_d) || raw_d > 65504.0f) {
                fprintf(stderr, "error: Q8_0 block scale overflow (d=%.6g) at row=%d blk=%d\n", (double)raw_d, r, b);
                return -1;
            }
            float d = f16_to_f32_val(f32_to_f16_rne(raw_d));
            if (!isfinite(d) || fabsf(d) * 1024.0f > 65504.0f) {
                fprintf(stderr, "error: Q8_0 scaled FP16 overflow (d*1024=%.6g > 65504) at row=%d blk=%d\n",
                        (double)(d * 1024.0f), r, b);
                return -1;
            }
            float denom = (d != 0.0f) ? d : 1.0f;
            dr[b] = d;
            for (int k = 0; k < 32; k++) {
                int q = (int)lrintf(wb[k] / denom);
                if (q < -127) q = -127;
                if (q >  127) q =  127;
                qr[b * 32 + k] = (int8_t)q;
            }
        }
    }
    return 0;
}

static void resolve_abs_path(const char *in, char *out, size_t out_cap) {
    if (!out || out_cap == 0) return;
    out[0] = '\0';
    if (!in || !in[0]) return;
    char rp[PATH_MAX];
    if (realpath(in, rp) != NULL) {
        snprintf(out, out_cap, "%s", rp);
    } else {
        snprintf(out, out_cap, "%s", in);
    }
}

static int unlink_if_exists(const char *path) {
    if (unlink(path) != 0 && errno != ENOENT) {
        fprintf(stderr, "error: failed to remove stale bundle %s (%s)\n", path, strerror(errno));
        return -1;
    }
    return 0;
}

static bool dir_has_existing_pack_artifacts(const char *dir) {
    DIR *dp = opendir(dir);
    if (!dp) return false;
    bool found = false;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        const char *nm = de->d_name;
        size_t len = strlen(nm);
        if ((len > 4 && strcmp(nm + len - 4, ".bin") == 0) ||
            (len > 5 && strcmp(nm + len - 5, ".tnpu") == 0)) {
            found = true;
            break;
        }
    }
    closedir(dp);
    return found;
}

static int check_existing_cache_provenance(const char *out_dir, const char *json_name,
                                           const char *cur_fp, bool is_partial, bool purge_gemma_tnpu) {
    char jp[1056];
    snprintf(jp, sizeof(jp), "%s/%s", out_dir, json_name);
    FILE *f = fopen(jp, "rb");
    if (!f) {
        if (errno != ENOENT) {
            fprintf(stderr, "error: unreadable existing cache metadata %s (%s)\n", jp, strerror(errno));
            return -1;
        }
        if (is_partial && dir_has_existing_pack_artifacts(out_dir)) {
            fprintf(stderr, "error: refusing partial repack into %s with existing .bin/.tnpu files and missing %s\n",
                    out_dir, json_name);
            return -1;
        }
        if (purge_gemma_tnpu) {
            char tp1[1056], tp2[1056];
            snprintf(tp1, sizeof(tp1), "%s/tripi_gemma4.tnpu", out_dir);
            snprintf(tp2, sizeof(tp2), "%s/tripi_gemma4_split.tnpu", out_dir);
            if (unlink_if_exists(tp1) != 0 || unlink_if_exists(tp2) != 0) return -1;
        }
        return 0;
    }
    fclose(f);
    TriPiJson *j = tripi_json_parse_file(jp);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        if (is_partial) {
            fprintf(stderr, "error: refusing partial repack into %s with malformed existing %s\n", out_dir, json_name);
            return -1;
        }
        if (purge_gemma_tnpu) {
            char tp1[1056], tp2[1056];
            snprintf(tp1, sizeof(tp1), "%s/tripi_gemma4.tnpu", out_dir);
            snprintf(tp2, sizeof(tp2), "%s/tripi_gemma4_split.tnpu", out_dir);
            if (unlink_if_exists(tp1) != 0 || unlink_if_exists(tp2) != 0) return -1;
        }
        return 0;
    }
    const TriPiJson *fp_item = tripi_json_get(j, "model_fingerprint");
    bool fp_match = (fp_item && fp_item->type == TRIPI_JSON_STRING && fp_item->v.str.s &&
                     fp_item->v.str.len > 0 && strcmp(fp_item->v.str.s, cur_fp) == 0);
    tripi_json_free(j);
    if (!fp_match) {
        if (is_partial) {
            fprintf(stderr, "error: refusing partial repack of a different GGUF checkpoint into existing cache %s "
                            "(use a clean directory or run a full repack)\n", out_dir);
            return -1;
        }
        if (purge_gemma_tnpu) {
            char tp1[1056], tp2[1056];
            snprintf(tp1, sizeof(tp1), "%s/tripi_gemma4.tnpu", out_dir);
            snprintf(tp2, sizeof(tp2), "%s/tripi_gemma4_split.tnpu", out_dir);
            if (unlink_if_exists(tp1) != 0 || unlink_if_exists(tp2) != 0) return -1;
        }
    }
    return 0;
}

static inline bool gguf_is_2d(const TriPiGgufTensor *t) {
    return tripi_gguf_tensor_eff_ndims(t) == 2u;
}

static bool check_tensor_2d_supported(const TriPiGgufTensor *t, const char *label,
                                      int want_K, int min_N) {
    if (!t || !t->ptr || !gguf_is_2d(t)) {
        fprintf(stderr, "error: missing or non-2D tensor %s\n", label);
        return false;
    }
    if ((int)t->dims[0] != want_K || (int)t->dims[1] < min_N) {
        fprintf(stderr, "error: tensor %s shape [%llu,%llu] incompatible with K=%d min_N=%d\n",
                label, (unsigned long long)t->dims[0], (unsigned long long)t->dims[1], want_K, min_N);
        return false;
    }
    if (!tripi_v4_row_type_supported(t->ggml_type, want_K)) {
        const char *tn = NULL;
        tripi_ggml_type_info(t->ggml_type, &tn, NULL, NULL);
        fprintf(stderr, "error: unsupported GGML type %d (%s) or alignment for %s (K=%d)\n",
                t->ggml_type, tn ? tn : "unknown", label, want_K);
        return false;
    }
    return true;
}

/* ============================================================================
 * 2. Mode: moe-q4m (MoE Experts [0..split_e))
 * ============================================================================ */
static int run_moe_q4m(TriPiRuntime *rt, TriPiGguf *g, const char *out_dir, int split_e, int max_layers) {
    const char *arch = tripi_gguf_arch(g);
    int leading_dense = (int)tripi_gguf_arch_i64(g, "leading_dense_block_count", 0);
    int nl_tot = tripi_gguf_base_block_count(g, NULL);
    int nl     = nl_tot - leading_dense;
    if (strcmp(arch, "qwen3moe") != 0 && strcmp(arch, "qwen35moe") != 0 &&
        strcmp(arch, "qwen4exp") != 0 && strcmp(arch, "minicpm5_moe") != 0 &&
        strcmp(arch, "zaya1") != 0) {
        fprintf(stderr,
                "[tripi-pack-npu:moe-q4m] warning: architecture '%s' is not attached by TriPi's TNPU0001 MoE runtime "
                "(supported: qwen3moe, qwen35moe, qwen4exp, minicpm5_moe, zaya1)\n", arch);
    }
    int H      = (int)tripi_gguf_arch_i64(g, "embedding_length", 0);
    int NE     = (int)tripi_gguf_arch_i64(g, "expert_count", 0);
    int TOPK   = (int)tripi_gguf_arch_i64(g, "expert_used_count", 0);
    int FF     = 0;
    const TriPiGgufKv *kv_eff = tripi_gguf_arch_kv(g, "expert_feed_forward_length");
    if (kv_eff && kv_eff->vtype == TRIPI_GGUF_TYPE_ARRAY && kv_eff->v.arr.count > 0) {
        uint64_t idx = (leading_dense >= 0 && (uint64_t)leading_dense < kv_eff->v.arr.count) ? (uint64_t)leading_dense : 0;
        FF = (int)tripi_gguf_arr_i64(&kv_eff->v.arr, idx);
        if (FF <= 0) {
            for (uint64_t i = 0; i < kv_eff->v.arr.count; i++) {
                int v = (int)tripi_gguf_arr_i64(&kv_eff->v.arr, i);
                if (v > 0) { FF = v; break; }
            }
        }
    } else {
        FF = (int)tripi_gguf_arch_i64(g, "expert_feed_forward_length", 0);
    }
    if (FF <= 0) FF = (int)tripi_gguf_arch_i64(g, "feed_forward_length", 0);
    if (nl <= 0 || NE <= 0 || split_e <= 0 || split_e > NE || (H % 128 != 0) || (FF % 128 != 0)) {
        fprintf(stderr, "error: invalid MoE geometry arch=%s nl=%d H=%d FF=%d NE=%d split_e=%d\n",
                arch, nl, H, FF, NE, split_e);
        return 1;
    }

    char model_fp[TRIPI_SHA256_HEX];
    if (tripi_hash_gguf_model(g, 0, model_fp) != 0 || !model_fp[0]) {
        fprintf(stderr, "error: failed to compute GGUF model_fingerprint\n");
        return 1;
    }
    int nl_run = (max_layers > 0 && max_layers < nl) ? max_layers : nl;
    if (check_existing_cache_provenance(out_dir, "meta.json", model_fp, nl_run < nl, false) != 0) {
        return 1;
    }

    int ng_gu   = (FF + 47) / 48;
    int npad_gu = ng_gu * 48;
    int ng_dn   = (H + 47) / 48;
    int npad_dn = ng_dn * 48;
    size_t S_gu = (size_t)ng_gu * (size_t)(H / 128) * 3840u;
    size_t S_dn = (size_t)ng_dn * (size_t)(FF / 128) * 3840u;

    float   *tmp_f32 = (float   *)malloc((size_t)((FF > H ? FF : H) * (H > FF ? H : FF)) * sizeof(float));
    uint8_t *tmp_q4m = (uint8_t *)malloc((S_gu > S_dn ? S_gu : S_dn));
    int32_t *row_ids = (int32_t *)malloc((size_t)(FF > H ? FF : H) * sizeof(int32_t));
    if (!tmp_f32 || !tmp_q4m || !row_ids) {
        fprintf(stderr, "error: out of memory allocating MoE pack scratch\n");
        free(row_ids); free(tmp_q4m); free(tmp_f32);
        return 1;
    }
    for (int r = 0; r < (FF > H ? FF : H); r++) row_ids[r] = r;

    double t0 = tripi_mono_sec();
    fprintf(stderr, "[tripi-pack-npu:moe-q4m] arch=%s %dL H=%d FF=%d NE=%d split_e=%d S_gu=%zu S_dn=%zu\n",
            arch, nl, H, FF, NE, split_e, S_gu, S_dn);

    const char *kinds[3] = { "gate", "up", "down" };
    for (int l = 0; l < nl_run; l++) {
        int blk = leading_dense + l;
        double tl0 = tripi_mono_sec();
        for (int ki = 0; ki < 3; ki++) {
            int N_mat = (ki < 2) ? FF : H;
            int K_mat = (ki < 2) ? H  : FF;
            size_t S_exp = (ki < 2) ? S_gu : S_dn;
            const TriPiGgufTensor *t = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_%s_exps.weight", blk, kinds[ki]);
            const TriPiGgufTensor *tgu = (!t && ki < 2) ? tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_gate_up_exps.weight", blk) : NULL;
            const uint8_t *src_base = NULL;
            int32_t src_type = 0;
            size_t exp_stride = 0;
            size_t slice_off = 0;
            if (t) {
                if (!t->ptr || !tripi_gguf_tensor_match_3d(t, (uint64_t)K_mat, (uint64_t)N_mat, (uint64_t)NE) ||
                    !tripi_v4_row_type_supported(t->ggml_type, K_mat) ||
                    (t->nbytes % (uint64_t)NE) != 0) {
                    fprintf(stderr, "error: missing, incompatible shape, or unsupported type for blk.%d.ffn_%s_exps.weight\n",
                            blk, kinds[ki]);
                    free(row_ids); free(tmp_q4m); free(tmp_f32);
                    return 1;
                }
                src_base   = t->ptr;
                src_type   = t->ggml_type;
                exp_stride = (size_t)(t->nbytes / (uint64_t)NE);
            } else if (tgu) {
                if (!tgu->ptr || !tripi_gguf_tensor_match_3d(tgu, (uint64_t)K_mat, (uint64_t)(2 * N_mat), (uint64_t)NE) ||
                    !tripi_v4_row_type_supported(tgu->ggml_type, K_mat) ||
                    (tgu->nbytes % (uint64_t)NE) != 0) {
                    fprintf(stderr, "error: incompatible fused blk.%d.ffn_gate_up_exps.weight\n", blk);
                    free(row_ids); free(tmp_q4m); free(tmp_f32);
                    return 1;
                }
                t          = tgu;
                src_base   = tgu->ptr;
                src_type   = tgu->ggml_type;
                exp_stride = (size_t)(tgu->nbytes / (uint64_t)NE);
                slice_off  = (ki == 0) ? 0u : ((size_t)N_mat * (size_t)tgu->row_bytes);
            } else {
                fprintf(stderr, "error: missing blk.%d.ffn_%s_exps.weight (and no fused ffn_gate_up_exps)\n",
                        blk, kinds[ki]);
                free(row_ids); free(tmp_q4m); free(tmp_f32);
                return 1;
            }

            char out_path[1024], tmp_path[1032];
            snprintf(out_path, sizeof(out_path), "%s/L%d_%s.bin", out_dir, l, kinds[ki]);
            snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", out_path);
            FILE *f = fopen(tmp_path, "wb");
            if (!f) { free(row_ids); free(tmp_q4m); free(tmp_f32); return 1; }

            for (int e = 0; e < split_e; e++) {
                tripi_v4_dequant_rows_f32(rt, src_base + (size_t)e * exp_stride + slice_off, src_type,
                                          row_ids, N_mat, K_mat, tmp_f32);
                size_t got = pack_q4m_matrix(tmp_f32, N_mat, K_mat, tmp_q4m);
                if (got != S_exp || fwrite(tmp_q4m, 1, got, f) != got) {
                    fclose(f); unlink(tmp_path); free(row_ids); free(tmp_q4m); free(tmp_f32); return 1;
                }
            }
            if (fclose(f) != 0 || rename(tmp_path, out_path) != 0) {
                unlink(tmp_path);
                fprintf(stderr, "error: failed to finalize %s\n", out_path);
                free(row_ids); free(tmp_q4m); free(tmp_f32);
                return 1;
            }
            if (!tgu || ki == 1) tripi_gguf_fadvise_tensor(g, t, 4);
        }
        fprintf(stderr, "[tripi-pack-npu:moe-q4m] L%02d/%02d done in %.2fs\n", l + 1, nl, tripi_mono_sec() - tl0);
    }

    uint64_t total_bytes = (uint64_t)nl * (uint64_t)split_e * (2ULL * (uint64_t)S_gu + (uint64_t)S_dn);

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 2048);
    tripi_jb_puts(&jb, "{\n  \"arch\": ");
    tripi_jb_cstr(&jb, arch);
    tripi_jb_printf(&jb,
        ",\n  \"model_nl\": %d,\n  \"nl\": %d,\n  \"leading_dense\": %d,\n  \"H\": %d,\n  \"FF\": %d,\n  \"NE\": %d,\n  \"TOPK\": %d,\n"
        "  \"split_e\": %d,\n  \"q8\": 5,\n  \"npad_gu\": %d,\n  \"npad_dn\": %d,\n"
        "  \"S_gu\": %zu,\n  \"S_dn\": %zu,\n  \"total_bytes\": %llu,\n  \"packer_version\": 2,\n  \"model_fingerprint\": ",
        nl_tot, nl, leading_dense, H, FF, NE, TOPK, split_e, npad_gu, npad_dn, S_gu, S_dn,
        (unsigned long long)total_bytes);
    tripi_jb_cstr(&jb, model_fp);
    tripi_jb_puts(&jb, ",\n  \"layer_to_wbuf\": [");
    for (int l = 0; l < nl_tot; l++) {
        int wb = (l < leading_dense) ? -1 : (l - leading_dense);
        tripi_jb_printf(&jb, "%s%d", (l > 0) ? "," : "", wb);
    }
    tripi_jb_puts(&jb, "],\n  \"wbuf_to_layer\": [");
    for (int w = 0; w < nl; w++) {
        tripi_jb_printf(&jb, "%s%d", (w > 0) ? "," : "", leading_dense + w);
    }
    tripi_jb_puts(&jb, "]\n}\n");
    int mrc = -1;
    if (jb.buf) {
        char meta_path[1024];
        snprintf(meta_path, sizeof(meta_path), "%s/meta.json", out_dir);
        mrc = tripi_io_write_file_atomic(meta_path, jb.buf, jb.len);
        if (mrc == 0 && nl_run == nl) {
            char man_path[1024];
            snprintf(man_path, sizeof(man_path), "%s/tripi_npu_manifest.json", out_dir);
            mrc = tripi_io_write_file_atomic(man_path, jb.buf, jb.len);
        }
    }
    tripi_jb_free(&jb);
    free(row_ids); free(tmp_q4m); free(tmp_f32);
    if (mrc != 0) {
        fprintf(stderr, "error: failed to write MoE manifest/meta.json in %s\n", out_dir);
        return 1;
    }

    fprintf(stderr, "[tripi-pack-npu:moe-q4m] DONE (%.2f GB) in %.2fs\n", (double)total_bytes / 1e9, tripi_mono_sec() - t0);
    return 0;
}

/* ============================================================================
 * 3. Modes: dense-q4t & dense-tern (Dense-27B Partial FFN + Attn + WO)
 * ============================================================================ */
static bool gguf_hdmd_has_weight(const TriPiGguf *g, const char *wname) {
    const TriPiGgufKv *kv = tripi_gguf_find_kv(g, "prism.hadamard.weight_names");
    if (!kv || kv->vtype != TRIPI_GGUF_TYPE_ARRAY || kv->v.arr.elem_type != TRIPI_GGUF_TYPE_STRING) return false;
    for (uint64_t i = 0; i < kv->v.arr.count; i++) {
        if (kv->v.arr.data.strs[i].data && strcmp(kv->v.arr.data.strs[i].data, wname) == 0) return true;
    }
    return false;
}

static size_t pack_dense_f32_q8(const float *wf, int N, int K, uint8_t *out, float *max_sc_seen) {
    int8_t *q = (int8_t *)malloc((size_t)N * (size_t)K);
    float  *d = (float  *)malloc((size_t)N * (size_t)(K / 32) * sizeof(float));
    if (!q || !d) { free(q); free(d); return 0; }
    if (quant_f32_to_q8_0(wf, N, K, q, d) != 0) {
        free(q); free(d); return 0;
    }
    if (max_sc_seen) {
        size_t nd = (size_t)N * (size_t)(K / 32);
        for (size_t i = 0; i < nd; i++) {
            float av = fabsf(d[i]);
            if (av > *max_sc_seen) *max_sc_seen = av;
        }
    }
    size_t got = pack_q8_from_arrays(q, d, N, K, out);
    free(q);
    free(d);
    return got;
}

static int run_dense_27b(TriPiRuntime *rt, TriPiGguf *g, const char *gguf_path, const char *out_dir,
                         int dense_fmt, int ff_npu, int attn_npu, int wo_npu,
                         bool tscale_f16, int l_start, int l_end) {
    const bool is_tern = (dense_fmt == 1);
    const bool is_q8   = (dense_fmt == 2);
    const char *mode_tag = is_tern ? "dense-tern" : (is_q8 ? "dense-q8" : "dense-q4t");
    const char *fmt_str  = is_tern ? "tern" : (is_q8 ? "q8" : "q4t");
    if (is_q8 && !tscale_f16) {
        fprintf(stderr, "error: --mode dense-q8 requires --tscale f16 (--tscale f32 is unsupported for dense-q8)\n");
        return 1;
    }
    const char *arch = tripi_gguf_arch(g);
    int nl = tripi_gguf_base_block_count(g, NULL);
    int H  = (int)tripi_gguf_arch_i64(g, "embedding_length", 0);
    int FF = (int)tripi_gguf_arch_i64(g, "feed_forward_length", 0);
    int hdmd_bs = (int)tripi_gguf_get_i64(g, "prism.hadamard.block_size", 0);
    if (hdmd_bs > 1 && hdmd_bs != 1024) {
        fprintf(stderr, "error: unsupported prism.hadamard.block_size=%d (Zhouyi V3 Dense-27B Hadamard kernel requires 1024)\n",
                hdmd_bs);
        return 1;
    }
    int req_align = (hdmd_bs > 1) ? hdmd_bs : 128;
    if (ff_npu <= 0) {
        if (strcmp(arch, "flung") == 0)             ff_npu = 5760;
        else if (strcmp(arch, "nanbeige") == 0)     ff_npu = 6144;
        else if (strcmp(arch, "quokka") == 0)       ff_npu = 8192;
        else if (strcmp(arch, "muse-glimmer") == 0) ff_npu = 11264;
        else                                        ff_npu = is_tern ? 8192 : 9984;
        if (FF > 0 && ff_npu > FF) ff_npu = (FF / req_align) * req_align;
    }
    if (nl <= 0 || H <= 0 || FF <= 0 || ff_npu > FF || (ff_npu % req_align) != 0 || (H % 128) != 0 ||
        attn_npu < 0 || (attn_npu > 0 && (attn_npu % 16) != 0) ||
        wo_npu < 0 || (wo_npu > 0 && (wo_npu > H || (wo_npu % 16) != 0))) {
        fprintf(stderr, "error: invalid dense geometry nl=%d H=%d FF=%d ff_npu=%d attn_npu=%d wo_npu=%d align=%d\n",
                nl, H, FF, ff_npu, attn_npu, wo_npu, req_align);
        return 1;
    }

    if (l_start < 0) l_start = 0;
    if (l_end < 0 || l_end >= nl) l_end = nl - 1;
    if (l_start > l_end) {
        fprintf(stderr, "error: invalid --layers range %d..%d (nl=%d)\n", l_start, l_end, nl);
        return 1;
    }

    char model_fp[TRIPI_SHA256_HEX];
    if (tripi_hash_gguf_model(g, 0, model_fp) != 0 || !model_fp[0]) {
        fprintf(stderr, "error: failed to compute GGUF model_fingerprint\n");
        return 1;
    }
    bool is_partial = (l_start > 0 || l_end < nl - 1);
    if (check_existing_cache_provenance(out_dir, "meta.json", model_fp, is_partial, false) != 0) {
        return 1;
    }

    /* Verify down_hadamard is uniform across all layers (TNPU0002 applies one graph-level Hadamard flag) */
    bool global_down_hdmd = (hdmd_bs > 1 && gguf_hdmd_has_weight(g, "blk.0.ffn_down.weight"));
    if (is_q8 && global_down_hdmd) {
        fprintf(stderr, "error: --mode dense-q8 does not support down_hadamard checkpoints (use --mode dense-q4t or --mode dense-tern)\n");
        return 1;
    }
    if (hdmd_bs > 1) {
        for (int l = 0; l < nl; l++) {
            char dn_chk[64];
            snprintf(dn_chk, sizeof(dn_chk), "blk.%d.ffn_down.weight", l);
            bool l_hdmd = gguf_hdmd_has_weight(g, dn_chk);
            if (l_hdmd != global_down_hdmd) {
                fprintf(stderr, "error: heterogeneous prism.hadamard.weight_names on %s (expected uniform %s across all %d layers)\n",
                        dn_chk, global_down_hdmd ? "true" : "false", nl);
                return 1;
            }
        }
    }

    float *signs_ff = NULL;
    int8_t *post_signs_h = NULL, *post_signs_ff = NULL, *post_signs_wo = NULL;
    const char *sign_mode = tripi_gguf_get_str(g, "prism.hadamard.sign_mode", "");
    bool is_explicit_post = (hdmd_bs > 1 && strcmp(sign_mode, "explicit-post") == 0);
    if (hdmd_bs > 1 && strcmp(sign_mode, "explicit") == 0 && global_down_hdmd) {
        const TriPiGgufKv *kv_sw = tripi_gguf_find_kv(g, "prism.hadamard.sign_widths");
        const TriPiGgufKv *kv_sv = tripi_gguf_find_kv(g, "prism.hadamard.sign_values");
        if (!kv_sw || !kv_sv || kv_sw->vtype != TRIPI_GGUF_TYPE_ARRAY || kv_sv->vtype != TRIPI_GGUF_TYPE_ARRAY) {
            fprintf(stderr, "error: prism.hadamard.sign_mode='explicit' requires sign_widths and sign_values arrays\n");
            return 1;
        }
        uint64_t off = 0;
        for (uint64_t i = 0; i < kv_sw->v.arr.count; i++) {
            int w = (int)tripi_gguf_arr_i64(&kv_sw->v.arr, i);
            if (w <= 0) {
                fprintf(stderr, "error: invalid Hadamard sign width %d\n", w);
                return 1;
            }
            if (w == FF) {
                if (off + (uint64_t)ff_npu > kv_sv->v.arr.count) {
                    fprintf(stderr, "error: truncated prism.hadamard.sign_values for FF=%d\n", FF);
                    return 1;
                }
                signs_ff = (float *)malloc((size_t)ff_npu * sizeof(float));
                if (!signs_ff) {
                    fprintf(stderr, "error: out of memory allocating Hadamard FFN signs\n");
                    return 1;
                }
                for (int r = 0; r < ff_npu; r++) signs_ff[r] = (float)tripi_gguf_arr_f64(&kv_sv->v.arr, off + (uint64_t)r);
                break;
            }
            off += (uint64_t)w;
        }
        if (!signs_ff) {
            fprintf(stderr, "error: missing required explicit Hadamard signs for FF=%d\n", FF);
            return 1;
        }
    } else if (is_explicit_post) {
        if (load_hdmd_post_signs(g, H, &post_signs_h) < 0 ||
            load_hdmd_post_signs(g, FF, &post_signs_ff) < 0) {
            fprintf(stderr, "error: failed to load explicit-post Hadamard sign arrays (corrupt metadata or OOM)\n");
            free(post_signs_h); free(post_signs_ff);
            return 1;
        }
    }
    const float down_norm_fold = (hdmd_bs > 1) ? (1.0f / sqrtf((float)hdmd_bs)) : 1.0f;

    int wo_k = 0;
    if (wo_npu > 0) {
        const TriPiGgufTensor *wt0 = tripi_gguf_find_tensor(g, "blk.0.ssm_out.weight");
        if (!wt0) wt0 = tripi_gguf_find_tensor(g, "blk.0.attn_output.weight");
        if (!wt0 || !gguf_is_2d(wt0)) {
            fprintf(stderr, "error: missing or non-2D blk.0 ssm_out/attn_output for wo_npu\n");
            free(signs_ff); free(post_signs_h); free(post_signs_ff);
            return 1;
        }
        wo_k = (int)wt0->dims[0];
        if (wo_k <= 0 || (wo_k % 128) != 0) {
            fprintf(stderr, "error: Dense-27B wo_k=%d must be positive and a multiple of 128\n", wo_k);
            free(signs_ff); free(post_signs_h); free(post_signs_ff);
            return 1;
        }
        if (is_explicit_post && load_hdmd_post_signs(g, wo_k, &post_signs_wo) < 0) {
            fprintf(stderr, "error: failed to load explicit-post Hadamard signs for wo_k=%d\n", wo_k);
            free(signs_ff); free(post_signs_h); free(post_signs_ff);
            return 1;
        }
    }

    const int ng_gu = (ff_npu + 47) / 48;
    const int ng_dn = (H + 47) / 48;
    const int ng_ap = (attn_npu > 0) ? ((attn_npu + 47) / 48) : 0;
    const int ng_wo = (wo_npu > 0) ? ((wo_npu + 47) / 48) : 0;
    const int sl_k  = is_q8 ? 32 : 128;
    const size_t sl_b = is_q8 ? 1632u : (is_tern ? (tscale_f16 ? 1632u : 1728u) : (tscale_f16 ? 3168u : 3264u));
    const size_t S_gu = (size_t)ng_gu * (size_t)(H / sl_k) * sl_b;
    const size_t S_dn = (size_t)ng_dn * (size_t)(ff_npu / sl_k) * sl_b;
    const size_t S_ap = (attn_npu > 0) ? ((size_t)ng_ap * (size_t)(H / sl_k) * sl_b) : 0u;
    const size_t S_wo = (wo_npu > 0)   ? ((size_t)ng_wo * (size_t)(wo_k / sl_k) * sl_b) : 0u;

    int max_rows = ff_npu;
    if (H > max_rows) max_rows = H;
    if (attn_npu > max_rows) max_rows = attn_npu;
    if (wo_npu > max_rows) max_rows = wo_npu;
    int max_cols = FF;
    if (H > max_cols) max_cols = H;
    if (wo_k > max_cols) max_cols = wo_k;

    int32_t *row_ids = (int32_t *)malloc((size_t)max_rows * sizeof(int32_t));
    size_t max_stream = S_gu;
    if (S_dn > max_stream) max_stream = S_dn;
    if (S_ap > max_stream) max_stream = S_ap;
    if (S_wo > max_stream) max_stream = S_wo;
    uint8_t *st_buf = (uint8_t *)malloc(max_stream + 64u);
    if (!row_ids || !st_buf) {
        fprintf(stderr, "error: out of memory allocating Dense-27B pack buffers\n");
        free(st_buf); free(row_ids); free(signs_ff); free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
        return 1;
    }
    for (int r = 0; r < max_rows; r++) row_ids[r] = r;

    float max_sc_seen = 0.0f;
    double t0 = tripi_mono_sec();
    if (!tscale_f16) {
        fprintf(stderr,
                "[tripi-pack-npu:%s] warning: --tscale f32 is incompatible with tripi-build-tnpu --mode dense27b "
                "(VLIW kernels require --tscale f16, the default)\n",
                mode_tag);
    }
    fprintf(stderr, "[tripi-pack-npu:%s] %dL (run %d..%d) H=%d FF=%d ff_npu=%d attn_npu=%d wo_npu=%d S_gu=%zu S_dn=%zu\n",
            mode_tag, nl, l_start, l_end, H, FF, ff_npu, attn_npu, wo_npu, S_gu, S_dn);

    const char *fks[3] = { "gate", "up", "down" };
    for (int l = l_start; l <= l_end; l++) {
        double tl0 = tripi_mono_sec();
        char dn_name[64];
        snprintf(dn_name, sizeof(dn_name), "blk.%d.ffn_down.weight", l);
        bool layer_has_hdmd_dn = (hdmd_bs > 1 && gguf_hdmd_has_weight(g, dn_name));

        /* FFN: gate, up, down (supports fused blk.L.ffn_up [H, 2*FF] for FLUNG-8B) */
        for (int ki = 0; ki < 3; ki++) {
            char tnm[64];
            snprintf(tnm, sizeof(tnm), "blk.%d.ffn_%s.weight", l, fks[ki]);
            const TriPiGgufTensor *t = tripi_gguf_find_tensor(g, tnm);
            const uint8_t *t_src_ptr = t ? t->ptr : NULL;
            bool fused_ffn_up = false;
            if (ki < 2) {
                const TriPiGgufTensor *t_up = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_up.weight", l);
                if (!tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_gate.weight", l) &&
                    gguf_is_2d(t_up) && (int)t_up->dims[0] == H && (int)t_up->dims[1] == 2 * FF) {
                    t = t_up;
                    fused_ffn_up = true;
                    t_src_ptr = t_up->ptr + ((ki == 0) ? 0u : ((size_t)FF * (size_t)t_up->row_bytes));
                    snprintf(tnm, sizeof(tnm), "blk.%d.ffn_up.weight", l);
                }
            }
            int N_mat = (ki < 2) ? ff_npu : H;
            int K_mat = (ki < 2) ? H      : ff_npu;
            int K_full = (ki < 2) ? H : FF;
            if (!check_tensor_2d_supported(t, tnm, K_full, N_mat)) {
                free(st_buf); free(row_ids); free(signs_ff); free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
                return 1;
            }
            size_t want_sz = (ki < 2) ? S_gu : S_dn;
            size_t got = 0;

            if (is_tern && (t->ggml_type == TRIPI_GGML_PQ2_0 || t->ggml_type == TRIPI_GGML_TQ1_0)) {
                int8_t *wi8 = (int8_t *)malloc((size_t)N_mat * (size_t)K_mat);
                float  *sc  = (float  *)malloc((size_t)N_mat * (size_t)(K_mat / 128) * sizeof(float));
                if (!wi8 || !sc) {
                    free(wi8); free(sc);
                    free(st_buf); free(row_ids); free(signs_ff); free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
                    return 1;
                }
                if (t->ggml_type == TRIPI_GGML_PQ2_0) {
                    if (is_explicit_post && gguf_hdmd_has_weight(g, tnm)) {
                        fprintf(stderr, "error: PQ2_0 tensor %s cannot use explicit-post Hadamard sign folding\n", tnm);
                        free(wi8); free(sc);
                        free(st_buf); free(row_ids); free(signs_ff); free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
                        return 1;
                    }
                    unpack_pq2_0_sub(t_src_ptr, N_mat, (int)t->dims[0], K_mat, wi8, sc);
                } else {
                    bool need_ps = (is_explicit_post && gguf_hdmd_has_weight(g, tnm));
                    const int8_t *ps = need_ps ? ((ki < 2) ? post_signs_h : post_signs_ff) : NULL;
                    if (need_ps && !ps) {
                        fprintf(stderr, "error: missing required explicit-post Hadamard signs for %s\n", tnm);
                        free(wi8); free(sc);
                        free(st_buf); free(row_ids); free(signs_ff); free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
                        return 1;
                    }
                    unpack_tq1_0_sub(t_src_ptr, N_mat, (int)t->dims[0], K_mat, ps, wi8, sc);
                }
                int nb = K_mat / 128;
                if (ki == 1 && layer_has_hdmd_dn && signs_ff) {
                    for (int r = 0; r < N_mat; r++) {
                        float sg = signs_ff[r];
                        for (int b = 0; b < nb; b++) sc[(size_t)r * (size_t)nb + (size_t)b] *= sg;
                    }
                } else if (ki == 2 && layer_has_hdmd_dn) {
                    for (size_t idx = 0; idx < (size_t)N_mat * (size_t)nb; idx++) sc[idx] *= down_norm_fold;
                }
                for (size_t idx = 0; idx < (size_t)N_mat * (size_t)nb; idx++) {
                    float av = fabsf(sc[idx]);
                    if (av > max_sc_seen) max_sc_seen = av;
                    if (tscale_f16 && av >= 1.99f) sc[idx] = (sc[idx] > 0.0f) ? 1.99f : -1.99f;
                }
                got = pack_tern_from_arrays(wi8, sc, N_mat, K_mat, tscale_f16, st_buf);
                free(wi8); free(sc);
            } else {
                if (is_explicit_post && gguf_hdmd_has_weight(g, tnm)) {
                    fprintf(stderr, "error: %s requires explicit-post Hadamard sign folding (use --mode dense-tern on TQ1_0)\n", tnm);
                    free(st_buf); free(row_ids); free(signs_ff); free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
                    return 1;
                }
                float *wf = (float *)malloc((size_t)N_mat * (size_t)t->dims[0] * sizeof(float));
                if (!wf) {
                    free(st_buf); free(row_ids); free(signs_ff); free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
                    return 1;
                }
                tripi_v4_dequant_rows_f32(rt, t_src_ptr, t->ggml_type, row_ids, N_mat, (int)t->dims[0], wf);
                float *wsub = wf;
                if (K_mat < (int)t->dims[0]) {
                    wsub = (float *)malloc((size_t)N_mat * (size_t)K_mat * sizeof(float));
                    if (!wsub) {
                        free(wf);
                        free(st_buf); free(row_ids); free(signs_ff); free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
                        return 1;
                    }
                    for (int r = 0; r < N_mat; r++) {
                        memcpy(wsub + (size_t)r * (size_t)K_mat, wf + (size_t)r * (size_t)t->dims[0], (size_t)K_mat * sizeof(float));
                    }
                    free(wf);
                }
                if (ki == 1 && layer_has_hdmd_dn && signs_ff) {
                    for (int r = 0; r < N_mat; r++) {
                        float sg = signs_ff[r];
                        float *wr = wsub + (size_t)r * (size_t)K_mat;
                        for (int c = 0; c < K_mat; c++) wr[c] *= sg;
                    }
                } else if (ki == 2 && layer_has_hdmd_dn) {
                    size_t ne = (size_t)N_mat * (size_t)K_mat;
                    for (size_t idx = 0; idx < ne; idx++) wsub[idx] *= down_norm_fold;
                }
                if (is_q8) {
                    got = pack_dense_f32_q8(wsub, N_mat, K_mat, st_buf, &max_sc_seen);
                } else if (is_tern) {
                    int8_t *wi8 = (int8_t *)malloc((size_t)N_mat * (size_t)K_mat);
                    float  *sc  = (float  *)malloc((size_t)N_mat * (size_t)(K_mat / 128) * sizeof(float));
                    if (!wi8 || !sc) {
                        free(wi8); free(sc); free(wsub);
                        free(st_buf); free(row_ids); free(signs_ff); free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
                        return 1;
                    }
                    quant_f32_to_tern(wsub, N_mat, K_mat, wi8, sc);
                    for (size_t idx = 0; idx < (size_t)N_mat * (size_t)(K_mat / 128); idx++) {
                        float av = fabsf(sc[idx]);
                        if (av > max_sc_seen) max_sc_seen = av;
                        if (tscale_f16 && av >= 1.99f) sc[idx] = (sc[idx] > 0.0f) ? 1.99f : -1.99f;
                    }
                    got = pack_tern_from_arrays(wi8, sc, N_mat, K_mat, tscale_f16, st_buf);
                    free(wi8); free(sc);
                } else {
                    uint8_t  *u  = (uint8_t  *)malloc((size_t)N_mat * (size_t)K_mat);
                    uint16_t *sc = (uint16_t *)malloc((size_t)N_mat * (size_t)(K_mat / 128) * sizeof(uint16_t));
                    if (!u || !sc) {
                        free(u); free(sc); free(wsub);
                        free(st_buf); free(row_ids); free(signs_ff); free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
                        return 1;
                    }
                    quant_f32_to_q4t(wsub, N_mat, K_mat, true, tscale_f16 ? 0.495f : 65500.0f, u, sc, &max_sc_seen);
                    got = pack_q4t_from_arrays(u, sc, N_mat, K_mat, tscale_f16, st_buf);
                    free(u); free(sc);
                }
                free(wsub);
            }
            char outp[1024];
            snprintf(outp, sizeof(outp), "%s/L%d_%s.bin", out_dir, l, fks[ki]);
            if (got != want_sz || tripi_io_write_file_atomic(outp, st_buf, got) != 0) {
                fprintf(stderr, "error: write %s failed (got=%zu want=%zu)\n", outp, got, want_sz);
                free(st_buf); free(row_ids); free(signs_ff); free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
                return 1;
            }
            if (!fused_ffn_up || ki == 1) tripi_gguf_fadvise_tensor(g, t, 4);
        }

        /* Optional attn_npu (GDN attn_gate [+ attn_qkv tail], fused attn_qkv_gate, Full-Attn attn_q[:attn_npu], or FLUNG fused attn_qkv[:attn_npu]) */
        if (attn_npu > 0) {
            const TriPiGgufTensor *tq_plain = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_q.weight", l);
            const TriPiGgufTensor *tg = (!tq_plain) ? tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_gate.weight", l) : NULL;
            const TriPiGgufTensor *tqz = (!tq_plain && !tg) ? tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_qkv_gate.weight", l) : NULL;
            const TriPiGgufTensor *tqkv_plain = (!tq_plain && !tg && !tqz) ? tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_qkv.weight", l) : NULL;
            bool is_gdn = (tg != NULL || tqz != NULL);
            char anm[64];
            snprintf(anm, sizeof(anm),
                     tqz ? "blk.%d.attn_qkv_gate.weight"
                         : (is_gdn ? "blk.%d.attn_gate.weight"
                                   : (tq_plain ? "blk.%d.attn_q.weight" : "blk.%d.attn_qkv.weight")), l);
            const TriPiGgufTensor *t = tg ? tg : (tqz ? tqz : (tq_plain ? tq_plain : tqkv_plain));
            if (!check_tensor_2d_supported(t, anm, H, 1)) {
                free(st_buf); free(row_ids); free(signs_ff); free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
                return 1;
            }
            const uint8_t *prim_ptr = t->ptr;
            int n_prim = (int)t->dims[1];
            const TriPiGgufTensor *tqkv = NULL;
            const uint8_t *qkv_ptr = NULL;
            int qkv_type = 0;
            char qnm[64];
            snprintf(qnm, sizeof(qnm), "blk.%d.attn_qkv.weight", l);
            int qkv_rows = 0;
            if (tqz) {
                int gdn_dk = (int)tripi_gguf_arch_i64(g, "ssm.state_size", 128);
                int gdn_nk = (int)tripi_gguf_arch_i64(g, "ssm.group_count", 16);
                int gdn_nv = (int)tripi_gguf_arch_i64(g, "ssm.time_step_rank", 32);
                int inner  = (int)tripi_gguf_arch_i64(g, "ssm.inner_size", gdn_nv * gdn_dk);
                int gdn_dv = (gdn_nv > 0) ? (inner / gdn_nv) : 128;
                int gdn_c  = 2 * gdn_nk * gdn_dk + gdn_nv * gdn_dv;
                int gdn_z  = gdn_nv * gdn_dv;
                if ((int)tqz->dims[1] != gdn_c + gdn_z) {
                    fprintf(stderr, "error: blk.%d attn_qkv_gate has %lld rows != gdn_c(%d)+gdn_z(%d)\n",
                            l, (long long)tqz->dims[1], gdn_c, gdn_z);
                    free(st_buf); free(row_ids); free(signs_ff); free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
                    return 1;
                }
                n_prim   = gdn_z;
                prim_ptr = tqz->ptr + (size_t)gdn_c * (size_t)tqz->row_bytes;
                qkv_ptr  = tqz->ptr;
                qkv_type = tqz->ggml_type;
                qkv_rows = gdn_c;
            }
            if (is_gdn && attn_npu < n_prim) {
                fprintf(stderr, "error: blk.%d GDN attn_gate has %d rows > --attn-npu %d "
                                "(Dense-27B NPU attention requires 0 or >= full GDN gate width %d)\n",
                        l, n_prim, attn_npu, n_prim);
                free(st_buf); free(row_ids); free(signs_ff); free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
                return 1;
            }
            if (attn_npu > n_prim) {
                if (!is_gdn) {
                    fprintf(stderr, "error: blk.%d attn_q has %d rows < attn_npu=%d\n", l, n_prim, attn_npu);
                    free(st_buf); free(row_ids); free(signs_ff); free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
                    return 1;
                }
                if (!tqz) {
                    tqkv = tripi_gguf_find_tensor(g, qnm);
                    if (!check_tensor_2d_supported(tqkv, qnm, H, attn_npu - n_prim)) {
                        free(st_buf); free(row_ids); free(signs_ff); free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
                        return 1;
                    }
                    qkv_ptr  = tqkv->ptr;
                    qkv_type = tqkv->ggml_type;
                    qkv_rows = (int)tqkv->dims[1];
                } else if (attn_npu - n_prim > qkv_rows) {
                    fprintf(stderr, "error: blk.%d fused attn_qkv has %d rows < extra %d\n", l, qkv_rows, attn_npu - n_prim);
                    free(st_buf); free(row_ids); free(signs_ff); free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
                    return 1;
                }
            }
            size_t got = 0;
            if (is_tern && (t->ggml_type == TRIPI_GGML_PQ2_0 || t->ggml_type == TRIPI_GGML_TQ1_0) &&
                (!qkv_ptr || qkv_type == t->ggml_type)) {
                int8_t *wi8 = (int8_t *)malloc((size_t)attn_npu * (size_t)H);
                float  *sc  = (float  *)malloc((size_t)attn_npu * (size_t)(H / 128) * sizeof(float));
                if (!wi8 || !sc) {
                    free(wi8); free(sc);
                    free(st_buf); free(row_ids); free(signs_ff); free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
                    return 1;
                }
                bool need_ps_a = (is_explicit_post && gguf_hdmd_has_weight(g, anm));
                bool need_ps_q = (is_explicit_post &&
                                  ((tqkv && gguf_hdmd_has_weight(g, qnm)) ||
                                   (!tqkv && tqz && gguf_hdmd_has_weight(g, anm))));
                if ((need_ps_a || need_ps_q) && (t->ggml_type == TRIPI_GGML_PQ2_0 || !post_signs_h)) {
                    fprintf(stderr, "error: %s requires explicit-post Hadamard signs on TQ1_0 (missing signs or PQ2_0)\n", anm);
                    free(wi8); free(sc);
                    free(st_buf); free(row_ids); free(signs_ff); free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
                    return 1;
                }
                const int8_t *ps_a = need_ps_a ? post_signs_h : NULL;
                if (is_gdn && attn_npu > n_prim) {
                    int extra = attn_npu - n_prim;
                    if (t->ggml_type == TRIPI_GGML_PQ2_0) {
                        size_t rb = (size_t)(H / 128) * 34u;
                        unpack_pq2_0_sub(prim_ptr, n_prim, H, H, wi8, sc);
                        unpack_pq2_0_sub(qkv_ptr + (size_t)(qkv_rows - extra) * rb, extra, H, H,
                                         wi8 + (size_t)n_prim * (size_t)H, sc + (size_t)n_prim * (size_t)(H / 128));
                    } else {
                        const int8_t *ps_q = need_ps_q ? post_signs_h : NULL;
                        size_t rb = (size_t)(H / 256) * 54u;
                        unpack_tq1_0_sub(prim_ptr, n_prim, H, H, ps_a, wi8, sc);
                        unpack_tq1_0_sub(qkv_ptr + (size_t)(qkv_rows - extra) * rb, extra, H, H, ps_q,
                                         wi8 + (size_t)n_prim * (size_t)H, sc + (size_t)n_prim * (size_t)(H / 128));
                    }
                } else {
                    if (t->ggml_type == TRIPI_GGML_PQ2_0) {
                        unpack_pq2_0_sub(prim_ptr, attn_npu, H, H, wi8, sc);
                    } else {
                        unpack_tq1_0_sub(prim_ptr, attn_npu, H, H, ps_a, wi8, sc);
                    }
                }
                for (size_t idx = 0; idx < (size_t)attn_npu * (size_t)(H / 128); idx++) {
                    float av = fabsf(sc[idx]);
                    if (av > max_sc_seen) max_sc_seen = av;
                    if (tscale_f16 && av >= 1.99f) sc[idx] = (sc[idx] > 0.0f) ? 1.99f : -1.99f;
                }
                got = pack_tern_from_arrays(wi8, sc, attn_npu, H, tscale_f16, st_buf);
                free(wi8); free(sc);
            } else {
                if (is_explicit_post &&
                    (gguf_hdmd_has_weight(g, anm) || (tqkv && gguf_hdmd_has_weight(g, qnm)))) {
                    fprintf(stderr, "error: mixed/non-native explicit-post Hadamard attention not supported on %s\n", anm);
                    free(st_buf); free(row_ids); free(signs_ff); free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
                    return 1;
                }
                float *wf = (float *)malloc((size_t)attn_npu * (size_t)H * sizeof(float));
                if (!wf) {
                    free(st_buf); free(row_ids); free(signs_ff); free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
                    return 1;
                }
                if (is_gdn && attn_npu > n_prim) {
                    int extra = attn_npu - n_prim;
                    tripi_v4_dequant_rows_f32(rt, prim_ptr, t->ggml_type, row_ids, n_prim, H, wf);
                    int32_t *tail_ids = (int32_t *)malloc((size_t)extra * sizeof(int32_t));
                    if (!tail_ids) {
                        free(wf);
                        free(st_buf); free(row_ids); free(signs_ff); free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
                        return 1;
                    }
                    for (int r = 0; r < extra; r++) tail_ids[r] = (qkv_rows - extra) + r;
                    tripi_v4_dequant_rows_f32(rt, qkv_ptr, qkv_type, tail_ids, extra, H,
                                              wf + (size_t)n_prim * (size_t)H);
                    free(tail_ids);
                } else {
                    tripi_v4_dequant_rows_f32(rt, prim_ptr, t->ggml_type, row_ids, attn_npu, H, wf);
                }
                if (is_q8) {
                    got = pack_dense_f32_q8(wf, attn_npu, H, st_buf, &max_sc_seen);
                } else if (is_tern) {
                    int8_t *wi8 = (int8_t *)malloc((size_t)attn_npu * (size_t)H);
                    float  *sc  = (float  *)malloc((size_t)attn_npu * (size_t)(H / 128) * sizeof(float));
                    if (!wi8 || !sc) {
                        free(wi8); free(sc); free(wf);
                        free(st_buf); free(row_ids); free(signs_ff); free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
                        return 1;
                    }
                    quant_f32_to_tern(wf, attn_npu, H, wi8, sc);
                    for (size_t idx = 0; idx < (size_t)attn_npu * (size_t)(H / 128); idx++) {
                        float av = fabsf(sc[idx]);
                        if (av > max_sc_seen) max_sc_seen = av;
                        if (tscale_f16 && av >= 1.99f) sc[idx] = (sc[idx] > 0.0f) ? 1.99f : -1.99f;
                    }
                    got = pack_tern_from_arrays(wi8, sc, attn_npu, H, tscale_f16, st_buf);
                    free(wi8); free(sc);
                } else {
                    uint8_t  *u  = (uint8_t  *)malloc((size_t)attn_npu * (size_t)H);
                    uint16_t *sc = (uint16_t *)malloc((size_t)attn_npu * (size_t)(H / 128) * sizeof(uint16_t));
                    if (!u || !sc) {
                        free(u); free(sc); free(wf);
                        free(st_buf); free(row_ids); free(signs_ff); free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
                        return 1;
                    }
                    quant_f32_to_q4t(wf, attn_npu, H, true, tscale_f16 ? 0.495f : 65500.0f, u, sc, &max_sc_seen);
                    got = pack_q4t_from_arrays(u, sc, attn_npu, H, tscale_f16, st_buf);
                    free(u); free(sc);
                }
                free(wf);
            }
            char outp[1024];
            snprintf(outp, sizeof(outp), "%s/L%d_attn.bin", out_dir, l);
            if (got != S_ap || tripi_io_write_file_atomic(outp, st_buf, got) != 0) {
                free(st_buf); free(row_ids); free(signs_ff); free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
                return 1;
            }
            tripi_gguf_fadvise_tensor(g, t, 4);
            if (tqkv) tripi_gguf_fadvise_tensor(g, tqkv, 4);
        }

        /* Optional wo_npu (ssm_out / attn_output[:wo_npu]) */
        if (wo_npu > 0) {
            const TriPiGgufTensor *t = tripi_gguf_find_tensor_fmt(g, "blk.%d.ssm_out.weight", l);
            if (!t) t = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_output.weight", l);
            if (!check_tensor_2d_supported(t, t ? t->name : "ssm_out/attn_output", wo_k, wo_npu)) {
                free(st_buf); free(row_ids); free(signs_ff); free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
                return 1;
            }
            size_t got = 0;
            if (is_tern && (t->ggml_type == TRIPI_GGML_PQ2_0 || t->ggml_type == TRIPI_GGML_TQ1_0)) {
                int8_t *wi8 = (int8_t *)malloc((size_t)wo_npu * (size_t)wo_k);
                float  *sc  = (float  *)malloc((size_t)wo_npu * (size_t)(wo_k / 128) * sizeof(float));
                if (!wi8 || !sc) {
                    free(wi8); free(sc);
                    free(st_buf); free(row_ids); free(signs_ff); free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
                    return 1;
                }
                bool need_ps_w = (is_explicit_post && gguf_hdmd_has_weight(g, t->name));
                if (t->ggml_type == TRIPI_GGML_PQ2_0) {
                    if (need_ps_w) {
                        fprintf(stderr, "error: PQ2_0 tensor %s cannot use explicit-post Hadamard sign folding\n", t->name);
                        free(wi8); free(sc);
                        free(st_buf); free(row_ids); free(signs_ff); free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
                        return 1;
                    }
                    unpack_pq2_0_sub(t->ptr, wo_npu, wo_k, wo_k, wi8, sc);
                } else {
                    const int8_t *ps_w = need_ps_w ? post_signs_wo : NULL;
                    if (need_ps_w && !ps_w) {
                        fprintf(stderr, "error: missing required explicit-post Hadamard signs for %s (wo_k=%d)\n", t->name, wo_k);
                        free(wi8); free(sc);
                        free(st_buf); free(row_ids); free(signs_ff); free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
                        return 1;
                    }
                    unpack_tq1_0_sub(t->ptr, wo_npu, wo_k, wo_k, ps_w, wi8, sc);
                }
                for (size_t idx = 0; idx < (size_t)wo_npu * (size_t)(wo_k / 128); idx++) {
                    float av = fabsf(sc[idx]);
                    if (av > max_sc_seen) max_sc_seen = av;
                    if (tscale_f16 && av >= 1.99f) sc[idx] = (sc[idx] > 0.0f) ? 1.99f : -1.99f;
                }
                got = pack_tern_from_arrays(wi8, sc, wo_npu, wo_k, tscale_f16, st_buf);
                free(wi8); free(sc);
            } else {
                if (is_explicit_post && gguf_hdmd_has_weight(g, t->name)) {
                    fprintf(stderr, "error: %s requires explicit-post Hadamard sign folding (use --mode dense-tern on TQ1_0)\n", t->name);
                    free(st_buf); free(row_ids); free(signs_ff); free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
                    return 1;
                }
                float *wf = (float *)malloc((size_t)wo_npu * (size_t)wo_k * sizeof(float));
                if (!wf) {
                    free(st_buf); free(row_ids); free(signs_ff); free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
                    return 1;
                }
                tripi_v4_dequant_rows_f32(rt, t->ptr, t->ggml_type, row_ids, wo_npu, wo_k, wf);
                if (is_q8) {
                    got = pack_dense_f32_q8(wf, wo_npu, wo_k, st_buf, &max_sc_seen);
                } else if (is_tern) {
                    int8_t *wi8 = (int8_t *)malloc((size_t)wo_npu * (size_t)wo_k);
                    float  *sc  = (float  *)malloc((size_t)wo_npu * (size_t)(wo_k / 128) * sizeof(float));
                    if (!wi8 || !sc) {
                        free(wi8); free(sc); free(wf);
                        free(st_buf); free(row_ids); free(signs_ff); free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
                        return 1;
                    }
                    quant_f32_to_tern(wf, wo_npu, wo_k, wi8, sc);
                    for (size_t idx = 0; idx < (size_t)wo_npu * (size_t)(wo_k / 128); idx++) {
                        float av = fabsf(sc[idx]);
                        if (av > max_sc_seen) max_sc_seen = av;
                        if (tscale_f16 && av >= 1.99f) sc[idx] = (sc[idx] > 0.0f) ? 1.99f : -1.99f;
                    }
                    got = pack_tern_from_arrays(wi8, sc, wo_npu, wo_k, tscale_f16, st_buf);
                    free(wi8); free(sc);
                } else {
                    uint8_t  *u  = (uint8_t  *)malloc((size_t)wo_npu * (size_t)wo_k);
                    uint16_t *sc = (uint16_t *)malloc((size_t)wo_npu * (size_t)(wo_k / 128) * sizeof(uint16_t));
                    if (!u || !sc) {
                        free(u); free(sc); free(wf);
                        free(st_buf); free(row_ids); free(signs_ff); free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
                        return 1;
                    }
                    quant_f32_to_q4t(wf, wo_npu, wo_k, true, tscale_f16 ? 0.495f : 65500.0f, u, sc, &max_sc_seen);
                    got = pack_q4t_from_arrays(u, sc, wo_npu, wo_k, tscale_f16, st_buf);
                    free(u); free(sc);
                }
                free(wf);
            }
            char outp[1024];
            snprintf(outp, sizeof(outp), "%s/L%d_wo.bin", out_dir, l);
            if (got != S_wo || tripi_io_write_file_atomic(outp, st_buf, got) != 0) {
                free(st_buf); free(row_ids); free(signs_ff); free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
                return 1;
            }
            tripi_gguf_fadvise_tensor(g, t, 4);
        }

        if (l == l_start || l == l_end || ((l - l_start) % 8 == 0)) {
            fprintf(stderr, "[tripi-pack-npu:%s] L%02d/%02d done in %.2fs\n",
                    mode_tag, l, l_end, tripi_mono_sec() - tl0);
        }
    }

    char abs_gguf[PATH_MAX];
    resolve_abs_path(gguf_path, abs_gguf, sizeof(abs_gguf));
    uint64_t layer_b = 2ULL * (uint64_t)S_gu + (uint64_t)S_dn + (uint64_t)S_ap + (uint64_t)S_wo;
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 1536);
    tripi_jb_puts(&jb, "{\n  \"gguf\": ");
    tripi_jb_cstr(&jb, abs_gguf);
    tripi_jb_puts(&jb, ",\n  \"arch\": ");
    tripi_jb_cstr(&jb, arch);
    int meta_gdn_nv = (int)tripi_gguf_arch_i64(g, "ssm.time_step_rank", 0);
    int meta_gdn_dk = (int)tripi_gguf_arch_i64(g, "ssm.state_size", 128);
    int meta_gdn_inner = (meta_gdn_nv > 0) ? (int)tripi_gguf_arch_i64(g, "ssm.inner_size", meta_gdn_nv * meta_gdn_dk) : 0;
    tripi_jb_printf(&jb,
        ",\n  \"nl\": %d,\n  \"H\": %d,\n  \"FF\": %d,\n  \"ff_npu\": %d,\n  \"attn_npu\": %d,\n  \"gdn_z\": %d,\n  \"wo_npu\": %d,\n  \"wo_k\": %d,"
        "\n  \"fmt\": \"%s\",\n  \"tscale\": \"%s\","
        "\n  \"ng_gu\": %d,\n  \"ng_dn\": %d,\n  \"ng_ap\": %d,\n  \"ng_wo\": %d,"
        "\n  \"npad_gu\": %d,\n  \"npad_dn\": %d,"
        "\n  \"S_gu\": %zu,\n  \"S_dn\": %zu,\n  \"S_ap\": %zu,\n  \"S_wo\": %zu,"
        "\n  \"layer_bytes\": %llu,\n  \"total_bytes\": %llu,\n  \"max_scale_seen\": %.6f,"
        "\n  \"hadamard_bs\": %d,\n  \"down_hadamard\": %s,\n  \"model_fingerprint\": ",
        nl, H, FF, ff_npu, attn_npu, meta_gdn_inner, wo_npu, wo_k,
        fmt_str, tscale_f16 ? "f16" : "f32",
        ng_gu, ng_dn, ng_ap, ng_wo, ng_gu * 48, ng_dn * 48,
        S_gu, S_dn, S_ap, S_wo,
        (unsigned long long)layer_b, (unsigned long long)((uint64_t)nl * layer_b),
        max_sc_seen, hdmd_bs, global_down_hdmd ? "true" : "false");
    tripi_jb_cstr(&jb, model_fp);
    tripi_jb_puts(&jb, "\n}\n");
    char mp[1024];
    snprintf(mp, sizeof(mp), "%s/meta.json", out_dir);
    int wrc = jb.buf ? tripi_io_write_file_atomic(mp, jb.buf, jb.len) : -1;
    tripi_jb_free(&jb);
    free(st_buf); free(row_ids); free(signs_ff);
    free(post_signs_h); free(post_signs_ff); free(post_signs_wo);
    if (wrc != 0) {
        fprintf(stderr, "error: failed to write %s\n", mp);
        return 1;
    }

    fprintf(stderr, "[tripi-pack-npu:%s] DONE in %.2fs\n", mode_tag, tripi_mono_sec() - t0);
    return 0;
}

/* ============================================================================
 * 4. Modes: gemma4-q4t, gemma4-rco, gemma4-q8
 * ============================================================================ */
static bool gemma4_layer_fmt_supported(const char *f) {
    return f && (strcmp(f, "q8") == 0 || strcmp(f, "q4m") == 0 || strcmp(f, "q4t") == 0 || strcmp(f, "tern") == 0);
}

static bool gemma4_head_fmt_supported(const char *f) {
    return f && (strcmp(f, "q8") == 0 || strcmp(f, "q4m") == 0 || strcmp(f, "q4t") == 0);
}

static int validate_gemma4_recipe(const TriPiJson *recipe) {
    if (!recipe) return 0;
    if (recipe->type != TRIPI_JSON_OBJECT) return -1;
    static const char *str_keys[3] = { "default", "head", "ple" };
    for (int i = 0; i < 3; i++) {
        const TriPiJson *it = tripi_json_get(recipe, str_keys[i]);
        if (!it) continue;
        if (it->type != TRIPI_JSON_STRING || !it->v.str.s || it->v.str.len == 0) {
            fprintf(stderr, "error: Gemma-4 recipe '%s' must be a non-empty format string\n", str_keys[i]);
            return -1;
        }
        bool ok = (strcmp(str_keys[i], "head") == 0)
                ? gemma4_head_fmt_supported(it->v.str.s)
                : gemma4_layer_fmt_supported(it->v.str.s);
        if (!ok) {
            fprintf(stderr, "error: unsupported Gemma-4 format '%s' for recipe '%s'\n", it->v.str.s, str_keys[i]);
            return -1;
        }
    }
    static const char *obj_keys[2] = { "by_linear", "overrides" };
    for (int i = 0; i < 2; i++) {
        const TriPiJson *sub = tripi_json_get(recipe, obj_keys[i]);
        if (!sub) continue;
        if (sub->type != TRIPI_JSON_OBJECT) {
            fprintf(stderr, "error: Gemma-4 recipe '%s' must be a JSON object\n", obj_keys[i]);
            return -1;
        }
        for (size_t k = 0; k < sub->v.obj.len; k++) {
            const TriPiJson *v = sub->v.obj.vals[k];
            if (!v || v->type != TRIPI_JSON_STRING || !v->v.str.s || !gemma4_layer_fmt_supported(v->v.str.s)) {
                fprintf(stderr, "error: invalid Gemma-4 recipe format in %s['%s']\n",
                        obj_keys[i], sub->v.obj.keys[k] ? sub->v.obj.keys[k] : "");
                return -1;
            }
        }
    }
    return 0;
}

static uint8_t *pack_gemma4_subpart(TriPiRuntime *rt, const TriPiGguf *g, const char *const *names, int n_names,
                                    int exp_K, const int *exp_ns,
                                    const char *fmt, bool gsq_clip, size_t *out_sz, int *out_npad, int *out_K) {
    if (!gemma4_layer_fmt_supported(fmt)) {
        fprintf(stderr, "error: unsupported Gemma-4 weight format '%s' (expected q8, q4m, q4t, or tern)\n",
                fmt ? fmt : "(null)");
        return NULL;
    }
    int total_N = 0, K = 0;
    bool all_q8 = true;
    int req_k_align = (strcmp(fmt, "q8") == 0) ? 32 : 128;
    for (int i = 0; i < n_names; i++) {
        const TriPiGgufTensor *t = tripi_gguf_find_tensor(g, names[i]);
        if (!t || !t->ptr || !gguf_is_2d(t) || t->dims[0] == 0 || t->dims[1] == 0) {
            fprintf(stderr, "error: missing or non-2D Gemma-4 tensor '%s'\n", names[i]);
            return NULL;
        }
        if (exp_K > 0 && (int)t->dims[0] != exp_K) {
            fprintf(stderr, "error: Gemma-4 tensor '%s' K=%llu != expected %d\n",
                    names[i], (unsigned long long)t->dims[0], exp_K);
            return NULL;
        }
        if (exp_ns && exp_ns[i] > 0 && (int)t->dims[1] != exp_ns[i]) {
            fprintf(stderr, "error: Gemma-4 tensor '%s' N=%llu != expected %d\n",
                    names[i], (unsigned long long)t->dims[1], exp_ns[i]);
            return NULL;
        }
        if (i == 0) K = (int)t->dims[0];
        else if ((int)t->dims[0] != K) {
            fprintf(stderr, "error: Gemma-4 tensor '%s' K=%llu != %d\n",
                    names[i], (unsigned long long)t->dims[0], K);
            return NULL;
        }
        if (!tripi_v4_row_type_supported(t->ggml_type, K)) {
            fprintf(stderr, "error: unsupported GGML type %d for Gemma-4 tensor '%s' (K=%d)\n",
                    t->ggml_type, names[i], K);
            return NULL;
        }
        total_N += (int)t->dims[1];
        if (t->ggml_type != TRIPI_GGML_Q8_0) all_q8 = false;
    }
    if (K <= 0 || (K % req_k_align) != 0 || total_N <= 0) {
        fprintf(stderr, "error: invalid Gemma-4 subpart shape N=%d K=%d for fmt=%s\n", total_N, K, fmt);
        return NULL;
    }
    int ng = (total_N + 47) / 48;
    *out_npad = ng * 48;
    *out_K    = K;

    if (strcmp(fmt, "q8") == 0) {
        size_t sz = (size_t)ng * (size_t)(K / 32) * 1632u;
        uint8_t *out = (uint8_t *)malloc(sz);
        int8_t  *q   = (int8_t  *)malloc((size_t)total_N * (size_t)K);
        float   *d   = (float   *)malloc((size_t)total_N * (size_t)(K / 32) * sizeof(float));
        if (!out || !q || !d) { free(out); free(q); free(d); return NULL; }
        int off_r = 0;
        for (int i = 0; i < n_names; i++) {
            const TriPiGgufTensor *t = tripi_gguf_find_tensor(g, names[i]);
            int nr = (int)t->dims[1];
            if (all_q8) {
                if (unpack_q8_0_rows(t->ptr, 0, nr, K, q + (size_t)off_r * (size_t)K, d + (size_t)off_r * (size_t)(K / 32)) != 0) {
                    free(out); free(q); free(d); return NULL;
                }
            } else {
                int32_t *rids = (int32_t *)malloc((size_t)nr * sizeof(int32_t));
                float   *wf   = (float   *)malloc((size_t)nr * (size_t)K * sizeof(float));
                if (!rids || !wf) { free(rids); free(wf); free(out); free(q); free(d); return NULL; }
                for (int r = 0; r < nr; r++) rids[r] = r;
                tripi_v4_dequant_rows_f32(rt, t->ptr, t->ggml_type, rids, nr, K, wf);
                int qrc = quant_f32_to_q8_0(wf, nr, K, q + (size_t)off_r * (size_t)K, d + (size_t)off_r * (size_t)(K / 32));
                free(wf); free(rids);
                if (qrc != 0) { free(out); free(q); free(d); return NULL; }
            }
            off_r += nr;
        }
        *out_sz = pack_q8_from_arrays(q, d, total_N, K, out);
        free(q); free(d);
        if (*out_sz != sz) { free(out); return NULL; }
        return out;
    }

    float *w = (float *)malloc((size_t)total_N * (size_t)K * sizeof(float));
    if (!w) return NULL;
    int off_r = 0;
    for (int i = 0; i < n_names; i++) {
        const TriPiGgufTensor *t = tripi_gguf_find_tensor(g, names[i]);
        int nr = (int)t->dims[1];
        int32_t *rids = (int32_t *)malloc((size_t)nr * sizeof(int32_t));
        if (!rids) { free(w); return NULL; }
        for (int r = 0; r < nr; r++) rids[r] = r;
        tripi_v4_dequant_rows_f32(rt, t->ptr, t->ggml_type, rids, nr, K, w + (size_t)off_r * (size_t)K);
        free(rids);
        off_r += nr;
    }

    uint8_t *out = NULL;
    if (strcmp(fmt, "q4m") == 0) {
        size_t sz = (size_t)ng * (size_t)(K / 128) * 3840u;
        out = (uint8_t *)malloc(sz);
        if (!out) { free(w); return NULL; }
        size_t got = pack_q4m_matrix(w, total_N, K, out);
        if (got != sz) { free(out); free(w); return NULL; }
        *out_sz = got;
    } else if (strcmp(fmt, "tern") == 0) {
        size_t sz = (size_t)ng * (size_t)(K / 128) * 1632u;
        out = (uint8_t *)malloc(sz);
        int8_t *wi8 = (int8_t *)malloc((size_t)total_N * (size_t)K);
        float  *sc  = (float  *)malloc((size_t)total_N * (size_t)(K / 128) * sizeof(float));
        if (!out || !wi8 || !sc) { free(out); free(wi8); free(sc); free(w); return NULL; }
        quant_f32_to_tern(w, total_N, K, wi8, sc);
        *out_sz = pack_tern_from_arrays(wi8, sc, total_N, K, true, out);
        free(wi8); free(sc);
    } else if (strcmp(fmt, "q4t") == 0) {
        size_t sz = (size_t)ng * (size_t)(K / 128) * 3168u;
        out = (uint8_t *)malloc(sz);
        uint8_t  *u  = (uint8_t  *)malloc((size_t)total_N * (size_t)K);
        uint16_t *sc = (uint16_t *)malloc((size_t)total_N * (size_t)(K / 128) * sizeof(uint16_t));
        if (!out || !u || !sc) { free(out); free(u); free(sc); free(w); return NULL; }
        quant_f32_to_q4t(w, total_N, K, gsq_clip, 0.495f, u, sc, NULL);
        *out_sz = pack_q4t_from_arrays(u, sc, total_N, K, true, out);
        free(u); free(sc);
    } else {
        free(w);
        return NULL;
    }
    free(w);
    return out;
}

static const char *gemma4_pick_fmt(const char *mode, const TriPiJson *recipe, int nl, int l, const char *lin_k) {
    if (strcmp(mode, "gemma4-q8") == 0)  return "q8";
    if (strcmp(mode, "gemma4-q4t") == 0) return "q4t";
    /* gemma4-rco: check recipe JSON overrides -> by_linear -> default, else built-in balanced RCO */
    if (recipe) {
        char okey[32];
        snprintf(okey, sizeof(okey), "L%d_%s", l, lin_k);
        const TriPiJson *ov = tripi_json_get(recipe, "overrides");
        if (ov) {
            const char *f = tripi_json_get_str(ov, okey, NULL);
            if (f && f[0]) return f;
        }
        const TriPiJson *bl = tripi_json_get(recipe, "by_linear");
        if (bl) {
            const char *f = tripi_json_get_str(bl, lin_k, NULL);
            if (f && f[0]) return f;
        }
        const char *df = tripi_json_get_str(recipe, "default", NULL);
        if (df && df[0]) return df;
    }
    /* Built-in balanced RCO: early/late sensitive layers & projections in q4m/q8, bulk FFN in q4t */
    if (l <= 1 || l >= nl - 2) return "q4m";
    if (strcmp(lin_k, "pg") == 0 || strcmp(lin_k, "pp") == 0) return "q4m";
    return "q4t";
}

static int64_t g4_arch_i64_or_arr0(const TriPiGguf *g, const char *suffix, int64_t def) {
    const TriPiGgufKv *kv = tripi_gguf_arch_kv(g, suffix);
    if (!kv) return def;
    if (kv->vtype == TRIPI_GGUF_TYPE_ARRAY && kv->v.arr.count > 0) {
        return tripi_gguf_arr_i64(&kv->v.arr, 0);
    }
    return tripi_gguf_arch_i64(g, suffix, def);
}

static int run_gemma4(TriPiRuntime *rt, TriPiGguf *g, const char *gguf_path, const char *out_dir,
                      const char *mode, const char *recipe_path, bool gsq_clip,
                      int max_layers, bool pack_head) {
    int nl      = (int)tripi_gguf_arch_i64(g, "block_count", 35);
    int H       = (int)tripi_gguf_arch_i64(g, "embedding_length", 1536);
    int PLE     = (int)tripi_gguf_arch_i64(g, "embedding_length_per_layer_input", 256);
    int kv_sh   = (int)tripi_gguf_arch_i64(g, "attention.shared_kv_layers", 20);
    int NH      = (int)g4_arch_i64_or_arr0(g, "attention.head_count", 8);
    int NKV     = (int)g4_arch_i64_or_arr0(g, "attention.head_count_kv", 1);
    int hd_swa  = (int)tripi_gguf_arch_i64(g, "attention.key_length_swa", 256);
    int hd_glo  = (int)tripi_gguf_arch_i64(g, "attention.key_length", 512);
    int w_swa   = (int)tripi_gguf_arch_i64(g, "attention.sliding_window", 512);
    int max_ctx = (int)tripi_gguf_arch_i64(g, "context_length", 131072);
    double softcap = 30.0;
    if (tripi_gguf_arch_kv(g, "final_logit_softcapping")) {
        softcap = tripi_gguf_arch_f64(g, "final_logit_softcapping", 30.0);
    } else if (tripi_gguf_arch_kv(g, "final_logit_softcap")) {
        softcap = tripi_gguf_arch_f64(g, "final_logit_softcap", 30.0);
    }
    double rope_theta_local  = tripi_gguf_arch_f64(g, "rope.freq_base_swa", 10000.0);
    double rope_theta_global = tripi_gguf_arch_f64(g, "rope.freq_base", 1000000.0);
    int own_lim = nl - kv_sh;
    if (nl <= 0 || nl > 64 || H <= 0 || NH <= 0 || NKV <= 0 || (NH % NKV) != 0 ||
        own_lim <= 0 || own_lim > nl || hd_swa <= 0 || hd_glo <= 0) {
        fprintf(stderr, "error: invalid Gemma-4 geometry nl=%d H=%d PLE=%d NH=%d NKV=%d own=%d\n",
                nl, H, PLE, NH, NKV, own_lim);
        return 1;
    }

    /* Detect per-layer SWA pattern from GGUF sliding_window_pattern (bool array or scalar stride) */
    bool is_swa_arr[64];
    int swa_stride = 5;
    const TriPiGgufKv *kv_swp = tripi_gguf_arch_kv(g, "attention.sliding_window_pattern");
    if (kv_swp && kv_swp->vtype == TRIPI_GGUF_TYPE_ARRAY && kv_swp->v.arr.count >= (uint64_t)nl) {
        int first_glob = -1;
        for (int l = 0; l < nl; l++) {
            is_swa_arr[l] = (tripi_gguf_arr_i64(&kv_swp->v.arr, (uint64_t)l) != 0);
            if (!is_swa_arr[l] && first_glob < 0) first_glob = l;
        }
        swa_stride = (first_glob >= 0) ? (first_glob + 1) : (nl + 1);
    } else if (kv_swp && kv_swp->vtype != TRIPI_GGUF_TYPE_ARRAY) {
        int sp = (int)tripi_gguf_arch_i64(g, "attention.sliding_window_pattern", 5);
        swa_stride = (sp >= 1) ? sp : 5;
        for (int l = 0; l < nl; l++) is_swa_arr[l] = ((l % swa_stride) != (swa_stride - 1));
    } else {
        int first_glob = -1;
        for (int l = 0; l < nl; l++) {
            const TriPiGgufTensor *tq = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_q.weight", l);
            if (gguf_is_2d(tq) && hd_swa != hd_glo && (int)tq->dims[1] == NH * hd_glo) {
                is_swa_arr[l] = false;
            } else if (gguf_is_2d(tq) && hd_swa != hd_glo && (int)tq->dims[1] == NH * hd_swa) {
                is_swa_arr[l] = true;
            } else {
                is_swa_arr[l] = ((l % 5) != 4);
            }
            if (!is_swa_arr[l] && first_glob < 0) first_glob = l;
        }
        swa_stride = (first_glob >= 0) ? (first_glob + 1) : 5;
    }

    int kv_src_swa = -1, kv_src_glob = -1;
    for (int l = 0; l < own_lim; l++) {
        if (is_swa_arr[l]) kv_src_swa  = l;
        else               kv_src_glob = l;
    }
    int vsame_glob = 0;
    if (kv_src_glob >= 0) {
        vsame_glob = (tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_v.weight", kv_src_glob) == NULL) ? 1 : 0;
    }

    /* Detect base FF width and whether shared-KV layers double FFN width (E2B=1, E4B=0) */
    const TriPiGgufKv *kv_ff = tripi_gguf_arch_kv(g, "feed_forward_length");
    int ff_scalar = (int)g4_arch_i64_or_arr0(g, "feed_forward_length", 0);
    const TriPiGgufTensor *tg0 = tripi_gguf_find_tensor(g, "blk.0.ffn_gate.weight");
    if (!gguf_is_2d(tg0) || tg0->dims[1] == 0) {
        fprintf(stderr, "error: missing or non-2D blk.0.ffn_gate.weight\n");
        return 1;
    }
    int FF_base = (int)tg0->dims[1];
    int ff_double_wide = 0;
    if (own_lim < nl) {
        const TriPiGgufTensor *tgs = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_gate.weight", own_lim);
        if (gguf_is_2d(tgs) && (int)tgs->dims[1] == 2 * FF_base) {
            ff_double_wide = 1;
        }
    }

    const TriPiGgufTensor *temb = tripi_gguf_find_tensor(g, "token_embd.weight");
    if (!check_tensor_2d_supported(temb, "token_embd.weight", H, 1)) return 1;
    int vocab = (int)temb->dims[1];
    if (PLE > 0) {
        const TriPiGgufTensor *tple_tok = tripi_gguf_find_tensor(g, "per_layer_token_embd.weight");
        if (!tple_tok || !tple_tok->ptr || !gguf_is_2d(tple_tok) ||
            (int)tple_tok->dims[0] < nl * PLE || (int)tple_tok->dims[1] != vocab ||
            !tripi_v4_row_type_supported(tple_tok->ggml_type, (int)tple_tok->dims[0])) {
            fprintf(stderr, "error: missing or unsupported per_layer_token_embd.weight\n");
            return 1;
        }
    }

    char model_fp[TRIPI_SHA256_HEX];
    if (tripi_hash_gguf_model(g, 0, model_fp) != 0 || !model_fp[0]) {
        fprintf(stderr, "error: failed to compute GGUF model_fingerprint\n");
        return 1;
    }

    TriPiJson *recipe = NULL;
    if (recipe_path && recipe_path[0]) {
        recipe = tripi_json_parse_file(recipe_path);
        if (!recipe || validate_gemma4_recipe(recipe) != 0) {
            fprintf(stderr, "error: invalid --recipe '%s'\n", recipe_path);
            tripi_json_free(recipe);
            return 1;
        }
    }
    const char *def_fmt  = (strcmp(mode, "gemma4-q8") == 0) ? "q8" : ((strcmp(mode, "gemma4-rco") == 0) ? "q4m" : "q4t");
    if (recipe) {
        const char *rf = tripi_json_get_str(recipe, "default", NULL);
        if (rf && rf[0]) def_fmt = rf;
    }
    const char *head_fmt = (recipe && tripi_json_get_str(recipe, "head", NULL)) ? tripi_json_get_str(recipe, "head", def_fmt)
                         : ((strcmp(mode, "gemma4-q8") == 0) ? "q8" : "q4t");
    const char *ple_fmt  = (recipe && tripi_json_get_str(recipe, "ple", NULL)) ? tripi_json_get_str(recipe, "ple", "q8") : "q8";
    if (!gemma4_layer_fmt_supported(def_fmt) || !gemma4_layer_fmt_supported(ple_fmt) || !gemma4_head_fmt_supported(head_fmt)) {
        fprintf(stderr, "error: unsupported Gemma-4 format in recipe/mode (default='%s' ple='%s' head='%s'; head supports q8/q4m/q4t)\n",
                def_fmt ? def_fmt : "", ple_fmt ? ple_fmt : "", head_fmt ? head_fmt : "");
        tripi_json_free(recipe);
        return 1;
    }
    /* Pre-validate every layer/linear format before creating any output file */
    for (int l = 0; l < nl; l++) {
        const char *qkey = (l < own_lim) ? "qkv" : "q";
        const char *chk_keys[6] = { qkey, "o", "gu", "dn", "pg", "pp" };
        int n_chk = (PLE > 0) ? 6 : 4;
        for (int ci = 0; ci < n_chk; ci++) {
            const char *f = gemma4_pick_fmt(mode, recipe, nl, l, chk_keys[ci]);
            if (!gemma4_layer_fmt_supported(f)) {
                fprintf(stderr, "error: unsupported Gemma-4 recipe format '%s' for L%d_%s\n",
                        f ? f : "", l, chk_keys[ci]);
                tripi_json_free(recipe);
                return 1;
            }
        }
    }

    int nl_run = (max_layers > 0 && max_layers < nl) ? max_layers : nl;
    bool is_partial = (nl_run < nl || !pack_head);
    if (check_existing_cache_provenance(out_dir, "gemma4.json", model_fp, is_partial, true) != 0) {
        tripi_json_free(recipe);
        return 1;
    }

    double t0 = tripi_mono_sec();
    fprintf(stderr, "[tripi-pack-npu:%s] %dL (run %d, own=%d) H=%d FF=%d(dw=%d) NH=%d NKV=%d PLE=%d swa_stride=%d vsame_glob=%d vocab=%d head=%s ple=%s\n",
            mode, nl, nl_run, own_lim, H, FF_base, ff_double_wide, NH, NKV, PLE,
            swa_stride, vsame_glob, vocab, head_fmt, ple_fmt);

    for (int l = 0; l < nl_run; l++) {
        bool own    = (l < own_lim);
        bool is_swa = is_swa_arr[l];
        int hd = is_swa ? hd_swa : hd_glo;
        /* Only inspect attn_v on KV-owning layers; shared-KV layers (l >= own_lim) ignore any unused K/V tensors */
        bool vsame = own ? (tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_v.weight", l) == NULL) : false;
        char n0[64], n1[64], n2[64], outp[1024];

        /* 1. qkv (own) or q (shared) */
        const char *qkey = own ? "qkv" : "q";
        const char *qfmt = gemma4_pick_fmt(mode, recipe, nl, l, qkey);
        int q_exp_n[1]  = { NH * hd };
        int kv_exp_n[2] = { NKV * hd, NKV * hd };
        if (own) {
            snprintf(n0, sizeof(n0), "blk.%d.attn_q.weight", l);
            snprintf(n1, sizeof(n1), "blk.%d.attn_k.weight", l);
            snprintf(n2, sizeof(n2), "blk.%d.attn_v.weight", l);
            const char *p0[1] = { n0 };
            const char *p1[2] = { n1, n2 };
            size_t sz0 = 0, sz1 = 0; int np0 = 0, np1 = 0, K0 = 0, K1 = 0;
            uint8_t *b0 = pack_gemma4_subpart(rt, g, p0, 1, H, q_exp_n, qfmt, gsq_clip, &sz0, &np0, &K0);
            uint8_t *b1 = pack_gemma4_subpart(rt, g, p1, vsame ? 1 : 2, H, kv_exp_n, qfmt, gsq_clip, &sz1, &np1, &K1);
            if (!b0 || !b1) { free(b0); free(b1); tripi_json_free(recipe); return 1; }
            uint8_t *cat = (uint8_t *)malloc(sz0 + sz1);
            if (!cat) { free(b0); free(b1); tripi_json_free(recipe); return 1; }
            memcpy(cat, b0, sz0); memcpy(cat + sz0, b1, sz1);
            snprintf(outp, sizeof(outp), "%s/L%d_qkv.bin", out_dir, l);
            int wrc = tripi_io_write_file_atomic(outp, cat, sz0 + sz1);
            free(cat); free(b0); free(b1);
            if (wrc != 0) { tripi_json_free(recipe); return 1; }
        } else {
            snprintf(n0, sizeof(n0), "blk.%d.attn_q.weight", l);
            const char *p0[1] = { n0 };
            size_t sz0 = 0; int np0 = 0, K0 = 0;
            uint8_t *b0 = pack_gemma4_subpart(rt, g, p0, 1, H, q_exp_n, qfmt, gsq_clip, &sz0, &np0, &K0);
            if (!b0) { tripi_json_free(recipe); return 1; }
            snprintf(outp, sizeof(outp), "%s/L%d_q.bin", out_dir, l);
            int wrc = tripi_io_write_file_atomic(outp, b0, sz0);
            free(b0);
            if (wrc != 0) { tripi_json_free(recipe); return 1; }
        }

        /* Determine & verify exact per-layer FFN width (gate == up == down.K) */
        const TriPiGgufTensor *tg_ff = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_gate.weight", l);
        if (!gguf_is_2d(tg_ff) || tg_ff->dims[1] == 0) {
            fprintf(stderr, "error: missing or non-2D blk.%d.ffn_gate.weight\n", l);
            tripi_json_free(recipe);
            return 1;
        }
        int ffn_l = (int)tg_ff->dims[1];
        if (kv_ff && kv_ff->vtype == TRIPI_GGUF_TYPE_ARRAY && (uint64_t)l < kv_ff->v.arr.count) {
            int want_ff = (int)tripi_gguf_arr_i64(&kv_ff->v.arr, (uint64_t)l);
            if (want_ff > 0 && ffn_l != want_ff) {
                fprintf(stderr, "error: blk.%d.ffn_gate.weight N=%d != metadata feed_forward_length[%d]=%d\n",
                        l, ffn_l, l, want_ff);
                tripi_json_free(recipe);
                return 1;
            }
        } else if (ff_scalar > 0 && ffn_l != ff_scalar && !(!own && ffn_l == 2 * ff_scalar)) {
            fprintf(stderr, "error: blk.%d.ffn_gate.weight N=%d incompatible with feed_forward_length=%d\n",
                    l, ffn_l, ff_scalar);
            tripi_json_free(recipe);
            return 1;
        }

        /* 2. o, gu, dn, pg, pp */
        struct { const char *key; const char *t0; const char *t1; int ek; int en0; int en1; } lins[5] = {
            { "o",  "attn_output", NULL,     NH * hd, H,     0     },
            { "gu", "ffn_gate",    "ffn_up", H,       ffn_l, ffn_l },
            { "dn", "ffn_down",    NULL,     ffn_l,   H,     0     },
            { "pg", "inp_gate",    NULL,     H,       PLE,   0     },
            { "pp", "proj",        NULL,     PLE,     H,     0     },
        };
        int n_lin = (PLE > 0) ? 5 : 3;
        for (int li = 0; li < n_lin; li++) {
            snprintf(n0, sizeof(n0), "blk.%d.%s.weight", l, lins[li].t0);
            const char *pts[2] = { n0, NULL };
            int ens[2] = { lins[li].en0, lins[li].en1 };
            int npts = 1;
            if (lins[li].t1) {
                snprintf(n1, sizeof(n1), "blk.%d.%s.weight", l, lins[li].t1);
                pts[1] = n1;
                npts = 2;
            }
            const char *lfmt = gemma4_pick_fmt(mode, recipe, nl, l, lins[li].key);
            size_t sz = 0; int np = 0, K = 0;
            uint8_t *buf = pack_gemma4_subpart(rt, g, pts, npts, lins[li].ek, ens, lfmt, gsq_clip, &sz, &np, &K);
            if (!buf) { tripi_json_free(recipe); return 1; }
            snprintf(outp, sizeof(outp), "%s/L%d_%s.bin", out_dir, l, lins[li].key);
            int wrc = tripi_io_write_file_atomic(outp, buf, sz);
            free(buf);
            if (wrc != 0) { tripi_json_free(recipe); return 1; }
        }
        if (l == nl_run - 1 || (l % 7 == 6)) {
            fprintf(stderr, "[tripi-pack-npu:%s] packed through L%02d in %.2fs\n", mode, l, tripi_mono_sec() - t0);
        }
    }

    if (PLE > 0) {
        const char *pn[1] = { "per_layer_model_proj.weight" };
        int ple_exp_n[1] = { nl * PLE };
        size_t psz = 0; int pnp = 0, pK = 0;
        uint8_t *pb = pack_gemma4_subpart(rt, g, pn, 1, H, ple_exp_n, ple_fmt, gsq_clip, &psz, &pnp, &pK);
        if (!pb) {
            fprintf(stderr, "error: failed to pack per_layer_model_proj.weight\n");
            tripi_json_free(recipe);
            return 1;
        }
        char outp[1024];
        snprintf(outp, sizeof(outp), "%s/ple_proj_q8.bin", out_dir);
        int pwrc = tripi_io_write_file_atomic(outp, pb, psz);
        free(pb);
        if (pwrc != 0) {
            fprintf(stderr, "error: failed to write %s\n", outp);
            tripi_json_free(recipe);
            return 1;
        }
    }

    /* Stream-pack 262K vocab head in bounded 12288-row chunks (avoids 1.6 GB peak allocation!) */
    if (pack_head) {
        char hpath[1024], htmp[1032];
        snprintf(hpath, sizeof(hpath), "%s/head_q8.bin", out_dir);
        snprintf(htmp,  sizeof(htmp),  "%s.tmp", hpath);
        FILE *fh = fopen(htmp, "wb");
        if (!fh) { tripi_json_free(recipe); return 1; }
        const int chunk_g = 256; /* 256 * 48 = 12288 rows per chunk */
        const int ng_tot  = (vocab + 47) / 48;
        int32_t *rids = (int32_t *)malloc((size_t)(chunk_g * 48) * sizeof(int32_t));
        if (!rids) { fclose(fh); unlink(htmp); tripi_json_free(recipe); return 1; }
        for (int g0 = 0; g0 < ng_tot; g0 += chunk_g) {
            int g1 = (g0 + chunk_g < ng_tot) ? (g0 + chunk_g) : ng_tot;
            int r0 = g0 * 48;
            int r1 = (g1 * 48 < vocab) ? (g1 * 48) : vocab;
            int nr = r1 - r0;
            size_t got = 0;
            uint8_t *out = NULL;
            if (strcmp(head_fmt, "q8") == 0) {
                size_t sz = (size_t)(g1 - g0) * (size_t)(H / 32) * 1632u;
                out = (uint8_t *)malloc(sz);
                int8_t *q = (int8_t *)malloc((size_t)nr * (size_t)H);
                float  *d = (float  *)malloc((size_t)nr * (size_t)(H / 32) * sizeof(float));
                if (!out || !q || !d) { free(out); free(q); free(d); free(rids); fclose(fh); unlink(htmp); tripi_json_free(recipe); return 1; }
                int qrc = 0;
                if (temb->ggml_type == TRIPI_GGML_Q8_0) {
                    qrc = unpack_q8_0_rows(temb->ptr, r0, nr, H, q, d);
                } else {
                    float *wf = (float *)malloc((size_t)nr * (size_t)H * sizeof(float));
                    if (!wf) { free(out); free(q); free(d); free(rids); fclose(fh); unlink(htmp); tripi_json_free(recipe); return 1; }
                    for (int i = 0; i < nr; i++) rids[i] = r0 + i;
                    tripi_v4_dequant_rows_f32(rt, temb->ptr, temb->ggml_type, rids, nr, H, wf);
                    qrc = quant_f32_to_q8_0(wf, nr, H, q, d);
                    free(wf);
                }
                got = (qrc == 0) ? pack_q8_from_arrays(q, d, nr, H, out) : 0u;
                free(q); free(d);
                if (got != sz) { free(out); free(rids); fclose(fh); unlink(htmp); tripi_json_free(recipe); return 1; }
            } else {
                float *wf = (float *)malloc((size_t)nr * (size_t)H * sizeof(float));
                if (!wf) { free(rids); fclose(fh); unlink(htmp); tripi_json_free(recipe); return 1; }
                for (int i = 0; i < nr; i++) rids[i] = r0 + i;
                tripi_v4_dequant_rows_f32(rt, temb->ptr, temb->ggml_type, rids, nr, H, wf);
                if (strcmp(head_fmt, "q4m") == 0) {
                    size_t sz = (size_t)(g1 - g0) * (size_t)(H / 128) * 3840u;
                    out = (uint8_t *)malloc(sz);
                    if (!out) { free(wf); free(rids); fclose(fh); unlink(htmp); tripi_json_free(recipe); return 1; }
                    got = pack_q4m_matrix(wf, nr, H, out);
                    if (got != sz) { free(out); free(wf); free(rids); fclose(fh); unlink(htmp); tripi_json_free(recipe); return 1; }
                } else if (strcmp(head_fmt, "q4t") == 0) {
                    size_t sz = (size_t)(g1 - g0) * (size_t)(H / 128) * 3168u;
                    out = (uint8_t *)malloc(sz);
                    uint8_t  *u  = (uint8_t  *)malloc((size_t)nr * (size_t)H);
                    uint16_t *sc = (uint16_t *)malloc((size_t)nr * (size_t)(H / 128) * sizeof(uint16_t));
                    if (!out || !u || !sc) { free(out); free(u); free(sc); free(wf); free(rids); fclose(fh); unlink(htmp); tripi_json_free(recipe); return 1; }
                    quant_f32_to_q4t(wf, nr, H, gsq_clip, 0.495f, u, sc, NULL);
                    got = pack_q4t_from_arrays(u, sc, nr, H, true, out);
                    free(u); free(sc);
                } else {
                    free(wf); free(rids); fclose(fh); unlink(htmp); tripi_json_free(recipe); return 1;
                }
                free(wf);
            }
            if (fwrite(out, 1, got, fh) != got) { free(out); free(rids); fclose(fh); unlink(htmp); tripi_json_free(recipe); return 1; }
            free(out);
        }
        free(rids);
        if (fclose(fh) != 0 || rename(htmp, hpath) != 0) {
            unlink(htmp);
            fprintf(stderr, "error: failed to finalize %s\n", hpath);
            tripi_json_free(recipe);
            return 1;
        }
    }

    /* Emit gemma4.json with absolute GGUF path, model_fingerprint, and full runtime geometry */
    char abs_gguf[PATH_MAX];
    resolve_abs_path(gguf_path, abs_gguf, sizeof(abs_gguf));
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 8192);
    tripi_jb_puts(&jb, "{\n  \"gguf\": ");
    tripi_jb_cstr(&jb, abs_gguf);
    tripi_jb_puts(&jb, ",\n  \"embed_gguf\": ");
    tripi_jb_cstr(&jb, abs_gguf);
    tripi_jb_puts(&jb, ",\n  \"model_fingerprint\": ");
    tripi_jb_cstr(&jb, model_fp);
    tripi_jb_printf(&jb,
        ",\n  \"NL\": %d,\n  \"H\": %d,\n  \"PLE\": %d,\n  \"vocab\": %d,"
        "\n  \"NH\": %d,\n  \"NKV\": %d,\n  \"FF\": %d,\n  \"ff_double_wide\": %d,"
        "\n  \"own_lim\": %d,\n  \"swa_stride\": %d,\n  \"kv_src_swa\": %d,\n  \"kv_src_glob\": %d,"
        "\n  \"vsame_glob\": %d,\n  \"w_swa\": %d,\n  \"hd_swa\": %d,\n  \"hd_glob\": %d,"
        "\n  \"final_logit_softcap\": %.6f,\n  \"max_ctx\": %d,"
        "\n  \"rope_theta_local\": %.6f,\n  \"rope_theta_global\": %.6f,"
        "\n  \"is_swa\": [",
        nl, H, PLE, vocab,
        NH, NKV, FF_base, ff_double_wide,
        own_lim, swa_stride, kv_src_swa, kv_src_glob,
        vsame_glob, w_swa, hd_swa, hd_glo,
        softcap, max_ctx,
        rope_theta_local, rope_theta_global);
    for (int l = 0; l < nl; l++) {
        tripi_jb_printf(&jb, "%s%d", (l > 0) ? "," : "", is_swa_arr[l] ? 1 : 0);
    }
    tripi_jb_printf(&jb,
        "],\n  \"packer\": \"tripi-pack-npu %s mode=%s gsq_clip=%s\",\n  \"gsq_clip\": %s,"
        "\n  \"fmts\": {\n    \"default\": \"%s\",\n    \"head\": \"%s\",\n    \"ple\": \"%s\",\n    \"layers\": {",
        TRIPI_VERSION, mode, gsq_clip ? "true" : "false", gsq_clip ? "true" : "false",
        def_fmt, head_fmt, ple_fmt);
    for (int l = 0; l < nl; l++) {
        bool own = (l < own_lim);
        const char *qk = own ? "qkv" : "q";
        tripi_jb_printf(&jb, "%s\n      \"%d\": {\"%s\":\"%s\",\"o\":\"%s\",\"gu\":\"%s\",\"dn\":\"%s\"",
            (l > 0) ? "," : "", l,
            qk,   gemma4_pick_fmt(mode, recipe, nl, l, qk),
            gemma4_pick_fmt(mode, recipe, nl, l, "o"),
            gemma4_pick_fmt(mode, recipe, nl, l, "gu"),
            gemma4_pick_fmt(mode, recipe, nl, l, "dn"));
        if (PLE > 0) {
            tripi_jb_printf(&jb, ",\"pg\":\"%s\",\"pp\":\"%s\"",
                gemma4_pick_fmt(mode, recipe, nl, l, "pg"),
                gemma4_pick_fmt(mode, recipe, nl, l, "pp"));
        }
        tripi_jb_putc(&jb, '}');
    }
    tripi_jb_puts(&jb, "\n    }\n  }\n}\n");
    char jp[1024];
    snprintf(jp, sizeof(jp), "%s/gemma4.json", out_dir);
    int jrc = jb.buf ? tripi_io_write_file_atomic(jp, jb.buf, jb.len) : -1;
    tripi_jb_free(&jb);
    tripi_json_free(recipe);
    if (jrc != 0) {
        fprintf(stderr, "error: failed to write %s\n", jp);
        return 1;
    }
    fprintf(stderr, "[tripi-pack-npu:%s] DONE in %.2fs\n", mode, tripi_mono_sec() - t0);
    return 0;
}

/* ============================================================================
 * 5. Modes: anima-q8 & anima-q4t (Anima-Gem-2.9B 40L Cosmos DiT 3-Way N-Split)
 * ============================================================================ */
static const TriPiStTensor *anima_st_find_blk(const TriPiSafetensors *st, int l,
                                              const char *net_suf, const char *diff_suf) {
    char b1[256], b2[256], b3[256];
    snprintf(b1, sizeof(b1), "net.blocks.%d.%s", l, net_suf);
    snprintf(b2, sizeof(b2), "blocks.%d.%s", l, net_suf);
    snprintf(b3, sizeof(b3), "transformer_blocks.%d.%s", l, diff_suf);
    const TriPiStTensor *t = tripi_st_find(st, b1);
    if (!t) t = tripi_st_find(st, b2);
    if (!t) t = tripi_st_find(st, b3);
    return t;
}

static size_t anima_cpu_pack_q8(const float *w, int N, int K, uint8_t *dst) {
    if (N <= 0) return 0;
    const int nb32 = K / 32;
    const size_t q8_row = (size_t)nb32 * 34u;
    uint8_t *q8_raw = (uint8_t *)malloc((size_t)N * q8_row);
    if (!q8_raw) return 0;
    for (int r = 0; r < N; r++) {
        const float *wr = w + (size_t)r * (size_t)K;
        uint8_t *dr = q8_raw + (size_t)r * q8_row;
        for (int b = 0; b < nb32; b++) {
            const float *src = wr + (size_t)b * 32u;
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) { float a = fabsf(src[i]); if (a > amax) amax = a; }
            uint16_t d16 = f32_to_f16_rne(amax / 127.0f);
            float d = f16_to_f32_val(d16);
            float inv_d = (d > 1e-12f) ? (1.0f / d) : 0.0f;
            uint8_t *blk = dr + (size_t)b * 34u;
            memcpy(blk, &d16, 2);
            int8_t *qs = (int8_t *)(blk + 2);
            for (int i = 0; i < 32; i++) {
                int q = (int)lrintf(src[i] * inv_d);
                if (q < -127) q = -127; else if (q > 127) q = 127;
                qs[i] = (int8_t)q;
            }
        }
    }
    tripi_v4_pack_q8_0_to_q8i8mm4(q8_raw, N, K, dst);
    free(q8_raw);
    return (size_t)(N / 4) * (size_t)(K / 64) * 272u;
}

static size_t anima_cpu_pack_q4t(const float *w, int N, int K, uint8_t *dst) {
    if (N <= 0) return 0;
    static const float ALPHAS[4] = { 1.00f, 0.92f, 0.84f, 0.76f };
    const int nb_k = K / 128;
    for (int n0 = 0; n0 < N; n0 += 4) {
        for (int bk = 0; bk < nb_k; bk++) {
            uint8_t *blk = dst + ((size_t)(n0 / 4) * (size_t)nb_k + (size_t)bk) * 264u;
            uint16_t *sc = (uint16_t *)blk;
            uint8_t  *qs = blk + 8;
            for (int r = 0; r < 4; r++) {
                const float *row = w + (size_t)(n0 + r) * (size_t)K + (size_t)bk * 128u;
                float amax = 0.0f;
                for (int i = 0; i < 128; i++) { float a = fabsf(row[i]); if (a > amax) amax = a; }
                float best_s = amax / 7.0f;
                if (amax > 1e-12f) {
                    float best_err = 1e30f;
                    for (int ai = 0; ai < 4; ai++) {
                        float st = (amax * ALPHAS[ai]) / 7.0f;
                        float inv = 1.0f / st, err = 0.0f;
                        for (int i = 0; i < 128; i++) {
                            int q = (int)lrintf(row[i] * inv);
                            if (q < -7) q = -7; else if (q > 7) q = 7;
                            float d = row[i] - (float)q * st;
                            err += d * d;
                        }
                        if (err < best_err) { best_err = err; best_s = st; }
                    }
                }
                uint16_t s16 = f32_to_f16_rne(best_s);
                sc[r] = s16;
                float se = f16_to_f32_val(s16);
                float inv = (se > 1e-12f) ? (1.0f / se) : 0.0f;
                uint8_t *qrow = qs + (size_t)r * 64u;
                for (int j = 0; j < 64; j++) {
                    int q0 = (int)lrintf(row[2 * j] * inv);
                    int q1 = (int)lrintf(row[2 * j + 1] * inv);
                    if (q0 < -7) q0 = -7; else if (q0 > 7) q0 = 7;
                    if (q1 < -7) q1 = -7; else if (q1 > 7) q1 = 7;
                    qrow[j] = (uint8_t)((q0 + 8) | ((q1 + 8) << 4));
                }
            }
        }
    }
    return (size_t)(N / 4) * (size_t)nb_k * 264u;
}

static size_t anima_npu_mat_bytes(int N_npu, int K, bool is_q4t) {
    if (N_npu <= 0) return 0;
    int ng = (N_npu + 47) / 48;
    if (is_q4t) {
        /* NS=3, KS=32: 3*32*32 + 3*32 = 3168 bytes/slice, K/128 slices */
        return (size_t)ng * (size_t)(K / 128) * 3168u;
    } else {
        /* NS=3, KS=8: 3*8*64 + 3*32 = 1632 bytes/slice, K/32 slices */
        return (size_t)ng * (size_t)(K / 32) * 1632u;
    }
}

static size_t anima_cpu_mat_bytes(int N_cpu, int K, bool is_q4t) {
    if (N_cpu <= 0) return 0;
    return is_q4t ? ((size_t)(N_cpu / 4) * (size_t)(K / 128) * 264u)
                  : ((size_t)(N_cpu / 4) * (size_t)(K / 64) * 272u);
}

static int run_anima_pack(const char *st_path, const char *out_dir, bool is_q4t,
                          double npu_ratio, int l_start, int l_end) {
    double t0 = tripi_mono_sec();
    char err[256] = {0};
    TriPiSafetensors *st = tripi_st_open(st_path, err, sizeof(err));
    if (!st) {
        fprintf(stderr, "error: failed to open safetensors '%s': %s\n", st_path, err);
        return 1;
    }
    const int nl = 40;
    if (l_end < 0 || l_end >= nl) l_end = nl - 1;
    if (l_start < 0) l_start = 0;

    static const int FULL_N[4] = { 6144, 2048, 8192, 2048 };
    static const int K_DIM[4]  = { 2048, 2048, 2048, 8192 };
    static const int MAT_SH[6] = { 0, 1, 1, 1, 2, 3 };

    int n_npu[4], n_cpu[4];
    for (int s = 0; s < 4; s++) {
        int want = (int)llround((double)FULL_N[s] * npu_ratio);
        /* Round down to multiple of 48 so N_cpu is a clean multiple of 4 */
        want = (want / 48) * 48;
        if (want > FULL_N[s]) want = (FULL_N[s] / 48) * 48;
        if (want < 48) want = 48;
        n_npu[s] = want;
        n_cpu[s] = FULL_N[s] - want;
    }

    uint64_t mat_off[6], mat_sz[6], cpu_off[6], cpu_sz[6];
    uint64_t cur_npu = 0, cur_cpu = 0;
    for (int m = 0; m < 6; m++) {
        int s = MAT_SH[m];
        mat_off[m] = cur_npu;
        mat_sz[m]  = (uint64_t)anima_npu_mat_bytes(n_npu[s], K_DIM[s], is_q4t);
        cur_npu = (cur_npu + mat_sz[m] + 4095ULL) & ~4095ULL;

        cpu_off[m] = cur_cpu;
        cpu_sz[m]  = (uint64_t)anima_cpu_mat_bytes(n_cpu[s], K_DIM[s], is_q4t);
        cur_cpu = (cur_cpu + cpu_sz[m] + 63ULL) & ~63ULL;
    }
    uint64_t pack_bytes = cur_npu;
    uint64_t cpu_bytes  = cur_cpu;

    fprintf(stderr, "[tripi-pack-npu:%s] Packing Anima-Gem-2.9B %dL (L%d..L%d, ratio=%.2f): "
                    "N_npu=[%d,%d,%d,%d] N_cpu=[%d,%d,%d,%d] | NPU=%.2f MB/L CPU=%.2f MB/L\n",
            is_q4t ? "anima-q4t" : "anima-q8", nl, l_start, l_end, npu_ratio,
            n_npu[0], n_npu[1], n_npu[2], n_npu[3],
            n_cpu[0], n_cpu[1], n_cpu[2], n_cpu[3],
            (double)pack_bytes / (1024.0 * 1024.0), (double)cpu_bytes / (1024.0 * 1024.0));

    uint8_t *npu_buf = (uint8_t *)calloc(1, (size_t)pack_bytes);
    uint8_t *cpu_buf = cpu_bytes ? (uint8_t *)calloc(1, (size_t)cpu_bytes) : NULL;
    if (!npu_buf || (cpu_bytes && !cpu_buf)) {
        fprintf(stderr, "error: OOM allocating pack buffers\n");
        free(npu_buf); free(cpu_buf); tripi_st_close(st);
        return 1;
    }

    TriPiSha256 psha;
    tripi_sha256_init(&psha);
    char path[1024];

    for (int l = l_start; l <= l_end; l++) {
        double tl0 = tripi_mono_sec();
        memset(npu_buf, 0, (size_t)pack_bytes);
        if (cpu_buf) memset(cpu_buf, 0, (size_t)cpu_bytes);

        const TriPiStTensor *tsq  = anima_st_find_blk(st, l, "self_attn.q_proj.weight",      "attn1.to_q.weight");
        const TriPiStTensor *tsk  = anima_st_find_blk(st, l, "self_attn.k_proj.weight",      "attn1.to_k.weight");
        const TriPiStTensor *tsv  = anima_st_find_blk(st, l, "self_attn.v_proj.weight",      "attn1.to_v.weight");
        const TriPiStTensor *tso  = anima_st_find_blk(st, l, "self_attn.output_proj.weight", "attn1.to_out.0.weight");
        const TriPiStTensor *tcq  = anima_st_find_blk(st, l, "cross_attn.q_proj.weight",     "attn2.to_q.weight");
        const TriPiStTensor *tco  = anima_st_find_blk(st, l, "cross_attn.output_proj.weight","attn2.to_out.0.weight");
        const TriPiStTensor *tm1  = anima_st_find_blk(st, l, "mlp.layer1.weight",            "ff.net.0.proj.weight");
        const TriPiStTensor *tm2  = anima_st_find_blk(st, l, "mlp.layer2.weight",            "ff.net.2.weight");
        if (!tsq || !tsk || !tsv || !tso || !tcq || !tco || !tm1 || !tm2) {
            fprintf(stderr, "error: missing tensors in block %d\n", l);
            free(npu_buf); free(cpu_buf); tripi_st_close(st);
            return 1;
        }

        const TriPiStTensor *single_t[6] = { NULL, tso, tcq, tco, tm1, tm2 };
        for (int m = 0; m < 6; m++) {
            int s = MAT_SH[m];
            int N = FULL_N[s], K = K_DIM[s];
            float *wf = NULL;
            if (m == 0) {
                float *wq = tripi_st_alloc_f32(tsq);
                float *wk = tripi_st_alloc_f32(tsk);
                float *wv = tripi_st_alloc_f32(tsv);
                wf = (float *)malloc((size_t)N * (size_t)K * sizeof(float));
                if (!wq || !wk || !wv || !wf) {
                    free(wq); free(wk); free(wv); free(wf);
                    free(npu_buf); free(cpu_buf); tripi_st_close(st);
                    return 1;
                }
                size_t blk_e = (size_t)2048 * 2048;
                memcpy(wf,               wq, blk_e * sizeof(float));
                memcpy(wf + blk_e,       wk, blk_e * sizeof(float));
                memcpy(wf + 2u * blk_e,  wv, blk_e * sizeof(float));
                free(wq); free(wk); free(wv);
            } else {
                wf = tripi_st_alloc_f32(single_t[m]);
                if (!wf) { free(npu_buf); free(cpu_buf); tripi_st_close(st); return 1; }
            }

            /* Pack NPU rows [0 .. n_npu[s]) */
            if (is_q4t) {
                uint8_t  *u  = (uint8_t *)malloc((size_t)n_npu[s] * (size_t)K);
                uint16_t *sc = (uint16_t *)malloc((size_t)n_npu[s] * (size_t)(K / 128) * sizeof(uint16_t));
                float max_sc = 0.0f;
                quant_f32_to_q4t(wf, n_npu[s], K, true, 0.495f, u, sc, &max_sc);
                pack_q4t_from_arrays(u, sc, n_npu[s], K, true, npu_buf + mat_off[m]);
                free(u); free(sc);
            } else {
                int8_t *qi = (int8_t *)malloc((size_t)n_npu[s] * (size_t)K);
                float  *df = (float *)malloc((size_t)n_npu[s] * (size_t)(K / 32) * sizeof(float));
                if (!qi || !df ||
                    quant_f32_to_q8_0(wf, n_npu[s], K, qi, df) != 0 ||
                    pack_q8_from_arrays(qi, df, n_npu[s], K, npu_buf + mat_off[m]) == 0u) {
                    free(qi); free(df); free(wf); free(npu_buf); free(cpu_buf); tripi_st_close(st); return 1;
                }
                free(qi); free(df);
            }

            /* Pack CPU rows [n_npu[s] .. N) (zero weight duplication!) */
            if (n_cpu[s] > 0) {
                const float *wcpu = wf + (size_t)n_npu[s] * (size_t)K;
                if (is_q4t) anima_cpu_pack_q4t(wcpu, n_cpu[s], K, cpu_buf + cpu_off[m]);
                else        anima_cpu_pack_q8 (wcpu, n_cpu[s], K, cpu_buf + cpu_off[m]);
            }
            free(wf);
        }

        snprintf(path, sizeof(path), "%s/L%d_npu.bin", out_dir, l);
        if (tripi_io_write_file_atomic(path, npu_buf, (size_t)pack_bytes) != 0) {
            fprintf(stderr, "error: failed writing %s\n", path);
            free(npu_buf); free(cpu_buf); tripi_st_close(st);
            return 1;
        }
        if (cpu_bytes > 0) {
            snprintf(path, sizeof(path), "%s/L%d_cpu.bin", out_dir, l);
            if (tripi_io_write_file_atomic(path, cpu_buf, (size_t)cpu_bytes) != 0) {
                fprintf(stderr, "error: failed writing %s\n", path);
                free(npu_buf); free(cpu_buf); tripi_st_close(st);
                return 1;
            }
        }
        tripi_sha256_update(&psha, npu_buf, (size_t)pack_bytes);
        if ((l % 10) == 0 || l == l_end) {
            fprintf(stderr, "  [L%02d/%02d] packed in %.2fs\n", l, l_end, tripi_mono_sec() - tl0);
        }
    }

    uint8_t digest[32];
    char hex[65];
    tripi_sha256_final(&psha, digest);
    tripi_sha256_hex(digest, hex);

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 1024);
    tripi_jb_printf(&jb,
        "{\n"
        "  \"mode\": \"%s\",\n"
        "  \"nl\": %d,\n"
        "  \"fmt\": \"%s\",\n"
        "  \"n_npu\": [%d,%d,%d,%d],\n"
        "  \"n_cpu\": [%d,%d,%d,%d],\n"
        "  \"k_dim\": [%d,%d,%d,%d],\n"
        "  \"pack_bytes\": %llu,\n"
        "  \"cpu_bytes\": %llu,\n"
        "  \"mat_off\": [%llu,%llu,%llu,%llu,%llu,%llu],\n"
        "  \"mat_sz\": [%llu,%llu,%llu,%llu,%llu,%llu],\n"
        "  \"cpu_off\": [%llu,%llu,%llu,%llu,%llu,%llu],\n"
        "  \"cpu_sz\": [%llu,%llu,%llu,%llu,%llu,%llu],\n"
        "  \"pack_sha256\": \"%s\"\n"
        "}\n",
        is_q4t ? "anima-q4t" : "anima-q8", nl, is_q4t ? "q4t" : "q8",
        n_npu[0], n_npu[1], n_npu[2], n_npu[3],
        n_cpu[0], n_cpu[1], n_cpu[2], n_cpu[3],
        K_DIM[0], K_DIM[1], K_DIM[2], K_DIM[3],
        (unsigned long long)pack_bytes, (unsigned long long)cpu_bytes,
        (unsigned long long)mat_off[0], (unsigned long long)mat_off[1], (unsigned long long)mat_off[2],
        (unsigned long long)mat_off[3], (unsigned long long)mat_off[4], (unsigned long long)mat_off[5],
        (unsigned long long)mat_sz[0],  (unsigned long long)mat_sz[1],  (unsigned long long)mat_sz[2],
        (unsigned long long)mat_sz[3],  (unsigned long long)mat_sz[4],  (unsigned long long)mat_sz[5],
        (unsigned long long)cpu_off[0], (unsigned long long)cpu_off[1], (unsigned long long)cpu_off[2],
        (unsigned long long)cpu_off[3], (unsigned long long)cpu_off[4], (unsigned long long)cpu_off[5],
        (unsigned long long)cpu_sz[0],  (unsigned long long)cpu_sz[1],  (unsigned long long)cpu_sz[2],
        (unsigned long long)cpu_sz[3],  (unsigned long long)cpu_sz[4],  (unsigned long long)cpu_sz[5],
        hex);
    snprintf(path, sizeof(path), "%s/meta.json", out_dir);
    int wrc = tripi_io_write_file_atomic(path, jb.buf, jb.len);
    tripi_jb_free(&jb);
    free(npu_buf);
    free(cpu_buf);
    tripi_st_close(st);
    fprintf(stderr, "[tripi-pack-npu:%s] DONE in %.2fs (sha256=%.16s...)\n",
            is_q4t ? "anima-q4t" : "anima-q8", tripi_mono_sec() - t0, hex);
    return wrc == 0 ? 0 : 1;
}

static void print_usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s -m <model.gguf> -o <npu_out_dir> [options]\n"
        "  --mode <moe-q4m|dense-q4t|dense-q8|dense-tern|flung-q4t|gemma4-q4t|gemma4-rco|gemma4-q8> (default: moe-q4m)\n"
        "  --split-e <n>              MoE experts [0..split_e) for moe-q4m (default: 128)\n"
        "  --ff-npu <n>               Dense-27B NPU FFN shard width (default: 9984 q4t / 8192 tern)\n"
        "  --attn-npu <n>             Dense-27B NPU attention/gate projection rows (default: 0)\n"
        "  --wo-npu <n>               Dense-27B NPU output projection rows (default: 0)\n"
        "  --tscale <f16|f32>         Dense-27B scale table format (default: f16)\n"
        "  --recipe <json>            Optional JSON mixed-precision recipe for gemma4-rco\n"
        "  --gsq-clip                 Enable MSE-optimal scale clipping for gemma4-q4t/rco\n"
        "  --no-head                  Skip packing 262K vocab head in gemma4 modes (fast layer test)\n"
        "  --max-layers <n>           Limit packed layer count (for testing)\n"
        "  --layers <lo-hi>           Inclusive layer range for dense modes\n"
        "  --threads <n>              Worker threads (default: 8)\n",
        prog);
}

int main(int argc, char **argv) {
    {
        uint32_t abi_got = tripi_v4_abi_version();
        if (abi_got != TRIPI_V4_ABI_VERSION) {
            fprintf(stderr, "tripi-pack-npu: libtripi_v4 ABI mismatch: runtime=0x%08x expected=0x%08x\n",
                    abi_got, (uint32_t)TRIPI_V4_ABI_VERSION);
            return 1;
        }
    }
    const char *gguf_path   = NULL;
    const char *out_dir     = NULL;
    const char *mode        = "moe-q4m";
    const char *recipe_path = NULL;
    int split_e             = 128;
    int ff_npu              = -1;
    int attn_npu            = -1;
    int wo_npu              = -1;
    bool tscale_f16         = true;
    bool gsq_clip           = false;
    bool pack_head          = true;
    int max_layers          = 0;
    int l_start = 0, l_end  = -1;
    int n_threads           = 8;
    double npu_ratio        = -1.0;

    for (int i = 1; i < argc; i++) {
        if ((strcmp(argv[i], "-m") == 0 || strcmp(argv[i], "--model") == 0 || strcmp(argv[i], "--safetensors") == 0) && i + 1 < argc) gguf_path = argv[++i];
        else if ((strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--out") == 0) && i + 1 < argc) out_dir = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode = argv[++i];
        else if (strcmp(argv[i], "--npu-ratio") == 0 && i + 1 < argc) npu_ratio = atof(argv[++i]);
        else if (strcmp(argv[i], "--split-e") == 0 && i + 1 < argc) split_e = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ff-npu") == 0 && i + 1 < argc) ff_npu = atoi(argv[++i]);
        else if (strcmp(argv[i], "--attn-npu") == 0 && i + 1 < argc) attn_npu = atoi(argv[++i]);
        else if (strcmp(argv[i], "--wo-npu") == 0 && i + 1 < argc) wo_npu = atoi(argv[++i]);
        else if (strcmp(argv[i], "--tscale") == 0 && i + 1 < argc) {
            const char *ts = argv[++i];
            if (strcmp(ts, "f16") == 0)      tscale_f16 = true;
            else if (strcmp(ts, "f32") == 0) tscale_f16 = false;
            else { fprintf(stderr, "error: invalid --tscale '%s' (expected f16 or f32)\n", ts); return 2; }
        }
        else if (strcmp(argv[i], "--recipe") == 0 && i + 1 < argc) recipe_path = argv[++i];
        else if (strcmp(argv[i], "--gsq-clip") == 0) gsq_clip = true;
        else if (strcmp(argv[i], "--no-head") == 0) pack_head = false;
        else if (strcmp(argv[i], "--max-layers") == 0 && i + 1 < argc) max_layers = atoi(argv[++i]);
        else if (strcmp(argv[i], "--layers") == 0 && i + 1 < argc) {
            const char *ls = argv[++i];
            const char *dash = strchr(ls, '-');
            if (dash) { l_start = atoi(ls); l_end = atoi(dash + 1); }
            else      { l_start = l_end = atoi(ls); }
        }
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) n_threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "-V") == 0 || strcmp(argv[i], "--version") == 0) {
            printf("tripi-pack-npu %s (Pure-C11)\n", TRIPI_VERSION);
            return 0;
        }
        else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) { print_usage(argv[0]); return 0; }
        else { fprintf(stderr, "error: unknown arg %s\n", argv[i]); print_usage(argv[0]); return 2; }
    }
    if (!gguf_path || !out_dir) { print_usage(argv[0]); return 2; }
    if (max_layers > 0 && l_end < 0) l_end = l_start + max_layers - 1;

    if (mkdir(out_dir, 0755) != 0 && errno != EEXIST) {
        fprintf(stderr, "error: cannot create output directory '%s': %s\n", out_dir, strerror(errno));
        return 1;
    }
    int CIX_CPUS[8] = { 9, 10, 11, 5, 6, 7, 8, 0 };
    if (tripi_cpu_topo()->valid) {
        memcpy(CIX_CPUS, tripi_cpu_topo()->workers, 7 * sizeof(int));
        CIX_CPUS[7] = tripi_cpu_topo()->host;
    }
    TriPiRuntimeConfig rcfg;
    memset(&rcfg, 0, sizeof(rcfg));
    rcfg.abi_version  = TRIPI_V4_ABI_VERSION;
    rcfg.struct_size  = sizeof(rcfg);
    rcfg.worker_count = (uint32_t)(n_threads > 8 ? 8 : (n_threads > 0 ? n_threads : 1));
    for (int i = 0; i < TRIPI_V4_MAX_THREADS; i++) rcfg.cpu_ids[i] = CIX_CPUS[i];
    TriPiRuntime *rt = NULL;
    if (tripi_runtime_create(&rcfg, &rt) != TRIPI_OK || !rt) {
        fprintf(stderr, "error: failed to create TriPiRuntime\n");
        return 1;
    }

    if (strcmp(mode, "anima-q8") == 0 || strcmp(mode, "anima-q4t") == 0) {
        bool is_q4t = (strcmp(mode, "anima-q4t") == 0);
        double eff_ratio = (npu_ratio >= 0.0) ? npu_ratio : (is_q4t ? 0.20 : 0.15);
        int arc = run_anima_pack(gguf_path, out_dir, is_q4t, eff_ratio, l_start, l_end);
        tripi_runtime_destroy(rt);
        return arc;
    }

    TriPiGguf *g = tripi_gguf_open(gguf_path);
    if (!g) {
        fprintf(stderr, "error: failed to open %s\n", gguf_path);
        tripi_runtime_destroy(rt);
        return 1;
    }

    int rc = 0;
    if (strcmp(mode, "moe-q4m") == 0) {
        rc = run_moe_q4m(rt, g, out_dir, split_e, max_layers);
    } else if (strcmp(mode, "dense-q4t") == 0 || strcmp(mode, "dense-q8") == 0 ||
               strcmp(mode, "dense-tern") == 0 || strcmp(mode, "flung-q4t") == 0) {
        if (strcmp(mode, "flung-q4t") == 0) {
            if (ff_npu   < 0) ff_npu   = 1536;
            if (attn_npu < 0) attn_npu = 1536;
            if (wo_npu   < 0) wo_npu   = 0;
        } else {
            if (ff_npu   < 0) ff_npu   = 0;
            if (attn_npu < 0) attn_npu = 0;
            if (wo_npu   < 0) wo_npu   = 0;
        }
        int dfmt = (strcmp(mode, "dense-tern") == 0) ? 1 : ((strcmp(mode, "dense-q8") == 0) ? 2 : 0);
        rc = run_dense_27b(rt, g, gguf_path, out_dir, dfmt,
                           ff_npu, attn_npu, wo_npu, tscale_f16, l_start, l_end);
    } else if (strcmp(mode, "gemma4-q4t") == 0 || strcmp(mode, "gemma4-rco") == 0 || strcmp(mode, "gemma4-q8") == 0) {
        rc = run_gemma4(rt, g, gguf_path, out_dir, mode, recipe_path, gsq_clip, max_layers, pack_head);
    } else {
        fprintf(stderr, "error: unknown mode '%s'\n", mode);
        rc = 2;
    }

    tripi_gguf_close(g);
    tripi_runtime_destroy(rt);
    return rc;
}
