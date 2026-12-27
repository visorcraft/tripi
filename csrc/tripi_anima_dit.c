/*
 * tripi_anima_dit.c - 40-Layer CosmosTransformer3DModel DiT Engine (Pure GNU C11).
 *
 * Implements the exact Anima-Gem-2.9B (Cosmos Predict2) 40-layer DiT:
 *   - Supports Anima-Gem-2.9B-v2.safetensors (net.*), unprefixed .safetensors,
 *     and diffusers_merged/transformer/ split checkpoints
 *   - Quantization: Q8_0 (Q8_i8mm4 SMMLA, ~2.6 GB), Q4_t (Q4_g128 USMMLA, ~1.3 GB),
 *     and exact BF16 reference path
 *   - Batched CFG (B=2), cached cross-attention K/V (FP16) across all 40 layers,
 *     bidirectional tiled Flash-Attention (zero O(M^2) buffer; Mali-G720 GPU Vulkan
 *     FP16 shader via libtripi_cix.so + ARMv9.2 NEON fallback)
 *   - Samplers: FlowMatchEulerDiscreteScheduler (shift=3.0), DPM++ 2M, opt-in TeaCache
 */
#define _GNU_SOURCE
#include "tripi_anima_dit.h"
#include "tripi_backend_bind.h"
#include "tripi_anima_npu.h"
#include "tripi_executor.h"
#include "tripi_math_neon.h"
#include "tripi_png.h"
#include "tripi_safetensors.h"
#include "tripi_v4.h"
#include "tripi_v4_families.h"
#include "tripi_cpu_topo.h"
#include "tripi_paths.h"

#include <arm_neon.h>
#include <dlfcn.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>

#define ANIMA_NL    TRIPI_ANIMA_NUM_LAYERS
#define ANIMA_H     TRIPI_ANIMA_HIDDEN_SIZE
#define ANIMA_FF    TRIPI_ANIMA_FF_SIZE
#define ANIMA_NH    TRIPI_ANIMA_NUM_HEADS
#define ANIMA_HD    TRIPI_ANIMA_HEAD_DIM
#define ANIMA_TX    TRIPI_ANIMA_TEXT_DIM
#define ANIMA_ADALN TRIPI_ANIMA_ADALN_DIM

static double anima_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static void anima_set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static void *anima_alloc64(size_t nbytes) {
    if (nbytes == 0) nbytes = 64;
    size_t sz = (nbytes + 63u) & ~(size_t)63u;
    void *p = NULL;
    if (posix_memalign(&p, 64, sz) != 0) return NULL;
    memset(p, 0, sz);
    return p;
}

static inline __attribute__((unused)) float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static inline uint16_t f32_to_f16_bits(float f) {
    __fp16 h = (__fp16)f;
    uint16_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
}

static inline float f16_bits_to_f32(uint16_t u) {
    __fp16 h;
    memcpy(&h, &u, sizeof(h));
    return (float)h;
}

/* ============================================================================
 * Owned TriPiExecutor Worker Pool Adapter (7/8 Cortex-A720 threads)
 * ============================================================================ */
#define ANIMA_MAX_THREADS 8

typedef void (*AnimaTaskFn)(int tid, int nt, void *ctx);

typedef struct {
    TriPiExecutor *exec;
    int            n_threads;
} AnimaPool;

static AnimaPool *anima_pool_create(int n_threads, const int *cpu_ids) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > ANIMA_MAX_THREADS) n_threads = ANIMA_MAX_THREADS;
    AnimaPool *p = (AnimaPool *)anima_alloc64(sizeof(AnimaPool));
    if (!p) return NULL;

    TriPiExecutorConfig ecfg;
    tripi_executor_config_default(&ecfg);
    ecfg.n_threads  = n_threads;
    ecfg.cpu_ids    = cpu_ids;
    ecfg.pin_caller = false;

    p->exec = tripi_executor_create(&ecfg);
    if (!p->exec) {
        free(p);
        return NULL;
    }
    p->n_threads = tripi_executor_get_spawned_threads(p->exec);
    return p;
}

static void anima_pool_destroy(AnimaPool *p) {
    if (!p) return;
    tripi_executor_destroy(p->exec);
    p->exec = NULL;
    free(p);
}

static void anima_pool_run(AnimaPool *p, AnimaTaskFn fn, void *ctx) {
    if (!fn) return;
    if (!p || !p->exec || p->n_threads <= 1) {
        fn(0, 1, ctx);
        return;
    }
    tripi_executor_dispatch(p->exec, fn, ctx);
}

/* ============================================================================
 * Compact Q4_t (Q4_g128: per-128 symmetric 4-bit, 4.125 bpw, ~1.3 GB for 40L)
 *
 * Layout per 4 output rows x 128 input cols (264 bytes):
 *   - 4 x uint16_t fp16 scales (8 bytes)
 *   - 4 x 64 bytes nibbles (256 bytes): for each row r in 0..3, byte j holds
 *     lo nibble = q(r, 2*j) + 8 (in 1..15), hi nibble = q(r, 2*j+1) + 8 (in 1..15).
 *   Quantization matches Zhouyi V3 q4t exactly (q in [-7..+7], u = q + 8 in [1..15]).
 * ============================================================================ */
#define Q4T_BLK_BYTES 264u

static size_t q4t_matrix_bytes(int N, int K) {
    return (size_t)(N / 4) * (size_t)(K / 128) * Q4T_BLK_BYTES;
}

static void quant_pack_q4t_f32(const float *w_f32, int N, int K, uint8_t *dst) {
    static const float ALPHAS[4] = { 1.00f, 0.92f, 0.84f, 0.76f };
    int nb_k = K / 128;
    for (int n0 = 0; n0 < N; n0 += 4) {
        for (int bk = 0; bk < nb_k; bk++) {
            uint8_t *blk = dst + ((size_t)(n0 / 4) * (size_t)nb_k + (size_t)bk) * Q4T_BLK_BYTES;
            uint16_t *sc = (uint16_t *)blk;
            uint8_t  *qs = blk + 8;
            for (int r = 0; r < 4; r++) {
                const float *row = w_f32 + (size_t)(n0 + r) * (size_t)K + (size_t)bk * 128;
                float amax = 0.0f;
                for (int i = 0; i < 128; i++) {
                    float a = fabsf(row[i]);
                    if (a > amax) amax = a;
                }
                float best_s = amax / 7.0f;
                if (amax > 1e-12f) {
                    float best_err = 1e30f;
                    for (int ai = 0; ai < 4; ai++) {
                        float s_try = (amax * ALPHAS[ai]) / 7.0f;
                        float inv_s = 1.0f / s_try;
                        float err = 0.0f;
                        for (int i = 0; i < 128; i++) {
                            int q = (int)lrintf(row[i] * inv_s);
                            if (q < -7) q = -7;
                            if (q >  7) q =  7;
                            float d = row[i] - (float)q * s_try;
                            err += d * d;
                        }
                        if (err < best_err) {
                            best_err = err;
                            best_s = s_try;
                        }
                    }
                }
                uint16_t s16 = f32_to_f16_bits(best_s);
                sc[r] = s16;
                float s_eff = f16_bits_to_f32(s16);
                float inv_s = (s_eff > 1e-12f) ? (1.0f / s_eff) : 0.0f;
                uint8_t *qrow = qs + (size_t)r * 64;
                for (int j = 0; j < 64; j++) {
                    int q0 = (int)lrintf(row[2 * j] * inv_s);
                    int q1 = (int)lrintf(row[2 * j + 1] * inv_s);
                    if (q0 < -7) q0 = -7; else if (q0 > 7) q0 = 7;
                    if (q1 < -7) q1 = -7; else if (q1 > 7) q1 = 7;
                    qrow[j] = (uint8_t)((q0 + 8) | ((q1 + 8) << 4));
                }
            }
        }
    }
}

typedef struct {
    const uint8_t *w;
    const int8_t  *xq;    /* Packed USMMLA pairs: [n_pairs, nb_k, 4, 64] bytes */
    const float   *xs;    /* [M_even, K/128] float scales */
    const int32_t *xsum;  /* [M_even, K/128] sum of xq in each 128-group (for -8 offset) */
    float         *y;     /* [M, y_stride] */
    int            N, K, M, y_stride;
} Q4tGemmCtx;

static void q4t_gemm_task(int tid, int nt, void *arg) {
    const Q4tGemmCtx *c = (const Q4tGemmCtx *)arg;
    const int N4 = c->N / 4;
    const int nb_k = c->K / 128;
    const int n_pairs = (c->M + 1) / 2;
    const int g0 = (tid * N4) / nt;
    const int g1 = ((tid + 1) * N4) / nt;
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);

    /* Process 4 token-pairs (8 tokens) x 4 output rows in NEON registers (zero spills, vectorized dequant) */
    for (int g = g0; g < g1; g++) {
        const uint8_t *w_g = c->w + (size_t)g * (size_t)nb_k * Q4T_BLK_BYTES;
        int n_base = g * 4;
        for (int p0 = 0; p0 < n_pairs; p0 += 4) {
            int pc = (n_pairs - p0 < 4) ? (n_pairs - p0) : 4;
            float32x4_t f01_0 = vdupq_n_f32(0.0f), f23_0 = vdupq_n_f32(0.0f);
            float32x4_t f01_1 = vdupq_n_f32(0.0f), f23_1 = vdupq_n_f32(0.0f);
            float32x4_t f01_2 = vdupq_n_f32(0.0f), f23_2 = vdupq_n_f32(0.0f);
            float32x4_t f01_3 = vdupq_n_f32(0.0f), f23_3 = vdupq_n_f32(0.0f);

            for (int bk = 0; bk < nb_k; bk++) {
                const uint8_t  *blk = w_g + (size_t)bk * Q4T_BLK_BYTES;
                if (bk + 1 < nb_k) __builtin_prefetch(blk + Q4T_BLK_BYTES, 0, 0);
                const uint16_t *sc  = (const uint16_t *)blk;
                const uint8_t  *qs  = blk + 8;
                float ws0 = f16_bits_to_f32(sc[0]);
                float ws1 = f16_bits_to_f32(sc[1]);
                float ws2 = f16_bits_to_f32(sc[2]);
                float ws3 = f16_bits_to_f32(sc[3]);
                float32x4_t vws01 = { ws0, ws0, ws1, ws1 };
                float32x4_t vws23 = { ws2, ws2, ws3, ws3 };

                int32x4_t a01_0 = vdupq_n_s32(0), a23_0 = vdupq_n_s32(0);
                int32x4_t a01_1 = vdupq_n_s32(0), a23_1 = vdupq_n_s32(0);
                int32x4_t a01_2 = vdupq_n_s32(0), a23_2 = vdupq_n_s32(0);
                int32x4_t a01_3 = vdupq_n_s32(0), a23_3 = vdupq_n_s32(0);

                const int8_t *xp0 = c->xq + ((size_t)(p0 + 0) * (size_t)nb_k + (size_t)bk) * 256u;
                const int8_t *xp1 = (pc > 1) ? c->xq + ((size_t)(p0 + 1) * (size_t)nb_k + (size_t)bk) * 256u : xp0;
                const int8_t *xp2 = (pc > 2) ? c->xq + ((size_t)(p0 + 2) * (size_t)nb_k + (size_t)bk) * 256u : xp0;
                const int8_t *xp3 = (pc > 3) ? c->xq + ((size_t)(p0 + 3) * (size_t)nb_k + (size_t)bk) * 256u : xp0;

                for (int ji = 0; ji < 4; ji++) {
                    uint8x16_t b0 = vld1q_u8(qs + 0 * 64 + ji * 16);
                    uint8x16_t b1 = vld1q_u8(qs + 1 * 64 + ji * 16);
                    uint8x16_t b2 = vld1q_u8(qs + 2 * 64 + ji * 16);
                    uint8x16_t b3 = vld1q_u8(qs + 3 * 64 + ji * 16);

                    uint8x16_t l0 = vandq_u8(b0, mask_lo), h0 = vshrq_n_u8(b0, 4);
                    uint8x16_t l1 = vandq_u8(b1, mask_lo), h1 = vshrq_n_u8(b1, 4);
                    uint8x16_t l2 = vandq_u8(b2, mask_lo), h2 = vshrq_n_u8(b2, 4);
                    uint8x16_t l3 = vandq_u8(b3, mask_lo), h3 = vshrq_n_u8(b3, 4);

                    uint8x16_t w01_0 = vcombine_u8(vget_low_u8(l0),  vget_low_u8(l1));
                    uint8x16_t w01_1 = vcombine_u8(vget_high_u8(l0), vget_high_u8(l1));
                    uint8x16_t w01_2 = vcombine_u8(vget_low_u8(h0),  vget_low_u8(h1));
                    uint8x16_t w01_3 = vcombine_u8(vget_high_u8(h0), vget_high_u8(h1));

                    uint8x16_t w23_0 = vcombine_u8(vget_low_u8(l2),  vget_low_u8(l3));
                    uint8x16_t w23_1 = vcombine_u8(vget_high_u8(l2), vget_high_u8(l3));
                    uint8x16_t w23_2 = vcombine_u8(vget_low_u8(h2),  vget_low_u8(h3));
                    uint8x16_t w23_3 = vcombine_u8(vget_high_u8(h2), vget_high_u8(h3));

                    size_t off = (size_t)ji * 64u;
                    int8x16_t x0 = vld1q_s8(xp0 + off + 0),  x1 = vld1q_s8(xp0 + off + 16);
                    int8x16_t x2 = vld1q_s8(xp0 + off + 32), x3 = vld1q_s8(xp0 + off + 48);
                    a01_0 = vusmmlaq_s32(a01_0, w01_0, x0); a23_0 = vusmmlaq_s32(a23_0, w23_0, x0);
                    a01_0 = vusmmlaq_s32(a01_0, w01_1, x1); a23_0 = vusmmlaq_s32(a23_0, w23_1, x1);
                    a01_0 = vusmmlaq_s32(a01_0, w01_2, x2); a23_0 = vusmmlaq_s32(a23_0, w23_2, x2);
                    a01_0 = vusmmlaq_s32(a01_0, w01_3, x3); a23_0 = vusmmlaq_s32(a23_0, w23_3, x3);

                    if (pc > 1) {
                        x0 = vld1q_s8(xp1 + off + 0);  x1 = vld1q_s8(xp1 + off + 16);
                        x2 = vld1q_s8(xp1 + off + 32); x3 = vld1q_s8(xp1 + off + 48);
                        a01_1 = vusmmlaq_s32(a01_1, w01_0, x0); a23_1 = vusmmlaq_s32(a23_1, w23_0, x0);
                        a01_1 = vusmmlaq_s32(a01_1, w01_1, x1); a23_1 = vusmmlaq_s32(a23_1, w23_1, x1);
                        a01_1 = vusmmlaq_s32(a01_1, w01_2, x2); a23_1 = vusmmlaq_s32(a23_1, w23_2, x2);
                        a01_1 = vusmmlaq_s32(a01_1, w01_3, x3); a23_1 = vusmmlaq_s32(a23_1, w23_3, x3);
                    }
                    if (pc > 2) {
                        x0 = vld1q_s8(xp2 + off + 0);  x1 = vld1q_s8(xp2 + off + 16);
                        x2 = vld1q_s8(xp2 + off + 32); x3 = vld1q_s8(xp2 + off + 48);
                        a01_2 = vusmmlaq_s32(a01_2, w01_0, x0); a23_2 = vusmmlaq_s32(a23_2, w23_0, x0);
                        a01_2 = vusmmlaq_s32(a01_2, w01_1, x1); a23_2 = vusmmlaq_s32(a23_2, w23_1, x1);
                        a01_2 = vusmmlaq_s32(a01_2, w01_2, x2); a23_2 = vusmmlaq_s32(a23_2, w23_2, x2);
                        a01_2 = vusmmlaq_s32(a01_2, w01_3, x3); a23_2 = vusmmlaq_s32(a23_2, w23_3, x3);
                    }
                    if (pc > 3) {
                        x0 = vld1q_s8(xp3 + off + 0);  x1 = vld1q_s8(xp3 + off + 16);
                        x2 = vld1q_s8(xp3 + off + 32); x3 = vld1q_s8(xp3 + off + 48);
                        a01_3 = vusmmlaq_s32(a01_3, w01_0, x0); a23_3 = vusmmlaq_s32(a23_3, w23_0, x0);
                        a01_3 = vusmmlaq_s32(a01_3, w01_1, x1); a23_3 = vusmmlaq_s32(a23_3, w23_1, x1);
                        a01_3 = vusmmlaq_s32(a01_3, w01_2, x2); a23_3 = vusmmlaq_s32(a23_3, w23_2, x2);
                        a01_3 = vusmmlaq_s32(a01_3, w01_3, x3); a23_3 = vusmmlaq_s32(a23_3, w23_3, x3);
                    }
                }

                #define Q4T_ACC_PAIR(PI, A01, A23, F01, F23) do { \
                    int _m0 = (p0 + (PI)) * 2; \
                    float _s0 = c->xs[(size_t)_m0 * (size_t)nb_k + (size_t)bk]; \
                    float _s1 = c->xs[(size_t)(_m0 + 1) * (size_t)nb_k + (size_t)bk]; \
                    int32_t _b0 = 8 * c->xsum[(size_t)_m0 * (size_t)nb_k + (size_t)bk]; \
                    int32_t _b1 = 8 * c->xsum[(size_t)(_m0 + 1) * (size_t)nb_k + (size_t)bk]; \
                    int32x4_t _vb = { _b0, _b1, _b0, _b1 }; \
                    float32x4_t _vs = { _s0, _s1, _s0, _s1 }; \
                    F01 = vfmaq_f32(F01, vcvtq_f32_s32(vsubq_s32(A01, _vb)), vmulq_f32(vws01, _vs)); \
                    F23 = vfmaq_f32(F23, vcvtq_f32_s32(vsubq_s32(A23, _vb)), vmulq_f32(vws23, _vs)); \
                } while (0)

                Q4T_ACC_PAIR(0, a01_0, a23_0, f01_0, f23_0);
                if (pc > 1) Q4T_ACC_PAIR(1, a01_1, a23_1, f01_1, f23_1);
                if (pc > 2) Q4T_ACC_PAIR(2, a01_2, a23_2, f01_2, f23_2);
                if (pc > 3) Q4T_ACC_PAIR(3, a01_3, a23_3, f01_3, f23_3);
                #undef Q4T_ACC_PAIR
            }

            float32x4_t f01s[4] = { f01_0, f01_1, f01_2, f01_3 };
            float32x4_t f23s[4] = { f23_0, f23_1, f23_2, f23_3 };
            for (int pi = 0; pi < pc; pi++) {
                float u01[4], u23[4];
                vst1q_f32(u01, f01s[pi]);
                vst1q_f32(u23, f23s[pi]);
                int m0 = (p0 + pi) * 2;
                float *y0 = c->y + (size_t)m0 * (size_t)c->y_stride + n_base;
                y0[0] = u01[0]; y0[1] = u01[2]; y0[2] = u23[0]; y0[3] = u23[2];
                if (m0 + 1 < c->M) {
                    float *y1 = c->y + (size_t)(m0 + 1) * (size_t)c->y_stride + n_base;
                    y1[0] = u01[1]; y1[1] = u01[3]; y1[2] = u23[1]; y1[3] = u23[3];
                }
            }
        }
    }
}

typedef struct {
    const float *x;
    int8_t      *xq;
    float       *xs;
    int32_t     *xsum;
    int          M, K;
} Q4tQuantActCtx;

static inline void q4t_quant_one_group(const float *src, int8_t dst[128],
                                       float *out_s, int32_t *out_sum) {
    float32x4_t vmax = vdupq_n_f32(0.0f);
    for (int i = 0; i < 128; i += 4) {
        vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(src + i)));
    }
    float amax = vmaxvq_f32(vmax);
    float s = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    float inv_s = (s > 1e-12f) ? (1.0f / s) : 0.0f;
    *out_s = s;
    float32x4_t vinv = vdupq_n_f32(inv_s);
    int32_t sum = 0;
    for (int i = 0; i < 128; i += 16) {
        int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + i +  0), vinv));
        int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + i +  4), vinv));
        int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + i +  8), vinv));
        int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + i + 12), vinv));
        int16x8_t p0 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
        int16x8_t p1 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
        int8x16_t qb = vcombine_s8(vqmovn_s16(p0), vqmovn_s16(p1));
        vst1q_s8(dst + i, qb);
        sum += (int32_t)vaddlvq_s8(qb);
    }
    *out_sum = sum;
}

static void q4t_quant_act_task(int tid, int nt, void *arg) {
    const Q4tQuantActCtx *c = (const Q4tQuantActCtx *)arg;
    const int nb_k = c->K / 128;
    const int n_pairs = (c->M + 1) / 2;
    const int p0 = (tid * n_pairs) / nt;
    const int p1 = ((tid + 1) * n_pairs) / nt;
    int8_t q0[128], q1[128];
    for (int p = p0; p < p1; p++) {
        int m0 = 2 * p;
        int m1 = (m0 + 1 < c->M) ? (m0 + 1) : m0;
        const float *xm0 = c->x + (size_t)m0 * (size_t)c->K;
        const float *xm1 = c->x + (size_t)m1 * (size_t)c->K;
        for (int bk = 0; bk < nb_k; bk++) {
            float s0 = 0.0f, s1 = 0.0f;
            int32_t sum0 = 0, sum1 = 0;
            q4t_quant_one_group(xm0 + (size_t)bk * 128, q0, &s0, &sum0);
            if (m0 + 1 < c->M) {
                q4t_quant_one_group(xm1 + (size_t)bk * 128, q1, &s1, &sum1);
            } else {
                memset(q1, 0, sizeof(q1));
            }
            c->xs[(size_t)(2 * p + 0) * (size_t)nb_k + (size_t)bk] = s0;
            c->xs[(size_t)(2 * p + 1) * (size_t)nb_k + (size_t)bk] = s1;
            c->xsum[(size_t)(2 * p + 0) * (size_t)nb_k + (size_t)bk] = sum0;
            c->xsum[(size_t)(2 * p + 1) * (size_t)nb_k + (size_t)bk] = sum1;

            int8_t *dst_blk = c->xq + ((size_t)p * (size_t)nb_k + (size_t)bk) * 256u;
            for (int ji = 0; ji < 4; ji++) {
                int8x16x2_t e0 = vld2q_s8(q0 + ji * 32);
                int8x16x2_t e1 = vld2q_s8(q1 + ji * 32);
                int8_t *dp = dst_blk + (size_t)ji * 64u;
                vst1q_s8(dp +  0, vcombine_s8(vget_low_s8(e0.val[0]),  vget_low_s8(e1.val[0])));
                vst1q_s8(dp + 16, vcombine_s8(vget_high_s8(e0.val[0]), vget_high_s8(e1.val[0])));
                vst1q_s8(dp + 32, vcombine_s8(vget_low_s8(e0.val[1]),  vget_low_s8(e1.val[1])));
                vst1q_s8(dp + 48, vcombine_s8(vget_high_s8(e0.val[1]), vget_high_s8(e1.val[1])));
            }
        }
    }
}

static void anima_q4t_gemm(AnimaPool *pool, const uint8_t *w, int N, int K, int M,
                           const float *x, float *y, int y_stride,
                           int8_t *xq_scratch, float *xs_scratch, int32_t *xsum_scratch) {
    Q4tQuantActCtx qc = { x, xq_scratch, xs_scratch, xsum_scratch, M, K };
    anima_pool_run(pool, q4t_quant_act_task, &qc);
    Q4tGemmCtx gc = { w, xq_scratch, xs_scratch, xsum_scratch, y, N, K, M, y_stride };
    anima_pool_run(pool, q4t_gemm_task, &gc);
}

/* ============================================================================
 * Quantized Weight Container (Q8_i8mm4, Q4_t, or BF16)
 * ============================================================================ */
typedef struct {
    int       fmt;   /* TRIPI_ANIMA_QUANT_* */
    int       N, K;
    uint8_t  *data;
    size_t    nbytes;
} AnimaLinear;

static void anima_linear_free(AnimaLinear *lin) {
    if (lin) {
        free(lin->data);
        lin->data = NULL;
        lin->nbytes = 0;
    }
}

/* Convert a raw BF16/F16/F32 SafeTensors tensor [N, K] into Q8_i8mm4, Q4_t, or BF16. */
static int anima_linear_from_st(const TriPiStTensor *t, int quant_mode, AnimaLinear *out) {
    if (!t || t->ndims != 2) return -1;
    int N = (int)t->dims[0];
    int K = (int)t->dims[1];
    out->fmt = quant_mode;
    out->N = N;
    out->K = K;

    if (quant_mode == TRIPI_ANIMA_QUANT_BF16) {
        size_t nb = (size_t)N * (size_t)K * sizeof(uint16_t);
        uint16_t *buf = (uint16_t *)anima_alloc64(nb);
        if (!buf) return -1;
        if (t->dtype == TRIPI_ST_BF16) {
            memcpy(buf, t->ptr, nb);
        } else {
            float *tmp = tripi_st_alloc_f32(t);
            if (!tmp) { free(buf); return -1; }
            for (size_t i = 0; i < (size_t)N * (size_t)K; i++) buf[i] = f32_to_bf16(tmp[i]);
            free(tmp);
        }
        out->data = (uint8_t *)buf;
        out->nbytes = nb;
        return 0;
    }

    if (quant_mode == TRIPI_ANIMA_QUANT_Q8) {
        /* Quantize to GGML Q8_0 (34B/32) then pack via tripi_v4_pack_q8_0_to_q8i8mm4 */
        float *wf = tripi_st_alloc_f32(t);
        if (!wf) return -1;
        int nb32 = K / 32;
        size_t q8_row_bytes = (size_t)nb32 * 34u;
        uint8_t *q8_raw = (uint8_t *)malloc((size_t)N * q8_row_bytes);
        if (!q8_raw) { free(wf); return -1; }
        for (int n = 0; n < N; n++) {
            const float *row = wf + (size_t)n * (size_t)K;
            uint8_t *dst_row = q8_raw + (size_t)n * q8_row_bytes;
            for (int b = 0; b < nb32; b++) {
                const float *src = row + (size_t)b * 32;
                float amax = 0.0f;
                for (int i = 0; i < 32; i++) {
                    float a = fabsf(src[i]);
                    if (a > amax) amax = a;
                }
                float d = amax / 127.0f;
                uint16_t d16 = f32_to_f16_bits(d);
                float d_eff = f16_bits_to_f32(d16);
                float inv_d = (d_eff > 1e-12f) ? (1.0f / d_eff) : 0.0f;
                uint8_t *blk = dst_row + (size_t)b * 34u;
                memcpy(blk, &d16, 2);
                int8_t *qs = (int8_t *)(blk + 2);
                for (int i = 0; i < 32; i++) {
                    int q = (int)lrintf(src[i] * inv_d);
                    if (q < -127) q = -127; else if (q > 127) q = 127;
                    qs[i] = (int8_t)q;
                }
            }
        }
        free(wf);
        size_t packed_nb = (size_t)(N / 4) * (size_t)(K / 64) * 272u;
        uint8_t *packed = (uint8_t *)anima_alloc64(packed_nb);
        if (!packed) { free(q8_raw); return -1; }
        tripi_v4_pack_q8_0_to_q8i8mm4(q8_raw, N, K, packed);
        free(q8_raw);
        out->data = packed;
        out->nbytes = packed_nb;
        return 0;
    }

    if (quant_mode == TRIPI_ANIMA_QUANT_Q4) {
        float *wf = tripi_st_alloc_f32(t);
        if (!wf) return -1;
        size_t packed_nb = q4t_matrix_bytes(N, K);
        uint8_t *packed = (uint8_t *)anima_alloc64(packed_nb);
        if (!packed) { free(wf); return -1; }
        quant_pack_q4t_f32(wf, N, K, packed);
        free(wf);
        out->data = packed;
        out->nbytes = packed_nb;
        return 0;
    }
    return -1;
}

/* Fuse 3 [H, H] tensors (Q, K, V) into a single [3*H, H] linear matrix. */
static int anima_linear_fuse3_from_st(const TriPiStTensor *tq, const TriPiStTensor *tk,
                                      const TriPiStTensor *tv, int quant_mode, AnimaLinear *out) {
    if (!tq || !tk || !tv) return -1;
    int H = (int)tq->dims[0];
    int K = (int)tq->dims[1];
    AnimaLinear lq = {0}, lk = {0}, lv = {0};
    if (anima_linear_from_st(tq, quant_mode, &lq) != 0 ||
        anima_linear_from_st(tk, quant_mode, &lk) != 0 ||
        anima_linear_from_st(tv, quant_mode, &lv) != 0) {
        anima_linear_free(&lq); anima_linear_free(&lk); anima_linear_free(&lv);
        return -1;
    }
    size_t tot = lq.nbytes + lk.nbytes + lv.nbytes;
    uint8_t *buf = (uint8_t *)anima_alloc64(tot);
    if (!buf) {
        anima_linear_free(&lq); anima_linear_free(&lk); anima_linear_free(&lv);
        return -1;
    }
    memcpy(buf, lq.data, lq.nbytes);
    memcpy(buf + lq.nbytes, lk.data, lk.nbytes);
    memcpy(buf + lq.nbytes + lk.nbytes, lv.data, lv.nbytes);
    anima_linear_free(&lq); anima_linear_free(&lk); anima_linear_free(&lv);
    out->fmt = quant_mode;
    out->N = 3 * H;
    out->K = K;
    out->data = buf;
    out->nbytes = tot;
    return 0;
}

/* ============================================================================
 * Mali-G720 GPU Vulkan FP16 Flash-Attention Dynamic Bridge (libtripi_cix.so)
 * ============================================================================ */
typedef int  (*FnGpuAnimaAttnInit)(const char *spv_dir, uint32_t NH, uint32_t HD, uint32_t max_M);
typedef int  (*FnGpuAnimaAttnRun)(const float *q_f32, const float *k_f32, const float *v_f32,
                                  uint32_t M, float scale, float *out_f32, double *out_ms);
typedef int  (*FnGpuAnimaAttnSubmit)(const float *q_f32, const float *k_f32, const float *v_f32,
                                     uint32_t M, uint32_t first_head, uint32_t head_count, float scale);
typedef int  (*FnGpuAnimaAttnWait)(float *out_f32, uint32_t M, uint32_t first_head, uint32_t head_count);
typedef void (*FnGpuAnimaAttnFree)(void);

typedef struct {
    void                 *dl;
    FnGpuAnimaAttnInit    init;
    FnGpuAnimaAttnRun     run;
    FnGpuAnimaAttnSubmit  submit;
    FnGpuAnimaAttnWait    wait;
    FnGpuAnimaAttnFree    free_fn;
    int                   ready;
    int                   enabled;
} AnimaGpuAttn;

/* ============================================================================
 * 40-Layer DiT Block & Model Struct
 * ============================================================================ */
typedef struct {
    /* AdaLN-LoRA (tiny FP32: 256x2048 + 6144x256 per sub-block -> computed once/step) */
    float *adaln_sa_w1, *adaln_sa_w2;
    float *adaln_ca_w1, *adaln_ca_w2;
    float *adaln_ff_w1, *adaln_ff_w2;

    /* QK RMSNorm weights [128] FP32 */
    float *sa_q_norm, *sa_k_norm;
    float *ca_q_norm, *ca_k_norm;

    /* Quantized / BF16 linear projections */
    AnimaLinear sa_qkv;   /* [6144, 2048] */
    AnimaLinear sa_out;   /* [2048, 2048] */
    AnimaLinear ca_q;     /* [2048, 2048] */
    AnimaLinear ca_k;     /* [2048, 1024] (BF16 or Q8 for fast KV precompute) */
    AnimaLinear ca_v;     /* [2048, 1024] */
    AnimaLinear ca_out;   /* [2048, 2048] */
    AnimaLinear mlp_w1;   /* [8192, 2048] */
    AnimaLinear mlp_w2;   /* [2048, 8192] */
} AnimaBlock;

struct TriPiAnimaDit {
    int            quant_mode;
    AnimaPool     *pool;
    TriPiRuntime  *v4_rt;
    AnimaGpuAttn   gpu_attn;
    TriPiNpuAnima    *npu;
    TriPiNpuAnimaInfo npu_info;
    uint64_t   weight_bytes;

    /* Input / Time / Final weights (FP32, small) */
    float *x_emb_w;       /* [2048, 68] */
    float *t_lin1_w;      /* [2048, 2048] */
    float *t_lin2_w;      /* [6144, 2048] */
    float *t_norm_w;      /* [2048] */
    float *final_adaln_w1;/* [256, 2048] */
    float *final_adaln_w2;/* [4096, 256] */
    float *final_lin_w;   /* [64, 2048] */

    AnimaBlock blocks[ANIMA_NL];

    /* Reusable scratch buffers (grown on demand to avoid repeated mmap/munmap) */
    int        cap_tokens;  /* Max B*M allocated */
    float     *buf_x;       /* [cap_tokens, 2048] */
    float     *buf_norm;    /* [cap_tokens, 2048] */
    float     *buf_qkv;     /* [cap_tokens, 6144] */
    float     *buf_q;       /* [cap_tokens, 2048] */
    float     *buf_k;       /* [cap_tokens, 2048] */
    float     *buf_v;       /* [cap_tokens, 2048] */
    float     *buf_attn;    /* [cap_tokens, 2048] */
    float     *buf_ff;      /* [cap_tokens, 8192] */
    int8_t    *buf_xq;      /* [cap_even, 8192] for Q4_t USMMLA */
    float     *buf_xs;      /* [cap_even, 64]   for Q4_t USMMLA */
    int32_t   *buf_xsum;    /* [cap_even, 64]   for Q4_t USMMLA */
    float     *buf_cpu_tmp; /* [max_tile, 8192] for NPU+CPU N-split */
    __fp16    *buf_k_hm;    /* [cap_tokens, 2048] head-major FP16 K */
    __fp16    *buf_v_hm;    /* [cap_tokens, 2048] head-major FP16 V */
};

static int anima_ensure_scratch(TriPiAnimaDit *dit, int n_tokens) {
    if (n_tokens <= dit->cap_tokens) return 0;
    free(dit->buf_x);    free(dit->buf_norm); free(dit->buf_qkv);
    free(dit->buf_q);    free(dit->buf_k);    free(dit->buf_v);
    free(dit->buf_attn); free(dit->buf_ff);
    free(dit->buf_xq);   free(dit->buf_xs); free(dit->buf_xsum);
    free(dit->buf_k_hm); free(dit->buf_v_hm);

    size_t nt = (size_t)n_tokens;
    size_t nt_even = (nt + 1u) & ~1u;
    dit->buf_x    = (float *)anima_alloc64(nt * ANIMA_H * sizeof(float));
    dit->buf_norm = (float *)anima_alloc64(nt * ANIMA_H * sizeof(float));
    dit->buf_qkv  = (float *)anima_alloc64(nt * 3u * ANIMA_H * sizeof(float));
    dit->buf_q    = (float *)anima_alloc64(nt * ANIMA_H * sizeof(float));
    dit->buf_k    = (float *)anima_alloc64(nt * ANIMA_H * sizeof(float));
    dit->buf_v    = (float *)anima_alloc64(nt * ANIMA_H * sizeof(float));
    dit->buf_attn = (float *)anima_alloc64(nt * ANIMA_H * sizeof(float));
    dit->buf_ff   = (float *)anima_alloc64(nt * ANIMA_FF * sizeof(float));
    dit->buf_xq   = (int8_t *)anima_alloc64(nt_even * ANIMA_FF);
    dit->buf_xs   = (float *)anima_alloc64(nt_even * (ANIMA_FF / 128) * sizeof(float));
    dit->buf_xsum = (int32_t *)anima_alloc64(nt_even * (ANIMA_FF / 128) * sizeof(int32_t));
    dit->buf_k_hm = (__fp16 *)anima_alloc64(nt * ANIMA_H * sizeof(__fp16));
    dit->buf_v_hm = (__fp16 *)anima_alloc64(nt * ANIMA_H * sizeof(__fp16));
    if (!dit->buf_cpu_tmp) {
        size_t mt = (dit->npu && dit->npu_info.max_tile > 256) ? (size_t)dit->npu_info.max_tile : 256u;
        dit->buf_cpu_tmp = (float *)anima_alloc64(mt * ANIMA_FF * sizeof(float));
    }
    if (!dit->buf_x || !dit->buf_norm || !dit->buf_qkv || !dit->buf_q ||
        !dit->buf_k || !dit->buf_v || !dit->buf_attn || !dit->buf_ff ||
        !dit->buf_xq || !dit->buf_xs || !dit->buf_xsum || !dit->buf_cpu_tmp ||
        !dit->buf_k_hm || !dit->buf_v_hm) {
        dit->cap_tokens = 0;
        return -1;
    }
    dit->cap_tokens = n_tokens;
    return 0;
}

/* ============================================================================
 * Linear Dispatch (BF16, Q8_i8mm4, Q4_t, and Zhouyi V3 NPU 3-Way N-Split)
 * ============================================================================ */
static void anima_run_linear(TriPiAnimaDit *dit, const AnimaLinear *lin, int M,
                             const float *x, float *y) {
    if (lin->N <= 0 || M <= 0) return;
    if (lin->fmt == TRIPI_ANIMA_QUANT_BF16) {
        tripi_v4_bf16_linear(dit->v4_rt, (const uint16_t *)lin->data, lin->N, lin->K, M, x, y);
    } else if (lin->fmt == TRIPI_ANIMA_QUANT_Q8) {
        tripi_v4_test_matmul(dit->v4_rt, lin->data, TRIPI_V4_FMT_Q8_I8MM4, lin->N, lin->K, M, x, y, 1);
    } else {
        anima_q4t_gemm(dit->pool, lin->data, lin->N, lin->K, M, x, y, lin->N,
                       dit->buf_xq, dit->buf_xs, dit->buf_xsum);
    }
}

static int anima_pick_npu_tile(const TriPiNpuAnimaInfo *info, int rem_m) {
    int best = info->tiles[0];
    for (int i = 0; i < info->n_tiles; i++) {
        int t = info->tiles[i];
        if (t <= rem_m && t > best) best = t;
    }
    if (rem_m < best) {
        /* Pick smallest tile >= rem_m */
        int sm = info->max_tile;
        for (int i = 0; i < info->n_tiles; i++) {
            int t = info->tiles[i];
            if (t >= rem_m && t < sm) sm = t;
        }
        return sm;
    }
    return best;
}

static int anima_fallback_linear_cpu(TriPiAnimaDit *dit, const AnimaLinear *cpu_lin,
                                     int M, int K, int N_tot,
                                     const float *x, float *y, TriPiAnimaDitStats *stats) {
    if (stats) stats->npu_fallbacks++;
    if (cpu_lin && cpu_lin->data && cpu_lin->N == N_tot && cpu_lin->K == K) {
        anima_run_linear(dit, cpu_lin, M, x, y);
        return 0;
    }
    return -1;
}

static int anima_run_linear_npu(TriPiAnimaDit *dit, int layer, int mat_idx,
                                const AnimaLinear *cpu_lin, int M,
                                const float *x, float *y, TriPiAnimaDitStats *stats) {
    if (M <= 0) return 0;
    if (!dit->npu) {
        if (!cpu_lin || !cpu_lin->data || cpu_lin->N <= 0 || cpu_lin->K <= 0) return -1;
        anima_run_linear(dit, cpu_lin, M, x, y);
        return 0;
    }
    if (mat_idx < 0 || mat_idx >= TRIPI_ANIMA_MAT_COUNT) return -1;
    static const int MAT_SH[6] = { 0, 1, 1, 1, 2, 3 };
    const int s = MAT_SH[mat_idx];
    const int N_npu = dit->npu_info.n_npu[s];
    const int N_cpu = dit->npu_info.n_cpu[s];
    const int K     = dit->npu_info.k_dim[s];
    if (N_npu < 0 || N_cpu < 0 || K <= 0 || N_npu > INT_MAX - N_cpu) return -1;
    const int N_tot = N_npu + N_cpu;
    if (N_tot == 0) return 0;

    if (N_npu == 0) {
        if (!cpu_lin || !cpu_lin->data || cpu_lin->N != N_tot || cpu_lin->K != K) return -1;
        anima_run_linear(dit, cpu_lin, M, x, y);
        return 0;
    }
    if (tripi_npu_anima_is_quarantined(dit->npu)) {
        return anima_fallback_linear_cpu(dit, cpu_lin, M, K, N_tot, x, y, stats);
    }

    float *cpu_tmp = (N_cpu > 0) ? dit->buf_cpu_tmp : NULL;
    if (N_cpu > 0 && (!cpu_tmp || !cpu_lin || !cpu_lin->data ||
                      cpu_lin->N != N_cpu || cpu_lin->K != K || N_cpu > ANIMA_FF)) {
        return -1;
    }
    if (!dit->npu_info.va_x_in || !dit->npu_info.va_y_out || dit->npu_info.max_tile <= 0) {
        return anima_fallback_linear_cpu(dit, cpu_lin, M, K, N_tot, x, y, stats);
    }

    for (int m0 = 0; m0 < M; ) {
        int rem = M - m0;
        int tm  = anima_pick_npu_tile(&dit->npu_info, rem);
        if (tm <= 0 || tm > dit->npu_info.max_tile) {
            return anima_fallback_linear_cpu(dit, cpu_lin, M, K, N_tot, x, y, stats);
        }
        int mc  = (rem < tm) ? rem : tm;

        float *x_npu = (float *)dit->npu_info.va_x_in;
        memcpy(x_npu, x + (size_t)m0 * (size_t)K, (size_t)mc * (size_t)K * sizeof(float));
        if (mc < tm) {
            memset(x_npu + (size_t)mc * (size_t)K, 0, (size_t)(tm - mc) * (size_t)K * sizeof(float));
        }

        if (tripi_npu_anima_submit_async(dit->npu, layer, mat_idx, tm) != 0) {
            return anima_fallback_linear_cpu(dit, cpu_lin, M, K, N_tot, x, y, stats);
        }

        /* Overlap: compute N_cpu columns on Cortex-A720 while Zhouyi V3 NPU computes N_npu columns! */
        if (N_cpu > 0 && cpu_tmp) {
            anima_run_linear(dit, cpu_lin, mc, x + (size_t)m0 * (size_t)K, cpu_tmp);
        }

        double npu_dt = tripi_npu_anima_wait(dit->npu);
        if (npu_dt < 0.0) {
            return anima_fallback_linear_cpu(dit, cpu_lin, M, K, N_tot, x, y, stats);
        }
        if (stats) stats->npu_jobs++;

        /* Scatter NPU [mc, N_npu] + CPU [mc, N_cpu] into contiguous Y[m0..m0+mc, N_tot] */
        const float *y_npu = (const float *)dit->npu_info.va_y_out;
        for (int r = 0; r < mc; r++) {
            float *dst = y + (size_t)(m0 + r) * (size_t)N_tot;
            memcpy(dst, y_npu + (size_t)r * (size_t)N_npu, (size_t)N_npu * sizeof(float));
            if (N_cpu > 0 && cpu_tmp) {
                memcpy(dst + N_npu, cpu_tmp + (size_t)r * (size_t)N_cpu, (size_t)N_cpu * sizeof(float));
            }
        }
        m0 += mc;
    }

    /* Prefetch next layer into opposite ping-pong SMMU slot right after MLP2 */
    if (mat_idx == TRIPI_ANIMA_MAT_MLP2 && layer + 1 < ANIMA_NL) {
        (void)tripi_npu_anima_prefetch_async(dit->npu, layer + 1);
    }
    return 0;
}

/* Small FP32 matvec: y[N] = W[N, K] * x[K] */
static void anima_matvec_f32(const float *w, int N, int K, const float *x, float *y) {
    for (int n = 0; n < N; n++) {
        const float *wr = w + (size_t)n * (size_t)K;
        float32x4_t s0 = vdupq_n_f32(0.0f);
        float32x4_t s1 = vdupq_n_f32(0.0f);
        int k = 0;
        for (; k + 8 <= K; k += 8) {
            s0 = vfmaq_f32(s0, vld1q_f32(wr + k),     vld1q_f32(x + k));
            s1 = vfmaq_f32(s1, vld1q_f32(wr + k + 4), vld1q_f32(x + k + 4));
        }
        float sum = vaddvq_f32(vaddq_f32(s0, s1));
        for (; k < K; k++) sum += wr[k] * x[k];
        y[n] = sum;
    }
}

/* Small FP32 matmul: Y[M, N] = X[M, K] * W[N, K]^T */
static void anima_matmul_f32(const float *w, int N, int K, int M, const float *x, float *y) {
    for (int m = 0; m < M; m++) {
        anima_matvec_f32(w, N, K, x + (size_t)m * (size_t)K, y + (size_t)m * (size_t)N);
    }
}

/* ============================================================================
 * Cosmos Math Primitives (Timesteps, 3D RoPE, RMSNorm, AdaLN, GELU)
 * ============================================================================ */
static void anima_rmsnorm_vec(const float *x, const float *w, int D, float eps, float *y) {
    if (D <= 0) return;
    tripi_rmsnorm_f32(y, x, w, (size_t)D, eps);
}

static void anima_timestep_embed(float sigma, float *out_2048) {
    const int half = ANIMA_H / 2;
    const double neg_log = -log(10000.0);
    for (int i = 0; i < half; i++) {
        double freq = exp(neg_log * (double)i / (double)half);
        double ang = (double)sigma * freq;
        /* flip_sin_to_cos=True -> [cos, sin] */
        out_2048[i]        = (float)cos(ang);
        out_2048[i + half] = (float)sin(ang);
    }
}

void tripi_anima_cosmos_rope(int t_p, int h_p, int w_p, float *cos_out, float *sin_out) {
    const int hd = ANIMA_HD;
    const int dim_h = (hd / 6) * 2; /* 42 */
    const int dim_w = (hd / 6) * 2; /* 42 */
    const int dim_t = hd - dim_h - dim_w; /* 44 */

    const double h_theta = 10000.0 * pow(4.0, (double)dim_h / (double)(dim_h - 2));
    const double w_theta = 10000.0 * pow(4.0, (double)dim_w / (double)(dim_w - 2));
    const double t_theta = 10000.0 * pow(1.0, (double)dim_t / (double)(dim_t - 2));

    double ft[22], fh[21], fw[21];
    for (int i = 0; i < dim_t / 2; i++) ft[i] = 1.0 / pow(t_theta, (double)(2 * i) / (double)dim_t);
    for (int i = 0; i < dim_h / 2; i++) fh[i] = 1.0 / pow(h_theta, (double)(2 * i) / (double)dim_h);
    for (int i = 0; i < dim_w / 2; i++) fw[i] = 1.0 / pow(w_theta, (double)(2 * i) / (double)dim_w);

    int idx = 0;
    for (int t = 0; t < t_p; t++) {
        for (int h = 0; h < h_p; h++) {
            for (int w = 0; w < w_p; w++) {
                float *c = cos_out + (size_t)idx * (size_t)hd;
                float *s = sin_out + (size_t)idx * (size_t)hd;
                int p = 0;
                for (int i = 0; i < dim_t / 2; i++, p++) {
                    double a = (double)t * ft[i];
                    c[p] = c[p + 64] = (float)cos(a);
                    s[p] = s[p + 64] = (float)sin(a);
                }
                for (int i = 0; i < dim_h / 2; i++, p++) {
                    double a = (double)h * fh[i];
                    c[p] = c[p + 64] = (float)cos(a);
                    s[p] = s[p + 64] = (float)sin(a);
                }
                for (int i = 0; i < dim_w / 2; i++, p++) {
                    double a = (double)w * fw[i];
                    c[p] = c[p + 64] = (float)cos(a);
                    s[p] = s[p + 64] = (float)sin(a);
                }
                idx++;
            }
        }
    }
}

/* Compute AdaLN modulation: mod[out_dim] = w2 * (w1 * silu(emb_t)) + temb[:out_dim] */
static void anima_adaln_mod(const float *emb_t, const float *temb,
                            const float *w1, const float *w2, int out_dim, float *mod_out) {
    float silu_t[ANIMA_H];
    for (int i = 0; i < ANIMA_H; i++) {
        float v = emb_t[i];
        silu_t[i] = v / (1.0f + expf(-v));
    }
    float mid[ANIMA_ADALN];
    anima_matvec_f32(w1, ANIMA_ADALN, ANIMA_H, silu_t, mid);
    anima_matvec_f32(w2, out_dim, ANIMA_ADALN, mid, mod_out);
    for (int i = 0; i < out_dim; i++) mod_out[i] += temb[i];
}

typedef struct {
    const float *x;
    const float *shift;
    const float *scale;
    float       *out;
    int          n_tokens;
} AdaLnNormCtx;

static void adaln_norm_task(int tid, int nt, void *arg) {
    const AdaLnNormCtx *c = (const AdaLnNormCtx *)arg;
    int t0 = (tid * c->n_tokens) / nt;
    int t1 = ((tid + 1) * c->n_tokens) / nt;
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (int t = t0; t < t1; t++) {
        const float *xr = c->x + (size_t)t * ANIMA_H;
        float *yr = c->out + (size_t)t * ANIMA_H;
        float32x4_t sm = vdupq_n_f32(0.0f);
        for (int i = 0; i < ANIMA_H; i += 4) sm = vaddq_f32(sm, vld1q_f32(xr + i));
        float mean = vaddvq_f32(sm) * (1.0f / (float)ANIMA_H);
        float32x4_t vm = vdupq_n_f32(mean);
        float32x4_t sv = vdupq_n_f32(0.0f);
        for (int i = 0; i < ANIMA_H; i += 4) {
            float32x4_t d = vsubq_f32(vld1q_f32(xr + i), vm);
            sv = vfmaq_f32(sv, d, d);
        }
        float inv_std = 1.0f / sqrtf(vaddvq_f32(sv) * (1.0f / (float)ANIMA_H) + 1e-6f);
        float32x4_t vis = vdupq_n_f32(inv_std);
        for (int i = 0; i < ANIMA_H; i += 4) {
            float32x4_t xn = vmulq_f32(vsubq_f32(vld1q_f32(xr + i), vm), vis);
            float32x4_t sc = vaddq_f32(one, vld1q_f32(c->scale + i));
            float32x4_t sh = vld1q_f32(c->shift + i);
            vst1q_f32(yr + i, vfmaq_f32(sh, xn, sc));
        }
    }
}

typedef struct {
    float       *x;
    const float *y;
    const float *gate;
    int          n_tokens;
} GateResCtx;

static void gate_res_task(int tid, int nt, void *arg) {
    const GateResCtx *c = (const GateResCtx *)arg;
    int t0 = (tid * c->n_tokens) / nt;
    int t1 = ((tid + 1) * c->n_tokens) / nt;
    for (int t = t0; t < t1; t++) {
        float *xr = c->x + (size_t)t * ANIMA_H;
        const float *yr = c->y + (size_t)t * ANIMA_H;
        for (int i = 0; i < ANIMA_H; i += 4) {
            float32x4_t xv = vld1q_f32(xr + i);
            float32x4_t yv = vld1q_f32(yr + i);
            float32x4_t gv = vld1q_f32(c->gate + i);
            vst1q_f32(xr + i, vfmaq_f32(xv, gv, yv));
        }
    }
}

typedef struct {
    float *buf;
    size_t n;
} GeluCtx;

static void gelu_exact_task(int tid, int nt, void *arg) {
    const GeluCtx *c = (const GeluCtx *)arg;
    size_t i0 = ((size_t)tid * c->n) / (size_t)nt;
    size_t i1 = ((size_t)(tid + 1) * c->n) / (size_t)nt;
    const float inv_sqrt2 = 0.7071067811865475244f;
    float *b = c->buf;
    for (size_t i = i0; i < i1; i++) {
        float v = b[i];
        b[i] = 0.5f * v * (1.0f + erff(v * inv_sqrt2));
    }
}

/* Split fused QKV [B*M, 6144] -> Q, K, V [B*M, 2048], apply per-head QK RMSNorm + 3D RoPE. */
typedef struct {
    const float *qkv;
    const float *q_norm;
    const float *k_norm;
    const float *rope_cos;
    const float *rope_sin;
    float       *q_out;
    float       *k_out;
    float       *v_out;
    int          B, M;
} QkvPrepCtx;

static void qkv_prep_task(int tid, int nt, void *arg) {
    const QkvPrepCtx *c = (const QkvPrepCtx *)arg;
    int tot = c->B * c->M;
    int t0 = (tid * tot) / nt;
    int t1 = ((tid + 1) * tot) / nt;
    for (int t = t0; t < t1; t++) {
        int pos = t % c->M;
        const float *src = c->qkv + (size_t)t * (3u * ANIMA_H);
        const float *qs = src;
        const float *ks = src + ANIMA_H;
        const float *vs = src + 2 * ANIMA_H;
        float *qd = c->q_out + (size_t)t * ANIMA_H;
        float *kd = c->k_out + (size_t)t * ANIMA_H;
        float *vd = c->v_out + (size_t)t * ANIMA_H;
        memcpy(vd, vs, ANIMA_H * sizeof(float));

        const float *rc = c->rope_cos + (size_t)pos * ANIMA_HD;
        const float *rs = c->rope_sin + (size_t)pos * ANIMA_HD;

        for (int h = 0; h < ANIMA_NH; h++) {
            float *qh = qd + h * ANIMA_HD;
            float *kh = kd + h * ANIMA_HD;
            anima_rmsnorm_vec(qs + h * ANIMA_HD, c->q_norm, ANIMA_HD, 1e-6f, qh);
            anima_rmsnorm_vec(ks + h * ANIMA_HD, c->k_norm, ANIMA_HD, 1e-6f, kh);
            /* Cosmos RoPE: use_real_unbind_dim=-2 (half-split) */
            tripi_rope_neox_head_f32(qh, rc, rs, ANIMA_HD);
            tripi_rope_neox_head_f32(kh, rc, rs, ANIMA_HD);
        }
    }
}

/* ============================================================================
 * Bidirectional Tiled Flash-Attention (Zero O(M^2) Buffer, ARM64 NEON)
 * Head-major FP16 K/V + 4-query tiled online softmax for both self & cross attn.
 * ============================================================================ */

/* Fast vectorized NEON expf via shared tripi_math_neon.h */
static inline float32x4_t anima_vexpq_f32(float32x4_t x) {
    return tripi_fast_exp_f32x4(x);
}

/* Transpose [M, NH, HD] FP32 -> head-major [NH, M, HD] FP16 for L2-resident 4-query Flash-Attn */
typedef struct {
    const float *k_src;
    const float *v_src;
    __fp16      *k_hm;
    __fp16      *v_hm;
    int          M;
} KvTransposeCtx;

static void kv_transpose_hm_task(int tid, int nt, void *arg) {
    const KvTransposeCtx *c = (const KvTransposeCtx *)arg;
    const int M = c->M;
    for (int h = tid; h < ANIMA_NH; h += nt) {
        __fp16 *kh_base = c->k_hm + (size_t)h * (size_t)M * ANIMA_HD;
        __fp16 *vh_base = c->v_hm + (size_t)h * (size_t)M * ANIMA_HD;
        for (int m = 0; m < M; m++) {
            const float *ks = c->k_src + (size_t)m * ANIMA_H + (size_t)h * ANIMA_HD;
            const float *vs = c->v_src + (size_t)m * ANIMA_H + (size_t)h * ANIMA_HD;
            __fp16 *kd = kh_base + (size_t)m * ANIMA_HD;
            __fp16 *vd = vh_base + (size_t)m * ANIMA_HD;
            for (int d = 0; d < ANIMA_HD; d += 8) {
                vst1q_f16(kd + d, vcombine_f16(vcvt_f16_f32(vld1q_f32(ks + d)), vcvt_f16_f32(vld1q_f32(ks + d + 4))));
                vst1q_f16(vd + d, vcombine_f16(vcvt_f16_f32(vld1q_f32(vs + d)), vcvt_f16_f32(vld1q_f32(vs + d + 4))));
            }
        }
    }
}

/* Head-Major 4-Query Tiled FP16-KV NEON Flash-Attention (zero O(M^2) buffer, 4x K/V reuse!) */
typedef struct {
    const float  *q;      /* [M_q, NH*HD] FP32 */
    const __fp16 *k_hm;   /* [NH, M_k, HD] FP16 head-major */
    const __fp16 *v_hm;   /* [NH, M_k, HD] FP16 head-major */
    float        *out;    /* [M_q, NH*HD] FP32 */
    int           M_q, M_k;
    int           first_head;
    int           head_count;
    float         scale;
} FlashAttnHmCtx;

static void flash_attn_hm4_task(int tid, int nt, void *arg) {
    const FlashAttnHmCtx *c = (const FlashAttnHmCtx *)arg;
    const int nq4 = (c->M_q + 3) / 4;
    const int total_units = c->head_count * nq4;
    const int u0 = (tid * total_units) / nt;
    const int u1 = ((tid + 1) * total_units) / nt;
    const float scale = c->scale;
    const int M_k = c->M_k;

    for (int u = u0; u < u1; u++) {
        int h = c->first_head + (u / nq4);
        int m0 = (u % nq4) * 4;
        int mc = (c->M_q - m0 < 4) ? (c->M_q - m0) : 4;

        const float *qh[4];
        for (int i = 0; i < mc; i++) qh[i] = c->q + (size_t)(m0 + i) * ANIMA_H + (size_t)h * ANIMA_HD;
        for (int i = mc; i < 4; i++) qh[i] = qh[mc - 1];

        const __fp16 *kh_base = c->k_hm + (size_t)h * (size_t)M_k * ANIMA_HD;
        const __fp16 *vh_base = c->v_hm + (size_t)h * (size_t)M_k * ANIMA_HD;

        float acc[4][ANIMA_HD];
        memset(acc, 0, sizeof(acc));
        float m_run[4] = { -1e30f, -1e30f, -1e30f, -1e30f };
        float l_run[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        for (int kb = 0; kb < M_k; kb += 64) {
            int ke = (kb + 64 < M_k) ? (kb + 64) : M_k;
            int cnt = ke - kb;
            float scores[4][64];
            float tmax[4] = { -1e30f, -1e30f, -1e30f, -1e30f };

            /* 4-query dot product sharing each L1/L2-resident FP16 K vector! */
            for (int j = 0; j < cnt; j++) {
                const __fp16 *kh = kh_base + (size_t)(kb + j) * ANIMA_HD;
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                for (int d = 0; d < ANIMA_HD; d += 8) {
                    float16x8_t k8 = vld1q_f16(kh + d);
                    float32x4_t kl = vcvt_f32_f16(vget_low_f16(k8));
                    float32x4_t kh4 = vcvt_high_f32_f16(k8);
                    a0 = vfmaq_f32(vfmaq_f32(a0, vld1q_f32(qh[0] + d), kl), vld1q_f32(qh[0] + d + 4), kh4);
                    a1 = vfmaq_f32(vfmaq_f32(a1, vld1q_f32(qh[1] + d), kl), vld1q_f32(qh[1] + d + 4), kh4);
                    a2 = vfmaq_f32(vfmaq_f32(a2, vld1q_f32(qh[2] + d), kl), vld1q_f32(qh[2] + d + 4), kh4);
                    a3 = vfmaq_f32(vfmaq_f32(a3, vld1q_f32(qh[3] + d), kl), vld1q_f32(qh[3] + d + 4), kh4);
                }
                float s0 = vaddvq_f32(a0) * scale; scores[0][j] = s0; if (s0 > tmax[0]) tmax[0] = s0;
                float s1 = vaddvq_f32(a1) * scale; scores[1][j] = s1; if (s1 > tmax[1]) tmax[1] = s1;
                float s2 = vaddvq_f32(a2) * scale; scores[2][j] = s2; if (s2 > tmax[2]) tmax[2] = s2;
                float s3 = vaddvq_f32(a3) * scale; scores[3][j] = s3; if (s3 > tmax[3]) tmax[3] = s3;
            }

            /* Online softmax rescale + vectorized 4-wide NEON expf */
            for (int qi = 0; qi < mc; qi++) {
                float nm = (tmax[qi] > m_run[qi]) ? tmax[qi] : m_run[qi];
                float alpha = (l_run[qi] > 0.0f) ? expf(m_run[qi] - nm) : 0.0f;
                float32x4_t va = vdupq_n_f32(alpha);
                for (int d = 0; d < ANIMA_HD; d += 4) {
                    vst1q_f32(acc[qi] + d, vmulq_f32(vld1q_f32(acc[qi] + d), va));
                }
                l_run[qi] *= alpha;
                m_run[qi] = nm;

                float32x4_t vnm = vdupq_n_f32(nm);
                int j = 0;
                for (; j + 4 <= cnt; j += 4) {
                    float32x4_t w4 = anima_vexpq_f32(vsubq_f32(vld1q_f32(scores[qi] + j), vnm));
                    vst1q_f32(scores[qi] + j, w4);
                    l_run[qi] += vaddvq_f32(w4);
                }
                for (; j < cnt; j++) {
                    float w = expf(scores[qi][j] - nm);
                    scores[qi][j] = w;
                    l_run[qi] += w;
                }
            }

            /* 4-query V accumulation sharing each FP16 V vector! */
            for (int j = 0; j < cnt; j++) {
                const __fp16 *vh = vh_base + (size_t)(kb + j) * ANIMA_HD;
                float32x4_t w0 = vdupq_n_f32(scores[0][j]);
                float32x4_t w1 = vdupq_n_f32(scores[1][j]);
                float32x4_t w2 = vdupq_n_f32(scores[2][j]);
                float32x4_t w3 = vdupq_n_f32(scores[3][j]);
                for (int d = 0; d < ANIMA_HD; d += 8) {
                    float16x8_t v8 = vld1q_f16(vh + d);
                    float32x4_t vl = vcvt_f32_f16(vget_low_f16(v8));
                    float32x4_t vh4 = vcvt_high_f32_f16(v8);
                    vst1q_f32(acc[0] + d,     vfmaq_f32(vld1q_f32(acc[0] + d),     w0, vl));
                    vst1q_f32(acc[0] + d + 4, vfmaq_f32(vld1q_f32(acc[0] + d + 4), w0, vh4));
                    vst1q_f32(acc[1] + d,     vfmaq_f32(vld1q_f32(acc[1] + d),     w1, vl));
                    vst1q_f32(acc[1] + d + 4, vfmaq_f32(vld1q_f32(acc[1] + d + 4), w1, vh4));
                    vst1q_f32(acc[2] + d,     vfmaq_f32(vld1q_f32(acc[2] + d),     w2, vl));
                    vst1q_f32(acc[2] + d + 4, vfmaq_f32(vld1q_f32(acc[2] + d + 4), w2, vh4));
                    vst1q_f32(acc[3] + d,     vfmaq_f32(vld1q_f32(acc[3] + d),     w3, vl));
                    vst1q_f32(acc[3] + d + 4, vfmaq_f32(vld1q_f32(acc[3] + d + 4), w3, vh4));
                }
            }
        }

        for (int qi = 0; qi < mc; qi++) {
            float inv_l = (l_run[qi] > 0.0f) ? (1.0f / l_run[qi]) : 0.0f;
            float32x4_t vil = vdupq_n_f32(inv_l);
            float *oh = c->out + (size_t)(m0 + qi) * ANIMA_H + (size_t)h * ANIMA_HD;
            for (int d = 0; d < ANIMA_HD; d += 4) {
                vst1q_f32(oh + d, vmulq_f32(vld1q_f32(acc[qi] + d), vil));
            }
        }
    }
}

/* ============================================================================
 * Cross-Attention Precomputed K/V Cache (40 Layers x B x ctx_len x 2048 FP16)
 * ============================================================================ */
typedef struct {
    int      B;
    int      ctx_len;
    int      b_is_zero[2];
    __fp16  *k_cache[ANIMA_NL][2];
    __fp16  *v_cache[ANIMA_NL][2];
} AnimaCrossKvCache;

static void anima_cross_kv_free(AnimaCrossKvCache *kv) {
    if (!kv) return;
    for (int l = 0; l < ANIMA_NL; l++) {
        for (int b = 0; b < 2; b++) {
            free(kv->k_cache[l][b]); kv->k_cache[l][b] = NULL;
            free(kv->v_cache[l][b]); kv->v_cache[l][b] = NULL;
        }
    }
}

static int anima_cross_kv_build(TriPiAnimaDit *dit, const float *ctx_b0, const float *ctx_b1,
                                int B, int ctx_len, AnimaCrossKvCache *kv) {
    memset(kv, 0, sizeof(*kv));
    kv->B = B;
    kv->ctx_len = ctx_len;

    const float *ctxs[2] = { ctx_b0, ctx_b1 };
    for (int b = 0; b < B; b++) {
        int all_z = 1;
        if (ctxs[b]) {
            size_t ne = (size_t)ctx_len * ANIMA_TX;
            for (size_t i = 0; i < ne; i++) {
                if (ctxs[b][i] != 0.0f) { all_z = 0; break; }
            }
        }
        kv->b_is_zero[b] = all_z;
    }

    float *tmp_k = (float *)anima_alloc64((size_t)ctx_len * ANIMA_H * sizeof(float));
    float *tmp_v = (float *)anima_alloc64((size_t)ctx_len * ANIMA_H * sizeof(float));
    if (!tmp_k || !tmp_v) { free(tmp_k); free(tmp_v); return -1; }

    for (int l = 0; l < ANIMA_NL; l++) {
        const AnimaBlock *blk = &dit->blocks[l];
        for (int b = 0; b < B; b++) {
            if (kv->b_is_zero[b]) continue;
            size_t elems = (size_t)ctx_len * ANIMA_H;
            kv->k_cache[l][b] = (__fp16 *)anima_alloc64(elems * sizeof(__fp16));
            kv->v_cache[l][b] = (__fp16 *)anima_alloc64(elems * sizeof(__fp16));
            if (!kv->k_cache[l][b] || !kv->v_cache[l][b]) {
                free(tmp_k); free(tmp_v);
                anima_cross_kv_free(kv);
                return -1;
            }
            anima_run_linear(dit, &blk->ca_k, ctx_len, ctxs[b], tmp_k);
            anima_run_linear(dit, &blk->ca_v, ctx_len, ctxs[b], tmp_v);
            /* Apply per-head RMSNorm to K and store K, V in head-major [NH, ctx_len, HD] FP16 */
            for (int s = 0; s < ctx_len; s++) {
                const float *ks = tmp_k + (size_t)s * ANIMA_H;
                const float *vs = tmp_v + (size_t)s * ANIMA_H;
                for (int h = 0; h < ANIMA_NH; h++) {
                    float kn[ANIMA_HD];
                    anima_rmsnorm_vec(ks + h * ANIMA_HD, blk->ca_k_norm, ANIMA_HD, 1e-6f, kn);
                    __fp16 *kd = kv->k_cache[l][b] + ((size_t)h * (size_t)ctx_len + (size_t)s) * ANIMA_HD;
                    __fp16 *vd = kv->v_cache[l][b] + ((size_t)h * (size_t)ctx_len + (size_t)s) * ANIMA_HD;
                    for (int d = 0; d < ANIMA_HD; d++) {
                        kd[d] = (__fp16)kn[d];
                        vd[d] = (__fp16)vs[h * ANIMA_HD + d];
                    }
                }
            }
        }
    }
    free(tmp_k);
    free(tmp_v);
    return 0;
}

/* ============================================================================
 * Checkpoint Loading (net.*, unprefixed, or diffusers_merged/transformer/)
 * ============================================================================ */
static const TriPiStTensor *st_find_any(const TriPiSafetensors *st,
                                        const char *k1, const char *k2, const char *k3) {
    const TriPiStTensor *t = NULL;
    if (k1) t = tripi_st_find(st, k1);
    if (!t && k2) t = tripi_st_find(st, k2);
    if (!t && k3) t = tripi_st_find(st, k3);
    return t;
}

static const TriPiStTensor *st_find_blk(const TriPiSafetensors *st, int l,
                                        const char *net_suf, const char *diff_suf) {
    char b1[256], b2[256], b3[256];
    snprintf(b1, sizeof(b1), "net.blocks.%d.%s", l, net_suf);
    snprintf(b2, sizeof(b2), "blocks.%d.%s", l, net_suf);
    snprintf(b3, sizeof(b3), "transformer_blocks.%d.%s", l, diff_suf);
    return st_find_any(st, b1, b2, b3);
}

static int resolve_dit_st_path(const char *model_path, char *out_path, size_t cap) {
    struct stat sb;
    if (stat(model_path, &sb) != 0) return -1;
    if (S_ISREG(sb.st_mode)) {
        snprintf(out_path, cap, "%s", model_path);
        return 0;
    }
    if (S_ISDIR(sb.st_mode)) {
        static const char *CANDS[] = {
            "%s/Anima-Gem-2.9B-v3.safetensors",
            "%s/Anima-Gem-2.9B-v2.safetensors",
            "%s/Anima-Gem-2.9B-v1.1.safetensors",
            "%s/Anima-Gem-2.9B-v1.safetensors",
            "%s/diffusers_merged/transformer/diffusion_pytorch_model.safetensors",
            "%s/transformer/diffusion_pytorch_model.safetensors",
            "%s/diffusion_pytorch_model.safetensors",
            "%s/model.safetensors",
        };
        for (size_t i = 0; i < sizeof(CANDS) / sizeof(CANDS[0]); i++) {
            snprintf(out_path, cap, CANDS[i], model_path);
            if (stat(out_path, &sb) == 0 && S_ISREG(sb.st_mode)) return 0;
        }
    }
    return -1;
}

typedef struct {
    TriPiAnimaDit          *dit;
    const TriPiSafetensors *st;
    const char             *npu_cache_dir;
    int                     use_npu;
    int                     quant_mode;
    int                     ca_kv_qmode;
    uint64_t                cpu_off[6];
    uint64_t                cpu_sz[6];
    volatile int            failed_layer;
} AnimaBlockLoadCtx;

static void anima_block_load_task(int tid, int nt, void *arg) {
    AnimaBlockLoadCtx *c = (AnimaBlockLoadCtx *)arg;
    TriPiAnimaDit *dit = c->dit;
    const TriPiSafetensors *st = c->st;
    for (int l = tid; l < ANIMA_NL; l += nt) {
        if (c->failed_layer >= 0) return;
        AnimaBlock *b = &dit->blocks[l];
        const TriPiStTensor *tsa1 = st_find_blk(st, l, "adaln_modulation_self_attn.1.weight",  "norm1.linear_1.weight");
        const TriPiStTensor *tsa2 = st_find_blk(st, l, "adaln_modulation_self_attn.2.weight",  "norm1.linear_2.weight");
        const TriPiStTensor *tca1 = st_find_blk(st, l, "adaln_modulation_cross_attn.1.weight", "norm2.linear_1.weight");
        const TriPiStTensor *tca2 = st_find_blk(st, l, "adaln_modulation_cross_attn.2.weight", "norm2.linear_2.weight");
        const TriPiStTensor *tff1 = st_find_blk(st, l, "adaln_modulation_mlp.1.weight",        "norm3.linear_1.weight");
        const TriPiStTensor *tff2 = st_find_blk(st, l, "adaln_modulation_mlp.2.weight",        "norm3.linear_2.weight");

        const TriPiStTensor *tsqn = st_find_blk(st, l, "self_attn.q_norm.weight",  "attn1.norm_q.weight");
        const TriPiStTensor *tskn = st_find_blk(st, l, "self_attn.k_norm.weight",  "attn1.norm_k.weight");
        const TriPiStTensor *tcqn = st_find_blk(st, l, "cross_attn.q_norm.weight", "attn2.norm_q.weight");
        const TriPiStTensor *tckn = st_find_blk(st, l, "cross_attn.k_norm.weight", "attn2.norm_k.weight");

        const TriPiStTensor *tsq  = st_find_blk(st, l, "self_attn.q_proj.weight",      "attn1.to_q.weight");
        const TriPiStTensor *tsk  = st_find_blk(st, l, "self_attn.k_proj.weight",      "attn1.to_k.weight");
        const TriPiStTensor *tsv  = st_find_blk(st, l, "self_attn.v_proj.weight",      "attn1.to_v.weight");
        const TriPiStTensor *tso  = st_find_blk(st, l, "self_attn.output_proj.weight", "attn1.to_out.0.weight");

        const TriPiStTensor *tcq  = st_find_blk(st, l, "cross_attn.q_proj.weight",      "attn2.to_q.weight");
        const TriPiStTensor *tck  = st_find_blk(st, l, "cross_attn.k_proj.weight",      "attn2.to_k.weight");
        const TriPiStTensor *tcv  = st_find_blk(st, l, "cross_attn.v_proj.weight",      "attn2.to_v.weight");
        const TriPiStTensor *tco  = st_find_blk(st, l, "cross_attn.output_proj.weight", "attn2.to_out.0.weight");

        const TriPiStTensor *tm1  = st_find_blk(st, l, "mlp.layer1.weight", "ff.net.0.proj.weight");
        const TriPiStTensor *tm2  = st_find_blk(st, l, "mlp.layer2.weight", "ff.net.2.weight");

        if (!tsa1 || !tsa2 || !tca1 || !tca2 || !tff1 || !tff2 ||
            !tsqn || !tskn || !tcqn || !tckn ||
            !tsq || !tsk || !tsv || !tso || !tcq || !tck || !tcv || !tco || !tm1 || !tm2) {
            c->failed_layer = l;
            return;
        }

        b->adaln_sa_w1 = tripi_st_alloc_f32(tsa1);
        b->adaln_sa_w2 = tripi_st_alloc_f32(tsa2);
        b->adaln_ca_w1 = tripi_st_alloc_f32(tca1);
        b->adaln_ca_w2 = tripi_st_alloc_f32(tca2);
        b->adaln_ff_w1 = tripi_st_alloc_f32(tff1);
        b->adaln_ff_w2 = tripi_st_alloc_f32(tff2);
        b->sa_q_norm   = tripi_st_alloc_f32(tsqn);
        b->sa_k_norm   = tripi_st_alloc_f32(tskn);
        b->ca_q_norm   = tripi_st_alloc_f32(tcqn);
        b->ca_k_norm   = tripi_st_alloc_f32(tckn);

        if (c->use_npu) {
            static const int MAT_SH[6] = { 0, 1, 1, 1, 2, 3 };
            AnimaLinear *lins[6] = { &b->sa_qkv, &b->sa_out, &b->ca_q, &b->ca_out, &b->mlp_w1, &b->mlp_w2 };
            char cp[1024];
            snprintf(cp, sizeof(cp), "%s/L%d_cpu.bin", c->npu_cache_dir, l);
            FILE *cf = fopen(cp, "rb");
            for (int m = 0; m < 6; m++) {
                int s = MAT_SH[m];
                lins[m]->fmt = dit->quant_mode;
                lins[m]->N   = dit->npu_info.n_cpu[s];
                lins[m]->K   = dit->npu_info.k_dim[s];
                lins[m]->nbytes = (size_t)c->cpu_sz[m];
                if (c->cpu_sz[m] > 0) {
                    lins[m]->data = (uint8_t *)anima_alloc64((size_t)c->cpu_sz[m]);
                    if (!cf || !lins[m]->data || fseek(cf, (long)c->cpu_off[m], SEEK_SET) != 0 ||
                        fread(lins[m]->data, 1, (size_t)c->cpu_sz[m], cf) != (size_t)c->cpu_sz[m]) {
                        if (cf) fclose(cf);
                        c->failed_layer = l;
                        return;
                    }
                }
            }
            if (cf) fclose(cf);
            if (anima_linear_from_st(tck, c->ca_kv_qmode, &b->ca_k) != 0 ||
                anima_linear_from_st(tcv, c->ca_kv_qmode, &b->ca_v) != 0) {
                c->failed_layer = l;
                return;
            }
        } else {
            if (anima_linear_fuse3_from_st(tsq, tsk, tsv, c->quant_mode, &b->sa_qkv) != 0 ||
                anima_linear_from_st(tso, c->quant_mode, &b->sa_out) != 0 ||
                anima_linear_from_st(tcq, c->quant_mode, &b->ca_q) != 0 ||
                anima_linear_from_st(tck, c->ca_kv_qmode, &b->ca_k) != 0 ||
                anima_linear_from_st(tcv, c->ca_kv_qmode, &b->ca_v) != 0 ||
                anima_linear_from_st(tco, c->quant_mode, &b->ca_out) != 0 ||
                anima_linear_from_st(tm1, c->quant_mode, &b->mlp_w1) != 0 ||
                anima_linear_from_st(tm2, c->quant_mode, &b->mlp_w2) != 0) {
                c->failed_layer = l;
                return;
            }
        }
    }
}

TriPiAnimaDit *tripi_anima_dit_open(
    const char *model_path,
    int         quant_mode,
    const char *npu_cache_dir,
    const char *spv_dir,
    char       *err_buf,
    size_t      err_cap
) {
    (void)npu_cache_dir; /* Wired in Milestone 3 (TNPU0005) */
    if (!model_path) {
        anima_set_err(err_buf, err_cap, "model_path is NULL");
        return NULL;
    }
    if (quant_mode < TRIPI_ANIMA_QUANT_Q8 || quant_mode > TRIPI_ANIMA_QUANT_BF16) {
        anima_set_err(err_buf, err_cap, "invalid quant_mode %d", quant_mode);
        return NULL;
    }

    char st_path[1024];
    if (resolve_dit_st_path(model_path, st_path, sizeof(st_path)) != 0) {
        anima_set_err(err_buf, err_cap, "cannot locate Anima DiT safetensors under '%s'", model_path);
        return NULL;
    }

    TriPiSafetensors *st = tripi_st_open(st_path, err_buf, err_cap);
    if (!st) return NULL;

    TriPiAnimaDit *dit = (TriPiAnimaDit *)anima_alloc64(sizeof(TriPiAnimaDit));
    if (!dit) {
        tripi_st_close(st);
        anima_set_err(err_buf, err_cap, "OOM allocating TriPiAnimaDit");
        return NULL;
    }
    int big_cpus[8] = { 9, 10, 11, 5, 6, 7, 8, 0 };
    if (tripi_cpu_topo()->valid) {
        memcpy(big_cpus, tripi_cpu_topo()->workers, 7 * sizeof(int));
        big_cpus[7] = tripi_cpu_topo()->host;
    }
    dit->quant_mode = quant_mode;
    dit->pool = anima_pool_create(8, big_cpus);

    /* Optionally open Zhouyi V3 Direct-C NPU runtime (TNPU0005) */
    int use_npu = 0;
    uint64_t cpu_off[6] = {0}, cpu_sz[6] = {0};
    if (npu_cache_dir && npu_cache_dir[0]) {
        char nerr[256] = {0};
        dit->npu = tripi_npu_anima_open(npu_cache_dir, nerr, sizeof(nerr));
        if (dit->npu) {
            tripi_npu_anima_info(dit->npu, &dit->npu_info);
            use_npu = 1;
            dit->quant_mode = (dit->npu_info.fmt == TRIPI_NPU_ANIMA_FMT_Q4T)
                              ? TRIPI_ANIMA_QUANT_Q4 : TRIPI_ANIMA_QUANT_Q8;
            static const int MAT_SH[6] = { 0, 1, 1, 1, 2, 3 };
            uint64_t cur = 0;
            for (int m = 0; m < 6; m++) {
                int s = MAT_SH[m];
                int nc = dit->npu_info.n_cpu[s];
                int kd = dit->npu_info.k_dim[s];
                cpu_off[m] = cur;
                if (nc > 0) {
                    cpu_sz[m] = (dit->quant_mode == TRIPI_ANIMA_QUANT_Q4)
                                ? q4t_matrix_bytes(nc, kd)
                                : ((size_t)(nc / 4) * (size_t)(kd / 64) * 272u);
                } else {
                    cpu_sz[m] = 0;
                }
                cur = (cur + cpu_sz[m] + 63ULL) & ~63ULL;
            }
            /* Keep all 8 Cortex-A720 big cores active (async NPU worker runs on an A520 efficiency core) */
        }
    }

    /* Create owned libtripi_v4 runtime for Q8/BF16 GEMMs across all 8 Cortex-A720 big cores */
    {
        TriPiRuntimeConfig rcfg;
        memset(&rcfg, 0, sizeof(rcfg));
        rcfg.abi_version  = TRIPI_V4_ABI_VERSION;
        rcfg.struct_size  = (uint32_t)sizeof(rcfg);
        rcfg.worker_count = 8;
        for (int i = 0; i < 8; i++) rcfg.cpu_ids[i] = big_cpus[i];
        if (tripi_runtime_create(&rcfg, &dit->v4_rt) != TRIPI_OK) {
            anima_set_err(err_buf, err_cap, "failed creating TriPiRuntime for Anima DiT");
            tripi_st_close(st);
            tripi_anima_dit_close(dit);
            return NULL;
        }
    }

    /* Load global embeddings & final layer (FP32) */
    const TriPiStTensor *t_xemb = st_find_any(st, "net.x_embedder.proj.1.weight",
                                              "x_embedder.proj.1.weight", "patch_embed.proj.weight");
    const TriPiStTensor *t_tl1  = st_find_any(st, "net.t_embedder.1.linear_1.weight",
                                              "t_embedder.1.linear_1.weight", "time_embed.t_embedder.linear_1.weight");
    const TriPiStTensor *t_tl2  = st_find_any(st, "net.t_embedder.1.linear_2.weight",
                                              "t_embedder.1.linear_2.weight", "time_embed.t_embedder.linear_2.weight");
    const TriPiStTensor *t_tnrm = st_find_any(st, "net.t_embedding_norm.weight",
                                              "t_embedding_norm.weight", "time_embed.norm.weight");
    const TriPiStTensor *t_fa1  = st_find_any(st, "net.final_layer.adaln_modulation.1.weight",
                                              "final_layer.adaln_modulation.1.weight", "norm_out.linear_1.weight");
    const TriPiStTensor *t_fa2  = st_find_any(st, "net.final_layer.adaln_modulation.2.weight",
                                              "final_layer.adaln_modulation.2.weight", "norm_out.linear_2.weight");
    const TriPiStTensor *t_flin = st_find_any(st, "net.final_layer.linear.weight",
                                              "final_layer.linear.weight", "proj_out.weight");
    if (!t_xemb || !t_tl1 || !t_tl2 || !t_tnrm || !t_fa1 || !t_fa2 || !t_flin) {
        anima_set_err(err_buf, err_cap, "missing required Anima DiT root tensors in '%s'", st_path);
        tripi_st_close(st);
        tripi_anima_dit_close(dit);
        return NULL;
    }

    dit->x_emb_w        = tripi_st_alloc_f32(t_xemb);
    dit->t_lin1_w       = tripi_st_alloc_f32(t_tl1);
    dit->t_lin2_w       = tripi_st_alloc_f32(t_tl2);
    dit->t_norm_w       = tripi_st_alloc_f32(t_tnrm);
    dit->final_adaln_w1 = tripi_st_alloc_f32(t_fa1);
    dit->final_adaln_w2 = tripi_st_alloc_f32(t_fa2);
    dit->final_lin_w    = tripi_st_alloc_f32(t_flin);
    if (!dit->x_emb_w || !dit->t_lin1_w || !dit->t_lin2_w || !dit->t_norm_w ||
        !dit->final_adaln_w1 || !dit->final_adaln_w2 || !dit->final_lin_w) {
        anima_set_err(err_buf, err_cap, "OOM loading Anima DiT root tensors");
        tripi_st_close(st);
        tripi_anima_dit_close(dit);
        return NULL;
    }

    /* Load all 40 transformer blocks in parallel across worker pool */
    AnimaBlockLoadCtx lctx;
    memset(&lctx, 0, sizeof(lctx));
    lctx.dit           = dit;
    lctx.st            = st;
    lctx.npu_cache_dir = npu_cache_dir;
    lctx.use_npu       = use_npu;
    lctx.quant_mode    = quant_mode;
    lctx.ca_kv_qmode   = (quant_mode == TRIPI_ANIMA_QUANT_BF16) ? TRIPI_ANIMA_QUANT_BF16 : TRIPI_ANIMA_QUANT_Q8;
    memcpy(lctx.cpu_off, cpu_off, sizeof(cpu_off));
    memcpy(lctx.cpu_sz,  cpu_sz,  sizeof(cpu_sz));
    lctx.failed_layer  = -1;

    anima_pool_run(dit->pool, anima_block_load_task, &lctx);
    if (lctx.failed_layer >= 0) {
        anima_set_err(err_buf, err_cap, "failed loading Anima DiT block %d", lctx.failed_layer);
        tripi_st_close(st);
        tripi_anima_dit_close(dit);
        return NULL;
    }
    for (int l = 0; l < ANIMA_NL; l++) {
        AnimaBlock *b = &dit->blocks[l];
        dit->weight_bytes += b->sa_qkv.nbytes + b->sa_out.nbytes + b->ca_q.nbytes +
                             b->ca_k.nbytes + b->ca_v.nbytes + b->ca_out.nbytes +
                             b->mlp_w1.nbytes + b->mlp_w2.nbytes;
    }

    tripi_st_close(st);

    /* Optionally initialize Mali-G720 GPU Vulkan FP16 Flash-Attention */
    if (spv_dir && spv_dir[0]) {
        TriPiCixOps cix;
        if (tripi_bind_cix_ops(NULL, &cix, NULL, 0) == 0 &&
            cix.gpu_anima_attn_init && cix.gpu_anima_attn_run &&
            cix.gpu_anima_attn_submit && cix.gpu_anima_attn_wait && cix.gpu_anima_attn_free) {
            dit->gpu_attn.dl      = cix.dl;
            dit->gpu_attn.init    = cix.gpu_anima_attn_init;
            dit->gpu_attn.run     = cix.gpu_anima_attn_run;
            dit->gpu_attn.submit  = cix.gpu_anima_attn_submit;
            dit->gpu_attn.wait    = cix.gpu_anima_attn_wait;
            dit->gpu_attn.free_fn = cix.gpu_anima_attn_free;
            if (dit->gpu_attn.init(spv_dir, ANIMA_NH, ANIMA_HD, 4096) == 0) {
                dit->gpu_attn.ready = 1;
                /* 8x Cortex-A720 head-major FP16-KV Flash-Attention beats PanVK Mali-G720 at 512x512
                 * (5.73s vs 7.79s); keep GPU self-attention opt-in via TRIPI_ANIMA_GPU_ATTN=1 or API. */
                const char *ga = getenv("TRIPI_ANIMA_GPU_ATTN");
                dit->gpu_attn.enabled = (ga && atoi(ga) > 0) ? 1 : 0;
            }
        }
    }

    return dit;
}

void tripi_anima_dit_close(TriPiAnimaDit *dit) {
    if (!dit) return;
    if (dit->npu) {
        tripi_npu_anima_close(dit->npu);
        dit->npu = NULL;
    }
    if (dit->gpu_attn.ready && dit->gpu_attn.free_fn) {
        dit->gpu_attn.free_fn();
    }
    anima_pool_destroy(dit->pool);
    if (dit->v4_rt) {
        tripi_runtime_destroy(dit->v4_rt);
        dit->v4_rt = NULL;
    }
    free(dit->x_emb_w); free(dit->t_lin1_w); free(dit->t_lin2_w); free(dit->t_norm_w);
    free(dit->final_adaln_w1); free(dit->final_adaln_w2); free(dit->final_lin_w);
    for (int l = 0; l < ANIMA_NL; l++) {
        AnimaBlock *b = &dit->blocks[l];
        free(b->adaln_sa_w1); free(b->adaln_sa_w2);
        free(b->adaln_ca_w1); free(b->adaln_ca_w2);
        free(b->adaln_ff_w1); free(b->adaln_ff_w2);
        free(b->sa_q_norm);   free(b->sa_k_norm);
        free(b->ca_q_norm);   free(b->ca_k_norm);
        anima_linear_free(&b->sa_qkv);
        anima_linear_free(&b->sa_out);
        anima_linear_free(&b->ca_q);
        anima_linear_free(&b->ca_k);
        anima_linear_free(&b->ca_v);
        anima_linear_free(&b->ca_out);
        anima_linear_free(&b->mlp_w1);
        anima_linear_free(&b->mlp_w2);
    }
    free(dit->buf_x);    free(dit->buf_norm); free(dit->buf_qkv);
    free(dit->buf_q);    free(dit->buf_k);    free(dit->buf_v);
    free(dit->buf_attn); free(dit->buf_ff);
    free(dit->buf_xq);   free(dit->buf_xs); free(dit->buf_xsum); free(dit->buf_cpu_tmp);
    free(dit->buf_k_hm); free(dit->buf_v_hm);
    free(dit);
}

int tripi_anima_dit_set_gpu_attn(TriPiAnimaDit *dit, int enable) {
    if (!dit || !dit->gpu_attn.ready) return -1;
    dit->gpu_attn.enabled = enable ? 1 : 0;
    return 0;
}

uint64_t tripi_anima_dit_weight_bytes(const TriPiAnimaDit *dit) {
    return dit ? dit->weight_bytes : 0;
}

/* ============================================================================
 * Core 40-Layer Forward Pass (shared by single-step forward & denoise loop)
 * ============================================================================ */
static int anima_dit_step_internal(
    TriPiAnimaDit           *dit,
    const float             *latent_in,  /* [B, 16, lat_h, lat_w] */
    int                      B,
    int                      lat_h,
    int                      lat_w,
    float                    sigma,
    const AnimaCrossKvCache *kv_cache,
    const float             *rope_cos,
    const float             *rope_sin,
    float                   *vel_out,    /* [B, 16, lat_h, lat_w] */
    float                    teacache_thresh,
    int                      allow_teacache,
    float                   *tc_prev_mod,
    float                   *tc_prev_res,
    float                   *tc_accum,
    int                     *tc_has_prev,
    TriPiAnimaDitStats      *stats
) {
    const int h_p = lat_h / 2;
    const int w_p = lat_w / 2;
    const int M = h_p * w_p;
    const int tot_tok = B * M;

    if (anima_ensure_scratch(dit, tot_tok) != 0) return -1;

    /* 1. Patchify [B, 16, lat_h, lat_w] + 1 zero channel -> [B*M, 68] -> x_embedder [B*M, 2048] */
    float *patches = (float *)anima_alloc64((size_t)tot_tok * 68u * sizeof(float));
    if (!patches) return -1;
    const size_t lat_plane = (size_t)lat_h * (size_t)lat_w;
    const size_t lat_b_stride = 16u * lat_plane;
    for (int b = 0; b < B; b++) {
        const float *lb = latent_in + (size_t)b * lat_b_stride;
        for (int py = 0; py < h_p; py++) {
            for (int px = 0; px < w_p; px++) {
                float *dst = patches + ((size_t)b * (size_t)M + (size_t)py * (size_t)w_p + (size_t)px) * 68u;
                for (int c = 0; c < 16; c++) {
                    const float *cp = lb + (size_t)c * lat_plane;
                    dst[c * 4 + 0] = cp[(size_t)(2 * py + 0) * (size_t)lat_w + (size_t)(2 * px + 0)];
                    dst[c * 4 + 1] = cp[(size_t)(2 * py + 0) * (size_t)lat_w + (size_t)(2 * px + 1)];
                    dst[c * 4 + 2] = cp[(size_t)(2 * py + 1) * (size_t)lat_w + (size_t)(2 * px + 0)];
                    dst[c * 4 + 3] = cp[(size_t)(2 * py + 1) * (size_t)lat_w + (size_t)(2 * px + 1)];
                }
                /* Channel 16 is zero padding mask */
                dst[64] = dst[65] = dst[66] = dst[67] = 0.0f;
            }
        }
    }
    anima_matmul_f32(dit->x_emb_w, ANIMA_H, 68, tot_tok, patches, dit->buf_x);
    free(patches);

    /* 2. Timestep embedding */
    float t_proj[ANIMA_H], t_mid[ANIMA_H], temb[3 * ANIMA_H], emb_t[ANIMA_H];
    anima_timestep_embed(sigma, t_proj);
    anima_matvec_f32(dit->t_lin1_w, ANIMA_H, ANIMA_H, t_proj, t_mid);
    for (int i = 0; i < ANIMA_H; i++) t_mid[i] = t_mid[i] / (1.0f + expf(-t_mid[i]));
    anima_matvec_f32(dit->t_lin2_w, 3 * ANIMA_H, ANIMA_H, t_mid, temb);
    anima_rmsnorm_vec(t_proj, dit->t_norm_w, ANIMA_H, 1e-6f, emb_t);

    /* 3. Optional TeaCache check on block 0 modulated input */
    int skip_blocks = 0;
    float *x_in_copy = NULL;
    if (teacache_thresh > 0.0f && tc_prev_mod && tc_prev_res && tc_accum && tc_has_prev) {
        float mod0[3 * ANIMA_H];
        anima_adaln_mod(emb_t, temb, dit->blocks[0].adaln_sa_w1, dit->blocks[0].adaln_sa_w2, 3 * ANIMA_H, mod0);
        AdaLnNormCtx nc0 = { dit->buf_x, mod0, mod0 + ANIMA_H, dit->buf_norm, M };
        anima_pool_run(dit->pool, adaln_norm_task, &nc0);

        if (allow_teacache && *tc_has_prev) {
            double num = 0.0, den = 0.0;
            size_t ne = (size_t)M * ANIMA_H;
            for (size_t i = 0; i < ne; i++) {
                num += fabs((double)dit->buf_norm[i] - (double)tc_prev_mod[i]);
                den += fabs((double)tc_prev_mod[i]);
            }
            float rel = (float)(num / (den + 1e-6));
            *tc_accum += rel;
            if (*tc_accum < teacache_thresh) {
                skip_blocks = 1;
            } else {
                *tc_accum = 0.0f;
            }
        } else {
            *tc_accum = 0.0f;
        }
        memcpy(tc_prev_mod, dit->buf_norm, (size_t)M * ANIMA_H * sizeof(float));
        if (!skip_blocks) {
            x_in_copy = (float *)malloc((size_t)tot_tok * ANIMA_H * sizeof(float));
            if (x_in_copy) memcpy(x_in_copy, dit->buf_x, (size_t)tot_tok * ANIMA_H * sizeof(float));
        }
    }

    const float attn_scale = 1.0f / sqrtf((float)ANIMA_HD);

    if (skip_blocks) {
        size_t ne = (size_t)tot_tok * ANIMA_H;
        for (size_t i = 0; i < ne; i++) dit->buf_x[i] += tc_prev_res[i];
        if (stats) stats->teacache_skips++;
    } else {
        /* 4. 40 CosmosTransformerBlock layers */
        for (int l = 0; l < ANIMA_NL; l++) {
            const AnimaBlock *blk = &dit->blocks[l];
            float mod[3 * ANIMA_H];

            /* --- 4a. Self-Attention --- */
            anima_adaln_mod(emb_t, temb, blk->adaln_sa_w1, blk->adaln_sa_w2, 3 * ANIMA_H, mod);
            AdaLnNormCtx nc1 = { dit->buf_x, mod, mod + ANIMA_H, dit->buf_norm, tot_tok };
            anima_pool_run(dit->pool, adaln_norm_task, &nc1);

            double tg0 = anima_now_ms();
            if (anima_run_linear_npu(dit, l, TRIPI_ANIMA_MAT_QKV, &blk->sa_qkv, tot_tok, dit->buf_norm, dit->buf_qkv, stats) != 0) {
                free(x_in_copy);
                return -1;
            }
            if (stats) stats->gemm_ms += anima_now_ms() - tg0;

            QkvPrepCtx qp = {
                dit->buf_qkv, blk->sa_q_norm, blk->sa_k_norm, rope_cos, rope_sin,
                dit->buf_q, dit->buf_k, dit->buf_v, B, M
            };
            anima_pool_run(dit->pool, qkv_prep_task, &qp);

            double ta0 = anima_now_ms();
            for (int b = 0; b < B; b++) {
                const float *qb = dit->buf_q + (size_t)b * (size_t)M * ANIMA_H;
                const float *kb = dit->buf_k + (size_t)b * (size_t)M * ANIMA_H;
                const float *vb = dit->buf_v + (size_t)b * (size_t)M * ANIMA_H;
                float       *ob = dit->buf_attn + (size_t)b * (size_t)M * ANIMA_H;
                /* Cooperative Mali-G720 GPU + Cortex-A720 CPU head-split:
                 * GPU runs gpu_heads asynchronously (default 4, override TRIPI_ANIMA_GPU_HEADS)
                 * while A720 runs the remaining heads in parallel. */
                int gpu_heads = 0;
                int req_gh = 4;
                const char *gh_env = getenv("TRIPI_ANIMA_GPU_HEADS");
                if (gh_env && gh_env[0]) {
                    req_gh = atoi(gh_env);
                    if (req_gh < 1) req_gh = 1;
                    if (req_gh > ANIMA_NH) req_gh = ANIMA_NH;
                }
                uint32_t gpu_first_head = (uint32_t)(ANIMA_NH - req_gh);
                if (dit->gpu_attn.ready && dit->gpu_attn.enabled && M >= 256 && M <= 2048) {
                    if (dit->gpu_attn.submit(qb, kb, vb, (uint32_t)M, gpu_first_head, (uint32_t)req_gh, attn_scale) == 0) {
                        gpu_heads = req_gh;
                    } else {
                        dit->gpu_attn.enabled = 0;
                    }
                }
                KvTransposeCtx tc = { kb, vb, dit->buf_k_hm, dit->buf_v_hm, M };
                anima_pool_run(dit->pool, kv_transpose_hm_task, &tc);
                if (ANIMA_NH - gpu_heads > 0) {
                    FlashAttnHmCtx fa = { qb, dit->buf_k_hm, dit->buf_v_hm, ob, M, M, 0, ANIMA_NH - gpu_heads, attn_scale };
                    anima_pool_run(dit->pool, flash_attn_hm4_task, &fa);
                }
                if (gpu_heads > 0) {
                    if (dit->gpu_attn.wait(ob, (uint32_t)M, gpu_first_head, (uint32_t)gpu_heads) == 0) {
                        if (stats) stats->gpu_attn_dispatches++;
                    } else {
                        dit->gpu_attn.enabled = 0;
                        FlashAttnHmCtx fa_fb = { qb, dit->buf_k_hm, dit->buf_v_hm, ob, M, M, (int)gpu_first_head, gpu_heads, attn_scale };
                        anima_pool_run(dit->pool, flash_attn_hm4_task, &fa_fb);
                    }
                }
            }
            if (stats) stats->self_attn_ms += anima_now_ms() - ta0;

            tg0 = anima_now_ms();
            if (anima_run_linear_npu(dit, l, TRIPI_ANIMA_MAT_SAO, &blk->sa_out, tot_tok, dit->buf_attn, dit->buf_norm, stats) != 0) {
                free(x_in_copy);
                return -1;
            }
            if (stats) stats->gemm_ms += anima_now_ms() - tg0;

            GateResCtx gr1 = { dit->buf_x, dit->buf_norm, mod + 2 * ANIMA_H, tot_tok };
            anima_pool_run(dit->pool, gate_res_task, &gr1);

            /* --- 4b. Cross-Attention --- */
            anima_adaln_mod(emb_t, temb, blk->adaln_ca_w1, blk->adaln_ca_w2, 3 * ANIMA_H, mod);
            AdaLnNormCtx nc2 = { dit->buf_x, mod, mod + ANIMA_H, dit->buf_norm, tot_tok };
            anima_pool_run(dit->pool, adaln_norm_task, &nc2);

            tg0 = anima_now_ms();
            if (anima_run_linear_npu(dit, l, TRIPI_ANIMA_MAT_CAQ, &blk->ca_q, tot_tok, dit->buf_norm, dit->buf_q, stats) != 0) {
                free(x_in_copy);
                return -1;
            }
            if (stats) stats->gemm_ms += anima_now_ms() - tg0;

            /* Per-head RMSNorm on cross-attn Q */
            for (int t = 0; t < tot_tok; t++) {
                float *qt = dit->buf_q + (size_t)t * ANIMA_H;
                for (int h = 0; h < ANIMA_NH; h++) {
                    anima_rmsnorm_vec(qt + h * ANIMA_HD, blk->ca_q_norm, ANIMA_HD, 1e-6f, qt + h * ANIMA_HD);
                }
            }

            double tc0 = anima_now_ms();
            for (int b = 0; b < B; b++) {
                float *ob = dit->buf_attn + (size_t)b * (size_t)M * ANIMA_H;
                if (kv_cache->b_is_zero[b]) {
                    memset(ob, 0, (size_t)M * ANIMA_H * sizeof(float));
                } else {
                    const float *qb = dit->buf_q + (size_t)b * (size_t)M * ANIMA_H;
                    FlashAttnHmCtx fa = {
                        qb, kv_cache->k_cache[l][b], kv_cache->v_cache[l][b],
                        ob, M, kv_cache->ctx_len, 0, ANIMA_NH, attn_scale
                    };
                    anima_pool_run(dit->pool, flash_attn_hm4_task, &fa);
                }
            }
            if (stats) stats->cross_attn_ms += anima_now_ms() - tc0;

            tg0 = anima_now_ms();
            if (anima_run_linear_npu(dit, l, TRIPI_ANIMA_MAT_CAO, &blk->ca_out, tot_tok, dit->buf_attn, dit->buf_norm, stats) != 0) {
                free(x_in_copy);
                return -1;
            }
            if (stats) stats->gemm_ms += anima_now_ms() - tg0;

            GateResCtx gr2 = { dit->buf_x, dit->buf_norm, mod + 2 * ANIMA_H, tot_tok };
            anima_pool_run(dit->pool, gate_res_task, &gr2);

            /* --- 4c. MLP (2048 -> 8192 -> 2048, exact GELU) --- */
            anima_adaln_mod(emb_t, temb, blk->adaln_ff_w1, blk->adaln_ff_w2, 3 * ANIMA_H, mod);
            AdaLnNormCtx nc3 = { dit->buf_x, mod, mod + ANIMA_H, dit->buf_norm, tot_tok };
            anima_pool_run(dit->pool, adaln_norm_task, &nc3);

            tg0 = anima_now_ms();
            if (anima_run_linear_npu(dit, l, TRIPI_ANIMA_MAT_MLP1, &blk->mlp_w1, tot_tok, dit->buf_norm, dit->buf_ff, stats) != 0) {
                free(x_in_copy);
                return -1;
            }
            GeluCtx gc = { dit->buf_ff, (size_t)tot_tok * ANIMA_FF };
            anima_pool_run(dit->pool, gelu_exact_task, &gc);
            if (anima_run_linear_npu(dit, l, TRIPI_ANIMA_MAT_MLP2, &blk->mlp_w2, tot_tok, dit->buf_ff, dit->buf_norm, stats) != 0) {
                free(x_in_copy);
                return -1;
            }
            if (stats) stats->gemm_ms += anima_now_ms() - tg0;

            GateResCtx gr3 = { dit->buf_x, dit->buf_norm, mod + 2 * ANIMA_H, tot_tok };
            anima_pool_run(dit->pool, gate_res_task, &gr3);
        }

        if (x_in_copy && tc_prev_res && tc_has_prev) {
            size_t ne = (size_t)tot_tok * ANIMA_H;
            for (size_t i = 0; i < ne; i++) tc_prev_res[i] = dit->buf_x[i] - x_in_copy[i];
            *tc_has_prev = 1;
            free(x_in_copy);
        }
    }

    /* 5. Final layer AdaLN + linear [64, 2048] + exact Cosmos unpatchify */
    float fmod[2 * ANIMA_H];
    anima_adaln_mod(emb_t, temb, dit->final_adaln_w1, dit->final_adaln_w2, 2 * ANIMA_H, fmod);
    AdaLnNormCtx ncf = { dit->buf_x, fmod, fmod + ANIMA_H, dit->buf_norm, tot_tok };
    anima_pool_run(dit->pool, adaln_norm_task, &ncf);

    float *proj_out = (float *)anima_alloc64((size_t)tot_tok * 64u * sizeof(float));
    if (!proj_out) return -1;
    anima_matmul_f32(dit->final_lin_w, 64, ANIMA_H, tot_tok, dit->buf_norm, proj_out);

    /* Exact Cosmos unpatchify permutation (0, 7, 1, 6, 2, 4, 3, 5):
     * proj_out[t, ((dy * 2 + dx) * 16 + c)] -> vel_out[b, c, 2*py+dy, 2*px+dx] */
    for (int b = 0; b < B; b++) {
        float *ob = vel_out + (size_t)b * lat_b_stride;
        for (int py = 0; py < h_p; py++) {
            for (int px = 0; px < w_p; px++) {
                const float *src = proj_out + ((size_t)b * (size_t)M + (size_t)py * (size_t)w_p + (size_t)px) * 64u;
                for (int dy = 0; dy < 2; dy++) {
                    for (int dx = 0; dx < 2; dx++) {
                        const float *sp = src + (dy * 2 + dx) * 16;
                        size_t off = (size_t)(2 * py + dy) * (size_t)lat_w + (size_t)(2 * px + dx);
                        for (int c = 0; c < 16; c++) {
                            ob[(size_t)c * lat_plane + off] = sp[c];
                        }
                    }
                }
            }
        }
    }
    free(proj_out);
    return 0;
}

/* ============================================================================
 * Public Single-Step Forward & Full Denoising Loop
 * ============================================================================ */
int tripi_anima_dit_forward(
    TriPiAnimaDit *dit,
    const float   *latent_in,
    int            batch_size,
    int            lat_h,
    int            lat_w,
    float          sigma,
    const float   *ctx_embeds,
    int            ctx_len,
    float         *vel_out
) {
    if (!dit || !latent_in || !vel_out || batch_size < 1 || batch_size > 2 ||
        lat_h <= 0 || lat_w <= 0 || (lat_h & 1) || (lat_w & 1) || ctx_len <= 0) {
        return -1;
    }
    const int M = (lat_h / 2) * (lat_w / 2);
    float *rc = (float *)anima_alloc64((size_t)M * ANIMA_HD * sizeof(float));
    float *rs = (float *)anima_alloc64((size_t)M * ANIMA_HD * sizeof(float));
    if (!rc || !rs) { free(rc); free(rs); return -1; }
    tripi_anima_cosmos_rope(1, lat_h / 2, lat_w / 2, rc, rs);

    AnimaCrossKvCache kv;
    const float *c0 = ctx_embeds;
    const float *c1 = (batch_size > 1 && ctx_embeds) ? (ctx_embeds + (size_t)ctx_len * ANIMA_TX) : NULL;
    if (anima_cross_kv_build(dit, c0, c1, batch_size, ctx_len, &kv) != 0) {
        free(rc); free(rs);
        return -1;
    }

    int ret = anima_dit_step_internal(dit, latent_in, batch_size, lat_h, lat_w, sigma,
                                      &kv, rc, rs, vel_out, 0.0f, 0, NULL, NULL, NULL, NULL, NULL);
    anima_cross_kv_free(&kv);
    free(rc); free(rs);
    return ret;
}

void tripi_anima_flow_sigmas(int steps, float shift, float *sigmas_out) {
    if (!sigmas_out || steps <= 0) return;
    /* Match FlowMatchEulerDiscreteScheduler.set_timesteps(steps, shift=3.0) */
    const double t_max = 1000.0;
    const double s_min_init = 1.0 / 1000.0;
    const double sigma_min = (double)shift * s_min_init / (1.0 + ((double)shift - 1.0) * s_min_init);
    const double t_min = sigma_min * t_max;
    for (int i = 0; i < steps; i++) {
        double frac = (steps > 1) ? ((double)i / (double)(steps - 1)) : 0.0;
        double t = t_max + frac * (t_min - t_max);
        double s = t / t_max;
        s = (double)shift * s / (1.0 + ((double)shift - 1.0) * s);
        sigmas_out[i] = (float)s;
    }
    sigmas_out[steps] = 0.0f;
}

/* SplitMix64 + Box-Muller deterministic N(0,1) */
static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

void tripi_anima_randn(uint64_t seed, float *out, size_t n) {
    uint64_t st = seed;
    size_t i = 0;
    while (i < n) {
        double u1 = ((double)(splitmix64_next(&st) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        double u2 = ((double)(splitmix64_next(&st) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        double r = sqrt(-2.0 * log(u1));
        double theta = 6.28318530717958647692 * u2;
        out[i++] = (float)(r * cos(theta));
        if (i < n) out[i++] = (float)(r * sin(theta));
    }
}

int tripi_anima_dit_strength_start_step(int steps, float strength) {
    if (steps <= 1) return 0;
    if (strength <= 0.0f || strength >= 1.0f) return 0;
    int active = (int)floor((double)steps * (double)strength);
    if (active < 1) active = 1;
    if (active > steps) active = steps;
    return steps - active;
}

void tripi_anima_dit_blend_masked_latent(
    const float *z_orig,
    const float *eps,
    float        sigma_next,
    const float *latent_mask,
    int          lat_h,
    int          lat_w,
    float       *latents_io
) {
    if (!z_orig || !eps || !latent_mask || !latents_io || lat_h <= 0 || lat_w <= 0) return;
    const size_t lhw = (size_t)lat_h * (size_t)lat_w;
    const float one_minus_s = 1.0f - sigma_next;
    for (int c = 0; c < 16; c++) {
        const float *zo_c  = z_orig     + (size_t)c * lhw;
        const float *eps_c = eps        + (size_t)c * lhw;
        float       *io_c  = latents_io + (size_t)c * lhw;
        for (size_t p = 0; p < lhw; p++) {
            float m = latent_mask[p];
            if (m <= 0.0f) {
                io_c[p] = (sigma_next <= 0.0f) ? zo_c[p] : (one_minus_s * zo_c[p] + sigma_next * eps_c[p]);
            } else if (m < 1.0f) {
                float z_orig_t = (sigma_next <= 0.0f) ? zo_c[p] : (one_minus_s * zo_c[p] + sigma_next * eps_c[p]);
                io_c[p] = (1.0f - m) * z_orig_t + m * io_c[p];
            }
        }
    }
}

int tripi_anima_dit_denoise_ex(
    TriPiAnimaDit             *dit,
    const TriPiAnimaDitParams *params,
    const float               *cond_embeds,
    const float               *uncond_embeds,
    int                        ctx_len,
    float                     *latents_io,
    TriPiAnimaDitStats        *stats_out
) {
    if (!dit || !params || !cond_embeds || !latents_io || ctx_len <= 0) return -1;
    if (params->latent_mask && !params->init_latents) return -1;
    int W = params->width  > 0 ? params->width  : 512;
    int H = params->height > 0 ? params->height : 512;
    if ((W % 16) != 0 || (H % 16) != 0) return -1;
    int steps = params->steps > 0 ? params->steps : 28;
    float cfg = params->cfg_scale;
    float shift = params->shift > 0.0f ? params->shift : 3.0f;
    int do_cfg = (cfg > 1.0f) ? 1 : 0;
    int B = do_cfg ? 2 : 1;

    bool is_img2img = (params->init_latents != NULL);
    float strength = 1.0f;
    if (is_img2img) {
        strength = (params->strength > 0.0f) ? params->strength : 1.0f;
        if (!isfinite(strength) || strength > 1.0f) return -1;
    }

    const int lat_h = H / 8;
    const int lat_w = W / 8;
    const int M = (lat_h / 2) * (lat_w / 2);
    const size_t lat_elems = (size_t)16 * (size_t)lat_h * (size_t)lat_w;

    TriPiAnimaDitStats st;
    memset(&st, 0, sizeof(st));
    st.quant_mode = dit->quant_mode;
    st.weight_bytes = dit->weight_bytes;
    st.using_npu = dit->npu ? 1 : 0;
    st.npu_wbuf_bytes = dit->npu ? dit->npu_info.wbuf_bytes : 0;
    st.using_gpu_attn = (dit->gpu_attn.ready && dit->gpu_attn.enabled) ? 1 : 0;

    float *sigmas = (float *)malloc((size_t)(steps + 1) * sizeof(float));
    float *rc = (float *)anima_alloc64((size_t)M * ANIMA_HD * sizeof(float));
    float *rs = (float *)anima_alloc64((size_t)M * ANIMA_HD * sizeof(float));
    float *lat_batched = (float *)anima_alloc64((size_t)B * lat_elems * sizeof(float));
    float *vel_batched = (float *)anima_alloc64((size_t)B * lat_elems * sizeof(float));
    float *eps_img2img = is_img2img ? (float *)anima_alloc64(lat_elems * sizeof(float)) : NULL;
    float *x0_prev = (params->sampler == TRIPI_ANIMA_SAMPLER_DPMPP2M)
                     ? (float *)anima_alloc64(lat_elems * sizeof(float)) : NULL;
    float *tc_prev_mod = (params->teacache_thresh > 0.0f)
                         ? (float *)anima_alloc64((size_t)M * ANIMA_H * sizeof(float)) : NULL;
    float *tc_prev_res = (params->teacache_thresh > 0.0f)
                         ? (float *)anima_alloc64((size_t)B * (size_t)M * ANIMA_H * sizeof(float)) : NULL;

    if (!sigmas || !rc || !rs || !lat_batched || !vel_batched ||
        (is_img2img && !eps_img2img) ||
        (params->sampler == TRIPI_ANIMA_SAMPLER_DPMPP2M && !x0_prev) ||
        (params->teacache_thresh > 0.0f && (!tc_prev_mod || !tc_prev_res))) {
        free(sigmas); free(rc); free(rs); free(lat_batched); free(vel_batched);
        free(eps_img2img); free(x0_prev); free(tc_prev_mod); free(tc_prev_res);
        return -1;
    }

    tripi_anima_flow_sigmas(steps, shift, sigmas);
    tripi_anima_cosmos_rope(1, lat_h / 2, lat_w / 2, rc, rs);

    int start_idx = 0;
    if (is_img2img) {
        start_idx = tripi_anima_dit_strength_start_step(steps, strength);
        if (params->init_noise) {
            tripi_anima_randn(params->seed, eps_img2img, lat_elems);
        } else {
            memcpy(eps_img2img, latents_io, lat_elems * sizeof(float));
        }
        float sigma_start = sigmas[start_idx];
        float one_minus_s = 1.0f - sigma_start;
        for (size_t k = 0; k < lat_elems; k++) {
            latents_io[k] = (sigma_start >= 1.0f)
                            ? eps_img2img[k]
                            : (one_minus_s * params->init_latents[k] + sigma_start * eps_img2img[k]);
        }
    } else if (params->init_noise) {
        tripi_anima_randn(params->seed, latents_io, lat_elems);
    }

    double tkv0 = anima_now_ms();
    AnimaCrossKvCache kv;
    if (anima_cross_kv_build(dit, cond_embeds, do_cfg ? uncond_embeds : NULL, B, ctx_len, &kv) != 0) {
        free(sigmas); free(rc); free(rs); free(lat_batched); free(vel_batched);
        free(eps_img2img); free(x0_prev); free(tc_prev_mod); free(tc_prev_res);
        return -1;
    }
    st.kv_cache_ms = anima_now_ms() - tkv0;

    float tc_accum = 0.0f;
    int tc_has_prev = 0;
    float sigma_prev = 0.0f;
    const int active_steps = steps - start_idx;
    double td0 = anima_now_ms();

    for (int i = start_idx; i < steps; i++) {
        double ts0 = anima_now_ms();
        float sigma = sigmas[i];
        float sigma_next = sigmas[i + 1];

        memcpy(lat_batched, latents_io, lat_elems * sizeof(float));
        if (do_cfg) memcpy(lat_batched + lat_elems, latents_io, lat_elems * sizeof(float));

        int allow_tc = (i > start_idx && i < steps - 1) ? 1 : 0;
        if (anima_dit_step_internal(dit, lat_batched, B, lat_h, lat_w, sigma, &kv, rc, rs,
                                    vel_batched, params->teacache_thresh, allow_tc,
                                    tc_prev_mod, tc_prev_res, &tc_accum, &tc_has_prev, &st) != 0) {
            if (stats_out) *stats_out = st;
            anima_cross_kv_free(&kv);
            free(sigmas); free(rc); free(rs); free(lat_batched); free(vel_batched);
            free(eps_img2img); free(x0_prev); free(tc_prev_mod); free(tc_prev_res);
            return -1;
        }

        /* Apply CFG on velocity: v = v_uncond + cfg * (v_cond - v_uncond) */
        const float *v_cond = vel_batched;
        const float *v_unc  = do_cfg ? (vel_batched + lat_elems) : vel_batched;

        if (params->sampler == TRIPI_ANIMA_SAMPLER_DPMPP2M && i > start_idx && sigma_next > 1e-6f && sigma < 1.0f - 1e-6f) {
            double lam_prev = log((1.0 - (double)sigma_prev) / (double)sigma_prev);
            double lam_curr = log((1.0 - (double)sigma) / (double)sigma);
            double lam_next = log((1.0 - (double)sigma_next) / (double)sigma_next);
            double h = lam_next - lam_curr;
            double h_prev = lam_curr - lam_prev;
            double r = (fabs(h) > 1e-9) ? (h_prev / h) : 1.0;
            float w_curr = (float)(1.0 + 0.5 / r);
            float w_prev = (float)(0.5 / r);
            float c_x = sigma_next / sigma;
            float c_d = 1.0f - c_x;

            for (size_t k = 0; k < lat_elems; k++) {
                float v = do_cfg ? (v_unc[k] + cfg * (v_cond[k] - v_unc[k])) : v_cond[k];
                float x0 = latents_io[k] - sigma * v;
                float d = w_curr * x0 - w_prev * x0_prev[k];
                latents_io[k] = c_x * latents_io[k] + c_d * d;
                x0_prev[k] = x0;
            }
        } else {
            float dt = sigma_next - sigma;
            for (size_t k = 0; k < lat_elems; k++) {
                float v = do_cfg ? (v_unc[k] + cfg * (v_cond[k] - v_unc[k])) : v_cond[k];
                if (x0_prev) x0_prev[k] = latents_io[k] - sigma * v;
                latents_io[k] += dt * v;
            }
        }

        /* Per-step masked latent blending: preserve unmasked regions cleanly */
        if (is_img2img && params->latent_mask) {
            tripi_anima_dit_blend_masked_latent(params->init_latents, eps_img2img,
                                                sigma_next, params->latent_mask,
                                                lat_h, lat_w, latents_io);
        }

        sigma_prev = sigma;
        st.steps_run++;

        double step_ms = anima_now_ms() - ts0;
        if (params->progress_cb) {
            params->progress_cb(i - start_idx + 1, active_steps, step_ms, params->progress_user);
        }
    }

    st.denoise_total_ms = anima_now_ms() - td0;
    st.step_avg_ms = (st.steps_run > 0) ? (st.denoise_total_ms / (double)st.steps_run) : 0.0;

    if (stats_out) *stats_out = st;

    anima_cross_kv_free(&kv);
    free(sigmas); free(rc); free(rs); free(lat_batched); free(vel_batched);
    free(eps_img2img); free(x0_prev); free(tc_prev_mod); free(tc_prev_res);
    return 0;
}

/* ============================================================================
 * High-Level Pipeline Contract (csrc/tripi_anima.h)
 * ============================================================================ */
static size_t anima_peak_rss_bytes(void) {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0 && ru.ru_maxrss > 0) {
        return (size_t)ru.ru_maxrss * 1024u;
    }
    return 0;
}

static int anima_find_spv_dir(char *out, size_t cap) {
    struct stat sb;
    char cand[1152];
    char exe[1024];
    if (tripi_exe_dir(exe, sizeof(exe)) == 0) {
        snprintf(cand, sizeof(cand), "%.960s/valhall_anima_attn.spv", exe);
        if (stat(cand, &sb) == 0) { snprintf(out, cap, "%.960s", exe); return 0; }
        snprintf(cand, sizeof(cand), "%.960s/../share/tripi/valhall_anima_attn.spv", exe);
        if (stat(cand, &sb) == 0) { snprintf(out, cap, "%.960s/../share/tripi", exe); return 0; }
    }
    if (stat("build/valhall_anima_attn.spv", &sb) == 0) {
        snprintf(out, cap, "build");
        return 0;
    }
    return -1;
}

TriPiAnimaDit *tripi_anima_dit_load(
    const char *model_dir,
    const TriPiAnimaGenConfig *cfg,
    char *err,
    size_t err_cap
) {
    TriPiAnimaGenConfig def;
    if (!cfg) { tripi_anima_config_default(&def); cfg = &def; }
    const char *dit_path = (cfg->dit_path && cfg->dit_path[0]) ? cfg->dit_path : model_dir;

    char npu_dir_buf[1024] = {0};
    const char *npu_dir = NULL;
    if (cfg->use_npu && cfg->quant != TRIPI_ANIMA_QUANT_BF16) {
        if (cfg->npu_pack_dir && cfg->npu_pack_dir[0]) {
            npu_dir = cfg->npu_pack_dir;
        } else if (model_dir && model_dir[0]) {
            struct stat sb;
            snprintf(npu_dir_buf, sizeof(npu_dir_buf), "%s/%s",
                     model_dir, (cfg->quant == TRIPI_ANIMA_QUANT_Q4) ? "npu_q4t" : "npu_q8");
            char tnpu[1100];
            snprintf(tnpu, sizeof(tnpu), "%s/tripi_anima.tnpu", npu_dir_buf);
            if (stat(tnpu, &sb) == 0 && S_ISREG(sb.st_mode)) npu_dir = npu_dir_buf;
        }
    }

    char spv_dir_buf[1024] = {0};
    const char *spv_dir = NULL;
    if (cfg->use_gpu && anima_find_spv_dir(spv_dir_buf, sizeof(spv_dir_buf)) == 0) {
        spv_dir = spv_dir_buf;
    }

    return tripi_anima_dit_open(dit_path, (int)cfg->quant, npu_dir, spv_dir, err, err_cap);
}

void tripi_anima_dit_free(TriPiAnimaDit *dit) {
    tripi_anima_dit_close(dit);
}

int tripi_anima_dit_denoise(
    TriPiAnimaDit *dit,
    const float *cond_512x1024,
    const float *uncond_512x1024,
    const TriPiAnimaGenConfig *cfg,
    float *out_latents_16xHxW,
    TriPiAnimaStats *stats,
    char *err,
    size_t err_cap
) {
    if (!dit || !cond_512x1024 || !out_latents_16xHxW) {
        anima_set_err(err, err_cap, "invalid arguments to tripi_anima_dit_denoise");
        return -1;
    }
    TriPiAnimaGenConfig def;
    if (!cfg) { tripi_anima_config_default(&def); cfg = &def; }

    TriPiAnimaDitParams p;
    memset(&p, 0, sizeof(p));
    p.width           = cfg->width > 0 ? cfg->width : 512;
    p.height          = cfg->height > 0 ? cfg->height : 512;
    p.steps           = cfg->steps > 0 ? cfg->steps : 28;
    p.cfg_scale       = cfg->cfg_scale;
    p.shift           = cfg->shift > 0.0f ? cfg->shift : 3.0f;
    p.sampler         = (int)cfg->sampler;
    p.teacache_thresh = cfg->teacache_thresh;
    p.seed            = cfg->seed;
    p.init_noise      = 1;

    TriPiAnimaDitStats dst;
    memset(&dst, 0, sizeof(dst));
    int rc = tripi_anima_dit_denoise_ex(dit, &p, cond_512x1024, uncond_512x1024,
                                        TRIPI_ANIMA_TEXT_SEQ_LEN, out_latents_16xHxW, &dst);
    if (rc != 0) {
        anima_set_err(err, err_cap, "Anima DiT denoising failed");
        return -1;
    }
    if (stats) {
        stats->dit_total_ms           = dst.denoise_total_ms;
        stats->dit_step_avg_ms        = dst.step_avg_ms;
        stats->steps_executed         = dst.steps_run;
        stats->teacache_skipped_steps = dst.teacache_skips;
        stats->npu_jobs               = dst.npu_jobs;
        stats->npu_fallbacks          = dst.npu_fallbacks;
        stats->gpu_dispatches         = dst.gpu_attn_dispatches;
        stats->peak_rss_bytes         = anima_peak_rss_bytes();
    }
    return 0;
}

int tripi_anima_generate(
    const char *model_dir,
    const TriPiAnimaGenConfig *cfg,
    uint8_t **out_rgb_u8,
    int *out_w,
    int *out_h,
    TriPiAnimaStats *stats,
    char *err,
    size_t err_cap
) {
    if (!model_dir || !out_rgb_u8) {
        anima_set_err(err, err_cap, "invalid arguments to tripi_anima_generate");
        return -1;
    }
    double t_all0 = anima_now_ms();
    TriPiAnimaGenConfig def;
    if (!cfg) { tripi_anima_config_default(&def); cfg = &def; }
    int W = cfg->width > 0 ? cfg->width : 512;
    int H = cfg->height > 0 ? cfg->height : 512;
    if ((W % 16) != 0 || (H % 16) != 0) {
        anima_set_err(err, err_cap, "width (%d) and height (%d) must be divisible by 16", W, H);
        return -1;
    }

    TriPiAnimaStats st;
    memset(&st, 0, sizeof(st));

    /* Stage 1: Text Encoding (Qwen3-0.6B + 6L AnimaLLMAdapter) -> freed immediately after! */
    float *cond_emb = (float *)anima_alloc64((size_t)TRIPI_ANIMA_TEXT_SEQ_LEN * ANIMA_TX * sizeof(float));
    float *uncond_emb = (float *)anima_alloc64((size_t)TRIPI_ANIMA_TEXT_SEQ_LEN * ANIMA_TX * sizeof(float));
    if (!cond_emb || !uncond_emb) {
        free(cond_emb); free(uncond_emb);
        anima_set_err(err, err_cap, "OOM allocating text embeddings");
        return -1;
    }
    {
        double t0 = anima_now_ms();
        TriPiAnimaTextEncoder *enc = tripi_anima_text_load(model_dir, cfg->dit_path, cfg->n_threads, err, err_cap);
        if (!enc) { free(cond_emb); free(uncond_emb); return -1; }
        const char *prompt = cfg->prompt ? cfg->prompt : "";
        const char *neg    = cfg->negative_prompt ? cfg->negative_prompt : "";
        if (tripi_anima_text_encode(enc, prompt, cond_emb, NULL, err, err_cap) != 0) {
            tripi_anima_text_free(enc); free(cond_emb); free(uncond_emb); return -1;
        }
        if (cfg->cfg_scale > 1.0f && neg[0] != '\0') {
            if (tripi_anima_text_encode(enc, neg, uncond_emb, NULL, err, err_cap) != 0) {
                tripi_anima_text_free(enc); free(cond_emb); free(uncond_emb); return -1;
            }
        }
        tripi_anima_text_free(enc);
        st.text_encode_ms = anima_now_ms() - t0;
    }

    /* Stage 2: 40-Layer Cosmos DiT Denoising -> freed immediately after! */
    int lat_h = H / TRIPI_ANIMA_VAE_SCALE;
    int lat_w = W / TRIPI_ANIMA_VAE_SCALE;
    float *latents = (float *)anima_alloc64((size_t)TRIPI_ANIMA_LATENT_CHANNELS * (size_t)lat_h * (size_t)lat_w * sizeof(float));
    if (!latents) {
        free(cond_emb); free(uncond_emb);
        anima_set_err(err, err_cap, "OOM allocating latents");
        return -1;
    }
    {
        TriPiAnimaDit *dit = tripi_anima_dit_load(model_dir, cfg, err, err_cap);
        if (!dit) { free(cond_emb); free(uncond_emb); free(latents); return -1; }
        int rc = tripi_anima_dit_denoise(dit, cond_emb, uncond_emb, cfg, latents, &st, err, err_cap);
        tripi_anima_dit_free(dit);
        free(cond_emb); free(uncond_emb);
        if (rc != 0) { free(latents); return -1; }
    }

    /* Stage 3: Wan 2.1 T=1 VAE Decode -> RGB u8 */
    uint8_t *rgb = (uint8_t *)malloc((size_t)W * (size_t)H * 3u);
    if (!rgb) {
        free(latents);
        anima_set_err(err, err_cap, "OOM allocating RGB image buffer");
        return -1;
    }
    {
        double t0 = anima_now_ms();
        TriPiAnimaVae *vae = tripi_anima_vae_load(model_dir, cfg->n_threads, err, err_cap);
        if (!vae) { free(latents); free(rgb); return -1; }
        int rc = tripi_anima_vae_decode(vae, latents, lat_h, lat_w, true, cfg->vae_tiling, NULL, rgb, err, err_cap);
        tripi_anima_vae_free(vae);
        free(latents);
        if (rc != 0) { free(rgb); return -1; }
        st.vae_decode_ms = anima_now_ms() - t0;
    }

    st.total_ms = anima_now_ms() - t_all0;
    st.peak_rss_bytes = anima_peak_rss_bytes();
    *out_rgb_u8 = rgb;
    if (out_w) *out_w = W;
    if (out_h) *out_h = H;
    if (stats) *stats = st;
    return 0;
}

int tripi_anima_generate_png(
    const char *model_dir,
    const TriPiAnimaGenConfig *cfg,
    uint8_t **out_png,
    size_t *out_png_len,
    TriPiAnimaStats *stats,
    char *err,
    size_t err_cap
) {
    if (!out_png || !out_png_len) {
        anima_set_err(err, err_cap, "invalid arguments to tripi_anima_generate_png");
        return -1;
    }
    uint8_t *rgb = NULL;
    int W = 0, H = 0;
    TriPiAnimaStats st;
    memset(&st, 0, sizeof(st));
    if (tripi_anima_generate(model_dir, cfg, &rgb, &W, &H, &st, err, err_cap) != 0) return -1;

    double t0 = anima_now_ms();
    int rc = tripi_png_encode_mem(rgb, W, H, 3, out_png, out_png_len);
    free(rgb);
    if (rc != 0) {
        anima_set_err(err, err_cap, "PNG encoding failed");
        return -1;
    }
    st.png_encode_ms = anima_now_ms() - t0;
    st.total_ms += st.png_encode_ms;
    st.peak_rss_bytes = anima_peak_rss_bytes();
    if (stats) *stats = st;
    return 0;
}
