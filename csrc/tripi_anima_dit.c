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

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define ANIMA_DIT_HAS_NEON 1
typedef __fp16 anima_f16_t;
#else
#define ANIMA_DIT_HAS_NEON 0
typedef uint16_t anima_f16_t;
#endif

#ifdef __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
#include "tripi_arm_bfmmla.h"
#define ANIMA_DIT_HAS_BFMMLA 1
#else
#define ANIMA_DIT_HAS_BFMMLA 0
#endif

#ifdef __ARM_FEATURE_MATMUL_INT8
#define ANIMA_DIT_HAS_I8MM 1
#else
#define ANIMA_DIT_HAS_I8MM 0
#endif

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
#define ANIMA_FA_BK 64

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
#if ANIMA_DIT_HAS_NEON
    __fp16 h = (__fp16)f;
    uint16_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
#else
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        uint32_t full_m = mant | 0x800000u;
        uint32_t shift  = (uint32_t)(14 - exp); /* 14..24 */
        uint32_t half   = 1u << (shift - 1u);
        uint32_t rem    = full_m & ((1u << shift) - 1u);
        uint32_t res    = full_m >> shift;
        if (rem > half || (rem == half && (res & 1u))) res++;
        return (uint16_t)(sign | res);
    }
    if (exp >= 31) {
        if (((u >> 23) & 0xFFu) == 0xFFu && mant != 0u) return (uint16_t)(sign | 0x7E00u);
        return (uint16_t)(sign | 0x7C00u);
    }
    uint32_t r = mant + 0x0FFFu + ((mant >> 13) & 1u);
    if (r & 0x800000u) {
        r = 0u;
        exp++;
        if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (r >> 13));
#endif
}

static inline float f16_bits_to_f32(uint16_t u) {
#if ANIMA_DIT_HAS_NEON
    __fp16 h;
    memcpy(&h, &u, sizeof(h));
    return (float)h;
#else
    uint32_t s = (uint32_t)(u & 0x8000u) << 16;
    uint32_t e = (u >> 10) & 0x1Fu;
    uint32_t m = u & 0x3FFu;
    uint32_t fbits;
    if (e == 0u) {
        if (m == 0u) {
            fbits = s;
        } else {
            e = 1u;
            while ((m & 0x400u) == 0u) { m <<= 1; e--; }
            m &= 0x3FFu;
            fbits = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        fbits = s | 0x7F800000u | (m << 13);
    } else {
        fbits = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    memcpy(&f, &fbits, sizeof(f));
    return f;
#endif
}

static inline void anima_dc_clean_range(const void *ptr, size_t nbytes) {
#if defined(__aarch64__)
    uintptr_t p = (uintptr_t)ptr & ~(uintptr_t)63u;
    uintptr_t end = (uintptr_t)ptr + nbytes;
    for (; p < end; p += 64u) {
        __asm__ volatile("dc cvac, %0" :: "r"(p) : "memory");
    }
    __asm__ volatile("dsb sy" ::: "memory");
#else
    (void)ptr; (void)nbytes;
#endif
}

static inline void anima_dc_inval_range(void *ptr, size_t nbytes) {
#if defined(__aarch64__)
    uintptr_t p = (uintptr_t)ptr & ~(uintptr_t)63u;
    uintptr_t end = (uintptr_t)ptr + nbytes;
    for (; p < end; p += 64u) {
        __asm__ volatile("dc civac, %0" :: "r"(p) : "memory");
    }
    __asm__ volatile("dsb sy" ::: "memory");
#else
    (void)ptr; (void)nbytes;
#endif
}

/* Auto-gating policy for TNPU0005 hybrid offload:
 *   TRIPI_ANIMA_NPU_MODE=off|0      -> always disable NPU (use full CPU weights)
 *   TRIPI_ANIMA_NPU_MODE=on|1|force -> always enable NPU when bundle is valid
 *   TRIPI_ANIMA_NPU_MODE=auto (def) -> avoid low-share Q8 sync-tile regression (<25% MACs and max_tile<512)
 *                                      where 8x Cortex-A720 SMMLA Q8 beats hybrid copy/barrier overhead;
 *                                      enable for Q4_t or high-share / large-tile Q8 bundles. */
static bool anima_npu_should_enable(const TriPiAnimaBundleHeader *hdr, const char *mode_env) {
    if (!hdr) return false;
    if (mode_env && mode_env[0]) {
        if (strcmp(mode_env, "off") == 0 || strcmp(mode_env, "0") == 0 ||
            strcmp(mode_env, "false") == 0) {
            return false;
        }
        if (strcmp(mode_env, "on") == 0 || strcmp(mode_env, "1") == 0 ||
            strcmp(mode_env, "force") == 0 || strcmp(mode_env, "true") == 0) {
            return true;
        }
    }
    static const int MAT_SH[6] = { 0, 1, 1, 1, 2, 3 };
    uint64_t npu_macs = 0, tot_macs = 0;
    for (int m = 0; m < TRIPI_ANIMA_MAT_COUNT; m++) {
        int s = MAT_SH[m];
        if (hdr->k_dim[s] <= 0 || hdr->n_npu[s] < 0 || hdr->n_cpu[s] < 0) return false;
        uint64_t kd = (uint64_t)hdr->k_dim[s];
        uint64_t nn = (uint64_t)hdr->n_npu[s];
        uint64_t nc = (uint64_t)hdr->n_cpu[s];
        npu_macs += nn * kd;
        tot_macs += (nn + nc) * kd;
    }
    if (npu_macs == 0 || tot_macs == 0) return false;
    int32_t max_tile = 0;
    uint32_t nt = hdr->n_tiles;
    if (nt > TRIPI_NPU_ANIMA_MAX_TILES) nt = TRIPI_NPU_ANIMA_MAX_TILES;
    for (uint32_t i = 0; i < nt; i++) {
        if (hdr->tiles[i] > max_tile) max_tile = hdr->tiles[i];
    }
    if (hdr->fmt == TRIPI_NPU_ANIMA_FMT_Q8) {
        return (npu_macs * 4ULL >= tot_macs) || (max_tile >= 512);
    }
    if (hdr->fmt == TRIPI_NPU_ANIMA_FMT_Q4T) {
        return max_tile >= 48;
    }
    return false;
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
    const uint8_t       *w;
    const int8_t        *xq;       /* Packed USMMLA pairs: [total_pairs, nb_k, 4, 64] bytes */
    const float         *xs;       /* [total_even, K/128] float scales */
    const int32_t       *xsum;     /* [total_even, K/128] sum of xq in each 128-group (for -8 offset) */
    float               *y;        /* [M, y_stride] */
    int                  N, K, M, y_stride;
    int                  pair_off; /* Starting token-pair offset into pre-quantized xq/xs/xsum */
    const TriPiExecutor *exec;
} Q4tGemmCtx;

#if ANIMA_DIT_HAS_NEON && ANIMA_DIT_HAS_I8MM
/* Register-clean 4-pair (8-token) x 4-row Q4_t USMMLA microkernel (0 Q-register spills on GCC 16).
 * Keeps 8 FP32 + 8 INT32 accumulators in registers, unpacking lo/hi nibbles in-register per ji. */
static __attribute__((noinline)) void q4t_gemm_panel4_g(
    const uint8_t * restrict w_g,
    const int8_t  * restrict xq,
    const float   * restrict xs,
    const int32_t * restrict xsum,
    float         * restrict y,
    int                      y_stride,
    int                      n_base,
    int                      M,
    int                      nb_k,
    int                      p0,
    int                      gp0,
    int                      pc
) {
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    float32x4_t f01_0 = vdupq_n_f32(0.0f), f23_0 = vdupq_n_f32(0.0f);
    float32x4_t f01_1 = vdupq_n_f32(0.0f), f23_1 = vdupq_n_f32(0.0f);
    float32x4_t f01_2 = vdupq_n_f32(0.0f), f23_2 = vdupq_n_f32(0.0f);
    float32x4_t f01_3 = vdupq_n_f32(0.0f), f23_3 = vdupq_n_f32(0.0f);

    if (pc == 4) {
        for (int bk = 0; bk < nb_k; bk++) {
            const uint8_t  *blk = w_g + (size_t)bk * Q4T_BLK_BYTES;
            if (bk + 1 < nb_k) __builtin_prefetch(blk + Q4T_BLK_BYTES, 0, 0);
            const uint16_t *sc  = (const uint16_t *)blk;
            const uint8_t  *qs  = blk + 8;

            int32x4_t a01_0 = vdupq_n_s32(0), a23_0 = vdupq_n_s32(0);
            int32x4_t a01_1 = vdupq_n_s32(0), a23_1 = vdupq_n_s32(0);
            int32x4_t a01_2 = vdupq_n_s32(0), a23_2 = vdupq_n_s32(0);
            int32x4_t a01_3 = vdupq_n_s32(0), a23_3 = vdupq_n_s32(0);

            const int8_t *xp0 = xq + ((size_t)(gp0 + 0) * (size_t)nb_k + (size_t)bk) * 256u;
            const int8_t *xp1 = xq + ((size_t)(gp0 + 1) * (size_t)nb_k + (size_t)bk) * 256u;
            const int8_t *xp2 = xq + ((size_t)(gp0 + 2) * (size_t)nb_k + (size_t)bk) * 256u;
            const int8_t *xp3 = xq + ((size_t)(gp0 + 3) * (size_t)nb_k + (size_t)bk) * 256u;

            for (int ji = 0; ji < 4; ji++) {
                size_t off = (size_t)ji * 64u;
                uint8x16_t b0 = vld1q_u8(qs + 0 * 64 + ji * 16);
                uint8x16_t b1 = vld1q_u8(qs + 1 * 64 + ji * 16);
                uint8x16_t b2 = vld1q_u8(qs + 2 * 64 + ji * 16);
                uint8x16_t b3 = vld1q_u8(qs + 3 * 64 + ji * 16);

                uint8x16_t l0 = vandq_u8(b0, mask_lo), l1 = vandq_u8(b1, mask_lo);
                uint8x16_t l2 = vandq_u8(b2, mask_lo), l3 = vandq_u8(b3, mask_lo);
                uint8x16_t w01_0 = vcombine_u8(vget_low_u8(l0),  vget_low_u8(l1));
                uint8x16_t w01_1 = vcombine_u8(vget_high_u8(l0), vget_high_u8(l1));
                uint8x16_t w23_0 = vcombine_u8(vget_low_u8(l2),  vget_low_u8(l3));
                uint8x16_t w23_1 = vcombine_u8(vget_high_u8(l2), vget_high_u8(l3));

                int8x16_t x0 = vld1q_s8(xp0 + off + 0), x1 = vld1q_s8(xp0 + off + 16);
                a01_0 = vusmmlaq_s32(a01_0, w01_0, x0); a23_0 = vusmmlaq_s32(a23_0, w23_0, x0);
                a01_0 = vusmmlaq_s32(a01_0, w01_1, x1); a23_0 = vusmmlaq_s32(a23_0, w23_1, x1);

                x0 = vld1q_s8(xp1 + off + 0); x1 = vld1q_s8(xp1 + off + 16);
                a01_1 = vusmmlaq_s32(a01_1, w01_0, x0); a23_1 = vusmmlaq_s32(a23_1, w23_0, x0);
                a01_1 = vusmmlaq_s32(a01_1, w01_1, x1); a23_1 = vusmmlaq_s32(a23_1, w23_1, x1);

                x0 = vld1q_s8(xp2 + off + 0); x1 = vld1q_s8(xp2 + off + 16);
                a01_2 = vusmmlaq_s32(a01_2, w01_0, x0); a23_2 = vusmmlaq_s32(a23_2, w23_0, x0);
                a01_2 = vusmmlaq_s32(a01_2, w01_1, x1); a23_2 = vusmmlaq_s32(a23_2, w23_1, x1);

                x0 = vld1q_s8(xp3 + off + 0); x1 = vld1q_s8(xp3 + off + 16);
                a01_3 = vusmmlaq_s32(a01_3, w01_0, x0); a23_3 = vusmmlaq_s32(a23_3, w23_0, x0);
                a01_3 = vusmmlaq_s32(a01_3, w01_1, x1); a23_3 = vusmmlaq_s32(a23_3, w23_1, x1);

                uint8x16_t h0 = vshrq_n_u8(b0, 4), h1 = vshrq_n_u8(b1, 4);
                uint8x16_t h2 = vshrq_n_u8(b2, 4), h3 = vshrq_n_u8(b3, 4);
                uint8x16_t w01_2 = vcombine_u8(vget_low_u8(h0),  vget_low_u8(h1));
                uint8x16_t w01_3 = vcombine_u8(vget_high_u8(h0), vget_high_u8(h1));
                uint8x16_t w23_2 = vcombine_u8(vget_low_u8(h2),  vget_low_u8(h3));
                uint8x16_t w23_3 = vcombine_u8(vget_high_u8(h2), vget_high_u8(h3));

                x0 = vld1q_s8(xp0 + off + 32); x1 = vld1q_s8(xp0 + off + 48);
                a01_0 = vusmmlaq_s32(a01_0, w01_2, x0); a23_0 = vusmmlaq_s32(a23_0, w23_2, x0);
                a01_0 = vusmmlaq_s32(a01_0, w01_3, x1); a23_0 = vusmmlaq_s32(a23_0, w23_3, x1);

                x0 = vld1q_s8(xp1 + off + 32); x1 = vld1q_s8(xp1 + off + 48);
                a01_1 = vusmmlaq_s32(a01_1, w01_2, x0); a23_1 = vusmmlaq_s32(a23_1, w23_2, x0);
                a01_1 = vusmmlaq_s32(a01_1, w01_3, x1); a23_1 = vusmmlaq_s32(a23_1, w23_3, x1);

                x0 = vld1q_s8(xp2 + off + 32); x1 = vld1q_s8(xp2 + off + 48);
                a01_2 = vusmmlaq_s32(a01_2, w01_2, x0); a23_2 = vusmmlaq_s32(a23_2, w23_2, x0);
                a01_2 = vusmmlaq_s32(a01_2, w01_3, x1); a23_2 = vusmmlaq_s32(a23_2, w23_3, x1);

                x0 = vld1q_s8(xp3 + off + 32); x1 = vld1q_s8(xp3 + off + 48);
                a01_3 = vusmmlaq_s32(a01_3, w01_2, x0); a23_3 = vusmmlaq_s32(a23_3, w23_2, x0);
                a01_3 = vusmmlaq_s32(a01_3, w01_3, x1); a23_3 = vusmmlaq_s32(a23_3, w23_3, x1);
            }

            float ws0 = f16_bits_to_f32(sc[0]);
            float ws1 = f16_bits_to_f32(sc[1]);
            float ws2 = f16_bits_to_f32(sc[2]);
            float ws3 = f16_bits_to_f32(sc[3]);
            float32x4_t vws01 = { ws0, ws0, ws1, ws1 };
            float32x4_t vws23 = { ws2, ws2, ws3, ws3 };

            #define Q4T_ACC_PAIR(PI, A01, A23, F01, F23) do { \
                int _m0 = (gp0 + (PI)) * 2; \
                float _s0 = xs[(size_t)_m0 * (size_t)nb_k + (size_t)bk]; \
                float _s1 = xs[(size_t)(_m0 + 1) * (size_t)nb_k + (size_t)bk]; \
                int32_t _b0 = 8 * xsum[(size_t)_m0 * (size_t)nb_k + (size_t)bk]; \
                int32_t _b1 = 8 * xsum[(size_t)(_m0 + 1) * (size_t)nb_k + (size_t)bk]; \
                int32x4_t _vb = { _b0, _b1, _b0, _b1 }; \
                float32x4_t _vs = { _s0, _s1, _s0, _s1 }; \
                F01 = vfmaq_f32(F01, vcvtq_f32_s32(vsubq_s32(A01, _vb)), vmulq_f32(vws01, _vs)); \
                F23 = vfmaq_f32(F23, vcvtq_f32_s32(vsubq_s32(A23, _vb)), vmulq_f32(vws23, _vs)); \
            } while (0)

            Q4T_ACC_PAIR(0, a01_0, a23_0, f01_0, f23_0);
            Q4T_ACC_PAIR(1, a01_1, a23_1, f01_1, f23_1);
            Q4T_ACC_PAIR(2, a01_2, a23_2, f01_2, f23_2);
            Q4T_ACC_PAIR(3, a01_3, a23_3, f01_3, f23_3);
            #undef Q4T_ACC_PAIR
            __asm__ volatile("" : "+r"(bk));
        }
    } else {
        for (int bk = 0; bk < nb_k; bk++) {
            const uint8_t  *blk = w_g + (size_t)bk * Q4T_BLK_BYTES;
            if (bk + 1 < nb_k) __builtin_prefetch(blk + Q4T_BLK_BYTES, 0, 0);
            const uint16_t *sc  = (const uint16_t *)blk;
            const uint8_t  *qs  = blk + 8;

            int32x4_t a01_0 = vdupq_n_s32(0), a23_0 = vdupq_n_s32(0);
            int32x4_t a01_1 = vdupq_n_s32(0), a23_1 = vdupq_n_s32(0);
            int32x4_t a01_2 = vdupq_n_s32(0), a23_2 = vdupq_n_s32(0);

            const int8_t *xp0 = xq + ((size_t)(gp0 + 0) * (size_t)nb_k + (size_t)bk) * 256u;
            const int8_t *xp1 = (pc > 1) ? xq + ((size_t)(gp0 + 1) * (size_t)nb_k + (size_t)bk) * 256u : xp0;
            const int8_t *xp2 = (pc > 2) ? xq + ((size_t)(gp0 + 2) * (size_t)nb_k + (size_t)bk) * 256u : xp0;

            for (int ji = 0; ji < 4; ji++) {
                size_t off = (size_t)ji * 64u;
                uint8x16_t b0 = vld1q_u8(qs + 0 * 64 + ji * 16);
                uint8x16_t b1 = vld1q_u8(qs + 1 * 64 + ji * 16);
                uint8x16_t b2 = vld1q_u8(qs + 2 * 64 + ji * 16);
                uint8x16_t b3 = vld1q_u8(qs + 3 * 64 + ji * 16);

                uint8x16_t l0 = vandq_u8(b0, mask_lo), l1 = vandq_u8(b1, mask_lo);
                uint8x16_t l2 = vandq_u8(b2, mask_lo), l3 = vandq_u8(b3, mask_lo);
                uint8x16_t w01_0 = vcombine_u8(vget_low_u8(l0),  vget_low_u8(l1));
                uint8x16_t w01_1 = vcombine_u8(vget_high_u8(l0), vget_high_u8(l1));
                uint8x16_t w23_0 = vcombine_u8(vget_low_u8(l2),  vget_low_u8(l3));
                uint8x16_t w23_1 = vcombine_u8(vget_high_u8(l2), vget_high_u8(l3));

                int8x16_t x0 = vld1q_s8(xp0 + off + 0), x1 = vld1q_s8(xp0 + off + 16);
                a01_0 = vusmmlaq_s32(a01_0, w01_0, x0); a23_0 = vusmmlaq_s32(a23_0, w23_0, x0);
                a01_0 = vusmmlaq_s32(a01_0, w01_1, x1); a23_0 = vusmmlaq_s32(a23_0, w23_1, x1);
                if (pc > 1) {
                    x0 = vld1q_s8(xp1 + off + 0); x1 = vld1q_s8(xp1 + off + 16);
                    a01_1 = vusmmlaq_s32(a01_1, w01_0, x0); a23_1 = vusmmlaq_s32(a23_1, w23_0, x0);
                    a01_1 = vusmmlaq_s32(a01_1, w01_1, x1); a23_1 = vusmmlaq_s32(a23_1, w23_1, x1);
                }
                if (pc > 2) {
                    x0 = vld1q_s8(xp2 + off + 0); x1 = vld1q_s8(xp2 + off + 16);
                    a01_2 = vusmmlaq_s32(a01_2, w01_0, x0); a23_2 = vusmmlaq_s32(a23_2, w23_0, x0);
                    a01_2 = vusmmlaq_s32(a01_2, w01_1, x1); a23_2 = vusmmlaq_s32(a23_2, w23_1, x1);
                }

                uint8x16_t h0 = vshrq_n_u8(b0, 4), h1 = vshrq_n_u8(b1, 4);
                uint8x16_t h2 = vshrq_n_u8(b2, 4), h3 = vshrq_n_u8(b3, 4);
                uint8x16_t w01_2 = vcombine_u8(vget_low_u8(h0),  vget_low_u8(h1));
                uint8x16_t w01_3 = vcombine_u8(vget_high_u8(h0), vget_high_u8(h1));
                uint8x16_t w23_2 = vcombine_u8(vget_low_u8(h2),  vget_low_u8(h3));
                uint8x16_t w23_3 = vcombine_u8(vget_high_u8(h2), vget_high_u8(h3));

                x0 = vld1q_s8(xp0 + off + 32); x1 = vld1q_s8(xp0 + off + 48);
                a01_0 = vusmmlaq_s32(a01_0, w01_2, x0); a23_0 = vusmmlaq_s32(a23_0, w23_2, x0);
                a01_0 = vusmmlaq_s32(a01_0, w01_3, x1); a23_0 = vusmmlaq_s32(a23_0, w23_3, x1);
                if (pc > 1) {
                    x0 = vld1q_s8(xp1 + off + 32); x1 = vld1q_s8(xp1 + off + 48);
                    a01_1 = vusmmlaq_s32(a01_1, w01_2, x0); a23_1 = vusmmlaq_s32(a23_1, w23_2, x0);
                    a01_1 = vusmmlaq_s32(a01_1, w01_3, x1); a23_1 = vusmmlaq_s32(a23_1, w23_3, x1);
                }
                if (pc > 2) {
                    x0 = vld1q_s8(xp2 + off + 32); x1 = vld1q_s8(xp2 + off + 48);
                    a01_2 = vusmmlaq_s32(a01_2, w01_2, x0); a23_2 = vusmmlaq_s32(a23_2, w23_2, x0);
                    a01_2 = vusmmlaq_s32(a01_2, w01_3, x1); a23_2 = vusmmlaq_s32(a23_2, w23_3, x1);
                }
            }

            float ws0 = f16_bits_to_f32(sc[0]);
            float ws1 = f16_bits_to_f32(sc[1]);
            float ws2 = f16_bits_to_f32(sc[2]);
            float ws3 = f16_bits_to_f32(sc[3]);
            float32x4_t vws01 = { ws0, ws0, ws1, ws1 };
            float32x4_t vws23 = { ws2, ws2, ws3, ws3 };

            #define Q4T_ACC_PAIR(PI, A01, A23, F01, F23) do { \
                int _m0 = (gp0 + (PI)) * 2; \
                float _s0 = xs[(size_t)_m0 * (size_t)nb_k + (size_t)bk]; \
                float _s1 = xs[(size_t)(_m0 + 1) * (size_t)nb_k + (size_t)bk]; \
                int32_t _b0 = 8 * xsum[(size_t)_m0 * (size_t)nb_k + (size_t)bk]; \
                int32_t _b1 = 8 * xsum[(size_t)(_m0 + 1) * (size_t)nb_k + (size_t)bk]; \
                int32x4_t _vb = { _b0, _b1, _b0, _b1 }; \
                float32x4_t _vs = { _s0, _s1, _s0, _s1 }; \
                F01 = vfmaq_f32(F01, vcvtq_f32_s32(vsubq_s32(A01, _vb)), vmulq_f32(vws01, _vs)); \
                F23 = vfmaq_f32(F23, vcvtq_f32_s32(vsubq_s32(A23, _vb)), vmulq_f32(vws23, _vs)); \
            } while (0)

            Q4T_ACC_PAIR(0, a01_0, a23_0, f01_0, f23_0);
            if (pc > 1) Q4T_ACC_PAIR(1, a01_1, a23_1, f01_1, f23_1);
            if (pc > 2) Q4T_ACC_PAIR(2, a01_2, a23_2, f01_2, f23_2);
            #undef Q4T_ACC_PAIR
            __asm__ volatile("" : "+r"(bk));
        }
    }

    #define Q4T_STORE_PAIR(PI, F01, F23) do { \
        int _m0 = (p0 + (PI)) * 2; \
        vst1q_f32(y + (size_t)_m0 * (size_t)y_stride + n_base, vuzp1q_f32(F01, F23)); \
        if (_m0 + 1 < M) { \
            vst1q_f32(y + (size_t)(_m0 + 1) * (size_t)y_stride + n_base, vuzp2q_f32(F01, F23)); \
        } \
    } while (0)

    Q4T_STORE_PAIR(0, f01_0, f23_0);
    if (pc > 1) Q4T_STORE_PAIR(1, f01_1, f23_1);
    if (pc > 2) Q4T_STORE_PAIR(2, f01_2, f23_2);
    if (pc > 3) Q4T_STORE_PAIR(3, f01_3, f23_3);
    #undef Q4T_STORE_PAIR
}
#endif

static void q4t_gemm_task(int tid, int nt, void *arg) {
    const Q4tGemmCtx *c = (const Q4tGemmCtx *)arg;
    const int N4 = c->N / 4;
    const int nb_k = c->K / 128;
    const int n_pairs = (c->M + 1) / 2;
    int g0 = 0, g1 = 0;
    if (c->exec) tripi_executor_split_range(c->exec, tid, nt, N4, 1, &g0, &g1);
    else { g0 = (tid * N4) / nt; g1 = ((tid + 1) * N4) / nt; }
    if (g0 >= g1 || n_pairs <= 0) return;

#if ANIMA_DIT_HAS_NEON && ANIMA_DIT_HAS_I8MM
    /* L2-blocked M-panel traversal (32 pairs for K<=2048 -> 128 KiB xq, 16 pairs for K>2048 -> 256 KiB xq)
     * with L1D-hot w_g (4.2..16.9 KiB) reused across 4-pair register-clean microkernel calls. */
    const int panel_pairs = (c->K <= 2048) ? 32 : 16;
    for (int pp = 0; pp < n_pairs; pp += panel_pairs) {
        int pp_end = (pp + panel_pairs < n_pairs) ? (pp + panel_pairs) : n_pairs;
        for (int g = g0; g < g1; g++) {
            const uint8_t *w_g = c->w + (size_t)g * (size_t)nb_k * Q4T_BLK_BYTES;
            int n_base = g * 4;
            for (int p0 = pp; p0 < pp_end; p0 += 4) {
                int pc = (pp_end - p0 < 4) ? (pp_end - p0) : 4;
                q4t_gemm_panel4_g(w_g, c->xq, c->xs, c->xsum, c->y, c->y_stride,
                                  n_base, c->M, nb_k, p0, c->pair_off + p0, pc);
            }
        }
    }
#else
    /* Portable scalar reference matching exact USMMLA Q4_t layout */
    for (int g = g0; g < g1; g++) {
        const uint8_t *w_g = c->w + (size_t)g * (size_t)nb_k * Q4T_BLK_BYTES;
        int n_base = g * 4;
        for (int p = 0; p < n_pairs; p++) {
            int gp = c->pair_off + p;
            int m0 = p * 2;
            float acc[4][2];
            memset(acc, 0, sizeof(acc));
            for (int bk = 0; bk < nb_k; bk++) {
                const uint8_t  *blk = w_g + (size_t)bk * Q4T_BLK_BYTES;
                const uint16_t *sc  = (const uint16_t *)blk;
                const uint8_t  *qs  = blk + 8;
                const int8_t   *xp  = c->xq + ((size_t)gp * (size_t)nb_k + (size_t)bk) * 256u;
                float xs0 = c->xs[(size_t)(2 * gp + 0) * (size_t)nb_k + (size_t)bk];
                float xs1 = c->xs[(size_t)(2 * gp + 1) * (size_t)nb_k + (size_t)bk];
                int32_t xb0 = 8 * c->xsum[(size_t)(2 * gp + 0) * (size_t)nb_k + (size_t)bk];
                int32_t xb1 = 8 * c->xsum[(size_t)(2 * gp + 1) * (size_t)nb_k + (size_t)bk];
                for (int r = 0; r < 4; r++) {
                    const uint8_t *qrow = qs + (size_t)r * 64u;
                    float ws = f16_bits_to_f32(sc[r]);
                    int32_t d0 = 0, d1 = 0;
                    for (int ji = 0; ji < 4; ji++) {
                        const int8_t *dp = xp + (size_t)ji * 64u;
                        for (int t = 0; t < 8; t++) {
                            uint8_t b_lo = qrow[ji * 16 + t];
                            uint8_t b_hi = qrow[ji * 16 + 8 + t];
                            int32_t w_el0 = (int32_t)(b_lo & 0x0Fu);
                            int32_t w_eh0 = (int32_t)(b_hi & 0x0Fu);
                            int32_t w_ol0 = (int32_t)(b_lo >> 4);
                            int32_t w_oh0 = (int32_t)(b_hi >> 4);
                            d0 += w_el0 * (int32_t)dp[0 + t]  + w_eh0 * (int32_t)dp[16 + t]
                                + w_ol0 * (int32_t)dp[32 + t] + w_oh0 * (int32_t)dp[48 + t];
                            d1 += w_el0 * (int32_t)dp[8 + t]  + w_eh0 * (int32_t)dp[24 + t]
                                + w_ol0 * (int32_t)dp[40 + t] + w_oh0 * (int32_t)dp[56 + t];
                        }
                    }
                    acc[r][0] += (float)(d0 - xb0) * (ws * xs0);
                    acc[r][1] += (float)(d1 - xb1) * (ws * xs1);
                }
            }
            float *y0 = c->y + (size_t)m0 * (size_t)c->y_stride + n_base;
            for (int r = 0; r < 4; r++) y0[r] = acc[r][0];
            if (m0 + 1 < c->M) {
                float *y1 = c->y + (size_t)(m0 + 1) * (size_t)c->y_stride + n_base;
                for (int r = 0; r < 4; r++) y1[r] = acc[r][1];
            }
        }
    }
#endif
}

typedef struct {
    const float         *x;
    int8_t              *xq;
    float               *xs;
    int32_t             *xsum;
    int                  M, K;
    const TriPiExecutor *exec;
} Q4tQuantActCtx;

static inline void q4t_quant_one_group(const float *src, int8_t dst[128],
                                       float *out_s, int32_t *out_sum) {
#if ANIMA_DIT_HAS_NEON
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
#else
    float amax = 0.0f;
    for (int i = 0; i < 128; i++) {
        float a = fabsf(src[i]);
        if (a > amax) amax = a;
    }
    float s = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    float inv_s = (s > 1e-12f) ? (1.0f / s) : 0.0f;
    *out_s = s;
    int32_t sum = 0;
    for (int i = 0; i < 128; i++) {
        int q = (int)lrintf(src[i] * inv_s);
        if (q < -127) q = -127; else if (q > 127) q = 127;
        dst[i] = (int8_t)q;
        sum += q;
    }
    *out_sum = sum;
#endif
}

static void q4t_quant_act_task(int tid, int nt, void *arg) {
    const Q4tQuantActCtx *c = (const Q4tQuantActCtx *)arg;
    const int nb_k = c->K / 128;
    const int n_pairs = (c->M + 1) / 2;
    int p0 = 0, p1 = 0;
    if (c->exec) tripi_executor_split_range(c->exec, tid, nt, n_pairs, 1, &p0, &p1);
    else { p0 = (tid * n_pairs) / nt; p1 = ((tid + 1) * n_pairs) / nt; }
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
                int8_t *dp = dst_blk + (size_t)ji * 64u;
#if ANIMA_DIT_HAS_NEON
                int8x16x2_t e0 = vld2q_s8(q0 + ji * 32);
                int8x16x2_t e1 = vld2q_s8(q1 + ji * 32);
                vst1q_s8(dp +  0, vcombine_s8(vget_low_s8(e0.val[0]),  vget_low_s8(e1.val[0])));
                vst1q_s8(dp + 16, vcombine_s8(vget_high_s8(e0.val[0]), vget_high_s8(e1.val[0])));
                vst1q_s8(dp + 32, vcombine_s8(vget_low_s8(e0.val[1]),  vget_low_s8(e1.val[1])));
                vst1q_s8(dp + 48, vcombine_s8(vget_high_s8(e0.val[1]), vget_high_s8(e1.val[1])));
#else
                for (int t = 0; t < 8; t++) {
                    dp[0  + t] = q0[ji * 32 + 2 * t];
                    dp[8  + t] = q1[ji * 32 + 2 * t];
                    dp[16 + t] = q0[ji * 32 + 16 + 2 * t];
                    dp[24 + t] = q1[ji * 32 + 16 + 2 * t];
                    dp[32 + t] = q0[ji * 32 + 2 * t + 1];
                    dp[40 + t] = q1[ji * 32 + 2 * t + 1];
                    dp[48 + t] = q0[ji * 32 + 16 + 2 * t + 1];
                    dp[56 + t] = q1[ji * 32 + 16 + 2 * t + 1];
                }
#endif
            }
        }
    }
}

static void anima_q4t_quant_all(AnimaPool *pool, int K, int M, const float *x,
                                int8_t *xq_scratch, float *xs_scratch, int32_t *xsum_scratch) {
    Q4tQuantActCtx qc = { x, xq_scratch, xs_scratch, xsum_scratch, M, K, pool ? pool->exec : NULL };
    anima_pool_run(pool, q4t_quant_act_task, &qc);
}

static void anima_q4t_gemm_prequant(AnimaPool *pool, const uint8_t *w, int N, int K, int M,
                                    int pair_off, float *y, int y_stride,
                                    const int8_t *xq_scratch, const float *xs_scratch,
                                    const int32_t *xsum_scratch) {
    Q4tGemmCtx gc = { w, xq_scratch, xs_scratch, xsum_scratch, y, N, K, M, y_stride, pair_off,
                      pool ? pool->exec : NULL };
    anima_pool_run(pool, q4t_gemm_task, &gc);
}

static void anima_q4t_gemm(AnimaPool *pool, const uint8_t *w, int N, int K, int M,
                           const float *x, float *y, int y_stride,
                           int8_t *xq_scratch, float *xs_scratch, int32_t *xsum_scratch) {
    anima_q4t_quant_all(pool, K, M, x, xq_scratch, xs_scratch, xsum_scratch);
    anima_q4t_gemm_prequant(pool, w, N, K, M, 0, y, y_stride, xq_scratch, xs_scratch, xsum_scratch);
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
    int            caller_cpu;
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
    uint16_t  *buf_k_hm;    /* [cap_tokens, 2048] head-major FP16 or BF16 K */
    uint16_t  *buf_v_hm;    /* [cap_tokens, 2048] head-major FP16 or BF16 V */
    uint16_t  *buf_v_t_hm;  /* [NH, ceil(cap_tokens/64), 128, 64] pre-transposed BF16 V */
    int        use_bf16_attn;
};

static int anima_ensure_scratch(TriPiAnimaDit *dit, int n_tokens) {
    if (n_tokens <= dit->cap_tokens) return 0;
    free(dit->buf_x);    free(dit->buf_norm); free(dit->buf_qkv);
    free(dit->buf_q);    free(dit->buf_k);    free(dit->buf_v);
    free(dit->buf_attn); free(dit->buf_ff);
    free(dit->buf_xq);   free(dit->buf_xs); free(dit->buf_xsum);
    free(dit->buf_k_hm); free(dit->buf_v_hm); free(dit->buf_v_t_hm);

    size_t nt = (size_t)n_tokens;
    size_t nt_even = (nt + 1u) & ~1u;
    dit->buf_x      = (float *)anima_alloc64(nt * ANIMA_H * sizeof(float));
    dit->buf_norm   = (float *)anima_alloc64(nt * ANIMA_H * sizeof(float));
    dit->buf_qkv    = (float *)anima_alloc64(nt * 3u * ANIMA_H * sizeof(float));
    dit->buf_q      = (float *)anima_alloc64(nt * ANIMA_H * sizeof(float));
    dit->buf_k      = (float *)anima_alloc64(nt * ANIMA_H * sizeof(float));
    dit->buf_v      = (float *)anima_alloc64(nt * ANIMA_H * sizeof(float));
    dit->buf_attn   = (float *)anima_alloc64(nt * ANIMA_H * sizeof(float));
    dit->buf_ff     = (float *)anima_alloc64(nt * ANIMA_FF * sizeof(float));
    dit->buf_xq     = (int8_t *)anima_alloc64(nt_even * ANIMA_FF);
    dit->buf_xs     = (float *)anima_alloc64(nt_even * (ANIMA_FF / 128) * sizeof(float));
    dit->buf_xsum   = (int32_t *)anima_alloc64(nt_even * (ANIMA_FF / 128) * sizeof(int32_t));
    dit->buf_k_hm   = (uint16_t *)anima_alloc64(nt * ANIMA_H * sizeof(uint16_t));
    dit->buf_v_hm   = (uint16_t *)anima_alloc64(nt * ANIMA_H * sizeof(uint16_t));
#if ANIMA_DIT_HAS_BFMMLA
    if (dit->use_bf16_attn) {
        size_t n_kb_max = (nt + (size_t)ANIMA_FA_BK - 1u) / (size_t)ANIMA_FA_BK;
        dit->buf_v_t_hm = (uint16_t *)anima_alloc64(n_kb_max * (size_t)ANIMA_FA_BK * ANIMA_H * sizeof(uint16_t));
    } else {
        dit->buf_v_t_hm = NULL;
    }
#else
    dit->buf_v_t_hm = NULL;
#endif
    if (!dit->buf_cpu_tmp) {
        size_t mt = (dit->npu && dit->npu_info.max_tile > 256) ? (size_t)dit->npu_info.max_tile : 256u;
        dit->buf_cpu_tmp = (float *)anima_alloc64(mt * ANIMA_FF * sizeof(float));
    }
    if (!dit->buf_x || !dit->buf_norm || !dit->buf_qkv || !dit->buf_q ||
        !dit->buf_k || !dit->buf_v || !dit->buf_attn || !dit->buf_ff ||
        !dit->buf_xq || !dit->buf_xs || !dit->buf_xsum || !dit->buf_cpu_tmp ||
        !dit->buf_k_hm || !dit->buf_v_hm ||
        (ANIMA_DIT_HAS_BFMMLA && dit->use_bf16_attn && !dit->buf_v_t_hm)) {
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

typedef struct {
    const float *x_src;
    float       *x_npu;
    int          mc;
    int          tm;
    int          K;
} NpuCopyCleanXCtx;

static void npu_copy_clean_x_task(int tid, int nt, void *arg) {
    const NpuCopyCleanXCtx *c = (const NpuCopyCleanXCtx *)arg;
    const int r0 = (tid * c->tm) / nt;
    const int r1 = ((tid + 1) * c->tm) / nt;
    if (r0 >= r1) return;
    const size_t row_bytes = (size_t)c->K * sizeof(float);
    int copy_end = (r1 < c->mc) ? r1 : c->mc;
    if (r0 < copy_end) {
        memcpy(c->x_npu + (size_t)r0 * (size_t)c->K,
               c->x_src + (size_t)r0 * (size_t)c->K,
               (size_t)(copy_end - r0) * row_bytes);
    }
    int zero_start = (r0 > c->mc) ? r0 : c->mc;
    if (zero_start < r1) {
        memset(c->x_npu + (size_t)zero_start * (size_t)c->K,
               0,
               (size_t)(r1 - zero_start) * row_bytes);
    }
    anima_dc_clean_range(c->x_npu + (size_t)r0 * (size_t)c->K,
                         (size_t)(r1 - r0) * row_bytes);
}

typedef struct {
    float       *y_dst;
    float       *y_npu;
    const float *y_cpu; /* NULL when CPU wrote directly to y_dst (Q4_t strided store) */
    int          mc;
    int          N_npu;
    int          N_cpu;
    int          N_tot;
    int          do_inval;
} NpuScatterYCtx;

static void npu_scatter_y_task(int tid, int nt, void *arg) {
    const NpuScatterYCtx *c = (const NpuScatterYCtx *)arg;
    const int r0 = (tid * c->mc) / nt;
    const int r1 = ((tid + 1) * c->mc) / nt;
    if (r0 >= r1) return;
    const size_t npu_row_bytes = (size_t)c->N_npu * sizeof(float);
    if (c->do_inval) {
        anima_dc_inval_range(c->y_npu + (size_t)r0 * (size_t)c->N_npu,
                             (size_t)(r1 - r0) * npu_row_bytes);
    }
    for (int r = r0; r < r1; r++) {
        float *dst = c->y_dst + (size_t)r * (size_t)c->N_tot;
        memcpy(dst, c->y_npu + (size_t)r * (size_t)c->N_npu, npu_row_bytes);
        if (c->y_cpu && c->N_cpu > 0) {
            memcpy(dst + c->N_npu, c->y_cpu + (size_t)r * (size_t)c->N_cpu,
                   (size_t)c->N_cpu * sizeof(float));
        }
    }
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

    const bool direct_q4t = (N_cpu > 0 && cpu_lin && cpu_lin->fmt == TRIPI_ANIMA_QUANT_Q4);
    float *cpu_tmp = (N_cpu > 0 && !direct_q4t) ? dit->buf_cpu_tmp : NULL;
    if (N_cpu > 0 && ((!direct_q4t && !cpu_tmp) || !cpu_lin || !cpu_lin->data ||
                      cpu_lin->N != N_cpu || cpu_lin->K != K || N_cpu > ANIMA_FF)) {
        return -1;
    }
    if (!dit->npu_info.va_x_in || !dit->npu_info.va_y_out || dit->npu_info.max_tile <= 0) {
        return anima_fallback_linear_cpu(dit, cpu_lin, M, K, N_tot, x, y, stats);
    }

    /* Single-pass whole-M activation quantization for Q4_t when all tiles are even
     * (guarantees m0 is even on every tile so buf_xq is never overwritten mid-loop). */
    bool q4t_prequant = direct_q4t;
    if (q4t_prequant) {
        for (int ti = 0; ti < dit->npu_info.n_tiles; ti++) {
            if ((dit->npu_info.tiles[ti] & 1) != 0) { q4t_prequant = false; break; }
        }
        if (q4t_prequant) {
            anima_q4t_quant_all(dit->pool, K, M, x, dit->buf_xq, dit->buf_xs, dit->buf_xsum);
        }
    }

    const size_t x_row_bytes = (size_t)K * sizeof(float);
    const size_t y_npu_row_bytes = (size_t)N_npu * sizeof(float);
    const bool x_par_clean_ok = (((uintptr_t)dit->npu_info.va_x_in & 63u) == 0u) &&
                                ((x_row_bytes & 63u) == 0u);
    const bool y_par_inval_ok = (((uintptr_t)dit->npu_info.va_y_out & 63u) == 0u) &&
                                ((y_npu_row_bytes & 63u) == 0u);

    for (int m0 = 0; m0 < M; ) {
        int rem = M - m0;
        int tm  = anima_pick_npu_tile(&dit->npu_info, rem);
        if (tm <= 0 || tm > dit->npu_info.max_tile) {
            return anima_fallback_linear_cpu(dit, cpu_lin, M, K, N_tot, x, y, stats);
        }
        int mc = (rem < tm) ? rem : tm;

        float *x_npu = (float *)dit->npu_info.va_x_in;
        int sub_flags = 0;
        if (x_par_clean_ok && tm >= 16) {
            NpuCopyCleanXCtx xc = { x + (size_t)m0 * (size_t)K, x_npu, mc, tm, K };
            anima_pool_run(dit->pool, npu_copy_clean_x_task, &xc);
            sub_flags = TRIPI_ANIMA_NPU_FLAG_X_CLEANED;
        } else {
            memcpy(x_npu, x + (size_t)m0 * (size_t)K, (size_t)mc * x_row_bytes);
            if (mc < tm) {
                memset(x_npu + (size_t)mc * (size_t)K, 0, (size_t)(tm - mc) * x_row_bytes);
            }
        }

        if (tripi_npu_anima_submit_async_ex(dit->npu, layer, mat_idx, tm, mc, sub_flags) != 0) {
            return anima_fallback_linear_cpu(dit, cpu_lin, M, K, N_tot, x, y, stats);
        }

        /* Overlap: compute N_cpu columns on Cortex-A720 while Zhouyi V3 NPU computes N_npu columns */
        if (N_cpu > 0) {
            if (direct_q4t) {
                if (q4t_prequant && (m0 & 1) == 0) {
                    anima_q4t_gemm_prequant(dit->pool, cpu_lin->data, N_cpu, K, mc,
                                            m0 / 2,
                                            y + (size_t)m0 * (size_t)N_tot + N_npu, N_tot,
                                            dit->buf_xq, dit->buf_xs, dit->buf_xsum);
                } else {
                    anima_q4t_gemm(dit->pool, cpu_lin->data, N_cpu, K, mc,
                                   x + (size_t)m0 * (size_t)K,
                                   y + (size_t)m0 * (size_t)N_tot + N_npu, N_tot,
                                   dit->buf_xq, dit->buf_xs, dit->buf_xsum);
                }
            } else if (cpu_tmp) {
                anima_run_linear(dit, cpu_lin, mc, x + (size_t)m0 * (size_t)K, cpu_tmp);
            }
        }

        int skip_inval = (y_par_inval_ok && mc >= 16) ? 1 : 0;
        double npu_dt = tripi_npu_anima_wait_ex(dit->npu, skip_inval);
        if (npu_dt < 0.0) {
            return anima_fallback_linear_cpu(dit, cpu_lin, M, K, N_tot, x, y, stats);
        }
        if (stats) stats->npu_jobs++;

        /* Parallel invalidate + scatter NPU [mc, N_npu] (+ CPU [mc, N_cpu] if non-direct) into Y */
        float *y_npu = (float *)dit->npu_info.va_y_out;
        NpuScatterYCtx sc = {
            y + (size_t)m0 * (size_t)N_tot, y_npu,
            direct_q4t ? NULL : cpu_tmp,
            mc, N_npu, N_cpu, N_tot, skip_inval
        };
        if (mc >= 16) {
            anima_pool_run(dit->pool, npu_scatter_y_task, &sc);
        } else {
            npu_scatter_y_task(0, 1, &sc);
        }
        m0 += mc;
    }

    /* Prefetch next layer into opposite ping-pong SMMU slot right after MLP2 */
    if (mat_idx == TRIPI_ANIMA_MAT_MLP2 && layer + 1 < ANIMA_NL) {
        (void)tripi_npu_anima_prefetch_async(dit->npu, layer + 1);
    }
    return 0;
}

/* Small FP32 matvec: y[N] = W[N, K] * x[K] (4-row register-unrolled NEON) */
static void anima_matvec_f32(const float *w, int N, int K, const float *x, float *y) {
    int n = 0;
#if ANIMA_DIT_HAS_NEON
    for (; n + 4 <= N; n += 4) {
        const float *w0 = w + (size_t)(n + 0) * (size_t)K;
        const float *w1 = w + (size_t)(n + 1) * (size_t)K;
        const float *w2 = w + (size_t)(n + 2) * (size_t)K;
        const float *w3 = w + (size_t)(n + 3) * (size_t)K;
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
        int k = 0;
        for (; k + 4 <= K; k += 4) {
            float32x4_t xv = vld1q_f32(x + k);
            a0 = vfmaq_f32(a0, vld1q_f32(w0 + k), xv);
            a1 = vfmaq_f32(a1, vld1q_f32(w1 + k), xv);
            a2 = vfmaq_f32(a2, vld1q_f32(w2 + k), xv);
            a3 = vfmaq_f32(a3, vld1q_f32(w3 + k), xv);
        }
        float32x4_t p01 = vpaddq_f32(a0, a1);
        float32x4_t p23 = vpaddq_f32(a2, a3);
        float32x4_t sums = vpaddq_f32(p01, p23);
        float s[4];
        vst1q_f32(s, sums);
        for (; k < K; k++) {
            float xv = x[k];
            s[0] += w0[k] * xv; s[1] += w1[k] * xv;
            s[2] += w2[k] * xv; s[3] += w3[k] * xv;
        }
        y[n + 0] = s[0]; y[n + 1] = s[1]; y[n + 2] = s[2]; y[n + 3] = s[3];
    }
    for (; n < N; n++) {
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
#else
    for (; n < N; n++) {
        const float *wr = w + (size_t)n * (size_t)K;
        float sum = 0.0f;
        for (int k = 0; k < K; k++) sum += wr[k] * x[k];
        y[n] = sum;
    }
#endif
}

typedef struct {
    const float *w;
    const float *x;
    float       *y;
    int          N, K, M;
} AnimaMatmulF32Ctx;

static void anima_matmul_f32_task(int tid, int nt, void *arg) {
    const AnimaMatmulF32Ctx *c = (const AnimaMatmulF32Ctx *)arg;
    const int m0 = (tid * c->M) / nt;
    const int m1 = ((tid + 1) * c->M) / nt;
    for (int m = m0; m < m1; m++) {
        anima_matvec_f32(c->w, c->N, c->K,
                         c->x + (size_t)m * (size_t)c->K,
                         c->y + (size_t)m * (size_t)c->N);
    }
}

/* Parallel FP32 matmul: Y[M, N] = X[M, K] * W[N, K]^T */
static void anima_matmul_f32_par(AnimaPool *pool, const float *w, int N, int K, int M,
                                 const float *x, float *y) {
    AnimaMatmulF32Ctx ctx = { w, x, y, N, K, M };
    if (pool && M >= 32) {
        anima_pool_run(pool, anima_matmul_f32_task, &ctx);
    } else {
        anima_matmul_f32_task(0, 1, &ctx);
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

/* Compute AdaLN modulation from precomputed silu(emb_t): mod[out_dim] = w2 * (w1 * silu_t) + temb[:out_dim] */
static void anima_adaln_mod_precomp(const float *silu_t, const float *temb,
                                    const float *w1, const float *w2, int out_dim, float *mod_out) {
    float mid[ANIMA_ADALN];
    anima_matvec_f32(w1, ANIMA_ADALN, ANIMA_H, silu_t, mid);
    anima_matvec_f32(w2, out_dim, ANIMA_ADALN, mid, mod_out);
    int i = 0;
#if ANIMA_DIT_HAS_NEON
    for (; i + 4 <= out_dim; i += 4) {
        vst1q_f32(mod_out + i, vaddq_f32(vld1q_f32(mod_out + i), vld1q_f32(temb + i)));
    }
#endif
    for (; i < out_dim; i++) mod_out[i] += temb[i];
}

typedef struct {
    const float         *x;
    const float         *shift;
    const float         *scale;
    float               *out;
    int                  n_tokens;
    const TriPiExecutor *exec;
} AdaLnNormCtx;

static void adaln_norm_task(int tid, int nt, void *arg) {
    const AdaLnNormCtx *c = (const AdaLnNormCtx *)arg;
    int t0 = 0, t1 = 0;
    if (c->exec) tripi_executor_split_range(c->exec, tid, nt, c->n_tokens, 1, &t0, &t1);
    else { t0 = (tid * c->n_tokens) / nt; t1 = ((tid + 1) * c->n_tokens) / nt; }
#if ANIMA_DIT_HAS_NEON
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (int t = t0; t < t1; t++) {
        const float *xr = c->x + (size_t)t * ANIMA_H;
        float *yr = c->out + (size_t)t * ANIMA_H;
        float32x4_t sm0 = vdupq_n_f32(0.0f), sm1 = vdupq_n_f32(0.0f);
        for (int i = 0; i < ANIMA_H; i += 8) {
            sm0 = vaddq_f32(sm0, vld1q_f32(xr + i));
            sm1 = vaddq_f32(sm1, vld1q_f32(xr + i + 4));
        }
        float mean = vaddvq_f32(vaddq_f32(sm0, sm1)) * (1.0f / (float)ANIMA_H);
        float32x4_t vm = vdupq_n_f32(mean);
        float32x4_t sv0 = vdupq_n_f32(0.0f), sv1 = vdupq_n_f32(0.0f);
        for (int i = 0; i < ANIMA_H; i += 8) {
            float32x4_t d0 = vsubq_f32(vld1q_f32(xr + i), vm);
            float32x4_t d1 = vsubq_f32(vld1q_f32(xr + i + 4), vm);
            sv0 = vfmaq_f32(sv0, d0, d0);
            sv1 = vfmaq_f32(sv1, d1, d1);
        }
        float inv_std = 1.0f / sqrtf(vaddvq_f32(vaddq_f32(sv0, sv1)) * (1.0f / (float)ANIMA_H) + 1e-6f);
        float32x4_t vis = vdupq_n_f32(inv_std);
        for (int i = 0; i < ANIMA_H; i += 4) {
            float32x4_t xn = vmulq_f32(vsubq_f32(vld1q_f32(xr + i), vm), vis);
            float32x4_t sc = vaddq_f32(one, vld1q_f32(c->scale + i));
            float32x4_t sh = vld1q_f32(c->shift + i);
            vst1q_f32(yr + i, vfmaq_f32(sh, xn, sc));
        }
    }
#else
    for (int t = t0; t < t1; t++) {
        const float *xr = c->x + (size_t)t * ANIMA_H;
        float *yr = c->out + (size_t)t * ANIMA_H;
        float sum = 0.0f;
        for (int i = 0; i < ANIMA_H; i++) sum += xr[i];
        float mean = sum * (1.0f / (float)ANIMA_H);
        float var = 0.0f;
        for (int i = 0; i < ANIMA_H; i++) {
            float d = xr[i] - mean;
            var += d * d;
        }
        float inv_std = 1.0f / sqrtf(var * (1.0f / (float)ANIMA_H) + 1e-6f);
        for (int i = 0; i < ANIMA_H; i++) {
            yr[i] = (xr[i] - mean) * inv_std * (1.0f + c->scale[i]) + c->shift[i];
        }
    }
#endif
}

typedef struct {
    float               *x;
    const float         *y;
    const float         *gate;
    int                  n_tokens;
    const TriPiExecutor *exec;
} GateResCtx;

static void gate_res_task(int tid, int nt, void *arg) {
    const GateResCtx *c = (const GateResCtx *)arg;
    int t0 = 0, t1 = 0;
    if (c->exec) tripi_executor_split_range(c->exec, tid, nt, c->n_tokens, 1, &t0, &t1);
    else { t0 = (tid * c->n_tokens) / nt; t1 = ((tid + 1) * c->n_tokens) / nt; }
    for (int t = t0; t < t1; t++) {
        float *xr = c->x + (size_t)t * ANIMA_H;
        const float *yr = c->y + (size_t)t * ANIMA_H;
#if ANIMA_DIT_HAS_NEON
        for (int i = 0; i < ANIMA_H; i += 4) {
            float32x4_t xv = vld1q_f32(xr + i);
            float32x4_t yv = vld1q_f32(yr + i);
            float32x4_t gv = vld1q_f32(c->gate + i);
            vst1q_f32(xr + i, vfmaq_f32(xv, gv, yv));
        }
#else
        for (int i = 0; i < ANIMA_H; i++) xr[i] += c->gate[i] * yr[i];
#endif
    }
}

/* Vectorized exact-accuracy GELU(v) = 0.5 * v * (1 + erf(v / sqrt(2)))
 * Uses Abramowitz & Stegun 7.1.26 erfc(|u|) = poly(t) * exp(-u^2) (max err <= 3e-7)
 * with branch-free sign selection avoiding negative-tail cancellation. */
#if ANIMA_DIT_HAS_NEON
static inline float32x4_t anima_gelu_exact_f32x4(float32x4_t v) {
    const float32x4_t inv_sqrt2 = vdupq_n_f32(0.7071067811865475244f);
    const float32x4_t p_c       = vdupq_n_f32(0.3275911f);
    const float32x4_t a1        = vdupq_n_f32(0.254829592f);
    const float32x4_t a2        = vdupq_n_f32(-0.284496736f);
    const float32x4_t a3        = vdupq_n_f32(1.421413741f);
    const float32x4_t a4        = vdupq_n_f32(-1.453152027f);
    const float32x4_t a5        = vdupq_n_f32(1.061405429f);
    const float32x4_t one       = vdupq_n_f32(1.0f);
    const float32x4_t two       = vdupq_n_f32(2.0f);
    const float32x4_t half      = vdupq_n_f32(0.5f);
    const float32x4_t zero      = vdupq_n_f32(0.0f);
    const float32x4_t max_a     = vdupq_n_f32(6.0f);

    float32x4_t a_raw = vabsq_f32(vmulq_f32(v, inv_sqrt2));
    float32x4_t a = vminq_f32(a_raw, max_a);
    float32x4_t t = vdivq_f32(one, vfmaq_f32(one, p_c, a));
    float32x4_t poly = vfmaq_f32(a4, a5, t);
    poly = vfmaq_f32(a3, poly, t);
    poly = vfmaq_f32(a2, poly, t);
    poly = vfmaq_f32(a1, poly, t);
    poly = vmulq_f32(poly, t);
    float32x4_t e = vmulq_f32(poly, tripi_fast_exp_f32x4(vnegq_f32(vmulq_f32(a, a))));
    /* v >= 0: 0.5*v*(2 - erfc(|u|)); v < 0: 0.5*v*erfc(|u|); saturate |u| > 6 to match scalar */
    uint32x4_t ge_zero = vcgeq_f32(v, zero);
    float32x4_t fac = vbslq_f32(ge_zero, vsubq_f32(two, e), e);
    float32x4_t res = vmulq_f32(vmulq_f32(half, v), fac);
    float32x4_t sat = vbslq_f32(ge_zero, v, zero);
    return vbslq_f32(vcgtq_f32(a_raw, max_a), sat, res);
}
#endif

static inline float anima_gelu_exact_fast_f32(float v) {
    float a = fabsf(v * 0.7071067811865475244f);
    if (a > 6.0f) return (v >= 0.0f) ? v : 0.0f;
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    float e = poly * tripi_fast_exp_f32(-(a * a));
    return (v >= 0.0f) ? (0.5f * v * (2.0f - e)) : (0.5f * v * e);
}

typedef struct {
    float               *buf;
    size_t               n;
    const TriPiExecutor *exec;
} GeluCtx;

static void gelu_exact_task(int tid, int nt, void *arg) {
    const GeluCtx *c = (const GeluCtx *)arg;
    size_t i0, i1;
    if (c->exec && c->n <= (size_t)INT32_MAX) {
        int lo = 0, hi = 0;
        tripi_executor_split_range(c->exec, tid, nt, (int)c->n, 8, &lo, &hi);
        i0 = (size_t)lo;
        i1 = (size_t)hi;
    } else {
        i0 = ((size_t)tid * c->n) / (size_t)nt;
        i1 = ((size_t)(tid + 1) * c->n) / (size_t)nt;
    }
    float *b = c->buf;
    size_t i = i0;
#if ANIMA_DIT_HAS_NEON
    for (; i + 8u <= i1; i += 8u) {
        float32x4_t v0 = vld1q_f32(b + i);
        float32x4_t v1 = vld1q_f32(b + i + 4u);
        vst1q_f32(b + i,      anima_gelu_exact_f32x4(v0));
        vst1q_f32(b + i + 4u, anima_gelu_exact_f32x4(v1));
    }
    for (; i + 4u <= i1; i += 4u) {
        vst1q_f32(b + i, anima_gelu_exact_f32x4(vld1q_f32(b + i)));
    }
#endif
    for (; i < i1; i++) {
        b[i] = anima_gelu_exact_fast_f32(b[i]);
    }
}

/* Parallel per-head RMSNorm for cross-attention Q [n_tokens, ANIMA_H] */
typedef struct {
    float               *q;
    const float         *q_norm;
    int                  n_tokens;
    const TriPiExecutor *exec;
} CaQNormCtx;

static void ca_q_norm_task(int tid, int nt, void *arg) {
    const CaQNormCtx *c = (const CaQNormCtx *)arg;
    int t0 = 0, t1 = 0;
    if (c->exec) tripi_executor_split_range(c->exec, tid, nt, c->n_tokens, 1, &t0, &t1);
    else { t0 = (tid * c->n_tokens) / nt; t1 = ((tid + 1) * c->n_tokens) / nt; }
    for (int t = t0; t < t1; t++) {
        float *qt = c->q + (size_t)t * ANIMA_H;
        for (int h = 0; h < ANIMA_NH; h++) {
            anima_rmsnorm_vec(qt + h * ANIMA_HD, c->q_norm, ANIMA_HD, 1e-6f, qt + h * ANIMA_HD);
        }
    }
}

/* Split fused QKV [B*M, 6144] -> Q [B*M, 2048] + either FP32 K/V (GPU path) or
 * direct head-major 16-bit K/V [B, NH, M, HD] (FP16 or BF16 on CPU path, skipping buf_k/buf_v traffic!). */
typedef struct {
    const float         *qkv;
    const float         *q_norm;
    const float         *k_norm;
    const float         *rope_cos;
    const float         *rope_sin;
    float               *q_out;
    float               *k_out;     /* Non-NULL on GPU path */
    float               *v_out;     /* Non-NULL on GPU path */
    uint16_t            *k_hm_out;  /* Non-NULL on direct CPU head-major path */
    uint16_t            *v_hm_out;  /* Non-NULL on direct CPU head-major path */
    int                  use_bf16;  /* 1 = emit bfloat16_t in k_hm_out/v_hm_out, 0 = FP16 */
    int                  B, M;
    const TriPiExecutor *exec;
} QkvPrepCtx;

static inline void anima_store_128_to_u16(const float *src, uint16_t *dst, int as_bf16) {
#if ANIMA_DIT_HAS_BFMMLA
    if (as_bf16) {
        bfloat16_t *bd = (bfloat16_t *)dst;
        for (int d = 0; d < ANIMA_HD; d += 8) {
            bfloat16x8_t v = vcombine_bf16(vcvt_bf16_f32(vld1q_f32(src + d)),
                                           vcvt_bf16_f32(vld1q_f32(src + d + 4)));
            vst1q_bf16(bd + d, v);
        }
        return;
    }
#endif
#if ANIMA_DIT_HAS_NEON
    if (!as_bf16) {
        __fp16 *hd = (__fp16 *)dst;
        for (int d = 0; d < ANIMA_HD; d += 8) {
            vst1q_f16(hd + d, vcombine_f16(vcvt_f16_f32(vld1q_f32(src + d)),
                                           vcvt_f16_f32(vld1q_f32(src + d + 4))));
        }
        return;
    }
#endif
    if (as_bf16) {
        for (int d = 0; d < ANIMA_HD; d++) dst[d] = f32_to_bf16(src[d]);
    } else {
        for (int d = 0; d < ANIMA_HD; d++) dst[d] = f32_to_f16_bits(src[d]);
    }
}

static void qkv_prep_task(int tid, int nt, void *arg) {
    const QkvPrepCtx *c = (const QkvPrepCtx *)arg;
    int tot = c->B * c->M;
    int t0 = 0, t1 = 0;
    if (c->exec) tripi_executor_split_range(c->exec, tid, nt, tot, 1, &t0, &t1);
    else { t0 = (tid * tot) / nt; t1 = ((tid + 1) * tot) / nt; }
    const int M = c->M;
    const bool direct_hm = (c->k_hm_out != NULL && c->v_hm_out != NULL);

    for (int t = t0; t < t1; t++) {
        int b   = t / M;
        int pos = t - b * M;
        const float *src = c->qkv + (size_t)t * (3u * ANIMA_H);
        const float *qs = src;
        const float *ks = src + ANIMA_H;
        const float *vs = src + 2 * ANIMA_H;
        float *qd = c->q_out + (size_t)t * ANIMA_H;

        const float *rc = c->rope_cos + (size_t)pos * ANIMA_HD;
        const float *rs = c->rope_sin + (size_t)pos * ANIMA_HD;

        if (direct_hm) {
            uint16_t *kb_hm = c->k_hm_out + (size_t)b * (size_t)M * ANIMA_H;
            uint16_t *vb_hm = c->v_hm_out + (size_t)b * (size_t)M * ANIMA_H;
            float kh_tmp[ANIMA_HD];
            for (int h = 0; h < ANIMA_NH; h++) {
                float *qh = qd + h * ANIMA_HD;
                anima_rmsnorm_vec(qs + h * ANIMA_HD, c->q_norm, ANIMA_HD, 1e-6f, qh);
                anima_rmsnorm_vec(ks + h * ANIMA_HD, c->k_norm, ANIMA_HD, 1e-6f, kh_tmp);
                tripi_rope_neox_head_f32(qh, rc, rs, ANIMA_HD);
                tripi_rope_neox_head_f32(kh_tmp, rc, rs, ANIMA_HD);
                uint16_t *kdst = kb_hm + ((size_t)h * (size_t)M + (size_t)pos) * ANIMA_HD;
                uint16_t *vdst = vb_hm + ((size_t)h * (size_t)M + (size_t)pos) * ANIMA_HD;
                anima_store_128_to_u16(kh_tmp, kdst, c->use_bf16);
                anima_store_128_to_u16(vs + h * ANIMA_HD, vdst, c->use_bf16);
            }
        } else {
            float *kd = c->k_out + (size_t)t * ANIMA_H;
            float *vd = c->v_out + (size_t)t * ANIMA_H;
            memcpy(vd, vs, ANIMA_H * sizeof(float));
            for (int h = 0; h < ANIMA_NH; h++) {
                float *qh = qd + h * ANIMA_HD;
                float *kh = kd + h * ANIMA_HD;
                anima_rmsnorm_vec(qs + h * ANIMA_HD, c->q_norm, ANIMA_HD, 1e-6f, qh);
                anima_rmsnorm_vec(ks + h * ANIMA_HD, c->k_norm, ANIMA_HD, 1e-6f, kh);
                tripi_rope_neox_head_f32(qh, rc, rs, ANIMA_HD);
                tripi_rope_neox_head_f32(kh, rc, rs, ANIMA_HD);
            }
        }
    }
}

/* ============================================================================
 * Bidirectional 2D-Blocked Flash-Attention (Zero O(M^2) Buffer, ARM64 NEON/BFMMLA)
 *
 * Cuts the 2.66 TB FP16 K/V sweep at 896x1152 via:
 *   - 2D query-panel x key-panel blocking (BQ=16 FP32 / BQ=32 BFMMLA, BK=64)
 *   - 4x4 register-blocked Q@K^T + register-resident P@V (zero inner-loop stack spills)
 *   - Optional/default ARMv9.2 BFMMLA Flash-Attention (TRIPI_ANIMA_ATTN_BF16=1/0)
 * ============================================================================ */

#if ANIMA_DIT_HAS_NEON
static inline float32x4_t anima_vexpq_f32(float32x4_t x) {
    return tripi_fast_exp_f32x4(x);
}
#endif

/* Transpose [M, NH, HD] FP32 -> head-major [NH, M, HD] FP16 or BF16 (used on GPU split path) */
typedef struct {
    const float *k_src;
    const float *v_src;
    uint16_t    *k_hm;
    uint16_t    *v_hm;
    int          M;
    int          use_bf16;
} KvTransposeCtx;

static void kv_transpose_hm_task(int tid, int nt, void *arg) {
    const KvTransposeCtx *c = (const KvTransposeCtx *)arg;
    const int M = c->M;
    for (int h = tid; h < ANIMA_NH; h += nt) {
        uint16_t *kh_base = c->k_hm + (size_t)h * (size_t)M * ANIMA_HD;
        uint16_t *vh_base = c->v_hm + (size_t)h * (size_t)M * ANIMA_HD;
        for (int m = 0; m < M; m++) {
            const float *ks = c->k_src + (size_t)m * ANIMA_H + (size_t)h * ANIMA_HD;
            const float *vs = c->v_src + (size_t)m * ANIMA_H + (size_t)h * ANIMA_HD;
            anima_store_128_to_u16(ks, kh_base + (size_t)m * ANIMA_HD, c->use_bf16);
            anima_store_128_to_u16(vs, vh_base + (size_t)m * ANIMA_HD, c->use_bf16);
        }
    }
}

typedef struct {
    const float         *q;      /* [M_q, NH*HD] FP32 */
    const uint16_t      *k_hm;   /* [NH, M_k, HD] FP16 or BF16 head-major */
    const uint16_t      *v_hm;   /* [NH, M_k, HD] FP16 or BF16 head-major */
    float               *out;    /* [M_q, NH*HD] FP32 */
    int                  M_q, M_k;
    int                  first_head;
    int                  head_count;
    int                  is_bf16;
    float                scale;
    const uint16_t      *v_t_hm; /* Optional pre-transposed [NH, ceil(M_k/64), HD, 64] BF16 */
    const TriPiExecutor *exec;
} FlashAttnHmCtx;

#if ANIMA_DIT_HAS_BFMMLA
/* 8x8 uint16 transpose helper for fast V[cnt, 128] -> Vt[128, 64] BF16 transpose */
static inline void anima_transpose_u16_8x8(const uint16_t *src, int src_stride,
                                           uint16_t *dst, int dst_stride) {
    uint16x8_t r0 = vld1q_u16(src + 0 * src_stride), r1 = vld1q_u16(src + 1 * src_stride);
    uint16x8_t r2 = vld1q_u16(src + 2 * src_stride), r3 = vld1q_u16(src + 3 * src_stride);
    uint16x8_t r4 = vld1q_u16(src + 4 * src_stride), r5 = vld1q_u16(src + 5 * src_stride);
    uint16x8_t r6 = vld1q_u16(src + 6 * src_stride), r7 = vld1q_u16(src + 7 * src_stride);

    uint16x8_t t0 = vtrn1q_u16(r0, r1), t1 = vtrn2q_u16(r0, r1);
    uint16x8_t t2 = vtrn1q_u16(r2, r3), t3 = vtrn2q_u16(r2, r3);
    uint16x8_t t4 = vtrn1q_u16(r4, r5), t5 = vtrn2q_u16(r4, r5);
    uint16x8_t t6 = vtrn1q_u16(r6, r7), t7 = vtrn2q_u16(r6, r7);

    uint32x4_t u0 = vtrn1q_u32(vreinterpretq_u32_u16(t0), vreinterpretq_u32_u16(t2));
    uint32x4_t u1 = vtrn1q_u32(vreinterpretq_u32_u16(t1), vreinterpretq_u32_u16(t3));
    uint32x4_t u2 = vtrn2q_u32(vreinterpretq_u32_u16(t0), vreinterpretq_u32_u16(t2));
    uint32x4_t u3 = vtrn2q_u32(vreinterpretq_u32_u16(t1), vreinterpretq_u32_u16(t3));
    uint32x4_t u4 = vtrn1q_u32(vreinterpretq_u32_u16(t4), vreinterpretq_u32_u16(t6));
    uint32x4_t u5 = vtrn1q_u32(vreinterpretq_u32_u16(t5), vreinterpretq_u32_u16(t7));
    uint32x4_t u6 = vtrn2q_u32(vreinterpretq_u32_u16(t4), vreinterpretq_u32_u16(t6));
    uint32x4_t u7 = vtrn2q_u32(vreinterpretq_u32_u16(t5), vreinterpretq_u32_u16(t7));

    vst1q_u16(dst + 0 * dst_stride, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u0), vreinterpretq_u64_u32(u4))));
    vst1q_u16(dst + 1 * dst_stride, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u1), vreinterpretq_u64_u32(u5))));
    vst1q_u16(dst + 2 * dst_stride, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u2), vreinterpretq_u64_u32(u6))));
    vst1q_u16(dst + 3 * dst_stride, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u3), vreinterpretq_u64_u32(u7))));
    vst1q_u16(dst + 4 * dst_stride, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u0), vreinterpretq_u64_u32(u4))));
    vst1q_u16(dst + 5 * dst_stride, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u1), vreinterpretq_u64_u32(u5))));
    vst1q_u16(dst + 6 * dst_stride, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u2), vreinterpretq_u64_u32(u6))));
    vst1q_u16(dst + 7 * dst_stride, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u3), vreinterpretq_u64_u32(u7))));
}

/* Parallel pre-transpose of V_hm[NH, M_k, 128] -> V_t_hm[NH, ceil(M_k/64), 128, 64] ONCE per head,
 * eliminating redundant per-query-panel V transposes inside BFMMLA Flash-Attention. */
typedef struct {
    const uint16_t      *v_hm;
    uint16_t            *v_t_hm;
    int                  M_k;
    int                  first_head;
    int                  head_count;
    const TriPiExecutor *exec;
} VTransposeBk64Ctx;

static void v_transpose_bk64_task(int tid, int nt, void *arg) {
    const VTransposeBk64Ctx *c = (const VTransposeBk64Ctx *)arg;
    const int M_k = c->M_k;
    if (M_k <= 0 || c->head_count <= 0) return;
    const int n_kb = (M_k + ANIMA_FA_BK - 1) / ANIMA_FA_BK;
    const int total_units = c->head_count * n_kb;
    int u0 = 0, u1 = 0;
    if (c->exec) tripi_executor_split_range(c->exec, tid, nt, total_units, 1, &u0, &u1);
    else { u0 = (tid * total_units) / nt; u1 = ((tid + 1) * total_units) / nt; }

    for (int u = u0; u < u1; u++) {
        int h = c->first_head + (u / n_kb);
        int kbi = u % n_kb;
        int kb = kbi * ANIMA_FA_BK;
        int cnt = (M_k - kb < ANIMA_FA_BK) ? (M_k - kb) : ANIMA_FA_BK;
        int cnt4 = (cnt + 3) & ~3;
        const uint16_t *v_src = c->v_hm + ((size_t)h * (size_t)M_k + (size_t)kb) * ANIMA_HD;
        uint16_t *vt_dst = c->v_t_hm + ((size_t)h * (size_t)n_kb + (size_t)kbi) * ((size_t)ANIMA_HD * ANIMA_FA_BK);
        int j0 = 0;
#if ANIMA_DIT_HAS_NEON
        for (; j0 + 8 <= cnt; j0 += 8) {
            for (int d0 = 0; d0 < ANIMA_HD; d0 += 8) {
                anima_transpose_u16_8x8(v_src + (size_t)j0 * ANIMA_HD + d0, ANIMA_HD,
                                        vt_dst + (size_t)d0 * ANIMA_FA_BK + j0, ANIMA_FA_BK);
            }
        }
#endif
        if (j0 < cnt4) {
            for (int d = 0; d < ANIMA_HD; d++) {
                for (int j = j0; j < cnt; j++) {
                    vt_dst[(size_t)d * ANIMA_FA_BK + j] = v_src[(size_t)j * ANIMA_HD + d];
                }
                for (int j = cnt; j < cnt4; j++) {
                    vt_dst[(size_t)d * ANIMA_FA_BK + j] = 0u;
                }
            }
        }
    }
}
#endif /* ANIMA_DIT_HAS_BFMMLA */

static inline void anima_u16_tile_to_f32(const uint16_t *src, int cnt, int is_bf16, float dst[][ANIMA_HD]) {
    for (int j = 0; j < cnt; j++) {
        const uint16_t *s = src + (size_t)j * ANIMA_HD;
        float *d = dst[j];
#if ANIMA_DIT_HAS_NEON
        if (is_bf16) {
            for (int k = 0; k < ANIMA_HD; k += 8) {
                uint16x8_t b = vld1q_u16(s + k);
                vst1q_f32(d + k,     vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16)));
                vst1q_f32(d + k + 4, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(b), 16)));
            }
        } else {
            const __fp16 *sh = (const __fp16 *)s;
            for (int k = 0; k < ANIMA_HD; k += 8) {
                float16x8_t h8 = vld1q_f16(sh + k);
                vst1q_f32(d + k,     vcvt_f32_f16(vget_low_f16(h8)));
                vst1q_f32(d + k + 4, vcvt_high_f32_f16(h8));
            }
        }
#else
        if (is_bf16) {
            for (int k = 0; k < ANIMA_HD; k++) d[k] = bf16_to_f32(s[k]);
        } else {
            for (int k = 0; k < ANIMA_HD; k++) d[k] = f16_bits_to_f32(s[k]);
        }
#endif
    }
}

#define ANIMA_FA_BQ_F32 16

/* 2D-blocked FP32 NEON Flash-Attention (BQ=16 queries x BK=64 keys in L1D, 4x4 reg-blocked) */
static void flash_attn_hm_f32_task(int tid, int nt, void *arg) {
    const FlashAttnHmCtx *c = (const FlashAttnHmCtx *)arg;
    const int nq_panels = (c->M_q + ANIMA_FA_BQ_F32 - 1) / ANIMA_FA_BQ_F32;
    const int total_units = c->head_count * nq_panels;
    int u0 = 0, u1 = 0;
    if (c->exec) tripi_executor_split_range(c->exec, tid, nt, total_units, 1, &u0, &u1);
    else { u0 = (tid * total_units) / nt; u1 = ((tid + 1) * total_units) / nt; }
    const float scale = c->scale;
    const int M_k = c->M_k;

    float q_tile[ANIMA_FA_BQ_F32][ANIMA_HD];
    float acc[ANIMA_FA_BQ_F32][ANIMA_HD];
    float kv_tile[ANIMA_FA_BK][ANIMA_HD];
    float scores[ANIMA_FA_BQ_F32][ANIMA_FA_BK];

    for (int u = u0; u < u1; u++) {
        int h = c->first_head + (u / nq_panels);
        int q_base = (u % nq_panels) * ANIMA_FA_BQ_F32;
        int mc = (c->M_q - q_base < ANIMA_FA_BQ_F32) ? (c->M_q - q_base) : ANIMA_FA_BQ_F32;

        for (int qi = 0; qi < mc; qi++) {
            memcpy(q_tile[qi],
                   c->q + (size_t)(q_base + qi) * ANIMA_H + (size_t)h * ANIMA_HD,
                   ANIMA_HD * sizeof(float));
        }
        memset(acc, 0, (size_t)mc * ANIMA_HD * sizeof(float));

        float m_run[ANIMA_FA_BQ_F32];
        float l_run[ANIMA_FA_BQ_F32];
        for (int qi = 0; qi < mc; qi++) { m_run[qi] = -1e30f; l_run[qi] = 0.0f; }

        const uint16_t *kh_base = c->k_hm + (size_t)h * (size_t)M_k * ANIMA_HD;
        const uint16_t *vh_base = c->v_hm + (size_t)h * (size_t)M_k * ANIMA_HD;

        for (int kb = 0; kb < M_k; kb += ANIMA_FA_BK) {
            int cnt = (M_k - kb < ANIMA_FA_BK) ? (M_k - kb) : ANIMA_FA_BK;
            float tmax[ANIMA_FA_BQ_F32];
            for (int qi = 0; qi < mc; qi++) tmax[qi] = -1e30f;

            /* 1. Convert BK=64 K rows ONCE to L1-resident FP32, reused across all mc <= 16 queries */
            anima_u16_tile_to_f32(kh_base + (size_t)kb * ANIMA_HD, cnt, c->is_bf16, kv_tile);

#if ANIMA_DIT_HAS_NEON
            const float32x4_t vscale = vdupq_n_f32(scale);
            int q0 = 0;
            for (; q0 + 4 <= mc; q0 += 4) {
                const float *qp0 = q_tile[q0 + 0], *qp1 = q_tile[q0 + 1];
                const float *qp2 = q_tile[q0 + 2], *qp3 = q_tile[q0 + 3];
                int j = 0;
                for (; j + 4 <= cnt; j += 4) {
                    const float *kp0 = kv_tile[j + 0], *kp1 = kv_tile[j + 1];
                    const float *kp2 = kv_tile[j + 2], *kp3 = kv_tile[j + 3];
                    float32x4_t s00 = vdupq_n_f32(0.0f), s01 = vdupq_n_f32(0.0f), s02 = vdupq_n_f32(0.0f), s03 = vdupq_n_f32(0.0f);
                    float32x4_t s10 = vdupq_n_f32(0.0f), s11 = vdupq_n_f32(0.0f), s12 = vdupq_n_f32(0.0f), s13 = vdupq_n_f32(0.0f);
                    float32x4_t s20 = vdupq_n_f32(0.0f), s21 = vdupq_n_f32(0.0f), s22 = vdupq_n_f32(0.0f), s23 = vdupq_n_f32(0.0f);
                    float32x4_t s30 = vdupq_n_f32(0.0f), s31 = vdupq_n_f32(0.0f), s32 = vdupq_n_f32(0.0f), s33 = vdupq_n_f32(0.0f);
                    for (int d = 0; d < ANIMA_HD; d += 4) {
                        float32x4_t qv0 = vld1q_f32(qp0 + d), qv1 = vld1q_f32(qp1 + d);
                        float32x4_t qv2 = vld1q_f32(qp2 + d), qv3 = vld1q_f32(qp3 + d);
                        float32x4_t kv0 = vld1q_f32(kp0 + d), kv1 = vld1q_f32(kp1 + d);
                        float32x4_t kv2 = vld1q_f32(kp2 + d), kv3 = vld1q_f32(kp3 + d);
                        s00 = vfmaq_f32(s00, qv0, kv0); s01 = vfmaq_f32(s01, qv0, kv1);
                        s02 = vfmaq_f32(s02, qv0, kv2); s03 = vfmaq_f32(s03, qv0, kv3);
                        s10 = vfmaq_f32(s10, qv1, kv0); s11 = vfmaq_f32(s11, qv1, kv1);
                        s12 = vfmaq_f32(s12, qv1, kv2); s13 = vfmaq_f32(s13, qv1, kv3);
                        s20 = vfmaq_f32(s20, qv2, kv0); s21 = vfmaq_f32(s21, qv2, kv1);
                        s22 = vfmaq_f32(s22, qv2, kv2); s23 = vfmaq_f32(s23, qv2, kv3);
                        s30 = vfmaq_f32(s30, qv3, kv0); s31 = vfmaq_f32(s31, qv3, kv1);
                        s32 = vfmaq_f32(s32, qv3, kv2); s33 = vfmaq_f32(s33, qv3, kv3);
                    }
                    float32x4_t r0 = vmulq_f32(vpaddq_f32(vpaddq_f32(s00, s01), vpaddq_f32(s02, s03)), vscale);
                    float32x4_t r1 = vmulq_f32(vpaddq_f32(vpaddq_f32(s10, s11), vpaddq_f32(s12, s13)), vscale);
                    float32x4_t r2 = vmulq_f32(vpaddq_f32(vpaddq_f32(s20, s21), vpaddq_f32(s22, s23)), vscale);
                    float32x4_t r3 = vmulq_f32(vpaddq_f32(vpaddq_f32(s30, s31), vpaddq_f32(s32, s33)), vscale);
                    vst1q_f32(scores[q0 + 0] + j, r0);
                    vst1q_f32(scores[q0 + 1] + j, r1);
                    vst1q_f32(scores[q0 + 2] + j, r2);
                    vst1q_f32(scores[q0 + 3] + j, r3);
                    float mx0 = vmaxvq_f32(r0); if (mx0 > tmax[q0 + 0]) tmax[q0 + 0] = mx0;
                    float mx1 = vmaxvq_f32(r1); if (mx1 > tmax[q0 + 1]) tmax[q0 + 1] = mx1;
                    float mx2 = vmaxvq_f32(r2); if (mx2 > tmax[q0 + 2]) tmax[q0 + 2] = mx2;
                    float mx3 = vmaxvq_f32(r3); if (mx3 > tmax[q0 + 3]) tmax[q0 + 3] = mx3;
                }
                for (; j < cnt; j++) {
                    const float *kp = kv_tile[j];
                    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                    for (int d = 0; d < ANIMA_HD; d += 4) {
                        float32x4_t kv = vld1q_f32(kp + d);
                        a0 = vfmaq_f32(a0, vld1q_f32(qp0 + d), kv);
                        a1 = vfmaq_f32(a1, vld1q_f32(qp1 + d), kv);
                        a2 = vfmaq_f32(a2, vld1q_f32(qp2 + d), kv);
                        a3 = vfmaq_f32(a3, vld1q_f32(qp3 + d), kv);
                    }
                    float sv0 = vaddvq_f32(a0) * scale; scores[q0 + 0][j] = sv0; if (sv0 > tmax[q0 + 0]) tmax[q0 + 0] = sv0;
                    float sv1 = vaddvq_f32(a1) * scale; scores[q0 + 1][j] = sv1; if (sv1 > tmax[q0 + 1]) tmax[q0 + 1] = sv1;
                    float sv2 = vaddvq_f32(a2) * scale; scores[q0 + 2][j] = sv2; if (sv2 > tmax[q0 + 2]) tmax[q0 + 2] = sv2;
                    float sv3 = vaddvq_f32(a3) * scale; scores[q0 + 3][j] = sv3; if (sv3 > tmax[q0 + 3]) tmax[q0 + 3] = sv3;
                }
            }
            for (; q0 < mc; q0++) {
                const float *qp = q_tile[q0];
                for (int j = 0; j < cnt; j++) {
                    const float *kp = kv_tile[j];
                    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                    for (int d = 0; d < ANIMA_HD; d += 8) {
                        a0 = vfmaq_f32(a0, vld1q_f32(qp + d),     vld1q_f32(kp + d));
                        a1 = vfmaq_f32(a1, vld1q_f32(qp + d + 4), vld1q_f32(kp + d + 4));
                    }
                    float sv = vaddvq_f32(vaddq_f32(a0, a1)) * scale;
                    scores[q0][j] = sv;
                    if (sv > tmax[q0]) tmax[q0] = sv;
                }
            }
#else
            for (int qi = 0; qi < mc; qi++) {
                const float *qp = q_tile[qi];
                for (int j = 0; j < cnt; j++) {
                    const float *kp = kv_tile[j];
                    float dot = 0.0f;
                    for (int d = 0; d < ANIMA_HD; d++) dot += qp[d] * kp[d];
                    float sv = dot * scale;
                    scores[qi][j] = sv;
                    if (sv > tmax[qi]) tmax[qi] = sv;
                }
            }
#endif

            /* 2. Online softmax rescale + vectorized expf */
            for (int qi = 0; qi < mc; qi++) {
                float nm = (kb == 0) ? tmax[qi] : ((tmax[qi] > m_run[qi]) ? tmax[qi] : m_run[qi]);
                if (kb > 0 && nm > m_run[qi]) {
                    float alpha = expf(m_run[qi] - nm);
#if ANIMA_DIT_HAS_NEON
                    float32x4_t va = vdupq_n_f32(alpha);
                    for (int d = 0; d < ANIMA_HD; d += 4) {
                        vst1q_f32(acc[qi] + d, vmulq_f32(vld1q_f32(acc[qi] + d), va));
                    }
#else
                    for (int d = 0; d < ANIMA_HD; d++) acc[qi][d] *= alpha;
#endif
                    l_run[qi] *= alpha;
                }
                m_run[qi] = nm;

                int j = 0;
#if ANIMA_DIT_HAS_NEON
                float32x4_t vnm = vdupq_n_f32(nm);
                for (; j + 4 <= cnt; j += 4) {
                    float32x4_t w4 = anima_vexpq_f32(vsubq_f32(vld1q_f32(scores[qi] + j), vnm));
                    vst1q_f32(scores[qi] + j, w4);
                    l_run[qi] += vaddvq_f32(w4);
                }
#endif
                for (; j < cnt; j++) {
                    float w = expf(scores[qi][j] - nm);
                    scores[qi][j] = w;
                    l_run[qi] += w;
                }
            }

            /* 3. Convert BK=64 V rows ONCE + register-resident P@V accumulation (zero inner stack spills) */
            anima_u16_tile_to_f32(vh_base + (size_t)kb * ANIMA_HD, cnt, c->is_bf16, kv_tile);

#if ANIMA_DIT_HAS_NEON
            q0 = 0;
            for (; q0 + 4 <= mc; q0 += 4) {
                for (int d = 0; d < ANIMA_HD; d += 16) {
                    float32x4_t o00 = vld1q_f32(acc[q0 + 0] + d +  0), o01 = vld1q_f32(acc[q0 + 0] + d +  4);
                    float32x4_t o02 = vld1q_f32(acc[q0 + 0] + d +  8), o03 = vld1q_f32(acc[q0 + 0] + d + 12);
                    float32x4_t o10 = vld1q_f32(acc[q0 + 1] + d +  0), o11 = vld1q_f32(acc[q0 + 1] + d +  4);
                    float32x4_t o12 = vld1q_f32(acc[q0 + 1] + d +  8), o13 = vld1q_f32(acc[q0 + 1] + d + 12);
                    float32x4_t o20 = vld1q_f32(acc[q0 + 2] + d +  0), o21 = vld1q_f32(acc[q0 + 2] + d +  4);
                    float32x4_t o22 = vld1q_f32(acc[q0 + 2] + d +  8), o23 = vld1q_f32(acc[q0 + 2] + d + 12);
                    float32x4_t o30 = vld1q_f32(acc[q0 + 3] + d +  0), o31 = vld1q_f32(acc[q0 + 3] + d +  4);
                    float32x4_t o32 = vld1q_f32(acc[q0 + 3] + d +  8), o33 = vld1q_f32(acc[q0 + 3] + d + 12);
                    for (int j = 0; j < cnt; j++) {
                        const float *vp = kv_tile[j] + d;
                        float32x4_t v0 = vld1q_f32(vp +  0), v1 = vld1q_f32(vp +  4);
                        float32x4_t v2 = vld1q_f32(vp +  8), v3 = vld1q_f32(vp + 12);
                        float w0 = scores[q0 + 0][j], w1 = scores[q0 + 1][j];
                        float w2 = scores[q0 + 2][j], w3 = scores[q0 + 3][j];
                        o00 = vfmaq_n_f32(o00, v0, w0); o01 = vfmaq_n_f32(o01, v1, w0);
                        o02 = vfmaq_n_f32(o02, v2, w0); o03 = vfmaq_n_f32(o03, v3, w0);
                        o10 = vfmaq_n_f32(o10, v0, w1); o11 = vfmaq_n_f32(o11, v1, w1);
                        o12 = vfmaq_n_f32(o12, v2, w1); o13 = vfmaq_n_f32(o13, v3, w1);
                        o20 = vfmaq_n_f32(o20, v0, w2); o21 = vfmaq_n_f32(o21, v1, w2);
                        o22 = vfmaq_n_f32(o22, v2, w2); o23 = vfmaq_n_f32(o23, v3, w2);
                        o30 = vfmaq_n_f32(o30, v0, w3); o31 = vfmaq_n_f32(o31, v1, w3);
                        o32 = vfmaq_n_f32(o32, v2, w3); o33 = vfmaq_n_f32(o33, v3, w3);
                    }
                    vst1q_f32(acc[q0 + 0] + d +  0, o00); vst1q_f32(acc[q0 + 0] + d +  4, o01);
                    vst1q_f32(acc[q0 + 0] + d +  8, o02); vst1q_f32(acc[q0 + 0] + d + 12, o03);
                    vst1q_f32(acc[q0 + 1] + d +  0, o10); vst1q_f32(acc[q0 + 1] + d +  4, o11);
                    vst1q_f32(acc[q0 + 1] + d +  8, o12); vst1q_f32(acc[q0 + 1] + d + 12, o13);
                    vst1q_f32(acc[q0 + 2] + d +  0, o20); vst1q_f32(acc[q0 + 2] + d +  4, o21);
                    vst1q_f32(acc[q0 + 2] + d +  8, o22); vst1q_f32(acc[q0 + 2] + d + 12, o23);
                    vst1q_f32(acc[q0 + 3] + d +  0, o30); vst1q_f32(acc[q0 + 3] + d +  4, o31);
                    vst1q_f32(acc[q0 + 3] + d +  8, o32); vst1q_f32(acc[q0 + 3] + d + 12, o33);
                }
            }
            for (; q0 < mc; q0++) {
                for (int d = 0; d < ANIMA_HD; d += 16) {
                    float32x4_t o0 = vld1q_f32(acc[q0] + d +  0), o1 = vld1q_f32(acc[q0] + d +  4);
                    float32x4_t o2 = vld1q_f32(acc[q0] + d +  8), o3 = vld1q_f32(acc[q0] + d + 12);
                    for (int j = 0; j < cnt; j++) {
                        float w = scores[q0][j];
                        const float *vp = kv_tile[j] + d;
                        o0 = vfmaq_n_f32(o0, vld1q_f32(vp +  0), w);
                        o1 = vfmaq_n_f32(o1, vld1q_f32(vp +  4), w);
                        o2 = vfmaq_n_f32(o2, vld1q_f32(vp +  8), w);
                        o3 = vfmaq_n_f32(o3, vld1q_f32(vp + 12), w);
                    }
                    vst1q_f32(acc[q0] + d +  0, o0); vst1q_f32(acc[q0] + d +  4, o1);
                    vst1q_f32(acc[q0] + d +  8, o2); vst1q_f32(acc[q0] + d + 12, o3);
                }
            }
#else
            for (int qi = 0; qi < mc; qi++) {
                for (int j = 0; j < cnt; j++) {
                    float w = scores[qi][j];
                    const float *vp = kv_tile[j];
                    for (int d = 0; d < ANIMA_HD; d++) acc[qi][d] += w * vp[d];
                }
            }
#endif
        }

        for (int qi = 0; qi < mc; qi++) {
            float inv_l = (l_run[qi] > 0.0f) ? (1.0f / l_run[qi]) : 0.0f;
            float *oh = c->out + (size_t)(q_base + qi) * ANIMA_H + (size_t)h * ANIMA_HD;
#if ANIMA_DIT_HAS_NEON
            float32x4_t vil = vdupq_n_f32(inv_l);
            for (int d = 0; d < ANIMA_HD; d += 4) {
                vst1q_f32(oh + d, vmulq_f32(vld1q_f32(acc[qi] + d), vil));
            }
#else
            for (int d = 0; d < ANIMA_HD; d++) oh[d] = acc[qi][d] * inv_l;
#endif
        }
    }
}

#if ANIMA_DIT_HAS_BFMMLA
#define ANIMA_FA_BQ_BF16 32

static inline void anima_pack_m8_bf16_pairs(const float * restrict x_rows, int row_stride,
                                            int mc, int K, bfloat16_t * restrict dst) {
    const int nk4 = (K + 3) / 4;
    const int mpairs = (mc + 1) / 2;
    const float z4[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int p = 0; p < mpairs; p++) {
        const float *xa = x_rows + (size_t)(2 * p) * (size_t)row_stride;
        const float *xb = (2 * p + 1 < mc) ? (x_rows + (size_t)(2 * p + 1) * (size_t)row_stride) : NULL;
        bfloat16_t *pd = dst + (size_t)p * (size_t)nk4 * 8u;
        int g = 0;
        for (; g * 4 + 4 <= K; g++) {
            float32x4_t va = vld1q_f32(xa + g * 4);
            float32x4_t vb = xb ? vld1q_f32(xb + g * 4) : vld1q_f32(z4);
            vst1q_bf16(pd + (size_t)g * 8u, vcombine_bf16(vcvt_bf16_f32(va), vcvt_bf16_f32(vb)));
        }
        if (g < nk4) {
            float fa[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            float fb[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (int r = 0; r < 4 && g * 4 + r < K; r++) {
                fa[r] = xa[g * 4 + r];
                if (xb) fb[r] = xb[g * 4 + r];
            }
            vst1q_bf16(pd + (size_t)g * 8u,
                       vcombine_bf16(vcvt_bf16_f32(vld1q_f32(fa)), vcvt_bf16_f32(vld1q_f32(fb))));
        }
    }
}

/* Register-clean 8x8 BFMMLA microkernel (0 Q-register spills on GCC 16, 2x fewer X loads) */
static __attribute__((noinline)) void anima_bfmmla_8rows_m8(
    const bfloat16_t * restrict wb, int row_stride,
    const bfloat16_t * restrict x_pairs, int nk4, int mpairs,
    float out[8][8]
) {
    const bfloat16_t *w0 = wb + (size_t)0 * (size_t)row_stride;
    const bfloat16_t *w1 = wb + (size_t)1 * (size_t)row_stride;
    const bfloat16_t *w2 = wb + (size_t)2 * (size_t)row_stride;
    const bfloat16_t *w3 = wb + (size_t)3 * (size_t)row_stride;
    const bfloat16_t *w4 = wb + (size_t)4 * (size_t)row_stride;
    const bfloat16_t *w5 = wb + (size_t)5 * (size_t)row_stride;
    const bfloat16_t *w6 = wb + (size_t)6 * (size_t)row_stride;
    const bfloat16_t *w7 = wb + (size_t)7 * (size_t)row_stride;

    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
    float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
    float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
    float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);

    const bfloat16_t *xp0 = x_pairs;
    const bfloat16_t *xp1 = (mpairs >= 2) ? (x_pairs + (size_t)1 * (size_t)nk4 * 8u) : xp0;
    const bfloat16_t *xp2 = (mpairs >= 3) ? (x_pairs + (size_t)2 * (size_t)nk4 * 8u) : xp0;
    const bfloat16_t *xp3 = (mpairs >= 4) ? (x_pairs + (size_t)3 * (size_t)nk4 * 8u) : xp0;

    int g = 0;
    if (mpairs == 4) {
        for (; g + 2 <= nk4; g += 2) {
            size_t xo = (size_t)g * 8u, wo = (size_t)g * 4u;
            bfloat16x8_t x0l = vld1q_bf16(xp0 + xo), x0h = vld1q_bf16(xp0 + xo + 8u);
            bfloat16x8_t x1l = vld1q_bf16(xp1 + xo), x1h = vld1q_bf16(xp1 + xo + 8u);
            bfloat16x8_t x2l = vld1q_bf16(xp2 + xo), x2h = vld1q_bf16(xp2 + xo + 8u);
            bfloat16x8_t x3l = vld1q_bf16(xp3 + xo), x3h = vld1q_bf16(xp3 + xo + 8u);

            bfloat16x8_t ra = vld1q_bf16(w0 + wo), rb = vld1q_bf16(w1 + wo);
            bfloat16x8_t wl = vcombine_bf16(vget_low_bf16(ra), vget_low_bf16(rb));
            bfloat16x8_t wh = vcombine_bf16(vget_high_bf16(ra), vget_high_bf16(rb));
            c00 = vbfmmlaq_f32(c00, wl, x0l); c00 = vbfmmlaq_f32(c00, wh, x0h);
            c01 = vbfmmlaq_f32(c01, wl, x1l); c01 = vbfmmlaq_f32(c01, wh, x1h);
            c02 = vbfmmlaq_f32(c02, wl, x2l); c02 = vbfmmlaq_f32(c02, wh, x2h);
            c03 = vbfmmlaq_f32(c03, wl, x3l); c03 = vbfmmlaq_f32(c03, wh, x3h);

            ra = vld1q_bf16(w2 + wo); rb = vld1q_bf16(w3 + wo);
            wl = vcombine_bf16(vget_low_bf16(ra), vget_low_bf16(rb));
            wh = vcombine_bf16(vget_high_bf16(ra), vget_high_bf16(rb));
            c10 = vbfmmlaq_f32(c10, wl, x0l); c10 = vbfmmlaq_f32(c10, wh, x0h);
            c11 = vbfmmlaq_f32(c11, wl, x1l); c11 = vbfmmlaq_f32(c11, wh, x1h);
            c12 = vbfmmlaq_f32(c12, wl, x2l); c12 = vbfmmlaq_f32(c12, wh, x2h);
            c13 = vbfmmlaq_f32(c13, wl, x3l); c13 = vbfmmlaq_f32(c13, wh, x3h);

            ra = vld1q_bf16(w4 + wo); rb = vld1q_bf16(w5 + wo);
            wl = vcombine_bf16(vget_low_bf16(ra), vget_low_bf16(rb));
            wh = vcombine_bf16(vget_high_bf16(ra), vget_high_bf16(rb));
            c20 = vbfmmlaq_f32(c20, wl, x0l); c20 = vbfmmlaq_f32(c20, wh, x0h);
            c21 = vbfmmlaq_f32(c21, wl, x1l); c21 = vbfmmlaq_f32(c21, wh, x1h);
            c22 = vbfmmlaq_f32(c22, wl, x2l); c22 = vbfmmlaq_f32(c22, wh, x2h);
            c23 = vbfmmlaq_f32(c23, wl, x3l); c23 = vbfmmlaq_f32(c23, wh, x3h);

            ra = vld1q_bf16(w6 + wo); rb = vld1q_bf16(w7 + wo);
            wl = vcombine_bf16(vget_low_bf16(ra), vget_low_bf16(rb));
            wh = vcombine_bf16(vget_high_bf16(ra), vget_high_bf16(rb));
            c30 = vbfmmlaq_f32(c30, wl, x0l); c30 = vbfmmlaq_f32(c30, wh, x0h);
            c31 = vbfmmlaq_f32(c31, wl, x1l); c31 = vbfmmlaq_f32(c31, wh, x1h);
            c32 = vbfmmlaq_f32(c32, wl, x2l); c32 = vbfmmlaq_f32(c32, wh, x2h);
            c33 = vbfmmlaq_f32(c33, wl, x3l); c33 = vbfmmlaq_f32(c33, wh, x3h);
            __asm__ volatile("" : "+r"(g));
        }
        for (; g < nk4; g++) {
            size_t xo = (size_t)g * 8u, wo = (size_t)g * 4u;
            bfloat16x8_t x0 = vld1q_bf16(xp0 + xo), x1 = vld1q_bf16(xp1 + xo);
            bfloat16x8_t x2 = vld1q_bf16(xp2 + xo), x3 = vld1q_bf16(xp3 + xo);
            bfloat16x8_t wp = vcombine_bf16(vld1_bf16(w0 + wo), vld1_bf16(w1 + wo));
            c00 = vbfmmlaq_f32(c00, wp, x0); c01 = vbfmmlaq_f32(c01, wp, x1);
            c02 = vbfmmlaq_f32(c02, wp, x2); c03 = vbfmmlaq_f32(c03, wp, x3);
            wp = vcombine_bf16(vld1_bf16(w2 + wo), vld1_bf16(w3 + wo));
            c10 = vbfmmlaq_f32(c10, wp, x0); c11 = vbfmmlaq_f32(c11, wp, x1);
            c12 = vbfmmlaq_f32(c12, wp, x2); c13 = vbfmmlaq_f32(c13, wp, x3);
            wp = vcombine_bf16(vld1_bf16(w4 + wo), vld1_bf16(w5 + wo));
            c20 = vbfmmlaq_f32(c20, wp, x0); c21 = vbfmmlaq_f32(c21, wp, x1);
            c22 = vbfmmlaq_f32(c22, wp, x2); c23 = vbfmmlaq_f32(c23, wp, x3);
            wp = vcombine_bf16(vld1_bf16(w6 + wo), vld1_bf16(w7 + wo));
            c30 = vbfmmlaq_f32(c30, wp, x0); c31 = vbfmmlaq_f32(c31, wp, x1);
            c32 = vbfmmlaq_f32(c32, wp, x2); c33 = vbfmmlaq_f32(c33, wp, x3);
        }
    } else {
        for (; g < nk4; g++) {
            size_t xo = (size_t)g * 8u, wo = (size_t)g * 4u;
            bfloat16x8_t x0 = vld1q_bf16(xp0 + xo);
            bfloat16x8_t x1 = (mpairs >= 2) ? vld1q_bf16(xp1 + xo) : x0;
            bfloat16x8_t x2 = (mpairs >= 3) ? vld1q_bf16(xp2 + xo) : x0;
            bfloat16x8_t wp = vcombine_bf16(vld1_bf16(w0 + wo), vld1_bf16(w1 + wo));
            c00 = vbfmmlaq_f32(c00, wp, x0);
            if (mpairs >= 2) c01 = vbfmmlaq_f32(c01, wp, x1);
            if (mpairs >= 3) c02 = vbfmmlaq_f32(c02, wp, x2);
            wp = vcombine_bf16(vld1_bf16(w2 + wo), vld1_bf16(w3 + wo));
            c10 = vbfmmlaq_f32(c10, wp, x0);
            if (mpairs >= 2) c11 = vbfmmlaq_f32(c11, wp, x1);
            if (mpairs >= 3) c12 = vbfmmlaq_f32(c12, wp, x2);
            wp = vcombine_bf16(vld1_bf16(w4 + wo), vld1_bf16(w5 + wo));
            c20 = vbfmmlaq_f32(c20, wp, x0);
            if (mpairs >= 2) c21 = vbfmmlaq_f32(c21, wp, x1);
            if (mpairs >= 3) c22 = vbfmmlaq_f32(c22, wp, x2);
            wp = vcombine_bf16(vld1_bf16(w6 + wo), vld1_bf16(w7 + wo));
            c30 = vbfmmlaq_f32(c30, wp, x0);
            if (mpairs >= 2) c31 = vbfmmlaq_f32(c31, wp, x1);
            if (mpairs >= 3) c32 = vbfmmlaq_f32(c32, wp, x2);
            __asm__ volatile("" : "+r"(g));
        }
    }

    vst1q_f32(out[0],     vcombine_f32(vget_low_f32(c00),  vget_low_f32(c01)));
    vst1q_f32(out[1],     vcombine_f32(vget_high_f32(c00), vget_high_f32(c01)));
    vst1q_f32(out[2],     vcombine_f32(vget_low_f32(c10),  vget_low_f32(c11)));
    vst1q_f32(out[3],     vcombine_f32(vget_high_f32(c10), vget_high_f32(c11)));
    vst1q_f32(out[4],     vcombine_f32(vget_low_f32(c20),  vget_low_f32(c21)));
    vst1q_f32(out[5],     vcombine_f32(vget_high_f32(c20), vget_high_f32(c21)));
    vst1q_f32(out[6],     vcombine_f32(vget_low_f32(c30),  vget_low_f32(c31)));
    vst1q_f32(out[7],     vcombine_f32(vget_high_f32(c30), vget_high_f32(c31)));
    if (mpairs >= 3) {
        vst1q_f32(out[0] + 4, vcombine_f32(vget_low_f32(c02),  vget_low_f32(c03)));
        vst1q_f32(out[1] + 4, vcombine_f32(vget_high_f32(c02), vget_high_f32(c03)));
        vst1q_f32(out[2] + 4, vcombine_f32(vget_low_f32(c12),  vget_low_f32(c13)));
        vst1q_f32(out[3] + 4, vcombine_f32(vget_high_f32(c12), vget_high_f32(c13)));
        vst1q_f32(out[4] + 4, vcombine_f32(vget_low_f32(c22),  vget_low_f32(c23)));
        vst1q_f32(out[5] + 4, vcombine_f32(vget_high_f32(c22), vget_high_f32(c23)));
        vst1q_f32(out[6] + 4, vcombine_f32(vget_low_f32(c32),  vget_low_f32(c33)));
        vst1q_f32(out[7] + 4, vcombine_f32(vget_high_f32(c32), vget_high_f32(c33)));
    }
}

static __attribute__((noinline)) void anima_bfmmla_4rows_m8(
    const bfloat16_t * restrict w0, const bfloat16_t * restrict w1,
    const bfloat16_t * restrict w2, const bfloat16_t * restrict w3,
    const bfloat16_t * restrict x_pairs, int nk4, int mpairs,
    float o0[8], float o1[8], float o2[8], float o3[8]
) {
    tripi_bfmmla_4rows_m8(w0, w1, w2, w3, x_pairs, nk4, mpairs, o0, o1, o2, o3);
}

/* 2D-blocked ARMv9.2 BFMMLA Flash-Attention (BQ=32 queries x BK=64 keys, 8x8 register-clean BFMMLA,
 * pre-transposed V_t_hm support, FP32 online softmax + FP32 accumulation). */
static void flash_attn_hm_bf16_task(int tid, int nt, void *arg) {
    const FlashAttnHmCtx *c = (const FlashAttnHmCtx *)arg;
    const int nq_panels = (c->M_q + ANIMA_FA_BQ_BF16 - 1) / ANIMA_FA_BQ_BF16;
    const int total_units = c->head_count * nq_panels;
    int u0 = 0, u1 = 0;
    if (c->exec) tripi_executor_split_range(c->exec, tid, nt, total_units, 1, &u0, &u1);
    else { u0 = (tid * total_units) / nt; u1 = ((tid + 1) * total_units) / nt; }
    const float scale = c->scale;
    const int M_k = c->M_k;
    const int n_kb = (M_k + ANIMA_FA_BK - 1) / ANIMA_FA_BK;
    const int nk4_hd = ANIMA_HD / 4; /* 32 */

    bfloat16_t q_pack[4][4 * 32 * 8]; /* 32 queries x 128 dims = 8 KiB */
    bfloat16_t p_pack[4][4 * 16 * 8]; /* 32 queries x 64 keys  = 4 KiB */
    bfloat16_t v_t[ANIMA_HD][ANIMA_FA_BK]; /* Fallback only when c->v_t_hm == NULL */
    float scores[ANIMA_FA_BQ_BF16][ANIMA_FA_BK];
    float acc[ANIMA_FA_BQ_BF16][ANIMA_HD];

    for (int u = u0; u < u1; u++) {
        int h = c->first_head + (u / nq_panels);
        int q_base = (u % nq_panels) * ANIMA_FA_BQ_BF16;
        int mc_panel = (c->M_q - q_base < ANIMA_FA_BQ_BF16) ? (c->M_q - q_base) : ANIMA_FA_BQ_BF16;
        int n_qblks = (mc_panel + 7) / 8;
        int q_mc[4], q_mp[4];

        for (int bi = 0; bi < n_qblks; bi++) {
            int rem = mc_panel - bi * 8;
            q_mc[bi] = (rem < 8) ? rem : 8;
            q_mp[bi] = (q_mc[bi] + 1) / 2;
            const float *qb_ptr = c->q + (size_t)(q_base + bi * 8) * ANIMA_H + (size_t)h * ANIMA_HD;
            anima_pack_m8_bf16_pairs(qb_ptr, ANIMA_H, q_mc[bi], ANIMA_HD, q_pack[bi]);
        }

        memset(acc, 0, (size_t)mc_panel * ANIMA_HD * sizeof(float));
        float m_run[ANIMA_FA_BQ_BF16];
        float l_run[ANIMA_FA_BQ_BF16];
        for (int qi = 0; qi < mc_panel; qi++) { m_run[qi] = -1e30f; l_run[qi] = 0.0f; }

        const bfloat16_t *kh_base = (const bfloat16_t *)(c->k_hm + (size_t)h * (size_t)M_k * ANIMA_HD);
        const bfloat16_t *vh_base = (const bfloat16_t *)(c->v_hm + (size_t)h * (size_t)M_k * ANIMA_HD);
        const bfloat16_t *vt_head = c->v_t_hm
            ? (const bfloat16_t *)(c->v_t_hm + (size_t)h * (size_t)n_kb * ((size_t)ANIMA_HD * ANIMA_FA_BK))
            : NULL;

        for (int kb = 0; kb < M_k; kb += ANIMA_FA_BK) {
            int kbi = kb / ANIMA_FA_BK;
            int cnt = (M_k - kb < ANIMA_FA_BK) ? (M_k - kb) : ANIMA_FA_BK;
            int cnt4 = (cnt + 3) & ~3;
            int nk4_k = cnt4 / 4;
            float tmax[ANIMA_FA_BQ_BF16];
            for (int qi = 0; qi < mc_panel; qi++) tmax[qi] = -1e30f;

            /* 1. 8x8 BFMMLA Q @ K^T: each 8-key slab reused across all mc_panel <= 32 queries */
            int j = 0;
            for (; j + 8 <= cnt; j += 8) {
                const bfloat16_t *kbase = kh_base + (size_t)(kb + j) * ANIMA_HD;
                for (int bi = 0; bi < n_qblks; bi++) {
                    float out8[8][8];
                    anima_bfmmla_8rows_m8(kbase, ANIMA_HD, q_pack[bi], nk4_hd, q_mp[bi], out8);
                    int qoff = bi * 8;
                    int qn = q_mc[bi];
                    for (int qi = 0; qi < qn; qi++) {
                        float s0 = out8[0][qi] * scale, s1 = out8[1][qi] * scale;
                        float s2 = out8[2][qi] * scale, s3 = out8[3][qi] * scale;
                        float s4 = out8[4][qi] * scale, s5 = out8[5][qi] * scale;
                        float s6 = out8[6][qi] * scale, s7 = out8[7][qi] * scale;
                        float *sc = scores[qoff + qi] + j;
                        sc[0] = s0; sc[1] = s1; sc[2] = s2; sc[3] = s3;
                        sc[4] = s4; sc[5] = s5; sc[6] = s6; sc[7] = s7;
                        float m01 = (s0 > s1) ? s0 : s1;
                        float m23 = (s2 > s3) ? s2 : s3;
                        float m45 = (s4 > s5) ? s4 : s5;
                        float m67 = (s6 > s7) ? s6 : s7;
                        float m03 = (m01 > m23) ? m01 : m23;
                        float m47 = (m45 > m67) ? m45 : m67;
                        float mx  = (m03 > m47) ? m03 : m47;
                        if (mx > tmax[qoff + qi]) tmax[qoff + qi] = mx;
                    }
                }
            }
            for (; j < cnt; j += 4) {
                int jr = (cnt - j < 4) ? (cnt - j) : 4;
                const bfloat16_t *k0 = kh_base + (size_t)(kb + j + 0) * ANIMA_HD;
                const bfloat16_t *k1 = (jr > 1) ? (kh_base + (size_t)(kb + j + 1) * ANIMA_HD) : k0;
                const bfloat16_t *k2 = (jr > 2) ? (kh_base + (size_t)(kb + j + 2) * ANIMA_HD) : k0;
                const bfloat16_t *k3 = (jr > 3) ? (kh_base + (size_t)(kb + j + 3) * ANIMA_HD) : k0;
                for (int bi = 0; bi < n_qblks; bi++) {
                    float o0[8], o1[8], o2[8], o3[8];
                    anima_bfmmla_4rows_m8(k0, k1, k2, k3, q_pack[bi], nk4_hd, q_mp[bi], o0, o1, o2, o3);
                    int qoff = bi * 8;
                    int qn = q_mc[bi];
                    if (jr == 4) {
                        for (int qi = 0; qi < qn; qi++) {
                            float s0 = o0[qi] * scale, s1 = o1[qi] * scale;
                            float s2 = o2[qi] * scale, s3 = o3[qi] * scale;
                            scores[qoff + qi][j + 0] = s0;
                            scores[qoff + qi][j + 1] = s1;
                            scores[qoff + qi][j + 2] = s2;
                            scores[qoff + qi][j + 3] = s3;
                            float mx = (s0 > s1) ? s0 : s1;
                            float mx2 = (s2 > s3) ? s2 : s3;
                            if (mx2 > mx) mx = mx2;
                            if (mx > tmax[qoff + qi]) tmax[qoff + qi] = mx;
                        }
                    } else {
                        float *os[4] = { o0, o1, o2, o3 };
                        for (int qi = 0; qi < qn; qi++) {
                            for (int r = 0; r < jr; r++) {
                                float sv = os[r][qi] * scale;
                                scores[qoff + qi][j + r] = sv;
                                if (sv > tmax[qoff + qi]) tmax[qoff + qi] = sv;
                            }
                        }
                    }
                }
            }

            /* 2. Exact FP32 online softmax + vectorized expf */
            for (int qi = 0; qi < mc_panel; qi++) {
                float nm = (kb == 0) ? tmax[qi] : ((tmax[qi] > m_run[qi]) ? tmax[qi] : m_run[qi]);
                if (kb > 0 && nm > m_run[qi]) {
                    float alpha = expf(m_run[qi] - nm);
                    float32x4_t va = vdupq_n_f32(alpha);
                    for (int d = 0; d < ANIMA_HD; d += 4) {
                        vst1q_f32(acc[qi] + d, vmulq_f32(vld1q_f32(acc[qi] + d), va));
                    }
                    l_run[qi] *= alpha;
                }
                m_run[qi] = nm;

                float32x4_t vnm = vdupq_n_f32(nm);
                int jj = 0;
                for (; jj + 4 <= cnt; jj += 4) {
                    float32x4_t w4 = anima_vexpq_f32(vsubq_f32(vld1q_f32(scores[qi] + jj), vnm));
                    vst1q_f32(scores[qi] + jj, w4);
                    l_run[qi] += vaddvq_f32(w4);
                }
                for (; jj < cnt; jj++) {
                    float w = expf(scores[qi][jj] - nm);
                    scores[qi][jj] = w;
                    l_run[qi] += w;
                }
                for (; jj < cnt4; jj++) scores[qi][jj] = 0.0f;
            }

            /* 3. Pack P[mc_panel, cnt4] to BF16 pairs + bind pre-transposed V (or fallback transpose) */
            for (int bi = 0; bi < n_qblks; bi++) {
                anima_pack_m8_bf16_pairs(scores[bi * 8], ANIMA_FA_BK, q_mc[bi], cnt4, p_pack[bi]);
            }
            const bfloat16_t *vt_cur;
            if (vt_head) {
                vt_cur = vt_head + (size_t)kbi * ((size_t)ANIMA_HD * ANIMA_FA_BK);
            } else {
                const uint16_t *vu_base = (const uint16_t *)(vh_base + (size_t)kb * ANIMA_HD);
                uint16_t *vt_u16 = (uint16_t *)v_t;
                int j0 = 0;
                for (; j0 + 8 <= cnt; j0 += 8) {
                    for (int d0 = 0; d0 < ANIMA_HD; d0 += 8) {
                        anima_transpose_u16_8x8(vu_base + (size_t)j0 * ANIMA_HD + d0, ANIMA_HD,
                                                vt_u16 + (size_t)d0 * ANIMA_FA_BK + j0, ANIMA_FA_BK);
                    }
                }
                if (j0 < cnt4) {
                    for (int d = 0; d < ANIMA_HD; d++) {
                        for (int jj = j0; jj < cnt; jj++) {
                            vt_u16[(size_t)d * ANIMA_FA_BK + jj] = vu_base[(size_t)jj * ANIMA_HD + d];
                        }
                        for (int jj = cnt; jj < cnt4; jj++) {
                            vt_u16[(size_t)d * ANIMA_FA_BK + jj] = 0u;
                        }
                    }
                }
                vt_cur = &v_t[0][0];
            }

            /* 4. 8x8 BFMMLA P @ V: accumulate into FP32 acc[mc_panel][128] (128 is multiple of 8) */
            for (int d = 0; d < ANIMA_HD; d += 8) {
                const bfloat16_t *vbase = vt_cur + (size_t)d * ANIMA_FA_BK;
                for (int bi = 0; bi < n_qblks; bi++) {
                    float out8[8][8];
                    anima_bfmmla_8rows_m8(vbase, ANIMA_FA_BK, p_pack[bi], nk4_k, q_mp[bi], out8);
                    int qoff = bi * 8;
                    int qn = q_mc[bi];
                    for (int qi = 0; qi < qn; qi++) {
                        float *ad = acc[qoff + qi] + d;
                        ad[0] += out8[0][qi]; ad[1] += out8[1][qi];
                        ad[2] += out8[2][qi]; ad[3] += out8[3][qi];
                        ad[4] += out8[4][qi]; ad[5] += out8[5][qi];
                        ad[6] += out8[6][qi]; ad[7] += out8[7][qi];
                    }
                }
            }
        }

        for (int qi = 0; qi < mc_panel; qi++) {
            float inv_l = (l_run[qi] > 0.0f) ? (1.0f / l_run[qi]) : 0.0f;
            float32x4_t vil = vdupq_n_f32(inv_l);
            float *oh = c->out + (size_t)(q_base + qi) * ANIMA_H + (size_t)h * ANIMA_HD;
            for (int d = 0; d < ANIMA_HD; d += 4) {
                vst1q_f32(oh + d, vmulq_f32(vld1q_f32(acc[qi] + d), vil));
            }
        }
    }
}
#endif /* ANIMA_DIT_HAS_BFMMLA */

static void anima_run_flash_attn(AnimaPool *pool, const FlashAttnHmCtx *fa) {
#if ANIMA_DIT_HAS_BFMMLA
    if (fa->is_bf16) {
        anima_pool_run(pool, flash_attn_hm_bf16_task, (void *)fa);
        return;
    }
#endif
    anima_pool_run(pool, flash_attn_hm_f32_task, (void *)fa);
}

/* ============================================================================
 * Cross-Attention Precomputed K/V Cache (40 Layers x B x ctx_len x 2048 16-bit)
 * ============================================================================ */
typedef struct {
    int       B;
    int       ctx_len;
    int       is_bf16;
    int       b_is_zero[2];
    uint16_t *k_cache[ANIMA_NL][2];
    uint16_t *v_cache[ANIMA_NL][2];
    uint16_t *vt_cache[ANIMA_NL][2];
} AnimaCrossKvCache;

static void anima_cross_kv_free(AnimaCrossKvCache *kv) {
    if (!kv) return;
    for (int l = 0; l < ANIMA_NL; l++) {
        for (int b = 0; b < 2; b++) {
            free(kv->k_cache[l][b]);  kv->k_cache[l][b]  = NULL;
            free(kv->v_cache[l][b]);  kv->v_cache[l][b]  = NULL;
            free(kv->vt_cache[l][b]); kv->vt_cache[l][b] = NULL;
        }
    }
}

typedef struct {
    const float *tmp_k;
    const float *tmp_v;
    const float *k_norm;
    uint16_t    *k_dst;
    uint16_t    *v_dst;
    int          ctx_len;
    int          is_bf16;
} CrossKvPackCtx;

static void cross_kv_pack_task(int tid, int nt, void *arg) {
    const CrossKvPackCtx *c = (const CrossKvPackCtx *)arg;
    const int s0 = (tid * c->ctx_len) / nt;
    const int s1 = ((tid + 1) * c->ctx_len) / nt;
    float kn[ANIMA_HD];
    for (int s = s0; s < s1; s++) {
        const float *ks = c->tmp_k + (size_t)s * ANIMA_H;
        const float *vs = c->tmp_v + (size_t)s * ANIMA_H;
        for (int h = 0; h < ANIMA_NH; h++) {
            anima_rmsnorm_vec(ks + h * ANIMA_HD, c->k_norm, ANIMA_HD, 1e-6f, kn);
            uint16_t *kd = c->k_dst + ((size_t)h * (size_t)c->ctx_len + (size_t)s) * ANIMA_HD;
            uint16_t *vd = c->v_dst + ((size_t)h * (size_t)c->ctx_len + (size_t)s) * ANIMA_HD;
            anima_store_128_to_u16(kn, kd, c->is_bf16);
            anima_store_128_to_u16(vs + h * ANIMA_HD, vd, c->is_bf16);
        }
    }
}

static int anima_cross_kv_build(TriPiAnimaDit *dit, const float *ctx_b0, const float *ctx_b1,
                                int B, int ctx_len, AnimaCrossKvCache *kv) {
    memset(kv, 0, sizeof(*kv));
    kv->B = B;
    kv->ctx_len = ctx_len;
    kv->is_bf16 = dit->use_bf16_attn;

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
            kv->k_cache[l][b] = (uint16_t *)anima_alloc64(elems * sizeof(uint16_t));
            kv->v_cache[l][b] = (uint16_t *)anima_alloc64(elems * sizeof(uint16_t));
            if (!kv->k_cache[l][b] || !kv->v_cache[l][b]) {
                free(tmp_k); free(tmp_v);
                anima_cross_kv_free(kv);
                return -1;
            }
            anima_run_linear(dit, &blk->ca_k, ctx_len, ctxs[b], tmp_k);
            anima_run_linear(dit, &blk->ca_v, ctx_len, ctxs[b], tmp_v);
            CrossKvPackCtx pk = {
                tmp_k, tmp_v, blk->ca_k_norm,
                kv->k_cache[l][b], kv->v_cache[l][b], ctx_len, kv->is_bf16
            };
            anima_pool_run(dit->pool, cross_kv_pack_task, &pk);
#if ANIMA_DIT_HAS_BFMMLA
            if (kv->is_bf16) {
                size_t n_kb = ((size_t)ctx_len + (size_t)ANIMA_FA_BK - 1u) / (size_t)ANIMA_FA_BK;
                kv->vt_cache[l][b] = (uint16_t *)anima_alloc64(n_kb * (size_t)ANIMA_FA_BK * ANIMA_H * sizeof(uint16_t));
                if (!kv->vt_cache[l][b]) {
                    free(tmp_k); free(tmp_v);
                    anima_cross_kv_free(kv);
                    return -1;
                }
                VTransposeBk64Ctx vtc = {
                    kv->v_cache[l][b], kv->vt_cache[l][b], ctx_len, 0, ANIMA_NH,
                    dit->pool ? dit->pool->exec : NULL
                };
                anima_pool_run(dit->pool, v_transpose_bk64_task, &vtc);
            }
#endif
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
    const TriPiCpuTopo *topo = tripi_cpu_topo();
    int big_cpus[8] = { -1, -1, -1, -1, -1, -1, -1, -1 };
    const int *pin_ids = NULL;
    dit->caller_cpu = -1;
    if (topo && topo->valid && topo->n_big > 0) {
        for (int i = 0; i < 8; i++) {
            big_cpus[i] = (i < topo->n_big) ? topo->big[i] : topo->big[topo->n_big - 1];
        }
        pin_ids = big_cpus;
        dit->caller_cpu = topo->big[0];
    }
    dit->quant_mode = quant_mode;
    dit->pool = anima_pool_create(8, pin_ids);
#if ANIMA_DIT_HAS_BFMMLA
    {
        const char *bf_env = getenv("TRIPI_ANIMA_ATTN_BF16");
        dit->use_bf16_attn = (bf_env && bf_env[0] && atoi(bf_env) == 0) ? 0 : 1;
    }
#else
    dit->use_bf16_attn = 0;
#endif

    /* Optionally open Zhouyi V3 Direct-C NPU runtime (TNPU0005), auto-gated to prevent
     * low-share Q8 sync-tile regressions when 8x Cortex-A720 CPU Q8 is faster. */
    int use_npu = 0;
    uint64_t cpu_off[6] = {0}, cpu_sz[6] = {0};
    if (npu_cache_dir && npu_cache_dir[0]) {
        TriPiAnimaBundleHeader probe_hdr;
        char nerr[256] = {0};
        if (tripi_npu_anima_validate_dir(npu_cache_dir, &probe_hdr, nerr, sizeof(nerr)) == 0 &&
            anima_npu_should_enable(&probe_hdr, getenv("TRIPI_ANIMA_NPU_MODE"))) {
            dit->npu = tripi_npu_anima_open(npu_cache_dir, nerr, sizeof(nerr));
        }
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

    {
        TriPiExecAffGuard aff;
        tripi_executor_aff_guard_enter(dit->caller_cpu, &aff);
        anima_pool_run(dit->pool, anima_block_load_task, &lctx);
        tripi_executor_aff_guard_leave(&aff);
    }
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
    free(dit->buf_k_hm); free(dit->buf_v_hm); free(dit->buf_v_t_hm);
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
typedef struct {
    const float *latent_in;
    float       *patches;
    int          B, h_p, w_p, lat_h, lat_w;
} AnimaPatchifyCtx;

static void anima_patchify_task(int tid, int nt, void *arg) {
    const AnimaPatchifyCtx *c = (const AnimaPatchifyCtx *)arg;
    const int M = c->h_p * c->w_p;
    const int tot = c->B * M;
    const int t0 = (tid * tot) / nt;
    const int t1 = ((tid + 1) * tot) / nt;
    const size_t lat_plane = (size_t)c->lat_h * (size_t)c->lat_w;
    const size_t lat_b_stride = 16u * lat_plane;
    for (int idx = t0; idx < t1; idx++) {
        int b   = idx / M;
        int rem = idx - b * M;
        int py  = rem / c->w_p;
        int px  = rem - py * c->w_p;
        const float *lb = c->latent_in + (size_t)b * lat_b_stride;
        float *dst = c->patches + (size_t)idx * 68u;
        size_t r0 = (size_t)(2 * py + 0) * (size_t)c->lat_w + (size_t)(2 * px);
        size_t r1 = (size_t)(2 * py + 1) * (size_t)c->lat_w + (size_t)(2 * px);
        for (int ch = 0; ch < 16; ch++) {
            const float *cp = lb + (size_t)ch * lat_plane;
            dst[ch * 4 + 0] = cp[r0 + 0];
            dst[ch * 4 + 1] = cp[r0 + 1];
            dst[ch * 4 + 2] = cp[r1 + 0];
            dst[ch * 4 + 3] = cp[r1 + 1];
        }
        dst[64] = dst[65] = dst[66] = dst[67] = 0.0f;
    }
}

typedef struct {
    const float *proj_out;
    float       *vel_out;
    int          B, h_p, w_p, lat_h, lat_w;
} AnimaUnpatchifyCtx;

static void anima_unpatchify_task(int tid, int nt, void *arg) {
    const AnimaUnpatchifyCtx *c = (const AnimaUnpatchifyCtx *)arg;
    const int M = c->h_p * c->w_p;
    const int tot = c->B * M;
    const int t0 = (tid * tot) / nt;
    const int t1 = ((tid + 1) * tot) / nt;
    const size_t lat_plane = (size_t)c->lat_h * (size_t)c->lat_w;
    const size_t lat_b_stride = 16u * lat_plane;
    for (int idx = t0; idx < t1; idx++) {
        int b   = idx / M;
        int rem = idx - b * M;
        int py  = rem / c->w_p;
        int px  = rem - py * c->w_p;
        float *ob = c->vel_out + (size_t)b * lat_b_stride;
        const float *src = c->proj_out + (size_t)idx * 64u;
        for (int dy = 0; dy < 2; dy++) {
            for (int dx = 0; dx < 2; dx++) {
                const float *sp = src + (dy * 2 + dx) * 16;
                size_t off = (size_t)(2 * py + dy) * (size_t)c->lat_w + (size_t)(2 * px + dx);
                for (int ch = 0; ch < 16; ch++) {
                    ob[(size_t)ch * lat_plane + off] = sp[ch];
                }
            }
        }
    }
}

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
    {
        AnimaPatchifyCtx pctx = { latent_in, patches, B, h_p, w_p, lat_h, lat_w };
        if (tot_tok >= 256) anima_pool_run(dit->pool, anima_patchify_task, &pctx);
        else anima_patchify_task(0, 1, &pctx);
    }
    anima_matmul_f32_par(dit->pool, dit->x_emb_w, ANIMA_H, 68, tot_tok, patches, dit->buf_x);
    free(patches);

    /* 2. Timestep embedding + precompute silu(emb_t) once for all 121 AdaLN modulations */
    float t_proj[ANIMA_H], t_mid[ANIMA_H], temb[3 * ANIMA_H], emb_t[ANIMA_H], silu_emb_t[ANIMA_H];
    anima_timestep_embed(sigma, t_proj);
    anima_matvec_f32(dit->t_lin1_w, ANIMA_H, ANIMA_H, t_proj, t_mid);
    for (int i = 0; i < ANIMA_H; i++) t_mid[i] = t_mid[i] / (1.0f + expf(-t_mid[i]));
    anima_matvec_f32(dit->t_lin2_w, 3 * ANIMA_H, ANIMA_H, t_mid, temb);
    anima_rmsnorm_vec(t_proj, dit->t_norm_w, ANIMA_H, 1e-6f, emb_t);
    for (int i = 0; i < ANIMA_H; i++) silu_emb_t[i] = emb_t[i] / (1.0f + expf(-emb_t[i]));

    const TriPiExecutor *exec = dit->pool ? dit->pool->exec : NULL;

    /* 3. Optional TeaCache check on block 0 modulated input */
    int skip_blocks = 0;
    float *x_in_copy = NULL;
    if (teacache_thresh > 0.0f && tc_prev_mod && tc_prev_res && tc_accum && tc_has_prev) {
        float mod0[3 * ANIMA_H];
        anima_adaln_mod_precomp(silu_emb_t, temb, dit->blocks[0].adaln_sa_w1, dit->blocks[0].adaln_sa_w2, 3 * ANIMA_H, mod0);
        AdaLnNormCtx nc0 = { dit->buf_x, mod0, mod0 + ANIMA_H, dit->buf_norm, M, exec };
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
    const bool active_ca_b0 = !kv_cache->b_is_zero[0];
    const bool active_ca_b1 = (B > 1 && !kv_cache->b_is_zero[1]);
    const int ca_tok_off = (!active_ca_b0 && active_ca_b1) ? M : 0;
    const int ca_n_tok   = (active_ca_b0 ? M : 0) + (active_ca_b1 ? M : 0);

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
            anima_adaln_mod_precomp(silu_emb_t, temb, blk->adaln_sa_w1, blk->adaln_sa_w2, 3 * ANIMA_H, mod);
            AdaLnNormCtx nc1 = { dit->buf_x, mod, mod + ANIMA_H, dit->buf_norm, tot_tok, exec };
            anima_pool_run(dit->pool, adaln_norm_task, &nc1);

            double tg0 = anima_now_ms();
            if (anima_run_linear_npu(dit, l, TRIPI_ANIMA_MAT_QKV, &blk->sa_qkv, tot_tok, dit->buf_norm, dit->buf_qkv, stats) != 0) {
                free(x_in_copy);
                return -1;
            }
            if (stats) stats->gemm_ms += anima_now_ms() - tg0;

            const bool use_gpu_sa = (dit->gpu_attn.ready && dit->gpu_attn.enabled && M >= 256 && M <= 2048);
            QkvPrepCtx qp = {
                dit->buf_qkv, blk->sa_q_norm, blk->sa_k_norm, rope_cos, rope_sin,
                dit->buf_q,
                use_gpu_sa ? dit->buf_k : NULL,
                use_gpu_sa ? dit->buf_v : NULL,
                use_gpu_sa ? NULL : dit->buf_k_hm,
                use_gpu_sa ? NULL : dit->buf_v_hm,
                dit->use_bf16_attn,
                B, M, exec
            };
            anima_pool_run(dit->pool, qkv_prep_task, &qp);

            double ta0 = anima_now_ms();
            for (int b = 0; b < B; b++) {
                const float *qb = dit->buf_q + (size_t)b * (size_t)M * ANIMA_H;
                float       *ob = dit->buf_attn + (size_t)b * (size_t)M * ANIMA_H;
                if (!use_gpu_sa) {
                    const uint16_t *k_hm_b = dit->buf_k_hm + (size_t)b * (size_t)M * ANIMA_H;
                    const uint16_t *v_hm_b = dit->buf_v_hm + (size_t)b * (size_t)M * ANIMA_H;
                    const uint16_t *v_t_ptr = NULL;
#if ANIMA_DIT_HAS_BFMMLA
                    if (dit->use_bf16_attn && dit->buf_v_t_hm) {
                        VTransposeBk64Ctx vtc = { v_hm_b, dit->buf_v_t_hm, M, 0, ANIMA_NH, exec };
                        anima_pool_run(dit->pool, v_transpose_bk64_task, &vtc);
                        v_t_ptr = dit->buf_v_t_hm;
                    }
#endif
                    FlashAttnHmCtx fa = {
                        qb, k_hm_b, v_hm_b, ob, M, M, 0, ANIMA_NH, dit->use_bf16_attn, attn_scale,
                        v_t_ptr, exec
                    };
                    anima_run_flash_attn(dit->pool, &fa);
                } else {
                    const float *kb = dit->buf_k + (size_t)b * (size_t)M * ANIMA_H;
                    const float *vb = dit->buf_v + (size_t)b * (size_t)M * ANIMA_H;
                    int gpu_heads = 0;
                    int req_gh = 4;
                    const char *gh_env = getenv("TRIPI_ANIMA_GPU_HEADS");
                    if (gh_env && gh_env[0]) {
                        req_gh = atoi(gh_env);
                        if (req_gh < 1) req_gh = 1;
                        if (req_gh > ANIMA_NH) req_gh = ANIMA_NH;
                    }
                    uint32_t gpu_first_head = (uint32_t)(ANIMA_NH - req_gh);
                    if (dit->gpu_attn.enabled) {
                        if (dit->gpu_attn.submit(qb, kb, vb, (uint32_t)M, gpu_first_head, (uint32_t)req_gh, attn_scale) == 0) {
                            gpu_heads = req_gh;
                        } else {
                            dit->gpu_attn.enabled = 0;
                        }
                    }
                    KvTransposeCtx tc = { kb, vb, dit->buf_k_hm, dit->buf_v_hm, M, dit->use_bf16_attn };
                    anima_pool_run(dit->pool, kv_transpose_hm_task, &tc);
                    if (ANIMA_NH - gpu_heads > 0) {
                        const uint16_t *v_t_ptr = NULL;
#if ANIMA_DIT_HAS_BFMMLA
                        if (dit->use_bf16_attn && dit->buf_v_t_hm) {
                            VTransposeBk64Ctx vtc = { dit->buf_v_hm, dit->buf_v_t_hm, M, 0, ANIMA_NH - gpu_heads, exec };
                            anima_pool_run(dit->pool, v_transpose_bk64_task, &vtc);
                            v_t_ptr = dit->buf_v_t_hm;
                        }
#endif
                        FlashAttnHmCtx fa = {
                            qb, dit->buf_k_hm, dit->buf_v_hm, ob, M, M, 0, ANIMA_NH - gpu_heads,
                            dit->use_bf16_attn, attn_scale, v_t_ptr, exec
                        };
                        anima_run_flash_attn(dit->pool, &fa);
                    }
                    if (gpu_heads > 0) {
                        if (dit->gpu_attn.wait(ob, (uint32_t)M, gpu_first_head, (uint32_t)gpu_heads) == 0) {
                            if (stats) stats->gpu_attn_dispatches++;
                        } else {
                            dit->gpu_attn.enabled = 0;
                            FlashAttnHmCtx fa_fb = {
                                qb, dit->buf_k_hm, dit->buf_v_hm, ob, M, M, (int)gpu_first_head, gpu_heads,
                                dit->use_bf16_attn, attn_scale, NULL, exec
                            };
                            anima_run_flash_attn(dit->pool, &fa_fb);
                        }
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

            GateResCtx gr1 = { dit->buf_x, dit->buf_norm, mod + 2 * ANIMA_H, tot_tok, exec };
            anima_pool_run(dit->pool, gate_res_task, &gr1);

            /* --- 4b. Cross-Attention (exact skip of verified all-zero context branches; no CA bias) --- */
            if (ca_n_tok > 0) {
                float *ca_x_ptr    = dit->buf_x    + (size_t)ca_tok_off * ANIMA_H;
                float *ca_norm_ptr = dit->buf_norm + (size_t)ca_tok_off * ANIMA_H;
                float *ca_q_ptr    = dit->buf_q    + (size_t)ca_tok_off * ANIMA_H;
                float *ca_attn_ptr = dit->buf_attn + (size_t)ca_tok_off * ANIMA_H;

                anima_adaln_mod_precomp(silu_emb_t, temb, blk->adaln_ca_w1, blk->adaln_ca_w2, 3 * ANIMA_H, mod);
                AdaLnNormCtx nc2 = { ca_x_ptr, mod, mod + ANIMA_H, ca_norm_ptr, ca_n_tok, exec };
                anima_pool_run(dit->pool, adaln_norm_task, &nc2);

                tg0 = anima_now_ms();
                if (anima_run_linear_npu(dit, l, TRIPI_ANIMA_MAT_CAQ, &blk->ca_q, ca_n_tok, ca_norm_ptr, ca_q_ptr, stats) != 0) {
                    free(x_in_copy);
                    return -1;
                }
                if (stats) stats->gemm_ms += anima_now_ms() - tg0;

                /* Parallel per-head RMSNorm on cross-attn Q (active branches only) */
                CaQNormCtx cqn = { ca_q_ptr, blk->ca_q_norm, ca_n_tok, exec };
                anima_pool_run(dit->pool, ca_q_norm_task, &cqn);

                double tc0 = anima_now_ms();
                for (int b = 0; b < B; b++) {
                    if (kv_cache->b_is_zero[b]) continue;
                    const float *qb = dit->buf_q    + (size_t)b * (size_t)M * ANIMA_H;
                    float       *ob = dit->buf_attn + (size_t)b * (size_t)M * ANIMA_H;
                    FlashAttnHmCtx fa = {
                        qb, kv_cache->k_cache[l][b], kv_cache->v_cache[l][b],
                        ob, M, kv_cache->ctx_len, 0, ANIMA_NH, kv_cache->is_bf16, attn_scale,
                        kv_cache->vt_cache[l][b], exec
                    };
                    anima_run_flash_attn(dit->pool, &fa);
                }
                if (stats) stats->cross_attn_ms += anima_now_ms() - tc0;

                tg0 = anima_now_ms();
                if (anima_run_linear_npu(dit, l, TRIPI_ANIMA_MAT_CAO, &blk->ca_out, ca_n_tok, ca_attn_ptr, ca_norm_ptr, stats) != 0) {
                    free(x_in_copy);
                    return -1;
                }
                if (stats) stats->gemm_ms += anima_now_ms() - tg0;

                GateResCtx gr2 = { ca_x_ptr, ca_norm_ptr, mod + 2 * ANIMA_H, ca_n_tok, exec };
                anima_pool_run(dit->pool, gate_res_task, &gr2);
            }

            /* --- 4c. MLP (2048 -> 8192 -> 2048, exact vectorized GELU) --- */
            anima_adaln_mod_precomp(silu_emb_t, temb, blk->adaln_ff_w1, blk->adaln_ff_w2, 3 * ANIMA_H, mod);
            AdaLnNormCtx nc3 = { dit->buf_x, mod, mod + ANIMA_H, dit->buf_norm, tot_tok, exec };
            anima_pool_run(dit->pool, adaln_norm_task, &nc3);

            tg0 = anima_now_ms();
            if (anima_run_linear_npu(dit, l, TRIPI_ANIMA_MAT_MLP1, &blk->mlp_w1, tot_tok, dit->buf_norm, dit->buf_ff, stats) != 0) {
                free(x_in_copy);
                return -1;
            }
            GeluCtx gc = { dit->buf_ff, (size_t)tot_tok * ANIMA_FF, exec };
            anima_pool_run(dit->pool, gelu_exact_task, &gc);
            if (anima_run_linear_npu(dit, l, TRIPI_ANIMA_MAT_MLP2, &blk->mlp_w2, tot_tok, dit->buf_ff, dit->buf_norm, stats) != 0) {
                free(x_in_copy);
                return -1;
            }
            if (stats) stats->gemm_ms += anima_now_ms() - tg0;

            GateResCtx gr3 = { dit->buf_x, dit->buf_norm, mod + 2 * ANIMA_H, tot_tok, exec };
            anima_pool_run(dit->pool, gate_res_task, &gr3);
        }

        if (x_in_copy && tc_prev_res && tc_has_prev) {
            size_t ne = (size_t)tot_tok * ANIMA_H;
            for (size_t i = 0; i < ne; i++) tc_prev_res[i] = dit->buf_x[i] - x_in_copy[i];
            *tc_has_prev = 1;
            free(x_in_copy);
        }
    }

    /* 5. Final layer AdaLN + parallel linear [64, 2048] + parallel Cosmos unpatchify */
    float fmod[2 * ANIMA_H];
    anima_adaln_mod_precomp(silu_emb_t, temb, dit->final_adaln_w1, dit->final_adaln_w2, 2 * ANIMA_H, fmod);
    AdaLnNormCtx ncf = { dit->buf_x, fmod, fmod + ANIMA_H, dit->buf_norm, tot_tok, exec };
    anima_pool_run(dit->pool, adaln_norm_task, &ncf);

    float *proj_out = (float *)anima_alloc64((size_t)tot_tok * 64u * sizeof(float));
    if (!proj_out) return -1;
    anima_matmul_f32_par(dit->pool, dit->final_lin_w, 64, ANIMA_H, tot_tok, dit->buf_norm, proj_out);

    {
        AnimaUnpatchifyCtx uctx = { proj_out, vel_out, B, h_p, w_p, lat_h, lat_w };
        if (tot_tok >= 256) anima_pool_run(dit->pool, anima_unpatchify_task, &uctx);
        else anima_unpatchify_task(0, 1, &uctx);
    }
    free(proj_out);
    return 0;
}

/* ============================================================================
 * Public Single-Step Forward & Full Denoising Loop
 * ============================================================================ */
static int anima_dit_forward_impl(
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
    TriPiExecAffGuard aff;
    tripi_executor_aff_guard_enter(dit->caller_cpu, &aff);
    int ret = anima_dit_forward_impl(dit, latent_in, batch_size, lat_h, lat_w, sigma,
                                     ctx_embeds, ctx_len, vel_out);
    tripi_executor_aff_guard_leave(&aff);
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

static int anima_dit_denoise_ex_impl(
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

int tripi_anima_dit_denoise_ex(
    TriPiAnimaDit             *dit,
    const TriPiAnimaDitParams *params,
    const float               *cond_embeds,
    const float               *uncond_embeds,
    int                        ctx_len,
    float                     *latents_io,
    TriPiAnimaDitStats        *stats_out
) {
    if (!dit) return -1;
    TriPiExecAffGuard aff;
    tripi_executor_aff_guard_enter(dit->caller_cpu, &aff);
    int ret = anima_dit_denoise_ex_impl(dit, params, cond_embeds, uncond_embeds,
                                        ctx_len, latents_io, stats_out);
    tripi_executor_aff_guard_leave(&aff);
    return ret;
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
