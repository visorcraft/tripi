/*
 * tripi_v4_kernels.h - Shared ARMv9.2 NEON + Portable C11 Scalar Kernels for libtripi_v4.
 *
 * Extracted from tripi_v2.c, tripi_v2_attn.h, tripi_math_neon.h, and tripi_quant.inc.
 * Parameterized strictly by explicit TriPiRuntime *rt and per-instance TriPiV4ActBuf *abuf:
 *   - ZERO file-scope mutable globals
 *   - ZERO TLS bindings
 *   - ZERO abort()/exit()
 *   - Compiles cleanly with -Wall -Wextra -Werror on BOTH AArch64 Cortex-A720
 *     (full USMMLA / SMMLA / SDOT / FP16 / BFMMLA fast paths) AND x86_64 hosts
 *     (portable scalar fallbacks for ASan+UBSan+LSan and TSan verification).
 */
#ifndef TRIPI_V4_KERNELS_H
#define TRIPI_V4_KERNELS_H

#include "tripi_v4_internal.h"
#include "tripi_v4_families.h"
#include "tripi_math_neon.h"

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define TRIPI_V4_MAX_M_TILE  8
#define TRIPI_V4_TOPK_MAX    32
#define TRIPI_V4_LORA_CHUNK_M 64
#define TRIPI_V4_ATTN_TILE   128

/* ============================================================================
 * 1. Architecture Quant Backend: AArch64 NEON (tripi_quant.inc) vs Portable C11
 * ============================================================================ */
#if defined(__aarch64__)
#include <arm_neon.h>
#include "tripi_arm_bfmmla.h"
#include "tripi_quant.inc"
#else /* Portable C11 scalar host backend (x86_64 / generic) */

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

#ifndef TRIPI_FMT_Q8_I8MM4
#define TRIPI_FMT_Q8_I8MM4  TRIPI_V4_FMT_Q8_I8MM4
#define TRIPI_FMT_Q4_G32    TRIPI_V4_FMT_Q4_G32
#define TRIPI_FMT_Q3K_FAST  TRIPI_V4_FMT_Q3K_FAST
#define TRIPI_FMT_IQ1M_FAST TRIPI_V4_FMT_IQ1M_FAST
#endif

static const int8_t TRIPI_KVALUES_MXFP4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

static const int8_t TRIPI_IQ4NL_LUT[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

#if !defined(TRIPI_V4_PACK_IMPL)
#include "tripi_quant_common.h"
#endif

typedef struct __attribute__((aligned(64))) {
    float   d;
    int8_t  qs[256];
    int16_t bsums[16];
    int32_t bsum32[8];
} TriPiQ8KBlock;

typedef struct __attribute__((aligned(64))) {
    float  d;
    int8_t qs[32];
} TriPiQ80Block;

typedef struct __attribute__((aligned(16))) {
    uint8_t  u[4][4][16];
    uint8_t  dm[4][4];
    uint8_t  sc_p[4][6];
    uint16_t dh[4];
} TriPiIq1mFastBlk4;
_Static_assert(sizeof(TriPiIq1mFastBlk4) == 304, "TriPiIq1mFastBlk4 must be 304 bytes");

typedef struct __attribute__((aligned(64))) {
    int32_t clo[4][16][2];
    int32_t chi[4][16][2];
} TriPiIq1mCorr1;

static inline float tripi_e8m0_to_fp32_half(uint8_t x) {
    uint32_t bits;
    if (x == 255u) return 0.0f;
    if (x < 2u) bits = 0x00200000u << x;
    else bits = ((uint32_t)(x - 1u)) << 23;
    float f = 0.0f;
    memcpy(&f, &bits, 4);
    return f;
}

static inline float tripi_bf16_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    float f = 0.0f;
    memcpy(&f, &u, 4);
    return f;
}

/* Exact IEEE-754 binary16 -> binary32 conversion. */
static inline float tripi_fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (uint32_t)(h & 0x7C00u) >> 10;
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t out;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            exp = 127u - 14u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            out = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    memcpy(&f, &out, 4);
    return f;
}

/* Exact IEEE-754 binary32 -> binary16 round-to-nearest-even conversion. */
static inline uint16_t tripi_f32_to_fp16(float x) {
    uint32_t u = 0;
    memcpy(&u, &x, 4);
    uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    uint32_t exp  = (u >> 23) & 0xFFu;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp == 0xFFu) {
        if (mant != 0u) return (uint16_t)(sign | 0x7E00u | (uint16_t)(mant >> 13));
        return (uint16_t)(sign | 0x7C00u);
    }
    int32_t new_exp = (int32_t)exp - 127 + 15;
    if (new_exp >= 31) return (uint16_t)(sign | 0x7C00u);
    if (new_exp <= 0) {
        if (new_exp < -10) return sign;
        uint32_t m = mant | 0x00800000u;
        uint32_t shift = (uint32_t)(14 - new_exp);
        uint32_t half = 1u << (shift - 1u);
        uint32_t rem  = m & ((1u << shift) - 1u);
        uint32_t q    = m >> shift;
        if (rem > half || (rem == half && (q & 1u))) q++;
        return (uint16_t)(sign | (uint16_t)q);
    }
    uint32_t rem = mant & 0x1FFFu;
    uint32_t q   = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
        q++;
        if (q == 0x0400u) {
            q = 0;
            new_exp++;
            if (new_exp >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint16_t)new_exp << 10) | (uint16_t)q);
}

static inline void tripi_q4k_unpack_sc(const uint8_t * restrict sc, uint8_t s[8], uint8_t m[8]) {
    s[0] = sc[0] & 63u; m[0] = sc[4] & 63u;
    s[1] = sc[1] & 63u; m[1] = sc[5] & 63u;
    s[2] = sc[2] & 63u; m[2] = sc[6] & 63u;
    s[3] = sc[3] & 63u; m[3] = sc[7] & 63u;
    s[4] = (uint8_t)((sc[8]  & 0x0Fu) | ((sc[0] >> 6) << 4));
    m[4] = (uint8_t)((sc[8]  >> 4)    | ((sc[4] >> 6) << 4));
    s[5] = (uint8_t)((sc[9]  & 0x0Fu) | ((sc[1] >> 6) << 4));
    m[5] = (uint8_t)((sc[9]  >> 4)    | ((sc[5] >> 6) << 4));
    s[6] = (uint8_t)((sc[10] & 0x0Fu) | ((sc[2] >> 6) << 4));
    m[6] = (uint8_t)((sc[10] >> 4)    | ((sc[6] >> 6) << 4));
    s[7] = (uint8_t)((sc[11] & 0x0Fu) | ((sc[3] >> 6) << 4));
    m[7] = (uint8_t)((sc[11] >> 4)    | ((sc[7] >> 6) << 4));
}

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

static inline int tripi_fmt_has_iq_smmla(int fmt) {
    return (fmt == TRIPI_GGML_IQ3_S  || fmt == TRIPI_GGML_IQ3_XXS ||
            fmt == TRIPI_GGML_IQ2_XXS || fmt == TRIPI_GGML_IQ2_S  ||
            fmt == TRIPI_GGML_IQ2_XS || fmt == TRIPI_GGML_IQ1_M   ||
            fmt == TRIPI_GGML_IQ4_XS || fmt == TRIPI_GGML_Q3_K    ||
            fmt == TRIPI_GGML_Q6_K   || fmt == TRIPI_GGML_PQ2_0   ||
            fmt == TRIPI_GGML_Q2_0   || fmt == TRIPI_GGML_Q4_0    ||
            fmt == TRIPI_FMT_Q3K_FAST);
}

static inline void tripi_quant_row_q8_k(const float * restrict x, int K, TriPiQ8KBlock * restrict out) {
    const int nb = K / 256;
    for (int b = 0; b < nb; b++) {
        const float *xb = x + (size_t)b * 256u;
        float amax = 0.0f;
        for (int i = 0; i < 256; i++) {
            float a = fabsf(xb[i]);
            if (a > amax) amax = a;
        }
        if (amax == 0.0f) {
            out[b].d = 0.0f;
            memset(out[b].qs, 0, 256);
            memset(out[b].bsums, 0, sizeof(out[b].bsums));
            memset(out[b].bsum32, 0, sizeof(out[b].bsum32));
            continue;
        }
        const float id = 127.0f / amax;
        out[b].d = amax / 127.0f;
        for (int j = 0; j < 16; j++) {
            int32_t s = 0;
            for (int k = 0; k < 16; k++) {
                int v = (int)lrintf(xb[j * 16 + k] * id);
                if (v > 127) v = 127;
                else if (v < -127) v = -127;
                out[b].qs[j * 16 + k] = (int8_t)v;
                s += v;
            }
            out[b].bsums[j] = (int16_t)s;
        }
        for (int g = 0; g < 8; g++) {
            out[b].bsum32[g] = (int32_t)out[b].bsums[2 * g] + (int32_t)out[b].bsums[2 * g + 1];
        }
    }
}

static inline void tripi_quant_row_q8_0(const float * restrict x, int K, TriPiQ80Block * restrict out) {
    const int nb = K / 32;
    for (int b = 0; b < nb; b++) {
        const float *xb = x + (size_t)b * 32u;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) {
            float a = fabsf(xb[i]);
            if (a > amax) amax = a;
        }
        if (amax == 0.0f) {
            out[b].d = 0.0f;
            memset(out[b].qs, 0, 32);
            continue;
        }
        const float id = 127.0f / amax;
        out[b].d = amax / 127.0f;
        for (int i = 0; i < 32; i++) {
            int v = (int)lrintf(xb[i] * id);
            if (v > 127) v = 127;
            else if (v < -127) v = -127;
            out[b].qs[i] = (int8_t)v;
        }
    }
}

static inline void tripi_fwht_f32_inplace(float * restrict x, int len, int block_size) {
    if (block_size <= 1) return;
    const float inv_s = 1.0f / sqrtf((float)block_size);
    for (int base = 0; base < len; base += block_size) {
        float *xb = x + base;
        for (int h = 1; h < block_size; h <<= 1) {
            const int step = h << 1;
            for (int i = 0; i < block_size; i += step) {
                for (int j = 0; j < h; j++) {
                    float u = xb[i + j];
                    float v = xb[i + j + h];
                    xb[i + j]     = u + v;
                    xb[i + j + h] = u - v;
                }
            }
        }
        for (int i = 0; i < block_size; i++) xb[i] *= inv_s;
    }
}

static inline void tripi_prep_iq1m_corr1(const TriPiQ8KBlock * restrict q8k, int nb, TriPiIq1mCorr1 * restrict corr) {
    for (int b = 0; b < nb; b++) {
        const int8_t *qs = q8k[b].qs;
        int32_t s8[32];
        for (int j = 0; j < 32; j++) {
            int32_t s = 0;
            for (int k = 0; k < 8; k++) s += qs[j * 8 + k];
            s8[j] = s;
        }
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

static inline float tripi_dot_mxfp4_f32_1row(const uint8_t * restrict w, const float * restrict x, int K) {
    const int nb = K / 32;
    float total = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = w + (size_t)b * 17u;
        const float d = tripi_e8m0_to_fp32_half(blk[0]);
        const float *xb = x + (size_t)b * 32u;
        float s = 0.0f;
        for (int j = 0; j < 16; j++) {
            uint8_t q = blk[1 + j];
            s += xb[j]      * (float)TRIPI_KVALUES_MXFP4[q & 0x0Fu];
            s += xb[j + 16] * (float)TRIPI_KVALUES_MXFP4[q >> 4];
        }
        total += d * s;
    }
    return total;
}

#endif /* defined(__aarch64__) */

/* ============================================================================
 * 2. Basic Timing, Allocation, Scalar/NEON Vector, RoPE & KV Helpers
 * ============================================================================ */

static inline double v4_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static inline size_t v4_align64(size_t n) {
    return (n + 63u) & ~(size_t)63u;
}

static inline void *v4_aligned_alloc(size_t nbytes) {
    if (nbytes == 0) nbytes = 64;
    if (nbytes > SIZE_MAX - 63u) return NULL;
    size_t sz = (nbytes + 63u) & ~(size_t)63u;
    void *p = NULL;
    if (posix_memalign(&p, 64, sz) != 0) return NULL;
    return p;
}

static inline void *v4_aligned_calloc(size_t nbytes) {
    if (nbytes == 0) nbytes = 64;
    if (nbytes > SIZE_MAX - 63u) return NULL;
    size_t sz = (nbytes + 63u) & ~(size_t)63u;
    void *p = NULL;
    if (posix_memalign(&p, 64, sz) != 0) return NULL;
    memset(p, 0, sz);
    return p;
}

static inline uint16_t v4_f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline void v4_rmsnorm(const float *x, const float *w, int H, float eps, float *out) {
    tripi_rmsnorm_f32(out, x, w, (size_t)H, eps);
}

static inline void v4_build_rope_table_ex(
    int tmax, int HD, float theta, const float *freq_factors, float *cos_tab, float *sin_tab
) {
    const int half = HD / 2;
    double inv_stk[256];
    double *inv = (half <= 256) ? inv_stk : (double *)malloc((size_t)half * sizeof(double));
    if (!inv) return;
    for (int i = 0; i < half; i++) {
        double f = pow((double)theta, -2.0 * (double)i / (double)HD);
        if (freq_factors) {
            float ff = freq_factors[i];
            f = (ff > 1e10f || ff <= 0.0f) ? 0.0 : (f / (double)ff);
        }
        inv[i] = f;
    }
    for (int p = 0; p < tmax; p++) {
        float *cs = cos_tab + (size_t)p * (size_t)half;
        float *sn = sin_tab + (size_t)p * (size_t)half;
        for (int i = 0; i < half; i++) {
            double ang = (double)p * inv[i];
            cs[i] = (float)cos(ang);
            sn[i] = (float)sin(ang);
        }
    }
    if (inv != inv_stk) free(inv);
}

static inline void v4_build_rope_table(int tmax, int HD, float theta, float *cos_tab, float *sin_tab) {
    v4_build_rope_table_ex(tmax, HD, theta, NULL, cos_tab, sin_tab);
}

static inline void v4_rope_apply(
    float *x, int n_heads, int HD, int pos, int rope_type, const float *cos_tab, const float *sin_tab
) {
    const int half = HD / 2;
    const float *cs = cos_tab + (size_t)pos * (size_t)half;
    const float *sn = sin_tab + (size_t)pos * (size_t)half;
    tripi_rope_f32(x, (size_t)n_heads, (size_t)HD, (size_t)HD, cs, sn,
                   rope_type == 0 ? TRIPI_ROPE_INTERLEAVED : TRIPI_ROPE_NEOX);
}

static inline void v4_rope_apply_partial(
    float *x, int n_heads, int HD, int rot_dim, int pos, int rope_type,
    const float *cos_tab, const float *sin_tab
) {
    if (rot_dim <= 0 || rot_dim >= HD) {
        v4_rope_apply(x, n_heads, HD, pos, rope_type, cos_tab, sin_tab);
        return;
    }
    const int half = rot_dim / 2;
    const float *cs = cos_tab + (size_t)pos * (size_t)half;
    const float *sn = sin_tab + (size_t)pos * (size_t)half;
    tripi_rope_f32(x, (size_t)n_heads, (size_t)HD, (size_t)rot_dim, cs, sn,
                   rope_type == 0 ? TRIPI_ROPE_INTERLEAVED : TRIPI_ROPE_NEOX);
}

static inline void v4_scale_f32_vec(float *dst, float s, int n) {
    int d = 0;
#if defined(__aarch64__)
    float32x4_t vs = vdupq_n_f32(s);
    for (; d + 8 <= n; d += 8) {
        vst1q_f32(dst + d,     vmulq_f32(vld1q_f32(dst + d),     vs));
        vst1q_f32(dst + d + 4, vmulq_f32(vld1q_f32(dst + d + 4), vs));
    }
    for (; d + 4 <= n; d += 4) vst1q_f32(dst + d, vmulq_f32(vld1q_f32(dst + d), vs));
#endif
    for (; d < n; d++) dst[d] *= s;
}

static inline void v4_add_vec_f32(float *dst, const float *src, int n) {
    int i = 0;
#if defined(__aarch64__)
    for (; i + 8 <= n; i += 8) {
        vst1q_f32(dst + i,     vaddq_f32(vld1q_f32(dst + i),     vld1q_f32(src + i)));
        vst1q_f32(dst + i + 4, vaddq_f32(vld1q_f32(dst + i + 4), vld1q_f32(src + i + 4)));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
    }
#endif
    for (; i < n; i++) dst[i] += src[i];
}

static inline void v4_add_vec_scaled_f32(float *dst, const float *src, int n, float scale) {
    if (scale == 0.0f) return;
    if (scale == 1.0f) {
        v4_add_vec_f32(dst, src, n);
        return;
    }
    int i = 0;
#if defined(__aarch64__)
    float32x4_t vs = vdupq_n_f32(scale);
    for (; i + 8 <= n; i += 8) {
        vst1q_f32(dst + i,     vfmaq_f32(vld1q_f32(dst + i),     vld1q_f32(src + i),     vs));
        vst1q_f32(dst + i + 4, vfmaq_f32(vld1q_f32(dst + i + 4), vld1q_f32(src + i + 4), vs));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vld1q_f32(src + i), vs));
    }
#endif
    for (; i < n; i++) dst[i] += src[i] * scale;
}

static inline void v4_f32_to_f16_vec(const float * restrict src, uint16_t * restrict dst, int n) {
    int i = 0;
#if defined(__aarch64__)
    __fp16 *d16 = (__fp16 *)dst;
    for (; i + 8 <= n; i += 8) {
        float16x4_t a = vcvt_f16_f32(vld1q_f32(src + i));
        float16x4_t b = vcvt_f16_f32(vld1q_f32(src + i + 4));
        vst1q_f16(d16 + i, vcombine_f16(a, b));
    }
    for (; i < n; i++) d16[i] = (__fp16)src[i];
#else
    for (; i < n; i++) dst[i] = tripi_f32_to_fp16(src[i]);
#endif
}

static inline void v4_f16_to_f32_vec(const uint16_t * restrict src, float * restrict dst, int n) {
    int i = 0;
#if defined(__aarch64__)
    const __fp16 *s16 = (const __fp16 *)src;
    for (; i + 8 <= n; i += 8) {
        float16x8_t v = vld1q_f16(s16 + i);
        vst1q_f32(dst + i,     vcvt_f32_f16(vget_low_f16(v)));
        vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(v)));
    }
    for (; i < n; i++) dst[i] = (float)s16[i];
#else
    for (; i < n; i++) dst[i] = tripi_fp16_to_f32(src[i]);
#endif
}

static inline size_t v4_kv_head_bytes(int HD, int kv_type) {
    if (kv_type == TRIPI_KV_Q8_0) return (size_t)(HD / 32) * 34u;
    if (kv_type == TRIPI_KV_Q4_0 || kv_type == TRIPI_KV_HAD4) return (size_t)(HD / 32) * 18u;
    if (kv_type == TRIPI_KV_HAD3) return (size_t)(HD / 32) * 14u;
    return (size_t)HD * sizeof(uint16_t);
}

static inline size_t v4_kv_row_bytes(int NKV, int HD, int kv_type) {
    return (size_t)NKV * v4_kv_head_bytes(HD, kv_type);
}

static inline int v4_kv_phys_pos(int logical_pos, int ring_cap, int ring_sinks) {
    if (ring_cap <= 0 || logical_pos < ring_sinks) return logical_pos;
    const int ring_len = ring_cap - ring_sinks;
    if (ring_len <= 0) return logical_pos;
    return ring_sinks + ((logical_pos - ring_sinks) % ring_len);
}

static inline void v4_kv_quant_head_q8_0(const float *src, int HD, uint8_t *dst) {
    const int nb = HD / 32;
    for (int b = 0; b < nb; b++) {
        const float *x = src + (size_t)b * 32u;
        float amax = 0.0f;
#if defined(__aarch64__)
        float32x4_t vmax = vdupq_n_f32(0.0f);
        for (int i = 0; i < 32; i += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(x + i)));
        amax = vmaxvq_f32(vmax);
#else
        for (int i = 0; i < 32; i++) {
            float a = fabsf(x[i]);
            if (a > amax) amax = a;
        }
#endif
        if (amax == 0.0f) {
            memset(dst, 0, 34u);
            dst += 34u;
            continue;
        }
        uint16_t dh = tripi_f32_to_fp16(amax / 127.0f);
        float s_eff = tripi_fp16_to_f32(dh);
        if (s_eff == 0.0f) {
            dh = 0x0001u; /* smallest positive FP16 subnormal 2^-24 per MHSP-v2.md §4.2 */
            s_eff = tripi_fp16_to_f32(dh);
        }
        memcpy(dst, &dh, 2);
        int8_t *qs = (int8_t *)(dst + 2);
        for (int i = 0; i < 32; i++) {
            float qf = x[i] / s_eff;
            int v;
            if (qf <= -127.0f) v = -127;
            else if (qf >= 127.0f) v = 127;
            else if (qf >= 0.0f) {
                int t = (int)qf;
                float frac = qf - (float)t;
                v = (frac > 0.5f) ? (t + 1) : ((frac < 0.5f) ? t : (((t & 1) != 0) ? (t + 1) : t));
            } else {
                float ax = -qf;
                int t = (int)ax;
                float frac = ax - (float)t;
                int mag = (frac > 0.5f) ? (t + 1) : ((frac < 0.5f) ? t : (((t & 1) != 0) ? (t + 1) : t));
                v = -mag;
            }
            qs[i] = (int8_t)v;
        }
        dst += 34u;
    }
}

static inline void v4_kv_dequant_head_q8_0(const uint8_t *src, int HD, float *dst) {
    const int nb = HD / 32;
    for (int b = 0; b < nb; b++) {
        uint16_t dh;
        memcpy(&dh, src, 2);
        float d = tripi_fp16_to_f32(dh);
        const int8_t *qs = (const int8_t *)(src + 2);
        float *o = dst + (size_t)b * 32u;
#if defined(__aarch64__)
        float32x4_t vd = vdupq_n_f32(d);
        for (int i = 0; i < 32; i += 8) {
            int16x8_t q16 = vmovl_s8(vld1_s8(qs + i));
            vst1q_f32(o + i,     vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16))),  vd));
            vst1q_f32(o + i + 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16))), vd));
        }
#else
        for (int i = 0; i < 32; i++) o[i] = (float)qs[i] * d;
#endif
        src += 34u;
    }
}

static inline void v4_kv_store_row(
    uint8_t *k_base, uint8_t *v_base, int phys_pos,
    const float *kt, const float *vt, int NKV, int HD, int kv_type
) {
    if (kv_type == TRIPI_KV_F16) {
        const size_t kv_dim = (size_t)NKV * (size_t)HD;
        v4_f32_to_f16_vec(kt, (uint16_t *)k_base + (size_t)phys_pos * kv_dim, (int)kv_dim);
        v4_f32_to_f16_vec(vt, (uint16_t *)v_base + (size_t)phys_pos * kv_dim, (int)kv_dim);
    } else {
        const size_t hb = (size_t)(HD / 32) * 34u;
        const size_t rb = (size_t)NKV * hb;
        uint8_t *kd = k_base + (size_t)phys_pos * rb;
        uint8_t *vd = v_base + (size_t)phys_pos * rb;
        for (int h = 0; h < NKV; h++) {
            v4_kv_quant_head_q8_0(kt + (size_t)h * (size_t)HD, HD, kd + (size_t)h * hb);
            v4_kv_quant_head_q8_0(vt + (size_t)h * (size_t)HD, HD, vd + (size_t)h * hb);
        }
    }
}

static inline float v4_dot_f32_f16(const float * restrict q, const uint16_t * restrict k, int HD) {
#if defined(__aarch64__)
    const __fp16 *kh = (const __fp16 *)k;
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    for (int d = 0; d < HD; d += 8) {
        float16x8_t v = vld1q_f16(kh + d);
        acc0 = vfmaq_f32(acc0, vld1q_f32(q + d),     vcvt_f32_f16(vget_low_f16(v)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(q + d + 4), vcvt_f32_f16(vget_high_f16(v)));
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
#else
    float acc = 0.0f;
    for (int d = 0; d < HD; d++) acc += q[d] * tripi_fp16_to_f32(k[d]);
    return acc;
#endif
}

static inline void v4_axpy_f32_f16(float * restrict o, const uint16_t * restrict v, float w, int HD) {
#if defined(__aarch64__)
    const __fp16 *vh = (const __fp16 *)v;
    float32x4_t vw = vdupq_n_f32(w);
    for (int d = 0; d < HD; d += 8) {
        float16x8_t vv = vld1q_f16(vh + d);
        vst1q_f32(o + d,     vfmaq_f32(vld1q_f32(o + d),     vcvt_f32_f16(vget_low_f16(vv)),  vw));
        vst1q_f32(o + d + 4, vfmaq_f32(vld1q_f32(o + d + 4), vcvt_f32_f16(vget_high_f16(vv)), vw));
    }
#else
    for (int d = 0; d < HD; d++) o[d] += w * tripi_fp16_to_f32(v[d]);
#endif
}

static inline float v4_dot_f32_q8_0(const float *q, const uint8_t *k_head, int HD) {
    const int nb = HD / 32;
    float total = 0.0f;
    for (int b = 0; b < nb; b++) {
        uint16_t dh;
        memcpy(&dh, k_head, 2);
        const float d = tripi_fp16_to_f32(dh);
        const int8_t *qs = (const int8_t *)(k_head + 2);
        const float *qb = q + (size_t)b * 32u;
#if defined(__aarch64__)
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
        for (int i = 0; i < 32; i += 8) {
            int16x8_t q16 = vmovl_s8(vld1_s8(qs + i));
            s0 = vfmaq_f32(s0, vld1q_f32(qb + i),     vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16))));
            s1 = vfmaq_f32(s1, vld1q_f32(qb + i + 4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16))));
        }
        total += d * vaddvq_f32(vaddq_f32(s0, s1));
#else
        float s = 0.0f;
        for (int i = 0; i < 32; i++) s += qb[i] * (float)qs[i];
        total += d * s;
#endif
        k_head += 34u;
    }
    return total;
}

static inline void v4_axpy_f32_q8_0(float *o, const uint8_t *v_head, float w, int HD) {
    const int nb = HD / 32;
    for (int b = 0; b < nb; b++) {
        uint16_t dh;
        memcpy(&dh, v_head, 2);
        const float wd = w * tripi_fp16_to_f32(dh);
        const int8_t *qs = (const int8_t *)(v_head + 2);
        float *ob = o + (size_t)b * 32u;
#if defined(__aarch64__)
        float32x4_t vwd = vdupq_n_f32(wd);
        for (int i = 0; i < 32; i += 8) {
            int16x8_t q16 = vmovl_s8(vld1_s8(qs + i));
            vst1q_f32(ob + i,     vfmaq_f32(vld1q_f32(ob + i),     vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16))),  vwd));
            vst1q_f32(ob + i + 4, vfmaq_f32(vld1q_f32(ob + i + 4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16))), vwd));
        }
#else
        for (int i = 0; i < 32; i++) ob[i] += wd * (float)qs[i];
#endif
        v_head += 34u;
    }
}

static inline void v4_dot2_f32_q8_0(
    const float * restrict q0, const float * restrict q1,
    const uint8_t * restrict k_head, int HD, float out[2]
) {
#if defined(__aarch64__)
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
#else
    out[0] = v4_dot_f32_q8_0(q0, k_head, HD);
    out[1] = v4_dot_f32_q8_0(q1, k_head, HD);
#endif
}

static inline void v4_dot4_f32_q8_0(
    const float * restrict q0, const float * restrict q1,
    const float * restrict q2, const float * restrict q3,
    const uint8_t * restrict k_head, int HD, float out[4]
) {
#if defined(__aarch64__)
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
#else
    out[0] = v4_dot_f32_q8_0(q0, k_head, HD);
    out[1] = v4_dot_f32_q8_0(q1, k_head, HD);
    out[2] = v4_dot_f32_q8_0(q2, k_head, HD);
    out[3] = v4_dot_f32_q8_0(q3, k_head, HD);
#endif
}

static inline void v4_dot8_f32_q8_0(
    const float * const qs_ptrs[8], const uint8_t * restrict k_head, int HD, float out[8]
) {
#if defined(__aarch64__)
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
#else
    for (int g = 0; g < 8; g++) out[g] = v4_dot_f32_q8_0(qs_ptrs[g], k_head, HD);
#endif
}

static inline void v4_axpyG_f32_q8_0(
    float * const os[8], const float ws[8], int G, const uint8_t * restrict v_head, int HD
) {
    int active[8], na = 0;
    for (int g = 0; g < G; g++) {
        if (ws[g] >= 1e-12f && os[g]) active[na++] = g;
    }
    if (na == 0) return;
    if (na == 1) {
        int g = active[0];
        v4_axpy_f32_q8_0(os[g], v_head, ws[g], HD);
        return;
    }
#if defined(__aarch64__)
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
#else
    for (int k = 0; k < na; k++) {
        v4_axpy_f32_q8_0(os[active[k]], v_head, ws[active[k]], HD);
    }
#endif
}

static inline void v4_dotG_f32_f16(
    const float * const qs_ptrs[8], int G, const uint16_t * restrict k_u16, int HD, float out[8]
) {
#if defined(__aarch64__)
    const __fp16 *k = (const __fp16 *)k_u16;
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
#else
    for (int g = 0; g < G; g++) out[g] = v4_dot_f32_f16(qs_ptrs[g], k_u16, HD);
#endif
}

static inline void v4_axpyG_f32_f16(
    float * const os[8], const float ws[8], int G, const uint16_t * restrict v_u16, int HD
) {
    int active[8], na = 0;
    for (int g = 0; g < G; g++) {
        if (ws[g] >= 1e-12f && os[g]) active[na++] = g;
    }
    if (na == 0) return;
    if (na == 1) {
        v4_axpy_f32_f16(os[active[0]], v_u16, ws[active[0]], HD);
        return;
    }
#if defined(__aarch64__)
    const __fp16 *v = (const __fp16 *)v_u16;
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
#else
    for (int k = 0; k < na; k++) v4_axpy_f32_f16(os[active[k]], v_u16, ws[active[k]], HD);
#endif
}

/* ============================================================================
 * 3. Shared Per-Instance Activation Buffer & MoE Batch Scratch (ZERO globals)
 * ============================================================================ */

#define TRIPI_V4_Q8_PANEL_XQ_BYTES (32u * (size_t)TRIPI_V4_MAX_K)
#define TRIPI_V4_Q8_PANEL_XS_LEN   (16u * (size_t)(TRIPI_V4_MAX_K / 32) * 4u)

typedef struct {
    int8_t        xq_i8mm[TRIPI_V4_Q8_PANEL_XQ_BYTES]    __attribute__((aligned(64)));
    float         xs_vec [TRIPI_V4_Q8_PANEL_XS_LEN]      __attribute__((aligned(64)));
    float         xs_us  [8 * (TRIPI_V4_MAX_K / 32) * 4] __attribute__((aligned(64)));
    float         xsum_us[8 * (TRIPI_V4_MAX_K / 32) * 4] __attribute__((aligned(64)));
    int32_t       xsum_i32[8 * (TRIPI_V4_MAX_K / 64) * 4]__attribute__((aligned(64)));
    int8_t        tern_x_m1[TRIPI_V4_MAX_K]              __attribute__((aligned(64)));
    int32_t       tern_xsum_m1[TRIPI_V4_MAX_K / 64]      __attribute__((aligned(64)));
    TriPiIq1mCorr1 iq1m_corr[TRIPI_V4_MAX_K / 256];
    uint16_t      x_bf16[4 * (TRIPI_V4_MAX_K / 4) * 8]   __attribute__((aligned(64)));
    TriPiQ8KBlock q8k[16 * (TRIPI_V4_MAX_K / 256)];
    TriPiQ80Block q80[TRIPI_V4_MAX_M_TILE][TRIPI_V4_MAX_K / 32];
    const float  *x_f32;
} TriPiV4ActBuf;

typedef struct {
    void   *slab;
    size_t  per_thr_bytes;
    int     cap_H;
    int     cap_FF;
    int     x8_stride;
    int     m8_stride;
    int     x80_stride;
    int     m80_stride;
    size_t  off_x8;
    size_t  off_m8;
    size_t  off_x80;
    size_t  off_m80;
    size_t  off_x_f32;
    size_t  off_xq_h;
    size_t  off_xs_h;
    size_t  off_xm_h;
    size_t  off_xq_f;
    size_t  off_xs_f;
    size_t  off_xm_f;
    size_t  off_gate_b;
    size_t  off_up_b;
    size_t  off_mid8;
    size_t  off_dn_b;
} TriPiV4MoeBatchScratch;

static inline void v4_moe_batch_scratch_free(TriPiV4MoeBatchScratch *bs) {
    if (!bs) return;
    free(bs->slab);
    memset(bs, 0, sizeof(*bs));
}

static inline int v4_moe_batch_scratch_ensure(TriPiV4MoeBatchScratch *bs, int H, int FF) {
    if (!bs || H <= 0 || FF <= 0) return -1;
    if (bs->slab && bs->cap_H >= H && bs->cap_FF >= FF) return 0;
    int cap_H  = (bs->cap_H  > H)  ? bs->cap_H  : H;
    int cap_FF = (bs->cap_FF > FF) ? bs->cap_FF : FF;
    if (cap_H  < 256) cap_H  = 256;
    if (cap_FF < 256) cap_FF = 256;
    int x8_st  = (cap_H  + 255) / 256;
    int m8_st  = (cap_FF + 255) / 256;
    int x80_st = (cap_H  + 31)  / 32;
    int m80_st = (cap_FF + 31)  / 32;
    size_t h_blk = ((size_t)x8_st * 8u > (size_t)x80_st) ? ((size_t)x8_st * 8u) : (size_t)x80_st;
    size_t f_blk = ((size_t)m8_st * 8u > (size_t)m80_st) ? ((size_t)m8_st * 8u) : (size_t)m80_st;

    TriPiV4MoeBatchScratch ns;
    memset(&ns, 0, sizeof(ns));
    ns.cap_H      = cap_H;
    ns.cap_FF     = cap_FF;
    ns.x8_stride  = x8_st;
    ns.m8_stride  = m8_st;
    ns.x80_stride = x80_st;
    ns.m80_stride = m80_st;

    size_t off = 0;
    ns.off_x8     = off; off = v4_align64(off + 16u * (size_t)x8_st  * sizeof(TriPiQ8KBlock));
    ns.off_m8     = off; off = v4_align64(off + 16u * (size_t)m8_st  * sizeof(TriPiQ8KBlock));
    ns.off_x80    = off; off = v4_align64(off + 16u * (size_t)x80_st * sizeof(TriPiQ80Block));
    ns.off_m80    = off; off = v4_align64(off + 16u * (size_t)m80_st * sizeof(TriPiQ80Block));
    ns.off_x_f32  = off; off = v4_align64(off + 16u * (size_t)cap_H  * sizeof(float));
    ns.off_xq_h   = off; off = v4_align64(off + 8u  * h_blk * 64u    * sizeof(int8_t));
    ns.off_xs_h   = off; off = v4_align64(off + 8u  * h_blk * 4u     * sizeof(float));
    ns.off_xm_h   = off; off = v4_align64(off + 8u  * h_blk * 4u     * sizeof(float));
    ns.off_xq_f   = off; off = v4_align64(off + 8u  * f_blk * 64u    * sizeof(int8_t));
    ns.off_xs_f   = off; off = v4_align64(off + 8u  * f_blk * 4u     * sizeof(float));
    ns.off_xm_f   = off; off = v4_align64(off + 8u  * f_blk * 4u     * sizeof(float));
    ns.off_gate_b = off; off = v4_align64(off + 16u * (size_t)cap_FF * sizeof(float));
    ns.off_up_b   = off; off = v4_align64(off + 16u * (size_t)cap_FF * sizeof(float));
    ns.off_mid8   = off; off = v4_align64(off + 16u * (size_t)cap_FF * sizeof(float));
    ns.off_dn_b   = off; off = v4_align64(off + 8u  * (size_t)cap_H  * sizeof(float));
    ns.per_thr_bytes = off;
    if (ns.per_thr_bytes == 0 || ns.per_thr_bytes > SIZE_MAX / (size_t)TRIPI_V4_MAX_THREADS) return -1;
    ns.slab = v4_aligned_alloc(ns.per_thr_bytes * (size_t)TRIPI_V4_MAX_THREADS);
    if (!ns.slab) return -1;
    free(bs->slab);
    *bs = ns;
    return 0;
}

/* ============================================================================
 * 4. Format Classification & Activation Quantizers
 * ============================================================================ */

static inline int v4_fmt_uses_iq_smmla(int fmt, int K) {
    return tripi_fmt_has_iq_smmla(fmt) && ((K & 255) == 0);
}

static inline int v4_fmt_uses_m16_q8k_smmla(int fmt, int K) {
    return ((K & 255) == 0) &&
           (fmt == TRIPI_V4_FMT_IQ1M_FAST || fmt == TRIPI_GGML_Q2_K || tripi_fmt_has_iq_smmla(fmt));
}

static inline int v4_fmt_is_packed4(int fmt) {
    return (fmt == TRIPI_V4_FMT_Q4_G32 || fmt == TRIPI_V4_FMT_Q8_I8MM4 ||
            fmt == TRIPI_V4_FMT_Q3K_FAST || fmt == TRIPI_V4_FMT_IQ1M_FAST);
}

static inline size_t v4_packed4_quad_bytes(int fmt, int K) {
    if (fmt == TRIPI_V4_FMT_Q4_G32)    return (size_t)(K / 64) * 160u;
    if (fmt == TRIPI_V4_FMT_Q8_I8MM4)  return (size_t)(K / 64) * 272u;
    if (fmt == TRIPI_V4_FMT_Q3K_FAST)  return (size_t)(K / 256) * 464u;
    if (fmt == TRIPI_V4_FMT_IQ1M_FAST) return (size_t)(K / 256) * 304u;
    return 0;
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
static inline void v4_pack_bf16_pairs_rows(TriPiV4ActBuf *abuf, const float *x_f32, int M, int K, int tid, int nt) {
    const int mpairs = (M + 1) / 2;
    const int nk4 = K / 4;
    for (int mp = tid; mp < mpairs; mp += nt) {
        const float *x0 = x_f32 + (size_t)(mp * 2) * (size_t)K;
        const float *x1 = (mp * 2 + 1 < M) ? (x_f32 + (size_t)(mp * 2 + 1) * (size_t)K) : NULL;
        bfloat16_t *out = (bfloat16_t *)(abuf->x_bf16 + (size_t)mp * (size_t)nk4 * 8u);
        for (int g = 0; g < nk4; g++) {
            float32x4_t v0 = vld1q_f32(x0 + g * 4);
            float32x4_t v1 = x1 ? vld1q_f32(x1 + g * 4) : vdupq_n_f32(0.0f);
            vst1q_bf16(out + (size_t)g * 8u, vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(v0), v1));
        }
    }
}
#endif

static inline void v4_quant_i8mm_rows_buf(
    int8_t *xq_out, float *xs_vec_out, float *xs_us_out, float *xsum_us_out,
    const float *x_f32, int M, int K, int need_us, int tid, int nt
) {
    const int nb = K / 32;
    const int mpairs = (M + 1) / 2;
    const int total_jobs = mpairs * nb;
    int j0, j1;
    if (nt <= 1) {
        j0 = 0;
        j1 = total_jobs;
    } else if (total_jobs >= 4 * nt) {
        /* 4-block alignment keeps each worker on disjoint 64B cache lines in xs_vec/xq_out. */
        const int ng = total_jobs / 4;
        j0 = ((ng * tid) / nt) * 4;
        j1 = (tid + 1 == nt) ? total_jobs : (((ng * (tid + 1)) / nt) * 4);
    } else {
        j0 = (total_jobs * tid) / nt;
        j1 = (total_jobs * (tid + 1)) / nt;
    }
    for (int job = j0; job < j1; job++) {
        const int mp = job / nb;
        const int b  = job % nb;
        const int m0 = mp * 2, m1 = m0 + 1;
        const float *x0 = x_f32 + (size_t)m0 * (size_t)K;
        const float *x1 = (m1 < M) ? (x_f32 + (size_t)m1 * (size_t)K) : NULL;
        {
            const float *p0 = x0 + (size_t)b * 32u;
            int8_t r0[32] __attribute__((aligned(16)));
            int8_t r1[32] __attribute__((aligned(16)));
            float s0 = 0.0f, s1 = 0.0f;
#if defined(__aarch64__)
            {
                float32x4_t v0 = vabsq_f32(vld1q_f32(p0)),      v1 = vabsq_f32(vld1q_f32(p0 + 4));
                float32x4_t v2 = vabsq_f32(vld1q_f32(p0 + 8)),  v3 = vabsq_f32(vld1q_f32(p0 + 12));
                float32x4_t v4 = vabsq_f32(vld1q_f32(p0 + 16)), v5 = vabsq_f32(vld1q_f32(p0 + 20));
                float32x4_t v6 = vabsq_f32(vld1q_f32(p0 + 24)), v7 = vabsq_f32(vld1q_f32(p0 + 28));
                float am0 = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vmaxq_f32(v0, v1), vmaxq_f32(v2, v3)),
                                                 vmaxq_f32(vmaxq_f32(v4, v5), vmaxq_f32(v6, v7))));
                s0 = am0 / 127.0f;
                float id0 = (am0 > 0.0f) ? (127.0f / am0) : 0.0f;
                float32x4_t vid = vdupq_n_f32(id0);
                for (int j = 0; j < 2; j++) {
                    const float *xj = p0 + j * 16;
                    int16x8_t h0 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj), vid))),
                                                vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj + 4), vid))));
                    int16x8_t h1 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj + 8), vid))),
                                                vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj + 12), vid))));
                    vst1q_s8(r0 + j * 16, vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)));
                }
            }
            if (x1) {
                const float *p1 = x1 + (size_t)b * 32u;
                float32x4_t u0 = vabsq_f32(vld1q_f32(p1)),      u1 = vabsq_f32(vld1q_f32(p1 + 4));
                float32x4_t u2 = vabsq_f32(vld1q_f32(p1 + 8)),  u3 = vabsq_f32(vld1q_f32(p1 + 12));
                float32x4_t u4 = vabsq_f32(vld1q_f32(p1 + 16)), u5 = vabsq_f32(vld1q_f32(p1 + 20));
                float32x4_t u6 = vabsq_f32(vld1q_f32(p1 + 24)), u7 = vabsq_f32(vld1q_f32(p1 + 28));
                float am1 = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vmaxq_f32(u0, u1), vmaxq_f32(u2, u3)),
                                                 vmaxq_f32(vmaxq_f32(u4, u5), vmaxq_f32(u6, u7))));
                s1 = am1 / 127.0f;
                float id1 = (am1 > 0.0f) ? (127.0f / am1) : 0.0f;
                float32x4_t vid = vdupq_n_f32(id1);
                for (int j = 0; j < 2; j++) {
                    const float *xj = p1 + j * 16;
                    int16x8_t h0 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj), vid))),
                                                vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj + 4), vid))));
                    int16x8_t h1 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj + 8), vid))),
                                                vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj + 12), vid))));
                    vst1q_s8(r1 + j * 16, vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)));
                }
            } else {
                memset(r1, 0, 32);
            }
#else
            {
                float am0 = 0.0f;
                for (int i = 0; i < 32; i++) { float a = fabsf(p0[i]); if (a > am0) am0 = a; }
                s0 = am0 / 127.0f;
                float id0 = (am0 > 0.0f) ? (127.0f / am0) : 0.0f;
                for (int i = 0; i < 32; i++) {
                    int v = (int)lrintf(p0[i] * id0);
                    if (v > 127) v = 127; else if (v < -127) v = -127;
                    r0[i] = (int8_t)v;
                }
            }
            if (x1) {
                const float *p1 = x1 + (size_t)b * 32u;
                float am1 = 0.0f;
                for (int i = 0; i < 32; i++) { float a = fabsf(p1[i]); if (a > am1) am1 = a; }
                s1 = am1 / 127.0f;
                float id1 = (am1 > 0.0f) ? (127.0f / am1) : 0.0f;
                for (int i = 0; i < 32; i++) {
                    int v = (int)lrintf(p1[i] * id1);
                    if (v > 127) v = 127; else if (v < -127) v = -127;
                    r1[i] = (int8_t)v;
                }
            } else {
                memset(r1, 0, 32);
            }
#endif
            int8_t *dst = xq_out + ((size_t)mp * (size_t)nb + (size_t)b) * 64u;
            for (int c = 0; c < 4; c++) {
                memcpy(dst + c * 16 + 0, r0 + c * 8, 8);
                memcpy(dst + c * 16 + 8, r1 + c * 8, 8);
            }
            if (xs_vec_out) {
                float *xv = xs_vec_out + ((size_t)mp * (size_t)nb + (size_t)b) * 4u;
                xv[0] = s0; xv[1] = s0; xv[2] = s1; xv[3] = s1;
            }
            if (need_us && xs_us_out && xsum_us_out) {
                float *xu = xs_us_out + ((size_t)mp * (size_t)nb + (size_t)b) * 4u;
                xu[0] = s0; xu[1] = s1; xu[2] = s0; xu[3] = s1;
                int32_t sum0 = 0, sum1 = 0;
#if defined(__aarch64__)
                sum0 = vaddlvq_s8(vld1q_s8(r0)) + vaddlvq_s8(vld1q_s8(r0 + 16));
                sum1 = vaddlvq_s8(vld1q_s8(r1)) + vaddlvq_s8(vld1q_s8(r1 + 16));
#else
                for (int i = 0; i < 32; i++) { sum0 += r0[i]; sum1 += r1[i]; }
#endif
                float *xsm = xsum_us_out + ((size_t)mp * (size_t)nb + (size_t)b) * 4u;
                xsm[0] = (float)sum0 * s0; xsm[1] = (float)sum1 * s1;
                xsm[2] = xsm[0];           xsm[3] = xsm[1];
            }
        }
    }
}

static inline void v4_quant_i8mm_rows(
    TriPiV4ActBuf *abuf, const float *x_f32, int M, int K, int need_us, int tid, int nt
) {
    v4_quant_i8mm_rows_buf(abuf->xq_i8mm, abuf->xs_vec, abuf->xs_us, abuf->xsum_us,
                           x_f32, M, K, need_us, tid, nt);
}

static inline void v4_quant_q4k_usmmla_acts(
    const float *x_rows, int M, int K,
    int8_t * restrict xq_out, float * restrict xs_out, float * restrict xsum_out
) {
    v4_quant_i8mm_rows_buf(xq_out, NULL, xs_out, xsum_out, x_rows, M, K, 1, 0, 1);
}

/* ============================================================================
 * 5. ARMv9.2 USMMLA / SMMLA & Portable Scalar GEMM Microkernels
 * ============================================================================ */

#if defined(__aarch64__)

static inline __attribute__((always_inline)) void v4_gemm_q4g32_T(
    const TriPiV4ActBuf *abuf, const uint8_t *w_base, int N, int K, int M,
    float *y, int y_stride, int q0, int q1, const int MPAIRS
) {
    const int nb = K / 32, n_b2 = nb / 2;
    const uint8x16_t vmask = vdupq_n_u8(0x0F);
    for (int q = q0; q < q1; q++) {
        const int r = q * 4;
        const uint8_t *wp = w_base + (size_t)q * (size_t)n_b2 * 160u;
        float32x4_t vf0_0 = vdupq_n_f32(0), vf0_1 = vdupq_n_f32(0), vf0_2 = vdupq_n_f32(0), vf0_3 = vdupq_n_f32(0);
        float32x4_t vf1_0 = vdupq_n_f32(0), vf1_1 = vdupq_n_f32(0), vf1_2 = vdupq_n_f32(0), vf1_3 = vdupq_n_f32(0);
        for (int b2 = 0; b2 < n_b2; b2++) {
            const uint8_t *p = wp + (size_t)b2 * 160u;
            __builtin_prefetch(p + 320, 0, 0);
            float16x8_t va16 = vld1q_f16((const __fp16 *)(p + 128));
            float16x8_t vb16 = vld1q_f16((const __fp16 *)(p + 144));
            float32x4_t aa = vcvt_f32_f16(vget_low_f16(va16));
            float32x4_t ab = vcvt_f32_f16(vget_high_f16(va16));
            float32x4_t ba = vcvt_f32_f16(vget_low_f16(vb16));
            float32x4_t bb = vcvt_f32_f16(vget_high_f16(vb16));

            for (int sub = 0; sub < 2; sub++) {
                __asm__ volatile("" : "+r"(sub));
                const int bi = b2 * 2 + sub;
                const uint8_t *ps = p + sub * 64;
                float32x4_t as = (sub == 0) ? aa : ab;
                float32x4_t bs = (sub == 0) ? ba : bb;
                float32x4_t a_lo = vzip1q_f32(as, as), a_hi = vzip2q_f32(as, as);
                float32x4_t b_lo = vzip1q_f32(bs, bs), b_hi = vzip2q_f32(bs, bs);

                uint8x16_t p0_01 = vld1q_u8(ps + 0),  p0_23 = vld1q_u8(ps + 16);
                uint8x16_t p1_01 = vld1q_u8(ps + 32), p1_23 = vld1q_u8(ps + 48);
                uint8x16_t u0 = vandq_u8(p0_01, vmask), u1 = vshrq_n_u8(p0_01, 4);
                uint8x16_t u2 = vandq_u8(p0_23, vmask), u3 = vshrq_n_u8(p0_23, 4);
                uint8x16_t v0 = vandq_u8(p1_01, vmask), v1 = vshrq_n_u8(p1_01, 4);
                uint8x16_t v2 = vandq_u8(p1_23, vmask), v3 = vshrq_n_u8(p1_23, 4);

                for (int mp = 0; mp < MPAIRS; mp++) {
                    const int8_t *x = abuf->xq_i8mm + ((size_t)mp * (size_t)nb + (size_t)bi) * 64u;
                    int8x16_t x0 = vld1q_s8(x + 0),  x1 = vld1q_s8(x + 16);
                    int8x16_t x2 = vld1q_s8(x + 32), x3 = vld1q_s8(x + 48);
                    int32x4_t d0 = vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32(vdupq_n_s32(0), u0, x0), u1, x1), u2, x2), u3, x3);
                    int32x4_t d1 = vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32(vdupq_n_s32(0), v0, x0), v1, x1), v2, x2), v3, x3);
                    float32x4_t xs  = vld1q_f32(abuf->xs_us   + ((size_t)mp * (size_t)nb + (size_t)bi) * 4u);
                    float32x4_t xsm = vld1q_f32(abuf->xsum_us + ((size_t)mp * (size_t)nb + (size_t)bi) * 4u);
                    float32x4_t f0 = vfmaq_f32(vmulq_f32(b_lo, xsm), vcvtq_f32_s32(d0), vmulq_f32(a_lo, xs));
                    float32x4_t f1 = vfmaq_f32(vmulq_f32(b_hi, xsm), vcvtq_f32_s32(d1), vmulq_f32(a_hi, xs));
                    if (mp == 0)      { vf0_0 = vaddq_f32(vf0_0, f0); vf1_0 = vaddq_f32(vf1_0, f1); }
                    else if (mp == 1) { vf0_1 = vaddq_f32(vf0_1, f0); vf1_1 = vaddq_f32(vf1_1, f1); }
                    else if (mp == 2) { vf0_2 = vaddq_f32(vf0_2, f0); vf1_2 = vaddq_f32(vf1_2, f1); }
                    else              { vf0_3 = vaddq_f32(vf0_3, f0); vf1_3 = vaddq_f32(vf1_3, f1); }
                }
            }
        }
        vst1q_f32(y + (size_t)0 * (size_t)y_stride + r, vuzp1q_f32(vf0_0, vf1_0));
        if (M > 1) vst1q_f32(y + (size_t)1 * (size_t)y_stride + r, vuzp2q_f32(vf0_0, vf1_0));
        if (MPAIRS >= 2) {
            if (M > 2) vst1q_f32(y + (size_t)2 * (size_t)y_stride + r, vuzp1q_f32(vf0_1, vf1_1));
            if (M > 3) vst1q_f32(y + (size_t)3 * (size_t)y_stride + r, vuzp2q_f32(vf0_1, vf1_1));
        }
        if (MPAIRS >= 3) {
            if (M > 4) vst1q_f32(y + (size_t)4 * (size_t)y_stride + r, vuzp1q_f32(vf0_2, vf1_2));
            if (M > 5) vst1q_f32(y + (size_t)5 * (size_t)y_stride + r, vuzp2q_f32(vf0_2, vf1_2));
        }
        if (MPAIRS >= 4) {
            if (M > 6) vst1q_f32(y + (size_t)6 * (size_t)y_stride + r, vuzp1q_f32(vf0_3, vf1_3));
            if (M > 7) vst1q_f32(y + (size_t)7 * (size_t)y_stride + r, vuzp2q_f32(vf0_3, vf1_3));
        }
    }
    (void)N;
}

static inline __attribute__((always_inline)) void v4_gemm_q8i8mm4_panel_T(
    const int8_t * restrict xq_base, const float * restrict xs_base,
    const uint8_t * restrict w_base, int N, int K, int M,
    float * restrict y, int y_stride, int q0, int q1, const int MPAIRS
) {
    const int nb = K / 32, n_b2 = nb / 2;
    for (int q = q0; q < q1; q++) {
        const int r = q * 4;
        const uint8_t *wp = w_base + (size_t)q * (size_t)n_b2 * 272u;
        float32x4_t vf0_0 = vdupq_n_f32(0), vf0_1 = vdupq_n_f32(0), vf0_2 = vdupq_n_f32(0), vf0_3 = vdupq_n_f32(0);
        float32x4_t vf1_0 = vdupq_n_f32(0), vf1_1 = vdupq_n_f32(0), vf1_2 = vdupq_n_f32(0), vf1_3 = vdupq_n_f32(0);
        for (int b2 = 0; b2 < n_b2; b2++) {
            const uint8_t *p = wp + (size_t)b2 * 272u;
            __builtin_prefetch(p + 544, 0, 1);
            float16x8_t vs16 = vld1q_f16((const __fp16 *)(p + 256));
            float32x4_t sa = vcvt_f32_f16(vget_low_f16(vs16));
            float32x4_t sb = vcvt_f32_f16(vget_high_f16(vs16));

            #define V4_Q8_MP_INTERLEAVE(MP, VF0, VF1, BI, U0, U1, U2, U3, V0, V1, V2, V3, S0, S1) do { \
                const int8_t *xp_ = xq_base + ((size_t)(MP) * (size_t)nb + (size_t)(BI)) * 64u; \
                float32x4_t xs_  = vld1q_f32(xs_base + ((size_t)(MP) * (size_t)nb + (size_t)(BI)) * 4u); \
                float32x4_t sc0_ = vmulq_f32(xs_, (S0)); \
                float32x4_t sc1_ = vmulq_f32(xs_, (S1)); \
                int8x16_t xk_ = vld1q_s8(xp_ + 0); \
                int32x4_t a0_ = vmmlaq_s32(vdupq_n_s32(0), xk_, (U0)); \
                int32x4_t a1_ = vmmlaq_s32(vdupq_n_s32(0), xk_, (V0)); \
                xk_ = vld1q_s8(xp_ + 16); \
                a0_ = vmmlaq_s32(a0_, xk_, (U1)); \
                a1_ = vmmlaq_s32(a1_, xk_, (V1)); \
                xk_ = vld1q_s8(xp_ + 32); \
                a0_ = vmmlaq_s32(a0_, xk_, (U2)); \
                a1_ = vmmlaq_s32(a1_, xk_, (V2)); \
                xk_ = vld1q_s8(xp_ + 48); \
                a0_ = vmmlaq_s32(a0_, xk_, (U3)); \
                a1_ = vmmlaq_s32(a1_, xk_, (V3)); \
                (VF0) = vfmaq_f32((VF0), vcvtq_f32_s32(a0_), sc0_); \
                (VF1) = vfmaq_f32((VF1), vcvtq_f32_s32(a1_), sc1_); \
            } while (0)

            #define V4_Q8_SUB_BLOCK(SUB_IDX, SC_VEC) do { \
                const int bi_ = b2 * 2 + (SUB_IDX); \
                float32x4_t s0_ = vcombine_f32(vget_low_f32(SC_VEC),  vget_low_f32(SC_VEC)); \
                float32x4_t s1_ = vcombine_f32(vget_high_f32(SC_VEC), vget_high_f32(SC_VEC)); \
                const int8_t *w0_ = (const int8_t *)(p + (SUB_IDX) * 128); \
                const int8_t *w1_ = w0_ + 64; \
                int8x16_t u0_ = vld1q_s8(w0_ + 0), u1_ = vld1q_s8(w0_ + 16), u2_ = vld1q_s8(w0_ + 32), u3_ = vld1q_s8(w0_ + 48); \
                int8x16_t v0_ = vld1q_s8(w1_ + 0), v1_ = vld1q_s8(w1_ + 16), v2_ = vld1q_s8(w1_ + 32), v3_ = vld1q_s8(w1_ + 48); \
                V4_Q8_MP_INTERLEAVE(0, vf0_0, vf1_0, bi_, u0_, u1_, u2_, u3_, v0_, v1_, v2_, v3_, s0_, s1_); \
                if (MPAIRS >= 2) V4_Q8_MP_INTERLEAVE(1, vf0_1, vf1_1, bi_, u0_, u1_, u2_, u3_, v0_, v1_, v2_, v3_, s0_, s1_); \
                if (MPAIRS >= 3) V4_Q8_MP_INTERLEAVE(2, vf0_2, vf1_2, bi_, u0_, u1_, u2_, u3_, v0_, v1_, v2_, v3_, s0_, s1_); \
                if (MPAIRS >= 4) V4_Q8_MP_INTERLEAVE(3, vf0_3, vf1_3, bi_, u0_, u1_, u2_, u3_, v0_, v1_, v2_, v3_, s0_, s1_); \
            } while (0)

            V4_Q8_SUB_BLOCK(0, sa);
            V4_Q8_SUB_BLOCK(1, sb);

            #undef V4_Q8_SUB_BLOCK
            #undef V4_Q8_MP_INTERLEAVE
        }
        vst1q_f32(y + (size_t)0 * (size_t)y_stride + r, vcombine_f32(vget_low_f32(vf0_0),  vget_low_f32(vf1_0)));
        if (M > 1) vst1q_f32(y + (size_t)1 * (size_t)y_stride + r, vcombine_f32(vget_high_f32(vf0_0), vget_high_f32(vf1_0)));
        if (MPAIRS >= 2) {
            if (M > 2) vst1q_f32(y + (size_t)2 * (size_t)y_stride + r, vcombine_f32(vget_low_f32(vf0_1),  vget_low_f32(vf1_1)));
            if (M > 3) vst1q_f32(y + (size_t)3 * (size_t)y_stride + r, vcombine_f32(vget_high_f32(vf0_1), vget_high_f32(vf1_1)));
        }
        if (MPAIRS >= 3) {
            if (M > 4) vst1q_f32(y + (size_t)4 * (size_t)y_stride + r, vcombine_f32(vget_low_f32(vf0_2),  vget_low_f32(vf1_2)));
            if (M > 5) vst1q_f32(y + (size_t)5 * (size_t)y_stride + r, vcombine_f32(vget_high_f32(vf0_2), vget_high_f32(vf1_2)));
        }
        if (MPAIRS >= 4) {
            if (M > 6) vst1q_f32(y + (size_t)6 * (size_t)y_stride + r, vcombine_f32(vget_low_f32(vf0_3),  vget_low_f32(vf1_3)));
            if (M > 7) vst1q_f32(y + (size_t)7 * (size_t)y_stride + r, vcombine_f32(vget_high_f32(vf0_3), vget_high_f32(vf1_3)));
        }
    }
    (void)N;
}

static inline __attribute__((always_inline)) void v4_gemm_q8i8mm4_T(
    const TriPiV4ActBuf *abuf, const uint8_t *w_base, int N, int K, int M,
    float *y, int y_stride, int q0, int q1, const int MPAIRS
) {
    v4_gemm_q8i8mm4_panel_T(abuf->xq_i8mm, abuf->xs_vec, w_base, N, K, M, y, y_stride, q0, q1, MPAIRS);
}

static inline __attribute__((always_inline)) void v4_q8_0_smmla_4rows_panel_T(
    const int8_t * restrict xq_base, const float * restrict xs_base,
    const uint8_t * restrict w_base, size_t rb, int K, int M,
    float * restrict y, int y_stride, int r0, int r1, const int MPAIRS
) {
    const int nb32 = K / 32;
    for (int r = r0; r + 4 <= r1; r += 4) {
        const uint8_t *w0 = w_base + (size_t)(r + 0) * rb;
        const uint8_t *w1 = w_base + (size_t)(r + 1) * rb;
        const uint8_t *w2 = w_base + (size_t)(r + 2) * rb;
        const uint8_t *w3 = w_base + (size_t)(r + 3) * rb;
        float32x4_t vf0_0 = vdupq_n_f32(0), vf0_1 = vdupq_n_f32(0), vf0_2 = vdupq_n_f32(0), vf0_3 = vdupq_n_f32(0);
        float32x4_t vf1_0 = vdupq_n_f32(0), vf1_1 = vdupq_n_f32(0), vf1_2 = vdupq_n_f32(0), vf1_3 = vdupq_n_f32(0);
        for (int b = 0; b < nb32; b++) {
            const size_t off = (size_t)b * 34u;
            const uint8_t *wb0 = w0 + off, *wb1 = w1 + off, *wb2 = w2 + off, *wb3 = w3 + off;
            __builtin_prefetch(wb0 + 272, 0, 1);
            __builtin_prefetch(wb1 + 272, 0, 1);
            __builtin_prefetch(wb2 + 272, 0, 1);
            __builtin_prefetch(wb3 + 272, 0, 1);
            uint16_t hd0, hd1, hd2, hd3;
            memcpy(&hd0, wb0, 2); memcpy(&hd1, wb1, 2);
            memcpy(&hd2, wb2, 2); memcpy(&hd3, wb3, 2);
            float32x2_t d01 = vset_lane_f32(tripi_fp16_to_f32(hd1), vdup_n_f32(tripi_fp16_to_f32(hd0)), 1);
            float32x2_t d23 = vset_lane_f32(tripi_fp16_to_f32(hd3), vdup_n_f32(tripi_fp16_to_f32(hd2)), 1);
            float32x4_t s0 = vcombine_f32(d01, d01);
            float32x4_t s1 = vcombine_f32(d23, d23);
            int8x16_t a0 = vld1q_s8((const int8_t *)(wb0 + 2)), a1 = vld1q_s8((const int8_t *)(wb0 + 18));
            int8x16_t b0 = vld1q_s8((const int8_t *)(wb1 + 2)), b1 = vld1q_s8((const int8_t *)(wb1 + 18));
            int8x16_t u0 = vcombine_s8(vget_low_s8(a0),  vget_low_s8(b0));
            int8x16_t u1 = vcombine_s8(vget_high_s8(a0), vget_high_s8(b0));
            int8x16_t u2 = vcombine_s8(vget_low_s8(a1),  vget_low_s8(b1));
            int8x16_t u3 = vcombine_s8(vget_high_s8(a1), vget_high_s8(b1));
            int8x16_t c0 = vld1q_s8((const int8_t *)(wb2 + 2)), c1 = vld1q_s8((const int8_t *)(wb2 + 18));
            int8x16_t e0 = vld1q_s8((const int8_t *)(wb3 + 2)), e1 = vld1q_s8((const int8_t *)(wb3 + 18));
            int8x16_t v0 = vcombine_s8(vget_low_s8(c0),  vget_low_s8(e0));
            int8x16_t v1 = vcombine_s8(vget_high_s8(c0), vget_high_s8(e0));
            int8x16_t v2 = vcombine_s8(vget_low_s8(c1),  vget_low_s8(e1));
            int8x16_t v3 = vcombine_s8(vget_high_s8(c1), vget_high_s8(e1));
            #define V4_RAWQ8_MP(MP, VF0, VF1) do { \
                const int8_t *xp_ = xq_base + ((size_t)(MP) * (size_t)nb32 + (size_t)b) * 64u; \
                float32x4_t xs_  = vld1q_f32(xs_base + ((size_t)(MP) * (size_t)nb32 + (size_t)b) * 4u); \
                float32x4_t sc0_ = vmulq_f32(xs_, s0); \
                float32x4_t sc1_ = vmulq_f32(xs_, s1); \
                int8x16_t xk_ = vld1q_s8(xp_ + 0); \
                int32x4_t p0_ = vmmlaq_s32(vdupq_n_s32(0), xk_, u0); \
                int32x4_t p1_ = vmmlaq_s32(vdupq_n_s32(0), xk_, v0); \
                xk_ = vld1q_s8(xp_ + 16); \
                p0_ = vmmlaq_s32(p0_, xk_, u1); p1_ = vmmlaq_s32(p1_, xk_, v1); \
                xk_ = vld1q_s8(xp_ + 32); \
                p0_ = vmmlaq_s32(p0_, xk_, u2); p1_ = vmmlaq_s32(p1_, xk_, v2); \
                xk_ = vld1q_s8(xp_ + 48); \
                p0_ = vmmlaq_s32(p0_, xk_, u3); p1_ = vmmlaq_s32(p1_, xk_, v3); \
                (VF0) = vfmaq_f32((VF0), vcvtq_f32_s32(p0_), sc0_); \
                (VF1) = vfmaq_f32((VF1), vcvtq_f32_s32(p1_), sc1_); \
            } while (0)
            V4_RAWQ8_MP(0, vf0_0, vf1_0);
            if (MPAIRS >= 2) V4_RAWQ8_MP(1, vf0_1, vf1_1);
            if (MPAIRS >= 3) V4_RAWQ8_MP(2, vf0_2, vf1_2);
            if (MPAIRS >= 4) V4_RAWQ8_MP(3, vf0_3, vf1_3);
            #undef V4_RAWQ8_MP
        }
        vst1q_f32(y + (size_t)0 * (size_t)y_stride + r, vcombine_f32(vget_low_f32(vf0_0),  vget_low_f32(vf1_0)));
        if (M > 1) vst1q_f32(y + (size_t)1 * (size_t)y_stride + r, vcombine_f32(vget_high_f32(vf0_0), vget_high_f32(vf1_0)));
        if (MPAIRS >= 2) {
            if (M > 2) vst1q_f32(y + (size_t)2 * (size_t)y_stride + r, vcombine_f32(vget_low_f32(vf0_1),  vget_low_f32(vf1_1)));
            if (M > 3) vst1q_f32(y + (size_t)3 * (size_t)y_stride + r, vcombine_f32(vget_high_f32(vf0_1), vget_high_f32(vf1_1)));
        }
        if (MPAIRS >= 3) {
            if (M > 4) vst1q_f32(y + (size_t)4 * (size_t)y_stride + r, vcombine_f32(vget_low_f32(vf0_2),  vget_low_f32(vf1_2)));
            if (M > 5) vst1q_f32(y + (size_t)5 * (size_t)y_stride + r, vcombine_f32(vget_high_f32(vf0_2), vget_high_f32(vf1_2)));
        }
        if (MPAIRS >= 4) {
            if (M > 6) vst1q_f32(y + (size_t)6 * (size_t)y_stride + r, vcombine_f32(vget_low_f32(vf0_3),  vget_low_f32(vf1_3)));
            if (M > 7) vst1q_f32(y + (size_t)7 * (size_t)y_stride + r, vcombine_f32(vget_high_f32(vf0_3), vget_high_f32(vf1_3)));
        }
    }
}

static inline __attribute__((always_inline)) void v4_q8_0_smmla_4rows_T(
    const TriPiV4ActBuf *abuf, const uint8_t * restrict w_base, size_t rb, int K, int M,
    float * restrict y, int y_stride, int r0, int r1, const int MPAIRS
) {
    v4_q8_0_smmla_4rows_panel_T(abuf->xq_i8mm, abuf->xs_vec, w_base, rb, K, M, y, y_stride, r0, r1, MPAIRS);
}

static inline void v4_q8_0_smmla_2rows_m8(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    int K, int M,
    const int8_t * restrict xq, const float * restrict xs,
    float out0[8], float out1[8]
) {
    const int nb32 = K / 32;
    const int mpairs = (M + 1) / 2;
    float32x4_t vf0 = vdupq_n_f32(0), vf1 = vdupq_n_f32(0), vf2 = vdupq_n_f32(0), vf3 = vdupq_n_f32(0);
    for (int b = 0; b < nb32; b++) {
        const uint8_t *wb0 = w0 + (size_t)b * 34u;
        const uint8_t *wb1 = w1 + (size_t)b * 34u;
        uint16_t hd0, hd1;
        memcpy(&hd0, wb0, 2); memcpy(&hd1, wb1, 2);
        float32x2_t d01 = vset_lane_f32(tripi_fp16_to_f32(hd1), vdup_n_f32(tripi_fp16_to_f32(hd0)), 1);
        float32x4_t sw = vcombine_f32(d01, d01);
        int8x16_t a0 = vld1q_s8((const int8_t *)(wb0 + 2)), a1 = vld1q_s8((const int8_t *)(wb0 + 18));
        int8x16_t b0 = vld1q_s8((const int8_t *)(wb1 + 2)), b1 = vld1q_s8((const int8_t *)(wb1 + 18));
        int8x16_t u0 = vcombine_s8(vget_low_s8(a0),  vget_low_s8(b0));
        int8x16_t u1 = vcombine_s8(vget_high_s8(a0), vget_high_s8(b0));
        int8x16_t u2 = vcombine_s8(vget_low_s8(a1),  vget_low_s8(b1));
        int8x16_t u3 = vcombine_s8(vget_high_s8(a1), vget_high_s8(b1));
        for (int mp = 0; mp < mpairs; mp++) {
            const int8_t *xp = xq + ((size_t)mp * (size_t)nb32 + (size_t)b) * 64u;
            int32x4_t dp = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(
                vdupq_n_s32(0), vld1q_s8(xp), u0), vld1q_s8(xp + 16), u1), vld1q_s8(xp + 32), u2), vld1q_s8(xp + 48), u3);
            float32x4_t sc = vmulq_f32(vld1q_f32(xs + ((size_t)mp * (size_t)nb32 + (size_t)b) * 4u), sw);
            if (mp == 0)      vf0 = vfmaq_f32(vf0, vcvtq_f32_s32(dp), sc);
            else if (mp == 1) vf1 = vfmaq_f32(vf1, vcvtq_f32_s32(dp), sc);
            else if (mp == 2) vf2 = vfmaq_f32(vf2, vcvtq_f32_s32(dp), sc);
            else              vf3 = vfmaq_f32(vf3, vcvtq_f32_s32(dp), sc);
        }
    }
    float tmp[4];
    vst1q_f32(tmp, vf0); out0[0] = tmp[0]; out1[0] = tmp[1]; out0[1] = tmp[2]; out1[1] = tmp[3];
    if (mpairs >= 2) { vst1q_f32(tmp, vf1); out0[2] = tmp[0]; out1[2] = tmp[1]; out0[3] = tmp[2]; out1[3] = tmp[3]; }
    if (mpairs >= 3) { vst1q_f32(tmp, vf2); out0[4] = tmp[0]; out1[4] = tmp[1]; out0[5] = tmp[2]; out1[5] = tmp[3]; }
    if (mpairs >= 4) { vst1q_f32(tmp, vf3); out0[6] = tmp[0]; out1[6] = tmp[1]; out0[7] = tmp[2]; out1[7] = tmp[3]; }
}

static inline void v4_q4k_usmmla_2rows_m8(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    int K, int M,
    const int8_t * restrict xq, const float * restrict xs, const float * restrict xsum,
    float out0[8], float out1[8]
) {
    const int nb256 = K / 256;
    const int nb32  = K / 32;
    const int mpairs = (M + 1) / 2;
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float32x4_t vf0 = vdupq_n_f32(0), vf1 = vdupq_n_f32(0), vf2 = vdupq_n_f32(0), vf3 = vdupq_n_f32(0);

    for (int b = 0; b < nb256; b++) {
        const uint8_t *wb0 = w0 + (size_t)b * 144u;
        const uint8_t *wb1 = w1 + (size_t)b * 144u;
        __builtin_prefetch(wb0 + 432, 0, 1);
        __builtin_prefetch(wb1 + 432, 0, 1);
        uint16_t hd0, hdm0, hd1, hdm1;
        memcpy(&hd0, wb0, 2); memcpy(&hdm0, wb0 + 2, 2);
        memcpy(&hd1, wb1, 2); memcpy(&hdm1, wb1 + 2, 2);
        const float d0 = tripi_fp16_to_f32(hd0), dm0 = -tripi_fp16_to_f32(hdm0);
        const float d1 = tripi_fp16_to_f32(hd1), dm1 = -tripi_fp16_to_f32(hdm1);
        uint8_t sc0[8], mn0[8], sc1[8], mn1[8];
        tripi_q4k_unpack_sc(wb0 + 4, sc0, mn0);
        tripi_q4k_unpack_sc(wb1 + 4, sc1, mn1);

        for (int g = 0; g < 4; g++) {
            uint8x16_t a0 = vld1q_u8(wb0 + 16 + g * 32);
            uint8x16_t a1 = vld1q_u8(wb0 + 16 + g * 32 + 16);
            uint8x16_t b0 = vld1q_u8(wb1 + 16 + g * 32);
            uint8x16_t b1 = vld1q_u8(wb1 + 16 + g * 32 + 16);

            #define V4_RUN_SUB32(BI, U0, U1, U2, U3, SIDX) do { \
                float32x4_t va_ = vcombine_f32(vdup_n_f32(d0 * sc0[(SIDX)]), vdup_n_f32(d1 * sc1[(SIDX)])); \
                float32x4_t vb_ = vcombine_f32(vdup_n_f32(dm0 * mn0[(SIDX)]), vdup_n_f32(dm1 * mn1[(SIDX)])); \
                for (int mp = 0; mp < mpairs; mp++) { \
                    const int8_t *xp_ = xq + ((size_t)mp * (size_t)nb32 + (size_t)(BI)) * 64u; \
                    int32x4_t dp_ = vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32( \
                        vdupq_n_s32(0), (U0), vld1q_s8(xp_)), (U1), vld1q_s8(xp_ + 16)), (U2), vld1q_s8(xp_ + 32)), (U3), vld1q_s8(xp_ + 48)); \
                    float32x4_t r_ = vfmaq_f32(vmulq_f32(vb_, vld1q_f32(xsum + ((size_t)mp * (size_t)nb32 + (size_t)(BI)) * 4u)), \
                                               vcvtq_f32_s32(dp_), vmulq_f32(va_, vld1q_f32(xs + ((size_t)mp * (size_t)nb32 + (size_t)(BI)) * 4u))); \
                    if (mp == 0)      vf0 = vaddq_f32(vf0, r_); \
                    else if (mp == 1) vf1 = vaddq_f32(vf1, r_); \
                    else if (mp == 2) vf2 = vaddq_f32(vf2, r_); \
                    else              vf3 = vaddq_f32(vf3, r_); \
                } \
            } while (0)

            {
                uint8x16_t la0 = vandq_u8(a0, mask), la1 = vandq_u8(a1, mask);
                uint8x16_t lb0 = vandq_u8(b0, mask), lb1 = vandq_u8(b1, mask);
                V4_RUN_SUB32(b * 8 + 2 * g,
                             vcombine_u8(vget_low_u8(la0), vget_low_u8(lb0)),
                             vcombine_u8(vget_high_u8(la0), vget_high_u8(lb0)),
                             vcombine_u8(vget_low_u8(la1), vget_low_u8(lb1)),
                             vcombine_u8(vget_high_u8(la1), vget_high_u8(lb1)),
                             2 * g);
            }
            {
                uint8x16_t ha0 = vshrq_n_u8(a0, 4), ha1 = vshrq_n_u8(a1, 4);
                uint8x16_t hb0 = vshrq_n_u8(b0, 4), hb1 = vshrq_n_u8(b1, 4);
                V4_RUN_SUB32(b * 8 + 2 * g + 1,
                             vcombine_u8(vget_low_u8(ha0), vget_low_u8(hb0)),
                             vcombine_u8(vget_high_u8(ha0), vget_high_u8(hb0)),
                             vcombine_u8(vget_low_u8(ha1), vget_low_u8(hb1)),
                             vcombine_u8(vget_high_u8(ha1), vget_high_u8(hb1)),
                             2 * g + 1);
            }
            #undef V4_RUN_SUB32
        }
    }
    float tmp[4];
    vst1q_f32(tmp, vf0); out0[0] = tmp[0]; out0[1] = tmp[1]; out1[0] = tmp[2]; out1[1] = tmp[3];
    if (mpairs >= 2) { vst1q_f32(tmp, vf1); out0[2] = tmp[0]; out0[3] = tmp[1]; out1[2] = tmp[2]; out1[3] = tmp[3]; }
    if (mpairs >= 3) { vst1q_f32(tmp, vf2); out0[4] = tmp[0]; out0[5] = tmp[1]; out1[4] = tmp[2]; out1[5] = tmp[3]; }
    if (mpairs >= 4) { vst1q_f32(tmp, vf3); out0[6] = tmp[0]; out0[7] = tmp[1]; out1[6] = tmp[2]; out1[7] = tmp[3]; }
}

static inline __attribute__((always_inline)) void v4_q4k_usmmla_2rows_T(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int K,
    const int8_t * restrict xq, const float * restrict xs, const float * restrict xsum,
    float out0[16], float out1[16], const int MPAIRS
) {
    const int nb256 = K / 256;
    const int nb32  = K / 32;
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float32x4_t vf0 = vdupq_n_f32(0), vf1 = vdupq_n_f32(0), vf2 = vdupq_n_f32(0), vf3 = vdupq_n_f32(0);
    float32x4_t vf4 = vdupq_n_f32(0), vf5 = vdupq_n_f32(0), vf6 = vdupq_n_f32(0), vf7 = vdupq_n_f32(0);

    for (int b = 0; b < nb256; b++) {
        const uint8_t *wb0 = w0 + (size_t)b * 144u;
        const uint8_t *wb1 = w1 + (size_t)b * 144u;
        __builtin_prefetch(wb0 + 432, 0, 1);
        __builtin_prefetch(wb1 + 432, 0, 1);
        uint16_t hd0, hdm0, hd1, hdm1;
        memcpy(&hd0, wb0, 2); memcpy(&hdm0, wb0 + 2, 2);
        memcpy(&hd1, wb1, 2); memcpy(&hdm1, wb1 + 2, 2);
        const float d0 = tripi_fp16_to_f32(hd0), dm0 = -tripi_fp16_to_f32(hdm0);
        const float d1 = tripi_fp16_to_f32(hd1), dm1 = -tripi_fp16_to_f32(hdm1);
        uint8_t sc0[8], mn0[8], sc1[8], mn1[8];
        tripi_q4k_unpack_sc(wb0 + 4, sc0, mn0);
        tripi_q4k_unpack_sc(wb1 + 4, sc1, mn1);

        for (int g = 0; g < 4; g++) {
            uint8x16_t a0 = vld1q_u8(wb0 + 16 + g * 32);
            uint8x16_t a1 = vld1q_u8(wb0 + 16 + g * 32 + 16);
            uint8x16_t b0 = vld1q_u8(wb1 + 16 + g * 32);
            uint8x16_t b1 = vld1q_u8(wb1 + 16 + g * 32 + 16);

            #define V4_Q4K_MP(MP, VF, BI, U0, U1, U2, U3, VA, VB) do { \
                const int8_t *xp_ = xq + ((size_t)(MP) * (size_t)nb32 + (size_t)(BI)) * 64u; \
                int32x4_t dp_ = vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32( \
                    vdupq_n_s32(0), (U0), vld1q_s8(xp_)), (U1), vld1q_s8(xp_ + 16)), (U2), vld1q_s8(xp_ + 32)), (U3), vld1q_s8(xp_ + 48)); \
                float32x4_t r_ = vfmaq_f32(vmulq_f32((VB), vld1q_f32(xsum + ((size_t)(MP) * (size_t)nb32 + (size_t)(BI)) * 4u)), \
                                           vcvtq_f32_s32(dp_), vmulq_f32((VA), vld1q_f32(xs + ((size_t)(MP) * (size_t)nb32 + (size_t)(BI)) * 4u))); \
                (VF) = vaddq_f32((VF), r_); \
            } while (0)
            #define V4_Q4K_M16(BI, U0, U1, U2, U3, SIDX) do { \
                float32x4_t va_ = vcombine_f32(vdup_n_f32(d0 * sc0[(SIDX)]), vdup_n_f32(d1 * sc1[(SIDX)])); \
                float32x4_t vb_ = vcombine_f32(vdup_n_f32(dm0 * mn0[(SIDX)]), vdup_n_f32(dm1 * mn1[(SIDX)])); \
                V4_Q4K_MP(0, vf0, (BI), (U0), (U1), (U2), (U3), va_, vb_); \
                if (MPAIRS >= 2) V4_Q4K_MP(1, vf1, (BI), (U0), (U1), (U2), (U3), va_, vb_); \
                if (MPAIRS >= 3) V4_Q4K_MP(2, vf2, (BI), (U0), (U1), (U2), (U3), va_, vb_); \
                if (MPAIRS >= 4) V4_Q4K_MP(3, vf3, (BI), (U0), (U1), (U2), (U3), va_, vb_); \
                if (MPAIRS >= 5) V4_Q4K_MP(4, vf4, (BI), (U0), (U1), (U2), (U3), va_, vb_); \
                if (MPAIRS >= 6) V4_Q4K_MP(5, vf5, (BI), (U0), (U1), (U2), (U3), va_, vb_); \
                if (MPAIRS >= 7) V4_Q4K_MP(6, vf6, (BI), (U0), (U1), (U2), (U3), va_, vb_); \
                if (MPAIRS >= 8) V4_Q4K_MP(7, vf7, (BI), (U0), (U1), (U2), (U3), va_, vb_); \
            } while (0)

            {
                uint8x16_t la0 = vandq_u8(a0, mask), la1 = vandq_u8(a1, mask);
                uint8x16_t lb0 = vandq_u8(b0, mask), lb1 = vandq_u8(b1, mask);
                V4_Q4K_M16(b * 8 + 2 * g,
                           vcombine_u8(vget_low_u8(la0),  vget_low_u8(lb0)),
                           vcombine_u8(vget_high_u8(la0), vget_high_u8(lb0)),
                           vcombine_u8(vget_low_u8(la1),  vget_low_u8(lb1)),
                           vcombine_u8(vget_high_u8(la1), vget_high_u8(lb1)),
                           2 * g);
            }
            {
                uint8x16_t ha0 = vshrq_n_u8(a0, 4), ha1 = vshrq_n_u8(a1, 4);
                uint8x16_t hb0 = vshrq_n_u8(b0, 4), hb1 = vshrq_n_u8(b1, 4);
                V4_Q4K_M16(b * 8 + 2 * g + 1,
                           vcombine_u8(vget_low_u8(ha0),  vget_low_u8(hb0)),
                           vcombine_u8(vget_high_u8(ha0), vget_high_u8(hb0)),
                           vcombine_u8(vget_low_u8(ha1),  vget_low_u8(hb1)),
                           vcombine_u8(vget_high_u8(ha1), vget_high_u8(hb1)),
                           2 * g + 1);
            }
            #undef V4_Q4K_M16
            #undef V4_Q4K_MP
        }
    }
    float tmp[4];
    #define V4_Q4K_ST(MP, VF) do { vst1q_f32(tmp, (VF)); out0[(MP)*2]=tmp[0]; out0[(MP)*2+1]=tmp[1]; out1[(MP)*2]=tmp[2]; out1[(MP)*2+1]=tmp[3]; } while (0)
    V4_Q4K_ST(0, vf0);
    if (MPAIRS >= 2) V4_Q4K_ST(1, vf1);
    if (MPAIRS >= 3) V4_Q4K_ST(2, vf2);
    if (MPAIRS >= 4) V4_Q4K_ST(3, vf3);
    if (MPAIRS >= 5) V4_Q4K_ST(4, vf4);
    if (MPAIRS >= 6) V4_Q4K_ST(5, vf5);
    if (MPAIRS >= 7) V4_Q4K_ST(6, vf6);
    if (MPAIRS >= 8) V4_Q4K_ST(7, vf7);
    #undef V4_Q4K_ST
}

static inline void v4_q4k_usmmla_2rows_m16(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int K, int M,
    const int8_t * restrict xq, const float * restrict xs, const float * restrict xsum,
    float out0[16], float out1[16]
) {
    const int mp = (M + 1) / 2;
    switch (mp) {
        case 1: v4_q4k_usmmla_2rows_T(w0, w1, K, xq, xs, xsum, out0, out1, 1); break;
        case 2: v4_q4k_usmmla_2rows_T(w0, w1, K, xq, xs, xsum, out0, out1, 2); break;
        case 3: v4_q4k_usmmla_2rows_T(w0, w1, K, xq, xs, xsum, out0, out1, 3); break;
        case 4: v4_q4k_usmmla_2rows_T(w0, w1, K, xq, xs, xsum, out0, out1, 4); break;
        case 5: v4_q4k_usmmla_2rows_T(w0, w1, K, xq, xs, xsum, out0, out1, 5); break;
        case 6: v4_q4k_usmmla_2rows_T(w0, w1, K, xq, xs, xsum, out0, out1, 6); break;
        case 7: v4_q4k_usmmla_2rows_T(w0, w1, K, xq, xs, xsum, out0, out1, 7); break;
        default: v4_q4k_usmmla_2rows_T(w0, w1, K, xq, xs, xsum, out0, out1, 8); break;
    }
}

static inline __attribute__((always_inline)) void v4_q5k_usmmla_2rows_T(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int K,
    const int8_t * restrict xq, const float * restrict xs, const float * restrict xsum,
    float out0[16], float out1[16], const int MPAIRS
) {
    const int nb256 = K / 256;
    const int nb32  = K / 32;
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const uint8x16_t v16  = vdupq_n_u8(16);
    float32x4_t vf0 = vdupq_n_f32(0), vf1 = vdupq_n_f32(0), vf2 = vdupq_n_f32(0), vf3 = vdupq_n_f32(0);
    float32x4_t vf4 = vdupq_n_f32(0), vf5 = vdupq_n_f32(0), vf6 = vdupq_n_f32(0), vf7 = vdupq_n_f32(0);

    for (int b = 0; b < nb256; b++) {
        const uint8_t *wb0 = w0 + (size_t)b * 176u;
        const uint8_t *wb1 = w1 + (size_t)b * 176u;
        __builtin_prefetch(wb0 + 528, 0, 1);
        __builtin_prefetch(wb1 + 528, 0, 1);
        uint16_t hd0, hdm0, hd1, hdm1;
        memcpy(&hd0, wb0, 2); memcpy(&hdm0, wb0 + 2, 2);
        memcpy(&hd1, wb1, 2); memcpy(&hdm1, wb1 + 2, 2);
        const float d0 = tripi_fp16_to_f32(hd0), dm0 = -tripi_fp16_to_f32(hdm0);
        const float d1 = tripi_fp16_to_f32(hd1), dm1 = -tripi_fp16_to_f32(hdm1);
        uint8_t sc0[8], mn0[8], sc1[8], mn1[8];
        tripi_q4k_unpack_sc(wb0 + 4, sc0, mn0);
        tripi_q4k_unpack_sc(wb1 + 4, sc1, mn1);
        uint8x16_t h0_0 = vld1q_u8(wb0 + 16), h1_0 = vld1q_u8(wb0 + 32);
        uint8x16_t h0_1 = vld1q_u8(wb1 + 16), h1_1 = vld1q_u8(wb1 + 32);
        uint8_t u1 = 1, u2 = 2;

        for (int g = 0; g < 4; g++) {
            uint8x16_t a0 = vld1q_u8(wb0 + 48 + g * 32);
            uint8x16_t a1 = vld1q_u8(wb0 + 48 + g * 32 + 16);
            uint8x16_t b0 = vld1q_u8(wb1 + 48 + g * 32);
            uint8x16_t b1 = vld1q_u8(wb1 + 48 + g * 32 + 16);
            uint8x16_t vu1 = vdupq_n_u8(u1), vu2 = vdupq_n_u8(u2);

            #define V4_Q5_MP(MP, VF, BI, U0, U1, U2, U3, VA, VB) do { \
                const int8_t *xp_ = xq + ((size_t)(MP) * (size_t)nb32 + (size_t)(BI)) * 64u; \
                int32x4_t dp_ = vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32( \
                    vdupq_n_s32(0), (U0), vld1q_s8(xp_)), (U1), vld1q_s8(xp_ + 16)), (U2), vld1q_s8(xp_ + 32)), (U3), vld1q_s8(xp_ + 48)); \
                float32x4_t r_ = vfmaq_f32(vmulq_f32((VB), vld1q_f32(xsum + ((size_t)(MP) * (size_t)nb32 + (size_t)(BI)) * 4u)), \
                                           vcvtq_f32_s32(dp_), vmulq_f32((VA), vld1q_f32(xs + ((size_t)(MP) * (size_t)nb32 + (size_t)(BI)) * 4u))); \
                (VF) = vaddq_f32((VF), r_); \
            } while (0)
            #define V4_Q5_M16(BI, U0, U1, U2, U3, SIDX) do { \
                float32x4_t va_ = vcombine_f32(vdup_n_f32(d0 * sc0[(SIDX)]), vdup_n_f32(d1 * sc1[(SIDX)])); \
                float32x4_t vb_ = vcombine_f32(vdup_n_f32(dm0 * mn0[(SIDX)]), vdup_n_f32(dm1 * mn1[(SIDX)])); \
                V4_Q5_MP(0, vf0, (BI), (U0), (U1), (U2), (U3), va_, vb_); \
                if (MPAIRS >= 2) V4_Q5_MP(1, vf1, (BI), (U0), (U1), (U2), (U3), va_, vb_); \
                if (MPAIRS >= 3) V4_Q5_MP(2, vf2, (BI), (U0), (U1), (U2), (U3), va_, vb_); \
                if (MPAIRS >= 4) V4_Q5_MP(3, vf3, (BI), (U0), (U1), (U2), (U3), va_, vb_); \
                if (MPAIRS >= 5) V4_Q5_MP(4, vf4, (BI), (U0), (U1), (U2), (U3), va_, vb_); \
                if (MPAIRS >= 6) V4_Q5_MP(5, vf5, (BI), (U0), (U1), (U2), (U3), va_, vb_); \
                if (MPAIRS >= 7) V4_Q5_MP(6, vf6, (BI), (U0), (U1), (U2), (U3), va_, vb_); \
                if (MPAIRS >= 8) V4_Q5_MP(7, vf7, (BI), (U0), (U1), (U2), (U3), va_, vb_); \
            } while (0)

            {
                uint8x16_t la0 = vorrq_u8(vandq_u8(a0, mask), vandq_u8(vtstq_u8(h0_0, vu1), v16));
                uint8x16_t la1 = vorrq_u8(vandq_u8(a1, mask), vandq_u8(vtstq_u8(h1_0, vu1), v16));
                uint8x16_t lb0 = vorrq_u8(vandq_u8(b0, mask), vandq_u8(vtstq_u8(h0_1, vu1), v16));
                uint8x16_t lb1 = vorrq_u8(vandq_u8(b1, mask), vandq_u8(vtstq_u8(h1_1, vu1), v16));
                V4_Q5_M16(b * 8 + 2 * g,
                          vcombine_u8(vget_low_u8(la0),  vget_low_u8(lb0)),
                          vcombine_u8(vget_high_u8(la0), vget_high_u8(lb0)),
                          vcombine_u8(vget_low_u8(la1),  vget_low_u8(lb1)),
                          vcombine_u8(vget_high_u8(la1), vget_high_u8(lb1)),
                          2 * g);
            }
            {
                uint8x16_t ha0 = vorrq_u8(vshrq_n_u8(a0, 4), vandq_u8(vtstq_u8(h0_0, vu2), v16));
                uint8x16_t ha1 = vorrq_u8(vshrq_n_u8(a1, 4), vandq_u8(vtstq_u8(h1_0, vu2), v16));
                uint8x16_t hb0 = vorrq_u8(vshrq_n_u8(b0, 4), vandq_u8(vtstq_u8(h0_1, vu2), v16));
                uint8x16_t hb1 = vorrq_u8(vshrq_n_u8(b1, 4), vandq_u8(vtstq_u8(h1_1, vu2), v16));
                V4_Q5_M16(b * 8 + 2 * g + 1,
                          vcombine_u8(vget_low_u8(ha0),  vget_low_u8(hb0)),
                          vcombine_u8(vget_high_u8(ha0), vget_high_u8(hb0)),
                          vcombine_u8(vget_low_u8(ha1),  vget_low_u8(hb1)),
                          vcombine_u8(vget_high_u8(ha1), vget_high_u8(hb1)),
                          2 * g + 1);
            }
            #undef V4_Q5_M16
            #undef V4_Q5_MP
            u1 <<= 2; u2 <<= 2;
        }
    }
    float tmp[4];
    #define V4_Q5K_ST(MP, VF) do { vst1q_f32(tmp, (VF)); out0[(MP)*2]=tmp[0]; out0[(MP)*2+1]=tmp[1]; out1[(MP)*2]=tmp[2]; out1[(MP)*2+1]=tmp[3]; } while (0)
    V4_Q5K_ST(0, vf0);
    if (MPAIRS >= 2) V4_Q5K_ST(1, vf1);
    if (MPAIRS >= 3) V4_Q5K_ST(2, vf2);
    if (MPAIRS >= 4) V4_Q5K_ST(3, vf3);
    if (MPAIRS >= 5) V4_Q5K_ST(4, vf4);
    if (MPAIRS >= 6) V4_Q5K_ST(5, vf5);
    if (MPAIRS >= 7) V4_Q5K_ST(6, vf6);
    if (MPAIRS >= 8) V4_Q5K_ST(7, vf7);
    #undef V4_Q5K_ST
}

static inline void v4_q5k_usmmla_2rows_m16(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int K, int M,
    const int8_t * restrict xq, const float * restrict xs, const float * restrict xsum,
    float out0[16], float out1[16]
) {
    const int mp = (M + 1) / 2;
    switch (mp) {
        case 1: v4_q5k_usmmla_2rows_T(w0, w1, K, xq, xs, xsum, out0, out1, 1); break;
        case 2: v4_q5k_usmmla_2rows_T(w0, w1, K, xq, xs, xsum, out0, out1, 2); break;
        case 3: v4_q5k_usmmla_2rows_T(w0, w1, K, xq, xs, xsum, out0, out1, 3); break;
        case 4: v4_q5k_usmmla_2rows_T(w0, w1, K, xq, xs, xsum, out0, out1, 4); break;
        case 5: v4_q5k_usmmla_2rows_T(w0, w1, K, xq, xs, xsum, out0, out1, 5); break;
        case 6: v4_q5k_usmmla_2rows_T(w0, w1, K, xq, xs, xsum, out0, out1, 6); break;
        case 7: v4_q5k_usmmla_2rows_T(w0, w1, K, xq, xs, xsum, out0, out1, 7); break;
        default: v4_q5k_usmmla_2rows_T(w0, w1, K, xq, xs, xsum, out0, out1, 8); break;
    }
}

static inline void v4_pack_q8k_smmla_m16(
    const TriPiQ8KBlock * restrict x_base, int x_stride_nb, int nb, int mc,
    int8_t * restrict xq_out, float * restrict xs_out
) {
    tripi_pack_q8k_smmla_m16(x_base, x_stride_nb, nb, mc, xq_out, xs_out);
}

static inline void v4_pack_q80_smmla_m8(
    const TriPiQ80Block * restrict x_base, int x_stride_nb, int nb32, int mc,
    int8_t * restrict xq_out, float * restrict xs_out
) {
    tripi_pack_q80_smmla_m8(x_base, x_stride_nb, nb32, mc, xq_out, xs_out);
}

static inline void v4_iq_smmla_2rows_dispatch(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int fmt, int nb, int mc,
    const int8_t * restrict xq, const float * restrict xd, float out0[16], float out1[16]
) {
    tripi_iq_smmla_2rows_dispatch(w0, w1, fmt, nb, mc, xq, xd, out0, out1);
}

static inline void v4_iq4nl_smmla_2rows_m16(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int nb32, int mc,
    const int8_t * restrict xq, const float * restrict xd, float out0[16], float out1[16]
) {
    tripi_iq4nl_smmla_2rows_m16(w0, w1, nb32, mc, xq, xd, out0, out1);
}

static inline void v4_q3kf_smmla_4rows_m16(
    const uint8_t * restrict w4, int nb, int mc,
    const int8_t * restrict xq, const float * restrict xd,
    float out0[16], float out1[16], float out2[16], float out3[16]
) {
    tripi_q3kf_smmla_4rows_m16(w4, nb, mc, xq, xd, out0, out1, out2, out3);
}

static inline void v4_iq1mf_smmla_4rows_m16(
    const uint8_t * restrict w4, int nb, int mc,
    const int8_t * restrict xq, const float * restrict xd,
    float out0[16], float out1[16], float out2[16], float out3[16]
) {
    tripi_iq1mf_smmla_4rows_m16(w4, nb, mc, xq, xd, out0, out1, out2, out3);
}

static inline void v4_q2k_usmmla_2rows_m16(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int nb, int mc,
    const int8_t * restrict xq, const float * restrict xd,
    const TriPiQ8KBlock * restrict q8k, int q8_stride,
    float out0[16], float out1[16]
) {
    tripi_q2k_usmmla_2rows_m16(w0, w1, nb, mc, xq, xd, q8k, q8_stride, out0, out1);
}

#else /* Portable C11 scalar fallbacks for prepacked & USMMLA/SMMLA kernels */

static inline void v4_unpack_i8mm_act_row(
    const int8_t *xq, const float *xs, int nb32, int m, int is_us, float *out_x
) {
    const int mp = m / 2;
    const int lane = m & 1;
    for (int b = 0; b < nb32; b++) {
        const float *sp = xs + ((size_t)mp * (size_t)nb32 + (size_t)b) * 4u;
        const float s = is_us ? sp[lane] : sp[lane * 2];
        const int8_t *xp = xq + ((size_t)mp * (size_t)nb32 + (size_t)b) * 64u;
        for (int c = 0; c < 4; c++) {
            const int8_t *src = xp + c * 16 + lane * 8;
            for (int k = 0; k < 8; k++) {
                out_x[b * 32 + c * 8 + k] = (float)src[k] * s;
            }
        }
    }
}

static inline void v4_unpack_q8k_smmla_act_row(
    const int8_t *xq, const float *xd, int nb256, int m, float *out_x
) {
    const int mp = m / 2;
    const int lane = m & 1;
    for (int b = 0; b < nb256; b++) {
        const float d = xd[((size_t)mp * (size_t)nb256 + (size_t)b) * 4u + (size_t)(lane * 2)];
        const int8_t *xp = xq + ((size_t)mp * (size_t)nb256 + (size_t)b) * 512u;
        for (int c = 0; c < 32; c++) {
            const int8_t *src = xp + c * 16 + lane * 8;
            for (int k = 0; k < 8; k++) {
                out_x[b * 256 + c * 8 + k] = (float)src[k] * d;
            }
        }
    }
}

static inline void v4_pack_q8k_smmla_m16(
    const TriPiQ8KBlock * restrict x_base, int x_stride_nb, int nb, int mc,
    int8_t * restrict xq_out, float * restrict xs_out
) {
    const int mpairs = (mc + 1) / 2;
    for (int mp = 0; mp < mpairs; mp++) {
        const int m0 = mp * 2, m1 = m0 + 1;
        for (int b = 0; b < nb; b++) {
            const TriPiQ8KBlock *b0 = &x_base[(size_t)m0 * (size_t)x_stride_nb + (size_t)b];
            const TriPiQ8KBlock *b1 = (m1 < mc) ? &x_base[(size_t)m1 * (size_t)x_stride_nb + (size_t)b] : NULL;
            float *xs = xs_out + ((size_t)mp * (size_t)nb + (size_t)b) * 4u;
            xs[0] = b0->d; xs[1] = b0->d;
            xs[2] = b1 ? b1->d : 0.0f; xs[3] = xs[2];
            int8_t *dst = xq_out + ((size_t)mp * (size_t)nb + (size_t)b) * 512u;
            for (int c = 0; c < 32; c++) {
                memcpy(dst + c * 16 + 0, b0->qs + c * 8, 8);
                if (b1) memcpy(dst + c * 16 + 8, b1->qs + c * 8, 8);
                else    memset(dst + c * 16 + 8, 0, 8);
            }
        }
    }
}

static inline void v4_pack_q80_smmla_m8(
    const TriPiQ80Block * restrict x_base, int x_stride_nb, int nb32, int mc,
    int8_t * restrict xq_out, float * restrict xs_out
) {
    const int mpairs = (mc + 1) / 2;
    for (int mp = 0; mp < mpairs; mp++) {
        const int m0 = mp * 2, m1 = m0 + 1;
        for (int b = 0; b < nb32; b++) {
            const TriPiQ80Block *b0 = &x_base[(size_t)m0 * (size_t)x_stride_nb + (size_t)b];
            const TriPiQ80Block *b1 = (m1 < mc) ? &x_base[(size_t)m1 * (size_t)x_stride_nb + (size_t)b] : NULL;
            float *xs = xs_out + ((size_t)mp * (size_t)nb32 + (size_t)b) * 4u;
            xs[0] = b0->d; xs[1] = b0->d;
            xs[2] = b1 ? b1->d : 0.0f; xs[3] = xs[2];
            int8_t *dst = xq_out + ((size_t)mp * (size_t)nb32 + (size_t)b) * 64u;
            for (int c = 0; c < 4; c++) {
                memcpy(dst + c * 16 + 0, b0->qs + c * 8, 8);
                if (b1) memcpy(dst + c * 16 + 8, b1->qs + c * 8, 8);
                else    memset(dst + c * 16 + 8, 0, 8);
            }
        }
    }
}

static inline void v4_dequant_q4g32_4rows(const uint8_t *wp, int K, float w0[TRIPI_V4_MAX_K],
                                          float w1[TRIPI_V4_MAX_K], float w2[TRIPI_V4_MAX_K], float w3[TRIPI_V4_MAX_K]) {
    float *ws[4] = { w0, w1, w2, w3 };
    const int n_b2 = K / 64;
    for (int b2 = 0; b2 < n_b2; b2++) {
        const uint8_t *p = wp + (size_t)b2 * 160u;
        uint16_t pa[8], pb[8];
        memcpy(pa, p + 128, 16);
        memcpy(pb, p + 144, 16);
        for (int sub = 0; sub < 2; sub++) {
            const uint8_t *ps = p + sub * 64;
            const int k0 = b2 * 64 + sub * 32;
            for (int pair = 0; pair < 2; pair++) {
                const uint8_t *pp = ps + pair * 32;
                int ra = pair * 2, rb = pair * 2 + 1;
                float aa = tripi_fp16_to_f32(pa[sub * 4 + ra]);
                float ba = tripi_fp16_to_f32(pb[sub * 4 + ra]);
                float ab = tripi_fp16_to_f32(pa[sub * 4 + rb]);
                float bb = tripi_fp16_to_f32(pb[sub * 4 + rb]);
                for (int k = 0; k < 8; k++) {
                    ws[ra][k0 +  0 + k] = aa * (float)(pp[0  + k] & 0x0Fu) + ba;
                    ws[ra][k0 +  8 + k] = aa * (float)(pp[0  + k] >> 4)    + ba;
                    ws[rb][k0 +  0 + k] = ab * (float)(pp[8  + k] & 0x0Fu) + bb;
                    ws[rb][k0 +  8 + k] = ab * (float)(pp[8  + k] >> 4)    + bb;
                    ws[ra][k0 + 16 + k] = aa * (float)(pp[16 + k] & 0x0Fu) + ba;
                    ws[ra][k0 + 24 + k] = aa * (float)(pp[16 + k] >> 4)    + ba;
                    ws[rb][k0 + 16 + k] = ab * (float)(pp[24 + k] & 0x0Fu) + bb;
                    ws[rb][k0 + 24 + k] = ab * (float)(pp[24 + k] >> 4)    + bb;
                }
            }
        }
    }
}

static inline void v4_gemm_q4g32_scalar(
    const TriPiV4ActBuf *abuf, const uint8_t *w_base, int N, int K, int M,
    float *y, int y_stride, int q0, int q1
) {
    (void)N;
    const int nb = K / 32, n_b2 = K / 64;
    for (int q = q0; q < q1; q++) {
        const int r = q * 4;
        const uint8_t *wp = w_base + (size_t)q * (size_t)n_b2 * 160u;
        float acc[8][4];
        memset(acc, 0, sizeof(acc));
        for (int b2 = 0; b2 < n_b2; b2++) {
            const uint8_t *p = wp + (size_t)b2 * 160u;
            uint16_t pa[8], pb[8];
            memcpy(pa, p + 128, 16);
            memcpy(pb, p + 144, 16);
            for (int sub = 0; sub < 2; sub++) {
                const int bi = b2 * 2 + sub;
                const uint8_t *ps = p + sub * 64;
                uint8_t u4[4][32];
                for (int pair = 0; pair < 2; pair++) {
                    const uint8_t *pp = ps + pair * 32;
                    for (int k = 0; k < 8; k++) {
                        u4[pair * 2][0  + k] = pp[0  + k] & 0x0Fu;
                        u4[pair * 2][8  + k] = pp[0  + k] >> 4;
                        u4[pair * 2 + 1][0  + k] = pp[8  + k] & 0x0Fu;
                        u4[pair * 2 + 1][8  + k] = pp[8  + k] >> 4;
                        u4[pair * 2][16 + k] = pp[16 + k] & 0x0Fu;
                        u4[pair * 2][24 + k] = pp[16 + k] >> 4;
                        u4[pair * 2 + 1][16 + k] = pp[24 + k] & 0x0Fu;
                        u4[pair * 2 + 1][24 + k] = pp[24 + k] >> 4;
                    }
                }
                float af[4], bf[4];
                for (int ri = 0; ri < 4; ri++) {
                    af[ri] = tripi_fp16_to_f32(pa[sub * 4 + ri]);
                    bf[ri] = tripi_fp16_to_f32(pb[sub * 4 + ri]);
                }
                for (int m = 0; m < M; m++) {
                    const int mp = m / 2, lane = m & 1;
                    const int8_t *xp = abuf->xq_i8mm + ((size_t)mp * (size_t)nb + (size_t)bi) * 64u;
                    const float xs   = abuf->xs_us  [((size_t)mp * (size_t)nb + (size_t)bi) * 4u + (size_t)lane];
                    const float xsm  = abuf->xsum_us[((size_t)mp * (size_t)nb + (size_t)bi) * 4u + (size_t)lane];
                    int8_t xr[32];
                    for (int c = 0; c < 4; c++) memcpy(xr + c * 8, xp + c * 16 + lane * 8, 8);
                    for (int ri = 0; ri < 4; ri++) {
                        int32_t dot = 0;
                        for (int k = 0; k < 32; k++) dot += (int32_t)u4[ri][k] * (int32_t)xr[k];
                        acc[m][ri] += (float)dot * af[ri] * xs + bf[ri] * xsm;
                    }
                }
            }
        }
        for (int m = 0; m < M; m++) {
            for (int ri = 0; ri < 4; ri++) y[(size_t)m * (size_t)y_stride + r + ri] = acc[m][ri];
        }
    }
}

static inline void v4_gemm_q8i8mm4_panel_scalar(
    const int8_t *xq_base, const float *xs_base,
    const uint8_t *w_base, int N, int K, int M,
    float *y, int y_stride, int q0, int q1
) {
    (void)N;
    const int nb = K / 32, n_b2 = K / 64;
    for (int q = q0; q < q1; q++) {
        const int r = q * 4;
        const uint8_t *wp = w_base + (size_t)q * (size_t)n_b2 * 272u;
        float acc[8][4];
        memset(acc, 0, sizeof(acc));
        for (int b2 = 0; b2 < n_b2; b2++) {
            const uint8_t *p = wp + (size_t)b2 * 272u;
            uint16_t ps[8];
            memcpy(ps, p + 256, 16);
            for (int sub = 0; sub < 2; sub++) {
                const int bi = b2 * 2 + sub;
                int8_t wq[4][32];
                for (int pair = 0; pair < 2; pair++) {
                    const int8_t *src = (const int8_t *)(p + sub * 128 + pair * 64);
                    for (int c = 0; c < 4; c++) {
                        memcpy(wq[pair * 2]     + c * 8, src + c * 16 + 0, 8);
                        memcpy(wq[pair * 2 + 1] + c * 8, src + c * 16 + 8, 8);
                    }
                }
                float sf[4];
                for (int ri = 0; ri < 4; ri++) sf[ri] = tripi_fp16_to_f32(ps[sub * 4 + ri]);
                for (int m = 0; m < M; m++) {
                    const int mp = m / 2, lane = m & 1;
                    const int8_t *xp = xq_base + ((size_t)mp * (size_t)nb + (size_t)bi) * 64u;
                    const float xs   = xs_base[((size_t)mp * (size_t)nb + (size_t)bi) * 4u + (size_t)(lane * 2)];
                    int8_t xr[32];
                    for (int c = 0; c < 4; c++) memcpy(xr + c * 8, xp + c * 16 + lane * 8, 8);
                    for (int ri = 0; ri < 4; ri++) {
                        int32_t dot = 0;
                        for (int k = 0; k < 32; k++) dot += (int32_t)wq[ri][k] * (int32_t)xr[k];
                        acc[m][ri] += (float)dot * sf[ri] * xs;
                    }
                }
            }
        }
        for (int m = 0; m < M; m++) {
            for (int ri = 0; ri < 4; ri++) y[(size_t)m * (size_t)y_stride + r + ri] = acc[m][ri];
        }
    }
}

static inline void v4_gemm_q8i8mm4_scalar(
    const TriPiV4ActBuf *abuf, const uint8_t *w_base, int N, int K, int M,
    float *y, int y_stride, int q0, int q1
) {
    v4_gemm_q8i8mm4_panel_scalar(abuf->xq_i8mm, abuf->xs_vec, w_base, N, K, M, y, y_stride, q0, q1);
}

static inline void v4_dot_q3kf_q8k_4rows_scalar(
    const uint8_t *w4, const TriPiQ8KBlock *q8k, int nb, float out4[4]
) {
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = w4 + (size_t)b * 464u;
        float dp[4];
        memcpy(dp, blk, 16);
        const int8_t  *scp = (const int8_t *)(blk + 16);
        const uint8_t *hmp = blk + 80;
        const uint8_t *qsp = blk + 208;
        const float dx = q8k[b].d;
        const int8_t *qx = q8k[b].qs;
        for (int r = 0; r < 4; r++) {
            const int8_t *sd = scp + r * 16;
            const uint8_t *nhm = hmp + r * 32;
            const uint8_t *qs  = qsp + r * 64;
            int32_t isum = 0;
            uint8_t mbit = 1;
            int is = 0;
            for (int n = 0; n < 2; n++) {
                const uint8_t *qsn = qs + n * 32;
                const int8_t  *qxn = qx + n * 128;
                int shift = 0;
                for (int j = 0; j < 4; j++) {
                    for (int half = 0; half < 2; half++) {
                        int32_t sc = (int32_t)sd[half * 8 + (is / 2)];
                        int32_t p = 0;
                        for (int l = 0; l < 16; l++) {
                            int idx = half * 16 + l;
                            int qv = (int)((qsn[idx] >> shift) & 3u) - ((nhm[idx] & mbit) ? 4 : 0);
                            p += qv * (int)qxn[j * 32 + idx];
                        }
                        isum += sc * p;
                        is++;
                    }
                    shift += 2;
                    mbit <<= 1;
                }
            }
            s[r] += dp[r] * dx * (float)isum;
        }
    }
    for (int r = 0; r < 4; r++) out4[r] = s[r];
}

static inline void v4_dot_iq1mf_q8k_4rows_scalar(
    const uint8_t *w4, const TriPiQ8KBlock *q8k, int nb, float out4[4]
) {
    const TriPiIq1mFastBlk4 *blks = (const TriPiIq1mFastBlk4 *)w4;
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < nb; b++) {
        const TriPiIq1mFastBlk4 *blk = &blks[b];
        const float dx = q8k[b].d;
        const int8_t *qx = q8k[b].qs;
        for (int r = 0; r < 4; r++) {
            float wd = 0.125f * tripi_fp16_to_f32(blk->dh[r]);
            uint64_t p48 = 0;
            memcpy(&p48, blk->sc_p[r], 6);
            int32_t isum = 0;
            for (int g = 0; g < 4; g++) {
                uint16_t sw = (uint16_t)((p48 >> (g * 12)) & 0xFFFu);
                uint8_t dm = blk->dm[r][g];
                for (int k = 0; k < 4; k++) {
                    int32_t sc = 1 + 2 * (int32_t)((sw >> (k * 3)) & 7u);
                    int32_t d0 = (dm & (1u << (2 * k + 0))) ? -1 : 1;
                    int32_t d1 = (dm & (1u << (2 * k + 1))) ? -1 : 1;
                    int32_t p = 0;
                    for (int e = 0; e < 8; e++) {
                        int32_t gv = (int32_t)((blk->u[r][g][e] >> (k * 2)) & 3u) - 1;
                        p += (gv * 8 + d0) * (int32_t)qx[g * 64 + k * 16 + e];
                    }
                    for (int e = 0; e < 8; e++) {
                        int32_t gv = (int32_t)((blk->u[r][g][8 + e] >> (k * 2)) & 3u) - 1;
                        p += (gv * 8 + d1) * (int32_t)qx[g * 64 + k * 16 + 8 + e];
                    }
                    isum += sc * p;
                }
            }
            s[r] += wd * dx * (float)isum;
        }
    }
    for (int r = 0; r < 4; r++) out4[r] = s[r];
}

static inline void v4_scalar_dot_2rows_from_deq(
    const uint8_t *w0, const uint8_t *w1, int fmt, int K, int M,
    const float *x_rows, float out0[16], float out1[16]
) {
    float wf0_stk[4096], wf1_stk[4096];
    float *wf0 = (K <= 4096) ? wf0_stk : (float *)malloc((size_t)K * sizeof(float));
    float *wf1 = (K <= 4096) ? wf1_stk : (float *)malloc((size_t)K * sizeof(float));
    if (!wf0 || !wf1) {
        if (wf0 != wf0_stk) free(wf0);
        if (wf1 != wf1_stk) free(wf1);
        for (int m = 0; m < M; m++) { out0[m] = 0.0f; out1[m] = 0.0f; }
        return;
    }
    tripi_dequant_row(w0, fmt, K, wf0);
    if (w1 != w0) tripi_dequant_row(w1, fmt, K, wf1);
    else memcpy(wf1, wf0, (size_t)K * sizeof(float));
    for (int m = 0; m < M; m++) {
        const float *xm = x_rows + (size_t)m * (size_t)K;
        float s0 = 0.0f, s1 = 0.0f;
        for (int k = 0; k < K; k++) {
            s0 += wf0[k] * xm[k];
            s1 += wf1[k] * xm[k];
        }
        out0[m] = s0;
        out1[m] = s1;
    }
    if (wf0 != wf0_stk) free(wf0);
    if (wf1 != wf1_stk) free(wf1);
}

static inline void v4_q8_0_smmla_2rows_m8(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int K, int M,
    const int8_t * restrict xq, const float * restrict xs, float out0[8], float out1[8]
) {
    if (M <= 0 || K <= 0) return;
    float *xr = (float *)calloc((size_t)M * (size_t)K, sizeof(float));
    if (!xr) { for (int m = 0; m < M; m++) { out0[m] = 0.0f; out1[m] = 0.0f; } return; }
    for (int m = 0; m < M; m++) v4_unpack_i8mm_act_row(xq, xs, K / 32, m, 0, xr + (size_t)m * (size_t)K);
    float o0[16] = {0}, o1[16] = {0};
    v4_scalar_dot_2rows_from_deq(w0, w1, TRIPI_GGML_Q8_0, K, M, xr, o0, o1);
    for (int m = 0; m < M; m++) { out0[m] = o0[m]; out1[m] = o1[m]; }
    free(xr);
}

static inline void v4_q4k_usmmla_2rows_m8(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int K, int M,
    const int8_t * restrict xq, const float * restrict xs, const float * restrict xsum,
    float out0[8], float out1[8]
) {
    (void)xsum;
    if (M <= 0 || K <= 0) return;
    float *xr = (float *)calloc((size_t)M * (size_t)K, sizeof(float));
    if (!xr) { for (int m = 0; m < M; m++) { out0[m] = 0.0f; out1[m] = 0.0f; } return; }
    for (int m = 0; m < M; m++) v4_unpack_i8mm_act_row(xq, xs, K / 32, m, 1, xr + (size_t)m * (size_t)K);
    float o0[16] = {0}, o1[16] = {0};
    v4_scalar_dot_2rows_from_deq(w0, w1, TRIPI_GGML_Q4_K, K, M, xr, o0, o1);
    for (int m = 0; m < M; m++) { out0[m] = o0[m]; out1[m] = o1[m]; }
    free(xr);
}

static inline void v4_q4k_usmmla_2rows_m16(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int K, int M,
    const int8_t * restrict xq, const float * restrict xs, const float * restrict xsum,
    float out0[16], float out1[16]
) {
    (void)xsum;
    if (M <= 0 || K <= 0) return;
    float *xr = (float *)calloc((size_t)M * (size_t)K, sizeof(float));
    if (!xr) { for (int m = 0; m < M; m++) { out0[m] = 0.0f; out1[m] = 0.0f; } return; }
    for (int m = 0; m < M; m++) v4_unpack_i8mm_act_row(xq, xs, K / 32, m, 1, xr + (size_t)m * (size_t)K);
    v4_scalar_dot_2rows_from_deq(w0, w1, TRIPI_GGML_Q4_K, K, M, xr, out0, out1);
    free(xr);
}

static inline void v4_q5k_usmmla_2rows_m16(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int K, int M,
    const int8_t * restrict xq, const float * restrict xs, const float * restrict xsum,
    float out0[16], float out1[16]
) {
    (void)xsum;
    if (M <= 0 || K <= 0) return;
    float *xr = (float *)calloc((size_t)M * (size_t)K, sizeof(float));
    if (!xr) { for (int m = 0; m < M; m++) { out0[m] = 0.0f; out1[m] = 0.0f; } return; }
    for (int m = 0; m < M; m++) v4_unpack_i8mm_act_row(xq, xs, K / 32, m, 1, xr + (size_t)m * (size_t)K);
    v4_scalar_dot_2rows_from_deq(w0, w1, TRIPI_GGML_Q5_K, K, M, xr, out0, out1);
    free(xr);
}

static inline void v4_iq_smmla_2rows_dispatch(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int fmt, int nb, int mc,
    const int8_t * restrict xq, const float * restrict xd, float out0[16], float out1[16]
) {
    const int K = nb * 256;
    if (mc <= 0 || K <= 0) return;
    float *xr = (float *)calloc((size_t)mc * (size_t)K, sizeof(float));
    if (!xr) { for (int m = 0; m < mc; m++) { out0[m] = 0.0f; out1[m] = 0.0f; } return; }
    for (int m = 0; m < mc; m++) v4_unpack_q8k_smmla_act_row(xq, xd, nb, m, xr + (size_t)m * (size_t)K);
    v4_scalar_dot_2rows_from_deq(w0, w1, fmt, K, mc, xr, out0, out1);
    free(xr);
}

static inline void v4_iq4nl_smmla_2rows_m16(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int nb32, int mc,
    const int8_t * restrict xq, const float * restrict xd, float out0[16], float out1[16]
) {
    const int K = nb32 * 32;
    if (mc <= 0 || K <= 0) return;
    float *xr = (float *)calloc((size_t)mc * (size_t)K, sizeof(float));
    if (!xr) { for (int m = 0; m < mc; m++) { out0[m] = 0.0f; out1[m] = 0.0f; } return; }
    for (int m = 0; m < mc; m++) v4_unpack_i8mm_act_row(xq, xd, nb32, m, 0, xr + (size_t)m * (size_t)K);
    v4_scalar_dot_2rows_from_deq(w0, w1, TRIPI_GGML_IQ4_NL, K, mc, xr, out0, out1);
    free(xr);
}

static inline void v4_q3kf_smmla_4rows_m16(
    const uint8_t * restrict w4, int nb, int mc,
    const int8_t * restrict xq, const float * restrict xd,
    float out0[16], float out1[16], float out2[16], float out3[16]
) {
    TriPiQ8KBlock *q8 = (TriPiQ8KBlock *)calloc((size_t)nb, sizeof(TriPiQ8KBlock));
    if (!q8) {
        for (int m = 0; m < mc; m++) out0[m] = out1[m] = out2[m] = out3[m] = 0.0f;
        return;
    }
    for (int m = 0; m < mc; m++) {
        const int mp = m / 2, lane = m & 1;
        for (int b = 0; b < nb; b++) {
            q8[b].d = xd[((size_t)mp * (size_t)nb + (size_t)b) * 4u + (size_t)(lane * 2)];
            const int8_t *xp = xq + ((size_t)mp * (size_t)nb + (size_t)b) * 512u;
            for (int c = 0; c < 32; c++) memcpy(q8[b].qs + c * 8, xp + c * 16 + lane * 8, 8);
        }
        float o4[4];
        v4_dot_q3kf_q8k_4rows_scalar(w4, q8, nb, o4);
        out0[m] = o4[0]; out1[m] = o4[1]; out2[m] = o4[2]; out3[m] = o4[3];
    }
    free(q8);
}

static inline void v4_iq1mf_smmla_4rows_m16(
    const uint8_t * restrict w4, int nb, int mc,
    const int8_t * restrict xq, const float * restrict xd,
    float out0[16], float out1[16], float out2[16], float out3[16]
) {
    TriPiQ8KBlock *q8 = (TriPiQ8KBlock *)calloc((size_t)nb, sizeof(TriPiQ8KBlock));
    if (!q8) {
        for (int m = 0; m < mc; m++) out0[m] = out1[m] = out2[m] = out3[m] = 0.0f;
        return;
    }
    for (int m = 0; m < mc; m++) {
        const int mp = m / 2, lane = m & 1;
        for (int b = 0; b < nb; b++) {
            q8[b].d = xd[((size_t)mp * (size_t)nb + (size_t)b) * 4u + (size_t)(lane * 2)];
            const int8_t *xp = xq + ((size_t)mp * (size_t)nb + (size_t)b) * 512u;
            for (int c = 0; c < 32; c++) memcpy(q8[b].qs + c * 8, xp + c * 16 + lane * 8, 8);
        }
        float o4[4];
        v4_dot_iq1mf_q8k_4rows_scalar(w4, q8, nb, o4);
        out0[m] = o4[0]; out1[m] = o4[1]; out2[m] = o4[2]; out3[m] = o4[3];
    }
    free(q8);
}

static inline void v4_q2k_usmmla_2rows_m16(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int nb, int mc,
    const int8_t * restrict xq, const float * restrict xd,
    const TriPiQ8KBlock * restrict q8k, int q8_stride,
    float out0[16], float out1[16]
) {
    (void)xq; (void)xd;
    const int K = nb * 256;
    if (mc <= 0 || K <= 0) return;
    float *xr = (float *)calloc((size_t)mc * (size_t)K, sizeof(float));
    if (!xr) { for (int m = 0; m < mc; m++) { out0[m] = 0.0f; out1[m] = 0.0f; } return; }
    for (int m = 0; m < mc; m++) {
        for (int b = 0; b < nb; b++) {
            const TriPiQ8KBlock *xb = &q8k[(size_t)m * (size_t)q8_stride + (size_t)b];
            for (int i = 0; i < 256; i++) xr[(size_t)m * (size_t)K + (size_t)b * 256u + (size_t)i] = xb->d * (float)xb->qs[i];
        }
    }
    v4_scalar_dot_2rows_from_deq(w0, w1, TRIPI_GGML_Q2_K, K, mc, xr, out0, out1);
    free(xr);
}

#endif /* defined(__aarch64__) */

/* ============================================================================
 * 6. Unified Multi-Format Row-Range Linear & Per-Expert Quant Dispatchers
 * ============================================================================ */

static inline float v4_dot_1row_quant(
    const uint8_t *w0, int fmt, int K,
    const float *x_f32, const TriPiQ8KBlock *q8k, const TriPiQ80Block *q80
) {
#if defined(__aarch64__)
    const int nb256 = K / 256;
    const int nb32  = K / 32;
    if (fmt == TRIPI_GGML_Q4_K)         return tripi_dot_q4k_q8k_1row(w0, q8k, nb256);
    if (fmt == TRIPI_GGML_Q5_K)         return tripi_dot_q5k_q8k_1row(w0, q8k, nb256);
    if (fmt == TRIPI_GGML_Q6_K)         return tripi_dot_q6k_q8k_1row(w0, q8k, nb256);
    if (fmt == TRIPI_GGML_Q2_K)         return tripi_dot_q2k_q8k_1row(w0, q8k, nb256);
    if (fmt == TRIPI_GGML_Q3_K)         return tripi_dot_q3k_q8k_1row(w0, q8k, nb256);
    if (fmt == TRIPI_GGML_IQ4_XS)       return tripi_dot_iq4xs_q8k_1row(w0, q8k, nb256);
    if (fmt == TRIPI_GGML_IQ3_XXS)      return tripi_dot_iq3xxs_q8k_1row(w0, q8k, nb256);
    if (fmt == TRIPI_GGML_IQ3_S)        return tripi_dot_iq3s_q8k_1row(w0, q8k, nb256);
    if (fmt == TRIPI_GGML_IQ2_S)        return tripi_dot_iq2s_q8k_1row(w0, q8k, nb256);
    if (fmt == TRIPI_GGML_IQ2_XS)       return tripi_dot_iq2xs_q8k_1row(w0, q8k, nb256);
    if (fmt == TRIPI_GGML_IQ2_XXS)      return tripi_dot_iq2xxs_q8k_1row(w0, q8k, nb256);
    if (fmt == TRIPI_GGML_IQ1_M)        return tripi_dot_iq1m_q8k_1row(w0, q8k, nb256);
    if (fmt == TRIPI_GGML_PQ2_0)        return tripi_dot_pq2_0_q8k_1row(w0, q8k, nb256);
    if (fmt == TRIPI_GGML_Q2_0)         return ((K & 255) == 0 && q8k) ? tripi_dot_q2_0_q8k_1row(w0, q8k, nb256)
                                                                       : tripi_dot_q2_0_q80_1row(w0, q80, K / 64);
    if (fmt == TRIPI_GGML_Q4_0)         return ((K & 255) == 0 && q8k) ? tripi_dot_q4_0_q8k_1row(w0, q8k, nb256)
                                                                       : tripi_dot_q4_0_q80_1row(w0, q80, nb32);
    if (fmt == TRIPI_GGML_Q5_0)         return tripi_dot_q5_0_q80_1row(w0, q80, nb32);
    if (fmt == TRIPI_GGML_MXFP4)        return q80 ? tripi_dot_mxfp4_q80_1row(w0, q80, nb32)
                                                   : tripi_dot_mxfp4_f32_1row(w0, x_f32, K);
    if (fmt == TRIPI_GGML_IQ4_NL)       return tripi_dot_iq4nl_1row(w0, q80, nb32);
    if (fmt == TRIPI_GGML_Q8_0)         return tripi_dot_q8_0_1row(w0, q80, nb32);
    if (fmt == TRIPI_GGML_BF16)         return tripi_dot_bf16_f32_1row((const uint16_t *)w0, x_f32, K);
    if (fmt == TRIPI_GGML_F16)          return tripi_dot_f16_f32_1row((const __fp16 *)w0, x_f32, K);
    if (fmt == TRIPI_GGML_F32)          return tripi_dot_f32_1row((const float *)w0, x_f32, K);
    return 0.0f;
#else
    float w_stk[4096];
    float *wf = (K <= 4096) ? w_stk : (float *)malloc((size_t)K * sizeof(float));
    if (!wf) return 0.0f;
    tripi_dequant_row(w0, fmt, K, wf);
    float acc = 0.0f;
    int use_q8k = (fmt == TRIPI_GGML_Q4_K || fmt == TRIPI_GGML_Q5_K || fmt == TRIPI_GGML_Q6_K ||
                   fmt == TRIPI_GGML_Q2_K || fmt == TRIPI_GGML_Q3_K || fmt == TRIPI_GGML_IQ4_XS ||
                   fmt == TRIPI_GGML_IQ3_XXS || fmt == TRIPI_GGML_IQ3_S || fmt == TRIPI_GGML_IQ2_S ||
                   fmt == TRIPI_GGML_IQ2_XS || fmt == TRIPI_GGML_IQ2_XXS || fmt == TRIPI_GGML_IQ1_M ||
                   fmt == TRIPI_GGML_PQ2_0 || ((fmt == TRIPI_GGML_Q2_0 || fmt == TRIPI_GGML_Q4_0) && (K & 255) == 0));
    int use_q80 = (fmt == TRIPI_GGML_Q8_0 || fmt == TRIPI_GGML_IQ4_NL || fmt == TRIPI_GGML_Q5_0 ||
                   fmt == TRIPI_GGML_MXFP4 || ((fmt == TRIPI_GGML_Q2_0 || fmt == TRIPI_GGML_Q4_0) && (K & 255) != 0));
    if (use_q8k && q8k) {
        const int nb = K / 256;
        for (int b = 0; b < nb; b++) {
            float s = 0.0f;
            for (int i = 0; i < 256; i++) s += wf[b * 256 + i] * (float)q8k[b].qs[i];
            acc += q8k[b].d * s;
        }
    } else if (use_q80 && q80) {
        const int nb = K / 32;
        for (int b = 0; b < nb; b++) {
            float s = 0.0f;
            for (int i = 0; i < 32; i++) s += wf[b * 32 + i] * (float)q80[b].qs[i];
            acc += q80[b].d * s;
        }
    } else if (x_f32) {
        for (int i = 0; i < K; i++) acc += wf[i] * x_f32[i];
    } else if (q80) {
        const int nb = K / 32;
        for (int b = 0; b < nb; b++) {
            float s = 0.0f;
            for (int i = 0; i < 32; i++) s += wf[b * 32 + i] * (float)q80[b].qs[i];
            acc += q80[b].d * s;
        }
    } else if (q8k) {
        const int nb = K / 256;
        for (int b = 0; b < nb; b++) {
            float s = 0.0f;
            for (int i = 0; i < 256; i++) s += wf[b * 256 + i] * (float)q8k[b].qs[i];
            acc += q8k[b].d * s;
        }
    }
    if (wf != w_stk) free(wf);
    return acc;
#endif
}

static inline void v4_dot_4rows_quant(
    const uint8_t *w0, const uint8_t *w1, const uint8_t *w2, const uint8_t *w3,
    int fmt, int K,
    const float *x_f32, const TriPiQ8KBlock *q8k, const TriPiQ80Block *q80,
    float out4[4]
) {
#if defined(__aarch64__)
    const int nb256 = K / 256;
    const int nb32  = K / 32;
    if (fmt == TRIPI_GGML_Q4_K)         tripi_dot_q4k_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_Q5_K)    tripi_dot_q5k_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_Q6_K)    tripi_dot_q6k_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_Q2_K)    tripi_dot_q2k_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_Q3_K)    tripi_dot_q3k_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_V4_FMT_Q3K_FAST) tripi_dot_q3kf_q8k_4rows(w0, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_IQ4_XS)  tripi_dot_iq4xs_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_IQ3_XXS) tripi_dot_iq3xxs_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_IQ3_S)   tripi_dot_iq3s_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_IQ2_S)   tripi_dot_iq2s_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_IQ2_XS)  tripi_dot_iq2xs_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_IQ2_XXS) tripi_dot_iq2xxs_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_IQ1_M)   tripi_dot_iq1m_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_PQ2_0)   tripi_dot_pq2_0_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_Q2_0) {
        if ((K & 255) == 0 && q8k) tripi_dot_q2_0_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
        else                       tripi_dot_q2_0_q80_4rows(w0, w1, w2, w3, q80, K / 64, out4);
    } else if (fmt == TRIPI_GGML_Q4_0) {
        if ((K & 255) == 0 && q8k) tripi_dot_q4_0_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
        else                       tripi_dot_q4_0_q80_4rows(w0, w1, w2, w3, q80, nb32, out4);
    } else if (fmt == TRIPI_GGML_Q5_0)  tripi_dot_q5_0_q80_4rows(w0, w1, w2, w3, q80, nb32, out4);
    else if (fmt == TRIPI_GGML_MXFP4)   tripi_dot_mxfp4_q80_4rows(w0, w1, w2, w3, q80, nb32, out4);
    else if (fmt == TRIPI_GGML_IQ4_NL)  tripi_dot_iq4nl_4rows(w0, w1, w2, w3, q80, nb32, out4);
    else if (fmt == TRIPI_GGML_Q8_0)    tripi_dot_q8_0_4rows(w0, w1, w2, w3, q80, nb32, out4);
    else if (fmt == TRIPI_GGML_BF16)    tripi_dot_bf16_f32_4rows((const uint16_t *)w0, (const uint16_t *)w1,
                                                                 (const uint16_t *)w2, (const uint16_t *)w3, x_f32, K, out4);
    else if (fmt == TRIPI_GGML_F16)     tripi_dot_f16_f32_4rows((const __fp16 *)w0, (const __fp16 *)w1,
                                                                (const __fp16 *)w2, (const __fp16 *)w3, x_f32, K, out4);
    else if (fmt == TRIPI_GGML_F32)     tripi_dot_f32_4rows((const float *)w0, (const float *)w1,
                                                            (const float *)w2, (const float *)w3, x_f32, K, out4);
    else { out4[0] = out4[1] = out4[2] = out4[3] = 0.0f; }
#else
    if (fmt == TRIPI_V4_FMT_Q3K_FAST) {
        v4_dot_q3kf_q8k_4rows_scalar(w0, q8k, K / 256, out4);
        return;
    }
    if (fmt == TRIPI_V4_FMT_IQ1M_FAST) {
        v4_dot_iq1mf_q8k_4rows_scalar(w0, q8k, K / 256, out4);
        return;
    }
    out4[0] = v4_dot_1row_quant(w0, fmt, K, x_f32, q8k, q80);
    out4[1] = v4_dot_1row_quant(w1, fmt, K, x_f32, q8k, q80);
    out4[2] = v4_dot_1row_quant(w2, fmt, K, x_f32, q8k, q80);
    out4[3] = v4_dot_1row_quant(w3, fmt, K, x_f32, q8k, q80);
#endif
}

static inline void v4_gemm_1row_m8_quant(
    const uint8_t *w_row, int fmt, int K, int mc,
    const float *x_f32, const TriPiQ8KBlock *x8, int stride_q8k,
    const TriPiQ80Block *x80, int stride_q80, float out8[8]
) {
#if defined(__aarch64__)
    const int nb256 = K / 256;
    const int nb32  = K / 32;
    if (fmt == TRIPI_GGML_Q4_K)         tripi_gemm_q4k_m8(w_row, x8, stride_q8k, nb256, mc, out8);
    else if (fmt == TRIPI_GGML_Q5_K)    tripi_gemm_q5k_m8(w_row, x8, stride_q8k, nb256, mc, out8);
    else if (fmt == TRIPI_GGML_Q6_K)    tripi_gemm_q6k_m8(w_row, x8, stride_q8k, nb256, mc, out8);
    else if (fmt == TRIPI_GGML_Q2_K)    tripi_gemm_q2k_m8(w_row, x8, stride_q8k, nb256, mc, out8);
    else if (fmt == TRIPI_GGML_Q3_K)    tripi_gemm_q3k_m8(w_row, x8, stride_q8k, nb256, mc, out8);
    else if (fmt == TRIPI_GGML_IQ4_XS)  tripi_gemm_iq4xs_m8(w_row, x8, stride_q8k, nb256, mc, out8);
    else if (fmt == TRIPI_GGML_IQ3_XXS) tripi_gemm_iq3xxs_m8(w_row, x8, stride_q8k, nb256, mc, out8);
    else if (fmt == TRIPI_GGML_IQ3_S)   tripi_gemm_iq3s_m8(w_row, x8, stride_q8k, nb256, mc, out8);
    else if (fmt == TRIPI_GGML_IQ2_S)   tripi_gemm_iq2s_m8(w_row, x8, stride_q8k, nb256, mc, out8);
    else if (fmt == TRIPI_GGML_IQ2_XS)  tripi_gemm_iq2xs_m8(w_row, x8, stride_q8k, nb256, mc, out8);
    else if (fmt == TRIPI_GGML_IQ2_XXS) tripi_gemm_iq2xxs_m8(w_row, x8, stride_q8k, nb256, mc, out8);
    else if (fmt == TRIPI_GGML_IQ1_M)   tripi_gemm_iq1m_m8(w_row, x8, stride_q8k, nb256, mc, out8);
    else if (fmt == TRIPI_GGML_Q2_0)    tripi_gemm_q2_0_q80_m8(w_row, x80, stride_q80, K / 64, mc, out8);
    else if (fmt == TRIPI_GGML_Q4_0)    tripi_gemm_q4_0_q80_m8(w_row, x80, stride_q80, nb32, mc, out8);
    else if (fmt == TRIPI_GGML_Q5_0)    tripi_gemm_q5_0_m8(w_row, x80, stride_q80, nb32, mc, out8);
    else if (fmt == TRIPI_GGML_MXFP4)   tripi_gemm_mxfp4_m8(w_row, x80, stride_q80, nb32, mc, out8);
    else if (fmt == TRIPI_GGML_IQ4_NL)  tripi_gemm_iq4nl_m8(w_row, x80, stride_q80, nb32, mc, out8);
    else if (fmt == TRIPI_GGML_Q8_0)    tripi_gemm_q8_0_m8(w_row, x80, stride_q80, nb32, mc, out8);
    else if (fmt == TRIPI_GGML_BF16)    tripi_gemm_bf16_m8((const uint16_t *)w_row, x_f32, K, K, mc, out8);
    else if (fmt == TRIPI_GGML_F16)     tripi_gemm_f16_m8((const __fp16 *)w_row, x_f32, K, K, mc, out8);
    else if (fmt == TRIPI_GGML_F32)     tripi_gemm_f32_m8((const float *)w_row, x_f32, K, K, mc, out8);
    else { for (int t = 0; t < mc; t++) out8[t] = 0.0f; }
#else
    for (int t = 0; t < mc; t++) {
        const float *xt = x_f32 ? (x_f32 + (size_t)t * (size_t)K) : NULL;
        const TriPiQ8KBlock *q8kt = x8  ? (x8  + (size_t)t * (size_t)stride_q8k) : NULL;
        const TriPiQ80Block *q80t = x80 ? (x80 + (size_t)t * (size_t)stride_q80) : NULL;
        out8[t] = v4_dot_1row_quant(w_row, fmt, K, xt, q8kt, q80t);
    }
#endif
}

static inline void v4_matvec_rows_s(
    const TriPiV4ActBuf *abuf, const uint8_t *w, int fmt, int N, int K,
    float *y, int r0, int r1, size_t rb_override
) {
    if (r0 >= r1) return;
    if (fmt == TRIPI_V4_FMT_Q4_G32) {
#if defined(__aarch64__)
        v4_gemm_q4g32_T(abuf, w, N, K, 1, y, N, r0 / 4, r1 / 4, 1);
#else
        v4_gemm_q4g32_scalar(abuf, w, N, K, 1, y, N, r0 / 4, r1 / 4);
#endif
        return;
    }
    if (fmt == TRIPI_V4_FMT_Q8_I8MM4) {
#if defined(__aarch64__)
        v4_gemm_q8i8mm4_T(abuf, w, N, K, 1, y, N, r0 / 4, r1 / 4, 1);
#else
        v4_gemm_q8i8mm4_scalar(abuf, w, N, K, 1, y, N, r0 / 4, r1 / 4);
#endif
        return;
    }
    const size_t rb = rb_override ? rb_override : tripi_ggml_row_bytes(fmt, K);
#if defined(__aarch64__)
    if (fmt == TRIPI_V4_FMT_Q3K_FAST) {
        const int nb = K / 256;
        for (int r = r0; r + 4 <= r1; r += 4) tripi_dot_q3kf_q8k_4rows(w + (size_t)r * rb, abuf->q8k, nb, y + r);
        return;
    }
    if (fmt == TRIPI_V4_FMT_IQ1M_FAST) {
        const int nb = K / 256;
        for (int r = r0; r + 4 <= r1; r += 4) tripi_dot_iq1mf_q8k_4rows(w + (size_t)r * rb, abuf->q8k, abuf->iq1m_corr, nb, y + r);
        return;
    }
    if (fmt == TRIPI_GGML_PQ2_0) {
        const int nb = K / 256;
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            tripi_dot_pq2_0_q8k_4rows_pre(w + (size_t)r * rb, w + (size_t)(r + 1) * rb,
                                          w + (size_t)(r + 2) * rb, w + (size_t)(r + 3) * rb,
                                          abuf->q8k, abuf->tern_x_m1, abuf->tern_xsum_m1, nb, y + r);
        }
        for (; r < r1; r++) {
            y[r] = tripi_dot_pq2_0_q8k_1row_pre(w + (size_t)r * rb, abuf->q8k,
                                                abuf->tern_x_m1, abuf->tern_xsum_m1, nb);
        }
        return;
    }
    if (fmt == TRIPI_GGML_Q2_0 && (K & 255) == 0) {
        const int nb = K / 256;
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            tripi_dot_q2_0_q8k_4rows_pre(w + (size_t)r * rb, w + (size_t)(r + 1) * rb,
                                         w + (size_t)(r + 2) * rb, w + (size_t)(r + 3) * rb,
                                         abuf->q8k, abuf->tern_x_m1, abuf->tern_xsum_m1, nb, y + r);
        }
        for (; r < r1; r++) {
            y[r] = tripi_dot_q2_0_q8k_1row_pre(w + (size_t)r * rb, abuf->q8k,
                                               abuf->tern_x_m1, abuf->tern_xsum_m1, nb);
        }
        return;
    }
#else
    if (fmt == TRIPI_V4_FMT_Q3K_FAST) {
        const int nb = K / 256;
        for (int r = r0; r + 4 <= r1; r += 4) v4_dot_q3kf_q8k_4rows_scalar(w + (size_t)r * rb, abuf->q8k, nb, y + r);
        return;
    }
    if (fmt == TRIPI_V4_FMT_IQ1M_FAST) {
        const int nb = K / 256;
        for (int r = r0; r + 4 <= r1; r += 4) v4_dot_iq1mf_q8k_4rows_scalar(w + (size_t)r * rb, abuf->q8k, nb, y + r);
        return;
    }
#endif
    int r = r0;
    for (; r + 4 <= r1; r += 4) {
        v4_dot_4rows_quant(w + (size_t)r * rb, w + (size_t)(r + 1) * rb,
                           w + (size_t)(r + 2) * rb, w + (size_t)(r + 3) * rb,
                           fmt, K, abuf->x_f32, abuf->q8k, abuf->q80[0], y + r);
    }
    for (; r < r1; r++) {
        y[r] = v4_dot_1row_quant(w + (size_t)r * rb, fmt, K, abuf->x_f32, abuf->q8k, abuf->q80[0]);
    }
}

static inline void v4_matvec_rows(
    const TriPiV4ActBuf *abuf, const uint8_t *w, int fmt, int N, int K, float *y, int r0, int r1
) {
    v4_matvec_rows_s(abuf, w, fmt, N, K, y, r0, r1, 0);
}

static inline void v4_matmul_rows_s(
    const TriPiV4ActBuf *abuf, const uint8_t *w, int fmt, int N, int K, int M,
    float *y, int y_stride, int r0, int r1, size_t rb_override
) {
    if (r0 >= r1) return;
    if (M == 1) {
        v4_matvec_rows_s(abuf, w, fmt, N, K, y, r0, r1, rb_override);
        return;
    }
    const int mp = (M + 1) / 2;
    if (fmt == TRIPI_V4_FMT_Q4_G32) {
#if defined(__aarch64__)
        if (mp == 4)      v4_gemm_q4g32_T(abuf, w, N, K, M, y, y_stride, r0 / 4, r1 / 4, 4);
        else if (mp == 2) v4_gemm_q4g32_T(abuf, w, N, K, M, y, y_stride, r0 / 4, r1 / 4, 2);
        else if (mp == 1) v4_gemm_q4g32_T(abuf, w, N, K, M, y, y_stride, r0 / 4, r1 / 4, 1);
        else              v4_gemm_q4g32_T(abuf, w, N, K, M, y, y_stride, r0 / 4, r1 / 4, 3);
#else
        v4_gemm_q4g32_scalar(abuf, w, N, K, M, y, y_stride, r0 / 4, r1 / 4);
#endif
        return;
    }
    if (fmt == TRIPI_V4_FMT_Q8_I8MM4) {
#if defined(__aarch64__)
        if (mp == 4)      v4_gemm_q8i8mm4_T(abuf, w, N, K, M, y, y_stride, r0 / 4, r1 / 4, 4);
        else if (mp == 2) v4_gemm_q8i8mm4_T(abuf, w, N, K, M, y, y_stride, r0 / 4, r1 / 4, 2);
        else if (mp == 1) v4_gemm_q8i8mm4_T(abuf, w, N, K, M, y, y_stride, r0 / 4, r1 / 4, 1);
        else              v4_gemm_q8i8mm4_T(abuf, w, N, K, M, y, y_stride, r0 / 4, r1 / 4, 3);
#else
        v4_gemm_q8i8mm4_scalar(abuf, w, N, K, M, y, y_stride, r0 / 4, r1 / 4);
#endif
        return;
    }
    const size_t rb = rb_override ? rb_override : tripi_ggml_row_bytes(fmt, K);
    const int nb256 = K / 256;
    const int nb32  = K / 32;
    (void)mp;

    if (fmt == TRIPI_GGML_Q4_K) {
        int r = r0;
        for (; r + 2 <= r1; r += 2) {
            float o0[16], o1[16];
            v4_q4k_usmmla_2rows_m16(w + (size_t)r * rb, w + (size_t)(r + 1) * rb, K, M,
                                    abuf->xq_i8mm, abuf->xs_us, abuf->xsum_us, o0, o1);
            for (int t = 0; t < M; t++) {
                y[(size_t)t * (size_t)y_stride + r]     = o0[t];
                y[(size_t)t * (size_t)y_stride + r + 1] = o1[t];
            }
        }
        if (r < r1) {
            float o0[16], o1[16];
            v4_q4k_usmmla_2rows_m16(w + (size_t)r * rb, w + (size_t)r * rb, K, M,
                                    abuf->xq_i8mm, abuf->xs_us, abuf->xsum_us, o0, o1);
            for (int t = 0; t < M; t++) y[(size_t)t * (size_t)y_stride + r] = o0[t];
        }
    } else if (fmt == TRIPI_GGML_Q5_K) {
        int r = r0;
        for (; r + 2 <= r1; r += 2) {
            float o0[16], o1[16];
            v4_q5k_usmmla_2rows_m16(w + (size_t)r * rb, w + (size_t)(r + 1) * rb, K, M,
                                    abuf->xq_i8mm, abuf->xs_us, abuf->xsum_us, o0, o1);
            for (int t = 0; t < M; t++) {
                y[(size_t)t * (size_t)y_stride + r]     = o0[t];
                y[(size_t)t * (size_t)y_stride + r + 1] = o1[t];
            }
        }
        if (r < r1) {
            float o0[16], o1[16];
            v4_q5k_usmmla_2rows_m16(w + (size_t)r * rb, w + (size_t)r * rb, K, M,
                                    abuf->xq_i8mm, abuf->xs_us, abuf->xsum_us, o0, o1);
            for (int t = 0; t < M; t++) y[(size_t)t * (size_t)y_stride + r] = o0[t];
        }
#if defined(__aarch64__)
    } else if (fmt == TRIPI_GGML_PQ2_0) {
        int r = r0;
        for (; r + 2 <= r1; r += 2) {
            float o0[16], o1[16];
            tripi_pq2_0_usmmla_2rows_m16(w + (size_t)r * rb, w + (size_t)(r + 1) * rb, nb256, M,
                                         abuf->xq_i8mm, abuf->xs_vec, abuf->xsum_i32, o0, o1);
            for (int t = 0; t < M; t++) {
                y[(size_t)t * (size_t)y_stride + r]     = o0[t];
                y[(size_t)t * (size_t)y_stride + r + 1] = o1[t];
            }
        }
        if (r < r1) {
            float o0[16], o1[16];
            tripi_pq2_0_usmmla_2rows_m16(w + (size_t)r * rb, w + (size_t)r * rb, nb256, M,
                                         abuf->xq_i8mm, abuf->xs_vec, abuf->xsum_i32, o0, o1);
            for (int t = 0; t < M; t++) y[(size_t)t * (size_t)y_stride + r] = o0[t];
        }
    } else if (fmt == TRIPI_GGML_Q2_0 && (K & 255) == 0) {
        int r = r0;
        for (; r + 2 <= r1; r += 2) {
            float o0[16], o1[16];
            tripi_q2_0_usmmla_2rows_m16(w + (size_t)r * rb, w + (size_t)(r + 1) * rb, nb256, M,
                                        abuf->xq_i8mm, abuf->xs_vec, abuf->xsum_i32, o0, o1);
            for (int t = 0; t < M; t++) {
                y[(size_t)t * (size_t)y_stride + r]     = o0[t];
                y[(size_t)t * (size_t)y_stride + r + 1] = o1[t];
            }
        }
        if (r < r1) {
            float o0[16], o1[16];
            tripi_q2_0_usmmla_2rows_m16(w + (size_t)r * rb, w + (size_t)r * rb, nb256, M,
                                        abuf->xq_i8mm, abuf->xs_vec, abuf->xsum_i32, o0, o1);
            for (int t = 0; t < M; t++) y[(size_t)t * (size_t)y_stride + r] = o0[t];
        }
#endif
    } else if (fmt == TRIPI_V4_FMT_Q3K_FAST) {
        for (int r = r0; r + 4 <= r1; r += 4) {
            float o0[16], o1[16], o2[16], o3[16];
            v4_q3kf_smmla_4rows_m16(w + (size_t)r * rb, nb256, M, abuf->xq_i8mm, abuf->xs_vec, o0, o1, o2, o3);
            for (int t = 0; t < M; t++) {
                float *yt = y + (size_t)t * (size_t)y_stride + r;
                yt[0] = o0[t]; yt[1] = o1[t]; yt[2] = o2[t]; yt[3] = o3[t];
            }
        }
    } else if (fmt == TRIPI_V4_FMT_IQ1M_FAST) {
        for (int r = r0; r + 4 <= r1; r += 4) {
            float o0[16], o1[16], o2[16], o3[16];
            v4_iq1mf_smmla_4rows_m16(w + (size_t)r * rb, nb256, M, abuf->xq_i8mm, abuf->xs_vec, o0, o1, o2, o3);
            for (int t = 0; t < M; t++) {
                float *yt = y + (size_t)t * (size_t)y_stride + r;
                yt[0] = o0[t]; yt[1] = o1[t]; yt[2] = o2[t]; yt[3] = o3[t];
            }
        }
    } else if (fmt == TRIPI_GGML_Q2_K && (K & 255) == 0) {
        int r = r0;
        for (; r + 2 <= r1; r += 2) {
            float o0[16], o1[16];
            v4_q2k_usmmla_2rows_m16(w + (size_t)r * rb, w + (size_t)(r + 1) * rb, nb256, M,
                                    abuf->xq_i8mm, abuf->xs_vec, abuf->q8k, TRIPI_V4_MAX_K / 256, o0, o1);
            for (int t = 0; t < M; t++) {
                y[(size_t)t * (size_t)y_stride + r]     = o0[t];
                y[(size_t)t * (size_t)y_stride + r + 1] = o1[t];
            }
        }
        if (r < r1) {
            float o0[16], o1[16];
            v4_q2k_usmmla_2rows_m16(w + (size_t)r * rb, w + (size_t)r * rb, nb256, M,
                                    abuf->xq_i8mm, abuf->xs_vec, abuf->q8k, TRIPI_V4_MAX_K / 256, o0, o1);
            for (int t = 0; t < M; t++) y[(size_t)t * (size_t)y_stride + r] = o0[t];
        }
    } else if (v4_fmt_uses_iq_smmla(fmt, K)) {
        int r = r0;
        for (; r + 2 <= r1; r += 2) {
            float o0[16], o1[16];
            v4_iq_smmla_2rows_dispatch(w + (size_t)r * rb, w + (size_t)(r + 1) * rb, fmt, nb256, M,
                                       abuf->xq_i8mm, abuf->xs_vec, o0, o1);
            for (int t = 0; t < M; t++) {
                y[(size_t)t * (size_t)y_stride + r]     = o0[t];
                y[(size_t)t * (size_t)y_stride + r + 1] = o1[t];
            }
        }
        if (r < r1) {
            float o0[16], o1[16];
            v4_iq_smmla_2rows_dispatch(w + (size_t)r * rb, w + (size_t)r * rb, fmt, nb256, M,
                                       abuf->xq_i8mm, abuf->xs_vec, o0, o1);
            for (int t = 0; t < M; t++) y[(size_t)t * (size_t)y_stride + r] = o0[t];
        }
    } else if (fmt == TRIPI_GGML_IQ4_NL) {
        int r = r0;
        for (; r + 2 <= r1; r += 2) {
            float o0[16], o1[16];
            v4_iq4nl_smmla_2rows_m16(w + (size_t)r * rb, w + (size_t)(r + 1) * rb, nb32, M,
                                     abuf->xq_i8mm, abuf->xs_vec, o0, o1);
            for (int t = 0; t < M; t++) {
                y[(size_t)t * (size_t)y_stride + r]     = o0[t];
                y[(size_t)t * (size_t)y_stride + r + 1] = o1[t];
            }
        }
        if (r < r1) {
            float o0[16], o1[16];
            v4_iq4nl_smmla_2rows_m16(w + (size_t)r * rb, w + (size_t)r * rb, nb32, M,
                                     abuf->xq_i8mm, abuf->xs_vec, o0, o1);
            for (int t = 0; t < M; t++) y[(size_t)t * (size_t)y_stride + r] = o0[t];
        }
    } else if (fmt == TRIPI_GGML_Q8_0) {
        int r = r0;
#if defined(__aarch64__)
        int r4_end = r0 + ((r1 - r0) & ~3);
        if (r4_end > r0) {
            if (mp == 4)      v4_q8_0_smmla_4rows_T(abuf, w, rb, K, M, y, y_stride, r0, r4_end, 4);
            else if (mp == 2) v4_q8_0_smmla_4rows_T(abuf, w, rb, K, M, y, y_stride, r0, r4_end, 2);
            else if (mp == 1) v4_q8_0_smmla_4rows_T(abuf, w, rb, K, M, y, y_stride, r0, r4_end, 1);
            else              v4_q8_0_smmla_4rows_T(abuf, w, rb, K, M, y, y_stride, r0, r4_end, 3);
        }
        r = r4_end;
#endif
        for (; r + 2 <= r1; r += 2) {
            float o0[8], o1[8];
            v4_q8_0_smmla_2rows_m8(w + (size_t)r * rb, w + (size_t)(r + 1) * rb, K, M,
                                   abuf->xq_i8mm, abuf->xs_vec, o0, o1);
            for (int t = 0; t < M; t++) {
                y[(size_t)t * (size_t)y_stride + r]     = o0[t];
                y[(size_t)t * (size_t)y_stride + r + 1] = o1[t];
            }
        }
        if (r < r1) {
            float o0[8], o1[8];
            v4_q8_0_smmla_2rows_m8(w + (size_t)r * rb, w + (size_t)r * rb, K, M,
                                   abuf->xq_i8mm, abuf->xs_vec, o0, o1);
            for (int t = 0; t < M; t++) y[(size_t)t * (size_t)y_stride + r] = o0[t];
        }
#if defined(__aarch64__) && defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
    } else if (fmt == TRIPI_GGML_BF16 && (K & 3) == 0 && M <= TRIPI_V4_MAX_M_TILE) {
        const int nk4 = K / 4;
        const bfloat16_t *xp = (const bfloat16_t *)abuf->x_bf16;
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            float o0[8], o1[8], o2[8], o3[8];
            tripi_bfmmla_4rows_m8(
                (const bfloat16_t *)(w + (size_t)(r + 0) * rb),
                (const bfloat16_t *)(w + (size_t)(r + 1) * rb),
                (const bfloat16_t *)(w + (size_t)(r + 2) * rb),
                (const bfloat16_t *)(w + (size_t)(r + 3) * rb),
                xp, nk4, mp, o0, o1, o2, o3
            );
            for (int t = 0; t < M; t++) {
                float *yt = y + (size_t)t * (size_t)y_stride + r;
                yt[0] = o0[t]; yt[1] = o1[t]; yt[2] = o2[t]; yt[3] = o3[t];
            }
        }
        for (; r < r1; r++) {
            float out8[8];
            tripi_gemm_bf16_m8((const uint16_t *)(w + (size_t)r * rb), abuf->x_f32, K, K, M, out8);
            for (int t = 0; t < M; t++) y[(size_t)t * (size_t)y_stride + r] = out8[t];
        }
#endif
    } else {
        for (int m0 = 0; m0 < M; m0 += 8) {
            int mc = (M - m0 < 8) ? (M - m0) : 8;
            for (int r = r0; r < r1; r++) {
                float out8[8];
                v4_gemm_1row_m8_quant(w + (size_t)r * rb, fmt, K, mc,
                                      abuf->x_f32 ? (abuf->x_f32 + (size_t)m0 * (size_t)K) : NULL,
                                      abuf->q8k + (size_t)m0 * (TRIPI_V4_MAX_K / 256), TRIPI_V4_MAX_K / 256,
                                      abuf->q80[m0], TRIPI_V4_MAX_K / 32, out8);
                for (int t = 0; t < mc; t++) y[(size_t)(m0 + t) * (size_t)y_stride + r] = out8[t];
            }
        }
    }
}

static inline void v4_matmul_rows(
    const TriPiV4ActBuf *abuf, const uint8_t *w, int fmt, int N, int K, int M,
    float *y, int y_stride, int r0, int r1
) {
    v4_matmul_rows_s(abuf, w, fmt, N, K, M, y, y_stride, r0, r1, 0);
}

/* ============================================================================
 * 7. Runtime-Parameterized Parallel Quant, Linear, Dual/Multi, SwiGLU & Head
 * ============================================================================ */

typedef struct {
    TriPiV4ActBuf *abuf;
    const float   *x;
    int            M, K, fmt;
} TriPiV4QuantCtx;

static inline void v4_quant_task(int tid, int nt, void *p) {
    TriPiV4QuantCtx *c = (TriPiV4QuantCtx *)p;
    TriPiV4ActBuf *abuf = c->abuf;
    if (c->fmt == TRIPI_V4_FMT_Q4_G32 || c->fmt == TRIPI_V4_FMT_Q8_I8MM4) {
        v4_quant_i8mm_rows(abuf, c->x, c->M, c->K, (c->fmt == TRIPI_V4_FMT_Q4_G32), tid, nt);
#if defined(__aarch64__)
    } else if (c->fmt == TRIPI_GGML_PQ2_0 || (c->fmt == TRIPI_GGML_Q2_0 && (c->K & 255) == 0)) {
        const int mpairs = (c->M + 1) / 2;
        const int nb = c->K / 256;
        const int is_pq2 = (c->fmt == TRIPI_GGML_PQ2_0);
        const int grouped8 = (is_pq2 && mpairs == 8);
        const int jobs = mpairs * nb;
        const int j0 = (jobs * tid) / nt;
        const int j1 = (jobs * (tid + 1)) / nt;
        TriPiQ8KBlock q0 __attribute__((aligned(64)));
        TriPiQ8KBlock q1 __attribute__((aligned(64)));
        for (int j = j0; j < j1; j++) {
            const int b  = grouped8 ? (j / mpairs) : (j % nb);
            const int mp = grouped8 ? (j % mpairs) : (j / nb);
            const int m0 = mp * 2, m1 = m0 + 1;
            const float *x0 = c->x + (size_t)m0 * (size_t)c->K + (size_t)b * 256u;
            tripi_quant_row_q8_k(x0, 256, &q0);
            const TriPiQ8KBlock *b1 = NULL;
            if (m1 < c->M) {
                tripi_quant_row_q8_k(c->x + (size_t)m1 * (size_t)c->K + (size_t)b * 256u, 256, &q1);
                b1 = &q1;
            }
            if (grouped8) {
                const size_t base = (size_t)b * 8u;
                tripi_pack_q8k_tern_usmmla_pair(
                    &q0, b1, 1, mp, 1, 8,
                    abuf->xq_i8mm + base * 512u,
                    abuf->xs_vec + base * 4u,
                    abuf->xsum_i32 + base * 8u
                );
            } else {
                const size_t off = (size_t)mp * (size_t)nb + (size_t)b;
                tripi_pack_q8k_tern_usmmla_pair(
                    &q0, b1, 1, 0, is_pq2, 1,
                    abuf->xq_i8mm + off * 512u,
                    abuf->xs_vec + off * 4u,
                    abuf->xsum_i32 + off * (size_t)(is_pq2 ? 8 : 16)
                );
            }
        }
#endif
    } else if (c->fmt == TRIPI_GGML_Q4_K || c->fmt == TRIPI_GGML_Q5_K || c->fmt == TRIPI_GGML_Q6_K ||
               c->fmt == TRIPI_GGML_Q2_K || c->fmt == TRIPI_GGML_Q3_K || c->fmt == TRIPI_V4_FMT_Q3K_FAST ||
               c->fmt == TRIPI_GGML_IQ2_XXS || c->fmt == TRIPI_GGML_IQ2_XS ||
               c->fmt == TRIPI_GGML_IQ3_XXS || c->fmt == TRIPI_GGML_IQ3_S || c->fmt == TRIPI_GGML_IQ2_S ||
               c->fmt == TRIPI_GGML_IQ4_XS || c->fmt == TRIPI_GGML_IQ1_M || c->fmt == TRIPI_V4_FMT_IQ1M_FAST ||
               c->fmt == TRIPI_GGML_PQ2_0 ||
               ((c->fmt == TRIPI_GGML_Q2_0 || c->fmt == TRIPI_GGML_Q4_0) && (c->K & 255) == 0)) {
        for (int t = tid; t < c->M; t += nt) {
            tripi_quant_row_q8_k(c->x + (size_t)t * (size_t)c->K, c->K, abuf->q8k + (size_t)t * (TRIPI_V4_MAX_K / 256));
        }
    } else if (c->fmt == TRIPI_GGML_BF16) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
        if ((c->K & 3) == 0 && c->M > 1) v4_pack_bf16_pairs_rows(abuf, c->x, c->M, c->K, tid, nt);
#endif
    } else if (c->fmt == TRIPI_GGML_F32 || c->fmt == TRIPI_GGML_F16) {
        /* Uses abuf->x_f32 directly */
    } else {
        for (int t = tid; t < c->M; t += nt) {
            tripi_quant_row_q8_0(c->x + (size_t)t * (size_t)c->K, c->K, abuf->q80[t]);
        }
    }
}

static inline void v4_quant_act_for_fmt(
    TriPiRuntime *rt, TriPiV4ActBuf *abuf, const float *x, int M, int K, int fmt
) {
    abuf->x_f32 = x;
    if (fmt == TRIPI_GGML_F32 || fmt == TRIPI_GGML_F16) return;
    if (fmt == TRIPI_GGML_BF16) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
        if (M > 1 && (K & 3) == 0) {
            if (M * K > 16384 && tripi_runtime_get_active_threads(rt) > 1) {
                TriPiV4QuantCtx qc = { abuf, x, M, K, TRIPI_GGML_BF16 };
                tripi_v4_parallel(rt, v4_quant_task, &qc);
            } else {
                v4_pack_bf16_pairs_rows(abuf, x, M, K, 0, 1);
            }
        }
#else
        (void)rt; (void)M; (void)K;
#endif
        return;
    }
    if (M <= 1) {
        if (fmt == TRIPI_V4_FMT_Q4_G32 || fmt == TRIPI_V4_FMT_Q8_I8MM4) {
            v4_quant_i8mm_rows(abuf, x, 1, K, (fmt == TRIPI_V4_FMT_Q4_G32), 0, 1);
        } else if (fmt == TRIPI_GGML_Q4_K || fmt == TRIPI_GGML_Q5_K || fmt == TRIPI_GGML_Q6_K ||
                   fmt == TRIPI_GGML_Q2_K || fmt == TRIPI_GGML_Q3_K || fmt == TRIPI_V4_FMT_Q3K_FAST ||
                   fmt == TRIPI_GGML_IQ2_XXS || fmt == TRIPI_GGML_IQ2_XS ||
                   fmt == TRIPI_GGML_IQ3_XXS || fmt == TRIPI_GGML_IQ3_S || fmt == TRIPI_GGML_IQ2_S ||
                   fmt == TRIPI_GGML_IQ4_XS || fmt == TRIPI_GGML_IQ1_M || fmt == TRIPI_V4_FMT_IQ1M_FAST ||
                   fmt == TRIPI_GGML_PQ2_0 ||
                   ((fmt == TRIPI_GGML_Q2_0 || fmt == TRIPI_GGML_Q4_0) && (K & 255) == 0)) {
            tripi_quant_row_q8_k(x, K, abuf->q8k);
#if defined(__aarch64__)
            if (fmt == TRIPI_GGML_PQ2_0 || fmt == TRIPI_GGML_Q2_0) {
                tripi_prep_q8k_tern_m1(abuf->q8k, K / 256, fmt == TRIPI_GGML_PQ2_0,
                                       abuf->tern_x_m1, abuf->tern_xsum_m1);
            } else
#endif
            if (fmt == TRIPI_V4_FMT_IQ1M_FAST) {
                tripi_prep_iq1m_corr1(abuf->q8k, K / 256, abuf->iq1m_corr);
            }
        } else {
            tripi_quant_row_q8_0(x, K, abuf->q80[0]);
        }
        return;
    }
    if (fmt == TRIPI_GGML_Q4_K || fmt == TRIPI_GGML_Q5_K) {
        TriPiV4QuantCtx qc = { abuf, x, M, K, TRIPI_V4_FMT_Q4_G32 };
        tripi_v4_parallel(rt, v4_quant_task, &qc);
        return;
    }
    if (fmt == TRIPI_GGML_Q8_0 || fmt == TRIPI_GGML_IQ4_NL) {
        TriPiV4QuantCtx qc = { abuf, x, M, K, TRIPI_V4_FMT_Q8_I8MM4 };
        tripi_v4_parallel(rt, v4_quant_task, &qc);
        return;
    }
    TriPiV4QuantCtx qc = { abuf, x, M, K, fmt };
    tripi_v4_parallel(rt, v4_quant_task, &qc);
#if defined(__aarch64__)
    if (fmt != TRIPI_GGML_PQ2_0 && fmt != TRIPI_GGML_Q2_0 && v4_fmt_uses_m16_q8k_smmla(fmt, K)) {
        if (fmt == TRIPI_V4_FMT_IQ1M_FAST) {
            tripi_pack_q8k_smmla_bmaj_m16(abuf->q8k, TRIPI_V4_MAX_K / 256, K / 256, M, abuf->xq_i8mm, abuf->xs_vec);
        } else {
            tripi_pack_q8k_smmla_m16(abuf->q8k, TRIPI_V4_MAX_K / 256, K / 256, M, abuf->xq_i8mm, abuf->xs_vec);
        }
    }
#else
    if (v4_fmt_uses_m16_q8k_smmla(fmt, K)) {
        v4_pack_q8k_smmla_m16(abuf->q8k, TRIPI_V4_MAX_K / 256, K / 256, M, abuf->xq_i8mm, abuf->xs_vec);
    }
#endif
}

typedef struct {
    const TriPiRuntime  *rt;
    const TriPiV4ActBuf *abuf;
    const uint8_t       *w;
    float               *y;
    int                  fmt, N, K, M, y_stride;
    size_t               row_stride;
} TriPiV4LinCtx;

static inline void v4_lin_task(int tid, int nt, void *p) {
    TriPiV4LinCtx *c = (TriPiV4LinCtx *)p;
    int r0, r1;
    tripi_v4_split_range_nt(c->rt, tid, nt, c->N, 4, &r0, &r1);
    v4_matmul_rows_s(c->abuf, c->w, c->fmt, c->N, c->K, c->M, c->y, c->y_stride, r0, r1, c->row_stride);
}

typedef struct {
    const TriPiRuntime  *rt;
    const TriPiV4ActBuf *abuf;
    const uint8_t       *w[4];
    float               *y[4];
    int                  N[4];
    int                  ys[4];
    size_t               rs[4];
    int                  n_mat, fmt, K, M;
} TriPiV4LinMultiCtx;

static inline void v4_lin_multi_task(int tid, int nt, void *p) {
    TriPiV4LinMultiCtx *c = (TriPiV4LinMultiCtx *)p;
    for (int i = 0; i < c->n_mat; i++) {
        int r0, r1;
        tripi_v4_split_range_nt(c->rt, tid, nt, c->N[i], 4, &r0, &r1);
        if (r0 < r1) {
            v4_matmul_rows_s(c->abuf, c->w[i], c->fmt, c->N[i], c->K, c->M, c->y[i], c->ys[i], r0, r1, c->rs[i]);
        }
    }
}

#if defined(__aarch64__)
typedef struct {
    TriPiV4ActBuf *abuf;
    const float   *x;
    int            K;
} TriPiV4PQ48PackCtx;

static inline void v4_pq48_pack_task(int tid, int nt, void *p) {
    const TriPiV4PQ48PackCtx *c = (const TriPiV4PQ48PackCtx *)p;
    const int K = c->K, nb = K / 256, jobs = 24 * nb;
    const int lo = (jobs * tid) / nt, hi = (jobs * (tid + 1)) / nt;
    TriPiQ8KBlock q0 __attribute__((aligned(64)));
    TriPiQ8KBlock q1 __attribute__((aligned(64)));
    for (int j = lo; j < hi; j++) {
        const int tile = j / (8 * nb);
        const int b    = (j / 8) % nb;
        const int mp   = j % 8;
        const int pair = tile * 8 + mp;
        const float *x = c->x + (size_t)(2 * pair) * (size_t)K + (size_t)b * 256u;
        tripi_quant_row_q8_k(x,     256, &q0);
        tripi_quant_row_q8_k(x + K, 256, &q1);
        const size_t base = (size_t)(tile * nb + b) * 8u;
        tripi_pack_q8k_tern_usmmla_pair(
            &q0, &q1, 1, mp, 1, 8,
            c->abuf->xq_i8mm + base * 512u,
            c->abuf->xs_vec + base * 4u,
            c->abuf->xsum_i32 + base * 8u
        );
    }
}

typedef struct {
    const TriPiRuntime  *rt;
    const TriPiV4ActBuf *abuf;
    const uint8_t       *w[2];
    float               *y[2];
    int                  N, K, stride, matrices, rblk;
    size_t               rb;
} TriPiV4PQ48Ctx;

static inline void v4_pq48_rows_task(int tid, int nt, void *p) {
    const TriPiV4PQ48Ctx *c = (const TriPiV4PQ48Ctx *)p;
    const int nb = c->K / 256;
    const size_t tile_blocks = (size_t)8 * (size_t)nb;
    const int rblk = c->rblk;
    int lo, hi;
    tripi_v4_split_range_nt(c->rt, tid, nt, c->N, 16, &lo, &hi);
    for (int r0 = lo; r0 < hi; r0 += rblk) {
        const int r1 = (r0 + rblk < hi) ? (r0 + rblk) : hi;
        for (int a = 0; a < c->matrices; a++) {
            for (int m = 0; m < 3; m++) {
                const size_t off = (size_t)m * tile_blocks;
                const int8_t  *xq = c->abuf->xq_i8mm  + off * 512u;
                const float   *xd = c->abuf->xs_vec   + off * 4u;
                const int32_t *xs = c->abuf->xsum_i32 + off * 8u;
                float *y = c->y[a] + (size_t)m * 16u * (size_t)c->stride;
                for (int r = r0; r < r1; r += 2) {
                    float o0[16], o1[16];
                    const uint8_t *w = c->w[a] + (size_t)r * c->rb;
                    tripi_pq2_0_usmmla_2rows_mp8(w, w + c->rb, nb, xq, xd, xs, o0, o1);
                    for (int t = 0; t < 16; t++) {
                        y[(size_t)t * (size_t)c->stride + r]     = o0[t];
                        y[(size_t)t * (size_t)c->stride + r + 1] = o1[t];
                    }
                }
            }
        }
    }
}
#endif

static inline void v4_q8_panel_params(int K, int *out_mpanel, int *out_nblk) {
    int mp = (K <= 2048) ? 64 : ((K <= 6144) ? 32 : 16);
    const int nb = (K > 0) ? (K / 32) : 1;
    while (mp > 8 &&
           (((size_t)((mp + 1) / 2) * (size_t)nb * 64u > TRIPI_V4_Q8_PANEL_XQ_BYTES) ||
            ((size_t)((mp + 1) / 2) * (size_t)nb * 4u  > TRIPI_V4_Q8_PANEL_XS_LEN))) {
        mp /= 2;
    }
    const int bytes_per_4 = (nb > 0) ? (nb * 136) : 136;
    int qblk = 209715 / bytes_per_4; /* ~205 KiB weight panel fits in 512 KiB L2 alongside X panel */
    if (qblk < 4)  qblk = 4;
    if (qblk > 32) qblk = 32;
    *out_mpanel = mp;
    *out_nblk   = qblk * 4;
}

static inline void v4_q8_matmul_panel_rows_s(
    const int8_t *xq_base, const float *xs_base,
    const uint8_t *w, int fmt, int N, int K, int M,
    float *y, int y_stride, int r0, int r1, size_t rb_override, int n_blk
) {
    if (r0 >= r1 || M <= 0) return;
    const int nb32 = K / 32;
    const int step = (n_blk >= 4) ? (n_blk & ~3) : 64;
    if (fmt == TRIPI_V4_FMT_Q8_I8MM4) {
        for (int nb0 = r0; nb0 < r1; nb0 += step) {
            const int nb1 = (nb0 + step < r1) ? (nb0 + step) : r1;
            const int q0 = nb0 / 4, q1 = nb1 / 4;
            for (int mt = 0; mt < M; mt += 8) {
                const int m_sub = (M - mt < 8) ? (M - mt) : 8;
                const int mp_off = mt / 2;
                const int8_t *xq_sub = xq_base + (size_t)mp_off * (size_t)nb32 * 64u;
                const float  *xs_sub = xs_base + (size_t)mp_off * (size_t)nb32 * 4u;
                float *y_sub = y + (size_t)mt * (size_t)y_stride;
#if defined(__aarch64__)
                const int mp_sub = (m_sub + 1) / 2;
                if (mp_sub == 4)      v4_gemm_q8i8mm4_panel_T(xq_sub, xs_sub, w, N, K, m_sub, y_sub, y_stride, q0, q1, 4);
                else if (mp_sub == 2) v4_gemm_q8i8mm4_panel_T(xq_sub, xs_sub, w, N, K, m_sub, y_sub, y_stride, q0, q1, 2);
                else if (mp_sub == 1) v4_gemm_q8i8mm4_panel_T(xq_sub, xs_sub, w, N, K, m_sub, y_sub, y_stride, q0, q1, 1);
                else                  v4_gemm_q8i8mm4_panel_T(xq_sub, xs_sub, w, N, K, m_sub, y_sub, y_stride, q0, q1, 3);
#else
                v4_gemm_q8i8mm4_panel_scalar(xq_sub, xs_sub, w, N, K, m_sub, y_sub, y_stride, q0, q1);
#endif
            }
        }
        return;
    }
    const size_t rb = rb_override ? rb_override : tripi_ggml_row_bytes(TRIPI_GGML_Q8_0, K);
    for (int nb0 = r0; nb0 < r1; nb0 += step) {
        const int nb1 = (nb0 + step < r1) ? (nb0 + step) : r1;
        for (int mt = 0; mt < M; mt += 8) {
            const int m_sub = (M - mt < 8) ? (M - mt) : 8;
            const int mp_off = mt / 2;
            const int8_t *xq_sub = xq_base + (size_t)mp_off * (size_t)nb32 * 64u;
            const float  *xs_sub = xs_base + (size_t)mp_off * (size_t)nb32 * 4u;
            float *y_sub = y + (size_t)mt * (size_t)y_stride;
            int r = nb0;
#if defined(__aarch64__)
            const int mp_sub = (m_sub + 1) / 2;
            const int r4_end = nb0 + ((nb1 - nb0) & ~3);
            if (r4_end > nb0) {
                if (mp_sub == 4)      v4_q8_0_smmla_4rows_panel_T(xq_sub, xs_sub, w, rb, K, m_sub, y_sub, y_stride, nb0, r4_end, 4);
                else if (mp_sub == 2) v4_q8_0_smmla_4rows_panel_T(xq_sub, xs_sub, w, rb, K, m_sub, y_sub, y_stride, nb0, r4_end, 2);
                else if (mp_sub == 1) v4_q8_0_smmla_4rows_panel_T(xq_sub, xs_sub, w, rb, K, m_sub, y_sub, y_stride, nb0, r4_end, 1);
                else                  v4_q8_0_smmla_4rows_panel_T(xq_sub, xs_sub, w, rb, K, m_sub, y_sub, y_stride, nb0, r4_end, 3);
            }
            r = r4_end;
#endif
            for (; r + 2 <= nb1; r += 2) {
                float o0[8], o1[8];
                v4_q8_0_smmla_2rows_m8(w + (size_t)r * rb, w + (size_t)(r + 1) * rb, K, m_sub,
                                       xq_sub, xs_sub, o0, o1);
                for (int t = 0; t < m_sub; t++) {
                    y_sub[(size_t)t * (size_t)y_stride + r]     = o0[t];
                    y_sub[(size_t)t * (size_t)y_stride + r + 1] = o1[t];
                }
            }
            if (r < nb1) {
                float o0[8], o1[8];
                v4_q8_0_smmla_2rows_m8(w + (size_t)r * rb, w + (size_t)r * rb, K, m_sub,
                                       xq_sub, xs_sub, o0, o1);
                for (int t = 0; t < m_sub; t++) y_sub[(size_t)t * (size_t)y_stride + r] = o0[t];
            }
        }
    }
}

typedef struct {
    const TriPiRuntime *rt;
    const int8_t       *xq;
    const float        *xs;
    const uint8_t      *w[4];
    float              *y[4];
    int                 N[4];
    int                 ys[4];
    size_t              rs[4];
    int                 n_mat, fmt, K, M, n_blk;
} TriPiV4Q8PanelCtx;

static inline void v4_q8_panel_multi_task(int tid, int nt, void *p) {
    const TriPiV4Q8PanelCtx *c = (const TriPiV4Q8PanelCtx *)p;
    for (int i = 0; i < c->n_mat; i++) {
        int r0, r1;
        tripi_v4_split_range_nt(c->rt, tid, nt, c->N[i], 4, &r0, &r1);
        if (r0 < r1) {
            v4_q8_matmul_panel_rows_s(
                c->xq, c->xs, c->w[i], c->fmt, c->N[i], c->K, c->M,
                c->y[i], c->ys[i], r0, r1, c->rs[i], c->n_blk
            );
        }
    }
}

static inline void v4_linear_batch_s(
    TriPiRuntime *rt, TriPiV4ActBuf *abuf,
    const uint8_t *w, int fmt, int N, int K, int M,
    const float *x, float *y, int y_stride, size_t row_stride
) {
#if defined(__aarch64__)
    if (M == 48 && fmt == TRIPI_GGML_PQ2_0 && K <= 9216 && (K % 256) == 0 && (N % 16) == 0) {
        const char *e = getenv("TRIPI_PQ48_BLOCK");
        int rblk = e ? atoi(e) : 64;
        if (rblk > 0 && (rblk & 1) == 0) {
            const size_t rb = row_stride ? row_stride : tripi_ggml_row_bytes(fmt, K);
            TriPiV4PQ48PackCtx pk = { abuf, x, K };
            tripi_v4_parallel(rt, v4_pq48_pack_task, &pk);
            TriPiV4PQ48Ctx rc = { rt, abuf, { w, NULL }, { y, NULL }, N, K, y_stride, 1, rblk, rb };
            tripi_v4_parallel(rt, v4_pq48_rows_task, &rc);
            return;
        }
    }
#endif
    if (M > 8 && K <= TRIPI_V4_MAX_K && (K % 32) == 0 &&
        ((fmt == TRIPI_V4_FMT_Q8_I8MM4 && (N & 3) == 0 && (K % 64) == 0) ||
         fmt == TRIPI_GGML_Q8_0)) {
        int m_panel = 32, n_blk = 64;
        v4_q8_panel_params(K, &m_panel, &n_blk);
        for (int m0 = 0; m0 < M; m0 += m_panel) {
            const int mc = (M - m0 < m_panel) ? (M - m0) : m_panel;
            TriPiV4QuantCtx qc = { abuf, x + (size_t)m0 * (size_t)K, mc, K, TRIPI_V4_FMT_Q8_I8MM4 };
            tripi_v4_parallel(rt, v4_quant_task, &qc);
            TriPiV4Q8PanelCtx pc;
            pc.rt    = rt;
            pc.xq    = abuf->xq_i8mm;
            pc.xs    = abuf->xs_vec;
            pc.n_mat = 1;
            pc.fmt   = fmt;
            pc.K     = K;
            pc.M     = mc;
            pc.n_blk = n_blk;
            pc.w[0]  = w;
            pc.y[0]  = y + (size_t)m0 * (size_t)y_stride;
            pc.N[0]  = N;
            pc.ys[0] = y_stride;
            pc.rs[0] = row_stride;
            tripi_v4_parallel(rt, v4_q8_panel_multi_task, &pc);
        }
        return;
    }
    const int use_m16 = (fmt == TRIPI_GGML_Q4_K || fmt == TRIPI_GGML_Q5_K || fmt == TRIPI_GGML_IQ4_NL ||
                         v4_fmt_uses_m16_q8k_smmla(fmt, K));
    const int tile = (fmt == TRIPI_V4_FMT_Q4_G32) ? 4 : (use_m16 ? 16 : TRIPI_V4_MAX_M_TILE);
    for (int m0 = 0; m0 < M; m0 += tile) {
        int mc = (M - m0 < tile) ? (M - m0) : tile;
        v4_quant_act_for_fmt(rt, abuf, x + (size_t)m0 * (size_t)K, mc, K, fmt);
        TriPiV4LinCtx c = { rt, abuf, w, y + (size_t)m0 * (size_t)y_stride, fmt, N, K, mc, y_stride, row_stride };
        tripi_v4_parallel(rt, v4_lin_task, &c);
    }
}

static inline void v4_linear_batch(
    TriPiRuntime *rt, TriPiV4ActBuf *abuf,
    const uint8_t *w, int fmt, int N, int K, int M,
    const float *x, float *y, int y_stride
) {
    v4_linear_batch_s(rt, abuf, w, fmt, N, K, M, x, y, y_stride, 0);
}

typedef struct {
    const TriPiRuntime *rt;
    const float        *wa;
    const float        *wb;
    const float        *x;
    float              *ya;
    float              *yb;
    int                 NA, NB, K, M, ysa, ysb;
} TriPiV4F32DualCtx;

static inline void v4_f32_proj_rows_4tok(
    const float * restrict w, int N, int K, const float * restrict x_base,
    int tc, float * restrict y_base, int y_stride
) {
    int r = 0;
#if defined(__aarch64__)
    if (tc == 4) {
        const float *x0 = x_base;
        const float *x1 = x_base + (size_t)K;
        const float *x2 = x_base + (size_t)2 * (size_t)K;
        const float *x3 = x_base + (size_t)3 * (size_t)K;
        for (; r + 4 <= N; r += 4) {
            const float *w0 = w + (size_t)(r + 0) * (size_t)K;
            const float *w1 = w + (size_t)(r + 1) * (size_t)K;
            const float *w2 = w + (size_t)(r + 2) * (size_t)K;
            const float *w3 = w + (size_t)(r + 3) * (size_t)K;
            float32x4_t a00 = vdupq_n_f32(0), a01 = vdupq_n_f32(0), a02 = vdupq_n_f32(0), a03 = vdupq_n_f32(0);
            float32x4_t a10 = vdupq_n_f32(0), a11 = vdupq_n_f32(0), a12 = vdupq_n_f32(0), a13 = vdupq_n_f32(0);
            float32x4_t a20 = vdupq_n_f32(0), a21 = vdupq_n_f32(0), a22 = vdupq_n_f32(0), a23 = vdupq_n_f32(0);
            float32x4_t a30 = vdupq_n_f32(0), a31 = vdupq_n_f32(0), a32 = vdupq_n_f32(0), a33 = vdupq_n_f32(0);
            int i = 0;
            for (; i + 4 <= K; i += 4) {
                float32x4_t vw0 = vld1q_f32(w0 + i), vw1 = vld1q_f32(w1 + i);
                float32x4_t vw2 = vld1q_f32(w2 + i), vw3 = vld1q_f32(w3 + i);
                float32x4_t vx0 = vld1q_f32(x0 + i);
                a00 = vfmaq_f32(a00, vw0, vx0); a01 = vfmaq_f32(a01, vw1, vx0);
                a02 = vfmaq_f32(a02, vw2, vx0); a03 = vfmaq_f32(a03, vw3, vx0);
                float32x4_t vx1 = vld1q_f32(x1 + i);
                a10 = vfmaq_f32(a10, vw0, vx1); a11 = vfmaq_f32(a11, vw1, vx1);
                a12 = vfmaq_f32(a12, vw2, vx1); a13 = vfmaq_f32(a13, vw3, vx1);
                float32x4_t vx2 = vld1q_f32(x2 + i);
                a20 = vfmaq_f32(a20, vw0, vx2); a21 = vfmaq_f32(a21, vw1, vx2);
                a22 = vfmaq_f32(a22, vw2, vx2); a23 = vfmaq_f32(a23, vw3, vx2);
                float32x4_t vx3 = vld1q_f32(x3 + i);
                a30 = vfmaq_f32(a30, vw0, vx3); a31 = vfmaq_f32(a31, vw1, vx3);
                a32 = vfmaq_f32(a32, vw2, vx3); a33 = vfmaq_f32(a33, vw3, vx3);
            }
            float s00 = vaddvq_f32(a00), s01 = vaddvq_f32(a01), s02 = vaddvq_f32(a02), s03 = vaddvq_f32(a03);
            float s10 = vaddvq_f32(a10), s11 = vaddvq_f32(a11), s12 = vaddvq_f32(a12), s13 = vaddvq_f32(a13);
            float s20 = vaddvq_f32(a20), s21 = vaddvq_f32(a21), s22 = vaddvq_f32(a22), s23 = vaddvq_f32(a23);
            float s30 = vaddvq_f32(a30), s31 = vaddvq_f32(a31), s32 = vaddvq_f32(a32), s33 = vaddvq_f32(a33);
            for (; i < K; i++) {
                float cw0 = w0[i], cw1 = w1[i], cw2 = w2[i], cw3 = w3[i];
                s00 += cw0 * x0[i]; s01 += cw1 * x0[i]; s02 += cw2 * x0[i]; s03 += cw3 * x0[i];
                s10 += cw0 * x1[i]; s11 += cw1 * x1[i]; s12 += cw2 * x1[i]; s13 += cw3 * x1[i];
                s20 += cw0 * x2[i]; s21 += cw1 * x2[i]; s22 += cw2 * x2[i]; s23 += cw3 * x2[i];
                s30 += cw0 * x3[i]; s31 += cw1 * x3[i]; s32 += cw2 * x3[i]; s33 += cw3 * x3[i];
            }
            float *y0 = y_base + r;
            float *y1 = y_base + (size_t)y_stride + r;
            float *y2 = y_base + (size_t)2 * (size_t)y_stride + r;
            float *y3 = y_base + (size_t)3 * (size_t)y_stride + r;
            y0[0] = s00; y0[1] = s01; y0[2] = s02; y0[3] = s03;
            y1[0] = s10; y1[1] = s11; y1[2] = s12; y1[3] = s13;
            y2[0] = s20; y2[1] = s21; y2[2] = s22; y2[3] = s23;
            y3[0] = s30; y3[1] = s31; y3[2] = s32; y3[3] = s33;
        }
    }
    for (; r < N; r++) {
        float out8[8];
        tripi_gemm_f32_m8(w + (size_t)r * (size_t)K, x_base, K, K, tc, out8);
        for (int t = 0; t < tc; t++) y_base[(size_t)t * (size_t)y_stride + r] = out8[t];
    }
#else
    for (; r < N; r++) {
        const float *wr = w + (size_t)r * (size_t)K;
        for (int t = 0; t < tc; t++) {
            const float *xt = x_base + (size_t)t * (size_t)K;
            float s = 0.0f;
            for (int i = 0; i < K; i++) s += wr[i] * xt[i];
            y_base[(size_t)t * (size_t)y_stride + r] = s;
        }
    }
#endif
}

static inline void v4_f32_dual_proj_task(int tid, int nt, void *p) {
    const TriPiV4F32DualCtx *c = (const TriPiV4F32DualCtx *)p;
    int t0, t1;
    tripi_v4_split_range_nt(c->rt, tid, nt, c->M, 1, &t0, &t1);
    for (int t = t0; t < t1; t += 4) {
        const int tc = (t + 4 <= t1) ? 4 : (t1 - t);
        const float *xb = c->x + (size_t)t * (size_t)c->K;
        v4_f32_proj_rows_4tok(c->wa, c->NA, c->K, xb, tc, c->ya + (size_t)t * (size_t)c->ysa, c->ysa);
        v4_f32_proj_rows_4tok(c->wb, c->NB, c->K, xb, tc, c->yb + (size_t)t * (size_t)c->ysb, c->ysb);
    }
}

static inline void v4_f32_dual_proj_batch(
    TriPiRuntime *rt,
    const float *wa, const float *wb, int NA, int NB, int K, int M,
    const float *x, float *ya, int ysa, float *yb, int ysb
) {
    TriPiV4F32DualCtx c = { rt, wa, wb, x, ya, yb, NA, NB, K, M, ysa, ysb };
    if (rt && M >= 4 && tripi_runtime_get_active_threads(rt) > 1) {
        tripi_v4_parallel(rt, v4_f32_dual_proj_task, &c);
    } else {
        v4_f32_dual_proj_task(0, 1, &c);
    }
}

static inline void v4_linear_multi_batch(
    TriPiRuntime *rt, TriPiV4ActBuf *abuf,
    int n_mat, const uint8_t *const *w, float *const *y, const int *N, const int *ys,
    int fmt, int K, int M, const float *x
) {
    if (n_mat <= 0) return;
    if (n_mat == 1 || (M == 48 && fmt == TRIPI_GGML_PQ2_0)) {
        for (int i = 0; i < n_mat; i++) {
            v4_linear_batch(rt, abuf, w[i], fmt, N[i], K, M, x, y[i], ys[i]);
        }
        return;
    }
    if (n_mat <= 4 && M > 8 && K <= TRIPI_V4_MAX_K && (K % 32) == 0 &&
        (fmt == TRIPI_V4_FMT_Q8_I8MM4 || fmt == TRIPI_GGML_Q8_0)) {
        int ok = 1;
        if (fmt == TRIPI_V4_FMT_Q8_I8MM4) {
            if ((K % 64) != 0) ok = 0;
            for (int i = 0; i < n_mat; i++) {
                if ((N[i] & 3) != 0) { ok = 0; break; }
            }
        }
        if (ok) {
            int m_panel = 32, n_blk = 64;
            v4_q8_panel_params(K, &m_panel, &n_blk);
            for (int m0 = 0; m0 < M; m0 += m_panel) {
                const int mc = (M - m0 < m_panel) ? (M - m0) : m_panel;
                TriPiV4QuantCtx qc = { abuf, x + (size_t)m0 * (size_t)K, mc, K, TRIPI_V4_FMT_Q8_I8MM4 };
                tripi_v4_parallel(rt, v4_quant_task, &qc);
                TriPiV4Q8PanelCtx pc;
                pc.rt    = rt;
                pc.xq    = abuf->xq_i8mm;
                pc.xs    = abuf->xs_vec;
                pc.n_mat = n_mat;
                pc.fmt   = fmt;
                pc.K     = K;
                pc.M     = mc;
                pc.n_blk = n_blk;
                for (int i = 0; i < n_mat; i++) {
                    pc.w[i]  = w[i];
                    pc.y[i]  = y[i] + (size_t)m0 * (size_t)ys[i];
                    pc.N[i]  = N[i];
                    pc.ys[i] = ys[i];
                    pc.rs[i] = 0;
                }
                tripi_v4_parallel(rt, v4_q8_panel_multi_task, &pc);
            }
            return;
        }
    }
    const int use_m16 = (fmt == TRIPI_GGML_Q4_K || fmt == TRIPI_GGML_Q5_K || fmt == TRIPI_GGML_IQ4_NL ||
                         v4_fmt_uses_m16_q8k_smmla(fmt, K));
    const int tile = (fmt == TRIPI_V4_FMT_Q4_G32) ? 4 : (use_m16 ? 16 : TRIPI_V4_MAX_M_TILE);
    for (int m0 = 0; m0 < M; m0 += tile) {
        int mc = (M - m0 < tile) ? (M - m0) : tile;
        v4_quant_act_for_fmt(rt, abuf, x + (size_t)m0 * (size_t)K, mc, K, fmt);
        TriPiV4LinMultiCtx c;
        c.rt    = rt;
        c.abuf  = abuf;
        c.n_mat = n_mat;
        c.fmt   = fmt;
        c.K     = K;
        c.M     = mc;
        for (int i = 0; i < n_mat; i++) {
            c.w[i]  = w[i];
            c.y[i]  = y[i] + (size_t)m0 * (size_t)ys[i];
            c.N[i]  = N[i];
            c.ys[i] = ys[i];
            c.rs[i] = 0;
        }
        tripi_v4_parallel(rt, v4_lin_multi_task, &c);
    }
}

/* ============================================================================
 * 7b. Fused Dense FFN (Gate+Up+SwiGLU -> Q8_I8MM4/Q8_0 Quant -> Down) &
 *     Parallel Fused Residual-Add + RMSNorm Helpers
 * ============================================================================ */

typedef struct {
    const TriPiRuntime *rt;
    const int8_t       *in_xq;
    const float        *in_xs;
    const uint8_t      *wg;
    const uint8_t      *wu;
    int8_t             *down_xq;
    float              *down_xs;
    int                 tg, dff, H, mc;
} TriPiV4FfnGuSwiGluQ8Ctx;

static inline void v4_ffn_swiglu_quant_block32(
    const float * restrict g, const float * restrict u,
    int8_t r_out[32], float *scale_out
) {
#if defined(__aarch64__)
    float32x4_t v0 = vmulq_f32(tripi_silu_f32x4(vld1q_f32(g + 0)),  vld1q_f32(u + 0));
    float32x4_t v1 = vmulq_f32(tripi_silu_f32x4(vld1q_f32(g + 4)),  vld1q_f32(u + 4));
    float32x4_t v2 = vmulq_f32(tripi_silu_f32x4(vld1q_f32(g + 8)),  vld1q_f32(u + 8));
    float32x4_t v3 = vmulq_f32(tripi_silu_f32x4(vld1q_f32(g + 12)), vld1q_f32(u + 12));
    float32x4_t v4 = vmulq_f32(tripi_silu_f32x4(vld1q_f32(g + 16)), vld1q_f32(u + 16));
    float32x4_t v5 = vmulq_f32(tripi_silu_f32x4(vld1q_f32(g + 20)), vld1q_f32(u + 20));
    float32x4_t v6 = vmulq_f32(tripi_silu_f32x4(vld1q_f32(g + 24)), vld1q_f32(u + 24));
    float32x4_t v7 = vmulq_f32(tripi_silu_f32x4(vld1q_f32(g + 28)), vld1q_f32(u + 28));
    float32x4_t m01 = vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1));
    float32x4_t m23 = vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3));
    float32x4_t m45 = vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5));
    float32x4_t m67 = vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7));
    float am = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m01, m23), vmaxq_f32(m45, m67)));
    *scale_out = am / 127.0f;
    float id = (am > 0.0f) ? (127.0f / am) : 0.0f;
    float32x4_t vid = vdupq_n_f32(id);
    int16x8_t h0 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v0, vid))),
                                vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v1, vid))));
    int16x8_t h1 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v2, vid))),
                                vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v3, vid))));
    vst1q_s8(r_out + 0, vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)));
    int16x8_t h2 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v4, vid))),
                                vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v5, vid))));
    int16x8_t h3 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v6, vid))),
                                vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v7, vid))));
    vst1q_s8(r_out + 16, vcombine_s8(vqmovn_s16(h2), vqmovn_s16(h3)));
#else
    float tmp[32];
    float am = 0.0f;
    for (int i = 0; i < 32; i++) {
        float val = tripi_silu_f32(g[i]) * u[i];
        tmp[i] = val;
        float a = fabsf(val);
        if (a > am) am = a;
    }
    *scale_out = am / 127.0f;
    float id = (am > 0.0f) ? (127.0f / am) : 0.0f;
    for (int i = 0; i < 32; i++) {
        int qv = (int)lrintf(tmp[i] * id);
        if (qv > 127) qv = 127; else if (qv < -127) qv = -127;
        r_out[i] = (int8_t)qv;
    }
#endif
}

static inline void v4_ffn_gu_swiglu_q8_task(int tid, int nt, void *p) {
    const TriPiV4FfnGuSwiGluQ8Ctx *c = (const TriPiV4FfnGuSwiGluQ8Ctx *)p;
    const int align = (c->dff >= 128 * nt) ? 128 : 32;
    int r0, r1;
    tripi_v4_split_range_nt(c->rt, tid, nt, c->dff, align, &r0, &r1);
    if (r0 >= r1) return;
    const int K = c->H, mc = c->mc, nb_dff = c->dff / 32;
    const int mpairs = (mc + 1) / 2;
    const size_t q8_rb   = (size_t)(K / 32) * 34u;
    const size_t pk_qblk = (size_t)(K / 64) * 272u;
    float g_blk[32 * 64] __attribute__((aligned(64)));
    float u_blk[32 * 64] __attribute__((aligned(64)));

    for (int nb0 = r0; nb0 < r1; nb0 += 64) {
        const int cols = (nb0 + 64 <= r1) ? 64 : (r1 - nb0);
        const size_t w_off = (c->tg == TRIPI_V4_FMT_Q8_I8MM4)
            ? ((size_t)(nb0 / 4) * pk_qblk)
            : ((size_t)nb0 * q8_rb);
        v4_q8_matmul_panel_rows_s(
            c->in_xq, c->in_xs, c->wg + w_off, c->tg, cols, K, mc, g_blk, cols, 0, cols, 0, cols
        );
        v4_q8_matmul_panel_rows_s(
            c->in_xq, c->in_xs, c->wu + w_off, c->tg, cols, K, mc, u_blk, cols, 0, cols, 0, cols
        );
        const int cols_b = cols / 32;
        for (int mp = 0; mp < mpairs; mp++) {
            const int m0 = mp * 2, m1 = m0 + 1;
            const float *g0_row = g_blk + (size_t)m0 * (size_t)cols;
            const float *u0_row = u_blk + (size_t)m0 * (size_t)cols;
            const float *g1_row = (m1 < mc) ? (g_blk + (size_t)m1 * (size_t)cols) : NULL;
            const float *u1_row = (m1 < mc) ? (u_blk + (size_t)m1 * (size_t)cols) : NULL;
            for (int bl = 0; bl < cols_b; bl++) {
                const int b_glob = (nb0 / 32) + bl;
                int8_t rq0[32] __attribute__((aligned(16)));
                int8_t rq1[32] __attribute__((aligned(16)));
                float s0 = 0.0f, s1 = 0.0f;
                v4_ffn_swiglu_quant_block32(g0_row + bl * 32, u0_row + bl * 32, rq0, &s0);
                if (g1_row) {
                    v4_ffn_swiglu_quant_block32(g1_row + bl * 32, u1_row + bl * 32, rq1, &s1);
                } else {
                    memset(rq1, 0, 32);
                }
                const size_t idx = (size_t)mp * (size_t)nb_dff + (size_t)b_glob;
                int8_t *dst = c->down_xq + idx * 64u;
                for (int ch = 0; ch < 4; ch++) {
                    memcpy(dst + ch * 16 + 0, rq0 + ch * 8, 8);
                    memcpy(dst + ch * 16 + 8, rq1 + ch * 8, 8);
                }
                float *xs = c->down_xs + idx * 4u;
                xs[0] = s0; xs[1] = s0; xs[2] = s1; xs[3] = s1;
            }
        }
    }
}

static inline int v4_dense_ffn_q8_fused_batch(
    TriPiRuntime *rt, TriPiV4ActBuf *abuf,
    const uint8_t *wg, const uint8_t *wu, const uint8_t *wd,
    int tg, int td, int H, int dff, int n,
    const float *xg, float *y_out,
    void *down_scratch, size_t down_scratch_bytes
) {
    if (!down_scratch || n <= 1 || H <= 0 || dff <= 0 || H > TRIPI_V4_MAX_K || dff > TRIPI_V4_MAX_K) return 0;
    if ((H % 32) != 0 || (dff % 32) != 0) return 0;
    if (tg != TRIPI_V4_FMT_Q8_I8MM4 && tg != TRIPI_GGML_Q8_0) return 0;
    if (td != TRIPI_V4_FMT_Q8_I8MM4 && td != TRIPI_GGML_Q8_0) return 0;
    if (tg == TRIPI_V4_FMT_Q8_I8MM4 && ((H % 64) != 0 || (dff & 3) != 0)) return 0;
    if (td == TRIPI_V4_FMT_Q8_I8MM4 && ((dff % 64) != 0 || (H & 3) != 0)) return 0;

    int m_panel = 32;
    const int nb_h = H / 32;
    const int nb_d = dff / 32;
    while (m_panel > 8 &&
           (((size_t)((m_panel + 1) / 2) * (size_t)nb_h * 64u > TRIPI_V4_Q8_PANEL_XQ_BYTES) ||
            ((size_t)((m_panel + 1) / 2) * (size_t)nb_h * 4u  > TRIPI_V4_Q8_PANEL_XS_LEN))) {
        m_panel /= 2;
    }
    const size_t need_xq = v4_align64((size_t)((m_panel + 1) / 2) * (size_t)nb_d * 64u);
    const size_t need_xs = v4_align64((size_t)((m_panel + 1) / 2) * (size_t)nb_d * 4u * sizeof(float));
    if (need_xq + need_xs > down_scratch_bytes) return 0;

    int8_t *down_xq = (int8_t *)down_scratch;
    float  *down_xs = (float *)((uint8_t *)down_scratch + need_xq);
    int dummy_mp = 32, down_nblk = 64;
    v4_q8_panel_params(dff, &dummy_mp, &down_nblk);

    for (int m0 = 0; m0 < n; m0 += m_panel) {
        const int mc = (n - m0 < m_panel) ? (n - m0) : m_panel;
        TriPiV4QuantCtx qc = { abuf, xg + (size_t)m0 * (size_t)H, mc, H, TRIPI_V4_FMT_Q8_I8MM4 };
        tripi_v4_parallel(rt, v4_quant_task, &qc);

        TriPiV4FfnGuSwiGluQ8Ctx fc = {
            rt, abuf->xq_i8mm, abuf->xs_vec, wg, wu, down_xq, down_xs, tg, dff, H, mc
        };
        tripi_v4_parallel(rt, v4_ffn_gu_swiglu_q8_task, &fc);

        TriPiV4Q8PanelCtx pc;
        pc.rt    = rt;
        pc.xq    = down_xq;
        pc.xs    = down_xs;
        pc.n_mat = 1;
        pc.fmt   = td;
        pc.K     = dff;
        pc.M     = mc;
        pc.n_blk = down_nblk;
        pc.w[0]  = wd;
        pc.y[0]  = y_out + (size_t)m0 * (size_t)H;
        pc.N[0]  = H;
        pc.ys[0] = H;
        pc.rs[0] = 0;
        tripi_v4_parallel(rt, v4_q8_panel_multi_task, &pc);
    }
    return 1;
}

typedef struct {
    const TriPiRuntime *rt;
    float              *x;
    const float        *res;
    const float        *w;
    float              *out;
    int                 n, H;
    float               eps;
} TriPiV4NormResCtx;

static inline void v4_rmsnorm_batch_task(int tid, int nt, void *p) {
    const TriPiV4NormResCtx *c = (const TriPiV4NormResCtx *)p;
    int t0, t1;
    tripi_v4_split_range_nt(c->rt, tid, nt, c->n, 1, &t0, &t1);
    for (int t = t0; t < t1; t++) {
        v4_rmsnorm(c->x + (size_t)t * (size_t)c->H, c->w, c->H, c->eps,
                   c->out + (size_t)t * (size_t)c->H);
    }
}

static inline void v4_rmsnorm_batch(
    TriPiRuntime *rt, const float *x, const float *w, int H, float eps, float *out, int n
) {
    if (n <= 0) return;
    TriPiV4NormResCtx c = { rt, (float *)x, NULL, w, out, n, H, eps };
    if (rt && n >= 4 && tripi_runtime_get_active_threads(rt) > 1) {
        tripi_v4_parallel(rt, v4_rmsnorm_batch_task, &c);
    } else {
        v4_rmsnorm_batch_task(0, 1, &c);
    }
}

static inline void v4_add_vec_batch_task(int tid, int nt, void *p) {
    const TriPiV4NormResCtx *c = (const TriPiV4NormResCtx *)p;
    int t0, t1;
    tripi_v4_split_range_nt(c->rt, tid, nt, c->n, 1, &t0, &t1);
    if (t0 < t1) {
        v4_add_vec_f32(c->x + (size_t)t0 * (size_t)c->H,
                       c->res + (size_t)t0 * (size_t)c->H,
                       (t1 - t0) * c->H);
    }
}

static inline void v4_add_vec_f32_batch(
    TriPiRuntime *rt, float *dst, const float *src, int n, int H
) {
    if (n <= 0 || H <= 0) return;
    if (rt && n >= 4 && tripi_runtime_get_active_threads(rt) > 1) {
        TriPiV4NormResCtx c = { rt, dst, src, NULL, NULL, n, H, 0.0f };
        tripi_v4_parallel(rt, v4_add_vec_batch_task, &c);
    } else {
        v4_add_vec_f32(dst, src, n * H);
    }
}

static inline void v4_residual_add_rmsnorm_task(int tid, int nt, void *p) {
    const TriPiV4NormResCtx *c = (const TriPiV4NormResCtx *)p;
    const int H = c->H;
    const float eps = c->eps;
    const float *w = c->w;
    int t0, t1;
    tripi_v4_split_range_nt(c->rt, tid, nt, c->n, 1, &t0, &t1);
    for (int t = t0; t < t1; t++) {
        float *xt = c->x + (size_t)t * (size_t)H;
        const float *rt_row = c->res + (size_t)t * (size_t)H;
        float *ht = c->out + (size_t)t * (size_t)H;
        float ss = 0.0f;
        int i = 0;
#if defined(__aarch64__)
        float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
        for (; i + 8 <= H; i += 8) {
            float32x4_t a = vaddq_f32(vld1q_f32(xt + i),     vld1q_f32(rt_row + i));
            float32x4_t b = vaddq_f32(vld1q_f32(xt + i + 4), vld1q_f32(rt_row + i + 4));
            vst1q_f32(xt + i,     a);
            vst1q_f32(xt + i + 4, b);
            acc0 = vfmaq_f32(acc0, a, a);
            acc1 = vfmaq_f32(acc1, b, b);
        }
        for (; i + 4 <= H; i += 4) {
            float32x4_t a = vaddq_f32(vld1q_f32(xt + i), vld1q_f32(rt_row + i));
            vst1q_f32(xt + i, a);
            acc0 = vfmaq_f32(acc0, a, a);
        }
        ss = vaddvq_f32(vaddq_f32(acc0, acc1));
#endif
        for (; i < H; i++) {
            float v = xt[i] + rt_row[i];
            xt[i] = v;
            ss += v * v;
        }
        const float inv = 1.0f / sqrtf(ss / (float)H + eps);
        i = 0;
        if (w) {
#if defined(__aarch64__)
            float32x4_t vinv = vdupq_n_f32(inv);
            for (; i + 8 <= H; i += 8) {
                float32x4_t a = vmulq_f32(vld1q_f32(xt + i),     vinv);
                float32x4_t b = vmulq_f32(vld1q_f32(xt + i + 4), vinv);
                vst1q_f32(ht + i,     vmulq_f32(a, vld1q_f32(w + i)));
                vst1q_f32(ht + i + 4, vmulq_f32(b, vld1q_f32(w + i + 4)));
            }
            for (; i + 4 <= H; i += 4) {
                vst1q_f32(ht + i, vmulq_f32(vmulq_f32(vld1q_f32(xt + i), vinv), vld1q_f32(w + i)));
            }
#endif
            for (; i < H; i++) ht[i] = (xt[i] * inv) * w[i];
        } else {
#if defined(__aarch64__)
            float32x4_t vinv = vdupq_n_f32(inv);
            for (; i + 8 <= H; i += 8) {
                vst1q_f32(ht + i,     vmulq_f32(vld1q_f32(xt + i),     vinv));
                vst1q_f32(ht + i + 4, vmulq_f32(vld1q_f32(xt + i + 4), vinv));
            }
            for (; i + 4 <= H; i += 4) {
                vst1q_f32(ht + i, vmulq_f32(vld1q_f32(xt + i), vinv));
            }
#endif
            for (; i < H; i++) ht[i] = xt[i] * inv;
        }
    }
}

static inline void v4_residual_add_rmsnorm_batch(
    TriPiRuntime *rt, float *x, const float *res, const float *w, int H, float eps, float *h_out, int n
) {
    if (n <= 0 || H <= 0) return;
    TriPiV4NormResCtx c = { rt, x, res, w, h_out, n, H, eps };
    if (rt && n >= 4 && tripi_runtime_get_active_threads(rt) > 1) {
        tripi_v4_parallel(rt, v4_residual_add_rmsnorm_task, &c);
    } else {
        v4_residual_add_rmsnorm_task(0, 1, &c);
    }
}

typedef struct {
    const float *gu;
    const float *gate;
    const float *up;
    float       *dst;
    int          n, FF, fused;
} TriPiV4SwiGluCtx;

static inline void v4_swiglu_task(int tid, int nt, void *p) {
    TriPiV4SwiGluCtx *c = (TriPiV4SwiGluCtx *)p;
    const int FF = c->FF;
    for (int t = tid; t < c->n; t += nt) {
        const float *gt = c->fused ? (c->gu + (size_t)t * (size_t)(2 * FF)) : (c->gate + (size_t)t * (size_t)FF);
        const float *ut = c->fused ? (gt + FF)                              : (c->up   + (size_t)t * (size_t)FF);
        float *dst = c->dst + (size_t)t * (size_t)FF;
        int i = 0;
#if defined(__aarch64__)
        for (; i + 4 <= FF; i += 4) {
            float32x4_t g = vld1q_f32(gt + i);
            float32x4_t u = vld1q_f32(ut + i);
            vst1q_f32(dst + i, vmulq_f32(tripi_silu_f32x4(g), u));
        }
#endif
        for (; i < FF; i++) dst[i] = tripi_silu_f32(gt[i]) * ut[i];
    }
}

static inline void v4_swiglu_batch(
    TriPiRuntime *rt, const float *gu, const float *gate, const float *up,
    float *dst, int n, int FF, int fused
) {
    TriPiV4SwiGluCtx sc = { gu, gate, up, dst, n, FF, fused };
    if (n <= 1) v4_swiglu_task(0, 1, &sc);
    else        tripi_v4_parallel(rt, v4_swiglu_task, &sc);
}

typedef struct {
    const TriPiRuntime  *rt;
    const TriPiV4ActBuf *abuf;
    const uint8_t       *wg, *wu;
    float               *yg, *yu;
    int                  fmt, N, K, M, y_stride;
} TriPiV4LinSwiGluCtx;

static inline void v4_lin_swiglu_task(int tid, int nt, void *p) {
    TriPiV4LinSwiGluCtx *c = (TriPiV4LinSwiGluCtx *)p;
    int r0, r1;
    tripi_v4_split_range_nt(c->rt, tid, nt, c->N, 4, &r0, &r1);
    if (r0 >= r1) return;
    v4_matmul_rows_s(c->abuf, c->wg, c->fmt, c->N, c->K, c->M, c->yg, c->y_stride, r0, r1, 0);
    v4_matmul_rows_s(c->abuf, c->wu, c->fmt, c->N, c->K, c->M, c->yu, c->y_stride, r0, r1, 0);
    for (int t = 0; t < c->M; t++) {
        float *gt = c->yg + (size_t)t * (size_t)c->y_stride;
        const float *ut = c->yu + (size_t)t * (size_t)c->y_stride;
        int i = r0;
#if defined(__aarch64__)
        for (; i + 4 <= r1; i += 4) {
            float32x4_t g = vld1q_f32(gt + i);
            float32x4_t u = vld1q_f32(ut + i);
            vst1q_f32(gt + i, vmulq_f32(tripi_silu_f32x4(g), u));
        }
#endif
        for (; i < r1; i++) gt[i] = tripi_silu_f32(gt[i]) * ut[i];
    }
}

/* ============================================================================
 * 8. Shared Modular Runtime LoRA Execution Helper (ZERO globals)
 * ============================================================================ */

typedef struct {
    int             active;
    int             nl;
    uint32_t        active_mask;
    int             has_ffn;
    int             max_rank;
    int             max_out;
    float           scale_mult;
    TriPiLoraLayer *layers;
    float          *mid;
    float          *out;
    void          **owned_bufs;
    int             n_owned;
    int             cap_owned;
} TriPiV4LoraRuntime;

static inline void v4_lora_rt_free(TriPiV4LoraRuntime *lrt) {
    if (!lrt) return;
    if (lrt->owned_bufs) {
        for (int i = 0; i < lrt->n_owned; i++) free(lrt->owned_bufs[i]);
        free(lrt->owned_bufs);
    }
    free(lrt->layers);
    free(lrt->mid);
    free(lrt->out);
    memset(lrt, 0, sizeof(*lrt));
}

static inline int v4_lora_rt_track(TriPiV4LoraRuntime *lrt, void *p) {
    if (!p) return -1;
    if (lrt->n_owned >= lrt->cap_owned) {
        int nc = (lrt->cap_owned > 0) ? (lrt->cap_owned * 2) : 64;
        void **nb = (void **)realloc(lrt->owned_bufs, (size_t)nc * sizeof(void *));
        if (!nb) { free(p); return -1; }
        lrt->owned_bufs = nb;
        lrt->cap_owned = nc;
    }
    lrt->owned_bufs[lrt->n_owned++] = p;
    return 0;
}

static inline void v4_lora_reorder_rows_f32(
    const float *src, float *dst, int rows, int cols, int row_off, int nk, int n_vpk, int hd
) {
    if (row_off > 0) memcpy(dst, src, (size_t)row_off * (size_t)cols * sizeof(float));
    int nv = nk * n_vpk;
    for (int v_sub = 0; v_sub < n_vpk; v_sub++) {
        for (int k_h = 0; k_h < nk; k_h++) {
            int new_h = v_sub * nk + k_h;
            int old_h = k_h * n_vpk + v_sub;
            memcpy(dst + (size_t)(row_off + new_h * hd) * (size_t)cols,
                   src + (size_t)(row_off + old_h * hd) * (size_t)cols,
                   (size_t)hd * (size_t)cols * sizeof(float));
        }
    }
    int tail = row_off + nv * hd;
    if (tail < rows) {
        memcpy(dst + (size_t)tail * (size_t)cols,
               src + (size_t)tail * (size_t)cols,
               (size_t)(rows - tail) * (size_t)cols * sizeof(float));
    }
}

static inline void v4_lora_reorder_cols_f32(
    const float *src, float *dst, int rows, int cols, int nk, int n_vpk, int hd
) {
    for (int r = 0; r < rows; r++) {
        const float *sr = src + (size_t)r * (size_t)cols;
        float       *dr = dst + (size_t)r * (size_t)cols;
        for (int v_sub = 0; v_sub < n_vpk; v_sub++) {
            for (int k_h = 0; k_h < nk; k_h++) {
                int new_h = v_sub * nk + k_h;
                int old_h = k_h * n_vpk + v_sub;
                memcpy(dr + (size_t)new_h * (size_t)hd,
                       sr + (size_t)old_h * (size_t)hd,
                       (size_t)hd * sizeof(float));
            }
        }
    }
}

static inline int v4_lora_rt_init_ex(
    TriPiV4LoraRuntime *lrt, const TriPiLoraSpec *spec, int model_nl,
    const uint8_t *is_gdn_layer, int gdn_nk, int gdn_nv, int gdn_dk, int gdn_dv
) {
    v4_lora_rt_free(lrt);
    if (!spec || spec->nl <= 0 || !spec->layers) return 0;
    if (spec->nl > model_nl) return -1;

    int max_r = 0, max_o = 0, has_ffn = 0, active_cnt = 0;
    uint32_t mask = 0;
    for (int l = 0; l < spec->nl; l++) {
        for (int s = 0; s < TRIPI_LORA_SLOT_COUNT; s++) {
            const TriPiLoraMatrix *lm = &spec->layers[l].slot[s];
            if (lm->rank <= 0) continue;
            if (!lm->a || !lm->b) return -1;
            if (lm->fmt != TRIPI_GGML_F32 && lm->fmt != TRIPI_GGML_BF16) return -1;
            if (lm->rank > TRIPI_V4_MAX_K || lm->in_dim <= 0 || lm->in_dim > TRIPI_V4_MAX_K ||
                lm->out_dim <= 0 || lm->out_dim > TRIPI_V4_MAX_K) return -1;
            if (lm->rank > max_r) max_r = lm->rank;
            if (lm->out_dim > max_o) max_o = lm->out_dim;
            mask |= (1u << (unsigned)s);
            if (s == TRIPI_LORA_FFN_GATE || s == TRIPI_LORA_FFN_UP ||
                s == TRIPI_LORA_FFN_GATE_UP || s == TRIPI_LORA_FFN_DOWN ||
                s == TRIPI_LORA_SHEXP_GATE || s == TRIPI_LORA_SHEXP_UP ||
                s == TRIPI_LORA_SHEXP_DOWN) {
                has_ffn = 1;
            }
            active_cnt++;
        }
    }
    if (active_cnt == 0) return 0;

    lrt->layers = (TriPiLoraLayer *)calloc((size_t)spec->nl, sizeof(TriPiLoraLayer));
    lrt->mid    = (float *)v4_aligned_alloc((size_t)TRIPI_V4_LORA_CHUNK_M * (size_t)max_r * sizeof(float));
    lrt->out    = (float *)v4_aligned_alloc((size_t)TRIPI_V4_LORA_CHUNK_M * (size_t)max_o * sizeof(float));
    if (!lrt->layers || !lrt->mid || !lrt->out) {
        v4_lora_rt_free(lrt);
        return -1;
    }
    memcpy(lrt->layers, spec->layers, (size_t)spec->nl * sizeof(TriPiLoraLayer));

    const int do_v_reorder = (spec->source_is_peft && is_gdn_layer &&
                              gdn_nk > 0 && gdn_nv > gdn_nk && (gdn_nv % gdn_nk) == 0);
    const int n_vpk = do_v_reorder ? (gdn_nv / gdn_nk) : 1;
    int use_bf16 = 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
    use_bf16 = (getenv("TRIPI_LORA_F32") == NULL);
#endif

    for (int l = 0; l < spec->nl; l++) {
        const int gdn_l = (do_v_reorder && is_gdn_layer[l]);
        for (int s = 0; s < TRIPI_LORA_SLOT_COUNT; s++) {
            TriPiLoraMatrix *lm = &lrt->layers[l].slot[s];
            if (lm->rank <= 0 || lm->fmt != TRIPI_GGML_F32) continue;

            const float *src_a = (const float *)lm->a;
            const float *src_b = (const float *)lm->b;
            float *tmp_a = NULL, *tmp_b = NULL;
            const size_t na = (size_t)lm->rank * (size_t)lm->in_dim;
            const size_t nb = (size_t)lm->out_dim * (size_t)lm->rank;

            if (gdn_l) {
                if (s == TRIPI_LORA_Q && lm->out_dim == 2 * gdn_nk * gdn_dk + gdn_nv * gdn_dv) {
                    tmp_b = (float *)v4_aligned_alloc(nb * sizeof(float));
                    if (!tmp_b) { v4_lora_rt_free(lrt); return -1; }
                    v4_lora_reorder_rows_f32(src_b, tmp_b, lm->out_dim, lm->rank,
                                             2 * gdn_nk * gdn_dk, gdn_nk, n_vpk, gdn_dv);
                    src_b = tmp_b;
                } else if ((s == TRIPI_LORA_K || s == TRIPI_LORA_ATTN_GATE) && lm->out_dim == gdn_nv * gdn_dv) {
                    tmp_b = (float *)v4_aligned_alloc(nb * sizeof(float));
                    if (!tmp_b) { v4_lora_rt_free(lrt); return -1; }
                    v4_lora_reorder_rows_f32(src_b, tmp_b, lm->out_dim, lm->rank, 0, gdn_nk, n_vpk, gdn_dv);
                    src_b = tmp_b;
                } else if ((s == TRIPI_LORA_ALPHA || s == TRIPI_LORA_BETA) && lm->out_dim == gdn_nv) {
                    tmp_b = (float *)v4_aligned_alloc(nb * sizeof(float));
                    if (!tmp_b) { v4_lora_rt_free(lrt); return -1; }
                    v4_lora_reorder_rows_f32(src_b, tmp_b, lm->out_dim, lm->rank, 0, gdn_nk, n_vpk, 1);
                    src_b = tmp_b;
                } else if (s == TRIPI_LORA_O && lm->in_dim == gdn_nv * gdn_dv) {
                    tmp_a = (float *)v4_aligned_alloc(na * sizeof(float));
                    if (!tmp_a) { v4_lora_rt_free(lrt); return -1; }
                    v4_lora_reorder_cols_f32(src_a, tmp_a, lm->rank, lm->in_dim, gdn_nk, n_vpk, gdn_dv);
                    src_a = tmp_a;
                }
            }

            if (use_bf16 && (lm->in_dim & 3) == 0 && (lm->rank & 3) == 0) {
                uint16_t *ba = (uint16_t *)v4_aligned_alloc(na * sizeof(uint16_t));
                uint16_t *bb = (uint16_t *)v4_aligned_alloc(nb * sizeof(uint16_t));
                if (!ba || !bb) {
                    free(ba); free(bb); free(tmp_a); free(tmp_b);
                    v4_lora_rt_free(lrt);
                    return -1;
                }
                for (size_t i = 0; i < na; i++) ba[i] = v4_f32_to_bf16_rne(src_a[i]);
                for (size_t i = 0; i < nb; i++) bb[i] = v4_f32_to_bf16_rne(src_b[i]);
                free(tmp_a);
                free(tmp_b);
                if (v4_lora_rt_track(lrt, ba) != 0) { free(bb); v4_lora_rt_free(lrt); return -1; }
                if (v4_lora_rt_track(lrt, bb) != 0) { v4_lora_rt_free(lrt); return -1; }
                lm->a   = (const uint8_t *)ba;
                lm->b   = (const uint8_t *)bb;
                lm->fmt = TRIPI_GGML_BF16;
            } else {
                if (tmp_a) {
                    if (v4_lora_rt_track(lrt, tmp_a) != 0) { free(tmp_b); v4_lora_rt_free(lrt); return -1; }
                    lm->a = (const uint8_t *)tmp_a;
                }
                if (tmp_b) {
                    if (v4_lora_rt_track(lrt, tmp_b) != 0) { v4_lora_rt_free(lrt); return -1; }
                    lm->b = (const uint8_t *)tmp_b;
                }
            }
        }
    }

    lrt->nl          = spec->nl;
    lrt->active_mask = mask;
    lrt->has_ffn     = has_ffn;
    lrt->max_rank    = max_r;
    lrt->max_out     = max_o;
    lrt->scale_mult  = 1.0f;
    lrt->active      = 1;
    return 0;
}

static inline int v4_lora_rt_init(TriPiV4LoraRuntime *lrt, const TriPiLoraSpec *spec, int model_nl) {
    return v4_lora_rt_init_ex(lrt, spec, model_nl, NULL, 0, 0, 0, 0);
}

static inline int v4_lora_rt_set_scale(TriPiV4LoraRuntime *lrt, float scale_mult) {
    if (!lrt || !lrt->active) return -1;
    if (!isfinite(scale_mult) || scale_mult < 0.0f || scale_mult > 16.0f) return -1;
    lrt->scale_mult = scale_mult;
    return 0;
}

static inline int v4_lora_rt_has(const TriPiV4LoraRuntime *lrt, int layer, int slot_idx) {
    if (!lrt || !lrt->active || layer < 0 || layer >= lrt->nl || !lrt->layers) return 0;
    return (lrt->layers[layer].slot[slot_idx].rank > 0);
}

static inline void v4_lora_rt_apply_off(
    TriPiRuntime *rt, TriPiV4ActBuf *abuf,
    const TriPiV4LoraRuntime *lrt, int layer, int slot_idx,
    const float *x, int K, int n, float *dst, int dst_stride, int dst_col_off
) {
    if (!lrt || !lrt->active || layer < 0 || layer >= lrt->nl || !lrt->layers) return;
    const float sm = lrt->scale_mult;
    if (!isfinite(sm) || sm == 0.0f) return;
    const TriPiLoraMatrix *lm = &lrt->layers[layer].slot[slot_idx];
    if (lm->rank <= 0 || !lm->a || !lm->b || lm->in_dim != K) return;
    if (dst_col_off < 0 || dst_col_off + lm->out_dim > dst_stride) return;
    const int r = lm->rank, N = lm->out_dim, fmt = lm->fmt;
    for (int t0 = 0; t0 < n; t0 += TRIPI_V4_LORA_CHUNK_M) {
        const int tc = (n - t0 < TRIPI_V4_LORA_CHUNK_M) ? (n - t0) : TRIPI_V4_LORA_CHUNK_M;
        v4_linear_batch(rt, abuf, lm->a, fmt, r, K, tc, x + (size_t)t0 * (size_t)K, lrt->mid, r);
        v4_linear_batch(rt, abuf, lm->b, fmt, N, r, tc, lrt->mid, lrt->out, N);
        for (int t = 0; t < tc; t++) {
            v4_add_vec_scaled_f32(dst + (size_t)(t0 + t) * (size_t)dst_stride + dst_col_off,
                                  lrt->out + (size_t)t * (size_t)N, N, sm);
        }
    }
}

static inline void v4_lora_rt_apply(
    TriPiRuntime *rt, TriPiV4ActBuf *abuf,
    const TriPiV4LoraRuntime *lrt, int layer, int slot_idx,
    const float *x, int K, int n, float *dst, int dst_stride
) {
    v4_lora_rt_apply_off(rt, abuf, lrt, layer, slot_idx, x, K, n, dst, dst_stride, 0);
}

static inline void v4_lora_rt_apply_split3(
    TriPiRuntime *rt, TriPiV4ActBuf *abuf,
    const TriPiV4LoraRuntime *lrt, int layer, int slot_idx,
    const float *x, int K, int n,
    float *d0, int n0, int s0, float *d1, int n1, int s1, float *d2, int n2, int s2
) {
    if (!lrt || !lrt->active || layer < 0 || layer >= lrt->nl || !lrt->layers) return;
    const float sm = lrt->scale_mult;
    if (!isfinite(sm) || sm == 0.0f) return;
    const TriPiLoraMatrix *lm = &lrt->layers[layer].slot[slot_idx];
    if (lm->rank <= 0 || !lm->a || !lm->b || lm->in_dim != K || lm->out_dim != n0 + n1 + n2) return;
    const int r = lm->rank, N = lm->out_dim, fmt = lm->fmt;
    for (int t0 = 0; t0 < n; t0 += TRIPI_V4_LORA_CHUNK_M) {
        const int tc = (n - t0 < TRIPI_V4_LORA_CHUNK_M) ? (n - t0) : TRIPI_V4_LORA_CHUNK_M;
        v4_linear_batch(rt, abuf, lm->a, fmt, r, K, tc, x + (size_t)t0 * (size_t)K, lrt->mid, r);
        v4_linear_batch(rt, abuf, lm->b, fmt, N, r, tc, lrt->mid, lrt->out, N);
        for (int t = 0; t < tc; t++) {
            const float *lt = lrt->out + (size_t)t * (size_t)N;
            v4_add_vec_scaled_f32(d0 + (size_t)(t0 + t) * (size_t)s0, lt,           n0, sm);
            v4_add_vec_scaled_f32(d1 + (size_t)(t0 + t) * (size_t)s1, lt + n0,      n1, sm);
            v4_add_vec_scaled_f32(d2 + (size_t)(t0 + t) * (size_t)s2, lt + n0 + n1, n2, sm);
        }
    }
}

static inline void v4_lora_rt_apply_split2(
    TriPiRuntime *rt, TriPiV4ActBuf *abuf,
    const TriPiV4LoraRuntime *lrt, int layer, int slot_idx,
    const float *x, int K, int n,
    float *d0, int n0, int s0, float *d1, int n1, int s1
) {
    if (!lrt || !lrt->active || layer < 0 || layer >= lrt->nl || !lrt->layers) return;
    const float sm = lrt->scale_mult;
    if (!isfinite(sm) || sm == 0.0f) return;
    const TriPiLoraMatrix *lm = &lrt->layers[layer].slot[slot_idx];
    if (lm->rank <= 0 || !lm->a || !lm->b || lm->in_dim != K || lm->out_dim != n0 + n1) return;
    const int r = lm->rank, N = lm->out_dim, fmt = lm->fmt;
    for (int t0 = 0; t0 < n; t0 += TRIPI_V4_LORA_CHUNK_M) {
        const int tc = (n - t0 < TRIPI_V4_LORA_CHUNK_M) ? (n - t0) : TRIPI_V4_LORA_CHUNK_M;
        v4_linear_batch(rt, abuf, lm->a, fmt, r, K, tc, x + (size_t)t0 * (size_t)K, lrt->mid, r);
        v4_linear_batch(rt, abuf, lm->b, fmt, N, r, tc, lrt->mid, lrt->out, N);
        for (int t = 0; t < tc; t++) {
            const float *lt = lrt->out + (size_t)t * (size_t)N;
            v4_add_vec_scaled_f32(d0 + (size_t)(t0 + t) * (size_t)s0, lt,      n0, sm);
            v4_add_vec_scaled_f32(d1 + (size_t)(t0 + t) * (size_t)s1, lt + n0, n1, sm);
        }
    }
}

/* ============================================================================
 * 9. Parallel LM-Head Slice, Batch Argmax, Batch FP16 Logits & Streaming Top-K
 * ============================================================================ */

typedef struct {
    const TriPiRuntime  *rt;
    const TriPiV4ActBuf *abuf;
    const uint8_t       *w;
    int                  fmt, N, K, r0, r1;
    float                best_v[TRIPI_V4_MAX_THREADS];
    float                best_v2[TRIPI_V4_MAX_THREADS];
    int32_t              best_i[TRIPI_V4_MAX_THREADS];
    float               *logits_opt;
} TriPiV4HeadCtx;

static inline void v4_head_argmax_task(int tid, int nt, void *p) {
    TriPiV4HeadCtx *c = (TriPiV4HeadCtx *)p;
    const int is_p4 = v4_fmt_is_packed4(c->fmt);
    int g0 = c->r0, g1 = c->r1;
    if (is_p4) {
        g0 = c->r0 & ~3;
        g1 = (c->r1 + 3) & ~3;
        int n_cap = c->N & ~3;
        if (g1 > n_cap) g1 = n_cap;
    }
    const int span = (g1 > g0) ? (g1 - g0) : 0;
    int lo_rel, hi_rel;
    tripi_v4_split_range_nt(c->rt, tid, nt, span, 4, &lo_rel, &hi_rel);
    const int lo = g0 + lo_rel, hi = g0 + hi_rel;
    float bv = -1e30f, bv2 = -1e30f;
    int32_t bi = c->r0;
    if (lo < hi) {
        if (c->logits_opt && !is_p4) {
            v4_matvec_rows(c->abuf, c->w, c->fmt, c->N, c->K, c->logits_opt, lo, hi);
            for (int r = lo; r < hi; r += 256) {
                int r2 = (r + 256 < hi) ? (r + 256) : hi;
                const float *p_row = c->logits_opt + r;
                int len = r2 - r;
#if defined(__aarch64__)
                if (len >= 16) {
                    float32x4_t m0 = vld1q_f32(p_row),      m1 = vld1q_f32(p_row + 4),
                                m2 = vld1q_f32(p_row + 8),  m3 = vld1q_f32(p_row + 12);
                    int i = 16;
                    for (; i + 16 <= len; i += 16) {
                        m0 = vmaxq_f32(m0, vld1q_f32(p_row + i));
                        m1 = vmaxq_f32(m1, vld1q_f32(p_row + i + 4));
                        m2 = vmaxq_f32(m2, vld1q_f32(p_row + i + 8));
                        m3 = vmaxq_f32(m3, vld1q_f32(p_row + i + 12));
                    }
                    float cmax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
                    for (; i < len; i++) if (p_row[i] > cmax) cmax = p_row[i];
                    if (cmax <= bv2) continue;
                }
#endif
                for (int j = 0; j < len; j++) {
                    float v = p_row[j];
                    if (v > bv) { bv2 = bv; bv = v; bi = r + j; }
                    else if (v > bv2) { bv2 = v; }
                }
            }
        } else {
            float chunk[256] __attribute__((aligned(64)));
            const size_t q_bytes = is_p4 ? v4_packed4_quad_bytes(c->fmt, c->K) : 0;
            const size_t rb      = is_p4 ? 0 : tripi_ggml_row_bytes(c->fmt, c->K);
            for (int r = lo; r < hi; r += 256) {
                int r2 = (r + 256 < hi) ? (r + 256) : hi;
                int len = r2 - r;
                if (is_p4) {
                    v4_matvec_rows(c->abuf, c->w + (size_t)(r / 4) * q_bytes, c->fmt, len, c->K, chunk, 0, len);
                } else {
                    v4_matvec_rows(c->abuf, c->w + (size_t)r * rb, c->fmt, len, c->K, chunk, 0, len);
                }
                int j0 = (r < c->r0) ? (c->r0 - r) : 0;
                int j1 = (r2 > c->r1) ? (c->r1 - r) : len;
                if (j0 >= j1) continue;
                if (c->logits_opt) {
                    memcpy(c->logits_opt + r + j0, chunk + j0, (size_t)(j1 - j0) * sizeof(float));
                }
#if defined(__aarch64__)
                int vlen = j1 - j0;
                const float *vp = chunk + j0;
                if (vlen >= 16) {
                    float32x4_t m0 = vld1q_f32(vp),      m1 = vld1q_f32(vp + 4),
                                m2 = vld1q_f32(vp + 8),  m3 = vld1q_f32(vp + 12);
                    int i = 16;
                    for (; i + 16 <= vlen; i += 16) {
                        m0 = vmaxq_f32(m0, vld1q_f32(vp + i));
                        m1 = vmaxq_f32(m1, vld1q_f32(vp + i + 4));
                        m2 = vmaxq_f32(m2, vld1q_f32(vp + i + 8));
                        m3 = vmaxq_f32(m3, vld1q_f32(vp + i + 12));
                    }
                    float cmax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
                    for (; i < vlen; i++) if (vp[i] > cmax) cmax = vp[i];
                    if (cmax <= bv2) continue;
                }
#endif
                for (int j = j0; j < j1; j++) {
                    float v = chunk[j];
                    if (v > bv) { bv2 = bv; bv = v; bi = r + j; }
                    else if (v > bv2) { bv2 = v; }
                }
            }
        }
    }
    c->best_v[tid]  = bv;
    c->best_v2[tid] = bv2;
    c->best_i[tid]  = bi;
}

static inline int32_t v4_run_head_slice_ex(
    TriPiRuntime *rt, TriPiV4ActBuf *abuf,
    const uint8_t *w, int fmt, int vocab, int K, const float *h_normed,
    int r0, int r1, float *out_val, float *out_margin, float *out_logits_opt
) {
    if (r0 < 0) r0 = 0;
    if (r1 <= 0 || r1 > vocab) r1 = vocab;
    v4_quant_act_for_fmt(rt, abuf, h_normed, 1, K, fmt);
    TriPiV4HeadCtx c;
    c.rt = rt; c.abuf = abuf; c.w = w; c.fmt = fmt; c.N = vocab; c.K = K;
    c.r0 = r0; c.r1 = r1; c.logits_opt = out_logits_opt;
    const int n_thr = tripi_v4_parallel_nt(rt, v4_head_argmax_task, &c);
    float bv = -1e30f, bv2 = -1e30f;
    int32_t bi = r0;
    for (int t = 0; t < n_thr; t++) {
        float v1 = c.best_v[t], v2 = c.best_v2[t];
        if (v1 > bv) {
            bv2 = (bv > v2) ? bv : v2;
            bv = v1; bi = c.best_i[t];
        } else if (v1 > bv2) {
            bv2 = v1;
        }
    }
    if (out_val) *out_val = bv;
    if (out_margin) *out_margin = (bv2 > -1e29f) ? (bv - bv2) : 20.0f;
    return bi;
}

static inline int32_t v4_run_head_slice(
    TriPiRuntime *rt, TriPiV4ActBuf *abuf,
    const uint8_t *w, int fmt, int vocab, int K, const float *h_normed,
    int r0, int r1, float *out_val, float *out_logits_opt
) {
    return v4_run_head_slice_ex(rt, abuf, w, fmt, vocab, K, h_normed, r0, r1, out_val, NULL, out_logits_opt);
}

typedef struct {
    const TriPiRuntime  *rt;
    const TriPiV4ActBuf *abuf;
    const uint8_t       *w;
    int                  fmt, vocab, r_start, r_count, K, M_tok;
    float                best_v[TRIPI_V4_MAX_THREADS][16];
    int32_t              best_i[TRIPI_V4_MAX_THREADS][16];
} TriPiV4HeadBatchCtx;

static inline void v4_head_batch_argmax_task(int tid, int nt, void *p) {
    TriPiV4HeadBatchCtx *c = (TriPiV4HeadBatchCtx *)p;
    const int is_packed = v4_fmt_is_packed4(c->fmt);
    const int r_end = c->r_start + c->r_count;
    int g0 = c->r_start, g1 = r_end;
    if (is_packed) {
        g0 = c->r_start & ~3;
        g1 = (r_end + 3) & ~3;
        int n_cap = c->vocab & ~3;
        if (g1 > n_cap) g1 = n_cap;
    }
    const int span = (g1 > g0) ? (g1 - g0) : 0;
    int lo_rel, hi_rel;
    tripi_v4_split_range_nt(c->rt, tid, nt, span, 4, &lo_rel, &hi_rel);
    if (tid == nt - 1) hi_rel = span;
    const int lo = g0 + lo_rel, hi = g0 + hi_rel;
    const int M_tok = c->M_tok;
    float bv[16];
    int32_t bi[16];
    for (int m = 0; m < M_tok; m++) { bv[m] = -1e30f; bi[m] = c->r_start; }
    if (lo < hi) {
        float chunk[16 * 64];
        const size_t q_bytes = is_packed ? v4_packed4_quad_bytes(c->fmt, c->K) : 0;
        const size_t rb = is_packed ? 0 : tripi_ggml_row_bytes(c->fmt, c->K);
        for (int r = lo; r < hi; r += 64) {
            int r2 = (r + 64 < hi) ? (r + 64) : hi;
            int nr = r2 - r;
            const uint8_t *wp = is_packed ? (c->w + (size_t)(r / 4) * q_bytes) : (c->w + (size_t)r * rb);
            v4_matmul_rows(c->abuf, wp, c->fmt, nr, c->K, M_tok, chunk, nr, 0, nr);
            int i0 = (r < c->r_start) ? (c->r_start - r) : 0;
            int i1 = (r2 > r_end) ? (r_end - r) : nr;
            for (int m = 0; m < M_tok; m++) {
                const float *cm = chunk + (size_t)m * (size_t)nr;
                for (int i = i0; i < i1; i++) {
                    if (cm[i] > bv[m]) { bv[m] = cm[i]; bi[m] = r + i; }
                }
            }
        }
    }
    for (int m = 0; m < M_tok; m++) {
        c->best_v[tid][m] = bv[m];
        c->best_i[tid][m] = bi[m];
    }
}

static inline void v4_run_head_batch_argmax_slice(
    TriPiRuntime *rt, TriPiV4ActBuf *abuf,
    const uint8_t *w, int fmt, int vocab, int K,
    const float *h_all, int M_tok,
    int r0, int r1, float *out_vals, int32_t *out_ids
) {
    if (r0 < 0) r0 = 0;
    if (r1 > vocab) r1 = vocab;
    if (r0 >= r1) {
        for (int m = 0; m < M_tok; m++) {
            if (out_vals) out_vals[m] = -1e30f;
            if (out_ids)  out_ids[m] = -1;
        }
        return;
    }
    const int tile_max = (fmt == TRIPI_V4_FMT_Q4_G32) ? 4 :
                         ((fmt == TRIPI_GGML_Q4_K || fmt == TRIPI_GGML_Q5_K || v4_fmt_uses_m16_q8k_smmla(fmt, K)) ? 16 : 8);
    int done = 0;
    while (done < M_tok) {
        int mc = (M_tok - done < tile_max) ? (M_tok - done) : tile_max;
        if (mc == 1) {
            float bv = -1e30f;
            int32_t bi = v4_run_head_slice(rt, abuf, w, fmt, vocab, K, h_all + (size_t)done * (size_t)K, r0, r1, &bv, NULL);
            if (out_vals) out_vals[done] = bv;
            if (out_ids)  out_ids[done]  = bi;
        } else {
            v4_quant_act_for_fmt(rt, abuf, h_all + (size_t)done * (size_t)K, mc, K, fmt);
            TriPiV4HeadBatchCtx c;
            c.rt = rt; c.abuf = abuf; c.w = w; c.fmt = fmt; c.vocab = vocab;
            c.r_start = r0; c.r_count = r1 - r0; c.K = K; c.M_tok = mc;
            const int n_thr = tripi_v4_parallel_nt(rt, v4_head_batch_argmax_task, &c);
            for (int m = 0; m < mc; m++) {
                float bv = -1e30f;
                int32_t bi = r0;
                for (int t = 0; t < n_thr; t++) {
                    if (c.best_v[t][m] > bv) { bv = c.best_v[t][m]; bi = c.best_i[t][m]; }
                }
                if (out_vals) out_vals[done + m] = bv;
                if (out_ids)  out_ids[done + m]  = bi;
            }
        }
        done += mc;
    }
}

static inline void v4_run_head_batch_argmax(
    TriPiRuntime *rt, TriPiV4ActBuf *abuf,
    const uint8_t *w, int fmt, int vocab, int K,
    const float *h_all, int M_tok, int32_t *out_argmax
) {
    v4_run_head_batch_argmax_slice(rt, abuf, w, fmt, vocab, K, h_all, M_tok, 0, vocab, NULL, out_argmax);
}

typedef struct {
    const TriPiRuntime  *rt;
    const TriPiV4ActBuf *abuf;
    const uint8_t       *w;
    int                  fmt, vocab, K, M_tok;
    uint16_t            *out_f16;
} TriPiV4HeadBatchLogitsCtx;

static inline void v4_head_batch_logits_f16_task(int tid, int nt, void *p) {
    TriPiV4HeadBatchLogitsCtx *c = (TriPiV4HeadBatchLogitsCtx *)p;
    int lo, hi;
    tripi_v4_split_range_nt(c->rt, tid, nt, c->vocab, 4, &lo, &hi);
    if (tid == nt - 1) hi = c->vocab;
    if (lo >= hi) return;
    const int M_tok = c->M_tok, V = c->vocab;
    const int is_packed = v4_fmt_is_packed4(c->fmt);
    const size_t q_bytes = is_packed ? v4_packed4_quad_bytes(c->fmt, c->K) : 0;
    const size_t rb = is_packed ? 0 : tripi_ggml_row_bytes(c->fmt, c->K);
    float chunk[16 * 64];
    for (int r = lo; r < hi; r += 64) {
        int r2 = (r + 64 < hi) ? (r + 64) : hi;
        int nr = r2 - r;
        const uint8_t *wp = is_packed ? (c->w + (size_t)(r / 4) * q_bytes) : (c->w + (size_t)r * rb);
        v4_matmul_rows(c->abuf, wp, c->fmt, nr, c->K, M_tok, chunk, nr, 0, nr);
        for (int m = 0; m < M_tok; m++) {
            v4_f32_to_f16_vec(chunk + (size_t)m * (size_t)nr, c->out_f16 + (size_t)m * (size_t)V + r, nr);
        }
    }
}

static inline void v4_run_head_batch_logits_f16(
    TriPiRuntime *rt, TriPiV4ActBuf *abuf,
    const uint8_t *w, int fmt, int vocab, int K,
    const float *h_all, int M_tok, uint16_t *out_logits_f16
) {
    const int tile_max = (fmt == TRIPI_V4_FMT_Q4_G32) ? 4 :
                         ((fmt == TRIPI_GGML_Q4_K || fmt == TRIPI_GGML_Q5_K || v4_fmt_uses_m16_q8k_smmla(fmt, K)) ? 16 : 8);
    int done = 0;
    while (done < M_tok) {
        int mc = (M_tok - done < tile_max) ? (M_tok - done) : tile_max;
        v4_quant_act_for_fmt(rt, abuf, h_all + (size_t)done * (size_t)K, mc, K, fmt);
        TriPiV4HeadBatchLogitsCtx c = { rt, abuf, w, fmt, vocab, K, mc, out_logits_f16 + (size_t)done * (size_t)vocab };
        tripi_v4_parallel(rt, v4_head_batch_logits_f16_task, &c);
        done += mc;
    }
}

typedef struct {
    const TriPiRuntime  *rt;
    const TriPiV4ActBuf *abuf;
    const uint8_t       *w;
    int                  fmt, vocab, K, M_tok, topk, mask_id;
    float                top_v[TRIPI_V4_MAX_THREADS][16][TRIPI_V4_TOPK_MAX];
    int32_t              top_i[TRIPI_V4_MAX_THREADS][16][TRIPI_V4_TOPK_MAX];
    double               lse_max[TRIPI_V4_MAX_THREADS][16];
    double               lse_sum[TRIPI_V4_MAX_THREADS][16];
} TriPiV4HeadBatchTopkCtx;

static inline void v4_topk_insert_desc(float *tv, int32_t *ti, int topk, float val, int32_t id) {
    if (val < tv[topk - 1]) return;
    if (val == tv[topk - 1] && ti[topk - 1] >= 0 && id >= ti[topk - 1]) return;
    int p = topk - 1;
    while (p > 0) {
        if (val > tv[p - 1] || (val == tv[p - 1] && (ti[p - 1] < 0 || id < ti[p - 1]))) {
            tv[p] = tv[p - 1];
            ti[p] = ti[p - 1];
            p--;
        } else {
            break;
        }
    }
    tv[p] = val;
    ti[p] = id;
}

static inline void v4_head_batch_topk_task(int tid, int nt, void *p) {
    TriPiV4HeadBatchTopkCtx *c = (TriPiV4HeadBatchTopkCtx *)p;
    int lo, hi;
    tripi_v4_split_range_nt(c->rt, tid, nt, c->vocab, 4, &lo, &hi);
    if (tid == nt - 1) hi = c->vocab;
    const int M_tok = c->M_tok, topk = c->topk, mask_id = c->mask_id;
    float tv[16][TRIPI_V4_TOPK_MAX];
    int32_t ti[16][TRIPI_V4_TOPK_MAX];
    double lmax[16], lsum[16];
    for (int m = 0; m < M_tok; m++) {
        lmax[m] = -1e30;
        lsum[m] = 0.0;
        for (int k = 0; k < topk; k++) { tv[m][k] = -1e30f; ti[m][k] = -1; }
    }
    if (lo < hi) {
        float chunk[16 * 64] __attribute__((aligned(64)));
        const int is_packed = v4_fmt_is_packed4(c->fmt);
        const size_t q_bytes = is_packed ? v4_packed4_quad_bytes(c->fmt, c->K) : 0;
        const size_t rb = is_packed ? 0 : tripi_ggml_row_bytes(c->fmt, c->K);
        for (int r = lo; r < hi; r += 64) {
            int r2 = (r + 64 < hi) ? (r + 64) : hi;
            int nr = r2 - r;
            const uint8_t *wp = is_packed ? (c->w + (size_t)(r / 4) * q_bytes) : (c->w + (size_t)r * rb);
            v4_matmul_rows(c->abuf, wp, c->fmt, nr, c->K, M_tok, chunk, nr, 0, nr);
            for (int m = 0; m < M_tok; m++) {
                float *cm = chunk + (size_t)m * (size_t)nr;
                if (mask_id >= r && mask_id < r2) cm[mask_id - r] = -1e30f;
                float cmax = -1e30f;
                for (int i = 0; i < nr; i++) if (cm[i] > cmax) cmax = cm[i];
                if (cmax > -1e29f) {
                    if ((double)cmax > lmax[m]) {
                        if (lsum[m] > 0.0) lsum[m] *= exp(lmax[m] - (double)cmax);
                        lmax[m] = (double)cmax;
                    }
                    double csum = 0.0;
                    int j = 0;
#if defined(__aarch64__)
                    float32x4_t vzero = vdupq_n_f32(0.0f);
                    float32x4_t vneg_lim = vdupq_n_f32(-1e29f);
                    float32x4_t vmx = vdupq_n_f32((float)lmax[m]);
                    float32x4_t vsum = vzero;
                    for (; j + 4 <= nr; j += 4) {
                        float32x4_t vv = vld1q_f32(cm + j);
                        uint32x4_t vm = vcgtq_f32(vv, vneg_lim);
                        vsum = vaddq_f32(vsum, vbslq_f32(vm, tripi_fast_exp_f32x4(vsubq_f32(vv, vmx)), vzero));
                    }
                    csum = (double)vaddvq_f32(vsum);
#endif
                    for (; j < nr; j++) {
                        if (cm[j] > -1e29f) csum += exp((double)cm[j] - lmax[m]);
                    }
                    lsum[m] += csum;
                    if (cmax >= tv[m][topk - 1]) {
                        for (int j2 = 0; j2 < nr; j2++) {
                            if (cm[j2] > -1e29f && cm[j2] >= tv[m][topk - 1]) {
                                v4_topk_insert_desc(tv[m], ti[m], topk, cm[j2], r + j2);
                            }
                        }
                    }
                }
            }
        }
    }
    for (int m = 0; m < M_tok; m++) {
        c->lse_max[tid][m] = lmax[m];
        c->lse_sum[tid][m] = lsum[m];
        for (int k = 0; k < topk; k++) {
            c->top_v[tid][m][k] = tv[m][k];
            c->top_i[tid][m][k] = ti[m][k];
        }
    }
}

static inline void v4_run_head_batch_topk(
    TriPiRuntime *rt, TriPiV4ActBuf *abuf,
    const uint8_t *w, int fmt, int vocab, int K,
    const float *h_all, int M_tok, int topk, int mask_id,
    int32_t *out_ids, float *out_logp, float *out_lse_opt
) {
    if (M_tok <= 0 || topk <= 0) return;
    if (topk > TRIPI_V4_TOPK_MAX) topk = TRIPI_V4_TOPK_MAX;
    if (topk > vocab) topk = vocab;
    const int tile_max = (fmt == TRIPI_V4_FMT_Q4_G32) ? 4 :
                         ((fmt == TRIPI_GGML_Q4_K || fmt == TRIPI_GGML_Q5_K || v4_fmt_uses_m16_q8k_smmla(fmt, K)) ? 16 : 8);
    int done = 0;
    while (done < M_tok) {
        int mc = (M_tok - done < tile_max) ? (M_tok - done) : tile_max;
        v4_quant_act_for_fmt(rt, abuf, h_all + (size_t)done * (size_t)K, mc, K, fmt);
        TriPiV4HeadBatchTopkCtx c;
        c.rt = rt; c.abuf = abuf; c.w = w; c.fmt = fmt; c.vocab = vocab;
        c.K = K; c.M_tok = mc; c.topk = topk; c.mask_id = mask_id;
        const int n_thr = tripi_v4_parallel_nt(rt, v4_head_batch_topk_task, &c);
        for (int m = 0; m < mc; m++) {
            double gmax = -1e30;
            for (int t = 0; t < n_thr; t++) {
                if (c.lse_sum[t][m] > 0.0 && c.lse_max[t][m] > gmax) gmax = c.lse_max[t][m];
            }
            double gsum = 0.0;
            for (int t = 0; t < n_thr; t++) {
                if (c.lse_sum[t][m] > 0.0) gsum += c.lse_sum[t][m] * exp(c.lse_max[t][m] - gmax);
            }
            double lse = (gsum > 0.0) ? (gmax + log(gsum)) : 0.0;
            if (out_lse_opt) out_lse_opt[done + m] = (float)lse;
            float gv[TRIPI_V4_TOPK_MAX];
            int32_t gi[TRIPI_V4_TOPK_MAX];
            for (int k = 0; k < topk; k++) { gv[k] = -1e30f; gi[k] = -1; }
            for (int t = 0; t < n_thr; t++) {
                for (int k = 0; k < topk; k++) {
                    if (c.top_i[t][m][k] >= 0) {
                        v4_topk_insert_desc(gv, gi, topk, c.top_v[t][m][k], c.top_i[t][m][k]);
                    }
                }
            }
            int32_t *oi = out_ids  + (size_t)(done + m) * (size_t)topk;
            float   *op = out_logp + (size_t)(done + m) * (size_t)topk;
            for (int k = 0; k < topk; k++) {
                oi[k] = gi[k];
                op[k] = (gi[k] >= 0) ? (float)((double)gv[k] - lse) : -1e30f;
            }
        }
        done += mc;
    }
}

/* ============================================================================
 * 10. Shared Gated DeltaNet Conv1D+SiLU & Dot Helpers (used by MoE & Qwen4)
 * ============================================================================ */

typedef struct {
    const float *conv_w;     /* [4, C] */
    float       *conv_state; /* [3, C] */
    float       *qkv;        /* [n, C] in-place */
    int          n, C;
} TriPiV4GdnConvCtx;

static inline void v4_gdn_conv_silu_task(int tid, int nt, void *p) {
    TriPiV4GdnConvCtx *c = (TriPiV4GdnConvCtx *)p;
    const int C = c->C, n = c->n;
    const int nq = C / 4;
    const int d0 = ((nq * tid) / nt) * 4;
    const int d1 = ((nq * (tid + 1)) / nt) * 4;
    if (d0 >= d1) return;
    const float *w0 = c->conv_w;
    const float *w1 = c->conv_w + C;
    const float *w2 = c->conv_w + 2 * C;
    const float *w3 = c->conv_w + 3 * C;
    float *st0 = c->conv_state;
    float *st1 = c->conv_state + C;
    float *st2 = c->conv_state + 2 * C;
    if (n <= 1) {
        if (n <= 0) return;
        float *xt = c->qkv;
#if defined(__aarch64__)
        for (int d = d0; d < d1; d += 4) {
            float32x4_t u0 = vld1q_f32(st0 + d);
            float32x4_t u1 = vld1q_f32(st1 + d);
            float32x4_t u2 = vld1q_f32(st2 + d);
            float32x4_t u3 = vld1q_f32(xt + d);
            float32x4_t y = vfmaq_f32(
                vfmaq_f32(
                    vfmaq_f32(vmulq_f32(u0, vld1q_f32(w0 + d)), u1, vld1q_f32(w1 + d)),
                    u2, vld1q_f32(w2 + d)),
                u3, vld1q_f32(w3 + d));
            vst1q_f32(st0 + d, u1);
            vst1q_f32(st1 + d, u2);
            vst1q_f32(st2 + d, u3);
            vst1q_f32(xt + d, tripi_silu_f32x4(y));
        }
#else
        for (int d = d0; d < d1; d++) {
            float u0 = st0[d], u1 = st1[d], u2 = st2[d], u3 = xt[d];
            float y = u0 * w0[d] + u1 * w1[d] + u2 * w2[d] + u3 * w3[d];
            st0[d] = u1; st1[d] = u2; st2[d] = u3;
            xt[d] = tripi_silu_f32(y);
        }
#endif
        return;
    }
    /* Register-ring channel-blocked temporal loop: holds conv history u0/u1/u2 and
     * conv weights w0..w3 in registers across each 64-token block, eliminating ~98%
     * of conv_state loads/stores while keeping 64B cache lines hot across 16-float strips. */
    for (int t0 = 0; t0 < n; t0 += 64) {
        const int t1 = (t0 + 64 < n) ? (t0 + 64) : n;
#if defined(__aarch64__)
        int d = d0;
        for (; d + 8 <= d1; d += 8) {
            float32x4_t vw0a = vld1q_f32(w0 + d),     vw0b = vld1q_f32(w0 + d + 4);
            float32x4_t vw1a = vld1q_f32(w1 + d),     vw1b = vld1q_f32(w1 + d + 4);
            float32x4_t vw2a = vld1q_f32(w2 + d),     vw2b = vld1q_f32(w2 + d + 4);
            float32x4_t vw3a = vld1q_f32(w3 + d),     vw3b = vld1q_f32(w3 + d + 4);
            float32x4_t u0a  = vld1q_f32(st0 + d),    u0b  = vld1q_f32(st0 + d + 4);
            float32x4_t u1a  = vld1q_f32(st1 + d),    u1b  = vld1q_f32(st1 + d + 4);
            float32x4_t u2a  = vld1q_f32(st2 + d),    u2b  = vld1q_f32(st2 + d + 4);
            for (int t = t0; t < t1; t++) {
                float *xd = c->qkv + (size_t)t * (size_t)C + d;
                float32x4_t u3a = vld1q_f32(xd);
                float32x4_t u3b = vld1q_f32(xd + 4);
                float32x4_t ya = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(u0a, vw0a), u1a, vw1a), u2a, vw2a), u3a, vw3a);
                float32x4_t yb = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(u0b, vw0b), u1b, vw1b), u2b, vw2b), u3b, vw3b);
                u0a = u1a; u1a = u2a; u2a = u3a;
                u0b = u1b; u1b = u2b; u2b = u3b;
                vst1q_f32(xd,     tripi_silu_f32x4(ya));
                vst1q_f32(xd + 4, tripi_silu_f32x4(yb));
            }
            vst1q_f32(st0 + d,     u0a); vst1q_f32(st0 + d + 4, u0b);
            vst1q_f32(st1 + d,     u1a); vst1q_f32(st1 + d + 4, u1b);
            vst1q_f32(st2 + d,     u2a); vst1q_f32(st2 + d + 4, u2b);
        }
        for (; d < d1; d += 4) {
            float32x4_t vw0 = vld1q_f32(w0 + d), vw1 = vld1q_f32(w1 + d);
            float32x4_t vw2 = vld1q_f32(w2 + d), vw3 = vld1q_f32(w3 + d);
            float32x4_t u0  = vld1q_f32(st0 + d);
            float32x4_t u1  = vld1q_f32(st1 + d);
            float32x4_t u2  = vld1q_f32(st2 + d);
            for (int t = t0; t < t1; t++) {
                float *xd = c->qkv + (size_t)t * (size_t)C + d;
                float32x4_t u3 = vld1q_f32(xd);
                float32x4_t y  = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(u0, vw0), u1, vw1), u2, vw2), u3, vw3);
                u0 = u1; u1 = u2; u2 = u3;
                vst1q_f32(xd, tripi_silu_f32x4(y));
            }
            vst1q_f32(st0 + d, u0);
            vst1q_f32(st1 + d, u1);
            vst1q_f32(st2 + d, u2);
        }
#else
        for (int d = d0; d < d1; d++) {
            const float cw0 = w0[d], cw1 = w1[d], cw2 = w2[d], cw3 = w3[d];
            float u0 = st0[d], u1 = st1[d], u2 = st2[d];
            for (int t = t0; t < t1; t++) {
                float *xd = c->qkv + (size_t)t * (size_t)C + d;
                float u3 = *xd;
                float y  = u0 * cw0 + u1 * cw1 + u2 * cw2 + u3 * cw3;
                u0 = u1; u1 = u2; u2 = u3;
                *xd = tripi_silu_f32(y);
            }
            st0[d] = u0; st1[d] = u1; st2[d] = u2;
        }
#endif
    }
}

typedef struct {
    const float   *conv_w;
    const float   *conv_state;
    float         *qkv;
    const int32_t *parents;
    int            n, C;
} TriPiV4GdnTreeConvCtx;

static inline void v4_gdn_tree_conv_silu_task(int tid, int nt, void *p) {
    const TriPiV4GdnTreeConvCtx *c = (const TriPiV4GdnTreeConvCtx *)p;
    const int C = c->C, n = c->n;
    const int nq = C / 4;
    const int d0 = ((nq * tid) / nt) * 4;
    const int d1 = ((nq * (tid + 1)) / nt) * 4;
    if (d0 >= d1) return;
    const float *w0 = c->conv_w;
    const float *w1 = c->conv_w + C;
    const float *w2 = c->conv_w + 2 * C;
    const float *w3 = c->conv_w + 3 * C;
    for (int t = n - 1; t >= 0; t--) {
        const float *tap[4];
        int cur = t;
        int pref_idx = 2;
        tap[3] = c->qkv + (size_t)t * (size_t)C;
        for (int k = 2; k >= 0; k--) {
            if (cur >= 0) {
                cur = c->parents[cur];
                if (cur >= 0) tap[k] = c->qkv + (size_t)cur * (size_t)C;
                else { tap[k] = c->conv_state + (size_t)pref_idx * (size_t)C; pref_idx--; }
            } else {
                tap[k] = c->conv_state + (size_t)pref_idx * (size_t)C; pref_idx--;
            }
        }
        const float *t0 = tap[0], *t1 = tap[1], *t2 = tap[2], *t3 = tap[3];
        float *dst = c->qkv + (size_t)t * (size_t)C;
#if defined(__aarch64__)
        for (int d = d0; d < d1; d += 4) {
            float32x4_t y = vfmaq_f32(
                vfmaq_f32(
                    vfmaq_f32(vmulq_f32(vld1q_f32(t0 + d), vld1q_f32(w0 + d)),
                              vld1q_f32(t1 + d), vld1q_f32(w1 + d)),
                    vld1q_f32(t2 + d), vld1q_f32(w2 + d)),
                vld1q_f32(t3 + d), vld1q_f32(w3 + d));
            vst1q_f32(dst + d, tripi_silu_f32x4(y));
        }
#else
        for (int d = d0; d < d1; d++) {
            float y = t0[d] * w0[d] + t1[d] * w1[d] + t2[d] * w2[d] + t3[d] * w3[d];
            dst[d] = tripi_silu_f32(y);
        }
#endif
    }
}

static inline float v4_gdn_kq(const float *k, const float *q, int DK) {
#if defined(__aarch64__)
    float32x4_t vkq0 = vdupq_n_f32(0.0f), vkq1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= DK; i += 8) {
        vkq0 = vfmaq_f32(vkq0, vld1q_f32(k + i),     vld1q_f32(q + i));
        vkq1 = vfmaq_f32(vkq1, vld1q_f32(k + i + 4), vld1q_f32(q + i + 4));
    }
    float s = vaddvq_f32(vaddq_f32(vkq0, vkq1));
    for (; i < DK; i++) s += k[i] * q[i];
    return s;
#else
    float s = 0.0f;
    for (int i = 0; i < DK; i++) s += k[i] * q[i];
    return s;
#endif
}

static inline void v4_gdn_gate_range(float *out, const float *z, int count) {
    int j = 0;
#if defined(__aarch64__)
    for (; j + 4 <= count; j += 4) {
        float32x4_t vz = vld1q_f32(z + j);
        vst1q_f32(out + j, vmulq_f32(vld1q_f32(out + j), tripi_silu_f32x4(vz)));
    }
#endif
    for (; j < count; j++) out[j] *= tripi_silu_f32(z[j]);
}

/* Chunked WY / UT matrix-form GDN prefill block size & cross-TU internal helper
 * (defined in tripi_v4_gdn.c, shared with tripi_v4_qwen4.c inside libtripi_v4). */
#define TRIPI_V4_GDN_WY_B 32

static inline size_t v4_gdn_wy_scratch_floats(int DK, int DV) {
    return (size_t)(2 * TRIPI_V4_GDN_WY_B) * ((size_t)DK + (size_t)DV);
}

/* gate_mode: 0 = no gate (deferred), 1 = SiLU gate (Qwen3.5/SmolSwarm), 2 = Sigmoid gate (Qwen4).
 * Returns 1 if WY ran all n tokens, 0 if caller should fall back to sequential recurrence. */
int v4_gdn_wy_run_head(
    int hv, int hk, int off, int n, int NK, int NV, int DK, int DV, int C,
    float a_val, float dt_b, const float *ssm_norm, float eps, int gate_mode,
    const float *S_in0, float *S_out,
    const float *qkv, const float *z_all, const float *alpha, const float *beta,
    const float *kq_all, float *out_all,
    float *scratch
);

#endif /* TRIPI_V4_KERNELS_H */
