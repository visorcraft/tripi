// TriPi Hadamard-Rotated Quantized KV Cache (HAD3, HAD4, K8V4_HAD) & Exact BF16 Sink + Recent Ring
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "tripi_kv_hadamard.h"
#include "tripi_anon_kv.h"

#include <limits.h>
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

// ---------------------------------------------------------------------------
// Constants: Exact N(0,1) 3-bit Gaussian Lloyd-Max centroids & boundaries
// ---------------------------------------------------------------------------

static const float TRIPI_HAD3_CENTROIDS[8] = {
    -2.1519927f, -1.3439092f, -0.7560052f, -0.2450942f,
    +0.2450942f, +0.7560052f, +1.3439092f, +2.1519927f
};

static const float TRIPI_HAD3_BOUNDS[7] = {
    -1.7479510f, -1.0499572f, -0.5005497f, 0.0f,
    +0.5005497f, +1.0499572f, +1.7479510f
};

#define TRIPI_KV_STACK_DIM_MAX 1024
#define TRIPI_KV_HAD_SIGN_SEED 0x5452495049484144ULL /* "TRIPIHAD" */
#define TRIPI_KV_HAD_SIGN_TBL  512

// Deterministic splitmix64(TRIPI_KV_HAD_SIGN_SEED + i) >> 63 sign-bit XOR masks (0 or 0x80000000).
// Verified incoherence across D in {32, 64, 128, 256, 512}: max |(H S w_k)_i| <= 2.83 (vs sqrt(D)).
static const uint32_t TRIPI_KV_HAD_SIGN_MASKS[TRIPI_KV_HAD_SIGN_TBL] __attribute__((aligned(16))) = {
    0x80000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u,
    0x80000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u,
    0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x00000000u,
    0x00000000u, 0x80000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x80000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x00000000u, 0x00000000u,
    0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x80000000u, 0x80000000u,
    0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x00000000u, 0x80000000u, 0x00000000u,
    0x80000000u, 0x80000000u, 0x00000000u, 0x00000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x00000000u,
    0x80000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u,
    0x80000000u, 0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x00000000u,
    0x80000000u, 0x00000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u,
    0x80000000u, 0x00000000u, 0x00000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x80000000u,
    0x80000000u, 0x80000000u, 0x00000000u, 0x00000000u, 0x80000000u, 0x00000000u, 0x00000000u, 0x80000000u,
    0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x00000000u, 0x00000000u,
    0x80000000u, 0x00000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u,
    0x80000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x80000000u,
    0x80000000u, 0x00000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x00000000u, 0x00000000u, 0x80000000u,
    0x80000000u, 0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x00000000u,
    0x80000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x80000000u,
    0x80000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x00000000u,
    0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u,
    0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x80000000u, 0x00000000u, 0x00000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u,
    0x00000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x80000000u,
    0x80000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x00000000u, 0x80000000u,
    0x00000000u, 0x00000000u, 0x80000000u, 0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u, 0x80000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u,
    0x80000000u, 0x00000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x00000000u, 0x80000000u,
    0x80000000u, 0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x80000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u,
    0x00000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u,
    0x00000000u, 0x80000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x80000000u, 0x80000000u, 0x00000000u, 0x00000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x00000000u,
    0x80000000u, 0x00000000u, 0x00000000u, 0x80000000u, 0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u,
    0x80000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x80000000u,
    0x00000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x00000000u, 0x80000000u, 0x00000000u,
    0x00000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u,
    0x00000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x80000000u, 0x00000000u,
    0x00000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x00000000u, 0x00000000u, 0x80000000u, 0x00000000u,
    0x80000000u, 0x00000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u,
    0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x80000000u,
    0x00000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x80000000u,
    0x80000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x80000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u,
    0x80000000u, 0x00000000u, 0x00000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x00000000u, 0x80000000u,
    0x80000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x00000000u, 0x80000000u, 0x00000000u, 0x00000000u,
    0x80000000u, 0x80000000u, 0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x00000000u,
    0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u,
    0x80000000u, 0x00000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u,
    0x80000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u,
    0x00000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x80000000u,
    0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x80000000u, 0x80000000u,
    0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x80000000u, 0x00000000u, 0x80000000u, 0x00000000u, 0x00000000u
};

static inline uint32_t kv_had_sign_mask_at(uint32_t idx) {
    if (idx < (uint32_t)TRIPI_KV_HAD_SIGN_TBL) {
        return TRIPI_KV_HAD_SIGN_MASKS[idx];
    }
    uint64_t x = TRIPI_KV_HAD_SIGN_SEED + (uint64_t)idx;
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    return (x >> 63) ? 0x80000000u : 0x00000000u;
}

// ---------------------------------------------------------------------------
// Portable IEEE-754 FP16 & BF16 conversions (round-to-nearest-even)
// ---------------------------------------------------------------------------

static inline uint16_t kv_fp32_to_fp16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    uint32_t exp  = (u >> 23) & 0xFFu;
    uint32_t mant = u & 0x007FFFFFu;

    if (exp == 0xFFu) {
        if (mant != 0u) return (uint16_t)(sign | 0x7E00u | (mant >> 13));
        return (uint16_t)(sign | 0x7C00u);
    }
    int32_t unbiased = (int32_t)exp - 127;
    if (unbiased > 15) {
        return (uint16_t)(sign | 0x7C00u);
    }
    if (unbiased < -25) {
        return (uint16_t)sign;
    }
    if (unbiased == -25) {
        /* Halfway between 0 and min FP16 subnormal (2^-24) is 2^-25 (mant == 0):
         * ties round to even (0); any mant > 0 is strictly above halfway -> 0x0001. */
        return (mant != 0u) ? (uint16_t)(sign | 0x0001u) : (uint16_t)sign;
    }
    if (unbiased < -14) {
        uint32_t sig = mant | 0x00800000u;
        int shift = -14 - unbiased + 13; // [14..24]
        uint32_t round_bit = 1u << (shift - 1);
        uint32_t h_mant = sig >> shift;
        uint32_t rem = sig & ((1u << shift) - 1u);
        if (rem > round_bit || (rem == round_bit && (h_mant & 1u))) {
            h_mant++;
        }
        return (uint16_t)(sign | h_mant);
    }
    uint32_t h_exp = (uint32_t)(unbiased + 15);
    uint32_t h_mant = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
        h_mant++;
        if (h_mant == 0x0400u) {
            h_mant = 0u;
            h_exp++;
            if (h_exp >= 31u) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | (h_exp << 10) | h_mant);
}

static inline float kv_fp16_to_fp32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            int32_t e = 127 - 14;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                e--;
            }
            u = sign | ((uint32_t)e << 23) | ((mant & 0x03FFu) << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t kv_fp32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        // NaN: quieten
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u + bias) >> 16);
}

static inline float kv_bf16_to_fp32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline int kv_is_pow2_u32(uint32_t x) {
    return x != 0u && (x & (x - 1u)) == 0u;
}

static inline int kv_fmt_is_rotated(TriPiKvFormat fmt) {
    return (fmt == TRIPI_KV_HAD3 || fmt == TRIPI_KV_HAD4);
}

// ---------------------------------------------------------------------------
// Deterministic +/-1 Sign Flip & Randomized Hadamard Rotations
// ---------------------------------------------------------------------------

int tripi_kv_had_sign_flip_inplace(float *x, int D) {
    if (!x || D <= 0) return -1;
    int n_tbl = (D < TRIPI_KV_HAD_SIGN_TBL) ? D : TRIPI_KV_HAD_SIGN_TBL;
    int i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
    for (; i + 4 <= n_tbl; i += 4) {
        uint32x4_t v = vreinterpretq_u32_f32(vld1q_f32(x + i));
        uint32x4_t m = vld1q_u32(TRIPI_KV_HAD_SIGN_MASKS + i);
        vst1q_f32(x + i, vreinterpretq_f32_u32(veorq_u32(v, m)));
    }
#endif
    for (; i < n_tbl; i++) {
        uint32_t u;
        memcpy(&u, &x[i], sizeof(u));
        u ^= TRIPI_KV_HAD_SIGN_MASKS[i];
        memcpy(&x[i], &u, sizeof(u));
    }
    for (; i < D; i++) {
        uint32_t u;
        memcpy(&u, &x[i], sizeof(u));
        u ^= kv_had_sign_mask_at((uint32_t)i);
        memcpy(&x[i], &u, sizeof(u));
    }
    return 0;
}

int tripi_kv_had_rot_fwd(float *x, int D) {
    if (!x || D <= 0 || (D & (D - 1)) != 0) return -1;
    tripi_kv_had_sign_flip_inplace(x, D);
    return tripi_fwht_inplace(x, D);
}

int tripi_kv_had_rot_inv(float *x, int D) {
    if (!x || D <= 0 || (D & (D - 1)) != 0) return -1;
    int rc = tripi_fwht_inplace(x, D);
    if (rc != 0) return rc;
    return tripi_kv_had_sign_flip_inplace(x, D);
}

// ---------------------------------------------------------------------------
// Normalized Orthogonal Fast Walsh-Hadamard Transform (tripi_fwht_inplace)
// ---------------------------------------------------------------------------

int tripi_fwht_inplace(float *x, int D) {
    if (!x || D <= 0 || (D & (D - 1)) != 0) return -1;
    if (D == 1) return 0;

#if defined(__ARM_NEON) || defined(__aarch64__)
    // Stage h = 1 (adjacent pairs)
    if (D >= 8) {
        for (int i = 0; i < D; i += 8) {
            float32x4_t v0 = vld1q_f32(x + i);
            float32x4_t v1 = vld1q_f32(x + i + 4);
            float32x4_t ev = vuzp1q_f32(v0, v1);
            float32x4_t od = vuzp2q_f32(v0, v1);
            float32x4_t s  = vaddq_f32(ev, od);
            float32x4_t d  = vsubq_f32(ev, od);
            vst1q_f32(x + i,     vzip1q_f32(s, d));
            vst1q_f32(x + i + 4, vzip2q_f32(s, d));
        }
    } else {
        for (int i = 0; i < D; i += 2) {
            float u = x[i];
            float v = x[i + 1];
            x[i]     = u + v;
            x[i + 1] = u - v;
        }
    }

    // Stage h = 2 (stride-2 pairs)
    if (D >= 8) {
        for (int i = 0; i < D; i += 8) {
            float32x4_t v0 = vld1q_f32(x + i);
            float32x4_t v1 = vld1q_f32(x + i + 4);
            float32x4_t a0 = vcombine_f32(vget_low_f32(v0), vget_low_f32(v1));
            float32x4_t a1 = vcombine_f32(vget_high_f32(v0), vget_high_f32(v1));
            float32x4_t s  = vaddq_f32(a0, a1);
            float32x4_t d  = vsubq_f32(a0, a1);
            vst1q_f32(x + i,     vcombine_f32(vget_low_f32(s), vget_low_f32(d)));
            vst1q_f32(x + i + 4, vcombine_f32(vget_high_f32(s), vget_high_f32(d)));
        }
    } else if (D >= 4) {
        for (int i = 0; i < D; i += 4) {
            float u0 = x[i + 0], v0 = x[i + 2];
            float u1 = x[i + 1], v1 = x[i + 3];
            x[i + 0] = u0 + v0; x[i + 2] = u0 - v0;
            x[i + 1] = u1 + v1; x[i + 3] = u1 - v1;
        }
    }

    // Stages h >= 4 (4-wide NEON butterflies)
    for (int h = 4; h < D; h <<= 1) {
        for (int i = 0; i < D; i += (h << 1)) {
            for (int j = 0; j < h; j += 4) {
                float32x4_t u = vld1q_f32(x + i + j);
                float32x4_t v = vld1q_f32(x + i + j + h);
                vst1q_f32(x + i + j,     vaddq_f32(u, v));
                vst1q_f32(x + i + j + h, vsubq_f32(u, v));
            }
        }
    }

    // Normalize by 1 / sqrt(D)
    const float inv_sqrt_d = 1.0f / sqrtf((float)D);
    if (D >= 4) {
        float32x4_t vs = vdupq_n_f32(inv_sqrt_d);
        for (int i = 0; i < D; i += 4) {
            vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vs));
        }
    } else {
        for (int i = 0; i < D; i++) {
            x[i] *= inv_sqrt_d;
        }
    }
#else
    for (int h = 1; h < D; h <<= 1) {
        for (int i = 0; i < D; i += (h << 1)) {
            for (int j = 0; j < h; j++) {
                float u = x[i + j];
                float v = x[i + j + h];
                x[i + j]     = u + v;
                x[i + j + h] = u - v;
            }
        }
    }
    const float inv_sqrt_d = 1.0f / sqrtf((float)D);
    for (int i = 0; i < D; i++) {
        x[i] *= inv_sqrt_d;
    }
#endif

    return 0;
}

// ---------------------------------------------------------------------------
// Format metadata & resolution
// ---------------------------------------------------------------------------

size_t tripi_kv_had_head_bytes(uint32_t head_dim, TriPiKvFormat fmt) {
    if (head_dim == 0u) return 0u;
    switch (fmt) {
        case TRIPI_KV_F16:
            return (size_t)head_dim * 2u;
        case TRIPI_KV_Q8_0:
            if ((head_dim % 32u) != 0u) return 0u;
            return (size_t)(head_dim / 32u) * 34u;
        case TRIPI_KV_Q4_0:
            if ((head_dim % 32u) != 0u) return 0u;
            return (size_t)(head_dim / 32u) * 18u;
        case TRIPI_KV_HAD4:
            if (head_dim < 32u || !kv_is_pow2_u32(head_dim)) return 0u;
            return (size_t)(head_dim / 32u) * 18u;
        case TRIPI_KV_HAD3:
            if (head_dim < 32u || !kv_is_pow2_u32(head_dim)) return 0u;
            return 2u + ((size_t)head_dim * 3u + 7u) / 8u;
        case TRIPI_KV_K8V4_HAD:
        default:
            return 0u;
    }
}

int tripi_kv_had_resolve_formats(
    TriPiKvFormat mode, TriPiKvFormat *k_fmt_out, TriPiKvFormat *v_fmt_out
) {
    if (!k_fmt_out || !v_fmt_out) return -1;
    switch (mode) {
        case TRIPI_KV_F16:
        case TRIPI_KV_Q8_0:
        case TRIPI_KV_Q4_0:
        case TRIPI_KV_HAD4:
        case TRIPI_KV_HAD3:
            *k_fmt_out = mode;
            *v_fmt_out = mode;
            return 0;
        case TRIPI_KV_K8V4_HAD:
            *k_fmt_out = TRIPI_KV_Q8_0;
            *v_fmt_out = TRIPI_KV_HAD4;
            return 0;
        default:
            return -1;
    }
}

// ---------------------------------------------------------------------------
// Per-format block quantizers & dequantizers (raw / rotated-domain)
// ---------------------------------------------------------------------------

static void kv_quant_f16_raw(const float *src, int D, void *dst) {
    uint16_t *out = (uint16_t *)dst;
    for (int i = 0; i < D; i++) {
        out[i] = kv_fp32_to_fp16(src[i]);
    }
}

static void kv_dequant_f16_raw(const void *src, int D, float *dst) {
    const uint16_t *in = (const uint16_t *)src;
    for (int i = 0; i < D; i++) {
        dst[i] = kv_fp16_to_fp32(in[i]);
    }
}

static void kv_quant_q8_0_raw(const float *src, int D, void *dst) {
    uint8_t *out = (uint8_t *)dst;
    const int nb = D / 32;
    for (int b = 0; b < nb; b++) {
        const float *x = src + (size_t)b * 32u;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) {
            float ax = fabsf(x[i]);
            if (ax > amax) amax = ax;
        }
        float d = amax / 127.0f;
        uint16_t dh = kv_fp32_to_fp16(d);
        float dq = kv_fp16_to_fp32(dh);
        float id = (dq > 0.0f) ? (1.0f / dq) : 0.0f;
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

static void kv_dequant_q8_0_raw(const void *src, int D, float *dst) {
    const uint8_t *in = (const uint8_t *)src;
    const int nb = D / 32;
    for (int b = 0; b < nb; b++) {
        uint16_t dh;
        memcpy(&dh, in, 2);
        float d = kv_fp16_to_fp32(dh);
        const int8_t *qs = (const int8_t *)(in + 2);
        float *o = dst + (size_t)b * 32u;
        for (int i = 0; i < 32; i++) {
            o[i] = d * (float)qs[i];
        }
        in += 34u;
    }
}

// Exact ggml Q4_0 layout: 2B fp16 scale d + 16B packed nibbles (low = 0..15, high = 16..31, bias -8)
static void kv_quant_q4_0_raw(const float *src, int D, void *dst) {
    uint8_t *out = (uint8_t *)dst;
    const int nb = D / 32;
    for (int b = 0; b < nb; b++) {
        const float *x = src + (size_t)b * 32u;
        float amax = 0.0f;
        float vmax_signed = 0.0f;
        for (int i = 0; i < 32; i++) {
            float ax = fabsf(x[i]);
            if (ax > amax) {
                amax = ax;
                vmax_signed = x[i];
            }
        }
        float d = vmax_signed / -8.0f;
        uint16_t dh = kv_fp32_to_fp16(d);
        float dq = kv_fp16_to_fp32(dh);
        float id = (dq != 0.0f) ? (1.0f / dq) : 0.0f;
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

static inline int kv_had4_round_clamp(float v) {
    if (!isfinite(v)) return 0;
    if (v < -7.0f) return -7;
    if (v >  7.0f) return  7;
    int q = (int)lrintf(v);
    if (q < -7) q = -7;
    else if (q > 7) q = 7;
    return q;
}

// Symmetric Q4_0-compatible quantizer for rotated HAD4 vectors:
// Uses d = amax / 7.0f (clamped to FP16 max 65504.0f) and clamps q in [-7, +7]
// (nibbles [1..15], dequant (nibble - 8) * d), eliminating asymmetric +7 tail
// clipping on zero-mean Hadamard-rotated distributions and matching NEON/scalar
// nonfinite handling identically.
static void kv_quant_had4_rotated(const float *y, int D, void *dst) {
    uint8_t *out = (uint8_t *)dst;
    const int nb = D / 32;
    for (int b = 0; b < nb; b++) {
        const float *x = y + (size_t)b * 32u;
        float amax = 0.0f;
        int has_nonfinite = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
        float32x4_t vmax = vdupq_n_f32(0.0f);
        uint32x4_t vexp_mask = vdupq_n_u32(0x7F800000u);
        uint32x4_t vnonfin = vdupq_n_u32(0u);
        for (int i = 0; i < 32; i += 4) {
            float32x4_t v = vld1q_f32(x + i);
            uint32x4_t u = vreinterpretq_u32_f32(v);
            vnonfin = vorrq_u32(vnonfin, vceqq_u32(vandq_u32(u, vexp_mask), vexp_mask));
            vmax = vmaxq_f32(vmax, vabsq_f32(v));
        }
        has_nonfinite = (vmaxvq_u32(vnonfin) != 0u);
        amax = vmaxvq_f32(vmax);
#else
        for (int i = 0; i < 32; i++) {
            float ax = fabsf(x[i]);
            if (!isfinite(ax)) {
                has_nonfinite = 1;
                break;
            }
            if (ax > amax) amax = ax;
        }
#endif
        if (has_nonfinite || !isfinite(amax) || !(amax > 0.0f)) {
            out[0] = 0u;
            out[1] = 0u;
            memset(out + 2, 0x88, 16u);
            out += 18u;
            continue;
        }
        float d = amax / 7.0f;
        if (!isfinite(d) || d > 65504.0f) {
            d = 65504.0f;
        }
        uint16_t dh = kv_fp32_to_fp16(d);
        float dq = kv_fp16_to_fp32(dh);
        float id = (isfinite(dq) && dq > 0.0f) ? (1.0f / dq) : 0.0f;
        memcpy(out, &dh, 2);
        uint8_t *qs = out + 2;
        for (int j = 0; j < 16; j++) {
            int q0 = kv_had4_round_clamp(x[j]      * id);
            int q1 = kv_had4_round_clamp(x[j + 16] * id);
            qs[j] = (uint8_t)(((q0 + 8) & 0x0F) | (((q1 + 8) & 0x0F) << 4));
        }
        out += 18u;
    }
}

static void kv_dequant_q4_0_raw(const void *src, int D, float *dst) {
    const uint8_t *in = (const uint8_t *)src;
    const int nb = D / 32;
    for (int b = 0; b < nb; b++) {
        uint16_t dh;
        memcpy(&dh, in, 2);
        float d = kv_fp16_to_fp32(dh);
        const uint8_t *qs = in + 2;
        float *o = dst + (size_t)b * 32u;
        for (int j = 0; j < 16; j++) {
            int q0 = (int)(qs[j] & 0x0Fu) - 8;
            int q1 = (int)(qs[j] >> 4) - 8;
            o[j]      = d * (float)q0;
            o[j + 16] = d * (float)q1;
        }
        in += 18u;
    }
}

static inline uint32_t kv_had3_quant_scalar(float z) {
    if (z < TRIPI_HAD3_BOUNDS[3]) {
        if (z < TRIPI_HAD3_BOUNDS[1]) {
            return (z < TRIPI_HAD3_BOUNDS[0]) ? 0u : 1u;
        }
        return (z < TRIPI_HAD3_BOUNDS[2]) ? 2u : 3u;
    } else {
        if (z < TRIPI_HAD3_BOUNDS[5]) {
            return (z < TRIPI_HAD3_BOUNDS[4]) ? 4u : 5u;
        }
        return (z < TRIPI_HAD3_BOUNDS[6]) ? 6u : 7u;
    }
}

// Quantize already-rotated y[0..D-1] into 2B FP16 norm-matched sigma + packed 3-bit Lloyd-Max indices.
// Norm-matching sets sigma_out = sigma / rms(c) so ||sigma_out * c||_2 == ||y||_2 (0 extra bytes, 0 decode FLOPs).
static void kv_quant_had3_rotated(const float *y, int D, void *dst) {
    uint8_t *out = (uint8_t *)dst;
    float sum_sq = 0.0f;
#if defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int i = 0; i < D; i += 4) {
        float32x4_t v = vld1q_f32(y + i);
        acc = vfmaq_f32(acc, v, v);
    }
    sum_sq = vaddvq_f32(acc);
#else
    for (int i = 0; i < D; i++) {
        sum_sq += y[i] * y[i];
    }
#endif
    float sigma = sqrtf(sum_sq / (float)D);
    if (!isfinite(sigma) || !(sigma > 0.0f)) {
        memset(out, 0, 2u + ((size_t)D * 3u + 7u) / 8u);
        return;
    }
    float inv_sigma = 1.0f / sigma;

    uint8_t *p = out + 2;
    float sum_c2 = 0.0f;
    for (int i = 0; i < D; i += 8) {
        uint32_t c0 = kv_had3_quant_scalar(y[i + 0] * inv_sigma);
        uint32_t c1 = kv_had3_quant_scalar(y[i + 1] * inv_sigma);
        uint32_t c2 = kv_had3_quant_scalar(y[i + 2] * inv_sigma);
        uint32_t c3 = kv_had3_quant_scalar(y[i + 3] * inv_sigma);
        uint32_t c4 = kv_had3_quant_scalar(y[i + 4] * inv_sigma);
        uint32_t c5 = kv_had3_quant_scalar(y[i + 5] * inv_sigma);
        uint32_t c6 = kv_had3_quant_scalar(y[i + 6] * inv_sigma);
        uint32_t c7 = kv_had3_quant_scalar(y[i + 7] * inv_sigma);
        float v0 = TRIPI_HAD3_CENTROIDS[c0], v1 = TRIPI_HAD3_CENTROIDS[c1];
        float v2 = TRIPI_HAD3_CENTROIDS[c2], v3 = TRIPI_HAD3_CENTROIDS[c3];
        float v4 = TRIPI_HAD3_CENTROIDS[c4], v5 = TRIPI_HAD3_CENTROIDS[c5];
        float v6 = TRIPI_HAD3_CENTROIDS[c6], v7 = TRIPI_HAD3_CENTROIDS[c7];
        sum_c2 += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3
                + v4 * v4 + v5 * v5 + v6 * v6 + v7 * v7;
        uint32_t bits = c0 | (c1 << 3) | (c2 << 6) | (c3 << 9)
                      | (c4 << 12) | (c5 << 15) | (c6 << 18) | (c7 << 21);
        p[0] = (uint8_t)(bits & 0xFFu);
        p[1] = (uint8_t)((bits >> 8) & 0xFFu);
        p[2] = (uint8_t)((bits >> 16) & 0xFFu);
        p += 3;
    }

    float rms_c = sqrtf(sum_c2 / (float)D);
    float sigma_matched = (rms_c > 1e-12f) ? (sigma / rms_c) : sigma;
    if (!isfinite(sigma_matched) || sigma_matched > 65504.0f) {
        sigma_matched = 65504.0f;
    }
    uint16_t sigma_h = kv_fp32_to_fp16(sigma_matched);
    memcpy(out, &sigma_h, 2);
}

static void kv_dequant_had3_rotated(const void *src, int D, float *y_out) {
    const uint8_t *in = (const uint8_t *)src;
    uint16_t sigma_h;
    memcpy(&sigma_h, in, 2);
    float sigma = kv_fp16_to_fp32(sigma_h);
    const uint8_t *p = in + 2;
    for (int i = 0; i < D; i += 8) {
        uint32_t bits = (uint32_t)p[0]
                      | ((uint32_t)p[1] << 8)
                      | ((uint32_t)p[2] << 16);
        y_out[i + 0] = sigma * TRIPI_HAD3_CENTROIDS[(bits >>  0) & 7u];
        y_out[i + 1] = sigma * TRIPI_HAD3_CENTROIDS[(bits >>  3) & 7u];
        y_out[i + 2] = sigma * TRIPI_HAD3_CENTROIDS[(bits >>  6) & 7u];
        y_out[i + 3] = sigma * TRIPI_HAD3_CENTROIDS[(bits >>  9) & 7u];
        y_out[i + 4] = sigma * TRIPI_HAD3_CENTROIDS[(bits >> 12) & 7u];
        y_out[i + 5] = sigma * TRIPI_HAD3_CENTROIDS[(bits >> 15) & 7u];
        y_out[i + 6] = sigma * TRIPI_HAD3_CENTROIDS[(bits >> 18) & 7u];
        y_out[i + 7] = sigma * TRIPI_HAD3_CENTROIDS[(bits >> 21) & 7u];
        p += 3;
    }
}

// ---------------------------------------------------------------------------
// Public single-head quantize & dequantize
// ---------------------------------------------------------------------------

int tripi_kv_had_quant_head(const float *src, int D, TriPiKvFormat fmt, void *dst) {
    if (!src || !dst || D <= 0) return -1;
    if (tripi_kv_had_head_bytes((uint32_t)D, fmt) == 0u) return -1;

    switch (fmt) {
        case TRIPI_KV_F16:
            kv_quant_f16_raw(src, D, dst);
            return 0;
        case TRIPI_KV_Q8_0:
            kv_quant_q8_0_raw(src, D, dst);
            return 0;
        case TRIPI_KV_Q4_0:
            kv_quant_q4_0_raw(src, D, dst);
            return 0;
        case TRIPI_KV_HAD4:
        case TRIPI_KV_HAD3: {
            float stack_buf[TRIPI_KV_STACK_DIM_MAX];
            float *y = (D <= TRIPI_KV_STACK_DIM_MAX)
                ? stack_buf
                : (float *)malloc((size_t)D * sizeof(float));
            if (!y) return -2;
            memcpy(y, src, (size_t)D * sizeof(float));
            tripi_kv_had_rot_fwd(y, D);
            if (fmt == TRIPI_KV_HAD3) {
                kv_quant_had3_rotated(y, D, dst);
            } else {
                kv_quant_had4_rotated(y, D, dst);
            }
            if (y != stack_buf) free(y);
            return 0;
        }
        default:
            return -1;
    }
}

int tripi_kv_had_dequant_head(const void *src, int D, TriPiKvFormat fmt, float *dst) {
    if (!src || !dst || D <= 0) return -1;
    if (tripi_kv_had_head_bytes((uint32_t)D, fmt) == 0u) return -1;

    switch (fmt) {
        case TRIPI_KV_F16:
            kv_dequant_f16_raw(src, D, dst);
            return 0;
        case TRIPI_KV_Q8_0:
            kv_dequant_q8_0_raw(src, D, dst);
            return 0;
        case TRIPI_KV_Q4_0:
            kv_dequant_q4_0_raw(src, D, dst);
            return 0;
        case TRIPI_KV_HAD4:
            kv_dequant_q4_0_raw(src, D, dst);
            tripi_kv_had_rot_inv(dst, D);
            return 0;
        case TRIPI_KV_HAD3:
            kv_dequant_had3_rotated(src, D, dst);
            tripi_kv_had_rot_inv(dst, D);
            return 0;
        default:
            return -1;
    }
}

// ---------------------------------------------------------------------------
// Direct Rotated-Domain Kernels: dot(q_rot, k_comp) & axpy(o_rot, w, v_comp)
// ---------------------------------------------------------------------------

float tripi_kv_had_dot_q_k(
    const float *q_rot, const void *k_comp, int D, TriPiKvFormat fmt
) {
    if (!q_rot || !k_comp || D <= 0) return 0.0f;
    if (tripi_kv_had_head_bytes((uint32_t)D, fmt) == 0u) return 0.0f;

    switch (fmt) {
        case TRIPI_KV_HAD3: {
            const uint8_t *in = (const uint8_t *)k_comp;
            uint16_t sigma_h;
            memcpy(&sigma_h, in, 2);
            float sigma = kv_fp16_to_fp32(sigma_h);
            const uint8_t *p = in + 2;
            float acc = 0.0f;
            for (int i = 0; i < D; i += 8) {
                uint32_t bits = (uint32_t)p[0]
                              | ((uint32_t)p[1] << 8)
                              | ((uint32_t)p[2] << 16);
                acc += q_rot[i + 0] * TRIPI_HAD3_CENTROIDS[(bits >>  0) & 7u]
                     + q_rot[i + 1] * TRIPI_HAD3_CENTROIDS[(bits >>  3) & 7u]
                     + q_rot[i + 2] * TRIPI_HAD3_CENTROIDS[(bits >>  6) & 7u]
                     + q_rot[i + 3] * TRIPI_HAD3_CENTROIDS[(bits >>  9) & 7u]
                     + q_rot[i + 4] * TRIPI_HAD3_CENTROIDS[(bits >> 12) & 7u]
                     + q_rot[i + 5] * TRIPI_HAD3_CENTROIDS[(bits >> 15) & 7u]
                     + q_rot[i + 6] * TRIPI_HAD3_CENTROIDS[(bits >> 18) & 7u]
                     + q_rot[i + 7] * TRIPI_HAD3_CENTROIDS[(bits >> 21) & 7u];
                p += 3;
            }
            return sigma * acc;
        }
        case TRIPI_KV_HAD4:
        case TRIPI_KV_Q4_0: {
            const uint8_t *in = (const uint8_t *)k_comp;
            const int nb = D / 32;
            float total = 0.0f;
#if defined(__ARM_NEON) || defined(__aarch64__)
            const uint8x16_t mask = vdupq_n_u8(0x0Fu);
            const int8x16_t bias = vdupq_n_s8(-8);
            for (int b = 0; b < nb; b++) {
                uint16_t dh;
                memcpy(&dh, in, 2);
                float d = kv_fp16_to_fp32(dh);
                uint8x16_t raw = vld1q_u8(in + 2);
                int8x16_t lo8 = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask)), bias);
                int8x16_t hi8 = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), bias);
                const float *qb = q_rot + (size_t)b * 32u;
                int16x8_t l0 = vmovl_s8(vget_low_s8(lo8));
                int16x8_t l1 = vmovl_s8(vget_high_s8(lo8));
                int16x8_t h0 = vmovl_s8(vget_low_s8(hi8));
                int16x8_t h1 = vmovl_s8(vget_high_s8(hi8));
                float32x4_t a0 = vmulq_f32(vld1q_f32(qb +  0), vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0))));
                float32x4_t a1 = vmulq_f32(vld1q_f32(qb +  4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(l0))));
                a0 = vfmaq_f32(a0, vld1q_f32(qb +  8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(l1))));
                a1 = vfmaq_f32(a1, vld1q_f32(qb + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(l1))));
                a0 = vfmaq_f32(a0, vld1q_f32(qb + 16), vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))));
                a1 = vfmaq_f32(a1, vld1q_f32(qb + 20), vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0))));
                a0 = vfmaq_f32(a0, vld1q_f32(qb + 24), vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))));
                a1 = vfmaq_f32(a1, vld1q_f32(qb + 28), vcvtq_f32_s32(vmovl_s16(vget_high_s16(h1))));
                total += d * vaddvq_f32(vaddq_f32(a0, a1));
                in += 18u;
            }
#else
            for (int b = 0; b < nb; b++) {
                uint16_t dh;
                memcpy(&dh, in, 2);
                float d = kv_fp16_to_fp32(dh);
                const uint8_t *qs = in + 2;
                const float *qb = q_rot + (size_t)b * 32u;
                float bsum = 0.0f;
                for (int j = 0; j < 16; j++) {
                    int q0 = (int)(qs[j] & 0x0Fu) - 8;
                    int q1 = (int)(qs[j] >> 4) - 8;
                    bsum += qb[j] * (float)q0 + qb[j + 16] * (float)q1;
                }
                total += d * bsum;
                in += 18u;
            }
#endif
            return total;
        }
        case TRIPI_KV_Q8_0: {
            const uint8_t *in = (const uint8_t *)k_comp;
            const int nb = D / 32;
            float total = 0.0f;
#if defined(__ARM_NEON) || defined(__aarch64__)
            for (int b = 0; b < nb; b++) {
                uint16_t dh;
                memcpy(&dh, in, 2);
                float d = kv_fp16_to_fp32(dh);
                const int8_t *qs = (const int8_t *)(in + 2);
                const float *qb = q_rot + (size_t)b * 32u;
                float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
                for (int i = 0; i < 32; i += 8) {
                    int16x8_t q16 = vmovl_s8(vld1_s8(qs + i));
                    s0 = vfmaq_f32(s0, vld1q_f32(qb + i),     vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16))));
                    s1 = vfmaq_f32(s1, vld1q_f32(qb + i + 4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16))));
                }
                total += d * vaddvq_f32(vaddq_f32(s0, s1));
                in += 34u;
            }
#else
            for (int b = 0; b < nb; b++) {
                uint16_t dh;
                memcpy(&dh, in, 2);
                float d = kv_fp16_to_fp32(dh);
                const int8_t *qs = (const int8_t *)(in + 2);
                const float *qb = q_rot + (size_t)b * 32u;
                float bsum = 0.0f;
                for (int i = 0; i < 32; i++) {
                    bsum += qb[i] * (float)qs[i];
                }
                total += d * bsum;
                in += 34u;
            }
#endif
            return total;
        }
        case TRIPI_KV_F16: {
            const uint16_t *kh = (const uint16_t *)k_comp;
            float acc = 0.0f;
            for (int i = 0; i < D; i++) {
                acc += q_rot[i] * kv_fp16_to_fp32(kh[i]);
            }
            return acc;
        }
        default:
            return 0.0f;
    }
}

void tripi_kv_had_axpy_v(
    float *o_rot, float weight, const void *v_comp, int D, TriPiKvFormat fmt
) {
    if (!o_rot || !v_comp || D <= 0) return;
    if (tripi_kv_had_head_bytes((uint32_t)D, fmt) == 0u) return;

    switch (fmt) {
        case TRIPI_KV_HAD3: {
            const uint8_t *in = (const uint8_t *)v_comp;
            uint16_t sigma_h;
            memcpy(&sigma_h, in, 2);
            float ws = weight * kv_fp16_to_fp32(sigma_h);
            const uint8_t *p = in + 2;
            for (int i = 0; i < D; i += 8) {
                uint32_t bits = (uint32_t)p[0]
                              | ((uint32_t)p[1] << 8)
                              | ((uint32_t)p[2] << 16);
                o_rot[i + 0] += ws * TRIPI_HAD3_CENTROIDS[(bits >>  0) & 7u];
                o_rot[i + 1] += ws * TRIPI_HAD3_CENTROIDS[(bits >>  3) & 7u];
                o_rot[i + 2] += ws * TRIPI_HAD3_CENTROIDS[(bits >>  6) & 7u];
                o_rot[i + 3] += ws * TRIPI_HAD3_CENTROIDS[(bits >>  9) & 7u];
                o_rot[i + 4] += ws * TRIPI_HAD3_CENTROIDS[(bits >> 12) & 7u];
                o_rot[i + 5] += ws * TRIPI_HAD3_CENTROIDS[(bits >> 15) & 7u];
                o_rot[i + 6] += ws * TRIPI_HAD3_CENTROIDS[(bits >> 18) & 7u];
                o_rot[i + 7] += ws * TRIPI_HAD3_CENTROIDS[(bits >> 21) & 7u];
                p += 3;
            }
            break;
        }
        case TRIPI_KV_HAD4:
        case TRIPI_KV_Q4_0: {
            const uint8_t *in = (const uint8_t *)v_comp;
            const int nb = D / 32;
#if defined(__ARM_NEON) || defined(__aarch64__)
            const uint8x16_t mask = vdupq_n_u8(0x0Fu);
            const int8x16_t bias = vdupq_n_s8(-8);
            for (int b = 0; b < nb; b++) {
                uint16_t dh;
                memcpy(&dh, in, 2);
                float32x4_t vwd = vdupq_n_f32(weight * kv_fp16_to_fp32(dh));
                uint8x16_t raw = vld1q_u8(in + 2);
                int8x16_t lo8 = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask)), bias);
                int8x16_t hi8 = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), bias);
                float *ob = o_rot + (size_t)b * 32u;
                int16x8_t l0 = vmovl_s8(vget_low_s8(lo8));
                int16x8_t l1 = vmovl_s8(vget_high_s8(lo8));
                int16x8_t h0 = vmovl_s8(vget_low_s8(hi8));
                int16x8_t h1 = vmovl_s8(vget_high_s8(hi8));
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
#else
            for (int b = 0; b < nb; b++) {
                uint16_t dh;
                memcpy(&dh, in, 2);
                float wd = weight * kv_fp16_to_fp32(dh);
                const uint8_t *qs = in + 2;
                float *ob = o_rot + (size_t)b * 32u;
                for (int j = 0; j < 16; j++) {
                    int q0 = (int)(qs[j] & 0x0Fu) - 8;
                    int q1 = (int)(qs[j] >> 4) - 8;
                    ob[j]      += wd * (float)q0;
                    ob[j + 16] += wd * (float)q1;
                }
                in += 18u;
            }
#endif
            break;
        }
        case TRIPI_KV_Q8_0: {
            const uint8_t *in = (const uint8_t *)v_comp;
            const int nb = D / 32;
#if defined(__ARM_NEON) || defined(__aarch64__)
            for (int b = 0; b < nb; b++) {
                uint16_t dh;
                memcpy(&dh, in, 2);
                float32x4_t vwd = vdupq_n_f32(weight * kv_fp16_to_fp32(dh));
                const int8_t *qs = (const int8_t *)(in + 2);
                float *ob = o_rot + (size_t)b * 32u;
                for (int i = 0; i < 32; i += 8) {
                    int16x8_t q16 = vmovl_s8(vld1_s8(qs + i));
                    vst1q_f32(ob + i,     vfmaq_f32(vld1q_f32(ob + i),     vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16))),  vwd));
                    vst1q_f32(ob + i + 4, vfmaq_f32(vld1q_f32(ob + i + 4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16))), vwd));
                }
                in += 34u;
            }
#else
            for (int b = 0; b < nb; b++) {
                uint16_t dh;
                memcpy(&dh, in, 2);
                float wd = weight * kv_fp16_to_fp32(dh);
                const int8_t *qs = (const int8_t *)(in + 2);
                float *ob = o_rot + (size_t)b * 32u;
                for (int i = 0; i < 32; i++) {
                    ob[i] += wd * (float)qs[i];
                }
                in += 34u;
            }
#endif
            break;
        }
        case TRIPI_KV_F16: {
            const uint16_t *vh = (const uint16_t *)v_comp;
            for (int i = 0; i < D; i++) {
                o_rot[i] += weight * kv_fp16_to_fp32(vh[i]);
            }
            break;
        }
        default:
            break;
    }
}

// ---------------------------------------------------------------------------
// Hot BF16 helpers (dot & axpy)
// ---------------------------------------------------------------------------

static float kv_dot_bf16(const float *q, const uint16_t *k_bf16, uint32_t D) {
    float acc = 0.0f;
#if defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    uint32_t d = 0u;
    for (; d + 8u <= D; d += 8u) {
        uint16x8_t raw = vld1q_u16(k_bf16 + d);
        uint32x4_t lo = vshlq_n_u32(vmovl_u16(vget_low_u16(raw)), 16);
        uint32x4_t hi = vshlq_n_u32(vmovl_u16(vget_high_u16(raw)), 16);
        a0 = vfmaq_f32(a0, vld1q_f32(q + d),     vreinterpretq_f32_u32(lo));
        a1 = vfmaq_f32(a1, vld1q_f32(q + d + 4), vreinterpretq_f32_u32(hi));
    }
    acc = vaddvq_f32(vaddq_f32(a0, a1));
    for (; d < D; d++) acc += q[d] * kv_bf16_to_fp32(k_bf16[d]);
#else
    for (uint32_t d = 0u; d < D; d++) {
        acc += q[d] * kv_bf16_to_fp32(k_bf16[d]);
    }
#endif
    return acc;
}

static void kv_axpy_bf16(float *o, float weight, const uint16_t *v_bf16, uint32_t D) {
#if defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t vw = vdupq_n_f32(weight);
    uint32_t d = 0u;
    for (; d + 8u <= D; d += 8u) {
        uint16x8_t raw = vld1q_u16(v_bf16 + d);
        uint32x4_t lo = vshlq_n_u32(vmovl_u16(vget_low_u16(raw)), 16);
        uint32x4_t hi = vshlq_n_u32(vmovl_u16(vget_high_u16(raw)), 16);
        vst1q_f32(o + d,     vfmaq_f32(vld1q_f32(o + d),     vreinterpretq_f32_u32(lo), vw));
        vst1q_f32(o + d + 4, vfmaq_f32(vld1q_f32(o + d + 4), vreinterpretq_f32_u32(hi), vw));
    }
    for (; d < D; d++) o[d] += weight * kv_bf16_to_fp32(v_bf16[d]);
#else
    for (uint32_t d = 0u; d < D; d++) {
        o[d] += weight * kv_bf16_to_fp32(v_bf16[d]);
    }
#endif
}

// ---------------------------------------------------------------------------
// Hybrid KV Cache (TriPiKvHybridCache) — v2.0 152-byte ABI + Internal Side-State
// ---------------------------------------------------------------------------

typedef struct {
    const TriPiKvHybridCache *key;
    uint32_t                  sink_cap;
    uint8_t                  *k_cold_data;
    uint8_t                  *v_cold_data;
    uint16_t                 *k_hot_data;
    uint16_t                 *v_hot_data;
    uint16_t                 *k_sink_data;
    uint16_t                 *v_sink_data;
    size_t                    k_sink_bytes;
    size_t                    v_sink_bytes;
    size_t                    k_cold_map_bytes;
    size_t                    v_cold_map_bytes;
    size_t                    k_hot_map_bytes;
    size_t                    v_hot_map_bytes;
    size_t                    k_sink_map_bytes;
    size_t                    v_sink_map_bytes;
} KvHybridExt;

static atomic_flag  g_hybrid_ext_lock = ATOMIC_FLAG_INIT;
static KvHybridExt *g_hybrid_ext_tab  = NULL;
static size_t       g_hybrid_ext_len  = 0u;
static size_t       g_hybrid_ext_cap  = 0u;

static inline void kv_ext_lock(void) {
    while (atomic_flag_test_and_set_explicit(&g_hybrid_ext_lock, memory_order_acquire)) {
        /* spin */
    }
}

static inline void kv_ext_unlock(void) {
    atomic_flag_clear_explicit(&g_hybrid_ext_lock, memory_order_release);
}

static inline size_t kv_ext_hash_idx(const TriPiKvHybridCache *key, size_t cap) {
    uint64_t h = (uint64_t)(uintptr_t)key;
    h ^= h >> 16;
    h *= 0x9E3779B97F4A7C15ULL;
    h ^= h >> 16;
    return (size_t)h & (cap - 1u);
}

static void kv_ext_unmap_all(const KvHybridExt *ext) {
    if (!ext) return;
    tripi_anon_kv_free(ext->k_cold_data, ext->k_cold_map_bytes);
    tripi_anon_kv_free(ext->v_cold_data, ext->v_cold_map_bytes);
    tripi_anon_kv_free(ext->k_hot_data,  ext->k_hot_map_bytes);
    tripi_anon_kv_free(ext->v_hot_data,  ext->v_hot_map_bytes);
    tripi_anon_kv_free(ext->k_sink_data, ext->k_sink_map_bytes);
    tripi_anon_kv_free(ext->v_sink_data, ext->v_sink_map_bytes);
}

static int kv_ext_put(const TriPiKvHybridCache *key, const KvHybridExt *val,
                      KvHybridExt *out_old, int *out_replaced) {
    if (out_replaced) *out_replaced = 0;
    KvHybridExt *spare_tab = NULL;
    size_t spare_cap = 0u;
    KvHybridExt *old_tab_to_free = NULL;

    for (;;) {
        kv_ext_lock();
        /* In-place replacement of an existing entry never needs table growth. */
        if (g_hybrid_ext_cap > 0u) {
            size_t mask = g_hybrid_ext_cap - 1u;
            size_t pos = kv_ext_hash_idx(key, g_hybrid_ext_cap);
            while (g_hybrid_ext_tab[pos].key != NULL) {
                if (g_hybrid_ext_tab[pos].key == key) {
                    if (out_old) *out_old = g_hybrid_ext_tab[pos];
                    if (out_replaced) *out_replaced = 1;
                    g_hybrid_ext_tab[pos] = *val;
                    g_hybrid_ext_tab[pos].key = key;
                    kv_ext_unlock();
                    free(spare_tab);
                    return 0;
                }
                pos = (pos + 1u) & mask;
            }
        }

        /* Grow table with pre-allocation strictly OUTSIDE the spinlock. */
        if (g_hybrid_ext_cap == 0u || (g_hybrid_ext_len + 1u) * 2u > g_hybrid_ext_cap) {
            size_t need_cap = (g_hybrid_ext_cap == 0u) ? 16u : (g_hybrid_ext_cap * 2u);
            if (need_cap < g_hybrid_ext_cap || need_cap > SIZE_MAX / sizeof(KvHybridExt)) {
                kv_ext_unlock();
                free(spare_tab);
                return -2;
            }
            if (!spare_tab || spare_cap < need_cap) {
                kv_ext_unlock();
                free(spare_tab);
                spare_tab = (KvHybridExt *)calloc(need_cap, sizeof(*spare_tab));
                if (!spare_tab) return -2;
                spare_cap = need_cap;
                continue;
            }
            size_t nmask = spare_cap - 1u;
            for (size_t i = 0u; i < g_hybrid_ext_cap; i++) {
                if (!g_hybrid_ext_tab[i].key) continue;
                size_t npos = kv_ext_hash_idx(g_hybrid_ext_tab[i].key, spare_cap);
                while (spare_tab[npos].key != NULL) {
                    npos = (npos + 1u) & nmask;
                }
                spare_tab[npos] = g_hybrid_ext_tab[i];
            }
            old_tab_to_free  = g_hybrid_ext_tab;
            g_hybrid_ext_tab = spare_tab;
            g_hybrid_ext_cap = spare_cap;
            spare_tab        = NULL;
            spare_cap        = 0u;
        }

        size_t mask = g_hybrid_ext_cap - 1u;
        size_t pos = kv_ext_hash_idx(key, g_hybrid_ext_cap);
        while (g_hybrid_ext_tab[pos].key != NULL) {
            pos = (pos + 1u) & mask;
        }
        g_hybrid_ext_tab[pos] = *val;
        g_hybrid_ext_tab[pos].key = key;
        g_hybrid_ext_len++;
        kv_ext_unlock();

        free(old_tab_to_free);
        free(spare_tab);
        return 0;
    }
}

static int kv_ext_snapshot(const TriPiKvHybridCache *key, KvHybridExt *out) {
    memset(out, 0, sizeof(*out));
    if (!key) return 0;
    kv_ext_lock();
    if (g_hybrid_ext_cap > 0u) {
        size_t mask = g_hybrid_ext_cap - 1u;
        size_t pos = kv_ext_hash_idx(key, g_hybrid_ext_cap);
        while (g_hybrid_ext_tab[pos].key != NULL) {
            if (g_hybrid_ext_tab[pos].key == key) {
                *out = g_hybrid_ext_tab[pos];
                kv_ext_unlock();
                return 1;
            }
            pos = (pos + 1u) & mask;
        }
    }
    kv_ext_unlock();
    return 0;
}

static int kv_ext_remove(const TriPiKvHybridCache *key, KvHybridExt *out) {
    memset(out, 0, sizeof(*out));
    if (!key) return 0;
    KvHybridExt *tab_to_free = NULL;
    kv_ext_lock();
    if (g_hybrid_ext_cap == 0u) {
        kv_ext_unlock();
        return 0;
    }
    size_t mask = g_hybrid_ext_cap - 1u;
    size_t pos = kv_ext_hash_idx(key, g_hybrid_ext_cap);
    while (g_hybrid_ext_tab[pos].key != NULL) {
        if (g_hybrid_ext_tab[pos].key == key) {
            *out = g_hybrid_ext_tab[pos];
            size_t hole = pos;
            size_t cur = (hole + 1u) & mask;
            while (g_hybrid_ext_tab[cur].key != NULL) {
                size_t ideal = kv_ext_hash_idx(g_hybrid_ext_tab[cur].key, g_hybrid_ext_cap);
                if (((cur - ideal) & mask) >= ((cur - hole) & mask)) {
                    g_hybrid_ext_tab[hole] = g_hybrid_ext_tab[cur];
                    hole = cur;
                }
                cur = (cur + 1u) & mask;
            }
            memset(&g_hybrid_ext_tab[hole], 0, sizeof(g_hybrid_ext_tab[hole]));
            g_hybrid_ext_len--;
            if (g_hybrid_ext_len == 0u) {
                tab_to_free      = g_hybrid_ext_tab;
                g_hybrid_ext_tab = NULL;
                g_hybrid_ext_cap = 0u;
            }
            kv_ext_unlock();
            free(tab_to_free);
            return 1;
        }
        pos = (pos + 1u) & mask;
    }
    kv_ext_unlock();
    return 0;
}

int tripi_kv_hybrid_init_ex(
    TriPiKvHybridCache *cache,
    uint32_t            kv_heads,
    uint32_t            head_dim,
    uint32_t            capacity_tokens,
    uint32_t            sink_cap,
    uint32_t            recent_cap,
    TriPiKvFormat       k_cold_fmt,
    TriPiKvFormat       v_cold_fmt
) {
    if (!cache || kv_heads == 0u || head_dim == 0u || capacity_tokens == 0u) {
        return -1;
    }

    // Resolve composite TRIPI_KV_K8V4_HAD if passed for both K and V
    if (k_cold_fmt == TRIPI_KV_K8V4_HAD || v_cold_fmt == TRIPI_KV_K8V4_HAD) {
        if (k_cold_fmt == TRIPI_KV_K8V4_HAD && v_cold_fmt == TRIPI_KV_K8V4_HAD) {
            k_cold_fmt = TRIPI_KV_Q8_0;
            v_cold_fmt = TRIPI_KV_HAD4;
        } else {
            return -1;
        }
    }

    size_t kh_b = tripi_kv_had_head_bytes(head_dim, k_cold_fmt);
    size_t vh_b = tripi_kv_had_head_bytes(head_dim, v_cold_fmt);
    if (kh_b == 0u || vh_b == 0u) return -1;

    uint32_t eff_sink   = (sink_cap > capacity_tokens) ? capacity_tokens : sink_cap;
    uint32_t rem_tokens = capacity_tokens - eff_sink;
    uint32_t eff_recent = (recent_cap > rem_tokens) ? rem_tokens : recent_cap;
    uint32_t cold_cap   = rem_tokens - eff_recent;

    // Overflow checks
    if ((size_t)kv_heads > SIZE_MAX / kh_b || (size_t)kv_heads > SIZE_MAX / vh_b) return -1;
    size_t k_cold_tok_stride = (size_t)kv_heads * kh_b;
    size_t v_cold_tok_stride = (size_t)kv_heads * vh_b;

    size_t k_cold_bytes = 0u, v_cold_bytes = 0u;
    if (cold_cap > 0u) {
        if ((size_t)cold_cap > SIZE_MAX / k_cold_tok_stride ||
            (size_t)cold_cap > SIZE_MAX / v_cold_tok_stride) {
            return -1;
        }
        k_cold_bytes = (size_t)cold_cap * k_cold_tok_stride;
        v_cold_bytes = (size_t)cold_cap * v_cold_tok_stride;
    }

    if ((size_t)kv_heads > SIZE_MAX / (size_t)head_dim) return -1;
    size_t hot_tok_elems = (size_t)kv_heads * (size_t)head_dim;
    if (hot_tok_elems > SIZE_MAX / sizeof(uint16_t)) return -1;
    size_t bf16_tok_bytes = hot_tok_elems * sizeof(uint16_t);

    size_t hot_bytes = 0u;
    if (eff_recent > 0u) {
        if ((size_t)eff_recent > SIZE_MAX / bf16_tok_bytes) return -1;
        hot_bytes = (size_t)eff_recent * bf16_tok_bytes;
    }

    size_t sink_bytes = 0u;
    if (eff_sink > 0u) {
        if ((size_t)eff_sink > SIZE_MAX / bf16_tok_bytes) return -1;
        sink_bytes = (size_t)eff_sink * bf16_tok_bytes;
    }

    // Build new cache and side-state transactionally in local temps so ANY
    // error leaves caller's existing *cache and side-state untouched.
    TriPiKvHybridCache tmp;
    memset(&tmp, 0, sizeof(tmp));
    KvHybridExt ext;
    memset(&ext, 0, sizeof(ext));
    ext.sink_cap     = eff_sink;
    ext.k_sink_bytes = sink_bytes;
    ext.v_sink_bytes = sink_bytes;

    if (cold_cap > 0u) {
        ext.k_cold_data = (uint8_t *)tripi_anon_kv_alloc(k_cold_bytes, &ext.k_cold_map_bytes);
        ext.v_cold_data = (uint8_t *)tripi_anon_kv_alloc(v_cold_bytes, &ext.v_cold_map_bytes);
        if (!ext.k_cold_data || !ext.v_cold_data) goto oom;
    }
    if (eff_recent > 0u) {
        ext.k_hot_data = (uint16_t *)tripi_anon_kv_alloc(hot_bytes, &ext.k_hot_map_bytes);
        ext.v_hot_data = (uint16_t *)tripi_anon_kv_alloc(hot_bytes, &ext.v_hot_map_bytes);
        if (!ext.k_hot_data || !ext.v_hot_data) goto oom;
    }
    if (eff_sink > 0u) {
        ext.k_sink_data = (uint16_t *)tripi_anon_kv_alloc(sink_bytes, &ext.k_sink_map_bytes);
        ext.v_sink_data = (uint16_t *)tripi_anon_kv_alloc(sink_bytes, &ext.v_sink_map_bytes);
        if (!ext.k_sink_data || !ext.v_sink_data) goto oom;
    }

    tmp.kv_heads            = kv_heads;
    tmp.head_dim            = head_dim;
    tmp.capacity_tokens     = capacity_tokens;
    tmp.recent_cap          = eff_recent;
    tmp.cold_cap            = cold_cap;
    tmp.k_cold_fmt          = k_cold_fmt;
    tmp.v_cold_fmt          = v_cold_fmt;
    tmp.k_cold_data         = ext.k_cold_data;
    tmp.v_cold_data         = ext.v_cold_data;
    tmp.k_cold_head_stride  = kh_b;
    tmp.k_cold_token_stride = k_cold_tok_stride;
    tmp.k_cold_bytes        = k_cold_bytes;
    tmp.v_cold_head_stride  = vh_b;
    tmp.v_cold_token_stride = v_cold_tok_stride;
    tmp.v_cold_bytes        = v_cold_bytes;
    tmp.k_hot_data          = ext.k_hot_data;
    tmp.v_hot_data          = ext.v_hot_data;
    tmp.hot_head_stride     = (size_t)head_dim;
    tmp.hot_token_stride    = hot_tok_elems;
    tmp.k_hot_bytes         = hot_bytes;
    tmp.v_hot_bytes         = hot_bytes;

    KvHybridExt old_ext;
    memset(&old_ext, 0, sizeof(old_ext));
    int replaced = 0;
    if (kv_ext_put(cache, &ext, &old_ext, &replaced) != 0) goto oom;
    if (replaced) {
        kv_ext_unmap_all(&old_ext);
    }

    *cache = tmp;
    return 0;

oom:
    kv_ext_unmap_all(&ext);
    return -2;
}

int tripi_kv_hybrid_init(
    TriPiKvHybridCache *cache,
    uint32_t            kv_heads,
    uint32_t            head_dim,
    uint32_t            capacity_tokens,
    uint32_t            recent_cap,
    TriPiKvFormat       k_cold_fmt,
    TriPiKvFormat       v_cold_fmt
) {
    /* Preserve exact v2.0.0 behavior (sink_cap = 0, no silent sink reservation). */
    return tripi_kv_hybrid_init_ex(
        cache, kv_heads, head_dim, capacity_tokens,
        0u, recent_cap, k_cold_fmt, v_cold_fmt
    );
}

void tripi_kv_hybrid_free(TriPiKvHybridCache *cache) {
    if (!cache) return;
    KvHybridExt ext;
    if (kv_ext_remove(cache, &ext)) {
        kv_ext_unmap_all(&ext);
    }
    memset(cache, 0, sizeof(*cache));
}

void tripi_kv_hybrid_reset(TriPiKvHybridCache *cache) {
    if (!cache) return;
    KvHybridExt ext;
    (void)kv_ext_snapshot(cache, &ext);
    tripi_anon_kv_dontneed(cache->k_cold_data, ext.k_cold_map_bytes);
    tripi_anon_kv_dontneed(cache->v_cold_data, ext.v_cold_map_bytes);
    tripi_anon_kv_dontneed(cache->k_hot_data,  ext.k_hot_map_bytes);
    tripi_anon_kv_dontneed(cache->v_hot_data,  ext.v_hot_map_bytes);
    tripi_anon_kv_dontneed(ext.k_sink_data,    ext.k_sink_map_bytes);
    tripi_anon_kv_dontneed(ext.v_sink_data,    ext.v_sink_map_bytes);
    cache->len = 0u;
    cache->cold_len = 0u;
}

static void kv_hybrid_write_sink_slot(
    const KvHybridExt *ext, size_t hot_token_stride, uint32_t slot,
    const float *k_f32, const float *v_f32
) {
    uint16_t *kp = ext->k_sink_data + (size_t)slot * hot_token_stride;
    uint16_t *vp = ext->v_sink_data + (size_t)slot * hot_token_stride;
    for (size_t i = 0u; i < hot_token_stride; i++) {
        kp[i] = kv_fp32_to_bf16(k_f32[i]);
        vp[i] = kv_fp32_to_bf16(v_f32[i]);
    }
}

static int kv_hybrid_write_cold_row(
    TriPiKvHybridCache *cache, uint32_t cold_idx, const float *k_f32, const float *v_f32
) {
    uint8_t *kp = cache->k_cold_data + (size_t)cold_idx * cache->k_cold_token_stride;
    uint8_t *vp = cache->v_cold_data + (size_t)cold_idx * cache->v_cold_token_stride;
    const uint32_t nkv = cache->kv_heads;
    const int D = (int)cache->head_dim;
    for (uint32_t h = 0u; h < nkv; h++) {
        int rc = tripi_kv_had_quant_head(
            k_f32 + (size_t)h * cache->head_dim, D, cache->k_cold_fmt,
            kp + (size_t)h * cache->k_cold_head_stride
        );
        if (rc != 0) return rc;
        rc = tripi_kv_had_quant_head(
            v_f32 + (size_t)h * cache->head_dim, D, cache->v_cold_fmt,
            vp + (size_t)h * cache->v_cold_head_stride
        );
        if (rc != 0) return rc;
    }
    return 0;
}

static void kv_hybrid_write_hot_slot(
    TriPiKvHybridCache *cache, uint32_t slot, const float *k_f32, const float *v_f32
) {
    uint16_t *kp = cache->k_hot_data + (size_t)slot * cache->hot_token_stride;
    uint16_t *vp = cache->v_hot_data + (size_t)slot * cache->hot_token_stride;
    const size_t n = cache->hot_token_stride;
    for (size_t i = 0u; i < n; i++) {
        kp[i] = kv_fp32_to_bf16(k_f32[i]);
        vp[i] = kv_fp32_to_bf16(v_f32[i]);
    }
}

static int kv_hybrid_evict_oldest_hot(TriPiKvHybridCache *cache) {
    const uint32_t cold_idx = cache->cold_len;
    const uint32_t slot = cold_idx % cache->recent_cap;
    const uint16_t *k_hot = cache->k_hot_data + (size_t)slot * cache->hot_token_stride;
    const uint16_t *v_hot = cache->v_hot_data + (size_t)slot * cache->hot_token_stride;

    const uint32_t nkv = cache->kv_heads;
    const uint32_t hd  = cache->head_dim;

    float stack_k[TRIPI_KV_STACK_DIM_MAX];
    float stack_v[TRIPI_KV_STACK_DIM_MAX];
    float *ktmp = (hd <= TRIPI_KV_STACK_DIM_MAX) ? stack_k : (float *)malloc((size_t)hd * sizeof(float));
    float *vtmp = (hd <= TRIPI_KV_STACK_DIM_MAX) ? stack_v : (float *)malloc((size_t)hd * sizeof(float));
    if (!ktmp || !vtmp) {
        if (ktmp != stack_k) free(ktmp);
        if (vtmp != stack_v) free(vtmp);
        return -2;
    }

    uint8_t *kp = cache->k_cold_data + (size_t)cold_idx * cache->k_cold_token_stride;
    uint8_t *vp = cache->v_cold_data + (size_t)cold_idx * cache->v_cold_token_stride;
    int rc = 0;
    for (uint32_t h = 0u; h < nkv; h++) {
        const uint16_t *kh = k_hot + (size_t)h * cache->hot_head_stride;
        const uint16_t *vh = v_hot + (size_t)h * cache->hot_head_stride;
        for (uint32_t d = 0u; d < hd; d++) {
            ktmp[d] = kv_bf16_to_fp32(kh[d]);
            vtmp[d] = kv_bf16_to_fp32(vh[d]);
        }
        rc = tripi_kv_had_quant_head(
            ktmp, (int)hd, cache->k_cold_fmt,
            kp + (size_t)h * cache->k_cold_head_stride
        );
        if (rc != 0) break;
        rc = tripi_kv_had_quant_head(
            vtmp, (int)hd, cache->v_cold_fmt,
            vp + (size_t)h * cache->v_cold_head_stride
        );
        if (rc != 0) break;
    }

    if (ktmp != stack_k) free(ktmp);
    if (vtmp != stack_v) free(vtmp);
    if (rc == 0) {
        cache->cold_len = cold_idx + 1u;
    }
    return rc;
}

int tripi_kv_hybrid_write_row(
    TriPiKvHybridCache *cache,
    uint32_t            pos,
    const float        *k_f32,
    const float        *v_f32
) {
    if (!cache || !k_f32 || !v_f32) return -1;
    if (pos >= cache->capacity_tokens || pos > cache->len) return -1;

    KvHybridExt ext;
    (void)kv_ext_snapshot(cache, &ext);

    // Pinned exact BF16 attention-sink region [0 .. sink_cap - 1]: never evicted to cold
    if (pos < ext.sink_cap) {
        kv_hybrid_write_sink_slot(&ext, cache->hot_token_stride, pos, k_f32, v_f32);
        if (pos == cache->len) {
            cache->len = pos + 1u;
        }
        return 0;
    }

    const uint32_t rel = pos - ext.sink_cap;

    // Overwriting an existing non-sink row
    if (pos < cache->len) {
        if (rel < cache->cold_len) {
            return kv_hybrid_write_cold_row(cache, rel, k_f32, v_f32);
        }
        kv_hybrid_write_hot_slot(cache, rel % cache->recent_cap, k_f32, v_f32);
        return 0;
    }

    // Sequential append at pos == cache->len (pos >= sink_cap)
    if (cache->recent_cap == 0u) {
        int rc = kv_hybrid_write_cold_row(cache, rel, k_f32, v_f32);
        if (rc != 0) return rc;
        cache->cold_len = rel + 1u;
        cache->len = pos + 1u;
        return 0;
    }

    if (rel - cache->cold_len == cache->recent_cap) {
        int rc = kv_hybrid_evict_oldest_hot(cache);
        if (rc != 0) return rc;
    }

    kv_hybrid_write_hot_slot(cache, rel % cache->recent_cap, k_f32, v_f32);
    cache->len = pos + 1u;
    return 0;
}

int tripi_kv_hybrid_read_row(
    const TriPiKvHybridCache *cache,
    uint32_t                  pos,
    float                    *k_out,
    float                    *v_out
) {
    if (!cache || pos >= cache->len) return -1;

    KvHybridExt ext;
    (void)kv_ext_snapshot(cache, &ext);

    const uint32_t nkv = cache->kv_heads;
    const uint32_t hd  = cache->head_dim;

    // Pinned exact BF16 attention sinks [0 .. sink_cap - 1]
    if (pos < ext.sink_cap) {
        const uint16_t *kp = ext.k_sink_data + (size_t)pos * cache->hot_token_stride;
        const uint16_t *vp = ext.v_sink_data + (size_t)pos * cache->hot_token_stride;
        const size_t n = cache->hot_token_stride;
        if (k_out) {
            for (size_t i = 0u; i < n; i++) k_out[i] = kv_bf16_to_fp32(kp[i]);
        }
        if (v_out) {
            for (size_t i = 0u; i < n; i++) v_out[i] = kv_bf16_to_fp32(vp[i]);
        }
        return 0;
    }

    const uint32_t rel = pos - ext.sink_cap;
    if (rel < cache->cold_len) {
        const uint8_t *kp = cache->k_cold_data + (size_t)rel * cache->k_cold_token_stride;
        const uint8_t *vp = cache->v_cold_data + (size_t)rel * cache->v_cold_token_stride;
        for (uint32_t h = 0u; h < nkv; h++) {
            if (k_out) {
                int rc = tripi_kv_had_dequant_head(
                    kp + (size_t)h * cache->k_cold_head_stride,
                    (int)hd, cache->k_cold_fmt,
                    k_out + (size_t)h * hd
                );
                if (rc != 0) return rc;
            }
            if (v_out) {
                int rc = tripi_kv_had_dequant_head(
                    vp + (size_t)h * cache->v_cold_head_stride,
                    (int)hd, cache->v_cold_fmt,
                    v_out + (size_t)h * hd
                );
                if (rc != 0) return rc;
            }
        }
        return 0;
    }

    // Hot exact BF16 ring
    const uint32_t slot = rel % cache->recent_cap;
    const uint16_t *kp = cache->k_hot_data + (size_t)slot * cache->hot_token_stride;
    const uint16_t *vp = cache->v_hot_data + (size_t)slot * cache->hot_token_stride;
    const size_t n = cache->hot_token_stride;
    if (k_out) {
        for (size_t i = 0u; i < n; i++) k_out[i] = kv_bf16_to_fp32(kp[i]);
    }
    if (v_out) {
        for (size_t i = 0u; i < n; i++) v_out[i] = kv_bf16_to_fp32(vp[i]);
    }
    return 0;
}

int tripi_kv_hybrid_attn_head(
    const TriPiKvHybridCache *cache,
    uint32_t                  kv_head,
    const float              *q_f32,
    float                     scale,
    float                    *out_f32
) {
    if (!cache || !q_f32 || !out_f32 || kv_head >= cache->kv_heads) return -1;

    const uint32_t D = cache->head_dim;
    if (cache->len == 0u) {
        memset(out_f32, 0, (size_t)D * sizeof(float));
        return 0;
    }

    KvHybridExt ext;
    (void)kv_ext_snapshot(cache, &ext);

    float stack_qrot[TRIPI_KV_STACK_DIM_MAX];
    float stack_acc[TRIPI_KV_STACK_DIM_MAX];
    float *q_rot = NULL;
    float *acc   = (D <= TRIPI_KV_STACK_DIM_MAX)
        ? stack_acc
        : (float *)malloc((size_t)D * sizeof(float));
    if (!acc) return -2;
    memset(acc, 0, (size_t)D * sizeof(float));

    const int k_is_rot = kv_fmt_is_rotated(cache->k_cold_fmt);
    const int v_is_rot = kv_fmt_is_rotated(cache->v_cold_fmt);

    const float *q_cold = q_f32;
    if (cache->cold_len > 0u && k_is_rot) {
        q_rot = (D <= TRIPI_KV_STACK_DIM_MAX)
            ? stack_qrot
            : (float *)malloc((size_t)D * sizeof(float));
        if (!q_rot) {
            if (acc != stack_acc) free(acc);
            return -2;
        }
        memcpy(q_rot, q_f32, (size_t)D * sizeof(float));
        tripi_kv_had_rot_fwd(q_rot, (int)D);
        q_cold = q_rot;
    }

    float m = -INFINITY;
    float l = 0.0f;

    // 1. Cold compressed archive: logical [sink_cap .. sink_cap + cold_len - 1]
    //    Run first so cold V accumulates in rotated domain with a single rot_inv(acc).
    if (cache->cold_len > 0u) {
        const size_t k_head_off = (size_t)kv_head * cache->k_cold_head_stride;
        const size_t v_head_off = (size_t)kv_head * cache->v_cold_head_stride;
        for (uint32_t t = 0u; t < cache->cold_len; t++) {
            const uint8_t *kp = cache->k_cold_data + (size_t)t * cache->k_cold_token_stride + k_head_off;
            const uint8_t *vp = cache->v_cold_data + (size_t)t * cache->v_cold_token_stride + v_head_off;
            float s = scale * tripi_kv_had_dot_q_k(q_cold, kp, (int)D, cache->k_cold_fmt);
            float w;
            if (s > m) {
                float alpha = (l > 0.0f) ? expf(m - s) : 0.0f;
                for (uint32_t d = 0u; d < D; d++) acc[d] *= alpha;
                l = l * alpha + 1.0f;
                m = s;
                w = 1.0f;
            } else {
                w = expf(s - m);
                l += w;
            }
            tripi_kv_had_axpy_v(acc, w, vp, (int)D, cache->v_cold_fmt);
        }

        // Single inverse randomized Hadamard transform on accumulated cold V output
        if (v_is_rot) {
            tripi_kv_had_rot_inv(acc, (int)D);
        }
    }

    const size_t bf16_head_off = (size_t)kv_head * cache->hot_head_stride;

    // 2. Pinned exact BF16 attention sinks: logical [0 .. min(len, sink_cap) - 1]
    const uint32_t sink_len = (cache->len < ext.sink_cap) ? cache->len : ext.sink_cap;
    if (sink_len > 0u) {
        for (uint32_t t = 0u; t < sink_len; t++) {
            const uint16_t *kp = ext.k_sink_data + (size_t)t * cache->hot_token_stride + bf16_head_off;
            const uint16_t *vp = ext.v_sink_data + (size_t)t * cache->hot_token_stride + bf16_head_off;
            float s = scale * kv_dot_bf16(q_f32, kp, D);
            float w;
            if (s > m) {
                float alpha = (l > 0.0f) ? expf(m - s) : 0.0f;
                for (uint32_t d = 0u; d < D; d++) acc[d] *= alpha;
                l = l * alpha + 1.0f;
                m = s;
                w = 1.0f;
            } else {
                w = expf(s - m);
                l += w;
            }
            kv_axpy_bf16(acc, w, vp, D);
        }
    }

    // 3. Hot exact BF16 recent ring: logical [sink_cap + cold_len .. len - 1]
    const uint32_t non_sink_len = (cache->len > ext.sink_cap) ? (cache->len - ext.sink_cap) : 0u;
    if (non_sink_len > cache->cold_len) {
        for (uint32_t rel = cache->cold_len; rel < non_sink_len; rel++) {
            const uint32_t slot = rel % cache->recent_cap;
            const uint16_t *kp = cache->k_hot_data + (size_t)slot * cache->hot_token_stride + bf16_head_off;
            const uint16_t *vp = cache->v_hot_data + (size_t)slot * cache->hot_token_stride + bf16_head_off;
            float s = scale * kv_dot_bf16(q_f32, kp, D);
            float w;
            if (s > m) {
                float alpha = (l > 0.0f) ? expf(m - s) : 0.0f;
                for (uint32_t d = 0u; d < D; d++) acc[d] *= alpha;
                l = l * alpha + 1.0f;
                m = s;
                w = 1.0f;
            } else {
                w = expf(s - m);
                l += w;
            }
            kv_axpy_bf16(acc, w, vp, D);
        }
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (uint32_t d = 0u; d < D; d++) {
        out_f32[d] = acc[d] * inv_l;
    }

    if (q_rot && q_rot != stack_qrot) free(q_rot);
    if (acc != stack_acc) free(acc);
    return 0;
}

int tripi_kv_hybrid_rollback(TriPiKvHybridCache *cache, uint32_t new_len) {
    if (!cache || new_len > cache->len) return -1;
    KvHybridExt ext;
    (void)kv_ext_snapshot(cache, &ext);
    cache->len = new_len;
    uint32_t non_sink = (new_len > ext.sink_cap) ? (new_len - ext.sink_cap) : 0u;
    if (cache->cold_len > non_sink) {
        cache->cold_len = non_sink;
    }
    return 0;
}

int tripi_kv_hybrid_compact_rows(
    TriPiKvHybridCache *cache,
    uint32_t            base_pos,
    const int32_t      *src_offsets,
    uint32_t            n_keep
) {
    if (!cache || (!src_offsets && n_keep > 0u)) return -1;
    if (base_pos > cache->len) return -1;
    if ((uint64_t)base_pos + (uint64_t)n_keep > (uint64_t)cache->capacity_tokens) return -4;

    // Validate all offsets before modifying cache state
    for (uint32_t i = 0u; i < n_keep; i++) {
        int32_t off = src_offsets[i];
        if (off < 0 || (uint64_t)base_pos + (uint64_t)off >= (uint64_t)cache->len) {
            return -1;
        }
    }

    if (n_keep == 0u) {
        return tripi_kv_hybrid_rollback(cache, base_pos);
    }

    const size_t row_elems = cache->hot_token_stride;
    if ((size_t)n_keep > SIZE_MAX / row_elems) return -2;
    size_t total_elems = (size_t)n_keep * row_elems;
    if (total_elems > SIZE_MAX / sizeof(float)) return -2;

    float *tmp_k = (float *)malloc(total_elems * sizeof(float));
    float *tmp_v = (float *)malloc(total_elems * sizeof(float));
    if (!tmp_k || !tmp_v) {
        free(tmp_k);
        free(tmp_v);
        return -2;
    }

    int rc = 0;
    for (uint32_t i = 0u; i < n_keep; i++) {
        uint32_t src_pos = base_pos + (uint32_t)src_offsets[i];
        rc = tripi_kv_hybrid_read_row(
            cache, src_pos,
            tmp_k + (size_t)i * row_elems,
            tmp_v + (size_t)i * row_elems
        );
        if (rc != 0) break;
    }

    if (rc == 0) {
        tripi_kv_hybrid_rollback(cache, base_pos);
        for (uint32_t i = 0u; i < n_keep; i++) {
            rc = tripi_kv_hybrid_write_row(
                cache, base_pos + i,
                tmp_k + (size_t)i * row_elems,
                tmp_v + (size_t)i * row_elems
            );
            if (rc != 0) break;
        }
    }

    free(tmp_k);
    free(tmp_v);
    return rc;
}

size_t tripi_kv_hybrid_memory_bytes(const TriPiKvHybridCache *cache) {
    if (!cache) return 0u;
    KvHybridExt ext;
    (void)kv_ext_snapshot(cache, &ext);
    return ext.k_sink_bytes + ext.v_sink_bytes
         + cache->k_cold_bytes + cache->v_cold_bytes
         + cache->k_hot_bytes  + cache->v_hot_bytes;
}
