/*
 * tripi_kokoro.c - Real Pure-C11 Kokoro-82M TTS Engine + Self-Contained G2P.
 *
 * Pure GNU C11; strictly zero external dependencies (NO espeak-ng); zero abort()/exit();
 * thread-safe concurrent synthesis; ARMv9.2 NEON + TriPiExecutor acceleration with
 * exact portable x86_64 fallback.
 */
#define _GNU_SOURCE

#include "tripi_kokoro.h"
#include "tripi_kokoro_lexicon.inc"
#include "tripi_json.h"
#include "tripi_safetensors.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#define KK_PI 3.14159265358979323846
#define KK_MAX_VOICES 128u
#define KK_MAX_ALIGNED_FRAMES 16384u /* 16384 * 25ms = 409.6s safety cap */

/* Weak linkage for TriPiExecutor */
#if defined(__GNUC__)
extern __typeof__(tripi_executor_config_default)     tripi_executor_config_default     __attribute__((weak));
extern __typeof__(tripi_executor_create)             tripi_executor_create             __attribute__((weak));
extern __typeof__(tripi_executor_destroy)            tripi_executor_destroy            __attribute__((weak));
extern __typeof__(tripi_executor_dispatch)           tripi_executor_dispatch           __attribute__((weak));
extern __typeof__(tripi_executor_split_range)        tripi_executor_split_range        __attribute__((weak));
extern __typeof__(tripi_executor_get_active_threads) tripi_executor_get_active_threads __attribute__((weak));
#endif

static inline bool kk_executor_linked(void) {
    return (tripi_executor_config_default != NULL &&
            tripi_executor_create != NULL &&
            tripi_executor_destroy != NULL &&
            tripi_executor_dispatch != NULL &&
            tripi_executor_split_range != NULL &&
            tripi_executor_get_active_threads != NULL);
}

/* ============================================================================
 * Utilities, Memory & Math Primitives (NEON + Portable x86_64)
 * ============================================================================ */

static void set_err(char *err, size_t err_cap, const char *fmt, ...) {
    if (!err || err_cap == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, err_cap, fmt, ap);
    va_end(ap);
}

static void *kk_aligned_alloc(size_t bytes) {
    if (bytes > SIZE_MAX - 63u) return NULL;
    if (bytes == 0u) bytes = 64u;
    size_t sz = (bytes + 63u) & ~(size_t)63u;
    void *p = NULL;
    if (posix_memalign(&p, 64u, sz) != 0) return NULL;
    return p;
}

static inline float kk_sigmoid(float x) {
    if (x >= 0.0f) {
        float z = expf(-x);
        return 1.0f / (1.0f + z);
    } else {
        float z = expf(x);
        return z / (1.0f + z);
    }
}

static inline float kk_gelu_new(float x) {
    /* ALBERT default hidden_act = "gelu_new" */
    const float c = 0.7978845608028654f; /* sqrt(2/pi) */
    return 0.5f * x * (1.0f + tanhf(c * (x + 0.044715f * x * x * x)));
}

static inline float kk_leaky_relu(float x, float neg_slope) {
    return x >= 0.0f ? x : (x * neg_slope);
}

/* Runtime optimization knobs (read once at top-level synthesis entry, never inside workers). */
static bool kk_env_bf16_enabled(void) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
    const char *e = getenv("TRIPI_KOKORO_BF16");
    if (e && e[0]) {
        if (strcmp(e, "0") == 0 || strcasecmp(e, "off") == 0 ||
            strcasecmp(e, "false") == 0 || strcasecmp(e, "no") == 0) {
            return false;
        }
        return true;
    }
    return true;
#else
    return false;
#endif
}

static bool kk_env_exact_sin(void) {
    const char *e = getenv("TRIPI_KOKORO_EXACT_SIN");
    if (!e || !e[0]) return false;
    return (strcmp(e, "1") == 0 || strcasecmp(e, "on") == 0 ||
            strcasecmp(e, "true") == 0 || strcasecmp(e, "yes") == 0);
}

#if defined(__aarch64__) && defined(__ARM_NEON)
/* 5th-order Cephes minimax expf on [-ln2/2, ln2/2] (< 2e-7 relative error). */
static inline float32x4_t kk_fast_exp_f32x4(float32x4_t x) {
    const float32x4_t max_x  = vdupq_n_f32(88.3762626647949f);
    const float32x4_t min_x  = vdupq_n_f32(-87.3365447505531f);
    uint32x4_t underflow     = vcltq_f32(x, min_x);
    x = vmaxq_f32(vminq_f32(x, max_x), min_x);
    const float32x4_t log2e  = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
    float32x4_t fx = vrndnq_f32(vmulq_f32(x, log2e));
    float32x4_t z  = vfmsq_f32(vfmsq_f32(x, fx, ln2_hi), fx, ln2_lo);
    float32x4_t y  = vdupq_n_f32(1.9875691500e-4f);
    y = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), y, z);
    y = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), y, z);
    y = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), y, z);
    y = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), y, z);
    y = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), y, z);
    y = vfmaq_f32(z, y, vmulq_f32(z, z));
    y = vaddq_f32(y, vdupq_n_f32(1.0f));
    int32x4_t emm0 = vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127));
    float32x4_t pow2n = vreinterpretq_f32_s32(vshlq_n_s32(emm0, 23));
    return vbslq_f32(underflow, vdupq_n_f32(0.0f), vmulq_f32(y, pow2n));
}

static inline float32x4_t kk_sigmoid_f32x4(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    return vdivq_f32(one, vaddq_f32(one, kk_fast_exp_f32x4(vnegq_f32(x))));
}

static inline float32x4_t kk_tanh_f32x4(float32x4_t x) {
    const float32x4_t one  = vdupq_n_f32(1.0f);
    const float32x4_t mtwo = vdupq_n_f32(-2.0f);
    const float32x4_t ax   = vabsq_f32(x);
    float32x4_t e2  = kk_fast_exp_f32x4(vmulq_f32(mtwo, ax));
    float32x4_t mag = vdivq_f32(vsubq_f32(one, e2), vaddq_f32(one, e2));
    uint32x4_t sgn  = vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x80000000u));
    return vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(mag), sgn));
}

static inline float32x4_t kk_gelu_new_f32x4(float32x4_t x) {
    const float32x4_t k2  = vdupq_n_f32(-1.5957691216057308f); /* -2 * sqrt(2/pi) */
    const float32x4_t c   = vdupq_n_f32(0.044715f);
    const float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t x2  = vmulq_f32(x, x);
    float32x4_t arg = vmulq_f32(k2, vfmaq_f32(x, c, vmulq_f32(x2, x)));
    return vdivq_f32(x, vaddq_f32(one, kk_fast_exp_f32x4(arg)));
}

/* Cody-Waite 3-part pi/2 reduction + Cephes minimax sin/cos on [-pi/4, pi/4] (< 3e-7 error).
 * Safely falls back to libm sinf for |x| > 8192 or non-finite inputs. */
static inline float32x4_t kk_fast_sin_f32x4(float32x4_t x) {
    float max_a = vmaxvq_f32(vabsq_f32(x));
    if (!(max_a <= 8192.0f)) {
        float tmp[4];
        vst1q_f32(tmp, x);
        tmp[0] = sinf(tmp[0]); tmp[1] = sinf(tmp[1]);
        tmp[2] = sinf(tmp[2]); tmp[3] = sinf(tmp[3]);
        return vld1q_f32(tmp);
    }
    const float32x4_t inv_pio2 = vdupq_n_f32(0.63661977236758134308f);
    const float32x4_t dp1 = vdupq_n_f32(1.5703125f);
    const float32x4_t dp2 = vdupq_n_f32(4.837512969970703125e-4f);
    const float32x4_t dp3 = vdupq_n_f32(7.549789948768648e-8f);
    float32x4_t fn = vrndnq_f32(vmulq_f32(x, inv_pio2));
    int32x4_t   q  = vcvtq_s32_f32(fn);
    float32x4_t r  = vfmsq_f32(vfmsq_f32(vfmsq_f32(x, fn, dp1), fn, dp2), fn, dp3);
    float32x4_t r2 = vmulq_f32(r, r);
    /* Cephes sin(r) */
    float32x4_t sp = vdupq_n_f32(-1.9515295891e-4f);
    sp = vfmaq_f32(vdupq_n_f32(8.3321608736e-3f), sp, r2);
    sp = vfmaq_f32(vdupq_n_f32(-1.6666654611e-1f), sp, r2);
    float32x4_t s = vfmaq_f32(r, vmulq_f32(r, r2), sp);
    /* Cephes cos(r) */
    float32x4_t cp = vdupq_n_f32(2.443315711809948e-5f);
    cp = vfmaq_f32(vdupq_n_f32(-1.388731625493765e-3f), cp, r2);
    cp = vfmaq_f32(vdupq_n_f32(4.166664568298827e-2f), cp, r2);
    float32x4_t c = vfmaq_f32(vfmsq_f32(vdupq_n_f32(1.0f), vdupq_n_f32(0.5f), r2),
                              vmulq_f32(r2, r2), cp);
    uint32x4_t qu  = vreinterpretq_u32_s32(q);
    uint32x4_t odd = vtstq_u32(qu, vdupq_n_u32(1u));
    float32x4_t val = vbslq_f32(odd, c, s);
    uint32x4_t neg = vshlq_n_u32(vandq_u32(qu, vdupq_n_u32(2u)), 30);
    return vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(val), neg));
}

/* Fast sin(x)^2 for Snake1D (no sign flip needed!). */
static inline float32x4_t kk_fast_sin2_f32x4(float32x4_t x) {
    float max_a = vmaxvq_f32(vabsq_f32(x));
    if (!(max_a <= 8192.0f)) {
        float tmp[4];
        vst1q_f32(tmp, x);
        for (int i = 0; i < 4; i++) { float s = sinf(tmp[i]); tmp[i] = s * s; }
        return vld1q_f32(tmp);
    }
    const float32x4_t inv_pio2 = vdupq_n_f32(0.63661977236758134308f);
    const float32x4_t dp1 = vdupq_n_f32(1.5703125f);
    const float32x4_t dp2 = vdupq_n_f32(4.837512969970703125e-4f);
    const float32x4_t dp3 = vdupq_n_f32(7.549789948768648e-8f);
    float32x4_t fn = vrndnq_f32(vmulq_f32(x, inv_pio2));
    int32x4_t   q  = vcvtq_s32_f32(fn);
    float32x4_t r  = vfmsq_f32(vfmsq_f32(vfmsq_f32(x, fn, dp1), fn, dp2), fn, dp3);
    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t sp = vdupq_n_f32(-1.9515295891e-4f);
    sp = vfmaq_f32(vdupq_n_f32(8.3321608736e-3f), sp, r2);
    sp = vfmaq_f32(vdupq_n_f32(-1.6666654611e-1f), sp, r2);
    float32x4_t s = vfmaq_f32(r, vmulq_f32(r, r2), sp);
    float32x4_t cp = vdupq_n_f32(2.443315711809948e-5f);
    cp = vfmaq_f32(vdupq_n_f32(-1.388731625493765e-3f), cp, r2);
    cp = vfmaq_f32(vdupq_n_f32(4.166664568298827e-2f), cp, r2);
    float32x4_t c = vfmaq_f32(vfmsq_f32(vdupq_n_f32(1.0f), vdupq_n_f32(0.5f), r2),
                              vmulq_f32(r2, r2), cp);
    uint32x4_t odd = vtstq_u32(vreinterpretq_u32_s32(q), vdupq_n_u32(1u));
    float32x4_t val = vbslq_f32(odd, c, s);
    return vmulq_f32(val, val);
}
#else
static inline float kk_fast_exp_f32(float x) {
    if (x < -87.3365447505531f) return 0.0f;
    if (x > 88.3762626647949f)  x = 88.3762626647949f;
    float fx = rintf(x * 1.44269504088896341f);
    float z  = (x - fx * 0.693359375f) - fx * (-2.12194440e-4f);
    float y  = 1.9875691500e-4f;
    y = y * z + 1.3981999507e-3f;
    y = y * z + 8.3334519073e-3f;
    y = y * z + 4.1665795894e-2f;
    y = y * z + 1.6666665459e-1f;
    y = y * z + 5.0000001201e-1f;
    y = y * (z * z) + z + 1.0f;
    int32_t emm0 = (int32_t)fx + 127;
    uint32_t bits = (uint32_t)emm0 << 23;
    float pow2n = 0.0f;
    memcpy(&pow2n, &bits, 4u);
    return y * pow2n;
}

static inline float kk_fast_sin2_f32(float x) {
    if (!(fabsf(x) <= 8192.0f)) {
        float s = sinf(x);
        return s * s;
    }
    float fn = rintf(x * 0.63661977236758134308f);
    int32_t q = (int32_t)fn;
    float r = ((x - fn * 1.5703125f) - fn * 4.837512969970703125e-4f) - fn * 7.549789948768648e-8f;
    float r2 = r * r;
    float val;
    if ((q & 1) == 0) {
        float sp = (-1.9515295891e-4f * r2 + 8.3321608736e-3f) * r2 - 1.6666654611e-1f;
        val = r + r * r2 * sp;
    } else {
        float cp = (2.443315711809948e-5f * r2 - 1.388731625493765e-3f) * r2 + 4.166664568298827e-2f;
        val = (1.0f - 0.5f * r2) + (r2 * r2) * cp;
    }
    return val * val;
}
#endif

static inline void kk_dot_f32_4rows(const float * restrict w0, const float * restrict w1,
                                    const float * restrict w2, const float * restrict w3,
                                    const float * restrict x, uint32_t n, float out[4]) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
    float32x4_t c0 = vdupq_n_f32(0.0f), c1 = vdupq_n_f32(0.0f);
    float32x4_t d0 = vdupq_n_f32(0.0f), d1 = vdupq_n_f32(0.0f);
    uint32_t k = 0u;
    for (; k + 8u <= n; k += 8u) {
        float32x4_t xl = vld1q_f32(x + k), xh = vld1q_f32(x + k + 4u);
        a0 = vfmaq_f32(a0, vld1q_f32(w0 + k), xl); a1 = vfmaq_f32(a1, vld1q_f32(w0 + k + 4u), xh);
        b0 = vfmaq_f32(b0, vld1q_f32(w1 + k), xl); b1 = vfmaq_f32(b1, vld1q_f32(w1 + k + 4u), xh);
        c0 = vfmaq_f32(c0, vld1q_f32(w2 + k), xl); c1 = vfmaq_f32(c1, vld1q_f32(w2 + k + 4u), xh);
        d0 = vfmaq_f32(d0, vld1q_f32(w3 + k), xl); d1 = vfmaq_f32(d1, vld1q_f32(w3 + k + 4u), xh);
    }
    a0 = vaddq_f32(a0, a1); b0 = vaddq_f32(b0, b1);
    c0 = vaddq_f32(c0, c1); d0 = vaddq_f32(d0, d1);
    for (; k + 4u <= n; k += 4u) {
        float32x4_t xv = vld1q_f32(x + k);
        a0 = vfmaq_f32(a0, vld1q_f32(w0 + k), xv);
        b0 = vfmaq_f32(b0, vld1q_f32(w1 + k), xv);
        c0 = vfmaq_f32(c0, vld1q_f32(w2 + k), xv);
        d0 = vfmaq_f32(d0, vld1q_f32(w3 + k), xv);
    }
    float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(b0), s2 = vaddvq_f32(c0), s3 = vaddvq_f32(d0);
    for (; k < n; k++) {
        float xv = x[k];
        s0 += w0[k] * xv; s1 += w1[k] * xv; s2 += w2[k] * xv; s3 += w3[k] * xv;
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint32_t k = 0u; k < n; k++) {
        float xv = x[k];
        s0 += w0[k] * xv; s1 += w1[k] * xv; s2 += w2[k] * xv; s3 += w3[k] * xv;
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
#endif
}

static inline float kk_dot_f32(const float *a, const float *b, uint32_t n) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);
    uint32_t k = 0;
    for (; k + 16u <= n; k += 16u) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + k),       vld1q_f32(b + k));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + k + 4u),  vld1q_f32(b + k + 4u));
        acc2 = vfmaq_f32(acc2, vld1q_f32(a + k + 8u),  vld1q_f32(b + k + 8u));
        acc3 = vfmaq_f32(acc3, vld1q_f32(a + k + 12u), vld1q_f32(b + k + 12u));
    }
    acc0 = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    for (; k + 4u <= n; k += 4u) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + k), vld1q_f32(b + k));
    }
    float sum = vaddvq_f32(acc0);
    for (; k < n; k++) sum += a[k] * b[k];
    return sum;
#else
    float sum = 0.0f;
    for (uint32_t k = 0; k < n; k++) sum += a[k] * b[k];
    return sum;
#endif
}

/* ============================================================================
 * L1/L2-Blocked Linear GEMM (FP32 NEON 8x8 + BF16 BFMMLA + 4-row M=1 GEMV)
 * ============================================================================ */

typedef enum {
    KK_EPI_NONE     = 0,
    KK_EPI_ADD      = 1,
    KK_EPI_GELU_NEW = 2
} KkLinearEpi;

#define KK_GEMM_NC     32u
#define KK_GEMM_MC     32u
#define KK_GEMM_MB     256u
#define KK_GEMM_KC_F32 256u
#define KK_GEMM_KC_BF  512u
#define KK_WORK_SLOT_BYTES (160u * 1024u) /* 160 KiB aligned per worker slot */

static inline void kk_linear_epilogue_row(float * restrict dst, const float * restrict acc,
                                          const float * restrict bias, uint32_t nc,
                                          KkLinearEpi epi) {
    uint32_t j = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (epi == KK_EPI_NONE) {
        if (bias) {
            for (; j + 4u <= nc; j += 4u) vst1q_f32(dst + j, vaddq_f32(vld1q_f32(acc + j), vld1q_f32(bias + j)));
        } else {
            for (; j + 4u <= nc; j += 4u) vst1q_f32(dst + j, vld1q_f32(acc + j));
        }
    } else if (epi == KK_EPI_ADD) {
        if (bias) {
            for (; j + 4u <= nc; j += 4u) {
                float32x4_t v = vaddq_f32(vld1q_f32(acc + j), vld1q_f32(bias + j));
                vst1q_f32(dst + j, vaddq_f32(vld1q_f32(dst + j), v));
            }
        } else {
            for (; j + 4u <= nc; j += 4u) vst1q_f32(dst + j, vaddq_f32(vld1q_f32(dst + j), vld1q_f32(acc + j)));
        }
    } else {
        if (bias) {
            for (; j + 4u <= nc; j += 4u) vst1q_f32(dst + j, kk_gelu_new_f32x4(vaddq_f32(vld1q_f32(acc + j), vld1q_f32(bias + j))));
        } else {
            for (; j + 4u <= nc; j += 4u) vst1q_f32(dst + j, kk_gelu_new_f32x4(vld1q_f32(acc + j)));
        }
    }
#endif
    for (; j < nc; j++) {
        float v = bias ? (acc[j] + bias[j]) : acc[j];
        if (epi == KK_EPI_ADD) dst[j] += v;
        else if (epi == KK_EPI_GELU_NEW) dst[j] = kk_gelu_new(v);
        else dst[j] = v;
    }
}

static void kk_pack_w_f32_nr8(const float * restrict W, uint32_t cols, uint32_t n0, uint32_t nr,
                              uint32_t k0, uint32_t kc, float * restrict dst) {
    const float *r[8];
    for (uint32_t i = 0u; i < nr; i++) r[i] = W + (size_t)(n0 + i) * cols + k0;
    for (uint32_t k = 0u; k < kc; k++) {
        float *d = dst + (size_t)k * 8u;
        for (uint32_t i = 0u; i < nr; i++) d[i] = r[i][k];
        for (uint32_t i = nr; i < 8u; i++) d[i] = 0.0f;
    }
}

static void kk_ukernel_f32_8x8(const float * restrict x_panel, uint32_t x_stride,
                               const float * restrict w_panel, uint32_t kc,
                               float * restrict c_buf, uint32_t c_stride,
                               uint32_t mr, bool first_k) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (mr == 8u) {
        float32x4_t c00, c01, c10, c11, c20, c21, c30, c31;
        float32x4_t c40, c41, c50, c51, c60, c61, c70, c71;
        if (first_k) {
            c00 = c01 = c10 = c11 = c20 = c21 = c30 = c31 = vdupq_n_f32(0.0f);
            c40 = c41 = c50 = c51 = c60 = c61 = c70 = c71 = vdupq_n_f32(0.0f);
        } else {
            c00 = vld1q_f32(c_buf + (size_t)0 * c_stride); c01 = vld1q_f32(c_buf + (size_t)0 * c_stride + 4u);
            c10 = vld1q_f32(c_buf + (size_t)1 * c_stride); c11 = vld1q_f32(c_buf + (size_t)1 * c_stride + 4u);
            c20 = vld1q_f32(c_buf + (size_t)2 * c_stride); c21 = vld1q_f32(c_buf + (size_t)2 * c_stride + 4u);
            c30 = vld1q_f32(c_buf + (size_t)3 * c_stride); c31 = vld1q_f32(c_buf + (size_t)3 * c_stride + 4u);
            c40 = vld1q_f32(c_buf + (size_t)4 * c_stride); c41 = vld1q_f32(c_buf + (size_t)4 * c_stride + 4u);
            c50 = vld1q_f32(c_buf + (size_t)5 * c_stride); c51 = vld1q_f32(c_buf + (size_t)5 * c_stride + 4u);
            c60 = vld1q_f32(c_buf + (size_t)6 * c_stride); c61 = vld1q_f32(c_buf + (size_t)6 * c_stride + 4u);
            c70 = vld1q_f32(c_buf + (size_t)7 * c_stride); c71 = vld1q_f32(c_buf + (size_t)7 * c_stride + 4u);
        }
        const float *x0 = x_panel + (size_t)0 * x_stride, *x1 = x_panel + (size_t)1 * x_stride;
        const float *x2 = x_panel + (size_t)2 * x_stride, *x3 = x_panel + (size_t)3 * x_stride;
        const float *x4 = x_panel + (size_t)4 * x_stride, *x5 = x_panel + (size_t)5 * x_stride;
        const float *x6 = x_panel + (size_t)6 * x_stride, *x7 = x_panel + (size_t)7 * x_stride;
        const float *wp = w_panel;
        uint32_t k = 0u;
        for (; k + 4u <= kc; k += 4u) {
            float32x4_t v0 = vld1q_f32(x0 + k), v1 = vld1q_f32(x1 + k);
            float32x4_t v2 = vld1q_f32(x2 + k), v3 = vld1q_f32(x3 + k);
            float32x4_t v4 = vld1q_f32(x4 + k), v5 = vld1q_f32(x5 + k);
            float32x4_t v6 = vld1q_f32(x6 + k), v7 = vld1q_f32(x7 + k);
            #define KK_F32_8X8_STEP(LANE) do { \
                float32x4_t wl = vld1q_f32(wp), wh = vld1q_f32(wp + 4u); wp += 8u; \
                c00 = vfmaq_laneq_f32(c00, wl, v0, LANE); c01 = vfmaq_laneq_f32(c01, wh, v0, LANE); \
                c10 = vfmaq_laneq_f32(c10, wl, v1, LANE); c11 = vfmaq_laneq_f32(c11, wh, v1, LANE); \
                c20 = vfmaq_laneq_f32(c20, wl, v2, LANE); c21 = vfmaq_laneq_f32(c21, wh, v2, LANE); \
                c30 = vfmaq_laneq_f32(c30, wl, v3, LANE); c31 = vfmaq_laneq_f32(c31, wh, v3, LANE); \
                c40 = vfmaq_laneq_f32(c40, wl, v4, LANE); c41 = vfmaq_laneq_f32(c41, wh, v4, LANE); \
                c50 = vfmaq_laneq_f32(c50, wl, v5, LANE); c51 = vfmaq_laneq_f32(c51, wh, v5, LANE); \
                c60 = vfmaq_laneq_f32(c60, wl, v6, LANE); c61 = vfmaq_laneq_f32(c61, wh, v6, LANE); \
                c70 = vfmaq_laneq_f32(c70, wl, v7, LANE); c71 = vfmaq_laneq_f32(c71, wh, v7, LANE); \
            } while (0)
            KK_F32_8X8_STEP(0); KK_F32_8X8_STEP(1); KK_F32_8X8_STEP(2); KK_F32_8X8_STEP(3);
            #undef KK_F32_8X8_STEP
        }
        for (; k < kc; k++) {
            float32x4_t wl = vld1q_f32(wp), wh = vld1q_f32(wp + 4u); wp += 8u;
            c00 = vfmaq_n_f32(c00, wl, x0[k]); c01 = vfmaq_n_f32(c01, wh, x0[k]);
            c10 = vfmaq_n_f32(c10, wl, x1[k]); c11 = vfmaq_n_f32(c11, wh, x1[k]);
            c20 = vfmaq_n_f32(c20, wl, x2[k]); c21 = vfmaq_n_f32(c21, wh, x2[k]);
            c30 = vfmaq_n_f32(c30, wl, x3[k]); c31 = vfmaq_n_f32(c31, wh, x3[k]);
            c40 = vfmaq_n_f32(c40, wl, x4[k]); c41 = vfmaq_n_f32(c41, wh, x4[k]);
            c50 = vfmaq_n_f32(c50, wl, x5[k]); c51 = vfmaq_n_f32(c51, wh, x5[k]);
            c60 = vfmaq_n_f32(c60, wl, x6[k]); c61 = vfmaq_n_f32(c61, wh, x6[k]);
            c70 = vfmaq_n_f32(c70, wl, x7[k]); c71 = vfmaq_n_f32(c71, wh, x7[k]);
        }
        vst1q_f32(c_buf + (size_t)0 * c_stride, c00); vst1q_f32(c_buf + (size_t)0 * c_stride + 4u, c01);
        vst1q_f32(c_buf + (size_t)1 * c_stride, c10); vst1q_f32(c_buf + (size_t)1 * c_stride + 4u, c11);
        vst1q_f32(c_buf + (size_t)2 * c_stride, c20); vst1q_f32(c_buf + (size_t)2 * c_stride + 4u, c21);
        vst1q_f32(c_buf + (size_t)3 * c_stride, c30); vst1q_f32(c_buf + (size_t)3 * c_stride + 4u, c31);
        vst1q_f32(c_buf + (size_t)4 * c_stride, c40); vst1q_f32(c_buf + (size_t)4 * c_stride + 4u, c41);
        vst1q_f32(c_buf + (size_t)5 * c_stride, c50); vst1q_f32(c_buf + (size_t)5 * c_stride + 4u, c51);
        vst1q_f32(c_buf + (size_t)6 * c_stride, c60); vst1q_f32(c_buf + (size_t)6 * c_stride + 4u, c61);
        vst1q_f32(c_buf + (size_t)7 * c_stride, c70); vst1q_f32(c_buf + (size_t)7 * c_stride + 4u, c71);
        return;
    }
    for (uint32_t m = 0u; m < mr; m++) {
        float32x4_t a0 = first_k ? vdupq_n_f32(0.0f) : vld1q_f32(c_buf + (size_t)m * c_stride);
        float32x4_t a1 = first_k ? vdupq_n_f32(0.0f) : vld1q_f32(c_buf + (size_t)m * c_stride + 4u);
        const float *xm = x_panel + (size_t)m * x_stride;
        const float *wp = w_panel;
        for (uint32_t k = 0u; k < kc; k++) {
            a0 = vfmaq_n_f32(a0, vld1q_f32(wp), xm[k]);
            a1 = vfmaq_n_f32(a1, vld1q_f32(wp + 4u), xm[k]);
            wp += 8u;
        }
        vst1q_f32(c_buf + (size_t)m * c_stride, a0);
        vst1q_f32(c_buf + (size_t)m * c_stride + 4u, a1);
    }
#else
    for (uint32_t m = 0u; m < mr; m++) {
        float *cm = c_buf + (size_t)m * c_stride;
        float acc[8];
        if (first_k) { for (int j = 0; j < 8; j++) acc[j] = 0.0f; }
        else         { for (int j = 0; j < 8; j++) acc[j] = cm[j]; }
        const float *xm = x_panel + (size_t)m * x_stride;
        const float *wp = w_panel;
        for (uint32_t k = 0u; k < kc; k++) {
            float xv = xm[k];
            for (int j = 0; j < 8; j++) acc[j] += wp[j] * xv;
            wp += 8u;
        }
        for (int j = 0; j < 8; j++) cm[j] = acc[j];
    }
#endif
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
static void kk_pack_rows_bf16_8(const float * restrict src, size_t stride,
                                uint32_t r0_base, uint32_t nr,
                                uint32_t k0, uint32_t kc, bfloat16_t * restrict dst) {
    const uint32_t nk4 = (kc + 3u) / 4u;
    for (uint32_t p = 0u; p < 4u; p++) {
        uint32_t r0 = p * 2u, r1 = r0 + 1u;
        const float *p0 = (r0 < nr) ? (src + (size_t)(r0_base + r0) * stride + k0) : NULL;
        const float *p1 = (r1 < nr) ? (src + (size_t)(r0_base + r1) * stride + k0) : NULL;
        uint32_t g = 0u;
        for (; g * 4u + 4u <= kc; g++) {
            float32x4_t v0 = p0 ? vld1q_f32(p0 + g * 4u) : vdupq_n_f32(0.0f);
            float32x4_t v1 = p1 ? vld1q_f32(p1 + g * 4u) : vdupq_n_f32(0.0f);
            vst1q_bf16(dst + ((size_t)g * 4u + p) * 8u, vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(v0), v1));
        }
        if (g < nk4) {
            float t0[4] = {0,0,0,0}, t1[4] = {0,0,0,0};
            uint32_t rem = kc - g * 4u;
            for (uint32_t i = 0u; i < rem; i++) {
                if (p0) t0[i] = p0[g * 4u + i];
                if (p1) t1[i] = p1[g * 4u + i];
            }
            vst1q_bf16(dst + ((size_t)g * 4u + p) * 8u,
                       vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(vld1q_f32(t0)), vld1q_f32(t1)));
        }
    }
}

/* 8x8 BFMMLA microkernel storing row-major C[mr, 8] (used by kk_linear_ex). */
static void kk_ukernel_bf16_8x8_rm(const bfloat16_t * restrict x_panel,
                                   const bfloat16_t * restrict w_panel,
                                   uint32_t nk4, float * restrict c_buf,
                                   uint32_t c_stride, uint32_t mr, bool first_k) {
    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
    float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
    float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
    float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);
    const bfloat16_t *wp = w_panel, *xp = x_panel;
    for (uint32_t g = 0u; g < nk4; g++) {
        bfloat16x8_t w0 = vld1q_bf16(wp + 0u),  w1 = vld1q_bf16(wp + 8u);
        bfloat16x8_t w2 = vld1q_bf16(wp + 16u), w3 = vld1q_bf16(wp + 24u);
        bfloat16x8_t x0 = vld1q_bf16(xp + 0u),  x1 = vld1q_bf16(xp + 8u);
        bfloat16x8_t x2 = vld1q_bf16(xp + 16u), x3 = vld1q_bf16(xp + 24u);
        wp += 32u; xp += 32u;
        c00 = vbfmmlaq_f32(c00, w0, x0); c01 = vbfmmlaq_f32(c01, w0, x1);
        c02 = vbfmmlaq_f32(c02, w0, x2); c03 = vbfmmlaq_f32(c03, w0, x3);
        c10 = vbfmmlaq_f32(c10, w1, x0); c11 = vbfmmlaq_f32(c11, w1, x1);
        c12 = vbfmmlaq_f32(c12, w1, x2); c13 = vbfmmlaq_f32(c13, w1, x3);
        c20 = vbfmmlaq_f32(c20, w2, x0); c21 = vbfmmlaq_f32(c21, w2, x1);
        c22 = vbfmmlaq_f32(c22, w2, x2); c23 = vbfmmlaq_f32(c23, w2, x3);
        c30 = vbfmmlaq_f32(c30, w3, x0); c31 = vbfmmlaq_f32(c31, w3, x1);
        c32 = vbfmmlaq_f32(c32, w3, x2); c33 = vbfmmlaq_f32(c33, w3, x3);
    }
    float32x4_t acc[4][4] = {
        { c00, c10, c20, c30 }, { c01, c11, c21, c31 },
        { c02, c12, c22, c32 }, { c03, c13, c23, c33 }
    };
    for (uint32_t xi = 0u; xi < 4u; xi++) {
        uint32_t me = xi * 2u;
        if (me >= mr) break;
        float32x4_t lo0 = vuzp1q_f32(acc[xi][0], acc[xi][1]);
        float32x4_t hi0 = vuzp1q_f32(acc[xi][2], acc[xi][3]);
        float *cm0 = c_buf + (size_t)me * c_stride;
        if (first_k) { vst1q_f32(cm0, lo0); vst1q_f32(cm0 + 4u, hi0); }
        else { vst1q_f32(cm0, vaddq_f32(vld1q_f32(cm0), lo0)); vst1q_f32(cm0 + 4u, vaddq_f32(vld1q_f32(cm0 + 4u), hi0)); }
        if (me + 1u < mr) {
            float32x4_t lo1 = vuzp2q_f32(acc[xi][0], acc[xi][1]);
            float32x4_t hi1 = vuzp2q_f32(acc[xi][2], acc[xi][3]);
            float *cm1 = c_buf + (size_t)(me + 1u) * c_stride;
            if (first_k) { vst1q_f32(cm1, lo1); vst1q_f32(cm1 + 4u, hi1); }
            else { vst1q_f32(cm1, vaddq_f32(vld1q_f32(cm1), lo1)); vst1q_f32(cm1 + 4u, vaddq_f32(vld1q_f32(cm1 + 4u), hi1)); }
        }
    }
}

/* 8x8 BFMMLA microkernel storing channel-major Y[nr<=8, tr<=8] (zero extra transpose for Conv1d!). */
static void kk_ukernel_bf16_8x8_cm(const bfloat16_t * restrict x_panel,
                                   const bfloat16_t * restrict w_panel,
                                   uint32_t nk4, float * restrict y_cm,
                                   uint32_t y_stride, uint32_t nr, bool first_k) {
    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
    float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
    float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
    float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);
    const bfloat16_t *wp = w_panel, *xp = x_panel;
    for (uint32_t g = 0u; g < nk4; g++) {
        bfloat16x8_t w0 = vld1q_bf16(wp + 0u),  w1 = vld1q_bf16(wp + 8u);
        bfloat16x8_t w2 = vld1q_bf16(wp + 16u), w3 = vld1q_bf16(wp + 24u);
        bfloat16x8_t x0 = vld1q_bf16(xp + 0u),  x1 = vld1q_bf16(xp + 8u);
        bfloat16x8_t x2 = vld1q_bf16(xp + 16u), x3 = vld1q_bf16(xp + 24u);
        wp += 32u; xp += 32u;
        c00 = vbfmmlaq_f32(c00, w0, x0); c01 = vbfmmlaq_f32(c01, w0, x1);
        c02 = vbfmmlaq_f32(c02, w0, x2); c03 = vbfmmlaq_f32(c03, w0, x3);
        c10 = vbfmmlaq_f32(c10, w1, x0); c11 = vbfmmlaq_f32(c11, w1, x1);
        c12 = vbfmmlaq_f32(c12, w1, x2); c13 = vbfmmlaq_f32(c13, w1, x3);
        c20 = vbfmmlaq_f32(c20, w2, x0); c21 = vbfmmlaq_f32(c21, w2, x1);
        c22 = vbfmmlaq_f32(c22, w2, x2); c23 = vbfmmlaq_f32(c23, w2, x3);
        c30 = vbfmmlaq_f32(c30, w3, x0); c31 = vbfmmlaq_f32(c31, w3, x1);
        c32 = vbfmmlaq_f32(c32, w3, x2); c33 = vbfmmlaq_f32(c33, w3, x3);
    }
    /* Each c_ij = [oc(2i)t(2j), oc(2i)t(2j+1), oc(2i+1)t(2j), oc(2i+1)t(2j+1)].
     * Low halves directly form oc(2i)[t0..t7], high halves form oc(2i+1)[t0..t7]! */
    float32x4_t rows_w[4][4] = {
        { c00, c01, c02, c03 }, { c10, c11, c12, c13 },
        { c20, c21, c22, c23 }, { c30, c31, c32, c33 }
    };
    for (uint32_t wi = 0u; wi < 4u; wi++) {
        uint32_t oc0 = wi * 2u;
        if (oc0 >= nr) break;
        float32x4_t v_lo = vcombine_f32(vget_low_f32(rows_w[wi][0]), vget_low_f32(rows_w[wi][1]));
        float32x4_t v_hi = vcombine_f32(vget_low_f32(rows_w[wi][2]), vget_low_f32(rows_w[wi][3]));
        float *y0 = y_cm + (size_t)oc0 * y_stride;
        if (first_k) { vst1q_f32(y0, v_lo); vst1q_f32(y0 + 4u, v_hi); }
        else { vst1q_f32(y0, vaddq_f32(vld1q_f32(y0), v_lo)); vst1q_f32(y0 + 4u, vaddq_f32(vld1q_f32(y0 + 4u), v_hi)); }
        if (oc0 + 1u < nr) {
            float32x4_t u_lo = vcombine_f32(vget_high_f32(rows_w[wi][0]), vget_high_f32(rows_w[wi][1]));
            float32x4_t u_hi = vcombine_f32(vget_high_f32(rows_w[wi][2]), vget_high_f32(rows_w[wi][3]));
            float *y1 = y_cm + (size_t)(oc0 + 1u) * y_stride;
            if (first_k) { vst1q_f32(y1, u_lo); vst1q_f32(y1 + 4u, u_hi); }
            else { vst1q_f32(y1, vaddq_f32(vld1q_f32(y1), u_lo)); vst1q_f32(y1 + 4u, vaddq_f32(vld1q_f32(y1 + 4u), u_hi)); }
        }
    }
}
#endif

typedef struct {
    const float   *W;    /* [out_dim, in_dim] */
    const float   *b;    /* [out_dim] or NULL */
    const float   *X;    /* [M, in_dim] */
    float         *Y;    /* [M, out_dim] */
    uint32_t       M;
    uint32_t       out_dim;
    uint32_t       in_dim;
    KkLinearEpi    epi;
    bool           use_bf16;
    uint8_t       *worker_buf;
    int            scratch_slots;
    TriPiExecutor *ex;
} KkLinearTask;

static void kk_linear_worker(int tid, int nt, void *ctx) {
    KkLinearTask *t = (KkLinearTask *)ctx;
    int lo = 0, hi = (int)t->out_dim;
    if (nt > 1 && t->ex && kk_executor_linked()) {
        int align = (t->M >= 2u && t->out_dim >= 8u) ? 8 : 4;
        if ((int)t->out_dim < align * nt) align = 1;
        tripi_executor_split_range(t->ex, tid, nt, (int)t->out_dim, align, &lo, &hi);
    }
    if (lo >= hi) return;

    const uint32_t M       = t->M;
    const uint32_t in_dim  = t->in_dim;
    const uint32_t out_dim = t->out_dim;

    if (M == 1u) {
        int o = lo;
        for (; o + 4 <= hi; o += 4) {
            float o4[4];
            kk_dot_f32_4rows(t->W + (size_t)(o + 0) * in_dim, t->W + (size_t)(o + 1) * in_dim,
                             t->W + (size_t)(o + 2) * in_dim, t->W + (size_t)(o + 3) * in_dim,
                             t->X, in_dim, o4);
            kk_linear_epilogue_row(t->Y + o, o4, t->b ? (t->b + o) : NULL, 4u, t->epi);
        }
        for (; o < hi; o++) {
            float v = kk_dot_f32(t->W + (size_t)o * in_dim, t->X, in_dim);
            kk_linear_epilogue_row(t->Y + o, &v, t->b ? (t->b + o) : NULL, 1u, t->epi);
        }
        return;
    }

    uint8_t *slot_mem = NULL;
    uint8_t *owned_slot = NULL;
    if (t->worker_buf && tid >= 0 && tid < t->scratch_slots) {
        slot_mem = t->worker_buf + (size_t)tid * KK_WORK_SLOT_BYTES;
    } else {
        owned_slot = (uint8_t *)kk_aligned_alloc(KK_WORK_SLOT_BYTES);
        slot_mem = owned_slot;
    }
    if (!slot_mem) {
        for (uint32_t m = 0u; m < M; m++) {
            const float *xm = t->X + (size_t)m * in_dim;
            float *ym = t->Y + (size_t)m * out_dim;
            for (int o = lo; o < hi; o++) {
                float v = kk_dot_f32(t->W + (size_t)o * in_dim, xm, in_dim);
                kk_linear_epilogue_row(ym + o, &v, t->b ? (t->b + o) : NULL, 1u, t->epi);
            }
        }
        return;
    }

    void  *pack_w_raw = slot_mem;
    void  *pack_x_raw = slot_mem + 32u * 1024u;
    float *y_local    = (float *)(slot_mem + 64u * 1024u);

#if defined(__aarch64__) && defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
    if (t->use_bf16 && M >= 16u && in_dim >= 32u) {
        bfloat16_t *pack_w = (bfloat16_t *)pack_w_raw;
        bfloat16_t *pack_x = (bfloat16_t *)pack_x_raw;
        for (uint32_t m_out = 0u; m_out < M; m_out += KK_GEMM_MB) {
            uint32_t mb = (M - m_out < KK_GEMM_MB) ? (M - m_out) : KK_GEMM_MB;
            for (uint32_t n0 = (uint32_t)lo; n0 < (uint32_t)hi; n0 += KK_GEMM_NC) {
                uint32_t nc = ((uint32_t)hi - n0 < KK_GEMM_NC) ? ((uint32_t)hi - n0) : KK_GEMM_NC;
                uint32_t nc_pad = (nc + 7u) & ~7u;
                for (uint32_t k0 = 0u; k0 < in_dim; k0 += KK_GEMM_KC_BF) {
                    uint32_t kc = (in_dim - k0 < KK_GEMM_KC_BF) ? (in_dim - k0) : KK_GEMM_KC_BF;
                    uint32_t nk4 = (kc + 3u) / 4u;
                    const size_t strip = (size_t)nk4 * 32u;
                    for (uint32_t nr_off = 0u; nr_off < nc; nr_off += 8u) {
                        uint32_t nr = (nc - nr_off < 8u) ? (nc - nr_off) : 8u;
                        kk_pack_rows_bf16_8(t->W, in_dim, n0 + nr_off, nr, k0, kc,
                                            pack_w + (size_t)(nr_off / 8u) * strip);
                    }
                    bool first_k = (k0 == 0u);
                    for (uint32_t mc_off = 0u; mc_off < mb; mc_off += KK_GEMM_MC) {
                        uint32_t mc = (mb - mc_off < KK_GEMM_MC) ? (mb - mc_off) : KK_GEMM_MC;
                        for (uint32_t mr_off = 0u; mr_off < mc; mr_off += 8u) {
                            uint32_t mr = (mc - mr_off < 8u) ? (mc - mr_off) : 8u;
                            kk_pack_rows_bf16_8(t->X, in_dim, m_out + mc_off + mr_off, mr, k0, kc,
                                                pack_x + (size_t)(mr_off / 8u) * strip);
                        }
                        for (uint32_t nr_off = 0u; nr_off < nc; nr_off += 8u) {
                            const bfloat16_t *wp = pack_w + (size_t)(nr_off / 8u) * strip;
                            for (uint32_t mr_off = 0u; mr_off < mc; mr_off += 8u) {
                                uint32_t mr = (mc - mr_off < 8u) ? (mc - mr_off) : 8u;
                                kk_ukernel_bf16_8x8_rm(pack_x + (size_t)(mr_off / 8u) * strip, wp, nk4,
                                                       y_local + (size_t)(mc_off + mr_off) * nc_pad + nr_off,
                                                       nc_pad, mr, first_k);
                            }
                        }
                    }
                }
                const float *bn = t->b ? (t->b + n0) : NULL;
                for (uint32_t mi = 0u; mi < mb; mi++) {
                    kk_linear_epilogue_row(t->Y + (size_t)(m_out + mi) * out_dim + n0,
                                           y_local + (size_t)mi * nc_pad, bn, nc, t->epi);
                }
            }
        }
        free(owned_slot);
        return;
    }
#endif

    float *pack_w = (float *)pack_w_raw;
    float *pack_x = (float *)pack_x_raw;
    for (uint32_t m_out = 0u; m_out < M; m_out += KK_GEMM_MB) {
        uint32_t mb = (M - m_out < KK_GEMM_MB) ? (M - m_out) : KK_GEMM_MB;
        for (uint32_t n0 = (uint32_t)lo; n0 < (uint32_t)hi; n0 += KK_GEMM_NC) {
            uint32_t nc = ((uint32_t)hi - n0 < KK_GEMM_NC) ? ((uint32_t)hi - n0) : KK_GEMM_NC;
            uint32_t nc_pad = (nc + 7u) & ~7u;
            for (uint32_t k0 = 0u; k0 < in_dim; k0 += KK_GEMM_KC_F32) {
                uint32_t kc = (in_dim - k0 < KK_GEMM_KC_F32) ? (in_dim - k0) : KK_GEMM_KC_F32;
                const size_t strip = (size_t)kc * 8u;
                for (uint32_t nr_off = 0u; nr_off < nc; nr_off += 8u) {
                    uint32_t nr = (nc - nr_off < 8u) ? (nc - nr_off) : 8u;
                    kk_pack_w_f32_nr8(t->W, in_dim, n0 + nr_off, nr, k0, kc,
                                      pack_w + (size_t)(nr_off / 8u) * strip);
                }
                bool first_k = (k0 == 0u);
                for (uint32_t mc_off = 0u; mc_off < mb; mc_off += KK_GEMM_MC) {
                    uint32_t mc = (mb - mc_off < KK_GEMM_MC) ? (mb - mc_off) : KK_GEMM_MC;
                    for (uint32_t mi = 0u; mi < mc; mi++) {
                        memcpy(pack_x + (size_t)mi * kc,
                               t->X + (size_t)(m_out + mc_off + mi) * in_dim + k0,
                               (size_t)kc * sizeof(float));
                    }
                    for (uint32_t nr_off = 0u; nr_off < nc; nr_off += 8u) {
                        const float *wp = pack_w + (size_t)(nr_off / 8u) * strip;
                        for (uint32_t mr_off = 0u; mr_off < mc; mr_off += 8u) {
                            uint32_t mr = (mc - mr_off < 8u) ? (mc - mr_off) : 8u;
                            kk_ukernel_f32_8x8(pack_x + (size_t)mr_off * kc, kc, wp, kc,
                                               y_local + (size_t)(mc_off + mr_off) * nc_pad + nr_off,
                                               nc_pad, mr, first_k);
                        }
                    }
                }
            }
            const float *bn = t->b ? (t->b + n0) : NULL;
            for (uint32_t mi = 0u; mi < mb; mi++) {
                kk_linear_epilogue_row(t->Y + (size_t)(m_out + mi) * out_dim + n0,
                                       y_local + (size_t)mi * nc_pad, bn, nc, t->epi);
            }
        }
    }
    free(owned_slot);
}

static void kk_linear_ex(TriPiExecutor *ex, const float *W, const float *b,
                         const float *X, uint32_t M, uint32_t in_dim, uint32_t out_dim,
                         float *Y, KkLinearEpi epi, bool use_bf16) {
    if (!W || !X || !Y || M == 0u || in_dim == 0u || out_dim == 0u) return;
    const bool use_par = (ex && kk_executor_linked() &&
                          tripi_executor_get_active_threads(ex) > 1 &&
                          (uint64_t)M * (uint64_t)out_dim * (uint64_t)in_dim >= 32768ULL);
    uint8_t *wbuf = NULL;
    int slots = 0;
    if (M >= 2u) {
        slots = use_par ? TRIPI_EXEC_MAX_THREADS : 1;
        wbuf = (uint8_t *)kk_aligned_alloc((size_t)slots * KK_WORK_SLOT_BYTES);
    }
    KkLinearTask task = { W, b, X, Y, M, out_dim, in_dim, epi, use_bf16, wbuf, wbuf ? slots : 0, ex };
    if (use_par) {
        tripi_executor_dispatch(ex, kk_linear_worker, &task);
    } else {
        kk_linear_worker(0, 1, &task);
    }
    free(wbuf);
}

/* Default wrapper stays exact FP32 (used by acoustic/duration/F0 frontend);
 * heavy decoder/vocoder call sites opt into BF16 via kk_linear_ex/kk_conv1d_ex. */
static void kk_linear(TriPiExecutor *ex, const float *W, const float *b,
                      const float *X, uint32_t M, uint32_t in_dim, uint32_t out_dim, float *Y) {
    kk_linear_ex(ex, W, b, X, M, in_dim, out_dim, Y, KK_EPI_NONE, false);
}

/* ============================================================================
 * L1-Tiled Register-Blocked Conv1d (Tier 2 FP32 8x8 + Tier 3 BF16 BFMMLA)
 * Channel-major: X [C_in, T_in], W [C_out, C_in, K], b [C_out], Y [C_out, T_out].
 * ============================================================================ */

typedef enum {
    KK_CONV_EPI_NONE = 0,
    KK_CONV_EPI_ADD  = 1 /* Y += conv(X) + b (fuses generator residual add!) */
} KkConvEpi;

typedef struct {
    const float   *X;
    const float   *W;
    const float   *b;
    float         *Y;
    uint32_t       C_in, C_out, T_in, T_out, K, stride, pad, dilation;
    KkConvEpi      epi;
    uint8_t       *worker_buf;
    int            scratch_slots;
    TriPiExecutor *ex;
} KkConv1dTask;

/* Pack W[oc0..oc0+nr-1, ic0..ic0+ic_cnt-1, 0..K-1] into [ic_cnt * K, 8] FP32. */
static void kk_conv1d_pack_w_nr8(const float * restrict W, uint32_t C_in, uint32_t K,
                                 uint32_t oc0, uint32_t nr, uint32_t ic0, uint32_t ic_cnt,
                                 float * restrict dst) {
    const size_t oc_stride = (size_t)C_in * K;
    const float *wr[8];
    for (uint32_t o = 0u; o < nr; o++) {
        wr[o] = W + (size_t)(oc0 + o) * oc_stride + (size_t)ic0 * K;
    }
    const uint32_t ntaps = ic_cnt * K;
    for (uint32_t p = 0u; p < ntaps; p++) {
        float *d = dst + (size_t)p * 8u;
        for (uint32_t o = 0u; o < nr; o++) d[o] = wr[o][p];
        for (uint32_t o = nr; o < 8u; o++) d[o] = 0.0f;
    }
}

/* Direct FP32 register-tiled interior microkernel: 8 output channels x 8 contiguous time steps
 * held 100% in 16 NEON registers across the entire (ic, k) reduction (zero output R/W traffic!). */
static void kk_conv1d_f32_8x8_interior(const float * restrict X, uint32_t T_in,
                                       const float * restrict w_pack,
                                       uint32_t ic0, uint32_t ic_cnt, uint32_t K,
                                       int64_t pad, int64_t dil, uint32_t t0,
                                       float * restrict Y, uint32_t T_out,
                                       uint32_t oc0, uint32_t nr,
                                       const float * restrict bias,
                                       bool first_ic, bool last_ic, KkConvEpi epi) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t c0a, c0b, c1a, c1b, c2a, c2b, c3a, c3b;
    float32x4_t c4a, c4b, c5a, c5b, c6a, c6b, c7a, c7b;
    if (first_ic) {
        c0a = c0b = vdupq_n_f32((bias && 0u < nr) ? bias[oc0 + 0u] : 0.0f);
        c1a = c1b = vdupq_n_f32((bias && 1u < nr) ? bias[oc0 + 1u] : 0.0f);
        c2a = c2b = vdupq_n_f32((bias && 2u < nr) ? bias[oc0 + 2u] : 0.0f);
        c3a = c3b = vdupq_n_f32((bias && 3u < nr) ? bias[oc0 + 3u] : 0.0f);
        c4a = c4b = vdupq_n_f32((bias && 4u < nr) ? bias[oc0 + 4u] : 0.0f);
        c5a = c5b = vdupq_n_f32((bias && 5u < nr) ? bias[oc0 + 5u] : 0.0f);
        c6a = c6b = vdupq_n_f32((bias && 6u < nr) ? bias[oc0 + 6u] : 0.0f);
        c7a = c7b = vdupq_n_f32((bias && 7u < nr) ? bias[oc0 + 7u] : 0.0f);
        if (epi == KK_CONV_EPI_ADD) {
            if (0u < nr) { c0a = vaddq_f32(c0a, vld1q_f32(Y + (size_t)(oc0 + 0u) * T_out + t0)); c0b = vaddq_f32(c0b, vld1q_f32(Y + (size_t)(oc0 + 0u) * T_out + t0 + 4u)); }
            if (1u < nr) { c1a = vaddq_f32(c1a, vld1q_f32(Y + (size_t)(oc0 + 1u) * T_out + t0)); c1b = vaddq_f32(c1b, vld1q_f32(Y + (size_t)(oc0 + 1u) * T_out + t0 + 4u)); }
            if (2u < nr) { c2a = vaddq_f32(c2a, vld1q_f32(Y + (size_t)(oc0 + 2u) * T_out + t0)); c2b = vaddq_f32(c2b, vld1q_f32(Y + (size_t)(oc0 + 2u) * T_out + t0 + 4u)); }
            if (3u < nr) { c3a = vaddq_f32(c3a, vld1q_f32(Y + (size_t)(oc0 + 3u) * T_out + t0)); c3b = vaddq_f32(c3b, vld1q_f32(Y + (size_t)(oc0 + 3u) * T_out + t0 + 4u)); }
            if (4u < nr) { c4a = vaddq_f32(c4a, vld1q_f32(Y + (size_t)(oc0 + 4u) * T_out + t0)); c4b = vaddq_f32(c4b, vld1q_f32(Y + (size_t)(oc0 + 4u) * T_out + t0 + 4u)); }
            if (5u < nr) { c5a = vaddq_f32(c5a, vld1q_f32(Y + (size_t)(oc0 + 5u) * T_out + t0)); c5b = vaddq_f32(c5b, vld1q_f32(Y + (size_t)(oc0 + 5u) * T_out + t0 + 4u)); }
            if (6u < nr) { c6a = vaddq_f32(c6a, vld1q_f32(Y + (size_t)(oc0 + 6u) * T_out + t0)); c6b = vaddq_f32(c6b, vld1q_f32(Y + (size_t)(oc0 + 6u) * T_out + t0 + 4u)); }
            if (7u < nr) { c7a = vaddq_f32(c7a, vld1q_f32(Y + (size_t)(oc0 + 7u) * T_out + t0)); c7b = vaddq_f32(c7b, vld1q_f32(Y + (size_t)(oc0 + 7u) * T_out + t0 + 4u)); }
        }
    } else {
        c0a = (0u < nr) ? vld1q_f32(Y + (size_t)(oc0 + 0u) * T_out + t0) : vdupq_n_f32(0.0f);
        c0b = (0u < nr) ? vld1q_f32(Y + (size_t)(oc0 + 0u) * T_out + t0 + 4u) : vdupq_n_f32(0.0f);
        c1a = (1u < nr) ? vld1q_f32(Y + (size_t)(oc0 + 1u) * T_out + t0) : vdupq_n_f32(0.0f);
        c1b = (1u < nr) ? vld1q_f32(Y + (size_t)(oc0 + 1u) * T_out + t0 + 4u) : vdupq_n_f32(0.0f);
        c2a = (2u < nr) ? vld1q_f32(Y + (size_t)(oc0 + 2u) * T_out + t0) : vdupq_n_f32(0.0f);
        c2b = (2u < nr) ? vld1q_f32(Y + (size_t)(oc0 + 2u) * T_out + t0 + 4u) : vdupq_n_f32(0.0f);
        c3a = (3u < nr) ? vld1q_f32(Y + (size_t)(oc0 + 3u) * T_out + t0) : vdupq_n_f32(0.0f);
        c3b = (3u < nr) ? vld1q_f32(Y + (size_t)(oc0 + 3u) * T_out + t0 + 4u) : vdupq_n_f32(0.0f);
        c4a = (4u < nr) ? vld1q_f32(Y + (size_t)(oc0 + 4u) * T_out + t0) : vdupq_n_f32(0.0f);
        c4b = (4u < nr) ? vld1q_f32(Y + (size_t)(oc0 + 4u) * T_out + t0 + 4u) : vdupq_n_f32(0.0f);
        c5a = (5u < nr) ? vld1q_f32(Y + (size_t)(oc0 + 5u) * T_out + t0) : vdupq_n_f32(0.0f);
        c5b = (5u < nr) ? vld1q_f32(Y + (size_t)(oc0 + 5u) * T_out + t0 + 4u) : vdupq_n_f32(0.0f);
        c6a = (6u < nr) ? vld1q_f32(Y + (size_t)(oc0 + 6u) * T_out + t0) : vdupq_n_f32(0.0f);
        c6b = (6u < nr) ? vld1q_f32(Y + (size_t)(oc0 + 6u) * T_out + t0 + 4u) : vdupq_n_f32(0.0f);
        c7a = (7u < nr) ? vld1q_f32(Y + (size_t)(oc0 + 7u) * T_out + t0) : vdupq_n_f32(0.0f);
        c7b = (7u < nr) ? vld1q_f32(Y + (size_t)(oc0 + 7u) * T_out + t0 + 4u) : vdupq_n_f32(0.0f);
    }
    (void)last_ic;

    const float *wp = w_pack;
    for (uint32_t ici = 0u; ici < ic_cnt; ici++) {
        const float *xi_base = X + (size_t)(ic0 + ici) * T_in + (size_t)((int64_t)t0 - pad);
        for (uint32_t k = 0u; k < K; k++) {
            const float *xs = xi_base + (size_t)((int64_t)k * dil);
            float32x4_t x0 = vld1q_f32(xs);
            float32x4_t x1 = vld1q_f32(xs + 4u);
            float32x4_t wl = vld1q_f32(wp);
            float32x4_t wh = vld1q_f32(wp + 4u);
            wp += 8u;
            c0a = vfmaq_laneq_f32(c0a, x0, wl, 0); c0b = vfmaq_laneq_f32(c0b, x1, wl, 0);
            c1a = vfmaq_laneq_f32(c1a, x0, wl, 1); c1b = vfmaq_laneq_f32(c1b, x1, wl, 1);
            c2a = vfmaq_laneq_f32(c2a, x0, wl, 2); c2b = vfmaq_laneq_f32(c2b, x1, wl, 2);
            c3a = vfmaq_laneq_f32(c3a, x0, wl, 3); c3b = vfmaq_laneq_f32(c3b, x1, wl, 3);
            c4a = vfmaq_laneq_f32(c4a, x0, wh, 0); c4b = vfmaq_laneq_f32(c4b, x1, wh, 0);
            c5a = vfmaq_laneq_f32(c5a, x0, wh, 1); c5b = vfmaq_laneq_f32(c5b, x1, wh, 1);
            c6a = vfmaq_laneq_f32(c6a, x0, wh, 2); c6b = vfmaq_laneq_f32(c6b, x1, wh, 2);
            c7a = vfmaq_laneq_f32(c7a, x0, wh, 3); c7b = vfmaq_laneq_f32(c7b, x1, wh, 3);
        }
    }
    if (0u < nr) { vst1q_f32(Y + (size_t)(oc0 + 0u) * T_out + t0, c0a); vst1q_f32(Y + (size_t)(oc0 + 0u) * T_out + t0 + 4u, c0b); }
    if (1u < nr) { vst1q_f32(Y + (size_t)(oc0 + 1u) * T_out + t0, c1a); vst1q_f32(Y + (size_t)(oc0 + 1u) * T_out + t0 + 4u, c1b); }
    if (2u < nr) { vst1q_f32(Y + (size_t)(oc0 + 2u) * T_out + t0, c2a); vst1q_f32(Y + (size_t)(oc0 + 2u) * T_out + t0 + 4u, c2b); }
    if (3u < nr) { vst1q_f32(Y + (size_t)(oc0 + 3u) * T_out + t0, c3a); vst1q_f32(Y + (size_t)(oc0 + 3u) * T_out + t0 + 4u, c3b); }
    if (4u < nr) { vst1q_f32(Y + (size_t)(oc0 + 4u) * T_out + t0, c4a); vst1q_f32(Y + (size_t)(oc0 + 4u) * T_out + t0 + 4u, c4b); }
    if (5u < nr) { vst1q_f32(Y + (size_t)(oc0 + 5u) * T_out + t0, c5a); vst1q_f32(Y + (size_t)(oc0 + 5u) * T_out + t0 + 4u, c5b); }
    if (6u < nr) { vst1q_f32(Y + (size_t)(oc0 + 6u) * T_out + t0, c6a); vst1q_f32(Y + (size_t)(oc0 + 6u) * T_out + t0 + 4u, c6b); }
    if (7u < nr) { vst1q_f32(Y + (size_t)(oc0 + 7u) * T_out + t0, c7a); vst1q_f32(Y + (size_t)(oc0 + 7u) * T_out + t0 + 4u, c7b); }
#else
    (void)last_ic;
    float acc[8][8];
    for (uint32_t o = 0u; o < nr; o++) {
        float *yo = Y + (size_t)(oc0 + o) * T_out + t0;
        if (first_ic) {
            float bv = bias ? bias[oc0 + o] : 0.0f;
            if (epi == KK_CONV_EPI_ADD) {
                for (int i = 0; i < 8; i++) acc[o][i] = yo[i] + bv;
            } else {
                for (int i = 0; i < 8; i++) acc[o][i] = bv;
            }
        } else {
            for (int i = 0; i < 8; i++) acc[o][i] = yo[i];
        }
    }
    const float *wp = w_pack;
    for (uint32_t ici = 0u; ici < ic_cnt; ici++) {
        const float *xi_base = X + (size_t)(ic0 + ici) * T_in + (size_t)((int64_t)t0 - pad);
        for (uint32_t k = 0u; k < K; k++) {
            const float *xs = xi_base + (size_t)((int64_t)k * dil);
            for (uint32_t o = 0u; o < nr; o++) {
                float wv = wp[o];
                for (int i = 0; i < 8; i++) acc[o][i] += wv * xs[i];
            }
            wp += 8u;
        }
    }
    for (uint32_t o = 0u; o < nr; o++) {
        memcpy(Y + (size_t)(oc0 + o) * T_out + t0, acc[o], 8u * sizeof(float));
    }
#endif
}

/* Boundary/tail handler for stride == 1 Conv1d over [t_start, t_end) (length <= 8). */
static void kk_conv1d_f32_boundary(const float * restrict X, uint32_t T_in,
                                   const float * restrict w_pack,
                                   uint32_t ic0, uint32_t ic_cnt, uint32_t K,
                                   int64_t pad, int64_t dil,
                                   uint32_t t_start, uint32_t t_end,
                                   float * restrict Y, uint32_t T_out,
                                   uint32_t oc0, uint32_t nr,
                                   const float * restrict bias,
                                   bool first_ic, KkConvEpi epi) {
    uint32_t len = t_end - t_start;
    float acc[8][8];
    for (uint32_t o = 0u; o < nr; o++) {
        float *yo = Y + (size_t)(oc0 + o) * T_out + t_start;
        if (first_ic) {
            float bv = bias ? bias[oc0 + o] : 0.0f;
            if (epi == KK_CONV_EPI_ADD) {
                for (uint32_t i = 0u; i < len; i++) acc[o][i] = yo[i] + bv;
            } else {
                for (uint32_t i = 0u; i < len; i++) acc[o][i] = bv;
            }
        } else {
            for (uint32_t i = 0u; i < len; i++) acc[o][i] = yo[i];
        }
    }
    const float *wp = w_pack;
    for (uint32_t ici = 0u; ici < ic_cnt; ici++) {
        const float *xi = X + (size_t)(ic0 + ici) * T_in;
        for (uint32_t k = 0u; k < K; k++) {
            int64_t shift = (int64_t)k * dil - pad;
            for (uint32_t i = 0u; i < len; i++) {
                int64_t ti = (int64_t)(t_start + i) + shift;
                if (ti >= 0 && ti < (int64_t)T_in) {
                    float xv = xi[ti];
                    for (uint32_t o = 0u; o < nr; o++) acc[o][i] += wp[o] * xv;
                }
            }
            wp += 8u;
        }
    }
    for (uint32_t o = 0u; o < nr; o++) {
        memcpy(Y + (size_t)(oc0 + o) * T_out + t_start, acc[o], (size_t)len * sizeof(float));
    }
}

#define KK_CONV_TB 128u

static void kk_conv1d_worker(int tid, int nt, void *ctx) {
    KkConv1dTask *t = (KkConv1dTask *)ctx;
    const uint32_t C_in  = t->C_in;
    const uint32_t C_out = t->C_out;
    const uint32_t T_in  = t->T_in;
    const uint32_t T_out = t->T_out;
    const uint32_t K     = t->K;
    const uint32_t st    = t->stride;
    const uint32_t pad   = t->pad;
    const uint32_t dil   = t->dilation;

    if (st == 1u) {
        const uint32_t n_oc_blks = (C_out + 7u) / 8u;
        const uint32_t n_t_blks  = (T_out + KK_CONV_TB - 1u) / KK_CONV_TB;
        const uint32_t total_tasks = n_oc_blks * n_t_blks;
        int lo = 0, hi = (int)total_tasks;
        if (nt > 1 && t->ex && kk_executor_linked()) {
            tripi_executor_split_range(t->ex, tid, nt, (int)total_tasks, 1, &lo, &hi);
        }
        if (lo >= hi) return;

        /* Per-worker weight pack buffer: fits all Kokoro conv layers (<= 4096 taps * 8 = 128 KiB)
         * in one pass so W is packed ONCE per 8-channel block across all T_out positions! */
        uint8_t *slot_mem = NULL;
        uint8_t *owned_slot = NULL;
        if (t->worker_buf && tid >= 0 && tid < t->scratch_slots) {
            slot_mem = t->worker_buf + (size_t)tid * KK_WORK_SLOT_BYTES;
        } else {
            owned_slot = (uint8_t *)kk_aligned_alloc(KK_WORK_SLOT_BYTES);
            slot_mem = owned_slot;
        }
        float stack_w[256 * 8];
        float *w_pack = slot_mem ? (float *)slot_mem : stack_w;
        uint32_t max_taps = slot_mem ? (uint32_t)(KK_WORK_SLOT_BYTES / (8u * sizeof(float))) : 256u;
        if (K > max_taps) {
            free(owned_slot);
            goto general_conv1d;
        }
        uint32_t ic_chunk = max_taps / K;
        if (ic_chunk > C_in) ic_chunk = C_in;
        const bool single_ic_pass = (ic_chunk >= C_in);

        const int64_t pad64 = (int64_t)pad;
        const int64_t dil64 = (int64_t)dil;
        const int64_t max_shift = (int64_t)(K - 1u) * dil64 - pad64;

        uint32_t packed_oc_b = UINT32_MAX;
        for (int ti = lo; ti < hi; ti++) {
            uint32_t oc_b = (uint32_t)ti / n_t_blks;
            uint32_t t_b  = (uint32_t)ti % n_t_blks;
            uint32_t oc0  = oc_b * 8u;
            uint32_t nr   = (C_out - oc0 < 8u) ? (C_out - oc0) : 8u;
            uint32_t tb0  = t_b * KK_CONV_TB;
            uint32_t tb1  = tb0 + KK_CONV_TB;
            if (tb1 > T_out) tb1 = T_out;

            if (single_ic_pass) {
                if (oc_b != packed_oc_b) {
                    kk_conv1d_pack_w_nr8(t->W, C_in, K, oc0, nr, 0u, C_in, w_pack);
                    packed_oc_b = oc_b;
                }
                uint32_t t0 = tb0;
                for (; t0 + 8u <= tb1; t0 += 8u) {
                    bool is_int = ((int64_t)t0 >= pad64) && ((int64_t)(t0 + 8u) + max_shift <= (int64_t)T_in);
                    if (is_int) {
                        kk_conv1d_f32_8x8_interior(t->X, T_in, w_pack, 0u, C_in, K, pad64, dil64,
                                                   t0, t->Y, T_out, oc0, nr, t->b, true, true, t->epi);
                    } else {
                        kk_conv1d_f32_boundary(t->X, T_in, w_pack, 0u, C_in, K, pad64, dil64,
                                               t0, t0 + 8u, t->Y, T_out, oc0, nr, t->b, true, t->epi);
                    }
                }
                if (t0 < tb1) {
                    kk_conv1d_f32_boundary(t->X, T_in, w_pack, 0u, C_in, K, pad64, dil64,
                                           t0, tb1, t->Y, T_out, oc0, nr, t->b, true, t->epi);
                }
            } else {
                for (uint32_t ic0 = 0u; ic0 < C_in; ic0 += ic_chunk) {
                    uint32_t cnt = (C_in - ic0 < ic_chunk) ? (C_in - ic0) : ic_chunk;
                    kk_conv1d_pack_w_nr8(t->W, C_in, K, oc0, nr, ic0, cnt, w_pack);
                    bool first_ic = (ic0 == 0u);
                    bool last_ic  = (ic0 + cnt >= C_in);
                    uint32_t t0 = tb0;
                    for (; t0 + 8u <= tb1; t0 += 8u) {
                        bool is_int = ((int64_t)t0 >= pad64) && ((int64_t)(t0 + 8u) + max_shift <= (int64_t)T_in);
                        if (is_int) {
                            kk_conv1d_f32_8x8_interior(t->X, T_in, w_pack, ic0, cnt, K, pad64, dil64,
                                                       t0, t->Y, T_out, oc0, nr, t->b, first_ic, last_ic, t->epi);
                        } else {
                            kk_conv1d_f32_boundary(t->X, T_in, w_pack, ic0, cnt, K, pad64, dil64,
                                                   t0, t0 + 8u, t->Y, T_out, oc0, nr, t->b, first_ic, t->epi);
                        }
                    }
                    if (t0 < tb1) {
                        kk_conv1d_f32_boundary(t->X, T_in, w_pack, ic0, cnt, K, pad64, dil64,
                                               t0, tb1, t->Y, T_out, oc0, nr, t->b, first_ic, t->epi);
                    }
                }
            }
        }
        free(owned_slot);
        return;
    }

    /* Stride > 1 or oversized-K general path (parallel across output channels). */
general_conv1d:;
    int lo = 0, hi = (int)C_out;
    if (nt > 1 && t->ex && kk_executor_linked()) {
        tripi_executor_split_range(t->ex, tid, nt, (int)C_out, 1, &lo, &hi);
    }
    for (int oc = lo; oc < hi; oc++) {
        float *yo = t->Y + (size_t)oc * T_out;
        float bv = t->b ? t->b[oc] : 0.0f;
        if (t->epi == KK_CONV_EPI_ADD) {
            for (uint32_t to = 0u; to < T_out; to++) yo[to] += bv;
        } else {
            for (uint32_t to = 0u; to < T_out; to++) yo[to] = bv;
        }
        const float *wo = t->W + (size_t)oc * C_in * K;
        for (uint32_t ic = 0u; ic < C_in; ic++) {
            const float *xi = t->X + (size_t)ic * T_in;
            const float *wk = wo + (size_t)ic * K;
            for (uint32_t k = 0u; k < K; k++) {
                float wv = wk[k];
                if (wv == 0.0f) continue;
                int64_t off = (int64_t)k * (int64_t)dil - (int64_t)pad;
                for (uint32_t to = 0u; to < T_out; to++) {
                    int64_t ti = (int64_t)to * (int64_t)st + off;
                    if (ti >= 0 && ti < (int64_t)T_in) {
                        yo[to] += wv * xi[ti];
                    }
                }
            }
        }
    }
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
/* Tier 3: Time-tiled im2col BFMMLA Conv1d (stride == 1, C_in >= 64, C_out >= 64, T_out >= 32).
 * Packs W once per call into temporary BFMMLA layout (zero persistent RAM!) and tiles
 * X_im2col in L1-resident [TB=64, KC=256] blocks reused across all C_out output channels! */
typedef struct {
    const float   *W;
    bfloat16_t    *W_bf;
    uint32_t       C_out;
    uint32_t       K_gemm;
    uint32_t       nk4_total;
    TriPiExecutor *ex;
} KkConvPackWBfTask;

static void kk_conv_pack_w_bf_worker(int tid, int nt, void *ctx) {
    KkConvPackWBfTask *t = (KkConvPackWBfTask *)ctx;
    uint32_t n_oc_blks = (t->C_out + 7u) / 8u;
    int lo = 0, hi = (int)n_oc_blks;
    if (nt > 1 && t->ex && kk_executor_linked()) {
        tripi_executor_split_range(t->ex, tid, nt, (int)n_oc_blks, 1, &lo, &hi);
    }
    const size_t strip = (size_t)t->nk4_total * 32u;
    for (int ob = lo; ob < hi; ob++) {
        uint32_t oc0 = (uint32_t)ob * 8u;
        uint32_t nr  = (t->C_out - oc0 < 8u) ? (t->C_out - oc0) : 8u;
        kk_pack_rows_bf16_8(t->W, t->K_gemm, oc0, nr, 0u, t->K_gemm,
                            t->W_bf + (size_t)ob * strip);
    }
}

/* Pack 8 contiguous time steps [t_strip..t_strip+tr-1] across taps [k0..k0+kc-1] into BFMMLA X_pairs. */
static void kk_conv_pack_x_bf16_t8(const float * restrict X, uint32_t T_in,
                                   uint32_t K, int64_t pad, int64_t dil,
                                   uint32_t k0, uint32_t kc, uint32_t t_strip, uint32_t tr,
                                   bfloat16_t * restrict dst) {
    const uint32_t nk4 = (kc + 3u) / 4u;
    const int64_t max_shift = (int64_t)(K - 1u) * dil - pad;
    const bool interior_full = (tr == 8u) && ((int64_t)t_strip >= pad) &&
                               ((int64_t)(t_strip + 8u) + max_shift <= (int64_t)T_in);
    uint32_t ic_cur = k0 / K;
    uint32_t k_cur  = k0 % K;
    uint32_t rem    = kc;

    for (uint32_t g = 0u; g < nk4; g++) {
        float32x4_t lo_v[4], hi_v[4];
        if (interior_full && rem >= 4u) {
            for (int q = 0; q < 4; q++) {
                int64_t ti = (int64_t)t_strip + (int64_t)k_cur * dil - pad;
                const float *xs = X + (size_t)ic_cur * T_in + (size_t)ti;
                lo_v[q] = vld1q_f32(xs);
                hi_v[q] = vld1q_f32(xs + 4u);
                if (++k_cur == K) { k_cur = 0u; ic_cur++; }
            }
            rem -= 4u;
        } else {
            float tmp_lo[4][4] = {{0}};
            float tmp_hi[4][4] = {{0}};
            uint32_t qn = (rem < 4u) ? rem : 4u;
            for (uint32_t q = 0u; q < qn; q++) {
                int64_t shift = (int64_t)k_cur * dil - pad;
                const float *xi = X + (size_t)ic_cur * T_in;
                for (uint32_t ti_i = 0u; ti_i < tr; ti_i++) {
                    int64_t ti = (int64_t)(t_strip + ti_i) + shift;
                    if (ti >= 0 && ti < (int64_t)T_in) {
                        if (ti_i < 4u) tmp_lo[q][ti_i] = xi[ti];
                        else           tmp_hi[q][ti_i - 4u] = xi[ti];
                    }
                }
                if (++k_cur == K) { k_cur = 0u; ic_cur++; }
            }
            rem -= qn;
            for (int q = 0; q < 4; q++) {
                lo_v[q] = vld1q_f32(tmp_lo[q]);
                hi_v[q] = vld1q_f32(tmp_hi[q]);
            }
        }
        /* Transpose lo_v[4] (4 taps x 4 time steps) -> r0..r3 (each = 4 taps at 1 time step) */
        float32x4_t a0 = vtrn1q_f32(lo_v[0], lo_v[1]), a1 = vtrn2q_f32(lo_v[0], lo_v[1]);
        float32x4_t a2 = vtrn1q_f32(lo_v[2], lo_v[3]), a3 = vtrn2q_f32(lo_v[2], lo_v[3]);
        float32x4_t t0 = vcombine_f32(vget_low_f32(a0),  vget_low_f32(a2));
        float32x4_t t1 = vcombine_f32(vget_low_f32(a1),  vget_low_f32(a3));
        float32x4_t t2 = vcombine_f32(vget_high_f32(a0), vget_high_f32(a2));
        float32x4_t t3 = vcombine_f32(vget_high_f32(a1), vget_high_f32(a3));
        float32x4_t b0 = vtrn1q_f32(hi_v[0], hi_v[1]), b1 = vtrn2q_f32(hi_v[0], hi_v[1]);
        float32x4_t b2 = vtrn1q_f32(hi_v[2], hi_v[3]), b3 = vtrn2q_f32(hi_v[2], hi_v[3]);
        float32x4_t t4 = vcombine_f32(vget_low_f32(b0),  vget_low_f32(b2));
        float32x4_t t5 = vcombine_f32(vget_low_f32(b1),  vget_low_f32(b3));
        float32x4_t t6 = vcombine_f32(vget_high_f32(b0), vget_high_f32(b2));
        float32x4_t t7 = vcombine_f32(vget_high_f32(b1), vget_high_f32(b3));
        bfloat16_t *dg = dst + (size_t)g * 32u;
        vst1q_bf16(dg + 0u,  vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(t0), t1));
        vst1q_bf16(dg + 8u,  vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(t2), t3));
        vst1q_bf16(dg + 16u, vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(t4), t5));
        vst1q_bf16(dg + 24u, vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(t6), t7));
    }
}

typedef struct {
    const float      *X;
    const float      *W_f32;
    const bfloat16_t *W_bf;
    const float      *b;
    float            *Y;
    uint32_t          C_in, C_out, T_in, T_out, K, pad, dilation;
    uint32_t          nk4_total, tb_size;
    KkConvEpi         epi;
    uint8_t          *worker_buf;
    int               scratch_slots;
    size_t            slot_bytes;
    TriPiExecutor    *ex;
} KkConvBf16Task;

#define KK_CONV_BF_KC 256u

static void kk_conv1d_bf16_worker(int tid, int nt, void *ctx) {
    KkConvBf16Task *t = (KkConvBf16Task *)ctx;
    const uint32_t TB = t->tb_size;
    const uint32_t n_t_blks = (t->T_out + TB - 1u) / TB;
    int lo = 0, hi = (int)n_t_blks;
    if (nt > 1 && t->ex && kk_executor_linked()) {
        tripi_executor_split_range(t->ex, tid, nt, (int)n_t_blks, 1, &lo, &hi);
    }
    if (lo >= hi) return;

    uint8_t *slot_mem = NULL;
    uint8_t *owned_slot = NULL;
    if (t->worker_buf && tid >= 0 && tid < t->scratch_slots) {
        slot_mem = t->worker_buf + (size_t)tid * t->slot_bytes;
    } else {
        owned_slot = (uint8_t *)kk_aligned_alloc(t->slot_bytes);
        slot_mem = owned_slot;
    }
    if (!slot_mem) {
        /* Allocation-free safe scalar fallback for tiles [lo, hi) (never leaves Y uninitialized). */
        for (int tb_i = lo; tb_i < hi; tb_i++) {
            uint32_t t0 = (uint32_t)tb_i * TB;
            uint32_t tb = (t->T_out - t0 < TB) ? (t->T_out - t0) : TB;
            for (uint32_t oc = 0u; oc < t->C_out; oc++) {
                float *yd = t->Y + (size_t)oc * t->T_out + t0;
                float bv = t->b ? t->b[oc] : 0.0f;
                for (uint32_t ti_o = 0u; ti_o < tb; ti_o++) {
                    double acc = (t->epi == KK_CONV_EPI_ADD) ? ((double)yd[ti_o] + (double)bv) : (double)bv;
                    for (uint32_t ic = 0u; ic < t->C_in; ic++) {
                        const float *xi = t->X + (size_t)ic * t->T_in;
                        const float *wk = t->W_f32 + ((size_t)oc * t->C_in + ic) * t->K;
                        for (uint32_t k = 0u; k < t->K; k++) {
                            int64_t ti = (int64_t)(t0 + ti_o) + (int64_t)k * (int64_t)t->dilation - (int64_t)t->pad;
                            if (ti >= 0 && ti < (int64_t)t->T_in) acc += (double)wk[k] * (double)xi[ti];
                        }
                    }
                    yd[ti_o] = (float)acc;
                }
            }
        }
        return;
    }

    const uint32_t K_gemm    = t->C_in * t->K;
    const uint32_t n_oc_blks = (t->C_out + 7u) / 8u;
    const size_t   w_strip   = (size_t)t->nk4_total * 32u;
    const uint32_t tb_pad    = (TB + 7u) & ~7u;
    const size_t   pack_x_bytes = ((size_t)(tb_pad / 8u) * (KK_CONV_BF_KC / 4u) * 32u * sizeof(bfloat16_t) + 63u) & ~(size_t)63u;
    bfloat16_t *pack_x = (bfloat16_t *)slot_mem;
    float      *y_tile = (float *)(slot_mem + pack_x_bytes);

    for (int tb_i = lo; tb_i < hi; tb_i++) {
        uint32_t t0 = (uint32_t)tb_i * TB;
        uint32_t tb = (t->T_out - t0 < TB) ? (t->T_out - t0) : TB;
        uint32_t n_t8 = (tb + 7u) / 8u;

        for (uint32_t k0 = 0u; k0 < K_gemm; k0 += KK_CONV_BF_KC) {
            uint32_t kc  = (K_gemm - k0 < KK_CONV_BF_KC) ? (K_gemm - k0) : KK_CONV_BF_KC;
            uint32_t nk4 = (kc + 3u) / 4u;
            const size_t x_strip = (size_t)nk4 * 32u;
            const size_t w_koff  = (size_t)(k0 / 4u) * 32u;
            for (uint32_t ts = 0u; ts < n_t8; ts++) {
                uint32_t tr = (tb - ts * 8u < 8u) ? (tb - ts * 8u) : 8u;
                kk_conv_pack_x_bf16_t8(t->X, t->T_in, t->K, (int64_t)t->pad, (int64_t)t->dilation,
                                       k0, kc, t0 + ts * 8u, tr, pack_x + (size_t)ts * x_strip);
            }
            bool first_k = (k0 == 0u);
            for (uint32_t ob = 0u; ob < n_oc_blks; ob++) {
                uint32_t oc0 = ob * 8u;
                uint32_t nr  = (t->C_out - oc0 < 8u) ? (t->C_out - oc0) : 8u;
                const bfloat16_t *wp = t->W_bf + (size_t)ob * w_strip + w_koff;
                for (uint32_t ts = 0u; ts < n_t8; ts++) {
                    kk_ukernel_bf16_8x8_cm(pack_x + (size_t)ts * x_strip, wp, nk4,
                                           y_tile + (size_t)oc0 * tb_pad + (size_t)ts * 8u,
                                           tb_pad, nr, first_k);
                }
            }
        }

        /* Apply bias + optional fused residual add and store channel-major to Y[oc, t0..t0+tb-1] */
        for (uint32_t oc = 0u; oc < t->C_out; oc++) {
            const float *ys = y_tile + (size_t)oc * tb_pad;
            float       *yd = t->Y + (size_t)oc * t->T_out + t0;
            float        bv = t->b ? t->b[oc] : 0.0f;
            float32x4_t  vb = vdupq_n_f32(bv);
            uint32_t i = 0u;
            if (t->epi == KK_CONV_EPI_ADD) {
                for (; i + 4u <= tb; i += 4u) {
                    vst1q_f32(yd + i, vaddq_f32(vld1q_f32(yd + i), vaddq_f32(vld1q_f32(ys + i), vb)));
                }
                for (; i < tb; i++) yd[i] += ys[i] + bv;
            } else {
                for (; i + 4u <= tb; i += 4u) {
                    vst1q_f32(yd + i, vaddq_f32(vld1q_f32(ys + i), vb));
                }
                for (; i < tb; i++) yd[i] = ys[i] + bv;
            }
        }
    }
    free(owned_slot);
}
#endif

static uint32_t kk_conv1d_out_len(uint32_t T_in, uint32_t K, uint32_t stride,
                                  uint32_t pad, uint32_t dilation) {
    int64_t num = (int64_t)T_in + 2 * (int64_t)pad - (int64_t)dilation * ((int64_t)K - 1) - 1;
    if (num < 0) return 0u;
    return (uint32_t)(num / (int64_t)stride + 1);
}

static void kk_conv1d_ex(TriPiExecutor *ex, const float *X, uint32_t C_in, uint32_t T_in,
                         const float *W, const float *b, uint32_t C_out,
                         uint32_t K, uint32_t stride, uint32_t pad, uint32_t dilation,
                         float *Y, uint32_t T_out, KkConvEpi epi, bool use_bf16) {
    if (!X || !W || !Y || C_in == 0u || C_out == 0u || T_out == 0u || K == 0u || stride == 0u) return;

    const bool use_par = (ex && kk_executor_linked() &&
                          tripi_executor_get_active_threads(ex) > 1 &&
                          (uint64_t)C_out * (uint64_t)C_in * (uint64_t)K * (uint64_t)T_out >= 65536ULL);

#if defined(__aarch64__) && defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
    if (use_bf16 && stride == 1u && C_in >= 64u && C_out >= 64u && T_out >= 32u &&
        C_in <= UINT32_MAX / K && (uint64_t)C_in * (uint64_t)K <= (1ULL << 22)) {
        const uint32_t K_gemm    = C_in * K;
        const uint32_t nk4_total = (K_gemm + 3u) / 4u;
        const uint32_t n_oc_blks = (C_out + 7u) / 8u;
        const uint32_t tb_size   = (C_out <= 256u) ? 64u : 32u;
        const uint32_t tb_pad    = (tb_size + 7u) & ~7u;
        const size_t   pack_x_b  = ((size_t)(tb_pad / 8u) * (KK_CONV_BF_KC / 4u) * 32u * sizeof(bfloat16_t) + 63u) & ~(size_t)63u;
        const size_t   y_tile_b  = ((size_t)C_out * tb_pad * sizeof(float) + 63u) & ~(size_t)63u;
        const size_t   slot_b    = pack_x_b + y_tile_b;
        const int      n_slots   = use_par ? TRIPI_EXEC_MAX_THREADS : 1;

        bfloat16_t *w_bf = (bfloat16_t *)kk_aligned_alloc((size_t)n_oc_blks * nk4_total * 32u * sizeof(bfloat16_t));
        uint8_t    *wbuf = w_bf ? (uint8_t *)kk_aligned_alloc((size_t)n_slots * slot_b) : NULL;
        if (w_bf && wbuf) {
            KkConvPackWBfTask pwt = { W, w_bf, C_out, K_gemm, nk4_total, ex };
            if (use_par && n_oc_blks >= 4u) {
                tripi_executor_dispatch(ex, kk_conv_pack_w_bf_worker, &pwt);
            } else {
                kk_conv_pack_w_bf_worker(0, 1, &pwt);
            }
            KkConvBf16Task bt = { X, W, w_bf, b, Y, C_in, C_out, T_in, T_out, K, pad, dilation,
                                  nk4_total, tb_size, epi, wbuf, n_slots, slot_b, ex };
            if (use_par && (T_out + tb_size - 1u) / tb_size > 1u) {
                tripi_executor_dispatch(ex, kk_conv1d_bf16_worker, &bt);
            } else {
                kk_conv1d_bf16_worker(0, 1, &bt);
            }
            free(wbuf);
            free(w_bf);
            return;
        }
        free(wbuf);
        free(w_bf);
    }
#else
    (void)use_bf16;
#endif

    int slots = (stride == 1u) ? (use_par ? TRIPI_EXEC_MAX_THREADS : 1) : 0;
    uint8_t *wbuf = slots > 0 ? (uint8_t *)kk_aligned_alloc((size_t)slots * KK_WORK_SLOT_BYTES) : NULL;
    KkConv1dTask task = { X, W, b, Y, C_in, C_out, T_in, T_out, K, stride, pad, dilation,
                          epi, wbuf, wbuf ? slots : 0, ex };
    if (use_par) {
        tripi_executor_dispatch(ex, kk_conv1d_worker, &task);
    } else {
        kk_conv1d_worker(0, 1, &task);
    }
    free(wbuf);
}

static void kk_conv1d(TriPiExecutor *ex, const float *X, uint32_t C_in, uint32_t T_in,
                      const float *W, const float *b, uint32_t C_out,
                      uint32_t K, uint32_t stride, uint32_t pad, uint32_t dilation,
                      float *Y, uint32_t T_out) {
    kk_conv1d_ex(ex, X, C_in, T_in, W, b, C_out, K, stride, pad, dilation,
                 Y, T_out, KK_CONV_EPI_NONE, false);
}

/* ============================================================================
 * Polyphase & Depthwise Vectorized ConvTranspose1d (with Direct Reflected-Pad!)
 *   X [C_in, T_in], W [C_in, C_out/groups, K], b [C_out],
 *   Y [C_out, out_stride] writing [out_offset .. out_offset + T_out - 1].
 * ============================================================================ */
typedef struct {
    const float   *X;
    const float   *W;
    const float   *b;
    float         *Y;
    uint32_t       C_in, C_out, T_in, T_out, K, stride, pad, groups;
    uint32_t       out_stride, out_offset;
    bool           reflect_left1;
    TriPiExecutor *ex;
} KkConvT1dTask;

#define KK_CONVT_QB 64u

static void kk_conv_transpose1d_worker(int tid, int nt, void *ctx) {
    KkConvT1dTask *t = (KkConvT1dTask *)ctx;
    const uint32_t C_in   = t->C_in;
    const uint32_t C_out  = t->C_out;
    const uint32_t T_in   = t->T_in;
    const uint32_t T_out  = t->T_out;
    const uint32_t K      = t->K;
    const uint32_t st     = t->stride;
    const uint32_t pad    = t->pad;
    const uint32_t groups = t->groups;
    const uint32_t ostr   = t->out_stride;
    const uint32_t ooff   = t->out_offset;
    if (groups == 0u || C_in == 0u || C_out == 0u || st == 0u ||
        (C_in % groups) != 0u || (C_out % groups) != 0u) {
        return;
    }

    /* Fast path 1: Depthwise ConvTranspose1d (groups == C_in == C_out, e.g. AdainResBlk1d pool: K=3, st=2, pad=1). */
    if (groups == C_in && groups == C_out) {
        int lo = 0, hi = (int)C_out;
        if (nt > 1 && t->ex && kk_executor_linked()) {
            tripi_executor_split_range(t->ex, tid, nt, (int)C_out, 1, &lo, &hi);
        }
        for (int oc = lo; oc < hi; oc++) {
            float *yo_full = t->Y + (size_t)oc * ostr;
            float *yo = yo_full + ooff;
            const float *xi = t->X + (size_t)oc * T_in;
            const float *wk = t->W + (size_t)oc * K;
            const float  bv = t->b ? t->b[oc] : 0.0f;

            if (K == 3u && st == 2u && pad == 1u && T_out == 2u * T_in) {
                const float w0 = wk[0], w1 = wk[1], w2 = wk[2];
                uint32_t ti = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
                float32x4_t vbv = vdupq_n_f32(bv);
                float32x4_t vw0 = vdupq_n_f32(w0), vw1 = vdupq_n_f32(w1), vw2 = vdupq_n_f32(w2);
                for (; ti + 4u < T_in; ti += 4u) {
                    float32x4_t xcur  = vld1q_f32(xi + ti);
                    float32x4_t xnext = vld1q_f32(xi + ti + 1u);
                    float32x4_t ev = vfmaq_f32(vbv, xcur, vw1);
                    float32x4_t od = vfmaq_f32(vfmaq_f32(vbv, xcur, vw2), xnext, vw0);
                    float32x4x2_t pair = { { ev, od } };
                    vst2q_f32(yo + (size_t)ti * 2u, pair);
                }
#endif
                for (; ti < T_in; ti++) {
                    yo[2u * ti] = bv + xi[ti] * w1;
                    float od = bv + xi[ti] * w2;
                    if (ti + 1u < T_in) od += xi[ti + 1u] * w0;
                    yo[2u * ti + 1u] = od;
                }
            } else {
                for (uint32_t to = 0u; to < T_out; to++) yo[to] = bv;
                for (uint32_t ti = 0u; ti < T_in; ti++) {
                    float xv = xi[ti];
                    if (xv == 0.0f) continue;
                    int64_t base = (int64_t)ti * (int64_t)st - (int64_t)pad;
                    for (uint32_t k = 0u; k < K; k++) {
                        int64_t to = base + (int64_t)k;
                        if (to >= 0 && to < (int64_t)T_out) yo[to] += xv * wk[k];
                    }
                }
            }
            if (t->reflect_left1 && ooff >= 1u) {
                yo_full[0] = (T_out > 1u) ? yo[1] : yo[0];
            }
        }
        return;
    }

    /* Fast path 2: Polyphase gather ConvTranspose1d (groups == 1, e.g. generator ups.0/ups.1).
     * Transforms scatter into contiguous vectorized gather per output phase p in [0..stride-1],
     * keeping 8 output channels x 8 q-positions in NEON registers! */
    if (groups == 1u) {
        const uint32_t n_oc_blks = (C_out + 7u) / 8u;
        const uint32_t max_q     = (T_out + st - 1u) / st;
        const uint32_t n_q_blks  = (max_q + KK_CONVT_QB - 1u) / KK_CONVT_QB;
        const uint32_t total_tasks = n_oc_blks * n_q_blks;
        int lo = 0, hi = (int)total_tasks;
        if (nt > 1 && t->ex && kk_executor_linked()) {
            tripi_executor_split_range(t->ex, tid, nt, (int)total_tasks, 1, &lo, &hi);
        }

        float phase_buf[8][KK_CONVT_QB];
        for (int task_i = lo; task_i < hi; task_i++) {
            uint32_t oc_b = (uint32_t)task_i / n_q_blks;
            uint32_t q_b  = (uint32_t)task_i % n_q_blks;
            uint32_t oc0  = oc_b * 8u;
            uint32_t nr   = (C_out - oc0 < 8u) ? (C_out - oc0) : 8u;
            uint32_t q0   = q_b * KK_CONVT_QB;
            uint32_t q1   = q0 + KK_CONVT_QB;
            if (q1 > max_q) q1 = max_q;

            for (uint32_t p = 0u; p < st; p++) {
                /* Compute exact q range for phase p such that q * st + p < T_out */
                uint32_t q_end = q1;
                if (T_out <= p) continue;
                uint32_t p_max_q = (T_out - 1u - p) / st + 1u;
                if (q_end > p_max_q) q_end = p_max_q;
                if (q0 >= q_end) continue;
                uint32_t qb = q_end - q0;

                /* Euclidean decomposition: p + pad = d0 * st + k0, 0 <= k0 < st */
                uint32_t r  = p + pad;
                int64_t  d0 = (int64_t)(r / st);
                uint32_t k0 = r % st;
                uint32_t n_taps = (k0 < K) ? ((K - 1u - k0) / st + 1u) : 0u;

                for (uint32_t o = 0u; o < nr; o++) {
                    float bv = t->b ? t->b[oc0 + o] : 0.0f;
                    for (uint32_t qi = 0u; qi < qb; qi++) phase_buf[o][qi] = bv;
                }
                for (uint32_t o = nr; o < 8u; o++) {
                    memset(phase_buf[o], 0, (size_t)qb * sizeof(float));
                }

                for (uint32_t j = 0u; j < n_taps; j++) {
                    uint32_t k = k0 + j * st;
                    int64_t  ti_off = d0 - (int64_t)j; /* ti = q + ti_off */
                    /* Interior q range within [0..qb-1] where 0 <= q0 + qi + ti_off < T_in */
                    int64_t qi_lo = -((int64_t)q0 + ti_off);
                    if (qi_lo < 0) qi_lo = 0;
                    int64_t qi_hi = (int64_t)T_in - ((int64_t)q0 + ti_off);
                    if (qi_hi > (int64_t)qb) qi_hi = (int64_t)qb;
                    if (qi_lo >= qi_hi) continue;
                    uint32_t u_lo = (uint32_t)qi_lo;
                    uint32_t u_hi = (uint32_t)qi_hi;
                    uint32_t u_cnt = u_hi - u_lo;

                    /* Vectorize 8 output channels x 8 q positions simultaneously! */
                    uint32_t qi = u_lo;
                    for (; qi + 8u <= u_hi; qi += 8u) {
                        uint32_t ti_base = (uint32_t)((int64_t)(q0 + qi) + ti_off);
#if defined(__aarch64__) && defined(__ARM_NEON)
                        float32x4_t c0a = vld1q_f32(&phase_buf[0][qi]), c0b = vld1q_f32(&phase_buf[0][qi + 4u]);
                        float32x4_t c1a = vld1q_f32(&phase_buf[1][qi]), c1b = vld1q_f32(&phase_buf[1][qi + 4u]);
                        float32x4_t c2a = vld1q_f32(&phase_buf[2][qi]), c2b = vld1q_f32(&phase_buf[2][qi + 4u]);
                        float32x4_t c3a = vld1q_f32(&phase_buf[3][qi]), c3b = vld1q_f32(&phase_buf[3][qi + 4u]);
                        float32x4_t c4a = vld1q_f32(&phase_buf[4][qi]), c4b = vld1q_f32(&phase_buf[4][qi + 4u]);
                        float32x4_t c5a = vld1q_f32(&phase_buf[5][qi]), c5b = vld1q_f32(&phase_buf[5][qi + 4u]);
                        float32x4_t c6a = vld1q_f32(&phase_buf[6][qi]), c6b = vld1q_f32(&phase_buf[6][qi + 4u]);
                        float32x4_t c7a = vld1q_f32(&phase_buf[7][qi]), c7b = vld1q_f32(&phase_buf[7][qi + 4u]);
                        for (uint32_t ic = 0u; ic < C_in; ic++) {
                            const float *xs = t->X + (size_t)ic * T_in + ti_base;
                            float32x4_t x0 = vld1q_f32(xs), x1 = vld1q_f32(xs + 4u);
                            const float *wic = t->W + ((size_t)ic * C_out + oc0) * K + k;
                            if (0u < nr) { float w = wic[(size_t)0 * K]; c0a = vfmaq_n_f32(c0a, x0, w); c0b = vfmaq_n_f32(c0b, x1, w); }
                            if (1u < nr) { float w = wic[(size_t)1 * K]; c1a = vfmaq_n_f32(c1a, x0, w); c1b = vfmaq_n_f32(c1b, x1, w); }
                            if (2u < nr) { float w = wic[(size_t)2 * K]; c2a = vfmaq_n_f32(c2a, x0, w); c2b = vfmaq_n_f32(c2b, x1, w); }
                            if (3u < nr) { float w = wic[(size_t)3 * K]; c3a = vfmaq_n_f32(c3a, x0, w); c3b = vfmaq_n_f32(c3b, x1, w); }
                            if (4u < nr) { float w = wic[(size_t)4 * K]; c4a = vfmaq_n_f32(c4a, x0, w); c4b = vfmaq_n_f32(c4b, x1, w); }
                            if (5u < nr) { float w = wic[(size_t)5 * K]; c5a = vfmaq_n_f32(c5a, x0, w); c5b = vfmaq_n_f32(c5b, x1, w); }
                            if (6u < nr) { float w = wic[(size_t)6 * K]; c6a = vfmaq_n_f32(c6a, x0, w); c6b = vfmaq_n_f32(c6b, x1, w); }
                            if (7u < nr) { float w = wic[(size_t)7 * K]; c7a = vfmaq_n_f32(c7a, x0, w); c7b = vfmaq_n_f32(c7b, x1, w); }
                        }
                        vst1q_f32(&phase_buf[0][qi], c0a); vst1q_f32(&phase_buf[0][qi + 4u], c0b);
                        vst1q_f32(&phase_buf[1][qi], c1a); vst1q_f32(&phase_buf[1][qi + 4u], c1b);
                        vst1q_f32(&phase_buf[2][qi], c2a); vst1q_f32(&phase_buf[2][qi + 4u], c2b);
                        vst1q_f32(&phase_buf[3][qi], c3a); vst1q_f32(&phase_buf[3][qi + 4u], c3b);
                        vst1q_f32(&phase_buf[4][qi], c4a); vst1q_f32(&phase_buf[4][qi + 4u], c4b);
                        vst1q_f32(&phase_buf[5][qi], c5a); vst1q_f32(&phase_buf[5][qi + 4u], c5b);
                        vst1q_f32(&phase_buf[6][qi], c6a); vst1q_f32(&phase_buf[6][qi + 4u], c6b);
                        vst1q_f32(&phase_buf[7][qi], c7a); vst1q_f32(&phase_buf[7][qi + 4u], c7b);
#else
                        for (uint32_t ic = 0u; ic < C_in; ic++) {
                            const float *xs = t->X + (size_t)ic * T_in + ti_base;
                            const float *wic = t->W + ((size_t)ic * C_out + oc0) * K + k;
                            for (uint32_t o = 0u; o < nr; o++) {
                                float w = wic[(size_t)o * K];
                                for (uint32_t z = 0u; z < 8u; z++) phase_buf[o][qi + z] += w * xs[z];
                            }
                        }
#endif
                    }
                    if (qi < u_hi) {
                        uint32_t rem = u_hi - qi;
                        uint32_t ti_base = (uint32_t)((int64_t)(q0 + qi) + ti_off);
                        for (uint32_t ic = 0u; ic < C_in; ic++) {
                            const float *xs = t->X + (size_t)ic * T_in + ti_base;
                            const float *wic = t->W + ((size_t)ic * C_out + oc0) * K + k;
                            for (uint32_t o = 0u; o < nr; o++) {
                                float w = wic[(size_t)o * K];
                                for (uint32_t z = 0u; z < rem; z++) phase_buf[o][qi + z] += w * xs[z];
                            }
                        }
                    }
                    (void)u_cnt;
                }

                /* Interleave phase p directly into final Y[oc, ooff + (q0 + qi) * st + p] */
                for (uint32_t o = 0u; o < nr; o++) {
                    float *yo = t->Y + (size_t)(oc0 + o) * ostr + ooff + (size_t)q0 * st + p;
                    for (uint32_t qi = 0u; qi < qb; qi++) {
                        yo[(size_t)qi * st] = phase_buf[o][qi];
                    }
                }
            }
            /* Direct ReflectionPad1d((1, 0)): only the worker owning q0 == 0 writes index 0! */
            if (t->reflect_left1 && ooff >= 1u && q0 == 0u) {
                for (uint32_t o = 0u; o < nr; o++) {
                    float *yo_full = t->Y + (size_t)(oc0 + o) * ostr;
                    float *yo = yo_full + ooff;
                    yo_full[0] = (T_out > 1u) ? yo[1] : yo[0];
                }
            }
        }
        return;
    }

    /* General grouped fallback (1 < groups < C_in). */
    int lo = 0, hi = (int)C_out;
    if (nt > 1 && t->ex && kk_executor_linked()) {
        tripi_executor_split_range(t->ex, tid, nt, (int)C_out, 1, &lo, &hi);
    }
    const uint32_t ic_per_g = C_in / groups;
    const uint32_t oc_per_g = C_out / groups;
    for (int oc = lo; oc < hi; oc++) {
        float *yo_full = t->Y + (size_t)oc * ostr;
        float *yo = yo_full + ooff;
        float bv = t->b ? t->b[oc] : 0.0f;
        for (uint32_t to = 0u; to < T_out; to++) yo[to] = bv;
        uint32_t g = (uint32_t)oc / oc_per_g;
        uint32_t oc_local = (uint32_t)oc % oc_per_g;
        uint32_t ic_start = g * ic_per_g;
        uint32_t ic_end   = ic_start + ic_per_g;
        for (uint32_t ic = ic_start; ic < ic_end; ic++) {
            const float *xi = t->X + (size_t)ic * T_in;
            const float *wk = t->W + ((size_t)ic * oc_per_g + oc_local) * K;
            for (uint32_t ti = 0u; ti < T_in; ti++) {
                float xv = xi[ti];
                if (xv == 0.0f) continue;
                int64_t base = (int64_t)ti * (int64_t)st - (int64_t)pad;
                for (uint32_t k = 0u; k < K; k++) {
                    int64_t to = base + (int64_t)k;
                    if (to >= 0 && to < (int64_t)T_out) yo[to] += xv * wk[k];
                }
            }
        }
        if (t->reflect_left1 && ooff >= 1u) {
            yo_full[0] = (T_out > 1u) ? yo[1] : yo[0];
        }
    }
}

static void kk_conv_transpose1d_ex(TriPiExecutor *ex, const float *X, uint32_t C_in, uint32_t T_in,
                                   const float *W, const float *b, uint32_t C_out,
                                   uint32_t K, uint32_t stride, uint32_t pad, uint32_t groups,
                                   float *Y, uint32_t T_out, uint32_t out_stride,
                                   uint32_t out_offset, bool reflect_left1) {
    if (!X || !W || !Y || groups == 0u || C_in == 0u || C_out == 0u ||
        T_in == 0u || T_out == 0u || K == 0u || stride == 0u ||
        (C_in % groups) != 0u || (C_out % groups) != 0u) {
        return;
    }
    KkConvT1dTask task = { X, W, b, Y, C_in, C_out, T_in, T_out, K, stride, pad, groups,
                           out_stride, out_offset, reflect_left1, ex };
    if (ex && kk_executor_linked() && tripi_executor_get_active_threads(ex) > 1 &&
        (uint64_t)C_out * (uint64_t)(C_in / groups) * (uint64_t)K * (uint64_t)T_in >= 65536ULL) {
        tripi_executor_dispatch(ex, kk_conv_transpose1d_worker, &task);
    } else {
        kk_conv_transpose1d_worker(0, 1, &task);
    }
}

static void kk_conv_transpose1d(TriPiExecutor *ex, const float *X, uint32_t C_in, uint32_t T_in,
                                const float *W, const float *b, uint32_t C_out,
                                uint32_t K, uint32_t stride, uint32_t pad, uint32_t groups,
                                float *Y, uint32_t T_out) {
    kk_conv_transpose1d_ex(ex, X, C_in, T_in, W, b, C_out, K, stride, pad, groups,
                           Y, T_out, T_out, 0u, false);
}

/* Parallel NEON LayerNorm over last dim [T, C] -> [T, C] */
typedef struct {
    const float   *x;
    const float   *w;
    const float   *b;
    float         *y;
    uint32_t       T;
    uint32_t       C;
    float          eps;
    TriPiExecutor *ex;
} KkLnRowsTask;

static void kk_layer_norm_rows_worker(int tid, int nt, void *ctx) {
    KkLnRowsTask *lt = (KkLnRowsTask *)ctx;
    int lo = 0, hi = (int)lt->T;
    if (nt > 1 && lt->ex && kk_executor_linked()) {
        tripi_executor_split_range(lt->ex, tid, nt, (int)lt->T, 1, &lo, &hi);
    }
    const uint32_t C = lt->C;
    const double inv_c = 1.0 / (double)C;
    for (int t = lo; t < hi; t++) {
        const float *xr = lt->x + (size_t)t * C;
        float *yr = lt->y + (size_t)t * C;
        double mean = 0.0, var = 0.0;
#if defined(__aarch64__) && defined(__ARM_NEON)
        float64x2_t sm0 = vdupq_n_f64(0.0), sm1 = vdupq_n_f64(0.0);
        uint32_t c = 0u;
        for (; c + 4u <= C; c += 4u) {
            float32x4_t vx = vld1q_f32(xr + c);
            sm0 = vaddq_f64(sm0, vcvt_f64_f32(vget_low_f32(vx)));
            sm1 = vaddq_f64(sm1, vcvt_f64_f32(vget_high_f32(vx)));
        }
        mean = vaddvq_f64(vaddq_f64(sm0, sm1));
        for (; c < C; c++) mean += (double)xr[c];
        mean *= inv_c;

        float64x2_t vm = vdupq_n_f64(mean);
        float64x2_t sv0 = vdupq_n_f64(0.0), sv1 = vdupq_n_f64(0.0);
        c = 0u;
        for (; c + 4u <= C; c += 4u) {
            float32x4_t vx = vld1q_f32(xr + c);
            float64x2_t d0 = vsubq_f64(vcvt_f64_f32(vget_low_f32(vx)),  vm);
            float64x2_t d1 = vsubq_f64(vcvt_f64_f32(vget_high_f32(vx)), vm);
            sv0 = vfmaq_f64(sv0, d0, d0);
            sv1 = vfmaq_f64(sv1, d1, d1);
        }
        var = vaddvq_f64(vaddq_f64(sv0, sv1));
        for (; c < C; c++) { double d = (double)xr[c] - mean; var += d * d; }
        var *= inv_c;
        float inv = (float)(1.0 / sqrt(var + (double)lt->eps));
        float mf = (float)mean;
        float32x4_t vmf = vdupq_n_f32(mf), vinv = vdupq_n_f32(inv);
        c = 0u;
        if (lt->w && lt->b) {
            for (; c + 4u <= C; c += 4u) {
                float32x4_t n = vmulq_f32(vsubq_f32(vld1q_f32(xr + c), vmf), vinv);
                vst1q_f32(yr + c, vfmaq_f32(vld1q_f32(lt->b + c), n, vld1q_f32(lt->w + c)));
            }
        } else {
            for (; c + 4u <= C; c += 4u) {
                float32x4_t n = vmulq_f32(vsubq_f32(vld1q_f32(xr + c), vmf), vinv);
                if (lt->w) n = vmulq_f32(n, vld1q_f32(lt->w + c));
                if (lt->b) n = vaddq_f32(n, vld1q_f32(lt->b + c));
                vst1q_f32(yr + c, n);
            }
        }
        for (; c < C; c++) {
            float v = (xr[c] - mf) * inv;
            if (lt->w) v *= lt->w[c];
            if (lt->b) v += lt->b[c];
            yr[c] = v;
        }
#else
        for (uint32_t c = 0u; c < C; c++) mean += (double)xr[c];
        mean *= inv_c;
        for (uint32_t c = 0u; c < C; c++) { double d = (double)xr[c] - mean; var += d * d; }
        var *= inv_c;
        float inv = (float)(1.0 / sqrt(var + (double)lt->eps));
        float mf = (float)mean;
        for (uint32_t c = 0u; c < C; c++) {
            float v = (xr[c] - mf) * inv;
            if (lt->w) v *= lt->w[c];
            if (lt->b) v += lt->b[c];
            yr[c] = v;
        }
#endif
    }
}

static void kk_layer_norm_rows_par(TriPiExecutor *ex, const float *x, const float *w, const float *b,
                                   float *y, uint32_t T, uint32_t C, float eps) {
    if (T == 0u || C == 0u) return;
    KkLnRowsTask task = { x, w, b, y, T, C, eps, ex };
    if (ex && kk_executor_linked() && tripi_executor_get_active_threads(ex) > 1 &&
        T >= 8u && (uint64_t)T * (uint64_t)C >= 8192ULL) {
        tripi_executor_dispatch(ex, kk_layer_norm_rows_worker, &task);
    } else {
        kk_layer_norm_rows_worker(0, 1, &task);
    }
}

/* Time-blocked parallel channel-major LayerNorm: X [C, T] normalized over C at each t */
typedef struct {
    float         *x;
    const float   *gamma;
    const float   *beta;
    uint32_t       C;
    uint32_t       T;
    float          eps;
    TriPiExecutor *ex;
} KkLnCmTask;

static void kk_layer_norm_cm_worker(int tid, int nt, void *ctx) {
    KkLnCmTask *lt = (KkLnCmTask *)ctx;
    int lo = 0, hi = (int)lt->T;
    if (nt > 1 && lt->ex && kk_executor_linked()) {
        tripi_executor_split_range(lt->ex, tid, nt, (int)lt->T, 8, &lo, &hi);
    }
    const uint32_t C = lt->C;
    const uint32_t T = lt->T;
    const double inv_c = 1.0 / (double)C;

    /* Process 8 contiguous time steps per pass for spatial cacheline locality! */
    int t = lo;
    for (; t + 8 <= hi; t += 8) {
        double mean[8] = {0}, var[8] = {0};
        for (uint32_t c = 0u; c < C; c++) {
            const float *xc = lt->x + (size_t)c * T + t;
            for (int k = 0; k < 8; k++) mean[k] += (double)xc[k];
        }
        for (int k = 0; k < 8; k++) mean[k] *= inv_c;
        for (uint32_t c = 0u; c < C; c++) {
            const float *xc = lt->x + (size_t)c * T + t;
            for (int k = 0; k < 8; k++) { double d = (double)xc[k] - mean[k]; var[k] += d * d; }
        }
        float inv[8], mf[8];
        for (int k = 0; k < 8; k++) {
            inv[k] = (float)(1.0 / sqrt(var[k] * inv_c + (double)lt->eps));
            mf[k]  = (float)mean[k];
        }
#if defined(__aarch64__) && defined(__ARM_NEON)
        float32x4_t vmf0 = vld1q_f32(mf),  vmf1 = vld1q_f32(mf + 4);
        float32x4_t vin0 = vld1q_f32(inv), vin1 = vld1q_f32(inv + 4);
        for (uint32_t c = 0u; c < C; c++) {
            float *xc = lt->x + (size_t)c * T + t;
            float32x4_t n0 = vmulq_f32(vsubq_f32(vld1q_f32(xc),      vmf0), vin0);
            float32x4_t n1 = vmulq_f32(vsubq_f32(vld1q_f32(xc + 4u), vmf1), vin1);
            if (lt->gamma) { float32x4_t vg = vdupq_n_f32(lt->gamma[c]); n0 = vmulq_f32(n0, vg); n1 = vmulq_f32(n1, vg); }
            if (lt->beta)  { float32x4_t vb = vdupq_n_f32(lt->beta[c]);  n0 = vaddq_f32(n0, vb); n1 = vaddq_f32(n1, vb); }
            vst1q_f32(xc, n0); vst1q_f32(xc + 4u, n1);
        }
#else
        for (uint32_t c = 0u; c < C; c++) {
            float *xc = lt->x + (size_t)c * T + t;
            float g = lt->gamma ? lt->gamma[c] : 1.0f;
            float b = lt->beta  ? lt->beta[c]  : 0.0f;
            for (int k = 0; k < 8; k++) xc[k] = (xc[k] - mf[k]) * inv[k] * g + b;
        }
#endif
    }
    for (; t < hi; t++) {
        double mean = 0.0;
        for (uint32_t c = 0u; c < C; c++) mean += (double)lt->x[(size_t)c * T + t];
        mean *= inv_c;
        double var = 0.0;
        for (uint32_t c = 0u; c < C; c++) {
            double d = (double)lt->x[(size_t)c * T + t] - mean;
            var += d * d;
        }
        float inv = (float)(1.0 / sqrt(var * inv_c + (double)lt->eps));
        float mf  = (float)mean;
        for (uint32_t c = 0u; c < C; c++) {
            float v = (lt->x[(size_t)c * T + t] - mf) * inv;
            if (lt->gamma) v *= lt->gamma[c];
            if (lt->beta)  v += lt->beta[c];
            lt->x[(size_t)c * T + t] = v;
        }
    }
}

static void kk_layer_norm_cm_par(TriPiExecutor *ex, float *x, const float *gamma, const float *beta,
                                 uint32_t C, uint32_t T, float eps) {
    if (C == 0u || T == 0u) return;
    KkLnCmTask task = { x, gamma, beta, C, T, eps, ex };
    if (ex && kk_executor_linked() && tripi_executor_get_active_threads(ex) > 1 &&
        T >= 16u && (uint64_t)C * (uint64_t)T >= 8192ULL) {
        tripi_executor_dispatch(ex, kk_layer_norm_cm_worker, &task);
    } else {
        kk_layer_norm_cm_worker(0, 1, &task);
    }
}

/* Parallel vectorized elementwise helpers (LeakyReLU, Add, Scale, Blend). */
typedef struct {
    float         *dst;
    const float   *src;
    size_t         n;
    float          param;
    int            op; /* 0=leaky_relu, 1=add, 2=scale, 3=add_scale (dst=(src+dst)*param) */
    TriPiExecutor *ex;
} KkElemTask;

static void kk_elem_worker(int tid, int nt, void *ctx) {
    KkElemTask *e = (KkElemTask *)ctx;
    int chunks = (int)((e->n + 255u) / 256u);
    int lo = 0, hi = chunks;
    if (nt > 1 && e->ex && kk_executor_linked()) {
        tripi_executor_split_range(e->ex, tid, nt, chunks, 1, &lo, &hi);
    }
    size_t i = (size_t)lo * 256u;
    size_t end = (size_t)hi * 256u;
    if (end > e->n) end = e->n;
    if (e->op == 0) {
        float ns = e->param;
#if defined(__aarch64__) && defined(__ARM_NEON)
        float32x4_t vz = vdupq_n_f32(0.0f), vns = vdupq_n_f32(ns);
        for (; i + 4u <= end; i += 4u) {
            float32x4_t v = vld1q_f32(e->dst + i);
            vst1q_f32(e->dst + i, vbslq_f32(vcgeq_f32(v, vz), v, vmulq_f32(v, vns)));
        }
#endif
        for (; i < end; i++) e->dst[i] = kk_leaky_relu(e->dst[i], ns);
    } else if (e->op == 1) {
#if defined(__aarch64__) && defined(__ARM_NEON)
        for (; i + 4u <= end; i += 4u) {
            vst1q_f32(e->dst + i, vaddq_f32(vld1q_f32(e->dst + i), vld1q_f32(e->src + i)));
        }
#endif
        for (; i < end; i++) e->dst[i] += e->src[i];
    } else if (e->op == 2) {
        float sc = e->param;
#if defined(__aarch64__) && defined(__ARM_NEON)
        float32x4_t vsc = vdupq_n_f32(sc);
        for (; i + 4u <= end; i += 4u) vst1q_f32(e->dst + i, vmulq_f32(vld1q_f32(e->dst + i), vsc));
#endif
        for (; i < end; i++) e->dst[i] *= sc;
    } else {
        float sc = e->param;
#if defined(__aarch64__) && defined(__ARM_NEON)
        float32x4_t vsc = vdupq_n_f32(sc);
        for (; i + 4u <= end; i += 4u) {
            vst1q_f32(e->dst + i, vmulq_f32(vaddq_f32(vld1q_f32(e->src + i), vld1q_f32(e->dst + i)), vsc));
        }
#endif
        for (; i < end; i++) e->dst[i] = (e->src[i] + e->dst[i]) * sc;
    }
}

static void kk_elem_par(TriPiExecutor *ex, float *dst, const float *src, size_t n, float param, int op) {
    if (n == 0u) return;
    KkElemTask task = { dst, src, n, param, op, ex };
    if (ex && kk_executor_linked() && tripi_executor_get_active_threads(ex) > 1 && n >= 16384u) {
        tripi_executor_dispatch(ex, kk_elem_worker, &task);
    } else {
        kk_elem_worker(0, 1, &task);
    }
}

/* ============================================================================
 * Kokoro Weight Structures (Exact 548-Tensor Architecture)
 * ============================================================================ */

typedef struct {
    float   *w; /* [out_dim, in_dim] */
    float   *b; /* [out_dim] or NULL */
    uint32_t out_dim;
    uint32_t in_dim;
} KkLinearW;

typedef struct {
    float   *w; /* [c_out, c_in / groups, k] (weight_norm folded at load time!) */
    float   *b; /* [c_out] or NULL */
    uint32_t c_out;
    uint32_t c_in;
    uint32_t k;
    uint32_t groups;
} KkConvW;

typedef struct {
    /* Forward + reverse single-layer BiLSTM weights */
    uint32_t input_size;
    uint32_t hidden_size; /* per direction; output is 2 * hidden_size */
    float   *w_ih_f;      /* [4*H, I] */
    float   *w_hh_f;      /* [4*H, H] */
    float   *b_f;         /* [4*H] = b_ih + b_hh */
    float   *w_ih_r;      /* [4*H, I] */
    float   *w_hh_r;      /* [4*H, H] */
    float   *b_r;         /* [4*H] = b_ih_r + b_hh_r */
} KkBiLstmW;

typedef struct {
    KkLinearW fc;     /* [2*C, style_dim] */
    float    *norm_w; /* optional InstanceNorm1d affine weight [C] */
    float    *norm_b; /* optional InstanceNorm1d affine bias [C] */
    uint32_t  channels;
} KkAdaIn1dW;

typedef struct {
    bool       upsample;
    bool       learned_sc;
    uint32_t   dim_in;
    uint32_t   dim_out;
    KkConvW    conv1;
    KkConvW    conv2;
    KkAdaIn1dW norm1;
    KkAdaIn1dW norm2;
    KkConvW    conv1x1; /* present when learned_sc */
    KkConvW    pool;    /* depthwise ConvTranspose1d when upsample */
} KkAdainResBlk1dW;

typedef struct {
    uint32_t   channels;
    uint32_t   kernel_size;
    uint32_t   dilations[3];
    KkConvW    convs1[3];
    KkConvW    convs2[3];
    KkAdaIn1dW adain1[3];
    KkAdaIn1dW adain2[3];
    float     *alpha1[3]; /* [channels] */
    float     *alpha2[3]; /* [channels] */
} KkAdaInResBlock1W;

typedef struct {
    char     voice_id[TRIPI_AUDIO_VOICE_ID_MAX];
    char     language[TRIPI_AUDIO_LANG_MAX];
    char     sha256[TRIPI_SHA256_HEX];
    float   *data;     /* [n_slots, 2*style_dim] */
    uint32_t n_slots;
    uint32_t vec_dim;  /* 2*style_dim */
} KkVoicePack;

typedef struct {
    char *word;
    char *ipa;
} KkExtLexEntry;

typedef struct {
    uint32_t codepoint;
    uint8_t  token_id;
    char     utf8[5];
} KkVocabEntry;

struct TriPiKokoro {
    TriPiKokoroConfig cfg;
    char              model_id[TRIPI_AUDIO_MODEL_ID_MAX];
    char              sha256[TRIPI_SHA256_HEX];

    TriPiExecutor    *executor;
    bool              owns_executor;

    /* Phoneme vocabulary (loaded from config.json, fallback to default 114-char vocab) */
    KkVocabEntry     *vocab;
    size_t            n_vocab;
    char              id_to_utf8[256][5];

    /* Optional external lexicon override (sorted for binary search) */
    KkExtLexEntry    *ext_lex;
    size_t            n_ext_lex;

    /* Loaded voices */
    KkVoicePack       voices[KK_MAX_VOICES];
    size_t            n_voices;

    /* 1. PLBERT (ALBERT shared layer) */
    float            *bert_word_emb;  /* [n_token, emb_dim] */
    float            *bert_pos_emb;   /* [max_pos, emb_dim] */
    float            *bert_type_emb;  /* [2, emb_dim] */
    float            *bert_emb_ln_w;  /* [emb_dim] */
    float            *bert_emb_ln_b;  /* [emb_dim] */
    KkLinearW         bert_map_in;    /* [plbert_hidden, emb_dim] */
    KkLinearW         bert_q, bert_k, bert_v, bert_dense;
    float            *bert_attn_ln_w, *bert_attn_ln_b;
    KkLinearW         bert_ffn, bert_ffn_out;
    float            *bert_full_ln_w, *bert_full_ln_b;

    /* 2. bert_encoder */
    KkLinearW         bert_encoder;   /* [hidden_dim, plbert_hidden] */

    /* 3. text_encoder */
    float            *te_emb;         /* [n_token, hidden_dim] */
    KkConvW          *te_cnn;         /* [n_layer] */
    float           **te_ln_gamma;    /* [n_layer][hidden_dim] */
    float           **te_ln_beta;     /* [n_layer][hidden_dim] */
    KkBiLstmW         te_lstm;

    /* 4. predictor */
    KkBiLstmW        *dur_lstms;      /* [n_layer] */
    KkLinearW        *dur_adaln_fc;   /* [n_layer] */
    KkBiLstmW         pred_lstm;
    KkLinearW         dur_proj;
    KkBiLstmW         pred_shared;
    KkAdainResBlk1dW  pred_f0[3];
    KkAdainResBlk1dW  pred_n[3];
    KkConvW           pred_f0_proj;
    KkConvW           pred_n_proj;

    /* 5. decoder (iSTFTNet) */
    KkAdainResBlk1dW  dec_encode;
    KkAdainResBlk1dW  dec_decode[4];
    KkConvW           dec_f0_conv;
    KkConvW           dec_n_conv;
    KkConvW           dec_asr_res;
    KkLinearW         gen_source_linear;
    KkConvW           gen_ups[TRIPI_KOKORO_MAX_UPSAMPLES];
    KkConvW           gen_noise_convs[TRIPI_KOKORO_MAX_UPSAMPLES];
    KkAdaInResBlock1W gen_noise_res[TRIPI_KOKORO_MAX_UPSAMPLES];
    KkAdaInResBlock1W gen_resblocks[TRIPI_KOKORO_MAX_UPSAMPLES * TRIPI_KOKORO_MAX_RESBLOCK_KERNELS];
    KkConvW           gen_conv_post;

    /* 6. Immutable precomputed STFT/iSTFT Hann window & trig tables (populated once at load!) */
    uint32_t          stft_n_fft;
    uint32_t          stft_n_bins;
    float            *stft_win;       /* [n_fft] */
    float            *stft_win2;      /* [n_fft] win[n]^2 */
    float            *stft_cos;       /* [n_bins * n_fft] */
    float            *stft_sin;       /* [n_bins * n_fft] */
    float            *istft_cos;      /* [n_fft * n_bins] */
    float            *istft_sin;      /* [n_fft * n_bins] */
};

/* ============================================================================
 * Freeing Helpers
 * ============================================================================ */

static void kk_linear_free(KkLinearW *l) {
    free(l->w); free(l->b); memset(l, 0, sizeof(*l));
}

static void kk_conv_free(KkConvW *c) {
    free(c->w); free(c->b); memset(c, 0, sizeof(*c));
}

static void kk_bilstm_free(KkBiLstmW *l) {
    free(l->w_ih_f); free(l->w_hh_f); free(l->b_f);
    free(l->w_ih_r); free(l->w_hh_r); free(l->b_r);
    memset(l, 0, sizeof(*l));
}

static void kk_adain1d_free(KkAdaIn1dW *a) {
    kk_linear_free(&a->fc);
    free(a->norm_w); free(a->norm_b);
    memset(a, 0, sizeof(*a));
}

static void kk_adain_resblk_free(KkAdainResBlk1dW *b) {
    kk_conv_free(&b->conv1);
    kk_conv_free(&b->conv2);
    kk_adain1d_free(&b->norm1);
    kk_adain1d_free(&b->norm2);
    kk_conv_free(&b->conv1x1);
    kk_conv_free(&b->pool);
    memset(b, 0, sizeof(*b));
}

static void kk_resblock1_free(KkAdaInResBlock1W *r) {
    for (int i = 0; i < 3; i++) {
        kk_conv_free(&r->convs1[i]);
        kk_conv_free(&r->convs2[i]);
        kk_adain1d_free(&r->adain1[i]);
        kk_adain1d_free(&r->adain2[i]);
        free(r->alpha1[i]);
        free(r->alpha2[i]);
    }
    memset(r, 0, sizeof(*r));
}

void tripi_kokoro_free(TriPiKokoro *k) {
    if (!k) return;
    if (k->owns_executor && k->executor && kk_executor_linked()) {
        tripi_executor_destroy(k->executor);
    }
    free(k->vocab);
    for (size_t i = 0; i < k->n_ext_lex; i++) {
        free(k->ext_lex[i].word);
        free(k->ext_lex[i].ipa);
    }
    free(k->ext_lex);
    for (size_t i = 0; i < k->n_voices; i++) free(k->voices[i].data);

    free(k->bert_word_emb); free(k->bert_pos_emb); free(k->bert_type_emb);
    free(k->bert_emb_ln_w); free(k->bert_emb_ln_b);
    kk_linear_free(&k->bert_map_in);
    kk_linear_free(&k->bert_q); kk_linear_free(&k->bert_k);
    kk_linear_free(&k->bert_v); kk_linear_free(&k->bert_dense);
    free(k->bert_attn_ln_w); free(k->bert_attn_ln_b);
    kk_linear_free(&k->bert_ffn); kk_linear_free(&k->bert_ffn_out);
    free(k->bert_full_ln_w); free(k->bert_full_ln_b);
    kk_linear_free(&k->bert_encoder);

    free(k->te_emb);
    if (k->te_cnn) {
        for (uint32_t i = 0; i < k->cfg.n_layer; i++) kk_conv_free(&k->te_cnn[i]);
        free(k->te_cnn);
    }
    if (k->te_ln_gamma) {
        for (uint32_t i = 0; i < k->cfg.n_layer; i++) free(k->te_ln_gamma[i]);
        free(k->te_ln_gamma);
    }
    if (k->te_ln_beta) {
        for (uint32_t i = 0; i < k->cfg.n_layer; i++) free(k->te_ln_beta[i]);
        free(k->te_ln_beta);
    }
    kk_bilstm_free(&k->te_lstm);

    if (k->dur_lstms) {
        for (uint32_t i = 0; i < k->cfg.n_layer; i++) kk_bilstm_free(&k->dur_lstms[i]);
        free(k->dur_lstms);
    }
    if (k->dur_adaln_fc) {
        for (uint32_t i = 0; i < k->cfg.n_layer; i++) kk_linear_free(&k->dur_adaln_fc[i]);
        free(k->dur_adaln_fc);
    }
    kk_bilstm_free(&k->pred_lstm);
    kk_linear_free(&k->dur_proj);
    kk_bilstm_free(&k->pred_shared);
    for (int i = 0; i < 3; i++) {
        kk_adain_resblk_free(&k->pred_f0[i]);
        kk_adain_resblk_free(&k->pred_n[i]);
    }
    kk_conv_free(&k->pred_f0_proj);
    kk_conv_free(&k->pred_n_proj);

    kk_adain_resblk_free(&k->dec_encode);
    for (int i = 0; i < 4; i++) kk_adain_resblk_free(&k->dec_decode[i]);
    kk_conv_free(&k->dec_f0_conv);
    kk_conv_free(&k->dec_n_conv);
    kk_conv_free(&k->dec_asr_res);
    kk_linear_free(&k->gen_source_linear);
    for (uint32_t i = 0; i < TRIPI_KOKORO_MAX_UPSAMPLES; i++) {
        kk_conv_free(&k->gen_ups[i]);
        kk_conv_free(&k->gen_noise_convs[i]);
        kk_resblock1_free(&k->gen_noise_res[i]);
    }
    for (uint32_t i = 0; i < TRIPI_KOKORO_MAX_UPSAMPLES * TRIPI_KOKORO_MAX_RESBLOCK_KERNELS; i++) {
        kk_resblock1_free(&k->gen_resblocks[i]);
    }
    kk_conv_free(&k->gen_conv_post);
    free(k->stft_win);
    free(k->stft_win2);
    free(k->stft_cos);
    free(k->stft_sin);
    free(k->istft_cos);
    free(k->istft_sin);
    free(k);
}

/* ============================================================================
 * Pure-C11 English Text Normalizer + Built-in Lexicon + Stemmer + LTS G2P
 * ============================================================================ */

typedef struct {
    char  *buf;
    size_t len;
    size_t cap;
} KkStrBuf;

static bool kk_sb_reserve(KkStrBuf *sb, size_t add) {
    if (sb->len + add + 1u <= sb->cap) return true;
    size_t ncap = sb->cap ? sb->cap * 2u : 128u;
    while (ncap < sb->len + add + 1u) ncap *= 2u;
    char *nb = (char *)realloc(sb->buf, ncap);
    if (!nb) return false;
    sb->buf = nb;
    sb->cap = ncap;
    return true;
}

static bool kk_sb_append(KkStrBuf *sb, const char *s, size_t n) {
    if (n == 0u) return true;
    if (!kk_sb_reserve(sb, n)) return false;
    memcpy(sb->buf + sb->len, s, n);
    sb->len += n;
    sb->buf[sb->len] = '\0';
    return true;
}

static bool kk_sb_puts(KkStrBuf *sb, const char *s) {
    return s ? kk_sb_append(sb, s, strlen(s)) : true;
}

static bool kk_sb_putc(KkStrBuf *sb, char c) {
    return kk_sb_append(sb, &c, 1u);
}

static void kk_sb_space_word(KkStrBuf *sb, const char *word) {
    if (!word || !word[0]) return;
    if (sb->len > 0u && sb->buf[sb->len - 1u] != ' ' &&
        sb->buf[sb->len - 1u] != '(' && sb->buf[sb->len - 1u] != '"') {
        (void)kk_sb_putc(sb, ' ');
    }
    (void)kk_sb_puts(sb, word);
}

static const char *const k_ones[] = {
    "zero","one","two","three","four","five","six","seven","eight","nine",
    "ten","eleven","twelve","thirteen","fourteen","fifteen","sixteen","seventeen","eighteen","nineteen"
};
static const char *const k_tens[] = {
    "","","twenty","thirty","forty","fifty","sixty","seventy","eighty","ninety"
};
static const char *const k_ord_ones[] = {
    "zeroth","first","second","third","fourth","fifth","sixth","seventh","eighth","ninth",
    "tenth","eleventh","twelfth","thirteenth","fourteenth","fifteenth","sixteenth",
    "seventeenth","eighteenth","nineteenth"
};
static const char *const k_ord_tens[] = {
    "","","twentieth","thirtieth","fortieth","fiftieth","sixtieth","seventieth","eightieth","ninetieth"
};

static void kk_num_under_1000(KkStrBuf *sb, uint64_t n, bool ordinal) {
    if (n >= 100u) {
        kk_sb_space_word(sb, k_ones[n / 100u]);
        uint64_t rem = n % 100u;
        kk_sb_space_word(sb, (ordinal && rem == 0u) ? "hundredth" : "hundred");
        n = rem;
        if (n == 0u) return;
    }
    if (n < 20u) {
        kk_sb_space_word(sb, ordinal ? k_ord_ones[n] : k_ones[n]);
    } else {
        uint64_t t = n / 10u;
        uint64_t o = n % 10u;
        if (o == 0u) {
            kk_sb_space_word(sb, ordinal ? k_ord_tens[t] : k_tens[t]);
        } else {
            kk_sb_space_word(sb, k_tens[t]);
            kk_sb_space_word(sb, ordinal ? k_ord_ones[o] : k_ones[o]);
        }
    }
}

static void kk_number_to_words(KkStrBuf *sb, uint64_t n, bool ordinal) {
    if (n == 0u) {
        kk_sb_space_word(sb, ordinal ? "zeroth" : "zero");
        return;
    }
    static const struct { uint64_t div; const char *name; const char *ord; } scales[] = {
        { 1000000000000ULL, "trillion", "trillionth" },
        { 1000000000ULL,    "billion",  "billionth"  },
        { 1000000ULL,       "million",  "millionth"  },
        { 1000ULL,          "thousand", "thousandth" },
    };
    for (size_t i = 0; i < 4u; i++) {
        if (n >= scales[i].div) {
            uint64_t q = n / scales[i].div;
            uint64_t r = n % scales[i].div;
            kk_num_under_1000(sb, q, false);
            kk_sb_space_word(sb, (ordinal && r == 0u) ? scales[i].ord : scales[i].name);
            n = r;
        }
    }
    if (n > 0u) kk_num_under_1000(sb, n, ordinal);
}

static bool kk_match_abbrev(const char *s, size_t *consumed, const char **expansion) {
    static const struct { const char *abbr; const char *exp; } tbl[] = {
        { "Prof.", "professor" }, { "Mrs.", "missus" }, { "Mr.", "mister" },
        { "Ms.", "miz" }, { "Dr.", "doctor" }, { "St.", "saint" },
        { "Jr.", "junior" }, { "Sr.", "senior" }, { "vs.", "versus" },
        { "etc.", "et cetera" }, { "e.g.", "for example" }, { "i.e.", "that is" },
        { "Inc.", "incorporated" }, { "Ltd.", "limited" }, { "Ave.", "avenue" },
        { "Blvd.", "boulevard" },
    };
    for (size_t i = 0; i < sizeof(tbl) / sizeof(tbl[0]); i++) {
        size_t al = strlen(tbl[i].abbr);
        if (strncasecmp(s, tbl[i].abbr, al) == 0) {
            char next = s[al];
            if (next == '\0' || next == ' ' || next == '\t' || next == '\n' ||
                next == ',' || next == ';' || next == ':' || next == ')') {
                *consumed  = al;
                *expansion = tbl[i].exp;
                return true;
            }
        }
    }
    return false;
}

TriPiAudioError tripi_kokoro_normalize_english(const char *text,
                                               char **out_norm,
                                               size_t *out_len) {
    if (!text || !out_norm || !out_len) return TRIPI_AUDIO_ERR_INVALID_ARG;
    *out_norm = NULL;
    *out_len  = 0u;

    KkStrBuf sb = { NULL, 0u, 0u };
    if (!kk_sb_reserve(&sb, strlen(text) + 64u)) return TRIPI_AUDIO_ERR_OOM;
    sb.buf[0] = '\0';

    const char *p = text;
    while (*p != '\0') {
        /* Preserve inline /raw_ipa/ passthrough blocks verbatim! */
        if (*p == '/') {
            const char *close = strchr(p + 1, '/');
            if (close && close > p + 1) {
                if (sb.len > 0u && sb.buf[sb.len - 1u] != ' ') kk_sb_putc(&sb, ' ');
                kk_sb_append(&sb, p, (size_t)(close - p + 1));
                p = close + 1;
                continue;
            }
        }

        /* Whitespace normalization */
        if (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') {
            if (sb.len > 0u && sb.buf[sb.len - 1u] != ' ') kk_sb_putc(&sb, ' ');
            while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
            continue;
        }

        /* Currency: $ / £ / € followed by digits */
        const char *cur_sing = NULL, *cur_plur = NULL, *sub_sing = NULL, *sub_plur = NULL;
        size_t cur_len = 0u;
        if (*p == '$') {
            cur_sing = "dollar"; cur_plur = "dollars"; sub_sing = "cent"; sub_plur = "cents"; cur_len = 1u;
        } else if ((unsigned char)p[0] == 0xC2u && (unsigned char)p[1] == 0xA3u) { /* £ */
            cur_sing = "pound"; cur_plur = "pounds"; sub_sing = "penny"; sub_plur = "pence"; cur_len = 2u;
        } else if ((unsigned char)p[0] == 0xE2u && (unsigned char)p[1] == 0x82u && (unsigned char)p[2] == 0xACu) { /* € */
            cur_sing = "euro"; cur_plur = "euros"; sub_sing = "cent"; sub_plur = "cents"; cur_len = 3u;
        }
        if (cur_len > 0u && isdigit((unsigned char)p[cur_len])) {
            p += cur_len;
            uint64_t whole = 0;
            while (isdigit((unsigned char)*p) || (*p == ',' && isdigit((unsigned char)p[1]))) {
                if (*p != ',') {
                    if (whole < 100000000000000ULL) whole = whole * 10u + (uint64_t)(*p - '0');
                }
                p++;
            }
            uint64_t cents = 0;
            bool has_cents = false;
            if (*p == '.' && isdigit((unsigned char)p[1])) {
                p++;
                int nd = 0;
                while (isdigit((unsigned char)*p)) {
                    if (nd < 2) { cents = cents * 10u + (uint64_t)(*p - '0'); nd++; }
                    p++;
                }
                if (nd == 1) cents *= 10u;
                has_cents = (cents > 0u);
            }
            kk_number_to_words(&sb, whole, false);
            kk_sb_space_word(&sb, whole == 1u ? cur_sing : cur_plur);
            if (has_cents) {
                kk_sb_space_word(&sb, "and");
                kk_number_to_words(&sb, cents, false);
                kk_sb_space_word(&sb, cents == 1u ? sub_sing : sub_plur);
            }
            continue;
        }

        /* Abbreviations (must start at word boundary) */
        if (isalpha((unsigned char)*p) && (p == text || !isalpha((unsigned char)p[-1]))) {
            size_t adv = 0u;
            const char *exp = NULL;
            if (kk_match_abbrev(p, &adv, &exp)) {
                kk_sb_space_word(&sb, exp);
                p += adv;
                continue;
            }
        }

        /* Numbers, negative numbers, ordinals, decimals, times, years, percentages */
        if (isdigit((unsigned char)*p) ||
            (*p == '-' && isdigit((unsigned char)p[1]) &&
             (p == text || p[-1] == ' ' || p[-1] == '(' || p[-1] == '\n'))) {
            if (*p == '-') {
                kk_sb_space_word(&sb, "minus");
                p++;
            }
            const char *num_start = p;
            uint64_t val = 0;
            size_t ndigits = 0u;
            bool has_comma = false;
            while (isdigit((unsigned char)*p) || (*p == ',' && isdigit((unsigned char)p[1]))) {
                if (*p == ',') { has_comma = true; p++; continue; }
                if (val < 100000000000000ULL) val = val * 10u + (uint64_t)(*p - '0');
                ndigits++;
                p++;
            }

            /* Check time HH:MM */
            if (!has_comma && ndigits <= 2u && *p == ':' &&
                isdigit((unsigned char)p[1]) && isdigit((unsigned char)p[2]) &&
                !isdigit((unsigned char)p[3])) {
                uint64_t mins = (uint64_t)(p[1] - '0') * 10u + (uint64_t)(p[2] - '0');
                p += 3;
                kk_number_to_words(&sb, val, false);
                if (mins == 0u) {
                    /* e.g. 3:00 -> three o'clock? keep "three" or "three hundred" -> "three" */
                } else if (mins < 10u) {
                    kk_sb_space_word(&sb, "oh");
                    kk_number_to_words(&sb, mins, false);
                } else {
                    kk_number_to_words(&sb, mins, false);
                }
                continue;
            }

            /* Check ordinal suffix (1st, 2nd, 3rd, 4th) */
            bool is_ord = false;
            if ((strncasecmp(p, "st", 2) == 0 || strncasecmp(p, "nd", 2) == 0 ||
                 strncasecmp(p, "rd", 2) == 0 || strncasecmp(p, "th", 2) == 0) &&
                !isalpha((unsigned char)p[2])) {
                is_ord = true;
                p += 2;
            }

            /* Check 4-digit year heuristic (1100..2099 without commas/decimals/ordinals) */
            if (!has_comma && !is_ord && ndigits == 4u && *p != '.' &&
                val >= 1100u && val <= 2099u && num_start[0] != '0') {
                uint64_t hi = val / 100u;
                uint64_t lo = val % 100u;
                if (val >= 2000u && val <= 2009u) {
                    kk_number_to_words(&sb, val, false);
                } else {
                    kk_number_to_words(&sb, hi, false);
                    if (lo == 0u) {
                        kk_sb_space_word(&sb, "hundred");
                    } else if (lo < 10u) {
                        kk_sb_space_word(&sb, "oh");
                        kk_number_to_words(&sb, lo, false);
                    } else {
                        kk_number_to_words(&sb, lo, false);
                    }
                }
            } else {
                kk_number_to_words(&sb, val, is_ord);
            }

            /* Fractional decimal digits */
            if (!is_ord && *p == '.' && isdigit((unsigned char)p[1])) {
                p++;
                kk_sb_space_word(&sb, "point");
                while (isdigit((unsigned char)*p)) {
                    kk_sb_space_word(&sb, k_ones[*p - '0']);
                    p++;
                }
            }

            /* Trailing unit/symbol */
            if (*p == '%') {
                kk_sb_space_word(&sb, "percent");
                p++;
            } else if (strncmp(p, "kHz", 3) == 0 && !isalpha((unsigned char)p[3])) {
                kk_sb_space_word(&sb, "kilohertz"); p += 3;
            } else if (strncmp(p, "MHz", 3) == 0 && !isalpha((unsigned char)p[3])) {
                kk_sb_space_word(&sb, "megahertz"); p += 3;
            } else if (strncmp(p, "GHz", 3) == 0 && !isalpha((unsigned char)p[3])) {
                kk_sb_space_word(&sb, "gigahertz"); p += 3;
            } else if (strncmp(p, "GB", 2) == 0 && !isalpha((unsigned char)p[2])) {
                kk_sb_space_word(&sb, "gigabytes"); p += 2;
            } else if (strncmp(p, "MB", 2) == 0 && !isalpha((unsigned char)p[2])) {
                kk_sb_space_word(&sb, "megabytes"); p += 2;
            } else if (strncmp(p, "KB", 2) == 0 && !isalpha((unsigned char)p[2])) {
                kk_sb_space_word(&sb, "kilobytes"); p += 2;
            } else if (strncmp(p, "ms", 2) == 0 && !isalpha((unsigned char)p[2])) {
                kk_sb_space_word(&sb, "milliseconds"); p += 2;
            }
            continue;
        }

        /* Common symbols */
        if (*p == '&') { kk_sb_space_word(&sb, "and"); p++; continue; }
        if (*p == '%') { kk_sb_space_word(&sb, "percent"); p++; continue; }
        if (*p == '+') { kk_sb_space_word(&sb, "plus"); p++; continue; }
        if (*p == '@') { kk_sb_space_word(&sb, "at"); p++; continue; }
        if (*p == '=') { kk_sb_space_word(&sb, "equals"); p++; continue; }

        /* Ellipsis "..." -> "…" (U+2026) */
        if (p[0] == '.' && p[1] == '.' && p[2] == '.') {
            kk_sb_puts(&sb, "\xe2\x80\xa6");
            p += 3;
            continue;
        }
        /* Double dash "--" -> "—" (U+2014) */
        if (p[0] == '-' && p[1] == '-') {
            kk_sb_puts(&sb, "\xe2\x80\x94");
            p += 2;
            continue;
        }

        kk_sb_putc(&sb, *p++);
    }

    /* Trim trailing whitespace */
    while (sb.len > 0u && sb.buf[sb.len - 1u] == ' ') sb.buf[--sb.len] = '\0';

    *out_norm = sb.buf;
    *out_len  = sb.len;
    return TRIPI_AUDIO_OK;
}

/* Lookup a lowercase word in compiled-in .rodata Misaki lexicon (O(log N) binary search).
 * Writes UTF-8 Misaki IPA into out_ipa (NUL-terminated) and returns true if found. */
static bool kk_builtin_lex_lookup(const char *word_lower, char *out_ipa, size_t out_cap) {
    uint32_t lo = 0u;
    uint32_t hi = TRIPI_KOKORO_LEXICON_COUNT;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2u;
        const char *entry_w = (const char *)(k_kokoro_lex_blob + k_kokoro_lex_off[mid]);
        int cmp = strcmp(word_lower, entry_w);
        if (cmp == 0) {
            /* Advance past NUL to 1-byte Kokoro vocab IDs */
            const uint8_t *ids = (const uint8_t *)(entry_w + strlen(entry_w) + 1u);
            /* Build fast ID -> UTF-8 lookup using default vocab */
            size_t pos = 0u;
            for (size_t i = 0; ids[i] != 0u; i++) {
                uint8_t vid = ids[i];
                /* Binary search k_kokoro_default_vocab (sorted by token_id!) */
                uint32_t vlo = 0u, vhi = TRIPI_KOKORO_DEFAULT_VOCAB_COUNT;
                while (vlo < vhi) {
                    uint32_t vm = vlo + (vhi - vlo) / 2u;
                    if (k_kokoro_default_vocab[vm].token_id == vid) {
                        const char *u = k_kokoro_default_vocab[vm].utf8;
                        size_t ul = strlen(u);
                        if (pos + ul + 1u < out_cap) {
                            memcpy(out_ipa + pos, u, ul);
                            pos += ul;
                        }
                        break;
                    } else if (k_kokoro_default_vocab[vm].token_id < vid) {
                        vlo = vm + 1u;
                    } else {
                        vhi = vm;
                    }
                }
            }
            out_ipa[pos] = '\0';
            return pos > 0u;
        }
        if (cmp < 0) hi = mid;
        else lo = mid + 1u;
    }
    return false;
}

static bool kk_ext_lex_lookup(const TriPiKokoro *k, const char *word_lower,
                              char *out_ipa, size_t out_cap) {
    if (!k || !k->ext_lex || k->n_ext_lex == 0u) return false;
    size_t lo = 0u, hi = k->n_ext_lex;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2u;
        int cmp = strcmp(word_lower, k->ext_lex[mid].word);
        if (cmp == 0) {
            snprintf(out_ipa, out_cap, "%s", k->ext_lex[mid].ipa);
            return out_ipa[0] != '\0';
        }
        if (cmp < 0) hi = mid;
        else lo = mid + 1u;
    }
    return false;
}

static bool kk_lex_lookup_any(const TriPiKokoro *k_opt, const char *word_lower,
                              char *out_ipa, size_t out_cap) {
    if (kk_ext_lex_lookup(k_opt, word_lower, out_ipa, out_cap)) return true;
    return kk_builtin_lex_lookup(word_lower, out_ipa, out_cap);
}

/* Check last phoneme voicing for English -s / -ed morphological suffix rules */
static bool kk_ipa_ends_sibilant(const char *ipa) {
    size_t n = strlen(ipa);
    if (n == 0u) return false;
    char last = ipa[n - 1u];
    if (last == 's' || last == 'z') return true;
    if (n >= 2u) {
        const unsigned char *u = (const unsigned char *)(ipa + n - 2u);
        /* ʃ (CA 83), ʒ (CA 92), ʧ (CA A7), ʤ (CA A4) */
        if (u[0] == 0xCAu && (u[1] == 0x83u || u[1] == 0x92u || u[1] == 0xA7u || u[1] == 0xA4u)) {
            return true;
        }
    }
    return false;
}

static bool kk_ipa_ends_voiceless(const char *ipa) {
    size_t n = strlen(ipa);
    if (n == 0u) return false;
    char last = ipa[n - 1u];
    if (last == 'p' || last == 't' || last == 'k' || last == 'f') return true;
    if (n >= 2u) {
        const unsigned char *u = (const unsigned char *)(ipa + n - 2u);
        if (u[0] == 0xCEu && u[1] == 0xB8u) return true; /* θ */
    }
    return false;
}

static bool kk_morph_lookup(const TriPiKokoro *k_opt, const char *w,
                            char *out_ipa, size_t out_cap) {
    size_t n = strlen(w);
    char stem[64];
    char base[128];
    if (n < 3u || n >= sizeof(stem)) return false;

    /* Possessive 's */
    if (n > 2u && w[n - 2u] == '\'' && w[n - 1u] == 's') {
        memcpy(stem, w, n - 2u); stem[n - 2u] = '\0';
        if (kk_lex_lookup_any(k_opt, stem, base, sizeof(base))) {
            const char *suf = kk_ipa_ends_sibilant(base) ? "\xe1\xb5\xbbz"
                            : (kk_ipa_ends_voiceless(base) ? "s" : "z");
            snprintf(out_ipa, out_cap, "%s%s", base, suf);
            return true;
        }
    }
    /* Plural / 3sg -ies -> -y */
    if (n > 4u && strcmp(w + n - 3u, "ies") == 0) {
        memcpy(stem, w, n - 3u); stem[n - 3u] = 'y'; stem[n - 2u] = '\0';
        if (kk_lex_lookup_any(k_opt, stem, base, sizeof(base))) {
            snprintf(out_ipa, out_cap, "%sz", base);
            return true;
        }
    }
    /* Plural / 3sg -es / -s */
    if (n > 3u && w[n - 1u] == 's' && w[n - 2u] != 's') {
        memcpy(stem, w, n - 1u); stem[n - 1u] = '\0';
        if (kk_lex_lookup_any(k_opt, stem, base, sizeof(base))) {
            const char *suf = kk_ipa_ends_sibilant(base) ? "\xe1\xb5\xbbz"
                            : (kk_ipa_ends_voiceless(base) ? "s" : "z");
            snprintf(out_ipa, out_cap, "%s%s", base, suf);
            return true;
        }
        if (n > 4u && w[n - 2u] == 'e') {
            memcpy(stem, w, n - 2u); stem[n - 2u] = '\0';
            if (kk_lex_lookup_any(k_opt, stem, base, sizeof(base))) {
                snprintf(out_ipa, out_cap, "%s\xe1\xb5\xbbz", base);
                return true;
            }
        }
    }
    /* Past -ed / -d / -ied */
    if (n > 4u && strcmp(w + n - 2u, "ed") == 0) {
        const char *cands[3] = { NULL, NULL, NULL };
        char c0[64], c1[64], c2[64];
        memcpy(c0, w, n - 2u); c0[n - 2u] = '\0'; cands[0] = c0;
        memcpy(c1, w, n - 1u); c1[n - 1u] = '\0'; cands[1] = c1;
        if (n > 4u && w[n - 3u] == 'i') {
            memcpy(c2, w, n - 3u); c2[n - 3u] = 'y'; c2[n - 2u] = '\0'; cands[2] = c2;
        } else if (n > 4u && w[n - 3u] == w[n - 4u]) {
            memcpy(c2, w, n - 3u); c2[n - 3u] = '\0'; cands[2] = c2;
        }
        for (int ci = 0; ci < 3; ci++) {
            if (cands[ci] && kk_lex_lookup_any(k_opt, cands[ci], base, sizeof(base))) {
                size_t bl = strlen(base);
                char last = bl ? base[bl - 1u] : '\0';
                const char *suf = (last == 't' || last == 'd') ? "\xe1\xb5\xbb" "d"
                                : (kk_ipa_ends_voiceless(base) ? "t" : "d");
                snprintf(out_ipa, out_cap, "%s%s", base, suf);
                return true;
            }
        }
    }
    /* Progressive -ing */
    if (n > 5u && strcmp(w + n - 3u, "ing") == 0) {
        char c0[64], c1[64], c2[64];
        memcpy(c0, w, n - 3u); c0[n - 3u] = '\0';
        memcpy(c1, w, n - 3u); c1[n - 3u] = 'e'; c1[n - 2u] = '\0';
        c2[0] = '\0';
        if (n > 5u && w[n - 4u] == w[n - 5u]) {
            memcpy(c2, w, n - 4u); c2[n - 4u] = '\0';
        }
        const char *cands[3] = { c0, c1, c2[0] ? c2 : NULL };
        for (int ci = 0; ci < 3; ci++) {
            if (cands[ci] && kk_lex_lookup_any(k_opt, cands[ci], base, sizeof(base))) {
                snprintf(out_ipa, out_cap, "%s\xc9\xaa\xc5\x8b", base); /* ɪŋ */
                return true;
            }
        }
    }
    /* Adverb -ly */
    if (n > 4u && strcmp(w + n - 2u, "ly") == 0) {
        memcpy(stem, w, n - 2u); stem[n - 2u] = '\0';
        if (kk_lex_lookup_any(k_opt, stem, base, sizeof(base))) {
            snprintf(out_ipa, out_cap, "%sli", base);
            return true;
        }
    }
    /* Comparative -er / -est */
    if (n > 4u && strcmp(w + n - 2u, "er") == 0) {
        memcpy(stem, w, n - 2u); stem[n - 2u] = '\0';
        if (kk_lex_lookup_any(k_opt, stem, base, sizeof(base))) {
            snprintf(out_ipa, out_cap, "%s\xc9\x99\xc9\xb9", base); /* əɹ */
            return true;
        }
    }
    /* Common prefixes: un-, re-, pre-, non- */
    static const struct { const char *pre; const char *ipa; } prefs[] = {
        { "un",  "\xca\x8cn" },     /* ʌn */
        { "re",  "\xc9\xb9i" },     /* ɹi */
        { "pre", "p\xc9\xb9i" },    /* pɹi */
        { "non", "n\xc9\x91n" },    /* nɑn */
    };
    for (size_t pi = 0; pi < 4u; pi++) {
        size_t pl = strlen(prefs[pi].pre);
        if (n > pl + 2u && strncmp(w, prefs[pi].pre, pl) == 0) {
            if (kk_lex_lookup_any(k_opt, w + pl, base, sizeof(base))) {
                snprintf(out_ipa, out_cap, "%s%s", prefs[pi].ipa, base);
                return true;
            }
        }
    }
    return false;
}

/* Pure-C11 English Letter-to-Sound (LTS) rule fallback for OOV words.
 * Emits strictly Kokoro/Misaki US English IPA symbols. */
static bool kk_is_vowel_ch(char c) {
    return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u' || c == 'y';
}

static void kk_lts_english_word(const char *w, char *out_ipa, size_t out_cap) {
    KkStrBuf sb = { NULL, 0u, 0u };
    if (!kk_sb_reserve(&sb, 128u)) { out_ipa[0] = '\0'; return; }
    sb.buf[0] = '\0';

    size_t n = strlen(w);
    size_t i = 0u;
    bool stressed = false;

    while (i < n) {
        size_t rem = n - i;
        /* Multi-letter suffixes & clusters */
        if (rem >= 4u && strncmp(w + i, "tion", 4) == 0) {
            kk_sb_puts(&sb, "\xca\x83\xc9\x99n"); /* ʃən */
            i += 4u; continue;
        }
        if (rem >= 4u && strncmp(w + i, "sion", 4) == 0) {
            kk_sb_puts(&sb, (i > 0u && kk_is_vowel_ch(w[i - 1u])) ? "\xca\x92\xc9\x99n" : "\xca\x83\xc9\x99n");
            i += 4u; continue;
        }
        if (rem >= 4u && strncmp(w + i, "ough", 4) == 0) {
            if (!stressed) { kk_sb_puts(&sb, "\xcb\x88"); stressed = true; }
            kk_sb_puts(&sb, "O");
            i += 4u; continue;
        }
        if (rem >= 3u && strncmp(w + i, "igh", 3) == 0) {
            if (!stressed) { kk_sb_puts(&sb, "\xcb\x88"); stressed = true; }
            kk_sb_puts(&sb, "I");
            i += 3u; continue;
        }
        if (rem >= 3u && strncmp(w + i, "tch", 3) == 0) {
            kk_sb_puts(&sb, "\xca\xa7"); /* ʧ */
            i += 3u; continue;
        }
        if (rem >= 3u && strncmp(w + i, "dge", 3) == 0) {
            kk_sb_puts(&sb, "\xca\xa4"); /* ʤ */
            i += 3u; continue;
        }
        /* Digraph consonants */
        if (rem >= 2u) {
            char a = w[i], b = w[i + 1u];
            if (a == 'c' && b == 'h') { kk_sb_puts(&sb, "\xca\xa7"); i += 2u; continue; } /* ʧ */
            if (a == 's' && b == 'h') { kk_sb_puts(&sb, "\xca\x83"); i += 2u; continue; } /* ʃ */
            if (a == 't' && b == 'h') { kk_sb_puts(&sb, "\xce\xb8"); i += 2u; continue; } /* θ */
            if (a == 'p' && b == 'h') { kk_sb_putc(&sb, 'f'); i += 2u; continue; }
            if (a == 'c' && b == 'k') { kk_sb_putc(&sb, 'k'); i += 2u; continue; }
            if (a == 'n' && b == 'g') { kk_sb_puts(&sb, "\xc5\x8b"); i += 2u; continue; } /* ŋ */
            if (a == 'q' && b == 'u') { kk_sb_puts(&sb, "kw"); i += 2u; continue; }
            if (a == 'w' && b == 'h') { kk_sb_putc(&sb, 'w'); i += 2u; continue; }
            if (a == 'k' && b == 'n' && i == 0u) { kk_sb_putc(&sb, 'n'); i += 2u; continue; }
            if (a == 'w' && b == 'r' && i == 0u) { kk_sb_puts(&sb, "\xc9\xb9"); i += 2u; continue; }
            if (a == 'g' && b == 'h') {
                if (i == 0u) kk_sb_puts(&sb, "\xc9\xa1"); /* ɡ */
                i += 2u; continue;
            }
            /* Digraph vowels */
            if ((a == 'e' && b == 'e') || (a == 'e' && b == 'a')) {
                if (!stressed) { kk_sb_puts(&sb, "\xcb\x88"); stressed = true; }
                kk_sb_putc(&sb, 'i'); i += 2u; continue;
            }
            if (a == 'o' && b == 'o') {
                if (!stressed) { kk_sb_puts(&sb, "\xcb\x88"); stressed = true; }
                kk_sb_putc(&sb, 'u'); i += 2u; continue;
            }
            if ((a == 'o' && b == 'u') || (a == 'o' && b == 'w')) {
                if (!stressed) { kk_sb_puts(&sb, "\xcb\x88"); stressed = true; }
                kk_sb_putc(&sb, 'W'); i += 2u; continue;
            }
            if ((a == 'o' && b == 'i') || (a == 'o' && b == 'y')) {
                if (!stressed) { kk_sb_puts(&sb, "\xcb\x88"); stressed = true; }
                kk_sb_putc(&sb, 'Y'); i += 2u; continue;
            }
            if ((a == 'a' && b == 'i') || (a == 'a' && b == 'y')) {
                if (!stressed) { kk_sb_puts(&sb, "\xcb\x88"); stressed = true; }
                kk_sb_putc(&sb, 'A'); i += 2u; continue;
            }
            if ((a == 'a' && b == 'u') || (a == 'a' && b == 'w')) {
                if (!stressed) { kk_sb_puts(&sb, "\xcb\x88"); stressed = true; }
                kk_sb_puts(&sb, "\xc9\x94"); /* ɔ */
                i += 2u; continue;
            }
            if (a == 'o' && b == 'a') {
                if (!stressed) { kk_sb_puts(&sb, "\xcb\x88"); stressed = true; }
                kk_sb_putc(&sb, 'O'); i += 2u; continue;
            }
            if ((a == 'a' && b == 'r') && (rem == 2u || !kk_is_vowel_ch(w[i + 2u]))) {
                if (!stressed) { kk_sb_puts(&sb, "\xcb\x88"); stressed = true; }
                kk_sb_puts(&sb, "\xc9\x91\xc9\xb9"); /* ɑɹ */
                i += 2u; continue;
            }
            if ((a == 'o' && b == 'r') && (rem == 2u || !kk_is_vowel_ch(w[i + 2u]))) {
                if (!stressed) { kk_sb_puts(&sb, "\xcb\x88"); stressed = true; }
                kk_sb_puts(&sb, "\xc9\x94\xc9\xb9"); /* ɔɹ */
                i += 2u; continue;
            }
            if ((a == 'e' || a == 'i' || a == 'u') && b == 'r' &&
                (rem == 2u || !kk_is_vowel_ch(w[i + 2u]))) {
                if (!stressed) { kk_sb_puts(&sb, "\xcb\x88"); stressed = true; }
                kk_sb_puts(&sb, "\xc9\x9c\xc9\xb9"); /* ɜɹ */
                i += 2u; continue;
            }
            /* Skip doubled consonant */
            if (a == b && !kk_is_vowel_ch(a)) { i++; continue; }
        }

        char c = w[i];
        /* Magic final silent 'e' */
        if (c == 'e' && i + 1u == n && n > 2u && !kk_is_vowel_ch(w[i - 1u])) {
            i++;
            continue;
        }
        bool magic_e = (i + 2u == n - 1u && w[n - 1u] == 'e' && !kk_is_vowel_ch(w[i + 1u]));

        switch (c) {
            case 'a':
                if (!stressed) { kk_sb_puts(&sb, "\xcb\x88"); stressed = true; }
                kk_sb_puts(&sb, magic_e ? "A" : "\xc3\xa6"); /* A / æ */
                break;
            case 'e':
                if (!stressed) { kk_sb_puts(&sb, "\xcb\x88"); stressed = true; }
                kk_sb_puts(&sb, magic_e ? "i" : "\xc9\x9b"); /* i / ɛ */
                break;
            case 'i':
                if (!stressed) { kk_sb_puts(&sb, "\xcb\x88"); stressed = true; }
                kk_sb_puts(&sb, magic_e ? "I" : "\xc9\xaa"); /* I / ɪ */
                break;
            case 'o':
                if (!stressed) { kk_sb_puts(&sb, "\xcb\x88"); stressed = true; }
                kk_sb_puts(&sb, magic_e ? "O" : "\xc9\x91"); /* O / ɑ */
                break;
            case 'u':
                if (!stressed) { kk_sb_puts(&sb, "\xcb\x88"); stressed = true; }
                kk_sb_puts(&sb, magic_e ? "ju" : "\xca\x8c"); /* ju / ʌ */
                break;
            case 'y':
                if (i == 0u) kk_sb_putc(&sb, 'j');
                else if (i + 1u == n) kk_sb_putc(&sb, 'i');
                else {
                    if (!stressed) { kk_sb_puts(&sb, "\xcb\x88"); stressed = true; }
                    kk_sb_puts(&sb, "\xc9\xaa"); /* ɪ */
                }
                break;
            case 'c':
                if (i + 1u < n && (w[i + 1u] == 'e' || w[i + 1u] == 'i' || w[i + 1u] == 'y')) {
                    kk_sb_putc(&sb, 's');
                } else {
                    kk_sb_putc(&sb, 'k');
                }
                break;
            case 'g':
                if (i + 1u < n && (w[i + 1u] == 'e' || w[i + 1u] == 'i' || w[i + 1u] == 'y')) {
                    kk_sb_puts(&sb, "\xca\xa4"); /* ʤ */
                } else {
                    kk_sb_puts(&sb, "\xc9\xa1"); /* ɡ */
                }
                break;
            case 'j': kk_sb_puts(&sb, "\xca\xa4"); break; /* ʤ */
            case 'q': kk_sb_putc(&sb, 'k'); break;
            case 'r': kk_sb_puts(&sb, "\xc9\xb9"); break; /* ɹ */
            case 'x': kk_sb_puts(&sb, "ks"); break;
            case 'b': case 'd': case 'f': case 'h': case 'k': case 'l':
            case 'm': case 'n': case 'p': case 's': case 't': case 'v':
            case 'w': case 'z':
                kk_sb_putc(&sb, c);
                break;
            default:
                break;
        }
        i++;
    }
    snprintf(out_ipa, out_cap, "%s", sb.buf ? sb.buf : "");
    free(sb.buf);
}

static bool kk_is_kokoro_punct_ascii(char c) {
    return c == ';' || c == ':' || c == ',' || c == '.' ||
           c == '!' || c == '?' || c == '"' || c == '(' || c == ')';
}

TriPiAudioError tripi_kokoro_text_to_ipa(const TriPiKokoro *k_opt,
                                         const char *text,
                                         bool phonemes_mode,
                                         char **out_ipa,
                                         size_t *out_len) {
    if (!text || !out_ipa || !out_len) return TRIPI_AUDIO_ERR_INVALID_ARG;
    *out_ipa = NULL;
    *out_len = 0u;

    if (phonemes_mode) {
        size_t n = strlen(text);
        char *cp = (char *)malloc(n + 1u);
        if (!cp) return TRIPI_AUDIO_ERR_OOM;
        memcpy(cp, text, n + 1u);
        *out_ipa = cp;
        *out_len = n;
        return TRIPI_AUDIO_OK;
    }

    char *norm = NULL;
    size_t norm_len = 0u;
    TriPiAudioError rc = tripi_kokoro_normalize_english(text, &norm, &norm_len);
    if (rc != TRIPI_AUDIO_OK) return rc;

    KkStrBuf out = { NULL, 0u, 0u };
    if (!kk_sb_reserve(&out, norm_len * 2u + 64u)) { free(norm); return TRIPI_AUDIO_ERR_OOM; }
    out.buf[0] = '\0';

    const char *p = norm;
    while (*p != '\0') {
        /* Raw IPA passthrough /.../ */
        if (*p == '/') {
            const char *close = strchr(p + 1, '/');
            if (close && close > p + 1) {
                if (out.len > 0u && out.buf[out.len - 1u] != ' ') kk_sb_putc(&out, ' ');
                kk_sb_append(&out, p + 1, (size_t)(close - (p + 1)));
                p = close + 1;
                continue;
            }
        }
        /* Spaces */
        if (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') {
            if (out.len > 0u && out.buf[out.len - 1u] != ' ') kk_sb_putc(&out, ' ');
            p++;
            continue;
        }
        /* ASCII Kokoro punctuation */
        if (kk_is_kokoro_punct_ascii(*p)) {
            /* Strip preceding space before closing punctuation */
            if (out.len > 0u && out.buf[out.len - 1u] == ' ' && *p != '(' && *p != '"') {
                out.buf[--out.len] = '\0';
            }
            kk_sb_putc(&out, *p++);
            continue;
        }
        /* UTF-8 punctuation in Kokoro vocab: — (E2 80 94), … (E2 80 A6), “ (E2 80 9C), ” (E2 80 9D) */
        if ((unsigned char)p[0] == 0xE2u && (unsigned char)p[1] == 0x80u &&
            ((unsigned char)p[2] == 0x94u || (unsigned char)p[2] == 0xA6u ||
             (unsigned char)p[2] == 0x9Cu || (unsigned char)p[2] == 0x9Du)) {
            kk_sb_append(&out, p, 3u);
            p += 3;
            continue;
        }
        /* English word (letters + internal apostrophe) */
        if (isalpha((unsigned char)*p)) {
            char orig[64];
            char lower[64];
            size_t wl = 0u;
            bool all_upper = true;
            while ((isalpha((unsigned char)*p) ||
                    (*p == '\'' && isalpha((unsigned char)p[1]))) &&
                   wl + 1u < sizeof(orig)) {
                if (*p >= 'a' && *p <= 'z') all_upper = false;
                orig[wl]  = *p;
                lower[wl] = (char)tolower((unsigned char)*p);
                wl++;
                p++;
            }
            orig[wl]  = '\0';
            lower[wl] = '\0';

            /* Peek next word's first char for "the" context rule */
            const char *q = p;
            while (*q == ' ') q++;
            char next_ch = (char)tolower((unsigned char)*q);

            char ipa[160];
            ipa[0] = '\0';

            if (strcmp(lower, "the") == 0) {
                bool before_vowel = (next_ch == 'a' || next_ch == 'e' || next_ch == 'i' ||
                                     next_ch == 'o' || next_ch == 'u');
                snprintf(ipa, sizeof(ipa), "%s", before_vowel ? "\xc3\xb0i" : "\xc3\xb0\xc9\x99");
            } else if (strcmp(orig, "a") == 0) {
                snprintf(ipa, sizeof(ipa), "\xc9\x99"); /* unstressed article ə */
            } else if (all_upper && wl >= 2u && wl <= 5u && !kk_lex_lookup_any(k_opt, lower, ipa, sizeof(ipa))) {
                /* Spell out unknown short all-caps acronyms letter-by-letter (e.g. "USB", "SSH") */
                KkStrBuf ac = { NULL, 0u, 0u };
                for (size_t li = 0; li < wl; li++) {
                    char lstr[2] = { lower[li], '\0' };
                    char lipa[32];
                    if (kk_lex_lookup_any(k_opt, lstr, lipa, sizeof(lipa))) {
                        kk_sb_puts(&ac, lipa);
                    }
                }
                snprintf(ipa, sizeof(ipa), "%s", ac.buf ? ac.buf : "");
                free(ac.buf);
            } else if (!kk_lex_lookup_any(k_opt, lower, ipa, sizeof(ipa))) {
                if (!kk_morph_lookup(k_opt, lower, ipa, sizeof(ipa))) {
                    kk_lts_english_word(lower, ipa, sizeof(ipa));
                }
            }

            if (ipa[0] != '\0') {
                if (out.len > 0u && out.buf[out.len - 1u] != ' ' &&
                    out.buf[out.len - 1u] != '(' && out.buf[out.len - 1u] != '"') {
                    kk_sb_putc(&out, ' ');
                }
                kk_sb_puts(&out, ipa);
            }
            continue;
        }
        /* Hyphen between words becomes space */
        if (*p == '-') {
            if (out.len > 0u && out.buf[out.len - 1u] != ' ') kk_sb_putc(&out, ' ');
            p++;
            continue;
        }
        p++;
    }

    free(norm);
    while (out.len > 0u && out.buf[out.len - 1u] == ' ') out.buf[--out.len] = '\0';
    *out_ipa = out.buf;
    *out_len = out.len;
    return TRIPI_AUDIO_OK;
}

static size_t kk_utf8_decode_one(const char *s, size_t len, size_t pos, uint32_t *out_cp) {
    unsigned char c0 = (unsigned char)s[pos];
    if (c0 < 0x80u) { *out_cp = c0; return 1u; }
    if ((c0 & 0xE0u) == 0xC0u && pos + 1u < len) {
        *out_cp = ((uint32_t)(c0 & 0x1Fu) << 6) | (uint32_t)((unsigned char)s[pos + 1u] & 0x3Fu);
        return 2u;
    }
    if ((c0 & 0xF0u) == 0xE0u && pos + 2u < len) {
        *out_cp = ((uint32_t)(c0 & 0x0Fu) << 12) |
                  ((uint32_t)((unsigned char)s[pos + 1u] & 0x3Fu) << 6) |
                  (uint32_t)((unsigned char)s[pos + 2u] & 0x3Fu);
        return 3u;
    }
    if ((c0 & 0xF8u) == 0xF0u && pos + 3u < len) {
        *out_cp = ((uint32_t)(c0 & 0x07u) << 18) |
                  ((uint32_t)((unsigned char)s[pos + 1u] & 0x3Fu) << 12) |
                  ((uint32_t)((unsigned char)s[pos + 2u] & 0x3Fu) << 6) |
                  (uint32_t)((unsigned char)s[pos + 3u] & 0x3Fu);
        return 4u;
    }
    *out_cp = c0;
    return 1u;
}

static int32_t kk_lookup_vocab_cp(const TriPiKokoro *k_opt, uint32_t cp) {
    if (k_opt && k_opt->vocab && k_opt->n_vocab > 0u) {
        for (size_t i = 0; i < k_opt->n_vocab; i++) {
            if (k_opt->vocab[i].codepoint == cp) return (int32_t)k_opt->vocab[i].token_id;
        }
        return -1;
    }
    for (uint32_t i = 0; i < TRIPI_KOKORO_DEFAULT_VOCAB_COUNT; i++) {
        if (k_kokoro_default_vocab[i].codepoint == cp) {
            return (int32_t)k_kokoro_default_vocab[i].token_id;
        }
    }
    return -1;
}

TriPiAudioError tripi_kokoro_ipa_to_tokens(const TriPiKokoro *k_opt,
                                           const char *ipa_utf8,
                                           int32_t *out_ids,
                                           size_t max_ids,
                                           size_t *out_n_ids) {
    if (!ipa_utf8 || !out_ids || !out_n_ids) return TRIPI_AUDIO_ERR_INVALID_ARG;
    *out_n_ids = 0u;
    size_t len = strlen(ipa_utf8);
    size_t pos = 0u;
    size_t n = 0u;
    while (pos < len) {
        uint32_t cp = 0u;
        size_t adv = kk_utf8_decode_one(ipa_utf8, len, pos, &cp);
        int32_t tid = kk_lookup_vocab_cp(k_opt, cp);
        if (tid >= 0) {
            if (n >= max_ids) {
                *out_n_ids = n;
                return TRIPI_AUDIO_ERR_BUFFER_LIMIT;
            }
            out_ids[n++] = tid;
        }
        pos += adv;
    }
    *out_n_ids = n;
    return TRIPI_AUDIO_OK;
}

size_t tripi_kokoro_builtin_lexicon_count(void) {
    return (size_t)TRIPI_KOKORO_LEXICON_COUNT;
}

size_t tripi_kokoro_builtin_lexicon_rodata_bytes(void) {
    return (size_t)TRIPI_KOKORO_LEXICON_RODATA_BYTES;
}

/* ============================================================================
 * SafeTensors Weight Loading (DDP prefix strip + 3-way weight_norm folding!)
 * ============================================================================ */

static const TriPiStTensor *kk_st_find(const TriPiSafetensors *st, const char *name) {
    const TriPiStTensor *t = tripi_st_find(st, name);
    if (t) return t;
    /* Fallback: DDP "module.<name>" or "<mod>.module.<rest>" */
    char alt[320];
    snprintf(alt, sizeof(alt), "module.%s", name);
    t = tripi_st_find(st, alt);
    if (t) return t;
    const char *dot = strchr(name, '.');
    if (dot) {
        size_t plen = (size_t)(dot - name);
        if (plen < 64u) {
            snprintf(alt, sizeof(alt), "%.*s.module.%s", (int)plen, name, dot + 1);
            return tripi_st_find(st, alt);
        }
    }
    return NULL;
}

static float *kk_load_f32(const TriPiSafetensors *st, const char *name,
                          uint64_t expect_ne, bool optional, char *err, size_t err_cap) {
    const TriPiStTensor *t = kk_st_find(st, name);
    if (!t) {
        if (optional) return NULL;
        set_err(err, err_cap, "missing kokoro tensor: %s", name);
        return NULL;
    }
    if (expect_ne > 0u && t->n_elems != expect_ne) {
        set_err(err, err_cap, "kokoro tensor %s has %llu elems (expected %llu)",
                name, (unsigned long long)t->n_elems, (unsigned long long)expect_ne);
        return NULL;
    }
    float *f = tripi_st_alloc_f32(t);
    if (!f) set_err(err, err_cap, "failed converting kokoro tensor %s to f32", name);
    return f;
}

static int kk_load_linear(const TriPiSafetensors *st, const char *prefix,
                          uint32_t out_dim, uint32_t in_dim, bool req_bias,
                          KkLinearW *dst, char *err, size_t err_cap) {
    char kb[256];
    snprintf(kb, sizeof(kb), "%s.weight", prefix);
    const TriPiStTensor *tw = kk_st_find(st, kb);
    if (!tw || tw->ndims != 2) {
        set_err(err, err_cap, "missing kokoro linear weight: %s", kb);
        return -1;
    }
    if (out_dim == 0u) out_dim = (uint32_t)tw->dims[0];
    if (in_dim == 0u)  in_dim  = (uint32_t)tw->dims[1];
    if (tw->dims[0] != out_dim || tw->dims[1] != in_dim) {
        set_err(err, err_cap, "linear %s shape [%llu,%llu] != [%u,%u]",
                kb, (unsigned long long)tw->dims[0], (unsigned long long)tw->dims[1], out_dim, in_dim);
        return -1;
    }
    dst->w = tripi_st_alloc_f32(tw);
    if (!dst->w) { set_err(err, err_cap, "OOM loading %s", kb); return -1; }
    snprintf(kb, sizeof(kb), "%s.bias", prefix);
    dst->b = kk_load_f32(st, kb, out_dim, !req_bias, err, err_cap);
    if (req_bias && !dst->b) { free(dst->w); dst->w = NULL; return -1; }
    dst->out_dim = out_dim;
    dst->in_dim  = in_dim;
    return 0;
}

/* Fold PyTorch weight_norm (weight_g + weight_v OR parametrizations.weight.original0 + original1
 * OR already-folded .weight) into a single contiguous FP32 kernel tensor while validating
 * channel orientation, kernel size, weight_g shape, and exact bias element count. */
static int kk_load_conv(const TriPiSafetensors *st, const char *prefix,
                        uint32_t exp_c_out, uint32_t exp_c_in, uint32_t exp_k,
                        bool is_transpose, bool req_bias, uint32_t groups, KkConvW *dst,
                        char *err, size_t err_cap) {
    if (groups == 0u || exp_c_out == 0u || exp_c_in == 0u ||
        (is_transpose ? ((exp_c_out % groups) != 0u) : ((exp_c_in % groups) != 0u))) {
        set_err(err, err_cap, "invalid kokoro conv1d geometry for %s (out=%u in=%u groups=%u)",
                prefix, exp_c_out, exp_c_in, groups);
        return -1;
    }
    const uint32_t exp_d0 = is_transpose ? exp_c_in : exp_c_out;
    const uint32_t exp_d1 = is_transpose ? (exp_c_out / groups) : (exp_c_in / groups);

    char kg[320], kv[320], kw[320], kb[320];
    snprintf(kg, sizeof(kg), "%s.weight_g", prefix);
    snprintf(kv, sizeof(kv), "%s.weight_v", prefix);
    const TriPiStTensor *tg = kk_st_find(st, kg);
    const TriPiStTensor *tv = kk_st_find(st, kv);
    if ((tg != NULL) != (tv != NULL)) {
        set_err(err, err_cap, "kokoro conv1d %s missing paired weight_g/weight_v", prefix);
        return -1;
    }
    if (!tg && !tv) {
        snprintf(kg, sizeof(kg), "%s.parametrizations.weight.original0", prefix);
        snprintf(kv, sizeof(kv), "%s.parametrizations.weight.original1", prefix);
        tg = kk_st_find(st, kg);
        tv = kk_st_find(st, kv);
        if ((tg != NULL) != (tv != NULL)) {
            set_err(err, err_cap, "kokoro conv1d %s missing paired parametrizations original0/original1", prefix);
            return -1;
        }
    }

    float *w = NULL;
    uint32_t d0 = 0u, d1 = 0u, d2 = 0u;
    if (tg && tv) {
        if (tv->ndims != 3 ||
            tv->dims[0] == 0ULL || tv->dims[0] > UINT32_MAX ||
            tv->dims[1] == 0ULL || tv->dims[1] > UINT32_MAX ||
            tv->dims[2] == 0ULL || tv->dims[2] > UINT32_MAX) {
            set_err(err, err_cap, "kokoro conv1d %s invalid weight_v rank/shape", prefix);
            return -1;
        }
        d0 = (uint32_t)tv->dims[0];
        d1 = (uint32_t)tv->dims[1];
        d2 = (uint32_t)tv->dims[2];
        if (d0 != exp_d0 || d1 != exp_d1 || (exp_k > 0u && d2 != exp_k)) {
            set_err(err, err_cap,
                    "kokoro conv1d %s weight_v shape [%u,%u,%u] != expected [%u,%u,%u]",
                    prefix, d0, d1, d2, exp_d0, exp_d1, exp_k ? exp_k : d2);
            return -1;
        }
        bool fold_dim0 = (tg->ndims == 3 && tg->dims[0] == d0 && tg->dims[1] == 1ULL && tg->dims[2] == 1ULL) ||
                         (tg->ndims == 1 && tg->dims[0] == d0);
        bool fold_dim1 = (!fold_dim0) &&
                         (tg->ndims == 3 && tg->dims[0] == 1ULL && tg->dims[1] == d1 && tg->dims[2] == 1ULL);
        if (!fold_dim0 && !fold_dim1) {
            set_err(err, err_cap,
                    "kokoro conv1d %s unsupported weight_g shape (ndims=%u, n_elems=%llu)",
                    prefix, tg->ndims, (unsigned long long)tg->n_elems);
            return -1;
        }
        float *g = tripi_st_alloc_f32(tg);
        float *v = tripi_st_alloc_f32(tv);
        if (!g || !v) { free(g); free(v); set_err(err, err_cap, "OOM loading %s", prefix); return -1; }
        /* Fold weight = g * v / ||v||_2 along validated dim=0 or dim=1 */
        if (fold_dim0) {
            size_t slice = (size_t)d1 * (size_t)d2;
            for (uint32_t i = 0; i < d0; i++) {
                double n2 = 0.0;
                float *vi = v + (size_t)i * slice;
                for (size_t j = 0; j < slice; j++) n2 += (double)vi[j] * (double)vi[j];
                float scale = (n2 > 1e-24) ? (float)((double)g[i] / sqrt(n2)) : 0.0f;
                for (size_t j = 0; j < slice; j++) vi[j] *= scale;
            }
        } else {
            for (uint32_t j = 0; j < d1; j++) {
                double n2 = 0.0;
                for (uint32_t i = 0; i < d0; i++) {
                    for (uint32_t k = 0; k < d2; k++) {
                        double x = (double)v[((size_t)i * d1 + j) * d2 + k];
                        n2 += x * x;
                    }
                }
                float scale = (n2 > 1e-24) ? (float)((double)g[j] / sqrt(n2)) : 0.0f;
                for (uint32_t i = 0; i < d0; i++) {
                    for (uint32_t k = 0; k < d2; k++) {
                        v[((size_t)i * d1 + j) * d2 + k] *= scale;
                    }
                }
            }
        }
        free(g);
        w = v;
    } else {
        snprintf(kw, sizeof(kw), "%s.weight", prefix);
        const TriPiStTensor *tw = kk_st_find(st, kw);
        if (!tw || tw->ndims != 3 ||
            tw->dims[0] == 0ULL || tw->dims[0] > UINT32_MAX ||
            tw->dims[1] == 0ULL || tw->dims[1] > UINT32_MAX ||
            tw->dims[2] == 0ULL || tw->dims[2] > UINT32_MAX) {
            set_err(err, err_cap, "missing or invalid kokoro conv1d tensor: %s.{weight_g/weight_v|weight}", prefix);
            return -1;
        }
        d0 = (uint32_t)tw->dims[0];
        d1 = (uint32_t)tw->dims[1];
        d2 = (uint32_t)tw->dims[2];
        if (d0 != exp_d0 || d1 != exp_d1 || (exp_k > 0u && d2 != exp_k)) {
            set_err(err, err_cap,
                    "kokoro conv1d %s weight shape [%u,%u,%u] != expected [%u,%u,%u]",
                    prefix, d0, d1, d2, exp_d0, exp_d1, exp_k ? exp_k : d2);
            return -1;
        }
        w = tripi_st_alloc_f32(tw);
        if (!w) { set_err(err, err_cap, "OOM loading %s", kw); return -1; }
    }

    snprintf(kb, sizeof(kb), "%s.bias", prefix);
    bool has_bias = (kk_st_find(st, kb) != NULL);
    float *b = kk_load_f32(st, kb, (uint64_t)exp_c_out, !req_bias, err, err_cap);
    if ((req_bias || has_bias) && !b) { free(w); return -1; }

    dst->w      = w;
    dst->b      = b;
    dst->c_out  = exp_c_out;
    dst->c_in   = exp_c_in;
    dst->k      = d2;
    dst->groups = groups;
    return 0;
}

static int kk_load_bilstm(const TriPiSafetensors *st, const char *prefix,
                          uint32_t exp_in, uint32_t exp_hidden,
                          KkBiLstmW *dst, char *err, size_t err_cap) {
    uint32_t h4 = 0u;
    if (exp_in == 0u || exp_hidden == 0u || __builtin_mul_overflow(exp_hidden, 4u, &h4)) {
        set_err(err, err_cap, "BiLSTM %s invalid expected dims I=%u H=%u", prefix, exp_in, exp_hidden);
        return -1;
    }

    char kb[320];
    snprintf(kb, sizeof(kb), "%s.weight_ih_l0", prefix);
    const TriPiStTensor *t_ih = kk_st_find(st, kb);
    snprintf(kb, sizeof(kb), "%s.weight_hh_l0", prefix);
    const TriPiStTensor *t_hh = kk_st_find(st, kb);
    snprintf(kb, sizeof(kb), "%s.weight_ih_l0_reverse", prefix);
    const TriPiStTensor *t_ihr = kk_st_find(st, kb);
    snprintf(kb, sizeof(kb), "%s.weight_hh_l0_reverse", prefix);
    const TriPiStTensor *t_hhr = kk_st_find(st, kb);

    if (!t_ih || !t_hh || !t_ihr || !t_hhr ||
        t_ih->ndims != 2 || t_hh->ndims != 2 || t_ihr->ndims != 2 || t_hhr->ndims != 2) {
        set_err(err, err_cap, "missing or invalid-rank kokoro BiLSTM weights: %s", prefix);
        return -1;
    }
    if (t_ih->dims[0] != h4 || t_ih->dims[1] != exp_in ||
        t_hh->dims[0] != h4 || t_hh->dims[1] != exp_hidden ||
        t_ihr->dims[0] != h4 || t_ihr->dims[1] != exp_in ||
        t_hhr->dims[0] != h4 || t_hhr->dims[1] != exp_hidden) {
        set_err(err, err_cap,
                "BiLSTM %s shape mismatch (expected ih=[%u,%u] hh=[%u,%u])",
                prefix, h4, exp_in, h4, exp_hidden);
        return -1;
    }

    dst->w_ih_f = tripi_st_alloc_f32(t_ih);
    dst->w_hh_f = tripi_st_alloc_f32(t_hh);
    dst->w_ih_r = tripi_st_alloc_f32(t_ihr);
    dst->w_hh_r = tripi_st_alloc_f32(t_hhr);

    snprintf(kb, sizeof(kb), "%s.bias_ih_l0", prefix);
    float *bih_f = kk_load_f32(st, kb, h4, false, err, err_cap);
    snprintf(kb, sizeof(kb), "%s.bias_hh_l0", prefix);
    float *bhh_f = kk_load_f32(st, kb, h4, false, err, err_cap);
    snprintf(kb, sizeof(kb), "%s.bias_ih_l0_reverse", prefix);
    float *bih_r = kk_load_f32(st, kb, h4, false, err, err_cap);
    snprintf(kb, sizeof(kb), "%s.bias_hh_l0_reverse", prefix);
    float *bhh_r = kk_load_f32(st, kb, h4, false, err, err_cap);

    if (!dst->w_ih_f || !dst->w_hh_f || !dst->w_ih_r || !dst->w_hh_r ||
        !bih_f || !bhh_f || !bih_r || !bhh_r) {
        free(bih_f); free(bhh_f); free(bih_r); free(bhh_r);
        kk_bilstm_free(dst);
        return -1;
    }
    for (uint32_t i = 0; i < h4; i++) {
        bih_f[i] += bhh_f[i];
        bih_r[i] += bhh_r[i];
    }
    free(bhh_f);
    free(bhh_r);
    dst->b_f         = bih_f;
    dst->b_r         = bih_r;
    dst->input_size  = exp_in;
    dst->hidden_size = exp_hidden;
    return 0;
}

static int kk_load_adain1d(const TriPiSafetensors *st, const char *prefix,
                           uint32_t style_dim, uint32_t channels, KkAdaIn1dW *dst,
                           char *err, size_t err_cap) {
    char kb[320];
    snprintf(kb, sizeof(kb), "%s.fc", prefix);
    if (kk_load_linear(st, kb, channels * 2u, style_dim, true, &dst->fc, err, err_cap) != 0) {
        return -1;
    }
    snprintf(kb, sizeof(kb), "%s.norm.weight", prefix);
    dst->norm_w = kk_load_f32(st, kb, channels, true, err, err_cap);
    snprintf(kb, sizeof(kb), "%s.norm.bias", prefix);
    dst->norm_b = kk_load_f32(st, kb, channels, true, err, err_cap);
    dst->channels = channels;
    return 0;
}

static int kk_load_adain_resblk1d(const TriPiSafetensors *st, const char *prefix,
                                  uint32_t dim_in, uint32_t dim_out, uint32_t style_dim,
                                  bool upsample, KkAdainResBlk1dW *dst,
                                  char *err, size_t err_cap) {
    memset(dst, 0, sizeof(*dst));
    dst->dim_in     = dim_in;
    dst->dim_out    = dim_out;
    dst->upsample   = upsample;
    dst->learned_sc = (dim_in != dim_out);

    char kb[320];
    snprintf(kb, sizeof(kb), "%s.conv1", prefix);
    if (kk_load_conv(st, kb, dim_out, dim_in, 3u, false, true, 1u, &dst->conv1, err, err_cap) != 0) return -1;
    snprintf(kb, sizeof(kb), "%s.conv2", prefix);
    if (kk_load_conv(st, kb, dim_out, dim_out, 3u, false, true, 1u, &dst->conv2, err, err_cap) != 0) return -1;
    snprintf(kb, sizeof(kb), "%s.norm1", prefix);
    if (kk_load_adain1d(st, kb, style_dim, dim_in, &dst->norm1, err, err_cap) != 0) return -1;
    snprintf(kb, sizeof(kb), "%s.norm2", prefix);
    if (kk_load_adain1d(st, kb, style_dim, dim_out, &dst->norm2, err, err_cap) != 0) return -1;
    if (dst->learned_sc) {
        snprintf(kb, sizeof(kb), "%s.conv1x1", prefix);
        if (kk_load_conv(st, kb, dim_out, dim_in, 1u, false, false, 1u, &dst->conv1x1, err, err_cap) != 0) return -1;
    }
    if (upsample) {
        snprintf(kb, sizeof(kb), "%s.pool", prefix);
        if (kk_load_conv(st, kb, dim_in, dim_in, 3u, true, true, dim_in, &dst->pool, err, err_cap) != 0) return -1;
    }
    return 0;
}

static int kk_load_resblock1(const TriPiSafetensors *st, const char *prefix,
                             uint32_t channels, uint32_t style_dim,
                             const uint32_t dilations[3], KkAdaInResBlock1W *dst,
                             char *err, size_t err_cap) {
    memset(dst, 0, sizeof(*dst));
    dst->channels = channels;
    memcpy(dst->dilations, dilations, 3u * sizeof(uint32_t));
    char kb[320];
    for (int i = 0; i < 3; i++) {
        snprintf(kb, sizeof(kb), "%s.convs1.%d", prefix, i);
        if (kk_load_conv(st, kb, channels, channels, 0u, false, true, 1u, &dst->convs1[i], err, err_cap) != 0) return -1;
        snprintf(kb, sizeof(kb), "%s.convs2.%d", prefix, i);
        if (kk_load_conv(st, kb, channels, channels, 0u, false, true, 1u, &dst->convs2[i], err, err_cap) != 0) return -1;
        snprintf(kb, sizeof(kb), "%s.adain1.%d", prefix, i);
        if (kk_load_adain1d(st, kb, style_dim, channels, &dst->adain1[i], err, err_cap) != 0) return -1;
        snprintf(kb, sizeof(kb), "%s.adain2.%d", prefix, i);
        if (kk_load_adain1d(st, kb, style_dim, channels, &dst->adain2[i], err, err_cap) != 0) return -1;
        snprintf(kb, sizeof(kb), "%s.alpha1.%d", prefix, i);
        dst->alpha1[i] = kk_load_f32(st, kb, channels, false, err, err_cap);
        snprintf(kb, sizeof(kb), "%s.alpha2.%d", prefix, i);
        dst->alpha2[i] = kk_load_f32(st, kb, channels, false, err, err_cap);
        if (!dst->alpha1[i] || !dst->alpha2[i]) return -1;
    }
    dst->kernel_size = dst->convs1[0].k;
    return 0;
}

/* ============================================================================
 * Voice & External Lexicon Loaders
 * ============================================================================ */

static void kk_infer_voice_lang(const char *vid, char out_lang[TRIPI_AUDIO_LANG_MAX]) {
    if (!vid || !vid[0]) { snprintf(out_lang, TRIPI_AUDIO_LANG_MAX, "en"); return; }
    switch (vid[0]) {
        case 'a': snprintf(out_lang, TRIPI_AUDIO_LANG_MAX, "en-US"); break;
        case 'b': snprintf(out_lang, TRIPI_AUDIO_LANG_MAX, "en-GB"); break;
        case 'e': snprintf(out_lang, TRIPI_AUDIO_LANG_MAX, "es"); break;
        case 'f': snprintf(out_lang, TRIPI_AUDIO_LANG_MAX, "fr"); break;
        case 'h': snprintf(out_lang, TRIPI_AUDIO_LANG_MAX, "hi"); break;
        case 'i': snprintf(out_lang, TRIPI_AUDIO_LANG_MAX, "it"); break;
        case 'j': snprintf(out_lang, TRIPI_AUDIO_LANG_MAX, "ja"); break;
        case 'p': snprintf(out_lang, TRIPI_AUDIO_LANG_MAX, "pt"); break;
        case 'z': snprintf(out_lang, TRIPI_AUDIO_LANG_MAX, "zh"); break;
        default:  snprintf(out_lang, TRIPI_AUDIO_LANG_MAX, "en"); break;
    }
}

TriPiAudioError tripi_kokoro_load_voice_file(TriPiKokoro *k,
                                             const char *voice_id,
                                             const char *safetensors_path,
                                             char *err,
                                             size_t err_cap) {
    if (!k || !voice_id || !voice_id[0] || !safetensors_path || !safetensors_path[0]) {
        set_err(err, err_cap, "invalid arguments to tripi_kokoro_load_voice_file");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    if (k->n_voices >= KK_MAX_VOICES) {
        set_err(err, err_cap, "voice table full (max %u)", KK_MAX_VOICES);
        return TRIPI_AUDIO_ERR_BUFFER_LIMIT;
    }

    char st_err[256] = {0};
    TriPiSafetensors *st = tripi_st_open(safetensors_path, st_err, sizeof(st_err));
    if (!st) {
        set_err(err, err_cap, "failed opening voice '%s': %s", safetensors_path, st_err);
        return TRIPI_AUDIO_ERR_BACKEND_FAILED;
    }

    const TriPiStTensor *tv = tripi_st_find(st, "voice");
    if (!tv && tripi_st_num_tensors(st) == 1u) {
        tv = tripi_st_tensor_at(st, 0u);
    }
    uint32_t expect_vec = 0u;
    if (k->cfg.style_dim == 0u ||
        __builtin_mul_overflow(k->cfg.style_dim, 2u, &expect_vec) ||
        expect_vec == 0u) {
        tripi_st_close(st);
        set_err(err, err_cap, "invalid Kokoro style_dim %u", k->cfg.style_dim);
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    if (!tv || tv->n_elems == 0u || (tv->n_elems % expect_vec) != 0u ||
        (tv->n_elems / expect_vec) > UINT32_MAX) {
        tripi_st_close(st);
        set_err(err, err_cap, "voice '%s' missing valid [N, 1, %u] tensor", voice_id, expect_vec);
        return TRIPI_AUDIO_ERR_BACKEND_FAILED;
    }
    uint32_t n_slots = (uint32_t)(tv->n_elems / expect_vec);
    float *data = tripi_st_alloc_f32(tv);
    tripi_st_close(st);
    if (!data) {
        set_err(err, err_cap, "OOM loading voice '%s'", voice_id);
        return TRIPI_AUDIO_ERR_OOM;
    }

    /* Replace if voice_id already exists, else append */
    size_t idx = k->n_voices;
    for (size_t i = 0; i < k->n_voices; i++) {
        if (strcmp(k->voices[i].voice_id, voice_id) == 0) {
            free(k->voices[i].data);
            idx = i;
            break;
        }
    }
    if (idx == k->n_voices) k->n_voices++;
    KkVoicePack *vp = &k->voices[idx];
    memset(vp, 0, sizeof(*vp));
    snprintf(vp->voice_id, sizeof(vp->voice_id), "%s", voice_id);
    kk_infer_voice_lang(voice_id, vp->language);
    if (tripi_sha256_file_fast(safetensors_path, vp->sha256) != 0) {
        tripi_sha256_bytes_hex(data, (size_t)n_slots * expect_vec * sizeof(float), vp->sha256);
    }
    vp->data    = data;
    vp->n_slots = n_slots;
    vp->vec_dim = expect_vec;
    return TRIPI_AUDIO_OK;
}

static int kk_ext_lex_cmp(const void *a, const void *b) {
    const KkExtLexEntry *ea = (const KkExtLexEntry *)a;
    const KkExtLexEntry *eb = (const KkExtLexEntry *)b;
    return strcmp(ea->word, eb->word);
}

TriPiAudioError tripi_kokoro_load_lexicon_file(TriPiKokoro *k,
                                               const char *lexicon_path,
                                               char *err,
                                               size_t err_cap) {
    if (!k || !lexicon_path || !lexicon_path[0]) {
        set_err(err, err_cap, "invalid arguments to tripi_kokoro_load_lexicon_file");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    FILE *fp = fopen(lexicon_path, "r");
    if (!fp) {
        set_err(err, err_cap, "cannot open lexicon '%s': %s", lexicon_path, strerror(errno));
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }

    size_t cap = 256u;
    size_t n = 0u;
    KkExtLexEntry *arr = (KkExtLexEntry *)calloc(cap, sizeof(KkExtLexEntry));
    if (!arr) { fclose(fp); return TRIPI_AUDIO_ERR_OOM; }

    char line[512];
    while (fgets(line, sizeof(line), fp)) {
        char *s = line;
        while (*s == ' ' || *s == '\t') s++;
        if (*s == '\0' || *s == '#' || *s == '\n' || *s == '\r') continue;
        char *sep = s;
        while (*sep && *sep != '\t' && *sep != ' ') sep++;
        if (!*sep) continue;
        *sep++ = '\0';
        while (*sep == '\t' || *sep == ' ') sep++;
        char *end = sep + strlen(sep);
        while (end > sep && (end[-1] == '\n' || end[-1] == '\r' || end[-1] == ' ' || end[-1] == '\t')) {
            *--end = '\0';
        }
        if (!s[0] || !sep[0]) continue;
        for (char *c = s; *c; c++) *c = (char)tolower((unsigned char)*c);

        if (n == cap) {
            cap *= 2u;
            KkExtLexEntry *na = (KkExtLexEntry *)realloc(arr, cap * sizeof(KkExtLexEntry));
            if (!na) {
                for (size_t i = 0; i < n; i++) { free(arr[i].word); free(arr[i].ipa); }
                free(arr); fclose(fp); return TRIPI_AUDIO_ERR_OOM;
            }
            arr = na;
        }
        arr[n].word = strdup(s);
        arr[n].ipa  = strdup(sep);
        if (!arr[n].word || !arr[n].ipa) {
            free(arr[n].word); free(arr[n].ipa);
            for (size_t i = 0; i < n; i++) { free(arr[i].word); free(arr[i].ipa); }
            free(arr); fclose(fp); return TRIPI_AUDIO_ERR_OOM;
        }
        n++;
    }
    fclose(fp);

    if (n > 1u) qsort(arr, n, sizeof(KkExtLexEntry), kk_ext_lex_cmp);
    for (size_t i = 0; i < k->n_ext_lex; i++) {
        free(k->ext_lex[i].word);
        free(k->ext_lex[i].ipa);
    }
    free(k->ext_lex);
    k->ext_lex   = arr;
    k->n_ext_lex = n;
    return TRIPI_AUDIO_OK;
}

/* ============================================================================
 * Model Loading (`kokoro-v1_0.safetensors` + `config.json` + `voices/<name>.safetensors`)
 * ============================================================================ */

void tripi_kokoro_load_options_default(TriPiKokoroLoadOptions *opts) {
    if (!opts) return;
    memset(opts, 0, sizeof(*opts));
    opts->n_threads = 0;
}

void tripi_kokoro_synth_options_default(TriPiKokoroSynthOptions *opts) {
    if (!opts) return;
    memset(opts, 0, sizeof(*opts));
    opts->voice         = NULL;
    opts->speed         = 1.0f;
    opts->phonemes_mode = false;
    opts->seed          = 1337ULL;
    opts->max_samples   = 0u;
}

static void kk_init_default_config(TriPiKokoroConfig *c) {
    memset(c, 0, sizeof(*c));
    c->n_token                  = 178u;
    c->hidden_dim               = 512u;
    c->style_dim                = 128u;
    c->n_layer                  = 3u;
    c->max_dur                  = 50u;
    c->text_encoder_kernel_size = 5u;
    c->n_mels                   = 80u;
    c->plbert_emb_dim           = 128u;
    c->plbert_hidden_size       = 768u;
    c->plbert_num_heads         = 12u;
    c->plbert_intermediate_size = 2048u;
    c->plbert_max_pos           = 512u;
    c->plbert_num_layers        = 12u;
    c->upsample_initial_channel = 512u;
    c->decode_encode_channels   = 1024u;
    c->asr_res_channels         = 64u;
    c->n_upsamples              = 2u;
    c->upsample_rates[0]        = 10u; c->upsample_rates[1]   = 6u;
    c->upsample_kernels[0]      = 20u; c->upsample_kernels[1] = 12u;
    c->n_resblock_kernels       = 3u;
    c->resblock_kernels[0]      = 3u; c->resblock_kernels[1] = 7u; c->resblock_kernels[2] = 11u;
    for (int i = 0; i < 3; i++) {
        c->resblock_dilations[i][0] = 1u;
        c->resblock_dilations[i][1] = 3u;
        c->resblock_dilations[i][2] = 5u;
    }
    c->gen_istft_n_fft          = 20u;
    c->gen_istft_hop_size       = 5u;
    c->harmonic_num             = 8u;
    c->sample_rate              = TRIPI_KOKORO_SAMPLE_RATE;
}

static void kk_load_default_vocab(TriPiKokoro *k) {
    k->vocab = (KkVocabEntry *)calloc(TRIPI_KOKORO_DEFAULT_VOCAB_COUNT, sizeof(KkVocabEntry));
    if (!k->vocab) return;
    k->n_vocab = TRIPI_KOKORO_DEFAULT_VOCAB_COUNT;
    for (size_t i = 0; i < k->n_vocab; i++) {
        k->vocab[i].codepoint = k_kokoro_default_vocab[i].codepoint;
        k->vocab[i].token_id  = k_kokoro_default_vocab[i].token_id;
        memcpy(k->vocab[i].utf8, k_kokoro_default_vocab[i].utf8, 5u);
        memcpy(k->id_to_utf8[k->vocab[i].token_id], k->vocab[i].utf8, 5u);
    }
    k->cfg.vocab_count = (uint32_t)k->n_vocab;
}

static int kk_json_opt_u32_range(const TriPiJson *obj, const char *key,
                                 uint32_t min_v, uint32_t max_v, uint32_t *out,
                                 char *err, size_t err_cap) {
    const TriPiJson *node = tripi_json_get(obj, key);
    if (!node) return 0;
    int64_t v = 0;
    if (!tripi_json_as_i64_exact(node, &v) ||
        v < (int64_t)min_v || v > (int64_t)max_v) {
        set_err(err, err_cap, "kokoro config.json '%s' value %lld out of range [%u, %u]",
                key, (long long)v, min_v, max_v);
        return -1;
    }
    *out = (uint32_t)v;
    return 0;
}

static int kk_parse_config_json(TriPiKokoro *k, const TriPiJson *jc, char *err, size_t err_cap) {
    if (!jc || jc->type != TRIPI_JSON_OBJECT) {
        set_err(err, err_cap, "kokoro config.json root must be a JSON object");
        return -1;
    }
    TriPiKokoroConfig *c = &k->cfg;
    if (kk_json_opt_u32_range(jc, "n_token", 1u, 65536u, &c->n_token, err, err_cap) != 0 ||
        kk_json_opt_u32_range(jc, "hidden_dim", 2u, 16384u, &c->hidden_dim, err, err_cap) != 0 ||
        kk_json_opt_u32_range(jc, "style_dim", 1u, 16384u, &c->style_dim, err, err_cap) != 0 ||
        kk_json_opt_u32_range(jc, "n_layer", 1u, 64u, &c->n_layer, err, err_cap) != 0 ||
        kk_json_opt_u32_range(jc, "max_dur", 1u, 4096u, &c->max_dur, err, err_cap) != 0 ||
        kk_json_opt_u32_range(jc, "text_encoder_kernel_size", 1u, 65u, &c->text_encoder_kernel_size, err, err_cap) != 0 ||
        kk_json_opt_u32_range(jc, "n_mels", 1u, 4096u, &c->n_mels, err, err_cap) != 0) {
        return -1;
    }
    if ((c->hidden_dim & 1u) != 0u) {
        set_err(err, err_cap, "kokoro config.json hidden_dim=%u must be even", c->hidden_dim);
        return -1;
    }

    const TriPiJson *pb = tripi_json_get(jc, "plbert");
    if (pb) {
        if (pb->type != TRIPI_JSON_OBJECT) {
            set_err(err, err_cap, "kokoro config.json 'plbert' must be an object");
            return -1;
        }
        if (kk_json_opt_u32_range(pb, "hidden_size", 1u, 16384u, &c->plbert_hidden_size, err, err_cap) != 0 ||
            kk_json_opt_u32_range(pb, "num_attention_heads", 1u, 256u, &c->plbert_num_heads, err, err_cap) != 0 ||
            kk_json_opt_u32_range(pb, "intermediate_size", 1u, 65536u, &c->plbert_intermediate_size, err, err_cap) != 0 ||
            kk_json_opt_u32_range(pb, "max_position_embeddings", 3u, 65536u, &c->plbert_max_pos, err, err_cap) != 0 ||
            kk_json_opt_u32_range(pb, "num_hidden_layers", 1u, 128u, &c->plbert_num_layers, err, err_cap) != 0) {
            return -1;
        }
    }
    if ((c->plbert_hidden_size % c->plbert_num_heads) != 0u) {
        set_err(err, err_cap, "kokoro plbert hidden_size=%u not divisible by num_heads=%u",
                c->plbert_hidden_size, c->plbert_num_heads);
        return -1;
    }

    const TriPiJson *is = tripi_json_get(jc, "istftnet");
    if (is) {
        if (is->type != TRIPI_JSON_OBJECT) {
            set_err(err, err_cap, "kokoro config.json 'istftnet' must be an object");
            return -1;
        }
        if (kk_json_opt_u32_range(is, "upsample_initial_channel", 1u, 16384u, &c->upsample_initial_channel, err, err_cap) != 0 ||
            kk_json_opt_u32_range(is, "gen_istft_n_fft", 2u, 4096u, &c->gen_istft_n_fft, err, err_cap) != 0 ||
            kk_json_opt_u32_range(is, "gen_istft_hop_size", 1u, 2048u, &c->gen_istft_hop_size, err, err_cap) != 0) {
            return -1;
        }

        const TriPiJson *ur = tripi_json_get(is, "upsample_rates");
        const TriPiJson *uk = tripi_json_get(is, "upsample_kernel_sizes");
        if (ur || uk) {
            if (!ur || !uk || ur->type != TRIPI_JSON_ARRAY || uk->type != TRIPI_JSON_ARRAY ||
                ur->v.arr.len == 0u || ur->v.arr.len != uk->v.arr.len ||
                ur->v.arr.len > TRIPI_KOKORO_MAX_UPSAMPLES) {
                set_err(err, err_cap, "kokoro config.json invalid upsample_rates/upsample_kernel_sizes");
                return -1;
            }
            c->n_upsamples = (uint32_t)ur->v.arr.len;
            for (uint32_t i = 0; i < c->n_upsamples; i++) {
                int64_t r = 0, ks = 0;
                if (!tripi_json_as_i64_exact(ur->v.arr.items[i], &r) || r < 1 || r > 1024 ||
                    !tripi_json_as_i64_exact(uk->v.arr.items[i], &ks) || ks < 1 || ks > 1024 ||
                    ks < r) {
                    set_err(err, err_cap, "kokoro config.json invalid upsample rate/kernel at index %u", i);
                    return -1;
                }
                c->upsample_rates[i]   = (uint32_t)r;
                c->upsample_kernels[i] = (uint32_t)ks;
            }
        }
        const TriPiJson *rk = tripi_json_get(is, "resblock_kernel_sizes");
        const TriPiJson *rd = tripi_json_get(is, "resblock_dilation_sizes");
        if (rk) {
            if (rk->type != TRIPI_JSON_ARRAY || rk->v.arr.len == 0u ||
                rk->v.arr.len > TRIPI_KOKORO_MAX_RESBLOCK_KERNELS) {
                set_err(err, err_cap, "kokoro config.json invalid resblock_kernel_sizes");
                return -1;
            }
            c->n_resblock_kernels = (uint32_t)rk->v.arr.len;
            for (uint32_t i = 0; i < c->n_resblock_kernels; i++) {
                int64_t ks = 0;
                if (!tripi_json_as_i64_exact(rk->v.arr.items[i], &ks) || ks < 1 || ks > 129) {
                    set_err(err, err_cap, "kokoro config.json invalid resblock kernel at %u", i);
                    return -1;
                }
                c->resblock_kernels[i] = (uint32_t)ks;
                if (rd && rd->type == TRIPI_JSON_ARRAY && i < rd->v.arr.len) {
                    if (rd->v.arr.items[i]->type != TRIPI_JSON_ARRAY ||
                        rd->v.arr.items[i]->v.arr.len != 3u) {
                        set_err(err, err_cap, "kokoro config.json invalid resblock_dilation_sizes[%u]", i);
                        return -1;
                    }
                    for (int j = 0; j < 3; j++) {
                        int64_t dv = 0;
                        if (!tripi_json_as_i64_exact(rd->v.arr.items[i]->v.arr.items[j], &dv) ||
                            dv < 1 || dv > 128) {
                            set_err(err, err_cap, "kokoro config.json invalid dilation[%u][%d]", i, j);
                            return -1;
                        }
                        c->resblock_dilations[i][j] = (uint32_t)dv;
                    }
                }
            }
        }
    }
    if ((c->upsample_initial_channel >> c->n_upsamples) == 0u ||
        (c->upsample_initial_channel & ((1u << c->n_upsamples) - 1u)) != 0u) {
        set_err(err, err_cap,
                "kokoro upsample_initial_channel=%u incompatible with n_upsamples=%u",
                c->upsample_initial_channel, c->n_upsamples);
        return -1;
    }

    const TriPiJson *jv = tripi_json_get(jc, "vocab");
    if (jv && jv->type == TRIPI_JSON_OBJECT && jv->v.obj.len > 0u) {
        KkVocabEntry *arr = (KkVocabEntry *)calloc(jv->v.obj.len, sizeof(KkVocabEntry));
        if (arr) {
            size_t cnt = 0u;
            memset(k->id_to_utf8, 0, sizeof(k->id_to_utf8));
            for (size_t i = 0; i < jv->v.obj.len; i++) {
                int64_t id = 0;
                if (!tripi_json_as_i64_exact(jv->v.obj.vals[i], &id) || id <= 0 || id >= 256) continue;
                const char *sym = jv->v.obj.keys[i];
                size_t sl = strlen(sym);
                if (sl == 0u || sl > 4u) continue;
                uint32_t cp = 0u;
                (void)kk_utf8_decode_one(sym, sl, 0u, &cp);
                arr[cnt].codepoint = cp;
                arr[cnt].token_id  = (uint8_t)id;
                memcpy(arr[cnt].utf8, sym, sl);
                arr[cnt].utf8[sl] = '\0';
                memcpy(k->id_to_utf8[(uint8_t)id], arr[cnt].utf8, 5u);
                cnt++;
            }
            free(k->vocab);
            k->vocab   = arr;
            k->n_vocab = cnt;
            c->vocab_count = (uint32_t)cnt;
        }
    }
    return 0;
}

static int kk_str_cmp_ptr(const void *a, const void *b) {
    const char *sa = *(const char *const *)a;
    const char *sb = *(const char *const *)b;
    return strcmp(sa, sb);
}

static void kk_scan_voices_dir(TriPiKokoro *k, const char *vdir) {
    DIR *d = opendir(vdir);
    if (!d) return;
    char *names[KK_MAX_VOICES];
    size_t n = 0u;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL && n < KK_MAX_VOICES) {
        size_t nl = strlen(ent->d_name);
        if (nl > 12u && strcmp(ent->d_name + nl - 12u, ".safetensors") == 0) {
            names[n++] = strdup(ent->d_name);
        }
    }
    closedir(d);
    if (n > 1u) qsort(names, n, sizeof(char *), kk_str_cmp_ptr);

    char fpath[1408];
    char vid[TRIPI_AUDIO_VOICE_ID_MAX];
    for (size_t i = 0; i < n; i++) {
        size_t nl = strlen(names[i]);
        size_t vlen = nl - 12u;
        if (vlen >= sizeof(vid)) vlen = sizeof(vid) - 1u;
        memcpy(vid, names[i], vlen);
        vid[vlen] = '\0';
        snprintf(fpath, sizeof(fpath), "%.1024s/%.256s", vdir, names[i]);
        (void)tripi_kokoro_load_voice_file(k, vid, fpath, NULL, 0u);
        free(names[i]);
    }
}

TriPiAudioError tripi_kokoro_load(const char *path,
                                  const TriPiKokoroLoadOptions *opts,
                                  TriPiKokoro **out_kokoro,
                                  char *err,
                                  size_t err_cap) {
    if (!path || !path[0] || !out_kokoro) {
        set_err(err, err_cap, "invalid arguments to tripi_kokoro_load");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    *out_kokoro = NULL;

    struct stat sb;
    if (stat(path, &sb) != 0) {
        set_err(err, err_cap, "cannot stat kokoro path '%s': %s", path, strerror(errno));
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }

    TriPiKokoroLoadOptions lopt;
    if (opts) lopt = *opts;
    else tripi_kokoro_load_options_default(&lopt);

    char dir[1024];
    char st_path[1280];
    if (S_ISDIR(sb.st_mode)) {
        snprintf(dir, sizeof(dir), "%.1023s", path);
        snprintf(st_path, sizeof(st_path), "%.1023s/kokoro-v1_0.safetensors", dir);
        if (stat(st_path, &sb) != 0) {
            snprintf(st_path, sizeof(st_path), "%.1023s/model.safetensors", dir);
        }
    } else {
        snprintf(st_path, sizeof(st_path), "%.1279s", path);
        const char *slash = strrchr(path, '/');
        if (slash) {
            size_t dl = (size_t)(slash - path);
            if (dl >= sizeof(dir)) dl = sizeof(dir) - 1u;
            memcpy(dir, path, dl);
            dir[dl] = '\0';
        } else {
            snprintf(dir, sizeof(dir), ".");
        }
    }

    TriPiKokoro *k = (TriPiKokoro *)calloc(1, sizeof(TriPiKokoro));
    if (!k) { set_err(err, err_cap, "OOM allocating TriPiKokoro"); return TRIPI_AUDIO_ERR_OOM; }

    kk_init_default_config(&k->cfg);
    kk_load_default_vocab(k);
    snprintf(k->model_id, sizeof(k->model_id), "%s",
             (lopt.model_id && lopt.model_id[0]) ? lopt.model_id : "kokoro-82m");

    if (lopt.executor) {
        k->executor = lopt.executor;
        k->owns_executor = false;
    } else if (lopt.n_threads > 1 && kk_executor_linked()) {
        TriPiExecutorConfig ecfg;
        tripi_executor_config_default(&ecfg);
        ecfg.n_threads = lopt.n_threads;
        k->executor = tripi_executor_create(&ecfg);
        k->owns_executor = (k->executor != NULL);
    }

    /* Parse config.json */
    char cfg_path[1280];
    if (lopt.config_path && lopt.config_path[0]) {
        snprintf(cfg_path, sizeof(cfg_path), "%.1279s", lopt.config_path);
    } else {
        snprintf(cfg_path, sizeof(cfg_path), "%.1023s/config.json", dir);
    }
    TriPiJson *jc = tripi_json_parse_file(cfg_path);
    if (jc) {
        int crc = kk_parse_config_json(k, jc, err, err_cap);
        tripi_json_free(jc);
        if (crc != 0) {
            tripi_kokoro_free(k);
            return TRIPI_AUDIO_ERR_INVALID_ARG;
        }
    }

    /* Open weights safetensors */
    char st_err[256] = {0};
    TriPiSafetensors *st = tripi_st_open(st_path, st_err, sizeof(st_err));
    if (!st) {
        tripi_kokoro_free(k);
        set_err(err, err_cap, "failed opening Kokoro weights '%s': %s", st_path, st_err);
        return TRIPI_AUDIO_ERR_BACKEND_FAILED;
    }
    if (tripi_sha256_file_fast(st_path, k->sha256) != 0) {
        tripi_sha256_bytes_hex(st_path, strlen(st_path), k->sha256);
    }

    /* Infer dynamic dimensions from checkpoint tensor shapes */
    const TriPiStTensor *t_we = kk_st_find(st, "bert.embeddings.word_embeddings.weight");
    const TriPiStTensor *t_enc = kk_st_find(st, "decoder.encode.conv1.weight_v");
    if (!t_enc) t_enc = kk_st_find(st, "decoder.encode.conv1.parametrizations.weight.original1");
    if (!t_enc) t_enc = kk_st_find(st, "decoder.encode.conv1.weight");
    const TriPiStTensor *t_ar = kk_st_find(st, "decoder.asr_res.0.weight_v");
    if (!t_ar) t_ar = kk_st_find(st, "decoder.asr_res.0.parametrizations.weight.original1");
    if (!t_ar) t_ar = kk_st_find(st, "decoder.asr_res.0.weight");
    const TriPiStTensor *t_src = kk_st_find(st, "decoder.generator.m_source.l_linear.weight");

    if (!t_we || t_we->ndims != 2 || !t_enc || t_enc->ndims != 3 ||
        !t_ar || t_ar->ndims != 3 || !t_src || t_src->ndims != 2 ||
        t_we->dims[0] == 0ULL || t_we->dims[0] > 65536ULL ||
        t_we->dims[1] == 0ULL || t_we->dims[1] > 16384ULL ||
        t_enc->dims[0] == 0ULL || t_enc->dims[0] > 16384ULL ||
        t_ar->dims[0] == 0ULL || t_ar->dims[0] > 16384ULL ||
        t_src->dims[1] == 0ULL || t_src->dims[1] > 1024ULL) {
        tripi_st_close(st);
        tripi_kokoro_free(k);
        set_err(err, err_cap, "missing or invalid core Kokoro SafeTensors keys (bert/decoder.encode/asr_res/m_source)");
        return TRIPI_AUDIO_ERR_BACKEND_FAILED;
    }
    k->cfg.n_token                = (uint32_t)t_we->dims[0];
    k->cfg.plbert_emb_dim         = (uint32_t)t_we->dims[1];
    k->cfg.decode_encode_channels = (uint32_t)t_enc->dims[0];
    k->cfg.asr_res_channels       = (uint32_t)t_ar->dims[0];
    k->cfg.harmonic_num           = (uint32_t)(t_src->dims[1] - 1ULL);

    const TriPiKokoroConfig *c = &k->cfg;
    const uint32_t H = c->hidden_dim;
    const uint32_t S = c->style_dim;
    const uint32_t PH = c->plbert_hidden_size;
    const uint32_t PE = c->plbert_emb_dim;
    const uint32_t PI = c->plbert_intermediate_size;
    char kb[320];

    /* 1. Load PLBERT */
    k->bert_word_emb = kk_load_f32(st, "bert.embeddings.word_embeddings.weight", (uint64_t)c->n_token * PE, false, err, err_cap);
    k->bert_pos_emb  = kk_load_f32(st, "bert.embeddings.position_embeddings.weight", (uint64_t)c->plbert_max_pos * PE, false, err, err_cap);
    k->bert_type_emb = kk_load_f32(st, "bert.embeddings.token_type_embeddings.weight", 0u, false, err, err_cap);
    k->bert_emb_ln_w = kk_load_f32(st, "bert.embeddings.LayerNorm.weight", PE, false, err, err_cap);
    k->bert_emb_ln_b = kk_load_f32(st, "bert.embeddings.LayerNorm.bias", PE, false, err, err_cap);
    if (!k->bert_word_emb || !k->bert_pos_emb || !k->bert_type_emb ||
        !k->bert_emb_ln_w || !k->bert_emb_ln_b) goto fail;

    if (kk_load_linear(st, "bert.encoder.embedding_hidden_mapping_in", PH, PE, true, &k->bert_map_in, err, err_cap) != 0) goto fail;
    const char *ap = "bert.encoder.albert_layer_groups.0.albert_layers.0";
    snprintf(kb, sizeof(kb), "%s.attention.query", ap);
    if (kk_load_linear(st, kb, PH, PH, true, &k->bert_q, err, err_cap) != 0) goto fail;
    snprintf(kb, sizeof(kb), "%s.attention.key", ap);
    if (kk_load_linear(st, kb, PH, PH, true, &k->bert_k, err, err_cap) != 0) goto fail;
    snprintf(kb, sizeof(kb), "%s.attention.value", ap);
    if (kk_load_linear(st, kb, PH, PH, true, &k->bert_v, err, err_cap) != 0) goto fail;
    snprintf(kb, sizeof(kb), "%s.attention.dense", ap);
    if (kk_load_linear(st, kb, PH, PH, true, &k->bert_dense, err, err_cap) != 0) goto fail;
    snprintf(kb, sizeof(kb), "%s.attention.LayerNorm.weight", ap);
    k->bert_attn_ln_w = kk_load_f32(st, kb, PH, false, err, err_cap);
    snprintf(kb, sizeof(kb), "%s.attention.LayerNorm.bias", ap);
    k->bert_attn_ln_b = kk_load_f32(st, kb, PH, false, err, err_cap);
    snprintf(kb, sizeof(kb), "%s.ffn", ap);
    if (kk_load_linear(st, kb, PI, PH, true, &k->bert_ffn, err, err_cap) != 0) goto fail;
    snprintf(kb, sizeof(kb), "%s.ffn_output", ap);
    if (kk_load_linear(st, kb, PH, PI, true, &k->bert_ffn_out, err, err_cap) != 0) goto fail;
    snprintf(kb, sizeof(kb), "%s.full_layer_layer_norm.weight", ap);
    k->bert_full_ln_w = kk_load_f32(st, kb, PH, false, err, err_cap);
    snprintf(kb, sizeof(kb), "%s.full_layer_layer_norm.bias", ap);
    k->bert_full_ln_b = kk_load_f32(st, kb, PH, false, err, err_cap);
    if (!k->bert_attn_ln_w || !k->bert_attn_ln_b || !k->bert_full_ln_w || !k->bert_full_ln_b) goto fail;

    /* 2. bert_encoder */
    if (kk_load_linear(st, "bert_encoder", H, PH, true, &k->bert_encoder, err, err_cap) != 0) goto fail;

    /* 3. text_encoder */
    k->te_emb      = kk_load_f32(st, "text_encoder.embedding.weight", (uint64_t)c->n_token * H, false, err, err_cap);
    k->te_cnn      = (KkConvW *)calloc(c->n_layer, sizeof(KkConvW));
    k->te_ln_gamma = (float **)calloc(c->n_layer, sizeof(float *));
    k->te_ln_beta  = (float **)calloc(c->n_layer, sizeof(float *));
    if (!k->te_emb || !k->te_cnn || !k->te_ln_gamma || !k->te_ln_beta) goto fail;
    for (uint32_t i = 0; i < c->n_layer; i++) {
        snprintf(kb, sizeof(kb), "text_encoder.cnn.%u.0", i);
        if (kk_load_conv(st, kb, H, H, 0u, false, true, 1u, &k->te_cnn[i], err, err_cap) != 0) goto fail;
        snprintf(kb, sizeof(kb), "text_encoder.cnn.%u.1.gamma", i);
        k->te_ln_gamma[i] = kk_load_f32(st, kb, H, false, err, err_cap);
        snprintf(kb, sizeof(kb), "text_encoder.cnn.%u.1.beta", i);
        k->te_ln_beta[i] = kk_load_f32(st, kb, H, false, err, err_cap);
        if (!k->te_ln_gamma[i] || !k->te_ln_beta[i]) goto fail;
    }
    if (kk_load_bilstm(st, "text_encoder.lstm", H, H / 2u, &k->te_lstm, err, err_cap) != 0) goto fail;

    /* 4. predictor */
    k->dur_lstms    = (KkBiLstmW *)calloc(c->n_layer, sizeof(KkBiLstmW));
    k->dur_adaln_fc = (KkLinearW *)calloc(c->n_layer, sizeof(KkLinearW));
    if (!k->dur_lstms || !k->dur_adaln_fc) goto fail;
    for (uint32_t i = 0; i < c->n_layer; i++) {
        snprintf(kb, sizeof(kb), "predictor.text_encoder.lstms.%u", 2u * i);
        if (kk_load_bilstm(st, kb, H + S, H / 2u, &k->dur_lstms[i], err, err_cap) != 0) goto fail;
        snprintf(kb, sizeof(kb), "predictor.text_encoder.lstms.%u.fc", 2u * i + 1u);
        if (kk_load_linear(st, kb, H * 2u, S, true, &k->dur_adaln_fc[i], err, err_cap) != 0) goto fail;
    }
    if (kk_load_bilstm(st, "predictor.lstm", H + S, H / 2u, &k->pred_lstm, err, err_cap) != 0) goto fail;
    if (kk_load_linear(st, "predictor.duration_proj.linear_layer", c->max_dur, H, true, &k->dur_proj, err, err_cap) != 0) goto fail;
    if (kk_load_bilstm(st, "predictor.shared", H + S, H / 2u, &k->pred_shared, err, err_cap) != 0) goto fail;

    if (kk_load_adain_resblk1d(st, "predictor.F0.0", H, H, S, false, &k->pred_f0[0], err, err_cap) != 0) goto fail;
    if (kk_load_adain_resblk1d(st, "predictor.F0.1", H, H / 2u, S, true, &k->pred_f0[1], err, err_cap) != 0) goto fail;
    if (kk_load_adain_resblk1d(st, "predictor.F0.2", H / 2u, H / 2u, S, false, &k->pred_f0[2], err, err_cap) != 0) goto fail;
    if (kk_load_conv(st, "predictor.F0_proj", 1u, H / 2u, 1u, false, true, 1u, &k->pred_f0_proj, err, err_cap) != 0) goto fail;

    if (kk_load_adain_resblk1d(st, "predictor.N.0", H, H, S, false, &k->pred_n[0], err, err_cap) != 0) goto fail;
    if (kk_load_adain_resblk1d(st, "predictor.N.1", H, H / 2u, S, true, &k->pred_n[1], err, err_cap) != 0) goto fail;
    if (kk_load_adain_resblk1d(st, "predictor.N.2", H / 2u, H / 2u, S, false, &k->pred_n[2], err, err_cap) != 0) goto fail;
    if (kk_load_conv(st, "predictor.N_proj", 1u, H / 2u, 1u, false, true, 1u, &k->pred_n_proj, err, err_cap) != 0) goto fail;

    /* 5. decoder (iSTFTNet) */
    uint32_t EC = c->decode_encode_channels;
    uint32_t AC = c->asr_res_channels;
    if (kk_load_adain_resblk1d(st, "decoder.encode", H + 2u, EC, S, false, &k->dec_encode, err, err_cap) != 0) goto fail;
    for (int i = 0; i < 3; i++) {
        snprintf(kb, sizeof(kb), "decoder.decode.%d", i);
        if (kk_load_adain_resblk1d(st, kb, EC + AC + 2u, EC, S, false, &k->dec_decode[i], err, err_cap) != 0) goto fail;
    }
    if (kk_load_adain_resblk1d(st, "decoder.decode.3", EC + AC + 2u, c->upsample_initial_channel, S, true,
                               &k->dec_decode[3], err, err_cap) != 0) goto fail;
    if (kk_load_conv(st, "decoder.F0_conv", 1u, 1u, 3u, false, true, 1u, &k->dec_f0_conv, err, err_cap) != 0) goto fail;
    if (kk_load_conv(st, "decoder.N_conv",  1u, 1u, 3u, false, true, 1u, &k->dec_n_conv,  err, err_cap) != 0) goto fail;
    if (kk_load_conv(st, "decoder.asr_res.0", AC, H, 1u, false, true, 1u, &k->dec_asr_res, err, err_cap) != 0) goto fail;

    if (kk_load_linear(st, "decoder.generator.m_source.l_linear", 1u, c->harmonic_num + 1u,
                       true, &k->gen_source_linear, err, err_cap) != 0) goto fail;

    uint32_t static_dils[3] = { 1u, 3u, 5u };
    for (uint32_t i = 0; i < c->n_upsamples; i++) {
        uint32_t in_ch = c->upsample_initial_channel >> i;
        uint32_t ch    = c->upsample_initial_channel >> (i + 1u);
        snprintf(kb, sizeof(kb), "decoder.generator.ups.%u", i);
        if (kk_load_conv(st, kb, ch, in_ch, c->upsample_kernels[i], true, true, 1u, &k->gen_ups[i], err, err_cap) != 0) goto fail;
        snprintf(kb, sizeof(kb), "decoder.generator.noise_convs.%u", i);
        if (kk_load_conv(st, kb, ch, c->gen_istft_n_fft + 2u, 0u, false, true, 1u, &k->gen_noise_convs[i], err, err_cap) != 0) goto fail;
        snprintf(kb, sizeof(kb), "decoder.generator.noise_res.%u", i);
        if (kk_load_resblock1(st, kb, ch, S, static_dils, &k->gen_noise_res[i], err, err_cap) != 0) goto fail;
        for (uint32_t j = 0; j < c->n_resblock_kernels; j++) {
            uint32_t ridx = i * c->n_resblock_kernels + j;
            snprintf(kb, sizeof(kb), "decoder.generator.resblocks.%u", ridx);
            if (kk_load_resblock1(st, kb, ch, S, c->resblock_dilations[j],
                                  &k->gen_resblocks[ridx], err, err_cap) != 0) goto fail;
        }
    }
    if (kk_load_conv(st, "decoder.generator.conv_post", c->gen_istft_n_fft + 2u,
                     c->upsample_initial_channel >> c->n_upsamples, 0u, false, true, 1u,
                     &k->gen_conv_post, err, err_cap) != 0) goto fail;

    /* Precompute immutable STFT/iSTFT Hann window & trig tables once at load time */
    {
        uint32_t nf = c->gen_istft_n_fft;
        uint32_t nb = nf / 2u + 1u;
        k->stft_n_fft  = nf;
        k->stft_n_bins = nb;
        k->stft_win    = (float *)kk_aligned_alloc((size_t)nf * sizeof(float));
        k->stft_win2   = (float *)kk_aligned_alloc((size_t)nf * sizeof(float));
        k->stft_cos    = (float *)kk_aligned_alloc((size_t)nb * nf * sizeof(float));
        k->stft_sin    = (float *)kk_aligned_alloc((size_t)nb * nf * sizeof(float));
        k->istft_cos   = (float *)kk_aligned_alloc((size_t)nf * nb * sizeof(float));
        k->istft_sin   = (float *)kk_aligned_alloc((size_t)nf * nb * sizeof(float));
        if (!k->stft_win || !k->stft_win2 || !k->stft_cos || !k->stft_sin ||
            !k->istft_cos || !k->istft_sin) {
            set_err(err, err_cap, "OOM allocating Kokoro STFT/iSTFT tables");
            goto fail;
        }
        for (uint32_t n = 0u; n < nf; n++) {
            float wv = (float)(0.5 * (1.0 - cos(2.0 * KK_PI * (double)n / (double)nf)));
            k->stft_win[n]  = wv;
            k->stft_win2[n] = wv * wv;
        }
        for (uint32_t kb_i = 0u; kb_i < nb; kb_i++) {
            for (uint32_t n = 0u; n < nf; n++) {
                double ang = 2.0 * KK_PI * (double)kb_i * (double)n / (double)nf;
                k->stft_cos[(size_t)kb_i * nf + n] = (float)cos(ang);
                k->stft_sin[(size_t)kb_i * nf + n] = (float)(-sin(ang));
            }
        }
        for (uint32_t n = 0u; n < nf; n++) {
            for (uint32_t kb_i = 0u; kb_i < nb; kb_i++) {
                double mult = (kb_i == 0u || ((nf & 1u) == 0u && kb_i == nb - 1u)) ? 1.0 : 2.0;
                double ang  = 2.0 * KK_PI * (double)kb_i * (double)n / (double)nf;
                k->istft_cos[(size_t)n * nb + kb_i] = (float)((mult / (double)nf) * cos(ang));
                k->istft_sin[(size_t)n * nb + kb_i] = (float)((mult / (double)nf) * (-sin(ang)));
            }
        }
    }

    tripi_st_close(st);

    /* Scan voices directory */
    char vdir[1280];
    if (lopt.voices_dir && lopt.voices_dir[0]) {
        snprintf(vdir, sizeof(vdir), "%.1279s", lopt.voices_dir);
    } else {
        snprintf(vdir, sizeof(vdir), "%.1023s/voices", dir);
    }
    kk_scan_voices_dir(k, vdir);

    /* Optional external lexicon override */
    if (lopt.lexicon_override && lopt.lexicon_override[0]) {
        TriPiAudioError lrc = tripi_kokoro_load_lexicon_file(k, lopt.lexicon_override, err, err_cap);
        if (lrc != TRIPI_AUDIO_OK) {
            tripi_kokoro_free(k);
            return lrc;
        }
    }

    *out_kokoro = k;
    return TRIPI_AUDIO_OK;

fail:
    tripi_st_close(st);
    tripi_kokoro_free(k);
    return TRIPI_AUDIO_ERR_BACKEND_FAILED;
}

/* ============================================================================
 * Neural Forward Building Blocks (Parallel BiLSTM, Fused AdaIN+Snake1D, ResBlocks)
 * ============================================================================ */

static void kk_lstm_dir_pass(const float * restrict w_hh, const float * restrict ih,
                             uint32_t T, uint32_t H, bool reverse,
                             float * restrict h, float * restrict c, float * restrict g,
                             float * restrict Y) {
    const uint32_t H4 = 4u * H;
    memset(h, 0, (size_t)H * sizeof(float));
    memset(c, 0, (size_t)H * sizeof(float));

    for (uint32_t step = 0u; step < T; step++) {
        uint32_t t = reverse ? (T - 1u - step) : step;
        const float *x_gates = ih + (size_t)t * H4;
        /* 4-row-unrolled GEMV for W_hh @ h (4x fewer h loads) */
        uint32_t k = 0u;
        for (; k + 4u <= H4; k += 4u) {
            float o4[4];
            kk_dot_f32_4rows(w_hh + (size_t)(k + 0u) * H, w_hh + (size_t)(k + 1u) * H,
                             w_hh + (size_t)(k + 2u) * H, w_hh + (size_t)(k + 3u) * H,
                             h, H, o4);
            g[k + 0u] = x_gates[k + 0u] + o4[0];
            g[k + 1u] = x_gates[k + 1u] + o4[1];
            g[k + 2u] = x_gates[k + 2u] + o4[2];
            g[k + 3u] = x_gates[k + 3u] + o4[3];
        }
        for (; k < H4; k++) {
            g[k] = x_gates[k] + kk_dot_f32(w_hh + (size_t)k * H, h, H);
        }

        float *yt = Y + (size_t)t * (2u * H) + (reverse ? H : 0u);
        uint32_t j = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
        for (; j + 4u <= H; j += 4u) {
            float32x4_t gi = kk_sigmoid_f32x4(vld1q_f32(g + j));
            float32x4_t gf = kk_sigmoid_f32x4(vld1q_f32(g + H + j));
            float32x4_t gg = kk_tanh_f32x4(vld1q_f32(g + 2u * H + j));
            float32x4_t go = kk_sigmoid_f32x4(vld1q_f32(g + 3u * H + j));
            float32x4_t cv = vfmaq_f32(vmulq_f32(gf, vld1q_f32(c + j)), gi, gg);
            float32x4_t hv = vmulq_f32(go, kk_tanh_f32x4(cv));
            vst1q_f32(c + j, cv);
            vst1q_f32(h + j, hv);
            vst1q_f32(yt + j, hv);
        }
#endif
        for (; j < H; j++) {
            float gi = kk_sigmoid(g[j]);
            float gf = kk_sigmoid(g[H + j]);
            float gg = tanhf(g[2u * H + j]);
            float go = kk_sigmoid(g[3u * H + j]);
            c[j] = gf * c[j] + gi * gg;
            h[j] = go * tanhf(c[j]);
            yt[j] = h[j];
        }
    }
}

typedef struct {
    const KkBiLstmW *l;
    const float     *ih_f;
    const float     *ih_r;
    float           *h_f, *c_f, *g_f;
    float           *h_r, *c_r, *g_r;
    float           *Y;
    uint32_t         T;
} KkBiLstmDirTask;

static void kk_bilstm_dir_worker(int tid, int nt, void *ctx) {
    KkBiLstmDirTask *t = (KkBiLstmDirTask *)ctx;
    if (nt <= 1) {
        kk_lstm_dir_pass(t->l->w_hh_f, t->ih_f, t->T, t->l->hidden_size, false,
                         t->h_f, t->c_f, t->g_f, t->Y);
        kk_lstm_dir_pass(t->l->w_hh_r, t->ih_r, t->T, t->l->hidden_size, true,
                         t->h_r, t->c_r, t->g_r, t->Y);
        return;
    }
    if (tid == 0) {
        kk_lstm_dir_pass(t->l->w_hh_f, t->ih_f, t->T, t->l->hidden_size, false,
                         t->h_f, t->c_f, t->g_f, t->Y);
    } else if (tid == 1) {
        kk_lstm_dir_pass(t->l->w_hh_r, t->ih_r, t->T, t->l->hidden_size, true,
                         t->h_r, t->c_r, t->g_r, t->Y);
    }
}

static int kk_run_bilstm(TriPiExecutor *ex, const KkBiLstmW *l,
                         const float *X, uint32_t T, float *Y) {
    /* X: [T, I], Y: [T, 2*H] */
    const uint32_t I  = l->input_size;
    const uint32_t H  = l->hidden_size;
    const uint32_t H4 = 4u * H;

    float *ih_f = (float *)kk_aligned_alloc((size_t)T * H4 * sizeof(float));
    float *ih_r = (float *)kk_aligned_alloc((size_t)T * H4 * sizeof(float));
    float *h_f  = (float *)kk_aligned_alloc((size_t)H * sizeof(float));
    float *c_f  = (float *)kk_aligned_alloc((size_t)H * sizeof(float));
    float *g_f  = (float *)kk_aligned_alloc((size_t)H4 * sizeof(float));
    float *h_r  = (float *)kk_aligned_alloc((size_t)H * sizeof(float));
    float *c_r  = (float *)kk_aligned_alloc((size_t)H * sizeof(float));
    float *g_r  = (float *)kk_aligned_alloc((size_t)H4 * sizeof(float));
    if (!ih_f || !ih_r || !h_f || !c_f || !g_f || !h_r || !c_r || !g_r) {
        free(ih_f); free(ih_r); free(h_f); free(c_f); free(g_f);
        free(h_r); free(c_r); free(g_r);
        return -1;
    }

    /* Batch-project W_ih * X + b_total for all T steps using blocked FP32 GEMM
     * (BiLSTM only runs in the acoustic/duration/F0 frontend; FP32 locks duration + F0 phase). */
    kk_linear_ex(ex, l->w_ih_f, l->b_f, X, T, I, H4, ih_f, KK_EPI_NONE, false);
    kk_linear_ex(ex, l->w_ih_r, l->b_r, X, T, I, H4, ih_r, KK_EPI_NONE, false);

    /* Run forward and reverse recurrent passes in parallel across worker pool! */
    KkBiLstmDirTask dtask = { l, ih_f, ih_r, h_f, c_f, g_f, h_r, c_r, g_r, Y, T };
    if (ex && kk_executor_linked() && tripi_executor_get_active_threads(ex) > 1 &&
        (uint64_t)T * (uint64_t)H * (uint64_t)H >= 16384ULL) {
        tripi_executor_dispatch(ex, kk_bilstm_dir_worker, &dtask);
    } else {
        kk_bilstm_dir_worker(0, 1, &dtask);
    }

    free(ih_f); free(ih_r); free(h_f); free(c_f); free(g_f);
    free(h_r); free(c_r); free(g_r);
    return 0;
}

/* Channel-parallel fused AdaIN1d + Activation (None / LeakyReLU / Snake1D).
 * Eliminates serial reductions, serial 117.6M scalar sinf(), and extra full-buffer passes! */
typedef enum {
    KK_ADAIN_ACT_NONE       = 0,
    KK_ADAIN_ACT_LEAKY_RELU = 1,
    KK_ADAIN_ACT_SNAKE1D    = 2
} KkAdaInAct;

typedef struct {
    const KkAdaIn1dW *a;
    const float      *x;
    const float      *gamma;
    const float      *beta;
    float            *y;
    uint32_t          T;
    KkAdaInAct        act;
    float             neg_slope;
    const float      *alpha;
    bool              exact_sin;
    TriPiExecutor    *ex;
} KkAdaInTask;

static void kk_adain1d_worker(int tid, int nt, void *ctx) {
    KkAdaInTask *t = (KkAdaInTask *)ctx;
    const uint32_t C = t->a->channels;
    int lo = 0, hi = (int)C;
    if (nt > 1 && t->ex && kk_executor_linked()) {
        tripi_executor_split_range(t->ex, tid, nt, (int)C, 1, &lo, &hi);
    }
    const uint32_t T = t->T;
    const double inv_t = 1.0 / (double)T;

    for (int c = lo; c < hi; c++) {
        const float *xc = t->x + (size_t)c * T;
        float *yc = t->y + (size_t)c * T;
        double mean = 0.0, var = 0.0;
#if defined(__aarch64__) && defined(__ARM_NEON)
        float64x2_t sm0 = vdupq_n_f64(0.0), sm1 = vdupq_n_f64(0.0);
        uint32_t i = 0u;
        for (; i + 4u <= T; i += 4u) {
            float32x4_t vx = vld1q_f32(xc + i);
            sm0 = vaddq_f64(sm0, vcvt_f64_f32(vget_low_f32(vx)));
            sm1 = vaddq_f64(sm1, vcvt_f64_f32(vget_high_f32(vx)));
        }
        mean = vaddvq_f64(vaddq_f64(sm0, sm1));
        for (; i < T; i++) mean += (double)xc[i];
        mean *= inv_t;

        float64x2_t vm = vdupq_n_f64(mean);
        float64x2_t sv0 = vdupq_n_f64(0.0), sv1 = vdupq_n_f64(0.0);
        i = 0u;
        for (; i + 4u <= T; i += 4u) {
            float32x4_t vx = vld1q_f32(xc + i);
            float64x2_t d0 = vsubq_f64(vcvt_f64_f32(vget_low_f32(vx)),  vm);
            float64x2_t d1 = vsubq_f64(vcvt_f64_f32(vget_high_f32(vx)), vm);
            sv0 = vfmaq_f64(sv0, d0, d0);
            sv1 = vfmaq_f64(sv1, d1, d1);
        }
        var = vaddvq_f64(vaddq_f64(sv0, sv1));
        for (; i < T; i++) { double d = (double)xc[i] - mean; var += d * d; }
        var *= inv_t;
#else
        for (uint32_t i = 0u; i < T; i++) mean += (double)xc[i];
        mean *= inv_t;
        for (uint32_t i = 0u; i < T; i++) { double d = (double)xc[i] - mean; var += d * d; }
        var *= inv_t;
#endif
        float inv = (float)(1.0 / sqrt(var + 1e-5));
        float mf  = (float)mean;
        float g1  = 1.0f + t->gamma[c];
        float b1  = t->beta[c];
        float nw  = t->a->norm_w ? t->a->norm_w[c] : 1.0f;
        float nb  = t->a->norm_b ? t->a->norm_b[c] : 0.0f;
        /* Fuse InstanceNorm affine + AdaIN affine into single scale * x + shift */
        float scale = g1 * inv * nw;
        float shift = g1 * (nb - mf * inv * nw) + b1;

        if (t->act == KK_ADAIN_ACT_NONE) {
            uint32_t j = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
            float32x4_t vs = vdupq_n_f32(scale), vb = vdupq_n_f32(shift);
            for (; j + 8u <= T; j += 8u) {
                vst1q_f32(yc + j,      vfmaq_f32(vb, vld1q_f32(xc + j),      vs));
                vst1q_f32(yc + j + 4u, vfmaq_f32(vb, vld1q_f32(xc + j + 4u), vs));
            }
            for (; j + 4u <= T; j += 4u) vst1q_f32(yc + j, vfmaq_f32(vb, vld1q_f32(xc + j), vs));
#endif
            for (; j < T; j++) yc[j] = xc[j] * scale + shift;
        } else if (t->act == KK_ADAIN_ACT_LEAKY_RELU) {
            float ns = t->neg_slope;
            uint32_t j = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
            float32x4_t vs = vdupq_n_f32(scale), vb = vdupq_n_f32(shift);
            float32x4_t vz = vdupq_n_f32(0.0f),  vns = vdupq_n_f32(ns);
            for (; j + 4u <= T; j += 4u) {
                float32x4_t v = vfmaq_f32(vb, vld1q_f32(xc + j), vs);
                vst1q_f32(yc + j, vbslq_f32(vcgeq_f32(v, vz), v, vmulq_f32(v, vns)));
            }
#endif
            for (; j < T; j++) yc[j] = kk_leaky_relu(xc[j] * scale + shift, ns);
        } else {
            /* Fused AdaIN + Snake1D: v + (1/a) * sin(a * v)^2 */
            float a_val = t->alpha[c];
            float inv_a = (fabsf(a_val) > 1e-12f) ? (1.0f / a_val) : 0.0f;
            if (t->exact_sin) {
                for (uint32_t j = 0u; j < T; j++) {
                    float v = xc[j] * scale + shift;
                    float sn = sinf(a_val * v);
                    yc[j] = v + inv_a * sn * sn;
                }
            } else {
                uint32_t j = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
                float32x4_t vs = vdupq_n_f32(scale), vb = vdupq_n_f32(shift);
                float32x4_t va = vdupq_n_f32(a_val), via = vdupq_n_f32(inv_a);
                for (; j + 4u <= T; j += 4u) {
                    float32x4_t v  = vfmaq_f32(vb, vld1q_f32(xc + j), vs);
                    float32x4_t s2 = kk_fast_sin2_f32x4(vmulq_f32(va, v));
                    vst1q_f32(yc + j, vfmaq_f32(v, via, s2));
                }
                for (; j < T; j++) {
                    float v = xc[j] * scale + shift;
                    float sn = sinf(a_val * v);
                    yc[j] = v + inv_a * sn * sn;
                }
#else
                for (; j < T; j++) {
                    float v = xc[j] * scale + shift;
                    yc[j] = v + inv_a * kk_fast_sin2_f32(a_val * v);
                }
#endif
            }
        }
    }
}

static int kk_run_adain1d_fused(TriPiExecutor *ex, const KkAdaIn1dW *a,
                                const float *x, const float *s, uint32_t T, float *y,
                                KkAdaInAct act, float neg_slope, const float *alpha,
                                bool exact_sin) {
    const uint32_t C = a->channels;
    float gb_stack[4096];
    float *gb_heap = NULL;
    float *gb = gb_stack;
    if ((size_t)2u * C > 4096u) {
        gb_heap = (float *)malloc((size_t)(2u * C) * sizeof(float));
        if (!gb_heap) return -1;
        gb = gb_heap;
    }
    kk_linear_ex(NULL, a->fc.w, a->fc.b, s, 1u, a->fc.in_dim, 2u * C, gb, KK_EPI_NONE, false);

    KkAdaInTask task = { a, x, gb, gb + C, y, T, act, neg_slope, alpha, exact_sin, ex };
    if (ex && kk_executor_linked() && tripi_executor_get_active_threads(ex) > 1 &&
        C >= 4u && (uint64_t)C * (uint64_t)T >= 8192ULL) {
        tripi_executor_dispatch(ex, kk_adain1d_worker, &task);
    } else {
        kk_adain1d_worker(0, 1, &task);
    }
    free(gb_heap);
    return 0;
}

/* AdainResBlk1d: X [dim_in, T] -> Y [dim_out, T_out] (T_out = upsample ? 2*T : T) */
static int kk_run_adain_resblk1d_ex(TriPiExecutor *ex, const KkAdainResBlk1dW *b,
                                    const float *x, const float *s, uint32_t T,
                                    float **out_y, uint32_t *out_T, bool use_bf16) {
    const uint32_t C_in  = b->dim_in;
    const uint32_t C_out = b->dim_out;
    const uint32_t T_out = b->upsample ? (T * 2u) : T;

    float *r1   = (float *)kk_aligned_alloc((size_t)C_in * T * sizeof(float));
    float *r_up = b->upsample ? (float *)kk_aligned_alloc((size_t)C_in * T_out * sizeof(float)) : NULL;
    float *r2   = (float *)kk_aligned_alloc((size_t)C_out * T_out * sizeof(float));
    float *r3   = (float *)kk_aligned_alloc((size_t)C_out * T_out * sizeof(float));
    float *sc   = (float *)kk_aligned_alloc((size_t)C_out * T_out * sizeof(float));
    if (!r1 || (b->upsample && !r_up) || !r2 || !r3 || !sc) {
        free(r1); free(r_up); free(r2); free(r3); free(sc);
        return -1;
    }

    /* Residual branch with fused channel-parallel AdaIN + LeakyReLU(0.2) */
    if (kk_run_adain1d_fused(ex, &b->norm1, x, s, T, r1, KK_ADAIN_ACT_LEAKY_RELU, 0.2f, NULL, false) != 0) goto fail;
    const float *after_pool = r1;
    if (b->upsample) {
        /* Depthwise ConvTranspose1d(C_in, C_in, k=3, stride=2, pad=1, output_padding=1, groups=C_in) */
        kk_conv_transpose1d(ex, r1, C_in, T, b->pool.w, b->pool.b, C_in, 3u, 2u, 1u, C_in, r_up, T_out);
        after_pool = r_up;
    }
    kk_conv1d_ex(ex, after_pool, C_in, T_out, b->conv1.w, b->conv1.b, C_out, 3u, 1u, 1u, 1u, r2, T_out,
                 KK_CONV_EPI_NONE, use_bf16);
    if (kk_run_adain1d_fused(ex, &b->norm2, r2, s, T_out, r3, KK_ADAIN_ACT_LEAKY_RELU, 0.2f, NULL, false) != 0) goto fail;
    kk_conv1d_ex(ex, r3, C_out, T_out, b->conv2.w, b->conv2.b, C_out, 3u, 1u, 1u, 1u, r2, T_out,
                 KK_CONV_EPI_NONE, use_bf16);

    /* Shortcut branch */
    const float *sc_src = x;
    if (b->upsample) {
        for (uint32_t c = 0u; c < C_in; c++) {
            const float *xc = x + (size_t)c * T;
            float *uc = r_up + (size_t)c * T_out;
            for (uint32_t t = 0u; t < T; t++) {
                uc[2u * t]      = xc[t];
                uc[2u * t + 1u] = xc[t];
            }
        }
        sc_src = r_up;
    }
    if (b->learned_sc) {
        kk_conv1d_ex(ex, sc_src, C_in, T_out, b->conv1x1.w, b->conv1x1.b, C_out, 1u, 1u, 0u, 1u, sc, T_out,
                     KK_CONV_EPI_NONE, use_bf16);
    } else {
        memcpy(sc, sc_src, (size_t)C_out * T_out * sizeof(float));
    }

    const float inv_sqrt2 = 0.70710678118654752440f;
    kk_elem_par(ex, sc, r2, (size_t)C_out * T_out, inv_sqrt2, 3);

    free(r1); free(r_up); free(r2); free(r3);
    *out_y = sc;
    *out_T = T_out;
    return 0;

fail:
    free(r1); free(r_up); free(r2); free(r3); free(sc);
    return -1;
}

static int kk_run_adain_resblk1d(TriPiExecutor *ex, const KkAdainResBlk1dW *b,
                                 const float *x, const float *s, uint32_t T,
                                 float **out_y, uint32_t *out_T) {
    return kk_run_adain_resblk1d_ex(ex, b, x, s, T, out_y, out_T, false);
}

/* AdaINResBlock1 (Generator ResBlock with fused parallel AdaIN + Snake1D, reusable scratch,
 * and fused residual add in convs2!). */
static int kk_run_resblock1_ws(TriPiExecutor *ex, const KkAdaInResBlock1W *rb,
                               const float *x_in, const float *s, uint32_t T, float *y_out,
                               float *xt_scratch, float *x2_scratch,
                               bool use_bf16, bool exact_sin) {
    const uint32_t C = rb->channels;
    const size_t n   = (size_t)C * T;
    float *xt_own = NULL, *x2_own = NULL;
    float *xt = xt_scratch;
    float *x2 = x2_scratch;
    if (!xt) { xt_own = (float *)kk_aligned_alloc(n * sizeof(float)); xt = xt_own; }
    if (!x2) { x2_own = (float *)kk_aligned_alloc(n * sizeof(float)); x2 = x2_own; }
    if (!xt || !x2) { free(xt_own); free(x2_own); return -1; }
    memcpy(y_out, x_in, n * sizeof(float));

    for (int i = 0; i < 3; i++) {
        if (kk_run_adain1d_fused(ex, &rb->adain1[i], y_out, s, T, xt,
                                 KK_ADAIN_ACT_SNAKE1D, 0.0f, rb->alpha1[i], exact_sin) != 0) {
            free(xt_own); free(x2_own);
            return -1;
        }
        uint32_t k1   = rb->convs1[i].k;
        uint32_t dil1 = rb->dilations[i];
        uint32_t pad1 = (k1 * dil1 - dil1) / 2u;
        kk_conv1d_ex(ex, xt, C, T, rb->convs1[i].w, rb->convs1[i].b, C, k1, 1u, pad1, dil1, x2, T,
                     KK_CONV_EPI_NONE, use_bf16);

        if (kk_run_adain1d_fused(ex, &rb->adain2[i], x2, s, T, xt,
                                 KK_ADAIN_ACT_SNAKE1D, 0.0f, rb->alpha2[i], exact_sin) != 0) {
            free(xt_own); free(x2_own);
            return -1;
        }
        uint32_t k2   = rb->convs2[i].k;
        uint32_t pad2 = (k2 - 1u) / 2u;
        /* Fuse residual add y_out += convs2(xt) directly into Conv1d output! */
        kk_conv1d_ex(ex, xt, C, T, rb->convs2[i].w, rb->convs2[i].b, C, k2, 1u, pad2, 1u, y_out, T,
                     KK_CONV_EPI_ADD, use_bf16);
    }
    free(xt_own);
    free(x2_own);
    return 0;
}

/* ============================================================================
 * SineGen / SourceModuleHnNSF + Exact Center-Padded STFT & iSTFT (n_fft=20, hop=5)
 * ============================================================================ */

static uint64_t kk_xorshift64(uint64_t *st) {
    uint64_t x = *st;
    if (x == 0ULL) x = 0xD1B54A32D192ED03ULL;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *st = x;
    return x * 2685821657736338717ULL;
}

static float kk_rand_uniform(uint64_t *st) {
    return (float)((kk_xorshift64(st) >> 11) * (1.0 / 9007199254740992.0));
}

static float kk_rand_normal(uint64_t *st) {
    float u1 = kk_rand_uniform(st);
    float u2 = kk_rand_uniform(st);
    if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf((float)(2.0 * KK_PI) * u2);
}

/* PyTorch F.interpolate(mode='linear', align_corners=False) 1D */
static void kk_linear_interp_1d(const float *src, size_t src_len, float *dst, size_t dst_len) {
    if (src_len == 0u || dst_len == 0u) return;
    if (src_len == 1u) {
        for (size_t i = 0; i < dst_len; i++) dst[i] = src[0];
        return;
    }
    double scale = (double)src_len / (double)dst_len;
    for (size_t i = 0; i < dst_len; i++) {
        double p = ((double)i + 0.5) * scale - 0.5;
        if (p <= 0.0) {
            dst[i] = src[0];
        } else if (p >= (double)(src_len - 1u)) {
            dst[i] = src[src_len - 1u];
        } else {
            size_t i0 = (size_t)floor(p);
            double f = p - (double)i0;
            dst[i] = (float)((1.0 - f) * (double)src[i0] + f * (double)src[i0 + 1u]);
        }
    }
}

static size_t kk_reflect_idx(int64_t idx, size_t len) {
    if (len <= 1u) return 0u;
    int64_t n = (int64_t)len;
    while (idx < 0 || idx >= n) {
        if (idx < 0) idx = -idx;
        if (idx >= n) idx = 2 * n - 2 - idx;
    }
    return (size_t)idx;
}

/* Parallel center-padded Hann STFT using precomputed immutable trig tables on TriPiKokoro. */
typedef struct {
    const float   *x;
    size_t         n_samples;
    uint32_t       n_fft, hop, n_bins, n_frames;
    const float   *win;
    const float   *cos_t;
    const float   *sin_t;
    float         *har;
    float         *frame_scratch; /* [scratch_slots * n_fft] when n_fft > 128 */
    int            scratch_slots;
    _Atomic int    oom;
    TriPiExecutor *ex;
} KkStftTask;

static void kk_stft_worker(int tid, int nt, void *ctx) {
    KkStftTask *st = (KkStftTask *)ctx;
    int lo = 0, hi = (int)st->n_frames;
    if (nt > 1 && st->ex && kk_executor_linked()) {
        tripi_executor_split_range(st->ex, tid, nt, (int)st->n_frames, 1, &lo, &hi);
    }
    if (lo >= hi) return;
    const uint32_t nf = st->n_fft;
    const uint32_t nb = st->n_bins;
    const uint32_t pad = nf / 2u;
    float frame_stack[128];
    float *frame_heap = NULL;
    float *frame = frame_stack;
    if (nf > 128u) {
        if (st->frame_scratch && tid >= 0 && tid < st->scratch_slots) {
            frame = st->frame_scratch + (size_t)tid * nf;
        } else {
            frame_heap = (float *)malloc((size_t)nf * sizeof(float));
            if (!frame_heap) {
                atomic_store_explicit(&st->oom, 1, memory_order_relaxed);
                return;
            }
            frame = frame_heap;
        }
    }
    for (int t = lo; t < hi; t++) {
        int64_t start = (int64_t)t * (int64_t)st->hop - (int64_t)pad;
        if (start >= 0 && (size_t)(start + (int64_t)nf) <= st->n_samples) {
            const float *xs = st->x + (size_t)start;
            for (uint32_t n = 0u; n < nf; n++) frame[n] = xs[n] * st->win[n];
        } else {
            for (uint32_t n = 0u; n < nf; n++) {
                frame[n] = st->x[kk_reflect_idx(start + (int64_t)n, st->n_samples)] * st->win[n];
            }
        }
        for (uint32_t k = 0u; k < nb; k++) {
            float re = kk_dot_f32(frame, st->cos_t + (size_t)k * nf, nf);
            float im = kk_dot_f32(frame, st->sin_t + (size_t)k * nf, nf);
            st->har[(size_t)k * st->n_frames + (size_t)t]        = sqrtf(re * re + im * im);
            st->har[(size_t)(nb + k) * st->n_frames + (size_t)t] = atan2f(im, re);
        }
    }
    free(frame_heap);
}

static int kk_stft_mag_phase_par(const TriPiKokoro *k, const float *x, size_t n_samples,
                                 uint32_t n_fft, uint32_t hop,
                                 float **out_har, uint32_t *out_frames) {
    if (!k || !x || n_samples == 0u || n_fft == 0u || hop == 0u ||
        k->stft_n_fft != n_fft || !k->stft_win || !k->stft_cos || !k->stft_sin) {
        return -1;
    }
    uint32_t n_bins   = n_fft / 2u + 1u;
    uint32_t n_frames = (uint32_t)(n_samples / hop) + 1u;
    const bool use_par = (k->executor && kk_executor_linked() &&
                          tripi_executor_get_active_threads(k->executor) > 1 &&
                          n_frames >= 256u);
    const int n_slots = use_par ? TRIPI_EXEC_MAX_THREADS : 1;

    float *har = (float *)kk_aligned_alloc((size_t)(2u * n_bins) * n_frames * sizeof(float));
    float *frame_scratch = (n_fft > 128u)
                               ? (float *)kk_aligned_alloc((size_t)n_slots * n_fft * sizeof(float))
                               : NULL;
    if (!har || (n_fft > 128u && !frame_scratch)) {
        free(har);
        free(frame_scratch);
        return -1;
    }

    KkStftTask task = { x, n_samples, n_fft, hop, n_bins, n_frames,
                        k->stft_win, k->stft_cos, k->stft_sin, har,
                        frame_scratch, frame_scratch ? n_slots : 0, 0, k->executor };
    if (use_par) {
        tripi_executor_dispatch(k->executor, kk_stft_worker, &task);
    } else {
        kk_stft_worker(0, 1, &task);
    }
    free(frame_scratch);
    if (atomic_load_explicit(&task.oom, memory_order_relaxed) != 0) {
        free(har);
        return -1;
    }
    *out_har    = har;
    *out_frames = n_frames;
    return 0;
}

/* Race-free parallel center-padded Hann iSTFT using precomputed immutable trig tables.
 * Each worker processes disjoint output chunks [out_lo, out_hi) into stack L1D accumulators. */
typedef struct {
    const float   *spec;
    const float   *phase;
    uint32_t       n_frames, n_fft, hop, n_bins;
    size_t         out_len;
    const float   *win;
    const float   *win2;
    const float   *cos_t;
    const float   *sin_t;
    float         *audio;
    float         *xr_xi_scratch; /* [scratch_slots * 2 * n_bins] when n_bins > 128 */
    int            scratch_slots;
    _Atomic int    oom;
    TriPiExecutor *ex;
} KkIstftTask;

#define KK_ISTFT_BLK 1024u

static void kk_istft_worker(int tid, int nt, void *ctx) {
    KkIstftTask *st = (KkIstftTask *)ctx;
    int n_blks = (int)((st->out_len + KK_ISTFT_BLK - 1u) / KK_ISTFT_BLK);
    int lo = 0, hi = n_blks;
    if (nt > 1 && st->ex && kk_executor_linked()) {
        tripi_executor_split_range(st->ex, tid, nt, n_blks, 1, &lo, &hi);
    }
    if (lo >= hi) return;
    const uint32_t nf  = st->n_fft;
    const uint32_t hop = st->hop;
    const uint32_t nb  = st->n_bins;
    const uint32_t pad = nf / 2u;

    float xr_stack[128], xi_stack[128];
    float *xr_heap = NULL, *xi_heap = NULL;
    float *xr = xr_stack, *xi = xi_stack;
    if (nb > 128u) {
        if (st->xr_xi_scratch && tid >= 0 && tid < st->scratch_slots) {
            xr = st->xr_xi_scratch + (size_t)tid * 2u * nb;
            xi = xr + nb;
        } else {
            xr_heap = (float *)malloc((size_t)nb * sizeof(float));
            xi_heap = (float *)malloc((size_t)nb * sizeof(float));
            if (!xr_heap || !xi_heap) {
                free(xr_heap);
                free(xi_heap);
                atomic_store_explicit(&st->oom, 1, memory_order_relaxed);
                return;
            }
            xr = xr_heap; xi = xi_heap;
        }
    }

    float acc[KK_ISTFT_BLK];
    float wsum[KK_ISTFT_BLK];

    for (int b = lo; b < hi; b++) {
        size_t i0 = (size_t)b * KK_ISTFT_BLK;
        size_t i1 = i0 + KK_ISTFT_BLK;
        if (i1 > st->out_len) i1 = st->out_len;
        size_t blen = i1 - i0;
        memset(acc,  0, blen * sizeof(float));
        memset(wsum, 0, blen * sizeof(float));

        size_t pos_lo = (size_t)pad + i0;
        size_t pos_hi = (size_t)pad + i1;
        uint32_t t_lo = (pos_lo >= nf) ? (uint32_t)((pos_lo - nf) / hop + 1u) : 0u;
        uint32_t t_hi = (uint32_t)((pos_hi + hop - 1u) / hop);
        if (t_hi > st->n_frames) t_hi = st->n_frames;

        for (uint32_t t = t_lo; t < t_hi; t++) {
            for (uint32_t k = 0u; k < nb; k++) {
                float mag = st->spec[(size_t)k * st->n_frames + t];
                float ph  = st->phase[(size_t)k * st->n_frames + t];
                xr[k] = mag * cosf(ph);
                xi[k] = mag * sinf(ph);
            }
            size_t f_off = (size_t)t * hop;
            uint32_t n0 = (f_off < pos_lo) ? (uint32_t)(pos_lo - f_off) : 0u;
            uint32_t n1 = (f_off + nf > pos_hi) ? (uint32_t)(pos_hi - f_off) : nf;
            for (uint32_t n = n0; n < n1; n++) {
                float v = kk_dot_f32(xr, st->cos_t + (size_t)n * nb, nb) +
                          kk_dot_f32(xi, st->sin_t + (size_t)n * nb, nb);
                size_t local = (f_off + n) - pos_lo;
                acc[local]  += v * st->win[n];
                wsum[local] += st->win2[n];
            }
        }

        for (size_t i = 0u; i < blen; i++) {
            float ws = wsum[i];
            float v  = (ws > 1e-11f) ? (acc[i] / ws) : 0.0f;
            if (!isfinite(v)) v = 0.0f;
            if (v > 1.0f) v = 1.0f;
            if (v < -1.0f) v = -1.0f;
            st->audio[i0 + i] = v;
        }
    }
    free(xr_heap);
    free(xi_heap);
}

static int kk_istft_reconstruct_par(const TriPiKokoro *k,
                                    const float *spec, const float *phase,
                                    uint32_t n_frames, uint32_t n_fft, uint32_t hop,
                                    float **out_audio, size_t *out_n_samples) {
    if (!k || !spec || !phase || n_frames == 0u || n_fft == 0u || hop == 0u ||
        k->stft_n_fft != n_fft || !k->stft_win || !k->stft_win2 || !k->istft_cos || !k->istft_sin) {
        return -1;
    }
    uint32_t n_bins = n_fft / 2u + 1u;
    uint32_t pad    = n_fft / 2u;
    size_t full_len = (size_t)(n_frames - 1u) * hop + n_fft;
    size_t out_len  = (full_len > 2u * pad) ? (full_len - 2u * pad) : 0u;
    if (out_len == 0u) return -1;

    const bool use_par = (k->executor && kk_executor_linked() &&
                          tripi_executor_get_active_threads(k->executor) > 1 &&
                          out_len >= 4096u);
    const int n_slots = use_par ? TRIPI_EXEC_MAX_THREADS : 1;

    float *audio = (float *)malloc(out_len * sizeof(float));
    float *xr_xi_scratch = (n_bins > 128u)
                               ? (float *)kk_aligned_alloc((size_t)n_slots * 2u * n_bins * sizeof(float))
                               : NULL;
    if (!audio || (n_bins > 128u && !xr_xi_scratch)) {
        free(audio);
        free(xr_xi_scratch);
        return -1;
    }

    KkIstftTask task = { spec, phase, n_frames, n_fft, hop, n_bins, out_len,
                         k->stft_win, k->stft_win2, k->istft_cos, k->istft_sin, audio,
                         xr_xi_scratch, xr_xi_scratch ? n_slots : 0, 0, k->executor };
    if (use_par) {
        tripi_executor_dispatch(k->executor, kk_istft_worker, &task);
    } else {
        kk_istft_worker(0, 1, &task);
    }
    free(xr_xi_scratch);
    if (atomic_load_explicit(&task.oom, memory_order_relaxed) != 0) {
        free(audio);
        return -1;
    }
    *out_audio     = audio;
    *out_n_samples = out_len;
    return 0;
}

/* ============================================================================
 * Stage 1 (PLBERT + TextEncoder + ProsodyPredictor) & Stage 2 (Decoder + iSTFTNet)
 * ============================================================================ */

typedef struct {
    float   *asr;     /* [hidden_dim, L] */
    float   *f0_pred; /* [2 * L] */
    float   *n_pred;  /* [2 * L] */
    uint32_t L;
} KkAcousticOut;

static void kk_acoustic_out_free(KkAcousticOut *a) {
    if (!a) return;
    free(a->asr); free(a->f0_pred); free(a->n_pred);
    memset(a, 0, sizeof(*a));
}

typedef struct {
    const float   *Q;
    const float   *Kp;
    const float   *Vp;
    float         *O;
    float         *scores_all; /* [NH * T] */
    uint32_t       T, PH, NH;
    TriPiExecutor *ex;
} KkPlbertAttnTask;

static void kk_plbert_attn_worker(int tid, int nt, void *ctx) {
    KkPlbertAttnTask *a = (KkPlbertAttnTask *)ctx;
    int lo = 0, hi = (int)a->NH;
    if (nt > 1 && a->ex && kk_executor_linked()) {
        tripi_executor_split_range(a->ex, tid, nt, (int)a->NH, 1, &lo, &hi);
    }
    const uint32_t T  = a->T;
    const uint32_t PH = a->PH;
    const uint32_t hd = PH / a->NH;
    const float scale = 1.0f / sqrtf((float)hd);

    for (int h = lo; h < hi; h++) {
        uint32_t hoff = (uint32_t)h * hd;
        const float *Kh = a->Kp + (size_t)h * T * hd;
        const float *Vh = a->Vp + (size_t)h * T * hd;
        float *sc = a->scores_all + (size_t)h * T;
        for (uint32_t qi = 0u; qi < T; qi++) {
            const float *qh = a->Q + (size_t)qi * PH + hoff;
            float mx = -1e30f;
            uint32_t ki = 0u;
            for (; ki + 4u <= T; ki += 4u) {
                float s4[4];
                kk_dot_f32_4rows(Kh + (size_t)(ki + 0u) * hd, Kh + (size_t)(ki + 1u) * hd,
                                 Kh + (size_t)(ki + 2u) * hd, Kh + (size_t)(ki + 3u) * hd,
                                 qh, hd, s4);
                for (int r = 0; r < 4; r++) {
                    float s = s4[r] * scale;
                    sc[ki + (uint32_t)r] = s;
                    if (s > mx) mx = s;
                }
            }
            for (; ki < T; ki++) {
                float s = kk_dot_f32(qh, Kh + (size_t)ki * hd, hd) * scale;
                sc[ki] = s;
                if (s > mx) mx = s;
            }
            double se = 0.0;
            uint32_t j = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
            float32x4_t vmx = vdupq_n_f32(mx), vs = vdupq_n_f32(0.0f);
            for (; j + 4u <= T; j += 4u) {
                float32x4_t e = kk_fast_exp_f32x4(vsubq_f32(vld1q_f32(sc + j), vmx));
                vst1q_f32(sc + j, e);
                vs = vaddq_f32(vs, e);
            }
            se = (double)vaddvq_f32(vs);
            for (; j < T; j++) { float e = expf(sc[j] - mx); sc[j] = e; se += (double)e; }
#else
            for (; j < T; j++) { float e = kk_fast_exp_f32(sc[j] - mx); sc[j] = e; se += (double)e; }
#endif
            float inv = (se > 0.0) ? (float)(1.0 / se) : 0.0f;
            float *oh = a->O + (size_t)qi * PH + hoff;
            memset(oh, 0, (size_t)hd * sizeof(float));
            for (uint32_t k_i = 0u; k_i < T; k_i++) {
                float p = sc[k_i] * inv;
                const float *vh = Vh + (size_t)k_i * hd;
                uint32_t d = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
                float32x4_t vp = vdupq_n_f32(p);
                for (; d + 4u <= hd; d += 4u) vst1q_f32(oh + d, vfmaq_f32(vld1q_f32(oh + d), vld1q_f32(vh + d), vp));
#endif
                for (; d < hd; d++) oh[d] += p * vh[d];
            }
        }
    }
}

static TriPiAudioError kk_run_plbert(const TriPiKokoro *k, const int32_t *input_ids,
                                     uint32_t T, float **out_bert) {
    const TriPiKokoroConfig *c = &k->cfg;
    const uint32_t PE = c->plbert_emb_dim;
    const uint32_t PH = c->plbert_hidden_size;
    const uint32_t PI = c->plbert_intermediate_size;
    const uint32_t NH = c->plbert_num_heads;
    const uint32_t hd = PH / NH;
    /* Keep PLBERT exact FP32 (<1% of vocoder compute) so discrete phoneme durations
     * and F0 pitch alignment stay phase-locked to FP32 baseline even under BF16 vocoder. */
    const bool use_bf16 = false;

    float *emb   = (float *)kk_aligned_alloc((size_t)T * PE * sizeof(float));
    float *x     = (float *)kk_aligned_alloc((size_t)T * PH * sizeof(float));
    float *Q     = (float *)kk_aligned_alloc((size_t)T * PH * sizeof(float));
    float *K     = (float *)kk_aligned_alloc((size_t)T * PH * sizeof(float));
    float *V     = (float *)kk_aligned_alloc((size_t)T * PH * sizeof(float));
    float *Kp    = (float *)kk_aligned_alloc((size_t)T * PH * sizeof(float));
    float *Vp    = (float *)kk_aligned_alloc((size_t)T * PH * sizeof(float));
    float *O     = (float *)kk_aligned_alloc((size_t)T * PH * sizeof(float));
    float *ffn   = (float *)kk_aligned_alloc((size_t)T * PI * sizeof(float));
    float *sc    = (float *)kk_aligned_alloc((size_t)NH * T * sizeof(float));
    if (!emb || !x || !Q || !K || !V || !Kp || !Vp || !O || !ffn || !sc) {
        free(emb); free(x); free(Q); free(K); free(V); free(Kp); free(Vp); free(O); free(ffn); free(sc);
        return TRIPI_AUDIO_ERR_OOM;
    }

    for (uint32_t t = 0u; t < T; t++) {
        uint32_t id  = (input_ids[t] >= 0 && (uint32_t)input_ids[t] < c->n_token) ? (uint32_t)input_ids[t] : 0u;
        uint32_t pos = (t < c->plbert_max_pos) ? t : (c->plbert_max_pos - 1u);
        const float *we = k->bert_word_emb + (size_t)id * PE;
        const float *pe = k->bert_pos_emb  + (size_t)pos * PE;
        const float *te = k->bert_type_emb; /* token_type_id == 0 */
        float *dst = emb + (size_t)t * PE;
        for (uint32_t d = 0u; d < PE; d++) dst[d] = we[d] + pe[d] + te[d];
    }
    kk_layer_norm_rows_par(k->executor, emb, k->bert_emb_ln_w, k->bert_emb_ln_b, emb, T, PE, 1e-12f);
    kk_linear_ex(k->executor, k->bert_map_in.w, k->bert_map_in.b, emb, T, PE, PH, x, KK_EPI_NONE, use_bf16);
    free(emb);

    const bool use_par = (k->executor && kk_executor_linked() &&
                          tripi_executor_get_active_threads(k->executor) > 1);

    /* ALBERT shared layer repeated plbert_num_layers times (post-norm) */
    for (uint32_t li = 0u; li < c->plbert_num_layers; li++) {
        kk_linear_ex(k->executor, k->bert_q.w, k->bert_q.b, x, T, PH, PH, Q, KK_EPI_NONE, use_bf16);
        kk_linear_ex(k->executor, k->bert_k.w, k->bert_k.b, x, T, PH, PH, K, KK_EPI_NONE, use_bf16);
        kk_linear_ex(k->executor, k->bert_v.w, k->bert_v.b, x, T, PH, PH, V, KK_EPI_NONE, use_bf16);

        /* Pack K and V head-major [NH, T, hd] for contiguous cacheline dots */
        for (uint32_t t = 0u; t < T; t++) {
            const float *kt = K + (size_t)t * PH;
            const float *vt = V + (size_t)t * PH;
            for (uint32_t h = 0u; h < NH; h++) {
                memcpy(Kp + ((size_t)h * T + t) * hd, kt + (size_t)h * hd, (size_t)hd * sizeof(float));
                memcpy(Vp + ((size_t)h * T + t) * hd, vt + (size_t)h * hd, (size_t)hd * sizeof(float));
            }
        }

        KkPlbertAttnTask atask = { Q, Kp, Vp, O, sc, T, PH, NH, k->executor };
        if (use_par && NH > 1u && (uint64_t)T * (uint64_t)T * (uint64_t)PH >= 65536ULL) {
            tripi_executor_dispatch(k->executor, kk_plbert_attn_worker, &atask);
        } else {
            kk_plbert_attn_worker(0, 1, &atask);
        }

        /* Fused residual add in attention dense projection + parallel LayerNorm */
        kk_linear_ex(k->executor, k->bert_dense.w, k->bert_dense.b, O, T, PH, PH, x, KK_EPI_ADD, use_bf16);
        kk_layer_norm_rows_par(k->executor, x, k->bert_attn_ln_w, k->bert_attn_ln_b, x, T, PH, 1e-12f);

        /* Fused GELU_new in FFN + fused residual add in FFN output + parallel LayerNorm */
        kk_linear_ex(k->executor, k->bert_ffn.w, k->bert_ffn.b, x, T, PH, PI, ffn, KK_EPI_GELU_NEW, use_bf16);
        kk_linear_ex(k->executor, k->bert_ffn_out.w, k->bert_ffn_out.b, ffn, T, PI, PH, x, KK_EPI_ADD, use_bf16);
        kk_layer_norm_rows_par(k->executor, x, k->bert_full_ln_w, k->bert_full_ln_b, x, T, PH, 1e-12f);
    }

    free(Q); free(K); free(V); free(Kp); free(Vp); free(O); free(ffn); free(sc);
    *out_bert = x;
    return TRIPI_AUDIO_OK;
}

static TriPiAudioError kk_run_acoustic_stage(const TriPiKokoro *k,
                                             const int32_t *phoneme_ids,
                                             size_t n_phonemes,
                                             const float *ref_s, /* [2*style_dim] */
                                             float speed,
                                             const TriPiAudioCancelToken *cancel,
                                             KkAcousticOut *out,
                                             char *err,
                                             size_t err_cap) {
    memset(out, 0, sizeof(*out));
    if (tripi_audio_cancel_is_set(cancel)) return TRIPI_AUDIO_ERR_CANCELLED;

    const TriPiKokoroConfig *c = &k->cfg;
    const uint32_t H  = c->hidden_dim;
    const uint32_t S  = c->style_dim;
    const uint32_t HS = H + S;
    const uint32_t T  = (uint32_t)n_phonemes + 2u;
    const float *s_pros = ref_s + S;

    int32_t *ids = (int32_t *)calloc(T, sizeof(int32_t));
    if (!ids) return TRIPI_AUDIO_ERR_OOM;
    ids[0] = 0;
    for (size_t i = 0; i < n_phonemes; i++) ids[i + 1u] = phoneme_ids[i];
    ids[T - 1u] = 0;

    /* 1. PLBERT -> bert_encoder */
    float *bert_out = NULL;
    TriPiAudioError rc = kk_run_plbert(k, ids, T, &bert_out);
    if (rc != TRIPI_AUDIO_OK) { free(ids); return rc; }

    float *d_en = (float *)kk_aligned_alloc((size_t)T * H * sizeof(float));
    float *d    = (float *)kk_aligned_alloc((size_t)T * HS * sizeof(float));
    float *h_t  = (float *)kk_aligned_alloc((size_t)T * H * sizeof(float));
    float *gb   = (float *)malloc((size_t)(2u * H) * sizeof(float));
    if (!d_en || !d || !h_t || !gb) {
        free(ids); free(bert_out); free(d_en); free(d); free(h_t); free(gb);
        return TRIPI_AUDIO_ERR_OOM;
    }
    kk_linear(k->executor, k->bert_encoder.w, k->bert_encoder.b, bert_out, T, c->plbert_hidden_size, H, d_en);
    free(bert_out);

    /* 2. DurationEncoder: concat [d_en, s_pros] -> n_layer x (BiLSTM -> AdaLayerNorm -> concat s_pros) */
    for (uint32_t t = 0; t < T; t++) {
        memcpy(d + (size_t)t * HS,     d_en + (size_t)t * H, H * sizeof(float));
        memcpy(d + (size_t)t * HS + H, s_pros,               S * sizeof(float));
    }
    free(d_en);

    for (uint32_t i = 0; i < c->n_layer; i++) {
        if (kk_run_bilstm(k->executor, &k->dur_lstms[i], d, T, h_t) != 0) {
            free(ids); free(d); free(h_t); free(gb); return TRIPI_AUDIO_ERR_OOM;
        }
        /* AdaLayerNorm: LayerNorm over H, then (1 + gamma)*x + beta */
        kk_layer_norm_rows_par(k->executor, h_t, NULL, NULL, h_t, T, H, 1e-5f);
        kk_linear(NULL, k->dur_adaln_fc[i].w, k->dur_adaln_fc[i].b, s_pros, 1u, S, 2u * H, gb);
        for (uint32_t t = 0; t < T; t++) {
            float *ht = h_t + (size_t)t * H;
            float *dt = d   + (size_t)t * HS;
            for (uint32_t j = 0; j < H; j++) dt[j] = (1.0f + gb[j]) * ht[j] + gb[H + j];
            memcpy(dt + H, s_pros, S * sizeof(float));
        }
    }
    free(gb);

    /* 3. Duration prediction: predictor.lstm(d) -> duration_proj */
    if (kk_run_bilstm(k->executor, &k->pred_lstm, d, T, h_t) != 0) {
        free(ids); free(d); free(h_t); return TRIPI_AUDIO_ERR_OOM;
    }
    float *dur_logits = (float *)kk_aligned_alloc((size_t)T * c->max_dur * sizeof(float));
    uint32_t *pred_dur = (uint32_t *)calloc(T, sizeof(uint32_t));
    if (!dur_logits || !pred_dur) {
        free(ids); free(d); free(h_t); free(dur_logits); free(pred_dur);
        return TRIPI_AUDIO_ERR_OOM;
    }
    kk_linear(k->executor, k->dur_proj.w, k->dur_proj.b, h_t, T, H, c->max_dur, dur_logits);
    free(h_t);

    uint64_t total_L = 0u;
    for (uint32_t t = 0; t < T; t++) {
        double sum = 0.0;
        const float *row = dur_logits + (size_t)t * c->max_dur;
        for (uint32_t j = 0; j < c->max_dur; j++) sum += (double)kk_sigmoid(row[j]);
        double scaled = sum / (double)speed;
        long r = lrint(scaled);
        if (r < 1L) r = 1L;
        if (r > (long)c->max_dur) r = (long)c->max_dur;
        pred_dur[t] = (uint32_t)r;
        total_L += (uint64_t)pred_dur[t];
    }
    free(dur_logits);

    if (total_L == 0u || total_L > KK_MAX_ALIGNED_FRAMES) {
        free(ids); free(d); free(pred_dur);
        set_err(err, err_cap, "kokoro predicted aligned frames %llu out of bounds",
                (unsigned long long)total_L);
        return TRIPI_AUDIO_ERR_DURATION_LIMIT;
    }
    uint32_t L = (uint32_t)total_L;

    /* 4. Expand d [T, HS] -> en [L, HS] via predicted durations */
    float *en = (float *)kk_aligned_alloc((size_t)L * HS * sizeof(float));
    if (!en) { free(ids); free(d); free(pred_dur); return TRIPI_AUDIO_ERR_OOM; }
    uint32_t cur = 0u;
    for (uint32_t t = 0; t < T; t++) {
        const float *src = d + (size_t)t * HS;
        for (uint32_t rep = 0; rep < pred_dur[t]; rep++) {
            memcpy(en + (size_t)(cur++) * HS, src, HS * sizeof(float));
        }
    }
    free(d);

    /* 5. F0Ntrain: predictor.shared(en) -> F0[0..2]+F0_proj, N[0..2]+N_proj */
    float *sh_tm = (float *)kk_aligned_alloc((size_t)L * H * sizeof(float));
    float *sh_cm = (float *)kk_aligned_alloc((size_t)H * L * sizeof(float));
    if (!sh_tm || !sh_cm) {
        free(ids); free(pred_dur); free(en); free(sh_tm); free(sh_cm);
        return TRIPI_AUDIO_ERR_OOM;
    }
    if (kk_run_bilstm(k->executor, &k->pred_shared, en, L, sh_tm) != 0) {
        free(ids); free(pred_dur); free(en); free(sh_tm); free(sh_cm);
        return TRIPI_AUDIO_ERR_OOM;
    }
    free(en);
    /* Transpose [L, H] -> channel-major [H, L] */
    for (uint32_t c_i = 0; c_i < H; c_i++) {
        for (uint32_t l_i = 0; l_i < L; l_i++) {
            sh_cm[(size_t)c_i * L + l_i] = sh_tm[(size_t)l_i * H + c_i];
        }
    }
    free(sh_tm);

    float *f0_0 = NULL, *f0_1 = NULL, *f0_2 = NULL;
    float *n_0  = NULL, *n_1  = NULL, *n_2  = NULL;
    uint32_t t0 = 0, t1 = 0, t2 = 0;
    if (kk_run_adain_resblk1d(k->executor, &k->pred_f0[0], sh_cm, s_pros, L,  &f0_0, &t0) != 0 ||
        kk_run_adain_resblk1d(k->executor, &k->pred_f0[1], f0_0,  s_pros, t0, &f0_1, &t1) != 0 ||
        kk_run_adain_resblk1d(k->executor, &k->pred_f0[2], f0_1,  s_pros, t1, &f0_2, &t2) != 0) {
        free(f0_0); free(f0_1); free(f0_2); free(sh_cm); free(ids); free(pred_dur);
        return TRIPI_AUDIO_ERR_OOM;
    }
    free(f0_0); free(f0_1);
    float *f0_pred = (float *)kk_aligned_alloc((size_t)t2 * sizeof(float));
    if (!f0_pred) { free(f0_2); free(sh_cm); free(ids); free(pred_dur); return TRIPI_AUDIO_ERR_OOM; }
    kk_conv1d(k->executor, f0_2, H / 2u, t2, k->pred_f0_proj.w, k->pred_f0_proj.b, 1u, 1u, 1u, 0u, 1u, f0_pred, t2);
    free(f0_2);

    if (kk_run_adain_resblk1d(k->executor, &k->pred_n[0], sh_cm, s_pros, L,  &n_0, &t0) != 0 ||
        kk_run_adain_resblk1d(k->executor, &k->pred_n[1], n_0,   s_pros, t0, &n_1, &t1) != 0 ||
        kk_run_adain_resblk1d(k->executor, &k->pred_n[2], n_1,   s_pros, t1, &n_2, &t2) != 0) {
        free(n_0); free(n_1); free(n_2); free(f0_pred); free(sh_cm); free(ids); free(pred_dur);
        return TRIPI_AUDIO_ERR_OOM;
    }
    free(n_0); free(n_1); free(sh_cm);
    float *n_pred = (float *)kk_aligned_alloc((size_t)t2 * sizeof(float));
    if (!n_pred) { free(n_2); free(f0_pred); free(ids); free(pred_dur); return TRIPI_AUDIO_ERR_OOM; }
    kk_conv1d(k->executor, n_2, H / 2u, t2, k->pred_n_proj.w, k->pred_n_proj.b, 1u, 1u, 1u, 0u, 1u, n_pred, t2);
    free(n_2);

    /* 6. TextEncoder: embedding -> 3x(Conv1d + LayerNorm + LeakyReLU(0.2)) -> BiLSTM -> align */
    float *te_a  = (float *)kk_aligned_alloc((size_t)H * T * sizeof(float));
    float *te_b  = (float *)kk_aligned_alloc((size_t)H * T * sizeof(float));
    float *te_tm = (float *)kk_aligned_alloc((size_t)T * H * sizeof(float));
    float *te_o  = (float *)kk_aligned_alloc((size_t)T * H * sizeof(float));
    float *asr   = (float *)kk_aligned_alloc((size_t)H * L * sizeof(float));
    if (!te_a || !te_b || !te_tm || !te_o || !asr) {
        free(te_a); free(te_b); free(te_tm); free(te_o); free(asr);
        free(f0_pred); free(n_pred); free(ids); free(pred_dur);
        return TRIPI_AUDIO_ERR_OOM;
    }

    for (uint32_t t = 0; t < T; t++) {
        uint32_t id = (ids[t] >= 0 && (uint32_t)ids[t] < c->n_token) ? (uint32_t)ids[t] : 0u;
        const float *e = k->te_emb + (size_t)id * H;
        for (uint32_t ch = 0; ch < H; ch++) te_a[(size_t)ch * T + t] = e[ch];
    }
    free(ids);

    for (uint32_t i = 0; i < c->n_layer; i++) {
        uint32_t ks = k->te_cnn[i].k;
        uint32_t pd = (ks - 1u) / 2u;
        kk_conv1d(k->executor, te_a, H, T, k->te_cnn[i].w, k->te_cnn[i].b, H, ks, 1u, pd, 1u, te_b, T);
        kk_layer_norm_cm_par(k->executor, te_b, k->te_ln_gamma[i], k->te_ln_beta[i], H, T, 1e-5f);
        memcpy(te_a, te_b, (size_t)H * T * sizeof(float));
        kk_elem_par(k->executor, te_a, NULL, (size_t)H * T, 0.2f, 0);
    }
    free(te_b);

    /* Transpose [H, T] -> [T, H] for BiLSTM */
    for (uint32_t t = 0; t < T; t++) {
        for (uint32_t ch = 0; ch < H; ch++) te_tm[(size_t)t * H + ch] = te_a[(size_t)ch * T + t];
    }
    free(te_a);

    if (kk_run_bilstm(k->executor, &k->te_lstm, te_tm, T, te_o) != 0) {
        free(te_tm); free(te_o); free(asr); free(f0_pred); free(n_pred); free(pred_dur);
        return TRIPI_AUDIO_ERR_OOM;
    }
    free(te_tm);

    /* Repeat-align te_o [T, H] -> channel-major asr [H, L] */
    cur = 0u;
    for (uint32_t t = 0; t < T; t++) {
        const float *row = te_o + (size_t)t * H;
        for (uint32_t rep = 0; rep < pred_dur[t]; rep++) {
            for (uint32_t ch = 0; ch < H; ch++) asr[(size_t)ch * L + cur] = row[ch];
            cur++;
        }
    }
    free(te_o);
    free(pred_dur);

    out->asr     = asr;
    out->f0_pred = f0_pred;
    out->n_pred  = n_pred;
    out->L       = L;
    return TRIPI_AUDIO_OK;
}

static TriPiAudioError kk_run_decoder_vocoder(const TriPiKokoro *k,
                                              const float *asr,     /* [H, L] */
                                              const float *f0_pred, /* [2*L] */
                                              const float *n_pred,  /* [2*L] */
                                              uint32_t L,
                                              const float *s_ac,    /* [style_dim] */
                                              uint64_t seed,
                                              const TriPiAudioCancelToken *cancel,
                                              float **out_pcm,
                                              size_t *out_n_samples,
                                              char *err,
                                              size_t err_cap) {
    if (tripi_audio_cancel_is_set(cancel)) return TRIPI_AUDIO_ERR_CANCELLED;
    const TriPiKokoroConfig *c = &k->cfg;
    const uint32_t H   = c->hidden_dim;
    const uint32_t EC  = c->decode_encode_channels;
    const uint32_t AC  = c->asr_res_channels;
    const uint32_t L2  = L * 2u;

    /* 1. F0_conv, N_conv ([1, 2*L] -> [1, L]), asr_res ([H, L] -> [AC, L]) */
    float *f0_ds   = (float *)kk_aligned_alloc((size_t)L * sizeof(float));
    float *n_ds    = (float *)kk_aligned_alloc((size_t)L * sizeof(float));
    float *asr_res = (float *)kk_aligned_alloc((size_t)AC * L * sizeof(float));
    float *enc_in  = (float *)kk_aligned_alloc((size_t)(H + 2u) * L * sizeof(float));
    if (!f0_ds || !n_ds || !asr_res || !enc_in) {
        free(f0_ds); free(n_ds); free(asr_res); free(enc_in);
        return TRIPI_AUDIO_ERR_OOM;
    }

    kk_conv1d(k->executor, f0_pred, 1u, L2, k->dec_f0_conv.w, k->dec_f0_conv.b, 1u, 3u, 2u, 1u, 1u, f0_ds, L);
    kk_conv1d(k->executor, n_pred,  1u, L2, k->dec_n_conv.w,  k->dec_n_conv.b,  1u, 3u, 2u, 1u, 1u, n_ds,  L);
    kk_conv1d(k->executor, asr,     H,  L,  k->dec_asr_res.w, k->dec_asr_res.b, AC, 1u, 1u, 0u, 1u, asr_res, L);

    memcpy(enc_in,                          asr,   (size_t)H * L * sizeof(float));
    memcpy(enc_in + (size_t)H * L,          f0_ds, (size_t)L * sizeof(float));
    memcpy(enc_in + (size_t)(H + 1u) * L,   n_ds,  (size_t)L * sizeof(float));

    /* 2. Decoder encode + 4 decode AdainResBlk1d blocks (heavy vocoder -> BF16 when enabled) */
    const bool use_bf16  = kk_env_bf16_enabled();
    float *x = NULL;
    uint32_t cur_T = 0u;
    if (kk_run_adain_resblk1d_ex(k->executor, &k->dec_encode, enc_in, s_ac, L, &x, &cur_T, use_bf16) != 0) {
        free(f0_ds); free(n_ds); free(asr_res); free(enc_in); return TRIPI_AUDIO_ERR_OOM;
    }
    free(enc_in);

    float *cat_buf = (float *)kk_aligned_alloc((size_t)(EC + AC + 2u) * L * sizeof(float));
    if (!cat_buf) { free(f0_ds); free(n_ds); free(asr_res); free(x); return TRIPI_AUDIO_ERR_OOM; }

    for (int bi = 0; bi < 4; bi++) {
        if (tripi_audio_cancel_is_set(cancel)) {
            free(cat_buf); free(f0_ds); free(n_ds); free(asr_res); free(x);
            return TRIPI_AUDIO_ERR_CANCELLED;
        }
        /* All 4 decode blocks concatenate [x(EC), asr_res(AC), f0_ds(1), n_ds(1)] before block.
         * Block 3 sets upsample=True, producing [upsample_initial_channel, 2*L]. */
        memcpy(cat_buf,                                 x,       (size_t)EC * L * sizeof(float));
        memcpy(cat_buf + (size_t)EC * L,                asr_res, (size_t)AC * L * sizeof(float));
        memcpy(cat_buf + (size_t)(EC + AC) * L,         f0_ds,   (size_t)L * sizeof(float));
        memcpy(cat_buf + (size_t)(EC + AC + 1u) * L,    n_ds,    (size_t)L * sizeof(float));
        free(x);
        x = NULL;
        if (kk_run_adain_resblk1d_ex(k->executor, &k->dec_decode[bi], cat_buf, s_ac, L, &x, &cur_T, use_bf16) != 0) {
            free(cat_buf); free(f0_ds); free(n_ds); free(asr_res);
            return TRIPI_AUDIO_ERR_OOM;
        }
    }
    free(cat_buf); free(f0_ds); free(n_ds); free(asr_res);

    /* 3. Generator: SourceModuleHnNSF -> STFT -> upsamples + noise + resblocks -> conv_post -> iSTFT */
    const bool exact_sin = kk_env_exact_sin();

    uint32_t up_prod = 1u;
    for (uint32_t i = 0u; i < c->n_upsamples; i++) up_prod *= c->upsample_rates[i];
    uint32_t upsample_scale = up_prod * c->gen_istft_hop_size;
    size_t n_src_samples = (size_t)L2 * upsample_scale;
    uint32_t n_harm = c->harmonic_num + 1u;

    uint64_t rng = seed ? seed : 1337ULL;
    float *har_source = (float *)kk_aligned_alloc(n_src_samples * sizeof(float));
    float *rad_low    = (float *)malloc((size_t)L2 * sizeof(float));
    float *phase_hi   = (float *)malloc(n_src_samples * sizeof(float));
    if (!har_source || !rad_low || !phase_hi) {
        free(har_source); free(rad_low); free(phase_hi); free(x);
        return TRIPI_AUDIO_ERR_OOM;
    }

    const float lin_b = k->gen_source_linear.b ? k->gen_source_linear.b[0] : 0.0f;
    for (size_t t = 0u; t < n_src_samples; t++) har_source[t] = lin_b;

    /* Accumulate l_linear(sine_waves) one harmonic at a time with direct rad_low construction
     * (eliminates 0.73 MiB rad_hi expand + immediate downsample while preserving exact RNG!). */
    for (uint32_t h = 0u; h < n_harm; h++) {
        float w_h = k->gen_source_linear.w[h];
        float mult = (float)(h + 1u) / (float)c->sample_rate;
        for (uint32_t t = 0u; t < L2; t++) {
            float rv = fmodf(f0_pred[t] * mult, 1.0f);
            if (rv < 0.0f) rv += 1.0f;
            rad_low[t] = rv;
        }
        if (h > 0u) {
            float r0 = kk_rand_uniform(&rng);
            /* Exact match to linear interp sampling center of block 0:
             * p = 0.5*(S-1): S>=3 samples indices >=1 (untouched); S==2 blends 0.5*r0; S==1 adds r0. */
            if (upsample_scale == 1u)      rad_low[0] += r0;
            else if (upsample_scale == 2u) rad_low[0] += 0.5f * r0;
        }
        double csum = 0.0;
        for (uint32_t t = 0u; t < L2; t++) {
            csum += (double)rad_low[t];
            rad_low[t] = (float)(csum * 2.0 * KK_PI * (double)upsample_scale);
        }
        kk_linear_interp_1d(rad_low, L2, phase_hi, n_src_samples);

        for (uint32_t t = 0u; t < L2; t++) {
            float uv = (f0_pred[t] > 10.0f) ? 1.0f : 0.0f;
            float noise_amp = uv * 0.003f + (1.0f - uv) * (0.1f / 3.0f);
            float sw_scale = 0.1f * uv;
            size_t base = (size_t)t * upsample_scale;
            for (uint32_t s_i = 0u; s_i < upsample_scale; s_i++) {
                float sw = sinf(phase_hi[base + s_i]) * sw_scale +
                           noise_amp * kk_rand_normal(&rng);
                har_source[base + s_i] += w_h * sw;
            }
        }
    }
    free(rad_low); free(phase_hi);
    {
        size_t t = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
        for (; t + 4u <= n_src_samples; t += 4u) {
            vst1q_f32(har_source + t, kk_tanh_f32x4(vld1q_f32(har_source + t)));
        }
#endif
        for (; t < n_src_samples; t++) har_source[t] = tanhf(har_source[t]);
    }

    float *har = NULL;
    uint32_t har_frames = 0u;
    if (kk_stft_mag_phase_par(k, har_source, n_src_samples, c->gen_istft_n_fft, c->gen_istft_hop_size,
                              &har, &har_frames) != 0) {
        free(har_source); free(x);
        return TRIPI_AUDIO_ERR_OOM;
    }
    free(har_source);

    uint32_t cur_ch = c->upsample_initial_channel;
    for (uint32_t i = 0u; i < c->n_upsamples; i++) {
        if (tripi_audio_cancel_is_set(cancel)) {
            free(har); free(x); return TRIPI_AUDIO_ERR_CANCELLED;
        }
        kk_elem_par(k->executor, x, NULL, (size_t)cur_ch * cur_T, 0.1f, 0);

        uint32_t u = c->upsample_rates[i];
        uint32_t ks = c->upsample_kernels[i];
        uint32_t pad = (ks - u) / 2u;
        uint32_t next_ch = cur_ch / 2u;
        uint32_t up_T = (cur_T - 1u) * u - 2u * pad + ks;
        bool is_last = (i + 1u == c->n_upsamples);
        uint32_t stage_T = is_last ? (up_T + 1u) : up_T; /* ReflectionPad1d((1, 0)) on last stage */

        /* Noise conv + noise resblock on har [n_fft+2, har_frames] */
        uint32_t nc_stride = 1u;
        uint32_t nc_pad = 0u;
        if (!is_last) {
            nc_stride = 1u;
            for (uint32_t r = i + 1u; r < c->n_upsamples; r++) nc_stride *= c->upsample_rates[r];
            nc_pad = (nc_stride + 1u) / 2u;
        }
        uint32_t nc_T = kk_conv1d_out_len(har_frames, k->gen_noise_convs[i].k, nc_stride, nc_pad, 1u);
        uint32_t max_stage_T = stage_T > nc_T ? stage_T : nc_T;

        /* Pre-allocate ONE reusable (xt, x2) scratch pair for BOTH noise_res AND all resblocks! */
        float *rb_xt   = (float *)kk_aligned_alloc((size_t)next_ch * max_stage_T * sizeof(float));
        float *rb_x2   = (float *)kk_aligned_alloc((size_t)next_ch * max_stage_T * sizeof(float));
        float *x_src   = (float *)kk_aligned_alloc((size_t)next_ch * nc_T * sizeof(float));
        float *x_up    = (float *)kk_aligned_alloc((size_t)next_ch * stage_T * sizeof(float));
        if (!rb_xt || !rb_x2 || !x_src || !x_up) {
            free(rb_xt); free(rb_x2); free(x_src); free(x_up); free(har); free(x);
            return TRIPI_AUDIO_ERR_OOM;
        }

        /* Reuse rb_x2 transiently as x_src_0 (size <= max_stage_T), then run noise_res into x_src! */
        kk_conv1d_ex(k->executor, har, c->gen_istft_n_fft + 2u, har_frames,
                     k->gen_noise_convs[i].w, k->gen_noise_convs[i].b, next_ch,
                     k->gen_noise_convs[i].k, nc_stride, nc_pad, 1u, rb_x2, nc_T,
                     KK_CONV_EPI_NONE, false);
        /* Note: noise_res reads x_in (rb_x2) into y_out (x_src) once at start, then overwrites rb_x2 safely! */
        if (kk_run_resblock1_ws(k->executor, &k->gen_noise_res[i], rb_x2, s_ac, nc_T, x_src,
                                rb_xt, rb_x2, use_bf16, exact_sin) != 0) {
            free(rb_xt); free(rb_x2); free(x_src); free(x_up); free(har); free(x);
            return TRIPI_AUDIO_ERR_OOM;
        }

        /* Polyphase vectorized ConvTranspose1d writing DIRECTLY into final reflected-pad layout
         * (eliminates 18.7 MiB tmp_up allocation + 18.7 MiB reflect copy on last stage!). */
        kk_conv_transpose1d_ex(k->executor, x, cur_ch, cur_T, k->gen_ups[i].w, k->gen_ups[i].b,
                               next_ch, ks, u, pad, 1u, x_up, up_T, stage_T,
                               is_last ? 1u : 0u, is_last);
        free(x);

        /* Add x_source (clamped safely to min(stage_T, nc_T)) */
        uint32_t add_T = stage_T < nc_T ? stage_T : nc_T;
        if (add_T == stage_T && add_T == nc_T) {
            kk_elem_par(k->executor, x_up, x_src, (size_t)next_ch * stage_T, 0.0f, 1);
        } else {
            for (uint32_t ch = 0u; ch < next_ch; ch++) {
                float *dst_c = x_up + (size_t)ch * stage_T;
                const float *src_c = x_src + (size_t)ch * nc_T;
                for (uint32_t t = 0u; t < add_T; t++) dst_c[t] += src_c[t];
            }
        }
        free(x_src);

        /* Average across num_kernels AdaINResBlock1 branches using reusable (rb_xt, rb_x2).
         * Branch j==0 writes directly into xs_sum; branches j>=1 write into rb_out and accumulate! */
        const size_t stage_n = (size_t)next_ch * stage_T;
        float *xs_sum = (float *)kk_aligned_alloc(stage_n * sizeof(float));
        float *rb_out = (c->n_resblock_kernels > 1u)
                            ? (float *)kk_aligned_alloc(stage_n * sizeof(float))
                            : NULL;
        if (!xs_sum || (c->n_resblock_kernels > 1u && !rb_out)) {
            free(xs_sum); free(rb_out); free(rb_xt); free(rb_x2); free(x_up); free(har);
            return TRIPI_AUDIO_ERR_OOM;
        }
        for (uint32_t j = 0u; j < c->n_resblock_kernels; j++) {
            uint32_t ridx = i * c->n_resblock_kernels + j;
            float *dst_buf = (j == 0u) ? xs_sum : rb_out;
            if (kk_run_resblock1_ws(k->executor, &k->gen_resblocks[ridx], x_up, s_ac, stage_T,
                                    dst_buf, rb_xt, rb_x2, use_bf16, exact_sin) != 0) {
                free(xs_sum); free(rb_out); free(rb_xt); free(rb_x2); free(x_up); free(har);
                return TRIPI_AUDIO_ERR_OOM;
            }
            if (j > 0u) {
                kk_elem_par(k->executor, xs_sum, rb_out, stage_n, 0.0f, 1);
            }
        }
        free(rb_out);
        free(rb_xt);
        free(rb_x2);
        free(x_up);
        if (c->n_resblock_kernels > 1u) {
            kk_elem_par(k->executor, xs_sum, NULL, stage_n, 1.0f / (float)c->n_resblock_kernels, 2);
        }

        x      = xs_sum;
        cur_ch = next_ch;
        cur_T  = stage_T;
    }
    free(har);

    /* Final LeakyReLU(0.01) -> conv_post (exact FP32) -> exp(spec), sin(phase) -> parallel iSTFT */
    kk_elem_par(k->executor, x, NULL, (size_t)cur_ch * cur_T, 0.01f, 0);
    uint32_t post_ch = c->gen_istft_n_fft + 2u;
    uint32_t n_bins  = c->gen_istft_n_fft / 2u + 1u;
    float *post = (float *)kk_aligned_alloc((size_t)post_ch * cur_T * sizeof(float));
    if (!post) { free(x); return TRIPI_AUDIO_ERR_OOM; }
    uint32_t post_pad = (k->gen_conv_post.k - 1u) / 2u;
    kk_conv1d_ex(k->executor, x, cur_ch, cur_T, k->gen_conv_post.w, k->gen_conv_post.b,
                 post_ch, k->gen_conv_post.k, 1u, post_pad, 1u, post, cur_T,
                 KK_CONV_EPI_NONE, false);
    free(x);

    const size_t spec_n = (size_t)n_bins * cur_T;
    {
        size_t z = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
        float32x4_t vhi = vdupq_n_f32(20.0f), vlo = vdupq_n_f32(-20.0f);
        for (; z + 4u <= spec_n; z += 4u) {
            float32x4_t v = vmaxq_f32(vlo, vminq_f32(vhi, vld1q_f32(post + z)));
            vst1q_f32(post + z, kk_fast_exp_f32x4(v));
        }
#endif
        for (; z < spec_n; z++) {
            float v = post[z];
            if (v > 20.0f) v = 20.0f;
            if (v < -20.0f) v = -20.0f;
            post[z] = expf(v);
        }
        size_t ph_end = spec_n * 2u;
        z = spec_n;
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (!exact_sin) {
            for (; z + 4u <= ph_end; z += 4u) {
                vst1q_f32(post + z, kk_fast_sin_f32x4(vld1q_f32(post + z)));
            }
        }
#endif
        for (; z < ph_end; z++) post[z] = sinf(post[z]);
    }

    int irc = kk_istft_reconstruct_par(k, post, post + spec_n,
                                       cur_T, c->gen_istft_n_fft, c->gen_istft_hop_size,
                                       out_pcm, out_n_samples);
    free(post);
    if (irc != 0) {
        set_err(err, err_cap, "kokoro iSTFT reconstruction failed");
        return TRIPI_AUDIO_ERR_BACKEND_FAILED;
    }
    return TRIPI_AUDIO_OK;
}

/* Resolve single or comma-blended voice style vector for `n_phonemes` tokens */
static TriPiAudioError kk_resolve_voice_style(const TriPiKokoro *k,
                                              const char *voice_spec,
                                              size_t n_phonemes,
                                              float *out_ref_s, /* [2*style_dim] */
                                              char *err,
                                              size_t err_cap) {
    if (k->n_voices == 0u) {
        set_err(err, err_cap, "no voices loaded in Kokoro model");
        return TRIPI_AUDIO_ERR_UNKNOWN_VOICE;
    }
    uint32_t vdim = 0u;
    if (k->cfg.style_dim == 0u || __builtin_mul_overflow(k->cfg.style_dim, 2u, &vdim) || vdim == 0u) {
        set_err(err, err_cap, "invalid Kokoro style_dim %u", k->cfg.style_dim);
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    memset(out_ref_s, 0, (size_t)vdim * sizeof(float));

    const char *spec = (voice_spec && voice_spec[0]) ? voice_spec : k->voices[0].voice_id;
    size_t count = 0u;
    const char *p = spec;
    while (*p != '\0') {
        while (*p == ' ' || *p == ',') p++;
        if (!*p) break;
        const char *st = p;
        while (*p && *p != ',') p++;
        const char *en = p;
        while (en > st && en[-1] == ' ') en--;
        size_t len = (size_t)(en - st);
        if (len == 0u || len >= TRIPI_AUDIO_VOICE_ID_MAX) {
            set_err(err, err_cap, "invalid voice name in '%s'", spec);
            return TRIPI_AUDIO_ERR_UNKNOWN_VOICE;
        }
        char name[TRIPI_AUDIO_VOICE_ID_MAX];
        memcpy(name, st, len);
        name[len] = '\0';

        const KkVoicePack *vp = NULL;
        for (size_t i = 0; i < k->n_voices; i++) {
            if (strcmp(k->voices[i].voice_id, name) == 0) { vp = &k->voices[i]; break; }
        }
        if (!vp) {
            set_err(err, err_cap, "unknown Kokoro voice '%s'", name);
            return TRIPI_AUDIO_ERR_UNKNOWN_VOICE;
        }
        size_t slot = (n_phonemes > 0u) ? (n_phonemes - 1u) : 0u;
        if (slot >= vp->n_slots) slot = vp->n_slots - 1u;
        const float *vec = vp->data + slot * vdim;
        for (uint32_t d = 0; d < vdim; d++) out_ref_s[d] += vec[d];
        count++;
    }
    if (count == 0u) {
        set_err(err, err_cap, "empty voice specification");
        return TRIPI_AUDIO_ERR_UNKNOWN_VOICE;
    }
    if (count > 1u) {
        float inv = 1.0f / (float)count;
        for (uint32_t d = 0; d < vdim; d++) out_ref_s[d] *= inv;
    }
    return TRIPI_AUDIO_OK;
}

/* ============================================================================
 * Sentence-Chunked Streaming & Full Synthesis API
 * ============================================================================ */

static size_t kk_find_sentence_split(const char *s, size_t len, size_t max_chars) {
    if (len <= max_chars) return len;
    /* Waterfall: sentence-end punctuation, then clause punctuation, then space */
    for (size_t i = max_chars; i > max_chars / 3u; i--) {
        char c = s[i - 1u];
        if ((c == '.' || c == '!' || c == '?' || c == '\n') && (i == len || s[i] == ' ' || s[i] == '\n')) {
            return i;
        }
    }
    for (size_t i = max_chars; i > max_chars / 3u; i--) {
        char c = s[i - 1u];
        if ((c == ';' || c == ':' || c == ',') && (i == len || s[i] == ' ')) {
            return i;
        }
    }
    for (size_t i = max_chars; i > 0u; i--) {
        if (s[i - 1u] == ' ') return i;
    }
    /* Hard split fallback: backtrack over UTF-8 continuation bytes so multi-byte
     * code points (e.g. raw IPA symbols) are never bisected, while guaranteeing
     * forward progress. */
    size_t cut = max_chars;
    while (cut > 0u && (((unsigned char)s[cut] & 0xC0u) == 0x80u)) {
        cut--;
    }
    if (cut == 0u) {
        cut = 1u;
        while (cut < len && (((unsigned char)s[cut] & 0xC0u) == 0x80u)) {
            cut++;
        }
    }
    return cut;
}

#define KK_PHONEME_BRK_SPACE_FLAG 0x80u
#define KK_PHONEME_BRK_PRIO_MASK  0x0Fu

static TriPiAudioError kk_ipa_tokenize_all(const TriPiKokoro *k_opt,
                                           const char *ipa_utf8,
                                           int32_t **out_ids,
                                           uint8_t **out_brk,
                                           size_t *out_n) {
    *out_ids = NULL;
    *out_brk = NULL;
    *out_n   = 0u;
    if (!ipa_utf8) return TRIPI_AUDIO_ERR_INVALID_ARG;

    size_t len = strlen(ipa_utf8);
    if (len == 0u) return TRIPI_AUDIO_OK;

    size_t cap = len < 64u ? 64u : (len + 1u);
    int32_t *ids = (int32_t *)malloc(cap * sizeof(int32_t));
    uint8_t *brk = (uint8_t *)malloc(cap * sizeof(uint8_t));
    if (!ids || !brk) {
        free(ids);
        free(brk);
        return TRIPI_AUDIO_ERR_OOM;
    }

    size_t pos = 0u;
    size_t n   = 0u;
    while (pos < len) {
        uint32_t cp = 0u;
        size_t adv = kk_utf8_decode_one(ipa_utf8, len, pos, &cp);
        int32_t tid = kk_lookup_vocab_cp(k_opt, cp);
        uint8_t prio = 0u;
        if (cp == '.' || cp == '!' || cp == '?' || cp == '\n') {
            prio = 3u;
        } else if (cp == ';' || cp == ':' || cp == ',' || cp == 0x2014u || cp == 0x2026u) {
            prio = 2u;
        } else if (cp == ' ' || cp == '\t') {
            prio = 1u | KK_PHONEME_BRK_SPACE_FLAG;
        }

        if (tid >= 0) {
            if (n == cap) {
                if (cap > SIZE_MAX / (2u * sizeof(int32_t))) {
                    free(ids);
                    free(brk);
                    return TRIPI_AUDIO_ERR_OOM;
                }
                size_t ncap = cap * 2u;
                int32_t *nids = (int32_t *)realloc(ids, ncap * sizeof(int32_t));
                if (!nids) { free(ids); free(brk); return TRIPI_AUDIO_ERR_OOM; }
                ids = nids;
                uint8_t *nbrk = (uint8_t *)realloc(brk, ncap * sizeof(uint8_t));
                if (!nbrk) { free(ids); free(brk); return TRIPI_AUDIO_ERR_OOM; }
                brk = nbrk;
                cap = ncap;
            }
            ids[n] = tid;
            brk[n] = prio;
            n++;
        } else if ((prio & KK_PHONEME_BRK_PRIO_MASK) > 0u && n > 0u) {
            /* Preserve break boundary on previous emitted token even if whitespace/punct is unmapped */
            uint8_t prev_p = brk[n - 1u] & KK_PHONEME_BRK_PRIO_MASK;
            uint8_t cur_p  = prio & KK_PHONEME_BRK_PRIO_MASK;
            if (cur_p > prev_p) {
                brk[n - 1u] = (uint8_t)((brk[n - 1u] & KK_PHONEME_BRK_SPACE_FLAG) | cur_p);
            }
        }
        pos += adv;
    }

    *out_ids = ids;
    *out_brk = brk;
    *out_n   = n;
    return TRIPI_AUDIO_OK;
}

static size_t kk_choose_phoneme_split(const uint8_t *brk, size_t start,
                                      size_t total, size_t max_toks) {
    if (total - start <= max_toks) return total;
    size_t limit = start + max_toks;
    size_t floor_punct = start + (max_toks / 3u);
    /* Prefer sentence-end punctuation, then clause punctuation, then word boundary */
    for (size_t i = limit; i > floor_punct; i--) {
        if ((brk[i - 1u] & KK_PHONEME_BRK_PRIO_MASK) >= 3u) return i;
    }
    for (size_t i = limit; i > floor_punct; i--) {
        if ((brk[i - 1u] & KK_PHONEME_BRK_PRIO_MASK) >= 2u) return i;
    }
    for (size_t i = limit; i > start; i--) {
        if ((brk[i - 1u] & KK_PHONEME_BRK_PRIO_MASK) >= 1u) return i;
    }
    /* Hard split on exact phoneme token boundary */
    return limit;
}

TriPiAudioError tripi_kokoro_synthesize_stream(const TriPiKokoro *k,
                                               const char *text,
                                               const TriPiKokoroSynthOptions *opts,
                                               TriPiKokoroChunkCb chunk_cb,
                                               void *chunk_user,
                                               const TriPiAudioCancelToken *cancel,
                                               size_t *out_total_samples,
                                               char *err,
                                               size_t err_cap) {
    if (out_total_samples) *out_total_samples = 0u;
    if (!k || !text || !text[0] || !chunk_cb) {
        set_err(err, err_cap, "invalid arguments to tripi_kokoro_synthesize_stream");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    TriPiKokoroSynthOptions sopt;
    if (opts) sopt = *opts;
    else tripi_kokoro_synth_options_default(&sopt);

    if (!isfinite(sopt.speed) || sopt.speed < (float)TRIPI_AUDIO_TTS_SPEED_MIN ||
        sopt.speed > (float)TRIPI_AUDIO_TTS_SPEED_MAX) {
        set_err(err, err_cap, "kokoro speed %.3f outside [0.25, 4.0]", (double)sopt.speed);
        return TRIPI_AUDIO_ERR_INVALID_SPEED;
    }
    size_t max_samples = sopt.max_samples ? sopt.max_samples
                                          : ((size_t)TRIPI_AUDIO_TTS_DEFAULT_MAX_DUR_S * k->cfg.sample_rate);
    uint32_t max_toks = (k->cfg.plbert_max_pos > 2u) ? (k->cfg.plbert_max_pos - 2u) : 1u;
    if (max_toks > TRIPI_KOKORO_MAX_PHONEME_TOKENS) max_toks = TRIPI_KOKORO_MAX_PHONEME_TOKENS;

    uint32_t vdim = 0u;
    if (k->cfg.style_dim == 0u || __builtin_mul_overflow(k->cfg.style_dim, 2u, &vdim) || vdim == 0u) {
        set_err(err, err_cap, "invalid Kokoro style_dim %u", k->cfg.style_dim);
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    float *ref_s = (float *)malloc((size_t)vdim * sizeof(float));
    if (!ref_s) return TRIPI_AUDIO_ERR_OOM;

    /* Sentence-split input into chunks safely under ~360 chars, and further split
     * expanded IPA phoneme streams cleanly at phoneme/word boundaries whenever
     * number/symbol expansion exceeds max_toks (up to 510) so trailing speech is
     * never silently dropped. */
    const size_t max_chunk_chars = 360u;
    size_t tlen = strlen(text);
    size_t pos  = 0u;
    size_t total_samples = 0u;
    uint32_t chunk_idx = 0u;
    TriPiAudioError rc = TRIPI_AUDIO_OK;

    while (pos < tlen) {
        while (pos < tlen && (text[pos] == ' ' || text[pos] == '\n' || text[pos] == '\r' || text[pos] == '\t')) {
            pos++;
        }
        if (pos >= tlen) break;
        if (tripi_audio_cancel_is_set(cancel)) { rc = TRIPI_AUDIO_ERR_CANCELLED; break; }

        size_t take = kk_find_sentence_split(text + pos, tlen - pos, max_chunk_chars);
        char *sub = (char *)malloc(take + 1u);
        if (!sub) { rc = TRIPI_AUDIO_ERR_OOM; break; }
        memcpy(sub, text + pos, take);
        sub[take] = '\0';
        pos += take;

        char *ipa = NULL;
        size_t ipa_len = 0u;
        rc = tripi_kokoro_text_to_ipa(k, sub, sopt.phonemes_mode, &ipa, &ipa_len);
        free(sub);
        if (rc != TRIPI_AUDIO_OK) break;

        int32_t *all_toks = NULL;
        uint8_t *all_brk  = NULL;
        size_t   n_all    = 0u;
        rc = kk_ipa_tokenize_all(k, ipa, &all_toks, &all_brk, &n_all);
        free(ipa);
        if (rc != TRIPI_AUDIO_OK) break;
        if (n_all == 0u) {
            free(all_toks);
            free(all_brk);
            continue;
        }

        const bool multi_slice = (n_all > (size_t)max_toks);
        size_t tok_pos = 0u;
        while (tok_pos < n_all) {
            if (multi_slice) {
                while (tok_pos < n_all && (all_brk[tok_pos] & KK_PHONEME_BRK_SPACE_FLAG) != 0u) {
                    tok_pos++;
                }
                if (tok_pos >= n_all) break;
            }
            if (tripi_audio_cancel_is_set(cancel)) { rc = TRIPI_AUDIO_ERR_CANCELLED; break; }

            size_t next_pos = kk_choose_phoneme_split(all_brk, tok_pos, n_all, (size_t)max_toks);
            size_t slice_end = next_pos;
            if (multi_slice) {
                while (slice_end > tok_pos && (all_brk[slice_end - 1u] & KK_PHONEME_BRK_SPACE_FLAG) != 0u) {
                    slice_end--;
                }
                if (slice_end == tok_pos) {
                    tok_pos = next_pos;
                    continue;
                }
            }

            size_t n_toks = slice_end - tok_pos;
            rc = kk_resolve_voice_style(k, sopt.voice, n_toks, ref_s, err, err_cap);
            if (rc != TRIPI_AUDIO_OK) break;

            KkAcousticOut ac;
            rc = kk_run_acoustic_stage(k, all_toks + tok_pos, n_toks, ref_s, sopt.speed, cancel, &ac, err, err_cap);
            if (rc != TRIPI_AUDIO_OK) break;

            float *pcm = NULL;
            size_t n_samp = 0u;
            rc = kk_run_decoder_vocoder(k, ac.asr, ac.f0_pred, ac.n_pred, ac.L,
                                        ref_s, sopt.seed + chunk_idx, cancel,
                                        &pcm, &n_samp, err, err_cap);
            kk_acoustic_out_free(&ac);
            if (rc != TRIPI_AUDIO_OK) break;

            if (total_samples + n_samp > max_samples) {
                free(pcm);
                set_err(err, err_cap, "kokoro output exceeds max_samples %zu", max_samples);
                rc = TRIPI_AUDIO_ERR_DURATION_LIMIT;
                break;
            }
            rc = chunk_cb(pcm, n_samp, k->cfg.sample_rate, chunk_idx, chunk_user);
            free(pcm);
            if (rc != TRIPI_AUDIO_OK) break;

            total_samples += n_samp;
            chunk_idx++;
            tok_pos = next_pos;
        }

        free(all_toks);
        free(all_brk);
        if (rc != TRIPI_AUDIO_OK) break;
    }

    free(ref_s);
    if (rc == TRIPI_AUDIO_OK && total_samples == 0u) {
        set_err(err, err_cap, "kokoro input produced zero synthesizable phoneme tokens");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    if (out_total_samples) *out_total_samples = total_samples;
    return rc;
}

typedef struct {
    float *buf;
    size_t len;
    size_t cap;
} KkPcmCollect;

static TriPiAudioError kk_collect_cb(const float *pcm, size_t n, uint32_t sr,
                                     uint32_t chunk_idx, void *user) {
    (void)sr;
    (void)chunk_idx;
    KkPcmCollect *c = (KkPcmCollect *)user;
    if (c->len + n > c->cap) {
        size_t ncap = c->cap ? c->cap * 2u : (n > 24000u ? n : 24000u);
        while (ncap < c->len + n) ncap *= 2u;
        float *nb = (float *)realloc(c->buf, ncap * sizeof(float));
        if (!nb) return TRIPI_AUDIO_ERR_OOM;
        c->buf = nb;
        c->cap = ncap;
    }
    memcpy(c->buf + c->len, pcm, n * sizeof(float));
    c->len += n;
    return TRIPI_AUDIO_OK;
}

TriPiAudioError tripi_kokoro_synthesize_pcm(const TriPiKokoro *k,
                                            const char *text,
                                            const TriPiKokoroSynthOptions *opts,
                                            const TriPiAudioCancelToken *cancel,
                                            float **out_pcm,
                                            size_t *out_n_samples,
                                            char *err,
                                            size_t err_cap) {
    if (!out_pcm || !out_n_samples) return TRIPI_AUDIO_ERR_INVALID_ARG;
    *out_pcm = NULL;
    *out_n_samples = 0u;
    KkPcmCollect col = { NULL, 0u, 0u };
    size_t total = 0u;
    TriPiAudioError rc = tripi_kokoro_synthesize_stream(
        k, text, opts, kk_collect_cb, &col, cancel, &total, err, err_cap);
    if (rc != TRIPI_AUDIO_OK) {
        free(col.buf);
        return rc;
    }
    *out_pcm       = col.buf;
    *out_n_samples = col.len;
    return TRIPI_AUDIO_OK;
}

TriPiAudioError tripi_kokoro_synthesize_wav(const TriPiKokoro *k,
                                            const char *text,
                                            const TriPiKokoroSynthOptions *opts,
                                            const TriPiAudioCancelToken *cancel,
                                            uint8_t **out_wav,
                                            size_t *out_wav_len,
                                            char *err,
                                            size_t err_cap) {
    if (!k || !out_wav || !out_wav_len) return TRIPI_AUDIO_ERR_INVALID_ARG;
    float *pcm = NULL;
    size_t n_samp = 0u;
    TriPiAudioError rc = tripi_kokoro_synthesize_pcm(k, text, opts, cancel, &pcm, &n_samp, err, err_cap);
    if (rc != TRIPI_AUDIO_OK) return rc;
    rc = tripi_audio_wav_encode_pcm16(pcm, n_samp, k->cfg.sample_rate,
                                      TRIPI_AUDIO_TTS_DEFAULT_MAX_BYTES, cancel,
                                      out_wav, out_wav_len, err, err_cap);
    free(pcm);
    return rc;
}

/* ============================================================================
 * Introspection & tripi_audio.h Integration
 * ============================================================================ */

const TriPiKokoroConfig *tripi_kokoro_config(const TriPiKokoro *k) { return k ? &k->cfg : NULL; }
const char *tripi_kokoro_model_id(const TriPiKokoro *k)            { return k ? k->model_id : NULL; }
const char *tripi_kokoro_sha256(const TriPiKokoro *k)              { return k ? k->sha256 : NULL; }
size_t tripi_kokoro_num_voices(const TriPiKokoro *k)               { return k ? k->n_voices : 0u; }
const char *tripi_kokoro_voice_name(const TriPiKokoro *k, size_t idx) {
    return (k && idx < k->n_voices) ? k->voices[idx].voice_id : NULL;
}

TriPiAudioError tripi_kokoro_fill_capability(const TriPiKokoro *k,
                                             TriPiTtsCapability *out_cap) {
    if (!k || !out_cap) return TRIPI_AUDIO_ERR_INVALID_ARG;
    tripi_audio_tts_capability_init(out_cap);
    snprintf(out_cap->model_id, sizeof(out_cap->model_id), "%s", k->model_id);
    memcpy(out_cap->checkpoint_sha256, k->sha256, TRIPI_SHA256_HEX);
    out_cap->verified           = tripi_audio_is_valid_sha256_hex(k->sha256);
    out_cap->output_sample_rate = k->cfg.sample_rate;
    out_cap->max_text_bytes     = TRIPI_AUDIO_TTS_DEFAULT_MAX_TEXT;
    out_cap->max_duration_s     = TRIPI_AUDIO_TTS_DEFAULT_MAX_DUR_S;
    out_cap->max_output_bytes   = TRIPI_AUDIO_TTS_DEFAULT_MAX_BYTES;

    /* Register priority voices first, then remaining voices up to TRIPI_AUDIO_MAX_VOICES */
    static const char *const k_priority[] = {
        "af_heart", "af_bella", "af_sarah", "af_nicole", "am_adam", "am_michael",
        "bf_emma", "bm_george"
    };
    for (size_t p = 0; p < sizeof(k_priority) / sizeof(k_priority[0]) && out_cap->n_voices < TRIPI_AUDIO_MAX_VOICES; p++) {
        for (size_t i = 0; i < k->n_voices; i++) {
            if (strcmp(k->voices[i].voice_id, k_priority[p]) == 0) {
                (void)tripi_audio_tts_register_voice(
                    out_cap, k->voices[i].voice_id, k->voices[i].language,
                    k->voices[i].sha256, k->cfg.sample_rate, true, NULL, 0u);
                break;
            }
        }
    }
    for (size_t i = 0; i < k->n_voices && out_cap->n_voices < TRIPI_AUDIO_MAX_VOICES; i++) {
        if (!tripi_audio_tts_find_verified_voice(out_cap, k->voices[i].voice_id)) {
            (void)tripi_audio_tts_register_voice(
                out_cap, k->voices[i].voice_id, k->voices[i].language,
                k->voices[i].sha256, k->cfg.sample_rate, true, NULL, 0u);
        }
    }
    return TRIPI_AUDIO_OK;
}

/* Two-stage tripi_audio_tts_run integration:
 *   Stage 1 (acoustic_fn): G2P + PLBERT + TextEncoder + ProsodyPredictor ->
 *     packs [L frames x (hidden_dim + 4 + style_dim)] (asr, F0_0, F0_1, N_0, N_1, s_ac)
 *   Stage 2 (vocoder_fn):  Decoder + iSTFTNet -> 24 kHz float32 PCM! */
static TriPiAudioError kk_audio_acoustic_cb(const TriPiTtsAcousticInput *in,
                                            TriPiTtsAcousticFrames *out_frames,
                                            void *ctx,
                                            char *err,
                                            size_t err_cap) {
    const TriPiKokoro *k = (const TriPiKokoro *)ctx;
    if (!k || !in || !in->normalized_text || !out_frames) {
        set_err(err, err_cap, "invalid kokoro acoustic callback args");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }

    char *ipa = NULL;
    size_t ipa_len = 0u;
    TriPiAudioError rc = tripi_kokoro_text_to_ipa(k, in->normalized_text, false, &ipa, &ipa_len);
    if (rc != TRIPI_AUDIO_OK) return rc;

    uint32_t max_toks = (k->cfg.plbert_max_pos > 2u) ? (k->cfg.plbert_max_pos - 2u) : 1u;
    if (max_toks > TRIPI_KOKORO_MAX_PHONEME_TOKENS) max_toks = TRIPI_KOKORO_MAX_PHONEME_TOKENS;
    uint32_t vdim = 0u;
    if (k->cfg.style_dim == 0u || __builtin_mul_overflow(k->cfg.style_dim, 2u, &vdim) || vdim == 0u) {
        free(ipa);
        set_err(err, err_cap, "invalid Kokoro style_dim %u", k->cfg.style_dim);
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    int32_t *toks = (int32_t *)malloc((size_t)max_toks * sizeof(int32_t));
    float *ref_s  = (float *)malloc((size_t)vdim * sizeof(float));
    if (!toks || !ref_s) { free(ipa); free(toks); free(ref_s); return TRIPI_AUDIO_ERR_OOM; }

    size_t n_toks = 0u;
    rc = tripi_kokoro_ipa_to_tokens(k, ipa, toks, max_toks, &n_toks);
    free(ipa);
    if (rc != TRIPI_AUDIO_OK) {
        free(toks); free(ref_s);
        if (rc == TRIPI_AUDIO_ERR_BUFFER_LIMIT) {
            set_err(err, err_cap, "Kokoro phoneme sequence exceeds single-pass limit %u", max_toks);
            return rc;
        }
        set_err(err, err_cap, "failed tokenizing Kokoro phonemes");
        return rc;
    }
    if (n_toks == 0u) {
        free(toks); free(ref_s);
        set_err(err, err_cap, "no valid Kokoro phoneme tokens produced");
        return TRIPI_AUDIO_ERR_BACKEND_FAILED;
    }

    const char *vid = in->voice ? in->voice->voice_id : NULL;
    rc = kk_resolve_voice_style(k, vid, n_toks, ref_s, err, err_cap);
    if (rc != TRIPI_AUDIO_OK) { free(toks); free(ref_s); return rc; }

    KkAcousticOut ac;
    rc = kk_run_acoustic_stage(k, toks, n_toks, ref_s, (float)in->speed, in->cancel, &ac, err, err_cap);
    free(toks);
    if (rc != TRIPI_AUDIO_OK) { free(ref_s); return rc; }

    uint32_t H = k->cfg.hidden_dim;
    uint32_t S = k->cfg.style_dim;
    uint32_t fdim = H + 4u + S;
    float *packed = (float *)malloc((size_t)ac.L * fdim * sizeof(float));
    if (!packed) {
        kk_acoustic_out_free(&ac);
        free(ref_s);
        return TRIPI_AUDIO_ERR_OOM;
    }
    for (uint32_t l = 0; l < ac.L; l++) {
        float *row = packed + (size_t)l * fdim;
        for (uint32_t h = 0; h < H; h++) row[h] = ac.asr[(size_t)h * ac.L + l];
        row[H + 0u] = ac.f0_pred[2u * l];
        row[H + 1u] = ac.f0_pred[2u * l + 1u];
        row[H + 2u] = ac.n_pred[2u * l];
        row[H + 3u] = ac.n_pred[2u * l + 1u];
        memcpy(row + H + 4u, ref_s, (size_t)S * sizeof(float));
    }

    uint32_t ac_L = ac.L;
    kk_acoustic_out_free(&ac);
    free(ref_s);

    out_frames->frames    = packed;
    out_frames->n_frames  = ac_L;
    out_frames->frame_dim = fdim;
    return TRIPI_AUDIO_OK;
}

static TriPiAudioError kk_audio_vocoder_cb(const TriPiTtsVocoderInput *in,
                                           float *out_pcm_f32,
                                           size_t max_samples,
                                           size_t *out_n_samples,
                                           void *ctx,
                                           char *err,
                                           size_t err_cap) {
    const TriPiKokoro *k = (const TriPiKokoro *)ctx;
    if (!k || !in || !in->frames || !out_pcm_f32 || !out_n_samples) {
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    uint32_t H = k->cfg.hidden_dim;
    uint32_t S = k->cfg.style_dim;
    uint32_t expected_dim = H + 4u + S;
    if (in->frame_dim != expected_dim || in->n_frames == 0u) {
        set_err(err, err_cap, "unexpected Kokoro acoustic frame_dim %u", in->frame_dim);
        return TRIPI_AUDIO_ERR_BACKEND_FAILED;
    }

    uint32_t L = (uint32_t)in->n_frames;
    float *asr     = (float *)kk_aligned_alloc((size_t)H * L * sizeof(float));
    float *f0_pred = (float *)kk_aligned_alloc((size_t)(2u * L) * sizeof(float));
    float *n_pred  = (float *)kk_aligned_alloc((size_t)(2u * L) * sizeof(float));
    if (!asr || !f0_pred || !n_pred) {
        free(asr); free(f0_pred); free(n_pred);
        return TRIPI_AUDIO_ERR_OOM;
    }
    for (uint32_t l = 0; l < L; l++) {
        const float *row = in->frames + (size_t)l * expected_dim;
        for (uint32_t h = 0; h < H; h++) asr[(size_t)h * L + l] = row[h];
        f0_pred[2u * l]      = row[H + 0u];
        f0_pred[2u * l + 1u] = row[H + 1u];
        n_pred[2u * l]       = row[H + 2u];
        n_pred[2u * l + 1u]  = row[H + 3u];
    }
    const float *s_ac = in->frames + H + 4u;

    float *pcm = NULL;
    size_t n_samp = 0u;
    TriPiAudioError rc = kk_run_decoder_vocoder(k, asr, f0_pred, n_pred, L,
                                                s_ac, 1337ULL, in->cancel,
                                                &pcm, &n_samp, err, err_cap);
    free(asr); free(f0_pred); free(n_pred);
    if (rc != TRIPI_AUDIO_OK) return rc;
    if (n_samp > max_samples) {
        free(pcm);
        set_err(err, err_cap, "kokoro vocoder produced %zu samples > cap %zu", n_samp, max_samples);
        return TRIPI_AUDIO_ERR_BUFFER_LIMIT;
    }
    memcpy(out_pcm_f32, pcm, n_samp * sizeof(float));
    free(pcm);
    *out_n_samples = n_samp;
    return TRIPI_AUDIO_OK;
}

TriPiAudioError tripi_kokoro_make_audio_backend(const TriPiKokoro *k,
                                                TriPiAudioTtsBackend *out_backend) {
    if (!k || !out_backend) return TRIPI_AUDIO_ERR_INVALID_ARG;
    memset(out_backend, 0, sizeof(*out_backend));
    TriPiAudioError rc = tripi_kokoro_fill_capability(k, &out_backend->cap);
    if (rc != TRIPI_AUDIO_OK) return rc;
    out_backend->acoustic_fn  = kk_audio_acoustic_cb;
    out_backend->acoustic_ctx = (void *)k;
    out_backend->vocoder_fn   = kk_audio_vocoder_cb;
    out_backend->vocoder_ctx  = (void *)k;
    return TRIPI_AUDIO_OK;
}
