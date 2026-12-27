/*
 * tripi_whisper.c - Real Pure-C11 Whisper ASR Engine (HF SafeTensors & GGUF).
 *
 * Pure GNU C11; zero abort()/exit(); thread-safe concurrent inference;
 * ARMv9.2 NEON F32/F16/Q8_0 acceleration via TriPiExecutor + portable x86_64 fallback.
 */
#define _GNU_SOURCE

#include "tripi_whisper.h"
#include "tripi_gguf.h"
#include "tripi_json.h"
#include "tripi_safetensors.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#ifndef M_SQRT1_2
#define M_SQRT1_2 0.70710678118654752440
#endif

/* Sane architectural dimension bounds (d_model <= UINT32_MAX / 4u) */
#define WH_MAX_D_MODEL 65536u
#define WH_MAX_FFN_DIM 262144u
#define WH_MAX_N_MELS  4096u
#define WH_MAX_SRC_POS 65536u
#define WH_MAX_TGT_POS 65536u
#define WH_MAX_VOCAB   1048576u
#define WH_MAX_LAYERS  256u
#define WH_MAX_HEADS   1024u

/* Weak linkage for TriPiExecutor so tripi_whisper.o links cleanly both with and
 * without csrc/tripi_executor.c. */
#if defined(__GNUC__)
extern __typeof__(tripi_executor_config_default)     tripi_executor_config_default     __attribute__((weak));
extern __typeof__(tripi_executor_create)             tripi_executor_create             __attribute__((weak));
extern __typeof__(tripi_executor_destroy)            tripi_executor_destroy            __attribute__((weak));
extern __typeof__(tripi_executor_dispatch)           tripi_executor_dispatch           __attribute__((weak));
extern __typeof__(tripi_executor_split_range)        tripi_executor_split_range        __attribute__((weak));
extern __typeof__(tripi_executor_get_active_threads) tripi_executor_get_active_threads __attribute__((weak));
#endif

static inline bool wh_executor_linked(void) {
    return (tripi_executor_config_default != NULL &&
            tripi_executor_create != NULL &&
            tripi_executor_destroy != NULL &&
            tripi_executor_dispatch != NULL &&
            tripi_executor_split_range != NULL &&
            tripi_executor_get_active_threads != NULL);
}

/* ============================================================================
 * Internal Helpers & Numerical Primitives
 * ============================================================================ */

static void set_err(char *err, size_t err_cap, const char *fmt, ...) {
    if (!err || err_cap == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, err_cap, fmt, ap);
    va_end(ap);
}

static double monotonic_seconds(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void *wh_aligned_alloc(size_t bytes) {
    if (bytes == 0u) bytes = 64u;
    if (bytes > SIZE_MAX - 63u) return NULL;
    size_t sz = (bytes + 63u) & ~(size_t)63u;
    void *p = NULL;
    if (posix_memalign(&p, 64u, sz) != 0) return NULL;
    return p;
}

static void *wh_aligned_calloc(size_t bytes) {
    if (bytes == 0u) bytes = 64u;
    if (bytes > SIZE_MAX - 63u) return NULL;
    size_t sz = (bytes + 63u) & ~(size_t)63u;
    void *p = NULL;
    if (posix_memalign(&p, 64u, sz) != 0) return NULL;
    memset(p, 0, sz);
    return p;
}

static bool wh_mul3_size(size_t a, size_t b, size_t c, size_t *out) {
    size_t ab = 0u;
    return !__builtin_mul_overflow(a, b, &ab) && !__builtin_mul_overflow(ab, c, out);
}

static bool wh_mul3_u64(uint64_t a, uint64_t b, uint64_t c, uint64_t *out) {
    uint64_t ab = 0ULL;
    return !__builtin_mul_overflow(a, b, &ab) && !__builtin_mul_overflow(ab, c, out);
}

static inline float wh_fp16_to_f32(uint16_t h) {
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 v;
    memcpy(&v, &h, 2u);
    return (float)v;
#else
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t e = 127u - 14u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; e--; }
            mant &= 0x03FFu;
            bits = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    memcpy(&f, &bits, 4u);
    return f;
#endif
}

static inline uint16_t wh_f32_to_fp16(float x) {
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 v = (__fp16)x;
    uint16_t h = 0;
    memcpy(&h, &v, 2u);
    return h;
#else
    uint32_t bits = 0u;
    memcpy(&bits, &x, 4u);
    uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    uint32_t exp  = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp == 255u) {
        return mant ? (uint16_t)(sign | 0x7E00u) : (uint16_t)(sign | 0x7C00u);
    }
    int32_t nexp = (int32_t)exp - 127 + 15;
    if (nexp >= 31) return (uint16_t)(sign | 0x7C00u);
    if (nexp <= 0) {
        if (nexp < -10) return sign;
        uint32_t sig = mant | 0x00800000u;
        uint32_t shift = (uint32_t)(14 - nexp);
        uint32_t rb = 1u << (shift - 1u);
        uint32_t st = sig & (rb - 1u);
        uint32_t hm = sig >> shift;
        if ((sig & rb) && (st || (hm & 1u))) hm++;
        return (uint16_t)(sign | (uint16_t)hm);
    }
    uint32_t hm = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
        hm++;
        if (hm == 0x0400u) {
            hm = 0u;
            nexp++;
            if (nexp >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint16_t)nexp << 10) | (uint16_t)hm);
#endif
}

static inline float wh_gelu_exact(float x) {
    return 0.5f * x * (1.0f + erff(x * (float)M_SQRT1_2));
}

/* ============================================================================
 * Weight Matrix Representation (F32 / F16 / Q8_0) + NEON/Portable Kernels
 * ============================================================================ */

typedef struct {
    uint32_t                rows;
    uint32_t                cols;
    TriPiWhisperWeightDtype dtype;
    float                  *f32;   /* [rows * cols] when F32 */
    uint16_t               *f16;   /* [rows * cols] when F16 */
    uint8_t                *q8_0;  /* [rows * (cols/32) * 34] when Q8_0 (2B fp16 d + 32B qs) */
} WhMat;

static void wh_mat_free(WhMat *m) {
    if (!m) return;
    free(m->f32);
    free(m->f16);
    free(m->q8_0);
    memset(m, 0, sizeof(*m));
}

static int wh_mat_from_f32(WhMat *dst, const float *src, uint32_t rows, uint32_t cols,
                           TriPiWhisperWeightDtype target_dt) {
    memset(dst, 0, sizeof(*dst));
    if (!src || rows == 0u || cols == 0u) return -1;
    if (target_dt == TRIPI_WHISPER_DTYPE_Q8_0 && (cols % 32u) != 0u) {
        target_dt = TRIPI_WHISPER_DTYPE_F32;
    }
    if (target_dt == TRIPI_WHISPER_DTYPE_AUTO) {
        target_dt = TRIPI_WHISPER_DTYPE_F32;
    }
    dst->rows  = rows;
    dst->cols  = cols;
    dst->dtype = target_dt;
    size_t n = 0u;
    if (__builtin_mul_overflow((size_t)rows, (size_t)cols, &n)) return -1;

    if (target_dt == TRIPI_WHISPER_DTYPE_F32) {
        size_t nb = 0u;
        if (__builtin_mul_overflow(n, sizeof(float), &nb)) return -1;
        dst->f32 = (float *)wh_aligned_alloc(nb);
        if (!dst->f32) return -1;
        memcpy(dst->f32, src, nb);
        return 0;
    }
    if (target_dt == TRIPI_WHISPER_DTYPE_F16) {
        size_t nb = 0u;
        if (__builtin_mul_overflow(n, sizeof(uint16_t), &nb)) return -1;
        dst->f16 = (uint16_t *)wh_aligned_alloc(nb);
        if (!dst->f16) return -1;
        for (size_t i = 0; i < n; i++) dst->f16[i] = wh_f32_to_fp16(src[i]);
        return 0;
    }
    if (target_dt == TRIPI_WHISPER_DTYPE_Q8_0) {
        size_t nb = (size_t)(cols / 32u);
        size_t row_bytes = 0u, tot_bytes = 0u;
        if (__builtin_mul_overflow(nb, (size_t)34u, &row_bytes) ||
            __builtin_mul_overflow((size_t)rows, row_bytes, &tot_bytes)) return -1;
        dst->q8_0 = (uint8_t *)wh_aligned_alloc(tot_bytes);
        if (!dst->q8_0) return -1;
        for (uint32_t r = 0; r < rows; r++) {
            const float *sr = src + (size_t)r * cols;
            uint8_t *dr = dst->q8_0 + (size_t)r * row_bytes;
            for (size_t b = 0; b < nb; b++) {
                const float *xb = sr + b * 32u;
                float amax = 0.0f;
                for (int j = 0; j < 32; j++) {
                    float a = fabsf(xb[j]);
                    if (a > amax) amax = a;
                }
                float d = amax / 127.0f;
                float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
                uint16_t dh = wh_f32_to_fp16(d);
                uint8_t *blk = dr + b * 34u;
                memcpy(blk, &dh, 2u);
                int8_t *qs = (int8_t *)(blk + 2u);
                for (int j = 0; j < 32; j++) {
                    long q = lrintf(xb[j] * inv);
                    if (q > 127) q = 127;
                    if (q < -127) q = -127;
                    qs[j] = (int8_t)q;
                }
            }
        }
        return 0;
    }
    return -1;
}

static int wh_mat_from_st(WhMat *dst, const TriPiStTensor *t, uint32_t rows, uint32_t cols,
                          TriPiWhisperWeightDtype req_dt) {
    uint64_t want_ne = 0ULL;
    if (!t || !t->ptr || rows == 0u || cols == 0u ||
        __builtin_mul_overflow((uint64_t)rows, (uint64_t)cols, &want_ne) ||
        t->n_elems != want_ne) return -1;
    TriPiWhisperWeightDtype eff = req_dt;
    if (eff == TRIPI_WHISPER_DTYPE_AUTO) {
        eff = (t->dtype == TRIPI_ST_F16) ? TRIPI_WHISPER_DTYPE_F16 : TRIPI_WHISPER_DTYPE_F32;
    }
    if (eff == TRIPI_WHISPER_DTYPE_F16 && t->dtype == TRIPI_ST_F16) {
        size_t nb = 0u;
        if (!wh_mul3_size((size_t)rows, (size_t)cols, sizeof(uint16_t), &nb)) return -1;
        memset(dst, 0, sizeof(*dst));
        dst->rows  = rows;
        dst->cols  = cols;
        dst->dtype = TRIPI_WHISPER_DTYPE_F16;
        dst->f16 = (uint16_t *)wh_aligned_alloc(nb);
        if (!dst->f16) return -1;
        memcpy(dst->f16, t->ptr, nb);
        return 0;
    }
    if (eff == TRIPI_WHISPER_DTYPE_F32 && t->dtype == TRIPI_ST_F32) {
        size_t nb = 0u;
        if (!wh_mul3_size((size_t)rows, (size_t)cols, sizeof(float), &nb)) return -1;
        memset(dst, 0, sizeof(*dst));
        dst->rows  = rows;
        dst->cols  = cols;
        dst->dtype = TRIPI_WHISPER_DTYPE_F32;
        dst->f32 = (float *)wh_aligned_alloc(nb);
        if (!dst->f32) return -1;
        memcpy(dst->f32, t->ptr, nb);
        return 0;
    }
    float *tmp = tripi_st_alloc_f32(t);
    if (!tmp) return -1;
    int rc = wh_mat_from_f32(dst, tmp, rows, cols, eff);
    free(tmp);
    return rc;
}

static bool wh_gguf_tensor_nelems(const TriPiGgufTensor *t, uint64_t *out_ne) {
    if (!t || t->ndims == 0u || t->ndims > 4u) return false;
    uint64_t ne = 1ULL;
    for (uint32_t i = 0u; i < t->ndims; i++) {
        if (t->dims[i] == 0ULL) return false;
        if (__builtin_mul_overflow(ne, t->dims[i], &ne)) return false;
    }
    if (out_ne) *out_ne = ne;
    return true;
}

static int wh_mat_from_gguf(WhMat *dst, const TriPiGgufTensor *t, uint32_t rows, uint32_t cols,
                            TriPiWhisperWeightDtype req_dt) {
    if (!t || !t->ptr || rows == 0u || cols == 0u) return -1;
    uint64_t want_ne = 0ULL, got_ne = 0ULL;
    if (__builtin_mul_overflow((uint64_t)rows, (uint64_t)cols, &want_ne) ||
        !wh_gguf_tensor_nelems(t, &got_ne) || got_ne != want_ne) {
        return -1;
    }
    TriPiWhisperWeightDtype eff = req_dt;
    /* GGML types: 0 = F32, 1 = F16, 8 = Q8_0 */
    if (eff == TRIPI_WHISPER_DTYPE_AUTO) {
        if (t->ggml_type == 1) eff = TRIPI_WHISPER_DTYPE_F16;
        else if (t->ggml_type == 8) eff = TRIPI_WHISPER_DTYPE_Q8_0;
        else eff = TRIPI_WHISPER_DTYPE_F32;
    }
    if (eff == TRIPI_WHISPER_DTYPE_Q8_0 && t->ggml_type == 8 && (cols % 32u) == 0u) {
        uint64_t nb64 = 0ULL;
        if (!__builtin_mul_overflow((uint64_t)rows, (uint64_t)(cols / 32u), &nb64) &&
            !__builtin_mul_overflow(nb64, 34ULL, &nb64) &&
            nb64 <= (uint64_t)SIZE_MAX && t->nbytes >= nb64) {
            size_t nb = (size_t)nb64;
            memset(dst, 0, sizeof(*dst));
            dst->rows  = rows;
            dst->cols  = cols;
            dst->dtype = TRIPI_WHISPER_DTYPE_Q8_0;
            dst->q8_0  = (uint8_t *)wh_aligned_alloc(nb);
            if (!dst->q8_0) return -1;
            memcpy(dst->q8_0, t->ptr, nb);
            return 0;
        }
    }
    if (eff == TRIPI_WHISPER_DTYPE_F16 && t->ggml_type == 1) {
        uint64_t nb64 = 0ULL;
        if (!__builtin_mul_overflow(want_ne, 2ULL, &nb64) &&
            nb64 <= (uint64_t)SIZE_MAX && t->nbytes >= nb64) {
            size_t nb = (size_t)nb64;
            memset(dst, 0, sizeof(*dst));
            dst->rows  = rows;
            dst->cols  = cols;
            dst->dtype = TRIPI_WHISPER_DTYPE_F16;
            dst->f16   = (uint16_t *)wh_aligned_alloc(nb);
            if (!dst->f16) return -1;
            memcpy(dst->f16, t->ptr, nb);
            return 0;
        }
    }
    if (eff == TRIPI_WHISPER_DTYPE_F32 && t->ggml_type == 0) {
        uint64_t nb64 = 0ULL;
        if (!__builtin_mul_overflow(want_ne, 4ULL, &nb64) &&
            nb64 <= (uint64_t)SIZE_MAX && t->nbytes >= nb64) {
            size_t nb = (size_t)nb64;
            memset(dst, 0, sizeof(*dst));
            dst->rows  = rows;
            dst->cols  = cols;
            dst->dtype = TRIPI_WHISPER_DTYPE_F32;
            dst->f32   = (float *)wh_aligned_alloc(nb);
            if (!dst->f32) return -1;
            memcpy(dst->f32, t->ptr, nb);
            return 0;
        }
    }
    if (want_ne > (uint64_t)(SIZE_MAX / sizeof(float))) return -1;
    size_t ne = (size_t)want_ne;
    float *tmp = (float *)wh_aligned_alloc(ne * sizeof(float));
    if (!tmp) return -1;
    if (tripi_gguf_dequant_f32(t, tmp) != 0) {
        free(tmp);
        return -1;
    }
    int rc = wh_mat_from_f32(dst, tmp, rows, cols, eff);
    free(tmp);
    return rc;
}

/* Dot-product inner kernels: NEON accelerated on AArch64, exact portable on x86_64. */
static inline float wh_dot_f32(const float *a, const float *b, uint32_t n) {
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

static inline float wh_dot_f16_f32(const uint16_t *w, const float *x, uint32_t n) {
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    uint32_t k = 0;
    for (; k + 8u <= n; k += 8u) {
        float16x8_t wh = vld1q_f16((const __fp16 *)(w + k));
        acc0 = vfmaq_f32(acc0, vcvt_f32_f16(vget_low_f16(wh)),  vld1q_f32(x + k));
        acc1 = vfmaq_f32(acc1, vcvt_f32_f16(vget_high_f16(wh)), vld1q_f32(x + k + 4u));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; k < n; k++) sum += wh_fp16_to_f32(w[k]) * x[k];
    return sum;
#else
    float sum = 0.0f;
    for (uint32_t k = 0; k < n; k++) sum += wh_fp16_to_f32(w[k]) * x[k];
    return sum;
#endif
}

static inline float wh_dot_q8_0_f32(const uint8_t *w_row, const float *x, uint32_t n) {
    uint32_t nb = n / 32u;
    float sum = 0.0f;
    for (uint32_t b = 0; b < nb; b++) {
        const uint8_t *blk = w_row + (size_t)b * 34u;
        uint16_t dh = 0;
        memcpy(&dh, blk, 2u);
        float dw = wh_fp16_to_f32(dh);
        const int8_t *wq = (const int8_t *)(blk + 2u);
        const float *xb = x + (size_t)b * 32u;
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
        float32x4_t vmaxv = vdupq_n_f32(0.0f);
        for (int j = 0; j < 32; j += 4) {
            vmaxv = vmaxq_f32(vmaxv, vabsq_f32(vld1q_f32(xb + j)));
        }
        float amax = vmaxvq_f32(vmaxv);
        if (amax == 0.0f || dw == 0.0f) continue;
        float dx = amax / 127.0f;
        float inv = 127.0f / amax;
        int8_t xq[32];
        for (int j = 0; j < 32; j += 4) {
            int32x4_t vi = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xb + j), inv));
            xq[j + 0] = (int8_t)vgetq_lane_s32(vi, 0);
            xq[j + 1] = (int8_t)vgetq_lane_s32(vi, 1);
            xq[j + 2] = (int8_t)vgetq_lane_s32(vi, 2);
            xq[j + 3] = (int8_t)vgetq_lane_s32(vi, 3);
        }
        int32x4_t idot = vdupq_n_s32(0);
        idot = vdotq_s32(idot, vld1q_s8(wq),      vld1q_s8(xq));
        idot = vdotq_s32(idot, vld1q_s8(wq + 16), vld1q_s8(xq + 16));
        sum += (float)vaddvq_s32(idot) * (dw * dx);
#else
        float bsum = 0.0f;
        for (int j = 0; j < 32; j++) bsum += (float)wq[j] * xb[j];
        sum += bsum * dw;
#endif
    }
    return sum;
}

typedef struct {
    const WhMat *mat;
    const float *X;    /* [M, cols] */
    const float *bias; /* [rows] or NULL */
    float       *Y;    /* [M, rows] */
    uint32_t     M;
    TriPiExecutor *ex;
} WhGemmTask;

static void wh_gemm_worker(int tid, int nt, void *ctx) {
    WhGemmTask *t = (WhGemmTask *)ctx;
    int lo = 0, hi = 0;
    if (nt <= 1 || !t->ex || !wh_executor_linked()) {
        lo = 0;
        hi = (int)t->mat->rows;
    } else {
        tripi_executor_split_range(t->ex, tid, nt, (int)t->mat->rows, 1, &lo, &hi);
    }
    const uint32_t cols = t->mat->cols;
    const uint32_t rows = t->mat->rows;
    const uint32_t M    = t->M;
    const size_t q8_rb  = (size_t)(cols / 32u) * 34u;

    for (uint32_t m = 0; m < M; m++) {
        const float *xm = t->X + (size_t)m * cols;
        float *ym = t->Y + (size_t)m * rows;
        if (t->mat->dtype == TRIPI_WHISPER_DTYPE_F32) {
            for (int r = lo; r < hi; r++) {
                float v = wh_dot_f32(t->mat->f32 + (size_t)r * cols, xm, cols);
                ym[r] = t->bias ? (v + t->bias[r]) : v;
            }
        } else if (t->mat->dtype == TRIPI_WHISPER_DTYPE_F16) {
            for (int r = lo; r < hi; r++) {
                float v = wh_dot_f16_f32(t->mat->f16 + (size_t)r * cols, xm, cols);
                ym[r] = t->bias ? (v + t->bias[r]) : v;
            }
        } else {
            for (int r = lo; r < hi; r++) {
                float v = wh_dot_q8_0_f32(t->mat->q8_0 + (size_t)r * q8_rb, xm, cols);
                ym[r] = t->bias ? (v + t->bias[r]) : v;
            }
        }
    }
}

static void wh_gemm(TriPiExecutor *ex, const WhMat *mat, const float *X, uint32_t M,
                    const float *bias, float *Y) {
    WhGemmTask task;
    task.mat  = mat;
    task.X    = X;
    task.bias = bias;
    task.Y    = Y;
    task.M    = M;
    task.ex   = ex;
    if (ex && wh_executor_linked() && tripi_executor_get_active_threads(ex) > 1 &&
        (uint64_t)M * (uint64_t)mat->rows * (uint64_t)mat->cols >= 32768ULL) {
        tripi_executor_dispatch(ex, wh_gemm_worker, &task);
    } else {
        wh_gemm_worker(0, 1, &task);
    }
}

static void wh_layer_norm(const float *x, const float *w, const float *b,
                          float *y, uint32_t n_rows, uint32_t d, float eps) {
    for (uint32_t r = 0; r < n_rows; r++) {
        const float *xr = x + (size_t)r * d;
        float *yr = y + (size_t)r * d;
        double mean = 0.0;
        for (uint32_t i = 0; i < d; i++) mean += (double)xr[i];
        mean /= (double)d;
        double var = 0.0;
        for (uint32_t i = 0; i < d; i++) {
            double diff = (double)xr[i] - mean;
            var += diff * diff;
        }
        var /= (double)d;
        float inv_std = (float)(1.0 / sqrt(var + (double)eps));
        float mf = (float)mean;
        for (uint32_t i = 0; i < d; i++) {
            float norm = (xr[i] - mf) * inv_std;
            if (w) norm *= w[i];
            if (b) norm += b[i];
            yr[i] = norm;
        }
    }
}

/* ============================================================================
 * Whisper Model Data Structures
 * ============================================================================ */

typedef struct {
    WhMat  q_w, k_w, v_w, o_w;
    float *q_b, *k_b, *v_b, *o_b; /* k_b may be NULL */
    float *attn_ln_w, *attn_ln_b;
    WhMat  fc1_w, fc2_w;
    float *fc1_b, *fc2_b;
    float *ffn_ln_w, *ffn_ln_b;
} WhEncLayer;

typedef struct {
    WhMat  self_q_w, self_k_w, self_v_w, self_o_w;
    float *self_q_b, *self_k_b, *self_v_b, *self_o_b;
    float *self_ln_w, *self_ln_b;

    WhMat  cross_q_w, cross_k_w, cross_v_w, cross_o_w;
    float *cross_q_b, *cross_k_b, *cross_v_b, *cross_o_b;
    float *cross_ln_w, *cross_ln_b;

    WhMat  fc1_w, fc2_w;
    float *fc1_b, *fc2_b;
    float *ffn_ln_w, *ffn_ln_b;
} WhDecLayer;

typedef struct {
    char    code[TRIPI_AUDIO_LANG_MAX];
    int32_t token_id;
} WhLangEntry;

#define WH_MAX_LANGS 128u

struct TriPiWhisper {
    TriPiWhisperConfig cfg;
    char               model_id[TRIPI_AUDIO_MODEL_ID_MAX];
    char               sha256[TRIPI_SHA256_HEX];

    TriPiExecutor     *executor;
    bool               owns_executor;

    /* Encoder weights */
    float             *conv1_w;    /* [d_model, n_mels * 3] packed for time-major conv */
    float             *conv1_b;    /* [d_model] */
    float             *conv2_w;    /* [d_model, d_model * 3] packed for time-major conv */
    float             *conv2_b;    /* [d_model] */
    float             *enc_pos;    /* [max_source_positions, d_model] */
    WhEncLayer        *enc_layers; /* [n_enc_layers] */
    float             *enc_ln_w;   /* [d_model] */
    float             *enc_ln_b;   /* [d_model] */

    /* Decoder weights */
    float             *dec_emb_f32;/* [vocab_size, d_model] for fast embedding lookup */
    WhMat              proj_out;   /* [vocab_size, d_model] (weight-tied to embed_tokens) */
    float             *dec_pos;    /* [max_target_positions, d_model] */
    WhDecLayer        *dec_layers; /* [n_dec_layers] */
    float             *dec_ln_w;   /* [d_model] */
    float             *dec_ln_b;   /* [d_model] */

    /* Tokenizer & special token metadata */
    char             **vocab;      /* [vocab_size] owned raw BPE piece strings */
    uint8_t           *is_special; /* [vocab_size] */
    int16_t            u2b[512];   /* GPT-2 byte-level unicode -> raw byte inverse map */
    char               b2u[256][4];/* raw byte -> GPT-2 unicode UTF-8 */
    uint8_t            b2u_len[256];

    WhLangEntry        langs[WH_MAX_LANGS];
    size_t             n_langs;

    int32_t           *suppress_tokens;
    size_t             n_suppress_tokens;
    int32_t           *begin_suppress_tokens;
    size_t             n_begin_suppress_tokens;
};

/* ============================================================================
 * Default 100-Language Whisper Table & GPT-2 Byte-Level Mapping
 * ============================================================================ */

static const char *const k_whisper_langs_99[] = {
    "en","zh","de","es","ru","ko","fr","ja","pt","tr",
    "pl","ca","nl","ar","sv","it","id","hi","fi","vi",
    "he","uk","el","ms","cs","ro","da","hu","ta","no",
    "th","ur","hr","bg","lt","la","mi","ml","cy","sk",
    "te","fa","lv","bn","sr","az","sl","kn","et","mk",
    "br","eu","is","hy","ne","mn","bs","kk","sq","sw",
    "gl","mr","pa","si","km","sn","yo","so","af","oc",
    "ka","be","tg","sd","gu","am","yi","lo","uz","fo",
    "ht","ps","tk","nn","mt","sa","lb","my","bo","tl",
    "mg","as","tt","haw","ln","ha","ba","jw","su",
    "yue" /* 100th language in whisper-large-v3 / turbo (vocab 51866) */
};

static const int32_t k_default_suppress_base[] = {
    1, 2, 7, 8, 9, 10, 14, 25, 26, 27, 28, 29, 31, 58, 59, 60, 61, 62, 63,
    90, 91, 92, 93, 359, 503, 522, 542, 873, 893, 902, 918, 922, 931,
    1350, 1853, 1982, 2460, 2627, 3246, 3253, 3268, 3536, 3846, 3961, 4183,
    4667, 6585, 6647, 7273, 9061, 9383, 10428, 10929, 11938, 12033, 12331,
    12562, 13793, 14157, 14635, 15265, 15618, 16553, 16604, 18362, 18956,
    20075, 21675, 22520, 26130, 26161, 26435, 28279, 29464, 31650, 32302,
    32470, 36865, 42863, 47425, 49870, 50254
};

static void wh_init_gpt2_byte_tables(TriPiWhisper *w) {
    for (int i = 0; i < 512; i++) w->u2b[i] = -1;
    bool direct[256];
    memset(direct, 0, sizeof(direct));
    for (int b = 33; b <= 126; b++) direct[b] = true;
    for (int b = 161; b <= 172; b++) direct[b] = true;
    for (int b = 174; b <= 255; b++) direct[b] = true;

    int extra = 256;
    for (int b = 0; b < 256; b++) {
        uint32_t cp = direct[b] ? (uint32_t)b : (uint32_t)(extra++);
        w->u2b[cp] = (int16_t)b;
        if (cp < 0x80u) {
            w->b2u[b][0] = (char)cp;
            w->b2u_len[b] = 1u;
        } else {
            w->b2u[b][0] = (char)(0xC0u | (cp >> 6));
            w->b2u[b][1] = (char)(0x80u | (cp & 0x3Fu));
            w->b2u_len[b] = 2u;
        }
    }
}

static void wh_add_lang(TriPiWhisper *w, const char *code, int32_t id) {
    if (!w || !code || !code[0] || id < 0 || (uint32_t)id >= w->cfg.vocab_size) return;
    for (size_t i = 0; i < w->n_langs; i++) {
        if (strcmp(w->langs[i].code, code) == 0) {
            w->langs[i].token_id = id;
            return;
        }
    }
    if (w->n_langs < WH_MAX_LANGS) {
        snprintf(w->langs[w->n_langs].code, sizeof(w->langs[w->n_langs].code), "%s", code);
        w->langs[w->n_langs].token_id = id;
        w->n_langs++;
    }
}

/* ============================================================================
 * Memory Cleanup & Defaults
 * ============================================================================ */

void tripi_whisper_load_options_default(TriPiWhisperLoadOptions *opts) {
    if (!opts) return;
    memset(opts, 0, sizeof(*opts));
    opts->weight_dtype = TRIPI_WHISPER_DTYPE_AUTO;
    opts->n_threads    = 0;
}

void tripi_whisper_decode_options_default(TriPiWhisperDecodeOptions *opts) {
    if (!opts) return;
    memset(opts, 0, sizeof(*opts));
    opts->is_translation              = false;
    opts->return_timestamps           = false;
    opts->temperatures[0]             = 0.0f;
    opts->temperatures[1]             = 0.2f;
    opts->temperatures[2]             = 0.4f;
    opts->temperatures[3]             = 0.6f;
    opts->temperatures[4]             = 0.8f;
    opts->temperatures[5]             = 1.0f;
    opts->n_temperatures              = 6u;
    opts->compression_ratio_threshold = 2.4f;
    opts->logprob_threshold           = -1.0f;
    opts->no_speech_threshold         = 0.6f;
    opts->max_tokens_per_chunk        = 0u;
    opts->seed                        = 42ULL;
    opts->resample_mode               = TRIPI_AUDIO_RESAMPLE_POLYPHASE_SINC;
}

void tripi_whisper_free(TriPiWhisper *w) {
    if (!w) return;
    if (w->owns_executor && w->executor && wh_executor_linked()) {
        tripi_executor_destroy(w->executor);
    }
    free(w->conv1_w);
    free(w->conv1_b);
    free(w->conv2_w);
    free(w->conv2_b);
    free(w->enc_pos);
    if (w->enc_layers) {
        for (uint32_t i = 0; i < w->cfg.n_enc_layers; i++) {
            WhEncLayer *l = &w->enc_layers[i];
            wh_mat_free(&l->q_w); wh_mat_free(&l->k_w); wh_mat_free(&l->v_w); wh_mat_free(&l->o_w);
            free(l->q_b); free(l->k_b); free(l->v_b); free(l->o_b);
            free(l->attn_ln_w); free(l->attn_ln_b);
            wh_mat_free(&l->fc1_w); wh_mat_free(&l->fc2_w);
            free(l->fc1_b); free(l->fc2_b);
            free(l->ffn_ln_w); free(l->ffn_ln_b);
        }
        free(w->enc_layers);
    }
    free(w->enc_ln_w);
    free(w->enc_ln_b);

    free(w->dec_emb_f32);
    wh_mat_free(&w->proj_out);
    free(w->dec_pos);
    if (w->dec_layers) {
        for (uint32_t i = 0; i < w->cfg.n_dec_layers; i++) {
            WhDecLayer *l = &w->dec_layers[i];
            wh_mat_free(&l->self_q_w); wh_mat_free(&l->self_k_w);
            wh_mat_free(&l->self_v_w); wh_mat_free(&l->self_o_w);
            free(l->self_q_b); free(l->self_k_b); free(l->self_v_b); free(l->self_o_b);
            free(l->self_ln_w); free(l->self_ln_b);
            wh_mat_free(&l->cross_q_w); wh_mat_free(&l->cross_k_w);
            wh_mat_free(&l->cross_v_w); wh_mat_free(&l->cross_o_w);
            free(l->cross_q_b); free(l->cross_k_b); free(l->cross_v_b); free(l->cross_o_b);
            free(l->cross_ln_w); free(l->cross_ln_b);
            wh_mat_free(&l->fc1_w); wh_mat_free(&l->fc2_w);
            free(l->fc1_b); free(l->fc2_b);
            free(l->ffn_ln_w); free(l->ffn_ln_b);
        }
        free(w->dec_layers);
    }
    free(w->dec_ln_w);
    free(w->dec_ln_b);

    if (w->vocab) {
        for (uint32_t i = 0; i < w->cfg.vocab_size; i++) free(w->vocab[i]);
        free(w->vocab);
    }
    free(w->is_special);
    free(w->suppress_tokens);
    free(w->begin_suppress_tokens);
    free(w);
}

/* ============================================================================
 * Weight Packing Helpers (Conv1d [C_out, C_in, K=3] -> [C_out, 3 * C_in])
 * ============================================================================ */

static float *wh_pack_conv1d_k3(const float *raw, uint32_t c_out, uint32_t c_in) {
    /* raw is PyTorch [c_out, c_in, 3]; pack to [c_out, 3, c_in] so time-major [T, c_in]
     * can dot each kernel tap contiguously across c_in! */
    size_t n = 0u, bytes = 0u;
    if (!raw || c_out == 0u || c_in == 0u ||
        !wh_mul3_size((size_t)c_out, (size_t)c_in, 3u, &n) ||
        __builtin_mul_overflow(n, sizeof(float), &bytes)) {
        return NULL;
    }
    float *out = (float *)wh_aligned_alloc(bytes);
    if (!out) return NULL;
    for (uint32_t o = 0; o < c_out; o++) {
        for (uint32_t k = 0; k < 3u; k++) {
            float *dst = out + ((size_t)o * 3u + k) * c_in;
            for (uint32_t i = 0; i < c_in; i++) {
                dst[i] = raw[((size_t)o * c_in + i) * 3u + k];
            }
        }
    }
    return out;
}

static float *wh_build_sinusoidal_pos(uint32_t max_pos, uint32_t d_model) {
    size_t elems = 0u, bytes = 0u;
    if (max_pos == 0u || d_model == 0u ||
        __builtin_mul_overflow((size_t)max_pos, (size_t)d_model, &elems) ||
        __builtin_mul_overflow(elems, sizeof(float), &bytes)) {
        return NULL;
    }
    float *pos = (float *)wh_aligned_calloc(bytes);
    if (!pos) return NULL;
    uint32_t half = d_model / 2u;
    double log_ts = (half > 1u) ? (log(10000.0) / (double)(half - 1u)) : 0.0;
    for (uint32_t p = 0; p < max_pos; p++) {
        float *row = pos + (size_t)p * d_model;
        for (uint32_t i = 0; i < half; i++) {
            double ang = (double)p * exp(-log_ts * (double)i);
            row[i]        = (float)sin(ang);
            row[half + i] = (float)cos(ang);
        }
    }
    return pos;
}

/* ============================================================================
 * Vocab / Tokenizer / Special Token Resolution
 * ============================================================================ */

static void wh_set_vocab_piece(TriPiWhisper *w, int32_t id, const char *piece, bool special) {
    if (!w || !w->vocab || id < 0 || (uint32_t)id >= w->cfg.vocab_size || !piece) return;
    free(w->vocab[id]);
    w->vocab[id] = strdup(piece);
    if (special && w->is_special) w->is_special[id] = 1u;
}

static void wh_scan_vocab_specials(TriPiWhisper *w) {
    /* Resolve exact special token IDs directly from loaded vocab strings when present. */
    int32_t ts_min = -1;
    for (uint32_t i = 0; i < w->cfg.vocab_size; i++) {
        const char *s = w->vocab[i];
        if (!s || s[0] != '<' || s[1] != '|') continue;
        size_t sl = strlen(s);
        if (sl < 5u || s[sl - 2u] != '|' || s[sl - 1u] != '>') continue;
        w->is_special[i] = 1u;

        if (strcmp(s, "<|endoftext|>") == 0) {
            w->cfg.eos_id = (int32_t)i;
            w->cfg.bos_id = (int32_t)i;
            w->cfg.pad_id = (int32_t)i;
        } else if (strcmp(s, "<|startoftranscript|>") == 0) {
            w->cfg.sot_id = (int32_t)i;
        } else if (strcmp(s, "<|translate|>") == 0) {
            w->cfg.translate_id = (int32_t)i;
        } else if (strcmp(s, "<|transcribe|>") == 0) {
            w->cfg.transcribe_id = (int32_t)i;
        } else if (strcmp(s, "<|startoflm|>") == 0) {
            w->cfg.sot_lm_id = (int32_t)i;
        } else if (strcmp(s, "<|startofprev|>") == 0) {
            w->cfg.sot_prev_id = (int32_t)i;
        } else if (strcmp(s, "<|nospeech|>") == 0 || strcmp(s, "<|nocaptions|>") == 0) {
            w->cfg.no_speech_id = (int32_t)i;
        } else if (strcmp(s, "<|notimestamps|>") == 0) {
            w->cfg.no_timestamps_id = (int32_t)i;
        } else if (strcmp(s, "<|0.00|>") == 0) {
            ts_min = (int32_t)i;
        } else {
            /* Check if <|xx|> or <|xxx|> language code */
            size_t clen = sl - 4u;
            if (clen >= 2u && clen <= 4u) {
                bool all_alpha = true;
                for (size_t j = 0; j < clen; j++) {
                    if (!(s[2u + j] >= 'a' && s[2u + j] <= 'z')) { all_alpha = false; break; }
                }
                if (all_alpha) {
                    char code[8];
                    memcpy(code, s + 2u, clen);
                    code[clen] = '\0';
                    wh_add_lang(w, code, (int32_t)i);
                }
            }
        }
    }
    if (w->n_langs > 0u || w->cfg.translate_id >= 0) {
        w->cfg.is_multilingual = true;
    }
    if (ts_min >= 0) {
        w->cfg.timestamp_begin_id = ts_min;
    } else if (w->cfg.no_timestamps_id >= 0 &&
               (uint32_t)(w->cfg.no_timestamps_id + 1) < w->cfg.vocab_size) {
        w->cfg.timestamp_begin_id = w->cfg.no_timestamps_id + 1;
    }
}

static void wh_apply_default_specials(TriPiWhisper *w) {
    /* Fill standard OpenAI Whisper special token IDs if not already set from config/vocab */
    uint32_t V = w->cfg.vocab_size;
    bool is_v3 = (V >= 51866u);
    if (V >= 51864u) {
        if (w->cfg.eos_id < 0) w->cfg.eos_id = is_v3 || V >= 51865u ? 50257 : 50256;
        if (w->cfg.bos_id < 0) w->cfg.bos_id = w->cfg.eos_id;
        if (w->cfg.pad_id < 0) w->cfg.pad_id = w->cfg.eos_id;
        if (w->cfg.sot_id < 0) w->cfg.sot_id = w->cfg.eos_id + 1;
        if (V >= 51865u) {
            w->cfg.is_multilingual = true;
            size_t n_def_langs = is_v3 ? 100u : 99u;
            if (w->n_langs == 0u) {
                for (size_t i = 0; i < n_def_langs; i++) {
                    wh_add_lang(w, k_whisper_langs_99[i], w->cfg.sot_id + 1 + (int32_t)i);
                }
            }
            int32_t base = w->cfg.sot_id + 1 + (int32_t)n_def_langs;
            if (w->cfg.translate_id < 0)     w->cfg.translate_id     = base + 0;
            if (w->cfg.transcribe_id < 0)    w->cfg.transcribe_id    = base + 1;
            if (w->cfg.sot_lm_id < 0)        w->cfg.sot_lm_id        = base + 2;
            if (w->cfg.sot_prev_id < 0)      w->cfg.sot_prev_id      = base + 3;
            if (w->cfg.no_speech_id < 0)     w->cfg.no_speech_id     = base + 4;
            if (w->cfg.no_timestamps_id < 0) w->cfg.no_timestamps_id = base + 5;
            if (w->cfg.timestamp_begin_id < 0) w->cfg.timestamp_begin_id = base + 6;
        } else {
            w->cfg.is_multilingual = false;
            if (w->cfg.sot_lm_id < 0)        w->cfg.sot_lm_id        = 50359;
            if (w->cfg.sot_prev_id < 0)      w->cfg.sot_prev_id      = 50360;
            if (w->cfg.no_speech_id < 0)     w->cfg.no_speech_id     = 50361;
            if (w->cfg.no_timestamps_id < 0) w->cfg.no_timestamps_id = 50362;
            if (w->cfg.timestamp_begin_id < 0) w->cfg.timestamp_begin_id = 50363;
        }
    }
    if (w->cfg.max_initial_timestamp_index == 0u) {
        w->cfg.max_initial_timestamp_index = 50u;
    }
    /* Mark all special tokens in is_special[] */
    int32_t sp[] = {
        w->cfg.bos_id, w->cfg.eos_id, w->cfg.sot_id, w->cfg.pad_id,
        w->cfg.translate_id, w->cfg.transcribe_id, w->cfg.sot_lm_id,
        w->cfg.sot_prev_id, w->cfg.no_speech_id, w->cfg.no_timestamps_id
    };
    for (size_t i = 0; i < sizeof(sp) / sizeof(sp[0]); i++) {
        if (sp[i] >= 0 && (uint32_t)sp[i] < V) w->is_special[sp[i]] = 1u;
    }
    for (size_t i = 0; i < w->n_langs; i++) {
        if (w->langs[i].token_id >= 0 && (uint32_t)w->langs[i].token_id < V) {
            w->is_special[w->langs[i].token_id] = 1u;
        }
    }
    if (w->cfg.timestamp_begin_id >= 0) {
        for (uint32_t i = (uint32_t)w->cfg.timestamp_begin_id; i < V; i++) {
            w->is_special[i] = 1u;
        }
    }
    /* Default suppress_tokens if none loaded from config/generation_config */
    if (!w->suppress_tokens && V >= 51864u) {
        size_t n = sizeof(k_default_suppress_base) / sizeof(k_default_suppress_base[0]);
        w->suppress_tokens = (int32_t *)malloc((n + 8u) * sizeof(int32_t));
        if (w->suppress_tokens) {
            size_t k = 0;
            for (size_t i = 0; i < n; i++) {
                if ((uint32_t)k_default_suppress_base[i] < V) {
                    w->suppress_tokens[k++] = k_default_suppress_base[i];
                }
            }
            if (w->cfg.sot_id >= 0)        w->suppress_tokens[k++] = w->cfg.sot_id;
            if (w->cfg.translate_id >= 0)  w->suppress_tokens[k++] = w->cfg.translate_id;
            if (w->cfg.transcribe_id >= 0) w->suppress_tokens[k++] = w->cfg.transcribe_id;
            if (w->cfg.sot_lm_id >= 0)     w->suppress_tokens[k++] = w->cfg.sot_lm_id;
            if (w->cfg.sot_prev_id >= 0)   w->suppress_tokens[k++] = w->cfg.sot_prev_id;
            if (w->cfg.no_speech_id >= 0)  w->suppress_tokens[k++] = w->cfg.no_speech_id;
            w->n_suppress_tokens = k;
        }
    }
}

static void wh_parse_int_array(const TriPiJson *arr, uint32_t vocab_size,
                               int32_t **out_arr, size_t *out_n) {
    if (!arr || arr->type != TRIPI_JSON_ARRAY || arr->v.arr.len == 0u) return;
    int32_t *buf = (int32_t *)malloc(arr->v.arr.len * sizeof(int32_t));
    if (!buf) return;
    size_t k = 0;
    for (size_t i = 0; i < arr->v.arr.len; i++) {
        int64_t v = 0;
        if (tripi_json_as_i64_exact(arr->v.arr.items[i], &v) && v >= 0 && (uint64_t)v < vocab_size) {
            buf[k++] = (int32_t)v;
        }
    }
    free(*out_arr);
    *out_arr = buf;
    *out_n   = k;
}

static void wh_load_hf_vocab_files(TriPiWhisper *w, const char *dir) {
    char pbuf[1280];

    /* 1. Try vocab.json */
    snprintf(pbuf, sizeof(pbuf), "%.1024s/vocab.json", dir);
    TriPiJson *jv = tripi_json_parse_file(pbuf);
    if (jv && jv->type == TRIPI_JSON_OBJECT) {
        for (size_t i = 0; i < jv->v.obj.len; i++) {
            int64_t id = 0;
            if (tripi_json_as_i64_exact(jv->v.obj.vals[i], &id)) {
                wh_set_vocab_piece(w, (int32_t)id, jv->v.obj.keys[i], false);
            }
        }
    }
    tripi_json_free(jv);

    /* 2. Try added_tokens.json */
    snprintf(pbuf, sizeof(pbuf), "%.1024s/added_tokens.json", dir);
    TriPiJson *ja = tripi_json_parse_file(pbuf);
    if (ja && ja->type == TRIPI_JSON_OBJECT) {
        for (size_t i = 0; i < ja->v.obj.len; i++) {
            int64_t id = 0;
            if (tripi_json_as_i64_exact(ja->v.obj.vals[i], &id)) {
                wh_set_vocab_piece(w, (int32_t)id, ja->v.obj.keys[i], true);
            }
        }
    }
    tripi_json_free(ja);

    /* 3. Try tokenizer.json (fills any pieces missing from vocab.json / added_tokens.json) */
    snprintf(pbuf, sizeof(pbuf), "%.1024s/tokenizer.json", dir);
    TriPiJson *jt = tripi_json_parse_file(pbuf);
    if (jt && jt->type == TRIPI_JSON_OBJECT) {
        const TriPiJson *model = tripi_json_get(jt, "model");
        const TriPiJson *mv = model ? tripi_json_get(model, "vocab") : NULL;
        if (mv && mv->type == TRIPI_JSON_OBJECT) {
            for (size_t i = 0; i < mv->v.obj.len; i++) {
                int64_t id = 0;
                if (tripi_json_as_i64_exact(mv->v.obj.vals[i], &id) &&
                    id >= 0 && (uint64_t)id < w->cfg.vocab_size && !w->vocab[id]) {
                    wh_set_vocab_piece(w, (int32_t)id, mv->v.obj.keys[i], false);
                }
            }
        }
        const TriPiJson *added = tripi_json_get(jt, "added_tokens");
        if (added && added->type == TRIPI_JSON_ARRAY) {
            for (size_t i = 0; i < added->v.arr.len; i++) {
                const TriPiJson *it = added->v.arr.items[i];
                int64_t id = tripi_json_get_i64(it, "id", -1);
                const char *content = tripi_json_get_str(it, "content", NULL);
                bool sp = tripi_json_get_bool(it, "special", true);
                if (id >= 0 && content) {
                    wh_set_vocab_piece(w, (int32_t)id, content, sp);
                }
            }
        }
    }
    tripi_json_free(jt);

    /* 4. Try generation_config.json for lang_to_id / task_to_id / suppress_tokens */
    snprintf(pbuf, sizeof(pbuf), "%.1024s/generation_config.json", dir);
    TriPiJson *jg = tripi_json_parse_file(pbuf);
    if (jg && jg->type == TRIPI_JSON_OBJECT) {
        int64_t v = tripi_json_get_i64(jg, "eos_token_id", -1);
        if (v >= 0) w->cfg.eos_id = (int32_t)v;
        v = tripi_json_get_i64(jg, "bos_token_id", -1);
        if (v >= 0) w->cfg.bos_id = (int32_t)v;
        v = tripi_json_get_i64(jg, "decoder_start_token_id", -1);
        if (v >= 0) w->cfg.sot_id = (int32_t)v;
        v = tripi_json_get_i64(jg, "no_timestamps_token_id", -1);
        if (v >= 0) w->cfg.no_timestamps_id = (int32_t)v;
        v = tripi_json_get_i64(jg, "prev_sot_token_id", -1);
        if (v >= 0) w->cfg.sot_prev_id = (int32_t)v;
        v = tripi_json_get_i64(jg, "max_initial_timestamp_index", -1);
        if (v > 0) w->cfg.max_initial_timestamp_index = (uint32_t)v;
        if (tripi_json_get(jg, "is_multilingual")) {
            w->cfg.is_multilingual = tripi_json_get_bool(jg, "is_multilingual", true);
        }
        const TriPiJson *t2i = tripi_json_get(jg, "task_to_id");
        if (t2i && t2i->type == TRIPI_JSON_OBJECT) {
            int64_t tr = tripi_json_get_i64(t2i, "transcribe", -1);
            int64_t tl = tripi_json_get_i64(t2i, "translate", -1);
            if (tr >= 0) w->cfg.transcribe_id = (int32_t)tr;
            if (tl >= 0) w->cfg.translate_id  = (int32_t)tl;
        }
        const TriPiJson *l2i = tripi_json_get(jg, "lang_to_id");
        if (l2i && l2i->type == TRIPI_JSON_OBJECT) {
            for (size_t i = 0; i < l2i->v.obj.len; i++) {
                const char *k = l2i->v.obj.keys[i];
                int64_t id = 0;
                if (!tripi_json_as_i64_exact(l2i->v.obj.vals[i], &id)) continue;
                size_t kl = strlen(k);
                if (kl >= 5u && k[0] == '<' && k[1] == '|' && k[kl - 2u] == '|' && k[kl - 1u] == '>') {
                    char code[TRIPI_AUDIO_LANG_MAX];
                    size_t cl = kl - 4u;
                    if (cl < sizeof(code)) {
                        memcpy(code, k + 2u, cl);
                        code[cl] = '\0';
                        wh_add_lang(w, code, (int32_t)id);
                    }
                } else if (kl > 0u && kl < TRIPI_AUDIO_LANG_MAX) {
                    wh_add_lang(w, k, (int32_t)id);
                }
            }
        }
        wh_parse_int_array(tripi_json_get(jg, "suppress_tokens"), w->cfg.vocab_size,
                           &w->suppress_tokens, &w->n_suppress_tokens);
        wh_parse_int_array(tripi_json_get(jg, "begin_suppress_tokens"), w->cfg.vocab_size,
                           &w->begin_suppress_tokens, &w->n_begin_suppress_tokens);
    }
    tripi_json_free(jg);
}

/* ============================================================================
 * SafeTensors Loader (HF whisper-small F32, whisper-large-v3-turbo F16, etc.)
 * ============================================================================ */

static float *st_req_f32(const TriPiSafetensors *st, const char *name, uint64_t expect_ne,
                         bool optional, char *err, size_t err_cap) {
    const TriPiStTensor *t = tripi_st_find(st, name);
    if (!t) {
        if (optional) return NULL;
        set_err(err, err_cap, "missing whisper safetensors key: %s", name);
        return NULL;
    }
    if (expect_ne > 0u && t->n_elems != expect_ne) {
        set_err(err, err_cap, "whisper tensor %s has %llu elems (expected %llu)",
                name, (unsigned long long)t->n_elems, (unsigned long long)expect_ne);
        return NULL;
    }
    float *f = tripi_st_alloc_f32(t);
    if (!f) set_err(err, err_cap, "failed converting %s to f32", name);
    return f;
}

static int st_req_mat(const TriPiSafetensors *st, const char *name, uint32_t rows, uint32_t cols,
                      TriPiWhisperWeightDtype dt, WhMat *out, char *err, size_t err_cap) {
    const TriPiStTensor *t = tripi_st_find(st, name);
    if (!t) {
        set_err(err, err_cap, "missing whisper matrix key: %s", name);
        return -1;
    }
    if (wh_mat_from_st(out, t, rows, cols, dt) != 0) {
        set_err(err, err_cap, "failed loading whisper matrix %s [%u, %u]", name, rows, cols);
        return -1;
    }
    return 0;
}

static int wh_json_opt_u32(const TriPiJson *obj, const char *key,
                           uint32_t min_v, uint32_t max_v,
                           uint32_t *out, bool *seen_out,
                           char *err, size_t err_cap) {
    if (seen_out) *seen_out = false;
    const TriPiJson *node = tripi_json_get(obj, key);
    if (!node) return 0;
    int64_t v = 0;
    if (!tripi_json_as_i64_exact(node, &v) ||
        v < (int64_t)min_v || v > (int64_t)max_v) {
        set_err(err, err_cap, "whisper config.json '%s' value %lld out of range [%u, %u]",
                key, (long long)v, min_v, max_v);
        return -1;
    }
    *out = (uint32_t)v;
    if (seen_out) *seen_out = true;
    return 0;
}

static TriPiAudioError wh_load_safetensors(TriPiWhisper *w, const char *path,
                                           TriPiWhisperWeightDtype req_dt,
                                           char *err, size_t err_cap) {
    struct stat stbuf;
    if (stat(path, &stbuf) != 0) {
        set_err(err, err_cap, "cannot stat whisper path '%s': %s", path, strerror(errno));
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }

    char dir[1024];
    char st_file[1024];
    if (S_ISDIR(stbuf.st_mode)) {
        snprintf(dir, sizeof(dir), "%s", path);
        snprintf(st_file, sizeof(st_file), "%s/model.safetensors", path);
    } else {
        snprintf(st_file, sizeof(st_file), "%s", path);
        const char *slash = strrchr(path, '/');
        if (slash) {
            size_t dlen = (size_t)(slash - path);
            if (dlen >= sizeof(dir)) dlen = sizeof(dir) - 1u;
            memcpy(dir, path, dlen);
            dir[dlen] = '\0';
        } else {
            snprintf(dir, sizeof(dir), ".");
        }
    }

    char st_err[256] = {0};
    TriPiSafetensors *st = tripi_st_open(path, st_err, sizeof(st_err));
    if (!st) {
        set_err(err, err_cap, "tripi_st_open failed: %s", st_err);
        return TRIPI_AUDIO_ERR_BACKEND_FAILED;
    }

    /* Compute fast deterministic SHA-256 fingerprint of model.safetensors */
    if (tripi_sha256_file_fast(st_file, w->sha256) != 0) {
        /* Multi-shard fallback: hash header tensor names + shapes */
        TriPiSha256 h;
        tripi_sha256_init(&h);
        uint64_t nt = tripi_st_num_tensors(st);
        for (uint64_t i = 0; i < nt; i++) {
            const TriPiStTensor *t = tripi_st_tensor_at(st, i);
            tripi_sha256_update(&h, t->name, strlen(t->name));
            tripi_sha256_update(&h, t->dims, sizeof(t->dims));
        }
        uint8_t dig[TRIPI_SHA256_BYTES];
        tripi_sha256_final(&h, dig);
        tripi_sha256_hex(dig, w->sha256);
    }

    /* Parse config.json */
    char cfg_path[1280];
    snprintf(cfg_path, sizeof(cfg_path), "%.1024s/config.json", dir);
    TriPiJson *jc = tripi_json_parse_file(cfg_path);

    /* Initialize config with defaults / inferred shapes from SafeTensors */
    w->cfg.eos_id             = -1;
    w->cfg.bos_id             = -1;
    w->cfg.sot_id             = -1;
    w->cfg.pad_id             = -1;
    w->cfg.translate_id       = -1;
    w->cfg.transcribe_id      = -1;
    w->cfg.sot_lm_id          = -1;
    w->cfg.sot_prev_id        = -1;
    w->cfg.no_speech_id       = -1;
    w->cfg.no_timestamps_id   = -1;
    w->cfg.timestamp_begin_id = -1;
    w->cfg.model_format       = TRIPI_WHISPER_FMT_SAFETENSORS;

    const TriPiStTensor *t_conv1 = tripi_st_find(st, "model.encoder.conv1.weight");
    const TriPiStTensor *t_emb   = tripi_st_find(st, "model.decoder.embed_tokens.weight");
    const TriPiStTensor *t_epos  = tripi_st_find(st, "model.encoder.embed_positions.weight");
    const TriPiStTensor *t_dpos  = tripi_st_find(st, "model.decoder.embed_positions.weight");
    if (!t_conv1 || !t_emb || !t_dpos || t_conv1->ndims != 3 || t_emb->ndims != 2 ||
        t_dpos->ndims != 2 || (t_epos && t_epos->ndims != 2)) {
        tripi_json_free(jc);
        tripi_st_close(st);
        set_err(err, err_cap, "missing core Whisper SafeTensors keys (conv1/embed_tokens/embed_positions)");
        return TRIPI_AUDIO_ERR_BACKEND_FAILED;
    }
    if (t_conv1->dims[0] == 0ULL || t_conv1->dims[0] > WH_MAX_D_MODEL ||
        t_conv1->dims[1] == 0ULL || t_conv1->dims[1] > WH_MAX_N_MELS ||
        t_conv1->dims[2] != 3ULL ||
        t_emb->dims[0]   == 0ULL || t_emb->dims[0]   > WH_MAX_VOCAB ||
        t_emb->dims[1]   == 0ULL || t_emb->dims[1]   > WH_MAX_D_MODEL ||
        t_dpos->dims[0]  == 0ULL || t_dpos->dims[0]  > WH_MAX_TGT_POS ||
        (t_epos && (t_epos->dims[0] == 0ULL || t_epos->dims[0] > WH_MAX_SRC_POS))) {
        tripi_json_free(jc);
        tripi_st_close(st);
        set_err(err, err_cap, "Whisper SafeTensors core tensor dimensions out of bounds");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }

    w->cfg.d_model              = (uint32_t)t_conv1->dims[0];
    w->cfg.n_mels               = (uint32_t)t_conv1->dims[1];
    w->cfg.vocab_size           = (uint32_t)t_emb->dims[0];
    w->cfg.max_source_positions = t_epos ? (uint32_t)t_epos->dims[0] : 1500u;
    w->cfg.max_target_positions = (uint32_t)t_dpos->dims[0];
    w->cfg.n_enc_heads          = 12u;
    w->cfg.n_dec_heads          = 12u;

    bool has_ef = false, has_df = false;
    if (jc && jc->type == TRIPI_JSON_OBJECT) {
        if (wh_json_opt_u32(jc, "d_model", 1u, WH_MAX_D_MODEL, &w->cfg.d_model, NULL, err, err_cap) != 0 ||
            wh_json_opt_u32(jc, "encoder_layers", 1u, WH_MAX_LAYERS, &w->cfg.n_enc_layers, NULL, err, err_cap) != 0 ||
            wh_json_opt_u32(jc, "decoder_layers", 1u, WH_MAX_LAYERS, &w->cfg.n_dec_layers, NULL, err, err_cap) != 0 ||
            wh_json_opt_u32(jc, "encoder_attention_heads", 1u, WH_MAX_HEADS, &w->cfg.n_enc_heads, NULL, err, err_cap) != 0 ||
            wh_json_opt_u32(jc, "decoder_attention_heads", 1u, WH_MAX_HEADS, &w->cfg.n_dec_heads, NULL, err, err_cap) != 0 ||
            wh_json_opt_u32(jc, "encoder_ffn_dim", 1u, WH_MAX_FFN_DIM, &w->cfg.enc_ffn_dim, &has_ef, err, err_cap) != 0 ||
            wh_json_opt_u32(jc, "decoder_ffn_dim", 1u, WH_MAX_FFN_DIM, &w->cfg.dec_ffn_dim, &has_df, err, err_cap) != 0 ||
            wh_json_opt_u32(jc, "num_mel_bins", 1u, WH_MAX_N_MELS, &w->cfg.n_mels, NULL, err, err_cap) != 0 ||
            wh_json_opt_u32(jc, "vocab_size", 1u, WH_MAX_VOCAB, &w->cfg.vocab_size, NULL, err, err_cap) != 0 ||
            wh_json_opt_u32(jc, "max_source_positions", 1u, WH_MAX_SRC_POS, &w->cfg.max_source_positions, NULL, err, err_cap) != 0 ||
            wh_json_opt_u32(jc, "max_target_positions", 1u, WH_MAX_TGT_POS, &w->cfg.max_target_positions, NULL, err, err_cap) != 0) {
            tripi_json_free(jc);
            tripi_st_close(st);
            return TRIPI_AUDIO_ERR_INVALID_ARG;
        }
        int64_t v;
        if ((v = tripi_json_get_i64(jc, "eos_token_id", -1)) >= 0 && v <= INT32_MAX) w->cfg.eos_id = (int32_t)v;
        if ((v = tripi_json_get_i64(jc, "bos_token_id", -1)) >= 0 && v <= INT32_MAX) w->cfg.bos_id = (int32_t)v;
        if ((v = tripi_json_get_i64(jc, "decoder_start_token_id", -1)) >= 0 && v <= INT32_MAX) w->cfg.sot_id = (int32_t)v;
        if ((v = tripi_json_get_i64(jc, "pad_token_id", -1)) >= 0 && v <= INT32_MAX) w->cfg.pad_id = (int32_t)v;
        w->cfg.scale_embedding = tripi_json_get_bool(jc, "scale_embedding", false);
        wh_parse_int_array(tripi_json_get(jc, "suppress_tokens"), w->cfg.vocab_size,
                           &w->suppress_tokens, &w->n_suppress_tokens);
        wh_parse_int_array(tripi_json_get(jc, "begin_suppress_tokens"), w->cfg.vocab_size,
                           &w->begin_suppress_tokens, &w->n_begin_suppress_tokens);
    }
    tripi_json_free(jc);

    if (!has_ef) {
        if (__builtin_mul_overflow(w->cfg.d_model, 4u, &w->cfg.enc_ffn_dim) ||
            w->cfg.enc_ffn_dim > WH_MAX_FFN_DIM) {
            tripi_st_close(st);
            set_err(err, err_cap, "whisper encoder_ffn_dim overflow for d_model=%u", w->cfg.d_model);
            return TRIPI_AUDIO_ERR_INVALID_ARG;
        }
    }
    if (!has_df) {
        if (__builtin_mul_overflow(w->cfg.d_model, 4u, &w->cfg.dec_ffn_dim) ||
            w->cfg.dec_ffn_dim > WH_MAX_FFN_DIM) {
            tripi_st_close(st);
            set_err(err, err_cap, "whisper decoder_ffn_dim overflow for d_model=%u", w->cfg.d_model);
            return TRIPI_AUDIO_ERR_INVALID_ARG;
        }
    }

    /* Infer layer counts if config.json omitted them */
    if (w->cfg.n_enc_layers == 0u) {
        while (tripi_st_find_fmt(st, "model.encoder.layers.%u.fc1.weight", w->cfg.n_enc_layers)) {
            if (w->cfg.n_enc_layers >= WH_MAX_LAYERS) {
                tripi_st_close(st);
                set_err(err, err_cap, "too many Whisper encoder layers");
                return TRIPI_AUDIO_ERR_INVALID_ARG;
            }
            w->cfg.n_enc_layers++;
        }
    }
    if (w->cfg.n_dec_layers == 0u) {
        while (tripi_st_find_fmt(st, "model.decoder.layers.%u.fc1.weight", w->cfg.n_dec_layers)) {
            if (w->cfg.n_dec_layers >= WH_MAX_LAYERS) {
                tripi_st_close(st);
                set_err(err, err_cap, "too many Whisper decoder layers");
                return TRIPI_AUDIO_ERR_INVALID_ARG;
            }
            w->cfg.n_dec_layers++;
        }
    }
    if (w->cfg.n_enc_layers == 0u || w->cfg.n_dec_layers == 0u ||
        w->cfg.d_model == 0u || w->cfg.d_model > WH_MAX_D_MODEL ||
        w->cfg.n_enc_heads == 0u || w->cfg.n_dec_heads == 0u ||
        (w->cfg.d_model % w->cfg.n_enc_heads) != 0u ||
        (w->cfg.d_model % w->cfg.n_dec_heads) != 0u) {
        tripi_st_close(st);
        set_err(err, err_cap, "invalid Whisper architecture dims (d=%u enc=%u dec=%u)",
                w->cfg.d_model, w->cfg.n_enc_layers, w->cfg.n_dec_layers);
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }

    const uint32_t D   = w->cfg.d_model;
    const uint32_t M   = w->cfg.n_mels;
    const uint32_t EF  = w->cfg.enc_ffn_dim;
    const uint32_t DF  = w->cfg.dec_ffn_dim;
    const uint32_t V   = w->cfg.vocab_size;
    TriPiWhisperWeightDtype dt = req_dt;
    if (dt == TRIPI_WHISPER_DTYPE_AUTO) {
        dt = (t_emb->dtype == TRIPI_ST_F16) ? TRIPI_WHISPER_DTYPE_F16 : TRIPI_WHISPER_DTYPE_F32;
    }
    w->cfg.weight_dtype = dt;

    uint64_t c1_ne = 0ULL, c2_ne = 0ULL, epos_ne = 0ULL, emb_ne = 0ULL, dpos_ne = 0ULL;
    if (!wh_mul3_u64((uint64_t)D, (uint64_t)M, 3ULL, &c1_ne) ||
        !wh_mul3_u64((uint64_t)D, (uint64_t)D, 3ULL, &c2_ne) ||
        __builtin_mul_overflow((uint64_t)w->cfg.max_source_positions, (uint64_t)D, &epos_ne) ||
        __builtin_mul_overflow((uint64_t)V, (uint64_t)D, &emb_ne) ||
        __builtin_mul_overflow((uint64_t)w->cfg.max_target_positions, (uint64_t)D, &dpos_ne)) {
        tripi_st_close(st);
        set_err(err, err_cap, "Whisper SafeTensors tensor element count overflow");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }

    /* Load conv1 & conv2 */
    float *c1_raw = st_req_f32(st, "model.encoder.conv1.weight", c1_ne, false, err, err_cap);
    float *c2_raw = st_req_f32(st, "model.encoder.conv2.weight", c2_ne, false, err, err_cap);
    w->conv1_b    = st_req_f32(st, "model.encoder.conv1.bias", D, false, err, err_cap);
    w->conv2_b    = st_req_f32(st, "model.encoder.conv2.bias", D, false, err, err_cap);
    if (!c1_raw || !c2_raw || !w->conv1_b || !w->conv2_b) {
        free(c1_raw); free(c2_raw); tripi_st_close(st); return TRIPI_AUDIO_ERR_BACKEND_FAILED;
    }
    w->conv1_w = wh_pack_conv1d_k3(c1_raw, D, M);
    w->conv2_w = wh_pack_conv1d_k3(c2_raw, D, D);
    free(c1_raw);
    free(c2_raw);
    if (!w->conv1_w || !w->conv2_w) {
        tripi_st_close(st); set_err(err, err_cap, "OOM packing whisper conv1/conv2");
        return TRIPI_AUDIO_ERR_OOM;
    }

    if (t_epos) {
        w->enc_pos = st_req_f32(st, "model.encoder.embed_positions.weight",
                                epos_ne, false, err, err_cap);
    } else {
        w->enc_pos = wh_build_sinusoidal_pos(w->cfg.max_source_positions, D);
    }
    w->enc_ln_w = st_req_f32(st, "model.encoder.layer_norm.weight", D, false, err, err_cap);
    w->enc_ln_b = st_req_f32(st, "model.encoder.layer_norm.bias",   D, false, err, err_cap);
    if (!w->enc_pos || !w->enc_ln_w || !w->enc_ln_b) {
        tripi_st_close(st); return TRIPI_AUDIO_ERR_BACKEND_FAILED;
    }

    /* Encoder layers */
    w->enc_layers = (WhEncLayer *)calloc(w->cfg.n_enc_layers, sizeof(WhEncLayer));
    if (!w->enc_layers) { tripi_st_close(st); return TRIPI_AUDIO_ERR_OOM; }
    char kbuf[256];
    for (uint32_t i = 0; i < w->cfg.n_enc_layers; i++) {
        WhEncLayer *l = &w->enc_layers[i];
        snprintf(kbuf, sizeof(kbuf), "model.encoder.layers.%u.self_attn.q_proj.weight", i);
        if (st_req_mat(st, kbuf, D, D, dt, &l->q_w, err, err_cap) != 0) goto fail_st;
        snprintf(kbuf, sizeof(kbuf), "model.encoder.layers.%u.self_attn.k_proj.weight", i);
        if (st_req_mat(st, kbuf, D, D, dt, &l->k_w, err, err_cap) != 0) goto fail_st;
        snprintf(kbuf, sizeof(kbuf), "model.encoder.layers.%u.self_attn.v_proj.weight", i);
        if (st_req_mat(st, kbuf, D, D, dt, &l->v_w, err, err_cap) != 0) goto fail_st;
        snprintf(kbuf, sizeof(kbuf), "model.encoder.layers.%u.self_attn.out_proj.weight", i);
        if (st_req_mat(st, kbuf, D, D, dt, &l->o_w, err, err_cap) != 0) goto fail_st;

        snprintf(kbuf, sizeof(kbuf), "model.encoder.layers.%u.self_attn.q_proj.bias", i);
        l->q_b = st_req_f32(st, kbuf, D, true, err, err_cap);
        snprintf(kbuf, sizeof(kbuf), "model.encoder.layers.%u.self_attn.k_proj.bias", i);
        l->k_b = st_req_f32(st, kbuf, D, true, err, err_cap); /* Bias-free k_proj! */
        snprintf(kbuf, sizeof(kbuf), "model.encoder.layers.%u.self_attn.v_proj.bias", i);
        l->v_b = st_req_f32(st, kbuf, D, true, err, err_cap);
        snprintf(kbuf, sizeof(kbuf), "model.encoder.layers.%u.self_attn.out_proj.bias", i);
        l->o_b = st_req_f32(st, kbuf, D, true, err, err_cap);

        snprintf(kbuf, sizeof(kbuf), "model.encoder.layers.%u.self_attn_layer_norm.weight", i);
        l->attn_ln_w = st_req_f32(st, kbuf, D, false, err, err_cap);
        snprintf(kbuf, sizeof(kbuf), "model.encoder.layers.%u.self_attn_layer_norm.bias", i);
        l->attn_ln_b = st_req_f32(st, kbuf, D, false, err, err_cap);
        if (!l->attn_ln_w || !l->attn_ln_b) goto fail_st;

        snprintf(kbuf, sizeof(kbuf), "model.encoder.layers.%u.fc1.weight", i);
        if (st_req_mat(st, kbuf, EF, D, dt, &l->fc1_w, err, err_cap) != 0) goto fail_st;
        snprintf(kbuf, sizeof(kbuf), "model.encoder.layers.%u.fc1.bias", i);
        l->fc1_b = st_req_f32(st, kbuf, EF, false, err, err_cap);
        snprintf(kbuf, sizeof(kbuf), "model.encoder.layers.%u.fc2.weight", i);
        if (st_req_mat(st, kbuf, D, EF, dt, &l->fc2_w, err, err_cap) != 0) goto fail_st;
        snprintf(kbuf, sizeof(kbuf), "model.encoder.layers.%u.fc2.bias", i);
        l->fc2_b = st_req_f32(st, kbuf, D, false, err, err_cap);
        snprintf(kbuf, sizeof(kbuf), "model.encoder.layers.%u.final_layer_norm.weight", i);
        l->ffn_ln_w = st_req_f32(st, kbuf, D, false, err, err_cap);
        snprintf(kbuf, sizeof(kbuf), "model.encoder.layers.%u.final_layer_norm.bias", i);
        l->ffn_ln_b = st_req_f32(st, kbuf, D, false, err, err_cap);
        if (!l->fc1_b || !l->fc2_b || !l->ffn_ln_w || !l->ffn_ln_b) goto fail_st;
    }

    /* Decoder embeddings + weight-tied proj_out */
    w->dec_emb_f32 = st_req_f32(st, "model.decoder.embed_tokens.weight", emb_ne, false, err, err_cap);
    w->dec_pos     = st_req_f32(st, "model.decoder.embed_positions.weight",
                                dpos_ne, false, err, err_cap);
    w->dec_ln_w    = st_req_f32(st, "model.decoder.layer_norm.weight", D, false, err, err_cap);
    w->dec_ln_b    = st_req_f32(st, "model.decoder.layer_norm.bias",   D, false, err, err_cap);
    if (!w->dec_emb_f32 || !w->dec_pos || !w->dec_ln_w || !w->dec_ln_b) goto fail_st;

    const TriPiStTensor *t_proj = tripi_st_find(st, "proj_out.weight");
    if (!t_proj) t_proj = t_emb; /* Weight-tied proj_out! */
    if (wh_mat_from_st(&w->proj_out, t_proj, V, D, dt) != 0) {
        set_err(err, err_cap, "failed loading whisper proj_out / tied embed_tokens");
        goto fail_st;
    }

    /* Decoder layers */
    w->dec_layers = (WhDecLayer *)calloc(w->cfg.n_dec_layers, sizeof(WhDecLayer));
    if (!w->dec_layers) { set_err(err, err_cap, "OOM dec_layers"); goto fail_st; }
    for (uint32_t i = 0; i < w->cfg.n_dec_layers; i++) {
        WhDecLayer *l = &w->dec_layers[i];
        snprintf(kbuf, sizeof(kbuf), "model.decoder.layers.%u.self_attn.q_proj.weight", i);
        if (st_req_mat(st, kbuf, D, D, dt, &l->self_q_w, err, err_cap) != 0) goto fail_st;
        snprintf(kbuf, sizeof(kbuf), "model.decoder.layers.%u.self_attn.k_proj.weight", i);
        if (st_req_mat(st, kbuf, D, D, dt, &l->self_k_w, err, err_cap) != 0) goto fail_st;
        snprintf(kbuf, sizeof(kbuf), "model.decoder.layers.%u.self_attn.v_proj.weight", i);
        if (st_req_mat(st, kbuf, D, D, dt, &l->self_v_w, err, err_cap) != 0) goto fail_st;
        snprintf(kbuf, sizeof(kbuf), "model.decoder.layers.%u.self_attn.out_proj.weight", i);
        if (st_req_mat(st, kbuf, D, D, dt, &l->self_o_w, err, err_cap) != 0) goto fail_st;

        snprintf(kbuf, sizeof(kbuf), "model.decoder.layers.%u.self_attn.q_proj.bias", i);
        l->self_q_b = st_req_f32(st, kbuf, D, true, err, err_cap);
        snprintf(kbuf, sizeof(kbuf), "model.decoder.layers.%u.self_attn.k_proj.bias", i);
        l->self_k_b = st_req_f32(st, kbuf, D, true, err, err_cap);
        snprintf(kbuf, sizeof(kbuf), "model.decoder.layers.%u.self_attn.v_proj.bias", i);
        l->self_v_b = st_req_f32(st, kbuf, D, true, err, err_cap);
        snprintf(kbuf, sizeof(kbuf), "model.decoder.layers.%u.self_attn.out_proj.bias", i);
        l->self_o_b = st_req_f32(st, kbuf, D, true, err, err_cap);
        snprintf(kbuf, sizeof(kbuf), "model.decoder.layers.%u.self_attn_layer_norm.weight", i);
        l->self_ln_w = st_req_f32(st, kbuf, D, false, err, err_cap);
        snprintf(kbuf, sizeof(kbuf), "model.decoder.layers.%u.self_attn_layer_norm.bias", i);
        l->self_ln_b = st_req_f32(st, kbuf, D, false, err, err_cap);
        if (!l->self_ln_w || !l->self_ln_b) goto fail_st;

        snprintf(kbuf, sizeof(kbuf), "model.decoder.layers.%u.encoder_attn.q_proj.weight", i);
        if (st_req_mat(st, kbuf, D, D, dt, &l->cross_q_w, err, err_cap) != 0) goto fail_st;
        snprintf(kbuf, sizeof(kbuf), "model.decoder.layers.%u.encoder_attn.k_proj.weight", i);
        if (st_req_mat(st, kbuf, D, D, dt, &l->cross_k_w, err, err_cap) != 0) goto fail_st;
        snprintf(kbuf, sizeof(kbuf), "model.decoder.layers.%u.encoder_attn.v_proj.weight", i);
        if (st_req_mat(st, kbuf, D, D, dt, &l->cross_v_w, err, err_cap) != 0) goto fail_st;
        snprintf(kbuf, sizeof(kbuf), "model.decoder.layers.%u.encoder_attn.out_proj.weight", i);
        if (st_req_mat(st, kbuf, D, D, dt, &l->cross_o_w, err, err_cap) != 0) goto fail_st;

        snprintf(kbuf, sizeof(kbuf), "model.decoder.layers.%u.encoder_attn.q_proj.bias", i);
        l->cross_q_b = st_req_f32(st, kbuf, D, true, err, err_cap);
        snprintf(kbuf, sizeof(kbuf), "model.decoder.layers.%u.encoder_attn.k_proj.bias", i);
        l->cross_k_b = st_req_f32(st, kbuf, D, true, err, err_cap);
        snprintf(kbuf, sizeof(kbuf), "model.decoder.layers.%u.encoder_attn.v_proj.bias", i);
        l->cross_v_b = st_req_f32(st, kbuf, D, true, err, err_cap);
        snprintf(kbuf, sizeof(kbuf), "model.decoder.layers.%u.encoder_attn.out_proj.bias", i);
        l->cross_o_b = st_req_f32(st, kbuf, D, true, err, err_cap);
        snprintf(kbuf, sizeof(kbuf), "model.decoder.layers.%u.encoder_attn_layer_norm.weight", i);
        l->cross_ln_w = st_req_f32(st, kbuf, D, false, err, err_cap);
        snprintf(kbuf, sizeof(kbuf), "model.decoder.layers.%u.encoder_attn_layer_norm.bias", i);
        l->cross_ln_b = st_req_f32(st, kbuf, D, false, err, err_cap);
        if (!l->cross_ln_w || !l->cross_ln_b) goto fail_st;

        snprintf(kbuf, sizeof(kbuf), "model.decoder.layers.%u.fc1.weight", i);
        if (st_req_mat(st, kbuf, DF, D, dt, &l->fc1_w, err, err_cap) != 0) goto fail_st;
        snprintf(kbuf, sizeof(kbuf), "model.decoder.layers.%u.fc1.bias", i);
        l->fc1_b = st_req_f32(st, kbuf, DF, false, err, err_cap);
        snprintf(kbuf, sizeof(kbuf), "model.decoder.layers.%u.fc2.weight", i);
        if (st_req_mat(st, kbuf, D, DF, dt, &l->fc2_w, err, err_cap) != 0) goto fail_st;
        snprintf(kbuf, sizeof(kbuf), "model.decoder.layers.%u.fc2.bias", i);
        l->fc2_b = st_req_f32(st, kbuf, D, false, err, err_cap);
        snprintf(kbuf, sizeof(kbuf), "model.decoder.layers.%u.final_layer_norm.weight", i);
        l->ffn_ln_w = st_req_f32(st, kbuf, D, false, err, err_cap);
        snprintf(kbuf, sizeof(kbuf), "model.decoder.layers.%u.final_layer_norm.bias", i);
        l->ffn_ln_b = st_req_f32(st, kbuf, D, false, err, err_cap);
        if (!l->fc1_b || !l->fc2_b || !l->ffn_ln_w || !l->ffn_ln_b) goto fail_st;
    }

    tripi_st_close(st);

    w->vocab      = (char **)calloc(V, sizeof(char *));
    w->is_special = (uint8_t *)calloc(V, sizeof(uint8_t));
    if (!w->vocab || !w->is_special) return TRIPI_AUDIO_ERR_OOM;

    wh_load_hf_vocab_files(w, dir);
    wh_scan_vocab_specials(w);
    wh_apply_default_specials(w);
    return TRIPI_AUDIO_OK;

fail_st:
    tripi_st_close(st);
    return TRIPI_AUDIO_ERR_BACKEND_FAILED;
}

/* ============================================================================
 * whisper.cpp GGUF Loader
 * ============================================================================ */

static const TriPiGgufTensor *gg_find2(const TriPiGguf *g, const char *n1, const char *n2) {
    const TriPiGgufTensor *t = tripi_gguf_find_tensor(g, n1);
    if (!t && n2) t = tripi_gguf_find_tensor(g, n2);
    return t;
}

static float *gg_req_f32(const TriPiGguf *g, const char *n1, const char *n2,
                         size_t expect_ne, bool optional, char *err, size_t err_cap) {
    const TriPiGgufTensor *t = gg_find2(g, n1, n2);
    if (!t) {
        if (optional) return NULL;
        set_err(err, err_cap, "missing whisper GGUF tensor: %s", n1);
        return NULL;
    }
    uint64_t ne64 = 0ULL;
    if (!wh_gguf_tensor_nelems(t, &ne64) || ne64 > (uint64_t)(SIZE_MAX / sizeof(float))) {
        set_err(err, err_cap, "whisper GGUF tensor %s has invalid shape", n1);
        return NULL;
    }
    size_t ne = (size_t)ne64;
    if (expect_ne > 0u && ne != expect_ne) {
        set_err(err, err_cap, "whisper GGUF tensor %s has %zu elems (expected %zu)", n1, ne, expect_ne);
        return NULL;
    }
    size_t alloc_bytes = 0u;
    if (__builtin_mul_overflow(ne, sizeof(float), &alloc_bytes)) {
        set_err(err, err_cap, "whisper GGUF tensor %s allocation size overflow", n1);
        return NULL;
    }
    float *out = (float *)wh_aligned_alloc(alloc_bytes);
    if (!out) { set_err(err, err_cap, "OOM decoding %s", n1); return NULL; }
    if (tripi_gguf_dequant_f32(t, out) != 0) {
        free(out);
        set_err(err, err_cap, "failed dequantizing %s", n1);
        return NULL;
    }
    return out;
}

static int gg_req_mat(const TriPiGguf *g, const char *n1, const char *n2,
                      uint32_t rows, uint32_t cols, TriPiWhisperWeightDtype dt,
                      WhMat *out, char *err, size_t err_cap) {
    const TriPiGgufTensor *t = gg_find2(g, n1, n2);
    if (!t) {
        set_err(err, err_cap, "missing whisper GGUF matrix: %s", n1);
        return -1;
    }
    if (wh_mat_from_gguf(out, t, rows, cols, dt) != 0) {
        set_err(err, err_cap, "failed loading whisper GGUF matrix %s [%u, %u]", n1, rows, cols);
        return -1;
    }
    return 0;
}

static TriPiAudioError wh_load_gguf(TriPiWhisper *w, const char *path,
                                    TriPiWhisperWeightDtype req_dt,
                                    char *err, size_t err_cap) {
    TriPiGguf *g = tripi_gguf_open(path);
    if (!g) {
        set_err(err, err_cap, "tripi_gguf_open failed on '%s'", path);
        return TRIPI_AUDIO_ERR_BACKEND_FAILED;
    }
    if (tripi_hash_gguf_model(g, 0, w->sha256) != 0) {
        (void)tripi_sha256_file_fast(path, w->sha256);
    }

    w->cfg.eos_id             = -1;
    w->cfg.bos_id             = -1;
    w->cfg.sot_id             = -1;
    w->cfg.pad_id             = -1;
    w->cfg.translate_id       = -1;
    w->cfg.transcribe_id      = -1;
    w->cfg.sot_lm_id          = -1;
    w->cfg.sot_prev_id        = -1;
    w->cfg.no_speech_id       = -1;
    w->cfg.no_timestamps_id   = -1;
    w->cfg.timestamp_begin_id = -1;
    w->cfg.model_format       = TRIPI_WHISPER_FMT_GGUF;

    const TriPiGgufTensor *t_conv1 = gg_find2(g, "encoder.conv1.weight", "model.encoder.conv1.weight");
    const TriPiGgufTensor *t_emb   = gg_find2(g, "decoder.token_embedding.weight", "decoder.token_embd.weight");
    if (!t_emb) t_emb = tripi_gguf_find_tensor(g, "model.decoder.embed_tokens.weight");
    const TriPiGgufTensor *t_dpos  = gg_find2(g, "decoder.positional_embedding", "model.decoder.embed_positions.weight");
    const TriPiGgufTensor *t_epos  = gg_find2(g, "encoder.positional_embedding", "model.encoder.embed_positions.weight");

    if (!t_conv1 || !t_emb || !t_dpos) {
        tripi_gguf_close(g);
        set_err(err, err_cap, "GGUF file missing Whisper encoder.conv1 / decoder.token_embedding / positional_embedding");
        return TRIPI_AUDIO_ERR_BACKEND_FAILED;
    }

    if (t_emb->ndims < 2u || t_dpos->ndims < 2u ||
        (t_epos && t_epos->ndims < 2u) ||
        t_emb->dims[0] == 0ULL || t_emb->dims[0] > WH_MAX_D_MODEL ||
        t_emb->dims[1] == 0ULL || t_emb->dims[1] > WH_MAX_VOCAB ||
        t_dpos->dims[1] == 0ULL || t_dpos->dims[1] > WH_MAX_TGT_POS ||
        (t_epos && (t_epos->dims[1] == 0ULL || t_epos->dims[1] > WH_MAX_SRC_POS))) {
        tripi_gguf_close(g);
        set_err(err, err_cap, "invalid Whisper GGUF embedding/positional tensor shape");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }

    /* In GGUF, dims are innermost-first:
     *   conv1 [3, n_mels, d_model] -> dims[0]=3, dims[1]=n_mels, dims[2]=d_model
     *   emb   [d_model, vocab_size] -> dims[0]=d_model, dims[1]=vocab_size */
    uint32_t inf_d = (uint32_t)t_emb->dims[0];
    uint32_t inf_v = (uint32_t)t_emb->dims[1];
    uint32_t inf_m = (t_conv1->ndims >= 3 && t_conv1->dims[1] > 0ULL && t_conv1->dims[1] <= WH_MAX_N_MELS)
                         ? (uint32_t)t_conv1->dims[1] : 80u;
    uint32_t inf_s = (t_epos && t_epos->dims[1] > 0ULL && t_epos->dims[1] <= WH_MAX_SRC_POS)
                         ? (uint32_t)t_epos->dims[1] : 1500u;
    uint32_t inf_t = (uint32_t)t_dpos->dims[1];

    int64_t kv_d     = tripi_gguf_get_i64(g, "whisper.n_audio_state",
                       tripi_gguf_get_i64(g, "whisper.embedding_length", (int64_t)inf_d));
    int64_t kv_v     = tripi_gguf_get_i64(g, "whisper.n_vocab", (int64_t)inf_v);
    int64_t kv_m     = tripi_gguf_get_i64(g, "whisper.n_mels",
                       tripi_gguf_get_i64(g, "whisper.num_mel_bins", (int64_t)inf_m));
    int64_t kv_s     = tripi_gguf_get_i64(g, "whisper.n_audio_ctx", (int64_t)inf_s);
    int64_t kv_t     = tripi_gguf_get_i64(g, "whisper.n_text_ctx", (int64_t)inf_t);
    int64_t kv_eh    = tripi_gguf_get_i64(g, "whisper.n_audio_head",
                       tripi_gguf_get_i64(g, "whisper.attention.head_count", 12));
    int64_t kv_dh    = tripi_gguf_get_i64(g, "whisper.n_text_head", kv_eh);
    int64_t kv_el    = tripi_gguf_get_i64(g, "whisper.n_audio_layer",
                       tripi_gguf_get_i64(g, "whisper.encoder.block_count", 0));
    int64_t kv_dl    = tripi_gguf_get_i64(g, "whisper.n_text_layer",
                       tripi_gguf_get_i64(g, "whisper.decoder.block_count", 0));

    if (kv_d <= 0 || kv_d > (int64_t)WH_MAX_D_MODEL ||
        kv_v <= 0 || kv_v > (int64_t)WH_MAX_VOCAB ||
        kv_m <= 0 || kv_m > (int64_t)WH_MAX_N_MELS ||
        kv_s <= 0 || kv_s > (int64_t)WH_MAX_SRC_POS ||
        kv_t <= 0 || kv_t > (int64_t)WH_MAX_TGT_POS ||
        kv_eh <= 0 || kv_eh > (int64_t)WH_MAX_HEADS ||
        kv_dh <= 0 || kv_dh > (int64_t)WH_MAX_HEADS ||
        kv_el < 0 || kv_el > (int64_t)WH_MAX_LAYERS ||
        kv_dl < 0 || kv_dl > (int64_t)WH_MAX_LAYERS) {
        tripi_gguf_close(g);
        set_err(err, err_cap, "invalid Whisper GGUF metadata dimensions");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }

    w->cfg.d_model              = (uint32_t)kv_d;
    w->cfg.vocab_size           = (uint32_t)kv_v;
    w->cfg.n_mels               = (uint32_t)kv_m;
    w->cfg.max_source_positions = (uint32_t)kv_s;
    w->cfg.max_target_positions = (uint32_t)kv_t;
    w->cfg.n_enc_heads          = (uint32_t)kv_eh;
    w->cfg.n_dec_heads          = (uint32_t)kv_dh;
    w->cfg.n_enc_layers         = (uint32_t)kv_el;
    w->cfg.n_dec_layers         = (uint32_t)kv_dl;

    if (w->cfg.n_enc_layers == 0u) {
        char tb1[128], tb2[128];
        for (;;) {
            snprintf(tb1, sizeof(tb1), "encoder.blocks.%u.mlp.0.weight", w->cfg.n_enc_layers);
            snprintf(tb2, sizeof(tb2), "model.encoder.layers.%u.fc1.weight", w->cfg.n_enc_layers);
            if (!gg_find2(g, tb1, tb2)) break;
            if (w->cfg.n_enc_layers >= WH_MAX_LAYERS) {
                tripi_gguf_close(g);
                set_err(err, err_cap, "too many Whisper encoder layers");
                return TRIPI_AUDIO_ERR_INVALID_ARG;
            }
            w->cfg.n_enc_layers++;
        }
    }
    if (w->cfg.n_dec_layers == 0u) {
        char tb1[128], tb2[128];
        for (;;) {
            snprintf(tb1, sizeof(tb1), "decoder.blocks.%u.mlp.0.weight", w->cfg.n_dec_layers);
            snprintf(tb2, sizeof(tb2), "model.decoder.layers.%u.fc1.weight", w->cfg.n_dec_layers);
            if (!gg_find2(g, tb1, tb2)) break;
            if (w->cfg.n_dec_layers >= WH_MAX_LAYERS) {
                tripi_gguf_close(g);
                set_err(err, err_cap, "too many Whisper decoder layers");
                return TRIPI_AUDIO_ERR_INVALID_ARG;
            }
            w->cfg.n_dec_layers++;
        }
    }

    const TriPiGgufTensor *t_ef1 = gg_find2(g, "encoder.blocks.0.mlp.0.weight",
                                               "model.encoder.layers.0.fc1.weight");
    const TriPiGgufTensor *t_df1 = gg_find2(g, "decoder.blocks.0.mlp.0.weight",
                                               "model.decoder.layers.0.fc1.weight");
    if (t_ef1 && t_ef1->ndims >= 2u) {
        if (t_ef1->dims[1] == 0ULL || t_ef1->dims[1] > WH_MAX_FFN_DIM) {
            tripi_gguf_close(g);
            set_err(err, err_cap, "invalid Whisper GGUF encoder FFN dim");
            return TRIPI_AUDIO_ERR_INVALID_ARG;
        }
        w->cfg.enc_ffn_dim = (uint32_t)t_ef1->dims[1];
    } else if (__builtin_mul_overflow(w->cfg.d_model, 4u, &w->cfg.enc_ffn_dim) ||
               w->cfg.enc_ffn_dim > WH_MAX_FFN_DIM) {
        tripi_gguf_close(g);
        set_err(err, err_cap, "Whisper GGUF encoder FFN dim overflow");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    if (t_df1 && t_df1->ndims >= 2u) {
        if (t_df1->dims[1] == 0ULL || t_df1->dims[1] > WH_MAX_FFN_DIM) {
            tripi_gguf_close(g);
            set_err(err, err_cap, "invalid Whisper GGUF decoder FFN dim");
            return TRIPI_AUDIO_ERR_INVALID_ARG;
        }
        w->cfg.dec_ffn_dim = (uint32_t)t_df1->dims[1];
    } else if (__builtin_mul_overflow(w->cfg.d_model, 4u, &w->cfg.dec_ffn_dim) ||
               w->cfg.dec_ffn_dim > WH_MAX_FFN_DIM) {
        tripi_gguf_close(g);
        set_err(err, err_cap, "Whisper GGUF decoder FFN dim overflow");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }

    if (w->cfg.n_enc_layers == 0u || w->cfg.n_dec_layers == 0u ||
        w->cfg.d_model == 0u || w->cfg.n_enc_heads == 0u || w->cfg.n_dec_heads == 0u ||
        w->cfg.enc_ffn_dim == 0u || w->cfg.dec_ffn_dim == 0u ||
        (w->cfg.d_model % w->cfg.n_enc_heads) != 0u ||
        (w->cfg.d_model % w->cfg.n_dec_heads) != 0u) {
        tripi_gguf_close(g);
        set_err(err, err_cap, "invalid Whisper GGUF architecture dims");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }

    const uint32_t D  = w->cfg.d_model;
    const uint32_t M  = w->cfg.n_mels;
    const uint32_t EF = w->cfg.enc_ffn_dim;
    const uint32_t DF = w->cfg.dec_ffn_dim;
    const uint32_t V  = w->cfg.vocab_size;

    TriPiWhisperWeightDtype dt = req_dt;
    if (dt == TRIPI_WHISPER_DTYPE_AUTO) {
        if (t_emb->ggml_type == 1) dt = TRIPI_WHISPER_DTYPE_F16;
        else if (t_emb->ggml_type == 8) dt = TRIPI_WHISPER_DTYPE_Q8_0;
        else dt = TRIPI_WHISPER_DTYPE_F32;
    }
    w->cfg.weight_dtype = dt;

    size_t c1_ne = 0u, c2_ne = 0u, epos_ne = 0u, dpos_ne = 0u;
    if (!wh_mul3_size((size_t)D, (size_t)M, 3u, &c1_ne) ||
        !wh_mul3_size((size_t)D, (size_t)D, 3u, &c2_ne) ||
        __builtin_mul_overflow((size_t)w->cfg.max_source_positions, (size_t)D, &epos_ne) ||
        __builtin_mul_overflow((size_t)w->cfg.max_target_positions, (size_t)D, &dpos_ne)) {
        tripi_gguf_close(g);
        set_err(err, err_cap, "Whisper GGUF tensor element count overflow");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }

    float *c1_raw = gg_req_f32(g, "encoder.conv1.weight", "model.encoder.conv1.weight", c1_ne, false, err, err_cap);
    float *c2_raw = gg_req_f32(g, "encoder.conv2.weight", "model.encoder.conv2.weight", c2_ne, false, err, err_cap);
    w->conv1_b    = gg_req_f32(g, "encoder.conv1.bias",   "model.encoder.conv1.bias",   D, false, err, err_cap);
    w->conv2_b    = gg_req_f32(g, "encoder.conv2.bias",   "model.encoder.conv2.bias",   D, false, err, err_cap);
    if (!c1_raw || !c2_raw || !w->conv1_b || !w->conv2_b) {
        free(c1_raw); free(c2_raw); tripi_gguf_close(g); return TRIPI_AUDIO_ERR_BACKEND_FAILED;
    }
    w->conv1_w = wh_pack_conv1d_k3(c1_raw, D, M);
    w->conv2_w = wh_pack_conv1d_k3(c2_raw, D, D);
    free(c1_raw); free(c2_raw);
    if (!w->conv1_w || !w->conv2_w) { tripi_gguf_close(g); return TRIPI_AUDIO_ERR_OOM; }

    if (t_epos) {
        w->enc_pos = gg_req_f32(g, "encoder.positional_embedding", "model.encoder.embed_positions.weight",
                                epos_ne, false, err, err_cap);
    } else {
        w->enc_pos = wh_build_sinusoidal_pos(w->cfg.max_source_positions, D);
    }
    w->enc_ln_w = gg_req_f32(g, "encoder.ln_post.weight", "model.encoder.layer_norm.weight", D, false, err, err_cap);
    w->enc_ln_b = gg_req_f32(g, "encoder.ln_post.bias",   "model.encoder.layer_norm.bias",   D, false, err, err_cap);
    if (!w->enc_pos || !w->enc_ln_w || !w->enc_ln_b) goto fail_gg;

    w->enc_layers = (WhEncLayer *)calloc(w->cfg.n_enc_layers, sizeof(WhEncLayer));
    if (!w->enc_layers) goto fail_gg;
    char k1[192], k2[192];
    for (uint32_t i = 0; i < w->cfg.n_enc_layers; i++) {
        WhEncLayer *l = &w->enc_layers[i];
        snprintf(k1, sizeof(k1), "encoder.blocks.%u.attn.query.weight", i);
        snprintf(k2, sizeof(k2), "model.encoder.layers.%u.self_attn.q_proj.weight", i);
        if (gg_req_mat(g, k1, k2, D, D, dt, &l->q_w, err, err_cap) != 0) goto fail_gg;
        snprintf(k1, sizeof(k1), "encoder.blocks.%u.attn.key.weight", i);
        snprintf(k2, sizeof(k2), "model.encoder.layers.%u.self_attn.k_proj.weight", i);
        if (gg_req_mat(g, k1, k2, D, D, dt, &l->k_w, err, err_cap) != 0) goto fail_gg;
        snprintf(k1, sizeof(k1), "encoder.blocks.%u.attn.value.weight", i);
        snprintf(k2, sizeof(k2), "model.encoder.layers.%u.self_attn.v_proj.weight", i);
        if (gg_req_mat(g, k1, k2, D, D, dt, &l->v_w, err, err_cap) != 0) goto fail_gg;
        snprintf(k1, sizeof(k1), "encoder.blocks.%u.attn.out.weight", i);
        snprintf(k2, sizeof(k2), "model.encoder.layers.%u.self_attn.out_proj.weight", i);
        if (gg_req_mat(g, k1, k2, D, D, dt, &l->o_w, err, err_cap) != 0) goto fail_gg;

        snprintf(k1, sizeof(k1), "encoder.blocks.%u.attn.query.bias", i);
        snprintf(k2, sizeof(k2), "model.encoder.layers.%u.self_attn.q_proj.bias", i);
        l->q_b = gg_req_f32(g, k1, k2, D, true, err, err_cap);
        snprintf(k1, sizeof(k1), "encoder.blocks.%u.attn.key.bias", i);
        snprintf(k2, sizeof(k2), "model.encoder.layers.%u.self_attn.k_proj.bias", i);
        l->k_b = gg_req_f32(g, k1, k2, D, true, err, err_cap);
        snprintf(k1, sizeof(k1), "encoder.blocks.%u.attn.value.bias", i);
        snprintf(k2, sizeof(k2), "model.encoder.layers.%u.self_attn.v_proj.bias", i);
        l->v_b = gg_req_f32(g, k1, k2, D, true, err, err_cap);
        snprintf(k1, sizeof(k1), "encoder.blocks.%u.attn.out.bias", i);
        snprintf(k2, sizeof(k2), "model.encoder.layers.%u.self_attn.out_proj.bias", i);
        l->o_b = gg_req_f32(g, k1, k2, D, true, err, err_cap);

        snprintf(k1, sizeof(k1), "encoder.blocks.%u.attn_ln.weight", i);
        snprintf(k2, sizeof(k2), "model.encoder.layers.%u.self_attn_layer_norm.weight", i);
        l->attn_ln_w = gg_req_f32(g, k1, k2, D, false, err, err_cap);
        snprintf(k1, sizeof(k1), "encoder.blocks.%u.attn_ln.bias", i);
        snprintf(k2, sizeof(k2), "model.encoder.layers.%u.self_attn_layer_norm.bias", i);
        l->attn_ln_b = gg_req_f32(g, k1, k2, D, false, err, err_cap);
        if (!l->attn_ln_w || !l->attn_ln_b) goto fail_gg;

        snprintf(k1, sizeof(k1), "encoder.blocks.%u.mlp.0.weight", i);
        snprintf(k2, sizeof(k2), "model.encoder.layers.%u.fc1.weight", i);
        if (gg_req_mat(g, k1, k2, EF, D, dt, &l->fc1_w, err, err_cap) != 0) goto fail_gg;
        snprintf(k1, sizeof(k1), "encoder.blocks.%u.mlp.0.bias", i);
        snprintf(k2, sizeof(k2), "model.encoder.layers.%u.fc1.bias", i);
        l->fc1_b = gg_req_f32(g, k1, k2, EF, false, err, err_cap);
        snprintf(k1, sizeof(k1), "encoder.blocks.%u.mlp.2.weight", i);
        snprintf(k2, sizeof(k2), "model.encoder.layers.%u.fc2.weight", i);
        if (gg_req_mat(g, k1, k2, D, EF, dt, &l->fc2_w, err, err_cap) != 0) goto fail_gg;
        snprintf(k1, sizeof(k1), "encoder.blocks.%u.mlp.2.bias", i);
        snprintf(k2, sizeof(k2), "model.encoder.layers.%u.fc2.bias", i);
        l->fc2_b = gg_req_f32(g, k1, k2, D, false, err, err_cap);
        snprintf(k1, sizeof(k1), "encoder.blocks.%u.mlp_ln.weight", i);
        snprintf(k2, sizeof(k2), "model.encoder.layers.%u.final_layer_norm.weight", i);
        l->ffn_ln_w = gg_req_f32(g, k1, k2, D, false, err, err_cap);
        snprintf(k1, sizeof(k1), "encoder.blocks.%u.mlp_ln.bias", i);
        snprintf(k2, sizeof(k2), "model.encoder.layers.%u.final_layer_norm.bias", i);
        l->ffn_ln_b = gg_req_f32(g, k1, k2, D, false, err, err_cap);
        if (!l->fc1_b || !l->fc2_b || !l->ffn_ln_w || !l->ffn_ln_b) goto fail_gg;
    }

    uint64_t emb_want_ne = 0ULL, emb_got_ne = 0ULL;
    size_t emb_bytes = 0u;
    if (__builtin_mul_overflow((uint64_t)V, (uint64_t)D, &emb_want_ne) ||
        emb_want_ne > (uint64_t)SIZE_MAX ||
        __builtin_mul_overflow((size_t)emb_want_ne, sizeof(float), &emb_bytes) ||
        !wh_gguf_tensor_nelems(t_emb, &emb_got_ne) ||
        emb_got_ne != emb_want_ne) {
        set_err(err, err_cap, "whisper GGUF token_embedding element count mismatch");
        goto fail_gg;
    }
    w->dec_emb_f32 = (float *)wh_aligned_alloc(emb_bytes);
    if (!w->dec_emb_f32 || tripi_gguf_dequant_f32(t_emb, w->dec_emb_f32) != 0) goto fail_gg;
    if (wh_mat_from_gguf(&w->proj_out, t_emb, V, D, dt) != 0) goto fail_gg;
    w->dec_pos  = gg_req_f32(g, "decoder.positional_embedding", "model.decoder.embed_positions.weight",
                             dpos_ne, false, err, err_cap);
    w->dec_ln_w = gg_req_f32(g, "decoder.ln.weight", "model.decoder.layer_norm.weight", D, false, err, err_cap);
    w->dec_ln_b = gg_req_f32(g, "decoder.ln.bias",   "model.decoder.layer_norm.bias",   D, false, err, err_cap);
    if (!w->dec_pos || !w->dec_ln_w || !w->dec_ln_b) goto fail_gg;

    w->dec_layers = (WhDecLayer *)calloc(w->cfg.n_dec_layers, sizeof(WhDecLayer));
    if (!w->dec_layers) goto fail_gg;
    for (uint32_t i = 0; i < w->cfg.n_dec_layers; i++) {
        WhDecLayer *l = &w->dec_layers[i];
        snprintf(k1, sizeof(k1), "decoder.blocks.%u.attn.query.weight", i);
        snprintf(k2, sizeof(k2), "model.decoder.layers.%u.self_attn.q_proj.weight", i);
        if (gg_req_mat(g, k1, k2, D, D, dt, &l->self_q_w, err, err_cap) != 0) goto fail_gg;
        snprintf(k1, sizeof(k1), "decoder.blocks.%u.attn.key.weight", i);
        snprintf(k2, sizeof(k2), "model.decoder.layers.%u.self_attn.k_proj.weight", i);
        if (gg_req_mat(g, k1, k2, D, D, dt, &l->self_k_w, err, err_cap) != 0) goto fail_gg;
        snprintf(k1, sizeof(k1), "decoder.blocks.%u.attn.value.weight", i);
        snprintf(k2, sizeof(k2), "model.decoder.layers.%u.self_attn.v_proj.weight", i);
        if (gg_req_mat(g, k1, k2, D, D, dt, &l->self_v_w, err, err_cap) != 0) goto fail_gg;
        snprintf(k1, sizeof(k1), "decoder.blocks.%u.attn.out.weight", i);
        snprintf(k2, sizeof(k2), "model.decoder.layers.%u.self_attn.out_proj.weight", i);
        if (gg_req_mat(g, k1, k2, D, D, dt, &l->self_o_w, err, err_cap) != 0) goto fail_gg;

        snprintf(k1, sizeof(k1), "decoder.blocks.%u.attn.query.bias", i);
        snprintf(k2, sizeof(k2), "model.decoder.layers.%u.self_attn.q_proj.bias", i);
        l->self_q_b = gg_req_f32(g, k1, k2, D, true, err, err_cap);
        snprintf(k1, sizeof(k1), "decoder.blocks.%u.attn.key.bias", i);
        snprintf(k2, sizeof(k2), "model.decoder.layers.%u.self_attn.k_proj.bias", i);
        l->self_k_b = gg_req_f32(g, k1, k2, D, true, err, err_cap);
        snprintf(k1, sizeof(k1), "decoder.blocks.%u.attn.value.bias", i);
        snprintf(k2, sizeof(k2), "model.decoder.layers.%u.self_attn.v_proj.bias", i);
        l->self_v_b = gg_req_f32(g, k1, k2, D, true, err, err_cap);
        snprintf(k1, sizeof(k1), "decoder.blocks.%u.attn.out.bias", i);
        snprintf(k2, sizeof(k2), "model.decoder.layers.%u.self_attn.out_proj.bias", i);
        l->self_o_b = gg_req_f32(g, k1, k2, D, true, err, err_cap);
        snprintf(k1, sizeof(k1), "decoder.blocks.%u.attn_ln.weight", i);
        snprintf(k2, sizeof(k2), "model.decoder.layers.%u.self_attn_layer_norm.weight", i);
        l->self_ln_w = gg_req_f32(g, k1, k2, D, false, err, err_cap);
        snprintf(k1, sizeof(k1), "decoder.blocks.%u.attn_ln.bias", i);
        snprintf(k2, sizeof(k2), "model.decoder.layers.%u.self_attn_layer_norm.bias", i);
        l->self_ln_b = gg_req_f32(g, k1, k2, D, false, err, err_cap);
        if (!l->self_ln_w || !l->self_ln_b) goto fail_gg;

        snprintf(k1, sizeof(k1), "decoder.blocks.%u.cross_attn.query.weight", i);
        snprintf(k2, sizeof(k2), "model.decoder.layers.%u.encoder_attn.q_proj.weight", i);
        if (gg_req_mat(g, k1, k2, D, D, dt, &l->cross_q_w, err, err_cap) != 0) goto fail_gg;
        snprintf(k1, sizeof(k1), "decoder.blocks.%u.cross_attn.key.weight", i);
        snprintf(k2, sizeof(k2), "model.decoder.layers.%u.encoder_attn.k_proj.weight", i);
        if (gg_req_mat(g, k1, k2, D, D, dt, &l->cross_k_w, err, err_cap) != 0) goto fail_gg;
        snprintf(k1, sizeof(k1), "decoder.blocks.%u.cross_attn.value.weight", i);
        snprintf(k2, sizeof(k2), "model.decoder.layers.%u.encoder_attn.v_proj.weight", i);
        if (gg_req_mat(g, k1, k2, D, D, dt, &l->cross_v_w, err, err_cap) != 0) goto fail_gg;
        snprintf(k1, sizeof(k1), "decoder.blocks.%u.cross_attn.out.weight", i);
        snprintf(k2, sizeof(k2), "model.decoder.layers.%u.encoder_attn.out_proj.weight", i);
        if (gg_req_mat(g, k1, k2, D, D, dt, &l->cross_o_w, err, err_cap) != 0) goto fail_gg;

        snprintf(k1, sizeof(k1), "decoder.blocks.%u.cross_attn.query.bias", i);
        snprintf(k2, sizeof(k2), "model.decoder.layers.%u.encoder_attn.q_proj.bias", i);
        l->cross_q_b = gg_req_f32(g, k1, k2, D, true, err, err_cap);
        snprintf(k1, sizeof(k1), "decoder.blocks.%u.cross_attn.key.bias", i);
        snprintf(k2, sizeof(k2), "model.decoder.layers.%u.encoder_attn.k_proj.bias", i);
        l->cross_k_b = gg_req_f32(g, k1, k2, D, true, err, err_cap);
        snprintf(k1, sizeof(k1), "decoder.blocks.%u.cross_attn.value.bias", i);
        snprintf(k2, sizeof(k2), "model.decoder.layers.%u.encoder_attn.v_proj.bias", i);
        l->cross_v_b = gg_req_f32(g, k1, k2, D, true, err, err_cap);
        snprintf(k1, sizeof(k1), "decoder.blocks.%u.cross_attn.out.bias", i);
        snprintf(k2, sizeof(k2), "model.decoder.layers.%u.encoder_attn.out_proj.bias", i);
        l->cross_o_b = gg_req_f32(g, k1, k2, D, true, err, err_cap);
        snprintf(k1, sizeof(k1), "decoder.blocks.%u.cross_attn_ln.weight", i);
        snprintf(k2, sizeof(k2), "model.decoder.layers.%u.encoder_attn_layer_norm.weight", i);
        l->cross_ln_w = gg_req_f32(g, k1, k2, D, false, err, err_cap);
        snprintf(k1, sizeof(k1), "decoder.blocks.%u.cross_attn_ln.bias", i);
        snprintf(k2, sizeof(k2), "model.decoder.layers.%u.encoder_attn_layer_norm.bias", i);
        l->cross_ln_b = gg_req_f32(g, k1, k2, D, false, err, err_cap);
        if (!l->cross_ln_w || !l->cross_ln_b) goto fail_gg;

        snprintf(k1, sizeof(k1), "decoder.blocks.%u.mlp.0.weight", i);
        snprintf(k2, sizeof(k2), "model.decoder.layers.%u.fc1.weight", i);
        if (gg_req_mat(g, k1, k2, DF, D, dt, &l->fc1_w, err, err_cap) != 0) goto fail_gg;
        snprintf(k1, sizeof(k1), "decoder.blocks.%u.mlp.0.bias", i);
        snprintf(k2, sizeof(k2), "model.decoder.layers.%u.fc1.bias", i);
        l->fc1_b = gg_req_f32(g, k1, k2, DF, false, err, err_cap);
        snprintf(k1, sizeof(k1), "decoder.blocks.%u.mlp.2.weight", i);
        snprintf(k2, sizeof(k2), "model.decoder.layers.%u.fc2.weight", i);
        if (gg_req_mat(g, k1, k2, D, DF, dt, &l->fc2_w, err, err_cap) != 0) goto fail_gg;
        snprintf(k1, sizeof(k1), "decoder.blocks.%u.mlp.2.bias", i);
        snprintf(k2, sizeof(k2), "model.decoder.layers.%u.fc2.bias", i);
        l->fc2_b = gg_req_f32(g, k1, k2, D, false, err, err_cap);
        snprintf(k1, sizeof(k1), "decoder.blocks.%u.mlp_ln.weight", i);
        snprintf(k2, sizeof(k2), "model.decoder.layers.%u.final_layer_norm.weight", i);
        l->ffn_ln_w = gg_req_f32(g, k1, k2, D, false, err, err_cap);
        snprintf(k1, sizeof(k1), "decoder.blocks.%u.mlp_ln.bias", i);
        snprintf(k2, sizeof(k2), "model.decoder.layers.%u.final_layer_norm.bias", i);
        l->ffn_ln_b = gg_req_f32(g, k1, k2, D, false, err, err_cap);
        if (!l->fc1_b || !l->fc2_b || !l->ffn_ln_w || !l->ffn_ln_b) goto fail_gg;
    }

    w->vocab      = (char **)calloc(V, sizeof(char *));
    w->is_special = (uint8_t *)calloc(V, sizeof(uint8_t));
    if (!w->vocab || !w->is_special) goto fail_gg;

    const TriPiGgufKv *kv_tok = tripi_gguf_find_kv(g, "tokenizer.ggml.tokens");
    if (kv_tok && kv_tok->vtype == TRIPI_GGUF_TYPE_ARRAY &&
        kv_tok->v.arr.elem_type == TRIPI_GGUF_TYPE_STRING) {
        uint64_t nt = kv_tok->v.arr.count < V ? kv_tok->v.arr.count : V;
        for (uint64_t i = 0; i < nt; i++) {
            const TriPiGgufStr *s = &kv_tok->v.arr.data.strs[i];
            char *cp = (char *)malloc((size_t)s->len + 1u);
            if (cp) {
                memcpy(cp, s->data, s->len);
                cp[s->len] = '\0';
                w->vocab[i] = cp;
            }
        }
    }
    int64_t g_eos = tripi_gguf_get_i64(g, "tokenizer.ggml.eos_token_id", -1);
    if (g_eos >= 0) w->cfg.eos_id = (int32_t)g_eos;
    int64_t g_bos = tripi_gguf_get_i64(g, "tokenizer.ggml.bos_token_id", -1);
    if (g_bos >= 0) w->cfg.bos_id = (int32_t)g_bos;

    tripi_gguf_close(g);

    wh_scan_vocab_specials(w);
    wh_apply_default_specials(w);
    return TRIPI_AUDIO_OK;

fail_gg:
    tripi_gguf_close(g);
    return TRIPI_AUDIO_ERR_BACKEND_FAILED;
}

/* ============================================================================
 * Public Loader & Metadata API
 * ============================================================================ */

static bool ends_with_ci(const char *s, const char *suf) {
    size_t sl = strlen(s), fl = strlen(suf);
    if (sl < fl) return false;
    for (size_t i = 0; i < fl; i++) {
        if (tolower((unsigned char)s[sl - fl + i]) != tolower((unsigned char)suf[i])) return false;
    }
    return true;
}

TriPiAudioError tripi_whisper_load(const char *path,
                                   const TriPiWhisperLoadOptions *opts,
                                   TriPiWhisper **out_whisper,
                                   char *err,
                                   size_t err_cap) {
    if (!path || !path[0] || !out_whisper) {
        set_err(err, err_cap, "invalid arguments to tripi_whisper_load");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    *out_whisper = NULL;

    TriPiWhisperLoadOptions lopt;
    if (opts) lopt = *opts;
    else tripi_whisper_load_options_default(&lopt);

    TriPiWhisper *w = (TriPiWhisper *)calloc(1, sizeof(TriPiWhisper));
    if (!w) {
        set_err(err, err_cap, "OOM allocating TriPiWhisper");
        return TRIPI_AUDIO_ERR_OOM;
    }
    wh_init_gpt2_byte_tables(w);

    /* Derive sanitized model_id */
    const char *mid = lopt.model_id;
    char base_buf[TRIPI_AUDIO_MODEL_ID_MAX];
    if (!mid || !mid[0]) {
        const char *end = path + strlen(path);
        while (end > path && end[-1] == '/') end--;
        const char *start = end;
        while (start > path && start[-1] != '/') start--;
        size_t blen = (size_t)(end - start);
        if (blen >= sizeof(base_buf)) blen = sizeof(base_buf) - 1u;
        size_t o = 0;
        for (size_t i = 0; i < blen && o + 1u < sizeof(base_buf); i++) {
            unsigned char c = (unsigned char)start[i];
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.') {
                base_buf[o++] = (char)c;
            } else {
                base_buf[o++] = '_';
            }
        }
        base_buf[o] = '\0';
        mid = o > 0u ? base_buf : "whisper";
    }
    snprintf(w->model_id, sizeof(w->model_id), "%s", mid);

    if (lopt.executor) {
        w->executor = lopt.executor;
        w->owns_executor = false;
    } else if (lopt.n_threads > 1 && wh_executor_linked()) {
        TriPiExecutorConfig ecfg;
        tripi_executor_config_default(&ecfg);
        ecfg.n_threads = lopt.n_threads;
        w->executor = tripi_executor_create(&ecfg);
        w->owns_executor = (w->executor != NULL);
    }

    TriPiAudioError rc;
    if (ends_with_ci(path, ".gguf")) {
        rc = wh_load_gguf(w, path, lopt.weight_dtype, err, err_cap);
    } else {
        rc = wh_load_safetensors(w, path, lopt.weight_dtype, err, err_cap);
    }
    if (rc != TRIPI_AUDIO_OK) {
        tripi_whisper_free(w);
        return rc;
    }

    *out_whisper = w;
    return TRIPI_AUDIO_OK;
}

const TriPiWhisperConfig *tripi_whisper_config(const TriPiWhisper *w) {
    return w ? &w->cfg : NULL;
}

const char *tripi_whisper_model_id(const TriPiWhisper *w) {
    return w ? w->model_id : NULL;
}

const char *tripi_whisper_sha256(const TriPiWhisper *w) {
    return w ? w->sha256 : NULL;
}

int32_t tripi_whisper_lang_id(const TriPiWhisper *w, const char *lang_code) {
    if (!w || !lang_code || !lang_code[0]) return -1;
    for (size_t i = 0; i < w->n_langs; i++) {
        if (strcasecmp(w->langs[i].code, lang_code) == 0) {
            return w->langs[i].token_id;
        }
    }
    return -1;
}

const char *tripi_whisper_lang_name(const TriPiWhisper *w, int32_t token_id) {
    if (!w || token_id < 0) return NULL;
    for (size_t i = 0; i < w->n_langs; i++) {
        if (w->langs[i].token_id == token_id) return w->langs[i].code;
    }
    return NULL;
}

/* ============================================================================
 * GPT-2 Byte-Level BPE Decoder (and Optional Prompt Encoder)
 * ============================================================================ */

static size_t utf8_next_cp(const char *s, size_t len, size_t pos, uint32_t *out_cp) {
    unsigned char c0 = (unsigned char)s[pos];
    if (c0 < 0x80u) { *out_cp = c0; return 1u; }
    if ((c0 & 0xE0u) == 0xC0u && pos + 1u < len && ((unsigned char)s[pos + 1u] & 0xC0u) == 0x80u) {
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

TriPiAudioError tripi_whisper_decode_tokens(const TriPiWhisper *w,
                                            const int32_t *ids,
                                            size_t n_ids,
                                            bool skip_special,
                                            char **out_utf8,
                                            size_t *out_len) {
    if (!w || !out_utf8 || !out_len) return TRIPI_AUDIO_ERR_INVALID_ARG;
    *out_utf8 = NULL;
    *out_len  = 0u;

    size_t cap = 128u;
    size_t len = 0u;
    char *buf = (char *)malloc(cap);
    if (!buf) return TRIPI_AUDIO_ERR_OOM;

    for (size_t i = 0; i < n_ids; i++) {
        int32_t id = ids[i];
        if (id < 0 || (uint32_t)id >= w->cfg.vocab_size) continue;
        if (skip_special && w->is_special[id]) continue;
        const char *piece = w->vocab[id];
        if (!piece || !piece[0]) continue;
        size_t plen = strlen(piece);

        if (w->is_special[id]) {
            if (len + plen + 1u > cap) {
                while (len + plen + 1u > cap) cap *= 2u;
                char *nb = (char *)realloc(buf, cap);
                if (!nb) { free(buf); return TRIPI_AUDIO_ERR_OOM; }
                buf = nb;
            }
            memcpy(buf + len, piece, plen);
            len += plen;
            continue;
        }

        size_t p = 0;
        while (p < plen) {
            uint32_t cp = 0;
            size_t adv = utf8_next_cp(piece, plen, p, &cp);
            if (len + adv + 4u > cap) {
                while (len + adv + 4u > cap) cap *= 2u;
                char *nb = (char *)realloc(buf, cap);
                if (!nb) { free(buf); return TRIPI_AUDIO_ERR_OOM; }
                buf = nb;
            }
            if (cp < 512u && w->u2b[cp] >= 0) {
                buf[len++] = (char)(uint8_t)w->u2b[cp];
            } else {
                memcpy(buf + len, piece + p, adv);
                len += adv;
            }
            p += adv;
        }
    }
    buf[len] = '\0';
    *out_utf8 = buf;
    *out_len  = len;
    return TRIPI_AUDIO_OK;
}

/* ============================================================================
 * Whisper Encoder Forward Pass
 * ============================================================================ */

typedef struct {
    const float *x;     /* [T_in, C_in] */
    const float *w;     /* [C_out, 3 * C_in] */
    const float *b;     /* [C_out] */
    float       *y;     /* [T_out, C_out] */
    uint32_t     T_in;
    uint32_t     T_out;
    uint32_t     C_in;
    uint32_t     C_out;
    uint32_t     stride;
    TriPiExecutor *ex;
} WhConv1dTask;

static void wh_conv1d_k3_gelu_worker(int tid, int nt, void *ctx) {
    WhConv1dTask *t = (WhConv1dTask *)ctx;
    int lo = 0, hi = 0;
    if (nt <= 1 || !t->ex || !wh_executor_linked()) {
        lo = 0;
        hi = (int)t->T_out;
    } else {
        tripi_executor_split_range(t->ex, tid, nt, (int)t->T_out, 1, &lo, &hi);
    }
    const uint32_t C_in  = t->C_in;
    const uint32_t C_out = t->C_out;
    const uint32_t T_in  = t->T_in;
    const uint32_t stride = t->stride;

    for (int to = lo; to < hi; to++) {
        int ti_center = to * (int)stride;
        int ti0 = ti_center - 1;
        int ti1 = ti_center;
        int ti2 = ti_center + 1;
        const float *x0 = (ti0 >= 0 && (uint32_t)ti0 < T_in) ? (t->x + (size_t)ti0 * C_in) : NULL;
        const float *x1 = (ti1 >= 0 && (uint32_t)ti1 < T_in) ? (t->x + (size_t)ti1 * C_in) : NULL;
        const float *x2 = (ti2 >= 0 && (uint32_t)ti2 < T_in) ? (t->x + (size_t)ti2 * C_in) : NULL;
        float *yo = t->y + (size_t)to * C_out;

        for (uint32_t o = 0; o < C_out; o++) {
            const float *wo = t->w + (size_t)o * 3u * C_in;
            float sum = t->b ? t->b[o] : 0.0f;
            if (x0) sum += wh_dot_f32(wo,               x0, C_in);
            if (x1) sum += wh_dot_f32(wo + C_in,        x1, C_in);
            if (x2) sum += wh_dot_f32(wo + 2u * C_in,   x2, C_in);
            yo[o] = wh_gelu_exact(sum);
        }
    }
}

static void wh_conv1d_k3_gelu(TriPiExecutor *ex, const float *x, uint32_t T_in, uint32_t C_in,
                              const float *w, const float *b, uint32_t C_out,
                              uint32_t stride, float *y, uint32_t T_out) {
    WhConv1dTask task = { x, w, b, y, T_in, T_out, C_in, C_out, stride, ex };
    if (ex && wh_executor_linked() && tripi_executor_get_active_threads(ex) > 1 && T_out >= 16u) {
        tripi_executor_dispatch(ex, wh_conv1d_k3_gelu_worker, &task);
    } else {
        wh_conv1d_k3_gelu_worker(0, 1, &task);
    }
}

typedef struct {
    const float *Q; /* [T, D] */
    const float *K; /* [T, D] */
    const float *V; /* [T, D] */
    float       *O; /* [T, D] */
    uint32_t     T;
    uint32_t     D;
    uint32_t     n_heads;
    TriPiExecutor *ex;
} WhEncAttnTask;

static void wh_enc_attn_worker(int tid, int nt, void *ctx) {
    WhEncAttnTask *a = (WhEncAttnTask *)ctx;
    int lo = 0, hi = 0;
    if (nt <= 1 || !a->ex || !wh_executor_linked()) {
        lo = 0;
        hi = (int)a->n_heads;
    } else {
        tripi_executor_split_range(a->ex, tid, nt, (int)a->n_heads, 1, &lo, &hi);
    }
    const uint32_t T  = a->T;
    const uint32_t D  = a->D;
    const uint32_t hd = D / a->n_heads;
    const float scale = 1.0f / sqrtf((float)hd);

    float *scores = (float *)malloc((size_t)T * sizeof(float));
    if (!scores) return;

    for (int h = lo; h < hi; h++) {
        uint32_t hoff = (uint32_t)h * hd;
        for (uint32_t qi = 0; qi < T; qi++) {
            const float *qh = a->Q + (size_t)qi * D + hoff;
            float max_s = -1e30f;
            for (uint32_t ki = 0; ki < T; ki++) {
                const float *kh = a->K + (size_t)ki * D + hoff;
                float s = wh_dot_f32(qh, kh, hd) * scale;
                scores[ki] = s;
                if (s > max_s) max_s = s;
            }
            double sum_e = 0.0;
            for (uint32_t ki = 0; ki < T; ki++) {
                float e = expf(scores[ki] - max_s);
                scores[ki] = e;
                sum_e += (double)e;
            }
            float inv = (sum_e > 0.0) ? (float)(1.0 / sum_e) : 0.0f;
            float *oh = a->O + (size_t)qi * D + hoff;
            memset(oh, 0, hd * sizeof(float));
            for (uint32_t ki = 0; ki < T; ki++) {
                float p = scores[ki] * inv;
                const float *vh = a->V + (size_t)ki * D + hoff;
                for (uint32_t d = 0; d < hd; d++) oh[d] += p * vh[d];
            }
        }
    }
    free(scores);
}

TriPiAudioError tripi_whisper_encode_mel(const TriPiWhisper *w,
                                         const TriPiLogMelSpec *mel,
                                         float **out_enc,
                                         size_t *out_enc_frames,
                                         const TriPiAudioCancelToken *cancel,
                                         char *err,
                                         size_t err_cap) {
    if (!w || !mel || !mel->data || !out_enc || !out_enc_frames) {
        set_err(err, err_cap, "invalid arguments to tripi_whisper_encode_mel");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    *out_enc = NULL;
    *out_enc_frames = 0u;

    if (tripi_audio_cancel_is_set(cancel)) {
        set_err(err, err_cap, "whisper encoder cancelled");
        return TRIPI_AUDIO_ERR_CANCELLED;
    }
    if (mel->n_mels != w->cfg.n_mels) {
        set_err(err, err_cap, "mel bins mismatch: got %u, model expects %u",
                mel->n_mels, w->cfg.n_mels);
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }

    const uint32_t D   = w->cfg.d_model;
    const uint32_t M   = w->cfg.n_mels;
    const uint32_t EF  = w->cfg.enc_ffn_dim;
    const uint32_t T_mel = mel->n_frames;
    if (T_mel == 0u) {
        set_err(err, err_cap, "empty mel spectrogram");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    uint32_t T_enc = (T_mel + 1u) / 2u;
    if (T_enc > w->cfg.max_source_positions) {
        T_enc = w->cfg.max_source_positions;
    }
    uint32_t T_use = T_enc * 2u;
    if (T_use > T_mel) T_use = T_mel;

    /* Transpose mel [M, T_mel] -> time-major [T_use, M] */
    float *mel_tm = (float *)wh_aligned_alloc((size_t)T_use * M * sizeof(float));
    float *c1_out = (float *)wh_aligned_alloc((size_t)T_use * D * sizeof(float));
    float *x      = (float *)wh_aligned_alloc((size_t)T_enc * D * sizeof(float));
    float *norm   = (float *)wh_aligned_alloc((size_t)T_enc * D * sizeof(float));
    float *Q      = (float *)wh_aligned_alloc((size_t)T_enc * D * sizeof(float));
    float *K      = (float *)wh_aligned_alloc((size_t)T_enc * D * sizeof(float));
    float *V      = (float *)wh_aligned_alloc((size_t)T_enc * D * sizeof(float));
    float *O      = (float *)wh_aligned_alloc((size_t)T_enc * D * sizeof(float));
    float *ffn    = (float *)wh_aligned_alloc((size_t)T_enc * EF * sizeof(float));

    if (!mel_tm || !c1_out || !x || !norm || !Q || !K || !V || !O || !ffn) {
        free(mel_tm); free(c1_out); free(x); free(norm);
        free(Q); free(K); free(V); free(O); free(ffn);
        set_err(err, err_cap, "OOM allocating Whisper encoder buffers");
        return TRIPI_AUDIO_ERR_OOM;
    }

    for (uint32_t t = 0; t < T_use; t++) {
        float *dst = mel_tm + (size_t)t * M;
        for (uint32_t m = 0; m < M; m++) {
            dst[m] = mel->data[(size_t)m * T_mel + t];
        }
    }

    /* 1. Conv1d stem: conv1 (stride 1) + GELU -> conv2 (stride 2) + GELU */
    wh_conv1d_k3_gelu(w->executor, mel_tm, T_use, M, w->conv1_w, w->conv1_b, D, 1u, c1_out, T_use);
    wh_conv1d_k3_gelu(w->executor, c1_out, T_use, D, w->conv2_w, w->conv2_b, D, 2u, x, T_enc);
    free(mel_tm);
    free(c1_out);

    /* 2. Add encoder positional embeddings */
    for (size_t i = 0; i < (size_t)T_enc * D; i++) {
        x[i] += w->enc_pos[i];
    }

    /* 3. Bidirectional Transformer encoder layers */
    TriPiAudioError rc = TRIPI_AUDIO_OK;
    for (uint32_t li = 0; li < w->cfg.n_enc_layers; li++) {
        if (tripi_audio_cancel_is_set(cancel)) {
            rc = TRIPI_AUDIO_ERR_CANCELLED;
            set_err(err, err_cap, "whisper encoder cancelled at layer %u", li);
            break;
        }
        const WhEncLayer *l = &w->enc_layers[li];

        /* Self-attention sublayer */
        wh_layer_norm(x, l->attn_ln_w, l->attn_ln_b, norm, T_enc, D, 1e-5f);
        wh_gemm(w->executor, &l->q_w, norm, T_enc, l->q_b, Q);
        wh_gemm(w->executor, &l->k_w, norm, T_enc, l->k_b, K);
        wh_gemm(w->executor, &l->v_w, norm, T_enc, l->v_b, V);

        WhEncAttnTask atask = { Q, K, V, O, T_enc, D, w->cfg.n_enc_heads, w->executor };
        if (w->executor && wh_executor_linked() &&
            tripi_executor_get_active_threads(w->executor) > 1 && w->cfg.n_enc_heads > 1u) {
            tripi_executor_dispatch(w->executor, wh_enc_attn_worker, &atask);
        } else {
            wh_enc_attn_worker(0, 1, &atask);
        }

        wh_gemm(w->executor, &l->o_w, O, T_enc, l->o_b, norm);
        for (size_t i = 0; i < (size_t)T_enc * D; i++) x[i] += norm[i];

        /* FFN sublayer */
        wh_layer_norm(x, l->ffn_ln_w, l->ffn_ln_b, norm, T_enc, D, 1e-5f);
        wh_gemm(w->executor, &l->fc1_w, norm, T_enc, l->fc1_b, ffn);
        for (size_t i = 0; i < (size_t)T_enc * EF; i++) ffn[i] = wh_gelu_exact(ffn[i]);
        wh_gemm(w->executor, &l->fc2_w, ffn, T_enc, l->fc2_b, norm);
        for (size_t i = 0; i < (size_t)T_enc * D; i++) x[i] += norm[i];
    }

    free(norm); free(Q); free(K); free(V); free(O); free(ffn);
    if (rc != TRIPI_AUDIO_OK) {
        free(x);
        return rc;
    }

    /* 4. Final encoder LayerNorm */
    wh_layer_norm(x, w->enc_ln_w, w->enc_ln_b, x, T_enc, D, 1e-5f);

    *out_enc = x;
    *out_enc_frames = T_enc;
    return TRIPI_AUDIO_OK;
}

/* ============================================================================
 * Whisper Decoder with Precomputed Cross-Attn KV Cache & Causal Self-Attn KV
 * ============================================================================ */

typedef struct {
    const TriPiWhisper *w;
    uint32_t            enc_frames;
    uint32_t            max_tgt;
    uint32_t            cur_pos;

    /* Precomputed cross-attention K/V: [n_dec_layers][enc_frames * D] */
    float              *cross_k;
    float              *cross_v;

    /* Incremental causal self-attention K/V: [n_dec_layers][max_tgt * D] */
    float              *self_k;
    float              *self_v;

    /* Scratch buffers for single-token step */
    float              *x;      /* [D] */
    float              *norm;   /* [D] */
    float              *q;      /* [D] */
    float              *attn_o; /* [D] */
    float              *proj;   /* [D] */
    float              *ffn;    /* [dec_ffn_dim] */
    float              *scores; /* [max(enc_frames, max_tgt)] */
    float              *logits; /* [vocab_size] */
} WhDecState;

static void wh_dec_state_free(WhDecState *ds) {
    if (!ds) return;
    free(ds->cross_k);
    free(ds->cross_v);
    free(ds->self_k);
    free(ds->self_v);
    free(ds->x);
    free(ds->norm);
    free(ds->q);
    free(ds->attn_o);
    free(ds->proj);
    free(ds->ffn);
    free(ds->scores);
    free(ds->logits);
    memset(ds, 0, sizeof(*ds));
}

static TriPiAudioError wh_dec_state_init(WhDecState *ds, const TriPiWhisper *w,
                                         const float *enc_out, size_t enc_frames,
                                         char *err, size_t err_cap) {
    memset(ds, 0, sizeof(*ds));
    ds->w          = w;
    ds->enc_frames = (uint32_t)enc_frames;
    ds->max_tgt    = w->cfg.max_target_positions;
    ds->cur_pos    = 0u;

    const uint32_t L = w->cfg.n_dec_layers;
    const uint32_t D = w->cfg.d_model;
    const uint32_t S = ds->enc_frames > ds->max_tgt ? ds->enc_frames : ds->max_tgt;

    ds->cross_k = (float *)wh_aligned_alloc((size_t)L * ds->enc_frames * D * sizeof(float));
    ds->cross_v = (float *)wh_aligned_alloc((size_t)L * ds->enc_frames * D * sizeof(float));
    ds->self_k  = (float *)wh_aligned_alloc((size_t)L * ds->max_tgt * D * sizeof(float));
    ds->self_v  = (float *)wh_aligned_alloc((size_t)L * ds->max_tgt * D * sizeof(float));
    ds->x       = (float *)wh_aligned_alloc((size_t)D * sizeof(float));
    ds->norm    = (float *)wh_aligned_alloc((size_t)D * sizeof(float));
    ds->q       = (float *)wh_aligned_alloc((size_t)D * sizeof(float));
    ds->attn_o  = (float *)wh_aligned_alloc((size_t)D * sizeof(float));
    ds->proj    = (float *)wh_aligned_alloc((size_t)D * sizeof(float));
    ds->ffn     = (float *)wh_aligned_alloc((size_t)w->cfg.dec_ffn_dim * sizeof(float));
    ds->scores  = (float *)wh_aligned_alloc((size_t)S * sizeof(float));
    ds->logits  = (float *)wh_aligned_alloc((size_t)w->cfg.vocab_size * sizeof(float));

    if (!ds->cross_k || !ds->cross_v || !ds->self_k || !ds->self_v ||
        !ds->x || !ds->norm || !ds->q || !ds->attn_o || !ds->proj ||
        !ds->ffn || !ds->scores || !ds->logits) {
        wh_dec_state_free(ds);
        set_err(err, err_cap, "OOM allocating Whisper decoder KV cache");
        return TRIPI_AUDIO_ERR_OOM;
    }

    /* Precompute cross-attention K and V across all decoder layers ONCE! */
    for (uint32_t li = 0; li < L; li++) {
        const WhDecLayer *l = &w->dec_layers[li];
        float *ck = ds->cross_k + (size_t)li * ds->enc_frames * D;
        float *cv = ds->cross_v + (size_t)li * ds->enc_frames * D;
        wh_gemm(w->executor, &l->cross_k_w, enc_out, ds->enc_frames, l->cross_k_b, ck);
        wh_gemm(w->executor, &l->cross_v_w, enc_out, ds->enc_frames, l->cross_v_b, cv);
    }
    return TRIPI_AUDIO_OK;
}

static void wh_dec_mha_step(const float *q, const float *K_cache, const float *V_cache,
                            uint32_t kv_len, uint32_t D, uint32_t n_heads,
                            float *scores, float *out) {
    const uint32_t hd = D / n_heads;
    const float scale = 1.0f / sqrtf((float)hd);
    memset(out, 0, D * sizeof(float));
    for (uint32_t h = 0; h < n_heads; h++) {
        uint32_t hoff = h * hd;
        const float *qh = q + hoff;
        float max_s = -1e30f;
        for (uint32_t t = 0; t < kv_len; t++) {
            float s = wh_dot_f32(qh, K_cache + (size_t)t * D + hoff, hd) * scale;
            scores[t] = s;
            if (s > max_s) max_s = s;
        }
        double sum_e = 0.0;
        for (uint32_t t = 0; t < kv_len; t++) {
            float e = expf(scores[t] - max_s);
            scores[t] = e;
            sum_e += (double)e;
        }
        float inv = (sum_e > 0.0) ? (float)(1.0 / sum_e) : 0.0f;
        float *oh = out + hoff;
        for (uint32_t t = 0; t < kv_len; t++) {
            float p = scores[t] * inv;
            const float *vh = V_cache + (size_t)t * D + hoff;
            for (uint32_t d = 0; d < hd; d++) oh[d] += p * vh[d];
        }
    }
}

static TriPiAudioError wh_dec_step(WhDecState *ds, int32_t token_id, bool compute_logits) {
    const TriPiWhisper *w = ds->w;
    if (token_id < 0 || (uint32_t)token_id >= w->cfg.vocab_size) {
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    if (ds->cur_pos >= ds->max_tgt) {
        return TRIPI_AUDIO_ERR_BUFFER_LIMIT;
    }
    const uint32_t D   = w->cfg.d_model;
    const uint32_t DF  = w->cfg.dec_ffn_dim;
    const uint32_t pos = ds->cur_pos;

    /* Token + positional embedding */
    const float *te = w->dec_emb_f32 + (size_t)token_id * D;
    const float *pe = w->dec_pos     + (size_t)pos * D;
    float emb_scale = w->cfg.scale_embedding ? sqrtf((float)D) : 1.0f;
    for (uint32_t i = 0; i < D; i++) {
        ds->x[i] = te[i] * emb_scale + pe[i];
    }

    for (uint32_t li = 0; li < w->cfg.n_dec_layers; li++) {
        const WhDecLayer *l = &w->dec_layers[li];

        /* 1. Causal self-attention */
        wh_layer_norm(ds->x, l->self_ln_w, l->self_ln_b, ds->norm, 1u, D, 1e-5f);
        float *sk_base = ds->self_k + (size_t)li * ds->max_tgt * D;
        float *sv_base = ds->self_v + (size_t)li * ds->max_tgt * D;
        float *sk_cur  = sk_base + (size_t)pos * D;
        float *sv_cur  = sv_base + (size_t)pos * D;

        wh_gemm(w->executor, &l->self_q_w, ds->norm, 1u, l->self_q_b, ds->q);
        wh_gemm(w->executor, &l->self_k_w, ds->norm, 1u, l->self_k_b, sk_cur);
        wh_gemm(w->executor, &l->self_v_w, ds->norm, 1u, l->self_v_b, sv_cur);

        wh_dec_mha_step(ds->q, sk_base, sv_base, pos + 1u, D, w->cfg.n_dec_heads,
                        ds->scores, ds->attn_o);
        wh_gemm(w->executor, &l->self_o_w, ds->attn_o, 1u, l->self_o_b, ds->proj);
        for (uint32_t i = 0; i < D; i++) ds->x[i] += ds->proj[i];

        /* 2. Cross-attention against precomputed encoder K/V */
        wh_layer_norm(ds->x, l->cross_ln_w, l->cross_ln_b, ds->norm, 1u, D, 1e-5f);
        wh_gemm(w->executor, &l->cross_q_w, ds->norm, 1u, l->cross_q_b, ds->q);
        const float *ck = ds->cross_k + (size_t)li * ds->enc_frames * D;
        const float *cv = ds->cross_v + (size_t)li * ds->enc_frames * D;
        wh_dec_mha_step(ds->q, ck, cv, ds->enc_frames, D, w->cfg.n_dec_heads,
                        ds->scores, ds->attn_o);
        wh_gemm(w->executor, &l->cross_o_w, ds->attn_o, 1u, l->cross_o_b, ds->proj);
        for (uint32_t i = 0; i < D; i++) ds->x[i] += ds->proj[i];

        /* 3. FFN */
        wh_layer_norm(ds->x, l->ffn_ln_w, l->ffn_ln_b, ds->norm, 1u, D, 1e-5f);
        wh_gemm(w->executor, &l->fc1_w, ds->norm, 1u, l->fc1_b, ds->ffn);
        for (uint32_t i = 0; i < DF; i++) ds->ffn[i] = wh_gelu_exact(ds->ffn[i]);
        wh_gemm(w->executor, &l->fc2_w, ds->ffn, 1u, l->fc2_b, ds->proj);
        for (uint32_t i = 0; i < D; i++) ds->x[i] += ds->proj[i];
    }

    ds->cur_pos++;
    if (compute_logits) {
        wh_layer_norm(ds->x, w->dec_ln_w, w->dec_ln_b, ds->norm, 1u, D, 1e-5f);
        wh_gemm(w->executor, &w->proj_out, ds->norm, 1u, NULL, ds->logits);
    }
    return TRIPI_AUDIO_OK;
}

/* ============================================================================
 * Language Detection, Sampling, Timestamp Rules & Compression Ratio
 * ============================================================================ */

TriPiAudioError tripi_whisper_detect_language(const TriPiWhisper *w,
                                              const float *enc_out,
                                              size_t enc_frames,
                                              char out_lang[TRIPI_AUDIO_LANG_MAX],
                                              float *out_prob,
                                              int32_t *out_lang_id,
                                              char *err,
                                              size_t err_cap) {
    if (!w || !enc_out || enc_frames == 0u) {
        set_err(err, err_cap, "invalid arguments to language detection");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    if (!w->cfg.is_multilingual || w->n_langs == 0u || w->cfg.sot_id < 0) {
        if (out_lang) snprintf(out_lang, TRIPI_AUDIO_LANG_MAX, "en");
        if (out_prob) *out_prob = 1.0f;
        if (out_lang_id) *out_lang_id = tripi_whisper_lang_id(w, "en");
        return TRIPI_AUDIO_OK;
    }

    WhDecState ds;
    TriPiAudioError rc = wh_dec_state_init(&ds, w, enc_out, enc_frames, err, err_cap);
    if (rc != TRIPI_AUDIO_OK) return rc;

    rc = wh_dec_step(&ds, w->cfg.sot_id, true);
    if (rc != TRIPI_AUDIO_OK) {
        wh_dec_state_free(&ds);
        return rc;
    }

    float max_l = -1e30f;
    size_t best_i = 0u;
    for (size_t i = 0; i < w->n_langs; i++) {
        int32_t lid = w->langs[i].token_id;
        float v = ds.logits[lid];
        if (v > max_l) {
            max_l = v;
            best_i = i;
        }
    }
    double sum_e = 0.0;
    for (size_t i = 0; i < w->n_langs; i++) {
        sum_e += exp((double)(ds.logits[w->langs[i].token_id] - max_l));
    }
    float prob = (sum_e > 0.0) ? (float)(1.0 / sum_e) : 0.0f;

    if (out_lang) snprintf(out_lang, TRIPI_AUDIO_LANG_MAX, "%s", w->langs[best_i].code);
    if (out_prob) *out_prob = prob;
    if (out_lang_id) *out_lang_id = w->langs[best_i].token_id;

    wh_dec_state_free(&ds);
    return TRIPI_AUDIO_OK;
}

static uint64_t wh_xorshift64(uint64_t *state) {
    uint64_t x = *state;
    if (x == 0ULL) x = 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 2685821657736338717ULL;
}

/* Pure-C LZ77-style compression ratio heuristic (zero zlib dep) for detecting
 * repetitive Whisper hallucination loops. */
static float wh_compression_ratio(const char *text, size_t len) {
    if (!text || len < 16u) return 1.0f;
    size_t comp = 0u;
    size_t i = 0u;
    while (i < len) {
        size_t best_len = 0u;
        size_t win_start = (i > 256u) ? (i - 256u) : 0u;
        for (size_t j = win_start; j < i; j++) {
            size_t m = 0u;
            while (i + m < len && m < 64u && text[j + m] == text[i + m]) m++;
            if (m > best_len) best_len = m;
        }
        if (best_len >= 4u) {
            comp += 2u; /* (offset, len) token */
            i += best_len;
        } else {
            comp += 1u;
            i += 1u;
        }
    }
    return comp > 0u ? ((float)len / (float)comp) : 1.0f;
}

static void wh_apply_timestamp_rules(const TriPiWhisper *w, float *logits,
                                     const int32_t *gen_toks, size_t n_gen) {
    const uint32_t V = w->cfg.vocab_size;
    const int32_t tb = w->cfg.timestamp_begin_id;
    if (tb < 0 || (uint32_t)tb >= V) return;

    if (w->cfg.no_timestamps_id >= 0 && (uint32_t)w->cfg.no_timestamps_id < V) {
        logits[w->cfg.no_timestamps_id] = -1e30f;
    }

    /* Inspect trailing tokens to enforce timestamp pairing & monotonicity */
    bool last_was_ts = (n_gen >= 1u && gen_toks[n_gen - 1u] >= tb);
    bool penult_was_ts = (n_gen < 2u || gen_toks[n_gen - 2u] >= tb);

    if (last_was_ts) {
        if (penult_was_ts) {
            /* Two consecutive timestamps (or initial timestamp): must emit text or EOT */
            for (uint32_t i = (uint32_t)tb; i < V; i++) logits[i] = -1e30f;
        } else {
            /* Closing timestamp after text: next token must be timestamp or EOT */
            for (uint32_t i = 0; i < (uint32_t)tb; i++) {
                if ((int32_t)i != w->cfg.eos_id) logits[i] = -1e30f;
            }
        }
    }

    /* Monotonicity: suppress timestamps < last emitted timestamp */
    int32_t last_ts = -1;
    for (size_t i = 0; i < n_gen; i++) {
        if (gen_toks[i] >= tb) last_ts = gen_toks[i];
    }
    if (last_ts >= tb) {
        int32_t min_allowed = (last_was_ts && !penult_was_ts) ? last_ts : (last_ts + 1);
        for (int32_t i = tb; i < min_allowed && (uint32_t)i < V; i++) {
            logits[i] = -1e30f;
        }
    }

    /* At sample_begin (n_gen == 0): force start timestamp <= max_initial_timestamp_index */
    if (n_gen == 0u) {
        for (uint32_t i = 0; i < (uint32_t)tb; i++) logits[i] = -1e30f;
        uint32_t max_init = (uint32_t)tb + w->cfg.max_initial_timestamp_index;
        for (uint32_t i = max_init + 1u; i < V; i++) logits[i] = -1e30f;
        return;
    }

    /* If sum of probabilities over timestamps > max probability of any text token, mask text */
    float max_all = -1e30f;
    for (uint32_t i = 0; i < V; i++) {
        if (logits[i] > max_all) max_all = logits[i];
    }
    double ts_sum = 0.0;
    double max_text = 0.0;
    for (uint32_t i = 0; i < (uint32_t)tb; i++) {
        if (logits[i] > -1e20f) {
            double p = exp((double)(logits[i] - max_all));
            if (p > max_text) max_text = p;
        }
    }
    for (uint32_t i = (uint32_t)tb; i < V; i++) {
        if (logits[i] > -1e20f) {
            ts_sum += exp((double)(logits[i] - max_all));
        }
    }
    if (ts_sum > max_text && max_text > 0.0) {
        for (uint32_t i = 0; i < (uint32_t)tb; i++) logits[i] = -1e30f;
    }
}

typedef struct {
    int32_t *tokens;
    size_t   n_tokens;
    double   avg_logprob;
    double   no_speech_prob;
    double   compression_ratio;
    char    *text;
    size_t   text_len;
} WhChunkTrial;

static void wh_chunk_trial_free(WhChunkTrial *tr) {
    if (!tr) return;
    free(tr->tokens);
    free(tr->text);
    memset(tr, 0, sizeof(*tr));
}

static TriPiAudioError wh_encode_prompt_tokens(const TriPiWhisper *w,
                                               const char *prompt,
                                               int32_t *out_ids,
                                               size_t max_ids,
                                               size_t *out_n) {
    if (out_n) *out_n = 0u;
    if (!w || !prompt || !prompt[0] || !out_ids || max_ids == 0u || !out_n) {
        return TRIPI_AUDIO_OK;
    }
    if (!w->vocab || !w->is_special || w->cfg.vocab_size == 0u) {
        return TRIPI_AUDIO_OK;
    }

    /* Cap prompt input to trailing 64 KiB on a valid UTF-8 boundary so encoding
     * stays strictly bounded even for oversized caller prompts. */
    size_t plen = strlen(prompt);
    const char *psrc = prompt;
    if (plen > 65536u) {
        size_t off = plen - 65536u;
        while (off < plen && (((unsigned char)prompt[off] & 0xC0u) == 0x80u)) off++;
        psrc = prompt + off;
        plen = plen - off;
    }
    if (plen == 0u) return TRIPI_AUDIO_OK;

    /* Encode raw UTF-8 prompt bytes into GPT-2 byte-level BPE alphabet */
    size_t bpe_cap = plen * 2u + 1u;
    char *bpe = (char *)malloc(bpe_cap);
    int32_t *ring = (int32_t *)malloc(max_ids * sizeof(int32_t));
    if (!bpe || !ring) {
        free(bpe);
        free(ring);
        return TRIPI_AUDIO_ERR_OOM;
    }

    size_t bpe_len = 0u;
    for (size_t i = 0; i < plen; i++) {
        uint8_t b = (uint8_t)psrc[i];
        uint8_t bl = w->b2u_len[b];
        if (bl > 0u) {
            memcpy(bpe + bpe_len, w->b2u[b], bl);
            bpe_len += bl;
        }
    }
    bpe[bpe_len] = '\0';

    /* Greedy longest-match over non-special vocab pieces, keeping the last
     * max_ids tokens (matching OpenAI Whisper's prompt_tokens[-max_prompt:]). */
    const uint32_t V = w->cfg.vocab_size;
    size_t total_toks = 0u;
    size_t pos = 0u;
    while (pos < bpe_len) {
        unsigned char c0 = (unsigned char)bpe[pos];
        size_t rem = bpe_len - pos;
        size_t best_len = 0u;
        int32_t best_id = -1;
        for (uint32_t id = 0; id < V; id++) {
            if (w->is_special[id]) continue;
            const char *pc = w->vocab[id];
            if (!pc || (unsigned char)pc[0] != c0) continue;
            size_t pclen = strlen(pc);
            if (pclen > best_len && pclen <= rem && memcmp(pc, bpe + pos, pclen) == 0) {
                best_len = pclen;
                best_id = (int32_t)id;
            }
        }
        if (best_id >= 0 && best_len > 0u) {
            ring[total_toks % max_ids] = best_id;
            total_toks++;
            pos += best_len;
        } else {
            uint32_t skip_cp = 0u;
            pos += utf8_next_cp(bpe, bpe_len, pos, &skip_cp);
        }
    }

    if (total_toks <= max_ids) {
        if (total_toks > 0u) memcpy(out_ids, ring, total_toks * sizeof(int32_t));
        *out_n = total_toks;
    } else {
        size_t start = total_toks % max_ids;
        size_t tail = max_ids - start;
        memcpy(out_ids, ring + start, tail * sizeof(int32_t));
        if (start > 0u) memcpy(out_ids + tail, ring, start * sizeof(int32_t));
        *out_n = max_ids;
    }

    free(ring);
    free(bpe);
    return TRIPI_AUDIO_OK;
}

static TriPiAudioError wh_decode_single_trial(const TriPiWhisper *w,
                                              WhDecState *ds,
                                              const int32_t *prompt_toks,
                                              size_t n_prompt,
                                              size_t sot_idx,
                                              bool return_timestamps,
                                              float temperature,
                                              uint32_t max_new_toks,
                                              uint64_t *rng,
                                              const TriPiAudioCancelToken *cancel,
                                              WhChunkTrial *out,
                                              char *err,
                                              size_t err_cap) {
    memset(out, 0, sizeof(*out));
    ds->cur_pos = 0u; /* Reset causal self-attn KV cache (reusing precomputed cross KV!) */

    const uint32_t V = w->cfg.vocab_size;
    double no_speech_prob = 0.0;

    /* Feed initial prompt tokens: [(sot_prev, prompt...), sot, (lang), (task), (no_timestamps)] */
    for (size_t i = 0; i < n_prompt; i++) {
        bool want_logits = (i + 1u == n_prompt) ||
                           (i == sot_idx && w->cfg.no_speech_id >= 0);
        TriPiAudioError rc = wh_dec_step(ds, prompt_toks[i], want_logits);
        if (rc != TRIPI_AUDIO_OK) return rc;
        if (i == sot_idx && w->cfg.no_speech_id >= 0 && (uint32_t)w->cfg.no_speech_id < V) {
            /* Compute softmax probability of <|nospeech|> at SOT */
            float mx = -1e30f;
            for (uint32_t k = 0; k < V; k++) if (ds->logits[k] > mx) mx = ds->logits[k];
            double z = 0.0;
            for (uint32_t k = 0; k < V; k++) z += exp((double)(ds->logits[k] - mx));
            no_speech_prob = (z > 0.0) ? (exp((double)(ds->logits[w->cfg.no_speech_id] - mx)) / z) : 0.0;
        }
    }

    if (max_new_toks == 0u || max_new_toks + n_prompt > w->cfg.max_target_positions) {
        max_new_toks = (w->cfg.max_target_positions > n_prompt)
                           ? (uint32_t)(w->cfg.max_target_positions - n_prompt)
                           : 1u;
    }

    int32_t *gen = (int32_t *)malloc((size_t)max_new_toks * sizeof(int32_t));
    if (!gen) { set_err(err, err_cap, "OOM allocating generated tokens"); return TRIPI_AUDIO_ERR_OOM; }
    size_t n_gen = 0u;
    double sum_logprob = 0.0;

    for (uint32_t step = 0; step < max_new_toks; step++) {
        if (tripi_audio_cancel_is_set(cancel)) {
            free(gen);
            set_err(err, err_cap, "whisper decode cancelled");
            return TRIPI_AUDIO_ERR_CANCELLED;
        }

        /* Apply suppress_tokens and begin_suppress_tokens */
        for (size_t i = 0; i < w->n_suppress_tokens; i++) {
            int32_t sid = w->suppress_tokens[i];
            if (sid >= 0 && (uint32_t)sid < V) ds->logits[sid] = -1e30f;
        }
        if (step == 0u) {
            for (size_t i = 0; i < w->n_begin_suppress_tokens; i++) {
                int32_t sid = w->begin_suppress_tokens[i];
                if (sid >= 0 && (uint32_t)sid < V) ds->logits[sid] = -1e30f;
            }
        }
        if (return_timestamps) {
            wh_apply_timestamp_rules(w, ds->logits, gen, n_gen);
        } else if (w->cfg.timestamp_begin_id >= 0) {
            for (uint32_t i = (uint32_t)w->cfg.timestamp_begin_id; i < V; i++) {
                ds->logits[i] = -1e30f;
            }
        }

        /* Compute log-softmax & pick next token (greedy if T == 0 else multinomial sample) */
        float max_l = -1e30f;
        int32_t best_id = w->cfg.eos_id >= 0 ? w->cfg.eos_id : 0;
        for (uint32_t i = 0; i < V; i++) {
            if (ds->logits[i] > max_l) {
                max_l = ds->logits[i];
                best_id = (int32_t)i;
            }
        }
        double log_z = 0.0;
        {
            double se = 0.0;
            for (uint32_t i = 0; i < V; i++) {
                if (ds->logits[i] > -1e20f) se += exp((double)(ds->logits[i] - max_l));
            }
            log_z = (se > 0.0) ? ((double)max_l + log(se)) : (double)max_l;
        }

        int32_t next_id = best_id;
        if (temperature > 1e-6f) {
            double inv_t = 1.0 / (double)temperature;
            double se = 0.0;
            for (uint32_t i = 0; i < V; i++) {
                if (ds->logits[i] > -1e20f) {
                    se += exp(((double)(ds->logits[i] - max_l)) * inv_t);
                }
            }
            if (se > 0.0) {
                double u = ((double)(wh_xorshift64(rng) >> 11) * (1.0 / 9007199254740992.0)) * se;
                double acc = 0.0;
                for (uint32_t i = 0; i < V; i++) {
                    if (ds->logits[i] > -1e20f) {
                        acc += exp(((double)(ds->logits[i] - max_l)) * inv_t);
                        if (acc >= u) {
                            next_id = (int32_t)i;
                            break;
                        }
                    }
                }
            }
        }

        double tok_lp = (double)ds->logits[next_id] - log_z;
        sum_logprob += tok_lp;

        if (next_id == w->cfg.eos_id) break;
        gen[n_gen++] = next_id;

        if (step + 1u < max_new_toks) {
            TriPiAudioError rc = wh_dec_step(ds, next_id, true);
            if (rc != TRIPI_AUDIO_OK) {
                if (rc == TRIPI_AUDIO_ERR_BUFFER_LIMIT) break;
                free(gen);
                return rc;
            }
        }
    }

    char *text = NULL;
    size_t text_len = 0u;
    TriPiAudioError rc = tripi_whisper_decode_tokens(w, gen, n_gen, true, &text, &text_len);
    if (rc != TRIPI_AUDIO_OK) {
        free(gen);
        return rc;
    }

    out->tokens            = gen;
    out->n_tokens          = n_gen;
    out->avg_logprob       = sum_logprob / (double)(n_gen + 1u);
    out->no_speech_prob    = no_speech_prob;
    out->compression_ratio = (double)wh_compression_ratio(text, text_len);
    out->text              = text;
    out->text_len          = text_len;
    return TRIPI_AUDIO_OK;
}

static char *wh_trim_copy(const char *s, size_t len) {
    while (len > 0u && (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n')) { s++; len--; }
    while (len > 0u && (s[len - 1u] == ' ' || s[len - 1u] == '\t' || s[len - 1u] == '\r' || s[len - 1u] == '\n')) { len--; }
    char *out = (char *)malloc(len + 1u);
    if (!out) return NULL;
    if (len > 0u) memcpy(out, s, len);
    out[len] = '\0';
    return out;
}

typedef struct {
    TriPiAsrSegment *items;
    size_t           len;
    size_t           cap;
} WhSegVec;

static int wh_seg_push(WhSegVec *v, uint32_t seek, double start_s, double end_s,
                       const char *text, double avg_lp, double ns_prob) {
    if (v->len == v->cap) {
        size_t ncap = v->cap ? v->cap * 2u : 16u;
        TriPiAsrSegment *ni = (TriPiAsrSegment *)realloc(v->items, ncap * sizeof(TriPiAsrSegment));
        if (!ni) return -1;
        v->items = ni;
        v->cap   = ncap;
    }
    TriPiAsrSegment *sg = &v->items[v->len];
    memset(sg, 0, sizeof(*sg));
    sg->id             = (uint32_t)v->len;
    sg->seek           = seek;
    sg->start_s        = start_s;
    sg->end_s          = end_s;
    sg->avg_logprob    = avg_lp;
    sg->no_speech_prob = ns_prob;
    sg->text           = wh_trim_copy(text, strlen(text));
    if (!sg->text) return -1;
    v->len++;
    return 0;
}

/* Decode one <=30s mel chunk with temperature fallback & timestamp segment parsing. */
static TriPiAudioError wh_decode_chunk(const TriPiWhisper *w,
                                       const TriPiLogMelSpec *mel,
                                       double chunk_offset_s,
                                       double chunk_dur_s,
                                       uint32_t seek_frames,
                                       const TriPiWhisperDecodeOptions *opt,
                                       char io_lang[TRIPI_AUDIO_LANG_MAX],
                                       const TriPiAudioCancelToken *cancel,
                                       WhSegVec *segs,
                                       double *out_advance_s,
                                       char *err,
                                       size_t err_cap) {
    float *enc_out = NULL;
    size_t enc_frames = 0u;
    TriPiAudioError rc = tripi_whisper_encode_mel(w, mel, &enc_out, &enc_frames, cancel, err, err_cap);
    if (rc != TRIPI_AUDIO_OK) return rc;

    int32_t lang_id = -1;
    if (w->cfg.is_multilingual) {
        if (io_lang[0] != '\0') {
            lang_id = tripi_whisper_lang_id(w, io_lang);
            if (lang_id < 0) lang_id = tripi_whisper_lang_id(w, "en");
        } else {
            float lprob = 0.0f;
            rc = tripi_whisper_detect_language(w, enc_out, enc_frames, io_lang, &lprob, &lang_id, err, err_cap);
            if (rc != TRIPI_AUDIO_OK) { free(enc_out); return rc; }
        }
    } else if (io_lang[0] == '\0') {
        snprintf(io_lang, TRIPI_AUDIO_LANG_MAX, "en");
    }

    /* Build Whisper decoder initial prompt:
     *   [<|startofprev|>, prompt_tokens..., <|startoftranscript|>, (<|lang|>), (<|task|>), (<|notimestamps|>)]
     * Prompt conditioning is bounded to <= max_target_positions / 2 tokens (leaving
     * room for SOT tokens and generated text) and safely ignored if vocab/sot_prev
     * is unavailable. */
    int32_t base_prompt[8];
    size_t n_base = 0u;
    if (w->cfg.sot_id >= 0) base_prompt[n_base++] = w->cfg.sot_id;
    if (w->cfg.is_multilingual && lang_id >= 0) base_prompt[n_base++] = lang_id;
    if (w->cfg.is_multilingual) {
        int32_t task_id = opt->is_translation ? w->cfg.translate_id : w->cfg.transcribe_id;
        if (task_id >= 0) base_prompt[n_base++] = task_id;
    }
    if (!opt->return_timestamps && w->cfg.no_timestamps_id >= 0) {
        base_prompt[n_base++] = w->cfg.no_timestamps_id;
    }
    if (n_base == 0u) base_prompt[n_base++] = 0;

    size_t max_prev = 0u;
    if (opt->prompt && opt->prompt[0] &&
        w->cfg.sot_prev_id >= 0 && (uint32_t)w->cfg.sot_prev_id < w->cfg.vocab_size &&
        w->cfg.max_target_positions > n_base + 2u) {
        size_t half_ctx = w->cfg.max_target_positions / 2u;
        size_t room_ctx = w->cfg.max_target_positions - n_base - 2u;
        if (half_ctx > 1u) {
            max_prev = half_ctx - 1u;
            if (max_prev > room_ctx) max_prev = room_ctx;
        }
    }

    int32_t *prompt = (int32_t *)malloc((max_prev + n_base + 2u) * sizeof(int32_t));
    if (!prompt) {
        free(enc_out);
        set_err(err, err_cap, "OOM allocating Whisper decoder prompt buffer");
        return TRIPI_AUDIO_ERR_OOM;
    }

    size_t n_prompt = 0u;
    if (max_prev > 0u) {
        size_t n_prev = 0u;
        rc = wh_encode_prompt_tokens(w, opt->prompt, prompt + 1u, max_prev, &n_prev);
        if (rc != TRIPI_AUDIO_OK) {
            free(prompt);
            free(enc_out);
            set_err(err, err_cap, "OOM tokenizing Whisper conditioning prompt");
            return rc;
        }
        if (n_prev > 0u) {
            prompt[0] = w->cfg.sot_prev_id;
            n_prompt = 1u + n_prev;
        }
    }
    size_t sot_idx = n_prompt;
    memcpy(prompt + n_prompt, base_prompt, n_base * sizeof(int32_t));
    n_prompt += n_base;

    WhDecState ds;
    rc = wh_dec_state_init(&ds, w, enc_out, enc_frames, err, err_cap);
    free(enc_out);
    if (rc != TRIPI_AUDIO_OK) {
        free(prompt);
        return rc;
    }

    size_t n_temps = opt->n_temperatures;
    float temps[TRIPI_WHISPER_MAX_TEMPS];
    if (n_temps == 0u) {
        temps[0] = 0.0f;
        n_temps  = 1u;
    } else {
        if (n_temps > TRIPI_WHISPER_MAX_TEMPS) n_temps = TRIPI_WHISPER_MAX_TEMPS;
        memcpy(temps, opt->temperatures, n_temps * sizeof(float));
    }

    uint64_t rng = opt->seed ? opt->seed : 42ULL;
    WhChunkTrial best;
    memset(&best, 0, sizeof(best));
    bool has_best = false;

    for (size_t ti = 0; ti < n_temps; ti++) {
        WhChunkTrial tr;
        rc = wh_decode_single_trial(w, &ds, prompt, n_prompt, sot_idx, opt->return_timestamps,
                                    temps[ti], opt->max_tokens_per_chunk, &rng,
                                    cancel, &tr, err, err_cap);
        if (rc != TRIPI_AUDIO_OK) {
            wh_chunk_trial_free(&best);
            wh_dec_state_free(&ds);
            free(prompt);
            return rc;
        }
        bool needs_fallback = false;
        if (opt->compression_ratio_threshold > 0.0f &&
            tr.compression_ratio > (double)opt->compression_ratio_threshold) {
            needs_fallback = true;
        }
        if (tr.avg_logprob < (double)opt->logprob_threshold &&
            tr.no_speech_prob < (double)opt->no_speech_threshold) {
            needs_fallback = true;
        }
        if (has_best) wh_chunk_trial_free(&best);
        best = tr;
        has_best = true;
        if (!needs_fallback) break;
    }

    free(prompt);
    wh_dec_state_free(&ds);

    double advance_s = chunk_dur_s;
    const int32_t tb = w->cfg.timestamp_begin_id;

    if (opt->return_timestamps && tb >= 0 && best.n_tokens > 0u) {
        /* Parse <|t0|> text... <|t1|> timestamped segments */
        double cur_start = 0.0;
        bool   have_start = false;
        size_t text_start_i = 0u;
        size_t emitted = 0u;
        double last_ts = 0.0;

        for (size_t i = 0; i < best.n_tokens; i++) {
            int32_t tok = best.tokens[i];
            if (tok >= tb) {
                double ts = 0.02 * (double)(tok - tb);
                if (ts > chunk_dur_s) ts = chunk_dur_s;
                last_ts = ts;
                if (!have_start) {
                    cur_start = ts;
                    have_start = true;
                    text_start_i = i + 1u;
                } else {
                    if (i > text_start_i) {
                        char *stext = NULL;
                        size_t slen = 0u;
                        TriPiAudioError drc = tripi_whisper_decode_tokens(
                            w, best.tokens + text_start_i, i - text_start_i, true, &stext, &slen);
                        if (drc != TRIPI_AUDIO_OK) {
                            wh_chunk_trial_free(&best);
                            set_err(err, err_cap, "failed decoding Whisper segment tokens");
                            return drc;
                        }
                        if (slen > 0u) {
                            if (wh_seg_push(segs, seek_frames,
                                            chunk_offset_s + cur_start,
                                            chunk_offset_s + ts,
                                            stext, best.avg_logprob, best.no_speech_prob) != 0) {
                                free(stext);
                                wh_chunk_trial_free(&best);
                                set_err(err, err_cap, "OOM allocating Whisper ASR segment");
                                return TRIPI_AUDIO_ERR_OOM;
                            }
                            emitted++;
                        }
                        free(stext);
                    }
                    have_start = false;
                }
            }
        }
        if (emitted == 0u) {
            if (wh_seg_push(segs, seek_frames, chunk_offset_s, chunk_offset_s + chunk_dur_s,
                            best.text ? best.text : "", best.avg_logprob, best.no_speech_prob) != 0) {
                wh_chunk_trial_free(&best);
                set_err(err, err_cap, "OOM allocating Whisper ASR segment");
                return TRIPI_AUDIO_ERR_OOM;
            }
        } else if (last_ts > 0.5 && last_ts < chunk_dur_s - 0.5) {
            advance_s = last_ts;
        }
    } else {
        if (wh_seg_push(segs, seek_frames, chunk_offset_s, chunk_offset_s + chunk_dur_s,
                        best.text ? best.text : "", best.avg_logprob, best.no_speech_prob) != 0) {
            wh_chunk_trial_free(&best);
            set_err(err, err_cap, "OOM allocating Whisper ASR segment");
            return TRIPI_AUDIO_ERR_OOM;
        }
    }

    wh_chunk_trial_free(&best);
    if (out_advance_s) *out_advance_s = advance_s;
    return TRIPI_AUDIO_OK;
}

/* ============================================================================
 * High-Level End-to-End Transcription / Translation (>30s Windowed)
 * ============================================================================ */

TriPiAudioError tripi_whisper_transcribe_pcm(const TriPiWhisper *w,
                                             const float *pcm_samples,
                                             size_t n_samples,
                                             uint32_t sample_rate,
                                             const TriPiWhisperDecodeOptions *opts,
                                             const TriPiAudioCancelToken *cancel,
                                             TriPiAsrResult *out_res,
                                             char *err,
                                             size_t err_cap) {
    if (!w || !pcm_samples || n_samples == 0u || !out_res) {
        set_err(err, err_cap, "invalid arguments to tripi_whisper_transcribe_pcm");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    memset(out_res, 0, sizeof(*out_res));
    if (tripi_audio_cancel_is_set(cancel)) {
        set_err(err, err_cap, "whisper transcription cancelled");
        return TRIPI_AUDIO_ERR_CANCELLED;
    }

    TriPiWhisperDecodeOptions opt;
    if (opts) opt = *opts;
    else tripi_whisper_decode_options_default(&opt);

    double t0 = monotonic_seconds();

    /* 1. Resample to 16 kHz if needed */
    TriPiAudioPcmBuffer resampled;
    memset(&resampled, 0, sizeof(resampled));
    const float *work_samples = pcm_samples;
    size_t work_len = n_samples;
    if (sample_rate != TRIPI_AUDIO_ASR_TARGET_SR) {
        TriPiAudioError rc = tripi_audio_resample_mono(
            pcm_samples, n_samples, sample_rate, TRIPI_AUDIO_ASR_TARGET_SR,
            opt.resample_mode, TRIPI_AUDIO_ASR_DEFAULT_MAX_BYTES,
            cancel, &resampled, err, err_cap);
        if (rc != TRIPI_AUDIO_OK) return rc;
        work_samples = resampled.samples;
        work_len     = resampled.n_samples;
    }

    double total_dur_s = (double)work_len / (double)TRIPI_AUDIO_ASR_TARGET_SR;
    uint32_t target_frames = w->cfg.max_source_positions * 2u; /* 3000 for 1500 pos */
    if (target_frames == 0u) target_frames = 3000u;
    size_t chunk_samples = (size_t)target_frames * TRIPI_AUDIO_ASR_DEFAULT_HOP; /* 480000 = 30s */

    char lang[TRIPI_AUDIO_LANG_MAX] = {0};
    if (opt.language[0]) {
        snprintf(lang, sizeof(lang), "%s", opt.language);
    }

    WhSegVec segs;
    memset(&segs, 0, sizeof(segs));

    size_t seek_sample = 0u;
    TriPiAudioError rc = TRIPI_AUDIO_OK;
    while (seek_sample < work_len) {
        if (tripi_audio_cancel_is_set(cancel)) {
            rc = TRIPI_AUDIO_ERR_CANCELLED;
            set_err(err, err_cap, "whisper transcription cancelled");
            break;
        }
        size_t rem = work_len - seek_sample;
        size_t cur_len = rem < chunk_samples ? rem : chunk_samples;
        double offset_s = (double)seek_sample / (double)TRIPI_AUDIO_ASR_TARGET_SR;
        double dur_s    = (double)cur_len     / (double)TRIPI_AUDIO_ASR_TARGET_SR;
        uint32_t seek_f = (uint32_t)(seek_sample / TRIPI_AUDIO_ASR_DEFAULT_HOP);

        TriPiLogMelSpec mel;
        rc = tripi_audio_extract_whisper_log_mel(work_samples + seek_sample, cur_len,
                                                 w->cfg.n_mels, target_frames,
                                                 cancel, &mel, err, err_cap);
        if (rc != TRIPI_AUDIO_OK) break;

        double adv_s = dur_s;
        rc = wh_decode_chunk(w, &mel, offset_s, dur_s, seek_f, &opt, lang, cancel,
                             &segs, &adv_s, err, err_cap);
        tripi_audio_log_mel_free(&mel);
        if (rc != TRIPI_AUDIO_OK) break;

        if (seek_sample + cur_len >= work_len) break;
        size_t adv_samples = (size_t)llround(adv_s * (double)TRIPI_AUDIO_ASR_TARGET_SR);
        if (adv_samples < (size_t)TRIPI_AUDIO_ASR_TARGET_SR) {
            adv_samples = cur_len; /* Guarantee forward progress */
        }
        seek_sample += adv_samples;
    }

    tripi_audio_pcm_free(&resampled);
    if (rc != TRIPI_AUDIO_OK) {
        for (size_t i = 0; i < segs.len; i++) free(segs.items[i].text);
        free(segs.items);
        return rc;
    }

    /* Concatenate segments into full transcript */
    size_t total_len = 0u;
    for (size_t i = 0; i < segs.len; i++) {
        size_t sl = strlen(segs.items[i].text);
        if (sl > 0u) {
            if (total_len > 0u) total_len += 1u;
            total_len += sl;
        }
    }
    char *full_text = (char *)malloc(total_len + 1u);
    if (!full_text) {
        for (size_t i = 0; i < segs.len; i++) free(segs.items[i].text);
        free(segs.items);
        set_err(err, err_cap, "OOM concatenating Whisper transcript");
        return TRIPI_AUDIO_ERR_OOM;
    }
    size_t pos = 0u;
    for (size_t i = 0; i < segs.len; i++) {
        size_t sl = strlen(segs.items[i].text);
        if (sl == 0u) continue;
        if (pos > 0u) full_text[pos++] = ' ';
        memcpy(full_text + pos, segs.items[i].text, sl);
        pos += sl;
    }
    full_text[pos] = '\0';

    double wall_s = monotonic_seconds() - t0;
    if (wall_s < 0.0) wall_s = 0.0;
    double rtf = 0.0;
    (void)tripi_audio_compute_rtf(wall_s, total_dur_s, &rtf);

    out_res->is_translation   = opt.is_translation;
    snprintf(out_res->language, sizeof(out_res->language), "%s", lang[0] ? lang : "en");
    out_res->audio_duration_s = total_dur_s;
    out_res->wall_s           = wall_s;
    out_res->rtf              = rtf;
    out_res->text             = full_text;
    out_res->segments         = segs.items;
    out_res->n_segments       = segs.len;
    return TRIPI_AUDIO_OK;
}

TriPiAudioError tripi_whisper_transcribe_wav(const TriPiWhisper *w,
                                             const uint8_t *wav_bytes,
                                             size_t wav_len,
                                             const TriPiWhisperDecodeOptions *opts,
                                             const TriPiAudioCancelToken *cancel,
                                             TriPiAsrResult *out_res,
                                             char *err,
                                             size_t err_cap) {
    if (!w || !out_res) {
        set_err(err, err_cap, "invalid arguments to tripi_whisper_transcribe_wav");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    TriPiWavLimits lim;
    tripi_audio_wav_limits_default(&lim);
    TriPiAudioPcmBuffer pcm;
    TriPiAudioError rc = tripi_audio_wav_parse(wav_bytes, wav_len, &lim, cancel, &pcm, err, err_cap);
    if (rc != TRIPI_AUDIO_OK) return rc;

    rc = tripi_whisper_transcribe_pcm(w, pcm.samples, pcm.n_samples, pcm.sample_rate,
                                      opts, cancel, out_res, err, err_cap);
    tripi_audio_pcm_free(&pcm);
    return rc;
}

/* ============================================================================
 * Integration with tripi_audio.h (TriPiAsrCapability & TriPiAudioAsrBackend)
 * ============================================================================ */

TriPiAudioError tripi_whisper_fill_capability(const TriPiWhisper *w,
                                              TriPiAsrCapability *out_cap) {
    if (!w || !out_cap) return TRIPI_AUDIO_ERR_INVALID_ARG;
    tripi_audio_asr_capability_init(out_cap);
    snprintf(out_cap->model_id, sizeof(out_cap->model_id), "%s", w->model_id);
    memcpy(out_cap->checkpoint_sha256, w->sha256, TRIPI_SHA256_HEX);
    out_cap->verified             = tripi_audio_is_valid_sha256_hex(w->sha256);
    out_cap->supports_translation = w->cfg.is_multilingual && (w->cfg.translate_id >= 0);
    out_cap->supports_timestamps  = (w->cfg.timestamp_begin_id >= 0);
    out_cap->target_sample_rate   = TRIPI_AUDIO_ASR_TARGET_SR;
    out_cap->n_mels               = w->cfg.n_mels;
    out_cap->max_duration_s       = TRIPI_AUDIO_ASR_DEFAULT_MAX_DUR_S;
    out_cap->max_sample_rate      = TRIPI_AUDIO_MAX_SAMPLE_RATE;
    out_cap->max_output_bytes     = TRIPI_AUDIO_ASR_DEFAULT_MAX_BYTES;
    return TRIPI_AUDIO_OK;
}

static TriPiAudioError wh_audio_decode_chunk_cb(const TriPiAsrChunkInput *in,
                                                TriPiAsrChunkOutput *out,
                                                void *ctx,
                                                char *err,
                                                size_t err_cap) {
    const TriPiWhisper *w = (const TriPiWhisper *)ctx;
    if (!w || !in || !in->log_mel || !out || !out->text || out->text_cap == 0u) {
        set_err(err, err_cap, "invalid whisper chunk callback args");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }

    /* Pad/copy incoming mel to exact Whisper target_frames if shorter */
    uint32_t target_frames = w->cfg.max_source_positions * 2u;
    if (target_frames == 0u) target_frames = 3000u;

    TriPiLogMelSpec padded;
    const TriPiLogMelSpec *use_mel = in->log_mel;
    memset(&padded, 0, sizeof(padded));
    if (in->log_mel->n_frames != target_frames) {
        padded.n_mels      = in->log_mel->n_mels;
        padded.n_frames    = target_frames;
        padded.n_fft       = in->log_mel->n_fft;
        padded.hop_length  = in->log_mel->hop_length;
        padded.sample_rate = in->log_mel->sample_rate;
        padded.data = (float *)calloc((size_t)padded.n_mels * target_frames, sizeof(float));
        if (!padded.data) {
            set_err(err, err_cap, "OOM padding chunk mel");
            return TRIPI_AUDIO_ERR_OOM;
        }
        uint32_t copy_f = in->log_mel->n_frames < target_frames ? in->log_mel->n_frames : target_frames;
        for (uint32_t m = 0; m < padded.n_mels; m++) {
            memcpy(padded.data + (size_t)m * target_frames,
                   in->log_mel->data + (size_t)m * in->log_mel->n_frames,
                   copy_f * sizeof(float));
        }
        use_mel = &padded;
    }

    TriPiWhisperDecodeOptions opt;
    tripi_whisper_decode_options_default(&opt);
    opt.is_translation    = in->is_translation;
    opt.return_timestamps = false;

    char lang[TRIPI_AUDIO_LANG_MAX] = {0};
    if (in->language_hint && in->language_hint[0]) {
        snprintf(lang, sizeof(lang), "%s", in->language_hint);
    }

    WhSegVec segs;
    memset(&segs, 0, sizeof(segs));
    double dur_s = in->chunk ? (in->chunk->end_s - in->chunk->start_s) : 30.0;
    uint32_t seek_f = in->chunk ? (uint32_t)(in->chunk->start_sample / TRIPI_AUDIO_ASR_DEFAULT_HOP) : 0u;
    TriPiAudioError rc = wh_decode_chunk(w, use_mel, 0.0, dur_s, seek_f, &opt, lang,
                                         in->cancel, &segs, NULL, err, err_cap);
    tripi_audio_log_mel_free(&padded);
    if (rc != TRIPI_AUDIO_OK) {
        for (size_t i = 0; i < segs.len; i++) free(segs.items[i].text);
        free(segs.items);
        return rc;
    }

    out->text[0] = '\0';
    size_t pos = 0u;
    double lp_sum = 0.0;
    double ns_max = 0.0;
    for (size_t i = 0; i < segs.len; i++) {
        lp_sum += segs.items[i].avg_logprob;
        if (segs.items[i].no_speech_prob > ns_max) ns_max = segs.items[i].no_speech_prob;
        const char *st = segs.items[i].text;
        size_t sl = strlen(st);
        if (sl > 0u && pos + sl + 2u < out->text_cap) {
            if (pos > 0u) out->text[pos++] = ' ';
            memcpy(out->text + pos, st, sl);
            pos += sl;
            out->text[pos] = '\0';
        }
        free(segs.items[i].text);
    }
    free(segs.items);

    out->avg_logprob    = segs.len ? (lp_sum / (double)segs.len) : 0.0;
    out->no_speech_prob = ns_max;
    if (lang[0]) {
        snprintf(out->detected_language, sizeof(out->detected_language), "%s", lang);
    }
    return TRIPI_AUDIO_OK;
}

TriPiAudioError tripi_whisper_make_audio_backend(const TriPiWhisper *w,
                                                 TriPiAudioAsrBackend *out_backend) {
    if (!w || !out_backend) return TRIPI_AUDIO_ERR_INVALID_ARG;
    memset(out_backend, 0, sizeof(*out_backend));
    TriPiAudioError rc = tripi_whisper_fill_capability(w, &out_backend->cap);
    if (rc != TRIPI_AUDIO_OK) return rc;
    out_backend->decode_fn = wh_audio_decode_chunk_cb;
    out_backend->ctx       = (void *)w;
    return TRIPI_AUDIO_OK;
}
