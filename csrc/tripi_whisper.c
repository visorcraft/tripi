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
#include <stdatomic.h>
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

/* Runtime optimization knobs (read once at entry to top-level API, never inside workers). */
static bool wh_env_bf16_enabled(void) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
    const char *e = getenv("TRIPI_WHISPER_BF16");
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

/* Return 0 = full 30s exact context (default), 1 = dynamic short-clip trimming,
 * 2 = explicit encoder frame budget in *out_explicit_ctx. */
static int wh_env_audio_ctx_mode(uint32_t *out_explicit_ctx) {
    if (out_explicit_ctx) *out_explicit_ctx = 0u;
    const char *e = getenv("TRIPI_WHISPER_AUDIO_CTX");
    if (!e || !e[0] || strcmp(e, "0") == 0 ||
        strcasecmp(e, "full") == 0 || strcasecmp(e, "off") == 0) {
        return 0;
    }
    if (strcasecmp(e, "auto") == 0 || strcasecmp(e, "trim") == 0 ||
        strcasecmp(e, "dynamic") == 0) {
        return 1;
    }
    if (e[0] >= '0' && e[0] <= '9') {
        errno = 0;
        char *endp = NULL;
        long v = strtol(e, &endp, 10);
        if (errno == 0 && endp != e && *endp == '\0' && v > 0 && v <= (long)WH_MAX_SRC_POS) {
            if (out_explicit_ctx) *out_explicit_ctx = (uint32_t)v;
            return 2;
        }
    }
    return 0;
}

#if defined(__aarch64__) && defined(__ARM_NEON)
/* 5th-order Cephes minimax expf on [-ln2/2, ln2/2] (< 2e-7 relative error). */
static inline float32x4_t wh_fast_exp_f32x4(float32x4_t x) {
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
    float32x4_t res = vmulq_f32(y, pow2n);
    return vbslq_f32(underflow, vdupq_n_f32(0.0f), res);
}

/* Abramowitz & Stegun 7.1.26 erf (max abs error <= 1.5e-7). */
static inline float32x4_t wh_erf_f32x4(float32x4_t x) {
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t one  = vdupq_n_f32(1.0f);
    float32x4_t z = vabsq_f32(x);
    float32x4_t t = vdivq_f32(one, vfmaq_f32(one, vdupq_n_f32(0.3275911f), z));
    float32x4_t p = vdupq_n_f32(1.061405429f);
    p = vfmaq_f32(vdupq_n_f32(-1.453152027f), p, t);
    p = vfmaq_f32(vdupq_n_f32( 1.421413741f), p, t);
    p = vfmaq_f32(vdupq_n_f32(-0.284496736f), p, t);
    p = vfmaq_f32(vdupq_n_f32( 0.254829592f), p, t);
    float32x4_t e = wh_fast_exp_f32x4(vnegq_f32(vmulq_f32(z, z)));
    float32x4_t r = vfmsq_f32(one, vmulq_f32(p, t), e);
    return vbslq_f32(vcltq_f32(x, zero), vnegq_f32(r), r);
}

static inline float32x4_t wh_gelu_f32x4(float32x4_t x) {
    const float32x4_t half      = vdupq_n_f32(0.5f);
    const float32x4_t one       = vdupq_n_f32(1.0f);
    const float32x4_t inv_sqrt2 = vdupq_n_f32((float)M_SQRT1_2);
    float32x4_t e = wh_erf_f32x4(vmulq_f32(x, inv_sqrt2));
    return vmulq_f32(vmulq_f32(half, x), vaddq_f32(one, e));
}
#else
static inline float wh_fast_exp_f32(float x) {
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

static inline float wh_gelu_fast_f32(float x) {
    float z = fabsf(x * (float)M_SQRT1_2);
    float t = 1.0f / (1.0f + 0.3275911f * z);
    float p = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t
                - 0.284496736f) * t + 0.254829592f) * t;
    float r = 1.0f - p * wh_fast_exp_f32(-z * z);
    float e = (x < 0.0f) ? -r : r;
    return 0.5f * x * (1.0f + e);
}
#endif

typedef struct {
    float         *buf;
    const float   *src;
    size_t         n;
    TriPiExecutor *ex;
} WhElemTask;

static void wh_add_worker(int tid, int nt, void *ctx) {
    WhElemTask *t = (WhElemTask *)ctx;
    int chunks = (int)((t->n + 255u) / 256u);
    int lo = 0, hi = chunks;
    if (nt > 1 && t->ex && wh_executor_linked()) {
        tripi_executor_split_range(t->ex, tid, nt, chunks, 1, &lo, &hi);
    }
    size_t i = (size_t)lo * 256u;
    size_t end = (size_t)hi * 256u;
    if (end > t->n) end = t->n;
#if defined(__aarch64__) && defined(__ARM_NEON)
    for (; i + 8u <= end; i += 8u) {
        vst1q_f32(t->buf + i,      vaddq_f32(vld1q_f32(t->buf + i),      vld1q_f32(t->src + i)));
        vst1q_f32(t->buf + i + 4u, vaddq_f32(vld1q_f32(t->buf + i + 4u), vld1q_f32(t->src + i + 4u)));
    }
    for (; i + 4u <= end; i += 4u) {
        vst1q_f32(t->buf + i, vaddq_f32(vld1q_f32(t->buf + i), vld1q_f32(t->src + i)));
    }
#endif
    for (; i < end; i++) t->buf[i] += t->src[i];
}

static void wh_add_inplace_par(TriPiExecutor *ex, float *dst, const float *src, size_t n) {
    if (n == 0u) return;
    WhElemTask task = { dst, src, n, ex };
    if (ex && wh_executor_linked() && tripi_executor_get_active_threads(ex) > 1 && n >= 16384u) {
        tripi_executor_dispatch(ex, wh_add_worker, &task);
    } else {
        wh_add_worker(0, 1, &task);
    }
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

/* Quantize one activation row x[0..cols-1] into Q8_0 (int8_t xq[cols] + float xd[cols/32]). */
static inline void wh_quant_row_q8_0(const float * restrict x, uint32_t cols,
                                     int8_t * restrict xq, float * restrict xd) {
    const uint32_t nb = cols / 32u;
    for (uint32_t b = 0u; b < nb; b++) {
        const float *xb = x + (size_t)b * 32u;
        int8_t *qb = xq + (size_t)b * 32u;
#if defined(__aarch64__) && defined(__ARM_NEON)
        float32x4_t vmax0 = vabsq_f32(vld1q_f32(xb));
        float32x4_t vmax1 = vabsq_f32(vld1q_f32(xb + 4u));
        float32x4_t vmax2 = vabsq_f32(vld1q_f32(xb + 8u));
        float32x4_t vmax3 = vabsq_f32(vld1q_f32(xb + 12u));
        vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(xb + 16u)));
        vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(xb + 20u)));
        vmax2 = vmaxq_f32(vmax2, vabsq_f32(vld1q_f32(xb + 24u)));
        vmax3 = vmaxq_f32(vmax3, vabsq_f32(vld1q_f32(xb + 28u)));
        float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vmax0, vmax1), vmaxq_f32(vmax2, vmax3)));
        if (amax == 0.0f) {
            xd[b] = 0.0f;
            vst1q_s8(qb, vdupq_n_s8(0));
            vst1q_s8(qb + 16u, vdupq_n_s8(0));
            continue;
        }
        xd[b] = amax * (1.0f / 127.0f);
        const float inv = 127.0f / amax;
        const int32x4_t vlo = vdupq_n_s32(-127);
        const int32x4_t vhi = vdupq_n_s32(127);
        for (int j = 0; j < 32; j += 16) {
            int32x4_t i0 = vmaxq_s32(vlo, vminq_s32(vhi, vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xb + j + 0),  inv))));
            int32x4_t i1 = vmaxq_s32(vlo, vminq_s32(vhi, vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xb + j + 4),  inv))));
            int32x4_t i2 = vmaxq_s32(vlo, vminq_s32(vhi, vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xb + j + 8),  inv))));
            int32x4_t i3 = vmaxq_s32(vlo, vminq_s32(vhi, vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xb + j + 12), inv))));
            int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            vst1q_s8(qb + j, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
        }
#else
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float a = fabsf(xb[j]);
            if (a > amax) amax = a;
        }
        if (amax == 0.0f) {
            xd[b] = 0.0f;
            memset(qb, 0, 32u);
            continue;
        }
        xd[b] = amax * (1.0f / 127.0f);
        float inv = 127.0f / amax;
        for (int j = 0; j < 32; j++) {
            long q = lrintf(xb[j] * inv);
            if (q > 127L) q = 127L;
            if (q < -127L) q = -127L;
            qb[j] = (int8_t)q;
        }
#endif
    }
}

/* Dot pre-quantized activation row (xq, xd) against one Q8_0 weight row. */
static inline float wh_dot_q8_0_prequant(const uint8_t * restrict w_row,
                                         const int8_t * restrict xq,
                                         const float * restrict xd,
                                         uint32_t nb) {
    float sum = 0.0f;
    for (uint32_t b = 0u; b < nb; b++) {
        const uint8_t *blk = w_row + (size_t)b * 34u;
        uint16_t dh = 0u;
        memcpy(&dh, blk, 2u);
        float dw = wh_fp16_to_f32(dh);
        float dx = xd[b];
        if (dw == 0.0f || dx == 0.0f) continue;
        const int8_t *wq = (const int8_t *)(blk + 2u);
        const int8_t *xb = xq + (size_t)b * 32u;
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
        int32x4_t idot = vdupq_n_s32(0);
        idot = vdotq_s32(idot, vld1q_s8(wq),      vld1q_s8(xb));
        idot = vdotq_s32(idot, vld1q_s8(wq + 16), vld1q_s8(xb + 16));
        sum += (float)vaddvq_s32(idot) * (dw * dx);
#else
        int32_t idot = 0;
        for (int j = 0; j < 32; j++) idot += (int32_t)wq[j] * (int32_t)xb[j];
        sum += (float)idot * (dw * dx);
#endif
    }
    return sum;
}

/* 4-row-unrolled GEMV inner helpers (M == 1 fast path: 4x X reuse). */
static inline void wh_dot_f32_4rows(const float * restrict w0, const float * restrict w1,
                                    const float * restrict w2, const float * restrict w3,
                                    const float * restrict x, uint32_t n, float out[4]) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
    float32x4_t c0 = vdupq_n_f32(0.0f), c1 = vdupq_n_f32(0.0f);
    float32x4_t d0 = vdupq_n_f32(0.0f), d1 = vdupq_n_f32(0.0f);
    uint32_t k = 0u;
    for (; k + 8u <= n; k += 8u) {
        float32x4_t xl = vld1q_f32(x + k);
        float32x4_t xh = vld1q_f32(x + k + 4u);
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

static inline void wh_dot_f16_4rows(const uint16_t * restrict w0, const uint16_t * restrict w1,
                                    const uint16_t * restrict w2, const uint16_t * restrict w3,
                                    const float * restrict x, uint32_t n, float out[4]) {
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
    float32x4_t c0 = vdupq_n_f32(0.0f), c1 = vdupq_n_f32(0.0f);
    float32x4_t d0 = vdupq_n_f32(0.0f), d1 = vdupq_n_f32(0.0f);
    uint32_t k = 0u;
    for (; k + 8u <= n; k += 8u) {
        float32x4_t xl = vld1q_f32(x + k);
        float32x4_t xh = vld1q_f32(x + k + 4u);
        float16x8_t h0 = vld1q_f16((const __fp16 *)(w0 + k));
        float16x8_t h1 = vld1q_f16((const __fp16 *)(w1 + k));
        float16x8_t h2 = vld1q_f16((const __fp16 *)(w2 + k));
        float16x8_t h3 = vld1q_f16((const __fp16 *)(w3 + k));
        a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(h0)), xl); a1 = vfmaq_f32(a1, vcvt_f32_f16(vget_high_f16(h0)), xh);
        b0 = vfmaq_f32(b0, vcvt_f32_f16(vget_low_f16(h1)), xl); b1 = vfmaq_f32(b1, vcvt_f32_f16(vget_high_f16(h1)), xh);
        c0 = vfmaq_f32(c0, vcvt_f32_f16(vget_low_f16(h2)), xl); c1 = vfmaq_f32(c1, vcvt_f32_f16(vget_high_f16(h2)), xh);
        d0 = vfmaq_f32(d0, vcvt_f32_f16(vget_low_f16(h3)), xl); d1 = vfmaq_f32(d1, vcvt_f32_f16(vget_high_f16(h3)), xh);
    }
    float s0 = vaddvq_f32(vaddq_f32(a0, a1));
    float s1 = vaddvq_f32(vaddq_f32(b0, b1));
    float s2 = vaddvq_f32(vaddq_f32(c0, c1));
    float s3 = vaddvq_f32(vaddq_f32(d0, d1));
    for (; k < n; k++) {
        float xv = x[k];
        s0 += wh_fp16_to_f32(w0[k]) * xv;
        s1 += wh_fp16_to_f32(w1[k]) * xv;
        s2 += wh_fp16_to_f32(w2[k]) * xv;
        s3 += wh_fp16_to_f32(w3[k]) * xv;
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint32_t k = 0u; k < n; k++) {
        float xv = x[k];
        s0 += wh_fp16_to_f32(w0[k]) * xv;
        s1 += wh_fp16_to_f32(w1[k]) * xv;
        s2 += wh_fp16_to_f32(w2[k]) * xv;
        s3 += wh_fp16_to_f32(w3[k]) * xv;
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
#endif
}

static inline void wh_dot_q8_0_4rows_prequant(const uint8_t * restrict w0,
                                              const uint8_t * restrict w1,
                                              const uint8_t * restrict w2,
                                              const uint8_t * restrict w3,
                                              const int8_t * restrict xq,
                                              const float * restrict xd,
                                              uint32_t nb, float out[4]) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint32_t b = 0u; b < nb; b++) {
        float dx = xd[b];
        if (dx == 0.0f) continue;
        const size_t boff = (size_t)b * 34u;
        const int8_t *xb  = xq + (size_t)b * 32u;
        uint16_t h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u;
        memcpy(&h0, w0 + boff, 2u); memcpy(&h1, w1 + boff, 2u);
        memcpy(&h2, w2 + boff, 2u); memcpy(&h3, w3 + boff, 2u);
        float d0 = wh_fp16_to_f32(h0) * dx;
        float d1 = wh_fp16_to_f32(h1) * dx;
        float d2 = wh_fp16_to_f32(h2) * dx;
        float d3 = wh_fp16_to_f32(h3) * dx;
        const int8_t *q0 = (const int8_t *)(w0 + boff + 2u);
        const int8_t *q1 = (const int8_t *)(w1 + boff + 2u);
        const int8_t *q2 = (const int8_t *)(w2 + boff + 2u);
        const int8_t *q3 = (const int8_t *)(w3 + boff + 2u);
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
        int8x16_t xl = vld1q_s8(xb);
        int8x16_t xh = vld1q_s8(xb + 16);
        int32x4_t i0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(q0), xl), vld1q_s8(q0 + 16), xh);
        int32x4_t i1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(q1), xl), vld1q_s8(q1 + 16), xh);
        int32x4_t i2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(q2), xl), vld1q_s8(q2 + 16), xh);
        int32x4_t i3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(q3), xl), vld1q_s8(q3 + 16), xh);
        s0 += (float)vaddvq_s32(i0) * d0;
        s1 += (float)vaddvq_s32(i1) * d1;
        s2 += (float)vaddvq_s32(i2) * d2;
        s3 += (float)vaddvq_s32(i3) * d3;
#else
        int32_t i0 = 0, i1 = 0, i2 = 0, i3 = 0;
        for (int j = 0; j < 32; j++) {
            int32_t xv = (int32_t)xb[j];
            i0 += (int32_t)q0[j] * xv;
            i1 += (int32_t)q1[j] * xv;
            i2 += (int32_t)q2[j] * xv;
            i3 += (int32_t)q3[j] * xv;
        }
        s0 += (float)i0 * d0; s1 += (float)i1 * d1; s2 += (float)i2 * d2; s3 += (float)i3 * d3;
#endif
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

/* ============================================================================
 * L1/L2-Blocked GEMM (FP32 NEON 8x8, BF16 BFMMLA 8x8, Q8_0 I8MM/SDOT, Portable)
 * ============================================================================ */

typedef enum {
    WH_EPI_NONE = 0,
    WH_EPI_ADD  = 1, /* Y += acc + bias (fused residual add) */
    WH_EPI_GELU = 2  /* Y  = gelu(acc + bias) (fused FFN FC1 / Conv stem) */
} WhEpilogue;

/* Blocking constants tuned for Cortex-A720 (64 KiB L1D, 512 KiB private L2/core):
 * Per-worker working set (FP32):
 *   packW: NC * KC * 4 = 32 * 256 * 4 = 32 KiB
 *   packX: MC * KC * 4 = 32 * 256 * 4 = 32 KiB
 *   y_loc: MB * NC * 4 = 256 * 32 * 4 = 32 KiB
 *   Total per worker = 96 KiB (<< 512 KiB private L2; 8x8 micro-panels fit in L1D).
 * Per-worker working set (BF16 BFMMLA):
 *   packW: NC * KC_BF * 2 = 32 * 512 * 2 = 32 KiB
 *   packX: MC * KC_BF * 2 = 32 * 512 * 2 = 32 KiB
 *   y_loc: MB * NC * 4    = 256 * 32 * 4 = 32 KiB
 *   Total per worker = 96 KiB. */
#define WH_GEMM_NC     32u
#define WH_GEMM_MC     32u
#define WH_GEMM_MB     256u
#define WH_GEMM_KC_F32 256u
#define WH_GEMM_KC_BF  512u
#define WH_GEMM_SLOT_BYTES (128u * 1024u) /* 128 KiB aligned per worker slot */

typedef struct {
    uint8_t *worker_buf;  /* [n_slots * WH_GEMM_SLOT_BYTES] 64B-aligned */
    int      n_slots;
    int8_t  *q8_xq;       /* Reusable pre-quantized X buffer for Q8_0 [cap_xq] */
    size_t   cap_xq;
    float   *q8_xd;       /* Reusable pre-quantized X scales [cap_xd] */
    size_t   cap_xd;
} WhGemmScratch;

static void wh_gemm_scratch_free(WhGemmScratch *s) {
    if (!s) return;
    free(s->worker_buf);
    free(s->q8_xq);
    free(s->q8_xd);
    memset(s, 0, sizeof(*s));
}

static int wh_gemm_scratch_ensure(WhGemmScratch *s, int n_slots, size_t need_xq, size_t need_xd) {
    if (n_slots < 1) n_slots = 1;
    if (n_slots > TRIPI_EXEC_MAX_THREADS) n_slots = TRIPI_EXEC_MAX_THREADS;
    if (s->n_slots < n_slots || !s->worker_buf) {
        free(s->worker_buf);
        s->worker_buf = (uint8_t *)wh_aligned_alloc((size_t)n_slots * WH_GEMM_SLOT_BYTES);
        if (!s->worker_buf) { s->n_slots = 0; return -1; }
        s->n_slots = n_slots;
    }
    if (need_xq > s->cap_xq) {
        free(s->q8_xq);
        s->q8_xq = (int8_t *)wh_aligned_alloc(need_xq);
        if (!s->q8_xq) { s->cap_xq = 0u; return -1; }
        s->cap_xq = need_xq;
    }
    if (need_xd > s->cap_xd) {
        free(s->q8_xd);
        s->q8_xd = (float *)wh_aligned_alloc(need_xd * sizeof(float));
        if (!s->q8_xd) { s->cap_xd = 0u; return -1; }
        s->cap_xd = need_xd;
    }
    return 0;
}

static inline void wh_apply_epilogue_row(float * restrict dst, const float * restrict acc,
                                         const float * restrict bias, uint32_t nc,
                                         WhEpilogue epi) {
    uint32_t j = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (epi == WH_EPI_NONE) {
        if (bias) {
            for (; j + 4u <= nc; j += 4u) {
                vst1q_f32(dst + j, vaddq_f32(vld1q_f32(acc + j), vld1q_f32(bias + j)));
            }
        } else {
            for (; j + 4u <= nc; j += 4u) {
                vst1q_f32(dst + j, vld1q_f32(acc + j));
            }
        }
    } else if (epi == WH_EPI_ADD) {
        if (bias) {
            for (; j + 4u <= nc; j += 4u) {
                float32x4_t v = vaddq_f32(vld1q_f32(acc + j), vld1q_f32(bias + j));
                vst1q_f32(dst + j, vaddq_f32(vld1q_f32(dst + j), v));
            }
        } else {
            for (; j + 4u <= nc; j += 4u) {
                vst1q_f32(dst + j, vaddq_f32(vld1q_f32(dst + j), vld1q_f32(acc + j)));
            }
        }
    } else {
        if (bias) {
            for (; j + 4u <= nc; j += 4u) {
                float32x4_t v = vaddq_f32(vld1q_f32(acc + j), vld1q_f32(bias + j));
                vst1q_f32(dst + j, wh_gelu_f32x4(v));
            }
        } else {
            for (; j + 4u <= nc; j += 4u) {
                vst1q_f32(dst + j, wh_gelu_f32x4(vld1q_f32(acc + j)));
            }
        }
    }
#endif
    for (; j < nc; j++) {
        float v = bias ? (acc[j] + bias[j]) : acc[j];
        if (epi == WH_EPI_ADD) dst[j] += v;
        else if (epi == WH_EPI_GELU) {
#if defined(__aarch64__) && defined(__ARM_NEON)
            dst[j] = wh_gelu_exact(v);
#else
            dst[j] = wh_gelu_fast_f32(v);
#endif
        } else {
            dst[j] = v;
        }
    }
}

/* Pack up to 8 W rows [n0..n0+nr-1, k0..k0+kc-1] into [kc, 8] FP32 (widening F16 once). */
static void wh_pack_w_f32_nr8(const WhMat *mat, uint32_t n0, uint32_t nr,
                              uint32_t k0, uint32_t kc, float * restrict dst) {
    const uint32_t cols = mat->cols;
    if (mat->dtype == TRIPI_WHISPER_DTYPE_F32) {
        const float *r[8];
        for (uint32_t i = 0u; i < nr; i++) r[i] = mat->f32 + (size_t)(n0 + i) * cols + k0;
        for (uint32_t k = 0u; k < kc; k++) {
            float *d = dst + (size_t)k * 8u;
            for (uint32_t i = 0u; i < nr; i++) d[i] = r[i][k];
            for (uint32_t i = nr; i < 8u; i++) d[i] = 0.0f;
        }
    } else {
        const uint16_t *r[8];
        for (uint32_t i = 0u; i < nr; i++) r[i] = mat->f16 + (size_t)(n0 + i) * cols + k0;
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        if (nr == 8u) {
            uint32_t k = 0u;
            for (; k + 4u <= kc; k += 4u) {
                float32x4_t f0 = vcvt_f32_f16(vld1_f16((const __fp16 *)(r[0] + k)));
                float32x4_t f1 = vcvt_f32_f16(vld1_f16((const __fp16 *)(r[1] + k)));
                float32x4_t f2 = vcvt_f32_f16(vld1_f16((const __fp16 *)(r[2] + k)));
                float32x4_t f3 = vcvt_f32_f16(vld1_f16((const __fp16 *)(r[3] + k)));
                float32x4_t f4 = vcvt_f32_f16(vld1_f16((const __fp16 *)(r[4] + k)));
                float32x4_t f5 = vcvt_f32_f16(vld1_f16((const __fp16 *)(r[5] + k)));
                float32x4_t f6 = vcvt_f32_f16(vld1_f16((const __fp16 *)(r[6] + k)));
                float32x4_t f7 = vcvt_f32_f16(vld1_f16((const __fp16 *)(r[7] + k)));
                /* Transpose two 4x4 blocks -> 4 rows of 8 floats */
                float32x4_t a0 = vtrn1q_f32(f0, f1), a1 = vtrn2q_f32(f0, f1);
                float32x4_t a2 = vtrn1q_f32(f2, f3), a3 = vtrn2q_f32(f2, f3);
                float32x4_t b0 = vtrn1q_f32(f4, f5), b1 = vtrn2q_f32(f4, f5);
                float32x4_t b2 = vtrn1q_f32(f6, f7), b3 = vtrn2q_f32(f6, f7);
                vst1q_f32(dst + (size_t)(k + 0u) * 8u + 0u, vcombine_f32(vget_low_f32(a0),  vget_low_f32(a2)));
                vst1q_f32(dst + (size_t)(k + 0u) * 8u + 4u, vcombine_f32(vget_low_f32(b0),  vget_low_f32(b2)));
                vst1q_f32(dst + (size_t)(k + 1u) * 8u + 0u, vcombine_f32(vget_low_f32(a1),  vget_low_f32(a3)));
                vst1q_f32(dst + (size_t)(k + 1u) * 8u + 4u, vcombine_f32(vget_low_f32(b1),  vget_low_f32(b3)));
                vst1q_f32(dst + (size_t)(k + 2u) * 8u + 0u, vcombine_f32(vget_high_f32(a0), vget_high_f32(a2)));
                vst1q_f32(dst + (size_t)(k + 2u) * 8u + 4u, vcombine_f32(vget_high_f32(b0), vget_high_f32(b2)));
                vst1q_f32(dst + (size_t)(k + 3u) * 8u + 0u, vcombine_f32(vget_high_f32(a1), vget_high_f32(a3)));
                vst1q_f32(dst + (size_t)(k + 3u) * 8u + 4u, vcombine_f32(vget_high_f32(b1), vget_high_f32(b3)));
            }
            for (; k < kc; k++) {
                float *d = dst + (size_t)k * 8u;
                for (uint32_t i = 0u; i < 8u; i++) d[i] = wh_fp16_to_f32(r[i][k]);
            }
            return;
        }
#endif
        for (uint32_t k = 0u; k < kc; k++) {
            float *d = dst + (size_t)k * 8u;
            for (uint32_t i = 0u; i < nr; i++) d[i] = wh_fp16_to_f32(r[i][k]);
            for (uint32_t i = nr; i < 8u; i++) d[i] = 0.0f;
        }
    }
}

/* FP32 microkernel: accumulates C[0..mr-1, 0..7] += X[0..mr-1, 0..kc-1] * packW[0..kc-1, 0..7]. */
static void wh_ukernel_f32_8x8(const float * restrict x_panel, uint32_t x_stride,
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
            c00 = vld1q_f32(c_buf + (size_t)0 * c_stride);     c01 = vld1q_f32(c_buf + (size_t)0 * c_stride + 4u);
            c10 = vld1q_f32(c_buf + (size_t)1 * c_stride);     c11 = vld1q_f32(c_buf + (size_t)1 * c_stride + 4u);
            c20 = vld1q_f32(c_buf + (size_t)2 * c_stride);     c21 = vld1q_f32(c_buf + (size_t)2 * c_stride + 4u);
            c30 = vld1q_f32(c_buf + (size_t)3 * c_stride);     c31 = vld1q_f32(c_buf + (size_t)3 * c_stride + 4u);
            c40 = vld1q_f32(c_buf + (size_t)4 * c_stride);     c41 = vld1q_f32(c_buf + (size_t)4 * c_stride + 4u);
            c50 = vld1q_f32(c_buf + (size_t)5 * c_stride);     c51 = vld1q_f32(c_buf + (size_t)5 * c_stride + 4u);
            c60 = vld1q_f32(c_buf + (size_t)6 * c_stride);     c61 = vld1q_f32(c_buf + (size_t)6 * c_stride + 4u);
            c70 = vld1q_f32(c_buf + (size_t)7 * c_stride);     c71 = vld1q_f32(c_buf + (size_t)7 * c_stride + 4u);
        }
        const float *x0 = x_panel + (size_t)0 * x_stride;
        const float *x1 = x_panel + (size_t)1 * x_stride;
        const float *x2 = x_panel + (size_t)2 * x_stride;
        const float *x3 = x_panel + (size_t)3 * x_stride;
        const float *x4 = x_panel + (size_t)4 * x_stride;
        const float *x5 = x_panel + (size_t)5 * x_stride;
        const float *x6 = x_panel + (size_t)6 * x_stride;
        const float *x7 = x_panel + (size_t)7 * x_stride;
        const float *wp = w_panel;
        uint32_t k = 0u;
        for (; k + 4u <= kc; k += 4u) {
            float32x4_t v0 = vld1q_f32(x0 + k), v1 = vld1q_f32(x1 + k);
            float32x4_t v2 = vld1q_f32(x2 + k), v3 = vld1q_f32(x3 + k);
            float32x4_t v4 = vld1q_f32(x4 + k), v5 = vld1q_f32(x5 + k);
            float32x4_t v6 = vld1q_f32(x6 + k), v7 = vld1q_f32(x7 + k);
            #define WH_F32_8X8_STEP(LANE) do { \
                float32x4_t wl = vld1q_f32(wp); \
                float32x4_t wh = vld1q_f32(wp + 4u); \
                wp += 8u; \
                c00 = vfmaq_laneq_f32(c00, wl, v0, LANE); c01 = vfmaq_laneq_f32(c01, wh, v0, LANE); \
                c10 = vfmaq_laneq_f32(c10, wl, v1, LANE); c11 = vfmaq_laneq_f32(c11, wh, v1, LANE); \
                c20 = vfmaq_laneq_f32(c20, wl, v2, LANE); c21 = vfmaq_laneq_f32(c21, wh, v2, LANE); \
                c30 = vfmaq_laneq_f32(c30, wl, v3, LANE); c31 = vfmaq_laneq_f32(c31, wh, v3, LANE); \
                c40 = vfmaq_laneq_f32(c40, wl, v4, LANE); c41 = vfmaq_laneq_f32(c41, wh, v4, LANE); \
                c50 = vfmaq_laneq_f32(c50, wl, v5, LANE); c51 = vfmaq_laneq_f32(c51, wh, v5, LANE); \
                c60 = vfmaq_laneq_f32(c60, wl, v6, LANE); c61 = vfmaq_laneq_f32(c61, wh, v6, LANE); \
                c70 = vfmaq_laneq_f32(c70, wl, v7, LANE); c71 = vfmaq_laneq_f32(c71, wh, v7, LANE); \
            } while (0)
            WH_F32_8X8_STEP(0);
            WH_F32_8X8_STEP(1);
            WH_F32_8X8_STEP(2);
            WH_F32_8X8_STEP(3);
            #undef WH_F32_8X8_STEP
        }
        for (; k < kc; k++) {
            float32x4_t wl = vld1q_f32(wp), wh = vld1q_f32(wp + 4u);
            wp += 8u;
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
    /* Tail mr < 8 */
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
        if (first_k) {
            for (int j = 0; j < 8; j++) acc[j] = 0.0f;
        } else {
            for (int j = 0; j < 8; j++) acc[j] = cm[j];
        }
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
/* Pack up to 8 W rows into BFMMLA-ready [nk4][4 row-pairs x 8 bf16] (zero vcombine in K-loop!). */
static void wh_pack_w_bf16_nr8(const WhMat *mat, uint32_t n0, uint32_t nr,
                               uint32_t k0, uint32_t kc, bfloat16_t * restrict dst) {
    const uint32_t cols = mat->cols;
    const uint32_t nk4  = (kc + 3u) / 4u;
    if (mat->dtype == TRIPI_WHISPER_DTYPE_F32) {
        for (uint32_t p = 0u; p < 4u; p++) {
            uint32_t r0 = p * 2u, r1 = r0 + 1u;
            const float *p0 = (r0 < nr) ? (mat->f32 + (size_t)(n0 + r0) * cols + k0) : NULL;
            const float *p1 = (r1 < nr) ? (mat->f32 + (size_t)(n0 + r1) * cols + k0) : NULL;
            uint32_t g = 0u;
            for (; g * 4u + 4u <= kc; g++) {
                float32x4_t v0 = p0 ? vld1q_f32(p0 + g * 4u) : vdupq_n_f32(0.0f);
                float32x4_t v1 = p1 ? vld1q_f32(p1 + g * 4u) : vdupq_n_f32(0.0f);
                bfloat16x8_t bf = vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(v0), v1);
                vst1q_bf16(dst + ((size_t)g * 4u + p) * 8u, bf);
            }
            if (g < nk4) {
                float t0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float t1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                uint32_t rem = kc - g * 4u;
                for (uint32_t i = 0u; i < rem; i++) {
                    if (p0) t0[i] = p0[g * 4u + i];
                    if (p1) t1[i] = p1[g * 4u + i];
                }
                bfloat16x8_t bf = vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(vld1q_f32(t0)), vld1q_f32(t1));
                vst1q_bf16(dst + ((size_t)g * 4u + p) * 8u, bf);
            }
        }
    } else {
        for (uint32_t p = 0u; p < 4u; p++) {
            uint32_t r0 = p * 2u, r1 = r0 + 1u;
            const uint16_t *p0 = (r0 < nr) ? (mat->f16 + (size_t)(n0 + r0) * cols + k0) : NULL;
            const uint16_t *p1 = (r1 < nr) ? (mat->f16 + (size_t)(n0 + r1) * cols + k0) : NULL;
            uint32_t g = 0u;
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            for (; g * 4u + 4u <= kc; g++) {
                float32x4_t v0 = p0 ? vcvt_f32_f16(vld1_f16((const __fp16 *)(p0 + g * 4u))) : vdupq_n_f32(0.0f);
                float32x4_t v1 = p1 ? vcvt_f32_f16(vld1_f16((const __fp16 *)(p1 + g * 4u))) : vdupq_n_f32(0.0f);
                bfloat16x8_t bf = vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(v0), v1);
                vst1q_bf16(dst + ((size_t)g * 4u + p) * 8u, bf);
            }
#endif
            for (; g < nk4; g++) {
                float t0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float t1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                uint32_t rem = (g * 4u + 4u <= kc) ? 4u : (kc - g * 4u);
                for (uint32_t i = 0u; i < rem; i++) {
                    if (p0) t0[i] = wh_fp16_to_f32(p0[g * 4u + i]);
                    if (p1) t1[i] = wh_fp16_to_f32(p1[g * 4u + i]);
                }
                bfloat16x8_t bf = vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(vld1q_f32(t0)), vld1q_f32(t1));
                vst1q_bf16(dst + ((size_t)g * 4u + p) * 8u, bf);
            }
        }
    }
}

/* Pack up to 8 X rows into BFMMLA-ready [nk4][4 row-pairs x 8 bf16]. */
static void wh_pack_x_bf16_mr8(const float * restrict X, size_t x_stride,
                               uint32_t m0, uint32_t mr,
                               uint32_t k0, uint32_t kc, bfloat16_t * restrict dst) {
    const uint32_t nk4 = (kc + 3u) / 4u;
    for (uint32_t p = 0u; p < 4u; p++) {
        uint32_t r0 = p * 2u, r1 = r0 + 1u;
        const float *p0 = (r0 < mr) ? (X + (size_t)(m0 + r0) * x_stride + k0) : NULL;
        const float *p1 = (r1 < mr) ? (X + (size_t)(m0 + r1) * x_stride + k0) : NULL;
        uint32_t g = 0u;
        for (; g * 4u + 4u <= kc; g++) {
            float32x4_t v0 = p0 ? vld1q_f32(p0 + g * 4u) : vdupq_n_f32(0.0f);
            float32x4_t v1 = p1 ? vld1q_f32(p1 + g * 4u) : vdupq_n_f32(0.0f);
            bfloat16x8_t bf = vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(v0), v1);
            vst1q_bf16(dst + ((size_t)g * 4u + p) * 8u, bf);
        }
        if (g < nk4) {
            float t0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float t1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            uint32_t rem = kc - g * 4u;
            for (uint32_t i = 0u; i < rem; i++) {
                if (p0) t0[i] = p0[g * 4u + i];
                if (p1) t1[i] = p1[g * 4u + i];
            }
            bfloat16x8_t bf = vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(vld1q_f32(t0)), vld1q_f32(t1));
            vst1q_bf16(dst + ((size_t)g * 4u + p) * 8u, bf);
        }
    }
}

/* 8x8 BFMMLA microkernel: 8 loads -> 16 vbfmmlaq_f32 (256 FLOPs) per k+=4 step. */
static void wh_ukernel_bf16_8x8(const bfloat16_t * restrict x_panel,
                                const bfloat16_t * restrict w_panel,
                                uint32_t nk4, float * restrict c_buf,
                                uint32_t c_stride, uint32_t mr, bool first_k) {
    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
    float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
    float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
    float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);

    const bfloat16_t *wp = w_panel;
    const bfloat16_t *xp = x_panel;
    for (uint32_t g = 0u; g < nk4; g++) {
        bfloat16x8_t w0 = vld1q_bf16(wp + 0u),  w1 = vld1q_bf16(wp + 8u);
        bfloat16x8_t w2 = vld1q_bf16(wp + 16u), w3 = vld1q_bf16(wp + 24u);
        bfloat16x8_t x0 = vld1q_bf16(xp + 0u),  x1 = vld1q_bf16(xp + 8u);
        bfloat16x8_t x2 = vld1q_bf16(xp + 16u), x3 = vld1q_bf16(xp + 24u);
        wp += 32u;
        xp += 32u;
        c00 = vbfmmlaq_f32(c00, w0, x0); c01 = vbfmmlaq_f32(c01, w0, x1);
        c02 = vbfmmlaq_f32(c02, w0, x2); c03 = vbfmmlaq_f32(c03, w0, x3);
        c10 = vbfmmlaq_f32(c10, w1, x0); c11 = vbfmmlaq_f32(c11, w1, x1);
        c12 = vbfmmlaq_f32(c12, w1, x2); c13 = vbfmmlaq_f32(c13, w1, x3);
        c20 = vbfmmlaq_f32(c20, w2, x0); c21 = vbfmmlaq_f32(c21, w2, x1);
        c22 = vbfmmlaq_f32(c22, w2, x2); c23 = vbfmmlaq_f32(c23, w2, x3);
        c30 = vbfmmlaq_f32(c30, w3, x0); c31 = vbfmmlaq_f32(c31, w3, x1);
        c32 = vbfmmlaq_f32(c32, w3, x2); c33 = vbfmmlaq_f32(c33, w3, x3);
    }

    /* Transpose 2x2 BFMMLA outputs [w0x0, w0x1, w1x0, w1x1] into row-major c_buf[m, n] */
    float32x4_t acc[4][4] = {
        { c00, c10, c20, c30 }, /* x-pair 0 (rows m=0,1) across w-pairs 0..3 */
        { c01, c11, c21, c31 }, /* x-pair 1 (rows m=2,3) */
        { c02, c12, c22, c32 }, /* x-pair 2 (rows m=4,5) */
        { c03, c13, c23, c33 }  /* x-pair 3 (rows m=6,7) */
    };
    for (uint32_t xp_i = 0u; xp_i < 4u; xp_i++) {
        uint32_t m_even = xp_i * 2u;
        if (m_even >= mr) break;
        /* For each w-pair j, acc[xp_i][j] = [w(2j)m0, w(2j)m1, w(2j+1)m0, w(2j+1)m1] */
        float32x4_t p0 = acc[xp_i][0], p1 = acc[xp_i][1];
        float32x4_t p2 = acc[xp_i][2], p3 = acc[xp_i][3];
        /* Even-m lane extraction: [p0[0], p0[2], p1[0], p1[2]] and [p2[0], p2[2], p3[0], p3[2]] */
        float32x4_t m0_lo = vuzp1q_f32(p0, p1);
        float32x4_t m0_hi = vuzp1q_f32(p2, p3);
        float *cm0 = c_buf + (size_t)m_even * c_stride;
        if (first_k) {
            vst1q_f32(cm0,      m0_lo);
            vst1q_f32(cm0 + 4u, m0_hi);
        } else {
            vst1q_f32(cm0,      vaddq_f32(vld1q_f32(cm0),      m0_lo));
            vst1q_f32(cm0 + 4u, vaddq_f32(vld1q_f32(cm0 + 4u), m0_hi));
        }
        if (m_even + 1u < mr) {
            float32x4_t m1_lo = vuzp2q_f32(p0, p1);
            float32x4_t m1_hi = vuzp2q_f32(p2, p3);
            float *cm1 = c_buf + (size_t)(m_even + 1u) * c_stride;
            if (first_k) {
                vst1q_f32(cm1,      m1_lo);
                vst1q_f32(cm1 + 4u, m1_hi);
            } else {
                vst1q_f32(cm1,      vaddq_f32(vld1q_f32(cm1),      m1_lo));
                vst1q_f32(cm1 + 4u, vaddq_f32(vld1q_f32(cm1 + 4u), m1_hi));
            }
        }
    }
}
#endif /* __ARM_FEATURE_BF16_VECTOR_ARITHMETIC */

typedef struct {
    const float   *X;
    size_t         x_stride;
    uint32_t       M;
    uint32_t       cols;
    int8_t        *xq;
    float         *xd;
    TriPiExecutor *ex;
} WhQuantXTask;

static void wh_quant_x_worker(int tid, int nt, void *ctx) {
    WhQuantXTask *t = (WhQuantXTask *)ctx;
    int lo = 0, hi = (int)t->M;
    if (nt > 1 && t->ex && wh_executor_linked()) {
        tripi_executor_split_range(t->ex, tid, nt, (int)t->M, 1, &lo, &hi);
    }
    const uint32_t cols = t->cols;
    const uint32_t nb   = cols / 32u;
    for (int m = lo; m < hi; m++) {
        wh_quant_row_q8_0(t->X + (size_t)m * t->x_stride, cols,
                          t->xq + (size_t)m * cols,
                          t->xd + (size_t)m * nb);
    }
}

typedef struct {
    const WhMat   *mat;
    const float   *X;          /* [M, x_stride] */
    size_t         x_stride;
    const float   *bias;       /* [rows] or NULL */
    float         *Y;          /* [M, rows] */
    uint32_t       M;
    WhEpilogue     epi;
    bool           use_bf16;
    uint8_t       *worker_buf; /* [scratch_slots * WH_GEMM_SLOT_BYTES] or NULL */
    int            scratch_slots;
    const int8_t  *q8_xq;      /* [M, cols] when Q8_0 */
    const float   *q8_xd;      /* [M, cols/32] when Q8_0 */
    TriPiExecutor *ex;
} WhGemmTask;

static void wh_gemm_q8_block(const WhGemmTask *t, int lo, int hi) {
    const uint32_t cols = t->mat->cols;
    const uint32_t rows = t->mat->rows;
    const uint32_t M    = t->M;
    const uint32_t nb   = cols / 32u;
    const size_t   rb   = (size_t)nb * 34u;
    const uint8_t *W    = t->mat->q8_0;
    const int8_t  *XQ   = t->q8_xq;
    const float   *XD   = t->q8_xd;

    for (uint32_t m0 = 0u; m0 < M; m0 += 4u) {
        uint32_t mr = (M - m0 < 4u) ? (M - m0) : 4u;
        int r = lo;
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_MATMUL_INT8)
        if (mr == 4u) {
            const int8_t *xm0 = XQ + (size_t)(m0 + 0u) * cols;
            const int8_t *xm1 = XQ + (size_t)(m0 + 1u) * cols;
            const int8_t *xm2 = XQ + (size_t)(m0 + 2u) * cols;
            const int8_t *xm3 = XQ + (size_t)(m0 + 3u) * cols;
            const float  *xd0 = XD + (size_t)(m0 + 0u) * nb;
            const float  *xd1 = XD + (size_t)(m0 + 1u) * nb;
            const float  *xd2 = XD + (size_t)(m0 + 2u) * nb;
            const float  *xd3 = XD + (size_t)(m0 + 3u) * nb;
            for (; r + 4 <= hi; r += 4) {
                const uint8_t *wr0 = W + (size_t)(r + 0) * rb;
                const uint8_t *wr1 = W + (size_t)(r + 1) * rb;
                const uint8_t *wr2 = W + (size_t)(r + 2) * rb;
                const uint8_t *wr3 = W + (size_t)(r + 3) * rb;
                float32x4_t f00 = vdupq_n_f32(0.0f), f01 = vdupq_n_f32(0.0f);
                float32x4_t f10 = vdupq_n_f32(0.0f), f11 = vdupq_n_f32(0.0f);
                for (uint32_t b = 0u; b < nb; b++) {
                    const size_t bo = (size_t)b * 34u;
                    uint16_t h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u;
                    memcpy(&h0, wr0 + bo, 2u); memcpy(&h1, wr1 + bo, 2u);
                    memcpy(&h2, wr2 + bo, 2u); memcpy(&h3, wr3 + bo, 2u);
                    float dw0 = wh_fp16_to_f32(h0), dw1 = wh_fp16_to_f32(h1);
                    float dw2 = wh_fp16_to_f32(h2), dw3 = wh_fp16_to_f32(h3);
                    const int8_t *q0 = (const int8_t *)(wr0 + bo + 2u);
                    const int8_t *q1 = (const int8_t *)(wr1 + bo + 2u);
                    const int8_t *q2 = (const int8_t *)(wr2 + bo + 2u);
                    const int8_t *q3 = (const int8_t *)(wr3 + bo + 2u);
                    const size_t xo  = (size_t)b * 32u;
                    int32x4_t i00 = vdupq_n_s32(0), i01 = vdupq_n_s32(0);
                    int32x4_t i10 = vdupq_n_s32(0), i11 = vdupq_n_s32(0);
                    for (uint32_t c = 0u; c < 32u; c += 8u) {
                        int8x16_t w01 = vcombine_s8(vld1_s8(q0 + c), vld1_s8(q1 + c));
                        int8x16_t w23 = vcombine_s8(vld1_s8(q2 + c), vld1_s8(q3 + c));
                        int8x16_t x01 = vcombine_s8(vld1_s8(xm0 + xo + c), vld1_s8(xm1 + xo + c));
                        int8x16_t x23 = vcombine_s8(vld1_s8(xm2 + xo + c), vld1_s8(xm3 + xo + c));
                        i00 = vmmlaq_s32(i00, w01, x01);
                        i01 = vmmlaq_s32(i01, w01, x23);
                        i10 = vmmlaq_s32(i10, w23, x01);
                        i11 = vmmlaq_s32(i11, w23, x23);
                    }
                    float s01_a[4] = { dw0 * xd0[b], dw0 * xd1[b], dw1 * xd0[b], dw1 * xd1[b] };
                    float s01_b[4] = { dw0 * xd2[b], dw0 * xd3[b], dw1 * xd2[b], dw1 * xd3[b] };
                    float s23_a[4] = { dw2 * xd0[b], dw2 * xd1[b], dw3 * xd0[b], dw3 * xd1[b] };
                    float s23_b[4] = { dw2 * xd2[b], dw2 * xd3[b], dw3 * xd2[b], dw3 * xd3[b] };
                    f00 = vfmaq_f32(f00, vcvtq_f32_s32(i00), vld1q_f32(s01_a));
                    f01 = vfmaq_f32(f01, vcvtq_f32_s32(i01), vld1q_f32(s01_b));
                    f10 = vfmaq_f32(f10, vcvtq_f32_s32(i10), vld1q_f32(s23_a));
                    f11 = vfmaq_f32(f11, vcvtq_f32_s32(i11), vld1q_f32(s23_b));
                }
                float o0[4] = { vgetq_lane_f32(f00, 0), vgetq_lane_f32(f00, 2), vgetq_lane_f32(f10, 0), vgetq_lane_f32(f10, 2) };
                float o1[4] = { vgetq_lane_f32(f00, 1), vgetq_lane_f32(f00, 3), vgetq_lane_f32(f10, 1), vgetq_lane_f32(f10, 3) };
                float o2[4] = { vgetq_lane_f32(f01, 0), vgetq_lane_f32(f01, 2), vgetq_lane_f32(f11, 0), vgetq_lane_f32(f11, 2) };
                float o3[4] = { vgetq_lane_f32(f01, 1), vgetq_lane_f32(f01, 3), vgetq_lane_f32(f11, 1), vgetq_lane_f32(f11, 3) };
                const float *br = t->bias ? (t->bias + r) : NULL;
                wh_apply_epilogue_row(t->Y + (size_t)(m0 + 0u) * rows + r, o0, br, 4u, t->epi);
                wh_apply_epilogue_row(t->Y + (size_t)(m0 + 1u) * rows + r, o1, br, 4u, t->epi);
                wh_apply_epilogue_row(t->Y + (size_t)(m0 + 2u) * rows + r, o2, br, 4u, t->epi);
                wh_apply_epilogue_row(t->Y + (size_t)(m0 + 3u) * rows + r, o3, br, 4u, t->epi);
            }
        }
#endif
        for (uint32_t mi = 0u; mi < mr; mi++) {
            uint32_t m = m0 + mi;
            const int8_t *xm = XQ + (size_t)m * cols;
            const float  *xd = XD + (size_t)m * nb;
            float *ym = t->Y + (size_t)m * rows;
            int rr = r;
            for (; rr + 4 <= hi; rr += 4) {
                float o4[4];
                wh_dot_q8_0_4rows_prequant(W + (size_t)(rr + 0) * rb, W + (size_t)(rr + 1) * rb,
                                           W + (size_t)(rr + 2) * rb, W + (size_t)(rr + 3) * rb,
                                           xm, xd, nb, o4);
                wh_apply_epilogue_row(ym + rr, o4, t->bias ? (t->bias + rr) : NULL, 4u, t->epi);
            }
            for (; rr < hi; rr++) {
                float v = wh_dot_q8_0_prequant(W + (size_t)rr * rb, xm, xd, nb);
                wh_apply_epilogue_row(ym + rr, &v, t->bias ? (t->bias + rr) : NULL, 1u, t->epi);
            }
        }
    }
}

static void wh_gemm_worker(int tid, int nt, void *ctx) {
    WhGemmTask *t = (WhGemmTask *)ctx;
    int lo = 0, hi = (int)t->mat->rows;
    if (nt > 1 && t->ex && wh_executor_linked()) {
        int align = (t->M >= 2u && t->mat->rows >= 8u) ? 8 : 4;
        if ((int)t->mat->rows < align * nt) align = 1;
        tripi_executor_split_range(t->ex, tid, nt, (int)t->mat->rows, align, &lo, &hi);
    }
    if (lo >= hi) return;

    const uint32_t cols = t->mat->cols;
    const uint32_t rows = t->mat->rows;
    const uint32_t M    = t->M;

    /* Fast path 1: M == 1 (4-row-unrolled GEMV; Q8_0 uses pre-quantized X). */
    if (M == 1u) {
        const float *xm = t->X;
        float *ym = t->Y;
        if (t->mat->dtype == TRIPI_WHISPER_DTYPE_F32) {
            int r = lo;
            for (; r + 4 <= hi; r += 4) {
                float o4[4];
                wh_dot_f32_4rows(t->mat->f32 + (size_t)(r + 0) * cols,
                                 t->mat->f32 + (size_t)(r + 1) * cols,
                                 t->mat->f32 + (size_t)(r + 2) * cols,
                                 t->mat->f32 + (size_t)(r + 3) * cols, xm, cols, o4);
                wh_apply_epilogue_row(ym + r, o4, t->bias ? (t->bias + r) : NULL, 4u, t->epi);
            }
            for (; r < hi; r++) {
                float v = wh_dot_f32(t->mat->f32 + (size_t)r * cols, xm, cols);
                wh_apply_epilogue_row(ym + r, &v, t->bias ? (t->bias + r) : NULL, 1u, t->epi);
            }
        } else if (t->mat->dtype == TRIPI_WHISPER_DTYPE_F16) {
            int r = lo;
            for (; r + 4 <= hi; r += 4) {
                float o4[4];
                wh_dot_f16_4rows(t->mat->f16 + (size_t)(r + 0) * cols,
                                 t->mat->f16 + (size_t)(r + 1) * cols,
                                 t->mat->f16 + (size_t)(r + 2) * cols,
                                 t->mat->f16 + (size_t)(r + 3) * cols, xm, cols, o4);
                wh_apply_epilogue_row(ym + r, o4, t->bias ? (t->bias + r) : NULL, 4u, t->epi);
            }
            for (; r < hi; r++) {
                float v = wh_dot_f16_f32(t->mat->f16 + (size_t)r * cols, xm, cols);
                wh_apply_epilogue_row(ym + r, &v, t->bias ? (t->bias + r) : NULL, 1u, t->epi);
            }
        } else {
            const uint32_t nb = cols / 32u;
            const size_t rb = (size_t)nb * 34u;
            int r = lo;
            for (; r + 4 <= hi; r += 4) {
                float o4[4];
                wh_dot_q8_0_4rows_prequant(t->mat->q8_0 + (size_t)(r + 0) * rb,
                                           t->mat->q8_0 + (size_t)(r + 1) * rb,
                                           t->mat->q8_0 + (size_t)(r + 2) * rb,
                                           t->mat->q8_0 + (size_t)(r + 3) * rb,
                                           t->q8_xq, t->q8_xd, nb, o4);
                wh_apply_epilogue_row(ym + r, o4, t->bias ? (t->bias + r) : NULL, 4u, t->epi);
            }
            for (; r < hi; r++) {
                float v = wh_dot_q8_0_prequant(t->mat->q8_0 + (size_t)r * rb, t->q8_xq, t->q8_xd, nb);
                wh_apply_epilogue_row(ym + r, &v, t->bias ? (t->bias + r) : NULL, 1u, t->epi);
            }
        }
        return;
    }

    /* Fast path 2: Q8_0 blocked GEMM (hoisted X quant + I8MM SMMLA / SDOT). */
    if (t->mat->dtype == TRIPI_WHISPER_DTYPE_Q8_0) {
        wh_gemm_q8_block(t, lo, hi);
        return;
    }

    /* Fast path 3: L1/L2-blocked GEMM for F32/F16 (BFMMLA Tier 3 or FP32 NEON Tier 2). */
    uint8_t *slot_mem = NULL;
    uint8_t *owned_slot = NULL;
    if (t->worker_buf && tid >= 0 && tid < t->scratch_slots) {
        slot_mem = t->worker_buf + (size_t)tid * WH_GEMM_SLOT_BYTES;
    } else {
        /* Fallback only if thread count grew dynamically past pre-allocated slots */
        owned_slot = (uint8_t *)wh_aligned_alloc(WH_GEMM_SLOT_BYTES);
        slot_mem = owned_slot;
    }

    if (!slot_mem) {
        /* Allocation-free safe scalar fallback (never silent corruption) */
        for (uint32_t m = 0u; m < M; m++) {
            const float *xm = t->X + (size_t)m * t->x_stride;
            float *ym = t->Y + (size_t)m * rows;
            for (int r = lo; r < hi; r++) {
                float v = (t->mat->dtype == TRIPI_WHISPER_DTYPE_F32)
                              ? wh_dot_f32(t->mat->f32 + (size_t)r * cols, xm, cols)
                              : wh_dot_f16_f32(t->mat->f16 + (size_t)r * cols, xm, cols);
                wh_apply_epilogue_row(ym + r, &v, t->bias ? (t->bias + r) : NULL, 1u, t->epi);
            }
        }
        return;
    }

    /* Partition 128 KiB slot: [0..32K) packW, [32K..64K) packX, [64K..96K) y_local */
    void  *pack_w_raw = slot_mem;
    void  *pack_x_raw = slot_mem + 32u * 1024u;
    float *y_local    = (float *)(slot_mem + 64u * 1024u);

#if defined(__aarch64__) && defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
    if (t->use_bf16 && M >= 8u && cols >= 32u) {
        bfloat16_t *pack_w = (bfloat16_t *)pack_w_raw;
        bfloat16_t *pack_x = (bfloat16_t *)pack_x_raw;
        for (uint32_t m_out = 0u; m_out < M; m_out += WH_GEMM_MB) {
            uint32_t mb = (M - m_out < WH_GEMM_MB) ? (M - m_out) : WH_GEMM_MB;
            for (uint32_t n0 = (uint32_t)lo; n0 < (uint32_t)hi; n0 += WH_GEMM_NC) {
                uint32_t nc = ((uint32_t)hi - n0 < WH_GEMM_NC) ? ((uint32_t)hi - n0) : WH_GEMM_NC;
                uint32_t nc_pad = (nc + 7u) & ~7u; /* <= WH_GEMM_NC (32) */
                for (uint32_t k0 = 0u; k0 < cols; k0 += WH_GEMM_KC_BF) {
                    uint32_t kc = (cols - k0 < WH_GEMM_KC_BF) ? (cols - k0) : WH_GEMM_KC_BF;
                    uint32_t nk4 = (kc + 3u) / 4u;
                    const size_t w_strip_elems = (size_t)nk4 * 32u;
                    for (uint32_t nr_off = 0u; nr_off < nc; nr_off += 8u) {
                        uint32_t nr = (nc - nr_off < 8u) ? (nc - nr_off) : 8u;
                        wh_pack_w_bf16_nr8(t->mat, n0 + nr_off, nr, k0, kc,
                                           pack_w + (size_t)(nr_off / 8u) * w_strip_elems);
                    }
                    bool first_k = (k0 == 0u);
                    for (uint32_t mc_off = 0u; mc_off < mb; mc_off += WH_GEMM_MC) {
                        uint32_t mc = (mb - mc_off < WH_GEMM_MC) ? (mb - mc_off) : WH_GEMM_MC;
                        for (uint32_t mr_off = 0u; mr_off < mc; mr_off += 8u) {
                            uint32_t mr = (mc - mr_off < 8u) ? (mc - mr_off) : 8u;
                            wh_pack_x_bf16_mr8(t->X, t->x_stride, m_out + mc_off + mr_off, mr,
                                               k0, kc, pack_x + (size_t)(mr_off / 8u) * w_strip_elems);
                        }
                        for (uint32_t nr_off = 0u; nr_off < nc; nr_off += 8u) {
                            const bfloat16_t *wp = pack_w + (size_t)(nr_off / 8u) * w_strip_elems;
                            for (uint32_t mr_off = 0u; mr_off < mc; mr_off += 8u) {
                                uint32_t mr = (mc - mr_off < 8u) ? (mc - mr_off) : 8u;
                                const bfloat16_t *xp = pack_x + (size_t)(mr_off / 8u) * w_strip_elems;
                                float *cb = y_local + (size_t)(mc_off + mr_off) * nc_pad + nr_off;
                                wh_ukernel_bf16_8x8(xp, wp, nk4, cb, nc_pad, mr, first_k);
                            }
                        }
                    }
                }
                const float *bn = t->bias ? (t->bias + n0) : NULL;
                for (uint32_t mi = 0u; mi < mb; mi++) {
                    wh_apply_epilogue_row(t->Y + (size_t)(m_out + mi) * rows + n0,
                                          y_local + (size_t)mi * nc_pad, bn, nc, t->epi);
                }
            }
        }
        free(owned_slot);
        return;
    }
#endif

    /* Tier 2 FP32 L1/L2-blocked GEMM (exact FP32 arithmetic for both F32 and F16 weights). */
    float *pack_w = (float *)pack_w_raw;
    float *pack_x = (float *)pack_x_raw;
    for (uint32_t m_out = 0u; m_out < M; m_out += WH_GEMM_MB) {
        uint32_t mb = (M - m_out < WH_GEMM_MB) ? (M - m_out) : WH_GEMM_MB;
        for (uint32_t n0 = (uint32_t)lo; n0 < (uint32_t)hi; n0 += WH_GEMM_NC) {
            uint32_t nc = ((uint32_t)hi - n0 < WH_GEMM_NC) ? ((uint32_t)hi - n0) : WH_GEMM_NC;
            uint32_t nc_pad = (nc + 7u) & ~7u;
            for (uint32_t k0 = 0u; k0 < cols; k0 += WH_GEMM_KC_F32) {
                uint32_t kc = (cols - k0 < WH_GEMM_KC_F32) ? (cols - k0) : WH_GEMM_KC_F32;
                const size_t w_strip = (size_t)kc * 8u;
                for (uint32_t nr_off = 0u; nr_off < nc; nr_off += 8u) {
                    uint32_t nr = (nc - nr_off < 8u) ? (nc - nr_off) : 8u;
                    wh_pack_w_f32_nr8(t->mat, n0 + nr_off, nr, k0, kc,
                                      pack_w + (size_t)(nr_off / 8u) * w_strip);
                }
                bool first_k = (k0 == 0u);
                for (uint32_t mc_off = 0u; mc_off < mb; mc_off += WH_GEMM_MC) {
                    uint32_t mc = (mb - mc_off < WH_GEMM_MC) ? (mb - mc_off) : WH_GEMM_MC;
                    for (uint32_t mi = 0u; mi < mc; mi++) {
                        memcpy(pack_x + (size_t)mi * kc,
                               t->X + (size_t)(m_out + mc_off + mi) * t->x_stride + k0,
                               (size_t)kc * sizeof(float));
                    }
                    for (uint32_t nr_off = 0u; nr_off < nc; nr_off += 8u) {
                        const float *wp = pack_w + (size_t)(nr_off / 8u) * w_strip;
                        for (uint32_t mr_off = 0u; mr_off < mc; mr_off += 8u) {
                            uint32_t mr = (mc - mr_off < 8u) ? (mc - mr_off) : 8u;
                            wh_ukernel_f32_8x8(pack_x + (size_t)mr_off * kc, kc, wp, kc,
                                               y_local + (size_t)(mc_off + mr_off) * nc_pad + nr_off,
                                               nc_pad, mr, first_k);
                        }
                    }
                }
            }
            const float *bn = t->bias ? (t->bias + n0) : NULL;
            for (uint32_t mi = 0u; mi < mb; mi++) {
                wh_apply_epilogue_row(t->Y + (size_t)(m_out + mi) * rows + n0,
                                      y_local + (size_t)mi * nc_pad, bn, nc, t->epi);
            }
        }
    }
    free(owned_slot);
}

static void wh_gemm_ex(TriPiExecutor *ex, const WhMat *mat, const float *X, size_t x_stride,
                       uint32_t M, const float *bias, float *Y, WhEpilogue epi,
                       bool use_bf16, WhGemmScratch *scratch) {
    if (!mat || !X || !Y || M == 0u || mat->rows == 0u || mat->cols == 0u) return;

    const bool use_par = (ex && wh_executor_linked() &&
                          tripi_executor_get_active_threads(ex) > 1 &&
                          (uint64_t)M * (uint64_t)mat->rows * (uint64_t)mat->cols >= 32768ULL);
    int n_slots = use_par ? TRIPI_EXEC_MAX_THREADS : 1;

    WhGemmScratch local_s;
    memset(&local_s, 0, sizeof(local_s));
    int8_t stack_xq[4096];
    float  stack_xd[128];

    const int8_t *xq_ptr = NULL;
    const float  *xd_ptr = NULL;
    uint8_t      *wbuf   = NULL;
    int           wslots = 0;

    if (mat->dtype == TRIPI_WHISPER_DTYPE_Q8_0) {
        size_t need_xq = (size_t)M * mat->cols;
        size_t need_xd = (size_t)M * (mat->cols / 32u);
        if (M == 1u && need_xq <= sizeof(stack_xq) && need_xd <= 128u) {
            wh_quant_row_q8_0(X, mat->cols, stack_xq, stack_xd);
            xq_ptr = stack_xq;
            xd_ptr = stack_xd;
        } else {
            WhGemmScratch *use_s = scratch ? scratch : &local_s;
            if (wh_gemm_scratch_ensure(use_s, 1, need_xq, need_xd) != 0) {
                /* Low-memory safe fallback: quantize row-by-row on stack or dot directly */
                for (uint32_t m = 0u; m < M; m++) {
                    const float *xm = X + (size_t)m * x_stride;
                    float *ym = Y + (size_t)m * mat->rows;
                    const size_t rb = (size_t)(mat->cols / 32u) * 34u;
                    for (uint32_t r = 0u; r < mat->rows; r++) {
                        float v = 0.0f;
                        const uint8_t *wr = mat->q8_0 + (size_t)r * rb;
                        for (uint32_t b = 0u; b < mat->cols / 32u; b++) {
                            const uint8_t *blk = wr + (size_t)b * 34u;
                            uint16_t dh = 0u;
                            memcpy(&dh, blk, 2u);
                            float dw = wh_fp16_to_f32(dh);
                            const int8_t *wq = (const int8_t *)(blk + 2u);
                            const float *xb = xm + (size_t)b * 32u;
                            float bs = 0.0f;
                            for (int j = 0; j < 32; j++) bs += (float)wq[j] * xb[j];
                            v += bs * dw;
                        }
                        wh_apply_epilogue_row(ym + r, &v, bias ? (bias + r) : NULL, 1u, epi);
                    }
                }
                wh_gemm_scratch_free(&local_s);
                return;
            }
            WhQuantXTask qt = { X, x_stride, M, mat->cols, use_s->q8_xq, use_s->q8_xd, ex };
            if (ex && wh_executor_linked() && tripi_executor_get_active_threads(ex) > 1 &&
                M >= 8u && need_xq >= 32768u) {
                tripi_executor_dispatch(ex, wh_quant_x_worker, &qt);
            } else {
                wh_quant_x_worker(0, 1, &qt);
            }
            xq_ptr = use_s->q8_xq;
            xd_ptr = use_s->q8_xd;
        }
    } else if (M >= 2u) {
        WhGemmScratch *use_s = scratch ? scratch : &local_s;
        if (wh_gemm_scratch_ensure(use_s, n_slots, 0u, 0u) == 0) {
            wbuf   = use_s->worker_buf;
            wslots = use_s->n_slots;
        }
    }

    WhGemmTask task;
    task.mat           = mat;
    task.X             = X;
    task.x_stride      = x_stride;
    task.bias          = bias;
    task.Y             = Y;
    task.M             = M;
    task.epi           = epi;
    task.use_bf16      = use_bf16;
    task.worker_buf    = wbuf;
    task.scratch_slots = wslots;
    task.q8_xq         = xq_ptr;
    task.q8_xd         = xd_ptr;
    task.ex            = ex;

    if (use_par) {
        tripi_executor_dispatch(ex, wh_gemm_worker, &task);
    } else {
        wh_gemm_worker(0, 1, &task);
    }
    wh_gemm_scratch_free(&local_s);
}

/* Fused 3-way M=1 Q/K/V GEMV: single barrier, reads x once per worker! */
typedef struct {
    const WhMat   *w[3];
    const float   *b[3];
    float         *y[3];
    const float   *x;
    const int8_t  *xq;
    const float   *xd;
    uint32_t       D;
    TriPiExecutor *ex;
} WhQkv1Task;

static void wh_qkv1_worker(int tid, int nt, void *ctx) {
    WhQkv1Task *t = (WhQkv1Task *)ctx;
    int total = (int)(3u * t->D);
    int lo = 0, hi = total;
    if (nt > 1 && t->ex && wh_executor_linked()) {
        tripi_executor_split_range(t->ex, tid, nt, total, 4, &lo, &hi);
    }
    const uint32_t D = t->D;
    const uint32_t nb = D / 32u;
    const size_t rb = (size_t)nb * 34u;
    for (int mat_i = 0; mat_i < 3; mat_i++) {
        int m_lo = lo - mat_i * (int)D;
        int m_hi = hi - mat_i * (int)D;
        if (m_lo < 0) m_lo = 0;
        if (m_hi > (int)D) m_hi = (int)D;
        if (m_lo >= m_hi) continue;
        const WhMat *mat = t->w[mat_i];
        const float *bias = t->b[mat_i];
        float *ym = t->y[mat_i];
        if (mat->dtype == TRIPI_WHISPER_DTYPE_F32) {
            int r = m_lo;
            for (; r + 4 <= m_hi; r += 4) {
                float o4[4];
                wh_dot_f32_4rows(mat->f32 + (size_t)(r + 0) * D, mat->f32 + (size_t)(r + 1) * D,
                                 mat->f32 + (size_t)(r + 2) * D, mat->f32 + (size_t)(r + 3) * D,
                                 t->x, D, o4);
                wh_apply_epilogue_row(ym + r, o4, bias ? (bias + r) : NULL, 4u, WH_EPI_NONE);
            }
            for (; r < m_hi; r++) {
                float v = wh_dot_f32(mat->f32 + (size_t)r * D, t->x, D);
                ym[r] = bias ? (v + bias[r]) : v;
            }
        } else if (mat->dtype == TRIPI_WHISPER_DTYPE_F16) {
            int r = m_lo;
            for (; r + 4 <= m_hi; r += 4) {
                float o4[4];
                wh_dot_f16_4rows(mat->f16 + (size_t)(r + 0) * D, mat->f16 + (size_t)(r + 1) * D,
                                 mat->f16 + (size_t)(r + 2) * D, mat->f16 + (size_t)(r + 3) * D,
                                 t->x, D, o4);
                wh_apply_epilogue_row(ym + r, o4, bias ? (bias + r) : NULL, 4u, WH_EPI_NONE);
            }
            for (; r < m_hi; r++) {
                float v = wh_dot_f16_f32(mat->f16 + (size_t)r * D, t->x, D);
                ym[r] = bias ? (v + bias[r]) : v;
            }
        } else if (mat->dtype == TRIPI_WHISPER_DTYPE_Q8_0 && t->xq && t->xd) {
            int r = m_lo;
            for (; r + 4 <= m_hi; r += 4) {
                float o4[4];
                wh_dot_q8_0_4rows_prequant(mat->q8_0 + (size_t)(r + 0) * rb, mat->q8_0 + (size_t)(r + 1) * rb,
                                           mat->q8_0 + (size_t)(r + 2) * rb, mat->q8_0 + (size_t)(r + 3) * rb,
                                           t->xq, t->xd, nb, o4);
                wh_apply_epilogue_row(ym + r, o4, bias ? (bias + r) : NULL, 4u, WH_EPI_NONE);
            }
            for (; r < m_hi; r++) {
                float v = wh_dot_q8_0_prequant(mat->q8_0 + (size_t)r * rb, t->xq, t->xd, nb);
                ym[r] = bias ? (v + bias[r]) : v;
            }
        }
    }
}

static void wh_gemv_qkv_3way(TriPiExecutor *ex,
                             const WhMat *wq, const float *bq, float *yq,
                             const WhMat *wk, const float *bk, float *yk,
                             const WhMat *wv, const float *bv, float *yv,
                             const float *x, uint32_t D, WhGemmScratch *scratch) {
    int8_t stack_xq[4096];
    float  stack_xd[128];
    const int8_t *xq = NULL;
    const float  *xd = NULL;
    bool need_q8 = (wq->dtype == TRIPI_WHISPER_DTYPE_Q8_0 ||
                    wk->dtype == TRIPI_WHISPER_DTYPE_Q8_0 ||
                    wv->dtype == TRIPI_WHISPER_DTYPE_Q8_0);
    if (need_q8) {
        if (D <= sizeof(stack_xq) && (D / 32u) <= 128u) {
            wh_quant_row_q8_0(x, D, stack_xq, stack_xd);
            xq = stack_xq;
            xd = stack_xd;
        } else if (scratch && wh_gemm_scratch_ensure(scratch, 1, D, D / 32u) == 0) {
            wh_quant_row_q8_0(x, D, scratch->q8_xq, scratch->q8_xd);
            xq = scratch->q8_xq;
            xd = scratch->q8_xd;
        } else {
            wh_gemm_ex(ex, wq, x, D, 1u, bq, yq, WH_EPI_NONE, false, scratch);
            wh_gemm_ex(ex, wk, x, D, 1u, bk, yk, WH_EPI_NONE, false, scratch);
            wh_gemm_ex(ex, wv, x, D, 1u, bv, yv, WH_EPI_NONE, false, scratch);
            return;
        }
    }
    WhQkv1Task task;
    task.w[0] = wq; task.w[1] = wk; task.w[2] = wv;
    task.b[0] = bq; task.b[1] = bk; task.b[2] = bv;
    task.y[0] = yq; task.y[1] = yk; task.y[2] = yv;
    task.x = x; task.xq = xq; task.xd = xd; task.D = D; task.ex = ex;
    if (ex && wh_executor_linked() && tripi_executor_get_active_threads(ex) > 1 &&
        (uint64_t)3u * (uint64_t)D * (uint64_t)D >= 32768ULL) {
        tripi_executor_dispatch(ex, wh_qkv1_worker, &task);
    } else {
        wh_qkv1_worker(0, 1, &task);
    }
}

/* Parallel + NEON-vectorized LayerNorm (FP64 mean/variance reduction). */
typedef struct {
    const float   *x;
    const float   *w;
    const float   *b;
    float         *y;
    uint32_t       n_rows;
    uint32_t       d;
    float          eps;
    TriPiExecutor *ex;
} WhLnTask;

static void wh_layer_norm_worker(int tid, int nt, void *ctx) {
    WhLnTask *t = (WhLnTask *)ctx;
    int lo = 0, hi = (int)t->n_rows;
    if (nt > 1 && t->ex && wh_executor_linked()) {
        tripi_executor_split_range(t->ex, tid, nt, (int)t->n_rows, 1, &lo, &hi);
    }
    const uint32_t d = t->d;
    const float *w = t->w;
    const float *b = t->b;
    const double inv_d = 1.0 / (double)d;

    for (int r = lo; r < hi; r++) {
        const float *xr = t->x + (size_t)r * d;
        float *yr = t->y + (size_t)r * d;
        double mean = 0.0;
        double var = 0.0;
#if defined(__aarch64__) && defined(__ARM_NEON)
        float64x2_t sm0 = vdupq_n_f64(0.0), sm1 = vdupq_n_f64(0.0);
        uint32_t i = 0u;
        for (; i + 4u <= d; i += 4u) {
            float32x4_t vx = vld1q_f32(xr + i);
            sm0 = vaddq_f64(sm0, vcvt_f64_f32(vget_low_f32(vx)));
            sm1 = vaddq_f64(sm1, vcvt_f64_f32(vget_high_f32(vx)));
        }
        mean = vaddvq_f64(vaddq_f64(sm0, sm1));
        for (; i < d; i++) mean += (double)xr[i];
        mean *= inv_d;

        float64x2_t vm = vdupq_n_f64(mean);
        float64x2_t sv0 = vdupq_n_f64(0.0), sv1 = vdupq_n_f64(0.0);
        i = 0u;
        for (; i + 4u <= d; i += 4u) {
            float32x4_t vx = vld1q_f32(xr + i);
            float64x2_t d0 = vsubq_f64(vcvt_f64_f32(vget_low_f32(vx)),  vm);
            float64x2_t d1 = vsubq_f64(vcvt_f64_f32(vget_high_f32(vx)), vm);
            sv0 = vfmaq_f64(sv0, d0, d0);
            sv1 = vfmaq_f64(sv1, d1, d1);
        }
        var = vaddvq_f64(vaddq_f64(sv0, sv1));
        for (; i < d; i++) {
            double diff = (double)xr[i] - mean;
            var += diff * diff;
        }
        var *= inv_d;
        float inv_std = (float)(1.0 / sqrt(var + (double)t->eps));
        float mf = (float)mean;
        float32x4_t vmf = vdupq_n_f32(mf);
        float32x4_t vis = vdupq_n_f32(inv_std);
        i = 0u;
        if (w && b) {
            for (; i + 4u <= d; i += 4u) {
                float32x4_t n = vmulq_f32(vsubq_f32(vld1q_f32(xr + i), vmf), vis);
                vst1q_f32(yr + i, vfmaq_f32(vld1q_f32(b + i), n, vld1q_f32(w + i)));
            }
        } else if (w) {
            for (; i + 4u <= d; i += 4u) {
                float32x4_t n = vmulq_f32(vsubq_f32(vld1q_f32(xr + i), vmf), vis);
                vst1q_f32(yr + i, vmulq_f32(n, vld1q_f32(w + i)));
            }
        } else if (b) {
            for (; i + 4u <= d; i += 4u) {
                float32x4_t n = vmulq_f32(vsubq_f32(vld1q_f32(xr + i), vmf), vis);
                vst1q_f32(yr + i, vaddq_f32(n, vld1q_f32(b + i)));
            }
        } else {
            for (; i + 4u <= d; i += 4u) {
                vst1q_f32(yr + i, vmulq_f32(vsubq_f32(vld1q_f32(xr + i), vmf), vis));
            }
        }
        for (; i < d; i++) {
            float norm = (xr[i] - mf) * inv_std;
            if (w) norm *= w[i];
            if (b) norm += b[i];
            yr[i] = norm;
        }
#else
        for (uint32_t i = 0u; i < d; i++) mean += (double)xr[i];
        mean *= inv_d;
        for (uint32_t i = 0u; i < d; i++) {
            double diff = (double)xr[i] - mean;
            var += diff * diff;
        }
        var *= inv_d;
        float inv_std = (float)(1.0 / sqrt(var + (double)t->eps));
        float mf = (float)mean;
        for (uint32_t i = 0u; i < d; i++) {
            float norm = (xr[i] - mf) * inv_std;
            if (w) norm *= w[i];
            if (b) norm += b[i];
            yr[i] = norm;
        }
#endif
    }
}

static void wh_layer_norm_par(TriPiExecutor *ex, const float *x, const float *w, const float *b,
                              float *y, uint32_t n_rows, uint32_t d, float eps) {
    if (n_rows == 0u || d == 0u) return;
    WhLnTask task = { x, w, b, y, n_rows, d, eps, ex };
    if (ex && wh_executor_linked() && tripi_executor_get_active_threads(ex) > 1 &&
        n_rows >= 8u && (uint64_t)n_rows * (uint64_t)d >= 8192ULL) {
        tripi_executor_dispatch(ex, wh_layer_norm_worker, &task);
    } else {
        wh_layer_norm_worker(0, 1, &task);
    }
}

static void wh_layer_norm(const float *x, const float *w, const float *b,
                          float *y, uint32_t n_rows, uint32_t d, float eps) {
    wh_layer_norm_par(NULL, x, w, b, y, n_rows, d, eps);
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

static void wh_conv1d_k3_boundary_frame(const float *x, uint32_t T_in, uint32_t C_in,
                                        const float *w, const float *b, uint32_t C_out,
                                        uint32_t stride, float *y, uint32_t to) {
    int ti_center = (int)(to * stride);
    int ti0 = ti_center - 1;
    int ti1 = ti_center;
    int ti2 = ti_center + 1;
    const float *x0 = (ti0 >= 0 && (uint32_t)ti0 < T_in) ? (x + (size_t)ti0 * C_in) : NULL;
    const float *x1 = (ti1 >= 0 && (uint32_t)ti1 < T_in) ? (x + (size_t)ti1 * C_in) : NULL;
    const float *x2 = (ti2 >= 0 && (uint32_t)ti2 < T_in) ? (x + (size_t)ti2 * C_in) : NULL;
    float *yo = y + (size_t)to * C_out;
    for (uint32_t o = 0u; o < C_out; o++) {
        const float *wo = w + (size_t)o * 3u * C_in;
        float sum = b ? b[o] : 0.0f;
        if (x0) sum += wh_dot_f32(wo,               x0, C_in);
        if (x1) sum += wh_dot_f32(wo + C_in,        x1, C_in);
        if (x2) sum += wh_dot_f32(wo + 2u * C_in,   x2, C_in);
        yo[o] = wh_gelu_exact(sum);
    }
}

static void wh_conv1d_k3_gelu(TriPiExecutor *ex, const float *x, uint32_t T_in, uint32_t C_in,
                              const float *w, const float *b, uint32_t C_out,
                              uint32_t stride, float *y, uint32_t T_out,
                              bool use_bf16, WhGemmScratch *scratch) {
    if (T_out == 0u || C_out == 0u || C_in == 0u || stride == 0u) return;

    /* Interior frames have contiguous [x[ti-1], x[ti], x[ti+1]] of width 3*C_in,
     * which maps directly onto our L1/L2-blocked GEMM with fused GELU epilogue! */
    uint32_t to_start = 1u;
    uint32_t to_end   = 1u;
    if (T_in >= 3u && T_out >= 2u) {
        uint32_t max_int_to = (T_in - 2u) / stride; /* largest to with to*stride + 1 < T_in */
        to_end = max_int_to + 1u;
        if (to_end > T_out) to_end = T_out;
    }
    if (to_end > to_start) {
        /* Boundary frame to == 0 */
        wh_conv1d_k3_boundary_frame(x, T_in, C_in, w, b, C_out, stride, y, 0u);

        WhMat w_mat;
        memset(&w_mat, 0, sizeof(w_mat));
        w_mat.rows  = C_out;
        w_mat.cols  = 3u * C_in;
        w_mat.dtype = TRIPI_WHISPER_DTYPE_F32;
        w_mat.f32   = (float *)(uintptr_t)w;

        const float *x_int = x + (size_t)(to_start * stride - 1u) * C_in;
        float       *y_int = y + (size_t)to_start * C_out;
        wh_gemm_ex(ex, &w_mat, x_int, (size_t)stride * C_in, to_end - to_start,
                   b, y_int, WH_EPI_GELU, use_bf16, scratch);

        for (uint32_t to = to_end; to < T_out; to++) {
            wh_conv1d_k3_boundary_frame(x, T_in, C_in, w, b, C_out, stride, y, to);
        }
    } else {
        for (uint32_t to = 0u; to < T_out; to++) {
            wh_conv1d_k3_boundary_frame(x, T_in, C_in, w, b, C_out, stride, y, to);
        }
    }
}

/* ============================================================================
 * Flash-Style Head + Query-Block Encoder Attention (Contiguous K/V, Zero Malloc)
 * ============================================================================ */

#define WH_ATTN_BQ 16u
#define WH_ATTN_BK 128u
#define WH_ATTN_STACK_HD 256u

typedef struct {
    const float   *K;
    const float   *V;
    float         *Kp; /* [n_heads, T, hd] */
    float         *Vp; /* [n_heads, T, hd] */
    uint32_t       T;
    uint32_t       D;
    uint32_t       n_heads;
    TriPiExecutor *ex;
} WhPackKvTask;

static void wh_pack_kv_worker(int tid, int nt, void *ctx) {
    WhPackKvTask *p = (WhPackKvTask *)ctx;
    int lo = 0, hi = (int)p->T;
    if (nt > 1 && p->ex && wh_executor_linked()) {
        tripi_executor_split_range(p->ex, tid, nt, (int)p->T, 1, &lo, &hi);
    }
    const uint32_t T  = p->T;
    const uint32_t D  = p->D;
    const uint32_t nh = p->n_heads;
    const uint32_t hd = D / nh;
    for (int t = lo; t < hi; t++) {
        const float *kt = p->K + (size_t)t * D;
        const float *vt = p->V + (size_t)t * D;
        for (uint32_t h = 0u; h < nh; h++) {
            size_t dst_off = ((size_t)h * T + (size_t)t) * hd;
            memcpy(p->Kp + dst_off, kt + (size_t)h * hd, (size_t)hd * sizeof(float));
            memcpy(p->Vp + dst_off, vt + (size_t)h * hd, (size_t)hd * sizeof(float));
        }
    }
}

typedef struct {
    const float   *Q;  /* [T, D] */
    const float   *Kp; /* [n_heads, T, hd] */
    const float   *Vp; /* [n_heads, T, hd] */
    float         *O;  /* [T, D] */
    float         *o_scratch; /* Optional [TRIPI_EXEC_MAX_THREADS * 4 * hd] only if hd > WH_ATTN_STACK_HD */
    uint32_t       T;
    uint32_t       D;
    uint32_t       n_heads;
    _Atomic int    oom;
    TriPiExecutor *ex;
} WhEncAttnTask;

static inline void wh_attn_qkt_4x4(const float * restrict q0, const float * restrict q1,
                                   const float * restrict q2, const float * restrict q3,
                                   const float * restrict k0, const float * restrict k1,
                                   const float * restrict k2, const float * restrict k3,
                                   uint32_t hd, float scale,
                                   float * restrict s0, float * restrict s1,
                                   float * restrict s2, float * restrict s3) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t a00 = vdupq_n_f32(0.0f), a01 = vdupq_n_f32(0.0f), a02 = vdupq_n_f32(0.0f), a03 = vdupq_n_f32(0.0f);
    float32x4_t a10 = vdupq_n_f32(0.0f), a11 = vdupq_n_f32(0.0f), a12 = vdupq_n_f32(0.0f), a13 = vdupq_n_f32(0.0f);
    float32x4_t a20 = vdupq_n_f32(0.0f), a21 = vdupq_n_f32(0.0f), a22 = vdupq_n_f32(0.0f), a23 = vdupq_n_f32(0.0f);
    float32x4_t a30 = vdupq_n_f32(0.0f), a31 = vdupq_n_f32(0.0f), a32 = vdupq_n_f32(0.0f), a33 = vdupq_n_f32(0.0f);
    uint32_t d = 0u;
    for (; d + 4u <= hd; d += 4u) {
        float32x4_t vq0 = vld1q_f32(q0 + d), vq1 = vld1q_f32(q1 + d);
        float32x4_t vq2 = vld1q_f32(q2 + d), vq3 = vld1q_f32(q3 + d);
        float32x4_t vk0 = vld1q_f32(k0 + d), vk1 = vld1q_f32(k1 + d);
        float32x4_t vk2 = vld1q_f32(k2 + d), vk3 = vld1q_f32(k3 + d);
        a00 = vfmaq_f32(a00, vq0, vk0); a01 = vfmaq_f32(a01, vq0, vk1); a02 = vfmaq_f32(a02, vq0, vk2); a03 = vfmaq_f32(a03, vq0, vk3);
        a10 = vfmaq_f32(a10, vq1, vk0); a11 = vfmaq_f32(a11, vq1, vk1); a12 = vfmaq_f32(a12, vq1, vk2); a13 = vfmaq_f32(a13, vq1, vk3);
        a20 = vfmaq_f32(a20, vq2, vk0); a21 = vfmaq_f32(a21, vq2, vk1); a22 = vfmaq_f32(a22, vq2, vk2); a23 = vfmaq_f32(a23, vq2, vk3);
        a30 = vfmaq_f32(a30, vq3, vk0); a31 = vfmaq_f32(a31, vq3, vk1); a32 = vfmaq_f32(a32, vq3, vk2); a33 = vfmaq_f32(a33, vq3, vk3);
    }
    float32x4_t r0 = vpaddq_f32(vpaddq_f32(a00, a01), vpaddq_f32(a02, a03));
    float32x4_t r1 = vpaddq_f32(vpaddq_f32(a10, a11), vpaddq_f32(a12, a13));
    float32x4_t r2 = vpaddq_f32(vpaddq_f32(a20, a21), vpaddq_f32(a22, a23));
    float32x4_t r3 = vpaddq_f32(vpaddq_f32(a30, a31), vpaddq_f32(a32, a33));
    if (d < hd) {
        float t0[4] = {0,0,0,0}, t1[4] = {0,0,0,0}, t2[4] = {0,0,0,0}, t3[4] = {0,0,0,0};
        for (; d < hd; d++) {
            float x0 = q0[d], x1 = q1[d], x2 = q2[d], x3 = q3[d];
            float y0 = k0[d], y1 = k1[d], y2 = k2[d], y3 = k3[d];
            t0[0] += x0 * y0; t0[1] += x0 * y1; t0[2] += x0 * y2; t0[3] += x0 * y3;
            t1[0] += x1 * y0; t1[1] += x1 * y1; t1[2] += x1 * y2; t1[3] += x1 * y3;
            t2[0] += x2 * y0; t2[1] += x2 * y1; t2[2] += x2 * y2; t2[3] += x2 * y3;
            t3[0] += x3 * y0; t3[1] += x3 * y1; t3[2] += x3 * y2; t3[3] += x3 * y3;
        }
        r0 = vaddq_f32(r0, vld1q_f32(t0)); r1 = vaddq_f32(r1, vld1q_f32(t1));
        r2 = vaddq_f32(r2, vld1q_f32(t2)); r3 = vaddq_f32(r3, vld1q_f32(t3));
    }
    float32x4_t vsc = vdupq_n_f32(scale);
    vst1q_f32(s0, vmulq_f32(r0, vsc));
    vst1q_f32(s1, vmulq_f32(r1, vsc));
    vst1q_f32(s2, vmulq_f32(r2, vsc));
    vst1q_f32(s3, vmulq_f32(r3, vsc));
#else
    const float *qs[4] = { q0, q1, q2, q3 };
    const float *ks[4] = { k0, k1, k2, k3 };
    float *ss[4] = { s0, s1, s2, s3 };
    for (int qi = 0; qi < 4; qi++) {
        for (int ki = 0; ki < 4; ki++) {
            ss[qi][ki] = wh_dot_f32(qs[qi], ks[ki], hd) * scale;
        }
    }
#endif
}

static inline void wh_attn_pv_4q(float * restrict o0, float * restrict o1,
                                 float * restrict o2, float * restrict o3,
                                 const float * restrict p0, const float * restrict p1,
                                 const float * restrict p2, const float * restrict p3,
                                 const float * restrict V_blk, uint32_t bk, uint32_t hd) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    uint32_t d = 0u;
    for (; d + 16u <= hd; d += 16u) {
        float32x4_t a0 = vld1q_f32(o0 + d), a1 = vld1q_f32(o0 + d + 4u), a2 = vld1q_f32(o0 + d + 8u), a3 = vld1q_f32(o0 + d + 12u);
        float32x4_t b0 = vld1q_f32(o1 + d), b1 = vld1q_f32(o1 + d + 4u), b2 = vld1q_f32(o1 + d + 8u), b3 = vld1q_f32(o1 + d + 12u);
        float32x4_t c0 = vld1q_f32(o2 + d), c1 = vld1q_f32(o2 + d + 4u), c2 = vld1q_f32(o2 + d + 8u), c3 = vld1q_f32(o2 + d + 12u);
        float32x4_t e0 = vld1q_f32(o3 + d), e1 = vld1q_f32(o3 + d + 4u), e2 = vld1q_f32(o3 + d + 8u), e3 = vld1q_f32(o3 + d + 12u);
        for (uint32_t j = 0u; j < bk; j++) {
            const float *vj = V_blk + (size_t)j * hd + d;
            float32x4_t v0 = vld1q_f32(vj), v1 = vld1q_f32(vj + 4u), v2 = vld1q_f32(vj + 8u), v3 = vld1q_f32(vj + 12u);
            float w0 = p0[j], w1 = p1[j], w2 = p2[j], w3 = p3[j];
            a0 = vfmaq_n_f32(a0, v0, w0); a1 = vfmaq_n_f32(a1, v1, w0); a2 = vfmaq_n_f32(a2, v2, w0); a3 = vfmaq_n_f32(a3, v3, w0);
            b0 = vfmaq_n_f32(b0, v0, w1); b1 = vfmaq_n_f32(b1, v1, w1); b2 = vfmaq_n_f32(b2, v2, w1); b3 = vfmaq_n_f32(b3, v3, w1);
            c0 = vfmaq_n_f32(c0, v0, w2); c1 = vfmaq_n_f32(c1, v1, w2); c2 = vfmaq_n_f32(c2, v2, w2); c3 = vfmaq_n_f32(c3, v3, w2);
            e0 = vfmaq_n_f32(e0, v0, w3); e1 = vfmaq_n_f32(e1, v1, w3); e2 = vfmaq_n_f32(e2, v2, w3); e3 = vfmaq_n_f32(e3, v3, w3);
        }
        vst1q_f32(o0 + d, a0); vst1q_f32(o0 + d + 4u, a1); vst1q_f32(o0 + d + 8u, a2); vst1q_f32(o0 + d + 12u, a3);
        vst1q_f32(o1 + d, b0); vst1q_f32(o1 + d + 4u, b1); vst1q_f32(o1 + d + 8u, b2); vst1q_f32(o1 + d + 12u, b3);
        vst1q_f32(o2 + d, c0); vst1q_f32(o2 + d + 4u, c1); vst1q_f32(o2 + d + 8u, c2); vst1q_f32(o2 + d + 12u, c3);
        vst1q_f32(o3 + d, e0); vst1q_f32(o3 + d + 4u, e1); vst1q_f32(o3 + d + 8u, e2); vst1q_f32(o3 + d + 12u, e3);
    }
    for (; d + 4u <= hd; d += 4u) {
        float32x4_t a0 = vld1q_f32(o0 + d), b0 = vld1q_f32(o1 + d), c0 = vld1q_f32(o2 + d), e0 = vld1q_f32(o3 + d);
        for (uint32_t j = 0u; j < bk; j++) {
            float32x4_t v0 = vld1q_f32(V_blk + (size_t)j * hd + d);
            a0 = vfmaq_n_f32(a0, v0, p0[j]);
            b0 = vfmaq_n_f32(b0, v0, p1[j]);
            c0 = vfmaq_n_f32(c0, v0, p2[j]);
            e0 = vfmaq_n_f32(e0, v0, p3[j]);
        }
        vst1q_f32(o0 + d, a0); vst1q_f32(o1 + d, b0); vst1q_f32(o2 + d, c0); vst1q_f32(o3 + d, e0);
    }
    for (; d < hd; d++) {
        float a = o0[d], b = o1[d], c = o2[d], e = o3[d];
        for (uint32_t j = 0u; j < bk; j++) {
            float v = V_blk[(size_t)j * hd + d];
            a += p0[j] * v; b += p1[j] * v; c += p2[j] * v; e += p3[j] * v;
        }
        o0[d] = a; o1[d] = b; o2[d] = c; o3[d] = e;
    }
#else
    for (uint32_t j = 0u; j < bk; j++) {
        const float *vj = V_blk + (size_t)j * hd;
        float w0 = p0[j], w1 = p1[j], w2 = p2[j], w3 = p3[j];
        for (uint32_t d = 0u; d < hd; d++) {
            float v = vj[d];
            o0[d] += w0 * v; o1[d] += w1 * v; o2[d] += w2 * v; o3[d] += w3 * v;
        }
    }
#endif
}

static inline void wh_attn_online_softmax_update(float * restrict scores, uint32_t bk,
                                                 float * restrict o_acc, uint32_t hd,
                                                 float *io_max, double *io_sum, bool first_blk) {
    float tile_max = scores[0];
#if defined(__aarch64__) && defined(__ARM_NEON)
    uint32_t j = 0u;
    if (bk >= 4u) {
        float32x4_t vm = vld1q_f32(scores);
        for (j = 4u; j + 4u <= bk; j += 4u) vm = vmaxq_f32(vm, vld1q_f32(scores + j));
        tile_max = vmaxvq_f32(vm);
    }
    for (; j < bk; j++) if (scores[j] > tile_max) tile_max = scores[j];
#else
    for (uint32_t j = 1u; j < bk; j++) if (scores[j] > tile_max) tile_max = scores[j];
#endif

    float new_max = first_blk ? tile_max : ((tile_max > *io_max) ? tile_max : *io_max);
    if (first_blk) {
        memset(o_acc, 0, (size_t)hd * sizeof(float));
        *io_sum = 0.0;
    } else if (new_max > *io_max) {
        float alpha = expf(*io_max - new_max);
        *io_sum *= (double)alpha;
        uint32_t d = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
        float32x4_t va = vdupq_n_f32(alpha);
        for (; d + 4u <= hd; d += 4u) vst1q_f32(o_acc + d, vmulq_f32(vld1q_f32(o_acc + d), va));
#endif
        for (; d < hd; d++) o_acc[d] *= alpha;
    }
    *io_max = new_max;

    double tile_sum = 0.0;
    uint32_t k = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t vmx = vdupq_n_f32(new_max);
    float32x4_t vs  = vdupq_n_f32(0.0f);
    for (; k + 4u <= bk; k += 4u) {
        float32x4_t e = wh_fast_exp_f32x4(vsubq_f32(vld1q_f32(scores + k), vmx));
        vst1q_f32(scores + k, e);
        vs = vaddq_f32(vs, e);
    }
    tile_sum = (double)vaddvq_f32(vs);
    for (; k < bk; k++) {
        float e = expf(scores[k] - new_max);
        scores[k] = e;
        tile_sum += (double)e;
    }
#else
    for (; k < bk; k++) {
        float e = wh_fast_exp_f32(scores[k] - new_max);
        scores[k] = e;
        tile_sum += (double)e;
    }
#endif
    *io_sum += tile_sum;
}

static void wh_enc_attn_worker(int tid, int nt, void *ctx) {
    WhEncAttnTask *a = (WhEncAttnTask *)ctx;
    const uint32_t T  = a->T;
    const uint32_t D  = a->D;
    const uint32_t nh = a->n_heads;
    const uint32_t hd = D / nh;
    const uint32_t n_qblocks = (T + WH_ATTN_BQ - 1u) / WH_ATTN_BQ;
    const uint32_t total_tasks = nh * n_qblocks;

    int lo = 0, hi = (int)total_tasks;
    if (nt > 1 && a->ex && wh_executor_linked()) {
        tripi_executor_split_range(a->ex, tid, nt, (int)total_tasks, 1, &lo, &hi);
    }
    if (lo >= hi) return;

    const float scale = 1.0f / sqrtf((float)hd);
    float scores[4][WH_ATTN_BK];
    float o_stack[4 * WH_ATTN_STACK_HD];
    float *o_base = o_stack;
    float *o_heap = NULL;
    if (hd > WH_ATTN_STACK_HD) {
        if (a->o_scratch && tid >= 0 && tid < TRIPI_EXEC_MAX_THREADS) {
            o_base = a->o_scratch + (size_t)tid * 4u * hd;
        } else {
            o_heap = (float *)wh_aligned_alloc((size_t)4u * hd * sizeof(float));
            if (!o_heap) {
                atomic_store_explicit(&a->oom, 1, memory_order_relaxed);
                return;
            }
            o_base = o_heap;
        }
    }
    float *o_acc[4] = { o_base, o_base + hd, o_base + 2u * hd, o_base + 3u * hd };

    for (int task_i = lo; task_i < hi; task_i++) {
        uint32_t h  = (uint32_t)task_i / n_qblocks;
        uint32_t qb = (uint32_t)task_i % n_qblocks;
        uint32_t q_start = qb * WH_ATTN_BQ;
        uint32_t q_end   = q_start + WH_ATTN_BQ;
        if (q_end > T) q_end = T;

        const uint32_t hoff = h * hd;
        const float *Kh = a->Kp + (size_t)h * T * hd;
        const float *Vh = a->Vp + (size_t)h * T * hd;

        uint32_t qi = q_start;
        for (; qi + 4u <= q_end; qi += 4u) {
            const float *q0 = a->Q + (size_t)(qi + 0u) * D + hoff;
            const float *q1 = a->Q + (size_t)(qi + 1u) * D + hoff;
            const float *q2 = a->Q + (size_t)(qi + 2u) * D + hoff;
            const float *q3 = a->Q + (size_t)(qi + 3u) * D + hoff;
            float  m_max[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            double l_sum[4] = { 0.0,  0.0,  0.0,  0.0  };

            for (uint32_t k0 = 0u; k0 < T; k0 += WH_ATTN_BK) {
                uint32_t bk = (T - k0 < WH_ATTN_BK) ? (T - k0) : WH_ATTN_BK;
                const float *Kb = Kh + (size_t)k0 * hd;
                const float *Vb = Vh + (size_t)k0 * hd;
                uint32_t j = 0u;
                for (; j + 4u <= bk; j += 4u) {
                    wh_attn_qkt_4x4(q0, q1, q2, q3,
                                    Kb + (size_t)(j + 0u) * hd, Kb + (size_t)(j + 1u) * hd,
                                    Kb + (size_t)(j + 2u) * hd, Kb + (size_t)(j + 3u) * hd,
                                    hd, scale,
                                    scores[0] + j, scores[1] + j, scores[2] + j, scores[3] + j);
                }
                for (; j < bk; j++) {
                    const float *kj = Kb + (size_t)j * hd;
                    scores[0][j] = wh_dot_f32(q0, kj, hd) * scale;
                    scores[1][j] = wh_dot_f32(q1, kj, hd) * scale;
                    scores[2][j] = wh_dot_f32(q2, kj, hd) * scale;
                    scores[3][j] = wh_dot_f32(q3, kj, hd) * scale;
                }
                bool first_blk = (k0 == 0u);
                for (int q = 0; q < 4; q++) {
                    wh_attn_online_softmax_update(scores[q], bk, o_acc[q], hd,
                                                  &m_max[q], &l_sum[q], first_blk);
                }
                wh_attn_pv_4q(o_acc[0], o_acc[1], o_acc[2], o_acc[3],
                              scores[0], scores[1], scores[2], scores[3], Vb, bk, hd);
            }
            for (int q = 0; q < 4; q++) {
                float inv = (l_sum[q] > 0.0) ? (float)(1.0 / l_sum[q]) : 0.0f;
                float *oh = a->O + (size_t)(qi + (uint32_t)q) * D + hoff;
                uint32_t d = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
                float32x4_t vinv = vdupq_n_f32(inv);
                for (; d + 4u <= hd; d += 4u) vst1q_f32(oh + d, vmulq_f32(vld1q_f32(o_acc[q] + d), vinv));
#endif
                for (; d < hd; d++) oh[d] = o_acc[q][d] * inv;
            }
        }
        /* Tail queries (< 4) */
        for (; qi < q_end; qi++) {
            const float *qh = a->Q + (size_t)qi * D + hoff;
            float  m_max = 0.0f;
            double l_sum = 0.0;
            for (uint32_t k0 = 0u; k0 < T; k0 += WH_ATTN_BK) {
                uint32_t bk = (T - k0 < WH_ATTN_BK) ? (T - k0) : WH_ATTN_BK;
                const float *Kb = Kh + (size_t)k0 * hd;
                const float *Vb = Vh + (size_t)k0 * hd;
                uint32_t j = 0u;
                for (; j + 4u <= bk; j += 4u) {
                    float s4[4];
                    wh_dot_f32_4rows(Kb + (size_t)(j + 0u) * hd, Kb + (size_t)(j + 1u) * hd,
                                     Kb + (size_t)(j + 2u) * hd, Kb + (size_t)(j + 3u) * hd,
                                     qh, hd, s4);
                    scores[0][j + 0u] = s4[0] * scale;
                    scores[0][j + 1u] = s4[1] * scale;
                    scores[0][j + 2u] = s4[2] * scale;
                    scores[0][j + 3u] = s4[3] * scale;
                }
                for (; j < bk; j++) {
                    scores[0][j] = wh_dot_f32(qh, Kb + (size_t)j * hd, hd) * scale;
                }
                wh_attn_online_softmax_update(scores[0], bk, o_acc[0], hd,
                                              &m_max, &l_sum, (k0 == 0u));
                for (uint32_t jj = 0u; jj < bk; jj++) {
                    float p = scores[0][jj];
                    const float *vj = Vb + (size_t)jj * hd;
                    uint32_t d = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
                    float32x4_t vp = vdupq_n_f32(p);
                    for (; d + 4u <= hd; d += 4u) {
                        vst1q_f32(o_acc[0] + d, vfmaq_f32(vld1q_f32(o_acc[0] + d), vld1q_f32(vj + d), vp));
                    }
#endif
                    for (; d < hd; d++) o_acc[0][d] += p * vj[d];
                }
            }
            float inv = (l_sum > 0.0) ? (float)(1.0 / l_sum) : 0.0f;
            float *oh = a->O + (size_t)qi * D + hoff;
            uint32_t d = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
            float32x4_t vinv = vdupq_n_f32(inv);
            for (; d + 4u <= hd; d += 4u) vst1q_f32(oh + d, vmulq_f32(vld1q_f32(o_acc[0] + d), vinv));
#endif
            for (; d < hd; d++) oh[d] = o_acc[0][d] * inv;
        }
    }
    free(o_heap);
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
    const uint32_t hd  = D / w->cfg.n_enc_heads;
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

    const bool use_bf16 = wh_env_bf16_enabled();
    const bool use_par = (w->executor && wh_executor_linked() &&
                          tripi_executor_get_active_threads(w->executor) > 1);
    const int n_slots = use_par ? TRIPI_EXEC_MAX_THREADS : 1;

    /* Pre-allocate all encoder activations and reusable GEMM/attention scratch once. */
    float *mel_tm    = (float *)wh_aligned_alloc((size_t)T_use * M * sizeof(float));
    float *c1_out    = (float *)wh_aligned_alloc((size_t)T_use * D * sizeof(float));
    float *x         = (float *)wh_aligned_alloc((size_t)T_enc * D * sizeof(float));
    float *norm      = (float *)wh_aligned_alloc((size_t)T_enc * D * sizeof(float));
    float *Q         = (float *)wh_aligned_alloc((size_t)T_enc * D * sizeof(float));
    float *K         = (float *)wh_aligned_alloc((size_t)T_enc * D * sizeof(float));
    float *V         = (float *)wh_aligned_alloc((size_t)T_enc * D * sizeof(float));
    float *Kp        = (float *)wh_aligned_alloc((size_t)T_enc * D * sizeof(float));
    float *Vp        = (float *)wh_aligned_alloc((size_t)T_enc * D * sizeof(float));
    float *O         = (float *)wh_aligned_alloc((size_t)T_enc * D * sizeof(float));
    float *ffn       = (float *)wh_aligned_alloc((size_t)T_enc * EF * sizeof(float));
    float *attn_oscr = (hd > WH_ATTN_STACK_HD)
                           ? (float *)wh_aligned_alloc((size_t)TRIPI_EXEC_MAX_THREADS * 4u * hd * sizeof(float))
                           : NULL;
    WhGemmScratch gscr;
    memset(&gscr, 0, sizeof(gscr));
    size_t q8_max_k = (w->cfg.weight_dtype == TRIPI_WHISPER_DTYPE_Q8_0)
                          ? ((EF > D ? EF : D) * (size_t)T_enc)
                          : 0u;
    size_t q8_max_b = q8_max_k / 32u;

    if (!mel_tm || !c1_out || !x || !norm || !Q || !K || !V || !Kp || !Vp || !O || !ffn ||
        (hd > WH_ATTN_STACK_HD && !attn_oscr) ||
        wh_gemm_scratch_ensure(&gscr, n_slots, q8_max_k, q8_max_b) != 0) {
        free(mel_tm); free(c1_out); free(x); free(norm);
        free(Q); free(K); free(V); free(Kp); free(Vp); free(O); free(ffn); free(attn_oscr);
        wh_gemm_scratch_free(&gscr);
        set_err(err, err_cap, "OOM allocating Whisper encoder buffers");
        return TRIPI_AUDIO_ERR_OOM;
    }

    for (uint32_t t = 0u; t < T_use; t++) {
        float *dst = mel_tm + (size_t)t * M;
        for (uint32_t m = 0u; m < M; m++) {
            dst[m] = mel->data[(size_t)m * T_mel + t];
        }
    }

    /* 1. Blocked Conv1d stem: conv1 (stride 1) + fused GELU -> conv2 (stride 2) + fused GELU */
    wh_conv1d_k3_gelu(w->executor, mel_tm, T_use, M, w->conv1_w, w->conv1_b, D, 1u,
                      c1_out, T_use, use_bf16, &gscr);
    wh_conv1d_k3_gelu(w->executor, c1_out, T_use, D, w->conv2_w, w->conv2_b, D, 2u,
                      x, T_enc, use_bf16, &gscr);
    free(mel_tm);
    free(c1_out);

    /* 2. Add encoder positional embeddings (parallel vectorized) */
    wh_add_inplace_par(w->executor, x, w->enc_pos, (size_t)T_enc * D);

    /* 3. Bidirectional Transformer encoder layers */
    TriPiAudioError rc = TRIPI_AUDIO_OK;
    for (uint32_t li = 0u; li < w->cfg.n_enc_layers; li++) {
        if (tripi_audio_cancel_is_set(cancel)) {
            rc = TRIPI_AUDIO_ERR_CANCELLED;
            set_err(err, err_cap, "whisper encoder cancelled at layer %u", li);
            break;
        }
        const WhEncLayer *l = &w->enc_layers[li];

        /* Self-attention sublayer */
        wh_layer_norm_par(w->executor, x, l->attn_ln_w, l->attn_ln_b, norm, T_enc, D, 1e-5f);
        wh_gemm_ex(w->executor, &l->q_w, norm, D, T_enc, l->q_b, Q, WH_EPI_NONE, use_bf16, &gscr);
        wh_gemm_ex(w->executor, &l->k_w, norm, D, T_enc, l->k_b, K, WH_EPI_NONE, use_bf16, &gscr);
        wh_gemm_ex(w->executor, &l->v_w, norm, D, T_enc, l->v_b, V, WH_EPI_NONE, use_bf16, &gscr);

        WhPackKvTask pkv = { K, V, Kp, Vp, T_enc, D, w->cfg.n_enc_heads, w->executor };
        if (use_par && T_enc >= 32u) {
            tripi_executor_dispatch(w->executor, wh_pack_kv_worker, &pkv);
        } else {
            wh_pack_kv_worker(0, 1, &pkv);
        }

        WhEncAttnTask atask = { Q, Kp, Vp, O, attn_oscr, T_enc, D, w->cfg.n_enc_heads, 0, w->executor };
        if (use_par && (w->cfg.n_enc_heads * ((T_enc + WH_ATTN_BQ - 1u) / WH_ATTN_BQ)) > 1u) {
            tripi_executor_dispatch(w->executor, wh_enc_attn_worker, &atask);
        } else {
            wh_enc_attn_worker(0, 1, &atask);
        }
        if (atomic_load_explicit(&atask.oom, memory_order_relaxed) != 0) {
            rc = TRIPI_AUDIO_ERR_OOM;
            set_err(err, err_cap, "OOM in Whisper encoder attention scratch");
            break;
        }

        /* O-proj with fused residual add directly into x! */
        wh_gemm_ex(w->executor, &l->o_w, O, D, T_enc, l->o_b, x, WH_EPI_ADD, use_bf16, &gscr);

        /* FFN sublayer: FC1 with fused GELU epilogue + FC2 with fused residual add! */
        wh_layer_norm_par(w->executor, x, l->ffn_ln_w, l->ffn_ln_b, norm, T_enc, D, 1e-5f);
        wh_gemm_ex(w->executor, &l->fc1_w, norm, D, T_enc, l->fc1_b, ffn, WH_EPI_GELU, use_bf16, &gscr);
        wh_gemm_ex(w->executor, &l->fc2_w, ffn, EF, T_enc, l->fc2_b, x, WH_EPI_ADD, use_bf16, &gscr);
    }

    free(norm); free(Q); free(K); free(V); free(Kp); free(Vp); free(O); free(ffn); free(attn_oscr);
    wh_gemm_scratch_free(&gscr);
    if (rc != TRIPI_AUDIO_OK) {
        free(x);
        return rc;
    }

    /* 4. Final encoder LayerNorm (parallel vectorized) */
    wh_layer_norm_par(w->executor, x, w->enc_ln_w, w->enc_ln_b, x, T_enc, D, 1e-5f);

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
    uint32_t            scores_stride; /* max(enc_frames, max_tgt) */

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
    float              *ffn;    /* [dec_ffn_dim] */
    float              *scores; /* [n_dec_heads * scores_stride] for lock-free head-parallel MHA */
    float              *logits; /* [vocab_size] */
    WhGemmScratch       gscr;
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
    free(ds->ffn);
    free(ds->scores);
    free(ds->logits);
    wh_gemm_scratch_free(&ds->gscr);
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

    const uint32_t L  = w->cfg.n_dec_layers;
    const uint32_t D  = w->cfg.d_model;
    const uint32_t NH = w->cfg.n_dec_heads;
    const uint32_t S  = ds->enc_frames > ds->max_tgt ? ds->enc_frames : ds->max_tgt;
    ds->scores_stride = S;

    ds->cross_k = (float *)wh_aligned_alloc((size_t)L * ds->enc_frames * D * sizeof(float));
    ds->cross_v = (float *)wh_aligned_alloc((size_t)L * ds->enc_frames * D * sizeof(float));
    ds->self_k  = (float *)wh_aligned_alloc((size_t)L * ds->max_tgt * D * sizeof(float));
    ds->self_v  = (float *)wh_aligned_alloc((size_t)L * ds->max_tgt * D * sizeof(float));
    ds->x       = (float *)wh_aligned_alloc((size_t)D * sizeof(float));
    ds->norm    = (float *)wh_aligned_alloc((size_t)D * sizeof(float));
    ds->q       = (float *)wh_aligned_alloc((size_t)D * sizeof(float));
    ds->attn_o  = (float *)wh_aligned_alloc((size_t)D * sizeof(float));
    ds->ffn     = (float *)wh_aligned_alloc((size_t)w->cfg.dec_ffn_dim * sizeof(float));
    ds->scores  = (float *)wh_aligned_alloc((size_t)NH * S * sizeof(float));
    ds->logits  = (float *)wh_aligned_alloc((size_t)w->cfg.vocab_size * sizeof(float));

    const bool use_par = (w->executor && wh_executor_linked() &&
                          tripi_executor_get_active_threads(w->executor) > 1);
    const int n_slots = use_par ? TRIPI_EXEC_MAX_THREADS : 1;
    size_t q8_need = (w->cfg.weight_dtype == TRIPI_WHISPER_DTYPE_Q8_0)
                         ? ((size_t)ds->enc_frames * D > (size_t)w->cfg.dec_ffn_dim
                                ? (size_t)ds->enc_frames * D
                                : (size_t)w->cfg.dec_ffn_dim)
                         : 0u;

    if (!ds->cross_k || !ds->cross_v || !ds->self_k || !ds->self_v ||
        !ds->x || !ds->norm || !ds->q || !ds->attn_o ||
        !ds->ffn || !ds->scores || !ds->logits ||
        wh_gemm_scratch_ensure(&ds->gscr, n_slots, q8_need, q8_need / 32u) != 0) {
        wh_dec_state_free(ds);
        set_err(err, err_cap, "OOM allocating Whisper decoder KV cache");
        return TRIPI_AUDIO_ERR_OOM;
    }

    /* Precompute cross-attention K and V across all decoder layers ONCE using blocked GEMM! */
    const bool use_bf16 = wh_env_bf16_enabled();
    for (uint32_t li = 0u; li < L; li++) {
        const WhDecLayer *l = &w->dec_layers[li];
        float *ck = ds->cross_k + (size_t)li * ds->enc_frames * D;
        float *cv = ds->cross_v + (size_t)li * ds->enc_frames * D;
        wh_gemm_ex(w->executor, &l->cross_k_w, enc_out, D, ds->enc_frames, l->cross_k_b, ck,
                   WH_EPI_NONE, use_bf16, &ds->gscr);
        wh_gemm_ex(w->executor, &l->cross_v_w, enc_out, D, ds->enc_frames, l->cross_v_b, cv,
                   WH_EPI_NONE, use_bf16, &ds->gscr);
    }
    return TRIPI_AUDIO_OK;
}

typedef struct {
    const float   *q;
    const float   *K_cache;
    const float   *V_cache;
    uint32_t       kv_len;
    uint32_t       D;
    uint32_t       n_heads;
    float         *scores_all;
    uint32_t       scores_stride;
    float         *out;
    TriPiExecutor *ex;
} WhDecMhaTask;

static void wh_dec_mha_worker(int tid, int nt, void *ctx) {
    WhDecMhaTask *m = (WhDecMhaTask *)ctx;
    int lo = 0, hi = (int)m->n_heads;
    if (nt > 1 && m->ex && wh_executor_linked()) {
        tripi_executor_split_range(m->ex, tid, nt, (int)m->n_heads, 1, &lo, &hi);
    }
    const uint32_t D      = m->D;
    const uint32_t hd     = D / m->n_heads;
    const uint32_t kv_len = m->kv_len;
    const float    scale  = 1.0f / sqrtf((float)hd);

    for (int h = lo; h < hi; h++) {
        uint32_t hoff = (uint32_t)h * hd;
        const float *qh = m->q + hoff;
        float *scores = m->scores_all + (size_t)h * m->scores_stride;
        float max_s = -1e30f;
        uint32_t t = 0u;
        for (; t + 4u <= kv_len; t += 4u) {
            float s4[4];
            wh_dot_f32_4rows(m->K_cache + (size_t)(t + 0u) * D + hoff,
                             m->K_cache + (size_t)(t + 1u) * D + hoff,
                             m->K_cache + (size_t)(t + 2u) * D + hoff,
                             m->K_cache + (size_t)(t + 3u) * D + hoff,
                             qh, hd, s4);
            for (int k = 0; k < 4; k++) {
                float s = s4[k] * scale;
                scores[t + (uint32_t)k] = s;
                if (s > max_s) max_s = s;
            }
        }
        for (; t < kv_len; t++) {
            float s = wh_dot_f32(qh, m->K_cache + (size_t)t * D + hoff, hd) * scale;
            scores[t] = s;
            if (s > max_s) max_s = s;
        }
        double sum_e = 0.0;
        uint32_t j = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
        float32x4_t vmx = vdupq_n_f32(max_s);
        float32x4_t vs  = vdupq_n_f32(0.0f);
        for (; j + 4u <= kv_len; j += 4u) {
            float32x4_t e = wh_fast_exp_f32x4(vsubq_f32(vld1q_f32(scores + j), vmx));
            vst1q_f32(scores + j, e);
            vs = vaddq_f32(vs, e);
        }
        sum_e = (double)vaddvq_f32(vs);
        for (; j < kv_len; j++) {
            float e = expf(scores[j] - max_s);
            scores[j] = e;
            sum_e += (double)e;
        }
#else
        for (; j < kv_len; j++) {
            float e = wh_fast_exp_f32(scores[j] - max_s);
            scores[j] = e;
            sum_e += (double)e;
        }
#endif
        float inv = (sum_e > 0.0) ? (float)(1.0 / sum_e) : 0.0f;
        float *oh = m->out + hoff;
        memset(oh, 0, (size_t)hd * sizeof(float));
        for (uint32_t k = 0u; k < kv_len; k++) {
            float p = scores[k] * inv;
            const float *vh = m->V_cache + (size_t)k * D + hoff;
            uint32_t d = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
            float32x4_t vp = vdupq_n_f32(p);
            for (; d + 4u <= hd; d += 4u) {
                vst1q_f32(oh + d, vfmaq_f32(vld1q_f32(oh + d), vld1q_f32(vh + d), vp));
            }
#endif
            for (; d < hd; d++) oh[d] += p * vh[d];
        }
    }
}

static void wh_dec_mha_step(TriPiExecutor *ex, const float *q, const float *K_cache,
                            const float *V_cache, uint32_t kv_len, uint32_t D,
                            uint32_t n_heads, float *scores_all, uint32_t scores_stride,
                            float *out) {
    if (kv_len == 0u || D == 0u || n_heads == 0u) return;
    WhDecMhaTask task = { q, K_cache, V_cache, kv_len, D, n_heads, scores_all, scores_stride, out, ex };
    if (ex && wh_executor_linked() && tripi_executor_get_active_threads(ex) > 1 &&
        n_heads >= 4u && (uint64_t)kv_len * (uint64_t)D >= 32768ULL) {
        tripi_executor_dispatch(ex, wh_dec_mha_worker, &task);
    } else {
        wh_dec_mha_worker(0, 1, &task);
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
    for (uint32_t i = 0u; i < D; i++) {
        ds->x[i] = te[i] * emb_scale + pe[i];
    }

    for (uint32_t li = 0u; li < w->cfg.n_dec_layers; li++) {
        const WhDecLayer *l = &w->dec_layers[li];

        /* 1. Causal self-attention (fused 3-way Q/K/V dispatch + fused residual O-proj) */
        wh_layer_norm(ds->x, l->self_ln_w, l->self_ln_b, ds->norm, 1u, D, 1e-5f);
        float *sk_base = ds->self_k + (size_t)li * ds->max_tgt * D;
        float *sv_base = ds->self_v + (size_t)li * ds->max_tgt * D;
        float *sk_cur  = sk_base + (size_t)pos * D;
        float *sv_cur  = sv_base + (size_t)pos * D;

        wh_gemv_qkv_3way(w->executor,
                         &l->self_q_w, l->self_q_b, ds->q,
                         &l->self_k_w, l->self_k_b, sk_cur,
                         &l->self_v_w, l->self_v_b, sv_cur,
                         ds->norm, D, &ds->gscr);

        wh_dec_mha_step(w->executor, ds->q, sk_base, sv_base, pos + 1u, D, w->cfg.n_dec_heads,
                        ds->scores, ds->scores_stride, ds->attn_o);
        wh_gemm_ex(w->executor, &l->self_o_w, ds->attn_o, D, 1u, l->self_o_b, ds->x,
                   WH_EPI_ADD, false, &ds->gscr);

        /* 2. Cross-attention against precomputed encoder K/V */
        wh_layer_norm(ds->x, l->cross_ln_w, l->cross_ln_b, ds->norm, 1u, D, 1e-5f);
        wh_gemm_ex(w->executor, &l->cross_q_w, ds->norm, D, 1u, l->cross_q_b, ds->q,
                   WH_EPI_NONE, false, &ds->gscr);
        const float *ck = ds->cross_k + (size_t)li * ds->enc_frames * D;
        const float *cv = ds->cross_v + (size_t)li * ds->enc_frames * D;
        wh_dec_mha_step(w->executor, ds->q, ck, cv, ds->enc_frames, D, w->cfg.n_dec_heads,
                        ds->scores, ds->scores_stride, ds->attn_o);
        wh_gemm_ex(w->executor, &l->cross_o_w, ds->attn_o, D, 1u, l->cross_o_b, ds->x,
                   WH_EPI_ADD, false, &ds->gscr);

        /* 3. FFN (fused GELU on FC1 + fused residual add on FC2) */
        wh_layer_norm(ds->x, l->ffn_ln_w, l->ffn_ln_b, ds->norm, 1u, D, 1e-5f);
        wh_gemm_ex(w->executor, &l->fc1_w, ds->norm, D, 1u, l->fc1_b, ds->ffn,
                   WH_EPI_GELU, false, &ds->gscr);
        wh_gemm_ex(w->executor, &l->fc2_w, ds->ffn, DF, 1u, l->fc2_b, ds->x,
                   WH_EPI_ADD, false, &ds->gscr);
    }

    ds->cur_pos++;
    if (compute_logits) {
        wh_layer_norm(ds->x, w->dec_ln_w, w->dec_ln_b, ds->norm, 1u, D, 1e-5f);
        wh_gemm_ex(w->executor, &w->proj_out, ds->norm, D, 1u, NULL, ds->logits,
                   WH_EPI_NONE, false, &ds->gscr);
    }
    return TRIPI_AUDIO_OK;
}

/* ============================================================================
 * Language Detection, Sampling, Timestamp Rules & Compression Ratio
 * ============================================================================ */

static TriPiAudioError wh_detect_language_with_state(const TriPiWhisper *w,
                                                     WhDecState *ds,
                                                     char out_lang[TRIPI_AUDIO_LANG_MAX],
                                                     float *out_prob,
                                                     int32_t *out_lang_id) {
    if (!w->cfg.is_multilingual || w->n_langs == 0u || w->cfg.sot_id < 0) {
        if (out_lang) snprintf(out_lang, TRIPI_AUDIO_LANG_MAX, "en");
        if (out_prob) *out_prob = 1.0f;
        if (out_lang_id) *out_lang_id = tripi_whisper_lang_id(w, "en");
        return TRIPI_AUDIO_OK;
    }

    ds->cur_pos = 0u;
    TriPiAudioError rc = wh_dec_step(ds, w->cfg.sot_id, true);
    if (rc != TRIPI_AUDIO_OK) return rc;

    float max_l = -1e30f;
    size_t best_i = 0u;
    for (size_t i = 0u; i < w->n_langs; i++) {
        int32_t lid = w->langs[i].token_id;
        float v = ds->logits[lid];
        if (v > max_l) {
            max_l = v;
            best_i = i;
        }
    }
    double sum_e = 0.0;
    for (size_t i = 0u; i < w->n_langs; i++) {
        sum_e += exp((double)(ds->logits[w->langs[i].token_id] - max_l));
    }
    float prob = (sum_e > 0.0) ? (float)(1.0 / sum_e) : 0.0f;

    if (out_lang) snprintf(out_lang, TRIPI_AUDIO_LANG_MAX, "%s", w->langs[best_i].code);
    if (out_prob) *out_prob = prob;
    if (out_lang_id) *out_lang_id = w->langs[best_i].token_id;
    return TRIPI_AUDIO_OK;
}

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

    rc = wh_detect_language_with_state(w, &ds, out_lang, out_prob, out_lang_id);
    wh_dec_state_free(&ds);
    return rc;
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

    /* Initialize decoder state (including cross-attention KV projection) ONCE and reuse
     * it across both auto language detection and all temperature decode trials! */
    WhDecState ds;
    rc = wh_dec_state_init(&ds, w, enc_out, enc_frames, err, err_cap);
    free(enc_out);
    if (rc != TRIPI_AUDIO_OK) return rc;

    int32_t lang_id = -1;
    if (w->cfg.is_multilingual) {
        if (io_lang[0] != '\0') {
            lang_id = tripi_whisper_lang_id(w, io_lang);
            if (lang_id < 0) lang_id = tripi_whisper_lang_id(w, "en");
        } else {
            float lprob = 0.0f;
            rc = wh_detect_language_with_state(w, &ds, io_lang, &lprob, &lang_id);
            if (rc != TRIPI_AUDIO_OK) { wh_dec_state_free(&ds); return rc; }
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
        wh_dec_state_free(&ds);
        set_err(err, err_cap, "OOM allocating Whisper decoder prompt buffer");
        return TRIPI_AUDIO_ERR_OOM;
    }

    size_t n_prompt = 0u;
    if (max_prev > 0u) {
        size_t n_prev = 0u;
        rc = wh_encode_prompt_tokens(w, opt->prompt, prompt + 1u, max_prev, &n_prev);
        if (rc != TRIPI_AUDIO_OK) {
            free(prompt);
            wh_dec_state_free(&ds);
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

/* Exact zero-window Whisper log-mel extractor: skips FFTs on trailing all-zero
 * padded frames while guaranteeing bit-identical output to full target_frames! */
static TriPiAudioError wh_extract_whisper_log_mel_fast(const float *samples,
                                                       size_t n_samples,
                                                       uint32_t n_mels,
                                                       uint32_t target_frames,
                                                       const TriPiAudioCancelToken *cancel,
                                                       TriPiLogMelSpec *out_spec,
                                                       char *err,
                                                       size_t err_cap) {
    if (!out_spec) {
        set_err(err, err_cap, "out_spec is NULL");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    memset(out_spec, 0, sizeof(*out_spec));
    const size_t hop = TRIPI_AUDIO_ASR_DEFAULT_HOP; /* 160 */
    const size_t pad = TRIPI_AUDIO_ASR_DEFAULT_N_FFT / 2u; /* 200 */
    /* Frame t has window [t*160 - 200, t*160 + 199]. Requiring extract_frames*160 >= n_samples + 360
     * ensures: (a) frames 0..extract_frames-2 never trigger right-edge reflection, and
     * (b) frame extract_frames-1 and its reflected tail are strictly >= n_samples (all zero -> -10.0),
     * preserving global_max and exact normalized pad value! */
    uint32_t active_frames = target_frames;
    if (n_samples > 0u && n_samples <= SIZE_MAX - hop - pad && target_frames >= 8u) {
        size_t need_samples = n_samples + hop + pad; /* n_samples + 360 */
        size_t cand = (need_samples + hop - 1u) / hop;
        if (cand < 4u) cand = 4u;
        cand = (cand + 1u) & ~(size_t)1u;
        if (cand + 4u < (size_t)target_frames) {
            active_frames = (uint32_t)cand;
        }
    }

    if (active_frames >= target_frames) {
        return tripi_audio_extract_whisper_log_mel(samples, n_samples, n_mels, target_frames,
                                                   cancel, out_spec, err, err_cap);
    }

    TriPiLogMelSpec sh;
    memset(&sh, 0, sizeof(sh));
    TriPiAudioError rc = tripi_audio_extract_whisper_log_mel(samples, n_samples, n_mels,
                                                             active_frames, cancel, &sh,
                                                             err, err_cap);
    if (rc != TRIPI_AUDIO_OK) return rc;

    size_t total_elems = 0u, out_bytes = 0u;
    if (__builtin_mul_overflow((size_t)n_mels, (size_t)target_frames, &total_elems) ||
        __builtin_mul_overflow(total_elems, sizeof(float), &out_bytes)) {
        tripi_audio_log_mel_free(&sh);
        set_err(err, err_cap, "whisper log-mel expansion size overflow");
        return TRIPI_AUDIO_ERR_BUFFER_LIMIT;
    }
    float *full = (float *)malloc(out_bytes);
    if (!full) {
        tripi_audio_log_mel_free(&sh);
        set_err(err, err_cap, "OOM expanding zero-padded Whisper log-mel");
        return TRIPI_AUDIO_ERR_OOM;
    }

    /* Frame (active_frames - 1) was an all-zero window, so its normalized value is exact. */
    const float pad_val = sh.data[active_frames - 1u];
    const uint32_t tail = target_frames - active_frames;
    for (uint32_t m = 0u; m < n_mels; m++) {
        float *dst = full + (size_t)m * target_frames;
        memcpy(dst, sh.data + (size_t)m * active_frames, (size_t)active_frames * sizeof(float));
        for (uint32_t t = 0u; t < tail; t++) dst[active_frames + t] = pad_val;
    }

    *out_spec = sh;
    out_spec->data     = full;
    out_spec->n_frames = target_frames;
    if (pad_val < out_spec->min_val) out_spec->min_val = pad_val;
    if (pad_val > out_spec->max_val) out_spec->max_val = pad_val;
    free(sh.data);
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
    uint32_t max_src_pos = w->cfg.max_source_positions ? w->cfg.max_source_positions : 1500u;
    uint32_t target_frames = max_src_pos * 2u; /* 3000 for 1500 pos */
    size_t chunk_samples = (size_t)target_frames * TRIPI_AUDIO_ASR_DEFAULT_HOP; /* 480000 = 30s */

    uint32_t explicit_ctx = 0u;
    const int ctx_mode = wh_env_audio_ctx_mode(&explicit_ctx);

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

        /* Determine encoder mel frame count for this chunk:
         *   ctx_mode == 0 (default): exact 30s window with bit-exact zero-window FFT skip.
         *   ctx_mode == 1 (auto):    trimmed short-clip encoder bucket (+64 silent enc tail,
         *                            aligned to 64, floor min(256, max_src_pos)), never truncating audio.
         *   ctx_mode == 2 (explicit): at least explicit_ctx and never less than active audio. */
        uint32_t chunk_mel_frames = target_frames;
        if (ctx_mode != 0 && cur_len < chunk_samples) {
            size_t need_mel = (cur_len + TRIPI_AUDIO_ASR_DEFAULT_HOP +
                               TRIPI_AUDIO_ASR_DEFAULT_N_FFT / 2u +
                               TRIPI_AUDIO_ASR_DEFAULT_HOP - 1u) / TRIPI_AUDIO_ASR_DEFAULT_HOP;
            uint32_t active_enc = (uint32_t)((need_mel + 1u) / 2u);
            if (active_enc < 1u) active_enc = 1u;
            uint32_t want_enc = max_src_pos;
            if (ctx_mode == 1) {
                want_enc = (active_enc + 64u + 63u) & ~63u;
                uint32_t floor_enc = max_src_pos < 256u ? max_src_pos : 256u;
                if (want_enc < floor_enc) want_enc = floor_enc;
            } else {
                want_enc = explicit_ctx < active_enc ? active_enc : explicit_ctx;
            }
            if (want_enc > max_src_pos) want_enc = max_src_pos;
            chunk_mel_frames = want_enc * 2u;
        }

        TriPiLogMelSpec mel;
        rc = wh_extract_whisper_log_mel_fast(work_samples + seek_sample, cur_len,
                                             w->cfg.n_mels, chunk_mel_frames,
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
