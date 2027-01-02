/*
 * tripi_wan21.c - Real Wan 2.1 1.3B Text-to-Video Engine (Phase 5E-Video).
 *
 * Implements:
 *   1. Stage 1: UMT5-XXL Text Encoder (shard-by-shard BF16 streaming load,
 *      on-demand large vocab lookup, T5 Unigram SPM via tripi_hf_tok_load +
 *      spiece.model protobuf fallback, unscaled attention + per-layer relative
 *      position buckets, gated-GELU FFN) -> COMPLETELY FREED before Stage 2.
 *   2. Stage 2: WanModel 1.3B 3D DiT (exact #157 825-tensor schema, BF16 weights
 *      in RAM, 3D Factorized RoPE (t,h,w), rms_norm_across_heads, cached cross-attn
 *      K/V, tiled online SDPA, CFG, FlowMatch UniPC-BH2 & Euler shift=3.0,
 *      opt-in TeaCache, cooperative TriPiVideoCancelToken every step, ARMv9.2
 *      NEON/BFMMLA matmuls via TriPiExecutor + portable fallback) -> FREED before Stage 3.
 *   3. Stage 3: Causal 3D AutoencoderKLWan VAE Decoder (csrc/tripi_wan21_vae.{h,c}) -> FREED.
 *   4. Stage 4: Pure-C11 Baseline DCT JPEG + RIFF/AVI1 MJPEG muxer, PNG-sequence
 *      export (tripi_png.h), and opt-in --allow-ffmpeg-mux (fork+execvp, zero system()).
 *
 * Pure C11; zero abort()/exit() calls.
 */
#define _GNU_SOURCE

#include "tripi_wan21.h"

#include "tripi_anima.h"
#include "tripi_cpu_topo.h"
#include "tripi_executor.h"
#include "tripi_json.h"
#include "tripi_math_neon.h"
#include "tripi_png.h"
#include "tripi_safetensors.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <signal.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define WAN21_HAS_NEON 1
#else
#define WAN21_HAS_NEON 0
#endif

#ifdef __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
#include "tripi_arm_bfmmla.h"
#define WAN21_HAS_BFMMLA 1
#else
#define WAN21_HAS_BFMMLA 0
#endif

#define WAN21_PI 3.14159265358979323846

/* ============================================================================
 * Common Utilities, RSS Measurement, BF16 Conversion & SafeTensors Shards
 * ============================================================================ */

static void w21_set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static double w21_now_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static uint64_t w21_current_rss_bytes(void) {
    FILE *f = fopen("/proc/self/statm", "r");
    if (!f) return 0u;
    unsigned long size_pages = 0, rss_pages = 0;
    int got = fscanf(f, "%lu %lu", &size_pages, &rss_pages);
    fclose(f);
    if (got != 2) return 0u;
    long ps = sysconf(_SC_PAGESIZE);
    if (ps <= 0) ps = 4096;
    return (uint64_t)rss_pages * (uint64_t)ps;
}

static bool w21_file_exists(const char *path) {
    struct stat st;
    return path && stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

static bool w21_dir_exists(const char *path) {
    struct stat st;
    return path && stat(path, &st) == 0 && S_ISDIR(st.st_mode);
}

static void *w21_alloc64(size_t bytes) {
    if (bytes == 0u) bytes = 64u;
    size_t sz = (bytes + 63u) & ~(size_t)63u;
    void *p = NULL;
    if (posix_memalign(&p, 64u, sz) != 0) return NULL;
    memset(p, 0, sz);
    return p;
}

static void *w21_alloc64_uninit(size_t bytes) {
    if (bytes == 0u) bytes = 64u;
    size_t sz = (bytes + 63u) & ~(size_t)63u;
    void *p = NULL;
    if (posix_memalign(&p, 64u, sz) != 0) return NULL;
    return p;
}

static inline uint16_t w21_f32_to_bf16(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u); /* NaN */
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static inline float w21_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float w21_st_elem_f32(const TriPiStTensor *t, size_t idx) {
    if (t->dtype == TRIPI_ST_F32) {
        float f = 0.0f;
        memcpy(&f, t->ptr + idx * 4u, 4u);
        return f;
    } else if (t->dtype == TRIPI_ST_BF16) {
        uint16_t b = 0u;
        memcpy(&b, t->ptr + idx * 2u, 2u);
        return w21_bf16_to_f32(b);
    } else if (t->dtype == TRIPI_ST_F16) {
        uint16_t h = 0u;
        memcpy(&h, t->ptr + idx * 2u, 2u);
        uint32_t s = (uint32_t)(h & 0x8000u) << 16;
        uint32_t e = (h >> 10) & 0x1Fu;
        uint32_t m = h & 0x3FFu;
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
    }
    return 0.0f;
}

static inline float w21_gelu_tanh(float x) {
    /* Exact PyTorch GELU(approximate='tanh'): 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3))) */
    const float k_sqrt_2_over_pi = 0.7978845608028654f;
    float inner = k_sqrt_2_over_pi * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

#if WAN21_HAS_NEON
/* Exact algebraic identity: 0.5*x*(1 + tanh(z)) == (x >= 0 ? x : x*e) / (1 + e),
 * where z = k*(|x| + 0.044715*|x|^3) clamped <= 44.0 and e = exp(-2*z) in [0, 1].
 * Max abs error <= 3e-7 across all finite FP32 inputs, zero overflow/cancellation. */
static inline float32x4_t w21_gelu_tanh_f32x4(float32x4_t x) {
    const float32x4_t k_c    = vdupq_n_f32(0.7978845608028654f);
    const float32x4_t c3     = vdupq_n_f32(0.044715f);
    const float32x4_t neg2   = vdupq_n_f32(-2.0f);
    const float32x4_t one    = vdupq_n_f32(1.0f);
    const float32x4_t zero   = vdupq_n_f32(0.0f);
    const float32x4_t max_z  = vdupq_n_f32(44.0f);
    float32x4_t a  = vabsq_f32(x);
    float32x4_t a2 = vmulq_f32(a, a);
    float32x4_t z  = vminq_f32(vmulq_f32(k_c, vfmaq_f32(a, c3, vmulq_f32(a2, a))), max_z);
    float32x4_t e  = tripi_fast_exp_f32x4(vmulq_f32(neg2, z));
    float32x4_t num = vbslq_f32(vcgeq_f32(x, zero), x, vmulq_f32(x, e));
    return vdivq_f32(num, vaddq_f32(one, e));
}
#endif

static void w21_layernorm_f32(float *dst, const float *src,
                              const float *w_opt, const float *b_opt,
                              int D, float eps) {
    double sum = 0.0;
    int i = 0;
#if WAN21_HAS_NEON
    float64x2_t vsum0 = vdupq_n_f64(0.0), vsum1 = vdupq_n_f64(0.0);
    for (; i + 4 <= D; i += 4) {
        float32x4_t x = vld1q_f32(src + i);
        vsum0 = vaddq_f64(vsum0, vcvt_f64_f32(vget_low_f32(x)));
        vsum1 = vaddq_f64(vsum1, vcvt_high_f64_f32(x));
    }
    sum = vaddvq_f64(vaddq_f64(vsum0, vsum1));
#endif
    for (; i < D; i++) sum += (double)src[i];
    double mean = sum / (double)D;

    double var = 0.0;
    i = 0;
#if WAN21_HAS_NEON
    float64x2_t vmean = vdupq_n_f64(mean);
    float64x2_t vvar0 = vdupq_n_f64(0.0), vvar1 = vdupq_n_f64(0.0);
    for (; i + 4 <= D; i += 4) {
        float32x4_t x = vld1q_f32(src + i);
        float64x2_t d0 = vsubq_f64(vcvt_f64_f32(vget_low_f32(x)), vmean);
        float64x2_t d1 = vsubq_f64(vcvt_high_f64_f32(x), vmean);
        vvar0 = vfmaq_f64(vvar0, d0, d0);
        vvar1 = vfmaq_f64(vvar1, d1, d1);
    }
    var = vaddvq_f64(vaddq_f64(vvar0, vvar1));
#endif
    for (; i < D; i++) {
        double d = (double)src[i] - mean;
        var += d * d;
    }
    float inv = (float)(1.0 / sqrt(var / (double)D + (double)eps));
    float mf  = (float)mean;
    i = 0;
    if (w_opt && b_opt) {
#if WAN21_HAS_NEON
        float32x4_t vmf = vdupq_n_f32(mf), vinv = vdupq_n_f32(inv);
        for (; i + 4 <= D; i += 4) {
            float32x4_t xn = vmulq_f32(vsubq_f32(vld1q_f32(src + i), vmf), vinv);
            vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(b_opt + i), xn, vld1q_f32(w_opt + i)));
        }
#endif
        for (; i < D; i++) dst[i] = (src[i] - mf) * inv * w_opt[i] + b_opt[i];
    } else if (w_opt) {
#if WAN21_HAS_NEON
        float32x4_t vmf = vdupq_n_f32(mf), vinv = vdupq_n_f32(inv);
        for (; i + 4 <= D; i += 4) {
            float32x4_t xn = vmulq_f32(vsubq_f32(vld1q_f32(src + i), vmf), vinv);
            vst1q_f32(dst + i, vmulq_f32(xn, vld1q_f32(w_opt + i)));
        }
#endif
        for (; i < D; i++) dst[i] = (src[i] - mf) * inv * w_opt[i];
    } else {
#if WAN21_HAS_NEON
        float32x4_t vmf = vdupq_n_f32(mf), vinv = vdupq_n_f32(inv);
        for (; i + 4 <= D; i += 4) {
            vst1q_f32(dst + i, vmulq_f32(vsubq_f32(vld1q_f32(src + i), vmf), vinv));
        }
#endif
        for (; i < D; i++) dst[i] = (src[i] - mf) * inv;
    }
}

typedef struct {
    float       *a;
    const float *b; /* NULL for in-place gelu_tanh; non-NULL for gelu_tanh(a) * b */
    size_t       n;
} W21GeluCtx;

static void w21_gelu_task(int tid, int nt, void *arg) {
    const W21GeluCtx *c = (const W21GeluCtx *)arg;
    size_t i0 = (c->n * (size_t)tid) / (size_t)nt;
    size_t i1 = (c->n * (size_t)(tid + 1)) / (size_t)nt;
    size_t i = i0;
    if (!c->b) {
#if WAN21_HAS_NEON
        for (; i + 8u <= i1; i += 8u) {
            float32x4_t v0 = vld1q_f32(c->a + i);
            float32x4_t v1 = vld1q_f32(c->a + i + 4u);
            vst1q_f32(c->a + i,      w21_gelu_tanh_f32x4(v0));
            vst1q_f32(c->a + i + 4u, w21_gelu_tanh_f32x4(v1));
        }
        for (; i + 4u <= i1; i += 4u) {
            vst1q_f32(c->a + i, w21_gelu_tanh_f32x4(vld1q_f32(c->a + i)));
        }
#endif
        for (; i < i1; i++) c->a[i] = w21_gelu_tanh(c->a[i]);
    } else {
#if WAN21_HAS_NEON
        for (; i + 8u <= i1; i += 8u) {
            float32x4_t g0 = w21_gelu_tanh_f32x4(vld1q_f32(c->a + i));
            float32x4_t g1 = w21_gelu_tanh_f32x4(vld1q_f32(c->a + i + 4u));
            vst1q_f32(c->a + i,      vmulq_f32(g0, vld1q_f32(c->b + i)));
            vst1q_f32(c->a + i + 4u, vmulq_f32(g1, vld1q_f32(c->b + i + 4u)));
        }
        for (; i + 4u <= i1; i += 4u) {
            float32x4_t g0 = w21_gelu_tanh_f32x4(vld1q_f32(c->a + i));
            vst1q_f32(c->a + i, vmulq_f32(g0, vld1q_f32(c->b + i)));
        }
#endif
        for (; i < i1; i++) c->a[i] = w21_gelu_tanh(c->a[i]) * c->b[i];
    }
}

static void run_w21_gelu_tanh(TriPiExecutor *exec, float *buf, const float *mul_opt, size_t n) {
    W21GeluCtx ctx = { buf, mul_opt, n };
    if (exec && n >= 4096u) tripi_executor_dispatch(exec, w21_gelu_task, &ctx);
    else w21_gelu_task(0, 1, &ctx);
}

typedef struct {
    float       *dst;
    const float *src;
    const float *w_opt;
    const float *b_opt;
    const float *scale_opt; /* For AdaLN modulated LayerNorm: (1 + scale) * LN(x) + shift */
    const float *shift_opt;
    int          N;
    int          D;
    float        eps;
} W21NormRowsCtx;

static void w21_norm_rows_task(int tid, int nt, void *arg) {
    const W21NormRowsCtx *c = (const W21NormRowsCtx *)arg;
    const int n0 = (tid * c->N) / nt;
    const int n1 = ((tid + 1) * c->N) / nt;
    const int D = c->D;
    for (int n = n0; n < n1; n++) {
        float *hn = c->dst + (size_t)n * (size_t)D;
        const float *xn = c->src + (size_t)n * (size_t)D;
        w21_layernorm_f32(hn, xn, c->w_opt, c->b_opt, D, c->eps);
        if (c->scale_opt && c->shift_opt) {
            int d = 0;
#if WAN21_HAS_NEON
            const float32x4_t one = vdupq_n_f32(1.0f);
            for (; d + 4 <= D; d += 4) {
                float32x4_t sc = vaddq_f32(one, vld1q_f32(c->scale_opt + d));
                float32x4_t sh = vld1q_f32(c->shift_opt + d);
                vst1q_f32(hn + d, vfmaq_f32(sh, vld1q_f32(hn + d), sc));
            }
#endif
            for (; d < D; d++) hn[d] = hn[d] * (1.0f + c->scale_opt[d]) + c->shift_opt[d];
        }
    }
}

static void run_w21_layernorm_rows(TriPiExecutor *exec, float *dst, const float *src,
                                   const float *w_opt, const float *b_opt,
                                   const float *scale_opt, const float *shift_opt,
                                   int N, int D, float eps) {
    W21NormRowsCtx ctx = { dst, src, w_opt, b_opt, scale_opt, shift_opt, N, D, eps };
    if (exec && N >= 16) tripi_executor_dispatch(exec, w21_norm_rows_task, &ctx);
    else w21_norm_rows_task(0, 1, &ctx);
}

typedef struct {
    float       *dst;
    const float *src;
    const float *w;
    int          N;
    int          D;
    float        eps;
} W21RmsRowsCtx;

static void w21_rms_rows_task(int tid, int nt, void *arg) {
    const W21RmsRowsCtx *c = (const W21RmsRowsCtx *)arg;
    const int n0 = (tid * c->N) / nt;
    const int n1 = ((tid + 1) * c->N) / nt;
    for (int n = n0; n < n1; n++) {
        tripi_rmsnorm_f32(c->dst + (size_t)n * (size_t)c->D,
                          c->src + (size_t)n * (size_t)c->D,
                          c->w, (size_t)c->D, c->eps);
    }
}

static void run_w21_rmsnorm_rows(TriPiExecutor *exec, float *dst, const float *src,
                                 const float *w, int N, int D, float eps) {
    W21RmsRowsCtx ctx = { dst, src, w, N, D, eps };
    if (exec && N >= 16) tripi_executor_dispatch(exec, w21_rms_rows_task, &ctx);
    else w21_rms_rows_task(0, 1, &ctx);
}

typedef struct {
    float       *x;
    const float *h;
    const float *gate_opt; /* NULL for x += h; non-NULL for x[n,d] += h[n,d] * gate[d] */
    int          N;
    int          D;
} W21ResAddCtx;

static void w21_res_add_task(int tid, int nt, void *arg) {
    const W21ResAddCtx *c = (const W21ResAddCtx *)arg;
    if (!c->gate_opt) {
        size_t tot = (size_t)c->N * (size_t)c->D;
        size_t i0 = (tot * (size_t)tid) / (size_t)nt;
        size_t i1 = (tot * (size_t)(tid + 1)) / (size_t)nt;
        size_t i = i0;
#if WAN21_HAS_NEON
        for (; i + 8u <= i1; i += 8u) {
            vst1q_f32(c->x + i,      vaddq_f32(vld1q_f32(c->x + i),      vld1q_f32(c->h + i)));
            vst1q_f32(c->x + i + 4u, vaddq_f32(vld1q_f32(c->x + i + 4u), vld1q_f32(c->h + i + 4u)));
        }
        for (; i + 4u <= i1; i += 4u) {
            vst1q_f32(c->x + i, vaddq_f32(vld1q_f32(c->x + i), vld1q_f32(c->h + i)));
        }
#endif
        for (; i < i1; i++) c->x[i] += c->h[i];
    } else {
        const int n0 = (tid * c->N) / nt;
        const int n1 = ((tid + 1) * c->N) / nt;
        const int D = c->D;
        for (int n = n0; n < n1; n++) {
            float *xn = c->x + (size_t)n * (size_t)D;
            const float *hn = c->h + (size_t)n * (size_t)D;
            int d = 0;
#if WAN21_HAS_NEON
            for (; d + 4 <= D; d += 4) {
                vst1q_f32(xn + d, vfmaq_f32(vld1q_f32(xn + d), vld1q_f32(hn + d), vld1q_f32(c->gate_opt + d)));
            }
#endif
            for (; d < D; d++) xn[d] += hn[d] * c->gate_opt[d];
        }
    }
}

static void run_w21_res_add(TriPiExecutor *exec, float *x, const float *h,
                            const float *gate_opt, int N, int D) {
    W21ResAddCtx ctx = { x, h, gate_opt, N, D };
    if (exec && (size_t)N * (size_t)D >= 16384u) tripi_executor_dispatch(exec, w21_res_add_task, &ctx);
    else w21_res_add_task(0, 1, &ctx);
}

typedef struct {
    float       *q;
    float       *k;
    const float *norm_q;
    const float *norm_k;
    const float *rope_cos;
    const float *rope_sin;
    int          B;
    int          N; /* Tokens per branch (rope repeats per branch) */
    int          D;
    int          nh;
    int          hd;
    float        eps;
} W21QkRopeCtx;

static void w21_qk_rope_task(int tid, int nt, void *arg) {
    const W21QkRopeCtx *c = (const W21QkRopeCtx *)arg;
    const int tot = c->B * c->N;
    const int t0 = (tid * tot) / nt;
    const int t1 = ((tid + 1) * tot) / nt;
    const int half_hd = c->hd / 2;
    for (int t = t0; t < t1; t++) {
        int pos = t % c->N;
        float *qt = c->q + (size_t)t * (size_t)c->D;
        float *kt = c->k + (size_t)t * (size_t)c->D;
        tripi_rmsnorm_f32_inplace(qt, c->norm_q, (size_t)c->D, c->eps);
        tripi_rmsnorm_f32_inplace(kt, c->norm_k, (size_t)c->D, c->eps);
        const float *rc = c->rope_cos + (size_t)pos * (size_t)half_hd;
        const float *rs = c->rope_sin + (size_t)pos * (size_t)half_hd;
        tripi_rope_f32(qt, (size_t)c->nh, (size_t)c->hd, (size_t)c->hd, rc, rs, TRIPI_ROPE_INTERLEAVED);
        tripi_rope_f32(kt, (size_t)c->nh, (size_t)c->hd, (size_t)c->hd, rc, rs, TRIPI_ROPE_INTERLEAVED);
    }
}

/* Discover sorted SafeTensors shards in a file or directory (honoring *.index.json). */
typedef struct {
    char **paths;
    int    count;
} WanShardList;

static void shard_list_free(WanShardList *sl) {
    if (!sl) return;
    for (int i = 0; i < sl->count; i++) free(sl->paths[i]);
    free(sl->paths);
    memset(sl, 0, sizeof(*sl));
}

static int cmp_cstr(const void *a, const void *b) {
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static bool shard_list_add_unique(WanShardList *sl, const char *full) {
    for (int i = 0; i < sl->count; i++) {
        if (strcmp(sl->paths[i], full) == 0) return true;
    }
    char **np = (char **)realloc(sl->paths, (size_t)(sl->count + 1) * sizeof(char *));
    if (!np) return false;
    sl->paths = np;
    sl->paths[sl->count] = strdup(full);
    if (!sl->paths[sl->count]) return false;
    sl->count++;
    return true;
}

static int shard_list_discover(const char *path, WanShardList *out, char *err, size_t err_cap) {
    memset(out, 0, sizeof(*out));
    if (!path || !path[0]) {
        w21_set_err(err, err_cap, "empty safetensors path");
        return -1;
    }
    if (w21_file_exists(path)) {
        if (!shard_list_add_unique(out, path)) {
            w21_set_err(err, err_cap, "OOM");
            return -1;
        }
        return 0;
    }
    if (!w21_dir_exists(path)) {
        w21_set_err(err, err_cap, "safetensors path not found: %s", path);
        return -1;
    }

    /* Check index JSON files first so shard set matches HuggingFace index cleanly */
    static const char *INDEX_NAMES[2] = {
        "model.safetensors.index.json",
        "diffusion_pytorch_model.safetensors.index.json"
    };
    for (int k = 0; k < 2; k++) {
        char idx_path[1024];
        snprintf(idx_path, sizeof(idx_path), "%s/%s", path, INDEX_NAMES[k]);
        if (!w21_file_exists(idx_path)) continue;
        TriPiJson *root = tripi_json_parse_file(idx_path);
        if (root && root->type == TRIPI_JSON_OBJECT) {
            const TriPiJson *wm = tripi_json_get(root, "weight_map");
            if (wm && wm->type == TRIPI_JSON_OBJECT) {
                for (size_t i = 0u; i < wm->v.obj.len; i++) {
                    const TriPiJson *v = wm->v.obj.vals[i];
                    if (v && v->type == TRIPI_JSON_STRING && v->v.str.len > 0u) {
                        /* Guard against path traversal in index filenames */
                        if (strchr(v->v.str.s, '/') != NULL || strstr(v->v.str.s, "..") != NULL) {
                            tripi_json_free(root);
                            shard_list_free(out);
                            w21_set_err(err, err_cap, "unsafe shard filename in index: %s", v->v.str.s);
                            return -1;
                        }
                        char full[1024];
                        snprintf(full, sizeof(full), "%s/%s", path, v->v.str.s);
                        if (!shard_list_add_unique(out, full)) {
                            tripi_json_free(root);
                            shard_list_free(out);
                            w21_set_err(err, err_cap, "OOM listing shards");
                            return -1;
                        }
                    }
                }
            }
        }
        tripi_json_free(root);
        if (out->count > 0) {
            qsort(out->paths, (size_t)out->count, sizeof(char *), cmp_cstr);
            return 0;
        }
    }

    /* Fallback: scan directory for *.safetensors */
    DIR *dp = opendir(path);
    if (!dp) {
        w21_set_err(err, err_cap, "cannot open directory %s", path);
        return -1;
    }
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        size_t l = strlen(de->d_name);
        if (l > 12u && strcmp(de->d_name + l - 12u, ".safetensors") == 0) {
            char full[1024];
            snprintf(full, sizeof(full), "%s/%s", path, de->d_name);
            if (!shard_list_add_unique(out, full)) {
                closedir(dp);
                shard_list_free(out);
                w21_set_err(err, err_cap, "OOM listing directory");
                return -1;
            }
        }
    }
    closedir(dp);
    if (out->count == 0) {
        w21_set_err(err, err_cap, "no .safetensors shards found in %s", path);
        return -1;
    }
    qsort(out->paths, (size_t)out->count, sizeof(char *), cmp_cstr);
    return 0;
}

/* ============================================================================
 * Shared BF16 Linear Matrix & TriPiExecutor Parallel MatMul (BFMMLA / NEON / Scalar)
 * ============================================================================ */

typedef struct {
    int       out_dim; /* N */
    int       in_dim;  /* K */
    int       k_pad;   /* (K + 3) & ~3 */
    uint16_t *w_bf16;  /* [N, k_pad] BF16 (borrowed from mmap when w_borrowed) */
    float    *b_f32;   /* Optional [N] bias */
    bool      w_borrowed;
} WanBf16Linear;

static void bf16_linear_free(WanBf16Linear *lin) {
    if (!lin) return;
    if (!lin->w_borrowed) free(lin->w_bf16);
    free(lin->b_f32);
    memset(lin, 0, sizeof(*lin));
}

typedef struct {
    const TriPiStTensor *t;
    uint16_t            *wb;
    int                  exp_out;
    int                  exp_in;
    int                  k_pad;
    const TriPiExecutor *exec;
} W21LoadWTaskCtx;

static void w21_load_w_task(int tid, int nt, void *arg) {
    const W21LoadWTaskCtx *c = (const W21LoadWTaskCtx *)arg;
    int r0 = 0, r1 = 0;
    if (c->exec) tripi_executor_split_range(c->exec, tid, nt, c->exp_out, 1, &r0, &r1);
    else { r0 = (tid * c->exp_out) / nt; r1 = ((tid + 1) * c->exp_out) / nt; }
    if (r0 >= r1) return;
    const TriPiStTensor *t = c->t;
    const int exp_in = c->exp_in;
    const int k_pad  = c->k_pad;

    if (t->dtype == TRIPI_ST_BF16) {
        if (k_pad == exp_in) {
            memcpy(c->wb + (size_t)r0 * (size_t)k_pad,
                   t->ptr + (size_t)r0 * (size_t)exp_in * 2u,
                   (size_t)(r1 - r0) * (size_t)exp_in * 2u);
        } else {
            for (int r = r0; r < r1; r++) {
                uint16_t *drow = c->wb + (size_t)r * (size_t)k_pad;
                memcpy(drow, t->ptr + (size_t)r * (size_t)exp_in * 2u, (size_t)exp_in * 2u);
                for (int k = exp_in; k < k_pad; k++) drow[k] = 0u;
            }
        }
    } else if (t->dtype == TRIPI_ST_F32) {
        for (int r = r0; r < r1; r++) {
            const uint8_t *srow = t->ptr + (size_t)r * (size_t)exp_in * 4u;
            uint16_t      *drow = c->wb + (size_t)r * (size_t)k_pad;
            int k = 0;
#if WAN21_HAS_BFMMLA
            for (; k + 8 <= exp_in; k += 8) {
                float32x4_t f0 = vld1q_f32((const float *)(srow + (size_t)k * 4u));
                float32x4_t f1 = vld1q_f32((const float *)(srow + (size_t)(k + 4) * 4u));
                bfloat16x8_t b8 = vcombine_bf16(vcvt_bf16_f32(f0), vcvt_bf16_f32(f1));
                vst1q_bf16((bfloat16_t *)(drow + k), b8);
            }
#endif
            for (; k < exp_in; k++) {
                float fv = 0.0f;
                memcpy(&fv, srow + (size_t)k * 4u, 4u);
                drow[k] = w21_f32_to_bf16(fv);
            }
            for (; k < k_pad; k++) drow[k] = 0u;
        }
    } else {
        for (int r = r0; r < r1; r++) {
            uint16_t *drow = c->wb + (size_t)r * (size_t)k_pad;
            for (int k = 0; k < exp_in; k++) {
                drow[k] = w21_f32_to_bf16(w21_st_elem_f32(t, (size_t)r * (size_t)exp_in + (size_t)k));
            }
            for (int k = exp_in; k < k_pad; k++) drow[k] = 0u;
        }
    }
}

static int bf16_linear_load_w(TriPiExecutor *exec, WanBf16Linear *lin, const TriPiStTensor *t,
                              int exp_out, int exp_in, bool allow_borrow, bool *borrowed_out,
                              uint64_t *bytes_acc, char *err, size_t err_cap) {
    if (!t || t->ndims < 2) {
        w21_set_err(err, err_cap, "invalid weight tensor for BF16 linear");
        return -1;
    }
    uint64_t rows = t->dims[0];
    uint64_t cols = 1u;
    for (int d = 1; d < t->ndims; d++) cols *= t->dims[d];
    if ((int)rows != exp_out || (int)cols != exp_in) {
        w21_set_err(err, err_cap, "weight %s shape mismatch: got [%llu,%llu] expected [%d,%d]",
                    t->name, (unsigned long long)rows, (unsigned long long)cols, exp_out, exp_in);
        return -1;
    }
    int k_pad = (exp_in + 3) & ~3;
    size_t n_u16 = (size_t)exp_out * (size_t)k_pad;
    size_t req_bytes = (size_t)exp_out * (size_t)exp_in * sizeof(uint16_t);

    /* Zero-copy borrow directly from retained SafeTensors mmap when already BF16 & 4-aligned K */
    if (allow_borrow && t->dtype == TRIPI_ST_BF16 && k_pad == exp_in &&
        t->ptr != NULL && ((uintptr_t)t->ptr & 1u) == 0u && t->nbytes >= req_bytes) {
        if (!lin->w_borrowed) free(lin->w_bf16);
        lin->out_dim    = exp_out;
        lin->in_dim     = exp_in;
        lin->k_pad      = k_pad;
        lin->w_bf16     = (uint16_t *)(uintptr_t)t->ptr;
        lin->w_borrowed = true;
        if (borrowed_out) *borrowed_out = true;
        if (bytes_acc) *bytes_acc += (uint64_t)n_u16 * sizeof(uint16_t);
        return 0;
    }

    /* Uninitialized alloc avoids multi-GB single-threaded memset before full overwrite;
     * parallel copy/conversion also distributes Linux first-touch page faults across workers. */
    uint16_t *wb = (uint16_t *)w21_alloc64_uninit(n_u16 * sizeof(uint16_t));
    if (!wb) {
        w21_set_err(err, err_cap, "OOM allocating BF16 weight %s", t->name);
        return -1;
    }

    W21LoadWTaskCtx lctx = { t, wb, exp_out, exp_in, k_pad, exec };
    if (exec && n_u16 >= 65536u && exp_out >= 32) {
        tripi_executor_dispatch(exec, w21_load_w_task, &lctx);
    } else {
        w21_load_w_task(0, 1, &lctx);
    }

    if (!lin->w_borrowed) free(lin->w_bf16);
    lin->out_dim    = exp_out;
    lin->in_dim     = exp_in;
    lin->k_pad      = k_pad;
    lin->w_bf16     = wb;
    lin->w_borrowed = false;
    if (bytes_acc) *bytes_acc += (uint64_t)n_u16 * sizeof(uint16_t);
    return 0;
}

static int bf16_linear_load_b(WanBf16Linear *lin, const TriPiStTensor *t,
                              int exp_out, uint64_t *bytes_acc,
                              char *err, size_t err_cap) {
    if (!t || (int)t->n_elems != exp_out) {
        w21_set_err(err, err_cap, "bias %s length mismatch (expected %d)",
                    t ? t->name : "(null)", exp_out);
        return -1;
    }
    float *bf = (float *)w21_alloc64((size_t)exp_out * sizeof(float));
    if (!bf) {
        w21_set_err(err, err_cap, "OOM allocating bias %s", t->name);
        return -1;
    }
    for (int i = 0; i < exp_out; i++) bf[i] = w21_st_elem_f32(t, (size_t)i);
    free(lin->b_f32);
    lin->b_f32 = bf;
    if (bytes_acc) *bytes_acc += (uint64_t)exp_out * sizeof(float);
    return 0;
}

static float *load_vec_f32(const TriPiStTensor *t, int exp_len, uint64_t *bytes_acc,
                           char *err, size_t err_cap) {
    if (!t || (int)t->n_elems != exp_len) {
        w21_set_err(err, err_cap, "vector %s length mismatch (expected %d)",
                    t ? t->name : "(null)", exp_len);
        return NULL;
    }
    float *v = (float *)w21_alloc64((size_t)exp_len * sizeof(float));
    if (!v) {
        w21_set_err(err, err_cap, "OOM allocating vector %s", t->name);
        return NULL;
    }
    for (int i = 0; i < exp_len; i++) v[i] = w21_st_elem_f32(t, (size_t)i);
    if (bytes_acc) *bytes_acc += (uint64_t)exp_len * sizeof(float);
    return v;
}

#if WAN21_HAS_BFMMLA
/* Register-clean 8x8 BFMMLA microkernel (16 float32x4_t accumulators, 0 Q-register spills on GCC 16,
 * 2x fewer X loads than 4x8, direct NEON deinterleave stores without stack bounce). */
static __attribute__((noinline)) void w21_bfmmla_8rows_m8_kslice(
    const bfloat16_t * restrict wb, int k_pad,
    const bfloat16_t * restrict x_pairs, int nk4_total,
    int k4_start, int k4_end, int mpairs,
    float * restrict o0, float * restrict o1, float * restrict o2, float * restrict o3,
    float * restrict o4, float * restrict o5, float * restrict o6, float * restrict o7,
    int accum
) {
    const bfloat16_t *w0 = wb + (size_t)0 * (size_t)k_pad;
    const bfloat16_t *w1 = wb + (size_t)1 * (size_t)k_pad;
    const bfloat16_t *w2 = wb + (size_t)2 * (size_t)k_pad;
    const bfloat16_t *w3 = wb + (size_t)3 * (size_t)k_pad;
    const bfloat16_t *w4 = wb + (size_t)4 * (size_t)k_pad;
    const bfloat16_t *w5 = wb + (size_t)5 * (size_t)k_pad;
    const bfloat16_t *w6 = wb + (size_t)6 * (size_t)k_pad;
    const bfloat16_t *w7 = wb + (size_t)7 * (size_t)k_pad;

    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
    float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
    float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
    float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);

    const bfloat16_t *xp0 = x_pairs;
    const bfloat16_t *xp1 = (mpairs >= 2) ? (x_pairs + (size_t)1 * (size_t)nk4_total * 8u) : xp0;
    const bfloat16_t *xp2 = (mpairs >= 3) ? (x_pairs + (size_t)2 * (size_t)nk4_total * 8u) : xp0;
    const bfloat16_t *xp3 = (mpairs >= 4) ? (x_pairs + (size_t)3 * (size_t)nk4_total * 8u) : xp0;

    int g = k4_start;
    if (mpairs == 4) {
        for (; g + 2 <= k4_end; g += 2) {
            size_t xo = (size_t)g * 8u;
            size_t wo = (size_t)g * 4u;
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
        for (; g < k4_end; g++) {
            size_t xo = (size_t)g * 8u;
            size_t wo = (size_t)g * 4u;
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
        for (; g < k4_end; g++) {
            size_t xo = (size_t)g * 8u;
            size_t wo = (size_t)g * 4u;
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

    #define W21_STORE_PAIR(OA, OB, A0, A1, A2, A3) do { \
        float32x4_t _r0l = vcombine_f32(vget_low_f32(A0),  vget_low_f32(A1)); \
        float32x4_t _r1l = vcombine_f32(vget_high_f32(A0), vget_high_f32(A1)); \
        float32x4_t _r0h = vcombine_f32(vget_low_f32(A2),  vget_low_f32(A3)); \
        float32x4_t _r1h = vcombine_f32(vget_high_f32(A2), vget_high_f32(A3)); \
        if (accum) { \
            vst1q_f32((OA),     vaddq_f32(vld1q_f32((OA)),     _r0l)); \
            vst1q_f32((OB),     vaddq_f32(vld1q_f32((OB)),     _r1l)); \
            if (mpairs >= 3) { \
                vst1q_f32((OA) + 4, vaddq_f32(vld1q_f32((OA) + 4), _r0h)); \
                vst1q_f32((OB) + 4, vaddq_f32(vld1q_f32((OB) + 4), _r1h)); \
            } \
        } else { \
            vst1q_f32((OA),     _r0l); \
            vst1q_f32((OB),     _r1l); \
            if (mpairs >= 3) { \
                vst1q_f32((OA) + 4, _r0h); \
                vst1q_f32((OB) + 4, _r1h); \
            } \
        } \
    } while (0)

    W21_STORE_PAIR(o0, o1, c00, c01, c02, c03);
    W21_STORE_PAIR(o2, o3, c10, c11, c12, c13);
    W21_STORE_PAIR(o4, o5, c20, c21, c22, c23);
    W21_STORE_PAIR(o6, o7, c30, c31, c32, c33);
    #undef W21_STORE_PAIR
}

/* K-sliced BFMMLA 4x8 microkernel for tail rows (1..7 remaining) */
static __attribute__((noinline)) void w21_bfmmla_4rows_m8_kslice(
    const bfloat16_t * restrict w0, const bfloat16_t * restrict w1,
    const bfloat16_t * restrict w2, const bfloat16_t * restrict w3,
    const bfloat16_t * restrict x_pairs, int nk4_total,
    int k4_start, int k4_end, int mpairs,
    float out0[8], float out1[8], float out2[8], float out3[8],
    int accum
) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f), b2 = vdupq_n_f32(0.0f), b3 = vdupq_n_f32(0.0f);
    const bfloat16_t *xp0 = x_pairs;
    const bfloat16_t *xp1 = (mpairs >= 2) ? (x_pairs + (size_t)1 * (size_t)nk4_total * 8u) : xp0;
    const bfloat16_t *xp2 = (mpairs >= 3) ? (x_pairs + (size_t)2 * (size_t)nk4_total * 8u) : xp0;
    const bfloat16_t *xp3 = (mpairs >= 4) ? (x_pairs + (size_t)3 * (size_t)nk4_total * 8u) : xp0;
    int g = k4_start;
    for (; g + 2 <= k4_end; g += 2) {
        bfloat16x8_t rw0 = vld1q_bf16(w0 + (size_t)g * 4u), rw1 = vld1q_bf16(w1 + (size_t)g * 4u);
        bfloat16x8_t rw2 = vld1q_bf16(w2 + (size_t)g * 4u), rw3 = vld1q_bf16(w3 + (size_t)g * 4u);
        bfloat16x8_t alo0 = vcombine_bf16(vget_low_bf16(rw0),  vget_low_bf16(rw1));
        bfloat16x8_t ahi0 = vcombine_bf16(vget_high_bf16(rw0), vget_high_bf16(rw1));
        bfloat16x8_t alo1 = vcombine_bf16(vget_low_bf16(rw2),  vget_low_bf16(rw3));
        bfloat16x8_t ahi1 = vcombine_bf16(vget_high_bf16(rw2), vget_high_bf16(rw3));
        bfloat16x8_t x0l = vld1q_bf16(xp0 + (size_t)g * 8u), x0h = vld1q_bf16(xp0 + (size_t)(g + 1) * 8u);
        a0 = vbfmmlaq_f32(a0, alo0, x0l); a0 = vbfmmlaq_f32(a0, ahi0, x0h);
        b0 = vbfmmlaq_f32(b0, alo1, x0l); b0 = vbfmmlaq_f32(b0, ahi1, x0h);
        if (mpairs >= 2) {
            bfloat16x8_t x1l = vld1q_bf16(xp1 + (size_t)g * 8u), x1h = vld1q_bf16(xp1 + (size_t)(g + 1) * 8u);
            a1 = vbfmmlaq_f32(a1, alo0, x1l); a1 = vbfmmlaq_f32(a1, ahi0, x1h);
            b1 = vbfmmlaq_f32(b1, alo1, x1l); b1 = vbfmmlaq_f32(b1, ahi1, x1h);
        }
        if (mpairs >= 3) {
            bfloat16x8_t x2l = vld1q_bf16(xp2 + (size_t)g * 8u), x2h = vld1q_bf16(xp2 + (size_t)(g + 1) * 8u);
            a2 = vbfmmlaq_f32(a2, alo0, x2l); a2 = vbfmmlaq_f32(a2, ahi0, x2h);
            b2 = vbfmmlaq_f32(b2, alo1, x2l); b2 = vbfmmlaq_f32(b2, ahi1, x2h);
        }
        if (mpairs >= 4) {
            bfloat16x8_t x3l = vld1q_bf16(xp3 + (size_t)g * 8u), x3h = vld1q_bf16(xp3 + (size_t)(g + 1) * 8u);
            a3 = vbfmmlaq_f32(a3, alo0, x3l); a3 = vbfmmlaq_f32(a3, ahi0, x3h);
            b3 = vbfmmlaq_f32(b3, alo1, x3l); b3 = vbfmmlaq_f32(b3, ahi1, x3h);
        }
    }
    for (; g < k4_end; g++) {
        bfloat16x8_t aa = vcombine_bf16(vld1_bf16(w0 + (size_t)g * 4u), vld1_bf16(w1 + (size_t)g * 4u));
        bfloat16x8_t bb = vcombine_bf16(vld1_bf16(w2 + (size_t)g * 4u), vld1_bf16(w3 + (size_t)g * 4u));
        bfloat16x8_t x0 = vld1q_bf16(xp0 + (size_t)g * 8u);
        a0 = vbfmmlaq_f32(a0, aa, x0); b0 = vbfmmlaq_f32(b0, bb, x0);
        if (mpairs >= 2) { bfloat16x8_t x1 = vld1q_bf16(xp1 + (size_t)g * 8u); a1 = vbfmmlaq_f32(a1, aa, x1); b1 = vbfmmlaq_f32(b1, bb, x1); }
        if (mpairs >= 3) { bfloat16x8_t x2 = vld1q_bf16(xp2 + (size_t)g * 8u); a2 = vbfmmlaq_f32(a2, aa, x2); b2 = vbfmmlaq_f32(b2, bb, x2); }
        if (mpairs >= 4) { bfloat16x8_t x3 = vld1q_bf16(xp3 + (size_t)g * 8u); a3 = vbfmmlaq_f32(a3, aa, x3); b3 = vbfmmlaq_f32(b3, bb, x3); }
    }
    float t[4];
    if (!accum) {
        vst1q_f32(t, a0); out0[0] = t[0]; out0[1] = t[1]; out1[0] = t[2]; out1[1] = t[3];
        vst1q_f32(t, b0); out2[0] = t[0]; out2[1] = t[1]; out3[0] = t[2]; out3[1] = t[3];
        if (mpairs >= 2) {
            vst1q_f32(t, a1); out0[2] = t[0]; out0[3] = t[1]; out1[2] = t[2]; out1[3] = t[3];
            vst1q_f32(t, b1); out2[2] = t[0]; out2[3] = t[1]; out3[2] = t[2]; out3[3] = t[3];
        }
        if (mpairs >= 3) {
            vst1q_f32(t, a2); out0[4] = t[0]; out0[5] = t[1]; out1[4] = t[2]; out1[5] = t[3];
            vst1q_f32(t, b2); out2[4] = t[0]; out2[5] = t[1]; out3[4] = t[2]; out3[5] = t[3];
        }
        if (mpairs >= 4) {
            vst1q_f32(t, a3); out0[6] = t[0]; out0[7] = t[1]; out1[6] = t[2]; out1[7] = t[3];
            vst1q_f32(t, b3); out2[6] = t[0]; out2[7] = t[1]; out3[6] = t[2]; out3[7] = t[3];
        }
    } else {
        vst1q_f32(t, a0); out0[0] += t[0]; out0[1] += t[1]; out1[0] += t[2]; out1[1] += t[3];
        vst1q_f32(t, b0); out2[0] += t[0]; out2[1] += t[1]; out3[0] += t[2]; out3[1] += t[3];
        if (mpairs >= 2) {
            vst1q_f32(t, a1); out0[2] += t[0]; out0[3] += t[1]; out1[2] += t[2]; out1[3] += t[3];
            vst1q_f32(t, b1); out2[2] += t[0]; out2[3] += t[1]; out3[2] += t[2]; out3[3] += t[3];
        }
        if (mpairs >= 3) {
            vst1q_f32(t, a2); out0[4] += t[0]; out0[5] += t[1]; out1[4] += t[2]; out1[5] += t[3];
            vst1q_f32(t, b2); out2[4] += t[0]; out2[5] += t[1]; out3[4] += t[2]; out3[5] += t[3];
        }
        if (mpairs >= 4) {
            vst1q_f32(t, a3); out0[6] += t[0]; out0[7] += t[1]; out1[6] += t[2]; out1[7] += t[3];
            vst1q_f32(t, b3); out2[6] += t[0]; out2[7] += t[1]; out3[6] += t[2]; out3[7] += t[3];
        }
    }
}

typedef struct {
    const float         *X;
    bfloat16_t          *xp;
    int                  M;
    int                  K;
    int                  k_pad;
    int                  n_blks;
    const TriPiExecutor *exec;
} W21PackXCtx;

static void w21_pack_x_task(int tid, int nt, void *arg) {
    const W21PackXCtx *c = (const W21PackXCtx *)arg;
    const int nk4 = c->k_pad / 4;
    const size_t blk_stride = (size_t)4u * (size_t)nk4 * 8u;
    int b0 = 0, b1 = 0;
    if (c->exec) tripi_executor_split_range(c->exec, tid, nt, c->n_blks, 1, &b0, &b1);
    else { b0 = (tid * c->n_blks) / nt; b1 = ((tid + 1) * c->n_blks) / nt; }
    const int K = c->K;
    const int full_g = K / 4;
    const float z4[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (int bi = b0; bi < b1; bi++) {
        int m0 = bi * 8;
        int mc = (c->M - m0 < 8) ? (c->M - m0) : 8;
        int mpairs = (mc + 1) / 2;
        bfloat16_t *blk_dst = c->xp + (size_t)bi * blk_stride;
        for (int p = 0; p < mpairs; p++) {
            int ma = m0 + 2 * p;
            int mb = ma + 1;
            const float *xa = c->X + (size_t)ma * (size_t)K;
            const float *xb = (mb < c->M) ? (c->X + (size_t)mb * (size_t)K) : NULL;
            bfloat16_t *pdst = blk_dst + (size_t)p * (size_t)nk4 * 8u;
            /* Full-width NEON loads (replaces scalar fa[4]/fb[4] copy loop!) */
            for (int g = 0; g < full_g; g++) {
                float32x4_t va = vld1q_f32(xa + g * 4);
                float32x4_t vb = xb ? vld1q_f32(xb + g * 4) : vld1q_f32(z4);
                vst1q_bf16(pdst + (size_t)g * 8u, vcombine_bf16(vcvt_bf16_f32(va), vcvt_bf16_f32(vb)));
            }
            if (full_g < nk4) {
                int k0 = full_g * 4;
                float fa[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                float fb[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                for (int r = 0; r < 4 && k0 + r < K; r++) {
                    fa[r] = xa[k0 + r];
                    if (xb) fb[r] = xb[k0 + r];
                }
                vst1q_bf16(pdst + (size_t)full_g * 8u,
                           vcombine_bf16(vcvt_bf16_f32(vld1q_f32(fa)), vcvt_bf16_f32(vld1q_f32(fb))));
            }
        }
    }
}

static size_t w21_x_pack_bytes(int M, int K) {
    int nk4 = ((K + 3) & ~3) / 4;
    int n_blks = (M + 7) / 8;
    return (size_t)n_blks * 4u * (size_t)nk4 * 8u * sizeof(bfloat16_t);
}

static void w21_pack_x_bf16(TriPiExecutor *exec, const float *X, int M, int K,
                            int k_pad, bfloat16_t *xp) {
    int n_blks = (M + 7) / 8;
    W21PackXCtx pctx = { X, xp, M, K, k_pad, n_blks, exec };
    if (exec && n_blks >= 2 && (size_t)M * (size_t)K >= 32768u) {
        tripi_executor_dispatch(exec, w21_pack_x_task, &pctx);
    } else {
        w21_pack_x_task(0, 1, &pctx);
    }
}
#endif

typedef struct {
    const WanBf16Linear *lin;
    const float         *X;       /* [M, K] */
    float               *Y;       /* [M, y_stride] */
    int                  M;
    int                  y_stride;
    const TriPiExecutor *exec;
#if WAN21_HAS_BFMMLA
    const bfloat16_t    *x_packed; /* [n_blks, 4, nk4, 8] */
    int                  n_blks;
#endif
} WanMatmulCtx;

static void wan_bf16_matmul_task(int tid, int nt, void *arg) {
    const WanMatmulCtx *c = (const WanMatmulCtx *)arg;
    const WanBf16Linear *lin = c->lin;
    const int N = lin->out_dim;
    const int k_pad = lin->k_pad;
    const int M = c->M;
    const int ys = c->y_stride;
    int n0 = 0, n1 = 0;
    if (c->exec) tripi_executor_split_range(c->exec, tid, nt, N, 8, &n0, &n1);
    else { n0 = (tid * N) / nt; n1 = ((tid + 1) * N) / nt; }
    if (n0 >= n1) return;

#if WAN21_HAS_BFMMLA
    const int nk4 = k_pad / 4;
    const size_t blk_stride = (size_t)4u * (size_t)nk4 * 8u;
    const bfloat16_t *wb = (const bfloat16_t *)lin->w_bf16;

    if (k_pad > 2048 && M > 8) {
        /* 3-level L1D/L2-blocked 8x8 BFMMLA for large K & multi-block M (DiT FF-down K=8960, UMT5 K=4096/10240):
         * MC_OUTER_BLKS=80 (<=640 tokens -> y_col[8][640] = 20 KiB in L1D) + KC=1024 (8x1024 W = 16 KiB in L1D):
         * W is read ONCE from DRAM, stays 100% L1D-hot across all M blocks, and Y is written ONCE! */
        const int MC_OUTER_BLKS = 80;
        const int KC_K4         = 256; /* 1024 BF16 elements */
        float y_col[8][640];

        for (int bi0 = 0; bi0 < c->n_blks; bi0 += MC_OUTER_BLKS) {
            int bi_end = (bi0 + MC_OUTER_BLKS < c->n_blks) ? (bi0 + MC_OUTER_BLKS) : c->n_blks;
            int nb_local = bi_end - bi0;
            int oc = n0;
            for (; oc + 8 <= n1; oc += 8) {
                const bfloat16_t *wbase = wb + (size_t)oc * (size_t)k_pad;
                for (int k4_0 = 0; k4_0 < nk4; k4_0 += KC_K4) {
                    int k4_1 = (k4_0 + KC_K4 < nk4) ? (k4_0 + KC_K4) : nk4;
                    int accum = (k4_0 > 0) ? 1 : 0;
                    for (int lb = 0; lb < nb_local; lb++) {
                        int bi = bi0 + lb;
                        int m0 = bi * 8;
                        int mc = (M - m0 < 8) ? (M - m0) : 8;
                        int mpairs = (mc + 1) / 2;
                        w21_bfmmla_8rows_m8_kslice(
                            wbase, k_pad,
                            c->x_packed + (size_t)bi * blk_stride,
                            nk4, k4_0, k4_1, mpairs,
                            y_col[0] + lb * 8, y_col[1] + lb * 8,
                            y_col[2] + lb * 8, y_col[3] + lb * 8,
                            y_col[4] + lb * 8, y_col[5] + lb * 8,
                            y_col[6] + lb * 8, y_col[7] + lb * 8,
                            accum);
                    }
                }
                float b0 = lin->b_f32 ? lin->b_f32[oc + 0] : 0.0f;
                float b1 = lin->b_f32 ? lin->b_f32[oc + 1] : 0.0f;
                float b2 = lin->b_f32 ? lin->b_f32[oc + 2] : 0.0f;
                float b3 = lin->b_f32 ? lin->b_f32[oc + 3] : 0.0f;
                float b4 = lin->b_f32 ? lin->b_f32[oc + 4] : 0.0f;
                float b5 = lin->b_f32 ? lin->b_f32[oc + 5] : 0.0f;
                float b6 = lin->b_f32 ? lin->b_f32[oc + 6] : 0.0f;
                float b7 = lin->b_f32 ? lin->b_f32[oc + 7] : 0.0f;
                for (int lb = 0; lb < nb_local; lb++) {
                    int m0 = (bi0 + lb) * 8;
                    int mc = (M - m0 < 8) ? (M - m0) : 8;
                    for (int m = 0; m < mc; m++) {
                        int lm = lb * 8 + m;
                        float *ym = c->Y + (size_t)(m0 + m) * (size_t)ys + oc;
                        ym[0] = y_col[0][lm] + b0; ym[1] = y_col[1][lm] + b1;
                        ym[2] = y_col[2][lm] + b2; ym[3] = y_col[3][lm] + b3;
                        ym[4] = y_col[4][lm] + b4; ym[5] = y_col[5][lm] + b5;
                        ym[6] = y_col[6][lm] + b6; ym[7] = y_col[7][lm] + b7;
                    }
                }
            }
            for (; oc + 4 <= n1; oc += 4) {
                const bfloat16_t *w0 = wb + (size_t)(oc + 0) * (size_t)k_pad;
                const bfloat16_t *w1 = wb + (size_t)(oc + 1) * (size_t)k_pad;
                const bfloat16_t *w2 = wb + (size_t)(oc + 2) * (size_t)k_pad;
                const bfloat16_t *w3 = wb + (size_t)(oc + 3) * (size_t)k_pad;
                for (int k4_0 = 0; k4_0 < nk4; k4_0 += KC_K4) {
                    int k4_1 = (k4_0 + KC_K4 < nk4) ? (k4_0 + KC_K4) : nk4;
                    int accum = (k4_0 > 0) ? 1 : 0;
                    for (int lb = 0; lb < nb_local; lb++) {
                        int bi = bi0 + lb;
                        int m0 = bi * 8;
                        int mc = (M - m0 < 8) ? (M - m0) : 8;
                        int mpairs = (mc + 1) / 2;
                        w21_bfmmla_4rows_m8_kslice(
                            w0, w1, w2, w3,
                            c->x_packed + (size_t)bi * blk_stride,
                            nk4, k4_0, k4_1, mpairs,
                            y_col[0] + lb * 8, y_col[1] + lb * 8,
                            y_col[2] + lb * 8, y_col[3] + lb * 8,
                            accum);
                    }
                }
                for (int lb = 0; lb < nb_local; lb++) {
                    int m0 = (bi0 + lb) * 8;
                    int mc = (M - m0 < 8) ? (M - m0) : 8;
                    for (int m = 0; m < mc; m++) {
                        int lm = lb * 8 + m;
                        float *ym = c->Y + (size_t)(m0 + m) * (size_t)ys + oc;
                        for (int r = 0; r < 4; r++) {
                            ym[r] = y_col[r][lm] + (lin->b_f32 ? lin->b_f32[oc + r] : 0.0f);
                        }
                    }
                }
            }
            if (oc < n1) {
                int rem = n1 - oc;
                const bfloat16_t *w0 = wb + (size_t)(oc + 0) * (size_t)k_pad;
                const bfloat16_t *w1 = (rem > 1) ? wb + (size_t)(oc + 1) * (size_t)k_pad : w0;
                const bfloat16_t *w2 = (rem > 2) ? wb + (size_t)(oc + 2) * (size_t)k_pad : w0;
                float dummy[8];
                for (int k4_0 = 0; k4_0 < nk4; k4_0 += KC_K4) {
                    int k4_1 = (k4_0 + KC_K4 < nk4) ? (k4_0 + KC_K4) : nk4;
                    int accum = (k4_0 > 0) ? 1 : 0;
                    for (int lb = 0; lb < nb_local; lb++) {
                        int bi = bi0 + lb;
                        int m0 = bi * 8;
                        int mc = (M - m0 < 8) ? (M - m0) : 8;
                        int mpairs = (mc + 1) / 2;
                        w21_bfmmla_4rows_m8_kslice(
                            w0, w1, w2, w0,
                            c->x_packed + (size_t)bi * blk_stride,
                            nk4, k4_0, k4_1, mpairs,
                            y_col[0] + lb * 8,
                            (rem > 1) ? (y_col[1] + lb * 8) : dummy,
                            (rem > 2) ? (y_col[2] + lb * 8) : dummy,
                            dummy, accum);
                    }
                }
                for (int lb = 0; lb < nb_local; lb++) {
                    int m0 = (bi0 + lb) * 8;
                    int mc = (M - m0 < 8) ? (M - m0) : 8;
                    for (int m = 0; m < mc; m++) {
                        int lm = lb * 8 + m;
                        float *ym = c->Y + (size_t)(m0 + m) * (size_t)ys + oc;
                        for (int r = 0; r < rem; r++) {
                            ym[r] = y_col[r][lm] + (lin->b_f32 ? lin->b_f32[oc + r] : 0.0f);
                        }
                    }
                }
            }
        }
        return;
    }

    /* Single-pass W-outer 8x8 BFMMLA (K <= 2048 or M <= 64):
     * Each 8-row weight slab (<= 32 KiB for K <= 2048) stays L1D-hot across ALL M blocks,
     * reading every weight byte from DRAM exactly ONCE! */
    int oc = n0;
    for (; oc + 8 <= n1; oc += 8) {
        const bfloat16_t *wbase = wb + (size_t)oc * (size_t)k_pad;
        float b0 = lin->b_f32 ? lin->b_f32[oc + 0] : 0.0f;
        float b1 = lin->b_f32 ? lin->b_f32[oc + 1] : 0.0f;
        float b2 = lin->b_f32 ? lin->b_f32[oc + 2] : 0.0f;
        float b3 = lin->b_f32 ? lin->b_f32[oc + 3] : 0.0f;
        float b4 = lin->b_f32 ? lin->b_f32[oc + 4] : 0.0f;
        float b5 = lin->b_f32 ? lin->b_f32[oc + 5] : 0.0f;
        float b6 = lin->b_f32 ? lin->b_f32[oc + 6] : 0.0f;
        float b7 = lin->b_f32 ? lin->b_f32[oc + 7] : 0.0f;

        for (int bi = 0; bi < c->n_blks; bi++) {
            int m0 = bi * 8;
            int mc = (M - m0 < 8) ? (M - m0) : 8;
            int mpairs = (mc + 1) / 2;
            float o0[8], o1[8], o2[8], o3[8], o4[8], o5[8], o6[8], o7[8];
            w21_bfmmla_8rows_m8_kslice(
                wbase, k_pad,
                c->x_packed + (size_t)bi * blk_stride,
                nk4, 0, nk4, mpairs,
                o0, o1, o2, o3, o4, o5, o6, o7, 0);
            for (int m = 0; m < mc; m++) {
                float *ym = c->Y + (size_t)(m0 + m) * (size_t)ys + oc;
                ym[0] = o0[m] + b0; ym[1] = o1[m] + b1;
                ym[2] = o2[m] + b2; ym[3] = o3[m] + b3;
                ym[4] = o4[m] + b4; ym[5] = o5[m] + b5;
                ym[6] = o6[m] + b6; ym[7] = o7[m] + b7;
            }
        }
    }
    for (; oc + 4 <= n1; oc += 4) {
        const bfloat16_t *w0 = wb + (size_t)(oc + 0) * (size_t)k_pad;
        const bfloat16_t *w1 = wb + (size_t)(oc + 1) * (size_t)k_pad;
        const bfloat16_t *w2 = wb + (size_t)(oc + 2) * (size_t)k_pad;
        const bfloat16_t *w3 = wb + (size_t)(oc + 3) * (size_t)k_pad;
        float b0 = lin->b_f32 ? lin->b_f32[oc + 0] : 0.0f;
        float b1 = lin->b_f32 ? lin->b_f32[oc + 1] : 0.0f;
        float b2 = lin->b_f32 ? lin->b_f32[oc + 2] : 0.0f;
        float b3 = lin->b_f32 ? lin->b_f32[oc + 3] : 0.0f;
        for (int bi = 0; bi < c->n_blks; bi++) {
            int m0 = bi * 8;
            int mc = (M - m0 < 8) ? (M - m0) : 8;
            int mpairs = (mc + 1) / 2;
            float o0[8], o1[8], o2[8], o3[8];
            w21_bfmmla_4rows_m8_kslice(
                w0, w1, w2, w3,
                c->x_packed + (size_t)bi * blk_stride,
                nk4, 0, nk4, mpairs, o0, o1, o2, o3, 0);
            for (int m = 0; m < mc; m++) {
                float *ym = c->Y + (size_t)(m0 + m) * (size_t)ys + oc;
                ym[0] = o0[m] + b0; ym[1] = o1[m] + b1;
                ym[2] = o2[m] + b2; ym[3] = o3[m] + b3;
            }
        }
    }
    if (oc < n1) {
        int rem = n1 - oc;
        const bfloat16_t *w0 = wb + (size_t)(oc + 0) * (size_t)k_pad;
        const bfloat16_t *w1 = (rem > 1) ? wb + (size_t)(oc + 1) * (size_t)k_pad : w0;
        const bfloat16_t *w2 = (rem > 2) ? wb + (size_t)(oc + 2) * (size_t)k_pad : w0;
        for (int bi = 0; bi < c->n_blks; bi++) {
            int m0 = bi * 8;
            int mc = (M - m0 < 8) ? (M - m0) : 8;
            int mpairs = (mc + 1) / 2;
            float o0[8], o1[8], o2[8], o3[8];
            w21_bfmmla_4rows_m8_kslice(
                w0, w1, w2, w0,
                c->x_packed + (size_t)bi * blk_stride,
                nk4, 0, nk4, mpairs, o0, o1, o2, o3, 0);
            float *outs[3] = { o0, o1, o2 };
            for (int m = 0; m < mc; m++) {
                float *ym = c->Y + (size_t)(m0 + m) * (size_t)ys + oc;
                for (int r = 0; r < rem; r++) {
                    ym[r] = outs[r][m] + (lin->b_f32 ? lin->b_f32[oc + r] : 0.0f);
                }
            }
        }
    }
#else
    const int K = lin->in_dim;
    int oc = n0;
#if WAN21_HAS_NEON
    for (; oc + 4 <= n1; oc += 4) {
        const uint16_t *w0 = lin->w_bf16 + (size_t)(oc + 0) * (size_t)k_pad;
        const uint16_t *w1 = lin->w_bf16 + (size_t)(oc + 1) * (size_t)k_pad;
        const uint16_t *w2 = lin->w_bf16 + (size_t)(oc + 2) * (size_t)k_pad;
        const uint16_t *w3 = lin->w_bf16 + (size_t)(oc + 3) * (size_t)k_pad;
        float b0 = lin->b_f32 ? lin->b_f32[oc + 0] : 0.0f;
        float b1 = lin->b_f32 ? lin->b_f32[oc + 1] : 0.0f;
        float b2 = lin->b_f32 ? lin->b_f32[oc + 2] : 0.0f;
        float b3 = lin->b_f32 ? lin->b_f32[oc + 3] : 0.0f;
        for (int m = 0; m < M; m++) {
            const float *xrow = c->X + (size_t)m * (size_t)K;
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
            int k = 0;
            for (; k + 4 <= K; k += 4) {
                float32x4_t xv = vld1q_f32(xrow + k);
                a0 = vfmaq_f32(a0, xv, vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(w0 + k), 16)));
                a1 = vfmaq_f32(a1, xv, vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(w1 + k), 16)));
                a2 = vfmaq_f32(a2, xv, vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(w2 + k), 16)));
                a3 = vfmaq_f32(a3, xv, vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(w3 + k), 16)));
            }
            float32x4_t sums = vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3));
            float s[4];
            vst1q_f32(s, sums);
            for (; k < K; k++) {
                float xv = xrow[k];
                s[0] += xv * w21_bf16_to_f32(w0[k]); s[1] += xv * w21_bf16_to_f32(w1[k]);
                s[2] += xv * w21_bf16_to_f32(w2[k]); s[3] += xv * w21_bf16_to_f32(w3[k]);
            }
            float *ym = c->Y + (size_t)m * (size_t)ys + oc;
            ym[0] = s[0] + b0; ym[1] = s[1] + b1; ym[2] = s[2] + b2; ym[3] = s[3] + b3;
        }
    }
#endif
    for (; oc < n1; oc++) {
        const uint16_t *wrow = lin->w_bf16 + (size_t)oc * (size_t)k_pad;
        float bias = lin->b_f32 ? lin->b_f32[oc] : 0.0f;
        for (int m = 0; m < M; m++) {
            const float *xrow = c->X + (size_t)m * (size_t)K;
            float sum = bias;
            for (int k = 0; k < K; k++) sum += xrow[k] * w21_bf16_to_f32(wrow[k]);
            c->Y[(size_t)m * (size_t)ys + (size_t)oc] = sum;
        }
    }
#endif
}

static int run_bf16_linear_ws(TriPiExecutor *exec,
                              const WanBf16Linear *lin,
                              const float *X,
                              int M,
                              float *Y,
                              int y_stride,
                              void *x_packed_scratch,
                              bool x_already_packed) {
    if (!lin || !lin->w_bf16 || !X || !Y || M <= 0) return -1;
    WanMatmulCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.lin      = lin;
    ctx.X        = X;
    ctx.Y        = Y;
    ctx.M        = M;
    ctx.y_stride = y_stride;
    ctx.exec     = exec;

#if WAN21_HAS_BFMMLA
    int n_blks = (M + 7) / 8;
    bfloat16_t *xp = (bfloat16_t *)x_packed_scratch;
    bool own_xp = false;
    if (!xp) {
        xp = (bfloat16_t *)w21_alloc64_uninit(w21_x_pack_bytes(M, lin->in_dim));
        if (!xp) return -1;
        own_xp = true;
    }
    if (!x_already_packed || own_xp) {
        w21_pack_x_bf16(exec, X, M, lin->in_dim, lin->k_pad, xp);
    }
    ctx.x_packed = xp;
    ctx.n_blks   = n_blks;
#else
    (void)x_packed_scratch;
    (void)x_already_packed;
#endif

    if (exec && lin->out_dim >= 32) {
        tripi_executor_dispatch(exec, wan_bf16_matmul_task, &ctx);
    } else {
        wan_bf16_matmul_task(0, 1, &ctx);
    }

#if WAN21_HAS_BFMMLA
    if (own_xp) free(xp);
#endif
    return 0;
}

/* ============================================================================
 * Minimal SentencePiece Protobuf (spiece.model) Unigram Fallback Tokenizer
 * (Used only when tokenizer/tokenizer.json is absent; tokenizer.json uses tripi_hf_tok_load!)
 * ============================================================================ */

typedef struct {
    char  *piece;
    size_t len;
    float  score;
} SpmPiece;

typedef struct {
    SpmPiece *pieces;
    int32_t   vocab_size;
    int32_t   eos_id;
    int32_t   unk_id;
    size_t    max_len;
} WanSpmFallback;

static void spm_fallback_free(WanSpmFallback *spm) {
    if (!spm) return;
    if (spm->pieces) {
        for (int32_t i = 0; i < spm->vocab_size; i++) free(spm->pieces[i].piece);
        free(spm->pieces);
    }
    free(spm);
}

static bool pb_read_varint(const uint8_t *buf, size_t len, size_t *pos, uint64_t *out) {
    uint64_t v = 0;
    int shift = 0;
    while (*pos < len && shift < 64) {
        uint8_t b = buf[(*pos)++];
        v |= (uint64_t)(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0u) { *out = v; return true; }
        shift += 7;
    }
    return false;
}

static WanSpmFallback *spm_fallback_load(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz <= 0 || sz > 64L * 1024L * 1024L) { fclose(f); return NULL; }
    rewind(f);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1u, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return NULL; }
    fclose(f);

    WanSpmFallback *spm = (WanSpmFallback *)calloc(1u, sizeof(*spm));
    if (!spm) { free(buf); return NULL; }
    spm->eos_id = 1;
    spm->unk_id = 2;

    int32_t cap = 4096;
    spm->pieces = (SpmPiece *)calloc((size_t)cap, sizeof(SpmPiece));
    if (!spm->pieces) { free(buf); spm_fallback_free(spm); return NULL; }

    size_t pos = 0u, end = (size_t)sz;
    while (pos < end) {
        uint64_t tag = 0;
        if (!pb_read_varint(buf, end, &pos, &tag)) break;
        uint64_t field = tag >> 3;
        uint64_t wire  = tag & 7u;
        if (wire == 2u) {
            uint64_t mlen = 0;
            if (!pb_read_varint(buf, end, &pos, &mlen) || pos + mlen > end) break;
            size_t m_end = pos + (size_t)mlen;
            if (field == 1u) {
                /* SentencePiece submessage: field 1 = piece string, field 2 = float score */
                const uint8_t *pstr = NULL;
                size_t plen = 0u;
                float score = 0.0f;
                size_t mp = pos;
                while (mp < m_end) {
                    uint64_t stag = 0;
                    if (!pb_read_varint(buf, m_end, &mp, &stag)) break;
                    uint64_t sf = stag >> 3, sw = stag & 7u;
                    if (sf == 1u && sw == 2u) {
                        uint64_t sl = 0;
                        if (!pb_read_varint(buf, m_end, &mp, &sl) || mp + sl > m_end) break;
                        pstr = buf + mp;
                        plen = (size_t)sl;
                        mp += (size_t)sl;
                    } else if (sf == 2u && sw == 5u && mp + 4u <= m_end) {
                        memcpy(&score, buf + mp, 4u);
                        mp += 4u;
                    } else if (sw == 0u) {
                        uint64_t dummy = 0;
                        if (!pb_read_varint(buf, m_end, &mp, &dummy)) break;
                    } else if (sw == 1u && mp + 8u <= m_end) {
                        mp += 8u;
                    } else if (sw == 5u && mp + 4u <= m_end) {
                        mp += 4u;
                    } else if (sw == 2u) {
                        uint64_t sl = 0;
                        if (!pb_read_varint(buf, m_end, &mp, &sl) || mp + sl > m_end) break;
                        mp += (size_t)sl;
                    } else {
                        break;
                    }
                }
                if (spm->vocab_size >= cap) {
                    int32_t ncap = cap * 2;
                    SpmPiece *np = (SpmPiece *)realloc(spm->pieces, (size_t)ncap * sizeof(SpmPiece));
                    if (!np) { free(buf); spm_fallback_free(spm); return NULL; }
                    spm->pieces = np;
                    cap = ncap;
                }
                SpmPiece *sp = &spm->pieces[spm->vocab_size];
                sp->piece = (char *)malloc(plen + 1u);
                if (sp->piece) {
                    if (plen > 0u && pstr) memcpy(sp->piece, pstr, plen);
                    sp->piece[plen] = '\0';
                    sp->len = plen;
                    sp->score = score;
                    if (plen > spm->max_len) spm->max_len = plen;
                    if (plen == 4u && memcmp(sp->piece, "</s>", 4u) == 0) spm->eos_id = spm->vocab_size;
                    if (plen == 5u && memcmp(sp->piece, "<unk>", 5u) == 0) spm->unk_id = spm->vocab_size;
                }
                spm->vocab_size++;
            }
            pos = m_end;
        } else if (wire == 0u) {
            uint64_t dummy = 0;
            if (!pb_read_varint(buf, end, &pos, &dummy)) break;
        } else if (wire == 1u && pos + 8u <= end) {
            pos += 8u;
        } else if (wire == 5u && pos + 4u <= end) {
            pos += 4u;
        } else {
            break;
        }
    }
    free(buf);
    if (spm->vocab_size <= 0) { spm_fallback_free(spm); return NULL; }
    return spm;
}

static int32_t spm_fallback_encode(const WanSpmFallback *spm, const char *text,
                                   int32_t *out_ids, int32_t max_ids) {
    if (!spm || !out_ids || max_ids <= 0) return 0;
    int32_t n = 0;
    if (text && text[0]) {
        /* Greedy longest-piece match with U+2581 metaspace word boundary */
        const char *p = text;
        while (*p && n + 1 < max_ids) {
            while (*p && isspace((unsigned char)*p)) p++;
            if (!*p) break;
            const char *ws = p;
            while (*p && !isspace((unsigned char)*p)) p++;
            size_t wlen = (size_t)(p - ws);
            char *word = (char *)malloc(wlen + 4u);
            if (!word) break;
            word[0] = (char)0xE2u; word[1] = (char)0x96u; word[2] = (char)0x81u;
            memcpy(word + 3u, ws, wlen);
            size_t mlen = wlen + 3u;
            size_t i = 0u;
            while (i < mlen && n + 1 < max_ids) {
                int32_t best_id = spm->unk_id;
                size_t best_l = 1u;
                float best_sc = -1e30f;
                for (int32_t vid = 0; vid < spm->vocab_size; vid++) {
                    size_t pl = spm->pieces[vid].len;
                    if (pl > 0u && pl <= mlen - i &&
                        memcmp(word + i, spm->pieces[vid].piece, pl) == 0) {
                        if (pl > best_l || (pl == best_l && spm->pieces[vid].score > best_sc)) {
                            best_l = pl;
                            best_id = vid;
                            best_sc = spm->pieces[vid].score;
                        }
                    }
                }
                out_ids[n++] = best_id;
                i += best_l;
            }
            free(word);
        }
    }
    if (n < max_ids && spm->eos_id >= 0) out_ids[n++] = spm->eos_id;
    return n;
}

/* ============================================================================
 * Stage 1: UMT5-XXL Text Encoder
 * ============================================================================ */

typedef struct {
    WanBf16Linear q;
    WanBf16Linear k;
    WanBf16Linear v;
    WanBf16Linear o;
    float        *rel_bias; /* [num_buckets, num_heads] */
    float        *ln0;      /* [d_model] */
    WanBf16Linear wi_0;
    WanBf16Linear wi_1;
    WanBf16Linear wo;
    float        *ln1;      /* [d_model] */
} Umt5LayerW;

struct TriPiWan21Umt5 {
    TriPiWan21Umt5Config cfg;
    TriPiExecutor       *exec;
    int                  n_threads;
    int                  caller_cpu;
    uint64_t             total_weight_bytes;

    TriPiHfTokenizer    *hf_tok;
    WanSpmFallback      *spm_tok;

    /* Retained SafeTensors shards for zero-copy mmap BF16 weights & on-demand vocab lookup */
    TriPiSafetensors   **shards;
    int                  n_shards;

    /* For small vocabs: resident BF16 [vocab_size, d_model];
     * For 256K UMT5-XXL: zero-copy lookup from retained shared_tensor (saves 2.1 GiB RAM & open/close!). */
    uint16_t            *shared_bf16;
    const TriPiStTensor *shared_tensor;
    char                 shared_shard_path[1024];

    Umt5LayerW          *layers;
    float               *final_ln;
};

static void umt5_config_default(TriPiWan21Umt5Config *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->d_model                         = 4096;
    cfg->d_ff                            = 10240;
    cfg->d_kv                            = 64;
    cfg->num_heads                       = 64;
    cfg->num_layers                      = 24;
    cfg->vocab_size                      = 256384;
    cfg->relative_attention_num_buckets  = 32;
    cfg->relative_attention_max_distance = 128;
    cfg->layer_norm_epsilon              = 1e-6f;
}

static void parse_umt5_config_json(const char *path, TriPiWan21Umt5Config *cfg) {
    if (!w21_file_exists(path)) return;
    TriPiJson *root = tripi_json_parse_file(path);
    if (!root || root->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(root);
        return;
    }
    cfg->d_model                         = (int)tripi_json_get_i64(root, "d_model", cfg->d_model);
    cfg->d_ff                            = (int)tripi_json_get_i64(root, "d_ff", cfg->d_ff);
    cfg->d_kv                            = (int)tripi_json_get_i64(root, "d_kv", cfg->d_kv);
    cfg->num_heads                       = (int)tripi_json_get_i64(root, "num_heads", cfg->num_heads);
    cfg->num_layers                      = (int)tripi_json_get_i64(root, "num_layers", cfg->num_layers);
    cfg->vocab_size                      = (int)tripi_json_get_i64(root, "vocab_size", cfg->vocab_size);
    cfg->relative_attention_num_buckets  = (int)tripi_json_get_i64(root, "relative_attention_num_buckets", cfg->relative_attention_num_buckets);
    cfg->relative_attention_max_distance = (int)tripi_json_get_i64(root, "relative_attention_max_distance", cfg->relative_attention_max_distance);
    double eps = tripi_json_get_num(root, "layer_norm_epsilon", (double)cfg->layer_norm_epsilon);
    if (eps > 0.0) cfg->layer_norm_epsilon = (float)eps;
    tripi_json_free(root);
}

static int umt5_parse_layer_key(const char *name, int *out_layer, const char **out_sub) {
    static const char PFX[] = "encoder.block.";
    size_t plen = sizeof(PFX) - 1u;
    if (strncmp(name, PFX, plen) != 0) return -1;
    const char *p = name + plen;
    if (!isdigit((unsigned char)*p)) return -1;
    char *endp = NULL;
    long idx = strtol(p, &endp, 10);
    if (!endp || *endp != '.' || idx < 0 || idx > 512) return -1;
    *out_layer = (int)idx;
    *out_sub   = endp + 1;
    return 0;
}

TriPiWan21Umt5 *tripi_wan21_umt5_load(const char *model_or_encoder_dir,
                                      const char *tokenizer_dir_opt,
                                      int n_threads,
                                      char *err,
                                      size_t err_cap) {
    if (!model_or_encoder_dir || !model_or_encoder_dir[0]) {
        w21_set_err(err, err_cap, "UMT5 path is empty");
        return NULL;
    }

    char enc_dir[1024]  = {0};
    char tok_dir[1024]  = {0};
    char cfg_path[1056] = {0};

    if (w21_dir_exists(model_or_encoder_dir)) {
        char probe[1024];
        snprintf(probe, sizeof(probe), "%s/text_encoder", model_or_encoder_dir);
        if (w21_dir_exists(probe)) {
            snprintf(enc_dir, sizeof(enc_dir), "%s", probe);
            snprintf(tok_dir, sizeof(tok_dir), "%s/tokenizer", model_or_encoder_dir);
        } else {
            snprintf(enc_dir, sizeof(enc_dir), "%s", model_or_encoder_dir);
            snprintf(tok_dir, sizeof(tok_dir), "%s", model_or_encoder_dir);
        }
        snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", enc_dir);
    } else if (w21_file_exists(model_or_encoder_dir)) {
        snprintf(enc_dir, sizeof(enc_dir), "%s", model_or_encoder_dir);
        const char *sl = strrchr(model_or_encoder_dir, '/');
        if (sl) {
            int dl = (int)(sl - model_or_encoder_dir);
            snprintf(cfg_path, sizeof(cfg_path), "%.*s/config.json", dl, model_or_encoder_dir);
            snprintf(tok_dir, sizeof(tok_dir), "%.*s", dl, model_or_encoder_dir);
        }
    } else {
        w21_set_err(err, err_cap, "UMT5 path does not exist: %s", model_or_encoder_dir);
        return NULL;
    }
    if (tokenizer_dir_opt && tokenizer_dir_opt[0]) {
        snprintf(tok_dir, sizeof(tok_dir), "%s", tokenizer_dir_opt);
    }

    WanShardList shards;
    if (shard_list_discover(enc_dir, &shards, err, err_cap) != 0) return NULL;

    TriPiWan21Umt5 *enc = (TriPiWan21Umt5 *)calloc(1u, sizeof(*enc));
    if (!enc) {
        shard_list_free(&shards);
        w21_set_err(err, err_cap, "OOM allocating TriPiWan21Umt5");
        return NULL;
    }
    umt5_config_default(&enc->cfg);
    parse_umt5_config_json(cfg_path, &enc->cfg);

    if (enc->cfg.d_model <= 0 || enc->cfg.d_ff <= 0 || enc->cfg.d_kv <= 0 ||
        enc->cfg.num_heads <= 0 || enc->cfg.num_layers <= 0 || enc->cfg.vocab_size <= 0) {
        shard_list_free(&shards);
        tripi_wan21_umt5_free(enc);
        w21_set_err(err, err_cap, "invalid UMT5 config dimensions");
        return NULL;
    }

    const TriPiCpuTopo *topo = tripi_cpu_topo();
    if (n_threads <= 0) {
        enc->n_threads = (topo && topo->valid) ? 8 : 4;
    } else {
        enc->n_threads = n_threads;
    }
    if (enc->n_threads > TRIPI_EXEC_MAX_THREADS) enc->n_threads = TRIPI_EXEC_MAX_THREADS;
    enc->caller_cpu = (topo && topo->valid) ? topo->big[0] : -1;
    if (enc->n_threads > 1) {
        TriPiExecutorConfig ecfg;
        tripi_executor_config_default(&ecfg);
        ecfg.n_threads  = enc->n_threads;
        ecfg.pin_caller = false;
        int big_cpus[8];
        if (topo && topo->valid && enc->n_threads <= 8) {
            for (int i = 0; i < enc->n_threads; i++) big_cpus[i] = topo->big[i];
            ecfg.cpu_ids = big_cpus;
        }
        enc->exec = tripi_executor_create(&ecfg);
    }

    /* Load tokenizer: prefer tokenizer.json via tripi_hf_tok_load(), fallback to spiece.model */
    if (tok_dir[0]) {
        char tj[1056], sm[1056];
        snprintf(tj, sizeof(tj), "%s/tokenizer.json", tok_dir);
        snprintf(sm, sizeof(sm), "%s/spiece.model", tok_dir);
        if (w21_file_exists(tj)) {
            enc->hf_tok = tripi_hf_tok_load(tj, NULL, 0u);
        }
        if (!enc->hf_tok && w21_file_exists(sm)) {
            enc->spm_tok = spm_fallback_load(sm);
        }
    }

    enc->layers = (Umt5LayerW *)calloc((size_t)enc->cfg.num_layers, sizeof(Umt5LayerW));
    if (!enc->layers) {
        shard_list_free(&shards);
        tripi_wan21_umt5_free(enc);
        w21_set_err(err, err_cap, "OOM allocating UMT5 layers");
        return NULL;
    }

    const int dm  = enc->cfg.d_model;
    const int dff = enc->cfg.d_ff;
    const int inner = enc->cfg.num_heads * enc->cfg.d_kv;
    const int n_bkt = enc->cfg.relative_attention_num_buckets;
    uint64_t bytes_acc = 0u;
    bool have_shared = false;

    enc->shards = (TriPiSafetensors **)calloc((size_t)shards.count, sizeof(TriPiSafetensors *));
    if (!enc->shards) {
        shard_list_free(&shards);
        tripi_wan21_umt5_free(enc);
        w21_set_err(err, err_cap, "OOM allocating UMT5 shard table");
        return NULL;
    }

    /* Retain only shards with borrowed zero-copy BF16 weights or shared_tensor; close F32-only shards immediately. */
    TriPiExecAffGuard load_aff;
    memset(&load_aff, 0, sizeof(load_aff));
    if (enc->caller_cpu >= 0) tripi_executor_aff_guard_enter(enc->caller_cpu, &load_aff);

    for (int si = 0; si < shards.count; si++) {
        TriPiSafetensors *st = tripi_st_open(shards.paths[si], err, err_cap);
        if (!st) {
            if (load_aff.active) tripi_executor_aff_guard_leave(&load_aff);
            shard_list_free(&shards);
            tripi_wan21_umt5_free(enc);
            return NULL;
        }
        bool keep_shard = false;
        uint64_t nt = tripi_st_num_tensors(st);
        for (uint64_t ti = 0u; ti < nt; ti++) {
            const TriPiStTensor *t = tripi_st_tensor_at(st, ti);
            if (!t || !t->name) continue;
            int rc = 0;
            if (strcmp(t->name, "shared.weight") == 0 ||
                strcmp(t->name, "encoder.embed_tokens.weight") == 0) {
                if (t->ndims != 2 || (int)t->dims[0] != enc->cfg.vocab_size ||
                    (int)t->dims[1] != dm) {
                    w21_set_err(err, err_cap, "UMT5 shared.weight shape mismatch");
                    rc = -1;
                } else {
                    have_shared = true;
                    uint64_t elems = (uint64_t)enc->cfg.vocab_size * (uint64_t)dm;
                    if (elems <= 4ULL * 1024ULL * 1024ULL) {
                        uint16_t *sb = (uint16_t *)w21_alloc64((size_t)elems * sizeof(uint16_t));
                        if (!sb) { rc = -1; w21_set_err(err, err_cap, "OOM shared.weight"); }
                        else {
                            for (size_t i = 0u; i < (size_t)elems; i++) {
                                sb[i] = w21_f32_to_bf16(w21_st_elem_f32(t, i));
                            }
                            free(enc->shared_bf16);
                            enc->shared_bf16 = sb;
                            bytes_acc += elems * sizeof(uint16_t);
                        }
                    } else {
                        /* Zero-copy lookup from retained shard mmap (saves ~2.1 GiB RAM & open/close!) */
                        enc->shared_tensor = t;
                        keep_shard = true;
                        snprintf(enc->shared_shard_path, sizeof(enc->shared_shard_path), "%s",
                                 shards.paths[si]);
                    }
                }
            } else if (strcmp(t->name, "encoder.final_layer_norm.weight") == 0) {
                free(enc->final_ln);
                enc->final_ln = load_vec_f32(t, dm, &bytes_acc, err, err_cap);
                if (!enc->final_ln) rc = -1;
            } else {
                int lidx = -1;
                const char *sub = NULL;
                if (umt5_parse_layer_key(t->name, &lidx, &sub) == 0 &&
                    lidx >= 0 && lidx < enc->cfg.num_layers) {
                    Umt5LayerW *L = &enc->layers[lidx];
                    if (strcmp(sub, "layer.0.SelfAttention.q.weight") == 0)
                        rc = bf16_linear_load_w(enc->exec, &L->q, t, inner, dm, true, &keep_shard, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "layer.0.SelfAttention.k.weight") == 0)
                        rc = bf16_linear_load_w(enc->exec, &L->k, t, inner, dm, true, &keep_shard, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "layer.0.SelfAttention.v.weight") == 0)
                        rc = bf16_linear_load_w(enc->exec, &L->v, t, inner, dm, true, &keep_shard, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "layer.0.SelfAttention.o.weight") == 0)
                        rc = bf16_linear_load_w(enc->exec, &L->o, t, dm, inner, true, &keep_shard, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "layer.0.SelfAttention.relative_attention_bias.weight") == 0) {
                        free(L->rel_bias);
                        L->rel_bias = load_vec_f32(t, n_bkt * enc->cfg.num_heads, &bytes_acc, err, err_cap);
                        if (!L->rel_bias) rc = -1;
                    } else if (strcmp(sub, "layer.0.layer_norm.weight") == 0) {
                        free(L->ln0);
                        L->ln0 = load_vec_f32(t, dm, &bytes_acc, err, err_cap);
                        if (!L->ln0) rc = -1;
                    } else if (strcmp(sub, "layer.1.DenseReluDense.wi_0.weight") == 0)
                        rc = bf16_linear_load_w(enc->exec, &L->wi_0, t, dff, dm, true, &keep_shard, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "layer.1.DenseReluDense.wi_1.weight") == 0)
                        rc = bf16_linear_load_w(enc->exec, &L->wi_1, t, dff, dm, true, &keep_shard, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "layer.1.DenseReluDense.wo.weight") == 0)
                        rc = bf16_linear_load_w(enc->exec, &L->wo, t, dm, dff, true, &keep_shard, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "layer.1.layer_norm.weight") == 0) {
                        free(L->ln1);
                        L->ln1 = load_vec_f32(t, dm, &bytes_acc, err, err_cap);
                        if (!L->ln1) rc = -1;
                    }
                }
            }
            if (rc != 0) {
                tripi_st_close(st);
                if (load_aff.active) tripi_executor_aff_guard_leave(&load_aff);
                shard_list_free(&shards);
                tripi_wan21_umt5_free(enc);
                return NULL;
            }
        }
        if (keep_shard) enc->shards[enc->n_shards++] = st;
        else tripi_st_close(st);
    }
    if (load_aff.active) tripi_executor_aff_guard_leave(&load_aff);
    shard_list_free(&shards);

    /* Verify all required UMT5 tensors loaded */
    if (!have_shared || !enc->final_ln) {
        w21_set_err(err, err_cap, "UMT5 checkpoint missing shared.weight or final_layer_norm.weight");
        tripi_wan21_umt5_free(enc);
        return NULL;
    }
    for (int i = 0; i < enc->cfg.num_layers; i++) {
        Umt5LayerW *L = &enc->layers[i];
        if (!L->q.w_bf16 || !L->k.w_bf16 || !L->v.w_bf16 || !L->o.w_bf16 ||
            !L->ln0 || !L->wi_0.w_bf16 || !L->wi_1.w_bf16 || !L->wo.w_bf16 || !L->ln1) {
            w21_set_err(err, err_cap, "UMT5 checkpoint incomplete at encoder.block.%d", i);
            tripi_wan21_umt5_free(enc);
            return NULL;
        }
    }

    enc->total_weight_bytes = bytes_acc;
    return enc;
}

void tripi_wan21_umt5_free(TriPiWan21Umt5 *enc) {
    if (!enc) return;
    if (enc->exec) tripi_executor_destroy(enc->exec);
    if (enc->hf_tok) tripi_hf_tok_free(enc->hf_tok);
    if (enc->spm_tok) spm_fallback_free(enc->spm_tok);
    free(enc->shared_bf16);
    if (enc->layers) {
        for (int i = 0; i < enc->cfg.num_layers; i++) {
            Umt5LayerW *L = &enc->layers[i];
            bf16_linear_free(&L->q);
            bf16_linear_free(&L->k);
            bf16_linear_free(&L->v);
            bf16_linear_free(&L->o);
            free(L->rel_bias);
            free(L->ln0);
            bf16_linear_free(&L->wi_0);
            bf16_linear_free(&L->wi_1);
            bf16_linear_free(&L->wo);
            free(L->ln1);
        }
        free(enc->layers);
    }
    free(enc->final_ln);
    if (enc->shards) {
        for (int i = 0; i < enc->n_shards; i++) tripi_st_close(enc->shards[i]);
        free(enc->shards);
    }
    free(enc);
}

void tripi_wan21_umt5_get_config(const TriPiWan21Umt5 *enc, TriPiWan21Umt5Config *out) {
    if (!enc || !out) return;
    *out = enc->cfg;
}

uint64_t tripi_wan21_umt5_weight_bytes(const TriPiWan21Umt5 *enc) {
    return enc ? enc->total_weight_bytes : 0u;
}

static int umt5_rel_pos_bucket(int rel_pos, int num_buckets, int max_dist) {
    int half = num_buckets / 2;
    int bucket = (rel_pos > 0) ? half : 0;
    int n = (rel_pos < 0) ? -rel_pos : rel_pos;
    int max_exact = half / 2;
    if (n < max_exact) {
        bucket += n;
    } else {
        double v = (double)max_exact +
                   (log((double)n / (double)max_exact) /
                    log((double)max_dist / (double)max_exact)) *
                       (double)(half - max_exact);
        int iv = (int)v;
        if (iv > half - 1) iv = half - 1;
        bucket += iv;
    }
    return bucket;
}

static int32_t umt5_tokenize(const TriPiWan21Umt5 *enc, const char *prompt,
                             int32_t *ids, int32_t max_ids) {
    const char *p = prompt ? prompt : "";
    size_t plen = strlen(p);
    if (enc->hf_tok) {
        int32_t n = tripi_hf_tok_encode(enc->hf_tok, p, plen, ids, max_ids);
        if (n <= 0 && max_ids > 0) {
            int32_t eos = tripi_hf_tok_eos_id(enc->hf_tok);
            ids[0] = (eos >= 0 && eos < enc->cfg.vocab_size) ? eos : 1 % enc->cfg.vocab_size;
            return 1;
        }
        return n;
    }
    if (enc->spm_tok) {
        return spm_fallback_encode(enc->spm_tok, p, ids, max_ids);
    }
    /* Deterministic fallback when no tokenizer files exist (tiny synthetic checkpoints) */
    int32_t n = 0;
    for (size_t i = 0u; i < plen && n + 1 < max_ids; i++) {
        ids[n++] = (int32_t)(((unsigned char)p[i] + 3u) % (unsigned)enc->cfg.vocab_size);
    }
    if (n < max_ids) ids[n++] = (1 < enc->cfg.vocab_size) ? 1 : 0; /* EOS */
    return n;
}

typedef struct {
    const float *q;
    const float *k;
    const float *v;
    const float *rb;
    const int   *bkt;
    float       *attn;
    int          seq_len;
    int          nh;
    int                  dkv;
    int                  inner;
    _Atomic int         *oom;
    const TriPiExecutor *exec;
} W21Umt5AttnCtx;

static void w21_umt5_attn_task(int tid, int nt, void *arg) {
    const W21Umt5AttnCtx *c = (const W21Umt5AttnCtx *)arg;
    const int seq = c->seq_len;
    const int nh  = c->nh;
    const int dkv = c->dkv;
    const int inner = c->inner;
    const int total = nh * seq;
    if (total <= 0 || dkv <= 0) return;

    int t0 = 0, t1 = 0;
    if (c->exec) tripi_executor_split_range(c->exec, tid, nt, total, 1, &t0, &t1);
    else { t0 = (tid * total) / nt; t1 = ((tid + 1) * total) / nt; }
    if (t0 >= t1) return;

    float acc_stack[128];
    float *acc = (dkv <= 128) ? acc_stack : (float *)malloc((size_t)dkv * sizeof(float));
    if (!acc) {
        if (c->oom) atomic_store_explicit(c->oom, 1, memory_order_relaxed);
        return;
    }

    float scores[64];
    for (int task = t0; task < t1; task++) {
        int hd = task / seq;
        int i  = task % seq;
        const float *qi = c->q + (size_t)i * (size_t)inner + (size_t)hd * (size_t)dkv;
        const int *bkt_row = c->bkt + (size_t)i * (size_t)seq;
        float m_cur = -1e30f;
        float l_cur = 0.0f;
        memset(acc, 0, (size_t)dkv * sizeof(float));

        for (int j0 = 0; j0 < seq; j0 += 64) {
            int jb = (seq - j0 < 64) ? (seq - j0) : 64;
            float tile_max = -1e30f;
            for (int jj = 0; jj < jb; jj++) {
                int j = j0 + jj;
                const float *kj = c->k + (size_t)j * (size_t)inner + (size_t)hd * (size_t)dkv;
                float dot = 0.0f;
                int d = 0;
#if WAN21_HAS_NEON
                float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
                for (; d + 8 <= dkv; d += 8) {
                    v0 = vfmaq_f32(v0, vld1q_f32(qi + d),     vld1q_f32(kj + d));
                    v1 = vfmaq_f32(v1, vld1q_f32(qi + d + 4), vld1q_f32(kj + d + 4));
                }
                for (; d + 4 <= dkv; d += 4) {
                    v0 = vfmaq_f32(v0, vld1q_f32(qi + d), vld1q_f32(kj + d));
                }
                dot = vaddvq_f32(vaddq_f32(v0, v1));
#endif
                for (; d < dkv; d++) dot += qi[d] * kj[d];
                if (c->rb) dot += c->rb[(size_t)bkt_row[j] * (size_t)nh + (size_t)hd];
                scores[jj] = dot;
                if (jj == 0 || dot > tile_max) tile_max = dot;
            }

            float m_new = (j0 == 0) ? tile_max : ((tile_max > m_cur) ? tile_max : m_cur);
            if (j0 > 0 && m_new > m_cur) {
                float corr = expf(m_cur - m_new);
                l_cur *= corr;
                int d = 0;
#if WAN21_HAS_NEON
                float32x4_t vc = vdupq_n_f32(corr);
                for (; d + 4 <= dkv; d += 4) {
                    vst1q_f32(acc + d, vmulq_f32(vld1q_f32(acc + d), vc));
                }
#endif
                for (; d < dkv; d++) acc[d] *= corr;
            }
            m_cur = m_new;

            float tile_sum = 0.0f;
            int jj = 0;
#if WAN21_HAS_NEON
            float32x4_t vm = vdupq_n_f32(m_cur);
            float32x4_t vs = vdupq_n_f32(0.0f);
            for (; jj + 4 <= jb; jj += 4) {
                float32x4_t ew = tripi_fast_exp_f32x4(vsubq_f32(vld1q_f32(scores + jj), vm));
                vst1q_f32(scores + jj, ew);
                vs = vaddq_f32(vs, ew);
            }
            tile_sum = vaddvq_f32(vs);
#endif
            for (; jj < jb; jj++) {
                float ew = expf(scores[jj] - m_cur);
                scores[jj] = ew;
                tile_sum += ew;
            }
            l_cur += tile_sum;

            for (jj = 0; jj < jb; jj++) {
                float w = scores[jj];
                const float *vj = c->v + (size_t)(j0 + jj) * (size_t)inner + (size_t)hd * (size_t)dkv;
                int d = 0;
#if WAN21_HAS_NEON
                float32x4_t vw = vdupq_n_f32(w);
                for (; d + 8 <= dkv; d += 8) {
                    vst1q_f32(acc + d,     vfmaq_f32(vld1q_f32(acc + d),     vw, vld1q_f32(vj + d)));
                    vst1q_f32(acc + d + 4, vfmaq_f32(vld1q_f32(acc + d + 4), vw, vld1q_f32(vj + d + 4)));
                }
                for (; d + 4 <= dkv; d += 4) {
                    vst1q_f32(acc + d, vfmaq_f32(vld1q_f32(acc + d), vw, vld1q_f32(vj + d)));
                }
#endif
                for (; d < dkv; d++) acc[d] += w * vj[d];
            }
        }

        float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
        float *ao = c->attn + (size_t)i * (size_t)inner + (size_t)hd * (size_t)dkv;
        int d = 0;
#if WAN21_HAS_NEON
        float32x4_t vinv = vdupq_n_f32(inv_l);
        for (; d + 4 <= dkv; d += 4) {
            vst1q_f32(ao + d, vmulq_f32(vld1q_f32(acc + d), vinv));
        }
#endif
        for (; d < dkv; d++) ao[d] = acc[d] * inv_l;
    }

    if (acc != acc_stack) free(acc);
}

static TriPiVideoError umt5_encode_impl(const TriPiWan21Umt5 *enc,
                                        const char *prompt,
                                        int max_seq_len,
                                        const TriPiVideoCancelToken *cancel,
                                        float *out_embeds,
                                        int *out_n_tokens,
                                        char *err,
                                        size_t err_cap) {
    if (!enc || !out_embeds || max_seq_len <= 0) {
        w21_set_err(err, err_cap, "invalid arguments to tripi_wan21_umt5_encode");
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }
    if (tripi_video_cancel_is_set(cancel)) {
        w21_set_err(err, err_cap, "UMT5 encode cancelled before start");
        return TRIPI_VIDEO_ERR_CANCELLED;
    }

    const int dm    = enc->cfg.d_model;
    const int dff   = enc->cfg.d_ff;
    const int nh    = enc->cfg.num_heads;
    const int dkv   = enc->cfg.d_kv;
    const int inner = nh * dkv;
    const float eps = enc->cfg.layer_norm_epsilon;

    memset(out_embeds, 0, (size_t)max_seq_len * (size_t)dm * sizeof(float));

    int32_t *ids = (int32_t *)malloc((size_t)max_seq_len * sizeof(int32_t));
    if (!ids) {
        w21_set_err(err, err_cap, "OOM allocating UMT5 token ids");
        return TRIPI_VIDEO_ERR_OOM;
    }
    int32_t seq_len = umt5_tokenize(enc, prompt, ids, max_seq_len);
    if (seq_len <= 0) seq_len = 1;
    if (seq_len > max_seq_len) seq_len = max_seq_len;
    if (out_n_tokens) *out_n_tokens = (int)seq_len;

    float *x    = (float *)w21_alloc64((size_t)seq_len * (size_t)dm    * sizeof(float));
    float *h    = (float *)w21_alloc64((size_t)seq_len * (size_t)dm    * sizeof(float));
    float *q    = (float *)w21_alloc64((size_t)seq_len * (size_t)inner * sizeof(float));
    float *k    = (float *)w21_alloc64((size_t)seq_len * (size_t)inner * sizeof(float));
    float *v    = (float *)w21_alloc64((size_t)seq_len * (size_t)inner * sizeof(float));
    float *attn = (float *)w21_alloc64((size_t)seq_len * (size_t)inner * sizeof(float));
    float *ff0  = (float *)w21_alloc64((size_t)seq_len * (size_t)dff   * sizeof(float));
    float *ff1  = (float *)w21_alloc64((size_t)seq_len * (size_t)dff   * sizeof(float));
    int   *bkt  = (int   *)malloc((size_t)seq_len * (size_t)seq_len * sizeof(int));
    void  *x_pack = NULL;
#if WAN21_HAS_BFMMLA
    int max_k = dm;
    if (dff > max_k) max_k = dff;
    if (inner > max_k) max_k = inner;
    x_pack = w21_alloc64_uninit(w21_x_pack_bytes(seq_len, max_k));
#endif
    if (!x || !h || !q || !k || !v || !attn || !ff0 || !ff1 || !bkt
#if WAN21_HAS_BFMMLA
        || !x_pack
#endif
    ) {
        free(ids); free(x); free(h); free(q); free(k); free(v);
        free(attn); free(ff0); free(ff1); free(bkt); free(x_pack);
        w21_set_err(err, err_cap, "OOM allocating UMT5 workspaces");
        return TRIPI_VIDEO_ERR_OOM;
    }

    /* Embedding lookup (resident BF16, zero-copy retained shard tensor, or on-demand fallback) */
    if (enc->shared_bf16) {
        for (int s = 0; s < seq_len; s++) {
            int32_t id = ids[s];
            if (id < 0 || id >= enc->cfg.vocab_size) id = 0;
            const uint16_t *row = enc->shared_bf16 + (size_t)id * (size_t)dm;
            float *dst = x + (size_t)s * (size_t)dm;
            for (int d = 0; d < dm; d++) dst[d] = w21_bf16_to_f32(row[d]);
        }
    } else if (enc->shared_tensor) {
        for (int s = 0; s < seq_len; s++) {
            int32_t id = ids[s];
            if (id < 0 || id >= enc->cfg.vocab_size) id = 0;
            float *dst = x + (size_t)s * (size_t)dm;
            size_t base = (size_t)id * (size_t)dm;
            for (int d = 0; d < dm; d++) dst[d] = w21_st_elem_f32(enc->shared_tensor, base + (size_t)d);
        }
    } else {
        TriPiSafetensors *st = tripi_st_open(enc->shared_shard_path, err, err_cap);
        if (!st) {
            free(ids); free(x); free(h); free(q); free(k); free(v);
            free(attn); free(ff0); free(ff1); free(bkt); free(x_pack);
            return TRIPI_VIDEO_ERR_BACKEND_FAILED;
        }
        const TriPiStTensor *tw = tripi_st_find(st, "shared.weight");
        if (!tw) tw = tripi_st_find(st, "encoder.embed_tokens.weight");
        if (!tw) {
            tripi_st_close(st);
            free(ids); free(x); free(h); free(q); free(k); free(v);
            free(attn); free(ff0); free(ff1); free(bkt); free(x_pack);
            w21_set_err(err, err_cap, "shared.weight vanished from shard");
            return TRIPI_VIDEO_ERR_BACKEND_FAILED;
        }
        for (int s = 0; s < seq_len; s++) {
            int32_t id = ids[s];
            if (id < 0 || id >= enc->cfg.vocab_size) id = 0;
            float *dst = x + (size_t)s * (size_t)dm;
            size_t base = (size_t)id * (size_t)dm;
            for (int d = 0; d < dm; d++) dst[d] = w21_st_elem_f32(tw, base + (size_t)d);
        }
        tripi_st_close(st);
    }
    free(ids);

    /* Precompute relative position buckets [seq_len, seq_len] */
    for (int i = 0; i < seq_len; i++) {
        for (int j = 0; j < seq_len; j++) {
            bkt[i * seq_len + j] = umt5_rel_pos_bucket(
                j - i,
                enc->cfg.relative_attention_num_buckets,
                enc->cfg.relative_attention_max_distance);
        }
    }

    TriPiVideoError ret = TRIPI_VIDEO_OK;
    for (int li = 0; li < enc->cfg.num_layers; li++) {
        if (tripi_video_cancel_is_set(cancel)) {
            w21_set_err(err, err_cap, "UMT5 encode cancelled at layer %d/%d", li, enc->cfg.num_layers);
            ret = TRIPI_VIDEO_ERR_CANCELLED;
            break;
        }
        const Umt5LayerW *L = &enc->layers[li];
        const float *rb = L->rel_bias ? L->rel_bias : enc->layers[0].rel_bias;

        /* 1. Self-Attention block (pack h ONCE across q, k, v!) */
        run_w21_rmsnorm_rows(enc->exec, h, x, L->ln0, seq_len, dm, eps);
        run_bf16_linear_ws(enc->exec, &L->q, h, seq_len, q, inner, x_pack, false);
        run_bf16_linear_ws(enc->exec, &L->k, h, seq_len, k, inner, x_pack, true);
        run_bf16_linear_ws(enc->exec, &L->v, h, seq_len, v, inner, x_pack, true);

        /* UMT5 SelfAttention: parallel tiled online-softmax Q @ K^T + per-layer relative bias */
        {
            _Atomic int attn_oom = 0;
            W21Umt5AttnCtx actx = { q, k, v, rb, bkt, attn, seq_len, nh, dkv, inner, &attn_oom, enc->exec };
            if (enc->exec && nh * seq_len >= 16) {
                tripi_executor_dispatch(enc->exec, w21_umt5_attn_task, &actx);
            } else {
                w21_umt5_attn_task(0, 1, &actx);
            }
            if (atomic_load_explicit(&attn_oom, memory_order_relaxed) != 0) {
                w21_set_err(err, err_cap, "OOM in UMT5 attention worker (d_kv=%d)", dkv);
                ret = TRIPI_VIDEO_ERR_OOM;
                break;
            }
        }

        run_bf16_linear_ws(enc->exec, &L->o, attn, seq_len, h, dm, x_pack, false);
        run_w21_res_add(enc->exec, x, h, NULL, seq_len, dm);

        /* 2. Gated-GELU FFN block (pack h ONCE across wi_0, wi_1!) */
        run_w21_rmsnorm_rows(enc->exec, h, x, L->ln1, seq_len, dm, eps);
        run_bf16_linear_ws(enc->exec, &L->wi_0, h, seq_len, ff0, dff, x_pack, false);
        run_bf16_linear_ws(enc->exec, &L->wi_1, h, seq_len, ff1, dff, x_pack, true);
        run_w21_gelu_tanh(enc->exec, ff0, ff1, (size_t)seq_len * (size_t)dff);
        run_bf16_linear_ws(enc->exec, &L->wo, ff0, seq_len, h, dm, x_pack, false);
        run_w21_res_add(enc->exec, x, h, NULL, seq_len, dm);
    }

    if (ret == TRIPI_VIDEO_OK) {
        run_w21_rmsnorm_rows(enc->exec, out_embeds, x, enc->final_ln, seq_len, dm, eps);
    }

    free(x); free(h); free(q); free(k); free(v);
    free(attn); free(ff0); free(ff1); free(bkt); free(x_pack);
    return ret;
}

TriPiVideoError tripi_wan21_umt5_encode(const TriPiWan21Umt5 *enc,
                                        const char *prompt,
                                        int max_seq_len,
                                        const TriPiVideoCancelToken *cancel,
                                        float *out_embeds,
                                        int *out_n_tokens,
                                        char *err,
                                        size_t err_cap) {
    TriPiExecAffGuard aff;
    memset(&aff, 0, sizeof(aff));
    if (enc && enc->caller_cpu >= 0) tripi_executor_aff_guard_enter(enc->caller_cpu, &aff);
    TriPiVideoError rc = umt5_encode_impl(enc, prompt, max_seq_len, cancel, out_embeds, out_n_tokens, err, err_cap);
    if (aff.active) tripi_executor_aff_guard_leave(&aff);
    return rc;
}

/* ============================================================================
 * Stage 2: WanModel 1.3B 3D DiT (Exact #157 825-Tensor Schema)
 * ============================================================================ */

typedef struct {
    /* Self-attention (attn1) */
    WanBf16Linear a1_q, a1_k, a1_v, a1_out;
    float        *a1_norm_q; /* [dim] */
    float        *a1_norm_k; /* [dim] */
    /* Cross-attention pre-norm (norm2, affine LayerNorm) */
    float        *norm2_w;   /* [dim] */
    float        *norm2_b;   /* [dim] */
    /* Cross-attention (attn2) */
    WanBf16Linear a2_q, a2_k, a2_v, a2_out;
    float        *a2_norm_q; /* [dim] */
    float        *a2_norm_k; /* [dim] */
    /* FFN */
    WanBf16Linear ff_0;      /* ffn.net.0.proj [ffn_dim, dim] */
    WanBf16Linear ff_2;      /* ffn.net.2      [dim, ffn_dim] */
    /* AdaLN modulation table */
    float        *scale_shift_table; /* [6 * dim] */
} WanDitBlockW;

struct TriPiWan21Dit {
    TriPiWan21DitConfig cfg;
    int                 dim; /* num_attention_heads * attention_head_dim */
    TriPiExecutor      *exec;
    int                 n_threads;
    int                 caller_cpu;
    uint64_t            total_weight_bytes;

    /* Retained SafeTensors shards for zero-copy mmap BF16 weights */
    TriPiSafetensors  **shards;
    int                 n_shards;

    /* 15 non-block tensors */
    WanBf16Linear patch_embedding;   /* [dim, in_channels * pt * ph * pw] */
    WanBf16Linear time_lin1;         /* condition_embedder.time_embedder.linear_1 [dim, freq_dim] */
    WanBf16Linear time_lin2;         /* condition_embedder.time_embedder.linear_2 [dim, dim] */
    WanBf16Linear time_proj;         /* condition_embedder.time_proj [6*dim, dim] */
    WanBf16Linear text_lin1;         /* condition_embedder.text_embedder.linear_1 [dim, text_dim] */
    WanBf16Linear text_lin2;         /* condition_embedder.text_embedder.linear_2 [dim, dim] */
    float        *scale_shift_table; /* [2 * dim] */
    WanBf16Linear proj_out;          /* [out_channels * pt * ph * pw, dim] */

    WanDitBlockW *blocks;
};

static void dit_config_default(TriPiWan21DitConfig *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->num_layers          = 30;
    cfg->num_attention_heads = 12;
    cfg->attention_head_dim  = 128;
    cfg->ffn_dim             = 8960;
    cfg->patch_t             = 1;
    cfg->patch_h             = 2;
    cfg->patch_w             = 2;
    cfg->in_channels         = 16;
    cfg->out_channels        = 16;
    cfg->text_dim            = 4096;
    cfg->freq_dim            = 256;
    cfg->eps                 = 1e-6f;
    cfg->rope_theta          = 10000.0f;
}

static void parse_dit_config_json(const char *path, TriPiWan21DitConfig *cfg) {
    if (!w21_file_exists(path)) return;
    TriPiJson *root = tripi_json_parse_file(path);
    if (!root || root->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(root);
        return;
    }
    cfg->num_layers          = (int)tripi_json_get_i64(root, "num_layers", cfg->num_layers);
    cfg->num_attention_heads = (int)tripi_json_get_i64(root, "num_attention_heads", cfg->num_attention_heads);
    cfg->attention_head_dim  = (int)tripi_json_get_i64(root, "attention_head_dim", cfg->attention_head_dim);
    cfg->ffn_dim             = (int)tripi_json_get_i64(root, "ffn_dim", cfg->ffn_dim);
    cfg->in_channels         = (int)tripi_json_get_i64(root, "in_channels", cfg->in_channels);
    cfg->out_channels        = (int)tripi_json_get_i64(root, "out_channels", cfg->out_channels);
    cfg->text_dim            = (int)tripi_json_get_i64(root, "text_dim", cfg->text_dim);
    cfg->freq_dim            = (int)tripi_json_get_i64(root, "freq_dim", cfg->freq_dim);
    double eps = tripi_json_get_num(root, "eps", (double)cfg->eps);
    if (eps > 0.0) cfg->eps = (float)eps;

    const TriPiJson *ps = tripi_json_get(root, "patch_size");
    if (ps && ps->type == TRIPI_JSON_ARRAY && ps->v.arr.len == 3u) {
        cfg->patch_t = (int)ps->v.arr.items[0]->v.num;
        cfg->patch_h = (int)ps->v.arr.items[1]->v.num;
        cfg->patch_w = (int)ps->v.arr.items[2]->v.num;
    }
    tripi_json_free(root);
}

static int dit_parse_block_key(const char *name, int *out_blk, const char **out_sub) {
    static const char PFX[] = "blocks.";
    size_t plen = sizeof(PFX) - 1u;
    if (strncmp(name, PFX, plen) != 0) return -1;
    const char *p = name + plen;
    if (!isdigit((unsigned char)*p)) return -1;
    char *endp = NULL;
    long idx = strtol(p, &endp, 10);
    if (!endp || *endp != '.' || idx < 0 || idx > 512) return -1;
    *out_blk = (int)idx;
    *out_sub = endp + 1;
    return 0;
}

TriPiWan21Dit *tripi_wan21_dit_load(const char *model_or_dit_dir,
                                    int n_threads,
                                    char *err,
                                    size_t err_cap) {
    if (!model_or_dit_dir || !model_or_dit_dir[0]) {
        w21_set_err(err, err_cap, "Wan21 DiT path is empty");
        return NULL;
    }

    char dit_dir[1024]  = {0};
    char cfg_path[1056] = {0};
    if (w21_dir_exists(model_or_dit_dir)) {
        char probe[1024];
        snprintf(probe, sizeof(probe), "%s/transformer", model_or_dit_dir);
        if (w21_dir_exists(probe)) {
            snprintf(dit_dir, sizeof(dit_dir), "%s", probe);
        } else {
            snprintf(dit_dir, sizeof(dit_dir), "%s", model_or_dit_dir);
        }
        snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", dit_dir);
    } else if (w21_file_exists(model_or_dit_dir)) {
        snprintf(dit_dir, sizeof(dit_dir), "%s", model_or_dit_dir);
        const char *sl = strrchr(model_or_dit_dir, '/');
        if (sl) {
            snprintf(cfg_path, sizeof(cfg_path), "%.*s/config.json",
                     (int)(sl - model_or_dit_dir), model_or_dit_dir);
        }
    } else {
        w21_set_err(err, err_cap, "Wan21 DiT path does not exist: %s", model_or_dit_dir);
        return NULL;
    }

    WanShardList shards;
    if (shard_list_discover(dit_dir, &shards, err, err_cap) != 0) return NULL;

    TriPiWan21Dit *dit = (TriPiWan21Dit *)calloc(1u, sizeof(*dit));
    if (!dit) {
        shard_list_free(&shards);
        w21_set_err(err, err_cap, "OOM allocating TriPiWan21Dit");
        return NULL;
    }
    dit_config_default(&dit->cfg);
    parse_dit_config_json(cfg_path, &dit->cfg);

    dit->dim = dit->cfg.num_attention_heads * dit->cfg.attention_head_dim;
    if (dit->dim <= 0 || dit->cfg.num_layers <= 0 || dit->cfg.ffn_dim <= 0 ||
        dit->cfg.patch_t <= 0 || dit->cfg.patch_h <= 0 || dit->cfg.patch_w <= 0) {
        shard_list_free(&shards);
        tripi_wan21_dit_free(dit);
        w21_set_err(err, err_cap, "invalid Wan21 DiT config dimensions");
        return NULL;
    }

    const TriPiCpuTopo *topo = tripi_cpu_topo();
    if (n_threads <= 0) {
        dit->n_threads = (topo && topo->valid) ? 8 : 4;
    } else {
        dit->n_threads = n_threads;
    }
    if (dit->n_threads > TRIPI_EXEC_MAX_THREADS) dit->n_threads = TRIPI_EXEC_MAX_THREADS;
    dit->caller_cpu = (topo && topo->valid) ? topo->big[0] : -1;
    if (dit->n_threads > 1) {
        TriPiExecutorConfig ecfg;
        tripi_executor_config_default(&ecfg);
        ecfg.n_threads  = dit->n_threads;
        ecfg.pin_caller = false;
        int big_cpus[8];
        if (topo && topo->valid && dit->n_threads <= 8) {
            for (int i = 0; i < dit->n_threads; i++) big_cpus[i] = topo->big[i];
            ecfg.cpu_ids = big_cpus;
        }
        dit->exec = tripi_executor_create(&ecfg);
    }

    dit->blocks = (WanDitBlockW *)calloc((size_t)dit->cfg.num_layers, sizeof(WanDitBlockW));
    dit->shards = (TriPiSafetensors **)calloc((size_t)shards.count, sizeof(TriPiSafetensors *));
    if (!dit->blocks || !dit->shards) {
        shard_list_free(&shards);
        tripi_wan21_dit_free(dit);
        w21_set_err(err, err_cap, "OOM allocating DiT blocks");
        return NULL;
    }

    const int D     = dit->dim;
    const int FF    = dit->cfg.ffn_dim;
    const int p_in  = dit->cfg.in_channels  * dit->cfg.patch_t * dit->cfg.patch_h * dit->cfg.patch_w;
    const int p_out = dit->cfg.out_channels * dit->cfg.patch_t * dit->cfg.patch_h * dit->cfg.patch_w;
    uint64_t bytes_acc = 0u;

    /* Retain only shards with borrowed zero-copy BF16 weights; close F32-only shards immediately. */
    TriPiExecAffGuard load_aff;
    memset(&load_aff, 0, sizeof(load_aff));
    if (dit->caller_cpu >= 0) tripi_executor_aff_guard_enter(dit->caller_cpu, &load_aff);

    for (int si = 0; si < shards.count; si++) {
        TriPiSafetensors *st = tripi_st_open(shards.paths[si], err, err_cap);
        if (!st) {
            if (load_aff.active) tripi_executor_aff_guard_leave(&load_aff);
            shard_list_free(&shards);
            tripi_wan21_dit_free(dit);
            return NULL;
        }
        bool keep_shard = false;
        uint64_t nt = tripi_st_num_tensors(st);
        for (uint64_t ti = 0u; ti < nt; ti++) {
            const TriPiStTensor *t = tripi_st_tensor_at(st, ti);
            if (!t || !t->name) continue;
            int rc = 0;
            const char *n = t->name;
            if (strcmp(n, "patch_embedding.weight") == 0)
                rc = bf16_linear_load_w(dit->exec, &dit->patch_embedding, t, D, p_in, true, &keep_shard, &bytes_acc, err, err_cap);
            else if (strcmp(n, "patch_embedding.bias") == 0)
                rc = bf16_linear_load_b(&dit->patch_embedding, t, D, &bytes_acc, err, err_cap);
            else if (strcmp(n, "condition_embedder.time_embedder.linear_1.weight") == 0)
                rc = bf16_linear_load_w(dit->exec, &dit->time_lin1, t, D, dit->cfg.freq_dim, true, &keep_shard, &bytes_acc, err, err_cap);
            else if (strcmp(n, "condition_embedder.time_embedder.linear_1.bias") == 0)
                rc = bf16_linear_load_b(&dit->time_lin1, t, D, &bytes_acc, err, err_cap);
            else if (strcmp(n, "condition_embedder.time_embedder.linear_2.weight") == 0)
                rc = bf16_linear_load_w(dit->exec, &dit->time_lin2, t, D, D, true, &keep_shard, &bytes_acc, err, err_cap);
            else if (strcmp(n, "condition_embedder.time_embedder.linear_2.bias") == 0)
                rc = bf16_linear_load_b(&dit->time_lin2, t, D, &bytes_acc, err, err_cap);
            else if (strcmp(n, "condition_embedder.time_proj.weight") == 0)
                rc = bf16_linear_load_w(dit->exec, &dit->time_proj, t, 6 * D, D, true, &keep_shard, &bytes_acc, err, err_cap);
            else if (strcmp(n, "condition_embedder.time_proj.bias") == 0)
                rc = bf16_linear_load_b(&dit->time_proj, t, 6 * D, &bytes_acc, err, err_cap);
            else if (strcmp(n, "condition_embedder.text_embedder.linear_1.weight") == 0)
                rc = bf16_linear_load_w(dit->exec, &dit->text_lin1, t, D, dit->cfg.text_dim, true, &keep_shard, &bytes_acc, err, err_cap);
            else if (strcmp(n, "condition_embedder.text_embedder.linear_1.bias") == 0)
                rc = bf16_linear_load_b(&dit->text_lin1, t, D, &bytes_acc, err, err_cap);
            else if (strcmp(n, "condition_embedder.text_embedder.linear_2.weight") == 0)
                rc = bf16_linear_load_w(dit->exec, &dit->text_lin2, t, D, D, true, &keep_shard, &bytes_acc, err, err_cap);
            else if (strcmp(n, "condition_embedder.text_embedder.linear_2.bias") == 0)
                rc = bf16_linear_load_b(&dit->text_lin2, t, D, &bytes_acc, err, err_cap);
            else if (strcmp(n, "scale_shift_table") == 0) {
                free(dit->scale_shift_table);
                dit->scale_shift_table = load_vec_f32(t, 2 * D, &bytes_acc, err, err_cap);
                if (!dit->scale_shift_table) rc = -1;
            } else if (strcmp(n, "proj_out.weight") == 0)
                rc = bf16_linear_load_w(dit->exec, &dit->proj_out, t, p_out, D, true, &keep_shard, &bytes_acc, err, err_cap);
            else if (strcmp(n, "proj_out.bias") == 0)
                rc = bf16_linear_load_b(&dit->proj_out, t, p_out, &bytes_acc, err, err_cap);
            else {
                int bidx = -1;
                const char *sub = NULL;
                if (dit_parse_block_key(n, &bidx, &sub) == 0 &&
                    bidx >= 0 && bidx < dit->cfg.num_layers) {
                    WanDitBlockW *B = &dit->blocks[bidx];
                    if (strcmp(sub, "attn1.to_q.weight") == 0)
                        rc = bf16_linear_load_w(dit->exec, &B->a1_q, t, D, D, true, &keep_shard, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "attn1.to_q.bias") == 0)
                        rc = bf16_linear_load_b(&B->a1_q, t, D, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "attn1.to_k.weight") == 0)
                        rc = bf16_linear_load_w(dit->exec, &B->a1_k, t, D, D, true, &keep_shard, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "attn1.to_k.bias") == 0)
                        rc = bf16_linear_load_b(&B->a1_k, t, D, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "attn1.to_v.weight") == 0)
                        rc = bf16_linear_load_w(dit->exec, &B->a1_v, t, D, D, true, &keep_shard, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "attn1.to_v.bias") == 0)
                        rc = bf16_linear_load_b(&B->a1_v, t, D, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "attn1.to_out.0.weight") == 0)
                        rc = bf16_linear_load_w(dit->exec, &B->a1_out, t, D, D, true, &keep_shard, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "attn1.to_out.0.bias") == 0)
                        rc = bf16_linear_load_b(&B->a1_out, t, D, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "attn1.norm_q.weight") == 0) {
                        free(B->a1_norm_q);
                        B->a1_norm_q = load_vec_f32(t, D, &bytes_acc, err, err_cap);
                        if (!B->a1_norm_q) rc = -1;
                    } else if (strcmp(sub, "attn1.norm_k.weight") == 0) {
                        free(B->a1_norm_k);
                        B->a1_norm_k = load_vec_f32(t, D, &bytes_acc, err, err_cap);
                        if (!B->a1_norm_k) rc = -1;
                    } else if (strcmp(sub, "norm2.weight") == 0) {
                        free(B->norm2_w);
                        B->norm2_w = load_vec_f32(t, D, &bytes_acc, err, err_cap);
                        if (!B->norm2_w) rc = -1;
                    } else if (strcmp(sub, "norm2.bias") == 0) {
                        free(B->norm2_b);
                        B->norm2_b = load_vec_f32(t, D, &bytes_acc, err, err_cap);
                        if (!B->norm2_b) rc = -1;
                    } else if (strcmp(sub, "attn2.to_q.weight") == 0)
                        rc = bf16_linear_load_w(dit->exec, &B->a2_q, t, D, D, true, &keep_shard, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "attn2.to_q.bias") == 0)
                        rc = bf16_linear_load_b(&B->a2_q, t, D, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "attn2.to_k.weight") == 0)
                        rc = bf16_linear_load_w(dit->exec, &B->a2_k, t, D, D, true, &keep_shard, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "attn2.to_k.bias") == 0)
                        rc = bf16_linear_load_b(&B->a2_k, t, D, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "attn2.to_v.weight") == 0)
                        rc = bf16_linear_load_w(dit->exec, &B->a2_v, t, D, D, true, &keep_shard, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "attn2.to_v.bias") == 0)
                        rc = bf16_linear_load_b(&B->a2_v, t, D, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "attn2.to_out.0.weight") == 0)
                        rc = bf16_linear_load_w(dit->exec, &B->a2_out, t, D, D, true, &keep_shard, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "attn2.to_out.0.bias") == 0)
                        rc = bf16_linear_load_b(&B->a2_out, t, D, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "attn2.norm_q.weight") == 0) {
                        free(B->a2_norm_q);
                        B->a2_norm_q = load_vec_f32(t, D, &bytes_acc, err, err_cap);
                        if (!B->a2_norm_q) rc = -1;
                    } else if (strcmp(sub, "attn2.norm_k.weight") == 0) {
                        free(B->a2_norm_k);
                        B->a2_norm_k = load_vec_f32(t, D, &bytes_acc, err, err_cap);
                        if (!B->a2_norm_k) rc = -1;
                    } else if (strcmp(sub, "ffn.net.0.proj.weight") == 0)
                        rc = bf16_linear_load_w(dit->exec, &B->ff_0, t, FF, D, true, &keep_shard, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "ffn.net.0.proj.bias") == 0)
                        rc = bf16_linear_load_b(&B->ff_0, t, FF, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "ffn.net.2.weight") == 0)
                        rc = bf16_linear_load_w(dit->exec, &B->ff_2, t, D, FF, true, &keep_shard, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "ffn.net.2.bias") == 0)
                        rc = bf16_linear_load_b(&B->ff_2, t, D, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "scale_shift_table") == 0) {
                        free(B->scale_shift_table);
                        B->scale_shift_table = load_vec_f32(t, 6 * D, &bytes_acc, err, err_cap);
                        if (!B->scale_shift_table) rc = -1;
                    }
                }
            }
            if (rc != 0) {
                tripi_st_close(st);
                if (load_aff.active) tripi_executor_aff_guard_leave(&load_aff);
                shard_list_free(&shards);
                tripi_wan21_dit_free(dit);
                return NULL;
            }
        }
        if (keep_shard) dit->shards[dit->n_shards++] = st;
        else tripi_st_close(st);
    }
    if (load_aff.active) tripi_executor_aff_guard_leave(&load_aff);
    shard_list_free(&shards);

    /* Verify all required DiT tensors loaded */
    if (!dit->patch_embedding.w_bf16 || !dit->time_lin1.w_bf16 || !dit->time_lin2.w_bf16 ||
        !dit->time_proj.w_bf16 || !dit->text_lin1.w_bf16 || !dit->text_lin2.w_bf16 ||
        !dit->scale_shift_table || !dit->proj_out.w_bf16) {
        w21_set_err(err, err_cap, "Wan21 DiT checkpoint missing non-block required weights");
        tripi_wan21_dit_free(dit);
        return NULL;
    }
    for (int i = 0; i < dit->cfg.num_layers; i++) {
        WanDitBlockW *B = &dit->blocks[i];
        if (!B->a1_q.w_bf16 || !B->a1_k.w_bf16 || !B->a1_v.w_bf16 || !B->a1_out.w_bf16 ||
            !B->a1_norm_q || !B->a1_norm_k || !B->norm2_w || !B->norm2_b ||
            !B->a2_q.w_bf16 || !B->a2_k.w_bf16 || !B->a2_v.w_bf16 || !B->a2_out.w_bf16 ||
            !B->a2_norm_q || !B->a2_norm_k || !B->ff_0.w_bf16 || !B->ff_2.w_bf16 ||
            !B->scale_shift_table) {
            w21_set_err(err, err_cap, "Wan21 DiT checkpoint incomplete at blocks.%d", i);
            tripi_wan21_dit_free(dit);
            return NULL;
        }
    }

    dit->total_weight_bytes = bytes_acc;
    return dit;
}

void tripi_wan21_dit_free(TriPiWan21Dit *dit) {
    if (!dit) return;
    if (dit->exec) tripi_executor_destroy(dit->exec);
    bf16_linear_free(&dit->patch_embedding);
    bf16_linear_free(&dit->time_lin1);
    bf16_linear_free(&dit->time_lin2);
    bf16_linear_free(&dit->time_proj);
    bf16_linear_free(&dit->text_lin1);
    bf16_linear_free(&dit->text_lin2);
    free(dit->scale_shift_table);
    bf16_linear_free(&dit->proj_out);
    if (dit->blocks) {
        for (int i = 0; i < dit->cfg.num_layers; i++) {
            WanDitBlockW *B = &dit->blocks[i];
            bf16_linear_free(&B->a1_q); bf16_linear_free(&B->a1_k);
            bf16_linear_free(&B->a1_v); bf16_linear_free(&B->a1_out);
            free(B->a1_norm_q); free(B->a1_norm_k);
            free(B->norm2_w);   free(B->norm2_b);
            bf16_linear_free(&B->a2_q); bf16_linear_free(&B->a2_k);
            bf16_linear_free(&B->a2_v); bf16_linear_free(&B->a2_out);
            free(B->a2_norm_q); free(B->a2_norm_k);
            bf16_linear_free(&B->ff_0); bf16_linear_free(&B->ff_2);
            free(B->scale_shift_table);
        }
        free(dit->blocks);
    }
    if (dit->shards) {
        for (int i = 0; i < dit->n_shards; i++) tripi_st_close(dit->shards[i]);
        free(dit->shards);
    }
    free(dit);
}

void tripi_wan21_dit_get_config(const TriPiWan21Dit *dit, TriPiWan21DitConfig *out) {
    if (!dit || !out) return;
    *out = dit->cfg;
}

uint64_t tripi_wan21_dit_weight_bytes(const TriPiWan21Dit *dit) {
    return dit ? dit->total_weight_bytes : 0u;
}

/* ============================================================================
 * 3D Factorized RoPE, FlowMatch Sigmas, Tiled Online SDPA & DiT Forward
 * ============================================================================ */

void tripi_wan21_flow_sigmas(int steps, float flow_shift, float *sigmas_out) {
    if (!sigmas_out || steps <= 0) return;
    double shift = (flow_shift > 0.0f) ? (double)flow_shift : 3.0;
    /* Match UniPCMultistepScheduler(use_flow_sigmas=True, flow_shift=3.0, num_train_timesteps=1000) */
    const double s_max = 1.0;
    const double s_min = 1.0 / 1000.0;
    for (int i = 0; i < steps; i++) {
        double frac = (steps > 1) ? ((double)i / (double)steps) : 0.0;
        double s = s_max - frac * (s_max - s_min);
        s = (shift * s) / (1.0 + (shift - 1.0) * s);
        sigmas_out[i] = (float)s;
    }
    sigmas_out[steps] = 0.0f;
}

void tripi_wan21_rope_3d_precompute(int t_p, int h_p, int w_p,
                                    int head_dim, float theta,
                                    float *cos_out, float *sin_out) {
    if (!cos_out || !sin_out || t_p <= 0 || h_p <= 0 || w_p <= 0 || head_dim < 2) return;
    double th = (theta > 0.0f) ? (double)theta : 10000.0;
    int half = head_dim / 2;
    /* WanRotaryPosEmbed split: d_t = d - 4*(d//6), d_h = 2*(d//6), d_w = 2*(d//6) */
    int d_h = 2 * (head_dim / 6);
    int d_w = 2 * (head_dim / 6);
    int d_t = head_dim - d_h - d_w;
    int ht = d_t / 2, hh = d_h / 2, hw = d_w / 2;

    double *inv_t = (double *)malloc((size_t)(ht > 0 ? ht : 1) * sizeof(double));
    double *inv_h = (double *)malloc((size_t)(hh > 0 ? hh : 1) * sizeof(double));
    double *inv_w = (double *)malloc((size_t)(hw > 0 ? hw : 1) * sizeof(double));
    if (!inv_t || !inv_h || !inv_w) { free(inv_t); free(inv_h); free(inv_w); return; }

    for (int i = 0; i < ht; i++) inv_t[i] = 1.0 / pow(th, (double)(2 * i) / (double)d_t);
    for (int i = 0; i < hh; i++) inv_h[i] = 1.0 / pow(th, (double)(2 * i) / (double)d_h);
    for (int i = 0; i < hw; i++) inv_w[i] = 1.0 / pow(th, (double)(2 * i) / (double)d_w);

    size_t idx = 0u;
    for (int t = 0; t < t_p; t++) {
        for (int h = 0; h < h_p; h++) {
            for (int w = 0; w < w_p; w++) {
                float *cr = cos_out + idx * (size_t)half;
                float *sr = sin_out + idx * (size_t)half;
                int off = 0;
                for (int i = 0; i < ht; i++, off++) {
                    double a = (double)t * inv_t[i];
                    cr[off] = (float)cos(a);
                    sr[off] = (float)sin(a);
                }
                for (int i = 0; i < hh; i++, off++) {
                    double a = (double)h * inv_h[i];
                    cr[off] = (float)cos(a);
                    sr[off] = (float)sin(a);
                }
                for (int i = 0; i < hw; i++, off++) {
                    double a = (double)w * inv_w[i];
                    cr[off] = (float)cos(a);
                    sr[off] = (float)sin(a);
                }
                idx++;
            }
        }
    }
    free(inv_t); free(inv_h); free(inv_w);
}

static void wan_timestep_sinusoidal(float t_val, int freq_dim, float *out) {
    int half = freq_dim / 2;
    const double log_max = log(10000.0);
    for (int i = 0; i < half; i++) {
        double freq = exp(-log_max * (double)i / (double)half);
        double ang = (double)t_val * freq;
        /* flip_sin_to_cos=True in Diffusers Timesteps */
        out[i]        = (float)cos(ang);
        out[half + i] = (float)sin(ang);
    }
    if ((freq_dim & 1) != 0) out[freq_dim - 1] = 0.0f;
}

/* Head-major KV transpose: [Nk, nh * hd] -> [nh, Nk, hd] for contiguous Flash SDPA */
typedef struct {
    const float *K;
    const float *V;
    float       *K_hm;
    float       *V_hm;
    int          Nk;
    int          nh;
    int          hd;
} W21KvHmCtx;

static void w21_kv_transpose_hm_task(int tid, int nt, void *arg) {
    const W21KvHmCtx *c = (const W21KvHmCtx *)arg;
    const int dim = c->nh * c->hd;
    const int n_chunks = (c->Nk + 15) / 16;
    const int total = c->nh * n_chunks;
    if (total <= 0) return;
    const int w0 = (tid * total) / nt;
    const int w1 = ((tid + 1) * total) / nt;
    for (int w = w0; w < w1; w++) {
        int h = w / n_chunks;
        int cb = w % n_chunks;
        int j0 = cb * 16;
        int j1 = (j0 + 16 < c->Nk) ? (j0 + 16) : c->Nk;
        float *kd = c->K_hm + ((size_t)h * (size_t)c->Nk + (size_t)j0) * (size_t)c->hd;
        float *vd = c->V_hm + ((size_t)h * (size_t)c->Nk + (size_t)j0) * (size_t)c->hd;
        for (int j = j0; j < j1; j++, kd += c->hd, vd += c->hd) {
            size_t soff = (size_t)j * (size_t)dim + (size_t)h * (size_t)c->hd;
            memcpy(kd, c->K + soff, (size_t)c->hd * sizeof(float));
            memcpy(vd, c->V + soff, (size_t)c->hd * sizeof(float));
        }
    }
}

static void run_w21_kv_transpose_hm(TriPiExecutor *exec,
                                    const float *K, const float *V,
                                    float *K_hm, float *V_hm,
                                    int Nk, int nh, int hd) {
    W21KvHmCtx ctx = { K, V, K_hm, V_hm, Nk, nh, hd };
    if (exec && (size_t)Nk * (size_t)nh * (size_t)hd >= 16384u) {
        tripi_executor_dispatch(exec, w21_kv_transpose_hm_task, &ctx);
    } else {
        w21_kv_transpose_hm_task(0, 1, &ctx);
    }
}

/* 2D-blocked multi-query (BQ=4, BK=64) head-major Flash SDPA with vectorized fast_exp
 * and register-blocked 4x4 Q@K^T + 4x8 P@V (zero O(N^2) allocation, zero malloc for hd<=128). */
typedef struct {
    const float *Q;    /* [Nq, nh * hd] */
    const float *K_hm; /* [nh, Nk, hd] */
    const float *V_hm; /* [nh, Nk, hd] */
    float       *O;    /* [Nq, nh * hd] */
    int          Nq;
    int          Nk;
    int                  nh;
    int                  hd;
    float                scale;
    _Atomic int         *oom;
    const TriPiExecutor *exec;
} WanSdpaHmCtx;

static void wan_sdpa_hm_task(int tid, int nt, void *arg) {
    const WanSdpaHmCtx *c = (const WanSdpaHmCtx *)arg;
    const int Nq = c->Nq;
    const int Nk = c->Nk;
    const int nh = c->nh;
    const int hd = c->hd;
    if (Nq <= 0 || Nk <= 0 || nh <= 0 || hd <= 0) return;

    const int dim  = nh * hd;
    const int n_qb = (Nq + 3) / 4;
    const int total_qb = nh * n_qb;
    int qb0 = 0, qb1 = 0;
    if (c->exec) tripi_executor_split_range(c->exec, tid, nt, total_qb, 1, &qb0, &qb1);
    else { qb0 = (tid * total_qb) / nt; qb1 = ((tid + 1) * total_qb) / nt; }
    if (qb0 >= qb1) return;

    float acc_stack[4 * 128];
    float *acc = (hd <= 128) ? acc_stack : (float *)malloc((size_t)4u * (size_t)hd * sizeof(float));
    if (!acc) {
        if (c->oom) atomic_store_explicit(c->oom, 1, memory_order_relaxed);
        return;
    }

    float scores[4][64];
    for (int task = qb0; task < qb1; task++) {
        int h  = task / n_qb;
        int i0 = (task % n_qb) * 4;
        int qc = (Nq - i0 < 4) ? (Nq - i0) : 4;

        const float *q0 = c->Q + (size_t)(i0 + 0) * (size_t)dim + (size_t)h * (size_t)hd;
        const float *q1 = (qc > 1) ? (q0 + dim) : q0;
        const float *q2 = (qc > 2) ? (q0 + 2 * dim) : q0;
        const float *q3 = (qc > 3) ? (q0 + 3 * dim) : q0;

        const float *Kh = c->K_hm + (size_t)h * (size_t)Nk * (size_t)hd;
        const float *Vh = c->V_hm + (size_t)h * (size_t)Nk * (size_t)hd;

        float m_cur[4] = { -1e30f, -1e30f, -1e30f, -1e30f };
        float l_cur[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        memset(acc, 0, (size_t)qc * (size_t)hd * sizeof(float));

        for (int j0 = 0; j0 < Nk; j0 += 64) {
            int jb = (Nk - j0 < 64) ? (Nk - j0) : 64;
            float tmax[4] = { -1e30f, -1e30f, -1e30f, -1e30f };

            /* Step 1: 4x4 register-blocked Q @ K^T * scale */
            int jj = 0;
#if WAN21_HAS_NEON
            float32x4_t vscale = vdupq_n_f32(c->scale);
            for (; jj + 4 <= jb; jj += 4) {
                const float *k0 = Kh + (size_t)(j0 + jj + 0) * (size_t)hd;
                const float *k1 = Kh + (size_t)(j0 + jj + 1) * (size_t)hd;
                const float *k2 = Kh + (size_t)(j0 + jj + 2) * (size_t)hd;
                const float *k3 = Kh + (size_t)(j0 + jj + 3) * (size_t)hd;

                float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
                float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
                float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
                float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);

                int d = 0;
                for (; d + 4 <= hd; d += 4) {
                    float32x4_t vq0 = vld1q_f32(q0 + d), vq1 = vld1q_f32(q1 + d);
                    float32x4_t vq2 = vld1q_f32(q2 + d), vq3 = vld1q_f32(q3 + d);
                    float32x4_t vk0 = vld1q_f32(k0 + d), vk1 = vld1q_f32(k1 + d);
                    float32x4_t vk2 = vld1q_f32(k2 + d), vk3 = vld1q_f32(k3 + d);

                    c00 = vfmaq_f32(c00, vq0, vk0); c01 = vfmaq_f32(c01, vq0, vk1);
                    c02 = vfmaq_f32(c02, vq0, vk2); c03 = vfmaq_f32(c03, vq0, vk3);
                    c10 = vfmaq_f32(c10, vq1, vk0); c11 = vfmaq_f32(c11, vq1, vk1);
                    c12 = vfmaq_f32(c12, vq1, vk2); c13 = vfmaq_f32(c13, vq1, vk3);
                    c20 = vfmaq_f32(c20, vq2, vk0); c21 = vfmaq_f32(c21, vq2, vk1);
                    c22 = vfmaq_f32(c22, vq2, vk2); c23 = vfmaq_f32(c23, vq2, vk3);
                    c30 = vfmaq_f32(c30, vq3, vk0); c31 = vfmaq_f32(c31, vq3, vk1);
                    c32 = vfmaq_f32(c32, vq3, vk2); c33 = vfmaq_f32(c33, vq3, vk3);
                }

                float32x4_t s0 = vpaddq_f32(vpaddq_f32(c00, c01), vpaddq_f32(c02, c03));
                float32x4_t s1 = vpaddq_f32(vpaddq_f32(c10, c11), vpaddq_f32(c12, c13));
                float32x4_t s2 = vpaddq_f32(vpaddq_f32(c20, c21), vpaddq_f32(c22, c23));
                float32x4_t s3 = vpaddq_f32(vpaddq_f32(c30, c31), vpaddq_f32(c32, c33));

                if (d < hd) {
                    float t0[4], t1[4], t2[4], t3[4];
                    vst1q_f32(t0, s0); vst1q_f32(t1, s1); vst1q_f32(t2, s2); vst1q_f32(t3, s3);
                    for (; d < hd; d++) {
                        float xk0 = k0[d], xk1 = k1[d], xk2 = k2[d], xk3 = k3[d];
                        t0[0] += q0[d]*xk0; t0[1] += q0[d]*xk1; t0[2] += q0[d]*xk2; t0[3] += q0[d]*xk3;
                        t1[0] += q1[d]*xk0; t1[1] += q1[d]*xk1; t1[2] += q1[d]*xk2; t1[3] += q1[d]*xk3;
                        t2[0] += q2[d]*xk0; t2[1] += q2[d]*xk1; t2[2] += q2[d]*xk2; t2[3] += q2[d]*xk3;
                        t3[0] += q3[d]*xk0; t3[1] += q3[d]*xk1; t3[2] += q3[d]*xk2; t3[3] += q3[d]*xk3;
                    }
                    s0 = vld1q_f32(t0); s1 = vld1q_f32(t1); s2 = vld1q_f32(t2); s3 = vld1q_f32(t3);
                }
                s0 = vmulq_f32(s0, vscale); s1 = vmulq_f32(s1, vscale);
                s2 = vmulq_f32(s2, vscale); s3 = vmulq_f32(s3, vscale);
                vst1q_f32(scores[0] + jj, s0);
                vst1q_f32(scores[1] + jj, s1);
                vst1q_f32(scores[2] + jj, s2);
                vst1q_f32(scores[3] + jj, s3);
                float m0 = vmaxvq_f32(s0), m1 = vmaxvq_f32(s1);
                float m2 = vmaxvq_f32(s2), m3 = vmaxvq_f32(s3);
                if (jj == 0 || m0 > tmax[0]) tmax[0] = m0;
                if (jj == 0 || m1 > tmax[1]) tmax[1] = m1;
                if (jj == 0 || m2 > tmax[2]) tmax[2] = m2;
                if (jj == 0 || m3 > tmax[3]) tmax[3] = m3;
            }
#endif
            for (; jj < jb; jj++) {
                const float *kj = Kh + (size_t)(j0 + jj) * (size_t)hd;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                int d = 0;
#if WAN21_HAS_NEON
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                for (; d + 4 <= hd; d += 4) {
                    float32x4_t vk = vld1q_f32(kj + d);
                    a0 = vfmaq_f32(a0, vld1q_f32(q0 + d), vk);
                    a1 = vfmaq_f32(a1, vld1q_f32(q1 + d), vk);
                    a2 = vfmaq_f32(a2, vld1q_f32(q2 + d), vk);
                    a3 = vfmaq_f32(a3, vld1q_f32(q3 + d), vk);
                }
                d0 = vaddvq_f32(a0); d1 = vaddvq_f32(a1); d2 = vaddvq_f32(a2); d3 = vaddvq_f32(a3);
#endif
                for (; d < hd; d++) {
                    float xk = kj[d];
                    d0 += q0[d] * xk; d1 += q1[d] * xk; d2 += q2[d] * xk; d3 += q3[d] * xk;
                }
                float v0 = d0 * c->scale, v1 = d1 * c->scale, v2 = d2 * c->scale, v3 = d3 * c->scale;
                scores[0][jj] = v0; scores[1][jj] = v1; scores[2][jj] = v2; scores[3][jj] = v3;
                if (jj == 0 || v0 > tmax[0]) tmax[0] = v0;
                if (jj == 0 || v1 > tmax[1]) tmax[1] = v1;
                if (jj == 0 || v2 > tmax[2]) tmax[2] = v2;
                if (jj == 0 || v3 > tmax[3]) tmax[3] = v3;
            }

            /* Step 2: Online softmax rescale + vectorized fast_exp */
            for (int q = 0; q < qc; q++) {
                float m_new = (j0 == 0) ? tmax[q] : ((tmax[q] > m_cur[q]) ? tmax[q] : m_cur[q]);
                if (j0 > 0 && m_new > m_cur[q]) {
                    float corr = expf(m_cur[q] - m_new);
                    l_cur[q] *= corr;
                    float *aq = acc + (size_t)q * (size_t)hd;
                    int d = 0;
#if WAN21_HAS_NEON
                    float32x4_t vc = vdupq_n_f32(corr);
                    for (; d + 4 <= hd; d += 4) vst1q_f32(aq + d, vmulq_f32(vld1q_f32(aq + d), vc));
#endif
                    for (; d < hd; d++) aq[d] *= corr;
                }
                m_cur[q] = m_new;

                float tsum = 0.0f;
                int k = 0;
#if WAN21_HAS_NEON
                float32x4_t vm = vdupq_n_f32(m_cur[q]);
                float32x4_t vs = vdupq_n_f32(0.0f);
                for (; k + 4 <= jb; k += 4) {
                    float32x4_t ew = tripi_fast_exp_f32x4(vsubq_f32(vld1q_f32(scores[q] + k), vm));
                    vst1q_f32(scores[q] + k, ew);
                    vs = vaddq_f32(vs, ew);
                }
                tsum = vaddvq_f32(vs);
#endif
                for (; k < jb; k++) {
                    float ew = expf(scores[q][k] - m_cur[q]);
                    scores[q][k] = ew;
                    tsum += ew;
                }
                l_cur[q] += tsum;
            }
            /* Zero unused query weights for safe 4-query P@V microkernel */
            for (int q = qc; q < 4; q++) memset(scores[q], 0, (size_t)jb * sizeof(float));

            /* Step 3: Register-resident 4-query P @ V */
            int d = 0;
#if WAN21_HAS_NEON
            float *a0 = acc + (size_t)0 * (size_t)hd;
            float *a1 = (qc > 1) ? (acc + (size_t)1 * (size_t)hd) : a0;
            float *a2 = (qc > 2) ? (acc + (size_t)2 * (size_t)hd) : a0;
            float *a3 = (qc > 3) ? (acc + (size_t)3 * (size_t)hd) : a0;
            for (; d + 8 <= hd; d += 8) {
                float32x4_t o0a = vld1q_f32(a0 + d), o0b = vld1q_f32(a0 + d + 4);
                float32x4_t o1a = (qc > 1) ? vld1q_f32(a1 + d) : vdupq_n_f32(0.0f);
                float32x4_t o1b = (qc > 1) ? vld1q_f32(a1 + d + 4) : vdupq_n_f32(0.0f);
                float32x4_t o2a = (qc > 2) ? vld1q_f32(a2 + d) : vdupq_n_f32(0.0f);
                float32x4_t o2b = (qc > 2) ? vld1q_f32(a2 + d + 4) : vdupq_n_f32(0.0f);
                float32x4_t o3a = (qc > 3) ? vld1q_f32(a3 + d) : vdupq_n_f32(0.0f);
                float32x4_t o3b = (qc > 3) ? vld1q_f32(a3 + d + 4) : vdupq_n_f32(0.0f);

                int k = 0;
                for (; k + 4 <= jb; k += 4) {
                    float32x4_t pw0 = vld1q_f32(scores[0] + k);
                    float32x4_t pw1 = vld1q_f32(scores[1] + k);
                    float32x4_t pw2 = vld1q_f32(scores[2] + k);
                    float32x4_t pw3 = vld1q_f32(scores[3] + k);

                    const float *vk0 = Vh + (size_t)(j0 + k + 0) * (size_t)hd + d;
                    float32x4_t va = vld1q_f32(vk0), vb = vld1q_f32(vk0 + 4);
                    o0a = vfmaq_laneq_f32(o0a, va, pw0, 0); o0b = vfmaq_laneq_f32(o0b, vb, pw0, 0);
                    o1a = vfmaq_laneq_f32(o1a, va, pw1, 0); o1b = vfmaq_laneq_f32(o1b, vb, pw1, 0);
                    o2a = vfmaq_laneq_f32(o2a, va, pw2, 0); o2b = vfmaq_laneq_f32(o2b, vb, pw2, 0);
                    o3a = vfmaq_laneq_f32(o3a, va, pw3, 0); o3b = vfmaq_laneq_f32(o3b, vb, pw3, 0);

                    const float *vk1 = Vh + (size_t)(j0 + k + 1) * (size_t)hd + d;
                    va = vld1q_f32(vk1); vb = vld1q_f32(vk1 + 4);
                    o0a = vfmaq_laneq_f32(o0a, va, pw0, 1); o0b = vfmaq_laneq_f32(o0b, vb, pw0, 1);
                    o1a = vfmaq_laneq_f32(o1a, va, pw1, 1); o1b = vfmaq_laneq_f32(o1b, vb, pw1, 1);
                    o2a = vfmaq_laneq_f32(o2a, va, pw2, 1); o2b = vfmaq_laneq_f32(o2b, vb, pw2, 1);
                    o3a = vfmaq_laneq_f32(o3a, va, pw3, 1); o3b = vfmaq_laneq_f32(o3b, vb, pw3, 1);

                    const float *vk2 = Vh + (size_t)(j0 + k + 2) * (size_t)hd + d;
                    va = vld1q_f32(vk2); vb = vld1q_f32(vk2 + 4);
                    o0a = vfmaq_laneq_f32(o0a, va, pw0, 2); o0b = vfmaq_laneq_f32(o0b, vb, pw0, 2);
                    o1a = vfmaq_laneq_f32(o1a, va, pw1, 2); o1b = vfmaq_laneq_f32(o1b, vb, pw1, 2);
                    o2a = vfmaq_laneq_f32(o2a, va, pw2, 2); o2b = vfmaq_laneq_f32(o2b, vb, pw2, 2);
                    o3a = vfmaq_laneq_f32(o3a, va, pw3, 2); o3b = vfmaq_laneq_f32(o3b, vb, pw3, 2);

                    const float *vk3 = Vh + (size_t)(j0 + k + 3) * (size_t)hd + d;
                    va = vld1q_f32(vk3); vb = vld1q_f32(vk3 + 4);
                    o0a = vfmaq_laneq_f32(o0a, va, pw0, 3); o0b = vfmaq_laneq_f32(o0b, vb, pw0, 3);
                    o1a = vfmaq_laneq_f32(o1a, va, pw1, 3); o1b = vfmaq_laneq_f32(o1b, vb, pw1, 3);
                    o2a = vfmaq_laneq_f32(o2a, va, pw2, 3); o2b = vfmaq_laneq_f32(o2b, vb, pw2, 3);
                    o3a = vfmaq_laneq_f32(o3a, va, pw3, 3); o3b = vfmaq_laneq_f32(o3b, vb, pw3, 3);
                }
                for (; k < jb; k++) {
                    const float *vk = Vh + (size_t)(j0 + k) * (size_t)hd + d;
                    float32x4_t va = vld1q_f32(vk), vb = vld1q_f32(vk + 4);
                    o0a = vfmaq_n_f32(o0a, va, scores[0][k]); o0b = vfmaq_n_f32(o0b, vb, scores[0][k]);
                    o1a = vfmaq_n_f32(o1a, va, scores[1][k]); o1b = vfmaq_n_f32(o1b, vb, scores[1][k]);
                    o2a = vfmaq_n_f32(o2a, va, scores[2][k]); o2b = vfmaq_n_f32(o2b, vb, scores[2][k]);
                    o3a = vfmaq_n_f32(o3a, va, scores[3][k]); o3b = vfmaq_n_f32(o3b, vb, scores[3][k]);
                }
                vst1q_f32(a0 + d, o0a); vst1q_f32(a0 + d + 4, o0b);
                if (qc > 1) { vst1q_f32(a1 + d, o1a); vst1q_f32(a1 + d + 4, o1b); }
                if (qc > 2) { vst1q_f32(a2 + d, o2a); vst1q_f32(a2 + d + 4, o2b); }
                if (qc > 3) { vst1q_f32(a3 + d, o3a); vst1q_f32(a3 + d + 4, o3b); }
            }
#endif
            for (; d < hd; d++) {
                float s0 = acc[0 * hd + d];
                float s1 = (qc > 1) ? acc[1 * hd + d] : 0.0f;
                float s2 = (qc > 2) ? acc[2 * hd + d] : 0.0f;
                float s3 = (qc > 3) ? acc[3 * hd + d] : 0.0f;
                for (int k = 0; k < jb; k++) {
                    float vv = Vh[(size_t)(j0 + k) * (size_t)hd + (size_t)d];
                    s0 += scores[0][k] * vv;
                    s1 += scores[1][k] * vv;
                    s2 += scores[2][k] * vv;
                    s3 += scores[3][k] * vv;
                }
                acc[0 * hd + d] = s0;
                if (qc > 1) acc[1 * hd + d] = s1;
                if (qc > 2) acc[2 * hd + d] = s2;
                if (qc > 3) acc[3 * hd + d] = s3;
            }
        }

        /* Final normalize and store */
        for (int q = 0; q < qc; q++) {
            float inv_l = (l_cur[q] > 0.0f) ? (1.0f / l_cur[q]) : 0.0f;
            const float *aq = acc + (size_t)q * (size_t)hd;
            float *oi = c->O + (size_t)(i0 + q) * (size_t)dim + (size_t)h * (size_t)hd;
            int d = 0;
#if WAN21_HAS_NEON
            float32x4_t vinv = vdupq_n_f32(inv_l);
            for (; d + 4 <= hd; d += 4) vst1q_f32(oi + d, vmulq_f32(vld1q_f32(aq + d), vinv));
#endif
            for (; d < hd; d++) oi[d] = aq[d] * inv_l;
        }
    }

    if (acc != acc_stack) free(acc);
}

static int run_wan_sdpa_hm(TriPiExecutor *exec,
                           const float *Q, const float *K_hm, const float *V_hm, float *O,
                           int Nq, int Nk, int nh, int hd) {
    _Atomic int oom = 0;
    WanSdpaHmCtx ctx = { Q, K_hm, V_hm, O, Nq, Nk, nh, hd, 1.0f / sqrtf((float)hd), &oom, exec };
    int n_qb = (Nq + 3) / 4;
    if (exec && nh * n_qb >= 8) {
        tripi_executor_dispatch(exec, wan_sdpa_hm_task, &ctx);
    } else {
        wan_sdpa_hm_task(0, 1, &ctx);
    }
    return atomic_load_explicit(&oom, memory_order_relaxed) ? -1 : 0;
}

/* Cached cross-attention K/V across all DiT blocks for one text prompt,
 * stored pre-transposed in head-major [nh, text_len, hd] layout. */
typedef struct {
    float **K; /* [num_layers] of [nh, text_len, hd] (post-RMSNorm) */
    float **V; /* [num_layers] of [nh, text_len, hd] */
    int     num_layers;
    int     text_len;
} WanCrossKvCache;

static void cross_kv_free(WanCrossKvCache *kv) {
    if (!kv) return;
    if (kv->K) {
        for (int i = 0; i < kv->num_layers; i++) free(kv->K[i]);
        free(kv->K);
    }
    if (kv->V) {
        for (int i = 0; i < kv->num_layers; i++) free(kv->V[i]);
        free(kv->V);
    }
    memset(kv, 0, sizeof(*kv));
}

static int cross_kv_build(const TriPiWan21Dit *dit,
                          const float *text_embeds,
                          int text_len,
                          WanCrossKvCache *out) {
    memset(out, 0, sizeof(*out));
    const int D  = dit->dim;
    const int NL = dit->cfg.num_layers;
    const int nh = dit->cfg.num_attention_heads;
    const int hd = dit->cfg.attention_head_dim;

    /* text_embedder: linear_2(GELU_tanh(linear_1(text_embeds))) */
    float *t1    = (float *)w21_alloc64((size_t)text_len * (size_t)D * sizeof(float));
    float *eh    = (float *)w21_alloc64((size_t)text_len * (size_t)D * sizeof(float));
    float *tmp_k = (float *)w21_alloc64((size_t)text_len * (size_t)D * sizeof(float));
    float *tmp_v = (float *)w21_alloc64((size_t)text_len * (size_t)D * sizeof(float));
    void  *x_pack = NULL;
#if WAN21_HAS_BFMMLA
    int max_k = (dit->cfg.text_dim > D) ? dit->cfg.text_dim : D;
    x_pack = w21_alloc64_uninit(w21_x_pack_bytes(text_len, max_k));
#endif
    if (!t1 || !eh || !tmp_k || !tmp_v
#if WAN21_HAS_BFMMLA
        || !x_pack
#endif
    ) {
        free(t1); free(eh); free(tmp_k); free(tmp_v); free(x_pack);
        return -1;
    }

    run_bf16_linear_ws(dit->exec, &dit->text_lin1, text_embeds, text_len, t1, D, x_pack, false);
    run_w21_gelu_tanh(dit->exec, t1, NULL, (size_t)text_len * (size_t)D);
    run_bf16_linear_ws(dit->exec, &dit->text_lin2, t1, text_len, eh, D, x_pack, false);
    free(t1);

    out->K = (float **)calloc((size_t)NL, sizeof(float *));
    out->V = (float **)calloc((size_t)NL, sizeof(float *));
    out->num_layers = NL;
    out->text_len   = text_len;
    if (!out->K || !out->V) {
        free(eh); free(tmp_k); free(tmp_v); free(x_pack);
        cross_kv_free(out);
        return -1;
    }

    /* Pack eh ONCE for all 2*NL cross-attention K/V projections! */
    for (int li = 0; li < NL; li++) {
        out->K[li] = (float *)w21_alloc64_uninit((size_t)text_len * (size_t)D * sizeof(float));
        out->V[li] = (float *)w21_alloc64_uninit((size_t)text_len * (size_t)D * sizeof(float));
        if (!out->K[li] || !out->V[li]) {
            free(eh); free(tmp_k); free(tmp_v); free(x_pack);
            cross_kv_free(out);
            return -1;
        }
        run_bf16_linear_ws(dit->exec, &dit->blocks[li].a2_k, eh, text_len, tmp_k, D, x_pack, li > 0);
        run_bf16_linear_ws(dit->exec, &dit->blocks[li].a2_v, eh, text_len, tmp_v, D, x_pack, true);
        run_w21_rmsnorm_rows(dit->exec, tmp_k, tmp_k, dit->blocks[li].a2_norm_k, text_len, D, dit->cfg.eps);
        run_w21_kv_transpose_hm(dit->exec, tmp_k, tmp_v, out->K[li], out->V[li], text_len, nh, hd);
    }
    free(eh); free(tmp_k); free(tmp_v); free(x_pack);
    return 0;
}

typedef struct {
    bool   enabled;
    float  thresh;
    bool   has_prev;
    float  accum_rel_l1;
    float *prev_mod;     /* [N, dim] */
    float *cached_delta; /* [N, dim] */
} WanTeaCacheState;

static void teacache_free(WanTeaCacheState *tc) {
    if (!tc) return;
    free(tc->prev_mod);
    free(tc->cached_delta);
    memset(tc, 0, sizeof(*tc));
}

/* Persistent DiT denoise workspace allocated ONCE per denoise call (reused across all steps
 * and cond/uncond, eliminating 1,920+ per-linear and per-step alloc64/free calls). */
typedef struct {
    int    B;       /* 1 or 2 */
    int    N;       /* tp * hp * wp */
    float *patches; /* [N, p_in] */
    float *x;       /* [B * N, D] */
    float *x_in_0;  /* [N, D] */
    float *h;       /* [B * N, D] */
    float *q;       /* [B * N, D] */
    float *k;       /* [B * N, D] */
    float *v;       /* [B * N, D] */
    float *ao;      /* [B * N, D] */
    float *k_hm;    /* [nh, N, hd] */
    float *v_hm;    /* [nh, N, hd] */
    float *ff_buf;  /* [B * N, FF] */
    float *y_patch; /* [B * N, p_out] */
    float *t_sin;   /* [freq_dim] */
    float *t_mid;   /* [D] */
    float *temb;    /* [D] */
    float *t_silu;  /* [D] */
    float *t_proj;  /* [6 * D] */
    float *mod;     /* [6 * D] */
    void  *x_pack;  /* Reusable BF16 packed activation scratch for [B * N, max_k] */
} WanDitWorkspace;

static void wan_dit_ws_free(WanDitWorkspace *ws) {
    if (!ws) return;
    free(ws->patches); free(ws->x); free(ws->x_in_0); free(ws->h);
    free(ws->q); free(ws->k); free(ws->v); free(ws->ao);
    free(ws->k_hm); free(ws->v_hm); free(ws->ff_buf); free(ws->y_patch);
    free(ws->t_sin); free(ws->t_mid); free(ws->temb); free(ws->t_silu);
    free(ws->t_proj); free(ws->mod); free(ws->x_pack);
    memset(ws, 0, sizeof(*ws));
}

static int wan_dit_ws_init(WanDitWorkspace *ws, const TriPiWan21Dit *dit, int B, int N) {
    memset(ws, 0, sizeof(*ws));
    const int D     = dit->dim;
    const int FF    = dit->cfg.ffn_dim;
    const int p_in  = dit->cfg.in_channels  * dit->cfg.patch_t * dit->cfg.patch_h * dit->cfg.patch_w;
    const int p_out = dit->cfg.out_channels * dit->cfg.patch_t * dit->cfg.patch_h * dit->cfg.patch_w;
    const size_t BN = (size_t)B * (size_t)N;

    ws->B       = B;
    ws->N       = N;
    ws->patches = (float *)w21_alloc64_uninit((size_t)N  * (size_t)p_in  * sizeof(float));
    ws->x       = (float *)w21_alloc64_uninit(BN         * (size_t)D     * sizeof(float));
    ws->x_in_0  = (float *)w21_alloc64_uninit((size_t)N  * (size_t)D     * sizeof(float));
    ws->h       = (float *)w21_alloc64_uninit(BN         * (size_t)D     * sizeof(float));
    ws->q       = (float *)w21_alloc64_uninit(BN         * (size_t)D     * sizeof(float));
    ws->k       = (float *)w21_alloc64_uninit(BN         * (size_t)D     * sizeof(float));
    ws->v       = (float *)w21_alloc64_uninit(BN         * (size_t)D     * sizeof(float));
    ws->ao      = (float *)w21_alloc64_uninit(BN         * (size_t)D     * sizeof(float));
    ws->k_hm    = (float *)w21_alloc64_uninit((size_t)N  * (size_t)D     * sizeof(float));
    ws->v_hm    = (float *)w21_alloc64_uninit((size_t)N  * (size_t)D     * sizeof(float));
    ws->ff_buf  = (float *)w21_alloc64_uninit(BN         * (size_t)FF    * sizeof(float));
    ws->y_patch = (float *)w21_alloc64_uninit(BN         * (size_t)p_out * sizeof(float));
    ws->t_sin   = (float *)w21_alloc64((size_t)dit->cfg.freq_dim         * sizeof(float));
    ws->t_mid   = (float *)w21_alloc64_uninit((size_t)D                  * sizeof(float));
    ws->temb    = (float *)w21_alloc64_uninit((size_t)D                  * sizeof(float));
    ws->t_silu  = (float *)w21_alloc64_uninit((size_t)D                  * sizeof(float));
    ws->t_proj  = (float *)w21_alloc64_uninit((size_t)(6 * D)            * sizeof(float));
    ws->mod     = (float *)w21_alloc64_uninit((size_t)(6 * D)            * sizeof(float));
#if WAN21_HAS_BFMMLA
    int max_k = D;
    if (FF > max_k) max_k = FF;
    if (p_in > max_k) max_k = p_in;
    if (dit->cfg.freq_dim > max_k) max_k = dit->cfg.freq_dim;
    ws->x_pack = w21_alloc64_uninit(w21_x_pack_bytes(B * N, max_k));
#endif
    if (!ws->patches || !ws->x || !ws->x_in_0 || !ws->h || !ws->q || !ws->k || !ws->v ||
        !ws->ao || !ws->k_hm || !ws->v_hm || !ws->ff_buf || !ws->y_patch || !ws->t_sin ||
        !ws->t_mid || !ws->temb || !ws->t_silu || !ws->t_proj || !ws->mod
#if WAN21_HAS_BFMMLA
        || !ws->x_pack
#endif
    ) {
        wan_dit_ws_free(ws);
        return -1;
    }
    return 0;
}

static void wan_dit_unpatchify(const TriPiWan21Dit *dit,
                               const float *y_patch,
                               int lat_t, int lat_h, int lat_w,
                               float *out_vel_cthw) {
    const int OC  = dit->cfg.out_channels;
    const int pt  = dit->cfg.patch_t;
    const int ph  = dit->cfg.patch_h;
    const int pw  = dit->cfg.patch_w;
    const int tp  = lat_t / pt;
    const int hp  = lat_h / ph;
    const int wp  = lat_w / pw;
    const int p_out = OC * pt * ph * pw;
    const size_t lhw  = (size_t)lat_h * (size_t)lat_w;
    const size_t lthw = (size_t)lat_t * lhw;

    int tok = 0;
    for (int tt = 0; tt < tp; tt++) {
        for (int hh = 0; hh < hp; hh++) {
            for (int ww = 0; ww < wp; ww++, tok++) {
                const float *src = y_patch + (size_t)tok * (size_t)p_out;
                int p = 0;
                for (int dt = 0; dt < pt; dt++) {
                    int t_idx = tt * pt + dt;
                    for (int dy = 0; dy < ph; dy++) {
                        int y_idx = hh * ph + dy;
                        for (int dx = 0; dx < pw; dx++) {
                            int x_idx = ww * pw + dx;
                            for (int c = 0; c < OC; c++) {
                                out_vel_cthw[(size_t)c * lthw + (size_t)t_idx * lhw +
                                             (size_t)y_idx * (size_t)lat_w + (size_t)x_idx] = src[p++];
                            }
                        }
                    }
                }
            }
        }
    }
}

/* Precompute shared step inputs ONCE per denoise step (identical across cond and uncond):
 * patchify + patch_embedding -> ws->x_in_0, and timestep embedder -> ws->temb, ws->t_proj. */
static void wan_dit_prep_step_inputs(const TriPiWan21Dit *dit,
                                     WanDitWorkspace *ws,
                                     const float *lat_cthw,
                                     int lat_t, int lat_h, int lat_w,
                                     float sigma) {
    const int C   = dit->cfg.in_channels;
    const int pt  = dit->cfg.patch_t;
    const int ph  = dit->cfg.patch_h;
    const int pw  = dit->cfg.patch_w;
    const int tp  = lat_t / pt;
    const int hp  = lat_h / ph;
    const int wp  = lat_w / pw;
    const int N   = ws->N;
    const int D   = dit->dim;
    const int p_in = C * pt * ph * pw;

    const size_t lhw  = (size_t)lat_h * (size_t)lat_w;
    const size_t lthw = (size_t)lat_t * lhw;
    int tok = 0;
    for (int tt = 0; tt < tp; tt++) {
        for (int hh = 0; hh < hp; hh++) {
            for (int ww = 0; ww < wp; ww++, tok++) {
                float *dst = ws->patches + (size_t)tok * (size_t)p_in;
                int p = 0;
                for (int c = 0; c < C; c++) {
                    for (int dt = 0; dt < pt; dt++) {
                        int t_idx = tt * pt + dt;
                        for (int dy = 0; dy < ph; dy++) {
                            int y_idx = hh * ph + dy;
                            for (int dx = 0; dx < pw; dx++) {
                                int x_idx = ww * pw + dx;
                                dst[p++] = lat_cthw[(size_t)c * lthw + (size_t)t_idx * lhw +
                                                    (size_t)y_idx * (size_t)lat_w + (size_t)x_idx];
                            }
                        }
                    }
                }
            }
        }
    }
    run_bf16_linear_ws(dit->exec, &dit->patch_embedding, ws->patches, N, ws->x_in_0, D, ws->x_pack, false);

    wan_timestep_sinusoidal(sigma * 1000.0f, dit->cfg.freq_dim, ws->t_sin);
    run_bf16_linear_ws(dit->exec, &dit->time_lin1, ws->t_sin, 1, ws->t_mid, D, ws->x_pack, false);
    for (int i = 0; i < D; i++) ws->t_mid[i] = tripi_silu_f32(ws->t_mid[i]);
    run_bf16_linear_ws(dit->exec, &dit->time_lin2, ws->t_mid, 1, ws->temb, D, ws->x_pack, false);
    for (int i = 0; i < D; i++) ws->t_silu[i] = tripi_silu_f32(ws->temb[i]);
    run_bf16_linear_ws(dit->exec, &dit->time_proj, ws->t_silu, 1, ws->t_proj, 6 * D, ws->x_pack, false);
}

/* Single DiT forward pass using precomputed ws->x_in_0/temb/t_proj.
 * Returns 0 on success, -2 if cancelled mid-forward. */
static int wan_dit_forward_one(const TriPiWan21Dit *dit,
                               WanDitWorkspace *ws,
                               int lat_t, int lat_h, int lat_w,
                               const WanCrossKvCache *kv,
                               const float *rope_cos,
                               const float *rope_sin,
                               bool allow_teacache,
                               WanTeaCacheState *tc,
                               bool *out_tc_skipped,
                               const TriPiVideoCancelToken *cancel,
                               float *out_vel_cthw) {
    if (out_tc_skipped) *out_tc_skipped = false;
    const int N   = ws->N;
    const int D   = dit->dim;
    const int FF  = dit->cfg.ffn_dim;
    const int nh  = dit->cfg.num_attention_heads;
    const int hd  = dit->cfg.attention_head_dim;
    const int p_out = dit->cfg.out_channels * dit->cfg.patch_t * dit->cfg.patch_h * dit->cfg.patch_w;
    const float eps = dit->cfg.eps;

    memcpy(ws->x, ws->x_in_0, (size_t)N * (size_t)D * sizeof(float));

    /* Optional TeaCache check on Block 0 modulated input */
    bool skipped = false;
    if (tc && tc->enabled && tc->prev_mod && tc->cached_delta) {
        const WanDitBlockW *B0 = &dit->blocks[0];
        for (int i = 0; i < 6 * D; i++) ws->mod[i] = B0->scale_shift_table[i] + ws->t_proj[i];
        run_w21_layernorm_rows(dit->exec, ws->h, ws->x, NULL, NULL,
                               ws->mod + 1 * D, ws->mod + 0 * D, N, D, eps);
        if (allow_teacache && tc->has_prev) {
            double num = 0.0, den = 0.0;
            for (size_t i = 0u; i < (size_t)N * (size_t)D; i++) {
                num += fabs((double)ws->h[i] - (double)tc->prev_mod[i]);
                den += fabs((double)tc->prev_mod[i]);
            }
            float rel_l1 = (float)(num / (den + 1e-8));
            tc->accum_rel_l1 += rel_l1;
            if (tc->accum_rel_l1 < tc->thresh) {
                for (size_t i = 0u; i < (size_t)N * (size_t)D; i++) {
                    ws->x[i] = ws->x_in_0[i] + tc->cached_delta[i];
                }
                skipped = true;
                if (out_tc_skipped) *out_tc_skipped = true;
            }
        }
        if (!skipped) {
            memcpy(tc->prev_mod, ws->h, (size_t)N * (size_t)D * sizeof(float));
            tc->accum_rel_l1 = 0.0f;
            tc->has_prev = true;
        }
    }

    /* Transformer Blocks 0 .. num_layers - 1 */
    if (!skipped) {
        for (int li = 0; li < dit->cfg.num_layers; li++) {
            if (tripi_video_cancel_is_set(cancel)) return -2;
            const WanDitBlockW *B = &dit->blocks[li];
            for (int i = 0; i < 6 * D; i++) ws->mod[i] = B->scale_shift_table[i] + ws->t_proj[i];
            const float *shift_msa   = ws->mod + 0 * D;
            const float *scale_msa   = ws->mod + 1 * D;
            const float *gate_msa    = ws->mod + 2 * D;
            const float *c_shift_msa = ws->mod + 3 * D;
            const float *c_scale_msa = ws->mod + 4 * D;
            const float *c_gate_msa  = ws->mod + 5 * D;

            /* 4a. Self-Attention (attn1) */
            run_w21_layernorm_rows(dit->exec, ws->h, ws->x, NULL, NULL, scale_msa, shift_msa, N, D, eps);
            run_bf16_linear_ws(dit->exec, &B->a1_q, ws->h, N, ws->q, D, ws->x_pack, false);
            run_bf16_linear_ws(dit->exec, &B->a1_k, ws->h, N, ws->k, D, ws->x_pack, true);
            run_bf16_linear_ws(dit->exec, &B->a1_v, ws->h, N, ws->v, D, ws->x_pack, true);
            {
                W21QkRopeCtx rctx = { ws->q, ws->k, B->a1_norm_q, B->a1_norm_k,
                                      rope_cos, rope_sin, 1, N, D, nh, hd, eps };
                if (dit->exec && N >= 16) tripi_executor_dispatch(dit->exec, w21_qk_rope_task, &rctx);
                else w21_qk_rope_task(0, 1, &rctx);
            }
            run_w21_kv_transpose_hm(dit->exec, ws->k, ws->v, ws->k_hm, ws->v_hm, N, nh, hd);
            if (run_wan_sdpa_hm(dit->exec, ws->q, ws->k_hm, ws->v_hm, ws->ao, N, N, nh, hd) != 0) return -1;
            run_bf16_linear_ws(dit->exec, &B->a1_out, ws->ao, N, ws->h, D, ws->x_pack, false);
            run_w21_res_add(dit->exec, ws->x, ws->h, gate_msa, N, D);

            /* 4b. Cross-Attention (attn2) with head-major cached text K/V */
            run_w21_layernorm_rows(dit->exec, ws->h, ws->x, B->norm2_w, B->norm2_b, NULL, NULL, N, D, eps);
            run_bf16_linear_ws(dit->exec, &B->a2_q, ws->h, N, ws->q, D, ws->x_pack, false);
            run_w21_rmsnorm_rows(dit->exec, ws->q, ws->q, B->a2_norm_q, N, D, eps);
            if (run_wan_sdpa_hm(dit->exec, ws->q, kv->K[li], kv->V[li], ws->ao, N, kv->text_len, nh, hd) != 0) return -1;
            run_bf16_linear_ws(dit->exec, &B->a2_out, ws->ao, N, ws->h, D, ws->x_pack, false);
            run_w21_res_add(dit->exec, ws->x, ws->h, NULL, N, D);

            /* 4c. FFN (norm3 + GELU-tanh) */
            run_w21_layernorm_rows(dit->exec, ws->h, ws->x, NULL, NULL, c_scale_msa, c_shift_msa, N, D, eps);
            run_bf16_linear_ws(dit->exec, &B->ff_0, ws->h, N, ws->ff_buf, FF, ws->x_pack, false);
            run_w21_gelu_tanh(dit->exec, ws->ff_buf, NULL, (size_t)N * (size_t)FF);
            run_bf16_linear_ws(dit->exec, &B->ff_2, ws->ff_buf, N, ws->h, D, ws->x_pack, false);
            run_w21_res_add(dit->exec, ws->x, ws->h, c_gate_msa, N, D);
        }

        if (tc && tc->enabled && tc->cached_delta) {
            for (size_t i = 0u; i < (size_t)N * (size_t)D; i++) {
                tc->cached_delta[i] = ws->x[i] - ws->x_in_0[i];
            }
        }
    }

    /* Final Output Head: norm_out + scale_shift_table + proj_out + unpatchify */
    for (int d = 0; d < D; d++) {
        ws->mod[d]     = dit->scale_shift_table[d]     + ws->temb[d]; /* shift */
        ws->mod[D + d] = dit->scale_shift_table[D + d] + ws->temb[d]; /* scale */
    }
    run_w21_layernorm_rows(dit->exec, ws->h, ws->x, NULL, NULL, ws->mod + D, ws->mod, N, D, eps);
    run_bf16_linear_ws(dit->exec, &dit->proj_out, ws->h, N, ws->y_patch, p_out, ws->x_pack, false);
    wan_dit_unpatchify(dit, ws->y_patch, lat_t, lat_h, lat_w, out_vel_cthw);
    return 0;
}

/* Batched CFG DiT forward pass (B=2, M=2*N): halves weight streaming DRAM traffic
 * across all 10 linears/block + proj_out while keeping branch self-attn & cross-attn isolated.
 * Returns 0 on success, -2 if cancelled mid-forward. */
static int wan_dit_forward_cfg_batch(const TriPiWan21Dit *dit,
                                     WanDitWorkspace *ws,
                                     int lat_t, int lat_h, int lat_w,
                                     const WanCrossKvCache *kv_cond,
                                     const WanCrossKvCache *kv_uncond,
                                     const float *rope_cos,
                                     const float *rope_sin,
                                     const TriPiVideoCancelToken *cancel,
                                     float *out_vel_cond,
                                     float *out_vel_uncond) {
    const int N   = ws->N;
    const int M2  = 2 * N;
    const int D   = dit->dim;
    const int FF  = dit->cfg.ffn_dim;
    const int nh  = dit->cfg.num_attention_heads;
    const int hd  = dit->cfg.attention_head_dim;
    const int p_out = dit->cfg.out_channels * dit->cfg.patch_t * dit->cfg.patch_h * dit->cfg.patch_w;
    const float eps = dit->cfg.eps;
    const size_t ND = (size_t)N * (size_t)D;

    memcpy(ws->x,      ws->x_in_0, ND * sizeof(float));
    memcpy(ws->x + ND, ws->x_in_0, ND * sizeof(float));

    for (int li = 0; li < dit->cfg.num_layers; li++) {
        if (tripi_video_cancel_is_set(cancel)) return -2;
        const WanDitBlockW *B = &dit->blocks[li];
        for (int i = 0; i < 6 * D; i++) ws->mod[i] = B->scale_shift_table[i] + ws->t_proj[i];
        const float *shift_msa   = ws->mod + 0 * D;
        const float *scale_msa   = ws->mod + 1 * D;
        const float *gate_msa    = ws->mod + 2 * D;
        const float *c_shift_msa = ws->mod + 3 * D;
        const float *c_scale_msa = ws->mod + 4 * D;
        const float *c_gate_msa  = ws->mod + 5 * D;

        /* 4a. Self-Attention (batched Q/K/V/O linears, per-branch SDPA) */
        run_w21_layernorm_rows(dit->exec, ws->h, ws->x, NULL, NULL, scale_msa, shift_msa, M2, D, eps);
        run_bf16_linear_ws(dit->exec, &B->a1_q, ws->h, M2, ws->q, D, ws->x_pack, false);
        run_bf16_linear_ws(dit->exec, &B->a1_k, ws->h, M2, ws->k, D, ws->x_pack, true);
        run_bf16_linear_ws(dit->exec, &B->a1_v, ws->h, M2, ws->v, D, ws->x_pack, true);
        {
            W21QkRopeCtx rctx = { ws->q, ws->k, B->a1_norm_q, B->a1_norm_k,
                                  rope_cos, rope_sin, 2, N, D, nh, hd, eps };
            if (dit->exec && M2 >= 16) tripi_executor_dispatch(dit->exec, w21_qk_rope_task, &rctx);
            else w21_qk_rope_task(0, 1, &rctx);
        }
        /* Branch 0 (cond) self-attention */
        run_w21_kv_transpose_hm(dit->exec, ws->k, ws->v, ws->k_hm, ws->v_hm, N, nh, hd);
        if (run_wan_sdpa_hm(dit->exec, ws->q, ws->k_hm, ws->v_hm, ws->ao, N, N, nh, hd) != 0) return -1;
        /* Branch 1 (uncond) self-attention */
        run_w21_kv_transpose_hm(dit->exec, ws->k + ND, ws->v + ND, ws->k_hm, ws->v_hm, N, nh, hd);
        if (run_wan_sdpa_hm(dit->exec, ws->q + ND, ws->k_hm, ws->v_hm, ws->ao + ND, N, N, nh, hd) != 0) return -1;

        run_bf16_linear_ws(dit->exec, &B->a1_out, ws->ao, M2, ws->h, D, ws->x_pack, false);
        run_w21_res_add(dit->exec, ws->x, ws->h, gate_msa, M2, D);

        /* 4b. Cross-Attention (batched Q/O linears, per-branch text KV SDPA) */
        run_w21_layernorm_rows(dit->exec, ws->h, ws->x, B->norm2_w, B->norm2_b, NULL, NULL, M2, D, eps);
        run_bf16_linear_ws(dit->exec, &B->a2_q, ws->h, M2, ws->q, D, ws->x_pack, false);
        run_w21_rmsnorm_rows(dit->exec, ws->q, ws->q, B->a2_norm_q, M2, D, eps);
        if (run_wan_sdpa_hm(dit->exec, ws->q,      kv_cond->K[li],   kv_cond->V[li],   ws->ao,      N, kv_cond->text_len,   nh, hd) != 0) return -1;
        if (run_wan_sdpa_hm(dit->exec, ws->q + ND, kv_uncond->K[li], kv_uncond->V[li], ws->ao + ND, N, kv_uncond->text_len, nh, hd) != 0) return -1;
        run_bf16_linear_ws(dit->exec, &B->a2_out, ws->ao, M2, ws->h, D, ws->x_pack, false);
        run_w21_res_add(dit->exec, ws->x, ws->h, NULL, M2, D);

        /* 4c. FFN (batched across both CFG branches) */
        run_w21_layernorm_rows(dit->exec, ws->h, ws->x, NULL, NULL, c_scale_msa, c_shift_msa, M2, D, eps);
        run_bf16_linear_ws(dit->exec, &B->ff_0, ws->h, M2, ws->ff_buf, FF, ws->x_pack, false);
        run_w21_gelu_tanh(dit->exec, ws->ff_buf, NULL, (size_t)M2 * (size_t)FF);
        run_bf16_linear_ws(dit->exec, &B->ff_2, ws->ff_buf, M2, ws->h, D, ws->x_pack, false);
        run_w21_res_add(dit->exec, ws->x, ws->h, c_gate_msa, M2, D);
    }

    /* Final Output Head */
    for (int d = 0; d < D; d++) {
        ws->mod[d]     = dit->scale_shift_table[d]     + ws->temb[d];
        ws->mod[D + d] = dit->scale_shift_table[D + d] + ws->temb[d];
    }
    run_w21_layernorm_rows(dit->exec, ws->h, ws->x, NULL, NULL, ws->mod + D, ws->mod, M2, D, eps);
    run_bf16_linear_ws(dit->exec, &dit->proj_out, ws->h, M2, ws->y_patch, p_out, ws->x_pack, false);
    wan_dit_unpatchify(dit, ws->y_patch,                         lat_t, lat_h, lat_w, out_vel_cond);
    wan_dit_unpatchify(dit, ws->y_patch + (size_t)N * (size_t)p_out, lat_t, lat_h, lat_w, out_vel_uncond);
    return 0;
}

static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void fill_gaussian_noise(float *buf, size_t count, uint64_t seed) {
    uint64_t st = seed ^ 0x57414E3231543256ULL;
    size_t i = 0u;
    while (i < count) {
        double u1 = ((double)(splitmix64_next(&st) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        double u2 = ((double)(splitmix64_next(&st) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        if (u1 < 1e-15) u1 = 1e-15;
        double r = sqrt(-2.0 * log(u1));
        double theta = 2.0 * WAN21_PI * u2;
        buf[i++] = (float)(r * cos(theta));
        if (i < count) buf[i++] = (float)(r * sin(theta));
    }
}

static TriPiVideoError dit_denoise_impl(const TriPiWan21Dit *dit,
                                        const float *cond_embeds,
                                        const float *uncond_embeds,
                                        int text_len,
                                        int lat_t,
                                        int lat_h,
                                        int lat_w,
                                        const TriPiWan21GenConfig *cfg,
                                        float *out_latents_cthw,
                                        TriPiWan21Stats *stats,
                                        char *err,
                                        size_t err_cap) {
    if (!dit || !cond_embeds || !cfg || !out_latents_cthw || text_len <= 0 ||
        lat_t <= 0 || lat_h <= 0 || lat_w <= 0) {
        w21_set_err(err, err_cap, "invalid arguments to tripi_wan21_dit_denoise");
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }
    if ((lat_t % dit->cfg.patch_t) != 0 ||
        (lat_h % dit->cfg.patch_h) != 0 ||
        (lat_w % dit->cfg.patch_w) != 0) {
        w21_set_err(err, err_cap, "latent shape [%d,%d,%d] not divisible by patch_size [%d,%d,%d]",
                    lat_t, lat_h, lat_w, dit->cfg.patch_t, dit->cfg.patch_h, dit->cfg.patch_w);
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }

    int steps = cfg->steps ? (int)cfg->steps : 20;
    float shift = (cfg->flow_shift > 0.0f) ? cfg->flow_shift : 3.0f;
    bool use_cfg = (cfg->cfg_scale > 1.0f && uncond_embeds != NULL);
    size_t lat_elems = (size_t)dit->cfg.out_channels * (size_t)lat_t * (size_t)lat_h * (size_t)lat_w;

    int tp = lat_t / dit->cfg.patch_t;
    int hp = lat_h / dit->cfg.patch_h;
    int wp = lat_w / dit->cfg.patch_w;
    int N  = tp * hp * wp;
    int half_hd = dit->cfg.attention_head_dim / 2;

    float *sigmas   = (float *)malloc((size_t)(steps + 1) * sizeof(float));
    float *rope_cos = (float *)w21_alloc64((size_t)N * (size_t)half_hd * sizeof(float));
    float *rope_sin = (float *)w21_alloc64((size_t)N * (size_t)half_hd * sizeof(float));
    float *v_cond   = (float *)w21_alloc64(lat_elems * sizeof(float));
    float *v_uncond = use_cfg ? (float *)w21_alloc64(lat_elems * sizeof(float)) : NULL;
    float *x0_prev  = (float *)w21_alloc64(lat_elems * sizeof(float));
    if (!sigmas || !rope_cos || !rope_sin || !v_cond || (use_cfg && !v_uncond) || !x0_prev) {
        free(sigmas); free(rope_cos); free(rope_sin);
        free(v_cond); free(v_uncond); free(x0_prev);
        w21_set_err(err, err_cap, "OOM allocating DiT denoise buffers");
        return TRIPI_VIDEO_ERR_OOM;
    }

    tripi_wan21_flow_sigmas(steps, shift, sigmas);
    tripi_wan21_rope_3d_precompute(tp, hp, wp, dit->cfg.attention_head_dim,
                                   dit->cfg.rope_theta, rope_cos, rope_sin);

    WanCrossKvCache kv_cond, kv_uncond;
    memset(&kv_cond, 0, sizeof(kv_cond));
    memset(&kv_uncond, 0, sizeof(kv_uncond));
    if (cross_kv_build(dit, cond_embeds, text_len, &kv_cond) != 0 ||
        (use_cfg && cross_kv_build(dit, uncond_embeds, text_len, &kv_uncond) != 0)) {
        cross_kv_free(&kv_cond);
        cross_kv_free(&kv_uncond);
        free(sigmas); free(rope_cos); free(rope_sin);
        free(v_cond); free(v_uncond); free(x0_prev);
        w21_set_err(err, err_cap, "OOM caching cross-attention KV");
        return TRIPI_VIDEO_ERR_OOM;
    }

    WanTeaCacheState tc_cond, tc_uncond;
    memset(&tc_cond, 0, sizeof(tc_cond));
    memset(&tc_uncond, 0, sizeof(tc_uncond));
    if (cfg->teacache_thresh > 0.0f) {
        tc_cond.enabled      = true;
        tc_cond.thresh       = cfg->teacache_thresh;
        tc_cond.prev_mod     = (float *)w21_alloc64((size_t)N * (size_t)dit->dim * sizeof(float));
        tc_cond.cached_delta = (float *)w21_alloc64((size_t)N * (size_t)dit->dim * sizeof(float));
        if (use_cfg) {
            tc_uncond.enabled      = true;
            tc_uncond.thresh       = cfg->teacache_thresh;
            tc_uncond.prev_mod     = (float *)w21_alloc64((size_t)N * (size_t)dit->dim * sizeof(float));
            tc_uncond.cached_delta = (float *)w21_alloc64((size_t)N * (size_t)dit->dim * sizeof(float));
        }
    }

    /* Allocate ONE persistent DiT workspace reused across all steps.
     * Enable B=2 batched CFG when CFG is active, TeaCache is off, and not disabled via env. */
    bool batch_cfg = (use_cfg && cfg->teacache_thresh <= 0.0f);
    if (batch_cfg) {
        const char *benv = getenv("TRIPI_WAN21_BATCH_CFG");
        if (benv && (strcmp(benv, "0") == 0 || strcmp(benv, "off") == 0)) batch_cfg = false;
    }
    WanDitWorkspace ws;
    memset(&ws, 0, sizeof(ws));
    if (batch_cfg) {
        if (wan_dit_ws_init(&ws, dit, 2, N) != 0) {
            /* Graceful fallback to B=1 workspace on tight memory */
            batch_cfg = false;
        }
    }
    if (!batch_cfg) {
        if (wan_dit_ws_init(&ws, dit, 1, N) != 0) {
            teacache_free(&tc_cond);
            teacache_free(&tc_uncond);
            cross_kv_free(&kv_cond);
            cross_kv_free(&kv_uncond);
            free(sigmas); free(rope_cos); free(rope_sin);
            free(v_cond); free(v_uncond); free(x0_prev);
            w21_set_err(err, err_cap, "OOM allocating DiT workspace");
            return TRIPI_VIDEO_ERR_OOM;
        }
    }

    fill_gaussian_noise(out_latents_cthw, lat_elems, cfg->seed);

    TriPiVideoError ret = TRIPI_VIDEO_OK;
    bool have_prev_x0 = false;
    double lam_prev = 0.0;
    uint32_t steps_done = 0u;
    uint32_t tc_skips   = 0u;

    for (int step = 0; step < steps; step++) {
        if (tripi_video_cancel_is_set(cfg->cancel)) {
            w21_set_err(err, err_cap, "Wan21 DiT denoising cancelled at step %d/%d", step, steps);
            ret = TRIPI_VIDEO_ERR_CANCELLED;
            break;
        }
        float sigma      = sigmas[step];
        float sigma_next = sigmas[step + 1];
        bool allow_tc = (cfg->teacache_thresh > 0.0f && step > 0 && step < steps - 1);
        bool skip_c = false, skip_u = false;

        /* Shared patchify + patch_embedding + timestep projection ONCE per step */
        wan_dit_prep_step_inputs(dit, &ws, out_latents_cthw, lat_t, lat_h, lat_w, sigma);

        if (batch_cfg) {
            int rc = wan_dit_forward_cfg_batch(dit, &ws, lat_t, lat_h, lat_w,
                                               &kv_cond, &kv_uncond, rope_cos, rope_sin,
                                               cfg->cancel, v_cond, v_uncond);
            if (rc == -2) {
                w21_set_err(err, err_cap, "Wan21 DiT cancelled mid-CFG at step %d/%d", step, steps);
                ret = TRIPI_VIDEO_ERR_CANCELLED;
                break;
            }
            if (rc != 0) {
                w21_set_err(err, err_cap, "Wan21 DiT batched CFG forward failed at step %d", step);
                ret = TRIPI_VIDEO_ERR_BACKEND_FAILED;
                break;
            }
        } else {
            int rc = wan_dit_forward_one(dit, &ws, lat_t, lat_h, lat_w,
                                         &kv_cond, rope_cos, rope_sin, allow_tc, &tc_cond, &skip_c,
                                         cfg->cancel, v_cond);
            if (rc == -2) {
                w21_set_err(err, err_cap, "Wan21 DiT denoising cancelled at step %d/%d", step, steps);
                ret = TRIPI_VIDEO_ERR_CANCELLED;
                break;
            }
            if (rc != 0) {
                w21_set_err(err, err_cap, "Wan21 DiT cond forward failed at step %d", step);
                ret = TRIPI_VIDEO_ERR_BACKEND_FAILED;
                break;
            }
            if (use_cfg) {
                if (tripi_video_cancel_is_set(cfg->cancel)) {
                    w21_set_err(err, err_cap, "Wan21 DiT cancelled mid-CFG at step %d/%d", step, steps);
                    ret = TRIPI_VIDEO_ERR_CANCELLED;
                    break;
                }
                int rcu = wan_dit_forward_one(dit, &ws, lat_t, lat_h, lat_w,
                                              &kv_uncond, rope_cos, rope_sin, allow_tc, &tc_uncond, &skip_u,
                                              cfg->cancel, v_uncond);
                if (rcu == -2) {
                    w21_set_err(err, err_cap, "Wan21 DiT cancelled mid-CFG at step %d/%d", step, steps);
                    ret = TRIPI_VIDEO_ERR_CANCELLED;
                    break;
                }
                if (rcu != 0) {
                    w21_set_err(err, err_cap, "Wan21 DiT uncond forward failed at step %d", step);
                    ret = TRIPI_VIDEO_ERR_BACKEND_FAILED;
                    break;
                }
            }
        }
        if (skip_c && (!use_cfg || skip_u)) tc_skips++;

        /* CFG blend: v = v_uncond + cfg_scale * (v_cond - v_uncond) */
        if (use_cfg) {
            float gs = cfg->cfg_scale;
            for (size_t i = 0u; i < lat_elems; i++) {
                v_cond[i] = v_uncond[i] + gs * (v_cond[i] - v_uncond[i]);
            }
        }

        /* FlowMatch step: UniPC-BH2 multistep or Euler */
        bool can_unipc = cfg->use_unipc && have_prev_x0 &&
                         sigma > 1e-5f && sigma < 1.0f - 1e-5f &&
                         sigma_next > 1e-5f && sigma_next < 1.0f - 1e-5f;
        if (can_unipc) {
            double lam_curr = log((1.0 - (double)sigma) / (double)sigma);
            double lam_next = log((1.0 - (double)sigma_next) / (double)sigma_next);
            double h_cur    = lam_next - lam_curr;
            double h_prv    = lam_curr - lam_prev;
            double r        = (fabs(h_cur) > 1e-9) ? (h_prv / h_cur) : 1.0;
            if (fabs(r) < 1e-3) r = (r >= 0.0) ? 1e-3 : -1e-3;
            double ratio = (double)sigma_next / (double)sigma;
            double phi1  = 1.0 - ratio;
            for (size_t i = 0u; i < lat_elems; i++) {
                double x0_curr = (double)out_latents_cthw[i] - (double)sigma * (double)v_cond[i];
                double d1      = (x0_curr - (double)x0_prev[i]) / r;
                out_latents_cthw[i] = (float)(ratio * (double)out_latents_cthw[i] +
                                              phi1 * (x0_curr + 0.5 * d1));
                x0_prev[i] = (float)x0_curr;
            }
            lam_prev = lam_curr;
        } else {
            /* Clean FlowMatch Euler update: x_{t+1} = x_t + (sigma_next - sigma) * v */
            float dt = sigma_next - sigma;
            for (size_t i = 0u; i < lat_elems; i++) {
                x0_prev[i] = out_latents_cthw[i] - sigma * v_cond[i];
                out_latents_cthw[i] += dt * v_cond[i];
            }
            if (sigma > 1e-5f && sigma < 1.0f - 1e-5f) {
                lam_prev = log((1.0 - (double)sigma) / (double)sigma);
                have_prev_x0 = true;
            }
        }

        steps_done++;
        if (cfg->on_progress) {
            TriPiVideoProgress prog;
            memset(&prog, 0, sizeof(prog));
            prog.phase           = TRIPI_VIDEO_PHASE_DENOISE;
            prog.current_step    = steps_done;
            prog.total_steps     = (uint32_t)steps;
            prog.progress        = 0.15 + 0.70 * ((double)steps_done / (double)steps);
            prog.stage_rss_bytes = w21_current_rss_bytes();
            prog.peak_rss_bytes  = prog.stage_rss_bytes;
            cfg->on_progress(&prog, cfg->progress_ctx);
        }
    }

    if (stats) {
        stats->steps_executed   = steps_done;
        stats->teacache_skipped = tc_skips;
    }

    wan_dit_ws_free(&ws);
    teacache_free(&tc_cond);
    teacache_free(&tc_uncond);
    cross_kv_free(&kv_cond);
    cross_kv_free(&kv_uncond);
    free(sigmas); free(rope_cos); free(rope_sin);
    free(v_cond); free(v_uncond); free(x0_prev);
    return ret;
}

TriPiVideoError tripi_wan21_dit_denoise(const TriPiWan21Dit *dit,
                                        const float *cond_embeds,
                                        const float *uncond_embeds,
                                        int text_len,
                                        int lat_t,
                                        int lat_h,
                                        int lat_w,
                                        const TriPiWan21GenConfig *cfg,
                                        float *out_latents_cthw,
                                        TriPiWan21Stats *stats,
                                        char *err,
                                        size_t err_cap) {
    TriPiExecAffGuard aff;
    memset(&aff, 0, sizeof(aff));
    if (dit && dit->caller_cpu >= 0) tripi_executor_aff_guard_enter(dit->caller_cpu, &aff);
    TriPiVideoError rc = dit_denoise_impl(dit, cond_embeds, uncond_embeds, text_len,
                                          lat_t, lat_h, lat_w, cfg, out_latents_cthw, stats, err, err_cap);
    if (aff.active) tripi_executor_aff_guard_leave(&aff);
    return rc;
}

/* ============================================================================
 * Stage 4A: Pure-C11 Baseline DCT JPEG Encoder (4:4:4 YCbCr, Annex K Tables)
 * ============================================================================ */

static const uint8_t JPEG_ZIGZAG[64] = {
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63
};

static const uint8_t JPEG_STD_LUM_QUANT[64] = {
    16, 11, 10, 16, 24,  40,  51,  61,
    12, 12, 14, 19, 26,  58,  60,  55,
    14, 13, 16, 24, 40,  57,  69,  56,
    14, 17, 22, 29, 51,  87,  80,  62,
    18, 22, 37, 56, 68, 109, 103,  77,
    24, 35, 55, 64, 81, 104, 113,  92,
    49, 64, 78, 87,103, 121, 120, 101,
    72, 92, 95, 98,112, 100, 103,  99
};

static const uint8_t JPEG_STD_CHR_QUANT[64] = {
    17, 18, 24, 47, 99, 99, 99, 99,
    18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99
};

static const uint8_t JPEG_DC_LUM_BITS[16] = {0,1,5,1,1,1,1,1,1,0,0,0,0,0,0,0};
static const uint8_t JPEG_DC_LUM_VALS[12] = {0,1,2,3,4,5,6,7,8,9,10,11};
static const uint8_t JPEG_DC_CHR_BITS[16] = {0,3,1,1,1,1,1,1,1,1,1,0,0,0,0,0};
static const uint8_t JPEG_DC_CHR_VALS[12] = {0,1,2,3,4,5,6,7,8,9,10,11};

static const uint8_t JPEG_AC_LUM_BITS[16] = {0,2,1,3,3,2,4,3,5,5,4,4,0,0,1,125};
static const uint8_t JPEG_AC_LUM_VALS[162] = {
    0x01,0x02,0x03,0x00,0x04,0x11,0x05,0x12,0x21,0x31,0x41,0x06,0x13,0x51,0x61,0x07,
    0x22,0x71,0x14,0x32,0x81,0x91,0xA1,0x08,0x23,0x42,0xB1,0xC1,0x15,0x52,0xD1,0xF0,
    0x24,0x33,0x62,0x72,0x82,0x09,0x0A,0x16,0x17,0x18,0x19,0x1A,0x25,0x26,0x27,0x28,
    0x29,0x2A,0x34,0x35,0x36,0x37,0x38,0x39,0x3A,0x43,0x44,0x45,0x46,0x47,0x48,0x49,
    0x4A,0x53,0x54,0x55,0x56,0x57,0x58,0x59,0x5A,0x63,0x64,0x65,0x66,0x67,0x68,0x69,
    0x6A,0x73,0x74,0x75,0x76,0x77,0x78,0x79,0x7A,0x83,0x84,0x85,0x86,0x87,0x88,0x89,
    0x8A,0x92,0x93,0x94,0x95,0x96,0x97,0x98,0x99,0x9A,0xA2,0xA3,0xA4,0xA5,0xA6,0xA7,
    0xA8,0xA9,0xAA,0xB2,0xB3,0xB4,0xB5,0xB6,0xB7,0xB8,0xB9,0xBA,0xC2,0xC3,0xC4,0xC5,
    0xC6,0xC7,0xC8,0xC9,0xCA,0xD2,0xD3,0xD4,0xD5,0xD6,0xD7,0xD8,0xD9,0xDA,0xE1,0xE2,
    0xE3,0xE4,0xE5,0xE6,0xE7,0xE8,0xE9,0xEA,0xF1,0xF2,0xF3,0xF4,0xF5,0xF6,0xF7,0xF8,
    0xF9,0xFA
};

static const uint8_t JPEG_AC_CHR_BITS[16] = {0,2,1,2,4,4,3,4,7,5,4,4,0,1,2,119};
static const uint8_t JPEG_AC_CHR_VALS[162] = {
    0x00,0x01,0x02,0x03,0x11,0x04,0x05,0x21,0x31,0x06,0x12,0x41,0x51,0x07,0x61,0x71,
    0x13,0x22,0x32,0x81,0x08,0x14,0x42,0x91,0xA1,0xB1,0xC1,0x09,0x23,0x33,0x52,0xF0,
    0x15,0x62,0x72,0xD1,0x0A,0x16,0x24,0x34,0xE1,0x25,0xF1,0x17,0x18,0x19,0x1A,0x26,
    0x27,0x28,0x29,0x2A,0x35,0x36,0x37,0x38,0x39,0x3A,0x43,0x44,0x45,0x46,0x47,0x48,
    0x49,0x4A,0x53,0x54,0x55,0x56,0x57,0x58,0x59,0x5A,0x63,0x64,0x65,0x66,0x67,0x68,
    0x69,0x6A,0x73,0x74,0x75,0x76,0x77,0x78,0x79,0x7A,0x82,0x83,0x84,0x85,0x86,0x87,
    0x88,0x89,0x8A,0x92,0x93,0x94,0x95,0x96,0x97,0x98,0x99,0x9A,0xA2,0xA3,0xA4,0xA5,
    0xA6,0xA7,0xA8,0xA9,0xAA,0xB2,0xB3,0xB4,0xB5,0xB6,0xB7,0xB8,0xB9,0xBA,0xC2,0xC3,
    0xC4,0xC5,0xC6,0xC7,0xC8,0xC9,0xCA,0xD2,0xD3,0xD4,0xD5,0xD6,0xD7,0xD8,0xD9,0xDA,
    0xE2,0xE3,0xE4,0xE5,0xE6,0xE7,0xE8,0xE9,0xEA,0xF2,0xF3,0xF4,0xF5,0xF6,0xF7,0xF8,
    0xF9,0xFA
};

typedef struct {
    uint8_t *buf;
    size_t   len;
    size_t   cap;
    uint32_t bit_buf;
    int      bit_cnt;
    bool     oom;
} JpegWriter;

static void jw_put_byte(JpegWriter *w, uint8_t b) {
    if (w->oom) return;
    if (w->len == w->cap) {
        size_t ncap = w->cap ? w->cap * 2u : 4096u;
        uint8_t *nb = (uint8_t *)realloc(w->buf, ncap);
        if (!nb) { w->oom = true; return; }
        w->buf = nb;
        w->cap = ncap;
    }
    w->buf[w->len++] = b;
}

static void jw_put_bytes(JpegWriter *w, const uint8_t *src, size_t n) {
    for (size_t i = 0u; i < n; i++) jw_put_byte(w, src[i]);
}

static void jw_put_be16(JpegWriter *w, uint16_t v) {
    jw_put_byte(w, (uint8_t)(v >> 8));
    jw_put_byte(w, (uint8_t)(v & 0xFFu));
}

static void jw_put_bits(JpegWriter *w, uint32_t code, int nbits) {
    w->bit_buf = (w->bit_buf << nbits) | (code & ((1u << nbits) - 1u));
    w->bit_cnt += nbits;
    while (w->bit_cnt >= 8) {
        w->bit_cnt -= 8;
        uint8_t byte = (uint8_t)((w->bit_buf >> w->bit_cnt) & 0xFFu);
        jw_put_byte(w, byte);
        if (byte == 0xFFu) jw_put_byte(w, 0x00u); /* JPEG byte stuffing */
    }
}

static void jw_flush_bits(JpegWriter *w) {
    if (w->bit_cnt > 0) {
        int pad = 8 - w->bit_cnt;
        jw_put_bits(w, (1u << pad) - 1u, pad);
    }
}

typedef struct {
    uint16_t code[256];
    uint8_t  len[256];
} JpegHuffTable;

static void jpeg_build_huff(const uint8_t bits[16], const uint8_t *vals, JpegHuffTable *ht) {
    memset(ht, 0, sizeof(*ht));
    uint32_t code = 0u;
    int idx = 0;
    for (int l = 1; l <= 16; l++) {
        for (int k = 0; k < bits[l - 1]; k++) {
            uint8_t sym = vals[idx++];
            ht->code[sym] = (uint16_t)code;
            ht->len[sym]  = (uint8_t)l;
            code++;
        }
        code <<= 1;
    }
}

static void jpeg_write_dht(JpegWriter *w, uint8_t tc_th, const uint8_t bits[16],
                           const uint8_t *vals, size_t nvals) {
    jw_put_byte(w, 0xFFu); jw_put_byte(w, 0xC4u);
    jw_put_be16(w, (uint16_t)(2u + 1u + 16u + nvals));
    jw_put_byte(w, tc_th);
    jw_put_bytes(w, bits, 16u);
    jw_put_bytes(w, vals, nvals);
}

static void jpeg_fdct_8x8(const float in[64], float out[64], const float cos_t[64]) {
    float tmp[64];
    for (int r = 0; r < 8; r++) {
        for (int u = 0; u < 8; u++) {
            float s = 0.0f;
            for (int x = 0; x < 8; x++) s += in[r * 8 + x] * cos_t[u * 8 + x];
            tmp[r * 8 + u] = s;
        }
    }
    for (int u = 0; u < 8; u++) {
        for (int v = 0; v < 8; v++) {
            float s = 0.0f;
            for (int y = 0; y < 8; y++) s += tmp[y * 8 + u] * cos_t[v * 8 + y];
            out[v * 8 + u] = s;
        }
    }
}

static int jpeg_bit_category(int v) {
    int a = v < 0 ? -v : v;
    int bits = 0;
    while (a > 0) { bits++; a >>= 1; }
    return bits;
}

static void jpeg_encode_block(JpegWriter *w,
                              const float block[64],
                              const float cos_t[64],
                              const uint8_t qtab_zz[64],
                              const JpegHuffTable *dc_ht,
                              const JpegHuffTable *ac_ht,
                              int *prev_dc) {
    float dct[64];
    jpeg_fdct_8x8(block, dct, cos_t);

    int qcoeff[64];
    for (int i = 0; i < 64; i++) {
        float v = dct[JPEG_ZIGZAG[i]] / (float)qtab_zz[i];
        qcoeff[i] = (int)lrintf(v);
    }

    /* DC difference */
    int diff = qcoeff[0] - *prev_dc;
    *prev_dc = qcoeff[0];
    int cat = jpeg_bit_category(diff);
    jw_put_bits(w, dc_ht->code[cat], dc_ht->len[cat]);
    if (cat > 0) {
        uint32_t bits = (diff < 0) ? (uint32_t)(diff + ((1 << cat) - 1)) : (uint32_t)diff;
        jw_put_bits(w, bits, cat);
    }

    /* AC run-length encoding */
    int last_nz = 63;
    while (last_nz > 0 && qcoeff[last_nz] == 0) last_nz--;
    int zero_run = 0;
    for (int i = 1; i <= last_nz; i++) {
        int val = qcoeff[i];
        if (val == 0) {
            zero_run++;
        } else {
            while (zero_run >= 16) {
                jw_put_bits(w, ac_ht->code[0xF0u], ac_ht->len[0xF0u]); /* ZRL */
                zero_run -= 16;
            }
            int ac_cat = jpeg_bit_category(val);
            uint8_t sym = (uint8_t)((zero_run << 4) | ac_cat);
            jw_put_bits(w, ac_ht->code[sym], ac_ht->len[sym]);
            uint32_t bits = (val < 0) ? (uint32_t)(val + ((1 << ac_cat) - 1)) : (uint32_t)val;
            jw_put_bits(w, bits, ac_cat);
            zero_run = 0;
        }
    }
    if (last_nz < 63) {
        jw_put_bits(w, ac_ht->code[0x00u], ac_ht->len[0x00u]); /* EOB */
    }
}

TriPiVideoError tripi_wan21_jpeg_encode_rgb24(const uint8_t *rgb24,
                                              uint32_t width,
                                              uint32_t height,
                                              int quality,
                                              uint8_t **out_jpg,
                                              size_t *out_len,
                                              char *err,
                                              size_t err_cap) {
    if (!rgb24 || !out_jpg || !out_len || width == 0u || height == 0u ||
        width > 65535u || height > 65535u) {
        w21_set_err(err, err_cap, "invalid arguments to JPEG encoder");
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }
    *out_jpg = NULL;
    *out_len = 0u;
    if (quality < 1) quality = 1;
    if (quality > 100) quality = 100;

    int scale = (quality < 50) ? (5000 / quality) : (200 - 2 * quality);
    uint8_t q_lum[64], q_chr[64];
    for (int i = 0; i < 64; i++) {
        int z = JPEG_ZIGZAG[i];
        int ql = ((int)JPEG_STD_LUM_QUANT[z] * scale + 50) / 100;
        int qc = ((int)JPEG_STD_CHR_QUANT[z] * scale + 50) / 100;
        if (ql < 1) ql = 1; else if (ql > 255) ql = 255;
        if (qc < 1) qc = 1; else if (qc > 255) qc = 255;
        q_lum[i] = (uint8_t)ql;
        q_chr[i] = (uint8_t)qc;
    }

    float cos_t[64];
    for (int u = 0; u < 8; u++) {
        double alpha = (u == 0) ? (1.0 / sqrt(2.0)) : 1.0;
        for (int x = 0; x < 8; x++) {
            cos_t[u * 8 + x] = (float)(0.5 * alpha * cos(((2.0 * x + 1.0) * (double)u * WAN21_PI) / 16.0));
        }
    }

    JpegHuffTable dc_lum, ac_lum, dc_chr, ac_chr;
    jpeg_build_huff(JPEG_DC_LUM_BITS, JPEG_DC_LUM_VALS, &dc_lum);
    jpeg_build_huff(JPEG_AC_LUM_BITS, JPEG_AC_LUM_VALS, &ac_lum);
    jpeg_build_huff(JPEG_DC_CHR_BITS, JPEG_DC_CHR_VALS, &dc_chr);
    jpeg_build_huff(JPEG_AC_CHR_BITS, JPEG_AC_CHR_VALS, &ac_chr);

    JpegWriter jw;
    memset(&jw, 0, sizeof(jw));

    /* SOI + APP0 (JFIF 1.01) */
    jw_put_byte(&jw, 0xFFu); jw_put_byte(&jw, 0xD8u);
    static const uint8_t APP0[18] = {
        0xFF, 0xE0, 0x00, 0x10, 'J','F','I','F',0x00, 0x01,0x01, 0x00, 0x00,0x01, 0x00,0x01, 0x00,0x00
    };
    jw_put_bytes(&jw, APP0, sizeof(APP0));

    /* DQT 0 (Y) & DQT 1 (CbCr) */
    jw_put_byte(&jw, 0xFFu); jw_put_byte(&jw, 0xDBu);
    jw_put_be16(&jw, 67u); jw_put_byte(&jw, 0x00u); jw_put_bytes(&jw, q_lum, 64u);
    jw_put_byte(&jw, 0xFFu); jw_put_byte(&jw, 0xDBu);
    jw_put_be16(&jw, 67u); jw_put_byte(&jw, 0x01u); jw_put_bytes(&jw, q_chr, 64u);

    /* SOF0 (Baseline DCT, 8-bit, 4:4:4 YCbCr) */
    jw_put_byte(&jw, 0xFFu); jw_put_byte(&jw, 0xC0u);
    jw_put_be16(&jw, 17u);
    jw_put_byte(&jw, 8u);
    jw_put_be16(&jw, (uint16_t)height);
    jw_put_be16(&jw, (uint16_t)width);
    jw_put_byte(&jw, 3u);
    jw_put_byte(&jw, 1u); jw_put_byte(&jw, 0x11u); jw_put_byte(&jw, 0u);
    jw_put_byte(&jw, 2u); jw_put_byte(&jw, 0x11u); jw_put_byte(&jw, 1u);
    jw_put_byte(&jw, 3u); jw_put_byte(&jw, 0x11u); jw_put_byte(&jw, 1u);

    /* DHT tables */
    jpeg_write_dht(&jw, 0x00u, JPEG_DC_LUM_BITS, JPEG_DC_LUM_VALS, sizeof(JPEG_DC_LUM_VALS));
    jpeg_write_dht(&jw, 0x10u, JPEG_AC_LUM_BITS, JPEG_AC_LUM_VALS, sizeof(JPEG_AC_LUM_VALS));
    jpeg_write_dht(&jw, 0x01u, JPEG_DC_CHR_BITS, JPEG_DC_CHR_VALS, sizeof(JPEG_DC_CHR_VALS));
    jpeg_write_dht(&jw, 0x11u, JPEG_AC_CHR_BITS, JPEG_AC_CHR_VALS, sizeof(JPEG_AC_CHR_VALS));

    /* SOS */
    jw_put_byte(&jw, 0xFFu); jw_put_byte(&jw, 0xDAu);
    jw_put_be16(&jw, 12u);
    jw_put_byte(&jw, 3u);
    jw_put_byte(&jw, 1u); jw_put_byte(&jw, 0x00u);
    jw_put_byte(&jw, 2u); jw_put_byte(&jw, 0x11u);
    jw_put_byte(&jw, 3u); jw_put_byte(&jw, 0x11u);
    jw_put_byte(&jw, 0u); jw_put_byte(&jw, 63u); jw_put_byte(&jw, 0u);

    int prev_y = 0, prev_cb = 0, prev_cr = 0;
    float blk_y[64], blk_cb[64], blk_cr[64];

    for (uint32_t by = 0u; by < height; by += 8u) {
        for (uint32_t bx = 0u; bx < width; bx += 8u) {
            for (uint32_t dy = 0u; dy < 8u; dy++) {
                uint32_t y = (by + dy < height) ? (by + dy) : (height - 1u);
                for (uint32_t dx = 0u; dx < 8u; dx++) {
                    uint32_t x = (bx + dx < width) ? (bx + dx) : (width - 1u);
                    const uint8_t *px = rgb24 + ((size_t)y * (size_t)width + (size_t)x) * 3u;
                    float R = (float)px[0], G = (float)px[1], B = (float)px[2];
                    blk_y[dy * 8u + dx]  =  0.299f * R + 0.587f * G + 0.114f * B - 128.0f;
                    blk_cb[dy * 8u + dx] = -0.168736f * R - 0.331264f * G + 0.5f * B;
                    blk_cr[dy * 8u + dx] =  0.5f * R - 0.418688f * G - 0.081312f * B;
                }
            }
            jpeg_encode_block(&jw, blk_y,  cos_t, q_lum, &dc_lum, &ac_lum, &prev_y);
            jpeg_encode_block(&jw, blk_cb, cos_t, q_chr, &dc_chr, &ac_chr, &prev_cb);
            jpeg_encode_block(&jw, blk_cr, cos_t, q_chr, &dc_chr, &ac_chr, &prev_cr);
        }
    }
    jw_flush_bits(&jw);
    /* EOI */
    jw_put_byte(&jw, 0xFFu); jw_put_byte(&jw, 0xD9u);

    if (jw.oom) {
        free(jw.buf);
        w21_set_err(err, err_cap, "OOM encoding JPEG frame");
        return TRIPI_VIDEO_ERR_OOM;
    }
    *out_jpg = jw.buf;
    *out_len = jw.len;
    return TRIPI_VIDEO_OK;
}

/* ============================================================================
 * Stage 4B: Pure-C11 RIFF/AVI1 MJPEG Muxer, PNG Sequence, & Opt-In ffmpeg MP4
 * ============================================================================ */

static void put_le16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void put_le32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

TriPiVideoError tripi_wan21_mux_avi_mjpeg(const uint8_t *frames_rgb24,
                                          uint32_t n_frames,
                                          uint32_t width,
                                          uint32_t height,
                                          uint32_t fps,
                                          int jpeg_quality,
                                          const TriPiVideoCancelToken *cancel,
                                          uint8_t **out_avi,
                                          size_t *out_len,
                                          char *err,
                                          size_t err_cap) {
    if (!frames_rgb24 || !out_avi || !out_len || n_frames == 0u ||
        width == 0u || height == 0u || fps == 0u) {
        w21_set_err(err, err_cap, "invalid arguments to MJPEG-in-AVI muxer");
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }
    *out_avi = NULL;
    *out_len = 0u;

    uint8_t **jpegs = (uint8_t **)calloc(n_frames, sizeof(uint8_t *));
    size_t   *jlens = (size_t   *)calloc(n_frames, sizeof(size_t));
    if (!jpegs || !jlens) {
        free(jpegs); free(jlens);
        w21_set_err(err, err_cap, "OOM allocating JPEG frame table");
        return TRIPI_VIDEO_ERR_OOM;
    }

    size_t frame_bytes = (size_t)width * (size_t)height * 3u;
    size_t max_jpg = 0u;
    size_t movi_data_bytes = 0u;

    for (uint32_t f = 0u; f < n_frames; f++) {
        if (tripi_video_cancel_is_set(cancel)) {
            for (uint32_t k = 0u; k < f; k++) free(jpegs[k]);
            free(jpegs); free(jlens);
            w21_set_err(err, err_cap, "AVI muxing cancelled at frame %u/%u", f, n_frames);
            return TRIPI_VIDEO_ERR_CANCELLED;
        }
        TriPiVideoError rc = tripi_wan21_jpeg_encode_rgb24(
            frames_rgb24 + (size_t)f * frame_bytes, width, height, jpeg_quality,
            &jpegs[f], &jlens[f], err, err_cap);
        if (rc != TRIPI_VIDEO_OK) {
            for (uint32_t k = 0u; k < f; k++) free(jpegs[k]);
            free(jpegs); free(jlens);
            return rc;
        }
        if (jlens[f] > max_jpg) max_jpg = jlens[f];
        size_t padded = (jlens[f] + 1u) & ~(size_t)1u;
        movi_data_bytes += 8u + padded; /* '00dc' + size + data + pad */
    }

    /* Exact RIFF/AVI1 layout:
     *   RIFF (12): 'RIFF' <riff_sz> 'AVI '
     *   LIST hdrl (12 + 64 + 124 = 200):
     *     'LIST' <192> 'hdrl'
     *     'avih' <56> [56 bytes]                   (64 bytes)
     *     'LIST' <116> 'strl'                      (12 bytes)
     *       'strh' <56> [56 bytes]                 (64 bytes)
     *       'strf' <40> [40 bytes BITMAPINFOHEADER](48 bytes)
     *   LIST movi (12 + movi_data_bytes):
     *     'LIST' <4 + movi_data_bytes> 'movi'
     *     <frames...>
     *   idx1 (8 + 16 * n_frames)
     */
    const size_t strl_payload = 4u + (8u + 56u) + (8u + 40u); /* 116 */
    const size_t hdrl_payload = 4u + (8u + 56u) + (8u + strl_payload); /* 192 */
    const size_t movi_payload = 4u + movi_data_bytes;
    const size_t idx1_payload = 16u * (size_t)n_frames;
    const size_t total_size   = 12u + (8u + hdrl_payload) + (8u + movi_payload) + (8u + idx1_payload);

    if (total_size > (size_t)UINT32_MAX) {
        for (uint32_t k = 0u; k < n_frames; k++) free(jpegs[k]);
        free(jpegs); free(jlens);
        w21_set_err(err, err_cap, "AVI container exceeds 4 GiB RIFF limit");
        return TRIPI_VIDEO_ERR_OVERFLOW;
    }

    uint8_t *avi = (uint8_t *)calloc(1u, total_size);
    if (!avi) {
        for (uint32_t k = 0u; k < n_frames; k++) free(jpegs[k]);
        free(jpegs); free(jlens);
        w21_set_err(err, err_cap, "OOM allocating AVI container");
        return TRIPI_VIDEO_ERR_OOM;
    }

    uint8_t *p = avi;
    /* RIFF header */
    memcpy(p, "RIFF", 4u); put_le32(p + 4u, (uint32_t)(total_size - 8u)); memcpy(p + 8u, "AVI ", 4u);
    p += 12u;

    /* LIST hdrl */
    memcpy(p, "LIST", 4u); put_le32(p + 4u, (uint32_t)hdrl_payload); memcpy(p + 8u, "hdrl", 4u);
    p += 12u;

    /* avih (56 bytes) */
    memcpy(p, "avih", 4u); put_le32(p + 4u, 56u);
    p += 8u;
    put_le32(p +  0u, 1000000u / fps);                       /* dwMicroSecPerFrame */
    put_le32(p +  4u, (uint32_t)(max_jpg * fps));            /* dwMaxBytesPerSec */
    put_le32(p +  8u, 0u);                                   /* dwPaddingGranularity */
    put_le32(p + 12u, 0x00000010u);                          /* dwFlags = AVIF_HASINDEX */
    put_le32(p + 16u, n_frames);                             /* dwTotalFrames */
    put_le32(p + 20u, 0u);                                   /* dwInitialFrames */
    put_le32(p + 24u, 1u);                                   /* dwStreams */
    put_le32(p + 28u, (uint32_t)max_jpg);                    /* dwSuggestedBufferSize */
    put_le32(p + 32u, width);                                /* dwWidth */
    put_le32(p + 36u, height);                               /* dwHeight */
    p += 56u;

    /* LIST strl */
    memcpy(p, "LIST", 4u); put_le32(p + 4u, (uint32_t)strl_payload); memcpy(p + 8u, "strl", 4u);
    p += 12u;

    /* strh (56 bytes) */
    memcpy(p, "strh", 4u); put_le32(p + 4u, 56u);
    p += 8u;
    memcpy(p +  0u, "vids", 4u);                             /* fccType */
    memcpy(p +  4u, "MJPG", 4u);                             /* fccHandler */
    put_le32(p + 20u, 1u);                                   /* dwScale */
    put_le32(p + 24u, fps);                                  /* dwRate */
    put_le32(p + 32u, n_frames);                             /* dwLength */
    put_le32(p + 36u, (uint32_t)max_jpg);                    /* dwSuggestedBufferSize */
    put_le32(p + 40u, 0xFFFFFFFFu);                          /* dwQuality (default) */
    put_le16(p + 48u, 0u); put_le16(p + 50u, 0u);            /* rcFrame left, top */
    put_le16(p + 52u, (uint16_t)width);                      /* rcFrame right */
    put_le16(p + 54u, (uint16_t)height);                     /* rcFrame bottom */
    p += 56u;

    /* strf (40 bytes BITMAPINFOHEADER) */
    memcpy(p, "strf", 4u); put_le32(p + 4u, 40u);
    p += 8u;
    put_le32(p +  0u, 40u);                                  /* biSize */
    put_le32(p +  4u, width);                                /* biWidth */
    put_le32(p +  8u, height);                               /* biHeight */
    put_le16(p + 12u, 1u);                                   /* biPlanes */
    put_le16(p + 14u, 24u);                                  /* biBitCount */
    memcpy(p + 16u, "MJPG", 4u);                             /* biCompression */
    put_le32(p + 20u, (uint32_t)(width * height * 3u));      /* biSizeImage */
    p += 40u;

    /* LIST movi */
    memcpy(p, "LIST", 4u); put_le32(p + 4u, (uint32_t)movi_payload); memcpy(p + 8u, "movi", 4u);
    p += 12u;

    uint32_t *offsets = (uint32_t *)malloc(n_frames * sizeof(uint32_t));
    if (!offsets) {
        free(avi);
        for (uint32_t k = 0u; k < n_frames; k++) free(jpegs[k]);
        free(jpegs); free(jlens);
        w21_set_err(err, err_cap, "OOM allocating AVI index offsets");
        return TRIPI_VIDEO_ERR_OOM;
    }

    uint32_t movi_off = 4u; /* relative to start of 'movi' tag */
    for (uint32_t f = 0u; f < n_frames; f++) {
        offsets[f] = movi_off;
        memcpy(p, "00dc", 4u);
        put_le32(p + 4u, (uint32_t)jlens[f]);
        memcpy(p + 8u, jpegs[f], jlens[f]);
        size_t padded = (jlens[f] + 1u) & ~(size_t)1u;
        p += 8u + padded;
        movi_off += (uint32_t)(8u + padded);
    }

    /* idx1 */
    memcpy(p, "idx1", 4u); put_le32(p + 4u, (uint32_t)idx1_payload);
    p += 8u;
    for (uint32_t f = 0u; f < n_frames; f++) {
        memcpy(p, "00dc", 4u);
        put_le32(p +  4u, 0x00000010u); /* AVIIF_KEYFRAME */
        put_le32(p +  8u, offsets[f]);
        put_le32(p + 12u, (uint32_t)jlens[f]);
        p += 16u;
    }

    free(offsets);
    for (uint32_t k = 0u; k < n_frames; k++) free(jpegs[k]);
    free(jpegs); free(jlens);

    *out_avi = avi;
    *out_len = total_size;
    return TRIPI_VIDEO_OK;
}

static void w21_cleanup_png_seq_dir(const char *dir, bool remove_dir) {
    if (!dir || !dir[0] || strstr(dir, "..") != NULL) return;
    DIR *dp = opendir(dir);
    if (!dp) return;
    struct dirent *ent = NULL;
    char fpath[1024];
    while ((ent = readdir(dp)) != NULL) {
        const char *name = ent->d_name;
        size_t nl = strlen(name);
        if (nl > 10u && strncmp(name, "frame_", 6u) == 0 &&
            strcmp(name + nl - 4u, ".png") == 0) {
            int n = snprintf(fpath, sizeof(fpath), "%s/%s", dir, name);
            if (n > 0 && (size_t)n < sizeof(fpath)) {
                (void)unlink(fpath);
            }
        }
    }
    closedir(dp);
    if (remove_dir) {
        (void)rmdir(dir);
    }
}

static bool w21_has_vid_job_suffix(const char *path) {
    if (!path || !path[0]) return false;
    const char *slash = strrchr(path, '/');
    const char *leaf  = slash ? (slash + 1) : path;
    if (strncmp(leaf, "vid-", 4u) != 0 || strlen(leaf) != 36u) return false;
    for (size_t i = 4u; i < 36u; i++) {
        unsigned char c = (unsigned char)leaf[i];
        bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
        if (!ok) return false;
    }
    return true;
}

static _Atomic uint64_t g_w21_png_run_seq = 0u;

static TriPiVideoError w21_prepare_png_job_dir(const char *cfg_output_dir,
                                               char out_job_dir[TRIPI_VIDEO_PATH_MAX],
                                               bool *out_created_dir,
                                               char *err,
                                               size_t err_cap) {
    if (out_created_dir) *out_created_dir = false;
    out_job_dir[0] = '\0';
    if (!cfg_output_dir || !cfg_output_dir[0] || strstr(cfg_output_dir, "..") != NULL) {
        w21_set_err(err, err_cap, "invalid PNG output directory path");
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }

    size_t len = strlen(cfg_output_dir);
    while (len > 1u && cfg_output_dir[len - 1u] == '/') len--;
    if (len >= TRIPI_VIDEO_PATH_MAX) {
        w21_set_err(err, err_cap, "PNG output directory path too long");
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }
    char trimmed[TRIPI_VIDEO_PATH_MAX];
    memcpy(trimmed, cfg_output_dir, len);
    trimmed[len] = '\0';

    if (w21_has_vid_job_suffix(trimmed)) {
        /* Per-job subdirectory (<output_dir>/<job_id>) already isolated by TriPiVideoJobQueue */
        const char *slash = strrchr(trimmed, '/');
        if (slash && slash > trimmed) {
            char parent[TRIPI_VIDEO_PATH_MAX];
            size_t plen = (size_t)(slash - trimmed);
            memcpy(parent, trimmed, plen);
            parent[plen] = '\0';
            if (!w21_dir_exists(parent)) {
                if (mkdir(parent, 0755) != 0 && errno != EEXIST) {
                    w21_set_err(err, err_cap, "cannot create PNG parent dir %s: %s", parent, strerror(errno));
                    return TRIPI_VIDEO_ERR_BACKEND_FAILED;
                }
            }
        }
        if (mkdir(trimmed, 0755) != 0) {
            w21_set_err(err, err_cap, "cannot create isolated PNG job dir %s: %s", trimmed, strerror(errno));
            return TRIPI_VIDEO_ERR_BACKEND_FAILED;
        }
        snprintf(out_job_dir, TRIPI_VIDEO_PATH_MAX, "%s", trimmed);
        if (out_created_dir) *out_created_dir = true;
        return TRIPI_VIDEO_OK;
    }

    /* Direct tripi_wan21_generate() or default_output_dir fallback: create a unique per-run subdir */
    if (!w21_dir_exists(trimmed)) {
        if (mkdir(trimmed, 0755) != 0 && errno != EEXIST) {
            w21_set_err(err, err_cap, "cannot create PNG output root %s: %s", trimmed, strerror(errno));
            return TRIPI_VIDEO_ERR_BACKEND_FAILED;
        }
    }

    for (int attempt = 0; attempt < 16; attempt++) {
        uint64_t seq = atomic_fetch_add_explicit(&g_w21_png_run_seq, 1u, memory_order_relaxed) + 1u;
        uint8_t rnd[8];
        tripi_csprng_bytes(rnd, sizeof(rnd));
        char hex[17];
        static const char k_hex[] = "0123456789abcdef";
        for (int i = 0; i < 8; i++) {
            hex[2 * i]     = k_hex[(rnd[i] >> 4) & 0xFu];
            hex[2 * i + 1] = k_hex[rnd[i] & 0xFu];
        }
        hex[16] = '\0';

        int n;
        if (strcmp(trimmed, "/") == 0) {
            n = snprintf(out_job_dir, TRIPI_VIDEO_PATH_MAX, "/run-%ld-%llu-%s",
                         (long)getpid(), (unsigned long long)seq, hex);
        } else {
            n = snprintf(out_job_dir, TRIPI_VIDEO_PATH_MAX, "%s/run-%ld-%llu-%s",
                         trimmed, (long)getpid(), (unsigned long long)seq, hex);
        }
        if (n <= 0 || (size_t)n >= TRIPI_VIDEO_PATH_MAX) {
            out_job_dir[0] = '\0';
            w21_set_err(err, err_cap, "isolated PNG run dir path too long");
            return TRIPI_VIDEO_ERR_INVALID_ARG;
        }
        if (mkdir(out_job_dir, 0755) == 0) {
            if (out_created_dir) *out_created_dir = true;
            return TRIPI_VIDEO_OK;
        }
        if (errno != EEXIST) {
            w21_set_err(err, err_cap, "cannot create isolated PNG run dir %s: %s",
                        out_job_dir, strerror(errno));
            out_job_dir[0] = '\0';
            return TRIPI_VIDEO_ERR_BACKEND_FAILED;
        }
    }
    out_job_dir[0] = '\0';
    w21_set_err(err, err_cap, "failed creating unique PNG run dir after retries");
    return TRIPI_VIDEO_ERR_BACKEND_FAILED;
}

TriPiVideoError tripi_wan21_export_png_sequence(const uint8_t *frames_rgb24,
                                                uint32_t n_frames,
                                                uint32_t width,
                                                uint32_t height,
                                                const char *out_dir,
                                                const TriPiVideoCancelToken *cancel,
                                                char *err,
                                                size_t err_cap) {
    if (!frames_rgb24 || !out_dir || !out_dir[0] || n_frames == 0u || width == 0u || height == 0u) {
        w21_set_err(err, err_cap, "invalid arguments to PNG sequence export");
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }
    if (strstr(out_dir, "..") != NULL) {
        w21_set_err(err, err_cap, "invalid output directory path");
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }
    if (tripi_video_cancel_is_set(cancel)) {
        w21_set_err(err, err_cap, "PNG sequence export cancelled before start");
        return TRIPI_VIDEO_ERR_CANCELLED;
    }
    bool created_dir = false;
    if (!w21_dir_exists(out_dir)) {
        if (mkdir(out_dir, 0755) == 0) {
            created_dir = true;
        } else if (errno != EEXIST) {
            w21_set_err(err, err_cap, "cannot create PNG output dir %s: %s", out_dir, strerror(errno));
            return TRIPI_VIDEO_ERR_BACKEND_FAILED;
        }
    }

    size_t frame_bytes = (size_t)width * (size_t)height * 3u;
    uint32_t written = 0u;
    TriPiVideoError fail_rc = TRIPI_VIDEO_OK;
    for (uint32_t f = 0u; f < n_frames; f++) {
        if (tripi_video_cancel_is_set(cancel)) {
            w21_set_err(err, err_cap, "PNG sequence export cancelled at frame %u/%u", f, n_frames);
            fail_rc = TRIPI_VIDEO_ERR_CANCELLED;
            break;
        }
        char fpath[1024];
        int n = snprintf(fpath, sizeof(fpath), "%s/frame_%04u.png", out_dir, f);
        if (n <= 0 || (size_t)n >= sizeof(fpath)) {
            w21_set_err(err, err_cap, "PNG frame path too long");
            fail_rc = TRIPI_VIDEO_ERR_INVALID_ARG;
            break;
        }
        if (tripi_png_write_file(fpath, frames_rgb24 + (size_t)f * frame_bytes,
                                 (int)width, (int)height, 3) != 0) {
            w21_set_err(err, err_cap, "failed to write %s", fpath);
            fail_rc = TRIPI_VIDEO_ERR_BACKEND_FAILED;
            break;
        }
        written = f + 1u;
    }
    if (fail_rc != TRIPI_VIDEO_OK) {
        for (uint32_t f = 0u; f < written; f++) {
            char fpath[1024];
            int n = snprintf(fpath, sizeof(fpath), "%s/frame_%04u.png", out_dir, f);
            if (n > 0 && (size_t)n < sizeof(fpath)) (void)unlink(fpath);
        }
        if (created_dir) (void)rmdir(out_dir);
        return fail_rc;
    }
    return TRIPI_VIDEO_OK;
}

static bool is_safe_exec_arg(const char *s, bool allow_slashes) {
    if (!s || !s[0] || s[0] == '-') return false;
    if (strstr(s, "..") != NULL) return false;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p < 0x20u || *p >= 0x7Fu) return false;
        if (!allow_slashes && *p == '/') return false;
        /* Strictly reject shell metacharacters even though we NEVER invoke a shell */
        switch (*p) {
            case ';': case '|': case '&': case '$': case '`': case '<': case '>':
            case '(': case ')': case '{': case '}': case '[': case ']': case '!':
            case '#': case '*': case '?': case '~': case '\'': case '"': case '\\':
                return false;
            default:
                break;
        }
    }
    return true;
}

TriPiVideoError tripi_wan21_mux_ffmpeg_mp4(const uint8_t *frames_rgb24,
                                           uint32_t n_frames,
                                           uint32_t width,
                                           uint32_t height,
                                           uint32_t fps,
                                           const char *out_mp4_path,
                                           const char *ffmpeg_bin_opt,
                                           bool allow_ffmpeg_mux,
                                           const TriPiVideoCodecPolicy *codec_policy,
                                           const TriPiVideoCancelToken *cancel,
                                           char *err,
                                           size_t err_cap) {
    /* Fail closed by default unless explicitly opted in (--allow-ffmpeg-mux)! */
    if (!allow_ffmpeg_mux) {
        w21_set_err(err, err_cap, "ffmpeg MP4 muxing is disabled by default (pass --allow-ffmpeg-mux)");
        return TRIPI_VIDEO_ERR_CODEC_UNSUPPORTED;
    }
    if (!frames_rgb24 || n_frames == 0u || width == 0u || height == 0u || fps == 0u ||
        width > 8192u || height > 8192u || fps > 240u) {
        w21_set_err(err, err_cap, "invalid arguments to ffmpeg MP4 muxer");
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }

    /* Enforce Linlon VPU input-decode-only guard (CPU software libx264 only; never unverified VPU) */
    TriPiVideoCodecPolicy def_pol;
    if (!codec_policy) {
        tripi_video_codec_policy_default(&def_pol);
        codec_policy = &def_pol;
    }
    if (codec_policy->default_output_path == TRIPI_VIDEO_HW_LINLON_VPU) {
        TriPiVideoError prc = tripi_video_codec_check_output_encode(
            codec_policy, TRIPI_VIDEO_HW_LINLON_VPU, TRIPI_VIDEO_FOURCC_H264, err, err_cap);
        if (prc != TRIPI_VIDEO_OK) return prc;
    }

    const char *bin = (ffmpeg_bin_opt && ffmpeg_bin_opt[0]) ? ffmpeg_bin_opt : "ffmpeg";
    if (!is_safe_exec_arg(bin, true) || !is_safe_exec_arg(out_mp4_path, true)) {
        w21_set_err(err, err_cap, "unsafe ffmpeg binary or output path rejected");
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }
    if (tripi_video_cancel_is_set(cancel)) {
        w21_set_err(err, err_cap, "ffmpeg mux cancelled before start");
        return TRIPI_VIDEO_ERR_CANCELLED;
    }

    /* Use UNIX socketpair so parent sends with MSG_NOSIGNAL (TSan-safe, no SIGPIPE crash!) */
    int sv[2] = { -1, -1 };
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) {
        w21_set_err(err, err_cap, "socketpair failed: %s", strerror(errno));
        return TRIPI_VIDEO_ERR_BACKEND_FAILED;
    }

    char dim_arg[32], fps_arg[16];
    snprintf(dim_arg, sizeof(dim_arg), "%ux%u", width, height);
    snprintf(fps_arg, sizeof(fps_arg), "%u", fps);

    pid_t pid = fork();
    if (pid < 0) {
        close(sv[0]); close(sv[1]);
        w21_set_err(err, err_cap, "fork failed for ffmpeg: %s", strerror(errno));
        return TRIPI_VIDEO_ERR_BACKEND_FAILED;
    }
    if (pid == 0) {
        /* Child: strictly dup2 stdin and execvp with validated argv (ZERO shell!) */
        close(sv[0]);
        if (dup2(sv[1], STDIN_FILENO) < 0) _exit(126);
        close(sv[1]);
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            (void)dup2(devnull, STDOUT_FILENO);
            (void)dup2(devnull, STDERR_FILENO);
            close(devnull);
        }
        char *const argv[] = {
            (char *)bin,
            (char *)"-hide_banner",
            (char *)"-loglevel", (char *)"error",
            (char *)"-y",
            (char *)"-f", (char *)"rawvideo",
            (char *)"-pix_fmt", (char *)"rgb24",
            (char *)"-s", dim_arg,
            (char *)"-r", fps_arg,
            (char *)"-i", (char *)"pipe:0",
            (char *)"-c:v", (char *)"libx264",
            (char *)"-pix_fmt", (char *)"yuv420p",
            (char *)"-movflags", (char *)"+faststart",
            (char *)"--",
            (char *)out_mp4_path,
            NULL
        };
        execvp(bin, argv);
        _exit(127);
    }

    close(sv[1]);
    size_t total_bytes = (size_t)n_frames * (size_t)width * (size_t)height * 3u;
    size_t sent = 0u;
    bool cancelled = false;
    bool io_err = false;
    while (sent < total_bytes) {
        if (tripi_video_cancel_is_set(cancel)) {
            cancelled = true;
            break;
        }
        size_t chunk = total_bytes - sent;
        if (chunk > 65536u) chunk = 65536u;
        ssize_t n = send(sv[0], frames_rgb24 + sent, chunk, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            io_err = true;
            break;
        }
        if (n == 0) { io_err = true; break; }
        sent += (size_t)n;
    }
    (void)shutdown(sv[0], SHUT_WR);
    close(sv[0]);

    if (cancelled) {
        (void)kill(pid, SIGTERM);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}

    if (cancelled) {
        (void)unlink(out_mp4_path);
        w21_set_err(err, err_cap, "ffmpeg MP4 mux cancelled");
        return TRIPI_VIDEO_ERR_CANCELLED;
    }
    if (io_err || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        w21_set_err(err, err_cap, "ffmpeg MP4 mux failed (exit=%d)",
                    WIFEXITED(status) ? WEXITSTATUS(status) : -1);
        return TRIPI_VIDEO_ERR_BACKEND_FAILED;
    }
    return TRIPI_VIDEO_OK;
}

/* ============================================================================
 * Public Defaults, Model Detection, Phase-Sequential End-to-End Pipeline & Queue Glue
 * ============================================================================ */

void tripi_wan21_config_default(TriPiWan21GenConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->prompt           = NULL;
    cfg->negative_prompt  = "";
    cfg->width            = 480u;
    cfg->height           = 320u;
    cfg->n_frames         = 17u;
    cfg->fps              = 16u;
    cfg->steps            = 20u;
    cfg->cfg_scale        = 5.0f;
    cfg->flow_shift       = 3.0f;
    cfg->seed             = 42ULL;
    cfg->use_unipc        = true;
    cfg->teacache_thresh  = 0.0f;
    cfg->vae_tiling       = true;
    cfg->text_max_len     = TRIPI_WAN21_DEFAULT_TEXT_LEN;
    cfg->jpeg_quality     = 85;
    cfg->format           = TRIPI_VIDEO_FMT_AVI_MJPEG;
    cfg->allow_ffmpeg_mux = false;
    cfg->ffmpeg_bin       = NULL;
    cfg->output_dir       = NULL;
    cfg->n_threads        = 0;
    tripi_video_mem_limits_default(&cfg->mem_limits);
    tripi_video_codec_policy_default(&cfg->codec_policy);
}

bool tripi_wan21_is_model_dir(const char *path) {
    if (!path || !path[0] || !w21_dir_exists(path)) return false;
    char p1[1024], p2[1024], p3[1024];
    snprintf(p1, sizeof(p1), "%s/text_encoder", path);
    snprintf(p2, sizeof(p2), "%s/transformer", path);
    snprintf(p3, sizeof(p3), "%s/vae", path);
    return w21_dir_exists(p1) && w21_dir_exists(p2) && w21_dir_exists(p3);
}

static void notify_progress(const TriPiWan21GenConfig *cfg, TriPiVideoJobPhase phase,
                            uint32_t cur, uint32_t tot, double frac) {
    if (!cfg || !cfg->on_progress) return;
    TriPiVideoProgress p;
    memset(&p, 0, sizeof(p));
    p.phase           = phase;
    p.current_step    = cur;
    p.total_steps     = tot;
    p.progress        = frac;
    p.stage_rss_bytes = w21_current_rss_bytes();
    p.peak_rss_bytes  = p.stage_rss_bytes;
    cfg->on_progress(&p, cfg->progress_ctx);
}

static void notify_stage(const TriPiWan21GenConfig *cfg, TriPiWan21StageEvent ev,
                         uint64_t s1, uint64_t s2, uint64_t s3,
                         uint64_t *sim_peak) {
    uint64_t sum = s1 + s2 + s3;
    if (sim_peak && sum > *sim_peak) *sim_peak = sum;
    if (cfg && cfg->on_stage) cfg->on_stage(ev, s1, s2, s3, cfg->stage_ctx);
}

TriPiVideoError tripi_wan21_generate(const char *model_dir,
                                     const TriPiWan21GenConfig *cfg,
                                     TriPiVideoAsyncOutput *out,
                                     TriPiWan21Stats *stats,
                                     char *err,
                                     size_t err_cap) {
    if (!model_dir || !model_dir[0] || !cfg || !cfg->prompt || !out) {
        w21_set_err(err, err_cap, "invalid arguments to tripi_wan21_generate");
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }
    if (cfg->width == 0u || cfg->height == 0u || cfg->n_frames == 0u ||
        (cfg->width % 16u) != 0u || (cfg->height % 16u) != 0u ||
        cfg->width > 2048u || cfg->height > 2048u || cfg->n_frames > 257u ||
        cfg->steps > 200u || cfg->text_max_len > 2048u) {
        w21_set_err(err, err_cap,
                    "invalid Wan21 geometry/limits (w=%u h=%u frames=%u steps=%u text_len=%u; "
                    "max 2048x2048x257, steps<=200, text_len<=2048, w/h div by 16)",
                    cfg->width, cfg->height, cfg->n_frames, cfg->steps, cfg->text_max_len);
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }
    memset(out, 0, sizeof(*out));
    TriPiWan21Stats local_stats;
    memset(&local_stats, 0, sizeof(local_stats));

    if (cfg->format == TRIPI_VIDEO_FMT_MP4_FFMPEG && !cfg->allow_ffmpeg_mux) {
        w21_set_err(err, err_cap, "mp4 output requires opt-in --allow-ffmpeg-mux");
        return TRIPI_VIDEO_ERR_CODEC_UNSUPPORTED;
    }

    /* Fail-closed Linlon VPU input-decode-only guard */
    if (cfg->codec_policy.default_output_path == TRIPI_VIDEO_HW_LINLON_VPU) {
        TriPiVideoError prc = tripi_video_codec_check_output_encode(
            &cfg->codec_policy, TRIPI_VIDEO_HW_LINLON_VPU, TRIPI_VIDEO_FOURCC_H264, err, err_cap);
        if (prc != TRIPI_VIDEO_OK) return prc;
    }

    uint32_t fps = cfg->fps ? cfg->fps : 16u;
    int text_len = cfg->text_max_len ? (int)cfg->text_max_len : TRIPI_WAN21_DEFAULT_TEXT_LEN;

    /* Enforce cfg->mem_limits pre-load before loading any stage weights or buffers. */
    {
        TriPiVideoMemLimits eff_lim = cfg->mem_limits;
        if (eff_lim.total_unified_ram_bytes == 0ULL &&
            eff_lim.os_and_service_reserve == 0ULL &&
            eff_lim.hard_ceiling_bytes == 0ULL) {
            tripi_video_mem_limits_default(&eff_lim);
        }
        TriPiVideoModelSpec mspec;
        tripi_video_model_spec_wan21_1_3b(&mspec);
        TriPiVideoJobRequest jreq;
        memset(&jreq, 0, sizeof(jreq));
        jreq.width          = cfg->width;
        jreq.height         = cfg->height;
        jreq.n_frames       = cfg->n_frames;
        jreq.fps            = fps;
        jreq.use_cfg        = (cfg->cfg_scale > 1.0f);
        jreq.spatial_tile_w = cfg->vae_tiling ? 256u : 0u;
        jreq.spatial_tile_h = cfg->vae_tiling ? 256u : 0u;
        TriPiVideoMemBudget bud;
        TriPiVideoError brc = tripi_video_estimate_budget(&mspec, &jreq, &eff_lim, &bud, err, err_cap);
        if (brc != TRIPI_VIDEO_OK) {
            return brc;
        }
    }

    double t_total0 = w21_now_ms();

    /* ========================================================================
     * STAGE 1: Load UMT5-XXL -> Encode Pos & Neg Prompts -> COMPLETELY UNLOAD!
     * ======================================================================== */
    notify_progress(cfg, TRIPI_VIDEO_PHASE_TEXT_ENCODE, 0u, cfg->steps, 0.02);
    double t1_0 = w21_now_ms();

    TriPiWan21Umt5 *umt5 = tripi_wan21_umt5_load(model_dir, NULL, cfg->n_threads, err, err_cap);
    if (!umt5) return TRIPI_VIDEO_ERR_BACKEND_FAILED;

    TriPiWan21Umt5Config ucfg;
    tripi_wan21_umt5_get_config(umt5, &ucfg);
    uint64_t s1_bytes = tripi_wan21_umt5_weight_bytes(umt5);
    local_stats.stage1_weight_bytes = s1_bytes;
    notify_stage(cfg, TRIPI_WAN21_STAGE_UMT5_LOADED, s1_bytes, 0u, 0u,
                 &local_stats.simultaneous_peak_weight_bytes);

    bool need_neg = (cfg->cfg_scale > 1.0f);
    size_t emb_elems = (size_t)text_len * (size_t)ucfg.d_model;
    float *cond_emb   = (float *)w21_alloc64(emb_elems * sizeof(float));
    float *uncond_emb = need_neg ? (float *)w21_alloc64(emb_elems * sizeof(float)) : NULL;
    if (!cond_emb || (need_neg && !uncond_emb)) {
        free(cond_emb); free(uncond_emb);
        tripi_wan21_umt5_free(umt5);
        notify_stage(cfg, TRIPI_WAN21_STAGE_UMT5_FREED, 0u, 0u, 0u,
                     &local_stats.simultaneous_peak_weight_bytes);
        w21_set_err(err, err_cap, "OOM allocating text embeddings");
        return TRIPI_VIDEO_ERR_OOM;
    }

    TriPiVideoError rc = tripi_wan21_umt5_encode(umt5, cfg->prompt, text_len, cfg->cancel,
                                                 cond_emb, NULL, err, err_cap);
    if (rc == TRIPI_VIDEO_OK && need_neg) {
        rc = tripi_wan21_umt5_encode(umt5, cfg->negative_prompt ? cfg->negative_prompt : "",
                                     text_len, cfg->cancel, uncond_emb, NULL, err, err_cap);
    }
    local_stats.peak_rss_stage1_bytes = w21_current_rss_bytes();

    /* STRICT PHASE-SEQUENTIAL INVARIANT: FREE UMT5-XXL COMPLETELY BEFORE STAGE 2! */
    tripi_wan21_umt5_free(umt5);
    umt5 = NULL;
    notify_stage(cfg, TRIPI_WAN21_STAGE_UMT5_FREED, 0u, 0u, 0u,
                 &local_stats.simultaneous_peak_weight_bytes);
    local_stats.text_encode_ms = w21_now_ms() - t1_0;
    if (rc != TRIPI_VIDEO_OK) {
        free(cond_emb); free(uncond_emb);
        return rc;
    }
    notify_progress(cfg, TRIPI_VIDEO_PHASE_DENOISE, 0u, cfg->steps, 0.15);

    /* ========================================================================
     * STAGE 2: Load WanModel 3D DiT -> Denoise -> COMPLETELY UNLOAD!
     * ======================================================================== */
    double t2_0 = w21_now_ms();
    TriPiWan21Dit *dit = tripi_wan21_dit_load(model_dir, cfg->n_threads, err, err_cap);
    if (!dit) {
        free(cond_emb); free(uncond_emb);
        return TRIPI_VIDEO_ERR_BACKEND_FAILED;
    }
    TriPiWan21DitConfig dcfg;
    tripi_wan21_dit_get_config(dit, &dcfg);
    uint64_t s2_bytes = tripi_wan21_dit_weight_bytes(dit);
    local_stats.stage2_weight_bytes = s2_bytes;
    notify_stage(cfg, TRIPI_WAN21_STAGE_DIT_LOADED, 0u, s2_bytes, 0u,
                 &local_stats.simultaneous_peak_weight_bytes);

    int lat_h = (int)(cfg->height / 8u);
    int lat_w = (int)(cfg->width  / 8u);
    int lat_t = (cfg->n_frames <= 1u) ? 1 : (1 + (int)((cfg->n_frames - 1u + 3u) / 4u));
    if (lat_h < dcfg.patch_h || lat_w < dcfg.patch_w ||
        (lat_h % dcfg.patch_h) != 0 || (lat_w % dcfg.patch_w) != 0) {
        free(cond_emb); free(uncond_emb);
        tripi_wan21_dit_free(dit);
        notify_stage(cfg, TRIPI_WAN21_STAGE_DIT_FREED, 0u, 0u, 0u,
                     &local_stats.simultaneous_peak_weight_bytes);
        w21_set_err(err, err_cap, "resolution %ux%u incompatible with VAE*patch divisibility",
                    cfg->width, cfg->height);
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }

    size_t lat_elems = (size_t)dcfg.out_channels * (size_t)lat_t * (size_t)lat_h * (size_t)lat_w;
    float *latents = (float *)w21_alloc64(lat_elems * sizeof(float));
    if (!latents) {
        free(cond_emb); free(uncond_emb);
        tripi_wan21_dit_free(dit);
        notify_stage(cfg, TRIPI_WAN21_STAGE_DIT_FREED, 0u, 0u, 0u,
                     &local_stats.simultaneous_peak_weight_bytes);
        w21_set_err(err, err_cap, "OOM allocating video latents");
        return TRIPI_VIDEO_ERR_OOM;
    }

    rc = tripi_wan21_dit_denoise(dit, cond_emb, uncond_emb, text_len,
                                 lat_t, lat_h, lat_w, cfg, latents,
                                 &local_stats, err, err_cap);
    local_stats.peak_rss_stage2_bytes = w21_current_rss_bytes();

    /* STRICT PHASE-SEQUENTIAL INVARIANT: FREE DiT + TEXT EMBEDS BEFORE STAGE 3! */
    free(cond_emb);   cond_emb = NULL;
    free(uncond_emb); uncond_emb = NULL;
    tripi_wan21_dit_free(dit);
    dit = NULL;
    notify_stage(cfg, TRIPI_WAN21_STAGE_DIT_FREED, 0u, 0u, 0u,
                 &local_stats.simultaneous_peak_weight_bytes);
    local_stats.dit_ms = w21_now_ms() - t2_0;
    if (rc != TRIPI_VIDEO_OK) {
        free(latents);
        return rc;
    }
    notify_progress(cfg, TRIPI_VIDEO_PHASE_VAE_DECODE, cfg->steps, cfg->steps, 0.86);

    /* ========================================================================
     * STAGE 3: Load Causal 3D AutoencoderKLWan VAE -> Decode -> UNLOAD!
     * ======================================================================== */
    double t3_0 = w21_now_ms();
    TriPiWan21Vae *vae = tripi_wan21_vae_load(model_dir, cfg->n_threads, err, err_cap);
    if (!vae) {
        free(latents);
        return TRIPI_VIDEO_ERR_BACKEND_FAILED;
    }
    uint64_t s3_bytes = tripi_wan21_vae_weight_bytes(vae);
    local_stats.stage3_weight_bytes = s3_bytes;
    notify_stage(cfg, TRIPI_WAN21_STAGE_VAE_LOADED, 0u, 0u, s3_bytes,
                 &local_stats.simultaneous_peak_weight_bytes);

    int out_frames = tripi_wan21_vae_output_frames(vae, lat_t);
    int out_w = lat_w * 8;
    int out_h = lat_h * 8;
    size_t rgb_bytes = (size_t)out_frames * (size_t)out_h * (size_t)out_w * 3u;
    uint8_t *rgb_u8 = (uint8_t *)malloc(rgb_bytes);
    if (!rgb_u8) {
        free(latents);
        tripi_wan21_vae_free(vae);
        notify_stage(cfg, TRIPI_WAN21_STAGE_VAE_FREED, 0u, 0u, 0u,
                     &local_stats.simultaneous_peak_weight_bytes);
        w21_set_err(err, err_cap, "OOM allocating decoded RGB frames");
        return TRIPI_VIDEO_ERR_OOM;
    }

    TriPiWan21VaeDecodeOpts vopts;
    tripi_wan21_vae_decode_opts_default(&vopts);
    vopts.unscale_latents    = true;
    vopts.use_feat_cache     = true;
    vopts.temporal_chunk_lat = 1;
    vopts.use_spatial_tiling = cfg->vae_tiling;
    vopts.cancel             = cfg->cancel;

    rc = tripi_wan21_vae_decode(vae, latents, lat_t, lat_h, lat_w, &vopts,
                                NULL, rgb_u8, err, err_cap);
    local_stats.peak_rss_stage3_bytes = w21_current_rss_bytes();

    free(latents);
    tripi_wan21_vae_free(vae);
    vae = NULL;
    notify_stage(cfg, TRIPI_WAN21_STAGE_VAE_FREED, 0u, 0u, 0u,
                 &local_stats.simultaneous_peak_weight_bytes);
    local_stats.vae_ms = w21_now_ms() - t3_0;
    if (rc != TRIPI_VIDEO_OK) {
        free(rgb_u8);
        return rc;
    }

    /* Trim to requested frame count if caller requested slightly fewer than 1+4k */
    uint32_t eff_frames = ((uint32_t)out_frames > cfg->n_frames && cfg->n_frames > 0u)
                              ? cfg->n_frames
                              : (uint32_t)out_frames;

    /* ========================================================================
     * STAGE 4: Container Mux (MJPEG-in-AVI / PNG-sequence / Opt-in ffmpeg MP4)
     * ======================================================================== */
    notify_progress(cfg, TRIPI_VIDEO_PHASE_MUX, cfg->steps, cfg->steps, 0.95);
    double t4_0 = w21_now_ms();

    /* Always encode frame 0 as a poster PNG for D4 preview/thumbnail */
    (void)tripi_png_encode_mem(rgb_u8, out_w, out_h, 3, &out->poster_png, &out->poster_png_len);

    if (cfg->format == TRIPI_VIDEO_FMT_AVI_MJPEG) {
        rc = tripi_wan21_mux_avi_mjpeg(rgb_u8, eff_frames, (uint32_t)out_w, (uint32_t)out_h,
                                       fps, cfg->jpeg_quality ? cfg->jpeg_quality : 85,
                                       cfg->cancel, &out->data, &out->data_len, err, err_cap);
        snprintf(out->content_type, sizeof(out->content_type), "%s", "video/x-msvideo");
        snprintf(out->filename, sizeof(out->filename), "%s", "wan21_video.avi");
    } else if (cfg->format == TRIPI_VIDEO_FMT_PNG_SEQ) {
        char job_dir[TRIPI_VIDEO_PATH_MAX];
        job_dir[0] = '\0';
        bool created_job_dir = false;
        if (cfg->output_dir && cfg->output_dir[0]) {
            rc = w21_prepare_png_job_dir(cfg->output_dir, job_dir, &created_job_dir, err, err_cap);
            if (rc == TRIPI_VIDEO_OK) {
                rc = tripi_wan21_export_png_sequence(rgb_u8, eff_frames, (uint32_t)out_w, (uint32_t)out_h,
                                                     job_dir, cfg->cancel, err, err_cap);
            }
            if (rc == TRIPI_VIDEO_OK && tripi_video_cancel_is_set(cfg->cancel)) {
                rc = TRIPI_VIDEO_ERR_CANCELLED;
                w21_set_err(err, err_cap, "PNG sequence generation cancelled");
            }
        } else {
            rc = TRIPI_VIDEO_OK;
        }
        if (rc == TRIPI_VIDEO_OK) {
            if (tripi_png_encode_mem(rgb_u8, out_w, out_h, 3, &out->data, &out->data_len) != 0) {
                rc = TRIPI_VIDEO_ERR_OOM;
                w21_set_err(err, err_cap, "failed encoding frame 0 PNG");
            } else {
                snprintf(out->content_type, sizeof(out->content_type), "%s", "image/png");
                snprintf(out->filename, sizeof(out->filename), "%s", "frame_0000.png");
                if (job_dir[0]) {
                    snprintf(out->output_dir, sizeof(out->output_dir), "%s", job_dir);
                }
            }
        }
        if (rc != TRIPI_VIDEO_OK && created_job_dir && job_dir[0]) {
            w21_cleanup_png_seq_dir(job_dir, true);
            out->output_dir[0] = '\0';
        }
    } else if (cfg->format == TRIPI_VIDEO_FMT_MP4_FFMPEG) {
        char tmp_mp4[512];
        const char *base_dir = (cfg->output_dir && cfg->output_dir[0]) ? cfg->output_dir : "/tmp";
        int tn = snprintf(tmp_mp4, sizeof(tmp_mp4), "%s/tripi_wan21_XXXXXX.mp4", base_dir);
        if (tn < 0 || (size_t)tn >= sizeof(tmp_mp4)) {
            rc = TRIPI_VIDEO_ERR_INVALID_ARG;
            w21_set_err(err, err_cap, "output directory path too long for temporary MP4");
        } else {
            int tfd = mkstemps(tmp_mp4, 4);
            if (tfd < 0) {
                rc = TRIPI_VIDEO_ERR_BACKEND_FAILED;
                w21_set_err(err, err_cap, "mkstemps failed in '%s': %s", base_dir, strerror(errno));
            } else {
                close(tfd);
                rc = tripi_wan21_mux_ffmpeg_mp4(rgb_u8, eff_frames, (uint32_t)out_w, (uint32_t)out_h,
                                                fps, tmp_mp4, cfg->ffmpeg_bin, cfg->allow_ffmpeg_mux,
                                                &cfg->codec_policy, cfg->cancel, err, err_cap);
                if (rc == TRIPI_VIDEO_OK) {
                    int rfd = open(tmp_mp4, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
                    struct stat mst;
                    if (rfd < 0 || fstat(rfd, &mst) != 0 || !S_ISREG(mst.st_mode) || mst.st_size <= 0) {
                        if (rfd >= 0) close(rfd);
                        rc = TRIPI_VIDEO_ERR_BACKEND_FAILED;
                        w21_set_err(err, err_cap, "failed reading muxed MP4 file");
                    } else {
                        FILE *mf = fdopen(rfd, "rb");
                        if (!mf) {
                            close(rfd);
                            rc = TRIPI_VIDEO_ERR_BACKEND_FAILED;
                            w21_set_err(err, err_cap, "fdopen failed for muxed MP4");
                        } else {
                            size_t msz = (size_t)mst.st_size;
                            out->data = (uint8_t *)malloc(msz);
                            if (!out->data) {
                                rc = TRIPI_VIDEO_ERR_OOM;
                                w21_set_err(err, err_cap, "OOM allocating %zu bytes for muxed MP4", msz);
                            } else {
                                size_t got = fread(out->data, 1u, msz, mf);
                                if (got != msz) {
                                    free(out->data);
                                    out->data = NULL;
                                    rc = TRIPI_VIDEO_ERR_BACKEND_FAILED;
                                    w21_set_err(err, err_cap, "I/O error reading muxed MP4 (%zu/%zu bytes)", got, msz);
                                } else {
                                    out->data_len = msz;
                                    snprintf(out->content_type, sizeof(out->content_type), "%s", "video/mp4");
                                    snprintf(out->filename, sizeof(out->filename), "%s", "wan21_video.mp4");
                                }
                            }
                            fclose(mf);
                        }
                    }
                }
                (void)unlink(tmp_mp4);
            }
        }
    } else {
        rc = TRIPI_VIDEO_ERR_INVALID_ARG;
        w21_set_err(err, err_cap, "unknown video container format");
    }

    free(rgb_u8);
    local_stats.mux_ms   = w21_now_ms() - t4_0;
    local_stats.total_ms = w21_now_ms() - t_total0;

    if (rc != TRIPI_VIDEO_OK) {
        tripi_video_async_output_free(out);
        return rc;
    }

    if (out->data && out->data_len > 0u) {
        tripi_sha256_bytes_hex(out->data, out->data_len, out->sha256_hex);
    }
    out->width                 = (uint32_t)out_w;
    out->height                = (uint32_t)out_h;
    out->n_frames              = eff_frames;
    out->fps                   = fps;
    out->text_encode_ms        = local_stats.text_encode_ms;
    out->dit_ms                = local_stats.dit_ms;
    out->vae_ms                = local_stats.vae_ms;
    out->mux_ms                = local_stats.mux_ms;
    out->total_ms              = local_stats.total_ms;
    out->peak_rss_stage1_bytes = local_stats.peak_rss_stage1_bytes;
    out->peak_rss_stage2_bytes = local_stats.peak_rss_stage2_bytes;
    out->peak_rss_stage3_bytes = local_stats.peak_rss_stage3_bytes;
    out->steps_executed        = local_stats.steps_executed;
    out->teacache_skipped      = local_stats.teacache_skipped;

    if (stats) *stats = local_stats;
    notify_progress(cfg, TRIPI_VIDEO_PHASE_DONE, cfg->steps, cfg->steps, 1.0);
    return TRIPI_VIDEO_OK;
}

TriPiVideoError tripi_wan21_queue_backend_exec(const TriPiVideoAsyncReq *req,
                                               const TriPiVideoCancelToken *cancel,
                                               TriPiVideoProgressFn on_progress,
                                               void *progress_ctx,
                                               TriPiVideoAsyncOutput *out,
                                               void *backend_ctx,
                                               char *err,
                                               size_t err_cap) {
    const TriPiWan21QueueBackendCtx *ctx = (const TriPiWan21QueueBackendCtx *)backend_ctx;
    if (!ctx || !ctx->model_dir[0] || !req || !out) {
        w21_set_err(err, err_cap, "Wan21 queue backend not configured");
        return TRIPI_VIDEO_ERR_INVALID_ARG;
    }
    TriPiWan21GenConfig cfg;
    tripi_wan21_config_default(&cfg);
    cfg.prompt           = req->prompt;
    cfg.negative_prompt  = req->negative_prompt ? req->negative_prompt : "";
    cfg.width            = req->width;
    cfg.height           = req->height;
    cfg.n_frames         = req->n_frames;
    cfg.fps              = req->fps ? req->fps : 16u;
    cfg.steps            = req->steps ? req->steps : 20u;
    cfg.cfg_scale        = req->cfg_scale;
    cfg.flow_shift       = (req->flow_shift > 0.0f) ? req->flow_shift : 3.0f;
    cfg.seed             = req->seed;
    cfg.use_unipc        = req->use_unipc;
    cfg.teacache_thresh  = req->teacache_thresh;
    cfg.vae_tiling       = req->vae_tiling || ctx->vae_tiling_default;
    cfg.format           = req->format;
    cfg.allow_ffmpeg_mux = req->allow_ffmpeg_mux && ctx->allow_ffmpeg_mux;
    cfg.ffmpeg_bin       = ctx->ffmpeg_bin[0] ? ctx->ffmpeg_bin : NULL;
    cfg.output_dir       = (req->output_dir && req->output_dir[0])
                               ? req->output_dir
                               : (ctx->default_output_dir[0] ? ctx->default_output_dir : NULL);
    cfg.n_threads        = req->n_threads ? req->n_threads : ctx->n_threads;
    cfg.mem_limits       = ctx->mem_limits;
    cfg.codec_policy     = ctx->codec_policy;
    cfg.cancel           = cancel;
    cfg.on_progress      = on_progress;
    cfg.progress_ctx     = progress_ctx;
    cfg.on_stage         = ctx->on_stage;
    cfg.stage_ctx        = ctx->stage_ctx;
    return tripi_wan21_generate(ctx->model_dir, &cfg, out, NULL, err, err_cap);
}
