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

static void w21_layernorm_f32(float *dst, const float *src,
                              const float *w_opt, const float *b_opt,
                              int D, float eps) {
    double sum = 0.0;
    for (int i = 0; i < D; i++) sum += (double)src[i];
    double mean = sum / (double)D;
    double var = 0.0;
    for (int i = 0; i < D; i++) {
        double d = (double)src[i] - mean;
        var += d * d;
    }
    float inv = (float)(1.0 / sqrt(var / (double)D + (double)eps));
    float mf  = (float)mean;
    if (w_opt && b_opt) {
        for (int i = 0; i < D; i++) dst[i] = (src[i] - mf) * inv * w_opt[i] + b_opt[i];
    } else if (w_opt) {
        for (int i = 0; i < D; i++) dst[i] = (src[i] - mf) * inv * w_opt[i];
    } else {
        for (int i = 0; i < D; i++) dst[i] = (src[i] - mf) * inv;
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
    uint16_t *w_bf16;  /* [N, k_pad] BF16 (half the RAM of F32!) */
    float    *b_f32;   /* Optional [N] bias */
} WanBf16Linear;

static void bf16_linear_free(WanBf16Linear *lin) {
    if (!lin) return;
    free(lin->w_bf16);
    free(lin->b_f32);
    memset(lin, 0, sizeof(*lin));
}

static int bf16_linear_load_w(WanBf16Linear *lin, const TriPiStTensor *t,
                              int exp_out, int exp_in, uint64_t *bytes_acc,
                              char *err, size_t err_cap) {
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
    uint16_t *wb = (uint16_t *)w21_alloc64(n_u16 * sizeof(uint16_t));
    if (!wb) {
        w21_set_err(err, err_cap, "OOM allocating BF16 weight %s", t->name);
        return -1;
    }
    if (t->dtype == TRIPI_ST_BF16) {
        for (int r = 0; r < exp_out; r++) {
            memcpy(wb + (size_t)r * (size_t)k_pad,
                   t->ptr + (size_t)r * (size_t)exp_in * 2u,
                   (size_t)exp_in * 2u);
        }
    } else if (t->dtype == TRIPI_ST_F32) {
        for (int r = 0; r < exp_out; r++) {
            const uint8_t *srow = t->ptr + (size_t)r * (size_t)exp_in * 4u;
            uint16_t      *drow = wb + (size_t)r * (size_t)k_pad;
            for (int k = 0; k < exp_in; k++) {
                float fv = 0.0f;
                memcpy(&fv, srow + (size_t)k * 4u, 4u);
                drow[k] = w21_f32_to_bf16(fv);
            }
        }
    } else {
        for (int r = 0; r < exp_out; r++) {
            uint16_t *drow = wb + (size_t)r * (size_t)k_pad;
            for (int k = 0; k < exp_in; k++) {
                drow[k] = w21_f32_to_bf16(w21_st_elem_f32(t, (size_t)r * (size_t)exp_in + (size_t)k));
            }
        }
    }

    free(lin->w_bf16);
    lin->out_dim = exp_out;
    lin->in_dim  = exp_in;
    lin->k_pad   = k_pad;
    lin->w_bf16  = wb;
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

typedef struct {
    const WanBf16Linear *lin;
    const float         *X;       /* [M, K] */
    float               *Y;       /* [M, y_stride] */
    int                  M;
    int                  y_stride;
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
    int n0 = (tid * N) / nt;
    int n1 = ((tid + 1) * N) / nt;
    if (n0 >= n1) return;

#if WAN21_HAS_BFMMLA
    const int nk4 = k_pad / 4;
    const size_t blk_stride = (size_t)4u * (size_t)nk4 * 8u;
    const bfloat16_t *wb = (const bfloat16_t *)lin->w_bf16;

    int oc = n0;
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
            tripi_bfmmla_4rows_m8(w0, w1, w2, w3,
                                  c->x_packed + (size_t)bi * blk_stride,
                                  nk4, mpairs, o0, o1, o2, o3);
            for (int m = 0; m < mc; m++) {
                float *ym = c->Y + (size_t)(m0 + m) * (size_t)ys + oc;
                ym[0] = o0[m] + b0;
                ym[1] = o1[m] + b1;
                ym[2] = o2[m] + b2;
                ym[3] = o3[m] + b3;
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
            tripi_bfmmla_4rows_m8(w0, w1, w2, w0,
                                  c->x_packed + (size_t)bi * blk_stride,
                                  nk4, mpairs, o0, o1, o2, o3);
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
    for (int oc = n0; oc < n1; oc++) {
        const uint16_t *wrow = lin->w_bf16 + (size_t)oc * (size_t)k_pad;
        float bias = lin->b_f32 ? lin->b_f32[oc] : 0.0f;
        for (int m = 0; m < M; m++) {
            const float *xrow = c->X + (size_t)m * (size_t)K;
            float sum = bias;
#if WAN21_HAS_NEON
            float32x4_t acc0 = vdupq_n_f32(0.0f);
            float32x4_t acc1 = vdupq_n_f32(0.0f);
            int k = 0;
            for (; k + 8 <= K; k += 8) {
                uint16x8_t bu = vld1q_u16(wrow + k);
                float32x4_t wf0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(bu), 16));
                float32x4_t wf1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(bu), 16));
                acc0 = vfmaq_f32(acc0, vld1q_f32(xrow + k),     wf0);
                acc1 = vfmaq_f32(acc1, vld1q_f32(xrow + k + 4), wf1);
            }
            sum += vaddvq_f32(vaddq_f32(acc0, acc1));
            for (; k < K; k++) sum += xrow[k] * w21_bf16_to_f32(wrow[k]);
#else
            for (int k = 0; k < K; k++) sum += xrow[k] * w21_bf16_to_f32(wrow[k]);
#endif
            c->Y[(size_t)m * (size_t)ys + (size_t)oc] = sum;
        }
    }
#endif
}

static int run_bf16_linear(TriPiExecutor *exec,
                           const WanBf16Linear *lin,
                           const float *X,
                           int M,
                           float *Y,
                           int y_stride) {
    if (!lin || !lin->w_bf16 || !X || !Y || M <= 0) return -1;
    WanMatmulCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.lin      = lin;
    ctx.X        = X;
    ctx.Y        = Y;
    ctx.M        = M;
    ctx.y_stride = y_stride;

#if WAN21_HAS_BFMMLA
    int nk4 = lin->k_pad / 4;
    int n_blks = (M + 7) / 8;
    size_t blk_stride = (size_t)4u * (size_t)nk4 * 8u;
    bfloat16_t *xp = (bfloat16_t *)w21_alloc64((size_t)n_blks * blk_stride * sizeof(bfloat16_t));
    if (!xp) return -1;
    const int K = lin->in_dim;

    for (int bi = 0; bi < n_blks; bi++) {
        int m0 = bi * 8;
        int mc = (M - m0 < 8) ? (M - m0) : 8;
        int mpairs = (mc + 1) / 2;
        bfloat16_t *blk_dst = xp + (size_t)bi * blk_stride;
        for (int p = 0; p < mpairs; p++) {
            int ma = m0 + 2 * p;
            int mb = ma + 1;
            const float *xa = X + (size_t)ma * (size_t)K;
            const float *xb = (mb < M) ? (X + (size_t)mb * (size_t)K) : NULL;
            bfloat16_t *pdst = blk_dst + (size_t)p * (size_t)nk4 * 8u;
            for (int g = 0; g < nk4; g++) {
                int k0 = g * 4;
                float fa[4] = {0}, fb[4] = {0};
                for (int r = 0; r < 4 && k0 + r < K; r++) {
                    fa[r] = xa[k0 + r];
                    fb[r] = xb ? xb[k0 + r] : 0.0f;
                }
                bfloat16x8_t pair = vcombine_bf16(vcvt_bf16_f32(vld1q_f32(fa)),
                                                  vcvt_bf16_f32(vld1q_f32(fb)));
                vst1q_bf16(pdst + (size_t)g * 8u, pair);
            }
        }
    }
    ctx.x_packed = xp;
    ctx.n_blks   = n_blks;
#endif

    if (exec && lin->out_dim >= 32) {
        tripi_executor_dispatch(exec, wan_bf16_matmul_task, &ctx);
    } else {
        wan_bf16_matmul_task(0, 1, &ctx);
    }

#if WAN21_HAS_BFMMLA
    free((void *)ctx.x_packed);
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
    uint64_t             total_weight_bytes;

    TriPiHfTokenizer    *hf_tok;
    WanSpmFallback      *spm_tok;

    /* For small vocabs: resident BF16 [vocab_size, d_model];
     * For 256K UMT5-XXL: on-demand lookup from shared_shard_path (saves 2.1 GiB RAM!). */
    uint16_t            *shared_bf16;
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

    if (n_threads <= 0) {
        const TriPiCpuTopo *topo = tripi_cpu_topo();
        enc->n_threads = (topo && topo->valid) ? 8 : 4;
    } else {
        enc->n_threads = n_threads;
    }
    if (enc->n_threads > TRIPI_EXEC_MAX_THREADS) enc->n_threads = TRIPI_EXEC_MAX_THREADS;
    if (enc->n_threads > 1) {
        TriPiExecutorConfig ecfg;
        tripi_executor_config_default(&ecfg);
        ecfg.n_threads  = enc->n_threads;
        ecfg.pin_caller = false;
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

    /* Stream ONE shard at a time: mmap -> convert to BF16 -> munmap! */
    for (int si = 0; si < shards.count; si++) {
        TriPiSafetensors *st = tripi_st_open(shards.paths[si], err, err_cap);
        if (!st) {
            shard_list_free(&shards);
            tripi_wan21_umt5_free(enc);
            return NULL;
        }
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
                        /* On-demand lookup from disk shard (saves ~2.1 GiB RAM on 256K vocab!) */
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
                        rc = bf16_linear_load_w(&L->q, t, inner, dm, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "layer.0.SelfAttention.k.weight") == 0)
                        rc = bf16_linear_load_w(&L->k, t, inner, dm, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "layer.0.SelfAttention.v.weight") == 0)
                        rc = bf16_linear_load_w(&L->v, t, inner, dm, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "layer.0.SelfAttention.o.weight") == 0)
                        rc = bf16_linear_load_w(&L->o, t, dm, inner, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "layer.0.SelfAttention.relative_attention_bias.weight") == 0) {
                        free(L->rel_bias);
                        L->rel_bias = load_vec_f32(t, n_bkt * enc->cfg.num_heads, &bytes_acc, err, err_cap);
                        if (!L->rel_bias) rc = -1;
                    } else if (strcmp(sub, "layer.0.layer_norm.weight") == 0) {
                        free(L->ln0);
                        L->ln0 = load_vec_f32(t, dm, &bytes_acc, err, err_cap);
                        if (!L->ln0) rc = -1;
                    } else if (strcmp(sub, "layer.1.DenseReluDense.wi_0.weight") == 0)
                        rc = bf16_linear_load_w(&L->wi_0, t, dff, dm, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "layer.1.DenseReluDense.wi_1.weight") == 0)
                        rc = bf16_linear_load_w(&L->wi_1, t, dff, dm, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "layer.1.DenseReluDense.wo.weight") == 0)
                        rc = bf16_linear_load_w(&L->wo, t, dm, dff, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "layer.1.layer_norm.weight") == 0) {
                        free(L->ln1);
                        L->ln1 = load_vec_f32(t, dm, &bytes_acc, err, err_cap);
                        if (!L->ln1) rc = -1;
                    }
                }
            }
            if (rc != 0) {
                tripi_st_close(st);
                shard_list_free(&shards);
                tripi_wan21_umt5_free(enc);
                return NULL;
            }
        }
        tripi_st_close(st);
    }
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

TriPiVideoError tripi_wan21_umt5_encode(const TriPiWan21Umt5 *enc,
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
    float *sc   = (float *)w21_alloc64((size_t)seq_len * sizeof(float));
    int   *bkt  = (int   *)malloc((size_t)seq_len * (size_t)seq_len * sizeof(int));
    if (!x || !h || !q || !k || !v || !attn || !ff0 || !ff1 || !sc || !bkt) {
        free(ids); free(x); free(h); free(q); free(k); free(v);
        free(attn); free(ff0); free(ff1); free(sc); free(bkt);
        w21_set_err(err, err_cap, "OOM allocating UMT5 workspaces");
        return TRIPI_VIDEO_ERR_OOM;
    }

    /* Embedding lookup (resident BF16 or on-demand from shard) */
    if (enc->shared_bf16) {
        for (int s = 0; s < seq_len; s++) {
            int32_t id = ids[s];
            if (id < 0 || id >= enc->cfg.vocab_size) id = 0;
            const uint16_t *row = enc->shared_bf16 + (size_t)id * (size_t)dm;
            float *dst = x + (size_t)s * (size_t)dm;
            for (int d = 0; d < dm; d++) dst[d] = w21_bf16_to_f32(row[d]);
        }
    } else {
        TriPiSafetensors *st = tripi_st_open(enc->shared_shard_path, err, err_cap);
        if (!st) {
            free(ids); free(x); free(h); free(q); free(k); free(v);
            free(attn); free(ff0); free(ff1); free(sc); free(bkt);
            return TRIPI_VIDEO_ERR_BACKEND_FAILED;
        }
        const TriPiStTensor *tw = tripi_st_find(st, "shared.weight");
        if (!tw) tw = tripi_st_find(st, "encoder.embed_tokens.weight");
        if (!tw) {
            tripi_st_close(st);
            free(ids); free(x); free(h); free(q); free(k); free(v);
            free(attn); free(ff0); free(ff1); free(sc); free(bkt);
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

        /* 1. Self-Attention block */
        for (int s = 0; s < seq_len; s++) {
            tripi_rmsnorm_f32(h + (size_t)s * (size_t)dm,
                              x + (size_t)s * (size_t)dm, L->ln0, (size_t)dm, eps);
        }
        run_bf16_linear(enc->exec, &L->q, h, seq_len, q, inner);
        run_bf16_linear(enc->exec, &L->k, h, seq_len, k, inner);
        run_bf16_linear(enc->exec, &L->v, h, seq_len, v, inner);

        /* UMT5 SelfAttention: UNSCALED Q @ K^T + per-layer relative_attention_bias */
        for (int hd = 0; hd < nh; hd++) {
            for (int i = 0; i < seq_len; i++) {
                const float *qi = q + (size_t)i * (size_t)inner + (size_t)hd * (size_t)dkv;
                float max_s = -1e30f;
                for (int j = 0; j < seq_len; j++) {
                    const float *kj = k + (size_t)j * (size_t)inner + (size_t)hd * (size_t)dkv;
                    float dot = 0.0f;
                    for (int d = 0; d < dkv; d++) dot += qi[d] * kj[d];
                    if (rb) dot += rb[(size_t)bkt[i * seq_len + j] * (size_t)nh + (size_t)hd];
                    sc[j] = dot;
                    if (dot > max_s) max_s = dot;
                }
                float sum_e = 0.0f;
                for (int j = 0; j < seq_len; j++) {
                    sc[j] = expf(sc[j] - max_s);
                    sum_e += sc[j];
                }
                float inv_e = 1.0f / sum_e;
                float *ao = attn + (size_t)i * (size_t)inner + (size_t)hd * (size_t)dkv;
                memset(ao, 0, (size_t)dkv * sizeof(float));
                for (int j = 0; j < seq_len; j++) {
                    float w = sc[j] * inv_e;
                    const float *vj = v + (size_t)j * (size_t)inner + (size_t)hd * (size_t)dkv;
                    for (int d = 0; d < dkv; d++) ao[d] += w * vj[d];
                }
            }
        }

        run_bf16_linear(enc->exec, &L->o, attn, seq_len, h, dm);
        for (size_t i = 0u; i < (size_t)seq_len * (size_t)dm; i++) x[i] += h[i];

        /* 2. Gated-GELU FFN block */
        for (int s = 0; s < seq_len; s++) {
            tripi_rmsnorm_f32(h + (size_t)s * (size_t)dm,
                              x + (size_t)s * (size_t)dm, L->ln1, (size_t)dm, eps);
        }
        run_bf16_linear(enc->exec, &L->wi_0, h, seq_len, ff0, dff);
        run_bf16_linear(enc->exec, &L->wi_1, h, seq_len, ff1, dff);
        for (size_t i = 0u; i < (size_t)seq_len * (size_t)dff; i++) {
            ff0[i] = w21_gelu_tanh(ff0[i]) * ff1[i];
        }
        run_bf16_linear(enc->exec, &L->wo, ff0, seq_len, h, dm);
        for (size_t i = 0u; i < (size_t)seq_len * (size_t)dm; i++) x[i] += h[i];
    }

    if (ret == TRIPI_VIDEO_OK) {
        for (int s = 0; s < seq_len; s++) {
            tripi_rmsnorm_f32(out_embeds + (size_t)s * (size_t)dm,
                              x + (size_t)s * (size_t)dm, enc->final_ln, (size_t)dm, eps);
        }
    }

    free(x); free(h); free(q); free(k); free(v);
    free(attn); free(ff0); free(ff1); free(sc); free(bkt);
    return ret;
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
    uint64_t            total_weight_bytes;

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

    if (n_threads <= 0) {
        const TriPiCpuTopo *topo = tripi_cpu_topo();
        dit->n_threads = (topo && topo->valid) ? 8 : 4;
    } else {
        dit->n_threads = n_threads;
    }
    if (dit->n_threads > TRIPI_EXEC_MAX_THREADS) dit->n_threads = TRIPI_EXEC_MAX_THREADS;
    if (dit->n_threads > 1) {
        TriPiExecutorConfig ecfg;
        tripi_executor_config_default(&ecfg);
        ecfg.n_threads  = dit->n_threads;
        ecfg.pin_caller = false;
        dit->exec = tripi_executor_create(&ecfg);
    }

    dit->blocks = (WanDitBlockW *)calloc((size_t)dit->cfg.num_layers, sizeof(WanDitBlockW));
    if (!dit->blocks) {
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

    /* Stream shards one-by-one converting linear weights to BF16 in RAM (~2.84 GiB for 1.3B) */
    for (int si = 0; si < shards.count; si++) {
        TriPiSafetensors *st = tripi_st_open(shards.paths[si], err, err_cap);
        if (!st) {
            shard_list_free(&shards);
            tripi_wan21_dit_free(dit);
            return NULL;
        }
        uint64_t nt = tripi_st_num_tensors(st);
        for (uint64_t ti = 0u; ti < nt; ti++) {
            const TriPiStTensor *t = tripi_st_tensor_at(st, ti);
            if (!t || !t->name) continue;
            int rc = 0;
            const char *n = t->name;
            if (strcmp(n, "patch_embedding.weight") == 0)
                rc = bf16_linear_load_w(&dit->patch_embedding, t, D, p_in, &bytes_acc, err, err_cap);
            else if (strcmp(n, "patch_embedding.bias") == 0)
                rc = bf16_linear_load_b(&dit->patch_embedding, t, D, &bytes_acc, err, err_cap);
            else if (strcmp(n, "condition_embedder.time_embedder.linear_1.weight") == 0)
                rc = bf16_linear_load_w(&dit->time_lin1, t, D, dit->cfg.freq_dim, &bytes_acc, err, err_cap);
            else if (strcmp(n, "condition_embedder.time_embedder.linear_1.bias") == 0)
                rc = bf16_linear_load_b(&dit->time_lin1, t, D, &bytes_acc, err, err_cap);
            else if (strcmp(n, "condition_embedder.time_embedder.linear_2.weight") == 0)
                rc = bf16_linear_load_w(&dit->time_lin2, t, D, D, &bytes_acc, err, err_cap);
            else if (strcmp(n, "condition_embedder.time_embedder.linear_2.bias") == 0)
                rc = bf16_linear_load_b(&dit->time_lin2, t, D, &bytes_acc, err, err_cap);
            else if (strcmp(n, "condition_embedder.time_proj.weight") == 0)
                rc = bf16_linear_load_w(&dit->time_proj, t, 6 * D, D, &bytes_acc, err, err_cap);
            else if (strcmp(n, "condition_embedder.time_proj.bias") == 0)
                rc = bf16_linear_load_b(&dit->time_proj, t, 6 * D, &bytes_acc, err, err_cap);
            else if (strcmp(n, "condition_embedder.text_embedder.linear_1.weight") == 0)
                rc = bf16_linear_load_w(&dit->text_lin1, t, D, dit->cfg.text_dim, &bytes_acc, err, err_cap);
            else if (strcmp(n, "condition_embedder.text_embedder.linear_1.bias") == 0)
                rc = bf16_linear_load_b(&dit->text_lin1, t, D, &bytes_acc, err, err_cap);
            else if (strcmp(n, "condition_embedder.text_embedder.linear_2.weight") == 0)
                rc = bf16_linear_load_w(&dit->text_lin2, t, D, D, &bytes_acc, err, err_cap);
            else if (strcmp(n, "condition_embedder.text_embedder.linear_2.bias") == 0)
                rc = bf16_linear_load_b(&dit->text_lin2, t, D, &bytes_acc, err, err_cap);
            else if (strcmp(n, "scale_shift_table") == 0) {
                free(dit->scale_shift_table);
                dit->scale_shift_table = load_vec_f32(t, 2 * D, &bytes_acc, err, err_cap);
                if (!dit->scale_shift_table) rc = -1;
            } else if (strcmp(n, "proj_out.weight") == 0)
                rc = bf16_linear_load_w(&dit->proj_out, t, p_out, D, &bytes_acc, err, err_cap);
            else if (strcmp(n, "proj_out.bias") == 0)
                rc = bf16_linear_load_b(&dit->proj_out, t, p_out, &bytes_acc, err, err_cap);
            else {
                int bidx = -1;
                const char *sub = NULL;
                if (dit_parse_block_key(n, &bidx, &sub) == 0 &&
                    bidx >= 0 && bidx < dit->cfg.num_layers) {
                    WanDitBlockW *B = &dit->blocks[bidx];
                    if (strcmp(sub, "attn1.to_q.weight") == 0)
                        rc = bf16_linear_load_w(&B->a1_q, t, D, D, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "attn1.to_q.bias") == 0)
                        rc = bf16_linear_load_b(&B->a1_q, t, D, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "attn1.to_k.weight") == 0)
                        rc = bf16_linear_load_w(&B->a1_k, t, D, D, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "attn1.to_k.bias") == 0)
                        rc = bf16_linear_load_b(&B->a1_k, t, D, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "attn1.to_v.weight") == 0)
                        rc = bf16_linear_load_w(&B->a1_v, t, D, D, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "attn1.to_v.bias") == 0)
                        rc = bf16_linear_load_b(&B->a1_v, t, D, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "attn1.to_out.0.weight") == 0)
                        rc = bf16_linear_load_w(&B->a1_out, t, D, D, &bytes_acc, err, err_cap);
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
                        rc = bf16_linear_load_w(&B->a2_q, t, D, D, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "attn2.to_q.bias") == 0)
                        rc = bf16_linear_load_b(&B->a2_q, t, D, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "attn2.to_k.weight") == 0)
                        rc = bf16_linear_load_w(&B->a2_k, t, D, D, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "attn2.to_k.bias") == 0)
                        rc = bf16_linear_load_b(&B->a2_k, t, D, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "attn2.to_v.weight") == 0)
                        rc = bf16_linear_load_w(&B->a2_v, t, D, D, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "attn2.to_v.bias") == 0)
                        rc = bf16_linear_load_b(&B->a2_v, t, D, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "attn2.to_out.0.weight") == 0)
                        rc = bf16_linear_load_w(&B->a2_out, t, D, D, &bytes_acc, err, err_cap);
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
                        rc = bf16_linear_load_w(&B->ff_0, t, FF, D, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "ffn.net.0.proj.bias") == 0)
                        rc = bf16_linear_load_b(&B->ff_0, t, FF, &bytes_acc, err, err_cap);
                    else if (strcmp(sub, "ffn.net.2.weight") == 0)
                        rc = bf16_linear_load_w(&B->ff_2, t, D, FF, &bytes_acc, err, err_cap);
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
                shard_list_free(&shards);
                tripi_wan21_dit_free(dit);
                return NULL;
            }
        }
        tripi_st_close(st);
    }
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
}

/* Online-softmax multi-head SDPA (zero O(N^2) buffer allocation!), parallelized via TriPiExecutor */
typedef struct {
    const float *Q; /* [Nq, dim] */
    const float *K; /* [Nk, dim] */
    const float *V; /* [Nk, dim] */
    float       *O; /* [Nq, dim] */
    int          Nq;
    int          Nk;
    int          nh;
    int          hd;
    float        scale;
} WanSdpaCtx;

static void wan_sdpa_task(int tid, int nt, void *arg) {
    const WanSdpaCtx *c = (const WanSdpaCtx *)arg;
    const int dim = c->nh * c->hd;
    const int total_q = c->nh * c->Nq;
    const int q0 = (tid * total_q) / nt;
    const int q1 = ((tid + 1) * total_q) / nt;

    float *acc = (float *)malloc((size_t)c->hd * sizeof(float));
    if (!acc) return;

    for (int task = q0; task < q1; task++) {
        int h = task / c->Nq;
        int i = task % c->Nq;
        const float *qi = c->Q + (size_t)i * (size_t)dim + (size_t)h * (size_t)c->hd;
        float m_cur = -1e30f;
        float l_cur = 0.0f;
        memset(acc, 0, (size_t)c->hd * sizeof(float));

        for (int j = 0; j < c->Nk; j++) {
            const float *kj = c->K + (size_t)j * (size_t)dim + (size_t)h * (size_t)c->hd;
            const float *vj = c->V + (size_t)j * (size_t)dim + (size_t)h * (size_t)c->hd;
            float dot = 0.0f;
#if WAN21_HAS_NEON
            float32x4_t vdot = vdupq_n_f32(0.0f);
            int d = 0;
            for (; d + 4 <= c->hd; d += 4) vdot = vfmaq_f32(vdot, vld1q_f32(qi + d), vld1q_f32(kj + d));
            dot = vaddvq_f32(vdot);
            for (; d < c->hd; d++) dot += qi[d] * kj[d];
#else
            for (int d = 0; d < c->hd; d++) dot += qi[d] * kj[d];
#endif
            float s = dot * c->scale;
            if (s > m_cur) {
                float corr = (l_cur > 0.0f) ? expf(m_cur - s) : 0.0f;
                l_cur = l_cur * corr + 1.0f;
                for (int d = 0; d < c->hd; d++) acc[d] = acc[d] * corr + vj[d];
                m_cur = s;
            } else {
                float w = expf(s - m_cur);
                l_cur += w;
                for (int d = 0; d < c->hd; d++) acc[d] += w * vj[d];
            }
        }
        float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
        float *oi = c->O + (size_t)i * (size_t)dim + (size_t)h * (size_t)c->hd;
        for (int d = 0; d < c->hd; d++) oi[d] = acc[d] * inv_l;
    }
    free(acc);
}

static void run_wan_sdpa(TriPiExecutor *exec,
                         const float *Q, const float *K, const float *V, float *O,
                         int Nq, int Nk, int nh, int hd) {
    WanSdpaCtx ctx = { Q, K, V, O, Nq, Nk, nh, hd, 1.0f / sqrtf((float)hd) };
    if (exec && nh * Nq >= 16) {
        tripi_executor_dispatch(exec, wan_sdpa_task, &ctx);
    } else {
        wan_sdpa_task(0, 1, &ctx);
    }
}

/* Cached cross-attention K/V across all DiT blocks for one text prompt */
typedef struct {
    float **K; /* [num_layers] of [text_len, dim] (post-RMSNorm) */
    float **V; /* [num_layers] of [text_len, dim] */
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

    /* text_embedder: linear_2(GELU_tanh(linear_1(text_embeds))) */
    float *t1 = (float *)w21_alloc64((size_t)text_len * (size_t)D * sizeof(float));
    float *eh = (float *)w21_alloc64((size_t)text_len * (size_t)D * sizeof(float));
    if (!t1 || !eh) { free(t1); free(eh); return -1; }

    run_bf16_linear(dit->exec, &dit->text_lin1, text_embeds, text_len, t1, D);
    for (size_t i = 0u; i < (size_t)text_len * (size_t)D; i++) t1[i] = w21_gelu_tanh(t1[i]);
    run_bf16_linear(dit->exec, &dit->text_lin2, t1, text_len, eh, D);
    free(t1);

    out->K = (float **)calloc((size_t)NL, sizeof(float *));
    out->V = (float **)calloc((size_t)NL, sizeof(float *));
    out->num_layers = NL;
    out->text_len   = text_len;
    if (!out->K || !out->V) { free(eh); cross_kv_free(out); return -1; }

    for (int li = 0; li < NL; li++) {
        out->K[li] = (float *)w21_alloc64((size_t)text_len * (size_t)D * sizeof(float));
        out->V[li] = (float *)w21_alloc64((size_t)text_len * (size_t)D * sizeof(float));
        if (!out->K[li] || !out->V[li]) { free(eh); cross_kv_free(out); return -1; }
        run_bf16_linear(dit->exec, &dit->blocks[li].a2_k, eh, text_len, out->K[li], D);
        run_bf16_linear(dit->exec, &dit->blocks[li].a2_v, eh, text_len, out->V[li], D);
        for (int s = 0; s < text_len; s++) {
            tripi_rmsnorm_f32_inplace(out->K[li] + (size_t)s * (size_t)D,
                                      dit->blocks[li].a2_norm_k, (size_t)D, dit->cfg.eps);
        }
    }
    free(eh);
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

/* Single DiT forward pass: latent[C, T, H, W] -> velocity[C, T, H, W] */
static int wan_dit_forward_one(const TriPiWan21Dit *dit,
                               const float *lat_cthw,
                               int lat_t, int lat_h, int lat_w,
                               float sigma,
                               const WanCrossKvCache *kv,
                               const float *rope_cos,
                               const float *rope_sin,
                               bool allow_teacache,
                               WanTeaCacheState *tc,
                               bool *out_tc_skipped,
                               float *out_vel_cthw) {
    if (out_tc_skipped) *out_tc_skipped = false;
    const int C   = dit->cfg.in_channels;
    const int OC  = dit->cfg.out_channels;
    const int pt  = dit->cfg.patch_t;
    const int ph  = dit->cfg.patch_h;
    const int pw  = dit->cfg.patch_w;
    const int tp  = lat_t / pt;
    const int hp  = lat_h / ph;
    const int wp  = lat_w / pw;
    const int N   = tp * hp * wp;
    const int D   = dit->dim;
    const int FF  = dit->cfg.ffn_dim;
    const int nh  = dit->cfg.num_attention_heads;
    const int hd  = dit->cfg.attention_head_dim;
    const int half_hd = hd / 2;
    const int p_in  = C  * pt * ph * pw;
    const int p_out = OC * pt * ph * pw;
    const float eps = dit->cfg.eps;

    float *patches = (float *)w21_alloc64((size_t)N * (size_t)p_in  * sizeof(float));
    float *x       = (float *)w21_alloc64((size_t)N * (size_t)D     * sizeof(float));
    float *x_in_0  = (float *)w21_alloc64((size_t)N * (size_t)D     * sizeof(float));
    float *h       = (float *)w21_alloc64((size_t)N * (size_t)D     * sizeof(float));
    float *q       = (float *)w21_alloc64((size_t)N * (size_t)D     * sizeof(float));
    float *k       = (float *)w21_alloc64((size_t)N * (size_t)D     * sizeof(float));
    float *v       = (float *)w21_alloc64((size_t)N * (size_t)D     * sizeof(float));
    float *ao      = (float *)w21_alloc64((size_t)N * (size_t)D     * sizeof(float));
    float *ff_buf  = (float *)w21_alloc64((size_t)N * (size_t)FF    * sizeof(float));
    float *y_patch = (float *)w21_alloc64((size_t)N * (size_t)p_out * sizeof(float));
    float *t_sin   = (float *)w21_alloc64((size_t)dit->cfg.freq_dim * sizeof(float));
    float *t_mid   = (float *)w21_alloc64((size_t)D * sizeof(float));
    float *temb    = (float *)w21_alloc64((size_t)D * sizeof(float));
    float *t_silu  = (float *)w21_alloc64((size_t)D * sizeof(float));
    float *t_proj  = (float *)w21_alloc64((size_t)(6 * D) * sizeof(float));
    float *mod     = (float *)w21_alloc64((size_t)(6 * D) * sizeof(float));

    if (!patches || !x || !x_in_0 || !h || !q || !k || !v || !ao || !ff_buf || !y_patch ||
        !t_sin || !t_mid || !temb || !t_silu || !t_proj || !mod) {
        free(patches); free(x); free(x_in_0); free(h); free(q); free(k); free(v); free(ao);
        free(ff_buf); free(y_patch); free(t_sin); free(t_mid); free(temb);
        free(t_silu); free(t_proj); free(mod);
        return -1;
    }

    /* 1. Patchify [C, T, H, W] -> [N, C * pt * ph * pw] matching Conv3d weight layout */
    size_t lhw = (size_t)lat_h * (size_t)lat_w;
    size_t lthw = (size_t)lat_t * lhw;
    int tok = 0;
    for (int tt = 0; tt < tp; tt++) {
        for (int hh = 0; hh < hp; hh++) {
            for (int ww = 0; ww < wp; ww++, tok++) {
                float *dst = patches + (size_t)tok * (size_t)p_in;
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
    run_bf16_linear(dit->exec, &dit->patch_embedding, patches, N, x, D);
    memcpy(x_in_0, x, (size_t)N * (size_t)D * sizeof(float));

    /* 2. Timestep embedding: temb = lin2(silu(lin1(sin(t)))), t_proj = time_proj(silu(temb)) */
    wan_timestep_sinusoidal(sigma * 1000.0f, dit->cfg.freq_dim, t_sin);
    run_bf16_linear(dit->exec, &dit->time_lin1, t_sin, 1, t_mid, D);
    for (int i = 0; i < D; i++) t_mid[i] = tripi_silu_f32(t_mid[i]);
    run_bf16_linear(dit->exec, &dit->time_lin2, t_mid, 1, temb, D);
    for (int i = 0; i < D; i++) t_silu[i] = tripi_silu_f32(temb[i]);
    run_bf16_linear(dit->exec, &dit->time_proj, t_silu, 1, t_proj, 6 * D);

    /* 3. Optional TeaCache check on Block 0 modulated input */
    bool skipped = false;
    if (tc && tc->enabled && tc->prev_mod && tc->cached_delta) {
        const WanDitBlockW *B0 = &dit->blocks[0];
        for (int i = 0; i < 6 * D; i++) mod[i] = B0->scale_shift_table[i] + t_proj[i];
        const float *sh0 = mod + 0 * D;
        const float *sc0 = mod + 1 * D;
        for (int n = 0; n < N; n++) {
            float *hn = h + (size_t)n * (size_t)D;
            w21_layernorm_f32(hn, x + (size_t)n * (size_t)D, NULL, NULL, D, eps);
            for (int d = 0; d < D; d++) hn[d] = hn[d] * (1.0f + sc0[d]) + sh0[d];
        }
        if (allow_teacache && tc->has_prev) {
            double num = 0.0, den = 0.0;
            for (size_t i = 0u; i < (size_t)N * (size_t)D; i++) {
                num += fabs((double)h[i] - (double)tc->prev_mod[i]);
                den += fabs((double)tc->prev_mod[i]);
            }
            float rel_l1 = (float)(num / (den + 1e-8));
            tc->accum_rel_l1 += rel_l1;
            if (tc->accum_rel_l1 < tc->thresh) {
                for (size_t i = 0u; i < (size_t)N * (size_t)D; i++) {
                    x[i] = x_in_0[i] + tc->cached_delta[i];
                }
                skipped = true;
                if (out_tc_skipped) *out_tc_skipped = true;
            }
        }
        if (!skipped) {
            memcpy(tc->prev_mod, h, (size_t)N * (size_t)D * sizeof(float));
            tc->accum_rel_l1 = 0.0f;
            tc->has_prev = true;
        }
    }

    /* 4. Transformer Blocks 0 .. num_layers - 1 */
    if (!skipped) {
        for (int li = 0; li < dit->cfg.num_layers; li++) {
            const WanDitBlockW *B = &dit->blocks[li];
            for (int i = 0; i < 6 * D; i++) mod[i] = B->scale_shift_table[i] + t_proj[i];
            const float *shift_msa   = mod + 0 * D;
            const float *scale_msa   = mod + 1 * D;
            const float *gate_msa    = mod + 2 * D;
            const float *c_shift_msa = mod + 3 * D;
            const float *c_scale_msa = mod + 4 * D;
            const float *c_gate_msa  = mod + 5 * D;

            /* 4a. Self-Attention (attn1) */
            for (int n = 0; n < N; n++) {
                float *hn = h + (size_t)n * (size_t)D;
                w21_layernorm_f32(hn, x + (size_t)n * (size_t)D, NULL, NULL, D, eps);
                for (int d = 0; d < D; d++) hn[d] = hn[d] * (1.0f + scale_msa[d]) + shift_msa[d];
            }
            run_bf16_linear(dit->exec, &B->a1_q, h, N, q, D);
            run_bf16_linear(dit->exec, &B->a1_k, h, N, k, D);
            run_bf16_linear(dit->exec, &B->a1_v, h, N, v, D);
            for (int n = 0; n < N; n++) {
                float *qn = q + (size_t)n * (size_t)D;
                float *kn = k + (size_t)n * (size_t)D;
                tripi_rmsnorm_f32_inplace(qn, B->a1_norm_q, (size_t)D, eps);
                tripi_rmsnorm_f32_inplace(kn, B->a1_norm_k, (size_t)D, eps);
                const float *rc = rope_cos + (size_t)n * (size_t)half_hd;
                const float *rs = rope_sin + (size_t)n * (size_t)half_hd;
                tripi_rope_f32(qn, (size_t)nh, (size_t)hd, (size_t)hd, rc, rs, TRIPI_ROPE_INTERLEAVED);
                tripi_rope_f32(kn, (size_t)nh, (size_t)hd, (size_t)hd, rc, rs, TRIPI_ROPE_INTERLEAVED);
            }
            run_wan_sdpa(dit->exec, q, k, v, ao, N, N, nh, hd);
            run_bf16_linear(dit->exec, &B->a1_out, ao, N, h, D);
            for (int n = 0; n < N; n++) {
                float *xn = x + (size_t)n * (size_t)D;
                const float *hn = h + (size_t)n * (size_t)D;
                for (int d = 0; d < D; d++) xn[d] += hn[d] * gate_msa[d];
            }

            /* 4b. Cross-Attention (attn2) with cached text K/V */
            for (int n = 0; n < N; n++) {
                w21_layernorm_f32(h + (size_t)n * (size_t)D,
                                  x + (size_t)n * (size_t)D, B->norm2_w, B->norm2_b, D, eps);
            }
            run_bf16_linear(dit->exec, &B->a2_q, h, N, q, D);
            for (int n = 0; n < N; n++) {
                tripi_rmsnorm_f32_inplace(q + (size_t)n * (size_t)D, B->a2_norm_q, (size_t)D, eps);
            }
            run_wan_sdpa(dit->exec, q, kv->K[li], kv->V[li], ao, N, kv->text_len, nh, hd);
            run_bf16_linear(dit->exec, &B->a2_out, ao, N, h, D);
            for (size_t i = 0u; i < (size_t)N * (size_t)D; i++) x[i] += h[i];

            /* 4c. FFN (norm3 + GELU-tanh) */
            for (int n = 0; n < N; n++) {
                float *hn = h + (size_t)n * (size_t)D;
                w21_layernorm_f32(hn, x + (size_t)n * (size_t)D, NULL, NULL, D, eps);
                for (int d = 0; d < D; d++) hn[d] = hn[d] * (1.0f + c_scale_msa[d]) + c_shift_msa[d];
            }
            run_bf16_linear(dit->exec, &B->ff_0, h, N, ff_buf, FF);
            for (size_t i = 0u; i < (size_t)N * (size_t)FF; i++) ff_buf[i] = w21_gelu_tanh(ff_buf[i]);
            run_bf16_linear(dit->exec, &B->ff_2, ff_buf, N, h, D);
            for (int n = 0; n < N; n++) {
                float *xn = x + (size_t)n * (size_t)D;
                const float *hn = h + (size_t)n * (size_t)D;
                for (int d = 0; d < D; d++) xn[d] += hn[d] * c_gate_msa[d];
            }
        }

        if (tc && tc->enabled && tc->cached_delta) {
            for (size_t i = 0u; i < (size_t)N * (size_t)D; i++) {
                tc->cached_delta[i] = x[i] - x_in_0[i];
            }
        }
    }

    /* 5. Final Output Head: norm_out + scale_shift_table + proj_out + unpatchify */
    for (int d = 0; d < D; d++) {
        mod[d]     = dit->scale_shift_table[d]     + temb[d]; /* shift */
        mod[D + d] = dit->scale_shift_table[D + d] + temb[d]; /* scale */
    }
    for (int n = 0; n < N; n++) {
        float *hn = h + (size_t)n * (size_t)D;
        w21_layernorm_f32(hn, x + (size_t)n * (size_t)D, NULL, NULL, D, eps);
        for (int d = 0; d < D; d++) hn[d] = hn[d] * (1.0f + mod[D + d]) + mod[d];
    }
    run_bf16_linear(dit->exec, &dit->proj_out, h, N, y_patch, p_out);

    /* Unpatchify: [tp, hp, wp, pt, ph, pw, OC] -> [OC, lat_t, lat_h, lat_w] */
    tok = 0;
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

    free(patches); free(x); free(x_in_0); free(h); free(q); free(k); free(v); free(ao);
    free(ff_buf); free(y_patch); free(t_sin); free(t_mid); free(temb);
    free(t_silu); free(t_proj); free(mod);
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

        if (wan_dit_forward_one(dit, out_latents_cthw, lat_t, lat_h, lat_w, sigma,
                                &kv_cond, rope_cos, rope_sin, allow_tc, &tc_cond, &skip_c,
                                v_cond) != 0) {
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
            if (wan_dit_forward_one(dit, out_latents_cthw, lat_t, lat_h, lat_w, sigma,
                                    &kv_uncond, rope_cos, rope_sin, allow_tc, &tc_uncond, &skip_u,
                                    v_uncond) != 0) {
                w21_set_err(err, err_cap, "Wan21 DiT uncond forward failed at step %d", step);
                ret = TRIPI_VIDEO_ERR_BACKEND_FAILED;
                break;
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

    teacache_free(&tc_cond);
    teacache_free(&tc_uncond);
    cross_kv_free(&kv_cond);
    cross_kv_free(&kv_uncond);
    free(sigmas); free(rope_cos); free(rope_sin);
    free(v_cond); free(v_uncond); free(x0_prev);
    return ret;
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
