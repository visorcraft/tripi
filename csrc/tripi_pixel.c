/*
 * tripi_pixel.c - Native C11 + ARMv9.2 NEON backend for pixelLM-10M (Smarter10M).
 *
 * Implements:
 *   - Direct SafeTensors + config.json loading (directory or model.safetensors)
 *   - 24 virtual global KV layers (12 loops x 2 blocks) + 6 local KV layers (3 loops x 2 blocks)
 *   - Exact 6-byte patch / 3-byte pixel scheduling with conditional R -> G -> B channel heads
 *   - Exact 8-state RFC-3629 UTF-8 finite-state machine (EOS_ID = 256 valid only in state 0)
 *   - Strict PyTorch BF16 parity path (all 17 numerical parity invariants)
 *   - Fast incremental prefill (skips local decoder on completed prompt patches)
 *   - Speculative verification with exact global/local KV rollback
 *   - Batched step / generate interface
 */
#define _GNU_SOURCE

#include "tripi_pixel.h"
#include "tripi_json.h"
#include "tripi_safetensors.h"
#include "tripi_time.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

/* ---- Constants & Limits ---- */

#define PX_MAX_GD       448
#define PX_MAX_LD       256
#define PX_MAX_GINTER   1232
#define PX_MAX_LINTER   704
#define PX_MAX_GNH      7
#define PX_MAX_LNH      4
#define PX_HD           64
#define PX_MAX_GLAYERS  2
#define PX_MAX_GLOOPS   12
#define PX_MAX_GVDEPTH  (PX_MAX_GLAYERS * PX_MAX_GLOOPS)
#define PX_MAX_LLAYERS  2
#define PX_MAX_LLOOPS   3
#define PX_MAX_LVDEPTH  (PX_MAX_LLAYERS * PX_MAX_LLOOPS)
#define PX_MAX_PATCHES  128
#define PX_PATCH_PIXELS 2
#define PX_BPP          6
#define PX_MAX_BYTES    (PX_MAX_PATCHES * PX_BPP)
#define PX_BYTE_EMB     32
#define PX_RMS_EPS      1e-6f
#define PX_ROPE_THETA   10000.0f
#define PX_ATTN_SCALE   0.125f /* 1.0f / sqrtf(64.0f) */

/* ---- Helpers ---- */

static void px_set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static void *px_alloc_aligned(size_t nbytes) {
    if (nbytes == 0) nbytes = 64;
    size_t sz = (nbytes + 63u) & ~(size_t)63u;
    void *p = NULL;
    if (posix_memalign(&p, 64, sz) != 0) return NULL;
    memset(p, 0, sz);
    return p;
}

static inline uint16_t px_f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u) {
        return (uint16_t)((u >> 16) | ((u & 0x007fffffu) ? 0x0040u : 0u));
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

static inline float px_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float px_bf16_round(float f) {
    return px_bf16_to_f32(px_f32_to_bf16(f));
}

static inline float px_silu(float x) {
    return x / (1.0f + expf(-x));
}

static inline uint64_t px_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline float px_rand_f32(uint64_t *state) {
    return (float)((px_splitmix64(state) >> 40) * (1.0 / 16777216.0));
}

/* ---- Exact 8-state RFC-3629 UTF-8 FSM ---- */

static int8_t g_utf8_trans[8][257];
static int    g_utf8_init = 0;

static void px_utf8_init_table(void) {
    if (__atomic_load_n(&g_utf8_init, __ATOMIC_ACQUIRE) == 2) return;
    int expect = 0;
    if (!__atomic_compare_exchange_n(&g_utf8_init, &expect, 1, 0,
                                     __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        while (__atomic_load_n(&g_utf8_init, __ATOMIC_ACQUIRE) != 2) {}
        return;
    }
    memset(g_utf8_trans, -1, sizeof(g_utf8_trans));
    for (int b = 0x00; b < 0x80; b++) g_utf8_trans[0][b] = 0;
    for (int b = 0xC2; b < 0xE0; b++) g_utf8_trans[0][b] = 1;
    g_utf8_trans[0][0xE0] = 4;
    for (int b = 0xE1; b < 0xED; b++) g_utf8_trans[0][b] = 2;
    g_utf8_trans[0][0xED] = 5;
    for (int b = 0xEE; b < 0xF0; b++) g_utf8_trans[0][b] = 2;
    g_utf8_trans[0][0xF0] = 6;
    for (int b = 0xF1; b < 0xF4; b++) g_utf8_trans[0][b] = 3;
    g_utf8_trans[0][0xF4] = 7;
    g_utf8_trans[0][TRIPI_PIXEL_EOS_ID] = 0;

    for (int b = 0x80; b < 0xC0; b++) g_utf8_trans[1][b] = 0;
    for (int b = 0x80; b < 0xC0; b++) g_utf8_trans[2][b] = 1;
    for (int b = 0x80; b < 0xC0; b++) g_utf8_trans[3][b] = 2;
    for (int b = 0xA0; b < 0xC0; b++) g_utf8_trans[4][b] = 1;
    for (int b = 0x80; b < 0xA0; b++) g_utf8_trans[5][b] = 1;
    for (int b = 0x90; b < 0xC0; b++) g_utf8_trans[6][b] = 2;
    for (int b = 0x80; b < 0x90; b++) g_utf8_trans[7][b] = 2;
    __atomic_store_n(&g_utf8_init, 2, __ATOMIC_RELEASE);
}

int tripi_pixel_utf8_next_state(int state, int class_id) {
    px_utf8_init_table();
    if (state < 0 || state >= 8 || class_id < 0 || class_id >= TRIPI_PIXEL_VOCAB_SIZE) {
        return -1;
    }
    return (int)g_utf8_trans[state][class_id];
}

int tripi_pixel_utf8_state_after_bytes(int state, const uint8_t *bytes, size_t n_bytes) {
    px_utf8_init_table();
    if (state < 0 || state >= 8) state = 0;
    if (!bytes) return state;
    for (size_t i = 0; i < n_bytes; i++) {
        int nxt = (int)g_utf8_trans[state][bytes[i]];
        state = (nxt >= 0) ? nxt : 0;
    }
    return state;
}

/* ---- Model Structures ---- */

typedef struct {
    const uint16_t *n1_w;       /* [H] BF16 */
    const uint16_t *qkv_w;      /* [3*H, H] BF16 */
    const uint16_t *q_norm_w;   /* [HD] BF16 */
    const uint16_t *k_norm_w;   /* [HD] BF16 */
    const uint16_t *out_w;      /* [H, H] BF16 */
    const uint16_t *n2_w;       /* [H] BF16 */
    const uint16_t *w12_w;      /* [2*inter, H] BF16 */
    const uint16_t *w3_w;       /* [H, inter] BF16 */
    const uint16_t *adaln_w;    /* [6*H, H] BF16 */
    const uint16_t *adaln_b;    /* [6*H] BF16 */

    float          *n1_f32;
    float          *q_norm_f32;
    float          *k_norm_f32;
    float          *n2_f32;
    float          *adaln_b_f32;
} PxBlock;

struct TriPiPixelModel {
    TriPiSafetensors *st;
    TriPiPixelInfo    info;
    int32_t           use_pld_default;

    int32_t           g_inter;
    int32_t           l_inter;

    /* Raw BF16 pointers into mmap */
    const uint16_t   *byte_embed_w;      /* [256, 32] */
    const uint16_t   *patch_proj_w;      /* [448, 192] */
    const uint16_t   *bos_patch;         /* [448] */
    const uint16_t   *global_loop_cond;  /* [12, 448] */
    const uint16_t   *global_norm_w;     /* [448] */
    const uint16_t   *global_to_local_w; /* [256, 448] */
    const uint16_t   *global_to_local_b; /* [256] */

    const uint16_t   *pixel_in_w;        /* [256, 96] */
    const uint16_t   *bos_pixel;         /* [256] */
    const uint16_t   *local_loop_cond;   /* [3, 256] */
    const uint16_t   *local_norm_w;      /* [256] */
    const uint16_t   *cond_r_w;          /* [257, 256] */
    const uint16_t   *cond_g_w;          /* [257, 256] */
    const uint16_t   *ch_head_w[3];      /* [257, 256] */
    const uint16_t   *ch_head_b[3];      /* [257] */

    PxBlock           g_blocks[PX_MAX_GLAYERS];
    PxBlock           l_blocks[PX_MAX_LLAYERS];

    /* Preconverted FP32 small vectors/biases */
    float            *bos_patch_f32;
    float            *global_norm_f32;
    float            *global_to_local_b_f32;
    float            *bos_pixel_f32;
    float            *local_loop_cond_f32; /* [3, 256] */
    float            *local_norm_f32;
    float            *ch_head_b_f32[3];

    /* Precomputed global AdaLN modulations: [global_loops][global_layers][6 * global_dim] */
    float            *global_mod;

    /* Precomputed RoPE cos/sin (rounded to BF16 -> FP32 to match PyTorch BF16 exactness) */
    float             g_rope_cos[PX_MAX_PATCHES][PX_HD];
    float             g_rope_sin[PX_MAX_PATCHES][PX_HD];
    float             l_rope_cos[PX_PATCH_PIXELS][PX_HD];
    float             l_rope_sin[PX_PATCH_PIXELS][PX_HD];
};

struct TriPiPixelState {
    const TriPiPixelModel *model;

    uint8_t  raw[PX_MAX_BYTES];
    int32_t  raw_len;
    int32_t  utf8_state;
    uint64_t rng_state;

    /* Virtual KV caches stored in BF16 (matches PyTorch KV precision) */
    /* global_k/v: [24][7][128][64] */
    uint16_t *global_k;
    uint16_t *global_v;
    int32_t   g_kv_len; /* number of computed global patches 0..128 */

    /* Cached pctx per patch: [128][256] */
    float    *pctx_cache;

    /* local_k/v: [6][4][2][64] */
    uint16_t *local_k;
    uint16_t *local_v;
    int32_t   l_patch;   /* patch index for local KV/mod/hp, or -1 */
    int32_t   l_kv_len;  /* 0, 1, or 2 */

    /* Per-patch local AdaLN modulations: [3][2][6 * 256] */
    float    *local_mod;
    /* Post-local_norm hidden states for pixel 0 and pixel 1: [2][256] */
    float     hp[2][PX_MAX_LD];

    /* Debug trace for parity checks */
    TriPiPixelDebugTrace dbg;

    /* Scratch buffers for single-step / prefill */
    float    *scratch;
    size_t    scratch_cap;
};

/* ---- Config & Probe ---- */

void tripi_pixel_config_default(TriPiPixelConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_threads     = 0;
    cfg->quant_mode    = TRIPI_PIXEL_QUANT_AUTO;
    cfg->strict_parity = 0;
    cfg->use_pld       = 0;
}

void tripi_pixel_gen_params_default(TriPiPixelGenParams *params) {
    if (!params) return;
    memset(params, 0, sizeof(*params));
    params->max_new_bytes   = 160;
    params->temperature     = 0.0f;
    params->top_k           = 0;
    params->top_p           = 0.85f;
    params->seed            = 1973ULL;
    params->use_pld         = -1;
    params->pld_draft_bytes = 0;
}

static int px_resolve_paths(const char *path, char *cfg_path, size_t cfg_cap,
                            char *st_path, size_t st_cap) {
    if (!path || !path[0]) return -1;
    struct stat sb;
    if (stat(path, &sb) != 0) return -1;
    if (S_ISDIR(sb.st_mode)) {
        size_t n = strlen(path);
        const char *sep = (n > 0 && path[n - 1] == '/') ? "" : "/";
        snprintf(cfg_path, cfg_cap, "%s%sconfig.json", path, sep);
        snprintf(st_path, st_cap, "%s%smodel.safetensors", path, sep);
        return 0;
    }
    if (S_ISREG(sb.st_mode)) {
        const char *ext = strrchr(path, '.');
        if (!ext || strcmp(ext, ".safetensors") != 0) return -1;
        snprintf(st_path, st_cap, "%s", path);
        const char *slash = strrchr(path, '/');
        if (slash) {
            size_t dlen = (size_t)(slash - path);
            if (dlen + 13 >= cfg_cap) return -1;
            memcpy(cfg_path, path, dlen);
            snprintf(cfg_path + dlen, cfg_cap - dlen, "/config.json");
        } else {
            snprintf(cfg_path, cfg_cap, "config.json");
        }
        return 0;
    }
    return -1;
}

bool tripi_pixel_is_model_path(const char *path) {
    char cfg_path[1024], st_path[1024];
    if (px_resolve_paths(path, cfg_path, sizeof(cfg_path), st_path, sizeof(st_path)) != 0) {
        return false;
    }
    struct stat sb;
    if (stat(st_path, &sb) != 0 || !S_ISREG(sb.st_mode)) return false;
    TriPiJson *j = tripi_json_parse_file(cfg_path);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        return false;
    }
    const char *mtype = tripi_json_get_str(j, "model_type", "");
    bool ok = (strcmp(mtype, "smarter_10m_looped_videodit") == 0);
    if (!ok) {
        const TriPiJson *archs = tripi_json_get(j, "architectures");
        if (archs && archs->type == TRIPI_JSON_ARRAY && tripi_json_len(archs) > 0) {
            const TriPiJson *a0 = tripi_json_at(archs, 0);
            if (a0 && a0->type == TRIPI_JSON_STRING && a0->v.str.s &&
                strcmp(a0->v.str.s, "Smarter10MLM") == 0) {
                ok = true;
            }
        }
    }
    tripi_json_free(j);
    return ok;
}

/* ---- Tensor Validation Helpers ---- */

static const uint16_t *px_require_bf16(const TriPiSafetensors *st, const char *name,
                                       int ndims, uint64_t d0, uint64_t d1, uint64_t d2,
                                       uint64_t *n_params_acc, char *err, size_t err_cap) {
    const TriPiStTensor *t = tripi_st_find(st, name);
    if (!t) {
        px_set_err(err, err_cap, "missing tensor: %s", name);
        return NULL;
    }
    if (t->dtype != TRIPI_ST_BF16) {
        px_set_err(err, err_cap, "tensor %s has dtype %d, expected BF16", name, (int)t->dtype);
        return NULL;
    }
    if (t->ndims != ndims) {
        px_set_err(err, err_cap, "tensor %s has ndims %d, expected %d", name, (int)t->ndims, ndims);
        return NULL;
    }
    uint64_t exp[3] = { d0, d1, d2 };
    for (int i = 0; i < ndims; i++) {
        if (t->dims[i] != exp[i]) {
            px_set_err(err, err_cap, "tensor %s dim[%d]=%llu, expected %llu",
                       name, i, (unsigned long long)t->dims[i], (unsigned long long)exp[i]);
            return NULL;
        }
    }
    if (n_params_acc) *n_params_acc += t->n_elems;
    return (const uint16_t *)t->ptr;
}

static float *px_bf16_dup_f32(const uint16_t *src, size_t n) {
    float *dst = (float *)px_alloc_aligned(n * sizeof(float));
    if (!dst) return NULL;
    for (size_t i = 0; i < n; i++) dst[i] = px_bf16_to_f32(src[i]);
    return dst;
}

/* ---- Core Math Primitives (BF16 Parity & Fast Paths) ---- */

static void px_bf16_matvec(const uint16_t *w, const float *bias,
                           const float *x, float *y, int N, int K,
                           int strict_parity) {
#if defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
    /* Convert x to BF16 once for hardware BFDOT when K % 8 == 0 */
    if ((K & 7) == 0 && K <= 2560) {
        bfloat16_t x_bf[2560] __attribute__((aligned(64)));
        for (int k = 0; k < K; k++) {
            uint16_t b = px_f32_to_bf16(x[k]);
            memcpy(&x_bf[k], &b, sizeof(b));
        }
        int n = 0;
        for (; n + 4 <= N; n += 4) {
            const bfloat16_t *w0 = (const bfloat16_t *)(w + (size_t)(n + 0) * (size_t)K);
            const bfloat16_t *w1 = (const bfloat16_t *)(w + (size_t)(n + 1) * (size_t)K);
            const bfloat16_t *w2 = (const bfloat16_t *)(w + (size_t)(n + 2) * (size_t)K);
            const bfloat16_t *w3 = (const bfloat16_t *)(w + (size_t)(n + 3) * (size_t)K);
            float32x4_t a0 = vdupq_n_f32(0.0f);
            float32x4_t a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f);
            float32x4_t a3 = vdupq_n_f32(0.0f);
            for (int k = 0; k < K; k += 8) {
                bfloat16x8_t xv = vld1q_bf16(x_bf + k);
                a0 = vbfdotq_f32(a0, vld1q_bf16(w0 + k), xv);
                a1 = vbfdotq_f32(a1, vld1q_bf16(w1 + k), xv);
                a2 = vbfdotq_f32(a2, vld1q_bf16(w2 + k), xv);
                a3 = vbfdotq_f32(a3, vld1q_bf16(w3 + k), xv);
            }
            float s0 = vaddvq_f32(a0);
            float s1 = vaddvq_f32(a1);
            float s2 = vaddvq_f32(a2);
            float s3 = vaddvq_f32(a3);
            if (bias) {
                s0 += bias[n + 0]; s1 += bias[n + 1];
                s2 += bias[n + 2]; s3 += bias[n + 3];
            }
            if (strict_parity) {
                s0 = px_bf16_round(s0); s1 = px_bf16_round(s1);
                s2 = px_bf16_round(s2); s3 = px_bf16_round(s3);
            }
            y[n + 0] = s0; y[n + 1] = s1; y[n + 2] = s2; y[n + 3] = s3;
        }
        for (; n < N; n++) {
            const bfloat16_t *wn = (const bfloat16_t *)(w + (size_t)n * (size_t)K);
            float32x4_t a0 = vdupq_n_f32(0.0f);
            for (int k = 0; k < K; k += 8) {
                a0 = vbfdotq_f32(a0, vld1q_bf16(wn + k), vld1q_bf16(x_bf + k));
            }
            float s = vaddvq_f32(a0);
            if (bias) s += bias[n];
            if (strict_parity) s = px_bf16_round(s);
            y[n] = s;
        }
        return;
    }
#endif
    for (int n = 0; n < N; n++) {
        const uint16_t *wn = w + (size_t)n * (size_t)K;
        float acc = 0.0f;
        for (int k = 0; k < K; k++) {
            float xv = strict_parity ? px_bf16_round(x[k]) : x[k];
            acc += px_bf16_to_f32(wn[k]) * xv;
        }
        if (bias) acc += bias[n];
        if (strict_parity) acc = px_bf16_round(acc);
        y[n] = acc;
    }
}

static void px_rmsnorm(const float *x, const float *w, float *y, int dim, int strict_parity) {
    float ss = 0.0f;
    for (int i = 0; i < dim; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)dim + PX_RMS_EPS);
    if (strict_parity) {
        for (int i = 0; i < dim; i++) {
            float xn = px_bf16_round(x[i] * inv);
            y[i] = px_bf16_round(xn * w[i]);
        }
    } else {
        for (int i = 0; i < dim; i++) {
            y[i] = (x[i] * inv) * w[i];
        }
    }
}

static void px_rmsnorm_mod(const float *x, const float *w,
                           const float *shift, const float *scale,
                           float *y, int dim, int strict_parity) {
    float ss = 0.0f;
    for (int i = 0; i < dim; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)dim + PX_RMS_EPS);
    if (strict_parity) {
        for (int i = 0; i < dim; i++) {
            float xn = px_bf16_round(px_bf16_round(x[i] * inv) * w[i]);
            float sc = px_bf16_round(1.0f + scale[i]);
            y[i] = px_bf16_round(px_bf16_round(xn * sc) + shift[i]);
        }
    } else {
        for (int i = 0; i < dim; i++) {
            float xn = (x[i] * inv) * w[i];
            y[i] = xn * (1.0f + scale[i]) + shift[i];
        }
    }
}

static void px_rope_apply(float *v, const float *cos_p, const float *sin_p,
                          int hd, int strict_parity) {
    int half = hd / 2;
    if (strict_parity) {
        for (int i = 0; i < half; i++) {
            float x0 = v[i];
            float x1 = v[i + half];
            float c = cos_p[i];
            float s = sin_p[i];
            v[i]        = px_bf16_round(px_bf16_round(x0 * c) + px_bf16_round((-x1) * s));
            v[i + half] = px_bf16_round(px_bf16_round(x1 * c) + px_bf16_round(x0 * s));
        }
    } else {
        for (int i = 0; i < half; i++) {
            float x0 = v[i];
            float x1 = v[i + half];
            float c = cos_p[i];
            float s = sin_p[i];
            v[i]        = x0 * c - x1 * s;
            v[i + half] = x1 * c + x0 * s;
        }
    }
}

/* ---- Precomputation at Load Time ---- */

static void px_init_rope(float cos_tbl[][PX_HD], float sin_tbl[][PX_HD], int max_len) {
    double inv_freq[PX_HD / 2];
    for (int i = 0; i < PX_HD / 2; i++) {
        inv_freq[i] = 1.0 / pow((double)PX_ROPE_THETA, (double)(2 * i) / (double)PX_HD);
    }
    for (int pos = 0; pos < max_len; pos++) {
        for (int i = 0; i < PX_HD / 2; i++) {
            float f = (float)((double)pos * inv_freq[i]);
            float c = px_bf16_round(cosf(f));
            float s = px_bf16_round(sinf(f));
            cos_tbl[pos][i]            = c;
            cos_tbl[pos][i + PX_HD / 2] = c;
            sin_tbl[pos][i]            = s;
            sin_tbl[pos][i + PX_HD / 2] = s;
        }
    }
}

static void px_precompute_global_mod(TriPiPixelModel *m) {
    int gd = m->info.global_dim;
    int gl = m->info.global_loops;
    int gb = m->info.global_layers;
    int strict = m->info.strict_parity;
    float silu_c[PX_MAX_GD];
    for (int loop = 0; loop < gl; loop++) {
        const uint16_t *cond_bf = m->global_loop_cond + (size_t)loop * (size_t)gd;
        for (int i = 0; i < gd; i++) {
            float c = px_bf16_to_f32(cond_bf[i]);
            silu_c[i] = strict ? px_bf16_round(px_silu(c)) : px_silu(c);
        }
        for (int blk = 0; blk < gb; blk++) {
            float *dst = m->global_mod + ((size_t)loop * (size_t)gb + (size_t)blk) * (size_t)(6 * gd);
            px_bf16_matvec(m->g_blocks[blk].adaln_w, m->g_blocks[blk].adaln_b_f32,
                           silu_c, dst, 6 * gd, gd, strict);
        }
    }
}

/* ---- Model Open / Destroy ---- */

static int px_load_block(const TriPiSafetensors *st, const char *prefix, int idx,
                         int H, int inter, int hd, PxBlock *blk,
                         uint64_t *n_params, char *err, size_t err_cap) {
    char name[128];
    snprintf(name, sizeof(name), "%s.%d.n1.weight", prefix, idx);
    blk->n1_w = px_require_bf16(st, name, 1, (uint64_t)H, 0, 0, n_params, err, err_cap);
    if (!blk->n1_w) return -1;

    snprintf(name, sizeof(name), "%s.%d.qkv.weight", prefix, idx);
    blk->qkv_w = px_require_bf16(st, name, 2, (uint64_t)(3 * H), (uint64_t)H, 0, n_params, err, err_cap);
    if (!blk->qkv_w) return -1;

    snprintf(name, sizeof(name), "%s.%d.q_norm.weight", prefix, idx);
    blk->q_norm_w = px_require_bf16(st, name, 1, (uint64_t)hd, 0, 0, n_params, err, err_cap);
    if (!blk->q_norm_w) return -1;

    snprintf(name, sizeof(name), "%s.%d.k_norm.weight", prefix, idx);
    blk->k_norm_w = px_require_bf16(st, name, 1, (uint64_t)hd, 0, 0, n_params, err, err_cap);
    if (!blk->k_norm_w) return -1;

    snprintf(name, sizeof(name), "%s.%d.out.weight", prefix, idx);
    blk->out_w = px_require_bf16(st, name, 2, (uint64_t)H, (uint64_t)H, 0, n_params, err, err_cap);
    if (!blk->out_w) return -1;

    snprintf(name, sizeof(name), "%s.%d.n2.weight", prefix, idx);
    blk->n2_w = px_require_bf16(st, name, 1, (uint64_t)H, 0, 0, n_params, err, err_cap);
    if (!blk->n2_w) return -1;

    snprintf(name, sizeof(name), "%s.%d.ffn.w12.weight", prefix, idx);
    blk->w12_w = px_require_bf16(st, name, 2, (uint64_t)(2 * inter), (uint64_t)H, 0, n_params, err, err_cap);
    if (!blk->w12_w) return -1;

    snprintf(name, sizeof(name), "%s.%d.ffn.w3.weight", prefix, idx);
    blk->w3_w = px_require_bf16(st, name, 2, (uint64_t)H, (uint64_t)inter, 0, n_params, err, err_cap);
    if (!blk->w3_w) return -1;

    snprintf(name, sizeof(name), "%s.%d.adaLN.1.weight", prefix, idx);
    blk->adaln_w = px_require_bf16(st, name, 2, (uint64_t)(6 * H), (uint64_t)H, 0, n_params, err, err_cap);
    if (!blk->adaln_w) return -1;

    snprintf(name, sizeof(name), "%s.%d.adaLN.1.bias", prefix, idx);
    blk->adaln_b = px_require_bf16(st, name, 1, (uint64_t)(6 * H), 0, 0, n_params, err, err_cap);
    if (!blk->adaln_b) return -1;

    blk->n1_f32      = px_bf16_dup_f32(blk->n1_w, (size_t)H);
    blk->q_norm_f32  = px_bf16_dup_f32(blk->q_norm_w, (size_t)hd);
    blk->k_norm_f32  = px_bf16_dup_f32(blk->k_norm_w, (size_t)hd);
    blk->n2_f32      = px_bf16_dup_f32(blk->n2_w, (size_t)H);
    blk->adaln_b_f32 = px_bf16_dup_f32(blk->adaln_b, (size_t)(6 * H));
    if (!blk->n1_f32 || !blk->q_norm_f32 || !blk->k_norm_f32 ||
        !blk->n2_f32 || !blk->adaln_b_f32) {
        px_set_err(err, err_cap, "out of memory allocating block norm/bias buffers");
        return -1;
    }
    return 0;
}

static void px_free_block(PxBlock *blk) {
    free(blk->n1_f32);
    free(blk->q_norm_f32);
    free(blk->k_norm_f32);
    free(blk->n2_f32);
    free(blk->adaln_b_f32);
    memset(blk, 0, sizeof(*blk));
}

TriPiPixelModel *tripi_pixel_open(const char *path, const TriPiPixelConfig *cfg_in,
                                  char *err_buf, size_t err_cap) {
    px_utf8_init_table();
    TriPiPixelConfig cfg;
    if (cfg_in) cfg = *cfg_in;
    else tripi_pixel_config_default(&cfg);

    char cfg_path[1024], st_path[1024];
    if (px_resolve_paths(path, cfg_path, sizeof(cfg_path), st_path, sizeof(st_path)) != 0) {
        px_set_err(err_buf, err_cap, "invalid pixelLM path: %s", path ? path : "(null)");
        return NULL;
    }

    TriPiJson *j = tripi_json_parse_file(cfg_path);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        px_set_err(err_buf, err_cap, "failed to parse config.json: %s", cfg_path);
        return NULL;
    }

    const char *mtype = tripi_json_get_str(j, "model_type", "");
    if (strcmp(mtype, "smarter_10m_looped_videodit") != 0) {
        px_set_err(err_buf, err_cap, "unsupported model_type: '%s'", mtype);
        tripi_json_free(j);
        return NULL;
    }

    int32_t patch_pixels  = (int32_t)tripi_json_get_i64(j, "patch_pixels", 2);
    int32_t max_patches   = (int32_t)tripi_json_get_i64(j, "max_patches", 128);
    int32_t global_dim    = (int32_t)tripi_json_get_i64(j, "global_dim", 448);
    int32_t global_heads  = (int32_t)tripi_json_get_i64(j, "global_heads", 7);
    int32_t global_layers = (int32_t)tripi_json_get_i64(j, "global_layers", 2);
    int32_t global_loops  = (int32_t)tripi_json_get_i64(j, "global_loops", 12);
    int32_t local_dim     = (int32_t)tripi_json_get_i64(j, "local_dim", 256);
    int32_t local_heads   = (int32_t)tripi_json_get_i64(j, "local_heads", 4);
    int32_t local_layers  = (int32_t)tripi_json_get_i64(j, "local_layers", 2);
    int32_t local_loops   = (int32_t)tripi_json_get_i64(j, "local_loops", 3);
    tripi_json_free(j);

    if (patch_pixels != PX_PATCH_PIXELS || max_patches <= 0 || max_patches > PX_MAX_PATCHES ||
        global_dim != PX_MAX_GD || global_heads != PX_MAX_GNH ||
        global_layers != PX_MAX_GLAYERS || global_loops != PX_MAX_GLOOPS ||
        local_dim != PX_MAX_LD || local_heads != PX_MAX_LNH ||
        local_layers != PX_MAX_LLAYERS || local_loops != PX_MAX_LLOOPS) {
        px_set_err(err_buf, err_cap, "unsupported pixelLM-10M dimensions in config.json");
        return NULL;
    }

    TriPiSafetensors *st = tripi_st_open(st_path, err_buf, err_cap);
    if (!st) return NULL;

    TriPiPixelModel *m = (TriPiPixelModel *)calloc(1, sizeof(*m));
    if (!m) {
        tripi_st_close(st);
        px_set_err(err_buf, err_cap, "out of memory allocating TriPiPixelModel");
        return NULL;
    }
    m->st = st;
    m->info.patch_pixels    = patch_pixels;
    m->info.bytes_per_patch = patch_pixels * 3;
    m->info.max_patches     = max_patches;
    m->info.max_bytes       = max_patches * patch_pixels * 3;
    m->info.eos_id          = TRIPI_PIXEL_EOS_ID;
    m->info.vocab_size      = TRIPI_PIXEL_VOCAB_SIZE;
    m->info.global_dim      = global_dim;
    m->info.global_heads    = global_heads;
    m->info.global_layers   = global_layers;
    m->info.global_loops    = global_loops;
    m->info.local_dim       = local_dim;
    m->info.local_heads     = local_heads;
    m->info.local_layers    = local_layers;
    m->info.local_loops     = local_loops;
    m->info.n_threads       = (cfg.n_threads > 0) ? cfg.n_threads : 1;
    m->info.strict_parity   = cfg.strict_parity ? 1 : 0;
    m->info.quant_mode      = TRIPI_PIXEL_QUANT_BF16; /* P0-2 baseline; Q8_0 added in P0-4 */
    m->use_pld_default      = cfg.use_pld ? 1 : 0;
    m->g_inter              = (global_dim * 11) / 4; /* int(448 * 2.75) = 1232 */
    m->l_inter              = (local_dim * 11) / 4;  /* int(256 * 2.75) = 704 */

    uint64_t n_params = 0;
    m->byte_embed_w = px_require_bf16(st, "byte_embed.weight", 2, 256, PX_BYTE_EMB, 0, &n_params, err_buf, err_cap);
    m->patch_proj_w = px_require_bf16(st, "patch_proj.weight", 2, (uint64_t)global_dim, (uint64_t)(PX_BPP * PX_BYTE_EMB), 0, &n_params, err_buf, err_cap);
    m->bos_patch    = px_require_bf16(st, "bos_patch", 3, 1, 1, (uint64_t)global_dim, &n_params, err_buf, err_cap);
    m->global_loop_cond = px_require_bf16(st, "global_loop_cond.weight", 2, (uint64_t)global_loops, (uint64_t)global_dim, 0, &n_params, err_buf, err_cap);
    m->global_norm_w    = px_require_bf16(st, "global_norm.weight", 1, (uint64_t)global_dim, 0, 0, &n_params, err_buf, err_cap);
    m->global_to_local_w = px_require_bf16(st, "global_to_local.weight", 2, (uint64_t)local_dim, (uint64_t)global_dim, 0, &n_params, err_buf, err_cap);
    m->global_to_local_b = px_require_bf16(st, "global_to_local.bias", 1, (uint64_t)local_dim, 0, 0, &n_params, err_buf, err_cap);

    m->pixel_in_w      = px_require_bf16(st, "pixel_in.weight", 2, (uint64_t)local_dim, (uint64_t)(3 * PX_BYTE_EMB), 0, &n_params, err_buf, err_cap);
    m->bos_pixel       = px_require_bf16(st, "bos_pixel", 3, 1, 1, (uint64_t)local_dim, &n_params, err_buf, err_cap);
    m->local_loop_cond = px_require_bf16(st, "local_loop_cond.weight", 2, (uint64_t)local_loops, (uint64_t)local_dim, 0, &n_params, err_buf, err_cap);
    m->local_norm_w    = px_require_bf16(st, "local_norm.weight", 1, (uint64_t)local_dim, 0, 0, &n_params, err_buf, err_cap);
    m->cond_r_w        = px_require_bf16(st, "condition_r.weight", 2, 257, (uint64_t)local_dim, 0, &n_params, err_buf, err_cap);
    m->cond_g_w        = px_require_bf16(st, "condition_g.weight", 2, 257, (uint64_t)local_dim, 0, &n_params, err_buf, err_cap);

    if (!m->byte_embed_w || !m->patch_proj_w || !m->bos_patch || !m->global_loop_cond ||
        !m->global_norm_w || !m->global_to_local_w || !m->global_to_local_b ||
        !m->pixel_in_w || !m->bos_pixel || !m->local_loop_cond || !m->local_norm_w ||
        !m->cond_r_w || !m->cond_g_w) {
        tripi_pixel_destroy(m);
        return NULL;
    }

    for (int c = 0; c < 3; c++) {
        char wn[64], bn[64];
        snprintf(wn, sizeof(wn), "channel_heads.%d.weight", c);
        snprintf(bn, sizeof(bn), "channel_heads.%d.bias", c);
        m->ch_head_w[c] = px_require_bf16(st, wn, 2, 257, (uint64_t)local_dim, 0, &n_params, err_buf, err_cap);
        m->ch_head_b[c] = px_require_bf16(st, bn, 1, 257, 0, 0, &n_params, err_buf, err_cap);
        if (!m->ch_head_w[c] || !m->ch_head_b[c]) {
            tripi_pixel_destroy(m);
            return NULL;
        }
        m->ch_head_b_f32[c] = px_bf16_dup_f32(m->ch_head_b[c], 257);
        if (!m->ch_head_b_f32[c]) {
            px_set_err(err_buf, err_cap, "OOM channel head bias");
            tripi_pixel_destroy(m);
            return NULL;
        }
    }

    for (int i = 0; i < global_layers; i++) {
        if (px_load_block(st, "global_blocks", i, global_dim, m->g_inter, PX_HD,
                          &m->g_blocks[i], &n_params, err_buf, err_cap) != 0) {
            tripi_pixel_destroy(m);
            return NULL;
        }
    }
    for (int i = 0; i < local_layers; i++) {
        if (px_load_block(st, "local_blocks", i, local_dim, m->l_inter, PX_HD,
                          &m->l_blocks[i], &n_params, err_buf, err_cap) != 0) {
            tripi_pixel_destroy(m);
            return NULL;
        }
    }

    m->info.n_params     = n_params;
    m->info.weight_bytes = n_params * 2u;

    m->bos_patch_f32         = px_bf16_dup_f32(m->bos_patch, (size_t)global_dim);
    m->global_norm_f32       = px_bf16_dup_f32(m->global_norm_w, (size_t)global_dim);
    m->global_to_local_b_f32 = px_bf16_dup_f32(m->global_to_local_b, (size_t)local_dim);
    m->bos_pixel_f32         = px_bf16_dup_f32(m->bos_pixel, (size_t)local_dim);
    m->local_loop_cond_f32   = px_bf16_dup_f32(m->local_loop_cond, (size_t)(local_loops * local_dim));
    m->local_norm_f32        = px_bf16_dup_f32(m->local_norm_w, (size_t)local_dim);
    m->global_mod            = (float *)px_alloc_aligned(
        (size_t)global_loops * (size_t)global_layers * (size_t)(6 * global_dim) * sizeof(float));

    if (!m->bos_patch_f32 || !m->global_norm_f32 || !m->global_to_local_b_f32 ||
        !m->bos_pixel_f32 || !m->local_loop_cond_f32 || !m->local_norm_f32 || !m->global_mod) {
        px_set_err(err_buf, err_cap, "OOM allocating model FP32 tables");
        tripi_pixel_destroy(m);
        return NULL;
    }

    px_init_rope(m->g_rope_cos, m->g_rope_sin, max_patches);
    px_init_rope(m->l_rope_cos, m->l_rope_sin, patch_pixels);
    px_precompute_global_mod(m);

    return m;
}

void tripi_pixel_destroy(TriPiPixelModel *m) {
    if (!m) return;
    for (int i = 0; i < PX_MAX_GLAYERS; i++) px_free_block(&m->g_blocks[i]);
    for (int i = 0; i < PX_MAX_LLAYERS; i++) px_free_block(&m->l_blocks[i]);
    for (int c = 0; c < 3; c++) free(m->ch_head_b_f32[c]);
    free(m->bos_patch_f32);
    free(m->global_norm_f32);
    free(m->global_to_local_b_f32);
    free(m->bos_pixel_f32);
    free(m->local_loop_cond_f32);
    free(m->local_norm_f32);
    free(m->global_mod);
    if (m->st) tripi_st_close(m->st);
    free(m);
}

void tripi_pixel_get_info(const TriPiPixelModel *m, TriPiPixelInfo *out) {
    if (!m || !out) return;
    *out = m->info;
}

/* ---- State Lifecycle ---- */

TriPiPixelState *tripi_pixel_state_create(const TriPiPixelModel *m) {
    if (!m) return NULL;
    TriPiPixelState *st = (TriPiPixelState *)calloc(1, sizeof(*st));
    if (!st) return NULL;
    st->model = m;
    st->l_patch = -1;
    st->rng_state = 1973ULL;

    size_t g_kv_elems = (size_t)PX_MAX_GVDEPTH * (size_t)PX_MAX_GNH *
                        (size_t)PX_MAX_PATCHES * (size_t)PX_HD;
    size_t l_kv_elems = (size_t)PX_MAX_LVDEPTH * (size_t)PX_MAX_LNH *
                        (size_t)PX_PATCH_PIXELS * (size_t)PX_HD;
    st->global_k   = (uint16_t *)px_alloc_aligned(g_kv_elems * sizeof(uint16_t));
    st->global_v   = (uint16_t *)px_alloc_aligned(g_kv_elems * sizeof(uint16_t));
    st->pctx_cache = (float *)px_alloc_aligned((size_t)PX_MAX_PATCHES * (size_t)PX_MAX_LD * sizeof(float));
    st->local_k    = (uint16_t *)px_alloc_aligned(l_kv_elems * sizeof(uint16_t));
    st->local_v    = (uint16_t *)px_alloc_aligned(l_kv_elems * sizeof(uint16_t));
    st->local_mod  = (float *)px_alloc_aligned(
        (size_t)PX_MAX_LLOOPS * (size_t)PX_MAX_LLAYERS * (size_t)(6 * PX_MAX_LD) * sizeof(float));

    if (!st->global_k || !st->global_v || !st->pctx_cache ||
        !st->local_k || !st->local_v || !st->local_mod) {
        tripi_pixel_state_destroy(st);
        return NULL;
    }
    return st;
}

void tripi_pixel_state_reset(TriPiPixelState *st) {
    if (!st) return;
    st->raw_len = 0;
    st->utf8_state = 0;
    st->g_kv_len = 0;
    st->l_patch = -1;
    st->l_kv_len = 0;
    st->dbg.valid = 0;
}

void tripi_pixel_state_destroy(TriPiPixelState *st) {
    if (!st) return;
    free(st->global_k);
    free(st->global_v);
    free(st->pctx_cache);
    free(st->local_k);
    free(st->local_v);
    free(st->local_mod);
    free(st->scratch);
    free(st);
}

int tripi_pixel_state_len(const TriPiPixelState *st) {
    return st ? (int)st->raw_len : 0;
}

int tripi_pixel_state_utf8_state(const TriPiPixelState *st) {
    return st ? (int)st->utf8_state : 0;
}

int tripi_pixel_get_debug_trace(const TriPiPixelState *st, TriPiPixelDebugTrace *out) {
    if (!st || !out || !st->dbg.valid) return -1;
    *out = st->dbg;
    return 0;
}

/* ---- Single-Step Global & Local Forward ---- */

static inline uint16_t *px_gkv_ptr(uint16_t *base, int vdepth, int head, int pos) {
    size_t idx = ((((size_t)vdepth * (size_t)PX_MAX_GNH + (size_t)head) *
                   (size_t)PX_MAX_PATCHES) + (size_t)pos) * (size_t)PX_HD;
    return base + idx;
}

static inline uint16_t *px_lkv_ptr(uint16_t *base, int vdepth, int head, int pos) {
    size_t idx = ((((size_t)vdepth * (size_t)PX_MAX_LNH + (size_t)head) *
                   (size_t)PX_PATCH_PIXELS) + (size_t)pos) * (size_t)PX_HD;
    return base + idx;
}

static void px_run_block_step(const PxBlock *blk, const float *mod6,
                              float *x, int H, int NH, int inter,
                              const float *cos_p, const float *sin_p,
                              uint16_t *kv_k_base, uint16_t *kv_v_base,
                              int vdepth, int max_pos, int pos,
                              int strict_parity, int is_local) {
    const float *s1  = mod6 + 0 * H;
    const float *sc1 = mod6 + 1 * H;
    const float *g1  = mod6 + 2 * H;
    const float *s2  = mod6 + 3 * H;
    const float *sc2 = mod6 + 4 * H;
    const float *g2  = mod6 + 5 * H;

    float mod_x[PX_MAX_GD];
    float qkv[3 * PX_MAX_GD];
    float attn_out[PX_MAX_GD];
    float proj_out[PX_MAX_GD];
    float w12_out[2 * PX_MAX_GINTER];
    float swiglu[PX_MAX_GINTER];
    if (H <= 0 || inter <= 0) return;

    /* 1. Pre-attn RMSNorm + AdaLN modulation */
    px_rmsnorm_mod(x, blk->n1_f32, s1, sc1, mod_x, H, strict_parity);

    /* 2. QKV projection */
    px_bf16_matvec(blk->qkv_w, NULL, mod_x, qkv, 3 * H, H, strict_parity);

    float *q_all = qkv;
    float *k_all = qkv + H;
    float *v_all = qkv + 2 * H;

    /* 3. Per-head QK-norm + RoPE + KV write + causal attention */
    int seq_len = pos + 1;
    for (int h = 0; h < NH; h++) {
        float *qh = q_all + h * PX_HD;
        float *kh = k_all + h * PX_HD;
        float *vh = v_all + h * PX_HD;
        float *yh = attn_out + h * PX_HD;

        px_rmsnorm(qh, blk->q_norm_f32, qh, PX_HD, strict_parity);
        px_rmsnorm(kh, blk->k_norm_f32, kh, PX_HD, strict_parity);
        px_rope_apply(qh, cos_p, sin_p, PX_HD, strict_parity);
        px_rope_apply(kh, cos_p, sin_p, PX_HD, strict_parity);

        uint16_t *k_dst = is_local ? px_lkv_ptr(kv_k_base, vdepth, h, pos)
                                   : px_gkv_ptr(kv_k_base, vdepth, h, pos);
        uint16_t *v_dst = is_local ? px_lkv_ptr(kv_v_base, vdepth, h, pos)
                                   : px_gkv_ptr(kv_v_base, vdepth, h, pos);
        for (int d = 0; d < PX_HD; d++) {
            k_dst[d] = px_f32_to_bf16(kh[d]);
            v_dst[d] = px_f32_to_bf16(vh[d]);
        }

        if (seq_len == 1) {
            for (int d = 0; d < PX_HD; d++) yh[d] = px_bf16_to_f32(v_dst[d]);
        } else {
            float scores[PX_MAX_PATCHES];
            float max_s = -1e30f;
            for (int t = 0; t < seq_len; t++) {
                const uint16_t *kt = is_local ? px_lkv_ptr(kv_k_base, vdepth, h, t)
                                              : px_gkv_ptr(kv_k_base, vdepth, h, t);
                float dot = 0.0f;
                for (int d = 0; d < PX_HD; d++) dot += qh[d] * px_bf16_to_f32(kt[d]);
                float sc = dot * PX_ATTN_SCALE;
                scores[t] = sc;
                if (sc > max_s) max_s = sc;
            }
            float sum_e = 0.0f;
            for (int t = 0; t < seq_len; t++) {
                scores[t] = expf(scores[t] - max_s);
                sum_e += scores[t];
            }
            float inv_e = 1.0f / sum_e;
            for (int d = 0; d < PX_HD; d++) yh[d] = 0.0f;
            for (int t = 0; t < seq_len; t++) {
                float w = scores[t] * inv_e;
                if (strict_parity) w = px_bf16_round(w);
                const uint16_t *vt = is_local ? px_lkv_ptr(kv_v_base, vdepth, h, t)
                                              : px_gkv_ptr(kv_v_base, vdepth, h, t);
                for (int d = 0; d < PX_HD; d++) yh[d] += w * px_bf16_to_f32(vt[d]);
            }
            if (strict_parity) {
                for (int d = 0; d < PX_HD; d++) yh[d] = px_bf16_round(yh[d]);
            }
        }
        (void)max_pos;
    }

    /* 4. Output projection + gated residual (raw g1, NO sigmoid) */
    px_bf16_matvec(blk->out_w, NULL, attn_out, proj_out, H, H, strict_parity);
    if (strict_parity) {
        for (int i = 0; i < H; i++) {
            x[i] = px_bf16_round(x[i] + px_bf16_round(g1[i] * proj_out[i]));
        }
    } else {
        for (int i = 0; i < H; i++) x[i] += g1[i] * proj_out[i];
    }

    /* 5. Pre-FFN RMSNorm + AdaLN modulation */
    px_rmsnorm_mod(x, blk->n2_f32, s2, sc2, mod_x, H, strict_parity);

    /* 6. SwiGLU: w12 -> SiLU(first_half) * second_half -> w3 */
    px_bf16_matvec(blk->w12_w, NULL, mod_x, w12_out, 2 * inter, H, strict_parity);
    if (strict_parity) {
        for (int i = 0; i < inter; i++) {
            float sg = px_bf16_round(px_silu(w12_out[i]));
            swiglu[i] = px_bf16_round(sg * w12_out[inter + i]);
        }
    } else {
        for (int i = 0; i < inter; i++) {
            swiglu[i] = px_silu(w12_out[i]) * w12_out[inter + i];
        }
    }
    px_bf16_matvec(blk->w3_w, NULL, swiglu, proj_out, H, inter, strict_parity);
    if (strict_parity) {
        for (int i = 0; i < H; i++) {
            x[i] = px_bf16_round(x[i] + px_bf16_round(g2[i] * proj_out[i]));
        }
    } else {
        for (int i = 0; i < H; i++) x[i] += g2[i] * proj_out[i];
    }
}

static void px_compute_global_patch(const TriPiPixelModel *m, TriPiPixelState *st, int p_idx) {
    int gd = m->info.global_dim;
    int ld = m->info.local_dim;
    int strict = m->info.strict_parity;
    float gx[PX_MAX_GD];

    if (p_idx == 0) {
        memcpy(gx, m->bos_patch_f32, (size_t)gd * sizeof(float));
    } else {
        float emb_cat[PX_BPP * PX_BYTE_EMB];
        const uint8_t *prev_bytes = st->raw + (p_idx - 1) * PX_BPP;
        for (int b = 0; b < PX_BPP; b++) {
            const uint16_t *row = m->byte_embed_w + (size_t)prev_bytes[b] * PX_BYTE_EMB;
            for (int d = 0; d < PX_BYTE_EMB; d++) {
                emb_cat[b * PX_BYTE_EMB + d] = px_bf16_to_f32(row[d]);
            }
        }
        px_bf16_matvec(m->patch_proj_w, NULL, emb_cat, gx, gd, PX_BPP * PX_BYTE_EMB, strict);
    }

    int gl = m->info.global_loops;
    int gb = m->info.global_layers;
    for (int loop = 0; loop < gl; loop++) {
        for (int blk = 0; blk < gb; blk++) {
            int vdepth = loop * gb + blk;
            const float *mod6 = m->global_mod + (size_t)vdepth * (size_t)(6 * gd);
            px_run_block_step(&m->g_blocks[blk], mod6, gx, gd, m->info.global_heads,
                              m->g_inter, m->g_rope_cos[p_idx], m->g_rope_sin[p_idx],
                              st->global_k, st->global_v, vdepth, m->info.max_patches,
                              p_idx, strict, 0);
        }
    }

    float gh[PX_MAX_GD];
    px_rmsnorm(gx, m->global_norm_f32, gh, gd, strict);
    float *pctx = st->pctx_cache + (size_t)p_idx * (size_t)ld;
    px_bf16_matvec(m->global_to_local_w, m->global_to_local_b_f32, gh, pctx, ld, gd, strict);

    memcpy(st->dbg.last_global_h, gh, (size_t)gd * sizeof(float));
    memcpy(st->dbg.last_pctx, pctx, (size_t)ld * sizeof(float));
    st->dbg.valid = 1;
    st->g_kv_len = p_idx + 1;
}

static void px_prepare_local_patch(const TriPiPixelModel *m, TriPiPixelState *st, int p_idx) {
    if (st->l_patch == p_idx) return;
    int ld = m->info.local_dim;
    int ll = m->info.local_loops;
    int lb = m->info.local_layers;
    int strict = m->info.strict_parity;
    const float *pctx = st->pctx_cache + (size_t)p_idx * (size_t)ld;

    float lc_silu[PX_MAX_LD];
    for (int loop = 0; loop < ll; loop++) {
        const float *llc = m->local_loop_cond_f32 + (size_t)loop * (size_t)ld;
        for (int i = 0; i < ld; i++) {
            float c = strict ? px_bf16_round(pctx[i] + llc[i]) : (pctx[i] + llc[i]);
            lc_silu[i] = strict ? px_bf16_round(px_silu(c)) : px_silu(c);
        }
        for (int blk = 0; blk < lb; blk++) {
            float *dst = st->local_mod + ((size_t)loop * (size_t)lb + (size_t)blk) * (size_t)(6 * ld);
            px_bf16_matvec(m->l_blocks[blk].adaln_w, m->l_blocks[blk].adaln_b_f32,
                           lc_silu, dst, 6 * ld, ld, strict);
        }
    }
    st->l_patch = p_idx;
    st->l_kv_len = 0;
}

static void px_compute_local_pixel(const TriPiPixelModel *m, TriPiPixelState *st,
                                   int p_idx, int l_idx) {
    int ld = m->info.local_dim;
    int strict = m->info.strict_parity;
    const float *pctx = st->pctx_cache + (size_t)p_idx * (size_t)ld;
    float lx[PX_MAX_LD];

    if (l_idx == 0) {
        if (p_idx == 0) {
            memcpy(lx, m->bos_pixel_f32, (size_t)ld * sizeof(float));
        } else {
            float emb3[3 * PX_BYTE_EMB];
            const uint8_t *prev_pix = st->raw + p_idx * PX_BPP - 3;
            for (int b = 0; b < 3; b++) {
                const uint16_t *row = m->byte_embed_w + (size_t)prev_pix[b] * PX_BYTE_EMB;
                for (int d = 0; d < PX_BYTE_EMB; d++) {
                    emb3[b * PX_BYTE_EMB + d] = px_bf16_to_f32(row[d]);
                }
            }
            px_bf16_matvec(m->pixel_in_w, NULL, emb3, lx, ld, 3 * PX_BYTE_EMB, strict);
        }
    } else {
        float emb3[3 * PX_BYTE_EMB];
        const uint8_t *cur_pix0 = st->raw + p_idx * PX_BPP;
        for (int b = 0; b < 3; b++) {
            const uint16_t *row = m->byte_embed_w + (size_t)cur_pix0[b] * PX_BYTE_EMB;
            for (int d = 0; d < PX_BYTE_EMB; d++) {
                emb3[b * PX_BYTE_EMB + d] = px_bf16_to_f32(row[d]);
            }
        }
        px_bf16_matvec(m->pixel_in_w, NULL, emb3, lx, ld, 3 * PX_BYTE_EMB, strict);
    }

    if (strict) {
        for (int i = 0; i < ld; i++) lx[i] = px_bf16_round(lx[i] + pctx[i]);
    } else {
        for (int i = 0; i < ld; i++) lx[i] += pctx[i];
    }

    int ll = m->info.local_loops;
    int lb = m->info.local_layers;
    for (int loop = 0; loop < ll; loop++) {
        for (int blk = 0; blk < lb; blk++) {
            int vdepth = loop * lb + blk;
            const float *mod6 = st->local_mod + (size_t)vdepth * (size_t)(6 * ld);
            px_run_block_step(&m->l_blocks[blk], mod6, lx, ld, m->info.local_heads,
                              m->l_inter, m->l_rope_cos[l_idx], m->l_rope_sin[l_idx],
                              st->local_k, st->local_v, vdepth, m->info.patch_pixels,
                              l_idx, strict, 1);
        }
    }

    px_rmsnorm(lx, m->local_norm_f32, st->hp[l_idx], ld, strict);
    memcpy(st->dbg.last_local_h, st->hp[l_idx], (size_t)ld * sizeof(float));
    st->dbg.valid = 1;
    st->l_kv_len = l_idx + 1;
}

/* Ensure global KV + local KV/hp are ready to predict byte at st->raw_len. */
static int px_ensure_ready(TriPiPixelModel *m, TriPiPixelState *st,
                           int *out_g_passes, int *out_l_passes) {
    if (st->raw_len >= m->info.max_bytes) return -1;
    int pi    = st->raw_len / 3;
    int p_idx = pi / m->info.patch_pixels;
    int l_idx = pi % m->info.patch_pixels;

    while (st->g_kv_len <= p_idx) {
        px_compute_global_patch(m, st, st->g_kv_len);
        if (out_g_passes) (*out_g_passes)++;
    }
    if (st->l_patch != p_idx) {
        px_prepare_local_patch(m, st, p_idx);
    }
    while (st->l_kv_len <= l_idx) {
        px_compute_local_pixel(m, st, p_idx, st->l_kv_len);
        if (out_l_passes) (*out_l_passes)++;
    }
    return 0;
}

static int px_compute_logits_ready(const TriPiPixelModel *m, TriPiPixelState *st,
                                   float out_logits[257]) {
    int ld = m->info.local_dim;
    int strict = m->info.strict_parity;
    int pi = st->raw_len / 3;
    int ci = st->raw_len % 3;
    int l_idx = pi % m->info.patch_pixels;
    const float *hp = st->hp[l_idx];
    float h_in[PX_MAX_LD];

    if (ci == 0) {
        px_bf16_matvec(m->ch_head_w[0], m->ch_head_b_f32[0], hp, out_logits, 257, ld, strict);
    } else if (ci == 1) {
        const uint16_t *cr = m->cond_r_w + (size_t)st->raw[st->raw_len - 1] * (size_t)ld;
        for (int i = 0; i < ld; i++) {
            float v = hp[i] + px_bf16_to_f32(cr[i]);
            h_in[i] = strict ? px_bf16_round(v) : v;
        }
        px_bf16_matvec(m->ch_head_w[1], m->ch_head_b_f32[1], h_in, out_logits, 257, ld, strict);
    } else {
        const uint16_t *cr = m->cond_r_w + (size_t)st->raw[st->raw_len - 2] * (size_t)ld;
        const uint16_t *cg = m->cond_g_w + (size_t)st->raw[st->raw_len - 1] * (size_t)ld;
        for (int i = 0; i < ld; i++) {
            float v = hp[i] + px_bf16_to_f32(cr[i]);
            if (strict) v = px_bf16_round(v);
            v += px_bf16_to_f32(cg[i]);
            h_in[i] = strict ? px_bf16_round(v) : v;
        }
        px_bf16_matvec(m->ch_head_w[2], m->ch_head_b_f32[2], h_in, out_logits, 257, ld, strict);
    }
    memcpy(st->dbg.last_logits, out_logits, 257 * sizeof(float));
    st->dbg.valid = 1;
    return 0;
}

/* ---- Masked Sampling (Exact RFC-3629 UTF-8 FSM + Top-p) ---- */

typedef struct {
    float prob;
    int   id;
} PxProbIdx;

static int px_cmp_prob_desc(const void *a, const void *b) {
    float pa = ((const PxProbIdx *)a)->prob;
    float pb = ((const PxProbIdx *)b)->prob;
    if (pb > pa) return 1;
    if (pb < pa) return -1;
    return ((const PxProbIdx *)a)->id - ((const PxProbIdx *)b)->id;
}

static int px_sample_class(const float logits[257], int utf8_state,
                           const TriPiPixelGenParams *params, uint64_t *rng_state) {
    px_utf8_init_table();
    float temp = params ? params->temperature : 0.0f;
    int top_k  = params ? params->top_k : 0;
    float top_p = params ? params->top_p : 0.85f;

    if (temp <= 0.0f) {
        int best_id = TRIPI_PIXEL_EOS_ID;
        float best_val = -1e38f;
        for (int c = 0; c < TRIPI_PIXEL_VOCAB_SIZE; c++) {
            if (g_utf8_trans[utf8_state][c] < 0) continue;
            if (logits[c] > best_val) {
                best_val = logits[c];
                best_id = c;
            }
        }
        return best_id;
    }

    /* Softmax over valid classes */
    float max_l = -1e38f;
    for (int c = 0; c < TRIPI_PIXEL_VOCAB_SIZE; c++) {
        if (g_utf8_trans[utf8_state][c] < 0) continue;
        float v = logits[c] / temp;
        if (v > max_l) max_l = v;
    }

    PxProbIdx items[TRIPI_PIXEL_VOCAB_SIZE];
    int n_valid = 0;
    float sum_p = 0.0f;
    for (int c = 0; c < TRIPI_PIXEL_VOCAB_SIZE; c++) {
        if (g_utf8_trans[utf8_state][c] < 0) continue;
        float p = expf((logits[c] / temp) - max_l);
        items[n_valid].prob = p;
        items[n_valid].id   = c;
        sum_p += p;
        n_valid++;
    }
    if (n_valid == 0) return TRIPI_PIXEL_EOS_ID;
    float inv_sum = 1.0f / sum_p;
    for (int i = 0; i < n_valid; i++) items[i].prob *= inv_sum;

    qsort(items, (size_t)n_valid, sizeof(PxProbIdx), px_cmp_prob_desc);

    if (top_k > 0 && top_k < n_valid) n_valid = top_k;

    /* Exact PyTorch top-p: remove classes where cumulative mass BEFORE the class exceeds top_p */
    float cum = 0.0f;
    int keep = 0;
    float kept_sum = 0.0f;
    for (int i = 0; i < n_valid; i++) {
        if (top_p > 0.0f && top_p < 1.0f && cum > top_p) break;
        cum += items[i].prob;
        kept_sum += items[i].prob;
        keep++;
    }
    if (keep == 0) { keep = 1; kept_sum = items[0].prob; }

    float r = px_rand_f32(rng_state) * kept_sum;
    float acc = 0.0f;
    for (int i = 0; i < keep; i++) {
        acc += items[i].prob;
        if (r <= acc) return items[i].id;
    }
    return items[keep - 1].id;
}

/* ---- Public Inference API ---- */

int tripi_pixel_prefill(TriPiPixelModel *m, TriPiPixelState *st,
                        const uint8_t *prompt, size_t prompt_len) {
    if (!m || !st) return -1;
    if (prompt_len > 0 && !prompt) return -1;
    if (prompt_len > (size_t)m->info.max_bytes) return -1;

    tripi_pixel_state_reset(st);
    if (prompt_len > 0) {
        memcpy(st->raw, prompt, prompt_len);
        st->raw_len = (int32_t)prompt_len;
        st->utf8_state = tripi_pixel_utf8_state_after_bytes(0, prompt, prompt_len);
    }
    if (st->raw_len < m->info.max_bytes) {
        /* Compute all global patches 0..p_idx (skipping local decoder on completed patches!)
         * and prepare local pixel up to current l_idx. */
        return px_ensure_ready(m, st, NULL, NULL);
    }
    return 0;
}

int tripi_pixel_logits(TriPiPixelModel *m, TriPiPixelState *st, float out_logits[257]) {
    if (!m || !st || !out_logits) return -1;
    if (px_ensure_ready(m, st, NULL, NULL) != 0) return -1;
    return px_compute_logits_ready(m, st, out_logits);
}

int tripi_pixel_accept_byte(TriPiPixelModel *m, TriPiPixelState *st, uint8_t byte_val) {
    if (!m || !st) return -1;
    if (st->raw_len >= m->info.max_bytes) return -1;
    st->raw[st->raw_len++] = byte_val;
    int nxt = tripi_pixel_utf8_next_state(st->utf8_state, (int)byte_val);
    st->utf8_state = (nxt >= 0) ? nxt : 0;
    return 0;
}

int tripi_pixel_step(TriPiPixelModel *m, TriPiPixelState *st,
                     const TriPiPixelGenParams *params, int *out_class_id) {
    if (!m || !st || !out_class_id) return -1;
    if (st->raw_len >= m->info.max_bytes) {
        *out_class_id = TRIPI_PIXEL_EOS_ID;
        return 0;
    }
    if (px_ensure_ready(m, st, NULL, NULL) != 0) return -1;
    float logits[257];
    px_compute_logits_ready(m, st, logits);
    int cid = px_sample_class(logits, st->utf8_state, params, &st->rng_state);
    *out_class_id = cid;
    if (cid >= 0 && cid < 256) {
        st->raw[st->raw_len++] = (uint8_t)cid;
        int nxt = tripi_pixel_utf8_next_state(st->utf8_state, cid);
        st->utf8_state = (nxt >= 0) ? nxt : 0;
    }
    return 0;
}

/* Roll back state to target_len preserving all still-valid global and local KV entries. */
static void px_rollback_state(TriPiPixelState *st, int target_len, int target_utf8_state) {
    st->raw_len = target_len;
    st->utf8_state = target_utf8_state;
    int new_p = target_len / PX_BPP;
    int new_l = (target_len % PX_BPP) / 3;
    /* Global KV entry at patch new_p depends only on patch new_p - 1, so keep 0..new_p! */
    if (st->g_kv_len > new_p + 1) st->g_kv_len = new_p + 1;
    if (st->l_patch != new_p) {
        st->l_patch = -1;
        st->l_kv_len = 0;
    } else if (new_l == 0 && st->l_kv_len > 1) {
        /* Pixel 0 depends only on patch new_p - 1 and pctx[new_p]; invalidate pixel 1 only. */
        st->l_kv_len = 1;
    }
}

int tripi_pixel_verify(TriPiPixelModel *m, TriPiPixelState *st,
                       const uint8_t *draft, size_t draft_len,
                       const TriPiPixelGenParams *params,
                       uint8_t *out_accepted, size_t *out_n_accepted, int *out_eos) {
    if (!m || !st || !out_accepted || !out_n_accepted || !out_eos) return -1;
    *out_n_accepted = 0;
    *out_eos = 0;
    if (st->raw_len >= m->info.max_bytes) {
        *out_eos = 1;
        return 0;
    }

    size_t n_acc = 0;
    for (size_t i = 0; i <= draft_len; i++) {
        if (st->raw_len >= m->info.max_bytes) break;
        if (px_ensure_ready(m, st, NULL, NULL) != 0) return -1;
        float logits[257];
        px_compute_logits_ready(m, st, logits);
        int cid = px_sample_class(logits, st->utf8_state, params, &st->rng_state);
        if (cid == TRIPI_PIXEL_EOS_ID) {
            *out_eos = 1;
            break;
        }
        uint8_t b = (uint8_t)cid;
        out_accepted[n_acc++] = b;
        int prev_len = st->raw_len;
        int prev_utf8 = st->utf8_state;
        st->raw[st->raw_len++] = b;
        int nxt = tripi_pixel_utf8_next_state(st->utf8_state, cid);
        st->utf8_state = (nxt >= 0) ? nxt : 0;

        if (i < draft_len && b != draft[i]) {
            /* Exact rollback of any speculative suffix (none added beyond prev_len+1 here) */
            (void)prev_len;
            (void)prev_utf8;
            px_rollback_state(st, st->raw_len, st->utf8_state);
            break;
        }
    }
    *out_n_accepted = n_acc;
    return 0;
}

int tripi_pixel_generate(TriPiPixelModel *m, TriPiPixelState *st,
                         const uint8_t *prompt, size_t prompt_len,
                         const TriPiPixelGenParams *params_in,
                         uint8_t *out_bytes, size_t out_cap,
                         TriPiPixelByteCb cb, void *cb_user,
                         TriPiPixelStats *out_stats) {
    if (!m || !st) return -1;
    TriPiPixelGenParams params;
    if (params_in) params = *params_in;
    else tripi_pixel_gen_params_default(&params);

    if (params.max_new_bytes < 0) params.max_new_bytes = 0;
    if (params.seed != 0) st->rng_state = params.seed;

    TriPiPixelStats stats;
    memset(&stats, 0, sizeof(stats));
    stats.prompt_bytes = (int32_t)prompt_len;

    double t0 = tripi_mono_sec();
    if (tripi_pixel_prefill(m, st, prompt, prompt_len) != 0) return -1;
    double t1 = tripi_mono_sec();
    stats.prefill_s = t1 - t0;

    int n_gen = 0;
    double t_first = 0.0;
    double t_dec0 = t1;

    for (int step = 0; step < params.max_new_bytes; step++) {
        if (st->raw_len >= m->info.max_bytes) {
            stats.hit_context_limit = 1;
            break;
        }
        int g_p = 0, l_p = 0;
        if (px_ensure_ready(m, st, &g_p, &l_p) != 0) return -1;
        stats.global_passes += g_p;
        stats.local_passes  += l_p;

        float logits[257];
        px_compute_logits_ready(m, st, logits);
        int cid = px_sample_class(logits, st->utf8_state, &params, &st->rng_state);
        if (n_gen == 0) t_first = tripi_mono_sec();

        if (cid == TRIPI_PIXEL_EOS_ID) {
            stats.stopped_by_eos = 1;
            break;
        }

        uint8_t b = (uint8_t)cid;
        st->raw[st->raw_len++] = b;
        int nxt = tripi_pixel_utf8_next_state(st->utf8_state, cid);
        st->utf8_state = (nxt >= 0) ? nxt : 0;

        if (out_bytes && (size_t)n_gen < out_cap) out_bytes[n_gen] = b;
        n_gen++;

        if (cb && cb(b, cb_user) != 0) break;
    }

    double t2 = tripi_mono_sec();
    stats.generated_bytes = n_gen;
    stats.decode_s = t2 - t_dec0;
    stats.ttft_ms = ((t_first > 0.0 ? t_first : t2) - t0) * 1000.0;
    if (out_stats) *out_stats = stats;
    return n_gen;
}

int tripi_pixel_step_batch(TriPiPixelModel *m, TriPiPixelState **states,
                           const TriPiPixelGenParams *params, int n_batch,
                           int *out_class_ids) {
    if (!m || !states || !out_class_ids || n_batch <= 0) return -1;
    for (int i = 0; i < n_batch; i++) {
        const TriPiPixelGenParams *p = params ? &params[i] : NULL;
        if (tripi_pixel_step(m, states[i], p, &out_class_ids[i]) != 0) return -1;
    }
    return 0;
}

int tripi_pixel_generate_batch(TriPiPixelModel *m, TriPiPixelState **states,
                               const uint8_t *const *prompts, const size_t *prompt_lens,
                               const TriPiPixelGenParams *params, int n_batch,
                               uint8_t **out_bytes, const size_t *out_caps,
                               TriPiPixelStats *out_stats) {
    if (!m || !states || !prompts || !prompt_lens || n_batch <= 0) return -1;
    for (int i = 0; i < n_batch; i++) {
        const TriPiPixelGenParams *p = params ? &params[i] : NULL;
        uint8_t *ob = out_bytes ? out_bytes[i] : NULL;
        size_t oc = out_caps ? out_caps[i] : 0;
        TriPiPixelStats *st_out = out_stats ? &out_stats[i] : NULL;
        if (tripi_pixel_generate(m, states[i], prompts[i], prompt_lens[i],
                                 p, ob, oc, NULL, NULL, st_out) < 0) {
            return -1;
        }
    }
    return 0;
}
