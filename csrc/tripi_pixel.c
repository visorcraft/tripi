/*
 * tripi_pixel.c - Native C11 + ARMv9.2 NEON backend for pixelLM-10M (Smarter10M).
 *
 * Implements:
 *   - Direct SafeTensors + config.json loading (directory or model.safetensors)
 *   - 24 virtual global KV layers (12 loops x 2 blocks) + 6 local KV layers (3 loops x 2 blocks)
 *   - Exact 6-byte patch / 3-byte pixel scheduling with conditional R -> G -> B channel heads
 *   - Exact 8-state RFC-3629 UTF-8 finite-state machine (EOS_ID = 256 valid only in state 0)
 *   - Load-time global AdaLN precomputation + per-patch batched M=3 local AdaLN
 *   - Local pos-0 attention skip & pos-1 2-element sigmoid attention
 *   - Persistent patch-level Cortex-A720 worker pool with clock-weighted row partitions
 *     and cache-line-separated atomic spin barriers
 *   - Strict PyTorch BF16 parity path & fast ARMv9.2 BFDOT/BFMMLA path
 */
#define _GNU_SOURCE

#include "tripi_pixel.h"
#include "tripi_arm_bfmmla.h"
#include "tripi_cpu_topo.h"
#include "tripi_json.h"
#include "tripi_safetensors.h"
#include "tripi_time.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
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
#define PX_MAX_THREADS  8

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

static inline void px_cpu_yield(void) {
#if defined(__aarch64__)
    __asm__ volatile("yield" ::: "memory");
#elif defined(__x86_64__)
    __asm__ volatile("pause" ::: "memory");
#endif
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

#include "tripi_pixel_q8.inc"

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

/* ---- Persistent Patch-Level Cortex-A720 Worker Pool ---- */

typedef void (*PxJobFn)(int tid, int n_active, void *arg);

typedef struct __attribute__((aligned(64))) {
    uint64_t done_seq;
    int      tid;
    int      cpu_id;
    long     freq_khz;
    pthread_t th;
    struct PxPool *pool;
} PxWorker;

typedef struct PxPool {
    int             n_threads; /* total threads including lead (tid 0) */
    int             n_workers; /* n_threads - 1 */
    int             shutdown;
    int             awake;     /* 1 = workers spin-wait, 0 = workers sleep on cond */

    uint64_t        job_seq __attribute__((aligned(64)));
    PxJobFn         job_fn;
    void           *job_arg;
    int             job_active;

    PxWorker        workers[PX_MAX_THREADS]; /* index 0 = lead info, 1..n_workers = threads */
    float           cum_weight[PX_MAX_THREADS + 1][PX_MAX_THREADS + 1]; /* [n_active][tid] */

    pthread_mutex_t mu;
    pthread_cond_t  cv;
    pthread_mutex_t use_mu;
#if defined(__linux__)
    cpu_set_t       saved_lead_set;
    int             has_saved_lead;
#endif
} PxPool;

static void *px_worker_main(void *arg) {
    PxWorker *w = (PxWorker *)arg;
    PxPool *p = w->pool;
    int tid = w->tid;

#if defined(__linux__)
    if (w->cpu_id >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(w->cpu_id, &set);
        (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
#endif

    uint64_t seen = 0;
    for (;;) {
        uint64_t cur = __atomic_load_n(&p->job_seq, __ATOMIC_ACQUIRE);
        if (cur != seen) {
            seen = cur;
            if (__atomic_load_n(&p->shutdown, __ATOMIC_ACQUIRE)) break;
            int n_act = p->job_active;
            if (tid < n_act && p->job_fn) {
                p->job_fn(tid, n_act, p->job_arg);
            }
            __atomic_store_n(&w->done_seq, seen, __ATOMIC_RELEASE);
            continue;
        }
        if (__atomic_load_n(&p->shutdown, __ATOMIC_ACQUIRE)) break;
        if (__atomic_load_n(&p->awake, __ATOMIC_ACQUIRE)) {
            px_cpu_yield();
            continue;
        }
        pthread_mutex_lock(&p->mu);
        while (!__atomic_load_n(&p->awake, __ATOMIC_ACQUIRE) &&
               !__atomic_load_n(&p->shutdown, __ATOMIC_ACQUIRE) &&
               __atomic_load_n(&p->job_seq, __ATOMIC_ACQUIRE) == seen) {
            pthread_cond_wait(&p->cv, &p->mu);
        }
        pthread_mutex_unlock(&p->mu);
    }
    return NULL;
}

static PxPool *px_pool_create(int req_threads) {
    const TriPiCpuTopo *topo = tripi_cpu_topo();
    int n_threads = req_threads;
    if (n_threads <= 0) {
        n_threads = (topo->valid && topo->n_big >= 8) ? 8 : 4;
    }
    if (n_threads > PX_MAX_THREADS) n_threads = PX_MAX_THREADS;
    if (n_threads < 1) n_threads = 1;

    PxPool *p = (PxPool *)px_alloc_aligned(sizeof(*p));
    if (!p) return NULL;
    p->n_threads = n_threads;
    p->n_workers = n_threads - 1;
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv, NULL);
    pthread_mutex_init(&p->use_mu, NULL);

    /* Assign big cores (fastest first) and read max frequencies for static clock-weighted splits */
    for (int i = 0; i < n_threads; i++) {
        p->workers[i].tid = i;
        p->workers[i].pool = p;
        p->workers[i].cpu_id = -1;
        p->workers[i].freq_khz = 2200000;
        if (topo->valid) {
            int cpu = (i == 0) ? topo->host : topo->workers[i - 1];
            p->workers[i].cpu_id = cpu;
            char fpath[96];
            snprintf(fpath, sizeof(fpath),
                     "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", cpu);
            long f = tripi_topo_read_long(fpath, 2200000);
            if (f > 0) p->workers[i].freq_khz = f;
        }
    }

    /* Precompute cumulative clock weights for every active thread count 1..n_threads */
    for (int na = 1; na <= n_threads; na++) {
        double sum = 0.0;
        for (int i = 0; i < na; i++) sum += (double)p->workers[i].freq_khz;
        double acc = 0.0;
        p->cum_weight[na][0] = 0.0f;
        for (int i = 0; i < na; i++) {
            acc += (double)p->workers[i].freq_khz;
            p->cum_weight[na][i + 1] = (float)(acc / sum);
        }
        p->cum_weight[na][na] = 1.0f;
    }

    for (int i = 1; i < n_threads; i++) {
        if (pthread_create(&p->workers[i].th, NULL, px_worker_main, &p->workers[i]) != 0) {
            p->n_threads = i;
            p->n_workers = i - 1;
            break;
        }
    }
    return p;
}

static void px_pool_destroy(PxPool *p) {
    if (!p) return;
    pthread_mutex_lock(&p->mu);
    __atomic_store_n(&p->shutdown, 1, __ATOMIC_RELEASE);
    __atomic_store_n(&p->awake, 1, __ATOMIC_RELEASE);
    __atomic_store_n(&p->job_seq, p->job_seq + 1u, __ATOMIC_RELEASE);
    pthread_cond_broadcast(&p->cv);
    pthread_mutex_unlock(&p->mu);
    for (int i = 1; i < p->n_threads; i++) {
        pthread_join(p->workers[i].th, NULL);
    }
    pthread_mutex_destroy(&p->use_mu);
    pthread_cond_destroy(&p->cv);
    pthread_mutex_destroy(&p->mu);
    free(p);
}

static void px_pool_enter(PxPool *p) {
    if (!p || p->n_threads <= 1) return;
    pthread_mutex_lock(&p->use_mu);
#if defined(__linux__)
    p->has_saved_lead = 0;
    if (p->workers[0].cpu_id >= 0) {
        if (pthread_getaffinity_np(pthread_self(), sizeof(p->saved_lead_set), &p->saved_lead_set) == 0) {
            p->has_saved_lead = 1;
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(p->workers[0].cpu_id, &set);
            (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
        }
    }
#endif
    pthread_mutex_lock(&p->mu);
    __atomic_store_n(&p->awake, 1, __ATOMIC_RELEASE);
    pthread_cond_broadcast(&p->cv);
    pthread_mutex_unlock(&p->mu);
}

static void px_pool_leave(PxPool *p) {
    if (!p || p->n_threads <= 1) return;
    __atomic_store_n(&p->awake, 0, __ATOMIC_RELEASE);
#if defined(__linux__)
    if (p->has_saved_lead) {
        (void)pthread_setaffinity_np(pthread_self(), sizeof(p->saved_lead_set), &p->saved_lead_set);
        p->has_saved_lead = 0;
    }
#endif
    pthread_mutex_unlock(&p->use_mu);
}

static inline void px_pool_dispatch(PxPool *p, PxJobFn fn, void *arg, int req_active) {
    int na = req_active;
    if (!p || p->n_threads <= 1 || na <= 1) {
        fn(0, 1, arg);
        return;
    }
    if (na > p->n_threads) na = p->n_threads;
    p->job_fn = fn;
    p->job_arg = arg;
    p->job_active = na;
    uint64_t next_seq = p->job_seq + 1u;
    __atomic_store_n(&p->job_seq, next_seq, __ATOMIC_RELEASE);

    /* Lead thread executes slice 0 immediately */
    fn(0, na, arg);

    /* Wait for active workers on their own cache lines (zero RMW contention) */
    for (int i = 1; i < na; i++) {
        while (__atomic_load_n(&p->workers[i].done_seq, __ATOMIC_ACQUIRE) < next_seq) {
            px_cpu_yield();
        }
    }
}

/* Compute clock-weighted aligned row partition [r0, r1) for worker tid of n_active */
static inline void px_row_partition(const PxPool *p, int tid, int n_active,
                                    int N, int align, int *r0, int *r1) {
    if (n_active <= 1) {
        *r0 = 0;
        *r1 = N;
        return;
    }
    int nb = N / align;
    int b0 = (int)(p->cum_weight[n_active][tid] * (float)nb + 0.5f);
    int b1 = (int)(p->cum_weight[n_active][tid + 1] * (float)nb + 0.5f);
    *r0 = (tid == 0) ? 0 : b0 * align;
    *r1 = (tid + 1 == n_active) ? N : b1 * align;
    if (*r0 > N) *r0 = N;
    if (*r1 > N) *r1 = N;
    if (*r1 < *r0) *r1 = *r0;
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

    /* Q8_0 packed weights (when quant_mode == TRIPI_PIXEL_QUANT_Q8_0) */
    PxQ8Mat         qkv_q8;
    PxQ8Mat         kv_only_q8; /* view into qkv_q8 rows [H .. 3*H) for pos-0 skip */
    PxQ8Mat         out_q8;
    PxQ8Mat         w12_q8;
    PxQ8Mat         w3_q8;
    PxQ8Mat         adaln_q8;
} PxBlock;

struct TriPiPixelModel {
    TriPiSafetensors *st;
    TriPiPixelInfo    info;
    int32_t           use_pld_default;
    PxPool           *pool;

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

    /* Q8_0 packed non-block weights */
    PxQ8Mat           global_to_local_q8;
    PxQ8Mat           ch_head_q8[3];

    /* Precomputed RoPE cos/sin */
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

    /* Virtual KV caches stored in BF16 */
    uint16_t *global_k;
    uint16_t *global_v;
    int32_t   g_kv_len;

    float    *pctx_cache;

    uint16_t *local_k;
    uint16_t *local_v;
    int32_t   l_patch;
    int32_t   l_kv_len;

    float    *local_mod;
    float     hp[2][PX_MAX_LD];

    TriPiPixelDebugTrace dbg;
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

/* ---- Core Math Primitives (BF16 Parity & Fast NEON Paths) ---- */

static inline void px_f32_to_bf16_vec(const float * restrict x, uint16_t * restrict dst, int K) {
#if defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
    int k = 0;
    for (; k + 8 <= K; k += 8) {
        bfloat16x4_t lo = vcvt_bf16_f32(vld1q_f32(x + k));
        bfloat16x4_t hi = vcvt_bf16_f32(vld1q_f32(x + k + 4));
        vst1q_bf16((bfloat16_t *)(dst + k), vcombine_bf16(lo, hi));
    }
    for (; k < K; k++) dst[k] = px_f32_to_bf16(x[k]);
#else
    for (int k = 0; k < K; k++) dst[k] = px_f32_to_bf16(x[k]);
#endif
}

/* Row-sliced BF16 matvec using pre-converted x_bf[K] */
static void px_bf16_matvec_rows(const uint16_t * restrict w, const float * restrict bias,
                                const uint16_t * restrict x_bf, float * restrict y,
                                int r0, int r1, int K, int strict_parity) {
#if defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
    if ((K & 7) == 0) {
        const bfloat16_t *xb = (const bfloat16_t *)x_bf;
        int n = r0;
        for (; n + 4 <= r1; n += 4) {
            const bfloat16_t *w0 = (const bfloat16_t *)(w + (size_t)(n + 0) * (size_t)K);
            const bfloat16_t *w1 = (const bfloat16_t *)(w + (size_t)(n + 1) * (size_t)K);
            const bfloat16_t *w2 = (const bfloat16_t *)(w + (size_t)(n + 2) * (size_t)K);
            const bfloat16_t *w3 = (const bfloat16_t *)(w + (size_t)(n + 3) * (size_t)K);
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
            for (int k = 0; k < K; k += 8) {
                bfloat16x8_t xv = vld1q_bf16(xb + k);
                a0 = vbfdotq_f32(a0, vld1q_bf16(w0 + k), xv);
                a1 = vbfdotq_f32(a1, vld1q_bf16(w1 + k), xv);
                a2 = vbfdotq_f32(a2, vld1q_bf16(w2 + k), xv);
                a3 = vbfdotq_f32(a3, vld1q_bf16(w3 + k), xv);
            }
            float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1);
            float s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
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
        for (; n < r1; n++) {
            const bfloat16_t *wn = (const bfloat16_t *)(w + (size_t)n * (size_t)K);
            float32x4_t a0 = vdupq_n_f32(0.0f);
            for (int k = 0; k < K; k += 8) {
                a0 = vbfdotq_f32(a0, vld1q_bf16(wn + k), vld1q_bf16(xb + k));
            }
            float s = vaddvq_f32(a0);
            if (bias) s += bias[n];
            if (strict_parity) s = px_bf16_round(s);
            y[n] = s;
        }
        return;
    }
#endif
    for (int n = r0; n < r1; n++) {
        const uint16_t *wn = w + (size_t)n * (size_t)K;
        float acc = 0.0f;
        for (int k = 0; k < K; k++) acc += px_bf16_to_f32(wn[k]) * px_bf16_to_f32(x_bf[k]);
        if (bias) acc += bias[n];
        if (strict_parity) acc = px_bf16_round(acc);
        y[n] = acc;
    }
}

static void px_bf16_matvec(const uint16_t *w, const float *bias,
                           const float *x, float *y, int N, int K,
                           int strict_parity) {
    uint16_t x_bf[2560] __attribute__((aligned(64)));
    px_f32_to_bf16_vec(x, x_bf, K);
    px_bf16_matvec_rows(w, bias, x_bf, y, 0, N, K, strict_parity);
}

/* Fused SwiGLU w12 slice: computes swiglu[i] = silu(w12_gate[i] . x) * (w12_val[i] . x)
 * for i in [r0, r1) where inter is the half-width. */
static void px_bf16_swiglu_w12_rows(const uint16_t * restrict w12,
                                    const uint16_t * restrict x_bf,
                                    float * restrict swiglu,
                                    int r0, int r1, int inter, int K, int strict_parity) {
    const uint16_t *wg = w12;
    const uint16_t *wv = w12 + (size_t)inter * (size_t)K;
#if defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
    if ((K & 7) == 0) {
        const bfloat16_t *xb = (const bfloat16_t *)x_bf;
        int i = r0;
        for (; i + 2 <= r1; i += 2) {
            const bfloat16_t *g0 = (const bfloat16_t *)(wg + (size_t)(i + 0) * (size_t)K);
            const bfloat16_t *g1 = (const bfloat16_t *)(wg + (size_t)(i + 1) * (size_t)K);
            const bfloat16_t *v0 = (const bfloat16_t *)(wv + (size_t)(i + 0) * (size_t)K);
            const bfloat16_t *v1 = (const bfloat16_t *)(wv + (size_t)(i + 1) * (size_t)K);
            float32x4_t ag0 = vdupq_n_f32(0.0f), ag1 = vdupq_n_f32(0.0f);
            float32x4_t av0 = vdupq_n_f32(0.0f), av1 = vdupq_n_f32(0.0f);
            for (int k = 0; k < K; k += 8) {
                bfloat16x8_t xv = vld1q_bf16(xb + k);
                ag0 = vbfdotq_f32(ag0, vld1q_bf16(g0 + k), xv);
                ag1 = vbfdotq_f32(ag1, vld1q_bf16(g1 + k), xv);
                av0 = vbfdotq_f32(av0, vld1q_bf16(v0 + k), xv);
                av1 = vbfdotq_f32(av1, vld1q_bf16(v1 + k), xv);
            }
            float sg0 = vaddvq_f32(ag0), sg1 = vaddvq_f32(ag1);
            float sv0 = vaddvq_f32(av0), sv1 = vaddvq_f32(av1);
            if (strict_parity) {
                sg0 = px_bf16_round(px_silu(px_bf16_round(sg0)));
                sg1 = px_bf16_round(px_silu(px_bf16_round(sg1)));
                swiglu[i + 0] = px_bf16_round(sg0 * px_bf16_round(sv0));
                swiglu[i + 1] = px_bf16_round(sg1 * px_bf16_round(sv1));
            } else {
                swiglu[i + 0] = px_silu(sg0) * sv0;
                swiglu[i + 1] = px_silu(sg1) * sv1;
            }
        }
        for (; i < r1; i++) {
            const bfloat16_t *g0 = (const bfloat16_t *)(wg + (size_t)i * (size_t)K);
            const bfloat16_t *v0 = (const bfloat16_t *)(wv + (size_t)i * (size_t)K);
            float32x4_t ag0 = vdupq_n_f32(0.0f), av0 = vdupq_n_f32(0.0f);
            for (int k = 0; k < K; k += 8) {
                bfloat16x8_t xv = vld1q_bf16(xb + k);
                ag0 = vbfdotq_f32(ag0, vld1q_bf16(g0 + k), xv);
                av0 = vbfdotq_f32(av0, vld1q_bf16(v0 + k), xv);
            }
            float sg0 = vaddvq_f32(ag0), sv0 = vaddvq_f32(av0);
            if (strict_parity) {
                swiglu[i] = px_bf16_round(px_bf16_round(px_silu(px_bf16_round(sg0))) * px_bf16_round(sv0));
            } else {
                swiglu[i] = px_silu(sg0) * sv0;
            }
        }
        return;
    }
#endif
    for (int i = r0; i < r1; i++) {
        const uint16_t *g0 = wg + (size_t)i * (size_t)K;
        const uint16_t *v0 = wv + (size_t)i * (size_t)K;
        float ag = 0.0f, av = 0.0f;
        for (int k = 0; k < K; k++) {
            float xv = px_bf16_to_f32(x_bf[k]);
            ag += px_bf16_to_f32(g0[k]) * xv;
            av += px_bf16_to_f32(v0[k]) * xv;
        }
        if (strict_parity) {
            swiglu[i] = px_bf16_round(px_bf16_round(px_silu(px_bf16_round(ag))) * px_bf16_round(av));
        } else {
            swiglu[i] = px_silu(ag) * av;
        }
    }
}

/* Batched BF16 GEMM Y[M, N] = X[M, K] @ W[N, K]^T + bias[N] using BFMMLA for M <= 8 */
static void px_bf16_gemm_smallm(const uint16_t *w, const float *bias,
                                const float *x, float *y, int M, int N, int K,
                                int strict_parity) {
#if defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
    if (!strict_parity && M >= 2 && M <= 8 && (K & 3) == 0 && K <= 1280) {
        int nk4 = K / 4;
        int mpairs = (M + 1) / 2;
        bfloat16_t x_pairs[4 * 320 * 8] __attribute__((aligned(64)));
        for (int p = 0; p < mpairs; p++) {
            int m0 = 2 * p;
            int m1 = (m0 + 1 < M) ? (m0 + 1) : m0;
            const float *r0 = x + (size_t)m0 * (size_t)K;
            const float *r1 = x + (size_t)m1 * (size_t)K;
            bfloat16_t *dst = x_pairs + (size_t)p * (size_t)nk4 * 8u;
            for (int g = 0; g < nk4; g++) {
                bfloat16x4_t v0 = vcvt_bf16_f32(vld1q_f32(r0 + g * 4));
                bfloat16x4_t v1 = vcvt_bf16_f32(vld1q_f32(r1 + g * 4));
                vst1q_bf16(dst + (size_t)g * 8u, vcombine_bf16(v0, v1));
            }
        }
        int n = 0;
        for (; n + 4 <= N; n += 4) {
            float o0[8] = {0}, o1[8] = {0}, o2[8] = {0}, o3[8] = {0};
            tripi_bfmmla_4rows_m8(
                (const bfloat16_t *)(w + (size_t)(n + 0) * (size_t)K),
                (const bfloat16_t *)(w + (size_t)(n + 1) * (size_t)K),
                (const bfloat16_t *)(w + (size_t)(n + 2) * (size_t)K),
                (const bfloat16_t *)(w + (size_t)(n + 3) * (size_t)K),
                x_pairs, nk4, mpairs, o0, o1, o2, o3);
            float b0 = bias ? bias[n + 0] : 0.0f;
            float b1 = bias ? bias[n + 1] : 0.0f;
            float b2 = bias ? bias[n + 2] : 0.0f;
            float b3 = bias ? bias[n + 3] : 0.0f;
            for (int m = 0; m < M; m++) {
                float *ym = y + (size_t)m * (size_t)N + n;
                ym[0] = o0[m] + b0; ym[1] = o1[m] + b1;
                ym[2] = o2[m] + b2; ym[3] = o3[m] + b3;
            }
        }
        for (; n < N; n++) {
            for (int m = 0; m < M; m++) {
                float s = 0.0f;
                const uint16_t *wn = w + (size_t)n * (size_t)K;
                const float *xm = x + (size_t)m * (size_t)K;
                for (int k = 0; k < K; k++) s += px_bf16_to_f32(wn[k]) * xm[k];
                if (bias) s += bias[n];
                y[(size_t)m * (size_t)N + n] = s;
            }
        }
        return;
    }
#endif
    for (int m = 0; m < M; m++) {
        px_bf16_matvec(w, bias, x + (size_t)m * (size_t)K,
                       y + (size_t)m * (size_t)N, N, K, strict_parity);
    }
}

static void px_rmsnorm(const float *x, const float * restrict w,
                       float *y, int dim, int strict_parity) {
    float ss = 0.0f;
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (!strict_parity && (dim & 3) == 0) {
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (int i = 0; i < dim; i += 4) {
            float32x4_t v = vld1q_f32(x + i);
            acc = vfmaq_f32(acc, v, v);
        }
        ss = vaddvq_f32(acc);
        float inv = 1.0f / sqrtf(ss / (float)dim + PX_RMS_EPS);
        float32x4_t vinv = vdupq_n_f32(inv);
        for (int i = 0; i < dim; i += 4) {
            float32x4_t v = vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i));
            vst1q_f32(y + i, v);
        }
        return;
    }
#endif
    for (int i = 0; i < dim; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)dim + PX_RMS_EPS);
    if (strict_parity) {
        for (int i = 0; i < dim; i++) {
            float xn = px_bf16_round(x[i] * inv);
            y[i] = px_bf16_round(xn * w[i]);
        }
    } else {
        for (int i = 0; i < dim; i++) y[i] = (x[i] * inv) * w[i];
    }
}

/* Fused RMSNorm + AdaLN modulation + BF16 conversion into x_bf */
static void px_rmsnorm_mod_bf16(const float * restrict x, const float * restrict w,
                                const float * restrict shift, const float * restrict scale,
                                uint16_t * restrict out_bf, int dim, int strict_parity) {
    float ss = 0.0f;
#if defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
    if (!strict_parity && (dim & 7) == 0) {
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (int i = 0; i < dim; i += 4) {
            float32x4_t v = vld1q_f32(x + i);
            acc = vfmaq_f32(acc, v, v);
        }
        ss = vaddvq_f32(acc);
        float32x4_t vinv = vdupq_n_f32(1.0f / sqrtf(ss / (float)dim + PX_RMS_EPS));
        float32x4_t vone = vdupq_n_f32(1.0f);
        for (int i = 0; i < dim; i += 8) {
            float32x4_t xn0 = vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i));
            float32x4_t xn1 = vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv), vld1q_f32(w + i + 4));
            float32x4_t y0 = vfmaq_f32(vld1q_f32(shift + i), xn0, vaddq_f32(vone, vld1q_f32(scale + i)));
            float32x4_t y1 = vfmaq_f32(vld1q_f32(shift + i + 4), xn1, vaddq_f32(vone, vld1q_f32(scale + i + 4)));
            vst1q_bf16((bfloat16_t *)(out_bf + i), vcombine_bf16(vcvt_bf16_f32(y0), vcvt_bf16_f32(y1)));
        }
        return;
    }
#endif
    for (int i = 0; i < dim; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)dim + PX_RMS_EPS);
    if (strict_parity) {
        for (int i = 0; i < dim; i++) {
            float xn = px_bf16_round(px_bf16_round(x[i] * inv) * w[i]);
            float sc = px_bf16_round(1.0f + scale[i]);
            float m = px_bf16_round(px_bf16_round(xn * sc) + shift[i]);
            out_bf[i] = px_f32_to_bf16(m);
        }
    } else {
        for (int i = 0; i < dim; i++) {
            float xn = (x[i] * inv) * w[i];
            out_bf[i] = px_f32_to_bf16(xn * (1.0f + scale[i]) + shift[i]);
        }
    }
}

static void px_rope_apply(float * restrict v, const float * restrict cos_p,
                          const float * restrict sin_p, int hd, int strict_parity) {
    int half = hd / 2;
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (!strict_parity && (half & 3) == 0) {
        for (int i = 0; i < half; i += 4) {
            float32x4_t x0 = vld1q_f32(v + i);
            float32x4_t x1 = vld1q_f32(v + i + half);
            float32x4_t c  = vld1q_f32(cos_p + i);
            float32x4_t s  = vld1q_f32(sin_p + i);
            vst1q_f32(v + i,        vfmsq_f32(vmulq_f32(x0, c), x1, s));
            vst1q_f32(v + i + half, vfmaq_f32(vmulq_f32(x1, c), x0, s));
        }
        return;
    }
#endif
    if (strict_parity) {
        for (int i = 0; i < half; i++) {
            float x0 = v[i], x1 = v[i + half];
            float c = cos_p[i], s = sin_p[i];
            v[i]        = px_bf16_round(px_bf16_round(x0 * c) + px_bf16_round((-x1) * s));
            v[i + half] = px_bf16_round(px_bf16_round(x1 * c) + px_bf16_round(x0 * s));
        }
    } else {
        for (int i = 0; i < half; i++) {
            float x0 = v[i], x1 = v[i + half];
            float c = cos_p[i], s = sin_p[i];
            v[i]        = x0 * c - x1 * s;
            v[i + half] = x1 * c + x0 * s;
        }
    }
}

static inline float px_dot_bf16_64(const uint16_t * restrict a, const uint16_t * restrict b) {
#if defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    const bfloat16_t *ab = (const bfloat16_t *)a;
    const bfloat16_t *bb = (const bfloat16_t *)b;
    for (int d = 0; d < 64; d += 16) {
        acc0 = vbfdotq_f32(acc0, vld1q_bf16(ab + d),     vld1q_bf16(bb + d));
        acc1 = vbfdotq_f32(acc1, vld1q_bf16(ab + d + 8), vld1q_bf16(bb + d + 8));
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
#else
    float s = 0.0f;
    for (int d = 0; d < 64; d++) s += px_bf16_to_f32(a[d]) * px_bf16_to_f32(b[d]);
    return s;
#endif
}

static inline void px_axpy_bf16_64(float * restrict y, float w, const uint16_t * restrict v) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t vw = vdupq_n_f32(w);
    for (int d = 0; d < 64; d += 8) {
        uint16x8_t vb = vld1q_u16(v + d);
        uint32x4_t lo = vshll_n_u16(vget_low_u16(vb), 16);
        uint32x4_t hi = vshll_n_u16(vget_high_u16(vb), 16);
        vst1q_f32(y + d,     vfmaq_f32(vld1q_f32(y + d),     vw, vreinterpretq_f32_u32(lo)));
        vst1q_f32(y + d + 4, vfmaq_f32(vld1q_f32(y + d + 4), vw, vreinterpretq_f32_u32(hi)));
    }
#else
    for (int d = 0; d < 64; d++) y[d] += w * px_bf16_to_f32(v[d]);
#endif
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
            cos_tbl[pos][i]             = c;
            cos_tbl[pos][i + PX_HD / 2] = c;
            sin_tbl[pos][i]             = s;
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

#if TRIPI_PIXEL_USE_LUTS
static int px_precompute_luts(TriPiPixelModel *m) {
    int gd = m->info.global_dim;
    int ld = m->info.local_dim;
    m->patch_lut = (uint16_t *)px_alloc_aligned((size_t)PX_BPP * 256u * (size_t)gd * sizeof(uint16_t));
    m->pixel_lut = (uint16_t *)px_alloc_aligned(3u * 256u * (size_t)ld * sizeof(uint16_t));
    if (!m->patch_lut || !m->pixel_lut) return -1;

    for (int slot = 0; slot < PX_BPP; slot++) {
        for (int b = 0; b < 256; b++) {
            const uint16_t *emb = m->byte_embed_w + (size_t)b * PX_BYTE_EMB;
            uint16_t *dst = m->patch_lut + ((size_t)slot * 256u + (size_t)b) * (size_t)gd;
            for (int r = 0; r < gd; r++) {
                const uint16_t *wrow = m->patch_proj_w + (size_t)r * (PX_BPP * PX_BYTE_EMB) +
                                       (size_t)slot * PX_BYTE_EMB;
                float acc = 0.0f;
                for (int k = 0; k < PX_BYTE_EMB; k++) acc += px_bf16_to_f32(wrow[k]) * px_bf16_to_f32(emb[k]);
                dst[r] = px_f32_to_bf16(acc);
            }
        }
    }
    for (int slot = 0; slot < 3; slot++) {
        for (int b = 0; b < 256; b++) {
            const uint16_t *emb = m->byte_embed_w + (size_t)b * PX_BYTE_EMB;
            uint16_t *dst = m->pixel_lut + ((size_t)slot * 256u + (size_t)b) * (size_t)ld;
            for (int r = 0; r < ld; r++) {
                const uint16_t *wrow = m->pixel_in_w + (size_t)r * (3 * PX_BYTE_EMB) +
                                       (size_t)slot * PX_BYTE_EMB;
                float acc = 0.0f;
                for (int k = 0; k < PX_BYTE_EMB; k++) acc += px_bf16_to_f32(wrow[k]) * px_bf16_to_f32(emb[k]);
                dst[r] = px_f32_to_bf16(acc);
            }
        }
    }
    return 0;
}
#endif

#if TRIPI_PIXEL_USE_CH_FUSION
static int px_precompute_ch_fusion(TriPiPixelModel *m) {
    int ld = m->info.local_dim;
    m->ch_fused_w = (uint16_t *)px_alloc_aligned(3u * 257u * (size_t)ld * sizeof(uint16_t));
    m->g_from_r   = (float *)px_alloc_aligned(256u * 257u * sizeof(float));
    m->b_from_r   = (float *)px_alloc_aligned(256u * 257u * sizeof(float));
    m->b_from_g   = (float *)px_alloc_aligned(256u * 257u * sizeof(float));
    if (!m->ch_fused_w || !m->g_from_r || !m->b_from_r || !m->b_from_g) return -1;

    for (int c = 0; c < 3; c++) {
        memcpy(m->ch_fused_w + (size_t)c * 257u * (size_t)ld,
               m->ch_head_w[c], 257u * (size_t)ld * sizeof(uint16_t));
    }
    for (int b = 0; b < 256; b++) {
        const uint16_t *er = m->cond_r_w + (size_t)b * (size_t)ld;
        const uint16_t *eg = m->cond_g_w + (size_t)b * (size_t)ld;
        px_bf16_matvec_rows(m->ch_head_w[1], NULL, er, m->g_from_r + (size_t)b * 257u, 0, 257, ld, 0);
        px_bf16_matvec_rows(m->ch_head_w[2], NULL, er, m->b_from_r + (size_t)b * 257u, 0, 257, ld, 0);
        px_bf16_matvec_rows(m->ch_head_w[2], NULL, eg, m->b_from_g + (size_t)b * 257u, 0, 257, ld, 0);
    }
    return 0;
}
#endif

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
    px_q8_free(&blk->qkv_q8);
    memset(&blk->kv_only_q8, 0, sizeof(blk->kv_only_q8));
    px_q8_free(&blk->out_q8);
    px_q8_free(&blk->w12_q8);
    px_q8_free(&blk->w3_q8);
    px_q8_free(&blk->adaln_q8);
    memset(blk, 0, sizeof(*blk));
}

static int px_pack_block_q8(PxBlock *blk, int H, int inter, int pack_adaln) {
    if (px_q8_pack_bf16(blk->qkv_w, 3 * H, H, 4, &blk->qkv_q8) != 0) return -1;
    /* View into rows [H .. 3*H) of qkv_q8 for pos-0 skip (H is multiple of 4) */
    blk->kv_only_q8.N     = 2 * H;
    blk->kv_only_q8.N_pad = 2 * H;
    blk->kv_only_q8.K     = blk->qkv_q8.K;
    blk->kv_only_q8.K_pad = blk->qkv_q8.K_pad;
    blk->kv_only_q8.ng    = blk->qkv_q8.ng;
    blk->kv_only_q8.wq    = blk->qkv_q8.wq + (size_t)H * (size_t)blk->qkv_q8.K_pad;
    blk->kv_only_q8.ws    = blk->qkv_q8.ws + (size_t)(H / 4) * (size_t)blk->qkv_q8.ng * 4u;

    if (px_q8_pack_bf16(blk->out_w, H, H, 4, &blk->out_q8) != 0) return -1;
    if (px_q8_pack_bf16(blk->w12_w, 2 * inter, H, 4, &blk->w12_q8) != 0) return -1;
    /* Global w3 has K=1232 (divisible by 16, NOT 32): px_q8_pack_bf16 zero-pads K_pad=1248! */
    if (px_q8_pack_bf16(blk->w3_w, H, inter, 4, &blk->w3_q8) != 0) return -1;
    if (pack_adaln) {
        if (px_q8_pack_bf16(blk->adaln_w, 6 * H, H, 4, &blk->adaln_q8) != 0) return -1;
    }
    return 0;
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
    m->info.strict_parity   = cfg.strict_parity ? 1 : 0;
    if (cfg.strict_parity || cfg.quant_mode == TRIPI_PIXEL_QUANT_BF16) {
        m->info.quant_mode = TRIPI_PIXEL_QUANT_BF16;
    } else {
        m->info.quant_mode = TRIPI_PIXEL_QUANT_Q8_0;
    }
    m->use_pld_default      = cfg.use_pld ? 1 : 0;
    m->g_inter              = (global_dim * 11) / 4;
    m->l_inter              = (local_dim * 11) / 4;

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

    if (m->info.quant_mode == TRIPI_PIXEL_QUANT_Q8_0) {
        for (int i = 0; i < global_layers; i++) {
            if (px_pack_block_q8(&m->g_blocks[i], global_dim, m->g_inter, 0) != 0) {
                px_set_err(err_buf, err_cap, "OOM packing global Q8_0 block %d", i);
                tripi_pixel_destroy(m);
                return NULL;
            }
        }
        for (int i = 0; i < local_layers; i++) {
            if (px_pack_block_q8(&m->l_blocks[i], local_dim, m->l_inter, 1) != 0) {
                px_set_err(err_buf, err_cap, "OOM packing local Q8_0 block %d", i);
                tripi_pixel_destroy(m);
                return NULL;
            }
        }
        if (px_q8_pack_bf16(m->global_to_local_w, local_dim, global_dim, 4,
                            &m->global_to_local_q8) != 0) {
            px_set_err(err_buf, err_cap, "OOM packing global_to_local Q8_0");
            tripi_pixel_destroy(m);
            return NULL;
        }
        /* Channel heads: 257 -> N_pad=264 (8-row aligned, padded rows zeroed & excluded from sampling) */
        for (int c = 0; c < 3; c++) {
            if (px_q8_pack_bf16(m->ch_head_w[c], 257, local_dim, 8, &m->ch_head_q8[c]) != 0) {
                px_set_err(err_buf, err_cap, "OOM packing channel_head %d Q8_0", c);
                tripi_pixel_destroy(m);
                return NULL;
            }
        }
    }

    m->pool = px_pool_create(cfg.n_threads);
    if (!m->pool) {
        px_set_err(err_buf, err_cap, "failed to create worker pool");
        tripi_pixel_destroy(m);
        return NULL;
    }
    m->info.n_threads = m->pool->n_threads;

    return m;
}

void tripi_pixel_destroy(TriPiPixelModel *m) {
    if (!m) return;
    px_pool_destroy(m->pool);
    for (int i = 0; i < PX_MAX_GLAYERS; i++) px_free_block(&m->g_blocks[i]);
    for (int i = 0; i < PX_MAX_LLAYERS; i++) px_free_block(&m->l_blocks[i]);
    px_q8_free(&m->global_to_local_q8);
    for (int c = 0; c < 3; c++) {
        free(m->ch_head_b_f32[c]);
        px_q8_free(&m->ch_head_q8[c]);
    }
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

/* ---- Parallel Job Contexts for Persistent Worker Pool ---- */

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

typedef struct {
    const PxPool   *pool;
    const uint16_t *w;
    const float    *bias;
    const uint16_t *x_bf;
    float          *y;
    int             N;
    int             K;
    int             strict;
} PxMatvecJob;

static void px_job_bf16_matvec(int tid, int na, void *arg) {
    PxMatvecJob *j = (PxMatvecJob *)arg;
    int r0, r1;
    px_row_partition(j->pool, tid, na, j->N, 4, &r0, &r1);
    px_bf16_matvec_rows(j->w, j->bias, j->x_bf, j->y, r0, r1, j->K, j->strict);
}

typedef struct {
    const PxPool   *pool;
    const uint16_t *w12;
    const uint16_t *x_bf;
    float          *swiglu;
    int             inter;
    int             K;
    int             strict;
} PxSwigluJob;

static void px_job_bf16_swiglu(int tid, int na, void *arg) {
    PxSwigluJob *j = (PxSwigluJob *)arg;
    int r0, r1;
    px_row_partition(j->pool, tid, na, j->inter, 4, &r0, &r1);
    px_bf16_swiglu_w12_rows(j->w12, j->x_bf, j->swiglu, r0, r1, j->inter, j->K, j->strict);
}

typedef struct {
    const PxPool  *pool;
    const PxQ8Mat *wm;
    const float   *bias;
    const int8_t  *xq;
    const float   *xs;
    float         *y;
} PxQ8MatvecJob;

static void px_job_q8_matvec(int tid, int na, void *arg) {
    PxQ8MatvecJob *j = (PxQ8MatvecJob *)arg;
    int r0, r1;
    px_row_partition(j->pool, tid, na, j->wm->N_pad, 4, &r0, &r1);
    px_q8_matvec_rows(j->wm, j->bias, j->xq, j->xs, j->y, r0, r1);
}

typedef struct {
    const PxPool  *pool;
    const PxQ8Mat *wm;
    const int8_t  *xq;
    const float   *xs;
    float         *swiglu;
    int            inter;
} PxQ8SwigluJob;

static void px_job_q8_swiglu(int tid, int na, void *arg) {
    PxQ8SwigluJob *j = (PxQ8SwigluJob *)arg;
    int r0, r1;
    px_row_partition(j->pool, tid, na, j->inter, 4, &r0, &r1);
    px_q8_swiglu_w12_rows(j->wm, j->xq, j->xs, j->swiglu, r0, r1, j->inter);
}

typedef struct {
    const PxPool  *pool;
    const PxQ8Mat *wm;
    const float   *bias;
    const int8_t  *x_pairs;
    const float   *xs_mat;
    float         *y_mat;
    int            M;
} PxQ8SmmlaJob;

static void px_job_q8_smmla(int tid, int na, void *arg) {
    PxQ8SmmlaJob *j = (PxQ8SmmlaJob *)arg;
    int r0, r1;
    px_row_partition(j->pool, tid, na, j->wm->N_pad, 4, &r0, &r1);
    px_q8_gemm_smmla_rows(j->wm, j->bias, j->x_pairs, j->xs_mat, j->y_mat, j->M, r0, r1);
}

typedef struct {
    const PxBlock  *blk;
    float          *q_all;
    float          *k_all;
    float          *v_all;
    float          *attn_out;
    const float    *cos_p;
    const float    *sin_p;
    uint16_t       *kv_k;
    uint16_t       *kv_v;
    int             NH;
    int             vdepth;
    int             pos;
    int             strict;
    int             is_local;
} PxAttnHeadsJob;

static void px_job_attn_heads(int tid, int na, void *arg) {
    PxAttnHeadsJob *j = (PxAttnHeadsJob *)arg;
    int seq_len = j->pos + 1;
    for (int h = tid; h < j->NH; h += na) {
        float *qh = j->q_all + h * PX_HD;
        float *kh = j->k_all + h * PX_HD;
        float *vh = j->v_all + h * PX_HD;
        float *yh = j->attn_out + h * PX_HD;

        uint16_t *k_dst = j->is_local ? px_lkv_ptr(j->kv_k, j->vdepth, h, j->pos)
                                      : px_gkv_ptr(j->kv_k, j->vdepth, h, j->pos);
        uint16_t *v_dst = j->is_local ? px_lkv_ptr(j->kv_v, j->vdepth, h, j->pos)
                                      : px_gkv_ptr(j->kv_v, j->vdepth, h, j->pos);

        /* Always compute rotated K and store K, V */
        px_rmsnorm(kh, j->blk->k_norm_f32, kh, PX_HD, j->strict);
        px_rope_apply(kh, j->cos_p, j->sin_p, PX_HD, j->strict);
        px_f32_to_bf16_vec(kh, k_dst, PX_HD);
        px_f32_to_bf16_vec(vh, v_dst, PX_HD);

        /* Pos-0 shortcut (valid for both global pos 0 and local pos 0!):
         * 1 visible value -> y = v0, skip Q norm/RoPE/scoring/softmax! */
        if (seq_len == 1) {
            if (j->strict) {
                for (int d = 0; d < PX_HD; d++) yh[d] = px_bf16_to_f32(v_dst[d]);
            } else {
                memcpy(yh, vh, PX_HD * sizeof(float));
            }
            continue;
        }

        px_rmsnorm(qh, j->blk->q_norm_f32, qh, PX_HD, j->strict);
        px_rope_apply(qh, j->cos_p, j->sin_p, PX_HD, j->strict);
        uint16_t q_bf[PX_HD] __attribute__((aligned(64)));
        px_f32_to_bf16_vec(qh, q_bf, PX_HD);

        /* Local pos-1 2-element sigmoid shortcut (fast mode) */
        if (j->is_local && seq_len == 2 && !j->strict) {
            const uint16_t *k0 = px_lkv_ptr(j->kv_k, j->vdepth, h, 0);
            const uint16_t *v0 = px_lkv_ptr(j->kv_v, j->vdepth, h, 0);
            float dot0 = px_dot_bf16_64(q_bf, k0);
            float dot1 = px_dot_bf16_64(q_bf, k_dst);
            float a = 1.0f / (1.0f + expf(-((dot0 - dot1) * PX_ATTN_SCALE)));
            float b = 1.0f - a;
            for (int d = 0; d < PX_HD; d++) {
                yh[d] = a * px_bf16_to_f32(v0[d]) + b * vh[d];
            }
            continue;
        }

        float scores[PX_MAX_PATCHES];
        float max_s = -1e30f;
        for (int t = 0; t < seq_len; t++) {
            const uint16_t *kt = j->is_local ? px_lkv_ptr(j->kv_k, j->vdepth, h, t)
                                             : px_gkv_ptr(j->kv_k, j->vdepth, h, t);
            float dot = px_dot_bf16_64(q_bf, kt);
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
        memset(yh, 0, PX_HD * sizeof(float));
        for (int t = 0; t < seq_len; t++) {
            float w = scores[t] * inv_e;
            if (j->strict) w = px_bf16_round(w);
            const uint16_t *vt = j->is_local ? px_lkv_ptr(j->kv_v, j->vdepth, h, t)
                                             : px_gkv_ptr(j->kv_v, j->vdepth, h, t);
            px_axpy_bf16_64(yh, w, vt);
        }
        if (j->strict) {
            for (int d = 0; d < PX_HD; d++) yh[d] = px_bf16_round(yh[d]);
        }
    }
}

/* ---- Single-Step Global & Local Forward ---- */

static void px_run_block_step(const TriPiPixelModel *m, const PxBlock *blk, const float *mod6,
                              float *x, int H, int NH, int inter,
                              const float *cos_p, const float *sin_p,
                              uint16_t *kv_k_base, uint16_t *kv_v_base,
                              int vdepth, int pos, int strict_parity, int is_local) {
    if (H <= 0 || inter <= 0) return;
    const float *s1  = mod6 + 0 * H;
    const float *sc1 = mod6 + 1 * H;
    const float *g1  = mod6 + 2 * H;
    const float *s2  = mod6 + 3 * H;
    const float *sc2 = mod6 + 4 * H;
    const float *g2  = mod6 + 5 * H;

    uint16_t mod_bf[PX_MAX_GD] __attribute__((aligned(64)));
    float    qkv[3 * PX_MAX_GD] __attribute__((aligned(64)));
    float    attn_out[PX_MAX_GD] __attribute__((aligned(64)));
    uint16_t attn_bf[PX_MAX_GD] __attribute__((aligned(64)));
    float    proj_out[PX_MAX_GD] __attribute__((aligned(64)));
    float    swiglu[PX_MAX_GINTER] __attribute__((aligned(64)));
    uint16_t swiglu_bf[PX_MAX_GINTER] __attribute__((aligned(64)));

    int n_act = is_local ? (m->pool->n_threads > 4 ? 4 : m->pool->n_threads) : m->pool->n_threads;

    /* 1. Fused RMSNorm + AdaLN modulation + BF16 conversion */
    px_rmsnorm_mod_bf16(x, blk->n1_f32, s1, sc1, mod_bf, H, strict_parity);

    /* 2. QKV projection (skip Q rows at pos == 0!) */
    if (pos == 0 && !strict_parity) {
        PxMatvecJob qkv_j = { m->pool, blk->qkv_w + (size_t)H * (size_t)H, NULL,
                              mod_bf, qkv + H, 2 * H, H, strict_parity };
        px_pool_dispatch(m->pool, px_job_bf16_matvec, &qkv_j, n_act);
    } else {
        PxMatvecJob qkv_j = { m->pool, blk->qkv_w, NULL, mod_bf, qkv, 3 * H, H, strict_parity };
        px_pool_dispatch(m->pool, px_job_bf16_matvec, &qkv_j, n_act);
    }

    /* 3. Per-head QK-norm + RoPE + KV write + causal attention */
    PxAttnHeadsJob ah_j = {
        blk, qkv, qkv + H, qkv + 2 * H, attn_out,
        cos_p, sin_p, kv_k_base, kv_v_base,
        NH, vdepth, pos, strict_parity, is_local
    };
    int attn_thr = (pos == 0) ? 1 : (n_act < NH ? n_act : NH);
    px_pool_dispatch(m->pool, px_job_attn_heads, &ah_j, attn_thr);

    /* 4. Output projection + gated residual (raw g1, NO sigmoid) */
    px_f32_to_bf16_vec(attn_out, attn_bf, H);
    PxMatvecJob out_j = { m->pool, blk->out_w, NULL, attn_bf, proj_out, H, H, strict_parity };
    px_pool_dispatch(m->pool, px_job_bf16_matvec, &out_j, n_act);
    if (strict_parity) {
        for (int i = 0; i < H; i++) {
            x[i] = px_bf16_round(x[i] + px_bf16_round(g1[i] * proj_out[i]));
        }
    } else {
        for (int i = 0; i < H; i++) x[i] += g1[i] * proj_out[i];
    }

    /* 5. Fused Pre-FFN RMSNorm + AdaLN modulation + BF16 conversion */
    px_rmsnorm_mod_bf16(x, blk->n2_f32, s2, sc2, mod_bf, H, strict_parity);

    /* 6. Fused SwiGLU w12 -> w3 + gated residual */
    PxSwigluJob sw_j = { m->pool, blk->w12_w, mod_bf, swiglu, inter, H, strict_parity };
    px_pool_dispatch(m->pool, px_job_bf16_swiglu, &sw_j, n_act);

    px_f32_to_bf16_vec(swiglu, swiglu_bf, inter);
    PxMatvecJob w3_j = { m->pool, blk->w3_w, NULL, swiglu_bf, proj_out, H, inter, strict_parity };
    px_pool_dispatch(m->pool, px_job_bf16_matvec, &w3_j, n_act);
    if (strict_parity) {
        for (int i = 0; i < H; i++) {
            x[i] = px_bf16_round(x[i] + px_bf16_round(g2[i] * proj_out[i]));
        }
    } else {
        for (int i = 0; i < H; i++) x[i] += g2[i] * proj_out[i];
    }
}

/* Single-step Q8_0 SDOT block execution */
static void px_run_block_step_q8(const TriPiPixelModel *m, const PxBlock *blk, const float *mod6,
                                 float *x, int H, int NH, int inter,
                                 const float *cos_p, const float *sin_p,
                                 uint16_t *kv_k_base, uint16_t *kv_v_base,
                                 int vdepth, int pos, int is_local) {
    const float *s1  = mod6 + 0 * H;
    const float *sc1 = mod6 + 1 * H;
    const float *g1  = mod6 + 2 * H;
    const float *s2  = mod6 + 3 * H;
    const float *sc2 = mod6 + 4 * H;
    const float *g2  = mod6 + 5 * H;

    int8_t xq[PX_MAX_GINTER + 32] __attribute__((aligned(64)));
    float  xs[(PX_MAX_GINTER + 32) / 32] __attribute__((aligned(64)));
    float  qkv[3 * PX_MAX_GD] __attribute__((aligned(64)));
    float  attn_out[PX_MAX_GD] __attribute__((aligned(64)));
    float  proj_out[PX_MAX_GD] __attribute__((aligned(64)));
    float  swiglu[PX_MAX_GINTER] __attribute__((aligned(64)));

    int n_act = is_local ? (m->pool->n_threads > 4 ? 4 : m->pool->n_threads) : m->pool->n_threads;

    /* 1. Fused RMSNorm + AdaLN + Q8_0 quant */
    px_rmsnorm_mod_q8_0(x, blk->n1_f32, s1, sc1, H, xq, xs);

    /* 2. QKV projection (skip Q rows at pos == 0!) */
    if (pos == 0) {
        PxQ8MatvecJob qkv_j = { m->pool, &blk->kv_only_q8, NULL, xq, xs, qkv + H };
        px_pool_dispatch(m->pool, px_job_q8_matvec, &qkv_j, n_act);
    } else {
        PxQ8MatvecJob qkv_j = { m->pool, &blk->qkv_q8, NULL, xq, xs, qkv };
        px_pool_dispatch(m->pool, px_job_q8_matvec, &qkv_j, n_act);
    }

    /* 3. Per-head QK-norm + RoPE + KV write + causal attention */
    PxAttnHeadsJob ah_j = {
        blk, qkv, qkv + H, qkv + 2 * H, attn_out,
        cos_p, sin_p, kv_k_base, kv_v_base,
        NH, vdepth, pos, 0, is_local
    };
    int attn_thr = (pos == 0) ? 1 : (n_act < NH ? n_act : NH);
    px_pool_dispatch(m->pool, px_job_attn_heads, &ah_j, attn_thr);

    /* 4. Output projection + residual */
    px_quant_x_q8_0(attn_out, H, blk->out_q8.K_pad, xq, xs);
    PxQ8MatvecJob out_j = { m->pool, &blk->out_q8, NULL, xq, xs, proj_out };
    px_pool_dispatch(m->pool, px_job_q8_matvec, &out_j, n_act);
    for (int i = 0; i < H; i++) x[i] += g1[i] * proj_out[i];

    /* 5. Fused Pre-FFN RMSNorm + AdaLN + Q8_0 quant */
    px_rmsnorm_mod_q8_0(x, blk->n2_f32, s2, sc2, H, xq, xs);

    /* 6. Fused SwiGLU w12 -> w3 (with K=1232 -> 1248 zero-padding!) + residual */
    PxQ8SwigluJob sw_j = { m->pool, &blk->w12_q8, xq, xs, swiglu, inter };
    px_pool_dispatch(m->pool, px_job_q8_swiglu, &sw_j, n_act);

    px_quant_x_q8_0(swiglu, inter, blk->w3_q8.K_pad, xq, xs);
    PxQ8MatvecJob w3_j = { m->pool, &blk->w3_q8, NULL, xq, xs, proj_out };
    px_pool_dispatch(m->pool, px_job_q8_matvec, &w3_j, n_act);
    for (int i = 0; i < H; i++) x[i] += g2[i] * proj_out[i];
}

/* Batched causal global forward for M patches p_start .. p_start + M - 1 (Q8_0 I8MM SMMLA). */
static void px_compute_global_patches_q8_batched(const TriPiPixelModel *m, TriPiPixelState *st,
                                                 int p_start, int M) {
    int gd = m->info.global_dim;
    int ld = m->info.local_dim;
    int NH = m->info.global_heads;
    int inter = m->g_inter;
    int n_act = m->pool->n_threads;

    /* Chunk M into tiles of <= 32 patches to bound stack/scratch memory while saturating SMMLA */
    int done = 0;
    while (done < M) {
        int cur_M = M - done;
        if (cur_M > 32) cur_M = 32;
        int p0 = p_start + done;

        float gx[32 * PX_MAX_GD] __attribute__((aligned(64)));
        int8_t xq[32 * (PX_MAX_GINTER + 32)] __attribute__((aligned(64)));
        float  xs[32 * ((PX_MAX_GINTER + 32) / 32)] __attribute__((aligned(64)));
        int8_t xp[16 * ((PX_MAX_GINTER + 32) / 32) * 64] __attribute__((aligned(64)));
        float  qkv[32 * 3 * PX_MAX_GD] __attribute__((aligned(64)));
        float  attn_out[32 * PX_MAX_GD] __attribute__((aligned(64)));
        float  proj_out[32 * PX_MAX_GD] __attribute__((aligned(64)));
        float  w12_out[32 * 2 * PX_MAX_GINTER] __attribute__((aligned(64)));

        /* Build patch inputs for p0 .. p0 + cur_M - 1 */
        for (int mi = 0; mi < cur_M; mi++) {
            int p_idx = p0 + mi;
            float *gxm = gx + (size_t)mi * (size_t)gd;
            if (p_idx == 0) {
                memcpy(gxm, m->bos_patch_f32, (size_t)gd * sizeof(float));
            } else {
                const uint8_t *prev_bytes = st->raw + (p_idx - 1) * PX_BPP;
                uint16_t emb_cat[PX_BPP * PX_BYTE_EMB] __attribute__((aligned(64)));
                for (int b = 0; b < PX_BPP; b++) {
                    memcpy(emb_cat + b * PX_BYTE_EMB,
                           m->byte_embed_w + (size_t)prev_bytes[b] * PX_BYTE_EMB,
                           PX_BYTE_EMB * sizeof(uint16_t));
                }
                px_bf16_matvec_rows(m->patch_proj_w, NULL, emb_cat, gxm, 0, gd,
                                    PX_BPP * PX_BYTE_EMB, 0);
            }
        }

        int gl = m->info.global_loops;
        int gb = m->info.global_layers;
        for (int loop = 0; loop < gl; loop++) {
            for (int blk_i = 0; blk_i < gb; blk_i++) {
                const PxBlock *blk = &m->g_blocks[blk_i];
                int vdepth = loop * gb + blk_i;
                const float *mod6 = m->global_mod + (size_t)vdepth * (size_t)(6 * gd);
                const float *s1 = mod6 + 0 * gd, *sc1 = mod6 + 1 * gd, *g1 = mod6 + 2 * gd;
                const float *s2 = mod6 + 3 * gd, *sc2 = mod6 + 4 * gd, *g2 = mod6 + 5 * gd;

                /* 1. Norm + AdaLN + Q8 quant for all cur_M rows */
                int ng_h = blk->qkv_q8.ng;
                for (int mi = 0; mi < cur_M; mi++) {
                    px_rmsnorm_mod_q8_0(gx + (size_t)mi * (size_t)gd, blk->n1_f32, s1, sc1, gd,
                                        xq + (size_t)mi * (size_t)blk->qkv_q8.K_pad,
                                        xs + (size_t)mi * (size_t)ng_h);
                }
                px_q8_pack_x_pairs(xq, cur_M, blk->qkv_q8.K_pad, xp);
                PxQ8SmmlaJob qkv_j = { m->pool, &blk->qkv_q8, NULL, xp, xs, qkv, cur_M };
                px_pool_dispatch(m->pool, px_job_q8_smmla, &qkv_j, n_act);

                /* 2. Causal per-patch attention (parallel over NH=7 heads per patch) */
                for (int mi = 0; mi < cur_M; mi++) {
                    int pos = p0 + mi;
                    float *qm = qkv + (size_t)mi * (size_t)(3 * gd);
                    PxAttnHeadsJob ah_j = {
                        blk, qm, qm + gd, qm + 2 * gd, attn_out + (size_t)mi * (size_t)gd,
                        m->g_rope_cos[pos], m->g_rope_sin[pos], st->global_k, st->global_v,
                        NH, vdepth, pos, 0, 0
                    };
                    px_pool_dispatch(m->pool, px_job_attn_heads, &ah_j, n_act < NH ? n_act : NH);
                }

                /* 3. Out projection + residual */
                for (int mi = 0; mi < cur_M; mi++) {
                    px_quant_x_q8_0(attn_out + (size_t)mi * (size_t)gd, gd, blk->out_q8.K_pad,
                                    xq + (size_t)mi * (size_t)blk->out_q8.K_pad,
                                    xs + (size_t)mi * (size_t)blk->out_q8.ng);
                }
                px_q8_pack_x_pairs(xq, cur_M, blk->out_q8.K_pad, xp);
                PxQ8SmmlaJob out_j = { m->pool, &blk->out_q8, NULL, xp, xs, proj_out, cur_M };
                px_pool_dispatch(m->pool, px_job_q8_smmla, &out_j, n_act);
                for (int mi = 0; mi < cur_M; mi++) {
                    float *gxm = gx + (size_t)mi * (size_t)gd;
                    const float *pm = proj_out + (size_t)mi * (size_t)gd;
                    for (int i = 0; i < gd; i++) gxm[i] += g1[i] * pm[i];
                }

                /* 4. Pre-FFN norm + AdaLN + Q8 quant + w12 SMMLA */
                for (int mi = 0; mi < cur_M; mi++) {
                    px_rmsnorm_mod_q8_0(gx + (size_t)mi * (size_t)gd, blk->n2_f32, s2, sc2, gd,
                                        xq + (size_t)mi * (size_t)blk->w12_q8.K_pad,
                                        xs + (size_t)mi * (size_t)blk->w12_q8.ng);
                }
                px_q8_pack_x_pairs(xq, cur_M, blk->w12_q8.K_pad, xp);
                PxQ8SmmlaJob w12_j = { m->pool, &blk->w12_q8, NULL, xp, xs, w12_out, cur_M };
                px_pool_dispatch(m->pool, px_job_q8_smmla, &w12_j, n_act);

                /* 5. SwiGLU + Q8 quant (padding K=1232 -> 1248) + w3 SMMLA + residual */
                int ng_w3 = blk->w3_q8.ng;
                for (int mi = 0; mi < cur_M; mi++) {
                    float *wm = w12_out + (size_t)mi * (size_t)(2 * inter);
                    float sw[PX_MAX_GINTER];
                    for (int i = 0; i < inter; i++) sw[i] = px_silu(wm[i]) * wm[inter + i];
                    px_quant_x_q8_0(sw, inter, blk->w3_q8.K_pad,
                                    xq + (size_t)mi * (size_t)blk->w3_q8.K_pad,
                                    xs + (size_t)mi * (size_t)ng_w3);
                }
                px_q8_pack_x_pairs(xq, cur_M, blk->w3_q8.K_pad, xp);
                PxQ8SmmlaJob w3_j = { m->pool, &blk->w3_q8, NULL, xp, xs, proj_out, cur_M };
                px_pool_dispatch(m->pool, px_job_q8_smmla, &w3_j, n_act);
                for (int mi = 0; mi < cur_M; mi++) {
                    float *gxm = gx + (size_t)mi * (size_t)gd;
                    const float *pm = proj_out + (size_t)mi * (size_t)gd;
                    for (int i = 0; i < gd; i++) gxm[i] += g2[i] * pm[i];
                }
            }
        }

        /* Final global_norm + global_to_local for all cur_M patches */
        float gh_last[PX_MAX_GD];
        for (int mi = 0; mi < cur_M; mi++) {
            float gh[PX_MAX_GD];
            px_rmsnorm(gx + (size_t)mi * (size_t)gd, m->global_norm_f32, gh, gd, 0);
            px_quant_x_q8_0(gh, gd, m->global_to_local_q8.K_pad,
                            xq + (size_t)mi * (size_t)m->global_to_local_q8.K_pad,
                            xs + (size_t)mi * (size_t)m->global_to_local_q8.ng);
            if (mi == cur_M - 1) memcpy(gh_last, gh, (size_t)gd * sizeof(float));
        }
        px_q8_pack_x_pairs(xq, cur_M, m->global_to_local_q8.K_pad, xp);
        PxQ8SmmlaJob g2l_j = {
            m->pool, &m->global_to_local_q8, m->global_to_local_b_f32,
            xp, xs, st->pctx_cache + (size_t)p0 * (size_t)ld, cur_M
        };
        px_pool_dispatch(m->pool, px_job_q8_smmla, &g2l_j, n_act < 4 ? n_act : 4);

        memcpy(st->dbg.last_global_h, gh_last, (size_t)gd * sizeof(float));
        memcpy(st->dbg.last_pctx, st->pctx_cache + (size_t)(p0 + cur_M - 1) * (size_t)ld,
               (size_t)ld * sizeof(float));
        st->dbg.valid = 1;
        st->g_kv_len = p0 + cur_M;
        done += cur_M;
    }
}

static void px_compute_global_patch(const TriPiPixelModel *m, TriPiPixelState *st, int p_idx) {
    int gd = m->info.global_dim;
    int ld = m->info.local_dim;
    int strict = m->info.strict_parity;
    float gx[PX_MAX_GD] __attribute__((aligned(64)));

    if (p_idx == 0) {
        memcpy(gx, m->bos_patch_f32, (size_t)gd * sizeof(float));
    } else {
        const uint8_t *prev_bytes = st->raw + (p_idx - 1) * PX_BPP;
        uint16_t emb_cat[PX_BPP * PX_BYTE_EMB] __attribute__((aligned(64)));
        for (int b = 0; b < PX_BPP; b++) {
            memcpy(emb_cat + b * PX_BYTE_EMB,
                   m->byte_embed_w + (size_t)prev_bytes[b] * PX_BYTE_EMB,
                   PX_BYTE_EMB * sizeof(uint16_t));
        }
        px_bf16_matvec_rows(m->patch_proj_w, NULL, emb_cat, gx, 0, gd,
                            PX_BPP * PX_BYTE_EMB, strict);
    }

    int gl = m->info.global_loops;
    int gb = m->info.global_layers;
    int use_q8 = (m->info.quant_mode == TRIPI_PIXEL_QUANT_Q8_0);
    for (int loop = 0; loop < gl; loop++) {
        for (int blk = 0; blk < gb; blk++) {
            int vdepth = loop * gb + blk;
            const float *mod6 = m->global_mod + (size_t)vdepth * (size_t)(6 * gd);
            if (use_q8) {
                px_run_block_step_q8(m, &m->g_blocks[blk], mod6, gx, gd, m->info.global_heads,
                                     m->g_inter, m->g_rope_cos[p_idx], m->g_rope_sin[p_idx],
                                     st->global_k, st->global_v, vdepth, p_idx, 0);
            } else {
                px_run_block_step(m, &m->g_blocks[blk], mod6, gx, gd, m->info.global_heads,
                                  m->g_inter, m->g_rope_cos[p_idx], m->g_rope_sin[p_idx],
                                  st->global_k, st->global_v, vdepth, p_idx, strict, 0);
            }
        }
    }

    float gh[PX_MAX_GD] __attribute__((aligned(64)));
    px_rmsnorm(gx, m->global_norm_f32, gh, gd, strict);
    float *pctx = st->pctx_cache + (size_t)p_idx * (size_t)ld;
    if (use_q8) {
        int8_t xq[PX_MAX_GD] __attribute__((aligned(64)));
        float  xs[PX_MAX_GD / 32] __attribute__((aligned(64)));
        px_quant_x_q8_0(gh, gd, m->global_to_local_q8.K_pad, xq, xs);
        px_q8_matvec_rows(&m->global_to_local_q8, m->global_to_local_b_f32, xq, xs, pctx, 0, ld);
    } else {
        px_bf16_matvec(m->global_to_local_w, m->global_to_local_b_f32, gh, pctx, ld, gd, strict);
    }

    memcpy(st->dbg.last_global_h, gh, (size_t)gd * sizeof(float));
    memcpy(st->dbg.last_pctx, pctx, (size_t)ld * sizeof(float));
    st->dbg.valid = 1;
    st->g_kv_len = p_idx + 1;
}

/* Per-patch batched M=3 local AdaLN computation */
static void px_prepare_local_patch(const TriPiPixelModel *m, TriPiPixelState *st, int p_idx) {
    if (st->l_patch == p_idx) return;
    int ld = m->info.local_dim;
    int ll = m->info.local_loops;
    int lb = m->info.local_layers;
    int strict = m->info.strict_parity;
    const float *pctx = st->pctx_cache + (size_t)p_idx * (size_t)ld;

    float lc_silu[PX_MAX_LLOOPS][PX_MAX_LD] __attribute__((aligned(64)));
    for (int loop = 0; loop < ll; loop++) {
        const float *llc = m->local_loop_cond_f32 + (size_t)loop * (size_t)ld;
        for (int i = 0; i < ld; i++) {
            float c = strict ? px_bf16_round(pctx[i] + llc[i]) : (pctx[i] + llc[i]);
            lc_silu[loop][i] = strict ? px_bf16_round(px_silu(c)) : px_silu(c);
        }
    }

    float tmp_mod[PX_MAX_LLOOPS][6 * PX_MAX_LD] __attribute__((aligned(64)));
    if (m->info.quant_mode == TRIPI_PIXEL_QUANT_Q8_0) {
        int8_t xq[PX_MAX_LLOOPS * PX_MAX_LD] __attribute__((aligned(64)));
        float  xs[PX_MAX_LLOOPS * (PX_MAX_LD / 32)] __attribute__((aligned(64)));
        int8_t xp[2 * (PX_MAX_LD / 32) * 64] __attribute__((aligned(64)));
        int ng = PX_MAX_LD / 32;
        for (int loop = 0; loop < ll; loop++) {
            px_quant_x_q8_0(lc_silu[loop], ld, ld, xq + (size_t)loop * (size_t)ld,
                            xs + (size_t)loop * (size_t)ng);
        }
        px_q8_pack_x_pairs(xq, ll, ld, xp);
        int ad_thr = (m->pool->n_threads > 4) ? 4 : m->pool->n_threads;
        for (int blk = 0; blk < lb; blk++) {
            PxQ8SmmlaJob j = { m->pool, &m->l_blocks[blk].adaln_q8,
                               m->l_blocks[blk].adaln_b_f32, xp, xs, &tmp_mod[0][0], ll };
            px_pool_dispatch(m->pool, px_job_q8_smmla, &j, ad_thr);
            for (int loop = 0; loop < ll; loop++) {
                float *dst = st->local_mod + ((size_t)loop * (size_t)lb + (size_t)blk) * (size_t)(6 * ld);
                memcpy(dst, tmp_mod[loop], (size_t)(6 * ld) * sizeof(float));
            }
        }
    } else {
        for (int blk = 0; blk < lb; blk++) {
            px_bf16_gemm_smallm(m->l_blocks[blk].adaln_w, m->l_blocks[blk].adaln_b_f32,
                                &lc_silu[0][0], &tmp_mod[0][0], ll, 6 * ld, ld, strict);
            for (int loop = 0; loop < ll; loop++) {
                float *dst = st->local_mod + ((size_t)loop * (size_t)lb + (size_t)blk) * (size_t)(6 * ld);
                memcpy(dst, tmp_mod[loop], (size_t)(6 * ld) * sizeof(float));
            }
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
    float lx[PX_MAX_LD] __attribute__((aligned(64)));

    if (l_idx == 0 && p_idx == 0) {
        memcpy(lx, m->bos_pixel_f32, (size_t)ld * sizeof(float));
    } else {
        const uint8_t *src_pix = (l_idx == 0) ? (st->raw + p_idx * PX_BPP - 3)
                                              : (st->raw + p_idx * PX_BPP);
        uint16_t emb3[3 * PX_BYTE_EMB] __attribute__((aligned(64)));
        for (int b = 0; b < 3; b++) {
            memcpy(emb3 + b * PX_BYTE_EMB,
                   m->byte_embed_w + (size_t)src_pix[b] * PX_BYTE_EMB,
                   PX_BYTE_EMB * sizeof(uint16_t));
        }
        px_bf16_matvec_rows(m->pixel_in_w, NULL, emb3, lx, 0, ld, 3 * PX_BYTE_EMB, strict);
    }

    if (strict) {
        for (int i = 0; i < ld; i++) lx[i] = px_bf16_round(lx[i] + pctx[i]);
    } else {
        for (int i = 0; i < ld; i++) lx[i] += pctx[i];
    }

    int ll = m->info.local_loops;
    int lb = m->info.local_layers;
    int use_q8 = (m->info.quant_mode == TRIPI_PIXEL_QUANT_Q8_0);
    for (int loop = 0; loop < ll; loop++) {
        for (int blk = 0; blk < lb; blk++) {
            int vdepth = loop * lb + blk;
            const float *mod6 = st->local_mod + (size_t)vdepth * (size_t)(6 * ld);
            if (use_q8) {
                px_run_block_step_q8(m, &m->l_blocks[blk], mod6, lx, ld, m->info.local_heads,
                                     m->l_inter, m->l_rope_cos[l_idx], m->l_rope_sin[l_idx],
                                     st->local_k, st->local_v, vdepth, l_idx, 1);
            } else {
                px_run_block_step(m, &m->l_blocks[blk], mod6, lx, ld, m->info.local_heads,
                                  m->l_inter, m->l_rope_cos[l_idx], m->l_rope_sin[l_idx],
                                  st->local_k, st->local_v, vdepth, l_idx, strict, 1);
            }
        }
    }

    px_rmsnorm(lx, m->local_norm_f32, st->hp[l_idx], ld, strict);
    memcpy(st->dbg.last_local_h, st->hp[l_idx], (size_t)ld * sizeof(float));
    st->dbg.valid = 1;
    st->l_kv_len = l_idx + 1;
}

static int px_ensure_ready(TriPiPixelModel *m, TriPiPixelState *st,
                           int *out_g_passes, int *out_l_passes) {
    if (st->raw_len >= m->info.max_bytes) return -1;
    int pi    = st->raw_len / 3;
    int p_idx = pi / m->info.patch_pixels;
    int l_idx = pi % m->info.patch_pixels;

    int missing_g = (p_idx + 1) - st->g_kv_len;
    if (missing_g >= 2 && m->info.quant_mode == TRIPI_PIXEL_QUANT_Q8_0) {
        px_compute_global_patches_q8_batched(m, st, st->g_kv_len, missing_g);
        if (out_g_passes) (*out_g_passes) += missing_g;
    } else {
        while (st->g_kv_len <= p_idx) {
            px_compute_global_patch(m, st, st->g_kv_len);
            if (out_g_passes) (*out_g_passes)++;
        }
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
    const float *vec = hp;
    float h_in[PX_MAX_LD] __attribute__((aligned(64)));

    if (ci == 1) {
        const uint16_t *cr = m->cond_r_w + (size_t)st->raw[st->raw_len - 1] * (size_t)ld;
        for (int i = 0; i < ld; i++) {
            float v = hp[i] + px_bf16_to_f32(cr[i]);
            h_in[i] = strict ? px_bf16_round(v) : v;
        }
        vec = h_in;
    } else if (ci == 2) {
        const uint16_t *cr = m->cond_r_w + (size_t)st->raw[st->raw_len - 2] * (size_t)ld;
        const uint16_t *cg = m->cond_g_w + (size_t)st->raw[st->raw_len - 1] * (size_t)ld;
        for (int i = 0; i < ld; i++) {
            float v = hp[i] + px_bf16_to_f32(cr[i]);
            if (strict) v = px_bf16_round(v);
            v += px_bf16_to_f32(cg[i]);
            h_in[i] = strict ? px_bf16_round(v) : v;
        }
        vec = h_in;
    }

    if (m->info.quant_mode == TRIPI_PIXEL_QUANT_Q8_0) {
        int8_t xq[PX_MAX_LD] __attribute__((aligned(64)));
        float  xs[PX_MAX_LD / 32] __attribute__((aligned(64)));
        px_quant_x_q8_0(vec, ld, m->ch_head_q8[ci].K_pad, xq, xs);
        px_q8_matvec_rows(&m->ch_head_q8[ci], m->ch_head_b_f32[ci], xq, xs,
                          out_logits, 0, m->ch_head_q8[ci].N_pad);
    } else {
        px_bf16_matvec(m->ch_head_w[ci], m->ch_head_b_f32[ci], vec, out_logits, 257, ld, strict);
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
    float temp  = params ? params->temperature : 0.0f;
    int   top_k = params ? params->top_k : 0;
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
        px_pool_enter(m->pool);
        int rc = px_ensure_ready(m, st, NULL, NULL);
        px_pool_leave(m->pool);
        return rc;
    }
    return 0;
}

int tripi_pixel_logits(TriPiPixelModel *m, TriPiPixelState *st, float out_logits[257]) {
    if (!out_logits) return -1;
    if (!m || !st) {
        memset(out_logits, 0, TRIPI_PIXEL_VOCAB_SIZE * sizeof(float));
        return -1;
    }
    px_pool_enter(m->pool);
    int rc = px_ensure_ready(m, st, NULL, NULL);
    if (rc == 0) rc = px_compute_logits_ready(m, st, out_logits);
    px_pool_leave(m->pool);
    if (rc != 0) {
        memset(out_logits, 0, TRIPI_PIXEL_VOCAB_SIZE * sizeof(float));
    }
    return rc;
}

void tripi_pixel_apply_utf8_mask_257(float logits[257], int utf8_state) {
    if (!logits) return;
    px_utf8_init_table();
    if (utf8_state < 0 || utf8_state >= 8) {
        for (int c = 0; c < TRIPI_PIXEL_VOCAB_SIZE; c++) logits[c] = -INFINITY;
        return;
    }
    for (int c = 0; c < TRIPI_PIXEL_VOCAB_SIZE; c++) {
        if (g_utf8_trans[utf8_state][c] < 0) {
            logits[c] = -INFINITY;
        }
    }
}

int tripi_pixel_extract_logits_257(TriPiPixelModel *m, TriPiPixelState *st,
                                   bool apply_utf8_mask,
                                   float out_logits[257],
                                   int *out_utf8_state_opt) {
    if (out_utf8_state_opt) *out_utf8_state_opt = 0;
    if (!out_logits) return -1;
    if (!m || !st) {
        memset(out_logits, 0, TRIPI_PIXEL_VOCAB_SIZE * sizeof(float));
        return -1;
    }
    int rc = tripi_pixel_logits(m, st, out_logits);
    if (rc != 0) return rc;
    int ustate = (int)st->utf8_state;
    if (out_utf8_state_opt) *out_utf8_state_opt = ustate;
    if (apply_utf8_mask) {
        tripi_pixel_apply_utf8_mask_257(out_logits, ustate);
    }
    return 0;
}

int tripi_pixel_sample_logits_257(const float logits[257], int utf8_state,
                                  const TriPiPixelGenParams *params,
                                  uint64_t *rng_state) {
    if (!logits || utf8_state < 0 || utf8_state >= 8) return TRIPI_PIXEL_EOS_ID;
    uint64_t local_rng = (params && params->seed != 0ULL) ? params->seed : 1ULL;
    uint64_t *rp = rng_state ? rng_state : &local_rng;
    return px_sample_class(logits, utf8_state, params, rp);
}

int tripi_pixel_advance_byte_257(TriPiPixelModel *m, TriPiPixelState *st,
                                 uint8_t byte_val,
                                 int *out_len_opt, int *out_utf8_state_opt) {
    int rc = tripi_pixel_accept_byte(m, st, byte_val);
    if (rc == 0) {
        if (out_len_opt)        *out_len_opt        = (int)st->raw_len;
        if (out_utf8_state_opt) *out_utf8_state_opt = (int)st->utf8_state;
    }
    return rc;
}

int tripi_pixel_state_query_257(const TriPiPixelState *st,
                                int *out_len_opt, int *out_utf8_state_opt) {
    if (!st) return -1;
    if (out_len_opt)        *out_len_opt        = (int)st->raw_len;
    if (out_utf8_state_opt) *out_utf8_state_opt = (int)st->utf8_state;
    return 0;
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
    px_pool_enter(m->pool);
    int rc = px_ensure_ready(m, st, NULL, NULL);
    float logits[257];
    if (rc == 0) px_compute_logits_ready(m, st, logits);
    px_pool_leave(m->pool);
    if (rc != 0) return -1;

    int cid = px_sample_class(logits, st->utf8_state, params, &st->rng_state);
    *out_class_id = cid;
    if (cid >= 0 && cid < 256) {
        st->raw[st->raw_len++] = (uint8_t)cid;
        int nxt = tripi_pixel_utf8_next_state(st->utf8_state, cid);
        st->utf8_state = (nxt >= 0) ? nxt : 0;
    }
    return 0;
}

#include "tripi_pixel_batch.inc"

/* Exact KV rollback when speculative verification stops or corrects a byte at changed_pos.
 * Global KV entry at patch (changed_pos / 6) depends ONLY on patch (changed_pos / 6 - 1),
 * so global KV entries 0 .. (changed_pos / 6) remain valid while patches > (changed_pos / 6)
 * are discarded. */
static void px_rollback_after_mismatch(TriPiPixelState *st, int new_len,
                                       int new_utf8_state, int changed_pos) {
    st->raw_len = new_len;
    st->utf8_state = new_utf8_state;
    int ch_p = changed_pos / PX_BPP;
    int ch_l = (changed_pos % PX_BPP) / 3;
    if (st->g_kv_len > ch_p + 1) st->g_kv_len = ch_p + 1;
    if (st->l_patch > ch_p) {
        st->l_patch = -1;
        st->l_kv_len = 0;
    } else if (st->l_patch == ch_p && ch_l == 0 && st->l_kv_len > 1) {
        /* Byte changed in pixel 0 of patch ch_p -> pixel 0 KV still valid, pixel 1 invalid */
        st->l_kv_len = 1;
    }
}

/* Speculative verification (caller holds px_pool_enter):
 * 1. Runs all candidate global patches in one causal I8MM SMMLA batch.
 * 2. Evaluates teacher-forced local pixels + conditional channel logits + UTF-8 FSM.
 * 3. Rolls back speculative KV suffix on first mismatch, preserving global KV at patch p. */
static int px_verify_locked(TriPiPixelModel *m, TriPiPixelState *st,
                            const uint8_t *draft, size_t draft_len,
                            const TriPiPixelGenParams *params,
                            uint8_t *out_accepted, size_t *out_n_accepted,
                            int *out_eos, int *out_g_passes, int *out_l_passes) {
    *out_n_accepted = 0;
    *out_eos = 0;
    if (st->raw_len >= m->info.max_bytes) {
        *out_eos = 1;
        return 0;
    }

    int base_len = st->raw_len;
    int cur_utf8 = st->utf8_state;
    size_t max_rem = (size_t)(m->info.max_bytes - base_len);
    if (draft_len > max_rem) draft_len = max_rem;

    /* Tentatively place draft bytes into st->raw for batched causal global verification */
    if (draft_len > 0 && draft) {
        memcpy(st->raw + base_len, draft, draft_len);
        int max_pos = base_len + (int)draft_len;
        if (max_pos >= m->info.max_bytes) max_pos = m->info.max_bytes - 1;
        int max_p = max_pos / PX_BPP;
        if (st->g_kv_len <= max_p) {
            int missing = (max_p + 1) - st->g_kv_len;
            if (missing >= 2 && m->info.quant_mode == TRIPI_PIXEL_QUANT_Q8_0) {
                px_compute_global_patches_q8_batched(m, st, st->g_kv_len, missing);
                if (out_g_passes) (*out_g_passes) += missing;
            } else {
                while (st->g_kv_len <= max_p) {
                    px_compute_global_patch(m, st, st->g_kv_len);
                    if (out_g_passes) (*out_g_passes)++;
                }
            }
        }
    }

    size_t n_acc = 0;
    for (size_t i = 0; i <= draft_len; i++) {
        int cur_len = base_len + (int)i;
        if (cur_len >= m->info.max_bytes) break;
        st->raw_len = cur_len;
        st->utf8_state = cur_utf8;

        int p_idx = cur_len / PX_BPP;
        int l_idx = (cur_len % PX_BPP) / 3;
        if (st->l_patch != p_idx) {
            px_prepare_local_patch(m, st, p_idx);
        }
        while (st->l_kv_len <= l_idx) {
            px_compute_local_pixel(m, st, p_idx, st->l_kv_len);
            if (out_l_passes) (*out_l_passes)++;
        }

        float logits[257];
        px_compute_logits_ready(m, st, logits);
        int cid = px_sample_class(logits, cur_utf8, params, &st->rng_state);
        if (cid == TRIPI_PIXEL_EOS_ID) {
            *out_eos = 1;
            px_rollback_after_mismatch(st, cur_len, cur_utf8, cur_len);
            break;
        }

        uint8_t b = (uint8_t)cid;
        out_accepted[n_acc++] = b;
        int nxt = tripi_pixel_utf8_next_state(cur_utf8, cid);
        int next_utf8 = (nxt >= 0) ? nxt : 0;

        if (i < draft_len && b != draft[i]) {
            st->raw[cur_len] = b;
            px_rollback_after_mismatch(st, cur_len + 1, next_utf8, cur_len);
            break;
        }
        st->raw[cur_len] = b;
        st->raw_len = cur_len + 1;
        cur_utf8 = next_utf8;
        st->utf8_state = cur_utf8;
    }

    *out_n_accepted = n_acc;
    return 0;
}

int tripi_pixel_verify(TriPiPixelModel *m, TriPiPixelState *st,
                       const uint8_t *draft, size_t draft_len,
                       const TriPiPixelGenParams *params,
                       uint8_t *out_accepted, size_t *out_n_accepted, int *out_eos) {
    if (!m || !st || !out_accepted || !out_n_accepted || !out_eos) return -1;
    px_pool_enter(m->pool);
    int rc = px_verify_locked(m, st, draft, draft_len, params,
                              out_accepted, out_n_accepted, out_eos, NULL, NULL);
    px_pool_leave(m->pool);
    return rc;
}

/* Rolling byte n-gram lookup over raw[0..len-1], drafting 12..48 bytes to a patch boundary. */
static size_t px_pld_draft(const uint8_t *raw, int len, int max_draft,
                           uint8_t *out_draft, int cap) {
    if (len < 6 || max_draft < 6 || cap < 6) return 0;
    if (max_draft > cap) max_draft = cap;
    if (max_draft > 48) max_draft = 48;

    /* Prefer complete patch boundary target in 12..48 bytes */
    int target = max_draft;
    int rem_to_patch = PX_BPP - ((len + target) % PX_BPP);
    if (rem_to_patch < PX_BPP && target + rem_to_patch <= cap && target + rem_to_patch <= 48) {
        target += rem_to_patch;
    }

    int max_n = (len >= 12) ? 8 : 6;
    for (int n = max_n; n >= 6; n--) {
        const uint8_t *needle = raw + (len - n);
        /* Search backwards for most recent exact n-gram match */
        for (int pos = len - n - 1; pos >= 0; pos--) {
            if (raw[pos] == needle[0] && memcmp(raw + pos, needle, (size_t)n) == 0) {
                int src_start = pos + n;
                int avail = len - src_start;
                if (avail <= 0) continue;
                int dlen = target;
                /* Repeat cyclic match if prompt is periodic, else take available bytes */
                for (int k = 0; k < dlen; k++) {
                    out_draft[k] = raw[src_start + (k % avail)];
                }
                return (size_t)dlen;
            }
        }
    }
    return 0;
}

int tripi_pixel_generate(TriPiPixelModel *m, TriPiPixelState *st,
                         const uint8_t *prompt, size_t prompt_len,
                         const TriPiPixelGenParams *params_in,
                         uint8_t *out_bytes, size_t out_cap,
                         TriPiPixelByteCb cb, void *cb_user,
                         TriPiPixelStats *out_stats) {
    if (!m || !st) return -1;
    if (prompt_len > 0 && !prompt) return -1;
    if (prompt_len > (size_t)m->info.max_bytes) return -1;

    TriPiPixelGenParams params;
    if (params_in) params = *params_in;
    else tripi_pixel_gen_params_default(&params);

    if (params.max_new_bytes < 0) params.max_new_bytes = 0;
    if (params.seed != 0) st->rng_state = params.seed;

    TriPiPixelStats stats;
    memset(&stats, 0, sizeof(stats));
    stats.prompt_bytes = (int32_t)prompt_len;

    int want_pld = (params.use_pld > 0) || (params.use_pld < 0 && m->use_pld_default);
    if (params.temperature > 0.0f) want_pld = 0; /* greedy PLD */
    int pld_draft_sz = (params.pld_draft_bytes > 0) ? params.pld_draft_bytes : 24;
    if (pld_draft_sz < 12) pld_draft_sz = 12;
    if (pld_draft_sz > 48) pld_draft_sz = 48;
    int pld_cooldown = 0;
    int pld_consec_miss = 0;

    px_pool_enter(m->pool);

    double t0 = tripi_mono_sec();
    tripi_pixel_state_reset(st);
    if (prompt_len > 0) {
        memcpy(st->raw, prompt, prompt_len);
        st->raw_len = (int32_t)prompt_len;
        st->utf8_state = tripi_pixel_utf8_state_after_bytes(0, prompt, prompt_len);
    }
    if (st->raw_len < m->info.max_bytes) {
        if (px_ensure_ready(m, st, &stats.global_passes, &stats.local_passes) != 0) {
            px_pool_leave(m->pool);
            return -1;
        }
    }
    double t1 = tripi_mono_sec();
    stats.prefill_s = t1 - t0;

    int n_gen = 0;
    double t_first = 0.0;
    double t_dec0 = t1;

    while (n_gen < params.max_new_bytes) {
        if (st->raw_len >= m->info.max_bytes) {
            stats.hit_context_limit = 1;
            break;
        }

        if (want_pld && pld_cooldown == 0) {
            int rem_gen = params.max_new_bytes - n_gen;
            int rem_ctx = m->info.max_bytes - st->raw_len;
            int lim = (rem_gen < rem_ctx) ? rem_gen : rem_ctx;
            if (lim >= 12) {
                int want_d = (pld_draft_sz < lim - 1) ? pld_draft_sz : (lim - 1);
                uint8_t draft[48];
                size_t dlen = px_pld_draft(st->raw, st->raw_len, want_d, draft, (int)sizeof(draft));
                if (dlen >= 6) {
                    uint8_t acc[52];
                    size_t n_acc = 0;
                    int eos = 0;
                    if (px_verify_locked(m, st, draft, dlen, &params, acc, &n_acc, &eos,
                                         &stats.global_passes, &stats.local_passes) != 0) {
                        px_pool_leave(m->pool);
                        return -1;
                    }
                    if (n_gen == 0) t_first = tripi_mono_sec();
                    stats.pld_steps++;
                    stats.pld_drafted += (int32_t)dlen;
                    /* Accepted draft bytes (excluding the 1 correction/bonus byte if mismatch) */
                    size_t matched = (n_acc > 0) ? (n_acc - 1) : 0;
                    stats.pld_accepted += (int32_t)matched;

                    int stop_early = 0;
                    for (size_t k = 0; k < n_acc && n_gen < params.max_new_bytes; k++) {
                        if (out_bytes && (size_t)n_gen < out_cap) out_bytes[n_gen] = acc[k];
                        n_gen++;
                        if (cb && cb(acc[k], cb_user) != 0) { stop_early = 1; break; }
                    }
                    if (eos) {
                        stats.stopped_by_eos = 1;
                        break;
                    }
                    if (stop_early) break;

                    /* Adaptive disable when acceptance fails to cover verification cost */
                    if (matched < 4) {
                        pld_consec_miss++;
                        if (pld_consec_miss >= 2) {
                            pld_cooldown = 64;
                            pld_consec_miss = 0;
                        }
                    } else {
                        pld_consec_miss = 0;
                    }
                    continue;
                }
            }
        }
        if (pld_cooldown > 0) pld_cooldown--;

        int g_p = 0, l_p = 0;
        if (px_ensure_ready(m, st, &g_p, &l_p) != 0) {
            px_pool_leave(m->pool);
            return -1;
        }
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

    px_pool_leave(m->pool);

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
    if (n_batch >= 2 && m->info.quant_mode == TRIPI_PIXEL_QUANT_Q8_0) {
        px_pool_enter(m->pool);
        int rc = px_step_batch_q8_locked(m, states, params, n_batch, out_class_ids);
        px_pool_leave(m->pool);
        return rc;
    }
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
    if (n_batch == 1 || m->info.quant_mode != TRIPI_PIXEL_QUANT_Q8_0) {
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

    int *done = (int *)calloc((size_t)n_batch, sizeof(int));
    int *gen_cnt = (int *)calloc((size_t)n_batch, sizeof(int));
    int *max_new = (int *)calloc((size_t)n_batch, sizeof(int));
    TriPiPixelState **act_sts = (TriPiPixelState **)calloc((size_t)n_batch, sizeof(*act_sts));
    TriPiPixelGenParams *act_gp = (TriPiPixelGenParams *)calloc((size_t)n_batch, sizeof(*act_gp));
    int *act_map = (int *)calloc((size_t)n_batch, sizeof(int));
    int *act_cids = (int *)calloc((size_t)n_batch, sizeof(int));
    if (!done || !gen_cnt || !max_new || !act_sts || !act_gp || !act_map || !act_cids) {
        free(done); free(gen_cnt); free(max_new); free(act_sts); free(act_gp); free(act_map); free(act_cids);
        return -1;
    }

    double t0 = tripi_mono_sec();
    px_pool_enter(m->pool);

    /* Reset & prefill raw prompt bytes for all streams */
    for (int i = 0; i < n_batch; i++) {
        if (prompt_lens[i] > (size_t)m->info.max_bytes) {
            px_pool_leave(m->pool);
            free(done); free(gen_cnt); free(max_new); free(act_sts); free(act_gp); free(act_map); free(act_cids);
            return -1;
        }
        tripi_pixel_state_reset(states[i]);
        if (prompt_lens[i] > 0) {
            memcpy(states[i]->raw, prompts[i], prompt_lens[i]);
            states[i]->raw_len = (int32_t)prompt_lens[i];
            states[i]->utf8_state = tripi_pixel_utf8_state_after_bytes(0, prompts[i], prompt_lens[i]);
        }
        TriPiPixelGenParams gp;
        if (params) gp = params[i];
        else tripi_pixel_gen_params_default(&gp);
        if (gp.seed != 0) states[i]->rng_state = gp.seed;
        max_new[i] = (gp.max_new_bytes > 0) ? gp.max_new_bytes : 0;
        if (max_new[i] == 0 || states[i]->raw_len >= m->info.max_bytes) done[i] = 1;
        if (out_stats) {
            memset(&out_stats[i], 0, sizeof(out_stats[i]));
            out_stats[i].prompt_bytes = (int32_t)prompt_lens[i];
        }
    }

    /* Stage-grouped continuous decode loop */
    for (;;) {
        int n_act = 0;
        for (int i = 0; i < n_batch; i++) {
            if (done[i]) continue;
            if (gen_cnt[i] >= max_new[i] || states[i]->raw_len >= m->info.max_bytes) {
                done[i] = 1;
                if (out_stats && states[i]->raw_len >= m->info.max_bytes) {
                    out_stats[i].hit_context_limit = 1;
                }
                continue;
            }
            act_sts[n_act] = states[i];
            if (params) act_gp[n_act] = params[i];
            else tripi_pixel_gen_params_default(&act_gp[n_act]);
            act_map[n_act] = i;
            n_act++;
        }
        if (n_act == 0) break;

        if (px_step_batch_q8_locked(m, act_sts, act_gp, n_act, act_cids) != 0) {
            px_pool_leave(m->pool);
            free(done); free(gen_cnt); free(max_new); free(act_sts); free(act_gp); free(act_map); free(act_cids);
            return -1;
        }
        for (int a = 0; a < n_act; a++) {
            int i = act_map[a];
            int cid = act_cids[a];
            if (cid == TRIPI_PIXEL_EOS_ID) {
                done[i] = 1;
                if (out_stats) out_stats[i].stopped_by_eos = 1;
            } else {
                if (out_bytes && out_bytes[i] && out_caps && (size_t)gen_cnt[i] < out_caps[i]) {
                    out_bytes[i][gen_cnt[i]] = (uint8_t)cid;
                }
                gen_cnt[i]++;
            }
        }
    }

    px_pool_leave(m->pool);
    double t1 = tripi_mono_sec();
    if (out_stats) {
        for (int i = 0; i < n_batch; i++) {
            out_stats[i].generated_bytes = gen_cnt[i];
            out_stats[i].decode_s = t1 - t0;
        }
    }

    free(done); free(gen_cnt); free(max_new); free(act_sts); free(act_gp); free(act_map); free(act_cids);
    return 0;
}
