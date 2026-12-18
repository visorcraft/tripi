/*
 * tripi_engine_c.c - Unified Pure-C Inference Engine for TriPi (Zero Python!).
 */
#define _GNU_SOURCE
#include "tripi_engine_c.h"
#include "tripi_paths.h"
#include "tripi_dense27b.h"
#include "tripi_drafter.h"
#include "tripi_flung.h"
#include "tripi_gemma4.h"
#include "tripi_hash.h"
#include "tripi_pack_cache.h"
#include "tripi_npu.h"
#include "tripi_v2.h"
#include "tripi_cix.h"
#include "tripi_json.h"
#include "tripi_stop_match.h"

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

void tripi_proc_mem_mib(double *out_rss_mib, double *out_hwm_mib) {
    double rss = 0.0, hwm = 0.0;
    FILE *fp = fopen("/proc/self/status", "r");
    if (fp) {
        char line[256];
        while (fgets(line, sizeof(line), fp)) {
            unsigned long kb = 0;
            if (strncmp(line, "VmRSS:", 6) == 0 && sscanf(line + 6, "%lu", &kb) == 1) {
                rss = (double)kb / 1024.0;
            } else if (strncmp(line, "VmHWM:", 6) == 0 && sscanf(line + 6, "%lu", &kb) == 1) {
                hwm = (double)kb / 1024.0;
            }
        }
        fclose(fp);
    }
    if (out_rss_mib) *out_rss_mib = rss;
    if (out_hwm_mib) *out_hwm_mib = hwm;
}

static uint64_t read_mem_available_bytes(void) {
    FILE *fp = fopen("/proc/meminfo", "r");
    if (!fp) return 0;
    char line[256];
    uint64_t avail = 0;
    while (fgets(line, sizeof(line), fp)) {
        unsigned long kb = 0;
        if (strncmp(line, "MemAvailable:", 13) == 0 && sscanf(line + 13, "%lu", &kb) == 1) {
            avail = (uint64_t)kb * 1024ULL;
            break;
        }
    }
    fclose(fp);
    return avail;
}

/* Dynamic ownership list for allocated weight/norm/packed buffers */
typedef struct {
    void **ptrs;
    size_t len;
    size_t cap;
} KeepList;

static void keep_add(KeepList *kl, void *p) {
    if (!p) return;
    if (kl->len >= kl->cap) {
        size_t ncap = kl->cap ? kl->cap * 2 : 128;
        void **np = (void **)realloc(kl->ptrs, ncap * sizeof(void *));
        if (!np) return;
        kl->ptrs = np;
        kl->cap = ncap;
    }
    kl->ptrs[kl->len++] = p;
}

static void keep_free_all(KeepList *kl) {
    for (size_t i = 0; i < kl->len; i++) free(kl->ptrs[i]);
    free(kl->ptrs);
    kl->ptrs = NULL;
    kl->len = kl->cap = 0;
}

static const char *keep_strdup(KeepList *kl, const char *s) {
    if (!s || !s[0]) return NULL;
    char *copy = strdup(s);
    if (!copy) return NULL;
    keep_add(kl, copy);
    return copy;
}

/* Process-level ownership guard for global backend family singletons (D, M, Q4, GO, G4, FLUNG) */
static pthread_mutex_t g_family_owner_mu = PTHREAD_MUTEX_INITIALIZER;
static bool            g_family_active[6] = { false, false, false, false, false, false };

static bool family_claim(TriPiModelFamily fam) {
    if ((int)fam < 0 || (int)fam >= 6) return false;
    pthread_mutex_lock(&g_family_owner_mu);
    bool ok = !g_family_active[fam];
    if (ok) g_family_active[fam] = true;
    pthread_mutex_unlock(&g_family_owner_mu);
    return ok;
}

static void family_release(TriPiModelFamily fam) {
    if ((int)fam < 0 || (int)fam >= 6) return;
    pthread_mutex_lock(&g_family_owner_mu);
    g_family_active[fam] = false;
    pthread_mutex_unlock(&g_family_owner_mu);
}

static void *aligned64_alloc(size_t nbytes) {
    void *p = NULL;
    size_t sz = ((nbytes + 63u) / 64u) * 64u;
    if (sz == 0) sz = 64;
    if (posix_memalign(&p, 64, sz) != 0) return NULL;
    return p;
}

/* Optional Mali-G720 GPU LM-Head handle loaded dynamically from libtripi_cix.so */
typedef int  (*cix_init_pool_fn)(int, const int *);
typedef void (*cix_shutdown_fn)(void);
typedef int  (*cix_head_init_fn)(const char *, int, uint32_t, uint32_t,
                                 const int8_t *, const uint16_t *,
                                 uint32_t, uint32_t, const int8_t *, const uint16_t *,
                                 const TriPiHeadSplit[13]);
typedef int  (*cix_head_init_q4_fn)(const char *, int, uint32_t, uint32_t,
                                    const uint8_t *, const uint16_t *, const uint16_t *,
                                    uint32_t, uint32_t, const uint8_t *, const uint16_t *, const uint16_t *,
                                    const TriPiHeadSplit[13]);
typedef void (*cix_head_launch_fn)(const float *, const float *, float, int);
typedef void (*cix_head_wait_fn)(int, float *, int32_t *, float *, int32_t *, double *, double *);

typedef struct {
    void               *dl;
    cix_init_pool_fn    init_pool;
    cix_shutdown_fn     shutdown;
    cix_head_init_fn    head_init;
    cix_head_init_q4_fn head_init_q4;
    cix_head_launch_fn  head_launch;
    cix_head_wait_fn    head_wait;
    int32_t             gpu_row_off;
    int32_t             gpu_N;
    int32_t             cpu_r0;
    int32_t             cpu_r1;
    int32_t             K;
    int32_t             V;
    bool                active;
} GpuHeadState;

struct TriPiEngine {
    TriPiEngineConfig  cfg;
    TriPiEngineInfo    info;
    TriPiGguf         *gguf;
    TriPiGguf         *eagle3_gguf;
    TriPiGguf         *mtp_gguf;
    TriPiTokenizer    *tok;
    TriPiPld          *pld;
    TriPiStreamStore  *stream_store;
    TriPiStreamStore  *ple_store;
    int               *stream_fds;
    int                n_stream_fds;
    KeepList           keep;
    GpuHeadState       gpu_head;
    TriPiNpuMoe       *npu_runner; /* Direct-C /dev/aipu Zhouyi V3 NPU runner */
    bool               npu_owned;
    TriPiDense27BRunner *dense27b_runner;
    bool               dense27b_lazy_pending;
    bool               dense27b_lazy_failed;
    char               dense27b_dir[1024];
    TriPiGemma4Runner *gemma4_runner;
    char               gemma4_dir[1024];
    bool               gemma4_logits_ready;
    TriPiFlung        *flung;
    TriPiZayaHeads    *zaya_heads;
    char               zaya_heads_path[1024];
    float             *gpu_head_rot_buf; /* [16 * H] single-application Hadamard GPU head scratch */
    int32_t           *npu_top_ids;
    float             *npu_top_wts;
    int                dma_lat_fd;

    /* Persistent per-family model specs and scratch buffers */
    TriPiDenseSpec     dense_spec;
    TriPiMoeSpec       moe_spec;
    TriPiQ4Spec        q4_spec;
    TriPiGptOssSpec    go_spec;
    TriPiEagle3Spec    e3_spec;

    float             *out_norm_ref; /* borrowed from keep */
    float              eps;
    int32_t            HC;
    int32_t            leading_dense;
    int32_t            model_nl;
    int32_t            n_expert_layers;
    int32_t           *layer_to_wbuf; /* [model_nl], -1 for dense layers */
    int32_t           *wbuf_to_layer; /* [n_expert_layers] */
    bool               hdmd_output;
    bool               mtp_has_own_head;
    int32_t            last_error;
    bool               owns_family_slot;
    TriPiModelFamily   owned_family;

    /* Per-request hardware telemetry accumulators */
    uint64_t           run_npu_fallbacks;
    uint64_t           run_gpu_head_dispatches;
    double             run_npu_exposed_wait_s;
    double             est_active_bytes_per_tok;
    double             drafter_bytes_per_pass;
    double             moe_exp_bytes_per_e;
    double             moe_exp_weights_per_e;
    uint64_t           gemma4_wbuf_bytes;

    /* Resolved planner state, model fingerprint, persistent pack cache & lazy NPU admission */
    char               model_fp[65];
    TriPiPackCache    *cpu_pack_cache;
    TriPiDrafter      *drafter;
    TriPiSoloSpecAdapter *solospec;
    TriPiResolvedPlan  plan;
    bool               npu_lazy_pending;
    bool               npu_lazy_failed;
    uint64_t           npu_needed_wbuf_bytes;
    uint64_t           npu_needed_dma_bytes;

    /* Reusable warm-path scratch buffers (zero steady-state heap allocations) */
    float             *h_buf;        /* [H] */
    float             *x_raw_buf;    /* [H] */
    float             *h_nextn_buf;  /* [HC * H] */
    float             *logits_buf;   /* [vocab] */
    int32_t           *gen_out_buf;
    int                gen_out_cap;
    double            *gen_itl_buf;
    int                gen_itl_cap;
    double            *gen_pass_ms_buf;
    double            *gen_pass_toks_buf;
    int                gen_pass_cap;
    float             *spec_h0;      /* [HC * H] */
    float             *spec_h1;      /* [HC * H] */
    float             *spec_h2;      /* [HC * H] */
    float             *spec_h3;      /* [H] */
    float             *spec_hall;    /* [17 * H] */
};

void tripi_engine_config_default(TriPiEngineConfig *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_threads         = 0;  /* 0 = planner auto (6 tiny dense, 8 MoE) */
    cfg->tmax              = 4096;
    cfg->kv_type           = -1; /* -1 = planner auto (Q8_0 on 30B/35B MoE, F16 otherwise) */
    cfg->pack_attn         = -1;
    cfg->pack_experts      = -1;
    cfg->load_mtp          = 1;
    cfg->cache_gib         = 16.0;
    cfg->staging_mib       = 128;
    cfg->io_queue_depth    = 32;
    cfg->quarantine_pct    = 10;
    cfg->npu_policy        = TRIPI_POLICY_AUTO;
    cfg->gpu_head_policy   = TRIPI_POLICY_OFF;
    cfg->bounded_kv_policy = TRIPI_POLICY_OFF;
    cfg->eager_npu         = 0;
}

void tripi_gen_params_default(TriPiGenParams *p) {
    memset(p, 0, sizeof(*p));
    p->max_new        = 128;
    p->temperature    = 0.0f;
    p->top_k          = 40;
    p->top_p          = 0.95f;
    p->repeat_penalty = 1.0f;
    p->seed           = 42ULL;
    p->mtp_k          = 3;
    p->pld_k          = 6;
    p->pld_min_n      = 3;
    p->eagle3_k       = 4;
    p->draft_vocab    = 65536;
    p->mtp_policy       = TRIPI_POLICY_OFF; /* Library default OFF; CLI/server opt into TRIPI_POLICY_AUTO */
    p->pld_policy       = TRIPI_POLICY_OFF;
    p->eagle3_policy    = TRIPI_POLICY_OFF;
    p->zaya_sf_policy   = TRIPI_POLICY_OFF; /* ZAYA1.5 16E top-1 MoE: AR+GPU head is 3.6x faster than M=24 SF; opt-in via --draft-heads */
    p->flung_stable_stop = -1;
}

bool tripi_engine_mtp_enabled(const TriPiEngine *eng, const TriPiGenParams *gp) {
    if (!eng || !gp || !eng->info.has_mtp) return false;
    if (eng->info.family != TRIPI_FAMILY_QWEN4 &&
        eng->info.family != TRIPI_FAMILY_MOE) return false;
    if (gp->temperature > 1e-6f || gp->repeat_penalty > 1.0001f || gp->max_new <= 1) return false;
    if (gp->mtp_policy == TRIPI_POLICY_ON) return true;
    if (gp->mtp_policy == TRIPI_POLICY_OFF) return gp->use_mtp;
    if (gp->mtp_policy == TRIPI_POLICY_AUTO) {
        return (eng->mtp_gguf == NULL && !eng->info.has_stream);
    }
    return false;
}

/* ============================================================================
 * Helpers for packing, stream store creation, and Mali-G720 GPU LM head
 * ============================================================================ */
typedef struct {
    int            gtype;
    const uint8_t *src;
    const int8_t  *post_signs;
    int            N;
    int            K;
    int            ne;
    size_t         in_stride;
    uint8_t       *out_buf;
    size_t         out_stride;
    int32_t        out_fmt;
    const uint8_t **dst_ptr;
    int32_t       *dst_fmt;
    uint64_t      *dst_stride;
} PackJob;

typedef struct {
    PackJob        *jobs;
    int             n_jobs;
    int             cap;
    int             next;
    pthread_mutex_t mu;
} PackBatch;

static void pack_batch_init(PackBatch *pb) {
    memset(pb, 0, sizeof(*pb));
    pthread_mutex_init(&pb->mu, NULL);
}

static void pack_tq1_0_to_pq2_0(const uint8_t *src, int N, int K, const int8_t *post_signs, uint8_t *dst) {
    static const uint8_t pow3[5] = { 1, 3, 9, 27, 81 };
    const int nb256 = K / 256;
    const size_t in_rb  = (size_t)nb256 * 54u;
    const size_t out_rb = (size_t)(K / 128) * 34u;
    int8_t tr[256];
    for (int r = 0; r < N; r++) {
        const uint8_t *rr = src + (size_t)r * in_rb;
        uint8_t *dr = dst + (size_t)r * out_rb;
        for (int b = 0; b < nb256; b++) {
            const uint8_t *blk = rr + (size_t)b * 54u;
            const uint8_t *qs  = blk;
            const uint8_t *qh  = blk + 48;
            for (int i = 0; i < 160; i++) {
                uint8_t q = (uint8_t)(qs[i & 31] * pow3[i >> 5]);
                tr[i] = (int8_t)((int)(((uint32_t)q * 3u) >> 8) - 1);
            }
            for (int s = 0; s < 80; s++) {
                uint8_t q = (uint8_t)(qs[32 + (s & 15)] * pow3[s >> 4]);
                tr[160 + s] = (int8_t)((int)(((uint32_t)q * 3u) >> 8) - 1);
            }
            for (int s = 0; s < 16; s++) {
                uint8_t q = (uint8_t)(qh[s & 3] * pow3[s >> 2]);
                tr[240 + s] = (int8_t)((int)(((uint32_t)q * 3u) >> 8) - 1);
            }
            if (post_signs) {
                const int8_t *ps = post_signs + (size_t)b * 256u;
                for (int i = 0; i < 256; i++) tr[i] = (int8_t)(tr[i] * ps[i]);
            }
            for (int half = 0; half < 2; half++) {
                uint8_t *ob = dr + (size_t)(2 * b + half) * 34u;
                ob[0] = blk[52];
                ob[1] = blk[53];
                const int8_t *th = tr + half * 128;
                uint8_t *oqs = ob + 2;
                for (int j = 0; j < 32; j++) {
                    uint8_t q0 = (uint8_t)(th[4 * j + 0] + 1);
                    uint8_t q1 = (uint8_t)(th[4 * j + 1] + 1);
                    uint8_t q2 = (uint8_t)(th[4 * j + 2] + 1);
                    uint8_t q3 = (uint8_t)(th[4 * j + 3] + 1);
                    oqs[j] = (uint8_t)(q0 | (q1 << 2) | (q2 << 4) | (q3 << 6));
                }
            }
        }
    }
}

static size_t pack_mat_calc_bytes(int gtype, int N, int K, int32_t *out_fmt) {
    if (gtype == 34 && (K % 256) == 0) { *out_fmt = 142; return (size_t)N * (size_t)(K / 128) * 34u; }
    if ((N & 3) != 0 || (K & 63) != 0) return 0;
    if (gtype == 11 && (K % 256) == 0) { *out_fmt = TRIPI_FMT_Q3K_FAST;  return (size_t)(N / 4) * (size_t)(K / 256) * 464u; }
    if (gtype == 29 && (K % 256) == 0) { *out_fmt = TRIPI_FMT_IQ1M_FAST; return (size_t)(N / 4) * (size_t)(K / 256) * 304u; }
    if (gtype == 12 && (K % 256) == 0) { *out_fmt = TRIPI_FMT_Q4_G32;    return (size_t)(N / 4) * (size_t)(K / 64) * 160u; }
    if ((gtype == 13 || gtype == 14 || gtype == 20 || gtype == 23) && (K % 256) == 0) {
        *out_fmt = TRIPI_FMT_Q8_I8MM4; return (size_t)(N / 4) * (size_t)(K / 64) * 272u;
    }
    if (gtype == 8) { *out_fmt = TRIPI_FMT_Q8_I8MM4; return (size_t)(N / 4) * (size_t)(K / 64) * 272u; }
    return 0;
}

static void pack_one_slice(int gtype, const uint8_t *src, const int8_t *post_signs, int N, int K, uint8_t *dst) {
    if (gtype == 34)      pack_tq1_0_to_pq2_0(src, N, K, post_signs, dst);
    else if (gtype == 11) tripi_v2_pack_q3k_to_q3kfast(src, N, K, dst);
    else if (gtype == 29) tripi_v2_pack_iq1m_to_iq1mfast(src, N, K, dst);
    else if (gtype == 12) tripi_v2_pack_q4k_to_q4g32(src, N, K, dst);
    else if (gtype == 13) tripi_v2_pack_q5k_to_q8i8mm4(src, N, K, dst);
    else if (gtype == 14) tripi_v2_pack_q6k_to_q8i8mm4(src, N, K, dst);
    else if (gtype == 8)  tripi_v2_pack_q8_0_to_q8i8mm4(src, N, K, dst);
    else                  tripi_v2_pack_ggml_to_q8i8mm4(src, gtype, N, K, dst);
}

static void pack_batch_add_ex(PackBatch *pb, int gtype, const uint8_t *src, const int8_t *post_signs,
                              int N, int K, int ne, size_t in_stride, const uint8_t **dst_ptr,
                              int32_t *dst_fmt, uint64_t *dst_stride) {
    int32_t fmt = 0;
    size_t out_s = pack_mat_calc_bytes(gtype, N, K, &fmt);
    if (!out_s || !src) return;
    if (pb->n_jobs == pb->cap) {
        pb->cap = pb->cap ? pb->cap * 2 : 128;
        pb->jobs = (PackJob *)realloc(pb->jobs, (size_t)pb->cap * sizeof(PackJob));
    }
    PackJob *j = &pb->jobs[pb->n_jobs++];
    j->gtype      = gtype;
    j->src        = src;
    j->post_signs = post_signs;
    j->N          = N;
    j->K          = K;
    j->ne         = (ne > 1) ? ne : 1;
    j->in_stride  = in_stride;
    j->out_stride = out_s;
    j->out_fmt    = fmt;
    j->out_buf    = NULL; /* Allocated lazily only on persistent pack cache miss */
    j->dst_ptr    = dst_ptr;
    j->dst_fmt    = dst_fmt;
    j->dst_stride = dst_stride;
}

static void pack_batch_add(PackBatch *pb, int gtype, const uint8_t *src, int N, int K,
                           int ne, size_t in_stride, const uint8_t **dst_ptr, int32_t *dst_fmt,
                           uint64_t *dst_stride) {
    pack_batch_add_ex(pb, gtype, src, NULL, N, K, ne, in_stride, dst_ptr, dst_fmt, dst_stride);
}

static void pack_batch_abort(PackBatch *pb) {
    if (!pb) return;
    for (int i = 0; i < pb->n_jobs; i++) free(pb->jobs[i].out_buf);
    pthread_mutex_destroy(&pb->mu);
    free(pb->jobs);
    memset(pb, 0, sizeof(*pb));
}

static void *pack_batch_worker(void *arg) {
    PackBatch *pb = (PackBatch *)arg;
    for (;;) {
        pthread_mutex_lock(&pb->mu);
        int idx = pb->next++;
        pthread_mutex_unlock(&pb->mu);
        if (idx >= pb->n_jobs) return NULL;
        PackJob *j = &pb->jobs[idx];
        if (!j->out_buf) continue;
        for (int e = 0; e < j->ne; e++) {
            pack_one_slice(j->gtype, j->src + (size_t)e * j->in_stride, j->post_signs, j->N, j->K,
                           j->out_buf + (size_t)e * j->out_stride);
        }
    }
}

static void pack_batch_run_and_free(PackBatch *pb, KeepList *kl, int n_threads,
                                    const char *model_fp, TriPiPackCache **out_cache,
                                    TriPiLoadTimers *lt) {
    if (pb->n_jobs > 0) {
        TriPiPackItemDesc *descs = (TriPiPackItemDesc *)calloc((size_t)pb->n_jobs, sizeof(TriPiPackItemDesc));
        if (descs) {
            for (int i = 0; i < pb->n_jobs; i++) {
                PackJob *j = &pb->jobs[i];
                descs[i].key_hash   = tripi_pack_item_hash(i, j->gtype + (j->post_signs ? 1000 : 0), j->N, j->K, j->ne, j->out_fmt);
                descs[i].out_fmt    = j->out_fmt;
                descs[i].data_bytes = (uint64_t)j->ne * (uint64_t)j->out_stride;
            }
        }
        double t_pco0 = now_sec();
        TriPiPackCache *pc = (descs && model_fp && model_fp[0] && out_cache)
                           ? tripi_pack_cache_open(model_fp, "cpu_v1", descs, (uint32_t)pb->n_jobs)
                           : NULL;
        double pco_ms = (now_sec() - t_pco0) * 1e3;
        if (lt) lt->pack_cache_open_ms += pco_ms;
        if (pc) {
            if (lt) {
                lt->madvise_ms += tripi_pack_cache_madvise_ms(pc);
                lt->pack_cache_hit = true;
            }
            for (int i = 0; i < pb->n_jobs; i++) {
                PackJob *j = &pb->jobs[i];
                const uint8_t *p = tripi_pack_cache_ptr(pc, (uint32_t)i);
                if (j->dst_ptr)    *j->dst_ptr    = p;
                if (j->dst_fmt)    *j->dst_fmt    = j->out_fmt;
                if (j->dst_stride) *j->dst_stride = (uint64_t)j->out_stride;
            }
            *out_cache = pc;
            free(descs);
            pthread_mutex_destroy(&pb->mu);
            free(pb->jobs);
            return;
        }

        double t_pk0 = now_sec();
        const uint8_t **save_ptrs = descs ? (const uint8_t **)calloc((size_t)pb->n_jobs, sizeof(const uint8_t *)) : NULL;
        bool all_alloc_ok = true;
        for (int i = 0; i < pb->n_jobs; i++) {
            PackJob *j = &pb->jobs[i];
            j->out_buf = (uint8_t *)aligned64_alloc((size_t)j->ne * j->out_stride);
            if (!j->out_buf) all_alloc_ok = false;
            if (save_ptrs) save_ptrs[i] = j->out_buf;
        }
        int nt = (n_threads > 0 && n_threads <= 8) ? n_threads : 8;
        if (nt > pb->n_jobs) nt = pb->n_jobs;
        pthread_t th[8];
        for (int t = 0; t < nt; t++) pthread_create(&th[t], NULL, pack_batch_worker, pb);
        for (int t = 0; t < nt; t++) pthread_join(th[t], NULL);
        for (int i = 0; i < pb->n_jobs; i++) {
            PackJob *j = &pb->jobs[i];
            if (j->out_buf) {
                keep_add(kl, j->out_buf);
                if (j->dst_ptr)    *j->dst_ptr    = j->out_buf;
                if (j->dst_fmt)    *j->dst_fmt    = j->out_fmt;
                if (j->dst_stride) *j->dst_stride = (uint64_t)j->out_stride;
            }
        }
        if (all_alloc_ok && descs && save_ptrs && model_fp && model_fp[0]) {
            (void)tripi_pack_cache_save(model_fp, "cpu_v1", descs, save_ptrs, (uint32_t)pb->n_jobs);
        }
        if (lt) lt->weight_pack_ms += (now_sec() - t_pk0) * 1e3;
        free(save_ptrs);
        free(descs);
    }
    pthread_mutex_destroy(&pb->mu);
    free(pb->jobs);
}

static uint8_t *pack_mat_v2(KeepList *kl, int32_t gtype, const uint8_t *ptr, int N, int K, int *out_fmt) {
    *out_fmt = 0;
    if (!ptr || (N % 4) != 0 || (K % 64) != 0) return NULL;
    if (gtype == 12 && (K % 256) == 0) {
        size_t sz = (size_t)(N / 4) * (size_t)(K / 64) * 160u;
        uint8_t *buf = (uint8_t *)aligned64_alloc(sz);
        if (!buf) return NULL;
        tripi_v2_pack_q4k_to_q4g32(ptr, N, K, buf);
        keep_add(kl, buf);
        *out_fmt = TRIPI_FMT_Q4_G32;
        return buf;
    }
    if ((gtype == 13 || gtype == 14 || gtype == 20 || gtype == 23) && (K % 256) == 0) {
        size_t sz = (size_t)(N / 4) * (size_t)(K / 64) * 272u;
        uint8_t *buf = (uint8_t *)aligned64_alloc(sz);
        if (!buf) return NULL;
        if (gtype == 13)      tripi_v2_pack_q5k_to_q8i8mm4(ptr, N, K, buf);
        else if (gtype == 14) tripi_v2_pack_q6k_to_q8i8mm4(ptr, N, K, buf);
        else                  tripi_v2_pack_ggml_to_q8i8mm4(ptr, gtype, N, K, buf);
        keep_add(kl, buf);
        *out_fmt = TRIPI_FMT_Q8_I8MM4;
        return buf;
    }
    if (gtype == 8) {
        size_t sz = (size_t)(N / 4) * (size_t)(K / 64) * 272u;
        uint8_t *buf = (uint8_t *)aligned64_alloc(sz);
        if (!buf) return NULL;
        tripi_v2_pack_q8_0_to_q8i8mm4(ptr, N, K, buf);
        keep_add(kl, buf);
        *out_fmt = TRIPI_FMT_Q8_I8MM4;
        return buf;
    }
    return NULL;
}

static const uint8_t *pin_raw_copy(KeepList *kl, const TriPiGgufTensor *t) {
    if (!t || !t->ptr || t->nbytes == 0) return NULL;
    uint8_t *cp = (uint8_t *)aligned64_alloc((size_t)t->nbytes);
    if (!cp) return t->ptr;
    memcpy(cp, t->ptr, (size_t)t->nbytes);
    keep_add(kl, cp);
    return cp;
}

static float *keep_f32_tensor(KeepList *kl, const TriPiGguf *g, const char *name) {
    float *f = tripi_gguf_alloc_f32(g, name, NULL);
    if (f) keep_add(kl, f);
    return f;
}

static float *keep_f32_tensor_fmt(KeepList *kl, const TriPiGguf *g, const char *fmt, int idx) {
    char buf[256];
    snprintf(buf, sizeof(buf), fmt, idx);
    return keep_f32_tensor(kl, g, buf);
}

static float *keep_f32_t_fmt(KeepList *kl, const TriPiGguf *g, const char *fmt, int idx) {
    char buf[256];
    snprintf(buf, sizeof(buf), fmt, idx);
    float *f = tripi_gguf_alloc_f32_transpose(g, buf, NULL, NULL);
    if (f) keep_add(kl, f);
    return f;
}

static inline uint16_t eng_f32_to_f16_u16(float x) {
    __fp16 h = (__fp16)x;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}

static bool engine_gpu_head_wants_q4(const TriPiGgufTensor *out_t, bool has_q4_fn) {
    if (!out_t || !has_q4_fn) return false;
    bool default_q4 = (out_t->ggml_type == 13 || out_t->ggml_type == 12 || out_t->ggml_type == 11 ||
                       out_t->ggml_type == 10 || out_t->ggml_type == 2  || out_t->ggml_type == 20 ||
                       out_t->ggml_type == 29 || out_t->ggml_type == 16 || out_t->ggml_type == 17);
    const char *fmt_env = getenv("TRIPI_GPU_HEAD_FMT");
    if (fmt_env && strcmp(fmt_env, "q8") == 0) return false;
    if (fmt_env && strcmp(fmt_env, "q4") == 0) return true;
    return default_q4;
}

static int init_gpu_head(TriPiEngine *eng, const TriPiGgufTensor *out_t, float frac) {
    if (!out_t || frac <= 0.0f) return 0;
    double t_gh0 = now_sec();
    int K = (int)out_t->dims[0];
    int V = (int)out_t->dims[1];
    int gpu_N = (frac >= 0.999f) ? ((V / 256) * 256) : (((int)((double)V * (double)frac) / 256) * 256);
    if (gpu_N <= 0 || gpu_N > V) return 0;

    char sdir_buf[1024];
    const char *sdir = tripi_resolve_spv_dir(eng->cfg.spv_dir, sdir_buf, sizeof(sdir_buf));
    if (!sdir) {
        fprintf(stderr, "tripi_engine: warning: SPIR-V shader dir unavailable, staying on CPU head\n");
        return -1;
    }
    /* libtripi_cix.so owns process-lifetime worker threads; keep it resident via RTLD_NODELETE. */
    void *dl = tripi_dlopen_lib(NULL, "libtripi_cix.so", RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
    if (!dl) {
        fprintf(stderr, "tripi_engine: warning: libtripi_cix.so unavailable (%s), staying on CPU head\n", dlerror());
        return -1;
    }

    GpuHeadState *gh = &eng->gpu_head;
    gh->dl           = dl;
    gh->init_pool    = (cix_init_pool_fn)dlsym(dl, "tripi_init_pool");
    gh->shutdown     = (cix_shutdown_fn)dlsym(dl, "tripi_shutdown");
    gh->head_init    = (cix_head_init_fn)dlsym(dl, "tripi_head_init");
    gh->head_init_q4 = (cix_head_init_q4_fn)dlsym(dl, "tripi_head_init_q4_g32");
    gh->head_launch  = (cix_head_launch_fn)dlsym(dl, "tripi_head_launch");
    gh->head_wait    = (cix_head_wait_fn)dlsym(dl, "tripi_head_wait");
    if (!gh->init_pool || !gh->head_init || !gh->head_launch || !gh->head_wait) {
        dlclose(dl);
        memset(gh, 0, sizeof(*gh));
        return -1;
    }

    /* Choose Q4_g32 tail-vocab GPU head ([V - gpu_N .. V)) for sub-6-bit heads (Q5_K/Q4_K/Q3_K/Q2_K/IQ*)
     * so GPU uses 5.0 bpw (instead of 8.5 bpw Q8) while CPU preserves exact native precision on [0..V-gpu_N). */
    bool use_q4 = engine_gpu_head_wants_q4(out_t, gh->head_init_q4 != NULL);

    int32_t gpu_row_off = (use_q4 && gpu_N < V) ? (V - gpu_N) : 0;
    int32_t cpu_r0 = (gpu_row_off > 0) ? 0 : gpu_N;
    int32_t cpu_r1 = (gpu_row_off > 0) ? gpu_row_off : V;

    TriPiHeadSplit splits[13];
    memset(splits, 0, sizeof(splits));
    for (int m = 1; m <= 8; m++) {
        splits[m].gpu_row_off = (uint32_t)gpu_row_off;
        splits[m].gpu_N       = (uint32_t)gpu_N;
    }

    int rc = -1;
    if (use_q4) {
        int nb = K / 32;
        char hkind[31];
        snprintf(hkind, sizeof(hkind), "gpuh4_%d_%d", gpu_row_off, gpu_N);
        TriPiPackItemDesc hdesc[3];
        hdesc[0].key_hash   = tripi_pack_item_hash(0, out_t->ggml_type + 4000, gpu_N, K, 1, 4);
        hdesc[0].out_fmt    = 4; hdesc[0].reserved = 0;
        hdesc[0].data_bytes = (uint64_t)gpu_N * (uint64_t)K;
        hdesc[1].key_hash   = tripi_pack_item_hash(1, out_t->ggml_type + 4000, gpu_N, nb, 1, 1);
        hdesc[1].out_fmt    = 1; hdesc[1].reserved = 0;
        hdesc[1].data_bytes = (uint64_t)gpu_N * (uint64_t)nb * sizeof(uint16_t);
        hdesc[2].key_hash   = tripi_pack_item_hash(2, out_t->ggml_type + 4000, gpu_N, nb, 1, 2);
        hdesc[2].out_fmt    = 2; hdesc[2].reserved = 0;
        hdesc[2].data_bytes = (uint64_t)gpu_N * (uint64_t)nb * sizeof(uint16_t);

        double t_hpco0 = now_sec();
        TriPiPackCache *hpc = eng->model_fp[0] ? tripi_pack_cache_open(eng->model_fp, hkind, hdesc, 3) : NULL;
        eng->info.load_timers.pack_cache_open_ms += (now_sec() - t_hpco0) * 1e3;
        if (hpc) eng->info.load_timers.madvise_ms += tripi_pack_cache_madvise_ms(hpc);
        uint8_t  *u_alloc = NULL;
        uint16_t *a_alloc = NULL, *b_alloc = NULL;
        const uint8_t  *u_ptr = NULL;
        const uint16_t *a_ptr = NULL, *b_ptr = NULL;
        if (hpc) {
            u_ptr = (const uint8_t  *)tripi_pack_cache_ptr(hpc, 0);
            a_ptr = (const uint16_t *)tripi_pack_cache_ptr(hpc, 1);
            b_ptr = (const uint16_t *)tripi_pack_cache_ptr(hpc, 2);
        } else {
            u_alloc = (uint8_t  *)aligned64_alloc((size_t)gpu_N * (size_t)K);
            a_alloc = (uint16_t *)aligned64_alloc((size_t)gpu_N * (size_t)nb * sizeof(uint16_t));
            b_alloc = (uint16_t *)aligned64_alloc((size_t)gpu_N * (size_t)nb * sizeof(uint16_t));
            float *ftmp = (float *)aligned64_alloc(1024u * (size_t)K * sizeof(float));
            int32_t *rids = (int32_t *)malloc(1024u * sizeof(int32_t));
            if (!u_alloc || !a_alloc || !b_alloc || !ftmp || !rids) {
                free(u_alloc); free(a_alloc); free(b_alloc); free(ftmp); free(rids);
                dlclose(dl); memset(gh, 0, sizeof(*gh)); return -1;
            }
            for (int r0 = 0; r0 < gpu_N; r0 += 1024) {
                int nr = (gpu_N - r0 < 1024) ? (gpu_N - r0) : 1024;
                for (int i = 0; i < nr; i++) rids[i] = gpu_row_off + r0 + i;
                tripi_v2_dequant_rows_f32(out_t->ptr, out_t->ggml_type, rids, nr, K, ftmp);
                for (int i = 0; i < nr; i++) {
                    const float *row = ftmp + (size_t)i * K;
                    uint8_t *ur = u_alloc + (size_t)(r0 + i) * K;
                    uint16_t *ar = a_alloc + (size_t)(r0 + i) * nb;
                    uint16_t *br = b_alloc + (size_t)(r0 + i) * nb;
                    for (int blk = 0; blk < nb; blk++) {
                        const float *xb = row + blk * 32;
                        float vmin = xb[0], vmax = xb[0];
                        for (int j = 1; j < 32; j++) {
                            if (xb[j] < vmin) vmin = xb[j];
                            if (xb[j] > vmax) vmax = xb[j];
                        }
                        float span = vmax - vmin;
                        float scale = span / 15.0f;
                        float inv = (span > 1e-12f) ? (15.0f / span) : 0.0f;
                        ar[blk] = eng_f32_to_f16_u16(scale);
                        br[blk] = eng_f32_to_f16_u16(vmin);
                        uint8_t *ub = ur + blk * 32;
                        for (int j = 0; j < 32; j++) {
                            int q = (int)lrintf((xb[j] - vmin) * inv);
                            if (q < 0) q = 0; else if (q > 15) q = 15;
                            ub[j] = (uint8_t)q;
                        }
                    }
                }
            }
            free(ftmp);
            free(rids);
            if (eng->model_fp[0]) {
                const uint8_t *ptrs[3] = { u_alloc, (const uint8_t *)a_alloc, (const uint8_t *)b_alloc };
                (void)tripi_pack_cache_save(eng->model_fp, hkind, hdesc, ptrs, 3);
            }
            u_ptr = u_alloc;
            a_ptr = a_alloc;
            b_ptr = b_alloc;
        }
        rc = gh->head_init_q4(sdir, K, (uint32_t)gpu_row_off, (uint32_t)gpu_N, u_ptr, a_ptr, b_ptr,
                              0, 0, NULL, NULL, NULL, splits);
        if (hpc) tripi_pack_cache_close(hpc);
        free(u_alloc);
        free(a_alloc);
        free(b_alloc);
    } else {
        char hkind[31];
        snprintf(hkind, sizeof(hkind), "gpuh_%d", gpu_N);
        TriPiPackItemDesc hdesc[2];
        hdesc[0].key_hash = tripi_pack_item_hash(0, out_t->ggml_type, gpu_N, K, 1, 8);
        hdesc[0].out_fmt  = 8; hdesc[0].reserved = 0;
        hdesc[0].data_bytes = (uint64_t)gpu_N * (uint64_t)K;
        hdesc[1].key_hash = tripi_pack_item_hash(1, out_t->ggml_type, gpu_N, K / 32, 1, 1);
        hdesc[1].out_fmt  = 1; hdesc[1].reserved = 0;
        hdesc[1].data_bytes = (uint64_t)gpu_N * (uint64_t)(K / 32) * sizeof(uint16_t);

        double t_hpco0 = now_sec();
        TriPiPackCache *hpc = eng->model_fp[0] ? tripi_pack_cache_open(eng->model_fp, hkind, hdesc, 2) : NULL;
        eng->info.load_timers.pack_cache_open_ms += (now_sec() - t_hpco0) * 1e3;
        if (hpc) eng->info.load_timers.madvise_ms += tripi_pack_cache_madvise_ms(hpc);
        int8_t *wq_alloc = NULL;
        uint16_t *ws_alloc = NULL;
        const int8_t *wq = NULL;
        const uint16_t *ws = NULL;
        if (hpc) {
            wq = (const int8_t *)tripi_pack_cache_ptr(hpc, 0);
            ws = (const uint16_t *)tripi_pack_cache_ptr(hpc, 1);
        } else {
            wq_alloc = (int8_t *)aligned64_alloc((size_t)gpu_N * (size_t)K);
            ws_alloc = (uint16_t *)aligned64_alloc((size_t)gpu_N * (size_t)(K / 32) * sizeof(uint16_t));
            if (!wq_alloc || !ws_alloc) { free(wq_alloc); free(ws_alloc); dlclose(dl); memset(gh, 0, sizeof(*gh)); return -1; }
            int32_t *rids = (int32_t *)malloc((size_t)gpu_N * sizeof(int32_t));
            if (!rids) { free(wq_alloc); free(ws_alloc); dlclose(dl); memset(gh, 0, sizeof(*gh)); return -1; }
            for (int i = 0; i < gpu_N; i++) rids[i] = gpu_row_off + i;
            int qrc = tripi_v2_dequant_rows_to_q8(out_t->ptr, out_t->ggml_type, rids, gpu_N, K, wq_alloc, ws_alloc);
            free(rids);
            if (qrc != 0) { free(wq_alloc); free(ws_alloc); dlclose(dl); memset(gh, 0, sizeof(*gh)); return -1; }
            if (eng->model_fp[0]) {
                const uint8_t *ptrs[2] = { (const uint8_t *)wq_alloc, (const uint8_t *)ws_alloc };
                (void)tripi_pack_cache_save(eng->model_fp, hkind, hdesc, ptrs, 2);
            }
            wq = wq_alloc;
            ws = ws_alloc;
        }
        rc = gh->head_init(sdir, K, (uint32_t)gpu_row_off, (uint32_t)gpu_N, wq, ws, 0, 0, NULL, NULL, splits);
        if (hpc) tripi_pack_cache_close(hpc);
        free(wq_alloc);
        free(ws_alloc);
    }

    if (rc != 0) {
        if (gh->shutdown) gh->shutdown();
        dlclose(dl);
        memset(gh, 0, sizeof(*gh));
        return -1;
    }
    gh->gpu_row_off = gpu_row_off;
    gh->gpu_N       = gpu_N;
    gh->cpu_r0      = cpu_r0;
    gh->cpu_r1      = cpu_r1;
    gh->K           = K;
    gh->V           = V;
    gh->active      = true;
    eng->info.has_gpu_head = true;
    eng->info.load_timers.gpu_head_open_ms += (now_sec() - t_gh0) * 1e3;
    return 0;
}

static void add_stream_fd(TriPiEngine *eng, int fd) {
    int *nf = (int *)realloc(eng->stream_fds, (size_t)(eng->n_stream_fds + 1) * sizeof(int));
    if (!nf) return;
    eng->stream_fds = nf;
    eng->stream_fds[eng->n_stream_fds++] = fd;
}

static int init_stream_store(TriPiEngine *eng, int nl, int NE, bool has_biases) {
    const TriPiEngineConfig *cfg = &eng->cfg;
    uint64_t req_budget = (uint64_t)(cfg->cache_gib * 1024.0 * 1024.0 * 1024.0);
    uint64_t staging_b  = (uint64_t)(cfg->staging_mib > 0 ? cfg->staging_mib : 128) * 1024ULL * 1024ULL;
    uint64_t ple_b      = (uint64_t)(cfg->ple_cache_mib > 0 ? cfg->ple_cache_mib : 0) * 1024ULL * 1024ULL;

    /* Clamp cache budget against MemAvailable so we NEVER OOM */
    uint64_t avail = read_mem_available_bytes();
    uint64_t headroom = (uint64_t)(3.0 * 1024.0 * 1024.0 * 1024.0) + staging_b + ple_b;
    if (avail > headroom && req_budget > avail - headroom) {
        req_budget = avail - headroom;
    }

    int use_direct = (cfg->io_backend == TRIPI_STREAM_IO_URING_DIRECT ||
                      cfg->io_backend == TRIPI_STREAM_IO_PREAD_DIRECT);
    int open_flags = O_RDONLY | (use_direct ? O_DIRECT : 0);

    TriPiExpertDesc *descs = (TriPiExpertDesc *)calloc((size_t)nl * (size_t)NE, sizeof(TriPiExpertDesc));
    if (!descs) return -1;
    uint32_t max_exp = 0;
    int mmap_fd = -1;
    uint64_t mmap_sz = 0;

    if (cfg->tstream_path && cfg->tstream_path[0]) {
        char jpath[4200];
        snprintf(jpath, sizeof(jpath), "%s.json", cfg->tstream_path);
        TriPiJson *m = tripi_json_parse_file(jpath);
        if (!m) { free(descs); return -1; }
        int tfd = open(cfg->tstream_path, open_flags);
        if (tfd < 0 && use_direct) tfd = open(cfg->tstream_path, O_RDONLY);
        if (tfd < 0) { tripi_json_free(m); free(descs); return -1; }
        add_stream_fd(eng, tfd);
        struct stat st;
        if (fstat(tfd, &st) == 0) { mmap_fd = tfd; mmap_sz = (uint64_t)st.st_size; }
        max_exp = (uint32_t)tripi_json_get_i64(m, "max_aligned_bytes", 0);
        const TriPiJson *entries = tripi_json_get(m, "entries");
        size_t nent = tripi_json_len(entries);
        size_t tot = (size_t)nl * (size_t)NE;
        for (size_t i = 0; i < nent && i < tot; i++) {
            const TriPiJson *e = tripi_json_at(entries, i);
            TriPiExpertDesc *d = &descs[i];
            d->fd_gate       = tfd;
            d->fd_up         = -1;
            d->fd_down       = -1;
            d->off_bundle    = (uint64_t)tripi_json_get_i64(e, "off", 0);
            d->aligned_bytes = (uint32_t)tripi_json_get_i64(e, "aligned", 0);
            d->total_bytes   = (uint32_t)tripi_json_get_i64(e, "useful", 0);
            d->off_gate      = (uint64_t)tripi_json_get_i64(e, "og", 0);
            d->gate_bytes    = (uint32_t)tripi_json_get_i64(e, "gb", 0);
            d->off_up        = (uint64_t)tripi_json_get_i64(e, "ou", 0);
            d->up_bytes      = (uint32_t)tripi_json_get_i64(e, "ub", 0);
            d->off_down      = (uint64_t)tripi_json_get_i64(e, "od", 0);
            d->down_bytes    = (uint32_t)tripi_json_get_i64(e, "db", 0);
            d->off_gb        = (uint64_t)tripi_json_get_i64(e, "ogb", 0);
            d->gb_bytes      = (uint32_t)tripi_json_get_i64(e, "gbb", 0);
            d->off_ub        = (uint64_t)tripi_json_get_i64(e, "oub", 0);
            d->ub_bytes      = (uint32_t)tripi_json_get_i64(e, "ubb", 0);
            d->off_db        = (uint64_t)tripi_json_get_i64(e, "odb", 0);
            d->db_bytes      = (uint32_t)tripi_json_get_i64(e, "dbb", 0);
            d->crc32c        = (uint32_t)tripi_json_get_i64(e, "crc32c", 0);
            d->flags         = TRIPI_EXP_FLAG_CONTIGUOUS;
        }
        tripi_json_free(m);
    } else {
        /* Raw GGUF fallback streaming */
        for (int l = 0; l < nl; l++) {
            const TriPiGgufTensor *tg = tripi_gguf_find_tensor_fmt(eng->gguf, "blk.%d.ffn_gate_exps.weight", l);
            const TriPiGgufTensor *tu = tripi_gguf_find_tensor_fmt(eng->gguf, "blk.%d.ffn_up_exps.weight", l);
            const TriPiGgufTensor *td = tripi_gguf_find_tensor_fmt(eng->gguf, "blk.%d.ffn_down_exps.weight", l);
            if (!tg || !tu || !td) continue;
            uint64_t gs = tg->nbytes / (uint64_t)NE;
            uint64_t us = tu->nbytes / (uint64_t)NE;
            uint64_t ds = td->nbytes / (uint64_t)NE;
            const TriPiGgufTensor *tgb = has_biases ? tripi_gguf_find_tensor_fmt(eng->gguf, "blk.%d.ffn_gate_exps.bias", l) : NULL;
            const TriPiGgufTensor *tub = has_biases ? tripi_gguf_find_tensor_fmt(eng->gguf, "blk.%d.ffn_up_exps.bias", l) : NULL;
            const TriPiGgufTensor *tdb = has_biases ? tripi_gguf_find_tensor_fmt(eng->gguf, "blk.%d.ffn_down_exps.bias", l) : NULL;
            uint64_t gbs = tgb ? (tgb->nbytes / (uint64_t)NE) : 0;
            uint64_t ubs = tub ? (tub->nbytes / (uint64_t)NE) : 0;
            uint64_t dbs = tdb ? (tdb->nbytes / (uint64_t)NE) : 0;
            uint32_t tot_b = (uint32_t)(gs + us + ds + gbs + ubs + dbs);
            if (tot_b > max_exp) max_exp = tot_b;
            for (int e = 0; e < NE; e++) {
                TriPiExpertDesc *d = &descs[(size_t)l * (size_t)NE + (size_t)e];
                d->fd_gate     = tg->fd;
                d->fd_up       = tu->fd;
                d->fd_down     = td->fd;
                d->total_bytes = tot_b;
                d->off_gate    = tg->file_off + (uint64_t)e * gs;
                d->gate_bytes  = (uint32_t)gs;
                d->off_up      = tu->file_off + (uint64_t)e * us;
                d->up_bytes    = (uint32_t)us;
                d->off_down    = td->file_off + (uint64_t)e * ds;
                d->down_bytes  = (uint32_t)ds;
                if (tgb) { d->off_gb = tgb->file_off + (uint64_t)e * gbs; d->gb_bytes = (uint32_t)gbs; }
                if (tub) { d->off_ub = tub->file_off + (uint64_t)e * ubs; d->ub_bytes = (uint32_t)ubs; }
                if (tdb) { d->off_db = tdb->file_off + (uint64_t)e * dbs; d->db_bytes = (uint32_t)dbs; }
            }
        }
    }

    TriPiStreamConfig sc;
    memset(&sc, 0, sizeof(sc));
    sc.n_layers           = nl;
    sc.n_experts          = NE;
    sc.max_expert_bytes   = max_exp;
    sc.cache_budget_bytes = req_budget;
    sc.staging_bytes      = staging_b;
    sc.ple_cache_bytes    = ple_b;
    sc.io_backend         = cfg->io_backend;
    sc.io_queue_depth     = cfg->io_queue_depth > 0 ? cfg->io_queue_depth : 32;
    sc.io_cpu_mask        = 0x1C; /* Cortex-A520 cpu2..4 */
    sc.use_hugepages      = 1;
    sc.verify_crc32c      = cfg->verify_crc32c;
    sc.quarantine_pct     = cfg->quarantine_pct;
    sc.mmap_fd            = (cfg->io_backend == TRIPI_STREAM_IO_MMAP_MADVISE) ? mmap_fd : -1;
    sc.mmap_file_size     = (cfg->io_backend == TRIPI_STREAM_IO_MMAP_MADVISE) ? mmap_sz : 0;

    eng->stream_store = tripi_stream_create(&sc);
    if (!eng->stream_store) {
        free(descs);
        return -1;
    }
    int rc = tripi_stream_set_descs(eng->stream_store, descs, nl * NE);
    free(descs);
    if (rc != 0) {
        tripi_stream_destroy(eng->stream_store);
        eng->stream_store = NULL;
        return -1;
    }
    eng->info.has_stream = true;
    return 0;
}

/* ============================================================================
 * Architecture Loaders: Dense GQA, MoE/Hybrid/Dense-27B, Qwen4, gpt-oss+Eagle3
 * ============================================================================ */
static int load_dense_gqa(TriPiEngine *eng) {
    const TriPiGguf *g = eng->gguf;
    const char *arch = tripi_gguf_arch(g);
    int nl   = (int)tripi_gguf_arch_i64(g, "block_count", 0);
    int H    = (int)tripi_gguf_arch_i64(g, "embedding_length", 0);
    int NH   = (int)tripi_gguf_arch_i64(g, "attention.head_count", 0);
    int NKV  = (int)tripi_gguf_arch_i64(g, "attention.head_count_kv", NH);
    int HD   = (int)tripi_gguf_arch_i64(g, "attention.key_length", NH > 0 ? H / NH : 0);
    int FF   = (int)tripi_gguf_arch_i64(g, "feed_forward_length", 0);
    int V    = tripi_tok_vocab_size(eng->tok);
    float eps = (float)tripi_gguf_arch_f64(g, "attention.layer_norm_rms_epsilon", 1e-5);
    float theta = (float)tripi_gguf_arch_f64(g, "rope.freq_base", 10000.0);
    int rope_type = (strcmp(arch, "ernie4_5") == 0 || strcmp(arch, "llama") == 0) ? 0 : 1;
    bool do_pack = (eng->cfg.pack_attn != 0);

    TriPiDenseLayer *layers = (TriPiDenseLayer *)calloc((size_t)nl, sizeof(TriPiDenseLayer));
    if (!layers) return -1;
    keep_add(&eng->keep, layers);

    int q_dim = NH * HD, kv_dim = NKV * HD;
    for (int l = 0; l < nl; l++) {
        TriPiDenseLayer *L = &layers[l];
        L->attn_norm = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.attn_norm.weight", l);
        L->ffn_norm  = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_norm.weight", l);
        L->q_norm    = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.attn_q_norm.weight", l);
        L->k_norm    = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.attn_k_norm.weight", l);

        const TriPiGgufTensor *tq = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_q.weight", l);
        const TriPiGgufTensor *tk = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_k.weight", l);
        const TriPiGgufTensor *tv = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_v.weight", l);
        const TriPiGgufTensor *to = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_output.weight", l);
        const TriPiGgufTensor *tg = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_gate.weight", l);
        const TriPiGgufTensor *tu = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_up.weight", l);
        const TriPiGgufTensor *td = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_down.weight", l);
        if (!tq || !tk || !tv || !to || !tg || !tu || !td) return -1;

        L->wq = tq->ptr; L->tq = tq->ggml_type;
        L->wk = tk->ptr; L->tk = tk->ggml_type;
        L->wv = tv->ptr; L->tv = tv->ggml_type;
        L->wo = to->ptr; L->to = to->ggml_type;
        L->wgate = tg->ptr; L->tgate = tg->ggml_type;
        L->wup   = tu->ptr; L->tup   = tu->ggml_type;
        L->wdown = td->ptr; L->tdown = td->ggml_type;

        if (do_pack) {
            int fq = 0, fk = 0, fv = 0, fo = 0, fg = 0, fu = 0, fd = 0;
            uint8_t *pq = pack_mat_v2(&eng->keep, tq->ggml_type, tq->ptr, q_dim, H, &fq);
            uint8_t *pk = pack_mat_v2(&eng->keep, tk->ggml_type, tk->ptr, kv_dim, H, &fk);
            uint8_t *pv = pack_mat_v2(&eng->keep, tv->ggml_type, tv->ptr, kv_dim, H, &fv);
            uint8_t *po = pack_mat_v2(&eng->keep, to->ggml_type, to->ptr, H, q_dim, &fo);
            uint8_t *pg = pack_mat_v2(&eng->keep, tg->ggml_type, tg->ptr, FF, H, &fg);
            uint8_t *pu = pack_mat_v2(&eng->keep, tu->ggml_type, tu->ptr, FF, H, &fu);
            uint8_t *pd = pack_mat_v2(&eng->keep, td->ggml_type, td->ptr, H, FF, &fd);

            if (fq == TRIPI_FMT_Q4_G32 || fq == TRIPI_FMT_Q8_I8MM4) { L->wq = pq; L->tq = fq; }
            if (fk == TRIPI_FMT_Q4_G32 || fk == TRIPI_FMT_Q8_I8MM4) { L->wk = pk; L->tk = fk; }
            if (fv == TRIPI_FMT_Q4_G32 || fv == TRIPI_FMT_Q8_I8MM4) { L->wv = pv; L->tv = fv; }
            if (fo == TRIPI_FMT_Q4_G32 || fo == TRIPI_FMT_Q8_I8MM4) { L->wo = po; L->to = fo; }
            if (fg == TRIPI_FMT_Q4_G32 || fg == TRIPI_FMT_Q8_I8MM4) { L->wgate = pg; L->tgate = fg; }
            if (fu == TRIPI_FMT_Q4_G32 || fu == TRIPI_FMT_Q8_I8MM4) { L->wup   = pu; L->tup   = fu; }
            if (fd == TRIPI_FMT_Q4_G32 || fd == TRIPI_FMT_Q8_I8MM4) { L->wdown = pd; L->tdown = fd; }

            /* Fused QKV prefill buffer when Q,K,V share identical packed format */
            if (pq && pk && pv && fq == fk && fk == fv && fq != 0) {
                size_t bp4 = (fq == TRIPI_FMT_Q4_G32) ? 160u : 272u;
                size_t sq = (size_t)(q_dim / 4) * (size_t)(H / 64) * bp4;
                size_t sk = (size_t)(kv_dim / 4) * (size_t)(H / 64) * bp4;
                uint8_t *cat = (uint8_t *)aligned64_alloc(sq + 2 * sk);
                if (cat) {
                    memcpy(cat, pq, sq);
                    memcpy(cat + sq, pk, sk);
                    memcpy(cat + sq + sk, pv, sk);
                    keep_add(&eng->keep, cat);
                    L->wqkv_pf = cat;
                    L->tqkv_pf = fq;
                }
            }
            if (pg && pu && fg == fu && fg != 0) {
                size_t bp4 = (fg == TRIPI_FMT_Q4_G32) ? 160u : 272u;
                size_t sg = (size_t)(FF / 4) * (size_t)(H / 64) * bp4;
                uint8_t *cat = (uint8_t *)aligned64_alloc(2 * sg);
                if (cat) {
                    memcpy(cat, pg, sg);
                    memcpy(cat + sg, pu, sg);
                    keep_add(&eng->keep, cat);
                    L->wgu_pf = cat;
                    L->tgu_pf = fg;
                }
            }
            L->wo_pf = po; L->to_pf = fo;
            L->wdown_pf = pd; L->tdown_pf = fd;
        }
    }

    const TriPiGgufTensor *emb = tripi_gguf_find_tensor(g, "token_embd.weight");
    const TriPiGgufTensor *out = tripi_gguf_find_tensor(g, "output.weight");
    if (!out) out = emb;
    float *onorm = keep_f32_tensor(&eng->keep, g, "output_norm.weight");
    if (!emb || !out || !onorm) return -1;

    TriPiDenseSpec *sp = &eng->dense_spec;
    memset(sp, 0, sizeof(*sp));
    sp->nl = nl; sp->H = H; sp->NH = NH; sp->NKV = NKV; sp->HD = HD; sp->FF = FF;
    sp->vocab = V; sp->tmax = eng->cfg.tmax;
    sp->rope_type = rope_type; sp->eps = eps; sp->rope_theta = theta;
    sp->tok_embd = emb->ptr; sp->tok_embd_type = emb->ggml_type;
    sp->out_norm = onorm;
    sp->output_w = out->ptr; sp->output_type = out->ggml_type;
    sp->layers = layers;

    if (tripi_v2_dense_init(sp) != 0) return -1;
    eng->out_norm_ref = onorm;
    eng->eps = eps;
    eng->HC = 1;
    eng->info.family = TRIPI_FAMILY_DENSE;
    eng->info.nl = nl; eng->info.H = H; eng->info.NH = NH; eng->info.NKV = NKV;
    eng->info.HD = HD; eng->info.FF = FF; eng->info.vocab = V; eng->info.tmax = eng->cfg.tmax;
    eng->info.kv_bytes = (uint64_t)nl * (uint64_t)eng->cfg.tmax * (uint64_t)(NKV * HD) * 4ULL;

    if (eng->cfg.gpu_head_frac > 0.0f) init_gpu_head(eng, out, eng->cfg.gpu_head_frac);
    return 0;
}

static void init_moe_hadamard(TriPiEngine *eng, int nl) {
    const TriPiGguf *g = eng->gguf;
    int ver = (int)tripi_gguf_get_i64(g, "prism.hadamard.version", 0);
    if (ver <= 0) return;
    int bs = (int)tripi_gguf_get_i64(g, "prism.hadamard.block_size", 0);
    if (bs <= 0) return;
    int gdn_vg = tripi_gguf_get_bool(g, "prism.hadamard.gdn_v_grouped", false) ? 1 : 0;
    const char *sign_mode = tripi_gguf_get_str(g, "prism.hadamard.sign_mode", "identity");

    uint32_t gmask = 0;
    uint32_t *lmasks = (uint32_t *)calloc((size_t)nl, sizeof(uint32_t));
    if (!lmasks) return;

    const TriPiGgufKv *kv_w = tripi_gguf_find_kv(g, "prism.hadamard.weight_names");
    if (kv_w && kv_w->vtype == TRIPI_GGUF_TYPE_ARRAY && kv_w->v.arr.elem_type == TRIPI_GGUF_TYPE_STRING) {
        for (uint64_t i = 0; i < kv_w->v.arr.count; i++) {
            const char *nm = kv_w->v.arr.data.strs[i].data;
            if (!nm) continue;
            if (strcmp(nm, "output.weight") == 0) { gmask |= TRIPI_HDMD_OUTPUT; continue; }
            if (strncmp(nm, "blk.", 4) != 0) continue;
            char *dot = NULL;
            long li = strtol(nm + 4, &dot, 10);
            if (!dot || *dot != '.' || li < 0 || li >= nl) continue;
            const char *suf = dot + 1;
            if (strcmp(suf, "attn_qkv_gate.weight") == 0) lmasks[li] |= (TRIPI_HDMD_WQ | TRIPI_HDMD_WK);
            else if (strcmp(suf, "attn_q.weight") == 0 || strcmp(suf, "attn_qkv.weight") == 0) lmasks[li] |= TRIPI_HDMD_WQ;
            else if (strcmp(suf, "attn_k.weight") == 0 || strcmp(suf, "attn_gate.weight") == 0) lmasks[li] |= TRIPI_HDMD_WK;
            else if (strcmp(suf, "attn_v.weight") == 0) lmasks[li] |= TRIPI_HDMD_WV;
            else if (strcmp(suf, "attn_output.weight") == 0 || strcmp(suf, "ssm_out.weight") == 0) lmasks[li] |= TRIPI_HDMD_WO;
            else if (strcmp(suf, "ffn_gate.weight") == 0) lmasks[li] |= TRIPI_HDMD_GATE;
            else if (strcmp(suf, "ffn_up.weight") == 0) lmasks[li] |= TRIPI_HDMD_UP;
            else if (strcmp(suf, "ffn_down.weight") == 0) lmasks[li] |= TRIPI_HDMD_DOWN;
        }
    }
    const TriPiGgufKv *kv_inv = tripi_gguf_find_kv(g, "prism.hadamard.inverse_weight_names");
    bool tied = tripi_gguf_get_bool(g, "prism.hadamard.tied_output", false);
    if (kv_inv && kv_inv->vtype == TRIPI_GGUF_TYPE_ARRAY && kv_inv->v.arr.elem_type == TRIPI_GGUF_TYPE_STRING) {
        for (uint64_t i = 0; i < kv_inv->v.arr.count; i++) {
            const char *nm = kv_inv->v.arr.data.strs[i].data;
            if (nm && strcmp(nm, "token_embd.weight") == 0) {
                gmask |= TRIPI_HDMD_EMBD;
                if (tied) gmask |= TRIPI_HDMD_OUTPUT;
            }
        }
    }

    int32_t s_widths[16];
    const float *s_ptrs[16];
    int n_sw = 0;
    if (strcmp(sign_mode, "explicit") == 0) {
        const TriPiGgufKv *kv_sw = tripi_gguf_find_kv(g, "prism.hadamard.sign_widths");
        const TriPiGgufKv *kv_sv = tripi_gguf_find_kv(g, "prism.hadamard.sign_values");
        if (kv_sw && kv_sv && kv_sw->vtype == TRIPI_GGUF_TYPE_ARRAY && kv_sv->vtype == TRIPI_GGUF_TYPE_ARRAY) {
            uint64_t off = 0;
            for (uint64_t i = 0; i < kv_sw->v.arr.count && n_sw < 16; i++) {
                int w = (int)tripi_gguf_arr_i64(&kv_sw->v.arr, i);
                if (w <= 0 || off + (uint64_t)w > kv_sv->v.arr.count) break;
                float *arr = (float *)aligned64_alloc((size_t)w * sizeof(float));
                if (!arr) break;
                for (int k = 0; k < w; k++) arr[k] = (float)tripi_gguf_arr_f64(&kv_sv->v.arr, off + (uint64_t)k);
                off += (uint64_t)w;
                keep_add(&eng->keep, arr);
                s_widths[n_sw] = w;
                s_ptrs[n_sw]   = arr;
                n_sw++;
            }
        }
    }

    tripi_v2_moe_set_hadamard(bs, gdn_vg, gmask, lmasks, nl, n_sw, n_sw ? s_widths : NULL, n_sw ? s_ptrs : NULL);
    eng->hdmd_output = (gmask & TRIPI_HDMD_OUTPUT) != 0;
    free(lmasks);
}

static void init_moe_mtp(TriPiEngine *eng, int nl) {
    const TriPiGguf *mg = eng->gguf;
    if (eng->cfg.mtp_gguf_path && eng->cfg.mtp_gguf_path[0]) {
        eng->mtp_gguf = tripi_gguf_open(eng->cfg.mtp_gguf_path);
        if (eng->mtp_gguf) mg = eng->mtp_gguf;
    }
    const TriPiGgufTensor *eh = tripi_gguf_find_tensor_fmt(mg, "blk.%d.nextn.eh_proj.weight", nl);
    if (!eh) return;

    const TriPiGgufTensor *wq = tripi_gguf_find_tensor_fmt(mg, "blk.%d.attn_q.weight", nl);
    const TriPiGgufTensor *wk = tripi_gguf_find_tensor_fmt(mg, "blk.%d.attn_k.weight", nl);
    const TriPiGgufTensor *wv = tripi_gguf_find_tensor_fmt(mg, "blk.%d.attn_v.weight", nl);
    const TriPiGgufTensor *wo = tripi_gguf_find_tensor_fmt(mg, "blk.%d.attn_output.weight", nl);
    const TriPiGgufTensor *wg = tripi_gguf_find_tensor_fmt(mg, "blk.%d.ffn_gate.weight", nl);
    const TriPiGgufTensor *wu = tripi_gguf_find_tensor_fmt(mg, "blk.%d.ffn_up.weight", nl);
    const TriPiGgufTensor *wd = tripi_gguf_find_tensor_fmt(mg, "blk.%d.ffn_down.weight", nl);
    if (!wq || !wk || !wv || !wo || !wg || !wu || !wd) return;

    TriPiMoeMtpSpec ms;
    memset(&ms, 0, sizeof(ms));
    ms.enorm            = keep_f32_tensor_fmt(&eng->keep, mg, "blk.%d.nextn.enorm.weight", nl);
    ms.hnorm            = keep_f32_tensor_fmt(&eng->keep, mg, "blk.%d.nextn.hnorm.weight", nl);
    ms.eh_proj          = eh->ptr; ms.t_eh_proj = eh->ggml_type;
    ms.attn_norm        = keep_f32_tensor_fmt(&eng->keep, mg, "blk.%d.attn_norm.weight", nl);
    ms.ffn_norm         = keep_f32_tensor_fmt(&eng->keep, mg, "blk.%d.post_attention_norm.weight", nl);
    if (!ms.ffn_norm) ms.ffn_norm = keep_f32_tensor_fmt(&eng->keep, mg, "blk.%d.ffn_norm.weight", nl);
    ms.q_norm           = keep_f32_tensor_fmt(&eng->keep, mg, "blk.%d.attn_q_norm.weight", nl);
    ms.k_norm           = keep_f32_tensor_fmt(&eng->keep, mg, "blk.%d.attn_k_norm.weight", nl);
    ms.shared_head_norm = keep_f32_tensor_fmt(&eng->keep, mg, "blk.%d.nextn.shared_head_norm.weight", nl);
    ms.wq = wq->ptr; ms.tq = wq->ggml_type;
    ms.wk = wk->ptr; ms.tk = wk->ggml_type;
    ms.wv = wv->ptr; ms.tv = wv->ggml_type;
    ms.wo = wo->ptr; ms.to = wo->ggml_type;
    ms.wgate = wg->ptr; ms.tgate = wg->ggml_type;
    ms.wup   = wu->ptr; ms.tup   = wu->ggml_type;
    ms.wdown = wd->ptr; ms.tdown = wd->ggml_type;
    ms.ff    = (int32_t)wg->dims[1];
    if (mg != eng->gguf) {
        const TriPiGgufTensor *oh = tripi_gguf_find_tensor(mg, "output.weight");
        if (oh) { ms.head_w_opt = oh->ptr; ms.head_type_opt = oh->ggml_type; }
    }
    ms.head_use_hdmd = eng->hdmd_output ? 1 : 0;

    if (tripi_v2_moe_mtp_init(&ms) == 0) {
        eng->info.has_mtp = true;
        eng->mtp_has_own_head = (ms.head_w_opt != NULL);
    }
}

static bool gguf_has_loopres_tensors(const TriPiGguf *g) {
    if (!g) return false;
    return tripi_gguf_find_tensor(g, "loopres.norm_key.weight")   != NULL ||
           tripi_gguf_find_tensor(g, "loopres.norm_query.weight") != NULL ||
           tripi_gguf_find_tensor(g, "loopres.k_loop.weight")     != NULL ||
           tripi_gguf_find_tensor(g, "loopres.w_pseudo.weight")   != NULL ||
           tripi_gguf_find_tensor(g, "loopres.rel_bias.weight")   != NULL ||
           tripi_gguf_find_tensor(g, "loopres.a_q.weight")        != NULL ||
           tripi_gguf_find_tensor(g, "loopres.b_q.weight")        != NULL;
}

static int init_moe_loopres(TriPiEngine *eng, int nl, int H) {
    const TriPiGguf *g = eng->gguf;
    int64_t num_loops = tripi_gguf_arch_i64(g, "loopres.num_loops", 0);
    bool has_tensors = gguf_has_loopres_tensors(g);
    if (num_loops < 2) {
        if (has_tensors) {
            fprintf(stderr,
                    "tripi_engine: error: GGUF contains loopres.* tensors but loopres.num_loops=%lld (<2); "
                    "refusing to silently skip LoopRes pass\n",
                    (long long)num_loops);
            return -1;
        }
        return 0;
    }

    int64_t max_loops       = tripi_gguf_arch_i64(g, "loopres.max_loops", num_loops);
    if (max_loops < num_loops) max_loops = num_loops;
    int64_t loop_start      = tripi_gguf_arch_i64(g, "loopres.loop_start", -1);
    int64_t loop_end        = tripi_gguf_arch_i64(g, "loopres.loop_end", -1);
    int64_t window          = tripi_gguf_arch_i64(g, "loopres.window", 1);
    bool    include_prelude = tripi_gguf_arch_bool(g, "loopres.include_prelude", true);
    int64_t query_rank      = tripi_gguf_arch_i64(g, "loopres.query_rank", 0);
    bool    exit_attn       = tripi_gguf_arch_bool(g, "loopres.exit_attn", true);
    int64_t num_heads       = tripi_gguf_arch_i64(g, "loopres.num_heads", 1);
    int     gran_loop       = 0;

    const TriPiGgufKv *kv_gran = tripi_gguf_arch_kv(g, "loopres.granularity");
    if (kv_gran) {
        if (kv_gran->vtype != TRIPI_GGUF_TYPE_STRING || !kv_gran->v.str.data) {
            fprintf(stderr, "tripi_engine: error: loopres.granularity must be a string\n");
            return -1;
        }
        if (strcmp(kv_gran->v.str.data, "loop") == 0) {
            gran_loop = 1;
        } else if (strcmp(kv_gran->v.str.data, "superblock") == 0) {
            gran_loop = 0;
        } else {
            fprintf(stderr, "tripi_engine: error: unsupported loopres.granularity='%s'\n", kv_gran->v.str.data);
            return -1;
        }
    }

    if (num_loops > 16 || max_loops > 16 ||
        loop_start < 0 || loop_start >= loop_end || loop_end > nl ||
        ((loop_end - loop_start) % 4) != 0 ||
        window < 0 || query_rank < 0 ||
        num_heads < 1 || (H % (int)num_heads) != 0) {
        fprintf(stderr,
                "tripi_engine: error: invalid LoopRes metadata (R=%lld max=%lld L%lld..%lld nl=%d H=%d heads=%lld q_rank=%lld W=%lld)\n",
                (long long)num_loops, (long long)max_loops, (long long)loop_start, (long long)loop_end,
                nl, H, (long long)num_heads, (long long)query_rank, (long long)window);
        return -1;
    }

    const int64_t num_sb         = (loop_end - loop_start) / 4;
    const int64_t num_sites      = num_sb + (exit_attn ? 1 : 0);
    const int64_t num_pass_slots = (max_loops > 1) ? (max_loops - 1) : 1;
    const int64_t num_key_ids    = 1 + max_loops * num_sb;
    const int64_t num_rel_slots  = 1 + max_loops * num_sb;

    const TriPiGgufTensor *t_nk = tripi_gguf_find_tensor(g, "loopres.norm_key.weight");
    const TriPiGgufTensor *t_kl = tripi_gguf_find_tensor(g, "loopres.k_loop.weight");
    const TriPiGgufTensor *t_wp = tripi_gguf_find_tensor(g, "loopres.w_pseudo.weight");
    const TriPiGgufTensor *t_rb = tripi_gguf_find_tensor(g, "loopres.rel_bias.weight");
    if (!t_nk || !t_kl || !t_wp || !t_rb) {
        fprintf(stderr, "tripi_engine: error: missing required LoopRes router tensors in GGUF\n");
        return -1;
    }
    if (t_nk->ndims != 1 || (int64_t)t_nk->dims[0] != H ||
        t_kl->ndims != 2 || (int64_t)t_kl->dims[0] != H || (int64_t)t_kl->dims[1] != num_key_ids ||
        t_wp->ndims != 3 || (int64_t)t_wp->dims[0] != H || (int64_t)t_wp->dims[1] != num_sites || (int64_t)t_wp->dims[2] != num_pass_slots) {
        fprintf(stderr, "tripi_engine: error: LoopRes core tensor shape mismatch\n");
        return -1;
    }
    bool rb_ok = (t_rb->ndims == 3 &&
                  (int64_t)t_rb->dims[0] == num_rel_slots &&
                  (int64_t)t_rb->dims[1] == num_heads &&
                  (int64_t)t_rb->dims[2] == num_sites) ||
                 (num_heads == 1 && t_rb->ndims == 2 &&
                  (int64_t)t_rb->dims[0] == num_rel_slots &&
                  (int64_t)t_rb->dims[1] == num_sites);
    if (!rb_ok) {
        fprintf(stderr, "tripi_engine: error: loopres.rel_bias.weight shape mismatch\n");
        return -1;
    }

    const TriPiGgufTensor *t_nq = NULL, *t_aq = NULL, *t_bq = NULL;
    if (query_rank > 0) {
        t_nq = tripi_gguf_find_tensor(g, "loopres.norm_query.weight");
        t_aq = tripi_gguf_find_tensor(g, "loopres.a_q.weight");
        t_bq = tripi_gguf_find_tensor(g, "loopres.b_q.weight");
        if (!t_nq || !t_aq || !t_bq) {
            fprintf(stderr, "tripi_engine: error: missing LoopRes query_rank=%lld tensors in GGUF\n", (long long)query_rank);
            return -1;
        }
        if (t_nq->ndims != 1 || (int64_t)t_nq->dims[0] != H ||
            t_aq->ndims != 3 || (int64_t)t_aq->dims[0] != H || (int64_t)t_aq->dims[1] != query_rank || (int64_t)t_aq->dims[2] != num_sites ||
            t_bq->ndims != 3 || (int64_t)t_bq->dims[0] != query_rank || (int64_t)t_bq->dims[1] != H || (int64_t)t_bq->dims[2] != num_sites) {
            fprintf(stderr, "tripi_engine: error: LoopRes query tensor shape mismatch\n");
            return -1;
        }
    }

    TriPiLoopResSpec lrs;
    memset(&lrs, 0, sizeof(lrs));
    lrs.num_loops        = (int32_t)num_loops;
    lrs.max_loops        = (int32_t)max_loops;
    lrs.loop_start       = (int32_t)loop_start;
    lrs.loop_end         = (int32_t)loop_end;
    lrs.window           = (int32_t)window;
    lrs.include_prelude  = include_prelude ? 1 : 0;
    lrs.query_rank       = (int32_t)query_rank;
    lrs.exit_attn        = exit_attn ? 1 : 0;
    lrs.num_heads        = (int32_t)num_heads;
    lrs.granularity_loop = gran_loop;

    lrs.norm_key = keep_f32_tensor(&eng->keep, g, "loopres.norm_key.weight");
    lrs.k_loop   = keep_f32_tensor(&eng->keep, g, "loopres.k_loop.weight");
    lrs.w_pseudo = keep_f32_tensor(&eng->keep, g, "loopres.w_pseudo.weight");
    lrs.rel_bias = keep_f32_tensor(&eng->keep, g, "loopres.rel_bias.weight");
    if (!lrs.norm_key || !lrs.k_loop || !lrs.w_pseudo || !lrs.rel_bias) {
        fprintf(stderr, "tripi_engine: error: failed to allocate LoopRes FP32 router tensors\n");
        return -1;
    }
    if (query_rank > 0) {
        lrs.norm_query = keep_f32_tensor(&eng->keep, g, "loopres.norm_query.weight");
        lrs.a_q        = keep_f32_tensor(&eng->keep, g, "loopres.a_q.weight");
        lrs.b_q        = keep_f32_tensor(&eng->keep, g, "loopres.b_q.weight");
        if (!lrs.norm_query || !lrs.a_q || !lrs.b_q) {
            fprintf(stderr, "tripi_engine: error: failed to allocate LoopRes FP32 query tensors\n");
            return -1;
        }
    }

    if (tripi_v2_moe_set_loopres(&lrs) != 0) {
        fprintf(stderr, "tripi_engine: error: tripi_v2_moe_set_loopres failed\n");
        return -1;
    }

    TriPiLoopResInfo lri;
    tripi_v2_moe_get_loopres_info(&lri);
    eng->info.has_loopres          = true;
    eng->info.loopres_num_loops    = lri.num_loops;
    eng->info.loopres_loop_start   = lri.loop_start;
    eng->info.loopres_loop_end     = lri.loop_end;
    eng->info.loopres_effective_nl = lri.nl_mem;
    if (eng->cfg.log_plan) {
        fprintf(stderr,
                "tripi_engine: LoopRes active (R=%d, max=%d, L%d..%d, effective_layers=%d, heads=%d, q_rank=%d, W=%d, pre=%d, exit=%d, gran=%s)\n",
                lri.num_loops, lri.max_loops, lri.loop_start, lri.loop_end, lri.nl_mem,
                lri.num_heads, lri.query_rank, lri.window, lri.include_prelude, lri.exit_attn,
                lri.granularity_loop ? "loop" : "superblock");
    }
    return 0;
}

static int load_moe_family(TriPiEngine *eng) {
    const TriPiGguf *g = eng->gguf;
    const char *arch = tripi_gguf_arch(g);
    int n_nextn = 0;
    int nl = tripi_gguf_base_block_count(g, &n_nextn);
    bool has_builtin_mtp = (n_nextn > 0 &&
                            tripi_gguf_find_tensor_fmt(g, "blk.%d.nextn.eh_proj.weight", nl) != NULL);
    int H  = (int)tripi_gguf_arch_i64(g, "embedding_length", 0);
    int NH = (int)tripi_gguf_arch_i64(g, "attention.head_count", 0);

    int *nkv_per = (int *)calloc((size_t)nl, sizeof(int));
    int NKV = 0;
    const TriPiGgufKv *kv_nkv = tripi_gguf_arch_kv(g, "attention.head_count_kv");
    if (kv_nkv && kv_nkv->vtype == TRIPI_GGUF_TYPE_ARRAY) {
        for (int l = 0; l < nl && (uint64_t)l < kv_nkv->v.arr.count; l++) {
            nkv_per[l] = (int)tripi_gguf_arr_i64(&kv_nkv->v.arr, (uint64_t)l);
            if (nkv_per[l] > NKV) NKV = nkv_per[l];
        }
    } else {
        NKV = (int)tripi_gguf_arch_i64(g, "attention.head_count_kv", NH);
        for (int l = 0; l < nl; l++) nkv_per[l] = NKV;
    }

    int HD = (int)tripi_gguf_arch_i64(g, "attention.key_length", NH > 0 ? H / NH : 0);
    int NE = (int)tripi_gguf_arch_i64(g, "expert_count", 0);
    int TOPK = (int)tripi_gguf_arch_i64(g, "expert_used_count", 0);
    int leading_dense = (NE == 0) ? nl : (int)tripi_gguf_arch_i64(g, "leading_dense_block_count", 0);
    int dense_ff = (int)tripi_gguf_arch_i64(g, "feed_forward_length", 0);
    int FF = 0;
    const TriPiGgufKv *kv_eff = tripi_gguf_arch_kv(g, "expert_feed_forward_length");
    if (kv_eff && kv_eff->vtype == TRIPI_GGUF_TYPE_ARRAY && kv_eff->v.arr.count > 0) {
        uint64_t idx = (leading_dense >= 0 && (uint64_t)leading_dense < kv_eff->v.arr.count) ? (uint64_t)leading_dense : 0;
        FF = (int)tripi_gguf_arr_i64(&kv_eff->v.arr, idx);
        if (FF <= 0) {
            for (uint64_t i = 0; i < kv_eff->v.arr.count; i++) {
                int v = (int)tripi_gguf_arr_i64(&kv_eff->v.arr, i);
                if (v > 0) { FF = v; break; }
            }
        }
    } else {
        FF = (int)tripi_gguf_arch_i64(g, "expert_feed_forward_length", dense_ff);
    }
    if (FF <= 0) FF = dense_ff;
    int shexp_ff = (int)tripi_gguf_arch_i64(g, "expert_shared_feed_forward_length", 0);
    if (shexp_ff <= 0) {
        int nsh = (int)tripi_gguf_arch_i64(g, "expert_shared_count", 0);
        if (nsh > 0 && FF > 0) shexp_ff = FF * nsh;
    }
    int V = tripi_tok_vocab_size(eng->tok);
    float eps = (float)tripi_gguf_arch_f64(g, "attention.layer_norm_rms_epsilon", 1e-6);
    float theta = (float)tripi_gguf_arch_f64(g, "rope.freq_base", 1000000.0);
    float theta_swa = (float)tripi_gguf_arch_f64(g, "rope.freq_base_swa", theta);
    float exp_scale = (float)tripi_gguf_arch_f64(g, "expert_weights_scale", 1.0);
    int rope_dim = (int)tripi_gguf_arch_i64(g, "rope.dimension_count", 0);
    int fai = (int)tripi_gguf_arch_i64(g, "full_attention_interval", 0);

    int rope_type = 1, pre_attn_router = 0, act_type = 0, router_func = 0, norm_topk = 1, swa_win = 0, attn_q_gated = 0;
    int gdn_nk = 0, gdn_nv = 0, gdn_dk = 0, gdn_dv = 0, gdn_dconv = 0;
    int shortconv_l_cache = 0;
    int num_loops = 1, skip_loop_final_norm = 0;
    int relay_after_layer = -1;
    int router_type = 0, router_hidden = 0;
    const bool is_lfm3     = (strcmp(arch, "lfm3") == 0);
    const bool is_nanbeige = (strcmp(arch, "nanbeige") == 0);
    const bool is_quokka   = (strcmp(arch, "quokka") == 0);
    const bool is_zaya1    = (strcmp(arch, "zaya1") == 0);

    if (strcmp(arch, "smallthinker") == 0) {
        pre_attn_router = 1;
        act_type = 1; /* ReLU */
        int gf = (int)tripi_gguf_arch_i64(g, "expert_gating_func", 1);
        router_func = (gf == 2) ? 1 : 0;
        norm_topk   = (router_func == 1) ? 0 : 1;
        swa_win     = (tripi_gguf_arch_i64(g, "attention.sliding_window", 0) > 0) ? 4096 : 0;
    } else if (strcmp(arch, "lfm2moe") == 0) {
        int gf = (int)tripi_gguf_arch_i64(g, "expert_gating_func", 2);
        router_func = (gf == 2) ? 1 : 0;
        norm_topk   = 1;
    } else if (is_lfm3) {
        attn_q_gated      = 3; /* per-head scalar sigmoid gate [NH, H] */
        shortconv_l_cache = (int)tripi_gguf_arch_i64(g, "shortconv.l_cache", 7);
        swa_win           = (int)tripi_gguf_arch_i64(g, "attention.sliding_window", 256);
        rope_dim          = 0; /* Full HD=128; rope_freqs.weight zeroes tail on full-attn layers */
    } else if (is_nanbeige) {
        rope_type            = 0; /* NORM interleaved RoPE! */
        num_loops            = (int)tripi_gguf_arch_i64(g, "num_loops", 1);
        skip_loop_final_norm = tripi_gguf_arch_bool(g, "skip_loop_final_norm", false) ? 1 : 0;
    } else if (is_zaya1) {
        router_type   = 1; /* Nonlinear cross-layer EDA router with 17th skip-expert class */
        router_hidden = (int)tripi_gguf_arch_i64(g, "router_hidden_size", 256);
        norm_topk     = 0;
    } else if (strcmp(arch, "minicpm5_moe") == 0) {
        attn_q_gated = 2;
        int gf = (int)tripi_gguf_arch_i64(g, "expert_gating_func", 2);
        router_func = (gf == 2) ? 1 : 0;
        norm_topk   = (int)tripi_gguf_arch_i64(g, "expert_weights_norm", 1);
    } else if (strcmp(arch, "qwen35moe") == 0 || strcmp(arch, "qwen35") == 0 || is_quokka) {
        attn_q_gated = 1;
        if (fai <= 0) fai = 4;
        gdn_dconv = (int)tripi_gguf_arch_i64(g, "ssm.conv_kernel", 4);
        gdn_dk    = (int)tripi_gguf_arch_i64(g, "ssm.state_size", 128);
        gdn_nk    = (int)tripi_gguf_arch_i64(g, "ssm.group_count", 16);
        gdn_nv    = (int)tripi_gguf_arch_i64(g, "ssm.time_step_rank", 32);
        int inner = (int)tripi_gguf_arch_i64(g, "ssm.inner_size", gdn_nv * gdn_dk);
        gdn_dv    = (gdn_nv > 0) ? (inner / gdn_nv) : 128;
        if (is_quokka) {
            relay_after_layer = (int)tripi_gguf_arch_i64(g, "relay_after_layer", -1);
        }
    }

    const TriPiGgufKv *kv_swa_pat = is_lfm3 ? tripi_gguf_arch_kv(g, "attention.sliding_window_pattern") : NULL;
    const char *q35_pa = getenv("TRIPI_QWEN35_PACK_ATTN");
    bool q35_auto_pa = (strcmp(arch, "qwen35") == 0 && eng->plan.mem.file_map_bytes > 0 &&
                        eng->plan.mem.file_map_bytes <= (4ULL << 30));
    bool do_pack_attn = (eng->cfg.pack_attn >= 0) ? (eng->cfg.pack_attn != 0) :
                        (q35_pa && q35_pa[0] ? (atoi(q35_pa) != 0) :
                         ((strcmp(arch, "qwen35") != 0 && !is_quokka) || q35_auto_pa));
    bool do_pack_experts = (eng->cfg.pack_experts >= 0) ? (eng->cfg.pack_experts != 0) : (strcmp(arch, "lfm2moe") == 0);
    eng->leading_dense   = leading_dense;
    bool pack_q3k        = (strcmp(arch, "smallthinker") == 0);
    bool do_stream       = (eng->cfg.stream_experts != 0 && NE > 0);

    TriPiMoeLayer *layers = (TriPiMoeLayer *)calloc((size_t)nl, sizeof(TriPiMoeLayer));
    if (!layers) { free(nkv_per); return -1; }
    keep_add(&eng->keep, layers);

    const TriPiGgufKv *kv_hdmd_w = tripi_gguf_find_kv(g, "prism.hadamard.weight_names");
    const char *hdmd_sm = tripi_gguf_get_str(g, "prism.hadamard.sign_mode", "identity");
    bool is_explicit_post = (tripi_gguf_get_i64(g, "prism.hadamard.version", 0) > 0 &&
                             strcmp(hdmd_sm, "explicit-post") == 0);
    int32_t post_w[16];
    int8_t *post_s[16];
    int n_post = 0;
    if (is_explicit_post) {
        const TriPiGgufKv *kv_sw = tripi_gguf_find_kv(g, "prism.hadamard.sign_widths");
        const TriPiGgufKv *kv_sv = tripi_gguf_find_kv(g, "prism.hadamard.sign_values");
        if (kv_sw && kv_sv && kv_sw->vtype == TRIPI_GGUF_TYPE_ARRAY && kv_sv->vtype == TRIPI_GGUF_TYPE_ARRAY) {
            uint64_t off = 0;
            for (uint64_t i = 0; i < kv_sw->v.arr.count && n_post < 16; i++) {
                int w = (int)tripi_gguf_arr_i64(&kv_sw->v.arr, i);
                if (w <= 0 || off + (uint64_t)w > kv_sv->v.arr.count) break;
                int8_t *arr = (int8_t *)malloc((size_t)w);
                if (!arr) break;
                for (int k = 0; k < w; k++) {
                    double v = tripi_gguf_arr_f64(&kv_sv->v.arr, off + (uint64_t)k);
                    arr[k] = (v < 0.0) ? (int8_t)-1 : (int8_t)1;
                }
                off += (uint64_t)w;
                post_w[n_post] = w;
                post_s[n_post] = arr;
                n_post++;
            }
        }
    }
    int n_tq1_jobs = 0;
    int n_iq1m_jobs = 0;
    const char *iq1mf_env = getenv("TRIPI_IQ1M_FAST");
    bool use_iq1m_fast = (!iq1mf_env || !iq1mf_env[0] || atoi(iq1mf_env) != 0);

    PackBatch pbatch;
    pack_batch_init(&pbatch);

#define MAYBE_ADD_IQ1M_RAW(PTR, GTYPE, N_ROWS, K_COLS, DST_P, DST_T) do { \
    if (use_iq1m_fast && (PTR) && (GTYPE) == 29 && ((N_ROWS) % 4) == 0 && ((K_COLS) % 256) == 0) { \
        pack_batch_add(&pbatch, 29, (PTR), (N_ROWS), (K_COLS), 1, 0, (DST_P), (DST_T), NULL); \
        n_iq1m_jobs++; \
    } \
} while (0)

#define MAYBE_ADD_TQ1_SLICE(T_PTR, SLICE_PTR, N_ROWS, K_COLS, DST_P, DST_T) do { \
    if ((T_PTR) && (SLICE_PTR) && (T_PTR)->ggml_type == 34) { \
        const int8_t *_ps = NULL; \
        if (is_explicit_post && kv_hdmd_w && kv_hdmd_w->vtype == TRIPI_GGUF_TYPE_ARRAY && \
            kv_hdmd_w->v.arr.elem_type == TRIPI_GGUF_TYPE_STRING) { \
            bool _found = false; \
            for (uint64_t _hi = 0; _hi < kv_hdmd_w->v.arr.count; _hi++) { \
                const char *_hn = kv_hdmd_w->v.arr.data.strs[_hi].data; \
                if (_hn && strcmp(_hn, (T_PTR)->name) == 0) { _found = true; break; } \
            } \
            if (_found) { \
                int _kw = (K_COLS); \
                for (int _pi = 0; _pi < n_post; _pi++) { if (post_w[_pi] == _kw) { _ps = post_s[_pi]; break; } } \
            } \
        } \
        pack_batch_add_ex(&pbatch, 34, (SLICE_PTR), _ps, (N_ROWS), (K_COLS), 1, 0, (DST_P), (DST_T), NULL); \
        n_tq1_jobs++; \
    } else if ((T_PTR) && (SLICE_PTR) && (T_PTR)->ggml_type == 29) { \
        MAYBE_ADD_IQ1M_RAW((SLICE_PTR), 29, (N_ROWS), (K_COLS), (DST_P), (DST_T)); \
    } \
} while (0)

#define MAYBE_ADD_TQ1(T_PTR, DST_P, DST_T) \
    MAYBE_ADD_TQ1_SLICE((T_PTR), (T_PTR) ? (T_PTR)->ptr : NULL, (T_PTR) ? (int)(T_PTR)->dims[1] : 0, (T_PTR) ? (int)(T_PTR)->dims[0] : 0, (DST_P), (DST_T))

    for (int l = 0; l < nl; l++) {
        TriPiMoeLayer *L = &layers[l];
        L->attn_norm = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.attn_norm.weight", l);
        L->ffn_norm  = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_norm.weight", l);
        if (L->ffn_norm) {
            L->post_attn_norm = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.post_attention_norm.weight", l);
            L->post_ffw_norm  = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.post_ffw_norm.weight", l);
        } else {
            L->ffn_norm = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.post_attention_norm.weight", l);
        }
        L->q_norm = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.attn_q_norm.weight", l);
        L->k_norm = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.attn_k_norm.weight", l);

        bool is_gdn = ((strcmp(arch, "qwen35moe") == 0 || strcmp(arch, "qwen35") == 0 || is_quokka) &&
                       ((l + 1) % fai != 0));
        if (nkv_per[l] == 0) {
            L->is_conv = 1;
            const TriPiGgufTensor *ti = tripi_gguf_find_tensor_fmt(g, "blk.%d.shortconv.in_proj.weight", l);
            const TriPiGgufTensor *to = tripi_gguf_find_tensor_fmt(g, "blk.%d.shortconv.out_proj.weight", l);
            if (!ti || !to) { pack_batch_abort(&pbatch); free(nkv_per); return -1; }
            L->wq = ti->ptr; L->tq = ti->ggml_type;
            L->wo = to->ptr; L->to = to->ggml_type;
            if (do_pack_attn) {
                if (ti->ggml_type != 29) pack_batch_add(&pbatch, ti->ggml_type, ti->ptr, (int)ti->dims[1], (int)ti->dims[0], 1, 0, &L->wq_pf, &L->tq_pf, NULL);
                if (to->ggml_type != 29) pack_batch_add(&pbatch, to->ggml_type, to->ptr, (int)to->dims[1], (int)to->dims[0], 1, 0, &L->wo_pf, &L->to_pf, NULL);
            }
            L->conv_w = keep_f32_t_fmt(&eng->keep, g, "blk.%d.shortconv.conv.weight", l);
        } else if (is_gdn) {
            L->is_conv = 2;
            const int gdn_c = 2 * gdn_nk * gdn_dk + gdn_nv * gdn_dv;
            const int gdn_z = gdn_nv * gdn_dv;
            const TriPiGgufTensor *tqkv = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_qkv.weight", l);
            const TriPiGgufTensor *tgat = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_gate.weight", l);
            const TriPiGgufTensor *tqz  = (!tqkv || !tgat) ? tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_qkv_gate.weight", l) : NULL;
            const TriPiGgufTensor *tout = tripi_gguf_find_tensor_fmt(g, "blk.%d.ssm_out.weight", l);
            const TriPiGgufTensor *ta   = tripi_gguf_find_tensor_fmt(g, "blk.%d.ssm_alpha.weight", l);
            const TriPiGgufTensor *tb   = tripi_gguf_find_tensor_fmt(g, "blk.%d.ssm_beta.weight", l);
            const TriPiGgufTensor *tba  = (!ta || !tb) ? tripi_gguf_find_tensor_fmt(g, "blk.%d.ssm_beta_alpha.weight", l) : NULL;
            if (((!tqkv || !tgat) && (!tqz || tqz->ndims != 2 || (int)tqz->dims[0] != H || (int)tqz->dims[1] != gdn_c + gdn_z)) ||
                !tout ||
                ((!ta || !tb) && (!tba || tba->ndims != 2 || (int)tba->dims[0] != H || (int)tba->dims[1] != 2 * gdn_nv))) {
                pack_batch_abort(&pbatch); for (int _pi = 0; _pi < n_post; _pi++) free(post_s[_pi]); free(nkv_per); return -1;
            }
            if (tqkv && tgat) {
                L->wq = tqkv->ptr; L->tq = tqkv->ggml_type;
                L->wk = tgat->ptr; L->tk = tgat->ggml_type;
                MAYBE_ADD_TQ1(tqkv, &L->wq, &L->tq);
                MAYBE_ADD_TQ1(tgat, &L->wk, &L->tk);
            } else {
                L->wq = tqz->ptr; L->tq = tqz->ggml_type;
                L->wk = tqz->ptr + (size_t)gdn_c * (size_t)tqz->row_bytes; L->tk = tqz->ggml_type;
                MAYBE_ADD_TQ1_SLICE(tqz, L->wq, gdn_c, H, &L->wq, &L->tq);
                MAYBE_ADD_TQ1_SLICE(tqz, L->wk, gdn_z, H, &L->wk, &L->tk);
            }
            L->wo = tout->ptr; L->to = tout->ggml_type;
            MAYBE_ADD_TQ1(tout, &L->wo, &L->to);
            if (do_pack_attn) {
                int k_in = (int)(tqkv ? tqkv->dims[0] : tqz->dims[0]);
                int t_q = tqkv ? tqkv->ggml_type : tqz->ggml_type;
                int t_k = tgat ? tgat->ggml_type : tqz->ggml_type;
                if (t_q != 29) pack_batch_add(&pbatch, t_q, L->wq, gdn_c, k_in, 1, 0, &L->wq_pf, &L->tq_pf, NULL);
                if (t_k != 29) pack_batch_add(&pbatch, t_k, L->wk, gdn_z, k_in, 1, 0, &L->wk_pf, &L->tk_pf, NULL);
                if (tout->ggml_type != 29) pack_batch_add(&pbatch, tout->ggml_type, tout->ptr, (int)tout->dims[1], (int)tout->dims[0], 1, 0, &L->wo_pf, &L->to_pf, NULL);
            }
            L->conv_w      = keep_f32_t_fmt(&eng->keep, g, "blk.%d.ssm_conv1d.weight", l);
            if (ta && tb) {
                L->ssm_alpha_w = ta->ptr; L->t_alpha = ta->ggml_type;
                L->ssm_beta_w  = tb->ptr; L->t_beta  = tb->ggml_type;
                MAYBE_ADD_TQ1(ta, &L->ssm_alpha_w, &L->t_alpha);
                MAYBE_ADD_TQ1(tb, &L->ssm_beta_w,  &L->t_beta);
            } else {
                L->ssm_beta_w  = tba->ptr; L->t_beta = tba->ggml_type;
                L->ssm_alpha_w = tba->ptr + (size_t)gdn_nv * (size_t)tba->row_bytes; L->t_alpha = tba->ggml_type;
                MAYBE_ADD_TQ1_SLICE(tba, L->ssm_beta_w,  gdn_nv, H, &L->ssm_beta_w,  &L->t_beta);
                MAYBE_ADD_TQ1_SLICE(tba, L->ssm_alpha_w, gdn_nv, H, &L->ssm_alpha_w, &L->t_alpha);
            }
            L->ssm_a       = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ssm_a", l);
            L->ssm_dt_bias = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ssm_dt.bias", l);
            L->ssm_norm    = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ssm_norm.weight", l);
        } else {
            L->is_conv = is_zaya1 ? 3 : 0;
            const TriPiGgufTensor *tq = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_q.weight", l);
            const TriPiGgufTensor *tk = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_k.weight", l);
            const TriPiGgufTensor *tv = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_v.weight", l);
            const TriPiGgufTensor *to = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_output.weight", l);
            if (!tq || !tk || !tv || !to) { pack_batch_abort(&pbatch); free(nkv_per); return -1; }
            L->wq = tq->ptr; L->tq = tq->ggml_type;
            L->wk = tk->ptr; L->tk = tk->ggml_type;
            L->wv = tv->ptr; L->tv = tv->ggml_type;
            L->wo = to->ptr; L->to = to->ggml_type;
            MAYBE_ADD_TQ1(tq, &L->wq, &L->tq);
            MAYBE_ADD_TQ1(tk, &L->wk, &L->tk);
            MAYBE_ADD_TQ1(tv, &L->wv, &L->tv);
            MAYBE_ADD_TQ1(to, &L->wo, &L->to);
            const TriPiGgufTensor *tag = (attn_q_gated == 2 || attn_q_gated == 3)
                                       ? tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_gate.weight", l) : NULL;
            if ((attn_q_gated == 2 || attn_q_gated == 3) && !tag) {
                pack_batch_abort(&pbatch);
                for (int _pi = 0; _pi < n_post; _pi++) free(post_s[_pi]);
                free(nkv_per);
                return -1;
            }
            if (tag) { L->wattn_gate = tag->ptr; L->tattn_gate = tag->ggml_type; MAYBE_ADD_TQ1(tag, &L->wattn_gate, &L->tattn_gate); }
            if (is_zaya1) {
                L->conv_w         = keep_f32_t_fmt(&eng->keep, g, "blk.%d.ssm_conv1d.weight", l);
                L->cca_conv_dw_b  = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ssm_conv1d.bias", l);
                L->cca_conv_grp_w = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.cca_conv_grp.weight", l);
                L->cca_conv_grp_b = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.cca_conv_grp.bias", l);
                L->cca_temp       = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.cca_temp.weight", l);
                L->attn_res_hs    = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.attn_res_scale_hs.weight", l);
                L->attn_res_s     = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.attn_resid_scale.weight", l);
                L->attn_res_b     = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.attn_resid_scale.bias", l);
                L->ffn_res_hs     = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_res_scale_hs.weight", l);
                L->ffn_res_s      = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_resid_scale.weight", l);
                L->ffn_res_b      = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_resid_scale.bias", l);
                if (!L->conv_w || !L->cca_conv_grp_w) {
                    pack_batch_abort(&pbatch);
                    for (int _pi = 0; _pi < n_post; _pi++) free(post_s[_pi]);
                    free(nkv_per);
                    return -1;
                }
            }
            if (pack_q3k) {
                if (tq->ggml_type == 11) pack_batch_add(&pbatch, 11, tq->ptr, (int)tq->dims[1], (int)tq->dims[0], 1, 0, &L->wq, &L->tq, NULL);
                if (tk->ggml_type == 11) pack_batch_add(&pbatch, 11, tk->ptr, (int)tk->dims[1], (int)tk->dims[0], 1, 0, &L->wk, &L->tk, NULL);
                if (tv->ggml_type == 11) pack_batch_add(&pbatch, 11, tv->ptr, (int)tv->dims[1], (int)tv->dims[0], 1, 0, &L->wv, &L->tv, NULL);
                if (to->ggml_type == 11) pack_batch_add(&pbatch, 11, to->ptr, (int)to->dims[1], (int)to->dims[0], 1, 0, &L->wo, &L->to, NULL);
            }
            if (do_pack_attn) {
                if (tq->ggml_type != 11 && tq->ggml_type != 29) pack_batch_add(&pbatch, tq->ggml_type, tq->ptr, (int)tq->dims[1], (int)tq->dims[0], 1, 0, &L->wq_pf, &L->tq_pf, NULL);
                if (tk->ggml_type != 11 && tk->ggml_type != 29) pack_batch_add(&pbatch, tk->ggml_type, tk->ptr, (int)tk->dims[1], (int)tk->dims[0], 1, 0, &L->wk_pf, &L->tk_pf, NULL);
                if (tv->ggml_type != 11 && tv->ggml_type != 29) pack_batch_add(&pbatch, tv->ggml_type, tv->ptr, (int)tv->dims[1], (int)tv->dims[0], 1, 0, &L->wv_pf, &L->tv_pf, NULL);
                if (to->ggml_type != 11 && to->ggml_type != 29) pack_batch_add(&pbatch, to->ggml_type, to->ptr, (int)to->dims[1], (int)to->dims[0], 1, 0, &L->wo_pf, &L->to_pf, NULL);
                if (tag && tag->ggml_type != 11 && tag->ggml_type != 29) pack_batch_add(&pbatch, tag->ggml_type, tag->ptr, (int)tag->dims[1], (int)tag->dims[0], 1, 0, &L->wattn_gate_pf, &L->tattn_gate_pf, NULL);
            }
        }

        if (l < leading_dense) {
            L->is_dense_ffn = 1;
            const TriPiGgufTensor *tg = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_gate.weight", l);
            const TriPiGgufTensor *tu = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_up.weight", l);
            const TriPiGgufTensor *td = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_down.weight", l);
            if (!tg || !tu || !td) { pack_batch_abort(&pbatch); free(nkv_per); return -1; }
            L->wgate_exps = tg->ptr; L->tgate = tg->ggml_type;
            L->wup_exps   = tu->ptr; L->tup   = tu->ggml_type;
            L->wdown_exps = td->ptr; L->tdown = td->ggml_type;
            MAYBE_ADD_TQ1(tg, &L->wgate_exps, &L->tgate);
            MAYBE_ADD_TQ1(tu, &L->wup_exps,   &L->tup);
            MAYBE_ADD_TQ1(td, &L->wdown_exps, &L->tdown);
            if (do_pack_attn && strcmp(arch, "qwen35") != 0 && !is_quokka) {
                if (tg->ggml_type != 29) pack_batch_add(&pbatch, tg->ggml_type, tg->ptr, (int)tg->dims[1], (int)tg->dims[0], 1, 0, &L->wgate_pf_exps, &L->tgate_pf, NULL);
                if (tu->ggml_type != 29) pack_batch_add(&pbatch, tu->ggml_type, tu->ptr, (int)tu->dims[1], (int)tu->dims[0], 1, 0, &L->wup_pf_exps,   &L->tup_pf,   NULL);
                if (td->ggml_type != 29) pack_batch_add(&pbatch, td->ggml_type, td->ptr, (int)td->dims[1], (int)td->dims[0], 1, 0, &L->wdown_pf_exps, &L->tdown_pf, NULL);
            }
            L->ff_exp = dense_ff;
        } else {
            L->is_dense_ffn = 0;
            L->router_w    = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_gate_inp.weight", l);
            L->router_bias = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.exp_probs_b.bias", l);
            if (is_zaya1) {
                L->router_inp_b = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_gate_inp.bias", l);
                L->router_eda   = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_router_eda.weight", l);
                L->router_norm  = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_router_norm.weight", l);
                L->router_fc1_w = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_router_fc1.weight", l);
                L->router_fc1_b = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_router_fc1.bias", l);
                L->router_fc2_w = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_router_fc2.weight", l);
                L->router_fc2_b = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_router_fc2.bias", l);
                L->router_out_w = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_router_out.weight", l);
                if (!L->router_w || !L->router_norm || !L->router_fc1_w || !L->router_fc2_w || !L->router_out_w) {
                    pack_batch_abort(&pbatch);
                    for (int _pi = 0; _pi < n_post; _pi++) free(post_s[_pi]);
                    free(nkv_per);
                    return -1;
                }
            }
            const TriPiGgufTensor *tg  = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_gate_exps.weight", l);
            const TriPiGgufTensor *tu  = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_up_exps.weight", l);
            const TriPiGgufTensor *tgu = (!tg || !tu) ? tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_gate_up_exps.weight", l) : NULL;
            const TriPiGgufTensor *td  = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_down_exps.weight", l);
            if (((!tg || !tu) && !tgu) || !td) { pack_batch_abort(&pbatch); free(nkv_per); return -1; }
            if (tgu) {
                if ((int)tgu->dims[0] != H || (int)tgu->dims[1] != 2 * FF || (int)tgu->dims[2] != NE ||
                    (int)td->dims[0] != FF || (int)td->dims[1] != H || (int)td->dims[2] != NE) {
                    fprintf(stderr, "tripi_engine: layer %d fused gate_up expert shape mismatch (expected H=%d 2*FF=%d NE=%d)\n",
                            l, H, 2 * FF, NE);
                    pack_batch_abort(&pbatch);
                    free(nkv_per);
                    return -1;
                }
                L->tgate = tgu->ggml_type; L->tup = tgu->ggml_type; L->tdown = td->ggml_type;
                L->gate_stride = tgu->nbytes / (uint64_t)NE;
                L->up_stride   = tgu->nbytes / (uint64_t)NE;
                L->down_stride = td->nbytes  / (uint64_t)NE;
                if (do_stream) {
                    L->wgate_exps = L->wup_exps = L->wdown_exps = NULL;
                } else {
                    L->wgate_exps = tgu->ptr;
                    L->wup_exps   = tgu->ptr + (size_t)FF * (size_t)tgu->row_bytes;
                    L->wdown_exps = td->ptr;
                    if (do_pack_experts) {
                        if (tgu->ggml_type != 29) {
                            pack_batch_add(&pbatch, tgu->ggml_type, L->wgate_exps, FF, H, NE, (size_t)L->gate_stride, &L->wgate_pf_exps, &L->tgate_pf, &L->gate_pf_stride);
                            pack_batch_add(&pbatch, tgu->ggml_type, L->wup_exps,   FF, H, NE, (size_t)L->up_stride,   &L->wup_pf_exps,   &L->tup_pf,   &L->up_pf_stride);
                        }
                        if (td->ggml_type != 29) {
                            pack_batch_add(&pbatch, td->ggml_type, td->ptr, H, FF, NE, (size_t)L->down_stride, &L->wdown_pf_exps, &L->tdown_pf, &L->down_pf_stride);
                        }
                    }
                }
            } else {
                if ((int)tg->dims[0] != H || (int)tg->dims[1] != FF || (int)tg->dims[2] != NE ||
                    (int)tu->dims[0] != H || (int)tu->dims[1] != FF || (int)tu->dims[2] != NE ||
                    (int)td->dims[0] != FF || (int)td->dims[1] != H || (int)td->dims[2] != NE) {
                    fprintf(stderr, "tripi_engine: layer %d expert tensor shape mismatch (expected H=%d FF=%d NE=%d)\n",
                            l, H, FF, NE);
                    pack_batch_abort(&pbatch);
                    free(nkv_per);
                    return -1;
                }
                L->tgate = tg->ggml_type; L->tup = tu->ggml_type; L->tdown = td->ggml_type;
                L->gate_stride = tg->nbytes / (uint64_t)NE;
                L->up_stride   = tu->nbytes / (uint64_t)NE;
                L->down_stride = td->nbytes / (uint64_t)NE;
                if (do_stream) {
                    L->wgate_exps = L->wup_exps = L->wdown_exps = NULL;
                } else if (pack_q3k && tg->ggml_type == 11 && tu->ggml_type == 11 && td->ggml_type == 11) {
                    L->wgate_exps = tg->ptr; L->wup_exps = tu->ptr; L->wdown_exps = td->ptr;
                    pack_batch_add(&pbatch, 11, tg->ptr, (int)tg->dims[1], (int)tg->dims[0], NE, (size_t)L->gate_stride, &L->wgate_exps, &L->tgate, &L->gate_stride);
                    pack_batch_add(&pbatch, 11, tu->ptr, (int)tu->dims[1], (int)tu->dims[0], NE, (size_t)L->up_stride,   &L->wup_exps,   &L->tup,   &L->up_stride);
                    pack_batch_add(&pbatch, 11, td->ptr, (int)td->dims[1], (int)td->dims[0], NE, (size_t)L->down_stride, &L->wdown_exps, &L->tdown, &L->down_stride);
                } else {
                    L->wgate_exps = tg->ptr; L->wup_exps = tu->ptr; L->wdown_exps = td->ptr;
                    if (do_pack_experts) {
                        if (tg->ggml_type != 29) pack_batch_add(&pbatch, tg->ggml_type, tg->ptr, (int)tg->dims[1], (int)tg->dims[0], NE, (size_t)L->gate_stride, &L->wgate_pf_exps, &L->tgate_pf, &L->gate_pf_stride);
                        if (tu->ggml_type != 29) pack_batch_add(&pbatch, tu->ggml_type, tu->ptr, (int)tu->dims[1], (int)tu->dims[0], NE, (size_t)L->up_stride,   &L->wup_pf_exps,   &L->tup_pf,   &L->up_pf_stride);
                        if (td->ggml_type != 29) pack_batch_add(&pbatch, td->ggml_type, td->ptr, (int)td->dims[1], (int)td->dims[0], NE, (size_t)L->down_stride, &L->wdown_pf_exps, &L->tdown_pf, &L->down_pf_stride);
                    }
                }
            }
            L->ff_exp = FF;
        }

        const TriPiGgufTensor *sg = (shexp_ff > 0) ? tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_gate_shexp.weight", l) : NULL;
        if (sg) {
            const TriPiGgufTensor *su = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_up_shexp.weight", l);
            const TriPiGgufTensor *sd = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_down_shexp.weight", l);
            L->shexp_ff       = shexp_ff;
            L->shexp_gate_inp = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_gate_inp_shexp.weight", l);
            L->wshexp_gate = sg->ptr; L->tshexp_gate = sg->ggml_type;
            L->wshexp_up   = su->ptr; L->tshexp_up   = su->ggml_type;
            L->wshexp_down = sd->ptr; L->tshexp_down = sd->ggml_type;
            if (do_pack_attn) {
                if (sg->ggml_type != 29) pack_batch_add(&pbatch, sg->ggml_type, sg->ptr, (int)sg->dims[1], (int)sg->dims[0], 1, 0, &L->wshexp_gate_pf, &L->tshexp_gate_pf, NULL);
                if (su->ggml_type != 29) pack_batch_add(&pbatch, su->ggml_type, su->ptr, (int)su->dims[1], (int)su->dims[0], 1, 0, &L->wshexp_up_pf,   &L->tshexp_up_pf,   NULL);
                if (sd->ggml_type != 29) pack_batch_add(&pbatch, sd->ggml_type, sd->ptr, (int)sd->dims[1], (int)sd->dims[0], 1, 0, &L->wshexp_down_pf, &L->tshexp_down_pf, NULL);
            }
        }

        if (is_lfm3 && swa_win > 0 && kv_swa_pat && kv_swa_pat->vtype == TRIPI_GGUF_TYPE_ARRAY && (uint64_t)l < kv_swa_pat->v.arr.count) {
            L->is_swa = (tripi_gguf_arr_i64(&kv_swa_pat->v.arr, (uint64_t)l) != 0) ? 1 : 0;
        } else {
            L->is_swa = (strcmp(arch, "smallthinker") == 0 && swa_win > 0 && (l % 4 != 3)) ? 1 : 0;
        }
        L->use_rope = 1;
    }
#undef MAYBE_ADD_TQ1
#undef MAYBE_ADD_TQ1_SLICE
#undef MAYBE_ADD_IQ1M_RAW
    pack_batch_run_and_free(&pbatch, &eng->keep, eng->cfg.n_threads, eng->model_fp,
                            &eng->cpu_pack_cache, &eng->info.load_timers);
    for (int _pi = 0; _pi < n_post; _pi++) free(post_s[_pi]);
    if (n_tq1_jobs > 0 || n_iq1m_jobs > 0) {
        /* Release raw TQ1_0 / IQ1_M page cache pages now that lossless packed tensors are active */
        uint64_t nt_g = tripi_gguf_num_tensors(g);
        for (uint64_t ti = 0; ti < nt_g; ti++) {
            const TriPiGgufTensor *tt = tripi_gguf_tensor_at(g, ti);
            if (!tt) continue;
            if ((n_tq1_jobs > 0 && tt->ggml_type == 34) || (n_iq1m_jobs > 0 && tt->ggml_type == 29)) {
                tripi_gguf_fadvise_tensor(g, tt, 4);
            }
        }
    }
    free(nkv_per);

    const TriPiGgufTensor *emb = tripi_gguf_find_tensor(g, "token_embd.weight");
    const TriPiGgufTensor *out = tripi_gguf_find_tensor(g, "output.weight");
    if (!out) out = emb;
    float *onorm = keep_f32_tensor(&eng->keep, g, "output_norm.weight");
    if (!onorm) onorm = keep_f32_tensor(&eng->keep, g, "token_embd_norm.weight");
    if (!emb || !out || !onorm) return -1;

    TriPiMoeSpec *sp = &eng->moe_spec;
    memset(sp, 0, sizeof(*sp));
    sp->nl = nl; sp->H = H; sp->NH = NH; sp->NKV = NKV; sp->HD = HD;
    sp->NE = NE; sp->TOPK = TOPK; sp->FF = FF; sp->vocab = V; sp->tmax = eng->cfg.tmax;
    sp->rope_type = rope_type; sp->pre_attn_router = pre_attn_router;
    sp->act_type = act_type; sp->norm_topk_prob = norm_topk; sp->router_func = router_func;
    sp->swa_window = swa_win; sp->rope_dim = rope_dim; sp->attn_q_gated = attn_q_gated;
    sp->gdn_nk = gdn_nk; sp->gdn_nv = gdn_nv; sp->gdn_dk = gdn_dk; sp->gdn_dv = gdn_dv; sp->gdn_dconv = gdn_dconv;
    sp->shortconv_l_cache = shortconv_l_cache;
    sp->num_loops = num_loops;
    sp->skip_loop_final_norm = skip_loop_final_norm;
    sp->relay_after_layer = relay_after_layer;
    if (relay_after_layer >= 0) {
        const TriPiGgufTensor *t_rw = tripi_gguf_find_tensor(g, "relay.weight");
        if (!t_rw || (int)t_rw->dims[0] != H || (int)t_rw->dims[1] != H) {
            fprintf(stderr, "tripi_engine: error: missing or invalid relay.weight for arch=%s\n", arch);
            return -1;
        }
        sp->relay_w    = t_rw->ptr;
        sp->relay_type = t_rw->ggml_type;
        sp->relay_b    = keep_f32_tensor(&eng->keep, g, "relay.bias");
    }
    sp->router_type   = router_type;
    sp->router_hidden = router_hidden;
    if (is_lfm3) {
        sp->rope_freq_factors = keep_f32_tensor(&eng->keep, g, "rope_freqs.weight");
    }
    if (is_zaya1) {
        sp->res_scale_in_w = keep_f32_tensor(&eng->keep, g, "res_scale_in.weight");
        sp->res_scale_in_b = keep_f32_tensor(&eng->keep, g, "res_scale_in.bias");
    }
    sp->eps = eps; sp->rope_theta = theta; sp->rope_theta_swa = theta_swa;
    sp->expert_weights_scale = exp_scale;
    sp->tok_embd = emb->ptr; sp->tok_embd_type = emb->ggml_type;
    sp->out_norm = onorm;
    sp->output_w = out->ptr; sp->output_type = out->ggml_type;
    if ((pack_q3k || out->ggml_type == 11) && out->ggml_type == 11 && (out->dims[1] % 4 == 0) && (out->dims[0] % 256 == 0)) {
        size_t osz = (size_t)(out->dims[1] / 4) * (size_t)(out->dims[0] / 256) * 464u;
        uint8_t *ob = (uint8_t *)aligned64_alloc(osz);
        if (ob) {
            tripi_v2_pack_q3k_to_q3kfast(out->ptr, (int)out->dims[1], (int)out->dims[0], ob);
            keep_add(&eng->keep, ob);
            sp->output_w = ob;
            sp->output_type = TRIPI_FMT_Q3K_FAST;
        }
    }
    sp->layers = layers;

    tripi_v2_moe_set_next_kv_config(eng->cfg.kv_type, eng->cfg.kv_window, eng->cfg.kv_sinks);
    if (tripi_v2_moe_init(sp) != 0) return -1;
    eng->info.family = TRIPI_FAMILY_MOE;

    init_moe_hadamard(eng, nl);
    if (init_moe_loopres(eng, nl, H) != 0) return -1;
    if (eng->cfg.load_mtp && (has_builtin_mtp || (eng->cfg.mtp_gguf_path && eng->cfg.mtp_gguf_path[0]))) {
        init_moe_mtp(eng, nl);
    }

    if (do_stream) {
        if (init_stream_store(eng, nl, NE, false) != 0) return -1;
        tripi_v2_moe_set_stream_store(eng->stream_store, eng->cfg.prefetch_mode, 1);
        tripi_gguf_fadvise_dontneed_all(g);
    }

    eng->out_norm_ref = onorm;
    eng->eps = eps;
    eng->HC = 1;
    eng->info.family = TRIPI_FAMILY_MOE;
    eng->info.nl = nl; eng->info.H = H; eng->info.NH = NH; eng->info.NKV = NKV;
    eng->info.HD = HD; eng->info.NE = NE; eng->info.TOPK = TOPK; eng->info.FF = FF;
    eng->info.vocab = V; eng->info.tmax = eng->cfg.tmax;
    eng->info.num_loops = num_loops;
    eng->info.kv_type  = tripi_v2_moe_get_kv_type();
    eng->info.kv_bytes = tripi_v2_moe_get_kv_bytes();
    for (int l = 0; l < nl; l++) {
        if (layers[l].is_conv != 0) { eng->info.has_recurrent = true; break; }
    }

    eng->model_nl = nl;
    eng->layer_to_wbuf = (int32_t *)aligned64_alloc((size_t)nl * sizeof(int32_t));
    eng->wbuf_to_layer = (int32_t *)aligned64_alloc((size_t)(nl > 0 ? nl : 1) * sizeof(int32_t));
    if (eng->layer_to_wbuf && eng->wbuf_to_layer) {
        keep_add(&eng->keep, eng->layer_to_wbuf);
        keep_add(&eng->keep, eng->wbuf_to_layer);
        int nw = 0;
        for (int l = 0; l < nl; l++) {
            if (layers[l].is_dense_ffn || NE <= 0) {
                eng->layer_to_wbuf[l] = -1;
            } else {
                eng->layer_to_wbuf[l] = nw;
                eng->wbuf_to_layer[nw] = l;
                nw++;
            }
        }
        eng->n_expert_layers = nw;
    }

    if (eng->cfg.gpu_head_frac > 0.0f) init_gpu_head(eng, out, eng->cfg.gpu_head_frac);
    return 0;
}

static int load_qwen4(TriPiEngine *eng) {
    const TriPiGguf *g = eng->gguf;
    int n_mtp = 0;
    int nl = tripi_gguf_base_block_count(g, &n_mtp);
    if (nl <= 0) nl = 40;
    int has_mtp = (eng->cfg.load_mtp && n_mtp >= 1 &&
                   tripi_gguf_find_tensor_fmt(g, "blk.%d.nextn.eh_proj.weight", nl) != NULL) ? 1 : 0;

    int H = (int)tripi_gguf_arch_i64(g, "embedding_length", 2048);
    int HC = (int)tripi_gguf_arch_i64(g, "hyper_connection.count", 4);
    int HC_LR = (int)tripi_gguf_arch_i64(g, "hyper_connection.low_rank", 256);
    int NH = (int)tripi_gguf_arch_i64(g, "attention.head_count", 16);
    int NKV = (int)tripi_gguf_arch_i64(g, "attention.head_count_kv", 2);
    int HD = (int)tripi_gguf_arch_i64(g, "attention.key_length", 256);
    int rope_dim = (int)tripi_gguf_arch_i64(g, "rope.dimension_count", 64);
    int NE = (int)tripi_gguf_arch_i64(g, "expert_count", 256);
    int TOPK = (int)tripi_gguf_arch_i64(g, "expert_used_count", 8);
    int FF = (int)tripi_gguf_arch_i64(g, "expert_feed_forward_length", 512);
    int shexp_ff = (int)tripi_gguf_arch_i64(g, "expert_shared_feed_forward_length", 512);
    float eps = (float)tripi_gguf_arch_f64(g, "attention.layer_norm_rms_epsilon", 1e-6);
    float theta = (float)tripi_gguf_arch_f64(g, "rope.freq_base", 10000000.0);

    int gdn_nk = (int)tripi_gguf_arch_i64(g, "ssm.group_count", 16);
    int gdn_nv = (int)tripi_gguf_arch_i64(g, "ssm.time_step_rank", 32);
    int gdn_dk = (int)tripi_gguf_arch_i64(g, "ssm.state_size", 128);
    int gdn_dconv = (int)tripi_gguf_arch_i64(g, "ssm.conv_kernel", 4);

    int idx_nh = (int)tripi_gguf_arch_i64(g, "attention.indexer.head_count", 4);
    int idx_hd = (int)tripi_gguf_arch_i64(g, "attention.indexer.key_length", 128);
    int idx_topk = (int)tripi_gguf_arch_i64(g, "attention.indexer.top_k", 2048);

    const TriPiGgufKv *kv_cr = tripi_gguf_arch_kv(g, "attention.compress_ratios");
    int idx_kpool = 4;
    if (kv_cr && kv_cr->vtype == TRIPI_GGUF_TYPE_ARRAY) {
        idx_kpool = 0;
        for (uint64_t i = 0; i < kv_cr->v.arr.count; i++) {
            int v = (int)tripi_gguf_arr_i64(&kv_cr->v.arr, i);
            if (v > idx_kpool) idx_kpool = v;
        }
        if (idx_kpool <= 0) idx_kpool = 4;
    }

    int rec_list[128] = {0};
    const TriPiGgufKv *kv_rec = tripi_gguf_arch_kv(g, "attention.recurrent_layers");
    if (kv_rec && kv_rec->vtype == TRIPI_GGUF_TYPE_ARRAY) {
        for (uint64_t i = 0; i < kv_rec->v.arr.count && i < 128; i++) {
            rec_list[i] = tripi_gguf_arr_i64(&kv_rec->v.arr, i) ? 1 : 0;
        }
    } else {
        int fai = (int)tripi_gguf_arch_i64(g, "full_attention_interval", 4);
        for (int l = 0; l < nl && l < 128; l++) rec_list[l] = ((l + 1) % fai != 0) ? 1 : 0;
    }

    int ple_mask[128] = {0};
    const TriPiGgufKv *kv_ple = tripi_gguf_arch_kv(g, "ple.layers");
    if (kv_ple && kv_ple->vtype == TRIPI_GGUF_TYPE_ARRAY) {
        for (uint64_t i = 0; i < kv_ple->v.arr.count; i++) {
            int pl = (int)tripi_gguf_arr_i64(&kv_ple->v.arr, i);
            if (pl >= 0 && pl < 128) ple_mask[pl] = 1;
        }
    }

    const TriPiGgufTensor *emb = tripi_gguf_find_tensor(g, "token_embd.weight");
    const TriPiGgufTensor *out = tripi_gguf_find_tensor(g, "output.weight");
    if (!out) out = emb;
    const TriPiGgufTensor *ple_t = tripi_gguf_find_tensor(g, "per_layer_token_embd.weight");
    if (!emb || !out || !ple_t) return -1;
    tripi_gguf_fadvise_tensor(g, ple_t, POSIX_FADV_RANDOM);
    int V = (int)emb->dims[1];

    float ple_scale = 1.0f;
    if (tripi_gguf_find_tensor(g, "per_layer_token_embd.scale")) {
        float *ps = tripi_gguf_alloc_f32(g, "per_layer_token_embd.scale", NULL);
        if (ps) { ple_scale = ps[0]; free(ps); }
    }

    bool do_pack = (eng->cfg.pack_attn > 0);
    bool do_stream = (eng->cfg.stream_experts != 0);
    int n_all = nl + has_mtp;
    TriPiQ4Layer *layers = (TriPiQ4Layer *)calloc((size_t)n_all, sizeof(TriPiQ4Layer));
    if (!layers) return -1;
    keep_add(&eng->keep, layers);

    for (int l = 0; l < n_all; l++) {
        TriPiQ4Layer *L = &layers[l];
        /* HC Attn */
        L->hc_attn_norm = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.hc_attn_norm.weight", l);
        const TriPiGgufTensor *adi = tripi_gguf_find_tensor_fmt(g, "blk.%d.hc_attn_down_inject.weight", l);
        if (adi) {
            L->hc_attn_di = adi->ptr; L->t_hc_attn_di = adi->ggml_type;
            if (do_pack && adi->ggml_type != 8)
                L->hc_attn_di_pf = pack_mat_v2(&eng->keep, adi->ggml_type, adi->ptr, (int)adi->dims[1], (int)adi->dims[0], &L->t_hc_attn_di_pf);
        } else {
            const TriPiGgufTensor *ad = tripi_gguf_find_tensor_fmt(g, "blk.%d.hc_attn_down.weight", l);
            const TriPiGgufTensor *ai = tripi_gguf_find_tensor_fmt(g, "blk.%d.hc_attn_inject.weight", l);
            if (!ad || !ai) return -1;
            L->hc_attn_down = ad->ptr; L->t_hc_attn_down = ad->ggml_type;
            L->hc_attn_inject = ai->ptr; L->t_hc_attn_inject = ai->ggml_type;
        }
        const TriPiGgufTensor *au = tripi_gguf_find_tensor_fmt(g, "blk.%d.hc_attn_up.weight", l);
        if (!au) return -1;
        L->hc_attn_up = au->ptr; L->t_hc_attn_up = au->ggml_type;
        if (do_pack && au->ggml_type != 8)
            L->hc_attn_up_pf = pack_mat_v2(&eng->keep, au->ggml_type, au->ptr, (int)au->dims[1], (int)au->dims[0], &L->t_hc_attn_up_pf);

        /* HC FFN */
        L->hc_ffn_norm = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.hc_ffn_norm.weight", l);
        const TriPiGgufTensor *fdi = tripi_gguf_find_tensor_fmt(g, "blk.%d.hc_ffn_down_inject.weight", l);
        if (fdi) {
            L->hc_ffn_di = fdi->ptr; L->t_hc_ffn_di = fdi->ggml_type;
            if (do_pack && fdi->ggml_type != 8)
                L->hc_ffn_di_pf = pack_mat_v2(&eng->keep, fdi->ggml_type, fdi->ptr, (int)fdi->dims[1], (int)fdi->dims[0], &L->t_hc_ffn_di_pf);
        } else {
            const TriPiGgufTensor *fd = tripi_gguf_find_tensor_fmt(g, "blk.%d.hc_ffn_down.weight", l);
            const TriPiGgufTensor *fi = tripi_gguf_find_tensor_fmt(g, "blk.%d.hc_ffn_inject.weight", l);
            if (!fd || !fi) return -1;
            L->hc_ffn_down = fd->ptr; L->t_hc_ffn_down = fd->ggml_type;
            L->hc_ffn_inject = fi->ptr; L->t_hc_ffn_inject = fi->ggml_type;
        }
        const TriPiGgufTensor *fu = tripi_gguf_find_tensor_fmt(g, "blk.%d.hc_ffn_up.weight", l);
        if (!fu) return -1;
        L->hc_ffn_up = fu->ptr; L->t_hc_ffn_up = fu->ggml_type;
        if (do_pack && fu->ggml_type != 8)
            L->hc_ffn_up_pf = pack_mat_v2(&eng->keep, fu->ggml_type, fu->ptr, (int)fu->dims[1], (int)fu->dims[0], &L->t_hc_ffn_up_pf);

        L->is_recr = (l < 128) ? rec_list[l] : 0;
        L->is_ple  = (l < 128) ? ple_mask[l] : 0;

        if (L->is_recr) {
            const TriPiGgufTensor *qz = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_qkv_gate.weight", l);
            if (qz) {
                L->wqkv_z = qz->ptr; L->t_qkv_z = qz->ggml_type;
            } else {
                const TriPiGgufTensor *qkv = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_qkv.weight", l);
                const TriPiGgufTensor *zz  = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_gate.weight", l);
                if (!qkv || !zz) return -1;
                L->wqkv = qkv->ptr; L->t_qkv = qkv->ggml_type;
                L->wz   = zz->ptr;  L->t_z   = zz->ggml_type;
            }
            const TriPiGgufTensor *ba = tripi_gguf_find_tensor_fmt(g, "blk.%d.ssm_beta_alpha.weight", l);
            if (ba) {
                L->wba = ba->ptr; L->t_ba = ba->ggml_type;
            } else {
                const TriPiGgufTensor *bt = tripi_gguf_find_tensor_fmt(g, "blk.%d.ssm_beta.weight", l);
                const TriPiGgufTensor *al = tripi_gguf_find_tensor_fmt(g, "blk.%d.ssm_alpha.weight", l);
                if (!bt || !al) return -1;
                L->wbeta  = bt->ptr; L->t_beta  = bt->ggml_type;
                L->walpha = al->ptr; L->t_alpha = al->ggml_type;
            }
            const TriPiGgufTensor *so = tripi_gguf_find_tensor_fmt(g, "blk.%d.ssm_out.weight", l);
            if (!so) return -1;
            L->ssm_out = so->ptr; L->t_ssm_out = so->ggml_type;
            L->conv_w      = keep_f32_t_fmt(&eng->keep, g, "blk.%d.ssm_conv1d.weight", l);
            L->ssm_a       = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ssm_a", l);
            L->ssm_dt_bias = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ssm_dt.bias", l);
            L->ssm_norm    = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ssm_norm.weight", l);
        } else {
            const TriPiGgufTensor *tq = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_q.weight", l);
            const TriPiGgufTensor *tk = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_k.weight", l);
            const TriPiGgufTensor *tv = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_v.weight", l);
            const TriPiGgufTensor *to = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_output.weight", l);
            if (!tq || !tk || !tv || !to) return -1;
            L->wq = tq->ptr; L->tq = tq->ggml_type;
            L->wk = tk->ptr; L->tk = tk->ggml_type;
            L->wv = tv->ptr; L->tv = tv->ggml_type;
            L->wo = to->ptr; L->to = to->ggml_type;
            L->q_norm = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.attn_q_norm.weight", l);
            L->k_norm = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.attn_k_norm.weight", l);

            const TriPiGgufTensor *iq = tripi_gguf_find_tensor_fmt(g, "blk.%d.indexer.q_proj.weight", l);
            if (iq) {
                const TriPiGgufTensor *ik = tripi_gguf_find_tensor_fmt(g, "blk.%d.indexer.k_proj.weight", l);
                L->idx_q_w = iq->ptr; L->t_idx_q = iq->ggml_type;
                L->idx_k_w = ik->ptr; L->t_idx_k = ik->ggml_type;
                L->idx_q_norm = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.indexer.q_norm.weight", l);
                L->idx_k_norm = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.indexer.k_norm.weight", l);
                L->qsa_kpool  = (kv_cr && kv_cr->vtype == TRIPI_GGUF_TYPE_ARRAY && (uint64_t)l < kv_cr->v.arr.count)
                                ? (int)tripi_gguf_arr_i64(&kv_cr->v.arr, (uint64_t)l) : idx_kpool;
            }
        }

        if (L->is_ple) {
            const TriPiGgufTensor *pk = tripi_gguf_find_tensor_fmt(g, "blk.%d.ple_key.weight", l);
            const TriPiGgufTensor *pv = tripi_gguf_find_tensor_fmt(g, "blk.%d.ple_value.weight", l);
            if (!pk || !pv) return -1;
            L->ple_key_w = pk->ptr; L->t_ple_key = pk->ggml_type;
            L->ple_val_w = pv->ptr; L->t_ple_val = pv->ggml_type;
            L->ple_norm_key   = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ple_norm_key.weight", l);
            L->ple_norm_query = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ple_norm_query.weight", l);
            L->ple_norm_conv  = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ple_norm_conv.weight", l);
            L->ple_conv_w     = keep_f32_t_fmt(&eng->keep, g, "blk.%d.ple_conv1d.weight", l);
        }

        L->router_w = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_gate_inp.weight", l);
        const TriPiGgufTensor *eg = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_gate_exps.weight", l);
        const TriPiGgufTensor *eu = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_up_exps.weight", l);
        const TriPiGgufTensor *ed = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_down_exps.weight", l);
        if (!eg || !eu || !ed) return -1;
        L->tgate = eg->ggml_type; L->tup = eu->ggml_type; L->tdown = ed->ggml_type;
        L->gate_stride = eg->nbytes / (uint64_t)NE;
        L->up_stride   = eu->nbytes / (uint64_t)NE;
        L->down_stride = ed->nbytes / (uint64_t)NE;
        if (do_stream && l < nl) {
            L->wgate_exps = L->wup_exps = L->wdown_exps = NULL;
        } else {
            L->wgate_exps = eg->ptr; L->wup_exps = eu->ptr; L->wdown_exps = ed->ptr;
        }

        const TriPiGgufTensor *sg = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_gate_shexp.weight", l);
        const TriPiGgufTensor *su = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_up_shexp.weight", l);
        const TriPiGgufTensor *sd = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_down_shexp.weight", l);
        L->shexp_ff = shexp_ff;
        L->shexp_gate_inp = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_gate_inp_shexp.weight", l);
        L->wshexp_gate = sg->ptr; L->tshexp_gate = sg->ggml_type;
        L->wshexp_up   = su->ptr; L->tshexp_up   = su->ggml_type;
        L->wshexp_down = sd->ptr; L->tshexp_down = sd->ggml_type;
    }

    TriPiQ4Spec *sp = &eng->q4_spec;
    memset(sp, 0, sizeof(*sp));
    sp->nl = nl; sp->has_mtp = has_mtp;
    sp->H = H; sp->HC = HC; sp->HC_LR = HC_LR;
    sp->NH = NH; sp->NKV = NKV; sp->HD = HD; sp->rope_dim = rope_dim;
    sp->NE = NE; sp->TOPK = TOPK; sp->FF = FF; sp->vocab = V; sp->tmax = eng->cfg.tmax;
    sp->gdn_nk = gdn_nk; sp->gdn_nv = gdn_nv; sp->gdn_dk = gdn_dk; sp->gdn_dv = gdn_dk; sp->gdn_dconv = gdn_dconv;
    sp->idx_nh = idx_nh; sp->idx_hd = idx_hd; sp->idx_top_k = idx_topk; sp->idx_kpool = idx_kpool;
    sp->eps = eps; sp->rope_theta = theta;

    sp->ple_fd        = ple_t->fd;
    sp->ple_file_off  = ple_t->file_off;
    sp->ple_type      = ple_t->ggml_type;
    sp->ple_row_bytes = (uint32_t)ple_t->row_bytes;
    sp->ple_n_rows    = ple_t->dims[1];
    sp->ple_head_dim  = (int)tripi_gguf_arch_i64(g, "embedding_length_per_layer_input", 256);
    sp->ple_ngram     = (int)tripi_gguf_arch_i64(g, "ple.ngram_size", 3);
    sp->ple_hpn       = (int)tripi_gguf_arch_i64(g, "ple.heads_per_ngram", 4);
    sp->ple_conv_k    = (int)tripi_gguf_arch_i64(g, "ple.conv_kernel", 4);
    sp->ple_eos_id    = (int)tripi_gguf_arch_i64(g, "ple.eos_token_id", 248044);
    sp->ple_scale     = ple_scale;

    const TriPiGgufKv *km = tripi_gguf_arch_kv(g, "ple.layer_multipliers");
    const TriPiGgufKv *ko = tripi_gguf_arch_kv(g, "ple.head_offsets");
    const TriPiGgufKv *kv = tripi_gguf_arch_kv(g, "ple.head_vocab_sizes");
    if (km && km->vtype == TRIPI_GGUF_TYPE_ARRAY) {
        for (uint64_t i = 0; i < km->v.arr.count && i < 4; i++) sp->ple_mult[i] = (uint64_t)tripi_gguf_arr_i64(&km->v.arr, i);
    }
    if (ko && ko->vtype == TRIPI_GGUF_TYPE_ARRAY) {
        for (uint64_t i = 0; i < ko->v.arr.count && i < 32; i++) sp->ple_offsets[i] = (uint32_t)tripi_gguf_arr_i64(&ko->v.arr, i);
    }
    if (kv && kv->vtype == TRIPI_GGUF_TYPE_ARRAY) {
        for (uint64_t i = 0; i < kv->v.arr.count && i < 32; i++) sp->ple_vocabs[i] = (uint32_t)tripi_gguf_arr_i64(&kv->v.arr, i);
    }

    sp->tok_embd = emb->ptr; sp->tok_embd_type = emb->ggml_type;
    sp->hc_head_norm = keep_f32_tensor(&eng->keep, g, "output_hc_norm.weight");
    const TriPiGgufTensor *hdn = tripi_gguf_find_tensor(g, "output_hc_down.weight");
    const TriPiGgufTensor *hup = tripi_gguf_find_tensor(g, "output_hc_up.weight");
    if (!sp->hc_head_norm || !hdn || !hup) return -1;
    sp->hc_head_down = hdn->ptr; sp->t_hc_head_down = hdn->ggml_type;
    sp->hc_head_up   = hup->ptr; sp->t_hc_head_up   = hup->ggml_type;
    sp->output_w = out->ptr; sp->output_type = out->ggml_type;

    if (has_mtp) {
        const TriPiGgufTensor *eh = tripi_gguf_find_tensor_fmt(g, "blk.%d.nextn.eh_proj.weight", nl);
        const TriPiGgufTensor *md = tripi_gguf_find_tensor_fmt(g, "blk.%d.nextn.hc_head_down.weight", nl);
        const TriPiGgufTensor *mu = tripi_gguf_find_tensor_fmt(g, "blk.%d.nextn.hc_head_up.weight", nl);
        if (!eh || !md || !mu) return -1;
        sp->mtp_eh_proj = eh->ptr; sp->t_mtp_eh_proj = eh->ggml_type;
        sp->mtp_enorm        = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.nextn.enorm.weight", nl);
        sp->mtp_hnorm        = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.nextn.hnorm.weight", nl);
        sp->mtp_hc_head_norm = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.nextn.hc_head_norm.weight", nl);
        sp->mtp_hc_head_down = md->ptr; sp->t_mtp_hc_head_down = md->ggml_type;
        sp->mtp_hc_head_up   = mu->ptr; sp->t_mtp_hc_head_up   = mu->ggml_type;
    }
    sp->layers = layers;

    tripi_v2_q4_set_next_kv_config(eng->cfg.kv_type);
    if (tripi_v2_q4_init(sp) != 0) return -1;

    if (do_stream) {
        if (init_stream_store(eng, nl, NE, false) != 0) return -1;
        tripi_stream_ple_init(eng->stream_store, ple_t->fd, ple_t->file_off, (uint32_t)ple_t->row_bytes, ple_t->dims[1], 0);
        tripi_v2_q4_set_stream_store(eng->stream_store, eng->cfg.prefetch_mode, 1);
    } else if (eng->cfg.ple_cache_mib > 0) {
        TriPiStreamConfig pcfg;
        memset(&pcfg, 0, sizeof(pcfg));
        pcfg.ple_cache_bytes = (uint64_t)eng->cfg.ple_cache_mib * 1024ULL * 1024ULL;
        pcfg.io_backend = TRIPI_STREAM_IO_PREAD_BUFFERED;
        pcfg.io_queue_depth = 32;
        pcfg.io_cpu_mask = 0x1C;
        eng->ple_store = tripi_stream_create(&pcfg);
        if (eng->ple_store) {
            tripi_stream_ple_init(eng->ple_store, ple_t->fd, ple_t->file_off, (uint32_t)ple_t->row_bytes, ple_t->dims[1], 0);
            tripi_v2_q4_set_ple_store(eng->ple_store);
        }
    }

    eng->HC = HC;
    eng->eps = eps;
    eng->info.family = TRIPI_FAMILY_QWEN4;
    eng->info.nl = nl; eng->info.H = H; eng->info.NH = NH; eng->info.NKV = NKV;
    eng->info.HD = HD; eng->info.NE = NE; eng->info.TOPK = TOPK; eng->info.FF = FF;
    eng->info.vocab = V; eng->info.tmax = eng->cfg.tmax;
    eng->info.has_mtp  = (has_mtp != 0);
    eng->info.kv_type  = tripi_v2_q4_get_kv_type();
    eng->info.kv_bytes = tripi_v2_q4_get_kv_bytes();
    eng->info.has_recurrent = true;

    eng->model_nl = nl;
    eng->n_expert_layers = nl;
    eng->layer_to_wbuf = (int32_t *)aligned64_alloc((size_t)nl * sizeof(int32_t));
    eng->wbuf_to_layer = (int32_t *)aligned64_alloc((size_t)nl * sizeof(int32_t));
    if (eng->layer_to_wbuf && eng->wbuf_to_layer) {
        keep_add(&eng->keep, eng->layer_to_wbuf);
        keep_add(&eng->keep, eng->wbuf_to_layer);
        for (int l = 0; l < nl; l++) {
            eng->layer_to_wbuf[l] = l;
            eng->wbuf_to_layer[l] = l;
        }
    }

    if (eng->cfg.gpu_head_frac > 0.0f) init_gpu_head(eng, out, eng->cfg.gpu_head_frac);
    return 0;
}

static int load_gptoss(TriPiEngine *eng) {
    const TriPiGguf *g = eng->gguf;
    int nl   = (int)tripi_gguf_arch_i64(g, "block_count", 36);
    int H    = (int)tripi_gguf_arch_i64(g, "embedding_length", 2880);
    int NH   = (int)tripi_gguf_arch_i64(g, "attention.head_count", 64);
    int NKV  = (int)tripi_gguf_arch_i64(g, "attention.head_count_kv", 8);
    int HD   = (int)tripi_gguf_arch_i64(g, "attention.key_length", 64);
    int NE   = (int)tripi_gguf_arch_i64(g, "expert_count", 128);
    int TOPK = (int)tripi_gguf_arch_i64(g, "expert_used_count", 4);
    int FF   = (int)tripi_gguf_arch_i64(g, "expert_feed_forward_length",
                tripi_gguf_arch_i64(g, "feed_forward_length", H));
    int swa  = (int)tripi_gguf_arch_i64(g, "attention.sliding_window", 128);
    float eps = (float)tripi_gguf_arch_f64(g, "attention.layer_norm_rms_epsilon", 1e-5);
    float theta = (float)tripi_gguf_arch_f64(g, "rope.freq_base", 150000.0);
    bool do_stream = (eng->cfg.stream_experts != 0);

    const TriPiGgufTensor *emb = tripi_gguf_find_tensor(g, "token_embd.weight");
    const TriPiGgufTensor *out = tripi_gguf_find_tensor(g, "output.weight");
    if (!out) out = emb;
    if (!emb || !out) return -1;
    int V = (int)emb->dims[1];

    const uint8_t *tok_p = do_stream ? pin_raw_copy(&eng->keep, emb) : emb->ptr;
    const uint8_t *out_p = (out == emb) ? tok_p : (do_stream ? pin_raw_copy(&eng->keep, out) : out->ptr);

    TriPiGptOssLayer *layers = (TriPiGptOssLayer *)calloc((size_t)nl, sizeof(TriPiGptOssLayer));
    if (!layers) return -1;
    keep_add(&eng->keep, layers);

    for (int l = 0; l < nl; l++) {
        TriPiGptOssLayer *L = &layers[l];
        L->attn_norm      = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.attn_norm.weight", l);
        L->post_attn_norm = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.post_attention_norm.weight", l);
        const TriPiGgufTensor *tq = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_q.weight", l);
        const TriPiGgufTensor *tk = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_k.weight", l);
        const TriPiGgufTensor *tv = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_v.weight", l);
        const TriPiGgufTensor *to = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_output.weight", l);
        if (!tq || !tk || !tv || !to) return -1;
        L->wq = do_stream ? pin_raw_copy(&eng->keep, tq) : tq->ptr; L->tq = tq->ggml_type;
        L->wk = do_stream ? pin_raw_copy(&eng->keep, tk) : tk->ptr; L->tk = tk->ggml_type;
        L->wv = do_stream ? pin_raw_copy(&eng->keep, tv) : tv->ptr; L->tv = tv->ggml_type;
        L->wo = do_stream ? pin_raw_copy(&eng->keep, to) : to->ptr; L->to = to->ggml_type;
        L->bq = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.attn_q.bias", l);
        L->bk = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.attn_k.bias", l);
        L->bv = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.attn_v.bias", l);
        L->bo = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.attn_output.bias", l);
        L->attn_sinks = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.attn_sinks.weight", l);
        L->router_w   = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_gate_inp.weight", l);
        L->router_b   = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_gate_inp.bias", l);
        L->is_swa     = (l % 2 == 0) ? 1 : 0;

        const TriPiGgufTensor *eg = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_gate_exps.weight", l);
        const TriPiGgufTensor *eu = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_up_exps.weight", l);
        const TriPiGgufTensor *ed = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_down_exps.weight", l);
        if (!eg || !eu || !ed) return -1;
        L->tgate = eg->ggml_type; L->tup = eu->ggml_type; L->tdown = ed->ggml_type;
        L->gate_stride = (size_t)(eg->nbytes / (uint64_t)NE);
        L->up_stride   = (size_t)(eu->nbytes / (uint64_t)NE);
        L->down_stride = (size_t)(ed->nbytes / (uint64_t)NE);
        if (!do_stream) {
            L->wgate_exps = eg->ptr; L->wup_exps = eu->ptr; L->wdown_exps = ed->ptr;
            L->bgate_exps = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_gate_exps.bias", l);
            L->bup_exps   = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_up_exps.bias", l);
            L->bdown_exps = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_down_exps.bias", l);
        }
    }

    int tap_layers[3] = { -1, -1, -1 };
    if (eng->cfg.eagle3_path && eng->cfg.eagle3_path[0]) {
        eng->eagle3_gguf = tripi_gguf_open(eng->cfg.eagle3_path);
        if (eng->eagle3_gguf) {
            const TriPiGgufKv *tl = tripi_gguf_find_kv(eng->eagle3_gguf, "eagle3.target_layers");
            if (tl && tl->vtype == TRIPI_GGUF_TYPE_ARRAY) {
                for (int i = 0; i < 3 && (uint64_t)i < tl->v.arr.count; i++) {
                    tap_layers[i] = (int)tripi_gguf_arr_i64(&tl->v.arr, (uint64_t)i);
                }
            } else {
                tap_layers[0] = 24; tap_layers[1] = 30; tap_layers[2] = 36;
            }
        }
    }

    TriPiGptOssSpec *sp = &eng->go_spec;
    memset(sp, 0, sizeof(*sp));
    sp->nl = nl; sp->H = H; sp->NH = NH; sp->NKV = NKV; sp->HD = HD;
    sp->NE = NE; sp->TOPK = TOPK; sp->FF = FF; sp->vocab = V; sp->tmax = eng->cfg.tmax;
    sp->swa_window = swa; sp->eps = eps; sp->rope_theta = theta;
    sp->rope_factor      = (float)tripi_gguf_arch_f64(g, "rope.scaling.factor", 1.0);
    sp->rope_orig_ctx    = (int)tripi_gguf_arch_i64(g, "rope.scaling.original_context_length", 4096);
    sp->yarn_beta_fast   = (float)tripi_gguf_arch_f64(g, "rope.scaling.yarn_beta_fast", 32.0);
    sp->yarn_beta_slow   = (float)tripi_gguf_arch_f64(g, "rope.scaling.yarn_beta_slow", 1.0);
    sp->yarn_attn_factor = (float)tripi_gguf_arch_f64(g, "rope.scaling.attn_factor", 1.0);
    sp->yarn_log_mul     = (float)tripi_gguf_arch_f64(g, "rope.scaling.yarn_log_multiplier", 0.0);
    sp->tok_embd = tok_p; sp->tok_embd_type = emb->ggml_type;
    sp->output_norm = keep_f32_tensor(&eng->keep, g, "output_norm.weight");
    sp->output_w = out_p; sp->output_type = out->ggml_type;
    for (int i = 0; i < 3; i++) sp->tap_layers[i] = tap_layers[i];
    sp->layers = layers;

    if (tripi_v2_gptoss_init(sp) != 0) return -1;

    /* Load optional native Eagle3 drafter */
    if (eng->eagle3_gguf) {
        const TriPiGguf *eg = eng->eagle3_gguf;
        TriPiEagle3Spec *es = &eng->e3_spec;
        memset(es, 0, sizeof(*es));
        es->H        = (int)tripi_gguf_get_i64(eg, "eagle3.embedding_length", H);
        es->H_in_enc = 3 * (int)tripi_gguf_get_i64(eg, "eagle3.target_hidden_size", es->H);
        es->FF       = (int)tripi_gguf_get_i64(eg, "eagle3.feed_forward_length", FF);
        es->NH       = (int)tripi_gguf_get_i64(eg, "eagle3.attention.head_count", NH);
        es->NKV      = (int)tripi_gguf_get_i64(eg, "eagle3.attention.head_count_kv", NKV);
        es->HD       = (int)tripi_gguf_get_i64(eg, "eagle3.attention.key_length", HD);
        es->vocab    = (int)tripi_gguf_get_i64(eg, "eagle3.vocab_size", V);
        es->tmax     = eng->cfg.tmax;
        es->norm_before_fc       = tripi_gguf_get_bool(eg, "eagle3.norm_before_fc", false) ? 1 : 0;
        es->norm_before_residual = tripi_gguf_get_bool(eg, "eagle3.norm_before_residual", false) ? 1 : 0;
        es->eps                  = (float)tripi_gguf_get_f64(eg, "eagle3.attention.layer_norm_rms_epsilon", 1e-5);
        es->rope_theta           = (float)tripi_gguf_get_f64(eg, "eagle3.rope.freq_base", 500000.0);
        es->rope_factor          = (float)tripi_gguf_get_f64(eg, "eagle3.rope.scaling.factor", 32.0);
        es->rope_orig_ctx        = (int)tripi_gguf_get_i64(eg, "eagle3.rope.scaling.original_context_length", 4096);
        es->yarn_beta_fast       = (float)tripi_gguf_get_f64(eg, "eagle3.rope.scaling.yarn_beta_fast", 32.0);
        es->yarn_beta_slow       = (float)tripi_gguf_get_f64(eg, "eagle3.rope.scaling.yarn_beta_slow", 1.0);
        es->yarn_attn_factor     = (float)tripi_gguf_get_f64(eg, "eagle3.rope.scaling.attn_factor", 1.0);
        es->yarn_log_mul         = (float)tripi_gguf_get_f64(eg, "eagle3.rope.scaling.yarn_log_multiplier", 0.0);

        const TriPiGgufTensor *ee = tripi_gguf_find_tensor(eg, "token_embd.weight");
        es->tok_embd      = ee ? pin_raw_copy(&eng->keep, ee) : tok_p;
        es->tok_embd_type = ee ? ee->ggml_type : emb->ggml_type;
        es->enc_norm      = keep_f32_tensor(&eng->keep, eg, "enc.output_norm.weight");
        const TriPiGgufTensor *fc = tripi_gguf_find_tensor(eg, "fc.weight");
        const TriPiGgufTensor *q  = tripi_gguf_find_tensor(eg, "blk.0.attn_q.weight");
        const TriPiGgufTensor *k  = tripi_gguf_find_tensor(eg, "blk.0.attn_k.weight");
        const TriPiGgufTensor *v  = tripi_gguf_find_tensor(eg, "blk.0.attn_v.weight");
        const TriPiGgufTensor *o  = tripi_gguf_find_tensor(eg, "blk.0.attn_output.weight");
        const TriPiGgufTensor *fg = tripi_gguf_find_tensor(eg, "blk.0.ffn_gate.weight");
        const TriPiGgufTensor *fu = tripi_gguf_find_tensor(eg, "blk.0.ffn_up.weight");
        const TriPiGgufTensor *fd = tripi_gguf_find_tensor(eg, "blk.0.ffn_down.weight");
        if (fc && q && k && v && o && fg && fu && fd) {
            es->fc_w = pin_raw_copy(&eng->keep, fc); es->t_fc = fc->ggml_type;
            es->attn_norm   = keep_f32_tensor(&eng->keep, eg, "blk.0.attn_norm.weight");
            es->attn_norm_2 = keep_f32_tensor(&eng->keep, eg, "blk.0.attn_norm_2.weight");
            es->wq = pin_raw_copy(&eng->keep, q); es->tq = q->ggml_type;
            es->wk = pin_raw_copy(&eng->keep, k); es->tk = k->ggml_type;
            es->wv = pin_raw_copy(&eng->keep, v); es->tv = v->ggml_type;
            es->wo = pin_raw_copy(&eng->keep, o); es->to = o->ggml_type;
            es->ffn_norm = keep_f32_tensor(&eng->keep, eg, "blk.0.ffn_norm.weight");
            es->wgate = pin_raw_copy(&eng->keep, fg); es->tgate = fg->ggml_type;
            es->wup   = pin_raw_copy(&eng->keep, fu); es->tup   = fu->ggml_type;
            es->wdown = pin_raw_copy(&eng->keep, fd); es->tdown = fd->ggml_type;
            es->output_norm = keep_f32_tensor(&eng->keep, eg, "output_norm.weight");
            const TriPiGgufTensor *eo = tripi_gguf_find_tensor(eg, "output.weight");
            es->output_w = eo ? pin_raw_copy(&eng->keep, eo) : out_p;
            es->t_output = eo ? eo->ggml_type : out->ggml_type;
            if (tripi_v2_eagle3_init(es) == 0) eng->info.has_eagle3 = true;
        }
    }

    if (do_stream) {
        if (init_stream_store(eng, nl, NE, true) != 0) return -1;
        tripi_v2_gptoss_set_stream_store(eng->stream_store, eng->cfg.prefetch_mode, 1);
        tripi_gguf_fadvise_dontneed_all(g);
    }

    eng->HC = 1;
    eng->eps = eps;
    eng->info.family = TRIPI_FAMILY_GPTOSS;
    eng->info.nl = nl; eng->info.H = H; eng->info.NH = NH; eng->info.NKV = NKV;
    eng->info.HD = HD; eng->info.NE = NE; eng->info.TOPK = TOPK; eng->info.FF = FF;
    eng->info.vocab = V; eng->info.tmax = eng->cfg.tmax;
    return 0;
}

static bool arch_supports_tnpu_moe(const char *arch) {
    if (!arch) return false;
    return (strcmp(arch, "qwen3moe") == 0 ||
            strcmp(arch, "qwen35moe") == 0 ||
            strcmp(arch, "qwen4exp") == 0 ||
            strcmp(arch, "minicpm5_moe") == 0 ||
            strcmp(arch, "zaya1") == 0);
}

static int engine_validate_npu_manifest(const TriPiEngine *eng, const char *npu_dir) {
    if (!eng || !npu_dir || !npu_dir[0]) return -1;
    char mpath[1024];
    snprintf(mpath, sizeof(mpath), "%s/tripi_npu_manifest.json", npu_dir);
    FILE *f = fopen(mpath, "rb");
    if (!f) return 0; /* Legacy pre-manifest cache directory allowed for explicit --npu-cache */
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    rewind(f);
    if (sz <= 0 || sz > 1048576L) { fclose(f); return -1; }
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(f); return -1; }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[got] = '\0';

    TriPiJson *j = tripi_json_parse(buf, got);
    free(buf);
    if (!j || j->type != TRIPI_JSON_OBJECT) { tripi_json_free(j); return -1; }

    int rc = 0;
    const char *want_fp = tripi_json_get_str(j, "model_fingerprint", "");
    if (want_fp && want_fp[0]) {
        char cur_fp[TRIPI_SHA256_HEX];
        if (tripi_hash_gguf_model(eng->gguf, 0, cur_fp) != 0 || strcmp(cur_fp, want_fp) != 0) {
            fprintf(stderr, "tripi_engine: NPU manifest model_fingerprint mismatch in %s (stale/modified GGUF shard)\n",
                    npu_dir);
            rc = -2;
        }
    }
    const TriPiJson *jmap = tripi_json_get(j, "layer_to_wbuf");
    if (rc == 0 && jmap && jmap->type == TRIPI_JSON_ARRAY && eng->layer_to_wbuf) {
        if ((int)jmap->v.arr.len != eng->model_nl) {
            fprintf(stderr, "tripi_engine: NPU manifest layer_to_wbuf length mismatch (%zu != %d)\n",
                    jmap->v.arr.len, eng->model_nl);
            rc = -3;
        } else {
            for (int l = 0; l < eng->model_nl; l++) {
                const TriPiJson *it = jmap->v.arr.items[l];
                int32_t v = (it && it->type == TRIPI_JSON_NUMBER) ? (int32_t)it->v.num : -999;
                if (v != eng->layer_to_wbuf[l]) {
                    fprintf(stderr, "tripi_engine: NPU manifest layer_to_wbuf[%d]=%d != %d\n",
                            l, v, eng->layer_to_wbuf[l]);
                    rc = -4;
                    break;
                }
            }
        }
    }
    tripi_json_free(j);
    return rc;
}

static int engine_attach_npu_internal(TriPiEngine *eng, TriPiNpuMoe *npu, bool take_ownership) {
    if (!eng) return -1;
    if (!npu) {
        if (eng->npu_runner && eng->npu_owned) tripi_npu_moe_close(eng->npu_runner);
        eng->npu_runner   = NULL;
        eng->npu_owned    = false;
        eng->info.has_npu = false;
        free(eng->npu_top_ids); eng->npu_top_ids = NULL;
        free(eng->npu_top_wts); eng->npu_top_wts = NULL;
        return 0;
    }
    if (eng->info.has_stream) {
        fprintf(stderr, "tripi_engine: refusing TNPU attachment on NVMe-streaming model (%s)\n", eng->info.arch);
        return -2;
    }
    if (eng->info.has_loopres) {
        fprintf(stderr, "tripi_engine: refusing TNPU0001 MoE attachment on LoopRes model (%s)\n", eng->info.arch);
        return -2;
    }
    if ((eng->info.family != TRIPI_FAMILY_MOE && eng->info.family != TRIPI_FAMILY_QWEN4) ||
        !arch_supports_tnpu_moe(eng->info.arch)) {
        fprintf(stderr, "tripi_engine: architecture '%s' does not support TNPU0001 MoE runner\n", eng->info.arch);
        return -3;
    }
    if (tripi_npu_moe_is_quarantined(npu)) {
        fprintf(stderr, "tripi_engine: refusing quarantined NPU runner\n");
        return -4;
    }

    TriPiNpuMoeInfo ni;
    tripi_npu_moe_info(npu, &ni);
    int expected_npu_nl = (eng->n_expert_layers > 0)
                        ? eng->n_expert_layers
                        : ((eng->info.family == TRIPI_FAMILY_MOE) ? (eng->info.nl - eng->leading_dense) : eng->info.nl);
    bool topk_ok = (eng->info.TOPK == ni.TOPK) ||
                   (ni.TOPK > 0 && eng->info.TOPK > ni.TOPK && (eng->info.TOPK % ni.TOPK) == 0);
    if (ni.nl != expected_npu_nl || ni.H != eng->info.H || ni.FF != eng->info.FF ||
        ni.split_e <= 0 || ni.split_e > eng->info.NE || !topk_ok || ni.chunk_m <= 0) {
        fprintf(stderr,
                "tripi_engine: NPU bundle mismatch (nl=%d/%d H=%d/%d FF=%d/%d split_e=%d/NE=%d TOPK=%d/%d)\n",
                ni.nl, expected_npu_nl, ni.H, eng->info.H, ni.FF, eng->info.FF,
                ni.split_e, eng->info.NE, ni.TOPK, eng->info.TOPK);
        return -5;
    }

    size_t scratch_elems = (size_t)ni.chunk_m * (size_t)eng->info.TOPK;
    int32_t *new_ids = (int32_t *)aligned64_alloc(scratch_elems * sizeof(int32_t));
    float   *new_wts = (float   *)aligned64_alloc(scratch_elems * sizeof(float));
    if (!new_ids || !new_wts) {
        free(new_ids);
        free(new_wts);
        return -6;
    }

    /* Replacement validated and allocated: now atomically swap out previous runner */
    if (eng->npu_runner && eng->npu_owned) tripi_npu_moe_close(eng->npu_runner);
    free(eng->npu_top_ids);
    free(eng->npu_top_wts);
    eng->npu_runner   = npu;
    eng->npu_owned    = take_ownership;
    eng->npu_top_ids  = new_ids;
    eng->npu_top_wts  = new_wts;
    eng->info.has_npu = true;
    return 0;
}

static int engine_validate_json_fingerprint(const TriPiEngine *eng, const char *npu_dir,
                                            const char *json_name, bool verbose) {
    if (!eng || !eng->gguf || !npu_dir || !npu_dir[0] || !json_name) return -1;
    char jp[1280];
    snprintf(jp, sizeof(jp), "%s/%s", npu_dir, json_name);
    FILE *f = fopen(jp, "rb");
    if (!f) {
        if (errno == ENOENT) return 0; /* legacy cache without JSON metadata */
        if (verbose) {
            fprintf(stderr, "tripi_engine: unreadable NPU metadata %s (%s)\n", jp, strerror(errno));
        }
        return -1;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0 || sz > 1048576L) {
        fclose(f);
        if (verbose) fprintf(stderr, "tripi_engine: invalid NPU metadata size in %s (%ld B)\n", jp, sz);
        return -1;
    }
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(f); return -1; }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz) { free(buf); return -1; }
    buf[got] = '\0';
    TriPiJson *j = tripi_json_parse(buf, got);
    free(buf);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        if (verbose) fprintf(stderr, "tripi_engine: malformed JSON in %s\n", jp);
        return -1;
    }

    int rc = 0;
    const TriPiJson *fp_item = tripi_json_get(j, "model_fingerprint");
    if (fp_item != NULL) {
        if (fp_item->type != TRIPI_JSON_STRING || !fp_item->v.str.s || fp_item->v.str.len == 0) {
            if (verbose) {
                fprintf(stderr, "tripi_engine: malformed/empty model_fingerprint in %s/%s\n", npu_dir, json_name);
            }
            rc = -2;
        } else if (!eng->model_fp[0] || strcmp(eng->model_fp, fp_item->v.str.s) != 0) {
            if (verbose) {
                fprintf(stderr,
                        "tripi_engine: NPU cache %s/%s model_fingerprint mismatch (cache packed from a different GGUF checkpoint)\n",
                        npu_dir, json_name);
            }
            rc = -2;
        }
    }
    tripi_json_free(j);
    return rc;
}

static bool discover_gemma4_cache(const TriPiEngine *eng, char out_dir[1024]) {
    if (!eng || !eng->gguf) return false;
    const int exp_nl = tripi_gguf_base_block_count(eng->gguf, NULL);
    const int exp_H  = (int)tripi_gguf_arch_i64(eng->gguf, "embedding_length", 0);
    if (eng->cfg.npu_cache_dir && eng->cfg.npu_cache_dir[0]) {
        char e1[256] = {0}, e2[256] = {0};
        TriPiG4BundleHeaderV4 hv4;
        memset(&hv4, 0, sizeof(hv4));
        bool ok = (tripi_npu_g4_validate_file_v4(eng->cfg.npu_cache_dir, "tripi_gemma4_split.tnpu", &hv4, e1, sizeof(e1)) == 0 ||
                   tripi_npu_g4_validate_file_v4(eng->cfg.npu_cache_dir, "tripi_gemma4.tnpu", &hv4, e2, sizeof(e2)) == 0);
        if (ok) {
            if ((exp_nl > 0 && (int)hv4.nl != exp_nl) || (exp_H > 0 && (int)hv4.H != exp_H)) {
                fprintf(stderr,
                        "tripi_engine: --npu-cache '%s' Gemma-4 geometry mismatch (bundle nl=%u H=%u vs model nl=%d H=%d)\n",
                        eng->cfg.npu_cache_dir, hv4.nl, hv4.H, exp_nl, exp_H);
                return false;
            }
            if (engine_validate_json_fingerprint(eng, eng->cfg.npu_cache_dir, "gemma4.json", true) != 0) {
                return false;
            }
            snprintf(out_dir, 1024, "%s", eng->cfg.npu_cache_dir);
            return true;
        }
        fprintf(stderr, "tripi_engine: --npu-cache '%s' failed Gemma-4 TNPU0003/TNPU0004 validation (%s; %s)\n",
                eng->cfg.npu_cache_dir, e1[0] ? e1 : "missing split bundle", e2[0] ? e2 : "missing base bundle");
        return false;
    }
    static const char *subs_e2b[3] = {
        "gemma4-e2b-npu-q4t-hgsq0",
        "gemma4-e2b-npu-rco-v5",
        "gemma4-e2b-npu",
    };
    static const char *subs_e4b[3] = {
        "nemotron-3.5-bolt-e4b-npu-q4t",
        "gemma4-e4b-npu-q4t",
        "gemma4-e4b-npu",
    };
    const char *const *subs = (exp_nl >= 40 || exp_H >= 2048) ? subs_e4b : subs_e2b;
    const char *roots[4];
    int nr = 0;
    const char *env_m = getenv("TRIPI_MODELS_DIR");
    if (env_m && env_m[0]) roots[nr++] = env_m;
    char gdir[1024];
    char gparent[1024];
    snprintf(gdir, sizeof(gdir), "%s", eng->cfg.gguf_path);
    char *sl = strrchr(gdir, '/');
    if (sl) {
        *sl = '\0';
        roots[nr++] = gdir;
        char *sl2 = strrchr(gdir, '/');
        if (sl2) {
            size_t plen = (size_t)(sl2 - gdir);
            if (plen > 0 && plen < sizeof(gparent)) {
                memcpy(gparent, gdir, plen);
                gparent[plen] = '\0';
                roots[nr++] = gparent;
            }
        }
    }
    for (int s = 0; s < 3; s++) {
        for (int i = 0; i < nr; i++) {
            char cand[1024];
            snprintf(cand, sizeof(cand), "%s/%s", roots[i], subs[s]);
            TriPiG4BundleHeaderV4 hv4;
            memset(&hv4, 0, sizeof(hv4));
            if ((tripi_npu_g4_validate_file_v4(cand, "tripi_gemma4_split.tnpu", &hv4, NULL, 0) == 0 ||
                 tripi_npu_g4_validate_file_v4(cand, "tripi_gemma4.tnpu", &hv4, NULL, 0) == 0) &&
                (exp_nl <= 0 || (int)hv4.nl == exp_nl) &&
                (exp_H  <= 0 || (int)hv4.H  == exp_H) &&
                engine_validate_json_fingerprint(eng, cand, "gemma4.json", false) == 0) {
                snprintf(out_dir, 1024, "%s", cand);
                return true;
            }
        }
    }
    return false;
}

static int load_gemma4(TriPiEngine *eng) {
    double t_nv0 = now_sec();
    if (!discover_gemma4_cache(eng, eng->gemma4_dir)) {
        fprintf(stderr, "tripi_engine: no TNPU0003/TNPU0004 Gemma-4 bundle found (pass --npu-cache-dir)\n");
        return -1;
    }
    eng->info.load_timers.npu_validate_ms += (now_sec() - t_nv0) * 1e3;
    bool allow_split = (eng->cfg.npu_policy != TRIPI_POLICY_OFF);
    char gerr[256];
    eng->gemma4_runner = tripi_gemma4_open(eng->gemma4_dir, eng->gguf, eng->cfg.spv_dir,
                                           allow_split, gerr, sizeof(gerr));
    if (!eng->gemma4_runner) {
        fprintf(stderr, "tripi_engine: Gemma-4 NPU open failed (%s)\n", gerr);
        return -1;
    }
    TriPiGemma4Info gi;
    tripi_gemma4_info(eng->gemma4_runner, &gi);
    eng->info.load_timers.npu_open_ms       += gi.npu_open_s * 1e3;
    eng->info.load_timers.npu_gm_preload_ms += gi.npu_gm_preload_s * 1e3;
    eng->gemma4_wbuf_bytes                   = gi.npu_wbuf_bytes;
    eng->HC = 1;
    eng->info.family       = TRIPI_FAMILY_GEMMA4;
    eng->info.nl           = gi.nl;
    eng->info.H            = gi.H;
    eng->info.NH           = (gi.NH > 0) ? gi.NH : 8;
    eng->info.NKV          = (gi.NKV > 0) ? gi.NKV : 1;
    eng->info.HD           = (gi.hd_swa > 0) ? gi.hd_swa : 256;
    eng->info.FF           = (gi.FF > 0) ? gi.FF : 6144;
    eng->info.vocab        = gi.vocab;
    int g4_max_ctx         = (gi.max_ctx > 0) ? gi.max_ctx : 131072;
    eng->info.tmax         = (eng->cfg.tmax > g4_max_ctx) ? eng->cfg.tmax : g4_max_ctx;
    eng->info.kv_type      = 0;
    eng->info.kv_bytes     = gi.kv_payload_bytes;
    eng->info.has_npu      = true;
    eng->info.has_gpu_head = gi.has_gpu_head;

    eng->plan.npu_available      = true;
    eng->plan.npu_enabled        = true;
    eng->plan.npu_lazy           = false;
    eng->plan.gpu_head_enabled   = gi.has_gpu_head;
    eng->plan.bounded_kv_enabled = (gi.global_kv_window > 0);
    snprintf(eng->plan.npu_dir, sizeof(eng->plan.npu_dir), "%s", eng->gemma4_dir);
    return 0;
}

static bool discover_dense27b_cache(const TriPiEngine *eng, char out_dir[1024]);

static int load_flung(TriPiEngine *eng) {
    TriPiFlungConfig fcfg;
    tripi_flung_config_default(&fcfg);
    fcfg.max_kv          = (eng->cfg.tmax > 0) ? eng->cfg.tmax : 4096;
    fcfg.kv_type         = (eng->cfg.kv_type == 0) ? TRIPI_FLUNG_KV_F16 : TRIPI_FLUNG_KV_Q8_0;
    fcfg.n_threads       = eng->cfg.n_threads;
    fcfg.prepack_weights = (eng->cfg.pack_attn == 0) ? 0 : 1;

    char err[256] = {0};
    eng->flung = tripi_flung_open_gguf(eng->gguf, &fcfg, err, sizeof(err));
    if (!eng->flung) {
        fprintf(stderr, "tripi_engine: flung load failed: %s\n", err[0] ? err : "unknown error");
        return -1;
    }

    if (eng->cfg.npu_policy != TRIPI_POLICY_OFF && discover_dense27b_cache(eng, eng->dense27b_dir)) {
        char nerr[256] = {0};
        if (tripi_flung_attach_npu_dir(eng->flung, eng->dense27b_dir, nerr, sizeof(nerr)) == 0) {
            eng->plan.npu_available = true;
            eng->plan.npu_enabled   = true;
            eng->plan.npu_lazy      = false;
            snprintf(eng->plan.npu_dir, sizeof(eng->plan.npu_dir), "%s", eng->dense27b_dir);
        } else if (eng->cfg.npu_cache_dir && eng->cfg.npu_cache_dir[0]) {
            fprintf(stderr, "tripi_engine: warning: FLUNG NPU attach failed (%s); falling back to CPU\n",
                    nerr[0] ? nerr : "error");
        }
    }

    TriPiFlungInfo fi;
    tripi_flung_info(eng->flung, &fi);
    eng->info.family   = TRIPI_FAMILY_FLUNG;
    eng->info.nl       = fi.nl;
    eng->info.H        = fi.H;
    eng->info.NH       = fi.NH;
    eng->info.NKV      = fi.NKV;
    eng->info.HD       = fi.HD;
    eng->info.NE       = 0;
    eng->info.TOPK     = 0;
    eng->info.FF       = fi.FF;
    eng->info.vocab    = fi.vocab;
    eng->info.tmax     = fi.max_kv;
    eng->info.kv_type  = (fi.kv_type == TRIPI_FLUNG_KV_Q8_0) ? 1 : 0;
    eng->info.kv_bytes = fi.kv_bytes;
    eng->info.has_npu  = (fi.has_npu != 0);
    eng->HC            = 1;
    return 0;
}

static bool discover_dense27b_cache(const TriPiEngine *eng, char out_dir[1024]) {
    if (!eng || !eng->gguf) return false;
    const int exp_nl = tripi_gguf_base_block_count(eng->gguf, NULL);
    const int exp_H  = (int)tripi_gguf_arch_i64(eng->gguf, "embedding_length", 0);
    const int exp_FF = (int)tripi_gguf_arch_i64(eng->gguf, "feed_forward_length", 0);
    if (eng->cfg.npu_cache_dir && eng->cfg.npu_cache_dir[0]) {
        char derr[256] = {0};
        TriPiDenseBundleHeader hdr;
        memset(&hdr, 0, sizeof(hdr));
        if (tripi_npu_dense_validate_dir(eng->cfg.npu_cache_dir, &hdr, derr, sizeof(derr)) == 0) {
            if (hdr.nl != exp_nl || hdr.H != exp_H || hdr.FF != exp_FF) {
                fprintf(stderr,
                        "tripi_engine: warning: --npu-cache '%s' geometry mismatch (cache=%dL H=%d FF=%d vs model=%dL H=%d FF=%d); falling back to CPU\n",
                        eng->cfg.npu_cache_dir, hdr.nl, hdr.H, hdr.FF, exp_nl, exp_H, exp_FF);
                return false;
            }
            if (engine_validate_json_fingerprint(eng, eng->cfg.npu_cache_dir, "meta.json", true) != 0) {
                fprintf(stderr, "tripi_engine: warning: falling back to CPU due to Dense-27B cache checkpoint mismatch\n");
                return false;
            }
            snprintf(out_dir, 1024, "%s", eng->cfg.npu_cache_dir);
            return true;
        }
        fprintf(stderr,
                "tripi_engine: warning: --npu-cache '%s' failed Dense-27B TNPU0002 validation (%s); falling back to CPU\n",
                eng->cfg.npu_cache_dir, derr[0] ? derr : "invalid bundle");
        if (strstr(derr, "not found")) {
            fprintf(stderr,
                    "tripi_engine: hint: build %s/tripi_dense27b.tnpu with 'tripi-build-tnpu --mode dense27b --cache %s'\n",
                    eng->cfg.npu_cache_dir, eng->cfg.npu_cache_dir);
        }
        return false;
    }
    const char *arch = tripi_gguf_arch(eng->gguf);
    const TriPiGgufTensor *g0 = tripi_gguf_find_tensor(eng->gguf, "blk.0.ffn_gate.weight");
    const char *tname = NULL;
    bool is_pq2 = (g0 && tripi_ggml_type_info(g0->ggml_type, &tname, NULL, NULL) == 0 &&
                   tname && strcmp(tname, "PQ2_0") == 0);
    bool is_tq1 = (g0 && tripi_ggml_type_info(g0->ggml_type, &tname, NULL, NULL) == 0 &&
                   tname && strcmp(tname, "TQ1_0") == 0);
    bool is_loopres = (tripi_gguf_arch_i64(eng->gguf, "loopres.num_loops", 0) >= 2);
    const char *sub = (strcmp(arch, "quokka") == 0) ? "matilda-quokka-1-npu-q4t"
                    : (strcmp(arch, "nanbeige") == 0) ? "nanbeige4.3-3b-npu-q4t"
                    : (strcmp(arch, "flung") == 0) ? "flung-8b-npu-q4t"
                    : (is_tq1 ? "loyal-6gb-npu-tern"
                    : (is_pq2 ? "bonsai25-27b-npu-tern-v3"
                    : (is_loopres ? "sabi-noema-1.5-npu-q4t" : "qwen3.8-27b-npu-q4t")));

    /* Search ancestor directories of GGUF (models/<model>/<file>.gguf -> models/<sub>) and $TRIPI_MODELS_DIR */
    const char *roots[4];
    int nr = 0;
    const char *env_m = getenv("TRIPI_MODELS_DIR");
    if (env_m && env_m[0]) roots[nr++] = env_m;
    char gdir[1024];
    char gparent[1024];
    snprintf(gdir, sizeof(gdir), "%s", eng->cfg.gguf_path);
    char *sl = strrchr(gdir, '/');
    if (sl) {
        *sl = '\0';
        roots[nr++] = gdir;
        char *sl2 = strrchr(gdir, '/');
        if (sl2) {
            size_t plen = (size_t)(sl2 - gdir);
            if (plen > 0 && plen < sizeof(gparent)) {
                memcpy(gparent, gdir, plen);
                gparent[plen] = '\0';
                roots[nr++] = gparent;
            }
        }
    }
    for (int i = 0; i < nr; i++) {
        char cand[1024];
        snprintf(cand, sizeof(cand), "%s/%s", roots[i], sub);
        TriPiDenseBundleHeader hdr;
        memset(&hdr, 0, sizeof(hdr));
        if (tripi_npu_dense_validate_dir(cand, &hdr, NULL, 0) == 0 &&
            hdr.nl == exp_nl && hdr.H == exp_H && hdr.FF == exp_FF &&
            engine_validate_json_fingerprint(eng, cand, "meta.json", false) == 0) {
            snprintf(out_dir, 1024, "%s", cand);
            return true;
        }
    }
    return false;
}

static bool engine_try_lazy_dense27b_init(TriPiEngine *eng) {
    if (!eng) return false;
    if (eng->dense27b_runner) return !tripi_dense27b_is_quarantined(eng->dense27b_runner);
    if (!eng->dense27b_lazy_pending || eng->dense27b_lazy_failed || !eng->dense27b_dir[0]) return false;

    tripi_mem_ledger_refresh(&eng->plan.mem);
    uint64_t total_add = eng->npu_needed_wbuf_bytes + eng->npu_needed_dma_bytes;
    if (!tripi_mem_ledger_can_admit(&eng->plan.mem, total_add, eng->npu_needed_dma_bytes)) {
        fprintf(stderr,
                "tripi_engine: lazy Dense-27B NPU init skipped under memory pressure "
                "(need_host=%.2fGiB need_cma=%.0fMiB avail=%.2fGiB cma_free=%.0fMiB cma_reclaim=%.0fMiB)\n",
                (double)total_add / (1024.0 * 1024.0 * 1024.0),
                (double)eng->npu_needed_dma_bytes / (1024.0 * 1024.0),
                (double)eng->plan.mem.mem_avail_bytes / (1024.0 * 1024.0 * 1024.0),
                (double)eng->plan.mem.cma_free_bytes / (1024.0 * 1024.0),
                (double)eng->plan.mem.cma_reclaimable_bytes / (1024.0 * 1024.0));
        eng->dense27b_lazy_failed = true;
        eng->dense27b_lazy_pending = false;
        (void)tripi_v2_set_active_threads(tripi_v2_get_spawned_threads());
        return false;
    }

    char derr[256];
    double t_no0 = now_sec();
    TriPiDense27BRunner *dr = tripi_dense27b_open(eng->dense27b_dir, eng->gguf,
                                                  eng->info.nl, eng->info.H, eng->info.FF,
                                                  -1, derr, sizeof(derr));
    if (!dr) {
        fprintf(stderr, "tripi_engine: Dense-27B NPU open failed (%s)\n", derr);
        eng->dense27b_lazy_failed = true;
        eng->dense27b_lazy_pending = false;
        (void)tripi_v2_set_active_threads(tripi_v2_get_spawned_threads());
        return false;
    }
    eng->info.load_timers.npu_open_ms += (now_sec() - t_no0) * 1e3;
    {
        TriPiNpuDenseInfo dni;
        tripi_dense27b_info(dr, &dni);
        eng->info.load_timers.npu_gm_preload_ms += dni.gm_preload_s * 1e3;
    }
    eng->dense27b_runner = dr;
    eng->plan.mem.npu_wbuf_bytes = eng->npu_needed_wbuf_bytes;
    eng->plan.mem.npu_dma_bytes  = eng->npu_needed_dma_bytes;
    eng->info.has_npu = true;
    eng->dense27b_lazy_pending = false;
    return true;
}

static bool engine_try_lazy_npu_init(TriPiEngine *eng) {
    if (!eng || eng->npu_runner) return (eng && eng->npu_runner != NULL);
    if (!eng->npu_lazy_pending || eng->npu_lazy_failed || !eng->cfg.npu_cache_dir) return false;

    /* Re-check physical memory ledger immediately before lazy NPU allocation */
    tripi_mem_ledger_refresh(&eng->plan.mem);
    uint64_t total_add = eng->npu_needed_wbuf_bytes + eng->npu_needed_dma_bytes;
    if (!tripi_mem_ledger_can_admit(&eng->plan.mem, total_add, eng->npu_needed_dma_bytes)) {
        fprintf(stderr,
                "tripi_engine: lazy NPU init skipped under memory pressure (need %.2f GiB, avail %.2f GiB)\n",
                (double)total_add / (1024.0 * 1024.0 * 1024.0),
                (double)eng->plan.mem.mem_avail_bytes / (1024.0 * 1024.0 * 1024.0));
        eng->npu_lazy_failed = true;
        eng->npu_lazy_pending = false;
        return false;
    }

    double t_no0 = now_sec();
    TriPiNpuMoe *npu = tripi_npu_moe_open(eng->cfg.npu_cache_dir, eng->cfg.split_e);
    if (!npu || engine_attach_npu_internal(eng, npu, true) != 0) {
        if (npu) tripi_npu_moe_close(npu);
        eng->npu_lazy_failed = true;
        eng->npu_lazy_pending = false;
        return false;
    }
    eng->info.load_timers.npu_open_ms += (now_sec() - t_no0) * 1e3;
    {
        TriPiNpuMoeInfo mni;
        tripi_npu_moe_info(npu, &mni);
        eng->info.load_timers.npu_gm_preload_ms += mni.gm_preload_s * 1e3;
    }
    TriPiNpuMoeStats ns;
    tripi_npu_moe_stats(npu, &ns);
    eng->plan.mem.npu_wbuf_bytes = ns.wbuf_physical_bytes;
    eng->plan.mem.npu_dma_bytes  = ns.dma_physical_bytes;
    eng->npu_lazy_pending = false;
    return true;
}

TriPiEngine *tripi_engine_create(const TriPiEngineConfig *cfg) {
    if (!cfg || !cfg->gguf_path || !cfg->gguf_path[0]) return NULL;
    uint32_t abi_got = 0, abi_exp = 0;
    if (tripi_v2_check_abi(&abi_got, &abi_exp) != 0) {
        fprintf(stderr, "tripi_engine: libtripi_v2 ABI mismatch: runtime=0x%08x expected=0x%08x (rebuild binaries and shared libraries together)\n",
                abi_got, abi_exp);
        return NULL;
    }
    if (!tripi_policy_valid(cfg->npu_policy) ||
        !tripi_policy_valid(cfg->gpu_head_policy) ||
        !tripi_policy_valid(cfg->bounded_kv_policy)) {
        fprintf(stderr, "tripi_engine: invalid TriPiPolicy value (must be -1, 0, or 1)\n");
        return NULL;
    }
    double t0 = now_sec();

    TriPiEngine *eng = (TriPiEngine *)calloc(1, sizeof(TriPiEngine));
    if (!eng) return NULL;
    eng->dma_lat_fd = -1;
    eng->cfg = *cfg;
    eng->cfg.gguf_path     = keep_strdup(&eng->keep, cfg->gguf_path);
    eng->cfg.eagle3_path   = keep_strdup(&eng->keep, cfg->eagle3_path);
    eng->cfg.mtp_gguf_path = keep_strdup(&eng->keep, cfg->mtp_gguf_path);
    eng->cfg.drafter_path     = keep_strdup(&eng->keep, cfg->drafter_path);
    eng->cfg.solospec_dir     = keep_strdup(&eng->keep, cfg->solospec_dir);
    eng->cfg.draft_heads_path = keep_strdup(&eng->keep, cfg->draft_heads_path);
    eng->cfg.tstream_path     = keep_strdup(&eng->keep, cfg->tstream_path);
    eng->cfg.npu_cache_dir = keep_strdup(&eng->keep, cfg->npu_cache_dir);
    eng->cfg.spv_dir       = keep_strdup(&eng->keep, cfg->spv_dir);
    if (!eng->cfg.gguf_path) { tripi_engine_destroy(eng); return NULL; }
    if (eng->cfg.tmax <= 0) eng->cfg.tmax = 4096;

    tripi_mem_ledger_init(&eng->plan.mem);

    double t_gg0 = now_sec();
    eng->gguf = tripi_gguf_open(eng->cfg.gguf_path);
    if (!eng->gguf) { tripi_engine_destroy(eng); return NULL; }
    (void)tripi_hash_gguf_model(eng->gguf, 0, eng->model_fp);
    eng->info.load_timers.gguf_open_ms = (now_sec() - t_gg0) * 1e3;

    double t_tk0 = now_sec();
    eng->tok = tripi_tok_from_gguf(eng->gguf);
    if (!eng->tok) { tripi_engine_destroy(eng); return NULL; }
    eng->info.load_timers.tok_init_ms = (now_sec() - t_tk0) * 1e3;
    eng->pld = tripi_pld_create(3, 12, 2);

    const char *arch = tripi_gguf_arch(eng->gguf);
    snprintf(eng->info.arch, sizeof(eng->info.arch), "%s", arch);

    uint64_t gguf_total_bytes = 0;
    for (int s = 0; s < tripi_gguf_num_shards(eng->gguf); s++) {
        gguf_total_bytes += tripi_gguf_shard_size(eng->gguf, s);
    }
    eng->plan.mem.file_map_bytes = gguf_total_bytes;

    int ne = (int)tripi_gguf_arch_i64(eng->gguf, "expert_count", 0);
    TriPiModelFamily target_fam;
    if (strcmp(arch, "gemma4") == 0 || strcmp(arch, "gemma3n") == 0) {
        target_fam = TRIPI_FAMILY_GEMMA4;
    } else if (strcmp(arch, "flung") == 0) {
        target_fam = TRIPI_FAMILY_FLUNG;
    } else if (strcmp(arch, "qwen4exp") == 0) {
        target_fam = TRIPI_FAMILY_QWEN4;
    } else if (strcmp(arch, "gpt-oss") == 0) {
        target_fam = TRIPI_FAMILY_GPTOSS;
    } else if (ne > 0 || strcmp(arch, "qwen3moe") == 0 || strcmp(arch, "qwen35moe") == 0 ||
               strcmp(arch, "qwen35") == 0 || strcmp(arch, "smallthinker") == 0 ||
               strcmp(arch, "lfm2moe") == 0 || strcmp(arch, "minicpm5_moe") == 0 ||
               strcmp(arch, "lfm3") == 0 || strcmp(arch, "nanbeige") == 0 ||
               strcmp(arch, "quokka") == 0 || strcmp(arch, "zaya1") == 0) {
        target_fam = TRIPI_FAMILY_MOE;
    } else {
        target_fam = TRIPI_FAMILY_DENSE;
    }
    if (!family_claim(target_fam)) {
        fprintf(stderr, "tripi_engine: global backend family %d is already owned by another active engine\n",
                (int)target_fam);
        tripi_engine_destroy(eng);
        return NULL;
    }
    eng->owns_family_slot = true;
    eng->owned_family     = target_fam;

    /* Resolve evidence-driven defaults: CPU phase, KV dtype, Bounded-KV policy, GPU head */
    bool is_tiny_dense = (target_fam == TRIPI_FAMILY_DENSE && gguf_total_bytes < (1536ULL << 20));
    bool is_dense27b_arch = (strcmp(arch, "qwen35") == 0 || strcmp(arch, "quokka") == 0 || strcmp(arch, "nanbeige") == 0);
    bool is_dense27b_npu_cand = (target_fam == TRIPI_FAMILY_MOE && ne == 0 && is_dense27b_arch &&
                                 eng->cfg.npu_policy != TRIPI_POLICY_OFF &&
                                 discover_dense27b_cache(eng, eng->dense27b_dir));
    TriPiCpuPhase cpu_phase = is_tiny_dense ? TRIPI_CPU_PHASE_TINY_DENSE
                            : ((is_dense27b_npu_cand || target_fam == TRIPI_FAMILY_GEMMA4)
                               ? TRIPI_CPU_PHASE_COOP_3WAY : TRIPI_CPU_PHASE_MOE_DECODE);
    tripi_planner_select_cpus(cpu_phase, eng->cfg.n_threads, &eng->plan.cpu);
    tripi_planner_init_bw_profile(eng->plan.cpu.is_cix_p1, &eng->plan.bw);
    eng->plan.rec_moe_split_e = -1;
    eng->cfg.n_threads = eng->plan.cpu.n_threads;

    /* B6 calibrated M=1 head split estimate (honors TRIPI_GPU_HEAD_FMT; used when
     * gpu_head_policy == ON without explicit gpu_head_frac, and logged in --log-plan). */
    {
        const TriPiGgufTensor *out_t = tripi_gguf_find_tensor(eng->gguf, "output.weight");
        if (!out_t) out_t = tripi_gguf_find_tensor(eng->gguf, "token_embd.weight");
        if (out_t && out_t->ndims >= 2 && out_t->nbytes > 0) {
            double k_dim = (double)out_t->dims[0];
            double v_dim = (double)out_t->dims[1];
            bool use_q4_gpu = engine_gpu_head_wants_q4(out_t, true);
            double gpu_full_b = use_q4_gpu ? (v_dim * k_dim * (5.0 / 8.0))
                                           : (v_dim * (k_dim + (k_dim / 32.0) * 2.0));
            double cpu_scale = (out_t->ggml_type == 8 /* Q8_0 */) ? 0.96 : 0.85;
            eng->plan.rec_gpu_head_frac = tripi_planner_recommend_gpu_head_frac(
                &eng->plan.bw, (double)out_t->nbytes, gpu_full_b, 1, cpu_scale,
                &eng->plan.est_head_cpu_ms, &eng->plan.est_head_split_ms);
        }
    }

    if (eng->cfg.kv_type < 0) {
        bool prefer_q8_kv = (strcmp(arch, "qwen4exp") == 0 ||
                             strcmp(arch, "qwen35moe") == 0 ||
                             strcmp(arch, "quokka") == 0 ||
                             strcmp(arch, "flung") == 0 ||
                             (strcmp(arch, "qwen3moe") == 0 && gguf_total_bytes > (10ULL << 30)));
        eng->cfg.kv_type = prefer_q8_kv ? 1 : 0;
    }
    eng->plan.resolved_kv_type = eng->cfg.kv_type;

    if (eng->cfg.bounded_kv_policy == TRIPI_POLICY_OFF && eng->cfg.kv_window <= 0) {
        eng->cfg.kv_window = 0;
        eng->plan.bounded_kv_enabled = false;
    } else if (eng->cfg.bounded_kv_policy == TRIPI_POLICY_ON && eng->cfg.kv_window <= 0) {
        eng->cfg.kv_window = 2048;
        if (eng->cfg.kv_sinks <= 0) eng->cfg.kv_sinks = 64;
        eng->plan.bounded_kv_enabled = true;
    } else {
        eng->plan.bounded_kv_enabled = (eng->cfg.kv_window > 0);
    }

    if (eng->cfg.gpu_head_policy == TRIPI_POLICY_ON && eng->cfg.gpu_head_frac <= 0.0f) {
        /* TRIPI_POLICY_ON with gpu_head_frac <= 0 requests B6 calibrated placement (may select 0.0 on
         * small vocabularies where GPU dispatch latency outweighs split savings). */
        eng->cfg.gpu_head_frac = eng->plan.rec_gpu_head_frac;
    } else if (eng->cfg.gpu_head_policy == TRIPI_POLICY_OFF && eng->cfg.gpu_head_frac <= 0.0f) {
        eng->cfg.gpu_head_frac = 0.0f;
    } else if (eng->cfg.gpu_head_policy == TRIPI_POLICY_OFF) {
        /* Explicit gpu_head_frac > 0 with default zero-init gpu_head_policy keeps backward compat */
    }
    eng->plan.gpu_head_frac    = eng->cfg.gpu_head_frac;
    eng->plan.gpu_head_enabled = (eng->cfg.gpu_head_frac > 0.0f);

    /* Init Cortex-A720 worker pool using explicit verified planner CPU list */
    int lfd = open("/dev/cpu_dma_latency", O_WRONLY);
    if (lfd >= 0) {
        int32_t zero = 0;
        if (write(lfd, &zero, sizeof(zero)) == (ssize_t)sizeof(zero)) eng->dma_lat_fd = lfd;
        else close(lfd);
    }
    if (target_fam != TRIPI_FAMILY_GEMMA4 && target_fam != TRIPI_FAMILY_FLUNG) {
        const char *pt_env = getenv("TRIPI_F9_PHASE_THREADS");
        bool allow_phase_thr = (!pt_env || !pt_env[0] || atoi(pt_env) != 0);
        if (allow_phase_thr && is_dense27b_npu_cand && eng->plan.cpu.is_cix_p1 &&
            eng->plan.cpu.n_threads == 7 && eng->plan.cpu.npu_host_cpu == 0) {
            /* Phase 8 F9: spawn 8 A720 workers with cpu0 as parked tid=7.
             * NPU prefill/verify runs on 7 cores (cpu0 exclusive to NPU worker);
             * pure-CPU M=1 decode wakes tid=7 (cpu0) for full 8-core A720 speed. */
            int coop8[8];
            for (int i = 0; i < 7; i++) coop8[i] = eng->plan.cpu.cpu_ids[i];
            coop8[7] = eng->plan.cpu.npu_host_cpu;
            tripi_v2_init_pool(8, coop8);
            tripi_v2_set_active_threads(7);
        } else {
            tripi_v2_init_pool(eng->plan.cpu.n_threads, eng->plan.cpu.cpu_ids);
        }
    }

    if (target_fam != TRIPI_FAMILY_MOE &&
        (tripi_gguf_arch_i64(eng->gguf, "loopres.num_loops", 0) >= 2 || gguf_has_loopres_tensors(eng->gguf))) {
        fprintf(stderr,
                "tripi_engine: error: LoopRes model detected on arch=%s (unsupported family); refusing to silently skip Pass 2\n",
                arch);
        tripi_engine_destroy(eng);
        return NULL;
    }

    int rc = -1;
    if (target_fam == TRIPI_FAMILY_GEMMA4)      rc = load_gemma4(eng);
    else if (target_fam == TRIPI_FAMILY_FLUNG)  rc = load_flung(eng);
    else if (target_fam == TRIPI_FAMILY_QWEN4)  rc = load_qwen4(eng);
    else if (target_fam == TRIPI_FAMILY_GPTOSS) rc = load_gptoss(eng);
    else if (target_fam == TRIPI_FAMILY_MOE)    rc = load_moe_family(eng);
    else                                        rc = load_dense_gqa(eng);
    if (rc != 0) {
        fprintf(stderr, "tripi_engine: failed to load arch=%s (%s)\n", arch, eng->cfg.gguf_path);
        tripi_engine_destroy(eng);
        return NULL;
    }
    eng->plan.mem.host_anon_bytes += eng->info.kv_bytes;

    eng->info.can_batch = (!eng->info.has_stream &&
                           !eng->info.has_loopres &&
                           ((eng->info.family == TRIPI_FAMILY_MOE && eng->info.NE > 0) ||
                            eng->info.family == TRIPI_FAMILY_QWEN4));
    eng->info.kv_window = eng->cfg.kv_window;
    eng->info.kv_sinks  = eng->cfg.kv_sinks;
    snprintf(eng->info.model_fp, sizeof(eng->info.model_fp), "%s", eng->model_fp);
    {
        TriPiSha256 th;
        tripi_sha256_init(&th);
        int32_t tmeta[6] = {
            tripi_tok_vocab_size(eng->tok),
            (int32_t)tripi_tok_mode(eng->tok),
            tripi_tok_bos_id(eng->tok),
            tripi_tok_eos_id(eng->tok),
            tripi_tok_eot_id(eng->tok),
            tripi_tok_pad_id(eng->tok)
        };
        tripi_sha256_update(&th, tmeta, sizeof(tmeta));
        int32_t vs = tmeta[0];
        int32_t stride = (vs > 256) ? (vs / 256) : 1;
        for (int32_t tid = 0; tid < vs; tid += stride) {
            uint32_t pl = 0;
            const char *ps = tripi_tok_piece(eng->tok, tid, &pl);
            if (ps && pl > 0) tripi_sha256_update(&th, ps, pl);
        }
        uint8_t dig[TRIPI_SHA256_BYTES];
        tripi_sha256_final(&th, dig);
        tripi_sha256_hex(dig, eng->info.tok_fp);
    }

    /* Compute logical kernel weight bytes per M=1 pass (I2; distinct from physical DRAM traffic).
     * For Gemma-4, sum actual packed runtime tier bytes (NPU wbuf + GPU chain + head pack) so
     * fast/balanced/lossless tiers reflect their true weight footprints rather than the Q8 GGUF.
     * For non-Gemma models, sum active GGUF tensor bytes and include tied token_embd.weight when
     * output.weight is absent. */
    if (eng->info.family == TRIPI_FAMILY_GEMMA4 && eng->gemma4_runner) {
        TriPiGemma4Info gi;
        tripi_gemma4_info(eng->gemma4_runner, &gi);
        uint64_t g4_b = gi.npu_wbuf_bytes + gi.chain_pack_bytes + gi.head_pack_bytes;
        eng->est_active_bytes_per_tok = (double)g4_b;
    } else {
        double act_b = 0.0;
        bool has_output_w = (tripi_gguf_find_tensor(eng->gguf, "output.weight") != NULL);
        uint64_t nt_all = tripi_gguf_num_tensors(eng->gguf);
        for (uint64_t i = 0; i < nt_all; i++) {
            const TriPiGgufTensor *t = tripi_gguf_tensor_at(eng->gguf, i);
            if (!t || !t->name) continue;
            if (strstr(t->name, "per_layer") || strstr(t->name, "nextn.")) continue;
            if (strstr(t->name, "token_embd.")) {
                if (!has_output_w && strcmp(t->name, "token_embd.weight") == 0) act_b += (double)t->nbytes;
                continue;
            }
            double mult = 1.0;
            if (eng->info.has_loopres && strncmp(t->name, "blk.", 4) == 0) {
                char *endp = NULL;
                long lid = strtol(t->name + 4, &endp, 10);
                if (endp && *endp == '.' && lid >= eng->info.loopres_loop_start && lid < eng->info.loopres_loop_end) {
                    mult = (double)eng->info.loopres_num_loops;
                }
            } else if (eng->info.num_loops > 1 && strncmp(t->name, "blk.", 4) == 0) {
                mult = (double)eng->info.num_loops;
            }
            if (strstr(t->name, "_exps.") && eng->info.NE > 0 && eng->info.TOPK > 0) {
                act_b += mult * (double)t->nbytes * ((double)eng->info.TOPK / (double)eng->info.NE);
            } else {
                act_b += mult * (double)t->nbytes;
            }
        }
        eng->est_active_bytes_per_tok = act_b;
    }

    eng->h_buf       = (float *)aligned64_alloc((size_t)eng->info.H * sizeof(float));
    eng->x_raw_buf   = (float *)aligned64_alloc((size_t)eng->info.H * sizeof(float));
    eng->h_nextn_buf = (float *)aligned64_alloc((size_t)(eng->HC * eng->info.H) * sizeof(float));
    eng->logits_buf  = (float *)aligned64_alloc((size_t)eng->info.vocab * sizeof(float));
    eng->gen_out_cap = 512;
    eng->gen_out_buf = (int32_t *)malloc((size_t)eng->gen_out_cap * sizeof(int32_t));
    eng->gen_itl_cap = 512;
    eng->gen_itl_buf = (double *)malloc((size_t)eng->gen_itl_cap * sizeof(double));
    eng->gen_pass_cap      = 512;
    eng->gen_pass_ms_buf   = (double *)malloc((size_t)eng->gen_pass_cap * sizeof(double));
    eng->gen_pass_toks_buf = (double *)malloc((size_t)eng->gen_pass_cap * sizeof(double));
    eng->spec_h0     = (float *)aligned64_alloc((size_t)(eng->HC * eng->info.H) * sizeof(float));
    eng->spec_h1     = (float *)aligned64_alloc((size_t)(eng->HC * eng->info.H) * sizeof(float));
    eng->spec_h2     = (float *)aligned64_alloc((size_t)(eng->HC * eng->info.H) * sizeof(float));
    eng->spec_h3     = (float *)aligned64_alloc((size_t)eng->info.H * sizeof(float));
    eng->spec_hall   = (float *)aligned64_alloc(17u * (size_t)eng->info.H * sizeof(float));
    eng->gpu_head_rot_buf = (float *)aligned64_alloc(17u * (size_t)eng->info.H * sizeof(float));
    if (!eng->h_buf || !eng->x_raw_buf || !eng->h_nextn_buf || !eng->logits_buf ||
        !eng->gen_out_buf || !eng->gen_itl_buf || !eng->gen_pass_ms_buf || !eng->gen_pass_toks_buf ||
        !eng->spec_h0 || !eng->spec_h1 ||
        !eng->spec_h2 || !eng->spec_h3 || !eng->spec_hall || !eng->gpu_head_rot_buf) {
        tripi_engine_destroy(eng);
        return NULL;
    }

    if (is_dense27b_npu_cand && eng->dense27b_dir[0]) {
        TriPiDenseBundleHeader dhdr;
        char derr[256] = {0};
        double t_nv0 = now_sec();
        int vrc = tripi_npu_dense_validate_dir(eng->dense27b_dir, &dhdr, derr, sizeof(derr));
        eng->info.load_timers.npu_validate_ms += (now_sec() - t_nv0) * 1e3;
        if (vrc == 0 &&
            dhdr.nl == eng->info.nl && dhdr.H == eng->info.H && dhdr.FF == eng->info.FF) {
            eng->plan.npu_available = true;
            snprintf(eng->plan.npu_dir, sizeof(eng->plan.npu_dir), "%s", eng->dense27b_dir);
            eng->npu_needed_wbuf_bytes = (uint64_t)dhdr.nl * dhdr.pack_bytes;
            eng->npu_needed_dma_bytes  = 160ULL * 1024ULL * 1024ULL;
            eng->plan.npu_enabled = true;
            eng->plan.npu_lazy    = (eng->cfg.eager_npu == 0 && eng->cfg.npu_policy != TRIPI_POLICY_ON);
            eng->dense27b_lazy_pending = true;
            if (!eng->plan.npu_lazy) {
                (void)engine_try_lazy_dense27b_init(eng);
            }
        } else if (eng->cfg.npu_cache_dir && eng->cfg.npu_cache_dir[0]) {
            if (vrc != 0) {
                fprintf(stderr,
                        "tripi_engine: warning: --npu-cache '%s' failed Dense-27B validation (%s); falling back to CPU\n",
                        eng->dense27b_dir, derr[0] ? derr : "invalid bundle");
            } else {
                fprintf(stderr,
                        "tripi_engine: warning: --npu-cache '%s' Dense-27B geometry mismatch "
                        "(bundle nl=%d H=%d FF=%d vs model nl=%d H=%d FF=%d); falling back to CPU\n",
                        eng->dense27b_dir, dhdr.nl, dhdr.H, dhdr.FF, eng->info.nl, eng->info.H, eng->info.FF);
            }
        }
    }

    bool want_npu = (eng->cfg.npu_cache_dir && eng->cfg.npu_cache_dir[0] &&
                     eng->cfg.npu_policy != TRIPI_POLICY_OFF &&
                     !eng->info.has_stream && !eng->info.has_loopres &&
                     arch_supports_tnpu_moe(eng->info.arch) &&
                     (eng->info.family == TRIPI_FAMILY_QWEN4 || eng->info.family == TRIPI_FAMILY_MOE));
    if (want_npu) {
        TriPiNpuBundleHeader nhdr;
        char verr[256] = {0};
        double t_nv0 = now_sec();
        int mrc = engine_validate_npu_manifest(eng, eng->cfg.npu_cache_dir);
        int vrc = (mrc == 0)
                ? tripi_npu_validate_dir(eng->cfg.npu_cache_dir, &nhdr, verr, sizeof(verr)) : -1;
        eng->info.load_timers.npu_validate_ms += (now_sec() - t_nv0) * 1e3;
        if (vrc == 0) {
            eng->plan.npu_available = true;
            snprintf(eng->plan.npu_dir, sizeof(eng->plan.npu_dir), "%s", eng->cfg.npu_cache_dir);
            eng->npu_needed_wbuf_bytes = (uint64_t)nhdr.nl * nhdr.pack_bytes;
            eng->npu_needed_dma_bytes  = 320ULL * 1024ULL * 1024ULL;
            eng->plan.npu_enabled = true;
            eng->plan.npu_lazy    = (eng->cfg.eager_npu == 0);
            eng->npu_lazy_pending = true;
            if (eng->cfg.eager_npu != 0) {
                (void)engine_try_lazy_npu_init(eng);
            }
        } else if (mrc != 0) {
            fprintf(stderr,
                    "tripi_engine: warning: --npu-cache '%s' failed manifest check; falling back to CPU\n",
                    eng->cfg.npu_cache_dir);
        } else {
            fprintf(stderr,
                    "tripi_engine: warning: --npu-cache '%s' failed MoE TNPU0001 validation (%s); falling back to CPU\n",
                    eng->cfg.npu_cache_dir, verr[0] ? verr : "invalid bundle");
            if (strstr(verr, "bundle not found")) {
                fprintf(stderr,
                        "tripi_engine: hint: build %s/tripi_moe.tnpu with 'tripi-build-tnpu --mode moe --cache %s' "
                        "(or download a matching weight-free tripi_moe.tnpu from the TriPi GitHub release)\n",
                        eng->cfg.npu_cache_dir, eng->cfg.npu_cache_dir);
            }
        }
    } else if (eng->cfg.npu_cache_dir && eng->cfg.npu_cache_dir[0] &&
               eng->cfg.npu_policy != TRIPI_POLICY_OFF &&
               eng->info.family != TRIPI_FAMILY_GEMMA4 &&
               eng->info.family != TRIPI_FAMILY_FLUNG &&
               !(eng->info.family == TRIPI_FAMILY_MOE && eng->info.NE == 0 && is_dense27b_arch)) {
        fprintf(stderr,
                "tripi_engine: warning: --npu-cache '%s' ignored for arch='%s' (stream=%d); falling back to CPU\n",
                eng->cfg.npu_cache_dir, eng->info.arch, eng->info.has_stream ? 1 : 0);
    }

    if (eng->cfg.drafter_path && eng->cfg.drafter_path[0] &&
        (eng->info.family == TRIPI_FAMILY_MOE || eng->info.family == TRIPI_FAMILY_QWEN4 ||
         eng->info.family == TRIPI_FAMILY_GEMMA4)) {
        char derr[256];
        int dr_tmax = (eng->info.family == TRIPI_FAMILY_GEMMA4)
                    ? ((eng->cfg.tmax > 4096) ? eng->cfg.tmax : 4096)
                    : eng->cfg.tmax;
        double t_dr0 = now_sec();
        eng->drafter = tripi_drafter_open(eng->cfg.drafter_path, eng->gguf, eng->tok,
                                          eng->cfg.spv_dir, dr_tmax, 1, 1,
                                          eng->cfg.drafter_head_vocab, derr, sizeof(derr));
        eng->info.load_timers.drafter_open_ms += (now_sec() - t_dr0) * 1e3;
        if (eng->drafter) {
            TriPiDrafterInfo di;
            tripi_drafter_info(eng->drafter, &di);
            eng->drafter_bytes_per_pass = (double)di.pack_bytes;
            if (eng->info.family == TRIPI_FAMILY_MOE) {
                tripi_v2_moe_set_aux_layers(di.capture_layers, di.n_aux);
            } else if (eng->info.family == TRIPI_FAMILY_QWEN4) {
                tripi_v2_q4_set_aux_layers(di.capture_layers, di.n_aux);
            }
            eng->info.has_drafter = true;
        } else {
            fprintf(stderr, "tripi_engine: warning: drafter load failed (%s)\n", derr);
        }
    }
    if (eng->cfg.solospec_dir && eng->cfg.solospec_dir[0] && eng->info.family == TRIPI_FAMILY_MOE) {
        char serr[256];
        int wo_k = (eng->moe_spec.gdn_nv > 0 && eng->moe_spec.gdn_dv > 0)
                 ? (eng->moe_spec.gdn_nv * eng->moe_spec.gdn_dv)
                 : (eng->info.NH * eng->info.HD);
        eng->solospec = tripi_solospec_open(eng->cfg.solospec_dir, eng->info.nl, eng->info.H, wo_k,
                                            eng->moe_spec.gdn_nk, eng->moe_spec.gdn_nv, eng->moe_spec.gdn_dv,
                                            serr, sizeof(serr));
        if (eng->solospec) {
            eng->info.has_solospec = true;
        } else {
            fprintf(stderr, "tripi_engine: warning: solospec load failed (%s)\n", serr);
        }
    }
    if (strcmp(eng->info.arch, "zaya1") == 0) {
        const char *dhp = eng->cfg.draft_heads_path;
        const char *zsf_env = getenv("TRIPI_ZAYA_SF");
        bool zsf_want = (dhp && dhp[0]) || (zsf_env && zsf_env[0] && atoi(zsf_env) > 0);
        if (zsf_want && (!dhp || !dhp[0])) {
            char cand[1024];
            snprintf(cand, sizeof(cand), "%s", eng->cfg.gguf_path);
            char *sl = strrchr(cand, '/');
            if (sl) {
                snprintf(sl + 1, sizeof(cand) - (size_t)(sl + 1 - cand), "draft-heads.safetensors");
            } else {
                snprintf(cand, sizeof(cand), "draft-heads.safetensors");
            }
            struct stat st_dh;
            if (stat(cand, &st_dh) == 0 && S_ISREG(st_dh.st_mode)) {
                snprintf(eng->zaya_heads_path, sizeof(eng->zaya_heads_path), "%s", cand);
                dhp = eng->zaya_heads_path;
            }
        }
        if (zsf_want && dhp && dhp[0]) {
            char zerr[256] = {0};
            double t_zh0 = now_sec();
            eng->zaya_heads = tripi_zaya_heads_open(dhp, eng->tok, eng->info.vocab, eng->info.H,
                                                    1 /* Q4_g128 */, eng->cfg.drafter_head_vocab,
                                                    zerr, sizeof(zerr));
            eng->info.load_timers.drafter_open_ms += (now_sec() - t_zh0) * 1e3;
            if (eng->zaya_heads) {
                eng->info.has_zaya_heads = true;
            } else {
                fprintf(stderr, "tripi_engine: warning: ZAYA1.5 draft-heads load failed (%s)\n",
                        zerr[0] ? zerr : "unknown error");
            }
        }
    }

    /* Reflect actual GPU head init result in resolved plan (for non-Gemma families) */
    if (eng->info.family != TRIPI_FAMILY_GEMMA4) {
        eng->plan.gpu_head_enabled = eng->gpu_head.active;
        if (!eng->gpu_head.active) eng->plan.gpu_head_frac = 0.0f;
    }

    /* B6 CPU-equivalent active-byte decode baseline + prefill MoE NPU split recommendation */
    {
        TriPiOpWorkload dw;
        memset(&dw, 0, sizeof(dw));
        dw.phase        = TRIPI_PHASE_DECODE;
        dw.kernel_class = (eng->info.NE > 0) ? TRIPI_KERNEL_ROUTED_MOE : TRIPI_KERNEL_DENSE_FFN;
        dw.batch_m      = 1;
        dw.cpu_threads  = eng->plan.cpu.n_threads;
        dw.cpu_bytes    = eng->est_active_bytes_per_tok;
        dw.cpu_bw_scale = 0.80;
        dw.serial_ms    = (double)(eng->info.has_loopres ? eng->info.loopres_effective_nl : eng->info.nl) * 0.08;
        TriPiPlacementEst de = tripi_planner_estimate_op(&eng->plan.bw, &dw);
        eng->plan.est_decode_step_ms = de.total_ms;

        if (eng->info.NE > 16 && eng->info.TOPK > 0 && eng->info.H > 0) {
            const TriPiGgufTensor *g0 = NULL, *u0 = NULL, *d0 = NULL;
            for (int ml = 0; ml < eng->info.nl && !d0; ml++) {
                const TriPiGgufTensor *tg = tripi_gguf_find_tensor_fmt(eng->gguf, "blk.%d.ffn_gate_exps.weight", ml);
                const TriPiGgufTensor *tu = tripi_gguf_find_tensor_fmt(eng->gguf, "blk.%d.ffn_up_exps.weight", ml);
                const TriPiGgufTensor *td = tripi_gguf_find_tensor_fmt(eng->gguf, "blk.%d.ffn_down_exps.weight", ml);
                if (tg && tu && td) { g0 = tg; u0 = tu; d0 = td; }
            }
            if (g0 && u0 && d0) {
                double e_bytes = (double)(g0->nbytes + u0->nbytes + d0->nbytes) / (double)eng->info.NE;
                double ff_exp = (double)g0->dims[1];
                double e_w = 3.0 * (double)eng->info.H * ff_exp;
                double npu_e_bytes = e_w * (4.125 / 8.0);
                eng->moe_exp_bytes_per_e   = e_bytes;
                eng->moe_exp_weights_per_e = e_w;
                if (eng->plan.bw.calibrated_cix_p1) {
                    eng->plan.rec_moe_split_e = tripi_planner_recommend_moe_split_e(
                        &eng->plan.bw, eng->info.NE, eng->info.TOPK, e_bytes, npu_e_bytes, e_w, 48, 0.82);
                }
            }
        }
    }

    tripi_mem_ledger_refresh(&eng->plan.mem);
    if (eng->cfg.log_plan) tripi_planner_log_summary(eng->info.arch, &eng->plan);

    eng->info.load_s = now_sec() - t0;
    return eng;
}

void tripi_engine_destroy(TriPiEngine *eng) {
    if (!eng) return;
    if (eng->npu_runner && eng->npu_owned) {
        tripi_npu_moe_close(eng->npu_runner);
        eng->npu_runner = NULL;
    }
    if (eng->dense27b_runner) {
        tripi_dense27b_close(eng->dense27b_runner);
        eng->dense27b_runner = NULL;
    }
    free(eng->gpu_head_rot_buf);
    eng->gpu_head_rot_buf = NULL;
    if (eng->dma_lat_fd >= 0) { close(eng->dma_lat_fd); eng->dma_lat_fd = -1; }
    free(eng->npu_top_ids);
    free(eng->npu_top_wts);
    if (eng->info.family == TRIPI_FAMILY_DENSE && eng->dense_spec.nl > 0) {
        tripi_v2_dense_free();
    } else if (eng->info.family == TRIPI_FAMILY_MOE && eng->moe_spec.nl > 0) {
        if (eng->info.has_mtp) tripi_v2_moe_mtp_free();
        tripi_v2_moe_free();
    } else if (eng->info.family == TRIPI_FAMILY_QWEN4 && eng->q4_spec.nl > 0) {
        tripi_v2_q4_free();
    } else if (eng->info.family == TRIPI_FAMILY_GPTOSS && eng->go_spec.nl > 0) {
        if (eng->info.has_eagle3) tripi_v2_eagle3_free();
        tripi_v2_gptoss_free();
    } else if (eng->info.family == TRIPI_FAMILY_FLUNG && eng->flung) {
        tripi_flung_destroy(eng->flung);
        eng->flung = NULL;
    }
    if (eng->owns_family_slot) {
        if (eng->owned_family != TRIPI_FAMILY_GEMMA4 && eng->owned_family != TRIPI_FAMILY_FLUNG) {
            tripi_v2_restore_caller_affinity();
        }
        family_release(eng->owned_family);
        eng->owns_family_slot = false;
    }

    if (eng->stream_store) tripi_stream_destroy(eng->stream_store);
    if (eng->ple_store)    tripi_stream_destroy(eng->ple_store);
    for (int i = 0; i < eng->n_stream_fds; i++) {
        if (eng->stream_fds[i] >= 0) close(eng->stream_fds[i]);
    }
    free(eng->stream_fds);

    tripi_solospec_detach();
    tripi_solospec_close(eng->solospec);
    tripi_drafter_close(eng->drafter);
    tripi_zaya_heads_close(eng->zaya_heads);
    eng->drafter = NULL;
    eng->solospec = NULL;
    eng->zaya_heads = NULL;

    /* Close Gemma-4 runner AFTER drafter because tripi_gemma4_close shuts down libtripi_cix */
    if (eng->gemma4_runner) {
        tripi_gemma4_close(eng->gemma4_runner);
        eng->gemma4_runner = NULL;
    }

    if (eng->gpu_head.active) {
        if (eng->gpu_head.shutdown) eng->gpu_head.shutdown();
        if (eng->gpu_head.dl) dlclose(eng->gpu_head.dl);
    }

    free(eng->h_buf);
    free(eng->x_raw_buf);
    free(eng->h_nextn_buf);
    free(eng->logits_buf);
    free(eng->gen_out_buf);
    free(eng->gen_itl_buf);
    free(eng->gen_pass_ms_buf);
    free(eng->gen_pass_toks_buf);
    free(eng->spec_h0);
    free(eng->spec_h1);
    free(eng->spec_h2);
    free(eng->spec_h3);
    free(eng->spec_hall);
    tripi_pack_cache_close(eng->cpu_pack_cache);
    keep_free_all(&eng->keep);
    tripi_pld_destroy(eng->pld);
    tripi_tok_free(eng->tok);
    tripi_gguf_close(eng->mtp_gguf);
    tripi_gguf_close(eng->eagle3_gguf);
    tripi_gguf_close(eng->gguf);
    free(eng);
}

void tripi_engine_info(const TriPiEngine *eng, TriPiEngineInfo *out) {
    if (!eng || !out) return;
    *out = eng->info;
}
bool tripi_engine_stream_stats(const TriPiEngine *eng, TriPiStreamStats *out) {
    if (!eng || !out || !eng->stream_store) return false;
    tripi_stream_get_stats(eng->stream_store, out);
    return true;
}
const TriPiTokenizer *tripi_engine_tokenizer(const TriPiEngine *eng) { return eng ? eng->tok : NULL; }
const TriPiGguf      *tripi_engine_gguf(const TriPiEngine *eng) { return eng ? eng->gguf : NULL; }
TriPiPld             *tripi_engine_pld(TriPiEngine *eng) { return eng ? eng->pld : NULL; }
struct TriPiGemma4Runner *tripi_engine_gemma4_runner(TriPiEngine *eng) { return eng ? eng->gemma4_runner : NULL; }

int tripi_engine_attach_npu(TriPiEngine *eng, void *npu_runner) {
    return engine_attach_npu_internal(eng, (TriPiNpuMoe *)npu_runner, false);
}

int tripi_engine_last_error(const TriPiEngine *eng) {
    return eng ? eng->last_error : -1;
}

void tripi_engine_reset(TriPiEngine *eng) {
    if (!eng) return;
    switch (eng->info.family) {
        case TRIPI_FAMILY_DENSE:  tripi_v2_dense_reset_kv(); break;
        case TRIPI_FAMILY_MOE:
            tripi_v2_moe_reset_kv();
            if (eng->info.has_mtp) tripi_v2_moe_mtp_reset_kv();
            break;
        case TRIPI_FAMILY_QWEN4:
            tripi_v2_q4_reset_kv();
            tripi_v2_q4_mtp_reset();
            break;
        case TRIPI_FAMILY_GPTOSS:
            tripi_v2_gptoss_reset_kv();
            if (eng->info.has_eagle3) tripi_v2_eagle3_reset_kv();
            break;
        case TRIPI_FAMILY_GEMMA4:
            if (eng->gemma4_runner) tripi_gemma4_reset(eng->gemma4_runner);
            eng->gemma4_logits_ready = false;
            break;
        case TRIPI_FAMILY_FLUNG:
            if (eng->flung) tripi_flung_reset_kv(eng->flung);
            break;
    }
}

/* ============================================================================
 * GPU+CPU Split Head Helper & Low-level Prefill / Step / Logits
 * ============================================================================ */
static int32_t run_q4_head(TriPiEngine *eng, const float *h_final) {
    if (eng->gpu_head.active) {
        GpuHeadState *gh = &eng->gpu_head;
        eng->run_gpu_head_dispatches++;
        gh->head_launch(h_final, NULL, 0.0f, 1);
        float cval = -1e30f;
        int32_t cid = -1;
        if (gh->cpu_r0 < gh->cpu_r1) {
            tripi_v2_q4_head_slice(h_final, gh->cpu_r0, gh->cpu_r1, &cval, &cid);
        }
        float gmax[8], cmax[8];
        int32_t gid[8], cidl[8];
        double gms = 0, cms = 0;
        gh->head_wait(1, gmax, gid, cmax, cidl, &gms, &cms);
        return (cid < 0 || gmax[0] > cval) ? gid[0] : cid;
    }
    float cval = 0.0f;
    int32_t cid = 0;
    tripi_v2_q4_head_slice(h_final, 0, eng->info.vocab, &cval, &cid);
    return cid;
}

static int32_t run_moe_head(TriPiEngine *eng, const float *x_raw, const float *h_norm) {
    if (eng->gpu_head.active) {
        GpuHeadState *gh = &eng->gpu_head;
        eng->run_gpu_head_dispatches++;
        if (eng->hdmd_output) {
            /* Single-application Hadamard for GPU head matching CPU head_slice exactly */
            tripi_v2_moe_prep_head_rows(h_norm, 1, eng->gpu_head_rot_buf);
            gh->head_launch(eng->gpu_head_rot_buf, NULL, 0.0f, 1);
        } else if (x_raw && eng->out_norm_ref) {
            gh->head_launch(x_raw, eng->out_norm_ref, eng->eps, 1);
        } else {
            gh->head_launch(h_norm, NULL, 0.0f, 1);
        }
        float cval = -3.4e38f;
        int32_t cid = -1;
        if (gh->cpu_r0 < gh->cpu_r1) {
            tripi_v2_moe_head_slice(h_norm, gh->cpu_r0, gh->cpu_r1, &cval, &cid);
        }
        float gmax[8], cmax[8];
        int32_t gid[8], cidl[8];
        double gms = 0, cms = 0;
        gh->head_wait(1, gmax, gid, cmax, cidl, &gms, &cms);
        return (cid < 0 || gmax[0] > cval) ? gid[0] : cid;
    }
    float cval = 0.0f;
    int32_t cid = 0;
    tripi_v2_moe_head_slice(h_norm, 0, eng->info.vocab, &cval, &cid);
    return cid;
}

static void run_moe_head_batch(TriPiEngine *eng, const float *h_all, int m_ver, int32_t *out_ids) {
    if (eng->gpu_head.active && m_ver >= 1 && m_ver <= 8) {
        GpuHeadState *gh = &eng->gpu_head;
        eng->run_gpu_head_dispatches++;
        if (eng->hdmd_output) {
            tripi_v2_moe_prep_head_rows(h_all, m_ver, eng->gpu_head_rot_buf);
            gh->head_launch(eng->gpu_head_rot_buf, NULL, 0.0f, m_ver);
        } else {
            gh->head_launch(h_all, NULL, 0.0f, m_ver);
        }
        float cvals[16], gmax[16], cmax[16];
        int32_t cids[16], gid[16], cidl[16];
        for (int i = 0; i < m_ver; i++) { cvals[i] = -3.4e38f; cids[i] = -1; }
        if (gh->cpu_r0 < gh->cpu_r1) {
            tripi_v2_moe_head_batch_slice(h_all, m_ver, gh->cpu_r0, gh->cpu_r1, cvals, cids);
        }
        double gms = 0, cms = 0;
        gh->head_wait(m_ver, gmax, gid, cmax, cidl, &gms, &cms);
        for (int i = 0; i < m_ver; i++) {
            out_ids[i] = (cids[i] < 0 || gmax[i] > cvals[i]) ? gid[i] : cids[i];
        }
        return;
    }
    float cvals[17];
    tripi_v2_moe_head_batch_slice(h_all, m_ver, 0, eng->info.vocab, cvals, out_ids);
}

static int engine_check_backend_err(TriPiEngine *eng);

static int engine_moe_verify_batch(TriPiEngine *eng, const int32_t *toks, int m_ver, int pos,
                                   int32_t *out_g_ids, float *out_h_all_opt) {
    float *h_dst = out_h_all_opt ? out_h_all_opt : eng->spec_hall;
    const char *cv_env = getenv("TRIPI_D27_CPU_VERIFY_MAX");
    int cpu_ver_max = (cv_env && cv_env[0]) ? atoi(cv_env) : 8;
    if ((eng->dense27b_runner || engine_try_lazy_dense27b_init(eng)) &&
        !tripi_dense27b_is_quarantined(eng->dense27b_runner) &&
        !(cpu_ver_max > 0 && m_ver <= cpu_ver_max && tripi_dense27b_uses_cpu_m1(eng->dense27b_runner)) &&
        tripi_dense27b_pick_verify_geom(eng->dense27b_runner, m_ver) > 0) {
        int rc = tripi_dense27b_verify_body(eng->dense27b_runner, toks, m_ver, pos, h_dst);
        if (rc != 0) return rc;
        if (out_g_ids) run_moe_head_batch(eng, h_dst, m_ver, out_g_ids);
        return engine_check_backend_err(eng);
    }
    if (eng->dense27b_runner && tripi_dense27b_uses_cpu_m1(eng->dense27b_runner)) {
        (void)tripi_v2_set_active_threads(tripi_v2_get_spawned_threads());
    }
    if (eng->gpu_head.active && out_g_ids && m_ver >= 1 && m_ver <= 8) {
        tripi_v2_moe_verify_batch(toks, m_ver, pos, NULL, h_dst);
        int rc = engine_check_backend_err(eng);
        if (rc != 0) return rc;
        run_moe_head_batch(eng, h_dst, m_ver, out_g_ids);
        return engine_check_backend_err(eng);
    }
    tripi_v2_moe_verify_batch(toks, m_ver, pos, out_g_ids, out_h_all_opt);
    return engine_check_backend_err(eng);
}

static void engine_clear_backend_err(TriPiEngine *eng) {
    if (!eng) return;
    eng->last_error = 0;
    if (eng->info.family == TRIPI_FAMILY_MOE)         tripi_v2_moe_clear_error();
    else if (eng->info.family == TRIPI_FAMILY_QWEN4)  tripi_v2_q4_clear_error();
    else if (eng->info.family == TRIPI_FAMILY_GPTOSS) tripi_v2_gptoss_clear_error();
}

static int engine_check_backend_err(TriPiEngine *eng) {
    if (!eng) return -1;
    int err = 0;
    if (eng->info.family == TRIPI_FAMILY_MOE)         err = tripi_v2_moe_get_last_error();
    else if (eng->info.family == TRIPI_FAMILY_QWEN4)  err = tripi_v2_q4_get_last_error();
    else if (eng->info.family == TRIPI_FAMILY_GPTOSS) err = tripi_v2_gptoss_get_last_error();
    if (err != 0 && eng->last_error == 0) eng->last_error = err;
    return eng->last_error;
}

static int prefill_moe_hetero(TriPiEngine *eng, const int32_t *ids, const float *embeds_opt,
                              int n, int pos0, bool do_head, float *h, int32_t *out_tok) {
    if (out_tok) *out_tok = -1;
    TriPiNpuMoe *npu = eng->npu_runner;
    if (!npu || tripi_npu_moe_is_quarantined(npu)) {
        eng->last_error = -10;
        return -10;
    }
    TriPiNpuMoeInfo ni;
    tripi_npu_moe_info(npu, &ni);
    int g_fold = (ni.TOPK > 0 && eng->info.TOPK > ni.TOPK && (eng->info.TOPK % ni.TOPK) == 0)
               ? (eng->info.TOPK / ni.TOPK) : 1;
    int max_cur = ni.chunk_m / g_fold;
    if (max_cur < 1) max_cur = 1;

    int eff_split = ni.split_e;
    bool valid_explicit_split = (eng->cfg.split_e > 0 && eng->cfg.split_e <= ni.split_e);
    if (valid_explicit_split) {
        eff_split = eng->cfg.split_e;
    } else {
        const char *b6_env = getenv("TRIPI_B6_AUTO_SPLIT");
        if (b6_env && b6_env[0] && atoi(b6_env) > 0 && eng->plan.bw.calibrated_cix_p1 &&
            eng->moe_exp_bytes_per_e > 0.0 && eng->moe_exp_weights_per_e > 0.0) {
            int eff_m = (n < max_cur) ? n : max_cur;
            double npu_e_bytes = eng->moe_exp_weights_per_e * (4.125 / 8.0);
            int rec_se = tripi_planner_recommend_moe_split_e(
                &eng->plan.bw, eng->info.NE, eng->info.TOPK,
                eng->moe_exp_bytes_per_e, npu_e_bytes, eng->moe_exp_weights_per_e, eff_m, 0.82);
            if (rec_se >= 0 && rec_se <= eff_split) eff_split = rec_se;
        }
        if (g_fold > 1 && eng->info.NE == 160 && eff_split > 64) {
            eff_split = 64;
        }
    }

    int first_wbuf = -1;
    for (int l = 0; l < eng->info.nl; l++) {
        int wb = eng->layer_to_wbuf ? eng->layer_to_wbuf[l] : (l - eng->leading_dense);
        if (wb >= 0) { first_wbuf = wb; break; }
    }

    int done = 0, last_cur = 0;
    while (done < n) {
        int cur = (n - done > max_cur) ? max_cur : (n - done);
        if (embeds_opt) tripi_v2_moe_embed_override(embeds_opt + (size_t)done * (size_t)eng->info.H, cur);
        else            tripi_v2_moe_embed_batch(ids + done, cur);
        if (eff_split > 0 && first_wbuf >= 0 && first_wbuf < ni.nl) {
            if (tripi_npu_moe_prefetch_async(npu, first_wbuf) < 0) {
                eng->last_error = -11;
                return -11;
            }
        }

        for (int l = 0; l < eng->info.nl; l++) {
            int npu_wbuf = eng->layer_to_wbuf ? eng->layer_to_wbuf[l] : (l - eng->leading_dense);
            bool is_dense = (npu_wbuf < 0);
            TriPiNpuPrepTelemetry ntel;
            int s_need = tripi_v2_moe_cpu_layer_prep_npu_ex(
                l, cur, pos0 + done, is_dense ? 0 : eff_split, ni.er, ni.smax - 1, ni.S_gu, ni.S_dn, ni.zero_row,
                1, ni.s_ladder, ni.n_ladder, (float *)ni.va_hin,
                (int32_t *)ni.va_tok, (int32_t *)ni.va_sg, (int32_t *)ni.va_sd,
                (int32_t *)ni.va_ent, (float *)ni.va_wrow,
                eng->npu_top_ids, eng->npu_top_wts, &ntel);
            int s_bucket = (!is_dense && eff_split > 0 && s_need > 0) ? tripi_npu_moe_pick_bucket(npu, s_need) : -1;
            bool use_npu = (s_bucket > 0);
            if (use_npu) {
                int src = tripi_npu_moe_submit_async(npu, npu_wbuf, s_bucket);
                if (src == -2) {
                    /* Quarantined or prior async prefetch failure: abort immediately, do not reuse DMA */
                    eng->last_error = -12;
                    return -12;
                }
                if (src != 0) use_npu = false; /* Pre-execution argument rejection only */
            }
            if (!is_dense && !use_npu && eff_split > 0 && s_need != 0) eng->run_npu_fallbacks++;
            int cpu_lo = use_npu ? eff_split : 0;
            tripi_v2_moe_run_cpu_exps_cur(l, cur, eng->npu_top_ids, eng->npu_top_wts, cpu_lo, eng->info.NE);
            if (engine_check_backend_err(eng) != 0) {
                if (use_npu) (void)tripi_npu_moe_wait(npu);
                return eng->last_error;
            }
            if (use_npu) {
                double tw0 = now_sec();
                if (tripi_npu_moe_wait(npu) < 0.0) {
                    eng->last_error = -13;
                    return -13;
                }
                eng->run_npu_exposed_wait_s += (now_sec() - tw0);
            }
            if (!is_dense && eff_split > 0) {
                int next_wb = -1;
                for (int l2 = l + 1; l2 < eng->info.nl; l2++) {
                    int wb2 = eng->layer_to_wbuf ? eng->layer_to_wbuf[l2] : (l2 - eng->leading_dense);
                    if (wb2 >= 0) { next_wb = wb2; break; }
                }
                if (next_wb >= 0 && next_wb < ni.nl) {
                    if (tripi_npu_moe_prefetch_async(npu, next_wb) < 0) {
                        eng->last_error = -11;
                        return -11;
                    }
                }
            }
            if (strcmp(eng->info.arch, "zaya1") == 0) {
                tripi_v2_moe_merge_npu_delta_layer(l, cur, use_npu ? (const float *)ni.va_dout : NULL);
            } else {
                tripi_v2_moe_merge_npu_delta_folded(cur, g_fold, use_npu ? (const float *)ni.va_dout : NULL);
            }
        }
        done += cur;
        last_cur = cur;
    }

    tripi_v2_moe_get_last_x(last_cur, eng->x_raw_buf, h);
    if (do_head && out_tok) *out_tok = run_moe_head(eng, eng->x_raw_buf, h);
    return engine_check_backend_err(eng);
}

static int prefill_q4_hetero(TriPiEngine *eng, const int32_t *ids, const float *embeds_opt,
                             int n, int pos0, bool do_head, float *h, int32_t *out_tok) {
    if (out_tok) *out_tok = -1;
    TriPiNpuMoe *npu = eng->npu_runner;
    if (!npu || tripi_npu_moe_is_quarantined(npu)) {
        eng->last_error = -10;
        return -10;
    }
    TriPiNpuMoeInfo ni;
    tripi_npu_moe_info(npu, &ni);
    int eff_split = ni.split_e;
    if (eng->cfg.split_e > 0 && eng->cfg.split_e <= ni.split_e) {
        eff_split = eng->cfg.split_e;
    } else {
        const char *b6_env = getenv("TRIPI_B6_AUTO_SPLIT");
        if (b6_env && b6_env[0] && atoi(b6_env) > 0 && eng->plan.bw.calibrated_cix_p1 &&
            eng->moe_exp_bytes_per_e > 0.0 && eng->moe_exp_weights_per_e > 0.0) {
            int eff_m = (n < ni.chunk_m) ? n : ni.chunk_m;
            double npu_e_bytes = eng->moe_exp_weights_per_e * (4.125 / 8.0);
            int rec_se = tripi_planner_recommend_moe_split_e(
                &eng->plan.bw, eng->info.NE, eng->info.TOPK,
                eng->moe_exp_bytes_per_e, npu_e_bytes, eng->moe_exp_weights_per_e, eff_m, 0.82);
            if (rec_se >= 0 && rec_se <= eff_split) eff_split = rec_se;
        }
    }

    int done = 0, last_cur = 0;
    while (done < n) {
        int cur = (n - done > ni.chunk_m) ? ni.chunk_m : (n - done);
        if (embeds_opt) tripi_v2_q4_embed_override(ids + done, embeds_opt + (size_t)done * (size_t)eng->info.H, cur, pos0 + done);
        else            tripi_v2_q4_embed_batch(ids + done, cur, pos0 + done);
        if (eff_split > 0) {
            if (tripi_npu_moe_prefetch_async(npu, 0) < 0) {
                eng->last_error = -11;
                return -11;
            }
        }

        for (int l = 0; l < eng->info.nl; l++) {
            TriPiNpuPrepTelemetry ntel;
            int s_need = tripi_v2_q4_cpu_layer_prep_npu_ex(
                l, cur, pos0 + done, eff_split, ni.er, ni.smax - 1, ni.S_gu, ni.S_dn, ni.zero_row,
                ni.s_ladder, ni.n_ladder, (float *)ni.va_hin,
                (int32_t *)ni.va_tok, (int32_t *)ni.va_sg, (int32_t *)ni.va_sd,
                (int32_t *)ni.va_ent, (float *)ni.va_wrow,
                eng->npu_top_ids, eng->npu_top_wts, &ntel);
            int s_bucket = (eff_split > 0 && s_need > 0) ? tripi_npu_moe_pick_bucket(npu, s_need) : -1;
            bool use_npu = (s_bucket > 0);
            if (use_npu) {
                int src = tripi_npu_moe_submit_async(npu, l, s_bucket);
                if (src == -2) {
                    eng->last_error = -12;
                    return -12;
                }
                if (src != 0) use_npu = false;
            }
            if (!use_npu && eff_split > 0 && s_need != 0) eng->run_npu_fallbacks++;
            int cpu_lo = use_npu ? eff_split : 0;
            tripi_v2_q4_run_cpu_exps_cur(l, cur, eng->npu_top_ids, eng->npu_top_wts, cpu_lo, eng->info.NE);
            if (engine_check_backend_err(eng) != 0) {
                if (use_npu) (void)tripi_npu_moe_wait(npu);
                return eng->last_error;
            }
            if (use_npu) {
                double tw0 = now_sec();
                if (tripi_npu_moe_wait(npu) < 0.0) {
                    eng->last_error = -13;
                    return -13;
                }
                eng->run_npu_exposed_wait_s += (now_sec() - tw0);
            }
            if (eff_split > 0 && l + 1 < eng->info.nl) {
                if (tripi_npu_moe_prefetch_async(npu, l + 1) < 0) {
                    eng->last_error = -11;
                    return -11;
                }
            }
            tripi_v2_q4_merge_npu_delta(cur, use_npu ? (const float *)ni.va_dout : NULL);
        }
        done += cur;
        last_cur = cur;
    }

    tripi_v2_q4_finish_chunk_head(last_cur, h, NULL);
    if (do_head && out_tok) *out_tok = run_q4_head(eng, h);
    return engine_check_backend_err(eng);
}

const TriPiResolvedPlan *tripi_engine_plan(const TriPiEngine *eng) {
    return eng ? &eng->plan : NULL;
}

int tripi_engine_prefill_embeds_ex(TriPiEngine *eng, const int32_t *ids, const float *embeds_opt,
                                   int n, int pos0, bool do_head, float *out_h, int32_t *out_tok) {
    if (out_tok) *out_tok = -1;
    if (!eng || !ids || n <= 0) return -1;
    engine_clear_backend_err(eng);
    float *h = out_h ? out_h : eng->h_buf;
    int32_t tok = -1;
    int rc = 0;
    switch (eng->info.family) {
        case TRIPI_FAMILY_DENSE:
            if (embeds_opt) tok = tripi_v2_dense_prefill_embeds(ids, embeds_opt, n, pos0, h, do_head ? 1 : 0);
            else            tok = tripi_v2_dense_prefill(ids, n, pos0, h, do_head ? 1 : 0);
            break;
        case TRIPI_FAMILY_MOE:
            if ((eng->dense27b_runner || engine_try_lazy_dense27b_init(eng)) &&
                !tripi_dense27b_is_quarantined(eng->dense27b_runner)) {
                rc = tripi_dense27b_prefill(eng->dense27b_runner, ids, embeds_opt, n, pos0,
                                            eng->x_raw_buf, h, NULL, NULL, 0);
                if (rc == 0 && do_head) tok = run_moe_head(eng, eng->x_raw_buf, h);
            } else if (n >= 64 && (eng->npu_runner || engine_try_lazy_npu_init(eng)) &&
                !tripi_npu_moe_is_quarantined(eng->npu_runner)) {
                rc = prefill_moe_hetero(eng, ids, embeds_opt, n, pos0, do_head, h, &tok);
            } else if (do_head && eng->gpu_head.active) {
                (void)tripi_v2_set_active_threads(tripi_v2_get_spawned_threads());
                if (embeds_opt) tripi_v2_moe_prefill_embeds(ids, embeds_opt, n, pos0, h, 0);
                else            tripi_v2_moe_prefill(ids, n, pos0, h, 0);
                if (engine_check_backend_err(eng) == 0) {
                    tripi_v2_moe_get_last_x(0, eng->x_raw_buf, h);
                    tok = run_moe_head(eng, eng->x_raw_buf, h);
                }
            } else {
                (void)tripi_v2_set_active_threads(tripi_v2_get_spawned_threads());
                if (embeds_opt) tok = tripi_v2_moe_prefill_embeds(ids, embeds_opt, n, pos0, h, do_head ? 1 : 0);
                else            tok = tripi_v2_moe_prefill(ids, n, pos0, h, do_head ? 1 : 0);
            }
            break;
        case TRIPI_FAMILY_QWEN4:
            if (n >= 256 && (eng->npu_runner || engine_try_lazy_npu_init(eng)) &&
                !tripi_npu_moe_is_quarantined(eng->npu_runner)) {
                rc = prefill_q4_hetero(eng, ids, embeds_opt, n, pos0, do_head, h, &tok);
            } else if (do_head && eng->gpu_head.active) {
                if (embeds_opt) tripi_v2_q4_prefill_embeds(ids, embeds_opt, n, pos0, h, 0);
                else            tripi_v2_q4_prefill(ids, n, pos0, h, 0);
                if (engine_check_backend_err(eng) == 0) tok = run_q4_head(eng, h);
            } else {
                if (embeds_opt) tok = tripi_v2_q4_prefill_embeds(ids, embeds_opt, n, pos0, h, do_head ? 1 : 0);
                else            tok = tripi_v2_q4_prefill(ids, n, pos0, h, do_head ? 1 : 0);
            }
            break;
        case TRIPI_FAMILY_GPTOSS:
            tok = tripi_v2_gptoss_prefill(ids, n, pos0, h, do_head ? 1 : 0);
            break;
        case TRIPI_FAMILY_GEMMA4:
            if (pos0 == 0 && eng->gemma4_runner) tripi_gemma4_reset(eng->gemma4_runner);
            eng->gemma4_logits_ready = false;
            if (embeds_opt) {
                rc = tripi_gemma4_prefill_embeds(eng->gemma4_runner, embeds_opt, ids, n, do_head, false,
                                                 NULL, NULL, NULL, &tok);
            } else {
                rc = tripi_gemma4_prefill(eng->gemma4_runner, ids, n, do_head, false, 0,
                                          NULL, NULL, NULL, &tok);
            }
            break;
        case TRIPI_FAMILY_FLUNG:
            rc = -1;
            break;
    }
    int berr = engine_check_backend_err(eng);
    if (rc == 0 && berr != 0) rc = berr;
    if (rc != 0) {
        if (eng->last_error == 0) eng->last_error = rc;
        if (out_tok) *out_tok = -1;
        return rc;
    }
    if (out_tok) *out_tok = tok;
    return 0;
}

int tripi_engine_prefill_ex(TriPiEngine *eng, const int32_t *ids, int n, int pos0, bool do_head,
                            float *out_h, int32_t *out_tok) {
    return tripi_engine_prefill_embeds_ex(eng, ids, NULL, n, pos0, do_head, out_h, out_tok);
}

int32_t tripi_engine_prefill(TriPiEngine *eng, const int32_t *ids, int n, int pos0, bool do_head, float *out_h) {
    int32_t tok = -1;
    if (tripi_engine_prefill_ex(eng, ids, n, pos0, do_head, out_h, &tok) != 0) return -1;
    return tok;
}

int tripi_engine_step_ex(TriPiEngine *eng, int32_t tok, int pos, float *out_h, int32_t *out_tok) {
    if (out_tok) *out_tok = -1;
    if (!eng) return -1;
    engine_clear_backend_err(eng);
    float *h = out_h ? out_h : eng->h_buf;
    int32_t nt = -1;
    switch (eng->info.family) {
        case TRIPI_FAMILY_DENSE:
            nt = tripi_v2_dense_step(tok, pos, h, 0, eng->info.vocab, NULL);
            break;
        case TRIPI_FAMILY_MOE:
            if ((eng->dense27b_runner || engine_try_lazy_dense27b_init(eng)) &&
                !tripi_dense27b_is_quarantined(eng->dense27b_runner)) {
                if (tripi_dense27b_body_step(eng->dense27b_runner, tok, pos, eng->x_raw_buf, h) != 0) {
                    if (out_tok) *out_tok = -1;
                    return -13;
                }
                if (engine_check_backend_err(eng) == 0) nt = run_moe_head(eng, eng->x_raw_buf, h);
            } else if (eng->gpu_head.active) {
                (void)tripi_v2_set_active_threads(tripi_v2_get_spawned_threads());
                tripi_v2_moe_body_step(tok, pos, eng->x_raw_buf, h);
                if (engine_check_backend_err(eng) == 0) nt = run_moe_head(eng, eng->x_raw_buf, h);
            } else {
                (void)tripi_v2_set_active_threads(tripi_v2_get_spawned_threads());
                nt = tripi_v2_moe_step(tok, pos, h, 0, eng->info.vocab, NULL);
            }
            break;
        case TRIPI_FAMILY_QWEN4:
            if (eng->gpu_head.active) {
                tripi_v2_q4_body_step(tok, pos, h, NULL);
                if (engine_check_backend_err(eng) == 0) nt = run_q4_head(eng, h);
            } else {
                nt = tripi_v2_q4_step(tok, pos, h, 0, eng->info.vocab, NULL);
            }
            break;
        case TRIPI_FAMILY_GPTOSS:
            nt = tripi_v2_gptoss_step(tok, pos, h, 0, eng->info.vocab, NULL);
            break;
        case TRIPI_FAMILY_GEMMA4:
            eng->gemma4_logits_ready = false;
            if (tripi_gemma4_step(eng->gemma4_runner, tok, false, NULL, NULL, &nt) != 0) {
                if (out_tok) *out_tok = -1;
                return tripi_gemma4_last_error(eng->gemma4_runner);
            }
            break;
        case TRIPI_FAMILY_FLUNG:
            if (out_tok) *out_tok = -1;
            return -1;
    }
    int berr = engine_check_backend_err(eng);
    if (berr != 0) {
        if (out_tok) *out_tok = -1;
        return berr;
    }
    if (out_tok) *out_tok = nt;
    return 0;
}

int tripi_engine_body_step_ex(TriPiEngine *eng, int32_t tok, int pos, float *out_h) {
    if (!eng) return -1;
    engine_clear_backend_err(eng);
    float *h = out_h ? out_h : eng->h_buf;
    switch (eng->info.family) {
        case TRIPI_FAMILY_DENSE:
            (void)tripi_v2_dense_step(tok, pos, h, 0, 0, NULL);
            break;
        case TRIPI_FAMILY_MOE:
            if ((eng->dense27b_runner || engine_try_lazy_dense27b_init(eng)) &&
                !tripi_dense27b_is_quarantined(eng->dense27b_runner)) {
                int drc = tripi_dense27b_body_step(eng->dense27b_runner, tok, pos, eng->x_raw_buf, h);
                if (drc != 0) return drc;
            } else {
                (void)tripi_v2_set_active_threads(tripi_v2_get_spawned_threads());
                tripi_v2_moe_body_step(tok, pos, eng->x_raw_buf, h);
            }
            break;
        case TRIPI_FAMILY_QWEN4:
            tripi_v2_q4_body_step(tok, pos, h, NULL);
            break;
        case TRIPI_FAMILY_GPTOSS:
            (void)tripi_v2_gptoss_step(tok, pos, h, 0, 0, NULL);
            break;
        case TRIPI_FAMILY_GEMMA4: {
            int32_t dummy = -1;
            int grc = tripi_gemma4_step(eng->gemma4_runner, tok, false, NULL, eng->logits_buf, &dummy);
            if (grc != 0) return grc;
            eng->gemma4_logits_ready = true;
            break;
        }
        case TRIPI_FAMILY_FLUNG:
            return -1;
    }
    return engine_check_backend_err(eng);
}

int32_t tripi_engine_step(TriPiEngine *eng, int32_t tok, int pos, float *out_h) {
    int32_t nt = -1;
    if (tripi_engine_step_ex(eng, tok, pos, out_h, &nt) != 0) return -1;
    return nt;
}

int tripi_engine_save_live_slot(TriPiEngine *eng, int slot_id, int n_pos) {
    if (!eng || eng->info.has_loopres || slot_id < 0 || n_pos < 0) return -1;
    if (eng->info.family == TRIPI_FAMILY_QWEN4) {
        return tripi_v2_q4_slot_save(slot_id, n_pos, eng->h_nextn_buf);
    }
    if (eng->info.family == TRIPI_FAMILY_MOE) {
        return tripi_v2_moe_slot_save(slot_id, n_pos);
    }
    return -1;
}

int tripi_engine_logits(TriPiEngine *eng, const float *h, float *out_logits) {
    if (!eng || !h || !out_logits) return -1;
    switch (eng->info.family) {
        case TRIPI_FAMILY_DENSE:  tripi_v2_dense_logits(h, out_logits);  return 0;
        case TRIPI_FAMILY_MOE:    tripi_v2_moe_logits(h, out_logits);    return 0;
        case TRIPI_FAMILY_QWEN4:  tripi_v2_q4_logits(h, out_logits);     return 0;
        case TRIPI_FAMILY_GPTOSS: tripi_v2_gptoss_logits(h, out_logits); return 0;
        case TRIPI_FAMILY_GEMMA4:
            if (eng->gemma4_logits_ready) {
                if (out_logits != eng->logits_buf) {
                    memcpy(out_logits, eng->logits_buf, (size_t)eng->info.vocab * sizeof(float));
                }
                return 0;
            }
            return -1;
        case TRIPI_FAMILY_FLUNG:
            return -1;
    }
    return -1;
}

/* ============================================================================
 * Fast Deterministic Sampler (SplitMix64 + Top-K + Top-P + Repeat Penalty)
 * ============================================================================ */
static inline uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

typedef struct {
    int32_t id;
    float   val;
} CandPair;

static inline int cand_worse(float va, int32_t ia, float vb, int32_t ib) {
    int na = isnan(va), nb = isnan(vb);
    if (na != nb) return na;
    if (na) return ia > ib;
    return (va < vb) || (va == vb && ia > ib);
}

static int cmp_cand_desc(const void *pa, const void *pb) {
    const CandPair *a = (const CandPair *)pa;
    const CandPair *b = (const CandPair *)pb;
    if (cand_worse(a->val, a->id, b->val, b->id)) return 1;
    if (cand_worse(b->val, b->id, a->val, a->id)) return -1;
    return 0;
}

void tripi_canonicalize_sampler(const TriPiGenParams *in, int vocab, TriPiCanonSampler *out) {
    if (!out) return;
    float temp = (in && in->temperature > 1e-6f) ? in->temperature : 0.0f;
    float rp   = (in && in->repeat_penalty > 1.0001f) ? in->repeat_penalty : 1.0f;
    int32_t tk = (in && in->top_k > 0) ? in->top_k : 0; /* 0 = full vocab (no top-k cutoff) */
    if (vocab > 0 && tk >= vocab) tk = 0;
    float tp   = (in && in->top_p > 0.0f && in->top_p < 1.0f) ? in->top_p : 1.0f;
    out->temperature            = temp;
    out->top_k                  = tk;
    out->top_p                  = tp;
    out->repeat_penalty         = rp;
    out->greedy                 = (temp <= 1e-6f && rp <= 1.0001f);
    out->stoch_verify_supported = (!out->greedy && rp <= 1.0001f && tk >= 0 && tk <= 256);
}

int32_t tripi_engine_sample_topk(
    const int32_t *top_ids,
    const float *top_vals,
    int n_top,
    int vocab,
    const TriPiGenParams *p,
    uint64_t *rng_state
) {
    if (!top_ids || !top_vals || n_top <= 0) return 0;
    uint64_t fallback_rng = 1ULL;
    uint64_t *rp_rng = rng_state ? rng_state : &fallback_rng;
    TriPiCanonSampler cs;
    tripi_canonicalize_sampler(p, vocab, &cs);
    if (cs.temperature <= 1e-6f || n_top == 1) {
        /* When temperature > 0 and n_top == 1, preserve exact RNG draw parity with tripi_engine_sample! */
        if (cs.temperature > 1e-6f) (void)splitmix64_next(rp_rng);
        return top_ids[0];
    }
    if (n_top > 256) n_top = 256;
    float inv_t = 1.0f / cs.temperature;
    float max_v = top_vals[0];
    if (!isfinite(max_v)) {
        (void)splitmix64_next(rp_rng);
        return top_ids[0];
    }
    float probs[256];
    double sum = 0.0;
    for (int i = 0; i < n_top; i++) {
        float e = isnan(top_vals[i]) ? 0.0f : expf((top_vals[i] - max_v) * inv_t);
        if (!isfinite(e)) e = 0.0f;
        probs[i] = e;
        sum += (double)e;
    }
    if (!(sum > 0.0) || !isfinite(sum)) {
        (void)splitmix64_next(rp_rng);
        return top_ids[0];
    }
    float inv_s = (float)(1.0 / sum);
    for (int i = 0; i < n_top; i++) probs[i] *= inv_s;

    int cut = n_top;
    if (cs.top_p < 1.0f) {
        double acc = 0.0;
        for (int i = 0; i < n_top; i++) {
            acc += (double)probs[i];
            if (acc >= (double)cs.top_p) { cut = i + 1; break; }
        }
    }
    double csum = 0.0;
    for (int i = 0; i < cut; i++) csum += (double)probs[i];
    double u = ((double)(splitmix64_next(rp_rng) >> 11) * (1.0 / 9007199254740992.0)) * csum;
    double acc = 0.0;
    for (int i = 0; i < cut; i++) {
        acc += (double)probs[i];
        if (u <= acc) return top_ids[i];
    }
    return top_ids[cut - 1];
}

static int build_sorted_recent(const int32_t *recent, int n_recent, int vocab, int32_t out_sorted[64]) {
    if (!recent || n_recent <= 0 || vocab <= 0) return 0;
    int look = (n_recent > 64) ? 64 : n_recent;
    int32_t tmp[64];
    for (int i = 0; i < look; i++) tmp[i] = recent[n_recent - look + i];
    for (int i = 1; i < look; i++) {
        int32_t x = tmp[i];
        int j = i - 1;
        while (j >= 0 && tmp[j] > x) { tmp[j + 1] = tmp[j]; j--; }
        tmp[j + 1] = x;
    }
    int n_out = 0;
    for (int i = 0; i < look; i++) {
        if (tmp[i] >= 0 && tmp[i] < vocab && (n_out == 0 || tmp[i] != out_sorted[n_out - 1])) {
            out_sorted[n_out++] = tmp[i];
        }
    }
    return n_out;
}

int32_t tripi_engine_sample(
    const float *logits,
    int vocab,
    const TriPiGenParams *p,
    uint64_t *rng_state,
    const int32_t *recent_ids,
    int n_recent
) {
    if (!logits || vocab <= 0) return 0;
    TriPiCanonSampler cs;
    tripi_canonicalize_sampler(p, vocab, &cs);
    float rp = cs.repeat_penalty;
    int32_t rec_sorted[64];
    int n_rec = (rp > 1.0001f) ? build_sorted_recent(recent_ids, n_recent, vocab, rec_sorted) : 0;

    if (cs.temperature <= 1e-6f) {
        int32_t best = 0;
        int rp_cur = 0;
        float bval = logits[0];
        if (rp_cur < n_rec && rec_sorted[rp_cur] == 0) {
            bval = (bval > 0.0f) ? (bval / rp) : (bval * rp);
            rp_cur++;
        }
        for (int i = 1; i < vocab; i++) {
            float v = logits[i];
            if (__builtin_expect(rp_cur < n_rec && i == rec_sorted[rp_cur], 0)) {
                v = (v > 0.0f) ? (v / rp) : (v * rp);
                rp_cur++;
            }
            if (cand_worse(bval, best, v, i)) { bval = v; best = i; }
        }
        return best;
    }

    float inv_t = 1.0f / cs.temperature;
    int keep_k = (cs.top_k > 0 && cs.top_k <= 256) ? cs.top_k : 256;
    if (keep_k > vocab) keep_k = vocab;

    /* Collect top-keep_k candidates under exact strict total order (val desc, id asc, NaN last)
     * with O(1) sorted repeat-penalty cursor applied before ranking! */
    CandPair top[256];
    int n_top = 0;
    float min_top = 0.0f;
    int32_t min_id = 0;
    int min_idx = 0;
    int rp_cur = 0;

    for (int i = 0; i < vocab; i++) {
        float v = logits[i];
        if (__builtin_expect(rp_cur < n_rec && i == rec_sorted[rp_cur], 0)) {
            v = (v > 0.0f) ? (v / rp) : (v * rp);
            rp_cur++;
        }
        if (n_top < keep_k) {
            top[n_top].id  = i;
            top[n_top].val = v;
            if (n_top == 0 || cand_worse(v, i, min_top, min_id)) {
                min_top = v; min_id = i; min_idx = n_top;
            }
            n_top++;
        } else if (cand_worse(min_top, min_id, v, i)) {
            top[min_idx].id  = i;
            top[min_idx].val = v;
            min_top = top[0].val;
            min_id  = top[0].id;
            min_idx = 0;
            for (int j = 1; j < n_top; j++) {
                if (cand_worse(top[j].val, top[j].id, min_top, min_id)) {
                    min_top = top[j].val; min_id = top[j].id; min_idx = j;
                }
            }
        }
    }

    qsort(top, (size_t)n_top, sizeof(CandPair), cmp_cand_desc);

    /* Case A: Explicit top_k in [1..256] -> exact top-K (+ optional top-P) softmax */
    if (cs.top_k > 0 && cs.top_k <= 256) {
        int32_t tids[256];
        float   tvals[256];
        for (int i = 0; i < n_top; i++) { tids[i] = top[i].id; tvals[i] = top[i].val; }
        return tripi_engine_sample_topk(tids, tvals, n_top, vocab, p, rng_state);
    }

    /* Case B: Full-vocab sampling (top_k == 0 or top_k > 256) matching v2_verify_stochastic_batch! */
    uint64_t fallback_rng = 1ULL;
    uint64_t *rp_rng = rng_state ? rng_state : &fallback_rng;
    float full_max = top[0].val;
    if (!isfinite(full_max)) {
        (void)splitmix64_next(rp_rng);
        return top[0].id;
    }
    double full_sum = 0.0;
    rp_cur = 0;
    for (int i = 0; i < vocab; i++) {
        float v = logits[i];
        if (__builtin_expect(rp_cur < n_rec && i == rec_sorted[rp_cur], 0)) {
            v = (v > 0.0f) ? (v / rp) : (v * rp);
            rp_cur++;
        }
        if (!isnan(v)) {
            float e = expf((v - full_max) * inv_t);
            if (isfinite(e)) full_sum += (double)e;
        }
    }
    if (!(full_sum > 0.0) || !isfinite(full_sum)) {
        (void)splitmix64_next(rp_rng);
        return top[0].id;
    }

    double u01 = (double)(splitmix64_next(rp_rng) >> 11) * (1.0 / 9007199254740992.0);
    if (cs.top_p < 1.0f) {
        double inv_full = 1.0 / full_sum;
        double acc = 0.0;
        int cut = -1;
        for (int i = 0; i < n_top; i++) {
            float e = isnan(top[i].val) ? 0.0f : expf((top[i].val - full_max) * inv_t);
            if (!isfinite(e)) e = 0.0f;
            acc += (double)e * inv_full;
            if (acc >= (double)cs.top_p) { cut = i + 1; break; }
        }
        if (cut > 0) {
            double target = u01 * acc, run = 0.0;
            for (int i = 0; i < cut; i++) {
                float e = isnan(top[i].val) ? 0.0f : expf((top[i].val - full_max) * inv_t);
                if (!isfinite(e)) e = 0.0f;
                run += (double)e * inv_full;
                if (run >= target) return top[i].id;
            }
            return top[cut - 1].id;
        }
    }
    double target = u01 * full_sum, run = 0.0;
    int32_t last_valid = top[0].id;
    rp_cur = 0;
    for (int i = 0; i < vocab; i++) {
        float v = logits[i];
        if (__builtin_expect(rp_cur < n_rec && i == rec_sorted[rp_cur], 0)) {
            v = (v > 0.0f) ? (v / rp) : (v * rp);
            rp_cur++;
        }
        if (!isnan(v)) {
            last_valid = i;
            float e = expf((v - full_max) * inv_t);
            if (isfinite(e) && e > 0.0f) {
                run += (double)e;
                if (run >= target) return i;
            }
        }
    }
    return last_valid;
}

/* ============================================================================
 * High-Level Generation (Plain, Qwen4 Native MTP / Hybrid PLD+MTP, MoE PLD, Eagle3)
 * ============================================================================ */
typedef struct {
    TriPiStreamDecoder  local_sdec;
    TriPiStreamDecoder *sdec;
    TriPiStopMatcher    local_stop_matcher;
    TriPiStopMatcher   *stop_matcher;
    bool                owns_stop_matcher;
    TriPiTokenCallback  cb;
    void               *cb_user;
    const TriPiGenParams *params;
    bool                stopped_by_str;
    bool                stop_err;
    bool                cancelled;
    /* Per-token inter-token latency capture (ms) */
    double              last_tok_t;
    double             *itl_ms;
    int                 itl_cnt;
    int                 itl_cap;
    /* Per-decode-pass wall latency (ms) and emitted tokens per pass (I1) */
    double             *pass_ms;
    double             *pass_toks;
    int                 pass_cnt;
    int                 pass_cap;
} EmitCtx;

static void record_pass(EmitCtx *ec, double ms, double n_toks) {
    if (ec && ec->pass_ms && ec->pass_toks && ec->pass_cnt < ec->pass_cap) {
        ec->pass_ms[ec->pass_cnt]   = ms;
        ec->pass_toks[ec->pass_cnt] = n_toks;
        ec->pass_cnt++;
    }
}

static int cmp_double_asc(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static bool emit_token(EmitCtx *ec, const TriPiTokenizer *tok, int32_t tid) {
    double now_t = now_sec();
    if (ec->last_tok_t > 0.0 && ec->itl_ms && ec->itl_cnt < ec->itl_cap) {
        ec->itl_ms[ec->itl_cnt++] = (now_t - ec->last_tok_t) * 1e3;
    }
    ec->last_tok_t = now_t;
    if (tripi_tok_is_eos(tok, tid)) return true;
    char piece[1024];
    size_t plen = 0;
    TriPiStopDecStatus ds = tripi_stop_decode_token(ec->sdec, ec->stop_matcher, tid,
                                                    piece, sizeof(piece), &plen);
    if (ds == TRIPI_STOP_DEC_ERR) {
        ec->stop_err = true;
        return true;
    }
    if (ds == TRIPI_STOP_DEC_MATCH) {
        ec->stopped_by_str = true;
        return true;
    }
    if (plen > 0) {
        if (ec->cb && ec->cb(tid, piece, plen, ec->cb_user) != 0) {
            ec->cancelled = true;
            return true;
        }
    }
    return false;
}

static int32_t sample_from_h(TriPiEngine *eng, const float *h, int32_t greedy_tok, const TriPiGenParams *p,
                             uint64_t *rng, const int32_t *out, int n_out) {
    if (p->temperature <= 1e-6f && p->repeat_penalty <= 1.0001f && greedy_tok >= 0) {
        return greedy_tok;
    }
    tripi_engine_logits(eng, h, eng->logits_buf);
    return tripi_engine_sample(eng->logits_buf, eng->info.vocab, p, rng, out, n_out);
}

typedef struct {
    EmitCtx              *ec;
    const TriPiTokenizer *tok;
    int32_t              *out;
    int                   n_out;
    int                   max_out;
    bool                  stopped;
} FlungEmitBridge;

static int flung_on_token_bridge(int32_t token_id, int32_t block_idx, void *user) {
    (void)block_idx;
    FlungEmitBridge *b = (FlungEmitBridge *)user;
    if (!b || b->stopped || b->n_out >= b->max_out) return 1;
    b->out[b->n_out++] = token_id;
    if (emit_token(b->ec, b->tok, token_id)) {
        b->stopped = true;
        return 1;
    }
    return 0;
}

static int generate_flung_request(
    TriPiEngine *eng,
    const int32_t *prompt_ids,
    int n_prompt,
    const TriPiGenParams *gp,
    TriPiTokenCallback cb,
    void *cb_user,
    int32_t **out_ids_opt,
    int *out_n_ids_opt,
    TriPiGenStats *out_stats
) {
    if (!eng || !eng->flung) return -1;
    int need_cap = gp->max_new + 32;
    if (need_cap > eng->gen_out_cap) {
        int32_t *nb = (int32_t *)realloc(eng->gen_out_buf, (size_t)need_cap * sizeof(int32_t));
        if (!nb) return -1;
        eng->gen_out_buf = nb;
        eng->gen_out_cap = need_cap;
    }

    EmitCtx ec;
    memset(&ec, 0, sizeof(ec));
    tripi_sdec_init(&ec.local_sdec, eng->tok, true);
    ec.sdec = &ec.local_sdec;
    if (tripi_stop_match_init(&ec.local_stop_matcher, gp->stop_strings, gp->n_stop_strings) != 0) {
        return -1;
    }
    ec.stop_matcher = &ec.local_stop_matcher;
    ec.owns_stop_matcher = true;
    ec.cb      = cb;
    ec.cb_user = cb_user;
    ec.params  = gp;

    FlungEmitBridge br;
    memset(&br, 0, sizeof(br));
    br.ec      = &ec;
    br.tok     = eng->tok;
    br.out     = eng->gen_out_buf;
    br.max_out = gp->max_new;

    TriPiFlungGenParams fp;
    tripi_flung_gen_params_default(&fp);
    fp.max_new_tokens = gp->max_new;
    if (gp->flung_steps >= 2)       fp.steps       = gp->flung_steps;
    if (gp->flung_stable_stop >= 0) fp.stable_stop = gp->flung_stable_stop;
    if (gp->temperature > 1e-6f)    fp.temperature = gp->temperature;
    if (gp->top_p > 0.0f && gp->top_p <= 1.0f) fp.top_p = gp->top_p;
    if (gp->seed != 0 && gp->seed != 42ULL) fp.seed = (int64_t)gp->seed;
    fp.stop_id = tripi_tok_eot_id(eng->tok);
    if (fp.stop_id < 0) fp.stop_id = tripi_tok_eos_id(eng->tok);

    TriPiFlungStats fst;
    memset(&fst, 0, sizeof(fst));
    int rc = tripi_flung_generate(eng->flung, prompt_ids, n_prompt, &fp,
                                  flung_on_token_bridge, NULL, &br,
                                  NULL, 0, NULL, &fst);
    if (ec.stop_err && rc == 0) rc = -1;
    if (ec.owns_stop_matcher) tripi_stop_match_free(ec.stop_matcher);

    char tail_buf[64];
    size_t fl = tripi_sdec_finish(ec.sdec, tail_buf, sizeof(tail_buf));
    if (fl > 0 && cb && !ec.cancelled && rc == 0) cb(-1, tail_buf, fl, cb_user);

    if (out_ids_opt) {
        int32_t *copy = (int32_t *)malloc((size_t)(br.n_out > 0 ? br.n_out : 1) * sizeof(int32_t));
        if (copy && br.n_out > 0) memcpy(copy, br.out, (size_t)br.n_out * sizeof(int32_t));
        *out_ids_opt = copy;
    }
    if (out_n_ids_opt) *out_n_ids_opt = br.n_out;
    if (out_stats) {
        TriPiGenStats st;
        memset(&st, 0, sizeof(st));
        st.prompt_tokens      = n_prompt;
        st.generated_tokens   = br.n_out;
        st.prefill_s          = fst.prefill_s;
        st.decode_s           = (fst.total_s > fst.prefill_s) ? (fst.total_s - fst.prefill_s) : fst.decode_s;
        st.pp_tps             = fst.prefill_tps;
        st.decode_tps         = fst.decode_tps;
        st.ttft_ms            = fst.ttft_ms;
        st.passes             = fst.n_forwards;
        st.toks_per_pass      = (fst.n_forwards > 0) ? ((double)br.n_out / (double)fst.n_forwards) : 0.0;
        st.npu_jobs_completed = fst.npu_jobs;
        st.npu_jobs_submitted = fst.npu_jobs;
        st.npu_exec_s         = fst.npu_exec_s;
        if (rc != 0) snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
        else if (ec.cancelled) snprintf(st.finish_reason, sizeof(st.finish_reason), "cancelled");
        else if (fst.stopped_by_eot || ec.stopped_by_str || br.stopped) snprintf(st.finish_reason, sizeof(st.finish_reason), "stop");
        else snprintf(st.finish_reason, sizeof(st.finish_reason), "length");
        *out_stats = st;
    }
    return rc;
}

int tripi_engine_generate_embeds_handoff(
    TriPiEngine *eng,
    const int32_t *prompt_ids,
    const float *prompt_embeds_opt,
    int n_prompt,
    const TriPiGenParams *params,
    TriPiTokenCallback cb,
    void *cb_user,
    TriPiYieldCheck yield_fn,
    void *yield_user,
    uint64_t *io_rng_state,
    TriPiGenEmitHandoff *handoff_opt,
    int32_t **out_ids_opt,
    int *out_n_ids_opt,
    TriPiGenStats *out_stats
) {
    if (!eng || !prompt_ids || n_prompt <= 0) return -1;
    TriPiGenParams gp;
    if (params) gp = *params; else tripi_gen_params_default(&gp);
    if (!tripi_policy_valid(gp.mtp_policy) ||
        !tripi_policy_valid(gp.pld_policy) ||
        !tripi_policy_valid(gp.eagle3_policy) ||
        !tripi_policy_valid(gp.drafter_policy)) {
        eng->last_error = -1;
        return -1;
    }
    if (gp.max_new <= 0) gp.max_new = 1;
    if (n_prompt >= eng->info.tmax) return -2;

    if (eng->info.family == TRIPI_FAMILY_FLUNG) {
        return generate_flung_request(eng, prompt_ids, n_prompt, &gp, cb, cb_user,
                                      out_ids_opt, out_n_ids_opt, out_stats);
    }

    int need_cap = gp.max_new + 32;
    if (need_cap > eng->gen_out_cap) {
        int32_t *nb = (int32_t *)realloc(eng->gen_out_buf, (size_t)need_cap * sizeof(int32_t));
        if (!nb) return -1;
        eng->gen_out_buf = nb;
        eng->gen_out_cap = need_cap;
    }
    if (need_cap > eng->gen_itl_cap) {
        double *nb = (double *)realloc(eng->gen_itl_buf, (size_t)need_cap * sizeof(double));
        if (!nb) return -1;
        eng->gen_itl_buf = nb;
        eng->gen_itl_cap = need_cap;
    }
    if (need_cap > eng->gen_pass_cap) {
        double *nm = (double *)realloc(eng->gen_pass_ms_buf, (size_t)need_cap * sizeof(double));
        double *nt = (double *)realloc(eng->gen_pass_toks_buf, (size_t)need_cap * sizeof(double));
        if (!nm || !nt) {
            if (nm) eng->gen_pass_ms_buf = nm;
            if (nt) eng->gen_pass_toks_buf = nt;
            return -1;
        }
        eng->gen_pass_ms_buf   = nm;
        eng->gen_pass_toks_buf = nt;
        eng->gen_pass_cap      = need_cap;
    }
    int32_t *out = eng->gen_out_buf;
    int n_out = 0;

    TriPiGenStats st;
    memset(&st, 0, sizeof(st));
    st.prompt_tokens = n_prompt;
    snprintf(st.finish_reason, sizeof(st.finish_reason), "length");

    EmitCtx ec;
    memset(&ec, 0, sizeof(ec));
    if (handoff_opt && handoff_opt->sdec) {
        ec.sdec = handoff_opt->sdec;
    } else {
        tripi_sdec_init(&ec.local_sdec, eng->tok, true);
        ec.sdec = &ec.local_sdec;
    }
    if (handoff_opt && handoff_opt->stop_matcher) {
        ec.stop_matcher = handoff_opt->stop_matcher;
        ec.owns_stop_matcher = false;
    } else {
        if (tripi_stop_match_init(&ec.local_stop_matcher, gp.stop_strings, gp.n_stop_strings) != 0) {
            snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
            if (out_stats) *out_stats = st;
            return -1;
        }
        ec.stop_matcher = &ec.local_stop_matcher;
        ec.owns_stop_matcher = true;
    }
    ec.cb      = cb;
    ec.cb_user = cb_user;
    ec.params  = &gp;
    ec.itl_cap   = need_cap;
    ec.itl_ms    = eng->gen_itl_buf;
    ec.pass_cap  = need_cap;
    ec.pass_ms   = eng->gen_pass_ms_buf;
    ec.pass_toks = eng->gen_pass_toks_buf;

    eng->run_npu_fallbacks       = 0;
    eng->run_gpu_head_dispatches = 0;
    eng->run_npu_exposed_wait_s  = 0.0;
    TriPiNpuMoeStats npu_st0;
    memset(&npu_st0, 0, sizeof(npu_st0));
    if (eng->npu_runner) tripi_npu_moe_stats(eng->npu_runner, &npu_st0);
    TriPiDense27BStats d27_st0;
    memset(&d27_st0, 0, sizeof(d27_st0));
    if (eng->dense27b_runner) tripi_dense27b_stats(eng->dense27b_runner, &d27_st0);
    TriPiGemma4Stats g4_st0;
    memset(&g4_st0, 0, sizeof(g4_st0));
    if (eng->gemma4_runner) tripi_gemma4_stats(eng->gemma4_runner, &g4_st0);

    uint64_t rng = (io_rng_state && *io_rng_state != 0ULL)
                 ? *io_rng_state
                 : (gp.seed ? gp.seed : 42ULL);
    bool greedy = (gp.temperature <= 1e-6f && gp.repeat_penalty <= 1.0001f);
    /* Re-resolve speculation per request (skip priming when max_new <= 1; AUTO enables native built-in MTP). */
    bool can_spec = (greedy && gp.max_new > 1);
    bool want_mtp    = tripi_engine_mtp_enabled(eng, &gp) &&
                       !(gp.mtp_policy == TRIPI_POLICY_AUTO && prompt_embeds_opt != NULL);
    bool want_pld    = (gp.pld_policy == TRIPI_POLICY_ON)    || (gp.pld_policy == TRIPI_POLICY_OFF && gp.use_pld);
    bool want_eagle3 = (gp.eagle3_policy == TRIPI_POLICY_ON) || (gp.eagle3_policy == TRIPI_POLICY_OFF && gp.use_eagle3);
    bool want_draft  = (gp.drafter_policy == TRIPI_POLICY_ON)|| (gp.drafter_policy == TRIPI_POLICY_OFF && gp.use_drafter);
    const char *zsf_env = getenv("TRIPI_ZAYA_SF");
    bool zsf_env_on  = (zsf_env && zsf_env[0] && atoi(zsf_env) > 0);
    bool zsf_env_off = (zsf_env && zsf_env[0] && atoi(zsf_env) == 0);
    bool want_zaya_sf = !zsf_env_off &&
                        (zsf_env_on ||
                         (gp.zaya_sf_policy == TRIPI_POLICY_ON) ||
                         (gp.zaya_sf_policy == TRIPI_POLICY_AUTO && eng->cfg.draft_heads_path && eng->cfg.draft_heads_path[0]) ||
                         (gp.zaya_sf_policy == TRIPI_POLICY_OFF && gp.use_zaya_sf));
    bool use_drafter = (eng->drafter != NULL && want_draft && can_spec &&
                        (eng->info.family == TRIPI_FAMILY_MOE || eng->info.family == TRIPI_FAMILY_QWEN4 ||
                         eng->info.family == TRIPI_FAMILY_GEMMA4));
    bool use_zaya_sf = (!use_drafter && eng->zaya_heads != NULL &&
                        strcmp(eng->info.arch, "zaya1") == 0 && want_zaya_sf && can_spec);
    bool use_q4_mtp  = (!use_drafter && !use_zaya_sf && eng->info.family == TRIPI_FAMILY_QWEN4  && want_mtp);
    bool use_moe_mtp = (!use_drafter && !use_zaya_sf && eng->info.family == TRIPI_FAMILY_MOE    && want_mtp);
    bool use_eagle3  = (!use_drafter && !use_zaya_sf && eng->info.family == TRIPI_FAMILY_GPTOSS && eng->info.has_eagle3 && want_eagle3 && can_spec);
    bool use_pld     = (!use_zaya_sf && want_pld && can_spec &&
                        (eng->info.family == TRIPI_FAMILY_QWEN4 ||
                         eng->info.family == TRIPI_FAMILY_MOE ||
                         eng->info.family == TRIPI_FAMILY_GPTOSS));

    tripi_engine_reset(eng);
    engine_clear_backend_err(eng);
    bool pld_pinned = false;
    if (use_pld && eng->pld) {
        tripi_pld_begin_request(eng->pld);
        pld_pinned = true;
        tripi_pld_prefill(eng->pld, prompt_ids, n_prompt, 0);
    }

    double t_pf0 = now_sec();
    int32_t cur = -1;
    int pos = n_prompt;
    int gen_rc = 0;
    int dr_pos_off = 0;
    float *e3_g_last = NULL;

    if (use_drafter) {
        /* Chunked prefill + aux hidden capture priming into Pure-C DSpark / DFlash2 KV cache */
        TriPiDrafterInfo di;
        tripi_drafter_info(eng->drafter, &di);
        tripi_drafter_reset(eng->drafter);
        if (eng->info.family == TRIPI_FAMILY_GEMMA4) {
            int dr_tmax = (eng->cfg.tmax > 4096) ? eng->cfg.tmax : 4096;
            const char *tenv = getenv("TRIPI_G4_TAIL_AUX");
            int eff_tail = tenv ? atoi(tenv) : 128;
            if (eff_tail > 0 && n_prompt > eff_tail) {
                int cap_t = dr_tmax - gp.max_new - 32;
                if (cap_t < 32) cap_t = 32;
                if (eff_tail > cap_t) eff_tail = cap_t;
            } else if (n_prompt + gp.max_new + 32 > dr_tmax) {
                eff_tail = dr_tmax - gp.max_new - 32;
                if (eff_tail > 256) eff_tail = 256;
                if (eff_tail < 32)  eff_tail = 32;
            } else {
                eff_tail = 0;
            }
            int aux_cap = (eff_tail > 0 && n_prompt > eff_tail) ? eff_tail : n_prompt;
            size_t aux_stride = (size_t)di.n_aux * (size_t)eng->info.H;
            float *aux_pf = (float *)aligned64_alloc((size_t)aux_cap * aux_stride * sizeof(float));
            int aux_rows = 0;
            if (!aux_pf) {
                gen_rc = -1;
            } else {
                if (prompt_embeds_opt) {
                    gen_rc = tripi_gemma4_prefill_embeds(eng->gemma4_runner, prompt_embeds_opt, prompt_ids, n_prompt,
                                                         true, true, aux_pf, &aux_rows, NULL, &cur);
                } else {
                    gen_rc = tripi_gemma4_prefill(eng->gemma4_runner, prompt_ids, n_prompt, true, true,
                                                  eff_tail, aux_pf, &aux_rows, NULL, &cur);
                }
                if (gen_rc == 0 && aux_rows > 0) {
                    dr_pos_off = n_prompt - aux_rows;
                    tripi_drafter_step_linear(eng->drafter, aux_pf, aux_rows, 0, 0, aux_rows, 0, 0, NULL);
                }
            }
            free(aux_pf);
        } else {
            int eff_chunk = 512;
            if (eng->info.has_loopres) {
                TriPiLoopResInfo lri;
                tripi_v2_moe_get_loopres_info(&lri);
                if (lri.bank_cap > 0 && lri.bank_cap < eff_chunk) eff_chunk = lri.bank_cap;
            }
            if (gp.max_pf_chunk > 0 && gp.max_pf_chunk < eff_chunk) eff_chunk = gp.max_pf_chunk;
            size_t aux_stride = (size_t)di.n_aux * (size_t)eng->info.H;
            float *aux_pf = (float *)aligned64_alloc((size_t)eff_chunk * aux_stride * sizeof(float));
            if (!aux_pf) gen_rc = -1;
            int done = 0;
            while (gen_rc == 0 && done < n_prompt) {
                int cur_n = (n_prompt - done > eff_chunk) ? eff_chunk : (n_prompt - done);
                bool is_last = (done + cur_n == n_prompt);
                const float *ce = prompt_embeds_opt ? (prompt_embeds_opt + (size_t)done * (size_t)eng->info.H) : NULL;
                int32_t nt = -1;
                if (eng->info.family == TRIPI_FAMILY_MOE &&
                    (eng->dense27b_runner || engine_try_lazy_dense27b_init(eng)) &&
                    !tripi_dense27b_is_quarantined(eng->dense27b_runner)) {
                    gen_rc = tripi_dense27b_prefill(eng->dense27b_runner, prompt_ids + done, ce, cur_n, done,
                                                    eng->x_raw_buf, eng->h_buf, NULL, aux_pf, di.n_aux);
                    if (gen_rc == 0 && is_last) nt = run_moe_head(eng, eng->x_raw_buf, eng->h_buf);
                } else {
                    gen_rc = tripi_engine_prefill_embeds_ex(eng, prompt_ids + done, ce, cur_n, done, is_last, eng->h_buf, &nt);
                    if (gen_rc == 0) {
                        if (eng->info.family == TRIPI_FAMILY_MOE) tripi_v2_moe_get_aux(aux_pf, cur_n);
                        else                                      tripi_v2_q4_get_aux(aux_pf, cur_n);
                    }
                }
                if (gen_rc != 0) break;
                tripi_drafter_step_linear(eng->drafter, aux_pf, cur_n, done, 0, done + cur_n, 0, 0, NULL);
                if (is_last) cur = nt;
                done += cur_n;
            }
            free(aux_pf);
        }
    } else if (use_q4_mtp) {
        /* Exact chunked prefill + MTP blk.40 seam feeding (arbitrary prompt length & physical chunk size!) */
        float *h_prev = eng->spec_h2;
        int eff_chunk = 512;
        if (eng->npu_runner) {
            TriPiNpuMoeInfo ni;
            tripi_npu_moe_info(eng->npu_runner, &ni);
            if (ni.chunk_m > 0 && ni.chunk_m < eff_chunk) eff_chunk = ni.chunk_m;
        }
        if (gp.max_pf_chunk > 0 && gp.max_pf_chunk < eff_chunk) eff_chunk = gp.max_pf_chunk;
        int done = 0;
        while (gen_rc == 0 && done < n_prompt) {
            int cur_n = (n_prompt - done > eff_chunk) ? eff_chunk : (n_prompt - done);
            bool is_last = (done + cur_n == n_prompt);
            const float *ce = prompt_embeds_opt ? (prompt_embeds_opt + (size_t)done * (size_t)eng->info.H) : NULL;
            if (done > 0) {
                int32_t seam_t = prompt_ids[done];
                tripi_v2_q4_mtp_feed_batch(&seam_t, h_prev, 1, done - 1);
            }
            int32_t nt = -1;
            gen_rc = tripi_engine_prefill_embeds_ex(eng, prompt_ids + done, ce, cur_n, done, is_last, eng->h_buf, &nt);
            if (gen_rc != 0) break;
            if (cur_n > 1) {
                tripi_v2_q4_mtp_feed_batch(prompt_ids + done + 1, NULL, cur_n - 1, done);
            }
            if (is_last) {
                tripi_v2_q4_get_h_nextn(cur_n - 1, eng->h_nextn_buf);
                cur = nt;
            } else {
                tripi_v2_q4_get_h_nextn(cur_n - 1, h_prev);
            }
            done += cur_n;
        }
    } else if (use_moe_mtp) {
        /* Chunked prefill + exact N-1 shifted-token MoE MTP priming (arbitrary length & chunk size >= 1!) */
        int H = eng->info.H;
        int eff_chunk = 512;
        if (eng->info.has_loopres) {
            TriPiLoopResInfo lri;
            tripi_v2_moe_get_loopres_info(&lri);
            if (lri.bank_cap > 0 && lri.bank_cap < eff_chunk) eff_chunk = lri.bank_cap;
        }
        if (eng->npu_runner) {
            TriPiNpuMoeInfo ni;
            tripi_npu_moe_info(eng->npu_runner, &ni);
            int g_fold = (ni.TOPK > 0 && eng->info.TOPK > ni.TOPK && (eng->info.TOPK % ni.TOPK) == 0)
                       ? (eng->info.TOPK / ni.TOPK) : 1;
            int mc = ni.chunk_m / g_fold;
            if (mc > 0 && mc < eff_chunk) eff_chunk = mc;
        }
        if (gp.max_pf_chunk > 0 && gp.max_pf_chunk < eff_chunk) eff_chunk = gp.max_pf_chunk;
        float *h_prev  = eng->spec_h2;
        float *h_chunk = (float *)aligned64_alloc((size_t)eff_chunk * (size_t)H * sizeof(float));
        if (!h_chunk) gen_rc = -1;
        int done = 0;
        while (gen_rc == 0 && done < n_prompt) {
            int cur_n = (n_prompt - done > eff_chunk) ? eff_chunk : (n_prompt - done);
            bool is_last = (done + cur_n == n_prompt);
            const float *ce = prompt_embeds_opt ? (prompt_embeds_opt + (size_t)done * (size_t)H) : NULL;
            if (done > 0) {
                int32_t seam_t = prompt_ids[done];
                tripi_v2_moe_mtp_append_kv(&seam_t, h_prev, 1, done - 1);
            }
            int32_t nt = -1;
            if ((eng->dense27b_runner || engine_try_lazy_dense27b_init(eng)) &&
                !tripi_dense27b_is_quarantined(eng->dense27b_runner)) {
                gen_rc = tripi_dense27b_prefill(eng->dense27b_runner, prompt_ids + done, ce, cur_n, done,
                                                eng->x_raw_buf, eng->h_buf, h_chunk, NULL, 0);
                if (gen_rc == 0 && is_last) nt = run_moe_head(eng, eng->x_raw_buf, eng->h_buf);
            } else {
                gen_rc = tripi_engine_prefill_embeds_ex(eng, prompt_ids + done, ce, cur_n, done, is_last, eng->h_buf, &nt);
                if (gen_rc == 0) tripi_v2_moe_get_all_h_norm(cur_n, h_chunk);
            }
            if (gen_rc != 0) break;
            if (cur_n > 1) {
                tripi_v2_moe_mtp_append_kv(prompt_ids + done + 1, h_chunk, cur_n - 1, done);
            }
            if (is_last) {
                memcpy(eng->h_buf, h_chunk + (size_t)(cur_n - 1) * (size_t)H, (size_t)H * sizeof(float));
                cur = nt;
            } else {
                memcpy(h_prev, h_chunk + (size_t)(cur_n - 1) * (size_t)H, (size_t)H * sizeof(float));
            }
            done += cur_n;
        }
        free(h_chunk);
    } else if (use_eagle3) {
        /* Chunked prefill + tapped [24,30,36] feature encoding into Eagle3 KV */
        int H = eng->info.H;
        e3_g_last = (float *)aligned64_alloc((size_t)H * sizeof(float));
        float *chunk_f = (float *)aligned64_alloc(256u * 3u * (size_t)H * sizeof(float));
        float *chunk_g = (float *)aligned64_alloc(256u * (size_t)H * sizeof(float));
        if (!e3_g_last || !chunk_f || !chunk_g) gen_rc = -1;
        int done = 0;
        while (gen_rc == 0 && done < n_prompt) {
            int clen = (n_prompt - done > 256) ? 256 : (n_prompt - done);
            bool is_last = (done + clen == n_prompt);
            int32_t nt = -1;
            gen_rc = tripi_engine_prefill_ex(eng, prompt_ids + done, clen, done, is_last, eng->h_buf, &nt);
            if (gen_rc != 0) break;
            for (int r = 0; r < clen; r++) {
                tripi_v2_gptoss_get_eagle3_feats(r, chunk_f + (size_t)r * 3u * (size_t)H);
            }
            tripi_v2_eagle3_encode(chunk_f, clen, chunk_g);
            if (done == 0 && clen > 1) {
                tripi_v2_eagle3_feed_batch(prompt_ids + 1, chunk_g, clen - 1, 0);
            } else if (done > 0) {
                int32_t t_br = prompt_ids[done];
                tripi_v2_eagle3_feed_batch(&t_br, e3_g_last, 1, done - 1);
                if (clen > 1) {
                    tripi_v2_eagle3_feed_batch(prompt_ids + done + 1, chunk_g, clen - 1, done);
                }
            }
            memcpy(e3_g_last, chunk_g + (size_t)(clen - 1) * (size_t)H, (size_t)H * sizeof(float));
            if (is_last) cur = nt;
            done += clen;
        }
        free(chunk_f);
        free(chunk_g);
    } else {
        int32_t nt = -1;
        if (eng->info.family == TRIPI_FAMILY_GEMMA4 && !greedy) {
            TriPiCanonSampler cs_pf;
            tripi_canonicalize_sampler(&gp, eng->info.vocab, &cs_pf);
            bool use_fused_tk = (cs_pf.top_k >= 1 && cs_pf.top_k <= 256 &&
                                 tripi_gemma4_has_fused_topk(eng->gemma4_runner));
            if (use_fused_tk) {
                int32_t tk_ids[256];
                float   tk_vals[256];
                TriPiG4Topk tk = { cs_pf.top_k, cs_pf.repeat_penalty, out, n_out, tk_ids, tk_vals, 0 };
                gen_rc = tripi_gemma4_prefill_topk(eng->gemma4_runner, prompt_embeds_opt, prompt_ids, n_prompt, &tk);
                eng->gemma4_logits_ready = false;
                if (gen_rc == 0) {
                    cur = tripi_engine_sample_topk(tk.out_ids, tk.out_vals, tk.n_out, eng->info.vocab, &gp, &rng);
                }
            } else {
                if (prompt_embeds_opt) {
                    gen_rc = tripi_gemma4_prefill_embeds(eng->gemma4_runner, prompt_embeds_opt, prompt_ids, n_prompt,
                                                         true, false, NULL, NULL, eng->logits_buf, &nt);
                } else {
                    gen_rc = tripi_gemma4_prefill(eng->gemma4_runner, prompt_ids, n_prompt, true, false, 0,
                                                  NULL, NULL, eng->logits_buf, &nt);
                }
                if (gen_rc == 0) {
                    eng->gemma4_logits_ready = true;
                    cur = tripi_engine_sample(eng->logits_buf, eng->info.vocab, &gp, &rng, out, n_out);
                }
            }
        } else {
            gen_rc = tripi_engine_prefill_embeds_ex(eng, prompt_ids, prompt_embeds_opt, n_prompt, 0, greedy, eng->h_buf, &nt);
            if (gen_rc == 0) cur = sample_from_h(eng, eng->h_buf, nt, &gp, &rng, out, n_out);
        }
    }
    if (gen_rc != 0) {
        if (pld_pinned) tripi_pld_end_request(eng->pld);
        free(e3_g_last);
        if (ec.owns_stop_matcher) tripi_stop_match_free(ec.stop_matcher);
        snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
        if (out_stats) *out_stats = st;
        return gen_rc;
    }
    st.prefill_s = now_sec() - t_pf0;
    st.ttft_ms   = st.prefill_s * 1e3;

    out[n_out++] = cur;
    bool stopped = emit_token(&ec, eng->tok, cur);
    if (stopped) {
        snprintf(st.finish_reason, sizeof(st.finish_reason), ec.cancelled ? "cancelled" : "stop");
    } else if (yield_fn && ec.sdec->pending_len == 0 && n_out < gp.max_new && pos < eng->info.tmax &&
               yield_fn(yield_user)) {
        stopped = true;
        snprintf(st.finish_reason, sizeof(st.finish_reason), "yield");
    }

    double t_dec0 = now_sec();
    if (!stopped && use_drafter) {
        /* Pure-C External DSpark / DFlash2 Linear Speculative Decode (100% Exact Greedy Parity!) */
        TriPiDrafterInfo di;
        tripi_drafter_info(eng->drafter, &di);
        int dr_cap = tripi_drafter_max_draft(eng->drafter);
        if (dr_cap < 1) dr_cap = 1;
        int eff_k = (gp.drafter_k > 0 && gp.drafter_k <= 15) ? gp.drafter_k : dr_cap;
        if (eff_k > dr_cap) eff_k = dr_cap;
        if (eng->info.family == TRIPI_FAMILY_GEMMA4 && eff_k > 11) eff_k = 11;
        if (gp.drafter_k <= 0) {
            /* Phase 3 F8 empirically optimal auto draft widths (V1-V3 board sweeps):
             * - Gemma-4: k=3 (M=4 fills 100% of M=4 NPU graph; +39-81% over k=11 across all 3 tiers)
             * - MoE (NE>0): k=2 (M=3 bounds 256-expert union explosion; turns Qwen3.5 GeoMean positive)
             * - Dense (NE==0): k=3 (M=4 beats k=7 by +15-26% on Qwen3.8-27B, Bonsai-27B, Loyal-6GB) */
            if (eng->info.family == TRIPI_FAMILY_GEMMA4) {
                if (eff_k > 3) eff_k = 3;
            } else if (eng->info.NE > 0) {
                if (eff_k > 2) eff_k = 2;
            } else if (strcmp(eng->info.arch, "nanbeige") == 0) {
                /* Nanbeige4.3-3B (3B dense + 2-loop + DFlash2 selector): full block width k=7 wins */
            } else {
                if (eff_k > 3) eff_k = 3;
            }
        }
        size_t aux_stride = (size_t)di.n_aux * (size_t)eng->info.H;
        float *aux_ver = (float *)aligned64_alloc(17u * aux_stride * sizeof(float));
        int n_pend_aux = 0;
        int ctx_pos0 = n_prompt - dr_pos_off;
        if (!aux_ver) { gen_rc = -1; }

        const char *sp_env = getenv("TRIPI_SPEC_PROFILE");
        bool spec_prof = (sp_env && sp_env[0] == '1');
        double p_draft_ms = 0.0, p_dr_ctx = 0.0, p_dr_body = 0.0, p_dr_head = 0.0, p_dr_sel = 0.0;
        double p_snap_ms = 0.0, p_ver_ms = 0.0, p_aux_ms = 0.0, p_commit_ms = 0.0, p_emit_ms = 0.0, p_tail_ms = 0.0;
        double p_full_acc_ver_ms = 0.0, p_part_acc_ver_ms = 0.0;
        int p_spec_passes = 0, p_full_acc_n = 0, p_part_acc_n = 0;
        uint64_t p_m_sum = 0;
        TriPiMoeProf mp0;
        memset(&mp0, 0, sizeof(mp0));
        if (spec_prof && eng->info.family == TRIPI_FAMILY_MOE) tripi_v2_moe_get_prof(&mp0);

        while (gen_rc == 0 && n_out < gp.max_new && pos < eng->info.tmax) {
            double t_pass0 = now_sec();
            int rem = gp.max_new - n_out;
            int max_vd = eng->info.tmax - pos - 1;
            if (max_vd > eff_k) max_vd = eff_k;
            if (max_vd > rem - 1) max_vd = rem - 1;
            if (max_vd <= 0) {
                int32_t nt = -1;
                gen_rc = tripi_engine_step_ex(eng, cur, pos, eng->h_buf, &nt);
                if (gen_rc != 0) { snprintf(st.finish_reason, sizeof(st.finish_reason), "error"); break; }
                cur = nt;
                out[n_out++] = cur;
                pos++;
                st.passes++;
                double dt_tail = (now_sec() - t_pass0) * 1e3;
                if (spec_prof) p_tail_ms += dt_tail;
                record_pass(&ec, dt_tail, 1.0);
                if (emit_token(&ec, eng->tok, cur)) {
                    snprintf(st.finish_reason, sizeof(st.finish_reason), ec.cancelled ? "cancelled" : "stop");
                }
                break;
            }

            int32_t d_toks[16];
            double t_s0 = spec_prof ? now_sec() : 0.0;
            double d_ctx = 0.0, d_body = 0.0, d_head = 0.0, d_sel = 0.0;
            int got_d = tripi_drafter_step_linear_timed(
                eng->drafter, n_pend_aux > 0 ? aux_ver : NULL, n_pend_aux,
                ctx_pos0, cur, pos - dr_pos_off, max_vd, 1, d_toks,
                spec_prof ? &d_ctx : NULL, spec_prof ? &d_body : NULL,
                spec_prof ? &d_head : NULL, spec_prof ? &d_sel : NULL);
            if (got_d < 0) { gen_rc = -1; snprintf(st.finish_reason, sizeof(st.finish_reason), "error"); break; }
            if (got_d < max_vd) max_vd = got_d;
            if (spec_prof) {
                p_draft_ms += (now_sec() - t_s0) * 1e3;
                p_dr_ctx += d_ctx; p_dr_body += d_body; p_dr_head += d_head; p_dr_sel += d_sel;
            }
            ctx_pos0 += n_pend_aux;
            n_pend_aux = 0;

            int32_t toks[17], g_ids[17];
            toks[0] = cur;
            for (int j = 0; j < max_vd; j++) toks[1 + j] = d_toks[j];
            int m_ver = 1 + max_vd;
            st.drafted += max_vd;
            p_m_sum += (uint64_t)m_ver;
            p_spec_passes++;

            double t_v0 = 0.0;
            if (eng->info.family == TRIPI_FAMILY_GEMMA4) {
                if (spec_prof) t_v0 = now_sec();
                gen_rc = tripi_gemma4_verify_batch(eng->gemma4_runner, toks, m_ver, g_ids, aux_ver, NULL);
            } else if (eng->info.family == TRIPI_FAMILY_QWEN4) {
                double t_sn = spec_prof ? now_sec() : 0.0;
                tripi_v2_q4_snapshot_state();
                if (spec_prof) { t_v0 = now_sec(); p_snap_ms += (t_v0 - t_sn) * 1e3; }
                tripi_v2_q4_verify_batch(toks, m_ver, pos, g_ids, NULL);
                gen_rc = engine_check_backend_err(eng);
            } else {
                double t_sn = spec_prof ? now_sec() : 0.0;
                tripi_v2_moe_snapshot_state();
                if (spec_prof) { t_v0 = now_sec(); p_snap_ms += (t_v0 - t_sn) * 1e3; }
                gen_rc = engine_moe_verify_batch(eng, toks, m_ver, pos, g_ids, NULL);
            }
            double ver_ms_now = spec_prof ? ((now_sec() - t_v0) * 1e3) : 0.0;
            if (spec_prof) p_ver_ms += ver_ms_now;
            if (gen_rc != 0) { snprintf(st.finish_reason, sizeof(st.finish_reason), "error"); break; }

            int a = 1;
            while (a < m_ver && toks[a] == g_ids[a - 1]) a++;

            int a_commit = a;
            bool hit_stop = false;
            for (int j = 1; j < a; j++) {
                if (n_out + j >= gp.max_new || tripi_tok_is_eos(eng->tok, toks[j])) {
                    a_commit = j + 1;
                    hit_stop = true;
                    break;
                }
            }
            if (spec_prof) {
                if (a_commit >= m_ver) { p_full_acc_n++; p_full_acc_ver_ms += ver_ms_now; }
                else                   { p_part_acc_n++; p_part_acc_ver_ms += ver_ms_now; }
            }

            double t_a0 = spec_prof ? now_sec() : 0.0;
            double t_c0 = 0.0;
            if (eng->info.family == TRIPI_FAMILY_GEMMA4) {
                if (spec_prof) t_c0 = now_sec();
                tripi_gemma4_commit_pos(eng->gemma4_runner, a_commit);
            } else if (eng->info.family == TRIPI_FAMILY_QWEN4) {
                tripi_v2_q4_get_aux(aux_ver, a_commit);
                if (spec_prof) { t_c0 = now_sec(); p_aux_ms += (t_c0 - t_a0) * 1e3; }
                tripi_v2_q4_commit_spec_state(toks, pos, a_commit, m_ver);
            } else {
                tripi_v2_moe_get_aux(aux_ver, a_commit);
                if (spec_prof) { t_c0 = now_sec(); p_aux_ms += (t_c0 - t_a0) * 1e3; }
                tripi_v2_moe_commit_spec_state(toks, pos, a_commit, m_ver);
            }
            if (spec_prof) p_commit_ms += (now_sec() - t_c0) * 1e3;
            n_pend_aux = a_commit;
            st.accepted += (a_commit - 1);
            st.mtp_accepted += (a_commit - 1);
            st.passes++;

            double t_e0 = spec_prof ? now_sec() : 0.0;
            int n_before = n_out;
            bool term = false;
            for (int j = 1; j < a_commit && n_out < gp.max_new; j++) {
                out[n_out++] = toks[j];
                if (emit_token(&ec, eng->tok, toks[j])) { term = true; break; }
            }
            if (!term && !hit_stop && n_out < gp.max_new) {
                int32_t bonus = g_ids[a_commit - 1];
                out[n_out++] = bonus;
                if (emit_token(&ec, eng->tok, bonus)) term = true;
                cur = bonus;
            } else {
                cur = toks[a_commit - 1];
                if (hit_stop) term = true;
            }
            if (spec_prof) p_emit_ms += (now_sec() - t_e0) * 1e3;
            record_pass(&ec, (now_sec() - t_pass0) * 1e3, (double)(n_out - n_before));
            pos += a_commit;
            if (term) {
                snprintf(st.finish_reason, sizeof(st.finish_reason), ec.cancelled ? "cancelled" : "stop");
                break;
            }
            if (yield_fn && ec.sdec->pending_len == 0 && n_out < gp.max_new && pos < eng->info.tmax &&
                yield_fn(yield_user)) {
                snprintf(st.finish_reason, sizeof(st.finish_reason), "yield");
                break;
            }
        }
        if (spec_prof && p_spec_passes > 0) {
            double loop_ms = (now_sec() - t_dec0) * 1e3;
            double accounted = p_draft_ms + p_snap_ms + p_ver_ms + p_aux_ms + p_commit_ms + p_emit_ms + p_tail_ms;
            double avg_m = (double)p_m_sum / (double)p_spec_passes;
            fprintf(stderr,
                "[spec_prof] B=%d sa=%d cap=%d req_k=%d eff_k=%d spec_passes=%d total_passes=%d avg_M=%.2f "
                "loop=%.1fms (draft=%.1f [ctx=%.1f body=%.1f head=%.1f sel=%.1f] snap=%.1f verify=%.1f "
                "aux=%.1f commit=%.1f emit=%.1f tail=%.1f uncov=%.1f) full_acc=%d(ver=%.1fms/p) part_acc=%d(ver=%.1fms/p)\n",
                di.B, di.sample_from_anchor, dr_cap, gp.drafter_k, eff_k, p_spec_passes, st.passes, avg_m,
                loop_ms, p_draft_ms, p_dr_ctx, p_dr_body, p_dr_head, p_dr_sel,
                p_snap_ms, p_ver_ms, p_aux_ms, p_commit_ms, p_emit_ms, p_tail_ms, loop_ms - accounted,
                p_full_acc_n, p_full_acc_n ? (p_full_acc_ver_ms / p_full_acc_n) : 0.0,
                p_part_acc_n, p_part_acc_n ? (p_part_acc_ver_ms / p_part_acc_n) : 0.0);
            if (eng->info.family == TRIPI_FAMILY_MOE) {
                TriPiMoeProf mp1;
                tripi_v2_moe_get_prof(&mp1);
                uint64_t dl = mp1.layers_exec - mp0.layers_exec;
                uint64_t du = mp1.unique_experts_sum - mp0.unique_experts_sum;
                uint64_t dt = mp1.tokens_exec - mp0.tokens_exec;
                uint64_t db = mp1.expert_bytes_sum - mp0.expert_bytes_sum;
                double avg_u = dl ? ((double)du / (double)dl) : 0.0;
                double rows_per_e = (du && eng->info.TOPK > 0) ? ((double)dt * (double)eng->info.TOPK * ((double)dl / (double)(mp1.calls - mp0.calls ? mp1.calls - mp0.calls : 1)) / (double)du) : 0.0;
                (void)rows_per_e;
                double avg_rpe = (avg_u > 0.0 && eng->info.TOPK > 0) ? (avg_m * (double)eng->info.TOPK / avg_u) : 0.0;
                fprintf(stderr,
                    "[spec_prof_moe] calls=%llu layers=%llu avg_distinct_exp/layer=%.2f/%d avg_rows/exp=%.2f "
                    "exp_mb/pass=%.1f ver_body=%.1fms ver_head=%.1fms commit(full=%llu fast_replay=%llu fallback=%llu)\n",
                    (unsigned long long)(mp1.calls - mp0.calls),
                    (unsigned long long)dl, avg_u, eng->info.NE, avg_rpe,
                    (double)db / (1024.0 * 1024.0 * (double)p_spec_passes),
                    (mp1.verify_body_s - mp0.verify_body_s) * 1e3,
                    (mp1.verify_head_s - mp0.verify_head_s) * 1e3,
                    (unsigned long long)(mp1.commit_full_accept - mp0.commit_full_accept),
                    (unsigned long long)(mp1.commit_fast_replay - mp0.commit_fast_replay),
                    (unsigned long long)(mp1.commit_full_fallback - mp0.commit_full_fallback));
            }
        }
        free(aux_ver);
    } else if (!stopped && use_q4_mtp) {
        /* Native C Qwen4 Hybrid (L1/L2 PLD -> MTP blk.40) Speculative Decode (zero-alloc scratch) */
        int D = eng->HC * eng->info.H;
        float *h_cur  = eng->spec_h0;
        float *h_next = eng->spec_h1;
        float *h_in   = eng->spec_h2;
        float *h_mf   = eng->spec_h3;
        memcpy(h_cur, eng->h_nextn_buf, (size_t)D * sizeof(float));
        int eff_k_mtp = (gp.mtp_k > 0 && gp.mtp_k <= 15) ? gp.mtp_k : 3;
        int eff_k_pld = (gp.pld_k > 0 && gp.pld_k <= 15) ? gp.pld_k : 6;
        int mtp_r1 = (gp.draft_vocab > 0 && gp.draft_vocab < eng->info.vocab) ? gp.draft_vocab : eng->info.vocab;

        while (n_out < gp.max_new && pos < eng->info.tmax) {
            double t_pass0 = now_sec();
            int rem = gp.max_new - n_out;
            int max_vd = eng->info.tmax - pos - 1;
            if (max_vd > 15) max_vd = 15;
            if (max_vd <= 0) {
                if (use_pld && eng->pld) tripi_pld_commit(eng->pld, &cur, 1);
                cur = tripi_engine_step(eng, cur, pos, eng->h_buf);
                out[n_out++] = cur;
                pos++;
                st.passes++;
                record_pass(&ec, (now_sec() - t_pass0) * 1e3, 1.0);
                if (emit_token(&ec, eng->tok, cur)) {
                    snprintf(st.finish_reason, sizeof(st.finish_reason), ec.cancelled ? "cancelled" : "stop");
                }
                break;
            }

            int32_t d_toks[16];
            int kd = 0;
            int pld_src = 0;
            if (use_pld && eng->pld) {
                int p_lim = eff_k_pld;
                if (rem < p_lim) p_lim = rem;
                if (max_vd < p_lim) p_lim = max_vd;
                kd = tripi_pld_propose(eng->pld, cur, p_lim, d_toks, &pld_src);
                if (kd > 0) {
                    tripi_v2_q4_mtp_feed_batch(&cur, h_cur, 1, pos - 1);
                }
            }
            if (kd == 0) {
                kd = eff_k_mtp;
                if (rem < kd) kd = rem;
                if (max_vd < kd) kd = max_vd;
                int32_t dt = cur;
                memcpy(h_in, h_cur, (size_t)D * sizeof(float));
                for (int j = 0; j < kd; j++) {
                    int32_t pred;
                    if (eng->gpu_head.active && mtp_r1 >= eng->info.vocab) {
                        tripi_v2_q4_mtp_step(dt, pos - 1 + j, h_in, h_next, h_mf, 0, -1, NULL);
                        pred = run_q4_head(eng, h_mf);
                    } else {
                        pred = tripi_v2_q4_mtp_step(dt, pos - 1 + j, h_in, h_next, NULL, 0, mtp_r1, NULL);
                    }
                    d_toks[j] = pred;
                    dt = pred;
                    memcpy(h_in, h_next, (size_t)D * sizeof(float));
                }
            }

            int32_t toks[17];
            toks[0] = cur;
            for (int j = 0; j < kd; j++) toks[1 + j] = d_toks[j];
            int m_ver = 1 + kd;
            st.drafted += kd;

            int32_t g_ids[17];
            tripi_v2_q4_snapshot_state();
            if (eng->gpu_head.active && m_ver <= 8) {
                float h_all[8 * 4096];
                tripi_v2_q4_verify_batch(toks, m_ver, pos, NULL, h_all);
                eng->gpu_head.head_launch(h_all, NULL, 0.0f, m_ver);
                float cval[8], gmax[8], cmax[8];
                int32_t cid[8], gid[8], cidl[8];
                double gms = 0, cms = 0;
                for (int i = 0; i < m_ver; i++) { cval[i] = -3.4e38f; cid[i] = -1; }
                if (eng->gpu_head.cpu_r0 < eng->gpu_head.cpu_r1) {
                    tripi_v2_q4_head_batch_slice(h_all, m_ver, eng->gpu_head.cpu_r0, eng->gpu_head.cpu_r1, cval, cid);
                }
                eng->gpu_head.head_wait(m_ver, gmax, gid, cmax, cidl, &gms, &cms);
                for (int i = 0; i < m_ver; i++) g_ids[i] = (cid[i] < 0 || gmax[i] > cval[i]) ? gid[i] : cid[i];
            } else {
                tripi_v2_q4_verify_batch(toks, m_ver, pos, g_ids, NULL);
            }

            int a = 1;
            while (a < m_ver && toks[a] == g_ids[a - 1]) a++;

            /* Check early stop within accepted draft tokens (distinguish EOS from max_new budget!) */
            int a_commit = a;
            bool hit_eos = false;
            bool hit_max = false;
            for (int j = 1; j < a; j++) {
                if (tripi_tok_is_eos(eng->tok, toks[j])) {
                    a_commit = j + 1;
                    hit_eos = true;
                    break;
                }
                if (n_out + j >= gp.max_new) {
                    a_commit = j + 1;
                    hit_max = true;
                    break;
                }
            }

            tripi_v2_q4_get_h_nextn(a_commit - 1, h_cur);
            if (a_commit > 1) {
                tripi_v2_q4_mtp_feed_batch(toks + 1, NULL, a_commit - 1, pos);
            }
            tripi_v2_q4_commit_spec_state(toks, pos, a_commit, m_ver);
            if (use_pld && eng->pld) tripi_pld_commit(eng->pld, toks, a_commit);

            int acc_now = a_commit - 1;
            st.accepted += acc_now;
            if (pld_src == 1)      st.pld_l1_accepted += acc_now;
            else if (pld_src == 2) st.pld_l2_accepted += acc_now;
            else                   st.mtp_accepted    += acc_now;
            st.passes++;

            int n_before = n_out;
            bool term = false;
            for (int j = 1; j < a_commit && n_out < gp.max_new; j++) {
                out[n_out++] = toks[j];
                if (emit_token(&ec, eng->tok, toks[j])) { term = true; break; }
            }
            if (!term && !hit_eos && !hit_max && n_out < gp.max_new) {
                int32_t bonus = g_ids[a_commit - 1];
                out[n_out++] = bonus;
                if (emit_token(&ec, eng->tok, bonus)) term = true;
                cur = bonus;
            } else {
                cur = toks[a_commit - 1];
                if (hit_eos) term = true;
            }
            record_pass(&ec, (now_sec() - t_pass0) * 1e3, (double)(n_out - n_before));
            pos += a_commit;
            if (term) {
                snprintf(st.finish_reason, sizeof(st.finish_reason), ec.cancelled ? "cancelled" : "stop");
                break;
            }
            if (yield_fn && ec.sdec->pending_len == 0 && n_out < gp.max_new && pos < eng->info.tmax &&
                yield_fn(yield_user)) {
                snprintf(st.finish_reason, sizeof(st.finish_reason), "yield");
                break;
            }
        }
    } else if (!stopped && use_moe_mtp) {
        /* Native C MoE 1-Layer MTP (Qwen3.5 / Qwen3.8 / Bonsai) + Optional PLD Hybrid (zero-alloc scratch) */
        int H = eng->info.H;
        float *h_cur = eng->spec_h0;
        float *d_h   = eng->spec_h1;
        float *h_all = eng->spec_hall;
        memcpy(h_cur, eng->h_buf, (size_t)H * sizeof(float));
        int eff_k_mtp = (gp.mtp_k > 0 && gp.mtp_k <= 15) ? gp.mtp_k : 2;
        int eff_k_pld = (gp.pld_k > 0 && gp.pld_k <= 15) ? gp.pld_k : 6;
        int mtp_pos = pos - 1;

        while (n_out < gp.max_new && pos < eng->info.tmax) {
            double t_pass0 = now_sec();
            int rem = gp.max_new - n_out;
            int max_vd = eng->info.tmax - pos - 1;
            if (max_vd > 15) max_vd = 15;
            if (max_vd <= 0) {
                if (use_pld && eng->pld) tripi_pld_commit(eng->pld, &cur, 1);
                int32_t nt = -1;
                gen_rc = tripi_engine_step_ex(eng, cur, pos, eng->h_buf, &nt);
                if (gen_rc != 0) { snprintf(st.finish_reason, sizeof(st.finish_reason), "error"); break; }
                cur = nt;
                out[n_out++] = cur;
                pos++;
                st.passes++;
                record_pass(&ec, (now_sec() - t_pass0) * 1e3, 1.0);
                if (emit_token(&ec, eng->tok, cur)) {
                    snprintf(st.finish_reason, sizeof(st.finish_reason), ec.cancelled ? "cancelled" : "stop");
                }
                break;
            }

            int32_t d_toks[16];
            int kd = 0;
            int pld_src = 0;
            if (use_pld && eng->pld) {
                int p_lim = eff_k_pld;
                if (rem < p_lim) p_lim = rem;
                if (max_vd < p_lim) p_lim = max_vd;
                kd = tripi_pld_propose(eng->pld, cur, p_lim, d_toks, &pld_src);
                if (kd > 0) {
                    tripi_v2_moe_mtp_append_kv(&cur, h_cur, 1, mtp_pos);
                }
            }
            if (kd == 0) {
                kd = eff_k_mtp;
                if (rem < kd) kd = rem;
                if (max_vd < kd) kd = max_vd;
                int32_t dt = cur;
                memcpy(d_h, h_cur, (size_t)H * sizeof(float));
                for (int j = 0; j < kd; j++) {
                    int32_t pred;
                    if (eng->mtp_has_own_head) {
                        pred = tripi_v2_moe_mtp_step(&dt, d_h, 1, mtp_pos + j, 1, d_h);
                    } else {
                        (void)tripi_v2_moe_mtp_step(&dt, d_h, 1, mtp_pos + j, 0, d_h);
                        int top_n = (eng->info.vocab > 65536) ? 65536 : eng->info.vocab;
                        float v0 = -1e30f, v1 = -1e30f;
                        int32_t i0 = 0, i1 = 0;
                        tripi_v2_moe_head_slice(d_h, 0, top_n, &v0, &i0);
                        int tail_r0 = (eng->info.vocab - 512 > top_n) ? (eng->info.vocab - 512) : top_n;
                        if (tail_r0 < eng->info.vocab) {
                            tripi_v2_moe_head_slice(d_h, tail_r0, eng->info.vocab, &v1, &i1);
                            pred = (v0 >= v1) ? i0 : i1;
                        } else {
                            pred = i0;
                        }
                    }
                    d_toks[j] = pred;
                    dt = pred;
                }
            }

            int32_t toks[17], g_ids[17];
            toks[0] = cur;
            for (int j = 0; j < kd; j++) toks[1 + j] = d_toks[j];
            int m_ver = 1 + kd;
            st.drafted += kd;

            tripi_v2_moe_snapshot_state();
            gen_rc = engine_moe_verify_batch(eng, toks, m_ver, pos, g_ids, h_all);
            if (gen_rc != 0) { snprintf(st.finish_reason, sizeof(st.finish_reason), "error"); break; }

            int a = 1;
            while (a < m_ver && toks[a] == g_ids[a - 1]) a++;

            /* Compute exact committed prefix BEFORE mutating KV/GDN/MTP/PLD state (distinguish EOS from max_new!) */
            int a_commit = a;
            bool hit_eos = false;
            bool hit_max = false;
            for (int j = 1; j < a; j++) {
                if (tripi_tok_is_eos(eng->tok, toks[j])) {
                    a_commit = j + 1;
                    hit_eos = true;
                    break;
                }
                if (n_out + j >= gp.max_new) {
                    a_commit = j + 1;
                    hit_max = true;
                    break;
                }
            }

            tripi_v2_moe_commit_spec_state(toks, pos, a_commit, m_ver);
            if (a_commit > 1) {
                tripi_v2_moe_mtp_append_kv(toks + 1, h_all, a_commit - 1, mtp_pos + 1);
            }
            if (use_pld && eng->pld) tripi_pld_commit(eng->pld, toks, a_commit);

            int acc_now = a_commit - 1;
            st.accepted += acc_now;
            if (pld_src == 1)      st.pld_l1_accepted += acc_now;
            else if (pld_src == 2) st.pld_l2_accepted += acc_now;
            else                   st.mtp_accepted    += acc_now;
            st.passes++;

            int n_before = n_out;
            bool term = false;
            for (int j = 1; j < a_commit && n_out < gp.max_new; j++) {
                out[n_out++] = toks[j];
                if (emit_token(&ec, eng->tok, toks[j])) { term = true; break; }
            }
            if (!term && !hit_eos && !hit_max && n_out < gp.max_new) {
                int32_t bonus = g_ids[a_commit - 1];
                out[n_out++] = bonus;
                if (emit_token(&ec, eng->tok, bonus)) term = true;
                cur = bonus;
            } else {
                cur = toks[a_commit - 1];
                if (hit_eos) term = true;
            }
            record_pass(&ec, (now_sec() - t_pass0) * 1e3, (double)(n_out - n_before));
            memcpy(h_cur, h_all + (size_t)(a_commit - 1) * (size_t)H, (size_t)H * sizeof(float));
            pos += a_commit;
            mtp_pos += a_commit;
            if (term) {
                snprintf(st.finish_reason, sizeof(st.finish_reason), ec.cancelled ? "cancelled" : "stop");
                break;
            }
            if (yield_fn && ec.sdec->pending_len == 0 && n_out < gp.max_new && pos < eng->info.tmax &&
                yield_fn(yield_user)) {
                snprintf(st.finish_reason, sizeof(st.finish_reason), "yield");
                break;
            }
        }
    } else if (!stopped && use_eagle3 && e3_g_last) {
        /* Native C gpt-oss Eagle3 (+ optional PLD Hybrid) Speculative Decode */
        int H = eng->info.H;
        float *g_cur  = (float *)aligned64_alloc((size_t)H * sizeof(float));
        float *g_in   = (float *)aligned64_alloc((size_t)H * sizeof(float));
        float *h_next = (float *)aligned64_alloc((size_t)H * sizeof(float));
        float *f_ver  = (float *)aligned64_alloc(17u * 3u * (size_t)H * sizeof(float));
        float *g_ver  = (float *)aligned64_alloc(17u * (size_t)H * sizeof(float));
        float *feed_g = (float *)aligned64_alloc(17u * (size_t)H * sizeof(float));
        memcpy(g_cur, e3_g_last, (size_t)H * sizeof(float));
        int eff_k_e3  = (gp.eagle3_k > 0 && gp.eagle3_k <= 15) ? gp.eagle3_k : 4;
        int eff_k_pld = (gp.pld_k > 0 && gp.pld_k <= 15) ? gp.pld_k : 6;
        int e3_r1 = (gp.draft_vocab > 0 && gp.draft_vocab < eng->info.vocab) ? gp.draft_vocab : eng->info.vocab;

        while (n_out < gp.max_new && pos < eng->info.tmax) {
            double t_pass0 = now_sec();
            int rem = gp.max_new - n_out;
            int max_vd = eng->info.tmax - pos - 1;
            if (max_vd > 15) max_vd = 15;
            if (max_vd <= 0) {
                if (use_pld && eng->pld) tripi_pld_commit(eng->pld, &cur, 1);
                int32_t nt = -1;
                gen_rc = tripi_engine_step_ex(eng, cur, pos, eng->h_buf, &nt);
                if (gen_rc != 0) { snprintf(st.finish_reason, sizeof(st.finish_reason), "error"); break; }
                cur = nt;
                out[n_out++] = cur;
                pos++;
                st.passes++;
                record_pass(&ec, (now_sec() - t_pass0) * 1e3, 1.0);
                if (emit_token(&ec, eng->tok, cur)) {
                    snprintf(st.finish_reason, sizeof(st.finish_reason), ec.cancelled ? "cancelled" : "stop");
                }
                break;
            }

            int32_t d_toks[16];
            int kd = 0;
            int pld_src = 0;
            if (use_pld && eng->pld) {
                int p_lim = eff_k_pld;
                if (rem < p_lim) p_lim = rem;
                if (max_vd < p_lim) p_lim = max_vd;
                int n_p_got = tripi_pld_propose(eng->pld, cur, p_lim, d_toks, &pld_src);
                if (n_p_got >= 2) kd = n_p_got;
                else pld_src = 0;
            }
            if (kd == 0) {
                kd = eff_k_e3;
                if (rem < kd) kd = rem;
                if (max_vd < kd) kd = max_vd;
                int32_t dt = cur;
                memcpy(g_in, g_cur, (size_t)H * sizeof(float));
                for (int j = 0; j < kd; j++) {
                    int32_t pred = tripi_v2_eagle3_step(dt, pos - 1 + j, g_in, h_next, 0, e3_r1, NULL);
                    d_toks[j] = pred;
                    dt = pred;
                    memcpy(g_in, h_next, (size_t)H * sizeof(float));
                }
            }

            int32_t toks[17], g_ids[17];
            toks[0] = cur;
            for (int j = 0; j < kd; j++) toks[1 + j] = d_toks[j];
            int m_ver = 1 + kd;
            st.drafted += kd;

            tripi_v2_gptoss_verify_batch(toks, m_ver, pos, g_ids, NULL);
            int a = 1;
            while (a < m_ver && toks[a] == g_ids[a - 1]) a++;

            for (int r = 0; r < a; r++) {
                tripi_v2_gptoss_get_eagle3_feats(r, f_ver + (size_t)r * 3u * (size_t)H);
            }
            tripi_v2_eagle3_encode(f_ver, a, g_ver);
            memcpy(feed_g, g_cur, (size_t)H * sizeof(float));
            if (a > 1) memcpy(feed_g + H, g_ver, (size_t)(a - 1) * (size_t)H * sizeof(float));
            tripi_v2_eagle3_feed_batch(toks, feed_g, a, pos - 1);
            memcpy(g_cur, g_ver + (size_t)(a - 1) * (size_t)H, (size_t)H * sizeof(float));

            if (use_pld && eng->pld) tripi_pld_commit(eng->pld, toks, a);
            int acc_now = a - 1;
            st.accepted += acc_now;
            if (pld_src == 1)      st.pld_l1_accepted += acc_now;
            else if (pld_src == 2) st.pld_l2_accepted += acc_now;
            else                   st.mtp_accepted    += acc_now;
            st.passes++;

            int n_before = n_out;
            bool term = false;
            for (int j = 1; j < a && n_out < gp.max_new; j++) {
                out[n_out++] = toks[j];
                if (emit_token(&ec, eng->tok, toks[j])) { term = true; break; }
            }
            int32_t bonus = g_ids[a - 1];
            if (!term && n_out < gp.max_new) {
                out[n_out++] = bonus;
                if (emit_token(&ec, eng->tok, bonus)) term = true;
            }
            record_pass(&ec, (now_sec() - t_pass0) * 1e3, (double)(n_out - n_before));
            cur = bonus;
            pos += a;
            if (term) {
                snprintf(st.finish_reason, sizeof(st.finish_reason), ec.cancelled ? "cancelled" : "stop");
                break;
            }
        }
        free(g_cur); free(g_in); free(h_next); free(f_ver); free(g_ver); free(feed_g);
    } else if (!stopped && use_pld && eng->pld) {
        /* Pure-C Lossless Two-Level PLD with Committed-Token-Economics Adaptive k-Backoff */
        int base_k = (gp.pld_k > 0 && gp.pld_k <= 15) ? gp.pld_k : 6;
        int eff_k = base_k;
        int zero_streak = 0;
        int backoff_skip = 0;
        double ema_plain_ms = 0.0;
        double ema_spec_tok_ms = 0.0;
        while (n_out < gp.max_new && pos < eng->info.tmax) {
            double t_pass0 = now_sec();
            int rem = gp.max_new - n_out;
            int max_d = eng->info.tmax - pos - 1;
            if (max_d > eff_k) max_d = eff_k;
            if (max_d > rem - 1) max_d = rem - 1;
            int32_t d_toks[16];
            int pld_src = 0;
            int kd = 0;
            if (backoff_skip > 0) {
                backoff_skip--;
            } else if (max_d > 0) {
                kd = tripi_pld_propose(eng->pld, cur, max_d, d_toks, &pld_src);
            }
            if (kd <= 0) {
                double ts0 = now_sec();
                tripi_pld_commit(eng->pld, &cur, 1);
                int32_t nt = -1;
                gen_rc = tripi_engine_step_ex(eng, cur, pos, eng->h_buf, &nt);
                if (gen_rc != 0) { snprintf(st.finish_reason, sizeof(st.finish_reason), "error"); break; }
                double step_ms = (now_sec() - ts0) * 1e3;
                ema_plain_ms = (ema_plain_ms <= 0.0) ? step_ms : (0.8 * ema_plain_ms + 0.2 * step_ms);
                cur = nt;
                out[n_out++] = cur;
                pos++;
                st.passes++;
                record_pass(&ec, (now_sec() - t_pass0) * 1e3, 1.0);
                if (emit_token(&ec, eng->tok, cur)) {
                    snprintf(st.finish_reason, sizeof(st.finish_reason), ec.cancelled ? "cancelled" : "stop");
                    break;
                }
                if (yield_fn && ec.sdec->pending_len == 0 && n_out < gp.max_new && pos < eng->info.tmax &&
                    yield_fn(yield_user)) {
                    snprintf(st.finish_reason, sizeof(st.finish_reason), "yield");
                    break;
                }
                continue;
            }

            int32_t toks[17], g_ids[17];
            toks[0] = cur;
            for (int j = 0; j < kd; j++) toks[1 + j] = d_toks[j];
            int m_ver = 1 + kd;
            st.drafted += kd;

            double tv0 = now_sec();
            if (eng->info.family == TRIPI_FAMILY_QWEN4) {
                tripi_v2_q4_snapshot_state();
                tripi_v2_q4_verify_batch(toks, m_ver, pos, g_ids, NULL);
                gen_rc = engine_check_backend_err(eng);
            } else if (eng->info.family == TRIPI_FAMILY_MOE) {
                tripi_v2_moe_snapshot_state();
                gen_rc = engine_moe_verify_batch(eng, toks, m_ver, pos, g_ids, NULL);
            } else {
                tripi_v2_gptoss_verify_batch(toks, m_ver, pos, g_ids, NULL);
                gen_rc = engine_check_backend_err(eng);
            }
            if (gen_rc != 0) { snprintf(st.finish_reason, sizeof(st.finish_reason), "error"); break; }

            int a = 1;
            while (a < m_ver && toks[a] == g_ids[a - 1]) a++;

            /* Compute committed prefix BEFORE mutating recurrent/KV/PLD state (include stopping token j!) */
            int a_commit = a;
            bool hit_stop = false;
            for (int j = 1; j < a; j++) {
                if (n_out + j >= gp.max_new || tripi_tok_is_eos(eng->tok, toks[j])) {
                    a_commit = j + 1;
                    hit_stop = true;
                    break;
                }
            }

            if (eng->info.family == TRIPI_FAMILY_QWEN4) {
                tripi_v2_q4_commit_spec_state(toks, pos, a_commit, m_ver);
            } else if (eng->info.family == TRIPI_FAMILY_MOE) {
                tripi_v2_moe_commit_spec_state(toks, pos, a_commit, m_ver);
            }
            tripi_pld_commit(eng->pld, toks, a_commit);

            double pass_ms = (now_sec() - tv0) * 1e3;
            double tok_ms  = pass_ms / (double)a_commit;
            ema_spec_tok_ms = (ema_spec_tok_ms <= 0.0) ? tok_ms : (0.7 * ema_spec_tok_ms + 0.3 * tok_ms);

            /* Committed-token economics controller: back off k immediately if speculative pass loses */
            if (a_commit == 1) {
                zero_streak++;
                if (eff_k > 2) eff_k = (eff_k + 1) / 2;
                if (zero_streak >= 3 || (ema_plain_ms > 0.0 && ema_spec_tok_ms > 1.08 * ema_plain_ms)) {
                    backoff_skip = 12; /* Re-probe after 12 plain steps */
                    zero_streak = 0;
                }
            } else {
                zero_streak = 0;
                if (eff_k < base_k && (ema_plain_ms <= 0.0 || ema_spec_tok_ms < 0.95 * ema_plain_ms)) {
                    eff_k++;
                }
            }

            st.accepted += (a_commit - 1);
            if (pld_src == 1) st.pld_l1_accepted += (a_commit - 1);
            else if (pld_src == 2) st.pld_l2_accepted += (a_commit - 1);
            st.passes++;

            int n_before = n_out;
            bool term = false;
            for (int j = 1; j < a_commit && n_out < gp.max_new; j++) {
                out[n_out++] = toks[j];
                if (emit_token(&ec, eng->tok, toks[j])) { term = true; break; }
            }
            if (!term && !hit_stop && n_out < gp.max_new) {
                int32_t bonus = g_ids[a_commit - 1];
                out[n_out++] = bonus;
                if (emit_token(&ec, eng->tok, bonus)) term = true;
                cur = bonus;
            } else {
                cur = toks[a_commit - 1];
                if (hit_stop) term = true;
            }
            record_pass(&ec, (now_sec() - t_pass0) * 1e3, (double)(n_out - n_before));
            pos += a_commit;
            if (term) {
                snprintf(st.finish_reason, sizeof(st.finish_reason), ec.cancelled ? "cancelled" : "stop");
                break;
            }
            if (yield_fn && ec.sdec->pending_len == 0 && n_out < gp.max_new && pos < eng->info.tmax &&
                yield_fn(yield_user)) {
                snprintf(st.finish_reason, sizeof(st.finish_reason), "yield");
                break;
            }
        }
    } else if (!stopped && use_zaya_sf) {
        /* ZAYA1.5-8B-Diffusion production single_forward (M = verify[1..8] + shared 16-mask canvas = 17..24).
         * Exact lossless greedy parity with AR; runs on CPU or TNPU0001 NPU when chunk_m >= 24. */
        enum { ZAYA_CANVAS = 16, ZAYA_MAX_D = 7, ZAYA_MAX_M = 24 };
        int32_t mask_id = tripi_tok_mask_id(eng->tok);
        if (mask_id < 0) mask_id = 4;
        float *h_all = (float *)aligned64_alloc((size_t)ZAYA_MAX_M * (size_t)eng->info.H * sizeof(float));
        if (!h_all) {
            gen_rc = -1;
            snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
        }
        bool npu_sf_ok = false;
        if (gen_rc == 0 && (eng->npu_runner || engine_try_lazy_npu_init(eng)) &&
            eng->npu_runner && !tripi_npu_moe_is_quarantined(eng->npu_runner)) {
            TriPiNpuMoeInfo ni;
            tripi_npu_moe_info(eng->npu_runner, &ni);
            /* For low-expert top-1 MoEs (ZAYA1.5 16E top-1), M<=24 only activates ~12/24 rows on NPU
             * while streaming all split experts; keep TNPU0001 on pp512 prefill and CPU on M<=24 single_forward. */
            if (ni.chunk_m >= ZAYA_MAX_M && !(eng->info.NE <= 16 && eng->info.TOPK == 1)) {
                npu_sf_ok = true;
            }
        }
        int32_t d_toks[ZAYA_MAX_D];
        int n_have_d = 0;

        while (gen_rc == 0 && n_out < gp.max_new && pos < eng->info.tmax) {
            double t_pass0 = now_sec();
            int rem = gp.max_new - n_out;
            int room = eng->info.tmax - pos;
            /* Need room for verify + 16-row canvas inside tmax; fall back to M=1 tail if near tmax or rem <= 1 */
            if (rem <= 1 || room < ZAYA_MAX_M) {
                int32_t nt = -1;
                gen_rc = tripi_engine_step_ex(eng, cur, pos, eng->h_buf, &nt);
                if (gen_rc != 0) { snprintf(st.finish_reason, sizeof(st.finish_reason), "error"); break; }
                cur = nt;
                out[n_out++] = cur;
                pos++;
                st.passes++;
                record_pass(&ec, (now_sec() - t_pass0) * 1e3, 1.0);
                if (emit_token(&ec, eng->tok, cur)) {
                    snprintf(st.finish_reason, sizeof(st.finish_reason), ec.cancelled ? "cancelled" : "stop");
                    break;
                }
                continue;
            }

            int use_d = n_have_d;
            if (use_d > ZAYA_MAX_D) use_d = ZAYA_MAX_D;
            if (use_d > rem - 1)    use_d = rem - 1;
            int cs = 1 + use_d;
            int M  = cs + ZAYA_CANVAS;

            int32_t toks[ZAYA_MAX_M];
            int32_t pos_arr[ZAYA_MAX_M];
            uint8_t bm[ZAYA_MAX_M * ZAYA_MAX_M];
            memset(bm, 0, (size_t)M * (size_t)M);

            toks[0] = cur;
            pos_arr[0] = 0; /* Relative offsets from pos0 (v2_ss_rope_pos adds pos0) */
            for (int j = 0; j < use_d; j++) {
                toks[1 + j]    = d_toks[j];
                pos_arr[1 + j] = 1 + j;
            }
            for (int r = 0; r < ZAYA_CANVAS; r++) {
                toks[cs + r]    = mask_id;
                pos_arr[cs + r] = 1 + r;
            }
            for (int i = 0; i < cs; i++) {
                for (int j = 0; j <= i; j++) bm[i * M + j] = 1;
            }
            for (int i = cs; i < M; i++) {
                bm[i * M + 0] = 1; /* Anchor row 0 */
                for (int j = cs; j < M; j++) bm[i * M + j] = 1; /* Shared bidirectional canvas */
            }

            tripi_v2_moe_set_solospec_mask(2, M, bm, pos_arr, NULL);
            tripi_v2_moe_set_zaya_canvas(cs, ZAYA_CANVAS, 0);
            if (npu_sf_ok && !tripi_npu_moe_is_quarantined(eng->npu_runner)) {
                gen_rc = prefill_moe_hetero(eng, toks, NULL, M, pos, false, eng->h_buf, NULL);
            } else {
                (void)tripi_v2_moe_prefill(toks, M, pos, NULL, 0);
                gen_rc = engine_check_backend_err(eng);
            }
            tripi_v2_moe_set_zaya_canvas(0, 0, 0);
            tripi_v2_moe_set_solospec_mask(0, 0, NULL, NULL, NULL);
            if (gen_rc != 0) { snprintf(st.finish_reason, sizeof(st.finish_reason), "error"); break; }

            tripi_v2_moe_get_all_h_norm(M, h_all);
            int32_t g_ids[ZAYA_MAX_D + 1];
            run_moe_head_batch(eng, h_all, cs, g_ids);

            int a = 0;
            while (a < use_d && g_ids[a] == d_toks[a]) a++;
            int32_t t_new = g_ids[a];
            int n_commit = a + 1;
            tripi_v2_moe_zaya_commit_cca(n_commit);

            st.drafted  += use_d;
            st.accepted += a;
            st.passes++;

            int n_before = n_out;
            bool term = false;
            for (int j = 0; j < a && n_out < gp.max_new; j++) {
                out[n_out++] = d_toks[j];
                if (emit_token(&ec, eng->tok, d_toks[j])) { term = true; break; }
            }
            if (!term && n_out < gp.max_new) {
                out[n_out++] = t_new;
                if (emit_token(&ec, eng->tok, t_new)) term = true;
            }
            pos += n_commit;
            cur  = t_new;
            if (!term && n_out < gp.max_new) {
                int next_d = ZAYA_MAX_D;
                int rem_after = gp.max_new - n_out;
                if (next_d > rem_after - 1) next_d = rem_after - 1;
                if (next_d > 0) {
                    const float *h_canv = h_all + (size_t)(cs + a + 1) * (size_t)eng->info.H;
                    tripi_zaya_heads_draft(eng->zaya_heads, h_canv, next_d, t_new,
                                           0.0f, 0.6f, &rng, d_toks, NULL, NULL, NULL);
                    n_have_d = next_d;
                } else {
                    n_have_d = 0;
                }
            }
            record_pass(&ec, (now_sec() - t_pass0) * 1e3, (double)(n_out - n_before));
            if (term) {
                snprintf(st.finish_reason, sizeof(st.finish_reason), ec.cancelled ? "cancelled" : "stop");
                break;
            }
            if (yield_fn && ec.sdec->pending_len == 0 && n_out < gp.max_new && pos < eng->info.tmax &&
                yield_fn(yield_user)) {
                snprintf(st.finish_reason, sizeof(st.finish_reason), "yield");
                break;
            }
        }
        free(h_all);
    } else if (!stopped) {
        /* Standard M=1 autoregressive loop: skip redundant argmax head when stochastic sampling */
        TriPiCanonSampler cs_dec;
        tripi_canonicalize_sampler(&gp, eng->info.vocab, &cs_dec);
        bool g4_fused_tk = (eng->info.family == TRIPI_FAMILY_GEMMA4 && !greedy &&
                            cs_dec.top_k >= 1 && cs_dec.top_k <= 256 &&
                            tripi_gemma4_has_fused_topk(eng->gemma4_runner));
        while (n_out < gp.max_new && pos < eng->info.tmax) {
            double t_pass0 = now_sec();
            int32_t nt = -1;
            if (greedy) {
                gen_rc = tripi_engine_step_ex(eng, cur, pos, eng->h_buf, &nt);
                if (gen_rc != 0) { snprintf(st.finish_reason, sizeof(st.finish_reason), "error"); break; }
                cur = sample_from_h(eng, eng->h_buf, nt, &gp, &rng, out, n_out);
            } else if (g4_fused_tk) {
                int32_t tk_ids[256];
                float   tk_vals[256];
                TriPiG4Topk tk = { cs_dec.top_k, cs_dec.repeat_penalty, out, n_out, tk_ids, tk_vals, 0 };
                gen_rc = tripi_gemma4_step_topk(eng->gemma4_runner, cur, &tk);
                eng->gemma4_logits_ready = false;
                if (gen_rc != 0) { snprintf(st.finish_reason, sizeof(st.finish_reason), "error"); break; }
                cur = tripi_engine_sample_topk(tk.out_ids, tk.out_vals, tk.n_out, eng->info.vocab, &gp, &rng);
            } else {
                gen_rc = tripi_engine_body_step_ex(eng, cur, pos, eng->h_buf);
                if (gen_rc != 0) { snprintf(st.finish_reason, sizeof(st.finish_reason), "error"); break; }
                cur = sample_from_h(eng, eng->h_buf, nt, &gp, &rng, out, n_out);
            }
            out[n_out++] = cur;
            pos++;
            st.passes++;
            record_pass(&ec, (now_sec() - t_pass0) * 1e3, 1.0);
            if (emit_token(&ec, eng->tok, cur)) {
                snprintf(st.finish_reason, sizeof(st.finish_reason), ec.cancelled ? "cancelled" : "stop");
                break;
            }
            if (yield_fn && ec.sdec->pending_len == 0 && n_out < gp.max_new && pos < eng->info.tmax &&
                yield_fn(yield_user)) {
                snprintf(st.finish_reason, sizeof(st.finish_reason), "yield");
                break;
            }
        }
    }

    if (pld_pinned) tripi_pld_end_request(eng->pld);
    free(e3_g_last);
    if (ec.stop_err && gen_rc == 0) {
        gen_rc = -1;
        snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
    }
    if (gen_rc == 0) gen_rc = engine_check_backend_err(eng);
    if (ec.owns_stop_matcher) tripi_stop_match_free(ec.stop_matcher);
    /* Flush trailing UTF-8 bytes (skip when yielding mid-stream into batch slot) */
    char tail_buf[64];
    size_t fl = (strcmp(st.finish_reason, "yield") == 0) ? 0u : tripi_sdec_finish(ec.sdec, tail_buf, sizeof(tail_buf));
    if (fl > 0 && cb && !ec.cancelled && gen_rc == 0) cb(-1, tail_buf, fl, cb_user);

    st.decode_s         = now_sec() - t_dec0;
    st.generated_tokens = n_out;
    int n_dec = (n_out > 1) ? (n_out - 1) : 0;
    st.pp_tps        = (st.prefill_s > 1e-9) ? ((double)n_prompt / st.prefill_s) : 0.0;
    st.decode_tps    = (st.decode_s  > 1e-9) ? ((double)n_dec    / st.decode_s)  : 0.0;
    st.toks_per_pass = (st.passes > 0) ? ((double)n_dec / (double)st.passes) : 0.0;

    st.npu_fallback_layers      = eng->run_npu_fallbacks;
    st.gpu_head_dispatches      = eng->run_gpu_head_dispatches;
    st.npu_exposed_wait_s       = eng->run_npu_exposed_wait_s;
    {
        double pass_b = eng->est_active_bytes_per_tok;
        if (use_drafter) pass_b += eng->drafter_bytes_per_pass;
        st.logical_bytes_per_pass = pass_b;
        st.logical_bytes_per_tok  = (st.toks_per_pass > 1e-9)
                                  ? (pass_b / st.toks_per_pass) : pass_b;
        st.est_active_bytes_per_tok = st.logical_bytes_per_tok;
    }
    if (eng->npu_runner) {
        TriPiNpuMoeStats npu_st1;
        tripi_npu_moe_stats(eng->npu_runner, &npu_st1);
        st.npu_jobs_submitted = npu_st1.jobs_submitted - npu_st0.jobs_submitted;
        st.npu_jobs_completed = npu_st1.jobs_completed - npu_st0.jobs_completed;
        st.npu_exec_s         = npu_st1.total_exec_s   - npu_st0.total_exec_s;
        st.npu_map_s          = npu_st1.total_map_s    - npu_st0.total_map_s;
        st.npu_wbuf_bytes     = npu_st1.wbuf_physical_bytes;
        st.npu_dma_bytes      = npu_st1.dma_physical_bytes;
    } else if (eng->dense27b_runner) {
        TriPiDense27BStats d27_st1;
        tripi_dense27b_stats(eng->dense27b_runner, &d27_st1);
        st.npu_jobs_submitted = d27_st1.npu_jobs_submitted - d27_st0.npu_jobs_submitted;
        st.npu_jobs_completed = d27_st1.npu_jobs_completed - d27_st0.npu_jobs_completed;
        st.npu_exec_s         = d27_st1.npu_exec_s         - d27_st0.npu_exec_s;
        st.npu_exposed_wait_s = d27_st1.exposed_npu_wait_s - d27_st0.exposed_npu_wait_s;
        st.npu_wbuf_bytes     = eng->npu_needed_wbuf_bytes;
        st.npu_dma_bytes      = eng->npu_needed_dma_bytes;
    } else if (eng->gemma4_runner) {
        TriPiGemma4Stats g4_st1;
        tripi_gemma4_stats(eng->gemma4_runner, &g4_st1);
        st.npu_jobs_submitted  = g4_st1.npu_jobs_submitted  - g4_st0.npu_jobs_submitted;
        st.npu_jobs_completed  = g4_st1.npu_jobs_completed  - g4_st0.npu_jobs_completed;
        st.npu_exec_s          = g4_st1.npu_exec_s          - g4_st0.npu_exec_s;
        st.gpu_head_dispatches = g4_st1.gpu_head_dispatches - g4_st0.gpu_head_dispatches;
        st.npu_wbuf_bytes      = eng->gemma4_wbuf_bytes;
    }
    if (ec.itl_ms && ec.itl_cnt > 0) {
        qsort(ec.itl_ms, (size_t)ec.itl_cnt, sizeof(double), cmp_double_asc);
        int i50 = (int)((ec.itl_cnt - 1) * 0.50);
        int i95 = (int)((ec.itl_cnt - 1) * 0.95);
        int i99 = (int)((ec.itl_cnt - 1) * 0.99);
        st.itl_p50_ms = ec.itl_ms[i50];
        st.itl_p95_ms = ec.itl_ms[i95];
        st.itl_p99_ms = ec.itl_ms[i99];
    }
    if (ec.pass_ms && ec.pass_cnt > 0) {
        double psum = 0.0;
        for (int i = 0; i < ec.pass_cnt; i++) psum += ec.pass_ms[i];
        st.pass_mean_ms = psum / (double)ec.pass_cnt;
        qsort(ec.pass_ms, (size_t)ec.pass_cnt, sizeof(double), cmp_double_asc);
        qsort(ec.pass_toks, (size_t)ec.pass_cnt, sizeof(double), cmp_double_asc);
        int i50 = (int)((ec.pass_cnt - 1) * 0.50);
        int i95 = (int)((ec.pass_cnt - 1) * 0.95);
        int i99 = (int)((ec.pass_cnt - 1) * 0.99);
        st.pass_p50_ms   = ec.pass_ms[i50];
        st.pass_p95_ms   = ec.pass_ms[i95];
        st.pass_p99_ms   = ec.pass_ms[i99];
        st.pass_toks_p50 = ec.pass_toks[i50];
    }

    if (io_rng_state) *io_rng_state = rng;
    if (out_stats) *out_stats = st;
    if (gen_rc != 0) {
        return gen_rc;
    }
    if (out_ids_opt) {
        int32_t *copy = (int32_t *)malloc((size_t)(n_out > 0 ? n_out : 1) * sizeof(int32_t));
        if (!copy) return -1;
        if (n_out > 0) memcpy(copy, out, (size_t)n_out * sizeof(int32_t));
        *out_ids_opt = copy;
        if (out_n_ids_opt) *out_n_ids_opt = n_out;
    }
    return 0;
}

int tripi_engine_generate_embeds_ex(
    TriPiEngine *eng,
    const int32_t *prompt_ids,
    const float *prompt_embeds_opt,
    int n_prompt,
    const TriPiGenParams *params,
    TriPiTokenCallback cb,
    void *cb_user,
    TriPiYieldCheck yield_fn,
    void *yield_user,
    uint64_t *io_rng_state,
    int32_t **out_ids_opt,
    int *out_n_ids_opt,
    TriPiGenStats *out_stats
) {
    return tripi_engine_generate_embeds_handoff(eng, prompt_ids, prompt_embeds_opt, n_prompt, params,
                                                cb, cb_user, yield_fn, yield_user, io_rng_state, NULL,
                                                out_ids_opt, out_n_ids_opt, out_stats);
}

int tripi_engine_generate_embeds(
    TriPiEngine *eng,
    const int32_t *prompt_ids,
    const float *prompt_embeds_opt,
    int n_prompt,
    const TriPiGenParams *params,
    TriPiTokenCallback cb,
    void *cb_user,
    int32_t **out_ids_opt,
    int *out_n_ids_opt,
    TriPiGenStats *out_stats
) {
    return tripi_engine_generate_embeds_ex(eng, prompt_ids, prompt_embeds_opt, n_prompt, params,
                                           cb, cb_user, NULL, NULL, NULL,
                                           out_ids_opt, out_n_ids_opt, out_stats);
}

int tripi_engine_generate_ids(
    TriPiEngine *eng,
    const int32_t *prompt_ids,
    int n_prompt,
    const TriPiGenParams *params,
    TriPiTokenCallback cb,
    void *cb_user,
    int32_t **out_ids_opt,
    int *out_n_ids_opt,
    TriPiGenStats *out_stats
) {
    return tripi_engine_generate_embeds(eng, prompt_ids, NULL, n_prompt, params,
                                        cb, cb_user, out_ids_opt, out_n_ids_opt, out_stats);
}
