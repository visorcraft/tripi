/*
 * tripi_gemma4.c - Pure-C 4-Complex Heterogeneous Gemma-4 Engine (E2B / E4B)
 * (Zhouyi V3 NPU TNPU0003/TNPU0004 + 7x Cortex-A720 + Mali-G720 GPU + Bounded-KV + DFlash/DSpark).
 */
#define _GNU_SOURCE

#include "tripi_anon_kv.h"
#include "tripi_backend_bind.h"
#include "tripi_executor.h"
#include "tripi_gemma4.h"
#include "tripi_math_neon.h"
#include "tripi_spec_prefill.h"
#include "tripi_cix.h"
#include "tripi_json.h"
#include "tripi_mkkv.h"
#include "tripi_mkkv_cache.h"
#include "tripi_paths.h"
#include "tripi_v4.h"
#include "tripi_v4_families.h"

#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define G4_MAX_NL        64
#define G4_MAX_KV_LAYERS TRIPI_NPU_G4_MAX_KV_LAYERS
#define G4_MAX_WEIGHTS   (G4_MAX_NL * 6 + 1) /* up to 64*6 layer linears + 1 fple */
#define G4_EPS           1e-6f
#define G4_MAX_GRAPHS    64
#define G4_REBASE_DEF    36864

typedef int  (*g4_init_pool_fn)(int, const int *);
typedef void (*g4_shutdown_fn)(void);
typedef void (*g4_cache_fn)(void *, size_t);
typedef void (*g4_stage_q8_fn)(float *, const uint8_t *, const int32_t *, int, int, int, float);
typedef void (*g4_gather_aux_fn)(float *, const uintptr_t *, int, int, const int32_t *, int);
typedef void (*g4_rebase_f16_fn)(uintptr_t, uintptr_t, int, int, int, int, int, int, const float *, const float *);
typedef int  (*g4_chain_arm_fn)(const TriPiChainStep *, int, volatile int32_t *, volatile int32_t *, int);
typedef void (*g4_chain_cancel_fn)(void);
typedef int  (*g4_chain_wait_fn)(TriPiChainStats *);
typedef int  (*g4_gpu_chain_init_fn)(const char *, size_t, size_t, int, int);
typedef int  (*g4_gpu_chain_add_fn)(const uint8_t *, int, int, int);
typedef int  (*g4_head_init_pre_fn)(const char *, int, int, int, uint32_t, uint32_t,
                                    const void *, const void *, const void *,
                                    uint32_t, uint32_t, const uint8_t *, const int8_t *, const uint16_t *,
                                    const TriPiHeadSplit[13]);
typedef int  (*g4_head_init_fmt_fn)(const char *, int, uint32_t, uint32_t, const int8_t *, const uint16_t *,
                                    uint32_t, uint32_t, const int8_t *, const uint16_t *,
                                    const TriPiHeadSplit[13], int);
typedef int  (*g4_head_init_q4_3way_fn)(const char *, int, uint32_t, uint32_t, const int8_t *, const uint16_t *,
                                        uint32_t, uint32_t, const int8_t *, const uint16_t *,
                                        const float *, const float *, int, const TriPiHeadSplit[13]);
typedef void (*g4_head_launch_fn)(const float *, const float *, float, int);
typedef void (*g4_head_wait_fn)(int, float *, int32_t *, float *, int32_t *, double *, double *);
typedef void (*g4_pack_q8_fn)(const int8_t *, const uint16_t *, int, int, uint8_t *);
typedef void (*g4_q8_fp32_logits_fn)(const uint8_t *, const float *, int, int, float *);
typedef int  (*g4_q8_fp32_topk_fn)(const uint8_t *, const float *, int, int, int, float,
                                   const int32_t *, int, int32_t *, float *);

typedef struct {
    const uint8_t *ptr;
    uint64_t       nbytes;
    int32_t        min_n0;
    int32_t        N_tot;
    int32_t        K;
    int32_t        fmt;        /* 0=Q8_i8mm4, 1=Q4_g128, 2=Q4_g32, 3=Q2_tern */
    int32_t        gpu_slot;   /* -1 if unused */
    int32_t        gpu_base_n0;
    int32_t        gpu_max_N;
    bool           owned;      /* true if allocated via cold fallback */
} G4WeightSlot;

typedef struct {
    int32_t         kind;
    int32_t         real_m;
    TriPiChainStep *steps;
    int32_t         n_steps;
} G4CompiledChain;

/* W4: Per-slot host-backed KV mirror for exact multi-slot Gemma-4 batching (lazy anon mmap). */
typedef struct {
    bool     allocated;
    int32_t  phys_pos;
    int32_t  phys_offset;
    int32_t  n_rebases;
    int32_t  kv_min_pos[G4_MAX_KV_LAYERS];
    bool     mkkv_active;
    uint8_t *kv_blob;          /* contiguous lazy anon mmap mirror of all own_lim K+V rings */
    size_t   kv_blob_bytes;
    size_t   kv_blob_map_bytes;
    bool     kv_blob_synced;   /* true when kv_blob mirrors active KV rows at saved state */
    uint64_t prefix_tag;       /* non-zero shared-prefix lineage tag minted by slot_copy */
    int32_t  prefix_lo[G4_MAX_KV_LAYERS];
    int32_t  prefix_hi[G4_MAX_KV_LAYERS];
} G4SlotState;

struct TriPiGemma4Runner {
    TriPiNpuGemma4  *npu;
    TriPiNpuG4Info   npu_info;
    TriPiGemma4Info  info;
    TriPiGemma4Stats stats;

    /* Runtime model geometry (populated from TNPU0003/TNPU0004 header) */
    int32_t          nl;
    int32_t          H;
    int32_t          PLE;
    int32_t          nh;
    int32_t          nkv;
    int32_t          ff;
    int32_t          ff_double_wide;
    int32_t          own_lim;
    int32_t          swa_stride;
    int32_t          kv_src_swa;
    int32_t          kv_src_glob;
    int32_t          vsame_glob;
    int32_t          w_swa;
    int32_t          hd_swa;
    int32_t          hd_glob;
    int32_t          n_weights;
    float            final_logit_softcap;
    uint8_t          is_swa[G4_MAX_NL];

    /* Borrowed GGUF embedding & norm pointers */
    const uint8_t   *emb_ptr;
    int32_t          emb_type;
    const uint8_t   *ple_tok_ptr;
    int32_t          ple_tok_type;
    int32_t          ple_tok_cols;
    float           *out_norm;

    /* libtripi_cix.so dynamic symbols (RTLD_NODELETE) */
    void                *cix_dl;
    g4_init_pool_fn      fn_init_pool;
    g4_shutdown_fn       fn_shutdown;
    g4_cache_fn          fn_clean;
    g4_cache_fn          fn_inval;
    g4_stage_q8_fn       fn_stage_q8;
    g4_gather_aux_fn     fn_gather_aux;
    g4_rebase_f16_fn     fn_rebase_f16;
    g4_chain_arm_fn      fn_chain_arm;
    g4_chain_cancel_fn   fn_chain_cancel;
    g4_chain_wait_fn     fn_chain_wait;
    g4_gpu_chain_init_fn fn_gpu_chain_init;
    g4_gpu_chain_add_fn  fn_gpu_chain_add;
    g4_head_init_pre_fn  fn_head_init_pre;
    g4_head_init_fmt_fn  fn_head_init_fmt;
    g4_head_init_q4_3way_fn fn_head_init_q4_3way;
    g4_head_launch_fn    fn_head_launch;
    g4_head_wait_fn      fn_head_wait;
    g4_pack_q8_fn        fn_pack_i8mm4;
    g4_pack_q8_fn        fn_pack_q4_g128_gsq;
    g4_q8_fp32_logits_fn fn_q8_0_fp32_logits;
    g4_q8_fp32_topk_fn   fn_q8_0_fp32_topk;
    g4_q8_fp32_logits_fn fn_q4_k_fp32_logits;
    g4_q8_fp32_topk_fn   fn_q4_k_fp32_topk;
    g4_q8_fp32_logits_fn fn_q6_k_fp32_logits;
    g4_q8_fp32_topk_fn   fn_q6_k_fp32_topk;

    /* Zero-copy mmap'd tripi_packed chain & head bundles */
    uint8_t         *chain_mm;
    size_t           chain_mm_sz;
    uint8_t         *head_mm;
    size_t           head_mm_sz;
    G4WeightSlot     weights[G4_MAX_WEIGHTS];

    /* Pre-resolved per-(kind, real_m) chain step tables (zero warm allocs) */
    G4CompiledChain  chains[G4_MAX_GRAPHS];
    int32_t          n_chains;

    /* Per-M head split metadata (M=1..12) */
    TriPiHeadSplit   head_splits[13];
    int32_t          head_n_npu[13];
    bool             head_cix_active;

    /* Bounded-KV & sequence state */
    int32_t          phys_pos;
    int32_t          phys_offset;
    int32_t          rebase_limit;
    int32_t          n_rebases;
    int32_t          kv_min_pos[G4_MAX_KV_LAYERS];
    bool             mkkv_active;
    int32_t          mkkv_rope_shift;
    int32_t          mkkv_doc_bias_len;
    bool             quarantined;
    int32_t          last_error;

    /* Pre-allocated scratch (zero warm-path mallocs) */
    uint16_t        *rebase_tmp_k;  /* [local_kv_ring * nkv * hd_swa] fp16 for local SWA ring relocation */
    uint16_t        *rebase_tmp_v;
    float           *head_h_norm;   /* [12 * H] f32 for exact CPU full-logits sampling */
    int32_t          avail_geoms[16];
    int32_t          n_avail_geoms;

    /* W4: Multi-slot KV pool (lazy per-slot allocation, zero extra RAM at B=1) */
    G4SlotState      slots[TRIPI_G4_MAX_SLOTS];
    int32_t          active_slot;    /* currently loaded slot in NPU DDR, or -1 */
    int32_t          last_h_row_idx; /* row index in va_h_out holding the most recent token's hidden state */

    /* Incremental dirty-row KV save, exact shared-prefix skipping, and lazy B>1 batch buffers */
    int32_t          active_synced_pos;
    bool             active_kv_dirty_full;
    uint64_t         next_prefix_tag;
    uint64_t         live_prefix_tag[G4_MAX_KV_LAYERS];
    int32_t          live_prefix_lo[G4_MAX_KV_LAYERS];
    int32_t          live_prefix_hi[G4_MAX_KV_LAYERS];
    TriPiExecutor   *kv_exec;
    bool             kv_exec_inited;
    int32_t          kv_threads_cfg;
    bool             batch_head_enabled;
    bool             batch_ple_enabled;
    float           *batch_h_buf;
    int32_t          batch_h_cap;
    float           *batch_x_buf;
    int32_t          batch_x_cap;
    float           *batch_ple_buf;
    int32_t          batch_ple_cap;

    /* T1: Optional borrowed speculative-prefill phase profiler (NULL = zero overhead) */
    TriPiSpecPrefillProfile *spec_profile;

    /* Optional invalidation callback invoked when live KV is exported via capture_mkkv_v2. */
    void                   (*mkkv_export_hook)(void *ctx);
    void                    *mkkv_export_hook_ctx;
};

static double mono_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static void *aligned64_alloc(size_t sz) {
    if (sz == 0) sz = 64;
    size_t a = (sz + 63u) & ~63u;
    void *p = NULL;
    if (posix_memalign(&p, 64, a) != 0) return NULL;
    memset(p, 0, a);
    return p;
}

static float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            e = 1;
            while ((m & 0x0400u) == 0) { m <<= 1; e--; }
            m &= 0x03FFu;
            u = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* Fallback Q8_0 row staging if libtripi_cix is not loaded (standalone NPU-only mode) */
static void stage_q8_rows_fallback(float *dst, const uint8_t *base, const int32_t *toks,
                                   int m, int k_full, int k_use, float scale) {
    const size_t row_bytes = (size_t)(k_full / 32) * 34u;
    const int nb_use = k_use / 32;
    for (int r = 0; r < m; r++) {
        int32_t tid = toks[r];
        if (tid < 0) tid = 0;
        const uint8_t *row = base + (size_t)tid * row_bytes;
        float *out = dst + (size_t)r * (size_t)k_use;
        for (int b = 0; b < nb_use; b++) {
            const uint8_t *blk = row + (size_t)b * 34u;
            uint16_t sh = 0;
            memcpy(&sh, blk, 2);
            float sc = fp16_to_f32(sh) * scale;
            const int8_t *qs = (const int8_t *)(blk + 2);
            float *ob = out + (size_t)b * 32u;
            for (int j = 0; j < 32; j++) ob[j] = (float)qs[j] * sc;
        }
    }
}

static size_t packed_quad_stride_bytes(int fmt, int K) {
    if (fmt == 3) return (size_t)(K / 256) * 272u; /* Q2_tern */
    if (fmt == 2) return (size_t)(K / 64)  * 160u; /* Q4_g32 affine */
    if (fmt == 1) return (size_t)(K / 256) * 528u; /* Q4_g128 */
    return (size_t)(K / 64) * 272u;                /* Q8_i8mm4 */
}

static void weight_slot_name(const TriPiGemma4Runner *r, int widx, char *out, size_t cap) {
    if (widx == r->nl * 6) {
        snprintf(out, cap, "fple");
        return;
    }
    int l = widx / 6;
    int k = widx % 6;
    static const char *kn_own[6] = { "qkv", "o", "gu", "dn", "pg", "pp" };
    static const char *kn_sh[6]  = { "q",   "o", "gu", "dn", "pg", "pp" };
    snprintf(out, cap, "L%d_%s", l, (l < r->own_lim) ? kn_own[k] : kn_sh[k]);
}

/* Scan <cache_dir>/tripi_packed/ for the newest matching <prefix>_*.json + .bin bundle */
static int find_newest_packed_bundle(const char *cache_dir, const char *prefix,
                                     char *out_json, size_t jcap,
                                     char *out_bin, size_t bcap,
                                     int (*validator)(const TriPiJson *j, size_t bin_sz, void *ctx),
                                     void *ctx) {
    char pdir[1024];
    snprintf(pdir, sizeof(pdir), "%s/tripi_packed", cache_dir);
    DIR *dp = opendir(pdir);
    if (!dp) return -1;

    size_t plen = strlen(prefix);
    time_t best_mt = 0;
    char best_j[1024] = {0};
    char best_b[1024] = {0};
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        const char *nm = de->d_name;
        size_t nl = strlen(nm);
        if (nl <= plen + 6u || strncmp(nm, prefix, plen) != 0 || nm[plen] != '_') continue;
        if (strcmp(nm + nl - 5u, ".json") != 0) continue;

        char jp[1024], bp[1024];
        size_t pdl = strlen(pdir);
        if (pdl + 1u + nl + 1u > sizeof(jp)) continue;
        memcpy(jp, pdir, pdl);
        jp[pdl] = '/';
        memcpy(jp + pdl + 1u, nm, nl + 1u);
        memcpy(bp, pdir, pdl);
        bp[pdl] = '/';
        memcpy(bp + pdl + 1u, nm, nl - 5u);
        memcpy(bp + pdl + 1u + (nl - 5u), ".bin", 5u);
        struct stat stj, stb;
        if (stat(jp, &stj) != 0 || stat(bp, &stb) != 0 || stb.st_size <= 0) continue;
        if (best_j[0] && stj.st_mtime < best_mt) continue;

        TriPiJson *j = tripi_json_parse_file(jp);
        if (!j) continue;
        int ok = validator ? validator(j, (size_t)stb.st_size, ctx) : 1;
        tripi_json_free(j);
        if (ok) {
            best_mt = stj.st_mtime;
            snprintf(best_j, sizeof(best_j), "%s", jp);
            snprintf(best_b, sizeof(best_b), "%s", bp);
        }
    }
    closedir(dp);
    if (!best_j[0]) return -1;
    snprintf(out_json, jcap, "%s", best_j);
    snprintf(out_bin,  bcap, "%s", best_b);
    return 0;
}

typedef struct {
    const TriPiGemma4Runner *r;
    const int32_t           *min_n0;
    const int32_t           *n_tot;
    const int32_t           *K;
    const int32_t           *fmt;
} ChainValCtx;

static int validate_chain_manifest(const TriPiJson *j, size_t bin_sz, void *p) {
    const ChainValCtx *c = (const ChainValCtx *)p;
    int64_t tot_b = tripi_json_get_i64(j, "total_bytes", 0);
    if (tot_b <= 0 || (uint64_t)tot_b > (uint64_t)bin_sz) return 0;
    const TriPiJson *tensors = tripi_json_get(j, "tensors");
    if (!tensors) return 0;
    for (int w = 0; w < c->r->n_weights; w++) {
        if (c->n_tot[w] <= 0) continue;
        char name[32];
        weight_slot_name(c->r, w, name, sizeof(name));
        const TriPiJson *t = tripi_json_get(tensors, name);
        if (!t) {
            /* Some lossless chain bundles omit the small optional fple slot (packed on CPU in <15ms) */
            if (w == c->r->nl * 6) continue;
            return 0;
        }
        int64_t off = tripi_json_get_i64(t, "offset", -1);
        int64_t nb  = tripi_json_get_i64(t, "nbytes", -1);
        int32_t rows = c->n_tot[w] - c->min_n0[w];
        if (rows < 0 || (rows & 3) != 0) return 0;
        size_t need = (size_t)(rows / 4) * packed_quad_stride_bytes(c->fmt[w], c->K[w]);
        if (off < 0 || nb < 0 || (size_t)nb < need || (uint64_t)off + (uint64_t)nb > (uint64_t)bin_sz) {
            return 0;
        }
    }
    return 1;
}

typedef struct {
    int32_t cpu_fmt;
    int32_t gpu_buf_N;
    int32_t cpu_buf_N;
    int32_t K;
} HeadValCtx;

static int validate_head_manifest(const TriPiJson *j, size_t bin_sz, void *p) {
    const HeadValCtx *c = (const HeadValCtx *)p;
    int64_t tot_b = tripi_json_get_i64(j, "total_bytes", 0);
    if (tot_b <= 0 || (uint64_t)tot_b > (uint64_t)bin_sz) return 0;
    const TriPiJson *tensors = tripi_json_get(j, "tensors");
    if (!tensors) return 0;
    const TriPiJson *cw = tripi_json_get(tensors, "cpu_w4");
    if (!cw) return 0;
    int64_t cw_off = tripi_json_get_i64(cw, "offset", -1);
    int64_t cw_nb  = tripi_json_get_i64(cw, "nbytes", -1);
    size_t want_cpu = (size_t)(c->cpu_buf_N / 4) * packed_quad_stride_bytes(c->cpu_fmt, c->K);
    if (cw_off < 0 || (size_t)cw_nb != want_cpu || (uint64_t)cw_off + (uint64_t)cw_nb > (uint64_t)bin_sz) return 0;
    if (c->gpu_buf_N > 0) {
        const TriPiJson *gp = tripi_json_get(tensors, "gpu_p0");
        if (!gp) return 0;
        int64_t g_off = tripi_json_get_i64(gp, "offset", -1);
        int64_t g_nb  = tripi_json_get_i64(gp, "nbytes", -1);
        size_t want_gpu = (size_t)(c->gpu_buf_N / 4) * packed_quad_stride_bytes(1, c->K);
        if (g_off < 0 || (size_t)g_nb != want_gpu || (uint64_t)g_off + (uint64_t)g_nb > (uint64_t)bin_sz) return 0;
    }
    if (c->cpu_fmt == 0) {
        const TriPiJson *fq = tripi_json_get(tensors, "cpu_wq_flat");
        const TriPiJson *fs = tripi_json_get(tensors, "cpu_ws");
        if (fq && fs) {
            int64_t fq_off = tripi_json_get_i64(fq, "offset", -1), fq_nb = tripi_json_get_i64(fq, "nbytes", -1);
            int64_t fs_off = tripi_json_get_i64(fs, "offset", -1), fs_nb = tripi_json_get_i64(fs, "nbytes", -1);
            if (fq_off < 0 || fs_off < 0 ||
                (size_t)fq_nb != (size_t)c->cpu_buf_N * (size_t)c->K ||
                (size_t)fs_nb != (size_t)c->cpu_buf_N * (size_t)(c->K / 32) * 2u ||
                (uint64_t)fq_off + (uint64_t)fq_nb > (uint64_t)bin_sz ||
                (uint64_t)fs_off + (uint64_t)fs_nb > (uint64_t)bin_sz) return 0;
        }
    }
    return 1;
}

static uint8_t *mmap_readonly_file(const char *path, size_t *out_sz) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return NULL; }
    void *mm = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mm == MAP_FAILED) return NULL;
    *out_sz = (size_t)st.st_size;
    return (uint8_t *)mm;
}

/* Cold Pure-C dequant GGUF rows [r0..r0+n_rows) -> separate int8 wq + fp16 ws arrays */
static int extract_gguf_q8_slice(const TriPiGgufTensor *t, int r0, int n_rows, int K,
                                 int8_t *out_wq, uint16_t *out_ws) {
    if (!t || !t->ptr || r0 < 0 || n_rows <= 0 || K <= 0) return -1;
    uint32_t eff = tripi_gguf_tensor_eff_ndims(t);
    if (eff == 0u || eff > 2u || t->dims[0] != (uint64_t)K ||
        (uint64_t)r0 + (uint64_t)n_rows > tripi_gguf_tensor_dim(t, 1u)) return -1;
    if (!tripi_v4_row_type_supported(t->ggml_type, K)) return -1;
    uint32_t bs = 0, tb = 0;
    if (tripi_ggml_type_info(t->ggml_type, NULL, &bs, &tb) != 0 || bs == 0 || (uint32_t)K % bs != 0) return -1;
    uint64_t need_bytes = ((uint64_t)r0 + (uint64_t)n_rows) * ((uint64_t)K / (uint64_t)bs) * (uint64_t)tb;
    if (t->nbytes < need_bytes) return -1;
    int32_t *rids = (int32_t *)malloc((size_t)n_rows * sizeof(int32_t));
    if (!rids) return -1;
    for (int i = 0; i < n_rows; i++) rids[i] = r0 + i;
    int rc = tripi_v4_dequant_rows_to_q8(NULL, t->ptr, t->ggml_type, rids, n_rows, K, out_wq, out_ws);
    free(rids);
    return rc;
}

/* Cold Pure-C fallback: pack one linear weight slice [min_n0..N_tot) from GGUF into Q8_i8mm4 or Q4_g128 */
static int cold_pack_chain_slot(TriPiGemma4Runner *r, const TriPiGguf *gguf, int widx,
                                int32_t min_n0, int32_t N_tot, int32_t K, int32_t fmt) {
    int n_rows = N_tot - min_n0;
    if (n_rows <= 0 || (n_rows & 3) != 0) return -1;

    /* Collect constituent GGUF tensors (concatenated along N) */
    const TriPiGgufTensor *ts[3] = { NULL, NULL, NULL };
    int nt = 0;
    if (widx == r->nl * 6) {
        ts[0] = tripi_gguf_find_tensor(gguf, "per_layer_model_proj.weight");
        nt = 1;
    } else {
        int l = widx / 6, k = widx % 6;
        if (k == 0 && l < r->own_lim) {
            ts[0] = tripi_gguf_find_tensor_fmt(gguf, "blk.%d.attn_q.weight", l);
            ts[1] = tripi_gguf_find_tensor_fmt(gguf, "blk.%d.attn_k.weight", l);
            ts[2] = tripi_gguf_find_tensor_fmt(gguf, "blk.%d.attn_v.weight", l);
            nt = ts[2] ? 3 : 2;
        } else if (k == 0) {
            ts[0] = tripi_gguf_find_tensor_fmt(gguf, "blk.%d.attn_q.weight", l); nt = 1;
        } else if (k == 1) {
            ts[0] = tripi_gguf_find_tensor_fmt(gguf, "blk.%d.attn_output.weight", l); nt = 1;
        } else if (k == 2) {
            ts[0] = tripi_gguf_find_tensor_fmt(gguf, "blk.%d.ffn_gate.weight", l);
            ts[1] = tripi_gguf_find_tensor_fmt(gguf, "blk.%d.ffn_up.weight", l); nt = 2;
        } else if (k == 3) {
            ts[0] = tripi_gguf_find_tensor_fmt(gguf, "blk.%d.ffn_down.weight", l); nt = 1;
        } else if (k == 4) {
            ts[0] = tripi_gguf_find_tensor_fmt(gguf, "blk.%d.inp_gate.weight", l); nt = 1;
        } else {
            ts[0] = tripi_gguf_find_tensor_fmt(gguf, "blk.%d.proj.weight", l); nt = 1;
        }
    }
    for (int i = 0; i < nt; i++) if (!ts[i]) return -1;

    int8_t   *wq = (int8_t   *)aligned64_alloc((size_t)n_rows * (size_t)K);
    uint16_t *ws = (uint16_t *)aligned64_alloc((size_t)n_rows * (size_t)(K / 32) * 2u);
    if (!wq || !ws) { free(wq); free(ws); return -1; }

    /* Fill [min_n0 .. N_tot) across concatenated tensors (zero-padding any alignment tail) */
    int cur_off = 0;
    for (int i = 0; i < nt; i++) {
        int tn = (int)ts[i]->dims[1];
        /* For qkv, K/V start at goff_kv * 48 (48-col aligned after Q!) */
        if (widx < r->own_lim * 6 && (widx % 6) == 0 && i == 1) {
            cur_off = ((cur_off + 47) / 48) * 48;
        }
        int lo = (min_n0 > cur_off) ? (min_n0 - cur_off) : 0;
        int hi = (N_tot < cur_off + tn) ? (N_tot - cur_off) : tn;
        if (hi > lo) {
            int dst_r = cur_off + lo - min_n0;
            if (extract_gguf_q8_slice(ts[i], lo, hi - lo, K,
                                      wq + (size_t)dst_r * (size_t)K,
                                      ws + (size_t)dst_r * (size_t)(K / 32)) != 0) {
                free(wq);
                free(ws);
                return -1;
            }
        }
        cur_off += tn;
    }

    int pack_fmt = (fmt == 1 && r->fn_pack_q4_g128_gsq) ? 1 : 0;
    size_t dst_bytes = (size_t)(n_rows / 4) * packed_quad_stride_bytes(pack_fmt, K);
    uint8_t *dst = (uint8_t *)aligned64_alloc(dst_bytes);
    if (!dst) { free(wq); free(ws); return -1; }

    if (pack_fmt == 1) r->fn_pack_q4_g128_gsq(wq, ws, n_rows, K, dst);
    else               r->fn_pack_i8mm4(wq, ws, n_rows, K, dst);
    free(wq);
    free(ws);

    r->weights[widx].ptr     = dst;
    r->weights[widx].nbytes  = dst_bytes;
    r->weights[widx].min_n0  = min_n0;
    r->weights[widx].N_tot   = N_tot;
    r->weights[widx].K       = K;
    r->weights[widx].fmt     = pack_fmt;
    r->weights[widx].gpu_slot = -1;
    r->weights[widx].owned   = true;
    return 0;
}

static int g4_load_cix_symbols(TriPiGemma4Runner *r, const char *spv_dir, char *err, size_t err_cap) {
    (void)spv_dir;
    TriPiCixOps cix;
    if (tripi_bind_cix_ops(NULL, &cix, err, err_cap) != 0) return -1;
    r->cix_dl               = cix.dl;
    r->fn_init_pool         = cix.init_pool;
    r->fn_shutdown          = cix.shutdown;
    r->fn_clean             = cix.clean;
    r->fn_inval             = cix.inval;
    r->fn_stage_q8          = cix.stage_q8_rows;
    r->fn_gather_aux        = cix.gather_aux_f32;
    r->fn_rebase_f16        = cix.kv_rebase_rope_f16;
    r->fn_chain_arm         = cix.chain_arm;
    r->fn_chain_cancel      = cix.chain_cancel;
    r->fn_chain_wait        = cix.chain_wait;
    r->fn_gpu_chain_init    = cix.gpu_chain_init;
    r->fn_gpu_chain_add     = cix.gpu_chain_add_slot;
    r->fn_head_init_pre     = cix.head_init_prepacked;
    r->fn_head_init_fmt     = cix.head_init_fmt;
    r->fn_head_init_q4_3way = cix.head_init_q4_g128_3way;
    r->fn_head_launch       = cix.head_launch;
    r->fn_head_wait         = cix.head_wait;
    r->fn_pack_i8mm4        = cix.pack_i8mm4;
    r->fn_pack_q4_g128_gsq  = cix.pack_q4_g128_gsq_from_q8;
    r->fn_q8_0_fp32_logits  = cix.q8_0_fp32_logits;
    r->fn_q8_0_fp32_topk    = cix.q8_0_fp32_topk;
    r->fn_q4_k_fp32_logits  = cix.q4_k_fp32_logits;
    r->fn_q4_k_fp32_topk    = cix.q4_k_fp32_topk;
    r->fn_q6_k_fp32_logits  = cix.q6_k_fp32_logits;
    r->fn_q6_k_fp32_topk    = cix.q6_k_fp32_topk;
    if (!r->fn_init_pool || !r->fn_chain_arm || !r->fn_chain_wait || !r->fn_chain_cancel ||
        !r->fn_head_launch || !r->fn_head_wait || !r->fn_rebase_f16) {
        set_err(err, err_cap, "libtripi_cix.so missing required Gemma-4 symbols");
        return -1;
    }
    return 0;
}

static int g4_setup_split_weights_and_chains(TriPiGemma4Runner *r, const char *cache_dir,
                                             const TriPiGguf *gguf, const char *spv_dir,
                                             char *err, size_t err_cap) {
    /* 1. Scan every graph's TriPiG4ChainStepDesc to derive exact (min_n0, N_tot, K, fmt) per weight slot */
    const int n_w = r->n_weights;
    int32_t min_n0[G4_MAX_WEIGHTS], n_tot[G4_MAX_WEIGHTS], wK[G4_MAX_WEIGHTS], wFmt[G4_MAX_WEIGHTS];
    for (int w = 0; w < n_w; w++) {
        min_n0[w] = 1 << 30; n_tot[w] = 0; wK[w] = 0; wFmt[w] = 0;
        r->weights[w].gpu_slot = -1;
    }

    static const int kinds_body[5] = {
        TRIPI_G4_GRAPH_PLE, TRIPI_G4_GRAPH_PLE_KV,
        TRIPI_G4_GRAPH_FULL_35L, TRIPI_G4_GRAPH_KV_ONLY_15L, TRIPI_G4_GRAPH_CONT_L14_34
    };
    static const int all_ms[6] = { 1, 4, 8, 12, 24, 48 };

    for (int ki = 0; ki < 5; ki++) {
        for (int mi = 0; mi < 6; mi++) {
            const TriPiG4ChainStepDesc *sd = NULL;
            int ns = tripi_npu_g4_get_chain_steps(r->npu, kinds_body[ki], all_ms[mi], &sd);
            if (ns <= 0 || !sd) continue;
            for (int i = 0; i < ns; i++) {
                int w = sd[i].weight_idx;
                if (w < 0 || w >= n_w) continue;
                int end_col = sd[i].n0 + sd[i].N_cpu + sd[i].gpu_N;
                if (sd[i].n0 < min_n0[w]) min_n0[w] = sd[i].n0;
                if (end_col > n_tot[w])   n_tot[w]  = end_col;
                wK[w]   = sd[i].K;
                wFmt[w] = sd[i].fmt;
            }
        }
    }
    for (int w = 0; w < n_w; w++) {
        if (n_tot[w] == 0) min_n0[w] = 0;
    }

    /* 2. Try zero-copy mmap of pre-packed tripi_packed/chain_*.{bin,json} */
    char c_json[1024], c_bin[1024];
    ChainValCtx cv = { r, min_n0, n_tot, wK, wFmt };
    if (find_newest_packed_bundle(cache_dir, "chain", c_json, sizeof(c_json), c_bin, sizeof(c_bin),
                                  validate_chain_manifest, &cv) == 0) {
        size_t bsz = 0;
        uint8_t *mm = mmap_readonly_file(c_bin, &bsz);
        TriPiJson *mj = mm ? tripi_json_parse_file(c_json) : NULL;
        const TriPiJson *tensors = mj ? tripi_json_get(mj, "tensors") : NULL;
        if (mm && tensors) {
            r->chain_mm    = mm;
            r->chain_mm_sz = bsz;
            r->info.chain_mmap_hit   = true;
            r->info.chain_pack_bytes = bsz;
            for (int w = 0; w < n_w; w++) {
                if (n_tot[w] <= 0) continue;
                char name[32];
                weight_slot_name(r, w, name, sizeof(name));
                const TriPiJson *t = tripi_json_get(tensors, name);
                if (!t) {
                    if (cold_pack_chain_slot(r, gguf, w, min_n0[w], n_tot[w], wK[w], wFmt[w]) != 0) {
                        tripi_json_free(mj);
                        set_err(err, err_cap, "cold pack failed on optional slot %d", w);
                        return -1;
                    }
                    continue;
                }
                int64_t off = tripi_json_get_i64(t, "offset", 0);
                int64_t nb  = tripi_json_get_i64(t, "nbytes", 0);
                /* Infer actual manifest min_n0 from exact nbytes so extra leading rows stay aligned */
                size_t qstride = packed_quad_stride_bytes(wFmt[w], wK[w]);
                int32_t m_rows = (qstride > 0) ? (int32_t)((size_t)nb / qstride) * 4 : (n_tot[w] - min_n0[w]);
                int32_t m_min_n0 = n_tot[w] - m_rows;
                if (m_min_n0 < 0 || m_min_n0 > min_n0[w]) m_min_n0 = min_n0[w];
                r->weights[w].ptr      = mm + (size_t)off;
                r->weights[w].nbytes   = (uint64_t)nb;
                r->weights[w].min_n0   = m_min_n0;
                r->weights[w].N_tot    = n_tot[w];
                r->weights[w].K        = wK[w];
                r->weights[w].fmt      = wFmt[w];
                r->weights[w].gpu_slot = -1;
                r->weights[w].owned    = false;
            }
            tripi_json_free(mj);
        } else {
            if (mj) tripi_json_free(mj);
            if (mm) munmap(mm, bsz);
        }
    }

    /* 3. Cold Pure-C fallback if tripi_packed/chain_*.bin absent or mismatched */
    if (!r->info.chain_mmap_hit) {
        uint64_t tot_cold = 0;
        for (int w = 0; w < n_w; w++) {
            if (n_tot[w] <= 0) continue;
            if (cold_pack_chain_slot(r, gguf, w, min_n0[w], n_tot[w], wK[w], wFmt[w]) != 0) {
                set_err(err, err_cap, "cold pack failed on weight slot %d", w);
                return -1;
            }
            tot_cold += r->weights[w].nbytes;
        }
        r->info.chain_pack_bytes = tot_cold;
    }

    /* 4. Optional Mali-G720 3-way GPU chain slot registration for Q4_g128 (gu + dn on M>=24) */
    const char *gce = getenv("TRIPI_GPU_CHAIN");
    bool want_gpu_chain = (!gce || atoi(gce) != 0);
    if (want_gpu_chain && r->fn_gpu_chain_init && r->fn_gpu_chain_add) {
        size_t tot_wq_b = 0, tot_ws_b = 0;
        int max_out_f = 48 * 12288;
        int n_cand = 0;
        int32_t gpu_N_req[G4_MAX_WEIGHTS];
        memset(gpu_N_req, 0, sizeof(gpu_N_req));
        for (int ki = 0; ki < 5; ki++) {
            for (int mi = 0; mi < 6; mi++) {
                const TriPiG4ChainStepDesc *sd = NULL;
                int ns = tripi_npu_g4_get_chain_steps(r->npu, kinds_body[ki], all_ms[mi], &sd);
                for (int i = 0; i < ns; i++) {
                    int w = sd[i].weight_idx;
                    if (w < 0 || w >= n_w) continue;
                    if (sd[i].gpu_N > 0 && r->weights[w].fmt == 1) {
                        int need_tail = r->weights[w].N_tot - sd[i].gpu_n0;
                        if (need_tail > gpu_N_req[w]) gpu_N_req[w] = need_tail;
                    }
                }
            }
        }
        for (int w = 0; w < n_w; w++) {
            if (gpu_N_req[w] <= 0) continue;
            int gN = gpu_N_req[w];
            int avail = r->weights[w].N_tot - r->weights[w].min_n0;
            if (gN > avail) gN = avail;
            if (gN <= 0 || (gN & 3) != 0 || (r->weights[w].K & 255) != 0) { gpu_N_req[w] = 0; continue; }
            gpu_N_req[w] = gN;
            tot_wq_b += ((size_t)gN * (size_t)r->weights[w].K) / 2u;
            tot_ws_b += (size_t)gN * (size_t)(r->weights[w].K / 128) * 2u;
            if (48 * gN > max_out_f) max_out_f = 48 * gN;
            n_cand++;
        }
        if (n_cand > 0) {
            char sd_buf[1024];
            const char *sd = tripi_resolve_spv_dir(spv_dir, sd_buf, sizeof(sd_buf));
            if (sd && r->fn_gpu_chain_init(sd, tot_wq_b, tot_ws_b, 48, max_out_f) == 0) {
                int added = 0;
                for (int w = 0; w < n_w; w++) {
                    if (gpu_N_req[w] <= 0) continue;
                    int gN = gpu_N_req[w];
                    int g_base = r->weights[w].N_tot - gN;
                    int sl = r->fn_gpu_chain_add(r->weights[w].ptr, g_base - r->weights[w].min_n0, gN, r->weights[w].K);
                    if (sl >= 0) {
                        r->weights[w].gpu_slot    = sl;
                        r->weights[w].gpu_base_n0 = g_base;
                        r->weights[w].gpu_max_N   = gN;
                        added++;
                    }
                }
                r->info.has_gpu_chain = (added > 0);
            }
        }
    }

    /* 5. Build pre-resolved TriPiChainStep[] tables for every split graph (zero warm heap allocs) */
    for (int ki = 0; ki < 5; ki++) {
        for (int mi = 0; mi < 6; mi++) {
            const TriPiG4ChainStepDesc *sd = NULL;
            int ns = tripi_npu_g4_get_chain_steps(r->npu, kinds_body[ki], all_ms[mi], &sd);
            if (ns <= 0 || !sd || r->n_chains >= G4_MAX_GRAPHS) continue;
            TriPiChainStep *arr = (TriPiChainStep *)calloc((size_t)ns, sizeof(TriPiChainStep));
            if (!arr) { set_err(err, err_cap, "OOM chain steps"); return -1; }
            for (int i = 0; i < ns; i++) {
                int w = sd[i].weight_idx;
                if (w < 0 || w >= n_w || !r->weights[w].ptr) {
                    free(arr); set_err(err, err_cap, "missing weight %d for step %d", w, i); return -1;
                }
                const G4WeightSlot *ws = &r->weights[w];
                int off_rows = sd[i].n0 - ws->min_n0;
                if (off_rows < 0 || (off_rows & 3) != 0) {
                    free(arr); set_err(err, err_cap, "misaligned n0=%d < min_n0=%d on w=%d", sd[i].n0, ws->min_n0, w); return -1;
                }
                const uint8_t *wptr = ws->ptr + (size_t)(off_rows / 4) * packed_quad_stride_bytes(ws->fmt, ws->K);
                bool use_gpu = (r->info.has_gpu_chain && sd[i].gpu_N > 0 && ws->gpu_slot >= 0 &&
                                sd[i].gpu_n0 >= ws->gpu_base_n0 &&
                                (sd[i].gpu_n0 + sd[i].gpu_N) <= (ws->gpu_base_n0 + ws->gpu_max_N));
                TriPiChainStep *cs = &arr[i];
                cs->wq_i8mm     = (const int8_t *)wptr;
                cs->ws16        = NULL;
                cs->a_mir       = (const uint16_t *)tripi_npu_g4_buf_va(r->npu, sd[i].bid_a_mir, NULL);
                cs->ct          = (float *)tripi_npu_g4_buf_va(r->npu, sd[i].bid_ct, NULL);
                cs->K           = sd[i].K;
                cs->n0          = sd[i].n0;
                cs->N_cpu       = use_gpu ? sd[i].N_cpu : (sd[i].N_cpu + sd[i].gpu_N);
                cs->gstride     = sd[i].gstride;
                cs->M           = sd[i].M;
                cs->rt          = sd[i].rt;
                cs->kind        = sd[i].kind & 3;
                cs->fmt         = ws->fmt;
                cs->gpu_slot    = use_gpu ? ws->gpu_slot : -1;
                cs->gpu_n0      = use_gpu ? sd[i].gpu_n0 : 0;
                cs->gpu_N       = use_gpu ? sd[i].gpu_N : 0;
                cs->gpu_col_off = use_gpu ? (sd[i].gpu_n0 - ws->gpu_base_n0) : 0;
                cs->gpu_sk      = use_gpu ? sd[i].gpu_sk : 1;
            }
            r->chains[r->n_chains].kind    = kinds_body[ki];
            r->chains[r->n_chains].real_m  = all_ms[mi];
            r->chains[r->n_chains].steps   = arr;
            r->chains[r->n_chains].n_steps = ns;
            r->n_chains++;
        }
    }

    /* 6. Setup 3-way NPU + Mali-G720 GPU + 7x Cortex-A720 LM Head from HEAD graph metadata */
    int32_t head_fmt = 0;
    uint32_t gpu_buf_off = (uint32_t)r->info.vocab, gpu_buf_end = 0;
    uint32_t cpu_buf_off = (uint32_t)r->info.vocab, cpu_buf_end = 0;
    bool any_split_head = false;
    for (int m = 1; m <= 12; m++) {
        r->head_n_npu[m] = r->info.vocab;
        memset(&r->head_splits[m], 0, sizeof(TriPiHeadSplit));
        const TriPiG4ChainStepDesc *hd = NULL;
        int nh = tripi_npu_g4_get_chain_steps(r->npu, TRIPI_G4_GRAPH_HEAD, m, &hd);
        if (nh >= 1 && hd && hd[0].kind == 7) {
            head_fmt = hd[0].fmt;
            r->head_n_npu[m] = hd[0].n0;
            r->head_splits[m].gpu_row_off = (uint32_t)hd[0].gpu_n0;
            r->head_splits[m].gpu_N       = (uint32_t)hd[0].gpu_N;
            r->head_splits[m].cpu_row_off = (uint32_t)(hd[0].n0 + hd[0].gpu_N);
            r->head_splits[m].cpu_N       = (uint32_t)hd[0].N_cpu;
            if (hd[0].gpu_N > 0) {
                if ((uint32_t)hd[0].gpu_n0 < gpu_buf_off) gpu_buf_off = (uint32_t)hd[0].gpu_n0;
                if ((uint32_t)(hd[0].gpu_n0 + hd[0].gpu_N) > gpu_buf_end) gpu_buf_end = (uint32_t)(hd[0].gpu_n0 + hd[0].gpu_N);
            }
            if (hd[0].N_cpu > 0) {
                uint32_t coff = (uint32_t)(hd[0].n0 + hd[0].gpu_N);
                if (coff < cpu_buf_off) cpu_buf_off = coff;
                if (coff + (uint32_t)hd[0].N_cpu > cpu_buf_end) cpu_buf_end = coff + (uint32_t)hd[0].N_cpu;
                any_split_head = true;
            }
        }
    }

    if (any_split_head) {
        /* Opt-in GPU head override for M=1..8 A/B benchmarking (default 0 preserves fast head_*.bin mmap). */
        int32_t gpu_head_override = 0;
        const char *gh_env = getenv("TRIPI_G4_GPU_HEAD_ROWS");
        if (gh_env && gh_env[0]) {
            int v = atoi(gh_env);
            if (v > 0) gpu_head_override = (v / 64) * 64;
        }
        bool force_cold_head = false;
        if (gpu_head_override > 0) {
            uint32_t g_lo = (uint32_t)r->info.vocab, g_hi = 0u;
            uint32_t c_lo = (uint32_t)r->info.vocab, c_hi = 0u;
            for (int m = 1; m <= 12; m++) {
                if (r->head_splits[m].gpu_N == 0u &&
                    r->head_splits[m].cpu_N > (uint32_t)gpu_head_override) {
                    uint32_t take = (uint32_t)gpu_head_override;
                    uint32_t rem  = r->head_splits[m].cpu_N - take;
                    if ((rem & 3u) == 0u && rem > 0u) {
                        uint32_t base = r->head_splits[m].cpu_row_off;
                        r->head_splits[m].gpu_row_off = base;
                        r->head_splits[m].gpu_N       = take;
                        r->head_splits[m].cpu_row_off = base + take;
                        r->head_splits[m].cpu_N       = rem;
                        force_cold_head = true;
                    }
                }
                if (r->head_splits[m].gpu_N > 0u) {
                    if (r->head_splits[m].gpu_row_off < g_lo) g_lo = r->head_splits[m].gpu_row_off;
                    if (r->head_splits[m].gpu_row_off + r->head_splits[m].gpu_N > g_hi) {
                        g_hi = r->head_splits[m].gpu_row_off + r->head_splits[m].gpu_N;
                    }
                }
                if (r->head_splits[m].cpu_N > 0u) {
                    if (r->head_splits[m].cpu_row_off < c_lo) c_lo = r->head_splits[m].cpu_row_off;
                    if (r->head_splits[m].cpu_row_off + r->head_splits[m].cpu_N > c_hi) {
                        c_hi = r->head_splits[m].cpu_row_off + r->head_splits[m].cpu_N;
                    }
                }
            }
            if (force_cold_head) {
                gpu_buf_off = g_lo;
                gpu_buf_end = g_hi;
                cpu_buf_off = c_lo;
                cpu_buf_end = c_hi;
            }
        }
        uint32_t gpu_buf_N = (gpu_buf_end > gpu_buf_off) ? (gpu_buf_end - gpu_buf_off) : 0u;
        uint32_t cpu_buf_N = (cpu_buf_end > cpu_buf_off) ? (cpu_buf_end - cpu_buf_off) : 0u;
        char sd_buf[1024];
        const char *sd = tripi_resolve_spv_dir(spv_dir, sd_buf, sizeof(sd_buf));
        int gpu_fmt = (gpu_buf_N > 0 && head_fmt == 1) ? 2 : 0;

        char h_json[1024], h_bin[1024];
        HeadValCtx hv = { head_fmt, (int32_t)gpu_buf_N, (int32_t)cpu_buf_N, r->H };
        if (!force_cold_head && r->fn_head_init_pre &&
            find_newest_packed_bundle(cache_dir, "head", h_json, sizeof(h_json), h_bin, sizeof(h_bin),
                                      validate_head_manifest, &hv) == 0) {
            size_t hsz = 0;
            uint8_t *hmm = mmap_readonly_file(h_bin, &hsz);
            TriPiJson *hj = hmm ? tripi_json_parse_file(h_json) : NULL;
            const TriPiJson *ht = hj ? tripi_json_get(hj, "tensors") : NULL;
            if (hmm && ht) {
                const TriPiJson *jcw = tripi_json_get(ht, "cpu_w4");
                const TriPiJson *jgp = tripi_json_get(ht, "gpu_p0");
                const TriPiJson *jfq = tripi_json_get(ht, "cpu_wq_flat");
                const TriPiJson *jfs = tripi_json_get(ht, "cpu_ws");
                const uint8_t  *cw_p = hmm + (size_t)tripi_json_get_i64(jcw, "offset", 0);
                const void     *gp_p = jgp ? (hmm + (size_t)tripi_json_get_i64(jgp, "offset", 0)) : NULL;
                const int8_t   *fq_p = jfq ? (const int8_t   *)(hmm + (size_t)tripi_json_get_i64(jfq, "offset", 0)) : NULL;
                const uint16_t *fs_p = jfs ? (const uint16_t *)(hmm + (size_t)tripi_json_get_i64(jfs, "offset", 0)) : NULL;
                int rc = r->fn_head_init_pre(sd, r->H, head_fmt, gpu_fmt,
                                             gpu_buf_off, gpu_buf_N, gp_p, NULL, NULL,
                                             cpu_buf_off, cpu_buf_N, cw_p, fq_p, fs_p, r->head_splits);
                tripi_json_free(hj);
                if (rc == 0) {
                    r->head_mm            = hmm;
                    r->head_mm_sz         = hsz;
                    r->head_cix_active    = true;
                    r->info.head_mmap_hit = true;
                    r->info.head_pack_bytes = hsz;
                    r->info.has_gpu_head  = (gpu_buf_N > 0);
                } else {
                    munmap(hmm, hsz);
                }
            } else {
                if (hj) tripi_json_free(hj);
                if (hmm) munmap(hmm, hsz);
            }
        }

        /* Cold Pure-C fallback for LM head from token_embd.weight if head_*.bin unavailable */
        if (!r->head_cix_active && r->fn_head_init_fmt) {
            const TriPiGgufTensor *emb = tripi_gguf_find_tensor(gguf, "token_embd.weight");
            if (!emb) { set_err(err, err_cap, "missing token_embd.weight for cold head pack"); return -1; }
            int cfmt = (head_fmt == 1) ? 1 : 0;
            int rc = -1;
            /* Preserve full 3-way NPU + Mali-G720 GPU + CPU head when GPU rows are configured */
            if (gpu_buf_N > 0) {
                bool use_q4_3way = (cfmt == 1 && (r->H % 256) == 0 && r->fn_head_init_q4_3way != NULL);
                uint32_t eff_cpu_off = cpu_buf_off;
                uint32_t eff_cpu_N   = cpu_buf_N;
                TriPiHeadSplit eff_splits[13];
                memcpy(eff_splits, r->head_splits, sizeof(eff_splits));
                if (!use_q4_3way) {
                    /* Legacy Q8_0 GPU head only allocates M=1..8 command buffers; fold M=9..12 onto CPU. */
                    uint32_t eff_cpu_end = (eff_cpu_N > 0) ? (eff_cpu_off + eff_cpu_N) : 0u;
                    for (int m = 9; m <= 12; m++) {
                        if (eff_splits[m].gpu_N > 0) {
                            uint32_t off = eff_splits[m].gpu_row_off;
                            uint32_t cnt = eff_splits[m].gpu_N + eff_splits[m].cpu_N;
                            eff_splits[m].cpu_row_off = off;
                            eff_splits[m].cpu_N       = cnt;
                            eff_splits[m].gpu_row_off = 0;
                            eff_splits[m].gpu_N       = 0;
                            if (eff_cpu_end == 0u || off < eff_cpu_off) eff_cpu_off = off;
                            if (off + cnt > eff_cpu_end) eff_cpu_end = off + cnt;
                        }
                    }
                    eff_cpu_N = (eff_cpu_end > eff_cpu_off) ? (eff_cpu_end - eff_cpu_off) : 0u;
                }
                int8_t   *gwq = (int8_t   *)aligned64_alloc((size_t)gpu_buf_N * (size_t)r->H);
                uint16_t *gws = (uint16_t *)aligned64_alloc((size_t)gpu_buf_N * (size_t)(r->H / 32) * 2u);
                int8_t   *cwq = (eff_cpu_N > 0) ? (int8_t   *)aligned64_alloc((size_t)eff_cpu_N * (size_t)r->H) : NULL;
                uint16_t *cws = (eff_cpu_N > 0) ? (uint16_t *)aligned64_alloc((size_t)eff_cpu_N * (size_t)(r->H / 32) * 2u) : NULL;
                if (gwq && gws && (eff_cpu_N == 0 || (cwq && cws)) &&
                    extract_gguf_q8_slice(emb, (int)gpu_buf_off, (int)gpu_buf_N, r->H, gwq, gws) == 0 &&
                    (eff_cpu_N == 0 || extract_gguf_q8_slice(emb, (int)eff_cpu_off, (int)eff_cpu_N, r->H, cwq, cws) == 0)) {
                    if (use_q4_3way) {
                        rc = r->fn_head_init_q4_3way(sd, r->H, gpu_buf_off, gpu_buf_N, gwq, gws,
                                                     eff_cpu_off, eff_cpu_N, cwq, cws,
                                                     NULL, NULL, 0, eff_splits);
                    } else {
                        rc = r->fn_head_init_fmt(sd, r->H, gpu_buf_off, gpu_buf_N, gwq, gws,
                                                 eff_cpu_off, eff_cpu_N, cwq, cws, eff_splits, cfmt);
                    }
                    if (rc == 0) {
                        memcpy(r->head_splits, eff_splits, sizeof(eff_splits));
                        r->head_cix_active   = true;
                        r->info.has_gpu_head = true;
                        r->info.head_pack_bytes = (size_t)(eff_cpu_N / 4) * packed_quad_stride_bytes(cfmt, r->H) +
                                                  (use_q4_3way ? ((size_t)gpu_buf_N * (size_t)(r->H / 2))
                                                               : ((size_t)gpu_buf_N * (size_t)r->H));
                    }
                }
                free(gwq); free(gws); free(cwq); free(cws);
            }
            /* Fallback: collapse any GPU rows into CPU rows if GPU head unavailable or not requested */
            if (!r->head_cix_active) {
                uint32_t cold_off = (gpu_buf_N > 0 && gpu_buf_off < cpu_buf_off) ? gpu_buf_off : cpu_buf_off;
                uint32_t cold_N   = (uint32_t)r->info.vocab - cold_off;
                for (int m = 1; m <= 12; m++) {
                    if (r->head_splits[m].gpu_N > 0) {
                        r->head_splits[m].cpu_row_off = r->head_splits[m].gpu_row_off;
                        r->head_splits[m].cpu_N      += r->head_splits[m].gpu_N;
                        r->head_splits[m].gpu_row_off = 0;
                        r->head_splits[m].gpu_N       = 0;
                    }
                }
                int8_t   *cwq = (int8_t   *)aligned64_alloc((size_t)cold_N * (size_t)r->H);
                uint16_t *cws = (uint16_t *)aligned64_alloc((size_t)cold_N * (size_t)(r->H / 32) * 2u);
                if (!cwq || !cws) { free(cwq); free(cws); set_err(err, err_cap, "OOM cold head"); return -1; }
                if (extract_gguf_q8_slice(emb, (int)cold_off, (int)cold_N, r->H, cwq, cws) != 0) {
                    free(cwq); free(cws);
                    set_err(err, err_cap, "failed to extract cold head rows from token_embd.weight");
                    return -1;
                }
                rc = r->fn_head_init_fmt(sd, r->H, 0, 0, NULL, NULL, cold_off, cold_N, cwq, cws, r->head_splits, cfmt);
                free(cwq); free(cws);
                if (rc != 0) { set_err(err, err_cap, "tripi_head_init_fmt cold fallback failed (%d)", rc); return -1; }
                r->head_cix_active    = true;
                r->info.has_gpu_head  = false;
                r->info.head_pack_bytes = (size_t)(cold_N / 4) * packed_quad_stride_bytes(cfmt, r->H);
            }
        }
    }
    return 0;
}

static const G4CompiledChain *g4_find_chain(const TriPiGemma4Runner *r, int kind, int real_m) {
    for (int i = 0; i < r->n_chains; i++) {
        if (r->chains[i].kind == kind && r->chains[i].real_m == real_m) return &r->chains[i];
    }
    return NULL;
}

static pthread_once_t g_g4_prof_once = PTHREAD_ONCE_INIT;
static int            g_g4_prof_on   = 0;

static void g4_prof_init_once(void) {
    const char *pe = getenv("TRIPI_G4_PROFILE");
    g_g4_prof_on = (pe && atoi(pe) != 0) ? 1 : 0;
}

/* Execute one TNPU0003 graph (coordinating in-chain CPU+GPU doorbell if split_mode) */
static int g4_exec_graph(TriPiGemma4Runner *r, int kind, int real_m, uint32_t pos, double *out_s) {
    if (r->quarantined || tripi_npu_g4_is_quarantined(r->npu)) {
        r->quarantined = true;
        return -2;
    }
    const G4CompiledChain *cc = r->info.is_split ? g4_find_chain(r, kind, real_m) : NULL;
    if (cc && cc->n_steps > 0) {
        volatile int32_t *req = (volatile int32_t *)r->npu_info.va_req_lines;
        volatile int32_t *ack = (volatile int32_t *)r->npu_info.va_ack_word;
        memset((void *)req, 0, 12u * 64u);
        memset((void *)ack, 0, 64u);
        if (r->fn_clean) {
            r->fn_clean((void *)req, 12u * 64u);
            r->fn_clean((void *)ack, 64u);
        }
        int arm_rc = r->fn_chain_arm(cc->steps, cc->n_steps, req, ack, 12);
        if (arm_rc != 0) {
            r->quarantined = true;
            r->last_error  = arm_rc;
            return arm_rc;
        }
    }

    double exec_s = 0.0;
    int rc = tripi_npu_g4_run_graph(r->npu, kind, real_m, pos, pos + (uint32_t)real_m, pos, NULL, 0, &exec_s);
    if (cc && cc->n_steps > 0) {
        if (rc != 0) {
            r->fn_chain_cancel();
            r->quarantined = true;
            r->last_error  = rc;
            return rc;
        }
        TriPiChainStats cst;
        if (r->spec_profile) tripi_spec_prefill_phase_push_now(r->spec_profile, TRIPI_SPF_PHASE_SYNC);
        int wrc = r->fn_chain_wait(&cst);
        if (r->spec_profile) tripi_spec_prefill_phase_pop_now(r->spec_profile, TRIPI_SPF_PHASE_SYNC);
        r->stats.gpu_chain_steps += (uint64_t)cst.gpu_steps;
        if (wrc != 0 || cst.err != 0) {
            r->quarantined = true;
            r->last_error  = -(1000 + cst.err);
            return r->last_error;
        }
        pthread_once(&g_g4_prof_once, g4_prof_init_once);
        if (g_g4_prof_on) {
            fprintf(stderr, "[g4_prof] kind=%d M=%d pos=%u exec=%.2fms | chain steps=%d wait=%.2fms comp=%.2fms copy=%.2fms gpu_steps=%d gpu_w=%.2fms | kw=[%.1f,%.1f,%.1f,%.1f] kc=[%.1f,%.1f,%.1f,%.1f]\n",
                    kind, real_m, pos, exec_s * 1e3, cst.steps_done, cst.wait_ms, cst.comp_ms, cst.copy_ms,
                    cst.gpu_steps, cst.gpu_wait_ms,
                    cst.kind_wait_ms[0], cst.kind_wait_ms[1], cst.kind_wait_ms[2], cst.kind_wait_ms[3],
                    cst.kind_comp_ms[0], cst.kind_comp_ms[1], cst.kind_comp_ms[2], cst.kind_comp_ms[3]);
        }
    } else if (rc != 0) {
        r->quarantined = true;
        r->last_error  = rc;
        return rc;
    }
    r->stats.npu_exec_s += exec_s;
    if (out_s) *out_s = exec_s;
    return 0;
}

static int g4_stage_tokens(TriPiGemma4Runner *r, const int32_t *ids_padded, const float *embeds_opt,
                           int m_geom, int n_real, bool need_ple) {
    if (n_real <= 0 || n_real > m_geom) return -1;
    if (!embeds_opt || (need_ple && r->ple_tok_ptr && r->npu_info.va_ple_tok)) {
        for (int m = 0; m < n_real; m++) {
            if (ids_padded[m] < 0 || ids_padded[m] >= r->info.vocab) return -1;
        }
    }
    const int H = r->H;
    const float emb_sc = sqrtf((float)H);
    const float ple_sc = sqrtf((float)r->PLE);
    float *va_x = (float *)r->npu_info.va_x_in;
    if (embeds_opt) {
        memcpy(va_x, embeds_opt, (size_t)n_real * (size_t)H * sizeof(float));
        for (int i = n_real; i < m_geom; i++) {
            memcpy(va_x + (size_t)i * (size_t)H, embeds_opt + (size_t)(n_real - 1) * (size_t)H, (size_t)H * sizeof(float));
        }
        if (r->fn_clean) r->fn_clean(va_x, (size_t)m_geom * (size_t)H * sizeof(float));
    } else if (r->emb_type == 8 && r->fn_stage_q8) {
        r->fn_stage_q8(va_x, r->emb_ptr, ids_padded, n_real, H, H, emb_sc);
        if (n_real < m_geom) {
            const float *last_row = va_x + (size_t)(n_real - 1) * (size_t)H;
            for (int i = n_real; i < m_geom; i++) {
                memcpy(va_x + (size_t)i * (size_t)H, last_row, (size_t)H * sizeof(float));
            }
            if (r->fn_clean) {
                r->fn_clean(va_x + (size_t)n_real * (size_t)H,
                            (size_t)(m_geom - n_real) * (size_t)H * sizeof(float));
            }
        }
    } else if (r->emb_type == 8) {
        stage_q8_rows_fallback(va_x, r->emb_ptr, ids_padded, n_real, H, H, emb_sc);
        const float *last_row = va_x + (size_t)(n_real - 1) * (size_t)H;
        for (int i = n_real; i < m_geom; i++) {
            memcpy(va_x + (size_t)i * (size_t)H, last_row, (size_t)H * sizeof(float));
        }
        if (r->fn_clean) r->fn_clean(va_x, (size_t)m_geom * (size_t)H * sizeof(float));
    } else {
        tripi_v4_dequant_rows_f32(NULL, r->emb_ptr, r->emb_type, ids_padded, n_real, H, va_x);
        const size_t n_el = (size_t)n_real * (size_t)H;
        for (size_t i = 0; i < n_el; i++) va_x[i] *= emb_sc;
        const float *last_row = va_x + (size_t)(n_real - 1) * (size_t)H;
        for (int i = n_real; i < m_geom; i++) {
            memcpy(va_x + (size_t)i * (size_t)H, last_row, (size_t)H * sizeof(float));
        }
        if (r->fn_clean) r->fn_clean(va_x, (size_t)m_geom * (size_t)H * sizeof(float));
    }

    if (need_ple && r->ple_tok_ptr && r->npu_info.va_ple_tok) {
        float *va_pt = (float *)r->npu_info.va_ple_tok;
        const int want_cols = r->nl * r->PLE;
        if (r->ple_tok_type == 8 && r->ple_tok_cols == want_cols && r->fn_stage_q8) {
            r->fn_stage_q8(va_pt, r->ple_tok_ptr, ids_padded, n_real, r->ple_tok_cols, want_cols, ple_sc);
            if (n_real < m_geom) {
                const float *last_row = va_pt + (size_t)(n_real - 1) * (size_t)want_cols;
                for (int i = n_real; i < m_geom; i++) {
                    memcpy(va_pt + (size_t)i * (size_t)want_cols, last_row, (size_t)want_cols * sizeof(float));
                }
                if (r->fn_clean) {
                    r->fn_clean(va_pt + (size_t)n_real * (size_t)want_cols,
                                (size_t)(m_geom - n_real) * (size_t)want_cols * sizeof(float));
                }
            }
        } else if (r->ple_tok_type == 8) {
            stage_q8_rows_fallback(va_pt, r->ple_tok_ptr, ids_padded, n_real, r->ple_tok_cols, want_cols, ple_sc);
            const float *last_row = va_pt + (size_t)(n_real - 1) * (size_t)want_cols;
            for (int i = n_real; i < m_geom; i++) {
                memcpy(va_pt + (size_t)i * (size_t)want_cols, last_row, (size_t)want_cols * sizeof(float));
            }
            if (r->fn_clean) r->fn_clean(va_pt, (size_t)m_geom * (size_t)want_cols * sizeof(float));
        } else if (r->ple_tok_cols == want_cols) {
            tripi_v4_dequant_rows_f32(NULL, r->ple_tok_ptr, r->ple_tok_type, ids_padded, n_real, want_cols, va_pt);
            const size_t n_el = (size_t)n_real * (size_t)want_cols;
            for (size_t i = 0; i < n_el; i++) va_pt[i] *= ple_sc;
            const float *last_row = va_pt + (size_t)(n_real - 1) * (size_t)want_cols;
            for (int i = n_real; i < m_geom; i++) {
                memcpy(va_pt + (size_t)i * (size_t)want_cols, last_row, (size_t)want_cols * sizeof(float));
            }
            if (r->fn_clean) r->fn_clean(va_pt, (size_t)m_geom * (size_t)want_cols * sizeof(float));
        } else {
            float *tmp = (float *)malloc((size_t)r->ple_tok_cols * sizeof(float));
            if (!tmp) return -1;
            for (int m = 0; m < n_real; m++) {
                tripi_v4_dequant_rows_f32(NULL, r->ple_tok_ptr, r->ple_tok_type, &ids_padded[m], 1, r->ple_tok_cols, tmp);
                float *dst = va_pt + (size_t)m * (size_t)want_cols;
                for (int c = 0; c < want_cols; c++) dst[c] = tmp[c] * ple_sc;
            }
            free(tmp);
            const float *last_row = va_pt + (size_t)(n_real - 1) * (size_t)want_cols;
            for (int i = n_real; i < m_geom; i++) {
                memcpy(va_pt + (size_t)i * (size_t)want_cols, last_row, (size_t)want_cols * sizeof(float));
            }
            if (r->fn_clean) r->fn_clean(va_pt, (size_t)m_geom * (size_t)want_cols * sizeof(float));
        }
    }
    return 0;
}

static inline void g4_apply_softcap_vec(float *logits, int n, float softcap) {
    if (softcap <= 0.0f) return;
    const float inv_sc = 1.0f / softcap;
    int i = 0;
#if TRIPI_MATH_HAS_NEON
    const float32x4_t vsc   = vdupq_n_f32(softcap);
    const float32x4_t vinv  = vdupq_n_f32(inv_sc);
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    const float32x4_t vone  = vdupq_n_f32(1.0f);
    const float32x4_t vmtwo = vdupq_n_f32(-2.0f);
    for (; i + 4 <= n; i += 4) {
        float32x4_t y  = vmulq_f32(vld1q_f32(logits + i), vinv);
        float32x4_t ay = vabsq_f32(y);
        float32x4_t e  = tripi_fast_exp_f32x4(vmulq_f32(vmtwo, ay));
        float32x4_t t  = vdivq_f32(vsubq_f32(vone, e), vaddq_f32(vone, e));
        t = vbslq_f32(vcltq_f32(y, vzero), vnegq_f32(t), t);
        vst1q_f32(logits + i, vmulq_f32(vsc, t));
    }
#endif
    for (; i < n; i++) {
        logits[i] = softcap * tanhf(logits[i] * inv_sc);
    }
}

static void g4_sort_topk_desc(int32_t *ids, float *vals, int n) {
    for (int i = 1; i < n; i++) {
        int32_t id = ids[i];
        float v = vals[i];
        int j = i - 1;
        while (j >= 0 && (vals[j] < v || (vals[j] == v && ids[j] > id))) {
            vals[j + 1] = vals[j];
            ids[j + 1]  = ids[j];
            j--;
        }
        vals[j + 1] = v;
        ids[j + 1]  = id;
    }
}

static bool g4_id_in_sorted(const int32_t *arr, int n, int32_t key) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        if (arr[mid] == key) return true;
        if (arr[mid] < key) lo = mid + 1;
        else                hi = mid - 1;
    }
    return false;
}

/* Compute exact full [vocab] FP32 logits on CPU from raw h_out row for stochastic sampling (temp > 0). */
static int g4_compute_full_logits_row(TriPiGemma4Runner *r, const float *h_raw, float *out_logits) {
    const int H = r->H;
    float *hn = r->head_h_norm;
    tripi_rmsnorm_f32(hn, h_raw, r->out_norm, (size_t)H, G4_EPS);

    const int V = r->info.vocab;
    if (r->emb_type == 8 && r->fn_q8_0_fp32_logits) {
        r->fn_q8_0_fp32_logits(r->emb_ptr, hn, V, H, out_logits);
        g4_apply_softcap_vec(out_logits, V, r->final_logit_softcap);
        return 0;
    }
    if (r->emb_type == 12 && r->fn_q4_k_fp32_logits) {
        r->fn_q4_k_fp32_logits(r->emb_ptr, hn, V, H, out_logits);
        g4_apply_softcap_vec(out_logits, V, r->final_logit_softcap);
        return 0;
    }
    if (r->emb_type == 14 && r->fn_q6_k_fp32_logits) {
        r->fn_q6_k_fp32_logits(r->emb_ptr, hn, V, H, out_logits);
        g4_apply_softcap_vec(out_logits, V, r->final_logit_softcap);
        return 0;
    }
    if (r->emb_type == 8) {
        const size_t row_bytes = (size_t)(H / 32) * 34u;
        const int nb = H / 32;
        for (int v = 0; v < V; v++) {
            const uint8_t *row = r->emb_ptr + (size_t)v * row_bytes;
            float acc = 0.0f;
            for (int b = 0; b < nb; b++) {
                const uint8_t *blk = row + (size_t)b * 34u;
                uint16_t sh = 0;
                memcpy(&sh, blk, 2);
                float sc = fp16_to_f32(sh);
                const int8_t *qs = (const int8_t *)(blk + 2);
                const float *xb = hn + (size_t)b * 32u;
                float s0 = 0.0f;
                for (int j = 0; j < 32; j++) s0 += (float)qs[j] * xb[j];
                acc += s0 * sc;
            }
            out_logits[v] = acc;
        }
        g4_apply_softcap_vec(out_logits, V, r->final_logit_softcap);
        return 0;
    }
    /* Generic GGUF quant fallback (Q4_K, Q5_K, Q6_K, F16, BF16, etc.) */
    const int tile = 256;
    float *wbuf = (float *)malloc((size_t)tile * (size_t)H * sizeof(float));
    int32_t rids[256];
    if (!wbuf) return -1;
    for (int v0 = 0; v0 < V; v0 += tile) {
        int n = (v0 + tile <= V) ? tile : (V - v0);
        for (int i = 0; i < n; i++) rids[i] = v0 + i;
        tripi_v4_dequant_rows_f32(NULL, r->emb_ptr, r->emb_type, rids, n, H, wbuf);
        for (int i = 0; i < n; i++) {
            const float *wr = wbuf + (size_t)i * (size_t)H;
            float acc = 0.0f;
            for (int k = 0; k < H; k++) acc += wr[k] * hn[k];
            out_logits[v0 + i] = acc;
        }
    }
    free(wbuf);
    g4_apply_softcap_vec(out_logits, V, r->final_logit_softcap);
    return 0;
}

static int g4_dispatch_emb_topk(const TriPiGemma4Runner *r, const float *hn, int k,
                                float rp, const int32_t *rec, int n_rec,
                                int32_t *out_ids, float *out_vals) {
    if (r->emb_type == 8 && r->fn_q8_0_fp32_topk) {
        return r->fn_q8_0_fp32_topk(r->emb_ptr, hn, r->info.vocab, r->H,
                                    k, rp, rec, n_rec, out_ids, out_vals);
    }
    if (r->emb_type == 12 && r->fn_q4_k_fp32_topk) {
        return r->fn_q4_k_fp32_topk(r->emb_ptr, hn, r->info.vocab, r->H,
                                    k, rp, rec, n_rec, out_ids, out_vals);
    }
    if (r->emb_type == 14 && r->fn_q6_k_fp32_topk) {
        return r->fn_q6_k_fp32_topk(r->emb_ptr, hn, r->info.vocab, r->H,
                                    k, rp, rec, n_rec, out_ids, out_vals);
    }
    return -1;
}

static bool g4_emb_has_fused_topk(const TriPiGemma4Runner *r) {
    if (!r) return false;
    return (r->emb_type == 8 && r->fn_q8_0_fp32_topk != NULL) ||
           (r->emb_type == 12 && r->fn_q4_k_fp32_topk != NULL) ||
           (r->emb_type == 14 && r->fn_q6_k_fp32_topk != NULL);
}

/* Compute exact fused top-k [1..256] FP32 candidates directly from raw h_out row without writing full logits (W2). */
static int g4_compute_topk_row(TriPiGemma4Runner *r, const float *h_raw, TriPiG4Topk *tk) {
    if (!r || !h_raw || !tk || !tk->out_ids || !tk->out_vals ||
        tk->top_k < 1 || tk->top_k > 256 || !g4_emb_has_fused_topk(r)) {
        return -1;
    }
    const int H = r->H;
    const int V = r->info.vocab;
    float *hn = r->head_h_norm;
    tripi_rmsnorm_f32(hn, h_raw, r->out_norm, (size_t)H, G4_EPS);

    const float sc = r->final_logit_softcap;
    const float rp = (tk->repeat_penalty > 1.0001f) ? tk->repeat_penalty : 1.0f;
    if (sc <= 0.0f) {
        int got = g4_dispatch_emb_topk(r, hn, tk->top_k, tk->repeat_penalty,
                                       tk->recent_ids, tk->n_recent,
                                       tk->out_ids, tk->out_vals);
        if (got <= 0) return -1;
        tk->n_out = got;
        return 0;
    }

    if (rp <= 1.0001f || !tk->recent_ids || tk->n_recent <= 0) {
        /* Monotone softcap preserves top-k membership exactly without repeat penalty */
        int got = g4_dispatch_emb_topk(r, hn, tk->top_k, 1.0f, NULL, 0,
                                       tk->out_ids, tk->out_vals);
        if (got <= 0) return -1;
        g4_apply_softcap_vec(tk->out_vals, got, sc);
        g4_sort_topk_desc(tk->out_ids, tk->out_vals, got);
        tk->n_out = got;
        return 0;
    }

    /* Deduplicate up to 64 recent IDs (matching tripi_*_fp32_topk window) so repeat penalty applies AFTER softcap */
    int32_t rec_sorted[64];
    int n_rec = 0;
    {
        int look = (tk->n_recent > 64) ? 64 : tk->n_recent;
        int32_t tmp[64];
        for (int i = 0; i < look; i++) tmp[i] = tk->recent_ids[tk->n_recent - look + i];
        for (int i = 1; i < look; i++) {
            int32_t x = tmp[i];
            int j = i - 1;
            while (j >= 0 && tmp[j] > x) { tmp[j + 1] = tmp[j]; j--; }
            tmp[j + 1] = x;
        }
        for (int i = 0; i < look; i++) {
            if (tmp[i] >= 0 && tmp[i] < V && (n_rec == 0 || tmp[i] != rec_sorted[n_rec - 1])) {
                rec_sorted[n_rec++] = tmp[i];
            }
        }
    }

    int k_fetch = tk->top_k + n_rec;
    if (k_fetch <= 256) {
        /* Penalized tokens only decrease, so exact post-penalty top-k is guaranteed within unpenalized top-(k + n_rec) */
        int32_t cand_ids[256];
        float   cand_vals[256];
        int got = g4_dispatch_emb_topk(r, hn, k_fetch, 1.0f, NULL, 0, cand_ids, cand_vals);
        if (got <= 0) return -1;
        const float inv_sc = 1.0f / sc;
        for (int i = 0; i < got; i++) {
            float v = sc * tanhf(cand_vals[i] * inv_sc);
            if (g4_id_in_sorted(rec_sorted, n_rec, cand_ids[i])) {
                v = (v > 0.0f) ? (v / rp) : (v * rp);
            }
            cand_vals[i] = v;
        }
        g4_sort_topk_desc(cand_ids, cand_vals, got);
        int n_ret = (tk->top_k < got) ? tk->top_k : got;
        memcpy(tk->out_ids,  cand_ids,  (size_t)n_ret * sizeof(int32_t));
        memcpy(tk->out_vals, cand_vals, (size_t)n_ret * sizeof(float));
        tk->n_out = n_ret;
        return 0;
    }

    /* Rare fallback (top_k + n_rec > 256): exact full softcapped logits + repeat penalty + top-k */
    float *full = (float *)malloc((size_t)V * sizeof(float));
    if (!full) return -1;
    if (g4_compute_full_logits_row(r, h_raw, full) != 0) { free(full); return -1; }
    for (int i = 0; i < n_rec; i++) {
        int32_t id = rec_sorted[i];
        full[id] = (full[id] > 0.0f) ? (full[id] / rp) : (full[id] * rp);
    }
    int n_out = 0;
    int k_want = (tk->top_k < V) ? tk->top_k : V;
    for (int v = 0; v < V; v++) {
        float val = full[v];
        if (n_out < k_want) {
            tk->out_ids[n_out]  = v;
            tk->out_vals[n_out] = val;
            n_out++;
            if (n_out == k_want) g4_sort_topk_desc(tk->out_ids, tk->out_vals, n_out);
        } else if (val > tk->out_vals[k_want - 1] ||
                   (val == tk->out_vals[k_want - 1] && v < tk->out_ids[k_want - 1])) {
            int j = k_want - 1;
            while (j > 0 && (tk->out_vals[j - 1] < val ||
                             (tk->out_vals[j - 1] == val && tk->out_ids[j - 1] > v))) {
                tk->out_vals[j] = tk->out_vals[j - 1];
                tk->out_ids[j]  = tk->out_ids[j - 1];
                j--;
            }
            tk->out_vals[j] = val;
            tk->out_ids[j]  = v;
        }
    }
    if (n_out < k_want) g4_sort_topk_desc(tk->out_ids, tk->out_vals, n_out);
    free(full);
    tk->n_out = n_out;
    return 0;
}

/* 3-way NPU + Mali-G720 GPU + 7x Cortex-A720 argmax LM head (strictly guarded 1 <= m_geom <= 12!) */
static int g4_run_head(TriPiGemma4Runner *r, int m_geom, int n_real,
                       int32_t *out_ids, float *out_logits_opt) {
    if (m_geom < 1 || m_geom > 12 || n_real < 1 || n_real > m_geom) return -1;
    double th0 = mono_sec();
    const int H = r->H;
    const float *va_h = (const float *)r->npu_info.va_h_out;
    if (r->fn_inval) r->fn_inval((void *)va_h, (size_t)m_geom * (size_t)H * sizeof(float));

    if (out_logits_opt) {
        for (int m = 0; m < n_real; m++) {
            float *lg = out_logits_opt + (size_t)m * (size_t)r->info.vocab;
            if (g4_compute_full_logits_row(r, va_h + (size_t)m * (size_t)H, lg) != 0) return -1;
            if (out_ids) {
                int best = 0; float bv = lg[0];
                for (int v = 1; v < r->info.vocab; v++) {
                    if (lg[v] > bv) { bv = lg[v]; best = v; }
                }
                out_ids[m] = best;
            }
        }
        r->stats.head_exec_s += (mono_sec() - th0);
        return 0;
    }

    bool use_cix = (r->head_cix_active && r->head_n_npu[m_geom] < r->info.vocab);
    if (use_cix) {
        r->fn_head_launch(va_h, r->out_norm, G4_EPS, m_geom);
    }

    int rc = g4_exec_graph(r, TRIPI_G4_GRAPH_HEAD, m_geom, 0, NULL);

    float gpu_max[12], cpu_max[12];
    int32_t gpu_id[12], cpu_id[12];
    for (int i = 0; i < 12; i++) { gpu_max[i] = -3.4e38f; cpu_max[i] = -3.4e38f; gpu_id[i] = -1; cpu_id[i] = -1; }
    if (use_cix) {
        double gms = 0.0, cms = 0.0;
        if (r->spec_profile) tripi_spec_prefill_phase_push_now(r->spec_profile, TRIPI_SPF_PHASE_SYNC);
        r->fn_head_wait(m_geom, gpu_max, gpu_id, cpu_max, cpu_id, &gms, &cms);
        if (r->spec_profile) tripi_spec_prefill_phase_pop_now(r->spec_profile, TRIPI_SPF_PHASE_SYNC);
    }
    if (rc != 0) return rc;

    const float *ho = (const float *)r->npu_info.va_head_out;
    if (r->fn_inval) r->fn_inval((void *)ho, 12u * (size_t)m_geom * 4u * sizeof(float));

    /* softcap * tanh(raw / softcap) is strictly monotone in raw; compare raw logits directly. */
    bool gpu_failed = false;
    for (int m = 0; m < n_real; m++) {
        float best_raw = -INFINITY;
        int32_t best_id = 0;
        for (int t = 0; t < 12; t++) {
            const float *p = ho + ((size_t)t * (size_t)m_geom + (size_t)m) * 4u;
            float raw = p[0];
            if (t == 0 || raw > best_raw) {
                best_raw = raw; best_id = (int32_t)p[1];
            }
        }
        if (use_cix && r->head_splits[m_geom].gpu_N > 0 && gpu_id[m] < 0) {
            /* P0-3: GPU head failed; fall back to full-vocab CPU scan instead of partial slice. */
            gpu_failed = true;
            float *full_lg = (float *)malloc((size_t)r->info.vocab * sizeof(float));
            if (!full_lg) return -1;
            int frc = g4_compute_full_logits_row(r, va_h + (size_t)m * (size_t)H, full_lg);
            if (frc != 0) {
                free(full_lg);
                return frc;
            }
            int32_t fb_id = 0;
            float fb_v = full_lg[0];
            for (int v = 1; v < r->info.vocab; v++) {
                if (full_lg[v] > fb_v) { fb_v = full_lg[v]; fb_id = v; }
            }
            free(full_lg);
            if (out_ids) out_ids[m] = fb_id;
            continue;
        }
        if (use_cix) {
            if (gpu_id[m] >= 0 && gpu_max[m] > best_raw) {
                best_raw = gpu_max[m]; best_id = gpu_id[m];
            }
            if (cpu_id[m] >= 0 && cpu_max[m] > best_raw) {
                best_raw = cpu_max[m]; best_id = cpu_id[m];
            }
        }
        if (out_ids) out_ids[m] = best_id;
    }
    if (use_cix && r->head_splits[m_geom].gpu_N > 0 && !gpu_failed) {
        r->stats.gpu_head_dispatches++;
    }
    r->stats.head_exec_s += (mono_sec() - th0);
    return 0;
}

/* Map logical half-open range [pos_start, pos_end) onto 0..2 disjoint sorted physical
 * row spans [out_lo[k], out_hi[k]) in [0, ring). Matches gattn_kvd_f16::_g4_row exactly. */
static int g4_kv_dirty_spans(int32_t pos_start, int32_t pos_end, int32_t ring, int32_t sink,
                             int32_t out_lo[2], int32_t out_hi[2]) {
    if (ring <= 0 || pos_end <= pos_start) return 0;
    if (pos_start < 0) {
        out_lo[0] = 0;
        out_hi[0] = ring;
        return 1;
    }
    int64_t cnt64 = (int64_t)pos_end - (int64_t)pos_start;
    if (sink <= 0 || sink >= ring) {
        if (cnt64 >= (int64_t)ring) {
            out_lo[0] = 0;
            out_hi[0] = ring;
            return 1;
        }
        int32_t cnt = (int32_t)cnt64;
        int32_t r0  = pos_start % ring;
        if (r0 + cnt <= ring) {
            out_lo[0] = r0;
            out_hi[0] = r0 + cnt;
            return 1;
        }
        out_lo[0] = 0;
        out_hi[0] = (r0 + cnt) - ring;
        out_lo[1] = r0;
        out_hi[1] = ring;
        return 2;
    }
    const int32_t rrec = ring - sink;
    if (pos_end <= sink) {
        out_lo[0] = pos_start;
        out_hi[0] = pos_end;
        return 1;
    }
    if (pos_start < sink) {
        int64_t rcnt64 = (int64_t)pos_end - (int64_t)sink;
        out_lo[0] = pos_start;
        out_hi[0] = (rcnt64 >= (int64_t)rrec) ? ring : pos_end;
        return 1;
    }
    if (cnt64 >= (int64_t)rrec) {
        out_lo[0] = sink;
        out_hi[0] = ring;
        return 1;
    }
    int32_t cnt = (int32_t)cnt64;
    int32_t off = (pos_start - sink) % rrec;
    if (off + cnt <= rrec) {
        out_lo[0] = sink + off;
        out_hi[0] = sink + off + cnt;
        return 1;
    }
    out_lo[0] = sink;
    out_hi[0] = sink + (off + cnt) - rrec;
    out_lo[1] = sink + off;
    out_hi[1] = ring;
    return 2;
}

#ifdef TRIPI_G4_UNIT_TEST
int tripi_g4_test_kv_dirty_spans(int32_t pos_start, int32_t pos_end, int32_t ring, int32_t sink,
                                 int32_t out_lo[2], int32_t out_hi[2]) {
    return g4_kv_dirty_spans(pos_start, pos_end, ring, sink, out_lo, out_hi);
}
#endif

static void g4_subtract_interval(int32_t *lo, int32_t *hi, int32_t wlo, int32_t whi) {
    if (*lo >= *hi || wlo >= whi) return;
    if (whi <= *lo || wlo >= *hi) return;
    if (wlo <= *lo && whi >= *hi) {
        *lo = 0;
        *hi = 0;
    } else if (wlo <= *lo) {
        *lo = whi;
    } else if (whi >= *hi) {
        *hi = wlo;
    } else {
        if (wlo - *lo >= *hi - whi) *hi = wlo;
        else                        *lo = whi;
    }
    if (*lo >= *hi) {
        *lo = 0;
        *hi = 0;
    }
}

static void g4_invalidate_live_prefix(TriPiGemma4Runner *r) {
    if (!r) return;
    memset(r->live_prefix_tag, 0, sizeof(r->live_prefix_tag));
    memset(r->live_prefix_lo,  0, sizeof(r->live_prefix_lo));
    memset(r->live_prefix_hi,  0, sizeof(r->live_prefix_hi));
}

static void g4_mark_live_kv_written(TriPiGemma4Runner *r, int32_t pos_start, int32_t n_written, int32_t n_real) {
    if (!r || n_written <= 0) return;
    G4SlotState *act = (r->active_slot >= 0 && r->active_slot < TRIPI_G4_MAX_SLOTS)
                     ? &r->slots[r->active_slot] : NULL;
    for (int l = 0; l < r->own_lim && l < G4_MAX_KV_LAYERS; l++) {
        bool is_swa = (r->is_swa[l] != 0);
        int32_t ring = is_swa ? r->info.local_kv_ring : r->info.global_kv_ring;
        int32_t sink = is_swa ? 0 : r->info.global_kv_sinks;
        int32_t slo[2], shi[2];
        int ns = g4_kv_dirty_spans(pos_start, pos_start + n_written, ring, sink, slo, shi);
        for (int s = 0; s < ns; s++) {
            if (r->live_prefix_tag[l] != 0u) {
                g4_subtract_interval(&r->live_prefix_lo[l], &r->live_prefix_hi[l], slo[s], shi[s]);
                if (r->live_prefix_lo[l] >= r->live_prefix_hi[l]) r->live_prefix_tag[l] = 0u;
            }
            if (act && act->prefix_tag != 0u) {
                g4_subtract_interval(&act->prefix_lo[l], &act->prefix_hi[l], slo[s], shi[s]);
            }
        }
    }
    if (n_real != n_written || pos_start < r->active_synced_pos) {
        r->active_kv_dirty_full = true;
    }
}

/* Exact Bounded-KV FP16 RoPE rebase at quiescent device boundary (own_lim SWA + global rings).
 * Preserves global permanent sinks [0..64) and recent (global_win - sinks) global + w_swa local tokens. */
static int32_t g4_rebase_bounded_kv(TriPiGemma4Runner *r, int32_t pos) {
    const int32_t W_glo = r->info.global_kv_window;
    const int32_t S_glo = r->info.global_kv_sinks;
    if (W_glo <= 0 || pos <= W_glo) return pos;
    const int32_t keep_glo = W_glo - S_glo;
    const int32_t keep_loc = r->w_swa;
    const int32_t shift = pos - W_glo;
    double tr0 = mono_sec();

    /* Exact inverse RoPE angles R(-shift): cos(shift * w_j), -sin(shift * w_j) */
    float cos_loc[128], sin_loc[128];
    double theta_loc = (double)r->npu_info.rope_theta_local;
    for (int j = 0; j < 128; j++) {
        double ang = (double)shift / pow(theta_loc, (double)(2 * j) / 256.0);
        cos_loc[j] = (float)cos(ang);
        sin_loc[j] = (float)(-sin(ang));
    }

    float cos_glo[256], sin_glo[256];
    double theta_glo = (double)r->npu_info.rope_theta_global;
    for (int j = 0; j < 256; j++) {
        if (j < 64) {
            double ang = (double)shift / pow(theta_glo, (double)(2 * j) / 512.0);
            cos_glo[j] = (float)cos(ang);
            sin_glo[j] = (float)(-sin(ang));
        } else {
            cos_glo[j] = 1.0f;
            sin_glo[j] = 0.0f;
        }
    }

    const int32_t local_ring  = r->info.local_kv_ring;
    const int32_t global_ring = r->info.global_kv_ring;
    const size_t loc_row_elems = (size_t)r->nkv * (size_t)r->hd_swa;
    const size_t loc_rb        = loc_row_elems * sizeof(uint16_t);
    const size_t loc_total_b   = (size_t)local_ring * loc_rb;
    for (int l = 0; l < r->own_lim; l++) {
        uintptr_t kva = (uintptr_t)r->npu_info.va_kv_k[l];
        uintptr_t vva = (uintptr_t)r->npu_info.va_kv_v[l];
        if (!kva || !vva) continue;
        bool is_swa = (r->is_swa[l] != 0);
        if (is_swa) {
            /* Un-rotate recent [pos - w_swa .. pos) into slots [0 .. w_swa), then place at [W_glo - w_swa .. W_glo) mod ring */
            if (r->fn_rebase_f16) {
                r->fn_rebase_f16(kva, vva, r->nkv, r->hd_swa, local_ring, 0, pos, keep_loc, cos_loc, sin_loc);
            }
            if (r->fn_inval) { r->fn_inval((void *)kva, loc_total_b); r->fn_inval((void *)vva, loc_total_b); }
            memcpy(r->rebase_tmp_k, (const void *)kva, (size_t)keep_loc * loc_rb);
            memcpy(r->rebase_tmp_v, (const void *)vva, (size_t)keep_loc * loc_rb);
            uint16_t *kd = (uint16_t *)kva;
            uint16_t *vd = (uint16_t *)vva;
            for (int i = 0; i < keep_loc; i++) {
                int dr = (W_glo - keep_loc + i) % local_ring;
                memcpy(kd + (size_t)dr * loc_row_elems, r->rebase_tmp_k + (size_t)i * loc_row_elems, loc_rb);
                memcpy(vd + (size_t)dr * loc_row_elems, r->rebase_tmp_v + (size_t)i * loc_row_elems, loc_rb);
            }
            if (r->fn_clean) { r->fn_clean((void *)kva, loc_total_b); r->fn_clean((void *)vva, loc_total_b); }
        } else {
            if (r->fn_rebase_f16) {
                r->fn_rebase_f16(kva, vva, r->nkv, r->hd_glob, global_ring, S_glo, pos, keep_glo, cos_glo, sin_glo);
            }
        }
    }

    r->phys_offset += shift;
    r->n_rebases++;
    r->stats.n_rebases++;
    r->active_kv_dirty_full = true;
    g4_invalidate_live_prefix(r);
    if (r->active_slot >= 0 && r->active_slot < TRIPI_G4_MAX_SLOTS) {
        G4SlotState *act = &r->slots[r->active_slot];
        act->prefix_tag = 0u;
        memset(act->prefix_lo, 0, sizeof(act->prefix_lo));
        memset(act->prefix_hi, 0, sizeof(act->prefix_hi));
    }
    for (int l = 0; l < r->own_lim; l++) {
        r->kv_min_pos[l] = tripi_g4_rebase_kv_min_pos(
            r->kv_min_pos[l], shift, S_glo, r->is_swa[l] != 0);
    }
    tripi_npu_g4_set_kv_min_pos(r->npu, r->kv_min_pos, r->own_lim);
    r->stats.rebase_s += (mono_sec() - tr0);
    return W_glo;
}

static int g4_maybe_rebase(TriPiGemma4Runner *r, int max_upcoming_chunk, int max_spec_w, int lookahead) {
    if (r->info.global_kv_window <= 0) return 0;
    int32_t lim = r->rebase_limit;
    if (lim <= r->info.global_kv_window + 64) lim = r->info.global_kv_window + 64;
    if (lim > r->info.tmax_rope - 64) lim = r->info.tmax_rope - 64;
    int64_t eff_end = (int64_t)r->phys_pos + (int64_t)r->mkkv_rope_shift +
                      (int64_t)max_upcoming_chunk + (int64_t)max_spec_w + (int64_t)lookahead;
    if (eff_end >= (int64_t)lim) {
        if (r->mkkv_rope_shift > 0 || r->mkkv_doc_bias_len > 0) {
            /* Sculpted MKKV must never rebase mid-request (bounded at preflight). */
            return -1;
        }
        r->phys_pos = g4_rebase_bounded_kv(r, r->phys_pos);
    }
    return 0;
}

static double g4_est_kv_chunk_ms(int m, int pos) {
    double v0, v240, v480, v1008;
    switch (m) {
        case 1:  v0 = 9.70;  v240 = 10.24; v480 = 10.50; v1008 = 10.76; break;
        case 4:  v0 = 10.46; v240 = 11.87; v480 = 13.28; v1008 = 14.11; break;
        case 8:  v0 = 12.37; v240 = 15.21; v480 = 17.99; v1008 = 19.73; break;
        case 12: v0 = 16.66; v240 = 21.50; v480 = 26.73; v1008 = 29.46; break;
        case 24: v0 = 27.27; v240 = 35.65; v480 = 43.94; v1008 = 48.95; break;
        case 48: v0 = 46.49; v240 = 62.89; v480 = 79.54; v1008 = 88.73; break;
        default: v0 = 10.0 + 0.8 * m; v240 = 11.0 + 1.1 * m; v480 = 12.0 + 1.4 * m; v1008 = 13.0 + 1.6 * m; break;
    }
    if (pos <= 240) return v0 + (v240 - v0) * ((double)pos / 240.0);
    if (pos <= 480) return v240 + (v480 - v240) * ((double)(pos - 240) / 240.0);
    return v480 + (v1008 - v480) * ((double)(pos - 480) / 528.0);
}

int tripi_gemma4_plan_kv_chunks(const TriPiGemma4Runner *r, int n_tokens, int pos0, int max_pm,
                                bool use_cont, int *out_chunks, int max_chunks) {
    if (!r || n_tokens <= 0 || !out_chunks || max_chunks <= 0) return -1;
    int cand[16], nc = 0;
    for (int i = 0; i < r->n_avail_geoms; i++) {
        int gm = r->avail_geoms[i];
        if (gm <= max_pm && tripi_npu_g4_has_graph(r->npu, TRIPI_G4_GRAPH_KV_ONLY_15L, gm)) {
            cand[nc++] = gm;
        }
    }
    if (nc == 0) return -1;

    int out_n = 0;
    int c0 = 0;
    bool has48 = false;
    for (int i = 0; i < nc; i++) if (cand[i] == 48) has48 = true;
    if (has48) {
        while ((n_tokens - c0) > 96) {
            if (out_n >= max_chunks) return -1;
            out_chunks[out_n++] = 48;
            c0 += 48;
        }
    }
    int rem = n_tokens - c0;
    if (rem <= 0) return out_n;

    double dp[112];
    int nxt_g[112];
    if (rem >= 112) {
        while (c0 < n_tokens) {
            if (out_n >= max_chunks) return -1;
            int pick = cand[nc - 1];
            for (int i = nc - 1; i >= 0; i--) {
                if (n_tokens - c0 >= cand[i]) { pick = cand[i]; break; }
            }
            out_chunks[out_n++] = pick;
            c0 += (pick < (n_tokens - c0)) ? pick : (n_tokens - c0);
        }
        return out_n;
    }

    for (int i = 0; i <= rem; i++) { dp[i] = 1e18; nxt_g[i] = 1; }
    dp[rem] = use_cont ? 24.8 : 32.2;
    if (use_cont && rem >= 1) {
        dp[rem - 1] = 32.2;
        nxt_g[rem - 1] = -1; /* standalone full M=1 tail */
    }
    for (int i = rem - 1; i >= 0; i--) {
        int p = pos0 + c0 + i;
        double best_c = dp[i];
        int best_g = nxt_g[i];
        for (int ci = 0; ci < nc; ci++) {
            int gm = cand[ci];
            if (use_cont && i == rem - 1) continue;
            int a = (gm < rem - i) ? gm : (rem - i);
            if (a <= 0) continue;
            double cost = g4_est_kv_chunk_ms(gm, p) + dp[i + a];
            if (cost < best_c) { best_c = cost; best_g = gm; }
        }
        dp[i] = best_c;
        nxt_g[i] = best_g;
    }

    int idx = 0;
    while (idx < rem) {
        if (out_n >= max_chunks) return -1;
        int gm = nxt_g[idx];
        if (gm < 0) {
            out_chunks[out_n++] = -1;
            break;
        }
        out_chunks[out_n++] = gm;
        int a = (gm < rem - idx) ? gm : (rem - idx);
        idx += a;
    }
    return out_n;
}

static int g4_pick_full_geom(const TriPiGemma4Runner *r, int rem, bool need_head) {
    int cap = need_head ? 12 : r->info.max_m;
    if (cap >= 48 && rem >= 36 && tripi_npu_g4_has_graph(r->npu, TRIPI_G4_GRAPH_FULL_35L, 48)) return 48;
    if (cap >= 24 && rem >= 18 && tripi_npu_g4_has_graph(r->npu, TRIPI_G4_GRAPH_FULL_35L, 24)) return 24;
    if (cap >= 12 && rem >= 9 && rem != 16 && tripi_npu_g4_has_graph(r->npu, TRIPI_G4_GRAPH_FULL_35L, 12)) return 12;
    if (cap >= 8  && rem >= 5 && tripi_npu_g4_has_graph(r->npu, TRIPI_G4_GRAPH_FULL_35L, 8)) return 8;
    if (cap >= 4  && rem >= 2 && tripi_npu_g4_has_graph(r->npu, TRIPI_G4_GRAPH_FULL_35L, 4)) return 4;
    for (int i = r->n_avail_geoms - 1; i >= 0; i--) {
        int gm = r->avail_geoms[i];
        if (gm <= cap && gm <= rem && tripi_npu_g4_has_graph(r->npu, TRIPI_G4_GRAPH_FULL_35L, gm)) return gm;
    }
    return 1;
}

static int g4_pick_verify_geom(const TriPiGemma4Runner *r, int m_ver) {
    for (int i = 0; i < r->n_avail_geoms; i++) {
        int gm = r->avail_geoms[i];
        if (gm >= m_ver && gm <= 12 &&
            tripi_npu_g4_has_graph(r->npu, TRIPI_G4_GRAPH_FULL_35L, gm) &&
            tripi_npu_g4_has_graph(r->npu, TRIPI_G4_GRAPH_HEAD, gm)) return gm;
    }
    return -1;
}

static void g4_gather_aux_rows(TriPiGemma4Runner *r, int n_rows, float *dst) {
    if (!dst || n_rows <= 0 || r->info.n_aux_layers <= 0) return;
    TriPiSpecPrefillProfile *prof = r->spec_profile;
    if (prof) tripi_spec_prefill_phase_push_now(prof, TRIPI_SPF_PHASE_AUX_CAPTURE);
    const int na = r->info.n_aux_layers;
    const int H  = r->H;
    if (r->fn_gather_aux) {
        uintptr_t vas[8];
        int32_t rows[48];
        for (int i = 0; i < na; i++) vas[i] = (uintptr_t)r->npu_info.va_aux[i];
        for (int m = 0; m < n_rows; m++) rows[m] = m;
        r->fn_gather_aux(dst, vas, na, H, rows, n_rows);
    } else {
        for (int m = 0; m < n_rows; m++) {
            for (int a = 0; a < na; a++) {
                const float *src = (const float *)r->npu_info.va_aux[a] + (size_t)m * (size_t)H;
                memcpy(dst + ((size_t)m * (size_t)na + (size_t)a) * (size_t)H, src, (size_t)H * sizeof(float));
            }
        }
    }
    if (prof) tripi_spec_prefill_phase_pop_now(prof, TRIPI_SPF_PHASE_AUX_CAPTURE);
}

/* Execute body graph when va_x_in and va_ple_in are already staged for m_geom rows. */
static int g4_run_body_prestaged(TriPiGemma4Runner *r, int n_real, int m_geom,
                                 bool kv_only, bool capture_aux, float *out_aux) {
    if (n_real <= 0 || n_real > m_geom || m_geom > 48) return -1;
    if (g4_maybe_rebase(r, m_geom, 12, 32) != 0) return -1;

    int32_t pos_before = r->phys_pos;
    int body_kind = kv_only ? TRIPI_G4_GRAPH_KV_ONLY_15L : TRIPI_G4_GRAPH_FULL_35L;
    int rc = g4_exec_graph(r, body_kind, m_geom, (uint32_t)pos_before, NULL);
    if (rc != 0) {
        g4_invalidate_live_prefix(r);
        r->active_kv_dirty_full = true;
        return rc;
    }

    g4_mark_live_kv_written(r, pos_before, m_geom, n_real);

    if (kv_only) r->stats.kv_only_chunks++;
    else {
        r->stats.full_chunks++;
        r->last_h_row_idx = (n_real > 0) ? (n_real - 1) : 0;
    }

    if (!kv_only && capture_aux && out_aux) {
        g4_gather_aux_rows(r, n_real, out_aux);
    }
    return 0;
}

/* Execute one full or KV-only chunk (handles padding + PLE + graph execution + optional aux capture) */
static int g4_run_chunk(TriPiGemma4Runner *r, const int32_t *ids, const float *embeds_opt,
                        int n_real, int m_geom, bool kv_only, bool capture_aux, float *out_aux) {
    if (n_real <= 0 || n_real > m_geom || m_geom > 48) return -1;
    if (g4_maybe_rebase(r, m_geom, 12, 32) != 0) return -1;

    int32_t pad_ids[48];
    for (int i = 0; i < n_real; i++) pad_ids[i] = ids[i];
    for (int i = n_real; i < m_geom; i++) pad_ids[i] = ids[n_real - 1];

    if (g4_stage_tokens(r, pad_ids, embeds_opt, m_geom, n_real, true) != 0) return -1;

    int ple_kind = (kv_only && tripi_npu_g4_has_graph(r->npu, TRIPI_G4_GRAPH_PLE_KV, m_geom))
                 ? TRIPI_G4_GRAPH_PLE_KV : TRIPI_G4_GRAPH_PLE;
    int rc = g4_exec_graph(r, ple_kind, m_geom, 0, NULL);
    if (rc != 0) return rc;

    return g4_run_body_prestaged(r, n_real, m_geom, kv_only, capture_aux, out_aux);
}

TriPiGemma4Runner *tripi_gemma4_open(const char *npu_cache_dir, const TriPiGguf *gguf,
                                     const char *spv_dir, bool allow_split,
                                     char *err_buf, size_t err_cap) {
    if (!npu_cache_dir || !npu_cache_dir[0] || !gguf) {
        set_err(err_buf, err_cap, "invalid arguments to tripi_gemma4_open");
        return NULL;
    }
    double t0 = mono_sec();

    /* Prefer 4-complex split bundle when allowed and present; fall back to standalone tripi_gemma4.tnpu */
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    TriPiNpuGemma4 *npu = NULL;
    const char *sp_env = getenv("TRIPI_G4_SPLIT");
    if (allow_split && (!sp_env || atoi(sp_env) != 0)) {
        char sp[1024];
        struct stat st;
        snprintf(sp, sizeof(sp), "%s/tripi_gemma4_split.tnpu", npu_cache_dir);
        if (stat(sp, &st) == 0 && S_ISREG(st.st_mode)) {
            npu = tripi_npu_g4_open_file(npu_cache_dir, "tripi_gemma4_split.tnpu", err_buf, err_cap);
        }
    }
    if (!npu) {
        char base_err[256] = {0};
        npu = tripi_npu_g4_open_file(npu_cache_dir, "tripi_gemma4.tnpu", base_err, sizeof(base_err));
        if (npu) {
            if (err_buf && err_cap > 0) err_buf[0] = '\0';
        } else if (!err_buf || !err_buf[0]) {
            set_err(err_buf, err_cap, "%s", base_err);
        }
    }
    if (!npu) return NULL;

    TriPiGemma4Runner *r = (TriPiGemma4Runner *)calloc(1, sizeof(TriPiGemma4Runner));
    if (!r) { tripi_npu_g4_close(npu); set_err(err_buf, err_cap, "OOM"); return NULL; }
    r->npu = npu;
    r->active_slot = -1;
    r->active_kv_dirty_full = true;
    {
        const char *bh = getenv("TRIPI_G4_BATCH_HEAD");
        const char *bp = getenv("TRIPI_G4_BATCH_PLE");
        const char *kt = getenv("TRIPI_G4_KV_THREADS");
        r->batch_head_enabled = (!bh || !bh[0] || atoi(bh) != 0);
        r->batch_ple_enabled  = (!bp || !bp[0] || atoi(bp) != 0);
        r->kv_threads_cfg     = (kt && kt[0]) ? atoi(kt) : 0;
    }
    tripi_npu_g4_info(npu, &r->npu_info);
    r->rebase_limit = G4_REBASE_DEF;

    /* Populate runtime model geometry from TNPU0003/TNPU0004 info */
    r->nl                  = r->npu_info.nl;
    r->H                   = r->npu_info.H;
    r->PLE                 = r->npu_info.PLE;
    r->nh                  = r->npu_info.NH;
    r->nkv                 = r->npu_info.NKV;
    r->ff                  = r->npu_info.FF;
    r->ff_double_wide      = r->npu_info.ff_double_wide;
    r->own_lim             = r->npu_info.own_lim > 0 ? r->npu_info.own_lim : r->npu_info.n_kv_layers;
    r->swa_stride          = r->npu_info.swa_stride > 0 ? r->npu_info.swa_stride : 5;
    r->kv_src_swa          = r->npu_info.kv_src_swa;
    r->kv_src_glob         = r->npu_info.kv_src_glob;
    r->vsame_glob          = r->npu_info.vsame_glob;
    r->w_swa               = r->npu_info.w_swa > 0 ? r->npu_info.w_swa : 512;
    r->hd_swa              = r->npu_info.hd_swa > 0 ? r->npu_info.hd_swa : 256;
    r->hd_glob             = r->npu_info.hd_glob > 0 ? r->npu_info.hd_glob : 512;
    r->final_logit_softcap = r->npu_info.final_logit_softcap;
    r->n_weights           = r->nl * 6 + 1;

    if (r->nl <= 0 || r->nl > G4_MAX_NL || r->H <= 0 || (r->H % 32) != 0 ||
        r->PLE <= 0 || r->nh <= 0 || r->nkv <= 0 || (r->nh % r->nkv) != 0 ||
        r->own_lim <= 0 || r->own_lim > r->nl || r->own_lim > G4_MAX_KV_LAYERS) {
        set_err(err_buf, err_cap, "invalid Gemma-4 bundle geometry nl=%d H=%d PLE=%d NH=%d NKV=%d own=%d",
                r->nl, r->H, r->PLE, r->nh, r->nkv, r->own_lim);
        tripi_gemma4_close(r);
        return NULL;
    }
    for (int l = 0; l < r->nl; l++) {
        if (r->npu_info.swa_mask != 0ULL) {
            r->is_swa[l] = ((r->npu_info.swa_mask >> l) & 1ULL) ? 1u : 0u;
        } else {
            r->is_swa[l] = ((l % r->swa_stride) != (r->swa_stride - 1)) ? 1u : 0u;
        }
    }

    /* Populate static info + exact FP16 Bounded-KV payload */
    r->info.nl                  = r->nl;
    r->info.H                   = r->H;
    r->info.PLE                 = r->PLE;
    r->info.vocab               = r->npu_info.vocab;
    r->info.NH                  = r->nh;
    r->info.NKV                 = r->nkv;
    r->info.FF                  = r->ff;
    r->info.ff_double_wide      = r->ff_double_wide;
    r->info.own_lim             = r->own_lim;
    r->info.swa_stride          = r->swa_stride;
    r->info.kv_src_swa          = r->kv_src_swa;
    r->info.kv_src_glob         = r->kv_src_glob;
    r->info.vsame_glob          = r->vsame_glob;
    r->info.w_swa               = r->w_swa;
    r->info.hd_swa              = r->hd_swa;
    r->info.hd_glob             = r->hd_glob;
    r->info.max_ctx             = r->npu_info.max_ctx;
    r->info.final_logit_softcap = r->final_logit_softcap;
    r->info.max_m               = r->npu_info.max_m;
    r->info.ple_rows            = r->npu_info.ple_rows;
    r->info.global_kv_window    = r->npu_info.global_kv_window;
    r->info.global_kv_sinks     = r->npu_info.global_kv_sinks;
    r->info.local_kv_ring       = r->npu_info.local_kv_ring;
    r->info.global_kv_ring      = r->npu_info.global_kv_ring;
    r->info.tmax_rope           = r->npu_info.tmax_rope;
    r->info.n_aux_layers        = r->npu_info.n_aux_layers;
    r->info.is_split            = (r->npu_info.is_split != 0);
    r->info.npu_wbuf_bytes      = r->npu_info.wbuf_bytes;
    r->info.npu_open_s          = r->npu_info.load_s;
    r->info.npu_gm_preload_s    = r->npu_info.gm_preload_s;
    for (int i = 0; i < 8; i++) r->info.aux_layers[i] = r->npu_info.aux_layers[i];
    {
        uint64_t n_own_swa = 0, n_own_glob = 0;
        for (int l = 0; l < r->own_lim; l++) {
            if (r->is_swa[l]) n_own_swa++;
            else              n_own_glob++;
        }
        r->info.kv_payload_bytes =
            n_own_swa  * 2ULL * (uint64_t)r->info.local_kv_ring  * (uint64_t)r->nkv * (uint64_t)r->hd_swa  * 2ULL +
            n_own_glob * 2ULL * (uint64_t)r->info.global_kv_ring * (uint64_t)r->nkv * (uint64_t)r->hd_glob * 2ULL;
    }

    static const int cand_m[14] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 24, 48 };
    for (int i = 0; i < 14; i++) {
        if (tripi_npu_g4_has_graph(npu, TRIPI_G4_GRAPH_FULL_35L, cand_m[i])) {
            r->avail_geoms[r->n_avail_geoms++] = cand_m[i];
        }
    }

    /* Bind GGUF token embeddings, PLE token table, and output_norm */
    const TriPiGgufTensor *emb = tripi_gguf_find_tensor(gguf, "token_embd.weight");
    const TriPiGgufTensor *ple = tripi_gguf_find_tensor(gguf, "per_layer_token_embd.weight");
    const TriPiGgufTensor *on  = tripi_gguf_find_tensor(gguf, "output_norm.weight");
    if (!emb || !ple || !on || !emb->ptr || !ple->ptr || r->info.vocab <= 0 ||
        tripi_gguf_tensor_eff_ndims(emb) != 2u || tripi_gguf_tensor_eff_ndims(ple) != 2u ||
        emb->dims[0] != (uint64_t)r->H || emb->dims[1] != (uint64_t)r->info.vocab ||
        ple->dims[1] != (uint64_t)r->info.vocab ||
        ple->dims[0] < (uint64_t)(r->nl * r->PLE) || ple->dims[0] > (uint64_t)INT32_MAX ||
        !tripi_v4_row_type_supported(emb->ggml_type, r->H) ||
        !tripi_v4_row_type_supported(ple->ggml_type, (int)ple->dims[0])) {
        set_err(err_buf, err_cap, "Gemma-4 requires valid supported-quant token_embd, per_layer_token_embd, and output_norm matching bundle H=%d vocab=%d", r->H, r->info.vocab);
        tripi_gemma4_close(r);
        return NULL;
    }
    {
        uint32_t e_bs = 0, e_tb = 0, p_bs = 0, p_tb = 0;
        if (tripi_ggml_type_info(emb->ggml_type, NULL, &e_bs, &e_tb) != 0 || e_bs == 0 ||
            tripi_ggml_type_info(ple->ggml_type, NULL, &p_bs, &p_tb) != 0 || p_bs == 0 ||
            emb->nbytes < (uint64_t)r->info.vocab * ((uint64_t)r->H / e_bs) * e_tb ||
            ple->nbytes < (uint64_t)r->info.vocab * (ple->dims[0] / p_bs) * p_tb) {
            set_err(err_buf, err_cap, "Gemma-4 embedding tensor storage size mismatch");
            tripi_gemma4_close(r);
            return NULL;
        }
    }
    r->emb_ptr      = emb->ptr;
    r->emb_type     = emb->ggml_type;
    r->ple_tok_ptr  = ple->ptr;
    r->ple_tok_type = ple->ggml_type;
    r->ple_tok_cols = (int32_t)ple->dims[0];
    r->out_norm     = (float *)aligned64_alloc((size_t)r->H * sizeof(float));
    size_t on_n = 0;
    float *on_f = tripi_gguf_alloc_f32(gguf, "output_norm.weight", &on_n);
    if (!r->out_norm || !on_f || on_n < (size_t)r->H) {
        free(on_f);
        set_err(err_buf, err_cap, "failed to read output_norm.weight");
        tripi_gemma4_close(r);
        return NULL;
    }
    memcpy(r->out_norm, on_f, (size_t)r->H * sizeof(float));
    free(on_f);

    const size_t loc_tmp_bytes = (size_t)r->info.local_kv_ring * (size_t)r->nkv * (size_t)r->hd_swa * sizeof(uint16_t);
    r->rebase_tmp_k = (uint16_t *)aligned64_alloc(loc_tmp_bytes);
    r->rebase_tmp_v = (uint16_t *)aligned64_alloc(loc_tmp_bytes);
    r->head_h_norm  = (float *)aligned64_alloc(12u * (size_t)r->H * sizeof(float));
    if (!r->rebase_tmp_k || !r->rebase_tmp_v || !r->head_h_norm) {
        set_err(err_buf, err_cap, "OOM scratch");
        tripi_gemma4_close(r);
        return NULL;
    }

    /* Load libtripi_cix.so (required for split mode, optional for standalone NPU-only) */
    if (g4_load_cix_symbols(r, spv_dir, err_buf, err_cap) == 0) {
        /* 7x A720 cooperative pool {9,10,11,5,6,7,8}; cpu0 = NPU host, cpu1 = Vulkan submit */
        r->fn_init_pool(7, NULL);
        if (r->info.is_split) {
            if (g4_setup_split_weights_and_chains(r, npu_cache_dir, gguf, spv_dir, err_buf, err_cap) != 0) {
                tripi_gemma4_close(r);
                return NULL;
            }
        }
    } else if (r->info.is_split) {
        tripi_gemma4_close(r);
        return NULL;
    }

    r->info.load_s = mono_sec() - t0;
    return r;
}

void tripi_gemma4_close(TriPiGemma4Runner *r) {
    if (!r) return;
    if (r->fn_shutdown) r->fn_shutdown();
    if (r->cix_dl) dlclose(r->cix_dl);
    for (int i = 0; i < r->n_chains; i++) free(r->chains[i].steps);
    int n_w = (r->n_weights > 0 && r->n_weights <= G4_MAX_WEIGHTS) ? r->n_weights : G4_MAX_WEIGHTS;
    for (int w = 0; w < n_w; w++) {
        if (r->weights[w].owned && r->weights[w].ptr) free((void *)r->weights[w].ptr);
    }
    if (r->chain_mm) munmap(r->chain_mm, r->chain_mm_sz);
    if (r->head_mm)  munmap(r->head_mm,  r->head_mm_sz);
    free(r->out_norm);
    free(r->rebase_tmp_k);
    free(r->rebase_tmp_v);
    for (int s = 0; s < TRIPI_G4_MAX_SLOTS; s++) {
        tripi_anon_kv_free(r->slots[s].kv_blob, r->slots[s].kv_blob_map_bytes);
        r->slots[s].kv_blob = NULL;
        r->slots[s].kv_blob_bytes = 0u;
        r->slots[s].kv_blob_map_bytes = 0u;
    }
    if (r->kv_exec) {
        tripi_executor_destroy(r->kv_exec);
        r->kv_exec = NULL;
    }
    free(r->batch_h_buf);
    free(r->batch_x_buf);
    free(r->batch_ple_buf);
    free(r->head_h_norm);
    if (r->npu) tripi_npu_g4_close(r->npu);
    free(r);
}

void tripi_gemma4_info(const TriPiGemma4Runner *r, TriPiGemma4Info *out) {
    if (r && out) *out = r->info;
}

void tripi_gemma4_stats(const TriPiGemma4Runner *r, TriPiGemma4Stats *out) {
    if (!r || !out) return;
    *out = r->stats;
    if (r->npu) {
        TriPiNpuMoeStats ns;
        tripi_npu_g4_stats(r->npu, &ns);
        out->npu_jobs_submitted = ns.jobs_submitted;
        out->npu_jobs_completed = ns.jobs_completed;
    }
}

void tripi_gemma4_reset_stats(TriPiGemma4Runner *r) {
    if (!r) return;
    memset(&r->stats, 0, sizeof(r->stats));
    if (r->npu) tripi_npu_g4_reset_stats(r->npu);
}

static void g4_sync_kv_min_pos(TriPiGemma4Runner *r) {
    if (r && r->npu) {
        tripi_npu_g4_set_kv_min_pos(r->npu, r->kv_min_pos, r->own_lim);
    }
}

static void g4_clean_posb_range(TriPiGemma4Runner *r, int32_t bias_words) {
    if (!r || !r->fn_clean || !r->npu_info.va_posb) return;
    size_t words = (size_t)TRIPI_NPU_G4_POSB_BIAS_DATA_OFF;
    if (bias_words > 0) words += (size_t)bias_words;
    r->fn_clean(r->npu_info.va_posb, words * sizeof(int32_t));
}

void tripi_gemma4_clear_attn_sculpt(TriPiGemma4Runner *r) {
    if (!r) return;
    int32_t prev_len = r->mkkv_doc_bias_len;
    r->mkkv_rope_shift   = 0;
    r->mkkv_doc_bias_len = 0;
    if (r->npu) {
        tripi_npu_g4_clear_attn_sculpt(r->npu);
        if (tripi_npu_g4_has_attn_sculpt(r->npu)) {
            g4_clean_posb_range(r, prev_len);
        }
    }
}

int tripi_gemma4_set_attn_sculpt(TriPiGemma4Runner *r, int32_t rope_shift,
                                 const float *doc_bias, int32_t doc_bias_len) {
    if (!r || rope_shift < 0 || doc_bias_len < 0) return -1;
    if (tripi_gemma4_is_quarantined(r)) return -2;
    if (doc_bias_len > 0 && !doc_bias) return -1;
    if (rope_shift == 0 && doc_bias_len == 0) {
        tripi_gemma4_clear_attn_sculpt(r);
        return 0;
    }
    if (!tripi_gemma4_has_attn_sculpt(r)) return -1;
    if (rope_shift >= r->info.global_kv_ring || doc_bias_len > r->info.global_kv_ring) return -1;
    if (r->info.tmax_rope > 64 &&
        (int64_t)r->phys_pos + (int64_t)rope_shift + 17LL > (int64_t)(r->info.tmax_rope - 64)) {
        return -1;
    }
    int32_t prev_len = r->mkkv_doc_bias_len;
    if (tripi_npu_g4_set_attn_sculpt(r->npu, rope_shift, doc_bias, doc_bias_len) != 0) {
        return -1;
    }
    r->mkkv_rope_shift   = rope_shift;
    r->mkkv_doc_bias_len = doc_bias_len;
    int32_t clean_words = (doc_bias_len > prev_len) ? doc_bias_len : prev_len;
    g4_clean_posb_range(r, clean_words);
    return 0;
}

int tripi_gemma4_update_doc_bias(TriPiGemma4Runner *r,
                                 const float *doc_bias, int32_t doc_bias_len) {
    if (!r) return -1;
    return tripi_gemma4_set_attn_sculpt(r, r->mkkv_rope_shift, doc_bias, doc_bias_len);
}

void tripi_gemma4_reset(TriPiGemma4Runner *r) {
    if (!r) return;
    r->phys_pos    = 0;
    r->phys_offset = 0;
    r->n_rebases   = 0;
    r->active_slot = -1;
    r->active_synced_pos    = 0;
    r->active_kv_dirty_full = true;
    g4_invalidate_live_prefix(r);
    memset(r->kv_min_pos, 0, sizeof(r->kv_min_pos));
    r->mkkv_active = false;
    g4_sync_kv_min_pos(r);
    tripi_gemma4_clear_attn_sculpt(r);
}

static size_t g4_layer_kv_bytes(const TriPiGemma4Runner *r, int l);

double tripi_gemma4_rope_theta_global(const TriPiGemma4Runner *r) {
    if (r && r->npu_info.rope_theta_global > 1.0f) {
        return (double)r->npu_info.rope_theta_global;
    }
    return 1000000.0;
}

int tripi_gemma4_global_rope_dim(const TriPiGemma4Runner *r) {
    if (r && r->hd_glob > 0) {
        return r->hd_glob / 4;
    }
    return 128;
}

int32_t tripi_gemma4_own_lim(const TriPiGemma4Runner *r) {
    return r ? r->own_lim : 0;
}

uint64_t tripi_gemma4_global_layer_mask(const TriPiGemma4Runner *r) {
    if (!r || r->own_lim <= 0) return 0ULL;
    int32_t lim = (r->own_lim < G4_MAX_NL) ? r->own_lim : G4_MAX_NL;
    uint64_t mask = 0ULL;
    for (int32_t l = 0; l < lim && l < 64; l++) {
        if (r->is_swa[l] == 0u) mask |= (1ULL << (unsigned)l);
    }
    return mask;
}

void tripi_gemma4_set_mkkv_export_hook(TriPiGemma4Runner *r,
                                       void (*fn)(void *ctx),
                                       void *ctx) {
    if (!r) return;
    r->mkkv_export_hook     = fn;
    r->mkkv_export_hook_ctx = ctx;
}

typedef struct {
    const TriPiMkkvLayerView *lv;
    uint32_t                  n_tokens;
    uint16_t                  n_kv_heads;
    uint16_t                 *kd;
    uint16_t                 *vd;
    int32_t                   ring_cap;
    int32_t                   pos_offset;
    int64_t                   delta_pos;
    int                       rope_dim;
    double                    theta_glo;
    g4_cache_fn               fn_clean;
    int                       rc;
    double                    dequant_s;
    char                      err[256];
} G4MkkvLayerTask;

typedef struct {
    G4MkkvLayerTask *tasks;
    uint32_t         n_tasks;
    _Atomic uint32_t next_idx;
    _Atomic int      any_failed;
} G4MkkvParallelCtx;

typedef struct {
    G4MkkvParallelCtx *ctx;
    double             worker_dequant_s;
} G4MkkvWorkerArg;

static void g4_mkkv_run_task(G4MkkvLayerTask *t) {
    double td0 = mono_sec();
    t->rc = tripi_mkkv_dequant_layer_to_f16(
        t->lv, t->n_tokens, t->n_kv_heads,
        t->kd, t->vd, t->ring_cap, t->pos_offset, t->delta_pos,
        t->rope_dim, t->theta_glo, t->err, sizeof(t->err));
    t->dequant_s = mono_sec() - td0;
    if (t->rc == 0 && t->fn_clean) {
        size_t row_b     = (size_t)t->n_kv_heads * (size_t)t->lv->head_dim * sizeof(uint16_t);
        size_t write_off = (size_t)t->pos_offset * row_b;
        size_t write_b   = (size_t)t->n_tokens * row_b;
        t->fn_clean((uint8_t *)t->kd + write_off, write_b);
        t->fn_clean((uint8_t *)t->vd + write_off, write_b);
    }
}

static void *g4_mkkv_worker_main(void *arg) {
    G4MkkvWorkerArg *wa = (G4MkkvWorkerArg *)arg;
    G4MkkvParallelCtx *ctx = wa->ctx;
    double acc = 0.0;
    for (;;) {
        if (atomic_load_explicit(&ctx->any_failed, memory_order_relaxed) != 0) break;
        uint32_t idx = atomic_fetch_add_explicit(&ctx->next_idx, 1u, memory_order_relaxed);
        if (idx >= ctx->n_tasks) break;
        G4MkkvLayerTask *t = &ctx->tasks[idx];
        g4_mkkv_run_task(t);
        acc += t->dequant_s;
        if (t->rc != 0) {
            atomic_store_explicit(&ctx->any_failed, 1, memory_order_relaxed);
            break;
        }
    }
    wa->worker_dequant_s = acc;
    return NULL;
}

int tripi_gemma4_inject_mkkv_v2_ex(
    TriPiGemma4Runner *r,
    const uint8_t *blob,
    size_t blob_len,
    int32_t pos_offset,
    int64_t captured_token_origin,
    TriPiMkkvInjectStats *out_stats,
    char *err,
    size_t err_cap
) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!r || !blob || blob_len == 0) {
        set_err(err, err_cap, "invalid arguments to tripi_gemma4_inject_mkkv_v2");
        return -1;
    }
    if (tripi_gemma4_is_quarantined(r)) {
        set_err(err, err_cap, "Gemma-4 runner is quarantined");
        return -2;
    }
    int64_t delta_pos = 0;
    if (tripi_mkkv_compute_rope_delta_pos(pos_offset, captured_token_origin,
                                          &delta_pos, err, err_cap) != 0) {
        return -1;
    }
    TriPiMkkvParsed parsed;
    if (tripi_mkkv_parse(blob, blob_len, &parsed, err, err_cap) != 0) {
        return -1;
    }
    if (parsed.scope_id == TRIPI_MKKV_SCOPE_GENERIC_MLA) {
        set_err(err, err_cap, "MKKV scope_id=9 (generic_mla) is K-only and unsupported on 2-plane Gemma-4 runner");
        return -1;
    }
    if ((pos_offset > 0 || delta_pos != 0) && tripi_mkkv_scope_has_local(parsed.scope_id)) {
        set_err(err, err_cap,
                "nonzero pos_offset/delta_pos (%d/%lld) unsupported for scope_id=%u with local SWA layers",
                pos_offset, (long long)delta_pos, (unsigned)parsed.scope_id);
        return -1;
    }
    if ((int32_t)parsed.n_kv_heads != r->nkv) {
        set_err(err, err_cap, "MKKV n_kv_heads=%u != runner nkv=%d",
                (unsigned)parsed.n_kv_heads, r->nkv);
        return -1;
    }
    int32_t win_lim = (r->info.global_kv_window > 0) ? r->info.global_kv_window : r->info.global_kv_ring;
    if (r->info.global_kv_ring <= 0 || win_lim <= 0) {
        set_err(err, err_cap, "runner has no bounded global KV ring");
        return -1;
    }
    if ((uint64_t)pos_offset + (uint64_t)parsed.n_tokens >= (uint64_t)r->info.global_kv_ring ||
        (uint64_t)pos_offset + (uint64_t)parsed.n_tokens > (uint64_t)win_lim) {
        set_err(err, err_cap, "MKKV pos_offset+n_tokens (%u+%u) exceeds global ring/window (%d/%d)",
                (unsigned)pos_offset, (unsigned)parsed.n_tokens, r->info.global_kv_ring, win_lim);
        return -1;
    }
    if (tripi_mkkv_validate_global_coverage(&parsed, r->is_swa, r->own_lim, err, err_cap) != 0) {
        return -1;
    }
    bool injected_layer[G4_MAX_KV_LAYERS];
    memset(injected_layer, 0, sizeof(injected_layer));
    for (uint16_t i = 0; i < parsed.n_layers; i++) {
        const TriPiMkkvLayerView *lv = &parsed.layers[i];
        int lid = (int)lv->layer_id;
        if (lid < 0 || lid >= r->own_lim || lid >= G4_MAX_KV_LAYERS) {
            set_err(err, err_cap, "MKKV layer %d out of range for own_lim=%d", lid, r->own_lim);
            return -1;
        }
        if (injected_layer[lid]) {
            set_err(err, err_cap, "MKKV duplicate layer %d", lid);
            return -1;
        }
        bool is_glob = (r->is_swa[lid] == 0);
        if (is_glob != lv->is_global) {
            set_err(err, err_cap, "MKKV layer %d is_global=%d mismatches runner is_global=%d",
                    lid, lv->is_global ? 1 : 0, is_glob ? 1 : 0);
            return -1;
        }
        int32_t exp_hd = is_glob ? r->hd_glob : r->hd_swa;
        if ((int32_t)lv->head_dim != exp_hd) {
            set_err(err, err_cap, "MKKV layer %d head_dim=%u mismatches runner hd=%d",
                    lid, (unsigned)lv->head_dim, exp_hd);
            return -1;
        }
        if (!is_glob &&
            (r->info.local_kv_ring <= 0 ||
             (uint64_t)pos_offset + (uint64_t)parsed.n_tokens > (uint64_t)r->info.local_kv_ring)) {
            set_err(err, err_cap, "MKKV local SWA layer %d pos_offset+n_tokens (%u+%u) exceeds local ring (%d)",
                    lid, (unsigned)pos_offset, (unsigned)parsed.n_tokens, r->info.local_kv_ring);
            return -1;
        }
        void *kva = r->npu_info.va_kv_k[lid];
        void *vva = r->npu_info.va_kv_v[lid];
        if (!kva || !vva) {
            set_err(err, err_cap, "MKKV layer %d missing DMA KV buffer", lid);
            return -1;
        }
        if (kva == vva) {
            set_err(err, err_cap, "MKKV layer %d aliased K/V buffers", lid);
            return -1;
        }
        for (uint16_t j = 0; j < i; j++) {
            int plid = (int)parsed.layers[j].layer_id;
            if (kva == r->npu_info.va_kv_k[plid] || kva == r->npu_info.va_kv_v[plid] ||
                vva == r->npu_info.va_kv_k[plid] || vva == r->npu_info.va_kv_v[plid]) {
                set_err(err, err_cap, "MKKV layer %d aliases DMA KV buffer of layer %d", lid, plid);
                return -1;
            }
        }
        injected_layer[lid] = true;
    }

    if ((parsed.n_layers < (uint16_t)r->own_lim || pos_offset > 0) &&
        !tripi_npu_g4_has_kv_min_pos(r->npu)) {
        set_err(err, err_cap,
                "partial/offset MKKV (%u/%d layers, pos_offset=%d) requires rebuilt .tnpu bundle with per-layer kv_min_pos support",
                (unsigned)parsed.n_layers, r->own_lim, pos_offset);
        return -1;
    }

    double theta_glo = (r->npu_info.rope_theta_global > 1.0f)
                     ? (double)r->npu_info.rope_theta_global : 1000000.0;
    /* Normative preflight: validate all numeric payloads and RoPE delta BEFORE
     * detaching or resetting any live runner KV state. */
    if (tripi_mkkv_validate_numeric_at_delta(&parsed, pos_offset, captured_token_origin,
                                             (int)(r->hd_glob / 4), theta_glo,
                                             err, err_cap) != 0) {
        return -1;
    }

    double t_inj0 = mono_sec();
    tripi_gemma4_slot_detach_active(r);
    tripi_gemma4_reset(r);

    const int32_t total_pos = pos_offset + (int32_t)parsed.n_tokens;
    const size_t glob_row_b = (size_t)r->nkv * (size_t)r->hd_glob * sizeof(uint16_t);
    /* Zero-leak clear:
     * - All local SWA rings are cleared+cleaned in full.
     * - Non-injected global rings clear+clean [0..total_pos).
     * - Injected global rings only clear+clean [0..pos_offset) when pos_offset > 0;
     *   [pos_offset..total_pos) is completely overwritten and cleaned once below. */
    for (int l = 0; l < r->own_lim && l < G4_MAX_KV_LAYERS; l++) {
        void *kva = r->npu_info.va_kv_k[l];
        void *vva = r->npu_info.va_kv_v[l];
        if (!kva || !vva) continue;
        size_t clear_b = 0;
        if (r->is_swa[l] != 0) {
            clear_b = g4_layer_kv_bytes(r, l);
        } else if (injected_layer[l]) {
            clear_b = (pos_offset > 0) ? ((size_t)pos_offset * glob_row_b) : 0u;
        } else {
            clear_b = (size_t)total_pos * glob_row_b;
        }
        if (clear_b > 0) {
            memset(kva, 0, clear_b);
            memset(vva, 0, clear_b);
            if (r->fn_clean) {
                r->fn_clean(kva, clear_b);
                r->fn_clean(vva, clear_b);
            }
        }
    }

    G4MkkvLayerTask tasks[TRIPI_MKKV_MAX_LAYERS];
    TriPiMkkvLayerDmaTarget dma_targets[TRIPI_MKKV_MAX_LAYERS];
    memset(tasks, 0, (size_t)parsed.n_layers * sizeof(tasks[0]));
    memset(dma_targets, 0, (size_t)parsed.n_layers * sizeof(dma_targets[0]));
    for (uint16_t i = 0; i < parsed.n_layers; i++) {
        const TriPiMkkvLayerView *lv = &parsed.layers[i];
        int lid = (int)lv->layer_id;
        tasks[i].lv         = lv;
        tasks[i].n_tokens   = parsed.n_tokens;
        tasks[i].n_kv_heads = parsed.n_kv_heads;
        tasks[i].kd         = (uint16_t *)r->npu_info.va_kv_k[lid];
        tasks[i].vd         = (uint16_t *)r->npu_info.va_kv_v[lid];
        tasks[i].ring_cap   = lv->is_global ? r->info.global_kv_ring : r->info.local_kv_ring;
        tasks[i].pos_offset = pos_offset;
        tasks[i].delta_pos  = delta_pos;
        tasks[i].rope_dim   = lv->is_global ? ((int)lv->head_dim / 4) : (int)lv->head_dim;
        tasks[i].theta_glo  = theta_glo;
        tasks[i].fn_clean   = r->fn_clean;

        dma_targets[i].dst_k      = tasks[i].kd;
        dma_targets[i].dst_v      = tasks[i].vd;
        dma_targets[i].ring_cap   = tasks[i].ring_cap;
        dma_targets[i].ring_bytes = g4_layer_kv_bytes(r, lid);
    }

    double dequant_s = 0.0;
    uint32_t n_workers = 1u;
    if (parsed.n_layers > 1u && parsed.n_tokens >= 1024u) {
        long n_cpu = sysconf(_SC_NPROCESSORS_ONLN);
        uint32_t max_w = (n_cpu > 1) ? (uint32_t)n_cpu : 1u;
        if (max_w > 8u) max_w = 8u;
        n_workers = ((uint32_t)parsed.n_layers < max_w) ? (uint32_t)parsed.n_layers : max_w;
    }

    if (n_workers > 1u) {
        double t_par0 = mono_sec();
        G4MkkvParallelCtx pctx;
        pctx.tasks   = tasks;
        pctx.n_tasks = (uint32_t)parsed.n_layers;
        atomic_init(&pctx.next_idx, 0u);
        atomic_init(&pctx.any_failed, 0);

        pthread_t th[7];
        G4MkkvWorkerArg wargs[8];
        uint32_t n_spawned = 0u;
        for (uint32_t w = 0u; w + 1u < n_workers; w++) {
            wargs[w].ctx = &pctx;
            wargs[w].worker_dequant_s = 0.0;
            if (pthread_create(&th[w], NULL, g4_mkkv_worker_main, &wargs[w]) != 0) {
                break;
            }
            n_spawned++;
        }

        /* Calling thread participates directly (also provides full inline fallback if n_spawned == 0). */
        wargs[n_spawned].ctx = &pctx;
        wargs[n_spawned].worker_dequant_s = 0.0;
        g4_mkkv_worker_main(&wargs[n_spawned]);

        for (uint32_t w = 0u; w < n_spawned; w++) {
            (void)pthread_join(th[w], NULL);
        }

        double wall_par = mono_sec() - t_par0;
        double max_dq = 0.0;
        for (uint32_t w = 0u; w <= n_spawned; w++) {
            if (wargs[w].worker_dequant_s > max_dq) max_dq = wargs[w].worker_dequant_s;
        }
        dequant_s = (max_dq <= wall_par) ? max_dq : wall_par;
    } else {
        for (uint16_t i = 0; i < parsed.n_layers; i++) {
            g4_mkkv_run_task(&tasks[i]);
            dequant_s += tasks[i].dequant_s;
            if (tasks[i].rc != 0) break;
        }
    }

    for (uint16_t i = 0; i < parsed.n_layers; i++) {
        if (tasks[i].rc != 0) {
            set_err(err, err_cap, "%s",
                    tasks[i].err[0] ? tasks[i].err : "MKKV layer dequantization failed");
            /* F2 fail-closed zero-leak cleanup: scrub ALL touched global AND local SWA DMA layers. */
            tripi_mkkv_scrub_layer_targets(&parsed, dma_targets, pos_offset, r->fn_clean);
            tripi_gemma4_reset(r);
            return -3;
        }
    }

    r->phys_pos    = total_pos;
    r->phys_offset = 0;
    r->n_rebases   = 0;
    for (int l = 0; l < r->own_lim; l++) r->kv_min_pos[l] = total_pos;
    for (uint16_t i = 0; i < parsed.n_layers; i++) {
        int lid = (int)parsed.layers[i].layer_id;
        if (lid >= 0 && lid < r->own_lim) r->kv_min_pos[lid] = pos_offset;
    }
    r->mkkv_active = true;
    r->active_kv_dirty_full = true;
    g4_invalidate_live_prefix(r);
    if (r->active_slot >= 0 && r->active_slot < TRIPI_G4_MAX_SLOTS) {
        r->slots[r->active_slot].prefix_tag = 0u;
        memset(r->slots[r->active_slot].prefix_lo, 0, sizeof(r->slots[r->active_slot].prefix_lo));
        memset(r->slots[r->active_slot].prefix_hi, 0, sizeof(r->slots[r->active_slot].prefix_hi));
    }
    g4_sync_kv_min_pos(r);

    if (out_stats) {
        out_stats->injected_tokens  = (int32_t)parsed.n_tokens;
        out_stats->n_layers_written = (int32_t)parsed.n_layers;
        out_stats->dequant_ms       = dequant_s * 1e3;
        out_stats->inject_ms        = (mono_sec() - t_inj0) * 1e3;
    }
    return 0;
}

int tripi_gemma4_inject_mkkv_v2(
    TriPiGemma4Runner *r,
    const uint8_t *blob,
    size_t blob_len,
    int32_t pos_offset,
    TriPiMkkvInjectStats *out_stats,
    char *err,
    size_t err_cap
) {
    return tripi_gemma4_inject_mkkv_v2_ex(r, blob, blob_len, pos_offset, 0, out_stats, err, err_cap);
}

int tripi_gemma4_inject_mkkv_hydrated(
    TriPiGemma4Runner *r,
    const TriPiMkkvHydratedPage *hp,
    int32_t pos_offset,
    TriPiMkkvInjectStats *out_stats,
    char *err,
    size_t err_cap
) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!r || !hp || hp->n_tokens == 0u || hp->n_layers == 0u || hp->n_layers > TRIPI_MKKV_MAX_LAYERS) {
        set_err(err, err_cap, "invalid arguments to tripi_gemma4_inject_mkkv_hydrated");
        return -1;
    }
    if (tripi_gemma4_is_quarantined(r)) {
        set_err(err, err_cap, "Gemma-4 runner is quarantined");
        return -2;
    }
    if (pos_offset < 0) {
        set_err(err, err_cap, "MKKV pos_offset must be >= 0");
        return -1;
    }
    if (hp->scope_id == TRIPI_MKKV_SCOPE_GENERIC_MLA) {
        set_err(err, err_cap, "MKKV hydrated scope_id=9 (generic_mla) is K-only and unsupported on 2-plane Gemma-4 runner");
        return -1;
    }
    if ((pos_offset > 0 || hp->delta_pos != 0) && hp->has_local) {
        set_err(err, err_cap, "nonzero pos_offset/delta_pos unsupported for scope with local SWA layers");
        return -1;
    }
    if ((int32_t)hp->n_kv_heads != r->nkv) {
        set_err(err, err_cap, "MKKV hydrated n_kv_heads=%u != runner nkv=%d",
                (unsigned)hp->n_kv_heads, r->nkv);
        return -1;
    }
    int32_t win_lim = (r->info.global_kv_window > 0) ? r->info.global_kv_window : r->info.global_kv_ring;
    if (r->info.global_kv_ring <= 0 || win_lim <= 0) {
        set_err(err, err_cap, "runner has no bounded global KV ring");
        return -1;
    }
    if ((uint64_t)pos_offset + (uint64_t)hp->n_tokens >= (uint64_t)r->info.global_kv_ring ||
        (uint64_t)pos_offset + (uint64_t)hp->n_tokens > (uint64_t)win_lim) {
        set_err(err, err_cap, "MKKV pos_offset+n_tokens (%u+%u) exceeds global ring/window (%d/%d)",
                (unsigned)pos_offset, (unsigned)hp->n_tokens, r->info.global_kv_ring, win_lim);
        return -1;
    }

    bool injected_layer[G4_MAX_KV_LAYERS];
    memset(injected_layer, 0, sizeof(injected_layer));
    for (uint16_t i = 0u; i < hp->n_layers; i++) {
        const TriPiMkkvHydratedLayer *hl = &hp->layers[i];
        int lid = (int)hl->layer_id;
        if (lid < 0 || lid >= r->own_lim || lid >= G4_MAX_KV_LAYERS) {
            set_err(err, err_cap, "MKKV hydrated layer %d out of range for own_lim=%d", lid, r->own_lim);
            return -1;
        }
        if (injected_layer[lid]) {
            set_err(err, err_cap, "MKKV hydrated duplicate layer %d", lid);
            return -1;
        }
        bool is_glob = (r->is_swa[lid] == 0);
        if (is_glob != hl->is_global) {
            set_err(err, err_cap, "MKKV hydrated layer %d is_global=%d mismatches runner is_global=%d",
                    lid, hl->is_global ? 1 : 0, is_glob ? 1 : 0);
            return -1;
        }
        int32_t exp_hd = is_glob ? r->hd_glob : r->hd_swa;
        if ((int32_t)hl->head_dim != exp_hd) {
            set_err(err, err_cap, "MKKV hydrated layer %d head_dim=%u mismatches runner hd=%d",
                    lid, (unsigned)hl->head_dim, exp_hd);
            return -1;
        }
        size_t exp_bytes = (size_t)hp->n_tokens * (size_t)hp->n_kv_heads * (size_t)exp_hd * sizeof(uint16_t);
        if (!hl->k_f16 || !hl->v_f16 || hl->layer_bytes != exp_bytes) {
            set_err(err, err_cap, "MKKV hydrated layer %d invalid FP16 slice", lid);
            return -1;
        }
        if (!is_glob &&
            (r->info.local_kv_ring <= 0 ||
             (uint64_t)pos_offset + (uint64_t)hp->n_tokens > (uint64_t)r->info.local_kv_ring)) {
            set_err(err, err_cap, "MKKV hydrated local SWA layer %d exceeds local ring (%d)",
                    lid, r->info.local_kv_ring);
            return -1;
        }
        void *kva = r->npu_info.va_kv_k[lid];
        void *vva = r->npu_info.va_kv_v[lid];
        if (!kva || !vva || kva == vva) {
            set_err(err, err_cap, "MKKV hydrated layer %d missing or aliased DMA KV buffer", lid);
            return -1;
        }
        for (uint16_t j = 0u; j < i; j++) {
            int plid = (int)hp->layers[j].layer_id;
            if (kva == r->npu_info.va_kv_k[plid] || kva == r->npu_info.va_kv_v[plid] ||
                vva == r->npu_info.va_kv_k[plid] || vva == r->npu_info.va_kv_v[plid]) {
                set_err(err, err_cap, "MKKV hydrated layer %d aliases DMA KV buffer of layer %d", lid, plid);
                return -1;
            }
        }
        injected_layer[lid] = true;
    }
    for (int l = 0; l < r->own_lim && l < G4_MAX_KV_LAYERS; l++) {
        if (r->is_swa[l] == 0u && !injected_layer[l]) {
            set_err(err, err_cap,
                    "MKKV hydrated page omits required global attention layer %d", l);
            return -1;
        }
    }
    if ((hp->n_layers < (uint16_t)r->own_lim || pos_offset > 0) &&
        !tripi_npu_g4_has_kv_min_pos(r->npu)) {
        set_err(err, err_cap,
                "partial/offset MKKV (%u/%d layers, pos_offset=%d) requires rebuilt .tnpu bundle with per-layer kv_min_pos support",
                (unsigned)hp->n_layers, r->own_lim, pos_offset);
        return -1;
    }

    double t_inj0 = mono_sec();
    tripi_gemma4_slot_detach_active(r);
    tripi_gemma4_reset(r);

    const int32_t total_pos = pos_offset + (int32_t)hp->n_tokens;
    const size_t glob_row_b = (size_t)r->nkv * (size_t)r->hd_glob * sizeof(uint16_t);
    for (int l = 0; l < r->own_lim && l < G4_MAX_KV_LAYERS; l++) {
        void *kva = r->npu_info.va_kv_k[l];
        void *vva = r->npu_info.va_kv_v[l];
        if (!kva || !vva) continue;
        size_t clear_b = 0;
        if (r->is_swa[l] != 0) {
            clear_b = g4_layer_kv_bytes(r, l);
        } else if (injected_layer[l]) {
            clear_b = (pos_offset > 0) ? ((size_t)pos_offset * glob_row_b) : 0u;
        } else {
            clear_b = (size_t)total_pos * glob_row_b;
        }
        if (clear_b > 0) {
            memset(kva, 0, clear_b);
            memset(vva, 0, clear_b);
            if (r->fn_clean) {
                r->fn_clean(kva, clear_b);
                r->fn_clean(vva, clear_b);
            }
        }
    }

    for (uint16_t i = 0u; i < hp->n_layers; i++) {
        const TriPiMkkvHydratedLayer *hl = &hp->layers[i];
        int lid = (int)hl->layer_id;
        size_t row_b     = (size_t)r->nkv * (size_t)hl->head_dim * sizeof(uint16_t);
        size_t write_off = (size_t)pos_offset * row_b;
        uint8_t *kd = (uint8_t *)r->npu_info.va_kv_k[lid] + write_off;
        uint8_t *vd = (uint8_t *)r->npu_info.va_kv_v[lid] + write_off;
        memcpy(kd, hl->k_f16, hl->layer_bytes);
        memcpy(vd, hl->v_f16, hl->layer_bytes);
        if (r->fn_clean) {
            r->fn_clean(kd, hl->layer_bytes);
            r->fn_clean(vd, hl->layer_bytes);
        }
    }

    r->phys_pos    = total_pos;
    r->phys_offset = 0;
    r->n_rebases   = 0;
    for (int l = 0; l < r->own_lim; l++) r->kv_min_pos[l] = total_pos;
    for (uint16_t i = 0u; i < hp->n_layers; i++) {
        int lid = (int)hp->layers[i].layer_id;
        if (lid >= 0 && lid < r->own_lim) r->kv_min_pos[lid] = pos_offset;
    }
    r->mkkv_active = true;
    r->active_kv_dirty_full = true;
    g4_invalidate_live_prefix(r);
    if (r->active_slot >= 0 && r->active_slot < TRIPI_G4_MAX_SLOTS) {
        r->slots[r->active_slot].prefix_tag = 0u;
        memset(r->slots[r->active_slot].prefix_lo, 0, sizeof(r->slots[r->active_slot].prefix_lo));
        memset(r->slots[r->active_slot].prefix_hi, 0, sizeof(r->slots[r->active_slot].prefix_hi));
    }
    g4_sync_kv_min_pos(r);

    if (out_stats) {
        out_stats->injected_tokens  = (int32_t)hp->n_tokens;
        out_stats->n_layers_written = (int32_t)hp->n_layers;
        out_stats->dequant_ms       = 0.0;
        out_stats->inject_ms        = (mono_sec() - t_inj0) * 1e3;
    }
    return 0;
}

int tripi_gemma4_capture_mkkv_v2(
    TriPiGemma4Runner *r,
    uint8_t scope_id,
    const uint8_t *layer_quants_v2,
    int32_t n_tokens,
    uint8_t **out_blob,
    size_t *out_len,
    char *err,
    size_t err_cap
) {
    if (out_blob) *out_blob = NULL;
    if (out_len) *out_len = 0;
    if (!r || !layer_quants_v2 || !out_blob || !out_len || n_tokens <= 0) {
        set_err(err, err_cap, "invalid arguments to tripi_gemma4_capture_mkkv_v2");
        return -1;
    }
    if (tripi_gemma4_is_quarantined(r)) {
        set_err(err, err_cap, "Gemma-4 runner is quarantined");
        return -2;
    }
    if (r->phys_offset != 0 || r->n_rebases != 0) {
        set_err(err, err_cap, "cannot capture MKKV after RoPE rebase (offset=%d rebases=%d)",
                r->phys_offset, r->n_rebases);
        return -1;
    }
    if (n_tokens > r->phys_pos || n_tokens >= r->info.global_kv_ring) {
        set_err(err, err_cap, "capture n_tokens=%d out of bounds (phys_pos=%d ring=%d)",
                n_tokens, r->phys_pos, r->info.global_kv_ring);
        return -1;
    }
    if (scope_id == TRIPI_MKKV_SCOPE_GENERIC_GLOBAL) {
        uint16_t gen_ids[TRIPI_MKKV_MAX_LAYERS];
        uint16_t gen_hds[TRIPI_MKKV_MAX_LAYERS];
        const uint16_t *src_k[TRIPI_MKKV_MAX_LAYERS];
        const uint16_t *src_v[TRIPI_MKKV_MAX_LAYERS];
        size_t n_layers = 0;
        for (int lid = 0; lid < r->own_lim && lid < G4_MAX_KV_LAYERS; lid++) {
            if (r->is_swa[lid] != 0) continue;
            if (n_layers >= TRIPI_MKKV_MAX_LAYERS) {
                set_err(err, err_cap, "capture generic_global exceeds max layers %u",
                        (unsigned)TRIPI_MKKV_MAX_LAYERS);
                return -1;
            }
            if (!r->npu_info.va_kv_k[lid] || !r->npu_info.va_kv_v[lid]) {
                set_err(err, err_cap, "capture layer %d invalid or missing DMA buffer", lid);
                return -1;
            }
            int32_t ring = r->info.global_kv_ring;
            if (n_tokens > ring) {
                set_err(err, err_cap, "capture n_tokens=%d exceeds layer %d ring=%d", n_tokens, lid, ring);
                return -1;
            }
            if (r->kv_min_pos[lid] > 0) {
                set_err(err, err_cap, "cannot capture layer %d with non-zero kv_min_pos=%d",
                        lid, r->kv_min_pos[lid]);
                return -1;
            }
            if (r->phys_pos > ring) {
                set_err(err, err_cap, "cannot capture global layer %d after ring wrap (phys_pos=%d ring=%d)",
                        lid, r->phys_pos, ring);
                return -1;
            }
            int32_t hd = r->hd_glob;
            size_t bytes = (size_t)n_tokens * (size_t)r->nkv * (size_t)hd * sizeof(uint16_t);
            if (r->fn_inval) {
                r->fn_inval(r->npu_info.va_kv_k[lid], bytes);
                r->fn_inval(r->npu_info.va_kv_v[lid], bytes);
            }
            gen_ids[n_layers] = (uint16_t)lid;
            gen_hds[n_layers] = (uint16_t)hd;
            src_k[n_layers] = (const uint16_t *)r->npu_info.va_kv_k[lid];
            src_v[n_layers] = (const uint16_t *)r->npu_info.va_kv_v[lid];
            n_layers++;
        }
        if (n_layers == 0u) {
            set_err(err, err_cap, "capture generic_global found zero owning global layers");
            return -1;
        }
        int erc = tripi_mkkv_encode_v2_generic_global_from_f16_layers(
            gen_ids, gen_hds, n_layers, layer_quants_v2,
            (uint16_t)r->nkv, (uint32_t)n_tokens,
            src_k, src_v, out_blob, out_len, err, err_cap);
        if (erc == 0 && r->mkkv_export_hook) {
            r->mkkv_export_hook(r->mkkv_export_hook_ctx);
        }
        return erc;
    }
    const uint16_t *ids = NULL;
    size_t n_layers = 0;
    if (tripi_mkkv_scope_layers(scope_id, &ids, &n_layers) != 0 || n_layers > TRIPI_MKKV_MAX_LAYERS) {
        set_err(err, err_cap, "unknown MKKV scope_id %u", (unsigned)scope_id);
        return -1;
    }
    const uint16_t *src_k[TRIPI_MKKV_MAX_LAYERS];
    const uint16_t *src_v[TRIPI_MKKV_MAX_LAYERS];
    for (size_t i = 0; i < n_layers; i++) {
        int lid = (int)ids[i];
        if (lid < 0 || lid >= r->own_lim || !r->npu_info.va_kv_k[lid] || !r->npu_info.va_kv_v[lid]) {
            set_err(err, err_cap, "capture layer %d invalid or missing DMA buffer", lid);
            return -1;
        }
        bool is_glob = (r->is_swa[lid] == 0);
        if (is_glob != tripi_mkkv_is_global_layer(ids[i])) {
            set_err(err, err_cap, "capture layer %d is_global mismatch", lid);
            return -1;
        }
        int32_t ring = is_glob ? r->info.global_kv_ring : r->info.local_kv_ring;
        if (n_tokens > ring) {
            set_err(err, err_cap, "capture n_tokens=%d exceeds layer %d ring=%d", n_tokens, lid, ring);
            return -1;
        }
        /* Reject capture of any owner whose prefix starts above 0 (e.g. uninjected/cleared after partial MKKV inject). */
        if (r->kv_min_pos[lid] > 0) {
            set_err(err, err_cap, "cannot capture layer %d with non-zero kv_min_pos=%d",
                    lid, r->kv_min_pos[lid]);
            return -1;
        }
        /* Rings wrap in place once phys_pos exceeds ring capacity, overwriting prefix rows (Codex R17 P1-05, R30 P1-02). */
        if (r->phys_pos > ring) {
            set_err(err, err_cap, "cannot capture %s layer %d after ring wrap (phys_pos=%d ring=%d)",
                    is_glob ? "global" : "local SWA", lid, r->phys_pos, ring);
            return -1;
        }
        int32_t hd = is_glob ? r->hd_glob : r->hd_swa;
        size_t bytes = (size_t)n_tokens * (size_t)r->nkv * (size_t)hd * sizeof(uint16_t);
        if (r->fn_inval) {
            r->fn_inval(r->npu_info.va_kv_k[lid], bytes);
            r->fn_inval(r->npu_info.va_kv_v[lid], bytes);
        }
        src_k[i] = (const uint16_t *)r->npu_info.va_kv_k[lid];
        src_v[i] = (const uint16_t *)r->npu_info.va_kv_v[lid];
    }
    int erc = tripi_mkkv_encode_v2_from_f16_layers(
        scope_id, layer_quants_v2, (uint16_t)r->nkv, (uint32_t)n_tokens,
        src_k, src_v, out_blob, out_len, err, err_cap);
    if (erc == 0 && r->mkkv_export_hook) {
        r->mkkv_export_hook(r->mkkv_export_hook_ctx);
    }
    return erc;
}

int32_t tripi_gemma4_phys_pos(const TriPiGemma4Runner *r)     { return r ? r->phys_pos    : 0; }
int32_t tripi_gemma4_phys_offset(const TriPiGemma4Runner *r)  { return r ? r->phys_offset : 0; }
int32_t tripi_gemma4_rebase_count(const TriPiGemma4Runner *r) { return r ? r->n_rebases   : 0; }

void tripi_gemma4_set_rebase_limit(TriPiGemma4Runner *r, int32_t limit) {
    if (r && limit > 0) r->rebase_limit = limit;
}

int tripi_gemma4_is_quarantined(const TriPiGemma4Runner *r) {
    return (!r || r->quarantined || tripi_npu_g4_is_quarantined(r->npu)) ? 1 : 0;
}

int tripi_gemma4_last_error(const TriPiGemma4Runner *r) {
    if (!r) return -1;
    int ne = r->npu ? tripi_npu_g4_last_error(r->npu) : -1;
    return r->last_error ? r->last_error : ne;
}

static int g4_validate_topk_req(const TriPiGemma4Runner *r, TriPiG4Topk *tk) {
    if (tk) tk->n_out = 0;
    if (!r || !tk || !tk->out_ids || !tk->out_vals ||
        tk->top_k < 1 || tk->top_k > 256 ||
        !g4_emb_has_fused_topk(r)) {
        return -1;
    }
    if (tripi_gemma4_is_quarantined(r)) return -2;
    return 0;
}

void tripi_gemma4_set_spec_prefill_profile(TriPiGemma4Runner *r, TriPiSpecPrefillProfile *prof) {
    if (r) r->spec_profile = prof;
}

TriPiSpecPrefillProfile *tripi_gemma4_get_spec_prefill_profile(const TriPiGemma4Runner *r) {
    return r ? r->spec_profile : NULL;
}

/* Core prefill implementation supporting both token IDs and custom vision embeddings */
static int g4_prefill_impl(TriPiGemma4Runner *r, const int32_t *ids, const float *embeds_opt,
                           int n, bool do_head, bool return_aux, int tail_aux_keep,
                           float *out_aux, int *out_aux_rows,
                           float *out_logits_opt, int32_t *out_tok, TriPiG4Topk *topk_opt) {
    if (topk_opt) {
        int vrc = g4_validate_topk_req(r, topk_opt);
        if (vrc != 0) return vrc;
    }
    if (!r || !ids || n <= 0) return -1;
    if (tripi_gemma4_is_quarantined(r)) return -2;
    if (out_aux_rows) *out_aux_rows = 0;

    TriPiSpecPrefillProfile *prof = r->spec_profile;
    if (prof) {
        prof->uncached_prompt_tokens += n;
        if (return_aux) {
            prof->effective_tail_aux = (tail_aux_keep > 0 && n > tail_aux_keep) ? tail_aux_keep : 0;
        }
    }

    /* 1. Single-token shortcut (M=1 FULL + optional HEAD) */
    const int H = r->H;
    if (n == 1) {
        if (prof) tripi_spec_prefill_phase_push_now(prof, TRIPI_SPF_PHASE_FULL_DEPTH_TAIL);
        int rc = g4_run_chunk(r, ids, embeds_opt, 1, 1, false, return_aux, out_aux);
        if (prof) tripi_spec_prefill_phase_pop_now(prof, TRIPI_SPF_PHASE_FULL_DEPTH_TAIL);
        if (rc != 0) return rc;
        r->phys_pos += 1;
        if (prof) {
            prof->full_depth_tokens += 1;
            if (return_aux) prof->actual_aux_rows += 1;
        }
        if (return_aux && out_aux_rows) *out_aux_rows = 1;
        if (do_head) {
            if (prof) tripi_spec_prefill_phase_push_now(prof, TRIPI_SPF_PHASE_TARGET_HEAD);
            if (topk_opt) {
                double th0 = mono_sec();
                const float *va_h = (const float *)r->npu_info.va_h_out;
                if (r->fn_inval) r->fn_inval((void *)va_h, (size_t)H * sizeof(float));
                rc = g4_compute_topk_row(r, va_h, topk_opt);
                r->stats.head_exec_s += (mono_sec() - th0);
            } else {
                rc = g4_run_head(r, 1, 1, out_tok, out_logits_opt);
            }
            if (prof) tripi_spec_prefill_phase_pop_now(prof, TRIPI_SPF_PHASE_TARGET_HEAD);
            if (rc != 0) return rc;
        }
        return 0;
    }

    /* 2. Hybrid KV-only prefix + FULL tail when return_aux is requested on long prompts */
    int c0 = 0;
    if (!r->mkkv_active && return_aux && tail_aux_keep > 0 && n > tail_aux_keep) {
        int kv_prefix = n - tail_aux_keep;
        int max_c = kv_prefix + 64;
        int *chunks = (int *)malloc((size_t)max_c * sizeof(int));
        if (!chunks) return -1;
        int nc = tripi_gemma4_plan_kv_chunks(r, kv_prefix, r->phys_pos, r->info.max_m, false, chunks, max_c);
        if (nc <= 0) { free(chunks); return -1; }
        for (int ci = 0; ci < nc && c0 < kv_prefix; ci++) {
            int gm = chunks[ci];
            if (gm <= 0) gm = 1;
            int a = (gm < kv_prefix - c0) ? gm : (kv_prefix - c0);
            if (prof) tripi_spec_prefill_phase_push_now(prof, TRIPI_SPF_PHASE_KV_ONLY_PREFIX);
            int rc = g4_run_chunk(r, ids + c0, embeds_opt ? (embeds_opt + (size_t)c0 * (size_t)H) : NULL,
                                  a, gm, true, false, NULL);
            if (prof) tripi_spec_prefill_phase_pop_now(prof, TRIPI_SPF_PHASE_KV_ONLY_PREFIX);
            if (rc != 0) { free(chunks); return rc; }
            r->phys_pos += a;
            c0 += a;
            if (prof) prof->kv_only_tokens += a;
        }
        free(chunks);
    }

    /* 3. Plain prefill (return_aux == false): DP KV-only (L0..own_lim-1) + validated continuation */
    const char *kv_env = getenv("TRIPI_KV_ONLY_PREFILL");
    bool kv_opt = (!kv_env || atoi(kv_env) != 0) && !r->mkkv_active;
    if (!return_aux && kv_opt && n > 1 && tripi_npu_g4_has_graph(r->npu, TRIPI_G4_GRAPH_KV_ONLY_15L, 1)) {
        /* Enforce ALL 6 continuation prerequisites strictly */
        bool use_cont = (r->npu_info.va_ple_in != NULL &&
                         r->npu_info.va_x_l14 != NULL &&
                         tripi_npu_g4_has_graph(r->npu, TRIPI_G4_GRAPH_CONT_L14_34, 1) &&
                         tripi_npu_g4_has_graph(r->npu, TRIPI_G4_GRAPH_PLE, 1));
        int n_plan = use_cont ? n : (n - 1);
        int max_c = n_plan + 64;
        int *chunks = (int *)malloc((size_t)max_c * sizeof(int));
        if (!chunks) return -1;
        int nc = tripi_gemma4_plan_kv_chunks(r, n_plan, r->phys_pos, r->info.max_m, use_cont, chunks, max_c);
        if (nc <= 0) { free(chunks); return -1; }

        int last_a = 0;
        bool standalone_last = !use_cont;
        for (int ci = 0; ci < nc && c0 < n_plan; ci++) {
            int gm = chunks[ci];
            if (gm < 0) { standalone_last = true; break; }
            int a = (gm < n_plan - c0) ? gm : (n_plan - c0);
            if (prof) tripi_spec_prefill_phase_push_now(prof, TRIPI_SPF_PHASE_KV_ONLY_PREFIX);
            int rc = g4_run_chunk(r, ids + c0, embeds_opt ? (embeds_opt + (size_t)c0 * (size_t)H) : NULL,
                                  a, gm, true, false, NULL);
            if (prof) tripi_spec_prefill_phase_pop_now(prof, TRIPI_SPF_PHASE_KV_ONLY_PREFIX);
            if (rc != 0) { free(chunks); return rc; }
            r->phys_pos += a;
            c0 += a;
            last_a = a;
            if (prof) prof->kv_only_tokens += a;
        }
        free(chunks);

        if (!standalone_last && c0 == n && last_a >= 1) {
            /* Validated L(own_lim-1) -> L(nl-1) continuation:
             * (a) Run full NL PLE(M=1) for final token [ids[n-1]]
             * (b) Copy exact last real row (last_a - 1) from preserved va_x_l14 -> va_x_in[0]
             * (c) Execute CONT(M=1, pos = phys_pos - 1) with skip_kv_write=true on L(own_lim-1) */
            if (prof) tripi_spec_prefill_phase_push_now(prof, TRIPI_SPF_PHASE_FULL_DEPTH_TAIL);
            int32_t last_id = ids[n - 1];
            const float *last_emb = embeds_opt ? (embeds_opt + (size_t)(n - 1) * (size_t)H) : NULL;
            int rc = (g4_stage_tokens(r, &last_id, last_emb, 1, 1, true) != 0) ? -1 : 0;
            if (rc == 0) rc = g4_exec_graph(r, TRIPI_G4_GRAPH_PLE, 1, 0, NULL);
            if (rc == 0) {
                if (prof) tripi_spec_prefill_phase_push_now(prof, TRIPI_SPF_PHASE_SYNC);
                const float *xl14 = (const float *)r->npu_info.va_x_l14 + (size_t)(last_a - 1) * (size_t)H;
                if (r->fn_inval) r->fn_inval((void *)xl14, (size_t)H * sizeof(float));
                memcpy(r->npu_info.va_x_in, xl14, (size_t)H * sizeof(float));
                if (r->fn_clean) r->fn_clean(r->npu_info.va_x_in, (size_t)H * sizeof(float));
                if (prof) tripi_spec_prefill_phase_pop_now(prof, TRIPI_SPF_PHASE_SYNC);

                rc = g4_exec_graph(r, TRIPI_G4_GRAPH_CONT_L14_34, 1, (uint32_t)(r->phys_pos - 1), NULL);
            }
            if (prof) tripi_spec_prefill_phase_pop_now(prof, TRIPI_SPF_PHASE_FULL_DEPTH_TAIL);
            if (rc != 0) return rc;
            r->last_h_row_idx = 0;
            r->stats.l14_continuations++;
            if (prof) prof->full_depth_tokens += 1;
            if (do_head) {
                if (prof) tripi_spec_prefill_phase_push_now(prof, TRIPI_SPF_PHASE_TARGET_HEAD);
                if (topk_opt) {
                    double th0 = mono_sec();
                    const float *va_h = (const float *)r->npu_info.va_h_out;
                    if (r->fn_inval) r->fn_inval((void *)va_h, (size_t)H * sizeof(float));
                    rc = g4_compute_topk_row(r, va_h, topk_opt);
                    r->stats.head_exec_s += (mono_sec() - th0);
                } else {
                    rc = g4_run_head(r, 1, 1, out_tok, out_logits_opt);
                }
                if (prof) tripi_spec_prefill_phase_pop_now(prof, TRIPI_SPF_PHASE_TARGET_HEAD);
                if (rc != 0) return rc;
            }
            return 0;
        }

        /* Fallback / DP-selected standalone M=1 full tail on last token */
        int32_t last_id = ids[n - 1];
        const float *last_emb = embeds_opt ? (embeds_opt + (size_t)(n - 1) * (size_t)H) : NULL;
        if (prof) tripi_spec_prefill_phase_push_now(prof, TRIPI_SPF_PHASE_FULL_DEPTH_TAIL);
        int rc = g4_run_chunk(r, &last_id, last_emb, 1, 1, false, false, NULL);
        if (prof) tripi_spec_prefill_phase_pop_now(prof, TRIPI_SPF_PHASE_FULL_DEPTH_TAIL);
        if (rc != 0) return rc;
        r->phys_pos += 1;
        if (prof) prof->full_depth_tokens += 1;
        if (do_head) {
            if (prof) tripi_spec_prefill_phase_push_now(prof, TRIPI_SPF_PHASE_TARGET_HEAD);
            if (topk_opt) {
                double th0 = mono_sec();
                const float *va_h = (const float *)r->npu_info.va_h_out;
                if (r->fn_inval) r->fn_inval((void *)va_h, (size_t)H * sizeof(float));
                rc = g4_compute_topk_row(r, va_h, topk_opt);
                r->stats.head_exec_s += (mono_sec() - th0);
            } else {
                rc = g4_run_head(r, 1, 1, out_tok, out_logits_opt);
            }
            if (prof) tripi_spec_prefill_phase_pop_now(prof, TRIPI_SPF_PHASE_TARGET_HEAD);
            if (rc != 0) return rc;
        }
        return 0;
    }

    /* 4. Full-NL chunked prefill (used when return_aux == true for DFlash/DSpark or kv_only disabled) */
    int aux_written = 0;
    int aux_cap_check = (return_aux && tail_aux_keep > 0 && n > tail_aux_keep) ? tail_aux_keep : n;
    int na = r->info.n_aux_layers;
    while (c0 < n) {
        int rem = n - c0;
        /* Ensure final chunk fits M <= 12 when do_head is requested so HEAD runs without extra pass */
        int gm = g4_pick_full_geom(r, rem, false);
        int a  = (gm < rem) ? gm : rem;
        if (do_head && (c0 + a == n) && gm > 12) {
            /* Peel a smaller chunk so the final chunk has gm <= 12 for 3-way HEAD */
            if (rem > 24 && tripi_npu_g4_has_graph(r->npu, TRIPI_G4_GRAPH_FULL_35L, 24)) { gm = 24; a = 24; }
            else if (rem > 12) { gm = g4_pick_full_geom(r, rem - 1, true); a = (gm < rem - 1) ? gm : (rem - 1); }
            else               { gm = g4_pick_full_geom(r, rem, true);     a = rem; }
        }
        bool is_last = (c0 + a == n);
        if (return_aux && out_aux && aux_written + a > aux_cap_check) {
            return -1;
        }
        float *aux_dst = (return_aux && out_aux) ? (out_aux + (size_t)aux_written * (size_t)na * (size_t)H) : NULL;
        if (prof) tripi_spec_prefill_phase_push_now(prof, TRIPI_SPF_PHASE_FULL_DEPTH_TAIL);
        int rc = g4_run_chunk(r, ids + c0, embeds_opt ? (embeds_opt + (size_t)c0 * (size_t)H) : NULL,
                              a, gm, false, return_aux, aux_dst);
        if (prof) tripi_spec_prefill_phase_pop_now(prof, TRIPI_SPF_PHASE_FULL_DEPTH_TAIL);
        if (rc != 0) return rc;
        r->phys_pos += a;
        c0 += a;
        if (prof) prof->full_depth_tokens += a;
        if (return_aux) aux_written += a;

        if (is_last && do_head) {
            if (prof) tripi_spec_prefill_phase_push_now(prof, TRIPI_SPF_PHASE_TARGET_HEAD);
            int hrc = 0;
            if (topk_opt) {
                double th0 = mono_sec();
                const float *va_h = (const float *)r->npu_info.va_h_out;
                if (r->fn_inval) r->fn_inval((void *)va_h, (size_t)gm * (size_t)H * sizeof(float));
                hrc = g4_compute_topk_row(r, va_h + (size_t)(a - 1) * (size_t)H, topk_opt);
                r->stats.head_exec_s += (mono_sec() - th0);
            } else if (out_logits_opt) {
                /* Compute full logits only for the final real row (a - 1) */
                const float *va_h = (const float *)r->npu_info.va_h_out;
                if (r->fn_inval) r->fn_inval((void *)va_h, (size_t)gm * (size_t)H * sizeof(float));
                hrc = g4_compute_full_logits_row(r, va_h + (size_t)(a - 1) * (size_t)H, out_logits_opt);
                if (hrc == 0 && out_tok) {
                    int best = 0; float bv = out_logits_opt[0];
                    for (int v = 1; v < r->info.vocab; v++) {
                        if (out_logits_opt[v] > bv) { bv = out_logits_opt[v]; best = v; }
                    }
                    *out_tok = best;
                }
            } else {
                int32_t row_ids[12];
                hrc = g4_run_head(r, gm, a, row_ids, NULL);
                if (hrc == 0 && out_tok) *out_tok = row_ids[a - 1];
            }
            if (prof) tripi_spec_prefill_phase_pop_now(prof, TRIPI_SPF_PHASE_TARGET_HEAD);
            if (hrc != 0) return hrc;
        }
    }
    if (out_aux_rows) *out_aux_rows = aux_written;
    if (prof && return_aux) prof->actual_aux_rows += aux_written;
    return 0;
}

int tripi_gemma4_prefill_profiled(TriPiGemma4Runner *r, const int32_t *ids, int n,
                                  bool do_head, bool return_aux, int tail_aux_keep,
                                  float *out_aux, int *out_aux_rows,
                                  float *out_logits_opt, int32_t *out_tok,
                                  TriPiSpecPrefillProfile *prof_opt) {
    if (!r) return -1;
    TriPiSpecPrefillProfile *prev = r->spec_profile;
    if (prof_opt) r->spec_profile = prof_opt;
    int rc = g4_prefill_impl(r, ids, NULL, n, do_head, return_aux, tail_aux_keep,
                             out_aux, out_aux_rows, out_logits_opt, out_tok, NULL);
    r->spec_profile = prev;
    return rc;
}

int tripi_gemma4_prefill(TriPiGemma4Runner *r, const int32_t *ids, int n,
                         bool do_head, bool return_aux, int tail_aux_keep,
                         float *out_aux, int *out_aux_rows,
                         float *out_logits_opt, int32_t *out_tok) {
    return g4_prefill_impl(r, ids, NULL, n, do_head, return_aux, tail_aux_keep,
                           out_aux, out_aux_rows, out_logits_opt, out_tok, NULL);
}

int tripi_gemma4_prefill_embeds(TriPiGemma4Runner *r, const float *embeds_f32,
                                const int32_t *ids_for_ple, int n,
                                bool do_head, bool return_aux, int tail_aux_keep,
                                float *out_aux, int *out_aux_rows,
                                float *out_logits_opt, int32_t *out_tok) {
    return g4_prefill_impl(r, ids_for_ple, embeds_f32, n, do_head, return_aux, tail_aux_keep,
                           out_aux, out_aux_rows, out_logits_opt, out_tok, NULL);
}

bool tripi_gemma4_has_fused_topk(const TriPiGemma4Runner *r) {
    const char *env = getenv("TRIPI_W2_FUSED_TOPK");
    if (env && env[0] && atoi(env) == 0) return false;
    return g4_emb_has_fused_topk(r);
}

bool tripi_gemma4_has_kv_min_pos(const TriPiGemma4Runner *r) {
    return (r && r->npu && tripi_npu_g4_has_kv_min_pos(r->npu) != 0);
}

bool tripi_gemma4_has_attn_sculpt(const TriPiGemma4Runner *r) {
    return (r && r->npu && tripi_npu_g4_has_attn_sculpt(r->npu) != 0);
}

int tripi_gemma4_prefill_topk(TriPiGemma4Runner *r, const float *embeds_opt,
                              const int32_t *ids, int n, TriPiG4Topk *topk) {
    int vrc = g4_validate_topk_req(r, topk);
    if (vrc != 0) return vrc;
    return g4_prefill_impl(r, ids, embeds_opt, n, true, false, 0, NULL, NULL, NULL, NULL, topk);
}

int tripi_gemma4_step_topk(TriPiGemma4Runner *r, int32_t tok, TriPiG4Topk *topk) {
    int vrc = g4_validate_topk_req(r, topk);
    if (vrc != 0) return vrc;
    int rc = g4_run_chunk(r, &tok, NULL, 1, 1, false, false, NULL);
    if (rc != 0) return rc;
    r->phys_pos += 1;
    double th0 = mono_sec();
    const float *va_h = (const float *)r->npu_info.va_h_out;
    if (r->fn_inval) r->fn_inval((void *)va_h, (size_t)r->H * sizeof(float));
    rc = g4_compute_topk_row(r, va_h, topk);
    r->stats.head_exec_s += (mono_sec() - th0);
    return rc;
}

int tripi_gemma4_head_last_topk(TriPiGemma4Runner *r, TriPiG4Topk *topk) {
    int vrc = g4_validate_topk_req(r, topk);
    if (vrc != 0) return vrc;
    TriPiSpecPrefillProfile *prof = r->spec_profile;
    if (prof) tripi_spec_prefill_phase_push_now(prof, TRIPI_SPF_PHASE_TARGET_HEAD);
    int32_t row = (r->last_h_row_idx >= 0) ? r->last_h_row_idx : 0;
    double th0 = mono_sec();
    const float *va_h = (const float *)r->npu_info.va_h_out;
    if (r->fn_inval) r->fn_inval((void *)va_h, (size_t)(row + 1) * (size_t)r->H * sizeof(float));
    int rc = g4_compute_topk_row(r, va_h + (size_t)row * (size_t)r->H, topk);
    r->stats.head_exec_s += (mono_sec() - th0);
    if (prof) tripi_spec_prefill_phase_pop_now(prof, TRIPI_SPF_PHASE_TARGET_HEAD);
    return rc;
}

void tripi_gemma4_slot_detach_active(TriPiGemma4Runner *r) {
    if (!r) return;
    r->active_slot          = -1;
    r->active_synced_pos    = 0;
    r->active_kv_dirty_full = true;
    g4_invalidate_live_prefix(r);
}

int tripi_gemma4_step(TriPiGemma4Runner *r, int32_t tok, bool capture_aux,
                      float *out_aux_1row, float *out_logits_opt, int32_t *out_tok) {
    if (!r) return -1;
    int rc = g4_run_chunk(r, &tok, NULL, 1, 1, false, capture_aux, out_aux_1row);
    if (rc != 0) return rc;
    r->phys_pos += 1;
    return g4_run_head(r, 1, 1, out_tok, out_logits_opt);
}

int tripi_gemma4_step_penalized(
    TriPiGemma4Runner *r,
    int32_t tok,
    bool capture_aux,
    float *out_aux_1row,
    float repeat_penalty,
    const int32_t *recent_ids,
    int n_recent,
    int32_t *out_tok
) {
    if (!r || !out_tok) return -1;
    if (tripi_gemma4_is_quarantined(r)) return -2;
    if (!tripi_gemma4_has_fused_topk(r)) return -1;
    int rc = g4_run_chunk(r, &tok, NULL, 1, 1, false, capture_aux, out_aux_1row);
    if (rc != 0) return rc;
    r->phys_pos += 1;
    double th0 = mono_sec();
    const float *va_h = (const float *)r->npu_info.va_h_out;
    if (r->fn_inval) r->fn_inval((void *)va_h, (size_t)r->H * sizeof(float));
    int32_t tid = 0;
    float tval = 0.0f;
    TriPiG4Topk tk;
    memset(&tk, 0, sizeof(tk));
    tk.top_k = 1;
    tk.repeat_penalty = repeat_penalty;
    tk.recent_ids = recent_ids;
    tk.n_recent = n_recent;
    tk.out_ids = &tid;
    tk.out_vals = &tval;
    rc = g4_compute_topk_row(r, va_h, &tk);
    r->stats.head_exec_s += (mono_sec() - th0);
    if (rc != 0 || tk.n_out <= 0) return -1;
    *out_tok = tid;
    return 0;
}

int tripi_gemma4_verify_batch_penalized(
    TriPiGemma4Runner *r,
    const int32_t *toks,
    int m_ver,
    float repeat_penalty,
    const int32_t *committed_recent,
    int n_committed,
    int32_t *out_ids,
    float *out_aux_opt
) {
    if (!r || !toks || m_ver < 1 || m_ver > 12 || !out_ids) return -1;
    if (tripi_gemma4_is_quarantined(r)) return -2;
    if (!tripi_gemma4_has_fused_topk(r)) return -1;
    int gm = g4_pick_verify_geom(r, m_ver);
    if (gm < 0) return -1;
    TriPiSpecPrefillProfile *prof = r->spec_profile;
    if (prof) tripi_spec_prefill_phase_push_now(prof, TRIPI_SPF_PHASE_VERIFICATION);
    int rc = g4_run_chunk(r, toks, NULL, m_ver, gm, false, (out_aux_opt != NULL), out_aux_opt);
    r->active_kv_dirty_full = true;
    if (rc != 0) {
        if (prof) tripi_spec_prefill_phase_pop_now(prof, TRIPI_SPF_PHASE_VERIFICATION);
        return rc;
    }

    double th0 = mono_sec();
    const int H = r->H;
    const float *va_h = (const float *)r->npu_info.va_h_out;
    if (r->fn_inval) r->fn_inval((void *)va_h, (size_t)m_ver * (size_t)H * sizeof(float));

    /* Build candidate-path recent window per row: committed_recent (last 64) + toks[1..=j].
     * toks[0] is cur (already appended to committed_recent by caller). Rejected drafts never enter out[]. */
    int base_n = (committed_recent && n_committed > 0) ? ((n_committed > 64) ? 64 : n_committed) : 0;
    const int32_t *base_ptr = (base_n > 0) ? (committed_recent + (n_committed - base_n)) : NULL;
    int32_t path_rec[80];
    if (base_n > 0) memcpy(path_rec, base_ptr, (size_t)base_n * sizeof(int32_t));

    for (int j = 0; j < m_ver; j++) {
        if (j > 0) {
            path_rec[base_n + (j - 1)] = toks[j];
        }
        int total_len = base_n + j;
        int tail_n = (total_len > 64) ? 64 : total_len;
        const int32_t *tail_ptr = (tail_n > 0) ? (path_rec + (total_len - tail_n)) : NULL;
        int32_t tid = 0;
        float tval = 0.0f;
        TriPiG4Topk tk;
        memset(&tk, 0, sizeof(tk));
        tk.top_k = 1;
        tk.repeat_penalty = repeat_penalty;
        tk.recent_ids = tail_ptr;
        tk.n_recent = tail_n;
        tk.out_ids = &tid;
        tk.out_vals = &tval;
        rc = g4_compute_topk_row(r, va_h + (size_t)j * (size_t)H, &tk);
        if (rc != 0 || tk.n_out <= 0) {
            r->stats.head_exec_s += (mono_sec() - th0);
            if (prof) tripi_spec_prefill_phase_pop_now(prof, TRIPI_SPF_PHASE_VERIFICATION);
            return -1;
        }
        out_ids[j] = tid;
    }
    r->stats.head_exec_s += (mono_sec() - th0);
    if (prof) tripi_spec_prefill_phase_pop_now(prof, TRIPI_SPF_PHASE_VERIFICATION);
    return 0;
}

int tripi_gemma4_verify_batch(TriPiGemma4Runner *r, const int32_t *toks, int m_ver,
                              int32_t *out_ids, float *out_aux_opt, float *out_logits_opt) {
    if (!r || !toks || m_ver < 1 || m_ver > 12) return -1;
    if (tripi_gemma4_is_quarantined(r)) return -2;
    int gm = g4_pick_verify_geom(r, m_ver);
    if (gm < 0) return -1;
    TriPiSpecPrefillProfile *prof = r->spec_profile;
    if (prof) tripi_spec_prefill_phase_push_now(prof, TRIPI_SPF_PHASE_VERIFICATION);
    int rc = g4_run_chunk(r, toks, NULL, m_ver, gm, false, (out_aux_opt != NULL), out_aux_opt);
    r->active_kv_dirty_full = true;
    if (rc == 0) {
        rc = g4_run_head(r, gm, m_ver, out_ids, out_logits_opt);
    }
    if (prof) tripi_spec_prefill_phase_pop_now(prof, TRIPI_SPF_PHASE_VERIFICATION);
    return rc;
}

void tripi_gemma4_commit_pos(TriPiGemma4Runner *r, int n_commit) {
    if (r && n_commit > 0) {
        r->phys_pos += n_commit;
        r->active_kv_dirty_full = true;
    }
}

/* ============================================================================
 * W4 / W9.1: Gemma-4 Multi-Slot KV Management & Batched Head / Forward
 * ============================================================================ */

#define G4_KV_PAR_THRESH_BYTES (256u * 1024u)
#define G4_KV_PAR_MAX_RAW_OPS  (G4_MAX_KV_LAYERS * 4)
#define G4_KV_PAR_MAX_CHUNKS   512

typedef struct {
    uint8_t *dst;
    uint8_t *src;
    size_t   len;
} G4KvSliceOp;

typedef struct {
    const G4KvSliceOp *ops;
    int                n_ops;
    bool               is_save;
    g4_cache_fn        fn_inval;
    g4_cache_fn        fn_clean;
    _Atomic int        next_op;
} G4KvParCtx;

static void g4_kv_transfer_worker(int tid, int nt, void *arg) {
    (void)tid;
    (void)nt;
    G4KvParCtx *ctx = (G4KvParCtx *)arg;
    for (;;) {
        int idx = atomic_fetch_add_explicit(&ctx->next_op, 1, memory_order_relaxed);
        if (idx >= ctx->n_ops) break;
        const G4KvSliceOp *op = &ctx->ops[idx];
        if (ctx->is_save) {
            if (ctx->fn_inval) ctx->fn_inval(op->src, op->len);
            memcpy(op->dst, op->src, op->len);
        } else {
            memcpy(op->dst, op->src, op->len);
            if (ctx->fn_clean) ctx->fn_clean(op->dst, op->len);
        }
    }
}

static TriPiExecutor *g4_ensure_kv_exec(TriPiGemma4Runner *r) {
    if (!r) return NULL;
    if (r->kv_exec_inited) return r->kv_exec;
    r->kv_exec_inited = true;

    int nt = r->kv_threads_cfg;
    if (nt <= 0) {
        long n_cpu = sysconf(_SC_NPROCESSORS_ONLN);
        nt = (n_cpu > 1) ? (int)n_cpu : 1;
        if (nt > 4) nt = 4;
    } else if (nt > 8) {
        nt = 8;
    }
    if (nt <= 1) return NULL;

    TriPiExecutorConfig cfg;
    tripi_executor_config_default(&cfg);
    cfg.n_threads  = nt;
    cfg.cpu_ids    = NULL;
    cfg.weights    = NULL;
    cfg.spin_limit = 1; /* sleep immediately after KV copy so NPU/CIX threads see zero contention */
    cfg.pin_caller = false;
    r->kv_exec = tripi_executor_create(&cfg);
    return r->kv_exec;
}

static void g4_kv_transfer_parallel(TriPiGemma4Runner *r, const G4KvSliceOp *raw_ops, int n_raw,
                                    size_t total_bytes, bool is_save,
                                    g4_cache_fn fn_inval, g4_cache_fn fn_clean) {
    if (n_raw <= 0 || total_bytes == 0u) return;
    TriPiExecutor *ex = (total_bytes >= G4_KV_PAR_THRESH_BYTES) ? g4_ensure_kv_exec(r) : NULL;
    if (!ex) {
        for (int i = 0; i < n_raw; i++) {
            const G4KvSliceOp *op = &raw_ops[i];
            if (is_save) {
                if (fn_inval) fn_inval(op->src, op->len);
                memcpy(op->dst, op->src, op->len);
            } else {
                memcpy(op->dst, op->src, op->len);
                if (fn_clean) fn_clean(op->dst, op->len);
            }
        }
        return;
    }

    int nt = tripi_executor_get_active_threads(ex);
    if (nt < 2) nt = 2;
    size_t chunk_sz = total_bytes / (size_t)(nt * 4);
    if (chunk_sz < (256u * 1024u))  chunk_sz = 256u * 1024u;
    if (chunk_sz > (1024u * 1024u)) chunk_sz = 1024u * 1024u;
    chunk_sz = (chunk_sz + 63u) & ~(size_t)63u;

    G4KvSliceOp chunks[G4_KV_PAR_MAX_CHUNKS];
    int n_chunks = 0;
    for (int i = 0; i < n_raw; i++) {
        size_t rem = raw_ops[i].len;
        size_t off = 0u;
        int reserve = n_raw - 1 - i;
        while (rem > 0u) {
            if (n_chunks + 1 + reserve >= G4_KV_PAR_MAX_CHUNKS) {
                chunks[n_chunks].dst = raw_ops[i].dst + off;
                chunks[n_chunks].src = raw_ops[i].src + off;
                chunks[n_chunks].len = rem;
                n_chunks++;
                break;
            }
            size_t take = (rem > chunk_sz) ? chunk_sz : rem;
            chunks[n_chunks].dst = raw_ops[i].dst + off;
            chunks[n_chunks].src = raw_ops[i].src + off;
            chunks[n_chunks].len = take;
            n_chunks++;
            off += take;
            rem -= take;
        }
    }

    G4KvParCtx pctx;
    pctx.ops      = chunks;
    pctx.n_ops    = n_chunks;
    pctx.is_save  = is_save;
    pctx.fn_inval = fn_inval;
    pctx.fn_clean = fn_clean;
    atomic_init(&pctx.next_op, 0);
    tripi_executor_dispatch(ex, g4_kv_transfer_worker, &pctx);
}

static size_t g4_layer_kv_row_bytes(const TriPiGemma4Runner *r, int l) {
    bool is_swa = (r->is_swa[l] != 0);
    int32_t hd  = is_swa ? r->hd_swa : r->hd_glob;
    return (size_t)r->nkv * (size_t)hd * sizeof(uint16_t);
}

static int32_t g4_layer_kv_ring(const TriPiGemma4Runner *r, int l) {
    return (r->is_swa[l] != 0) ? r->info.local_kv_ring : r->info.global_kv_ring;
}

static int32_t g4_layer_active_kv_rows(const TriPiGemma4Runner *r, int l,
                                       int32_t phys_pos, int32_t phys_offset, int32_t n_rebases) {
    int32_t ring = g4_layer_kv_ring(r, l);
    if (ring <= 0) return 0;
    if (n_rebases != 0 || phys_offset != 0 || phys_pos >= ring) return ring;
    if (phys_pos <= 0) return 0;
    return phys_pos;
}

static size_t g4_layer_kv_bytes(const TriPiGemma4Runner *r, int l) {
    int32_t ring = g4_layer_kv_ring(r, l);
    if (ring <= 0) return 0u;
    return (size_t)ring * g4_layer_kv_row_bytes(r, l);
}

/* Active prefix byte range for layer l: when unrewound (n_rebases == 0 && phys_offset == 0)
 * and phys_pos < ring, both SWA (_g4_row(t)=t%ring) and global (_g4_row(t)=t for t<ring)
 * populate strictly [0 .. phys_pos). Copying only active rows avoids touching tail pages
 * in the lazy anonymous kv_blob mirror and cuts save/load/copy traffic & RSS proportionally. */
static size_t g4_layer_active_kv_bytes(const TriPiGemma4Runner *r, int l,
                                       int32_t phys_pos, int32_t phys_offset, int32_t n_rebases) {
    int32_t rows = g4_layer_active_kv_rows(r, l, phys_pos, phys_offset, n_rebases);
    if (rows <= 0) return 0u;
    return (size_t)rows * g4_layer_kv_row_bytes(r, l);
}

static size_t g4_total_kv_blob_bytes(const TriPiGemma4Runner *r) {
    size_t total = 0;
    for (int l = 0; l < r->own_lim; l++) {
        if (!r->npu_info.va_kv_k[l] || !r->npu_info.va_kv_v[l]) continue;
        total += 2u * g4_layer_kv_bytes(r, l);
    }
    return total;
}

static int g4_slot_ensure_alloc(TriPiGemma4Runner *r, int slot_id) {
    if (!r || slot_id < 0 || slot_id >= TRIPI_G4_MAX_SLOTS) return -1;
    G4SlotState *sl = &r->slots[slot_id];
    if (sl->allocated && sl->kv_blob) return 0;
    size_t need = g4_total_kv_blob_bytes(r);
    if (need == 0) {
        sl->allocated = true;
        sl->kv_blob = NULL;
        sl->kv_blob_bytes = 0u;
        sl->kv_blob_map_bytes = 0u;
        sl->kv_blob_synced = (sl->phys_pos == 0 && sl->phys_offset == 0 && sl->n_rebases == 0);
        return 0;
    }
    size_t map_bytes = 0u;
    uint8_t *buf = (uint8_t *)tripi_anon_kv_alloc(need, &map_bytes);
    if (!buf) return -1;
    sl->kv_blob = buf;
    sl->kv_blob_bytes = need;
    sl->kv_blob_map_bytes = map_bytes;
    sl->allocated = true;
    sl->kv_blob_synced = (sl->phys_pos == 0 && sl->phys_offset == 0 && sl->n_rebases == 0);
    return 0;
}

int tripi_gemma4_slot_save_live(TriPiGemma4Runner *r, int slot_id) {
    if (!r || slot_id < 0 || slot_id >= TRIPI_G4_MAX_SLOTS) return -1;
    if (g4_slot_ensure_alloc(r, slot_id) != 0) return -1;
    G4SlotState *sl = &r->slots[slot_id];

    bool can_incremental =
        (r->active_slot == slot_id) &&
        sl->kv_blob_synced &&
        !r->active_kv_dirty_full &&
        r->phys_offset == sl->phys_offset &&
        r->n_rebases   == sl->n_rebases &&
        r->mkkv_active == sl->mkkv_active &&
        memcmp(r->kv_min_pos, sl->kv_min_pos, sizeof(sl->kv_min_pos)) == 0 &&
        r->phys_pos >= r->active_synced_pos;

    G4KvSliceOp ops[G4_KV_PAR_MAX_RAW_OPS];
    int n_ops = 0;
    size_t total_bytes = 0u;

    if (can_incremental) {
        if (r->phys_pos > r->active_synced_pos && sl->kv_blob && sl->kv_blob_bytes > 0u) {
            size_t off = 0u;
            for (int l = 0; l < r->own_lim; l++) {
                uint8_t *kva = (uint8_t *)r->npu_info.va_kv_k[l];
                uint8_t *vva = (uint8_t *)r->npu_info.va_kv_v[l];
                if (!kva || !vva) continue;
                size_t lb = g4_layer_kv_bytes(r, l);
                size_t rb = g4_layer_kv_row_bytes(r, l);
                int32_t ring = g4_layer_kv_ring(r, l);
                int32_t sink = (r->is_swa[l] != 0) ? 0 : r->info.global_kv_sinks;
                int32_t slo[2], shi[2];
                int ns = g4_kv_dirty_spans(r->active_synced_pos, r->phys_pos, ring, sink, slo, shi);
                for (int s = 0; s < ns; s++) {
                    size_t boff = (size_t)slo[s] * rb;
                    size_t blen = (size_t)(shi[s] - slo[s]) * rb;
                    if (blen == 0u) continue;
                    ops[n_ops++] = (G4KvSliceOp){ sl->kv_blob + off + boff,      kva + boff, blen };
                    ops[n_ops++] = (G4KvSliceOp){ sl->kv_blob + off + lb + boff, vva + boff, blen };
                    total_bytes += 2u * blen;
                }
                off += 2u * lb;
            }
            if (n_ops > 0) {
                g4_kv_transfer_parallel(r, ops, n_ops, total_bytes, true, r->fn_inval, NULL);
            }
        }
        sl->phys_pos = r->phys_pos;
        if (sl->prefix_tag != 0u) {
            bool any_left = false;
            for (int l = 0; l < r->own_lim && l < G4_MAX_KV_LAYERS; l++) {
                if (r->live_prefix_tag[l] == sl->prefix_tag) {
                    if (r->live_prefix_lo[l] > sl->prefix_lo[l]) sl->prefix_lo[l] = r->live_prefix_lo[l];
                    if (r->live_prefix_hi[l] < sl->prefix_hi[l]) sl->prefix_hi[l] = r->live_prefix_hi[l];
                    if (sl->prefix_lo[l] < sl->prefix_hi[l]) any_left = true;
                    else { sl->prefix_lo[l] = 0; sl->prefix_hi[l] = 0; }
                } else {
                    sl->prefix_lo[l] = 0;
                    sl->prefix_hi[l] = 0;
                }
            }
            if (!any_left) sl->prefix_tag = 0u;
        }
        sl->kv_blob_synced      = true;
        r->active_slot          = slot_id;
        r->active_synced_pos    = r->phys_pos;
        r->active_kv_dirty_full = false;
        return 0;
    }

    /* Full active save path: release stale tail pages only when the active footprint shrinks. */
    bool old_full = (sl->n_rebases != 0 || sl->phys_offset != 0);
    bool new_full = (r->n_rebases != 0 || r->phys_offset != 0);
    if (sl->kv_blob && sl->kv_blob_map_bytes > 0u &&
        ((old_full && !new_full) || (!old_full && !new_full && sl->phys_pos > r->phys_pos))) {
        tripi_anon_kv_dontneed(sl->kv_blob, sl->kv_blob_map_bytes);
    }

    bool same_slot = (r->active_slot == slot_id);
    sl->phys_pos    = r->phys_pos;
    sl->phys_offset = r->phys_offset;
    sl->n_rebases   = r->n_rebases;
    memcpy(sl->kv_min_pos, r->kv_min_pos, sizeof(sl->kv_min_pos));
    sl->mkkv_active = r->mkkv_active;
    if (sl->kv_blob && sl->kv_blob_bytes > 0u) {
        size_t off = 0u;
        for (int l = 0; l < r->own_lim; l++) {
            uint8_t *kva = (uint8_t *)r->npu_info.va_kv_k[l];
            uint8_t *vva = (uint8_t *)r->npu_info.va_kv_v[l];
            if (!kva || !vva) continue;
            size_t lb = g4_layer_kv_bytes(r, l);
            size_t ab = g4_layer_active_kv_bytes(r, l, r->phys_pos, r->phys_offset, r->n_rebases);
            if (ab > 0u) {
                ops[n_ops++] = (G4KvSliceOp){ sl->kv_blob + off,      kva, ab };
                ops[n_ops++] = (G4KvSliceOp){ sl->kv_blob + off + lb, vva, ab };
                total_bytes += 2u * ab;
            }
            off += 2u * lb;
        }
        if (n_ops > 0) {
            g4_kv_transfer_parallel(r, ops, n_ops, total_bytes, true, r->fn_inval, NULL);
        }
    }
    if (same_slot && sl->prefix_tag != 0u && !new_full) {
        bool any_left = false;
        for (int l = 0; l < r->own_lim && l < G4_MAX_KV_LAYERS; l++) {
            int32_t act = g4_layer_active_kv_rows(r, l, sl->phys_pos, sl->phys_offset, sl->n_rebases);
            if (r->live_prefix_tag[l] == sl->prefix_tag) {
                if (r->live_prefix_lo[l] > sl->prefix_lo[l]) sl->prefix_lo[l] = r->live_prefix_lo[l];
                if (r->live_prefix_hi[l] < sl->prefix_hi[l]) sl->prefix_hi[l] = r->live_prefix_hi[l];
                if (sl->prefix_hi[l] > act) sl->prefix_hi[l] = act;
                if (sl->prefix_lo[l] < sl->prefix_hi[l]) any_left = true;
                else { sl->prefix_lo[l] = 0; sl->prefix_hi[l] = 0; }
            } else {
                sl->prefix_lo[l] = 0;
                sl->prefix_hi[l] = 0;
            }
        }
        if (!any_left) sl->prefix_tag = 0u;
    } else {
        sl->prefix_tag = 0u;
        memset(sl->prefix_lo, 0, sizeof(sl->prefix_lo));
        memset(sl->prefix_hi, 0, sizeof(sl->prefix_hi));
    }
    sl->kv_blob_synced      = true;
    r->active_slot          = slot_id;
    r->active_synced_pos    = r->phys_pos;
    r->active_kv_dirty_full = false;
    return 0;
}

int tripi_gemma4_slot_load_live(TriPiGemma4Runner *r, int slot_id) {
    if (!r || slot_id < 0 || slot_id >= TRIPI_G4_MAX_SLOTS) return -1;
    if (r->active_slot == slot_id) return 0;
    if (r->active_slot >= 0 && r->active_slot < TRIPI_G4_MAX_SLOTS && r->slots[r->active_slot].allocated) {
        if (tripi_gemma4_slot_save_live(r, r->active_slot) != 0) return -1;
    }
    if (g4_slot_ensure_alloc(r, slot_id) != 0) return -1;
    G4SlotState *sl = &r->slots[slot_id];
    r->phys_pos    = sl->phys_pos;
    r->phys_offset = sl->phys_offset;
    r->n_rebases   = sl->n_rebases;
    memcpy(r->kv_min_pos, sl->kv_min_pos, sizeof(r->kv_min_pos));
    r->mkkv_active = sl->mkkv_active;
    g4_sync_kv_min_pos(r);
    tripi_gemma4_clear_attn_sculpt(r);

    if (sl->kv_blob && sl->kv_blob_bytes > 0u) {
        G4KvSliceOp ops[G4_KV_PAR_MAX_RAW_OPS];
        int n_ops = 0;
        size_t total_bytes = 0u;
        size_t off = 0u;
        bool unrewound = (sl->n_rebases == 0 && sl->phys_offset == 0);
        for (int l = 0; l < r->own_lim; l++) {
            uint8_t *kva = (uint8_t *)r->npu_info.va_kv_k[l];
            uint8_t *vva = (uint8_t *)r->npu_info.va_kv_v[l];
            if (!kva || !vva) continue;
            size_t lb = g4_layer_kv_bytes(r, l);
            size_t rb = g4_layer_kv_row_bytes(r, l);
            int32_t act_rows = g4_layer_active_kv_rows(r, l, sl->phys_pos, sl->phys_offset, sl->n_rebases);
            if (act_rows > 0) {
                int32_t skip_lo = 0, skip_hi = 0;
                if (unrewound && sl->prefix_tag != 0u && sl->prefix_tag == r->live_prefix_tag[l]) {
                    int32_t ilo = (sl->prefix_lo[l] > r->live_prefix_lo[l]) ? sl->prefix_lo[l] : r->live_prefix_lo[l];
                    int32_t ihi = (sl->prefix_hi[l] < r->live_prefix_hi[l]) ? sl->prefix_hi[l] : r->live_prefix_hi[l];
                    if (ilo < 0) ilo = 0;
                    if (ihi > act_rows) ihi = act_rows;
                    if (ihi > ilo) {
                        skip_lo = ilo;
                        skip_hi = ihi;
                    }
                }
                if (skip_lo < skip_hi) {
                    if (skip_lo > 0) {
                        size_t blen = (size_t)skip_lo * rb;
                        ops[n_ops++] = (G4KvSliceOp){ kva, sl->kv_blob + off,      blen };
                        ops[n_ops++] = (G4KvSliceOp){ vva, sl->kv_blob + off + lb, blen };
                        total_bytes += 2u * blen;
                    }
                    if (skip_hi < act_rows) {
                        size_t boff = (size_t)skip_hi * rb;
                        size_t blen = (size_t)(act_rows - skip_hi) * rb;
                        ops[n_ops++] = (G4KvSliceOp){ kva + boff, sl->kv_blob + off + boff,      blen };
                        ops[n_ops++] = (G4KvSliceOp){ vva + boff, sl->kv_blob + off + lb + boff, blen };
                        total_bytes += 2u * blen;
                    }
                } else {
                    size_t ab = (size_t)act_rows * rb;
                    ops[n_ops++] = (G4KvSliceOp){ kva, sl->kv_blob + off,      ab };
                    ops[n_ops++] = (G4KvSliceOp){ vva, sl->kv_blob + off + lb, ab };
                    total_bytes += 2u * ab;
                }
            }
            if (unrewound && sl->prefix_tag != 0u && sl->prefix_lo[l] < sl->prefix_hi[l] &&
                sl->prefix_lo[l] < act_rows) {
                r->live_prefix_tag[l] = sl->prefix_tag;
                r->live_prefix_lo[l]  = (sl->prefix_lo[l] > 0) ? sl->prefix_lo[l] : 0;
                r->live_prefix_hi[l]  = (sl->prefix_hi[l] < act_rows) ? sl->prefix_hi[l] : act_rows;
            } else {
                r->live_prefix_tag[l] = 0u;
                r->live_prefix_lo[l]  = 0;
                r->live_prefix_hi[l]  = 0;
            }
            off += 2u * lb;
        }
        if (n_ops > 0) {
            g4_kv_transfer_parallel(r, ops, n_ops, total_bytes, false, NULL, r->fn_clean);
        }
    } else {
        g4_invalidate_live_prefix(r);
    }

    if (sl->phys_pos == 0 && sl->phys_offset == 0 && sl->n_rebases == 0) {
        sl->kv_blob_synced = true;
    }
    r->active_slot          = slot_id;
    r->active_synced_pos    = sl->phys_pos;
    r->active_kv_dirty_full = !sl->kv_blob_synced;
    return 0;
}

int tripi_gemma4_slot_reset(TriPiGemma4Runner *r, int slot_id) {
    if (!r || slot_id < 0 || slot_id >= TRIPI_G4_MAX_SLOTS) return -1;
    if (g4_slot_ensure_alloc(r, slot_id) != 0) return -1;
    G4SlotState *sl = &r->slots[slot_id];
    sl->phys_pos       = 0;
    sl->phys_offset    = 0;
    sl->n_rebases      = 0;
    memset(sl->kv_min_pos, 0, sizeof(sl->kv_min_pos));
    sl->mkkv_active    = false;
    sl->kv_blob_synced = true;
    sl->prefix_tag     = 0u;
    memset(sl->prefix_lo, 0, sizeof(sl->prefix_lo));
    memset(sl->prefix_hi, 0, sizeof(sl->prefix_hi));
    if (sl->kv_blob && sl->kv_blob_map_bytes > 0u) {
        tripi_anon_kv_dontneed(sl->kv_blob, sl->kv_blob_map_bytes);
    }
    if (r->active_slot == slot_id) {
        r->phys_pos             = 0;
        r->phys_offset          = 0;
        r->n_rebases            = 0;
        r->active_synced_pos    = 0;
        r->active_kv_dirty_full = false;
        g4_invalidate_live_prefix(r);
        memset(r->kv_min_pos, 0, sizeof(r->kv_min_pos));
        r->mkkv_active = false;
        g4_sync_kv_min_pos(r);
        tripi_gemma4_clear_attn_sculpt(r);
    }
    return 0;
}

int tripi_gemma4_slot_free(TriPiGemma4Runner *r, int slot_id) {
    if (!r || slot_id < 0 || slot_id >= TRIPI_G4_MAX_SLOTS) return -1;
    if (r->active_slot == slot_id) {
        r->active_slot          = -1;
        r->active_synced_pos    = 0;
        r->active_kv_dirty_full = true;
        g4_invalidate_live_prefix(r);
    }
    tripi_anon_kv_free(r->slots[slot_id].kv_blob, r->slots[slot_id].kv_blob_map_bytes);
    memset(&r->slots[slot_id], 0, sizeof(G4SlotState));
    return 0;
}

int tripi_gemma4_slot_copy(TriPiGemma4Runner *r, int dst_slot, int src_slot) {
    if (!r || dst_slot < 0 || dst_slot >= TRIPI_G4_MAX_SLOTS ||
        src_slot < 0 || src_slot >= TRIPI_G4_MAX_SLOTS) return -1;
    if (dst_slot == src_slot) return 0;
    if (r->active_slot == src_slot) {
        if (tripi_gemma4_slot_save_live(r, src_slot) != 0) return -1;
    }
    if (!r->slots[src_slot].allocated) return -1;
    if (g4_slot_ensure_alloc(r, dst_slot) != 0) return -1;
    G4SlotState *dst = &r->slots[dst_slot];
    G4SlotState *src = &r->slots[src_slot];
    bool old_full = (dst->n_rebases != 0 || dst->phys_offset != 0);
    bool new_full = (src->n_rebases != 0 || src->phys_offset != 0);
    if (dst->kv_blob && dst->kv_blob_map_bytes > 0u &&
        ((old_full && !new_full) || (!old_full && !new_full && dst->phys_pos > src->phys_pos))) {
        tripi_anon_kv_dontneed(dst->kv_blob, dst->kv_blob_map_bytes);
    }
    dst->phys_pos    = src->phys_pos;
    dst->phys_offset = src->phys_offset;
    dst->n_rebases   = src->n_rebases;
    memcpy(dst->kv_min_pos, src->kv_min_pos, sizeof(dst->kv_min_pos));
    dst->mkkv_active = src->mkkv_active;
    if (dst->kv_blob && src->kv_blob && dst->kv_blob_bytes == src->kv_blob_bytes &&
        dst->kv_blob_bytes > 0u) {
        G4KvSliceOp ops[G4_KV_PAR_MAX_RAW_OPS];
        int n_ops = 0;
        size_t total_bytes = 0u;
        size_t off = 0u;
        for (int l = 0; l < r->own_lim; l++) {
            if (!r->npu_info.va_kv_k[l] || !r->npu_info.va_kv_v[l]) continue;
            size_t lb = g4_layer_kv_bytes(r, l);
            size_t ab = g4_layer_active_kv_bytes(r, l, src->phys_pos, src->phys_offset, src->n_rebases);
            if (ab > 0u) {
                ops[n_ops++] = (G4KvSliceOp){ dst->kv_blob + off,      src->kv_blob + off,      ab };
                ops[n_ops++] = (G4KvSliceOp){ dst->kv_blob + off + lb, src->kv_blob + off + lb, ab };
                total_bytes += 2u * ab;
            }
            off += 2u * lb;
        }
        if (n_ops > 0) {
            g4_kv_transfer_parallel(r, ops, n_ops, total_bytes, true, NULL, NULL);
        }
    }

    /* Assign or propagate an exact shared-prefix lineage tag for unrewound copies. */
    if (!new_full && src->phys_pos > 0) {
        bool src_has_intact = false;
        if (src->prefix_tag != 0u) {
            for (int l = 0; l < r->own_lim && l < G4_MAX_KV_LAYERS; l++) {
                if (src->prefix_lo[l] < src->prefix_hi[l]) { src_has_intact = true; break; }
            }
        }
        if (!src_has_intact) {
            uint64_t tag = ++r->next_prefix_tag;
            if (tag == 0u) tag = ++r->next_prefix_tag;
            src->prefix_tag = tag;
            bool live_matches_src =
                (r->active_slot == src_slot) &&
                src->kv_blob_synced &&
                !r->active_kv_dirty_full &&
                r->phys_pos == src->phys_pos &&
                r->phys_pos == r->active_synced_pos &&
                r->phys_offset == src->phys_offset &&
                r->n_rebases == src->n_rebases &&
                r->mkkv_active == src->mkkv_active &&
                memcmp(r->kv_min_pos, src->kv_min_pos, sizeof(src->kv_min_pos)) == 0;
            for (int l = 0; l < r->own_lim && l < G4_MAX_KV_LAYERS; l++) {
                int32_t act = g4_layer_active_kv_rows(r, l, src->phys_pos, 0, 0);
                src->prefix_lo[l] = 0;
                src->prefix_hi[l] = act;
                if (live_matches_src) {
                    r->live_prefix_tag[l] = tag;
                    r->live_prefix_lo[l]  = 0;
                    r->live_prefix_hi[l]  = act;
                }
            }
        }
        dst->prefix_tag = src->prefix_tag;
        memcpy(dst->prefix_lo, src->prefix_lo, sizeof(dst->prefix_lo));
        memcpy(dst->prefix_hi, src->prefix_hi, sizeof(dst->prefix_hi));
    } else {
        dst->prefix_tag = 0u;
        memset(dst->prefix_lo, 0, sizeof(dst->prefix_lo));
        memset(dst->prefix_hi, 0, sizeof(dst->prefix_hi));
    }
    dst->kv_blob_synced = true;

    if (r->active_slot == dst_slot) {
        r->active_slot          = -1;
        r->active_synced_pos    = 0;
        r->active_kv_dirty_full = true;
        g4_invalidate_live_prefix(r);
    }
    return 0;
}

int tripi_gemma4_logits_row(TriPiGemma4Runner *r, const float *h_raw, float *out_logits) {
    if (!r || !h_raw || !out_logits) return -1;
    return g4_compute_full_logits_row(r, h_raw, out_logits);
}

static int g4_max_head_geom(const TriPiGemma4Runner *r) {
    int best = -1;
    for (int i = 0; i < r->n_avail_geoms; i++) {
        int gm = r->avail_geoms[i];
        if (gm >= 1 && gm <= 12 && gm > best &&
            tripi_npu_g4_has_graph(r->npu, TRIPI_G4_GRAPH_HEAD, gm)) {
            best = gm;
        }
    }
    return best;
}

static int g4_pick_head_geom(const TriPiGemma4Runner *r, int n_tok) {
    for (int i = 0; i < r->n_avail_geoms; i++) {
        int gm = r->avail_geoms[i];
        if (gm >= n_tok && gm <= 12 &&
            tripi_npu_g4_has_graph(r->npu, TRIPI_G4_GRAPH_HEAD, gm)) {
            return gm;
        }
    }
    return -1;
}

int tripi_gemma4_head_batch_argmax(TriPiGemma4Runner *r, const float *h_rows, int M_tok, int32_t *out_ids) {
    if (!r || !h_rows || M_tok <= 0 || !out_ids) return -1;
    const int H = r->H;

    /* Prefer 3-way NPU + Mali GPU + CPU split head when healthy and graphs exist */
    int max_hgm = g4_max_head_geom(r);
    if (!tripi_gemma4_is_quarantined(r) && r->npu_info.va_h_out != NULL && max_hgm >= 1) {
        int off = 0;
        bool ok = true;
        while (off < M_tok) {
            int rem = M_tok - off;
            int n_chunk = (rem > max_hgm) ? max_hgm : rem;
            int gm = g4_pick_head_geom(r, n_chunk);
            if (gm < 0 && n_chunk > 1) {
                n_chunk = 1;
                gm = g4_pick_head_geom(r, 1);
            }
            if (gm < 0) { ok = false; break; }
            float *va_h = (float *)r->npu_info.va_h_out;
            memcpy(va_h, h_rows + (size_t)off * (size_t)H, (size_t)n_chunk * (size_t)H * sizeof(float));
            for (int p = n_chunk; p < gm; p++) {
                memcpy(va_h + (size_t)p * (size_t)H,
                       h_rows + (size_t)(off + n_chunk - 1) * (size_t)H,
                       (size_t)H * sizeof(float));
            }
            if (r->fn_clean) r->fn_clean(va_h, (size_t)gm * (size_t)H * sizeof(float));
            if (g4_run_head(r, gm, n_chunk, out_ids + off, NULL) != 0) { ok = false; break; }
            off += n_chunk;
        }
        if (ok) {
            return 0;
        }
    }

    double th0 = mono_sec();

    for (int m = 0; m < M_tok; m++) {
        int32_t tid = 0;
        float   tval = 0.0f;
        TriPiG4Topk tk;
        memset(&tk, 0, sizeof(tk));
        tk.top_k = 1;
        tk.repeat_penalty = 1.0f;
        tk.out_ids = &tid;
        tk.out_vals = &tval;
        if (tripi_gemma4_has_fused_topk(r)) {
            if (g4_compute_topk_row(r, h_rows + (size_t)m * (size_t)H, &tk) != 0 || tk.n_out <= 0) return -1;
            out_ids[m] = tid;
        } else {
            const int V = r->info.vocab;
            float *logits = (float *)malloc((size_t)V * sizeof(float));
            if (!logits) return -1;
            int rc = g4_compute_full_logits_row(r, h_rows + (size_t)m * (size_t)H, logits);
            if (rc != 0) { free(logits); return rc; }
            int32_t best_id = 0;
            float best_v = logits[0];
            for (int v = 1; v < V; v++) {
                if (logits[v] > best_v) { best_v = logits[v]; best_id = v; }
            }
            free(logits);
            out_ids[m] = best_id;
        }
    }
    r->stats.head_exec_s += (mono_sec() - th0);
    return 0;
}

int tripi_gemma4_head_batch_topk(TriPiGemma4Runner *r, const float *h_rows, int M_tok, TriPiG4Topk *reqs) {
    if (!r || !h_rows || M_tok <= 0 || !reqs) return -1;
    double th0 = mono_sec();
    const int H = r->H;
    for (int m = 0; m < M_tok; m++) {
        TriPiG4Topk *tk = &reqs[m];
        if (!tk->out_ids || !tk->out_vals || tk->top_k < 1 || tk->top_k > 256) {
            tk->n_out = 0;
            continue;
        }
        int rc = g4_compute_topk_row(r, h_rows + (size_t)m * (size_t)H, tk);
        if (rc != 0) return rc;
    }
    r->stats.head_exec_s += (mono_sec() - th0);
    return 0;
}

/* Activate a slot at pos0 == 0 without loading dead KV bytes from its previous host mirror. */
static int g4_slot_activate_at_zero(TriPiGemma4Runner *r, int slot_id) {
    if (!r || slot_id < 0 || slot_id >= TRIPI_G4_MAX_SLOTS) return -1;
    if (r->active_slot != slot_id &&
        r->active_slot >= 0 && r->active_slot < TRIPI_G4_MAX_SLOTS &&
        r->slots[r->active_slot].allocated) {
        if (tripi_gemma4_slot_save_live(r, r->active_slot) != 0) return -1;
    }
    if (g4_slot_ensure_alloc(r, slot_id) != 0) return -1;
    G4SlotState *sl = &r->slots[slot_id];
    if (sl->kv_blob && sl->kv_blob_map_bytes > 0u &&
        (sl->phys_pos > 0 || sl->phys_offset != 0 || sl->n_rebases != 0)) {
        tripi_anon_kv_dontneed(sl->kv_blob, sl->kv_blob_map_bytes);
    }
    sl->phys_pos       = 0;
    sl->phys_offset    = 0;
    sl->n_rebases      = 0;
    memset(sl->kv_min_pos, 0, sizeof(sl->kv_min_pos));
    sl->mkkv_active    = false;
    sl->kv_blob_synced = true;
    sl->prefix_tag     = 0u;
    memset(sl->prefix_lo, 0, sizeof(sl->prefix_lo));
    memset(sl->prefix_hi, 0, sizeof(sl->prefix_hi));

    r->active_slot          = slot_id;
    r->phys_pos             = 0;
    r->phys_offset          = 0;
    r->n_rebases            = 0;
    r->active_synced_pos    = 0;
    r->active_kv_dirty_full = false;
    g4_invalidate_live_prefix(r);
    memset(r->kv_min_pos, 0, sizeof(r->kv_min_pos));
    r->mkkv_active = false;
    g4_sync_kv_min_pos(r);
    tripi_gemma4_clear_attn_sculpt(r);
    return 0;
}

static int g4_activate_batch_slot(TriPiGemma4Runner *r, int sid, int pos0) {
    if (pos0 == 0) {
        return g4_slot_activate_at_zero(r, sid);
    }
    if (tripi_gemma4_slot_load_live(r, sid) != 0) return -1;
    int32_t slot_logical_pos = r->phys_offset + r->phys_pos;
    if (pos0 != slot_logical_pos) return -1;
    return 0;
}

static int g4_ensure_batch_h_buf(TriPiGemma4Runner *r, int need_rows) {
    if (need_rows <= r->batch_h_cap && r->batch_h_buf) return 0;
    float *nb = (float *)aligned64_alloc((size_t)need_rows * (size_t)r->H * sizeof(float));
    if (!nb) return -1;
    free(r->batch_h_buf);
    r->batch_h_buf = nb;
    r->batch_h_cap = need_rows;
    return 0;
}

static int g4_ensure_batch_ple_scratch(TriPiGemma4Runner *r, int extra_rows) {
    if (extra_rows <= 0) return 0;
    if (extra_rows > r->batch_x_cap || !r->batch_x_buf) {
        float *nx = (float *)aligned64_alloc((size_t)extra_rows * (size_t)r->H * sizeof(float));
        if (!nx) return -1;
        free(r->batch_x_buf);
        r->batch_x_buf = nx;
        r->batch_x_cap = extra_rows;
    }
    if (extra_rows > r->batch_ple_cap || !r->batch_ple_buf) {
        float *np = (float *)aligned64_alloc((size_t)extra_rows * (size_t)r->nl * (size_t)r->PLE * sizeof(float));
        if (!np) return -1;
        free(r->batch_ple_buf);
        r->batch_ple_buf = np;
        r->batch_ple_cap = extra_rows;
    }
    return 0;
}

/* Pick a batched PLE geometry for G >= 2 decode tokens, preferring M <= 4 so PLE uses the exact M=1 split. */
static int g4_pick_batch_ple_geom(const TriPiGemma4Runner *r, int rem, int *out_group_n) {
    int max_prow = (r->info.ple_rows < 12) ? r->info.ple_rows : 12;
    if (rem < 2 || max_prow < 2) return -1;

    int max4 = (max_prow < 4) ? max_prow : 4;
    int target4 = (rem < max4) ? rem : max4;
    for (int gm = target4; gm <= max4; gm++) {
        if (gm >= 2 && tripi_npu_g4_has_graph(r->npu, TRIPI_G4_GRAPH_PLE, gm)) {
            *out_group_n = target4;
            return gm;
        }
    }
    int target12 = (rem < max_prow) ? rem : max_prow;
    for (int gm = target12; gm <= max_prow; gm++) {
        if (gm >= 2 && tripi_npu_g4_has_graph(r->npu, TRIPI_G4_GRAPH_PLE, gm)) {
            *out_group_n = target12;
            return gm;
        }
    }
    return -1;
}

/* Exact multi-slot batch forward: resident-first slot ordering, incremental dirty-row KV save,
 * shared-prefix skipping, parallel KV transfer, batched PLE(M=B), and batched HEAD(M=B). */
int tripi_gemma4_batch_forward(
    TriPiGemma4Runner *r,
    int B,
    const int *slot_ids,
    const int *pos0s,
    const int *lens,
    const int32_t *flat_ids,
    int is_verify,
    int32_t *out_argmax_opt,
    float *out_h_final_opt
) {
    if (!r || B <= 0 || !slot_ids || !pos0s || !lens || !flat_ids) return -1;
    if (tripi_gemma4_is_quarantined(r)) return -2;
    if (is_verify) return -1; /* Gemma-4 multi-slot verify uses plain B-slot decode */

    int stack_offs[64];
    int stack_ord[64];
    int *tok_offs = (B <= 64) ? stack_offs : (int *)malloc((size_t)B * sizeof(int));
    int *order    = (B <= 64) ? stack_ord  : (int *)malloc((size_t)B * sizeof(int));
    if (!tok_offs || !order) {
        if (tok_offs != stack_offs) free(tok_offs);
        if (order    != stack_ord)  free(order);
        return -1;
    }

    int total_toks = 0;
    bool all_decode   = true;
    bool all_distinct = true;
    uint8_t seen_slot[TRIPI_G4_MAX_SLOTS];
    memset(seen_slot, 0, sizeof(seen_slot));
    for (int b = 0; b < B; b++) {
        int sid = slot_ids[b];
        int n   = lens[b];
        if (sid < 0 || sid >= TRIPI_G4_MAX_SLOTS || n <= 0 || pos0s[b] < 0) {
            if (tok_offs != stack_offs) free(tok_offs);
            if (order    != stack_ord)  free(order);
            return -1;
        }
        if (seen_slot[sid]) all_distinct = false;
        seen_slot[sid] = 1u;
        if (n != 1) all_decode = false;
        tok_offs[b] = total_toks;
        order[b]    = b;
        for (int t = 0; t < n; t++) {
            int32_t tid = flat_ids[total_toks + t];
            if (tid < 0 || tid >= r->info.vocab) {
                if (tok_offs != stack_offs) free(tok_offs);
                if (order    != stack_ord)  free(order);
                return -1;
            }
        }
        total_toks += n;
    }

    /* Fail closed before mutating any state for all batches (including duplicate slot_ids). */
    int64_t sim_pos[TRIPI_G4_MAX_SLOTS];
    uint8_t sim_init[TRIPI_G4_MAX_SLOTS];
    memset(sim_init, 0, sizeof(sim_init));
    for (int b = 0; b < B; b++) {
        int sid = slot_ids[b];
        if (!sim_init[sid]) {
            if (sid == r->active_slot) {
                sim_pos[sid] = (int64_t)r->phys_offset + (int64_t)r->phys_pos;
            } else if (r->slots[sid].allocated) {
                sim_pos[sid] = (int64_t)r->slots[sid].phys_offset + (int64_t)r->slots[sid].phys_pos;
            } else {
                sim_pos[sid] = 0;
            }
            sim_init[sid] = 1u;
        }
        if (pos0s[b] == 0) {
            sim_pos[sid] = (int64_t)lens[b];
        } else {
            if ((int64_t)pos0s[b] != sim_pos[sid]) {
                if (tok_offs != stack_offs) free(tok_offs);
                if (order    != stack_ord)  free(order);
                return -1;
            }
            sim_pos[sid] += (int64_t)lens[b];
        }
    }

    /* Resident-first slot ordering (only when all slots are distinct so intra-slot order is preserved). */
    if (all_distinct && B >= 2 && r->active_slot >= 0) {
        for (int k = 1; k < B; k++) {
            if (slot_ids[k] == r->active_slot && pos0s[k] > 0) {
                int tmp  = order[0];
                order[0] = order[k];
                order[k] = tmp;
                break;
            }
        }
    }

    const int H = r->H;
    bool use_batch_head = (r->batch_head_enabled && out_argmax_opt != NULL && B >= 2 &&
                           r->npu_info.va_h_out != NULL &&
                           g4_max_head_geom(r) >= 2);
    float *h_collect = out_h_final_opt;
    if (!h_collect && use_batch_head) {
        if (g4_ensure_batch_h_buf(r, B) == 0) {
            h_collect = r->batch_h_buf;
        } else {
            use_batch_head = false;
        }
    }

    bool can_batch_ple = (r->batch_ple_enabled && all_decode && B >= 2 &&
                          r->npu_info.va_x_in != NULL && r->npu_info.va_ple_in != NULL &&
                          r->info.ple_rows >= 2 &&
                          tripi_npu_g4_has_graph(r->npu, TRIPI_G4_GRAPH_FULL_35L, 1));

    tripi_gemma4_clear_attn_sculpt(r);

    int rc = 0;
    int idx = 0;
    while (idx < B) {
        int rem = B - idx;
        int grp_n = 0;
        int gm_ple = can_batch_ple ? g4_pick_batch_ple_geom(r, rem, &grp_n) : -1;
        if (gm_ple >= 2 && grp_n >= 2 && g4_ensure_batch_ple_scratch(r, grp_n - 1) == 0) {
            /* Batched PLE(M=gm_ple): run per_layer_model_proj ONCE for all grp_n decode slots! */
            int32_t pad_ids[12];
            for (int j = 0; j < grp_n; j++) {
                pad_ids[j] = flat_ids[tok_offs[order[idx + j]]];
            }
            for (int j = grp_n; j < gm_ple; j++) {
                pad_ids[j] = pad_ids[grp_n - 1];
            }

            rc = g4_stage_tokens(r, pad_ids, NULL, gm_ple, grp_n, true);
            if (rc != 0) break;

            /* Preserve rows 1..grp_n-1 of va_x_in before FULL_35L(M=1) overwrites va_x_in[0]. */
            const float *va_x = (const float *)r->npu_info.va_x_in;
            memcpy(r->batch_x_buf, va_x + (size_t)H, (size_t)(grp_n - 1) * (size_t)H * sizeof(float));

            rc = g4_exec_graph(r, TRIPI_G4_GRAPH_PLE, gm_ple, 0, NULL);
            if (rc != 0) break;

            /* Copy rows 1..grp_n-1 of va_ple_in out into host scratch once (row 0 is already in place!). */
            const int ple_rows = r->info.ple_rows;
            const int PLE      = r->PLE;
            const size_t ple_row_b  = (size_t)PLE * sizeof(float);
            const size_t ple_span_b = (size_t)(grp_n - 1) * ple_row_b;
            float *va_ple = (float *)r->npu_info.va_ple_in;
            for (int l = 0; l < r->nl; l++) {
                float *src_l1 = va_ple + ((size_t)l * (size_t)ple_rows + 1u) * (size_t)PLE;
                if (r->fn_inval) r->fn_inval(src_l1, ple_span_b);
                for (int j = 1; j < grp_n; j++) {
                    float *dst = r->batch_ple_buf + ((size_t)(j - 1) * (size_t)r->nl + (size_t)l) * (size_t)PLE;
                    memcpy(dst, src_l1 + (size_t)(j - 1) * (size_t)PLE, ple_row_b);
                }
            }

            for (int j = 0; j < grp_n; j++) {
                int b   = order[idx + j];
                int sid = slot_ids[b];
                rc = g4_activate_batch_slot(r, sid, pos0s[b]);
                if (rc != 0) break;

                if (j > 0) {
                    float *va_x_dst = (float *)r->npu_info.va_x_in;
                    memcpy(va_x_dst, r->batch_x_buf + (size_t)(j - 1) * (size_t)H, (size_t)H * sizeof(float));
                    if (r->fn_clean) r->fn_clean(va_x_dst, (size_t)H * sizeof(float));
                    for (int l = 0; l < r->nl; l++) {
                        float *dst0 = va_ple + (size_t)l * (size_t)ple_rows * (size_t)PLE;
                        const float *src_p = r->batch_ple_buf + ((size_t)(j - 1) * (size_t)r->nl + (size_t)l) * (size_t)PLE;
                        memcpy(dst0, src_p, ple_row_b);
                        if (r->fn_clean) r->fn_clean(dst0, ple_row_b);
                    }
                }

                rc = g4_run_body_prestaged(r, 1, 1, false, false, NULL);
                if (rc != 0) break;
                r->phys_pos += 1;

                if (h_collect) {
                    const float *va_h = (const float *)r->npu_info.va_h_out;
                    if (r->fn_inval) r->fn_inval((void *)va_h, (size_t)H * sizeof(float));
                    memcpy(h_collect + (size_t)b * (size_t)H, va_h, (size_t)H * sizeof(float));
                }
                if (!use_batch_head && out_argmax_opt) {
                    rc = g4_run_head(r, 1, 1, &out_argmax_opt[b], NULL);
                    if (rc != 0) break;
                }
            }
            if (rc != 0) break;
            idx += grp_n;
            continue;
        }

        /* Per-slot fallback (B == 1, prefill / mixed lengths, or batched PLE disabled/unavailable). */
        int b   = order[idx];
        int sid = slot_ids[b];
        int n   = lens[b];
        rc = g4_activate_batch_slot(r, sid, pos0s[b]);
        if (rc != 0) break;

        if (n == 1) {
            int32_t tok_in = flat_ids[tok_offs[b]];
            if (use_batch_head || !out_argmax_opt) {
                rc = g4_run_chunk(r, &tok_in, NULL, 1, 1, false, false, NULL);
                if (rc == 0) {
                    r->phys_pos += 1;
                    if (h_collect) {
                        const float *va_h = (const float *)r->npu_info.va_h_out;
                        if (r->fn_inval) r->fn_inval((void *)va_h, (size_t)H * sizeof(float));
                        memcpy(h_collect + (size_t)b * (size_t)H, va_h, (size_t)H * sizeof(float));
                    }
                }
            } else {
                int32_t nt = 0;
                rc = tripi_gemma4_step(r, tok_in, false, NULL, NULL, &nt);
                if (rc == 0) {
                    out_argmax_opt[b] = nt;
                    if (h_collect) {
                        const float *va_h = (const float *)r->npu_info.va_h_out;
                        if (r->fn_inval) r->fn_inval((void *)va_h, (size_t)H * sizeof(float));
                        memcpy(h_collect + (size_t)b * (size_t)H, va_h, (size_t)H * sizeof(float));
                    }
                }
            }
        } else {
            int32_t nt = 0;
            bool do_head_now = (out_argmax_opt != NULL && !use_batch_head);
            rc = tripi_gemma4_prefill(r, flat_ids + tok_offs[b], n, do_head_now, false, 0,
                                      NULL, NULL, NULL, do_head_now ? &nt : NULL);
            if (rc == 0) {
                if (do_head_now) out_argmax_opt[b] = nt;
                if (h_collect) {
                    int32_t last_row = (r->last_h_row_idx >= 0) ? r->last_h_row_idx : 0;
                    const float *va_h = (const float *)r->npu_info.va_h_out + (size_t)last_row * (size_t)H;
                    if (r->fn_inval) r->fn_inval((void *)va_h, (size_t)H * sizeof(float));
                    memcpy(h_collect + (size_t)b * (size_t)H, va_h, (size_t)H * sizeof(float));
                }
            }
        }
        if (rc != 0) break;
        idx++;
    }

    if (rc == 0 && use_batch_head) {
        rc = tripi_gemma4_head_batch_argmax(r, h_collect, B, out_argmax_opt);
    }

    if (tok_offs != stack_offs) free(tok_offs);
    if (order    != stack_ord)  free(order);
    return rc;
}
