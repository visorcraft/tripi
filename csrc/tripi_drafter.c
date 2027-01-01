/*
 * tripi_drafter.c - Pure-C DSpark / DFlash / DFlash2 Drafter Loader & SoloSpec LoRA Adapter.
 */
#define _GNU_SOURCE

#include "tripi_backend_bind.h"
#include "tripi_drafter.h"
#include "tripi_cix.h"
#include "tripi_cpu_topo.h"
#include "tripi_paths.h"
#include "tripi_hash.h"
#include "tripi_json.h"
#include "tripi_pack_cache.h"
#include "tripi_safetensors.h"
#include "tripi_v4.h"
#include "tripi_v4_families.h"

#include <ctype.h>
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static double now_sec_dr(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline int64_t j_i64(const TriPiJson *j, int64_t def) {
    if (!j || j->type != TRIPI_JSON_NUMBER) return def;
    return (int64_t)j->v.num;
}
static inline double j_f64(const TriPiJson *j, double def) {
    if (!j || j->type != TRIPI_JSON_NUMBER) return def;
    return j->v.num;
}
static inline bool j_bool(const TriPiJson *j, bool def) {
    if (!j || j->type != TRIPI_JSON_BOOL) return def;
    return j->v.b;
}
static inline const char *j_str(const TriPiJson *j, const char *def) {
    if (!j || j->type != TRIPI_JSON_STRING || !j->v.str.s) return def;
    return j->v.str.s;
}

static void dr_set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static void *dr_alloc64(size_t nbytes) {
    if (nbytes == 0) nbytes = 64;
    size_t sz = (nbytes + 63u) & ~63u;
    void *p = aligned_alloc(64, sz);
    if (p) memset(p, 0, sz);
    return p;
}

static char *dr_read_file(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz <= 0 || sz > (32L << 20)) { fclose(fp); return NULL; }
    rewind(fp);
    char *b = (char *)malloc((size_t)sz + 1u);
    if (!b) { fclose(fp); return NULL; }
    size_t got = fread(b, 1, (size_t)sz, fp);
    fclose(fp);
    b[got] = '\0';
    if (out_len) *out_len = got;
    return b;
}

/* Function pointer types for dynamic libtripi_cix.so binding */
typedef int  (*fn_cix_init_pool)(int, const int *);
typedef void (*fn_cix_pack_i8mm4)(const int8_t *, const uint16_t *, int, int, uint8_t *);
typedef void (*fn_cix_pack_q4_g128_gsq)(const int8_t *, const uint16_t *, int, int, uint8_t *);
typedef int  (*fn_cix_dflash2_init_ex)(
    int, int, int, int, int, int, int, int, int, int, int, int, int, int, int,
    float, float, float, int, int, int, const int32_t *, const int32_t *,
    const uint8_t *, const float *, const float *, const uint8_t *, const uint8_t *,
    const int8_t *, const uint16_t *, const int8_t *, const uint16_t *,
    const int8_t *, const uint16_t *, const TriPiDFlash2Layer *);
typedef int  (*fn_cix_dspark_init)(
    int, int, int, int, int, int, int, int, int, int, int, int, int, int,
    float, float, float, int, int, int, int, const int32_t *, const int32_t *,
    const uint8_t *, const float *, const float *, const uint8_t *,
    const int8_t *, const uint16_t *, const int8_t *, const uint16_t *,
    const uint8_t *, const int8_t *, const uint16_t *, const float *, float,
    const TriPiDFlash2Layer *);
typedef void (*fn_cix_df_void)(void);
typedef void (*fn_cix_df_set_int)(int);
typedef int  (*fn_cix_df_get_int)(void);
typedef void (*fn_cix_df_set_tier2)(int, float, uint64_t *, uint64_t *);
typedef void (*fn_cix_df_step)(
    const float *, int, int, int32_t, int, int, int, int,
    int32_t *, int32_t *, float *, double *, double *, double *, double *);
typedef int  (*fn_cix_zaya_init)(
    int, int, int, int, int, const int32_t *, const uint8_t *,
    const int8_t *, const uint16_t *, const int8_t *, const uint16_t *);
typedef void (*fn_cix_zaya_step)(
    const float *, int, int32_t, float, float, uint64_t *,
    int32_t *, float *, double *, double *);
typedef void (*fn_cix_zaya_free)(void);

typedef struct {
    void **ptrs;
    int    n;
    int    cap;
    bool   oom;
} DrKeep;

static int dr_keep_add(DrKeep *k, void *p) {
    if (!p) return 0;
    if (k->n == k->cap) {
        int new_cap = k->cap ? k->cap * 2 : 64;
        if (new_cap < k->cap || (size_t)new_cap > SIZE_MAX / sizeof(void *)) {
            k->oom = true;
            free(p);
            return -1;
        }
        void **np = (void **)realloc(k->ptrs, (size_t)new_cap * sizeof(void *));
        if (!np) {
            k->oom = true;
            free(p);
            return -1;
        }
        k->ptrs = np;
        k->cap  = new_cap;
    }
    k->ptrs[k->n++] = p;
    return 0;
}

static void dr_keep_free(DrKeep *k) {
    for (int i = 0; i < k->n; i++) free(k->ptrs[i]);
    free(k->ptrs);
    memset(k, 0, sizeof(*k));
}

struct TriPiDrafter {
    TriPiDrafterInfo         info;
    void                    *cix_dl;
    fn_cix_init_pool         init_pool;
    fn_cix_pack_i8mm4        pack_i8mm4;
    fn_cix_pack_q4_g128_gsq  pack_q4_gsq;
    fn_cix_dflash2_init_ex   dflash2_init_ex;
    fn_cix_dspark_init       dspark_init;
    fn_cix_df_void           df_reset;
    fn_cix_df_set_int        df_set_ctx;
    fn_cix_df_get_int        df_get_ctx;
    fn_cix_df_set_tier2      df_set_tier2;
    fn_cix_df_step           df_step;
    int                      cix_max_B;

    /* Owned zero-copy mmap for prepacked tripi_packed .bin OR TriPiPackCache */
    uint8_t                 *mm_base;
    size_t                   mm_size;
    TriPiPackCache          *pack_cache;
    DrKeep                   keep;

    /* Preallocated step scratch */
    int32_t                  out_unary[32];
    float                    out_probs[32];
};

static int dr_bind_cix(TriPiDrafter *dr, const char *spv_dir, char *err, size_t err_cap) {
    (void)spv_dir;
    TriPiCixOps cix;
    if (tripi_bind_cix_ops(NULL, &cix, err, err_cap) != 0) return -1;
    dr->cix_dl          = cix.dl;
    dr->init_pool       = cix.init_pool;
    dr->pack_i8mm4      = cix.pack_i8mm4;
    dr->pack_q4_gsq     = cix.pack_q4_g128_gsq_from_q8;
    dr->dflash2_init_ex = cix.dflash2_init_ex;
    dr->dspark_init     = cix.dspark_init;
    dr->df_reset        = cix.dflash2_reset;
    dr->df_set_ctx      = cix.dflash2_set_ctx_len;
    dr->df_get_ctx      = cix.dflash2_get_ctx_len;
    dr->df_set_tier2    = cix.dflash2_set_tier2;
    dr->df_step         = cix.dflash2_step;
    dr->cix_max_B       = cix.dflash2_max_block_size ? cix.dflash2_max_block_size() : 8;
    if (!dr->init_pool || !dr->pack_i8mm4 || !dr->pack_q4_gsq ||
        !dr->dflash2_init_ex || !dr->dspark_init || !dr->df_step) {
        dr_set_err(err, err_cap, "libtripi_cix.so missing required DSpark/DFlash2 symbols");
        return -1;
    }
    int cix_cpus[7] = { 9, 10, 11, 5, 6, 7, 8 };
    if (tripi_cpu_topo()->valid) memcpy(cix_cpus, tripi_cpu_topo()->workers, sizeof(cix_cpus));
    dr->init_pool(7, cix_cpus);
    return 0;
}

/* Drafter kernel dimension limits (kept strictly synchronized with DF_MAX_* in csrc/tripi_dflash2.inc) */
#define TRIPI_DRAFTER_MAX_NL    8
#define TRIPI_DRAFTER_MAX_H     8192
#define TRIPI_DRAFTER_MAX_FF    20480
#define TRIPI_DRAFTER_MAX_AUX   16
#define TRIPI_DRAFTER_MAX_K     131072u /* Up to 16 * 8192 (covers Muse Glimmer 30B: 5 * 6656 = 33280) */
#define TRIPI_DRAFTER_MAX_B     16
#define TRIPI_DRAFTER_MAX_TOPK  32
#define TRIPI_DRAFTER_MAX_RANK  512

static bool dr_mul_le_size(size_t a, size_t b, size_t limit, size_t *out) {
    if (a == 0u || b == 0u) {
        if (out) *out = 0u;
        return true;
    }
    if (a > limit / b) return false;
    if (out) *out = a * b;
    return true;
}

static size_t dr_packed_bytes(int N, int K, int fmt) {
    if (N <= 0 || K <= 0) return 0u;
    if (fmt == 2) return (size_t)(N / 4) * (size_t)(K / 64) * 160u; /* Q4_g32 */
    if (fmt == 1) return (size_t)(N / 4) * (size_t)(K / 256) * 528u; /* Q4_g128 */
    return (size_t)(N / 4) * (size_t)(K / 64) * 272u;               /* Q8_i8mm4 */
}

static uint8_t *dr_pack_q8_mat(TriPiDrafter *dr, const int8_t *wq, const uint16_t *ws, int N, int K, int fmt) {
    size_t sz = dr_packed_bytes(N, K, fmt);
    if (sz == 0u) return NULL;
    uint8_t *dst = (uint8_t *)dr_alloc64(sz);
    if (!dst) return NULL;
    if (fmt == 1) dr->pack_q4_gsq(wq, ws, N, K, dst);
    else          dr->pack_i8mm4(wq, ws, N, K, dst);
    return dst;
}

static int dr_st_cat_q8(const TriPiSafetensors *sf, const char *const *names, int n_names,
                        const int32_t *row_ids_opt, int n_rows_opt,
                        int8_t **out_wq, uint16_t **out_ws, int *out_N, int *out_K) {
    int total_N = 0, K = 0;
    for (int i = 0; i < n_names; i++) {
        const TriPiStTensor *t = tripi_st_find(sf, names[i]);
        if (!t || t->ndims != 2) return -1;
        if (i == 0) K = (int)t->dims[1];
        else if ((int)t->dims[1] != K) return -1;
        total_N += (row_ids_opt && n_names == 1) ? n_rows_opt : (int)t->dims[0];
    }
    if (total_N <= 0 || K <= 0 || (K & 31) != 0) return -1;
    int nb = K / 32;
    size_t q_bytes = 0u, s_elems = 0u, s_bytes = 0u;
    if (!dr_mul_le_size((size_t)total_N, (size_t)K, SIZE_MAX - 64u, &q_bytes) ||
        !dr_mul_le_size((size_t)total_N, (size_t)nb, SIZE_MAX / sizeof(uint16_t), &s_elems) ||
        !dr_mul_le_size(s_elems, sizeof(uint16_t), SIZE_MAX - 64u, &s_bytes)) {
        return -1;
    }
    int8_t   *wq = (int8_t *)dr_alloc64(q_bytes);
    uint16_t *ws = (uint16_t *)dr_alloc64(s_bytes);
    if (!wq || !ws) { free(wq); free(ws); return -1; }

    int cur_r = 0;
    for (int i = 0; i < n_names; i++) {
        const TriPiStTensor *t = tripi_st_find(sf, names[i]);
        int8_t *tq = NULL;
        uint16_t *ts = NULL;
        if (tripi_st_quant_q8_0(t, &tq, &ts) != 0) { free(wq); free(ws); return -1; }
        int src_N = (int)t->dims[0];
        if (row_ids_opt && n_names == 1) {
            for (int r = 0; r < n_rows_opt; r++) {
                int sr = row_ids_opt[r];
                if (sr < 0 || sr >= src_N) { free(tq); free(ts); free(wq); free(ws); return -1; }
                memcpy(wq + (size_t)(cur_r + r) * K, tq + (size_t)sr * K, (size_t)K);
                memcpy(ws + (size_t)(cur_r + r) * nb, ts + (size_t)sr * nb, (size_t)nb * sizeof(uint16_t));
            }
            cur_r += n_rows_opt;
        } else {
            memcpy(wq + (size_t)cur_r * K, tq, (size_t)src_N * K);
            memcpy(ws + (size_t)cur_r * nb, ts, (size_t)src_N * nb * sizeof(uint16_t));
            cur_r += src_N;
        }
        free(tq);
        free(ts);
    }
    *out_wq = wq; *out_ws = ws;
    if (out_N) *out_N = total_N;
    if (out_K) *out_K = K;
    return 0;
}

static int dr_gguf_cat_q8(const TriPiGguf *gf, const char *const *names, int n_names,
                          const int32_t *row_ids_opt, int n_rows_opt,
                          int8_t **out_wq, uint16_t **out_ws, int *out_N, int *out_K) {
    int total_N = 0, K = 0;
    for (int i = 0; i < n_names; i++) {
        const TriPiGgufTensor *t = tripi_gguf_find_tensor(gf, names[i]);
        if (!t || tripi_gguf_tensor_eff_ndims(t) != 2u) return -1;
        if (i == 0) K = (int)t->dims[0];
        else if ((int)t->dims[0] != K) return -1;
        total_N += (row_ids_opt && n_names == 1) ? n_rows_opt : (int)t->dims[1];
    }
    if (total_N <= 0 || K <= 0 || (K & 31) != 0) return -1;
    int nb = K / 32;
    size_t q_bytes = 0u, s_elems = 0u, s_bytes = 0u;
    if (!dr_mul_le_size((size_t)total_N, (size_t)K, SIZE_MAX - 64u, &q_bytes) ||
        !dr_mul_le_size((size_t)total_N, (size_t)nb, SIZE_MAX / sizeof(uint16_t), &s_elems) ||
        !dr_mul_le_size(s_elems, sizeof(uint16_t), SIZE_MAX - 64u, &s_bytes)) {
        return -1;
    }
    int8_t   *wq = (int8_t *)dr_alloc64(q_bytes);
    uint16_t *ws = (uint16_t *)dr_alloc64(s_bytes);
    if (!wq || !ws) { free(wq); free(ws); return -1; }

    int cur_r = 0;
    for (int i = 0; i < n_names; i++) {
        const TriPiGgufTensor *t = tripi_gguf_find_tensor(gf, names[i]);
        int n_r = (row_ids_opt && n_names == 1) ? n_rows_opt : (int)t->dims[1];
        int32_t *rids = NULL;
        const int32_t *use_ids = row_ids_opt;
        if (!use_ids || n_names > 1) {
            rids = (int32_t *)malloc((size_t)n_r * sizeof(int32_t));
            if (!rids) { free(wq); free(ws); return -1; }
            for (int r = 0; r < n_r; r++) rids[r] = r;
            use_ids = rids;
        }
        int qrc = tripi_v4_dequant_rows_to_q8(NULL, t->ptr, t->ggml_type, use_ids, n_r, K,
                                              wq + (size_t)cur_r * K, ws + (size_t)cur_r * nb);
        free(rids);
        if (qrc != 0) { free(wq); free(ws); return -1; }
        cur_r += n_r;
    }
    *out_wq = wq; *out_ws = ws;
    if (out_N) *out_N = total_N;
    if (out_K) *out_K = K;
    return 0;
}

static int cmp_i32_asc(const void *a, const void *b) {
    int32_t ia = *(const int32_t *)a, ib = *(const int32_t *)b;
    return (ia < ib) ? -1 : ((ia > ib) ? 1 : 0);
}

static int32_t *build_hot_vocab_ids(const TriPiTokenizer *tok, int vocab, int want_n, int *out_n) {
    if (want_n <= 0 || want_n >= vocab) want_n = vocab;
    int n64 = (want_n / 64) * 64;
    if (n64 <= 0) n64 = vocab;
    int32_t *ids = (int32_t *)dr_alloc64((size_t)n64 * sizeof(int32_t));
    if (!ids) return NULL;
    if (!tok || n64 == vocab) {
        for (int i = 0; i < n64; i++) ids[i] = i;
        *out_n = n64;
        return ids;
    }
    uint8_t *used = (uint8_t *)calloc((size_t)vocab, 1);
    if (!used) {
        free(ids);
        return NULL;
    }
    int cnt = 0;
    {
        int32_t must_ids[5] = {
            tripi_tok_bos_id(tok), tripi_tok_eos_id(tok), tripi_tok_eot_id(tok),
            tripi_tok_pad_id(tok), tripi_tok_mask_id(tok)
        };
        for (int k = 0; k < 5 && cnt < n64; k++) {
            int32_t id = must_ids[k];
            if (id >= 0 && id < vocab && !used[id]) {
                ids[cnt++] = id; used[id] = 1;
            }
        }
    }
    for (int i = 0; i < 256 && i < vocab && cnt < n64; i++) {
        if (!used[i]) { ids[cnt++] = i; used[i] = 1; }
    }
    for (int i = (vocab > 512 ? vocab - 512 : 256); i < vocab && cnt < n64; i++) {
        if (used[i]) continue;
        uint32_t pl = 0;
        const char *pc = tripi_tok_piece(tok, i, &pl);
        if (pc && pl >= 3 && pc[0] == '<' && pc[pl - 1] == '>') {
            ids[cnt++] = i; used[i] = 1;
        }
    }
    for (int i = 256; i < vocab && cnt < n64; i++) {
        if (!used[i]) { ids[cnt++] = i; used[i] = 1; }
    }
    free(used);
    qsort(ids, (size_t)cnt, sizeof(int32_t), cmp_i32_asc);
    *out_n = cnt;
    return ids;
}

/* Lookup a tensor inside a prepacked tripi_packed .json + mmap'd .bin with full bounds and alignment validation */
static const void *packed_json_ptr_aligned(const TriPiJson *tensors_obj, const uint8_t *mm_base, size_t mm_size,
                                           const char *name, size_t align, size_t *out_nbytes) {
    if (!tensors_obj || !mm_base || !name) return NULL;
    const TriPiJson *t = tripi_json_get(tensors_obj, name);
    if (!t || t->type != TRIPI_JSON_OBJECT) return NULL;
    int64_t off = j_i64(tripi_json_get(t, "offset"), -1);
    int64_t nb  = j_i64(tripi_json_get(t, "nbytes"), -1);
    if (off < 0 || nb <= 0 || (uint64_t)off > (uint64_t)mm_size || (uint64_t)nb > (uint64_t)mm_size - (uint64_t)off) {
        return NULL;
    }
    const uint8_t *ptr = mm_base + (size_t)off;
    if (align > 1u && (((uintptr_t)ptr) & (align - 1u)) != 0u) {
        return NULL;
    }
    if (out_nbytes) *out_nbytes = (size_t)nb;
    return ptr;
}

static const void *packed_json_ptr(const TriPiJson *tensors_obj, const uint8_t *mm_base, size_t mm_size,
                                   const char *name, size_t *out_nbytes) {
    return packed_json_ptr_aligned(tensors_obj, mm_base, mm_size, name, 1u, out_nbytes);
}

static bool try_find_prepacked(const char *dir, const char *prefix, char *out_json, size_t cap_j,
                               char *out_bin, size_t cap_b) {
    char pdir[1024];
    snprintf(pdir, sizeof(pdir), "%s/tripi_packed", dir);
    DIR *dp = opendir(pdir);
    if (!dp) return false;
    struct dirent *de;
    bool found = false;
    off_t best_size = 0;
    size_t plen = strlen(prefix);
    while ((de = readdir(dp)) != NULL) {
        size_t l = strlen(de->d_name);
        if (l > plen + 5 && l < 256 && strncmp(de->d_name, prefix, plen) == 0 && strcmp(de->d_name + l - 5, ".json") == 0) {
            size_t pdl = strlen(pdir);
            if (pdl + 1 + l + 1 > cap_j || pdl + 1 + (l - 5) + 4 + 1 > cap_b) continue;
            char cj[1024], cb[1024];
            memcpy(cj, pdir, pdl); cj[pdl] = '/'; memcpy(cj + pdl + 1, de->d_name, l + 1);
            memcpy(cb, pdir, pdl); cb[pdl] = '/'; memcpy(cb + pdl + 1, de->d_name, l - 5); memcpy(cb + pdl + 1 + (l - 5), ".bin", 5);
            struct stat sb;
            if (stat(cb, &sb) == 0 && sb.st_size > 0) {
                /* Prefer the most compact quantized prepacked bundle (e.g. Q4_g32 head + Q4_g128 body/markov) */
                if (!found || sb.st_size < best_size) {
                    best_size = sb.st_size;
                    snprintf(out_json, cap_j, "%s", cj);
                    snprintf(out_bin, cap_b, "%s", cb);
                    found = true;
                }
            }
        }
    }
    closedir(dp);
    return found;
}

static int dr_init_dspark_gguf(TriPiDrafter *dr, TriPiGguf *dg, const char *gguf_path,
                               const TriPiGguf *target_gguf, const TriPiTokenizer *target_tok,
                               int tmax, int body_fmt, int head_fmt, int head_vocab,
                               char *err, size_t err_cap) {
    dr->info.kind = TRIPI_DRAFTER_DSPARK;
    int nl  = (int)tripi_gguf_get_i64(dg, "dflash.block_count", 0);
    int H   = (int)tripi_gguf_get_i64(dg, "dflash.embedding_length", 0);
    int FF  = (int)tripi_gguf_get_i64(dg, "dflash.feed_forward_length", 0);
    int NH  = (int)tripi_gguf_get_i64(dg, "dflash.attention.head_count", 0);
    int NKV = (int)tripi_gguf_get_i64(dg, "dflash.attention.head_count_kv", NH);
    int HD  = (int)tripi_gguf_get_i64(dg, "dflash.attention.key_length", NH > 0 ? H / NH : 128);
    int B   = (int)tripi_gguf_get_i64(dg, "dflash.block_size", 8);
    float eps   = (float)tripi_gguf_get_f64(dg, "dflash.attention.layer_norm_rms_epsilon", 1e-6);
    float theta = (float)tripi_gguf_get_f64(dg, "dflash.rope.freq_base", 10000.0);
    int sample_anchor = tripi_gguf_get_bool(dg, "dflash.sample_from_anchor", true) ? 1 : 0;

    const TriPiGgufTensor *t_d2t = tripi_gguf_find_tensor(dg, "d2t");
    const TriPiGgufTensor *t_mk1 = tripi_gguf_find_tensor(dg, "markov_w1.weight");
    const TriPiGgufTensor *t_mk2 = tripi_gguf_find_tensor(dg, "markov_w2.weight");
    const TriPiGgufKv *tl_kv = tripi_gguf_find_kv(dg, "dflash.target_layers");
    bool target_is_gemma4 = (target_gguf && strcmp(tripi_gguf_arch(target_gguf), "gemma4") == 0);
    bool has_swa_kv = (tripi_gguf_find_kv(dg, "dflash.attention.sliding_window") != NULL);
    int W_swa = has_swa_kv
              ? (int)tripi_gguf_get_i64(dg, "dflash.attention.sliding_window", 0)
              : ((target_is_gemma4 || t_d2t != NULL) ? 512 : 0);
    int swa_causal = (tripi_gguf_find_kv(dg, "dflash.attention.causal") != NULL)
                   ? (tripi_gguf_get_bool(dg, "dflash.attention.causal", false)
                      ? 1 : (int)tripi_gguf_get_i64(dg, "dflash.attention.causal", 0))
                   : ((W_swa > 0) ? 1 : 0);
    int def_mask_id = (int)tripi_gguf_get_i64(dg, "tokenizer.ggml.mask_token_id", 4);
    int mask_id     = (int)tripi_gguf_get_i64(dg, "dflash.mask_token_id", def_mask_id);

    if (nl <= 0 || nl > TRIPI_DRAFTER_MAX_NL || H <= 0 || H > TRIPI_DRAFTER_MAX_H || (H % 32) != 0 ||
        FF <= 0 || FF > TRIPI_DRAFTER_MAX_FF || NH <= 0 || NKV <= 0 || (NH % NKV) != 0 ||
        HD <= 0 || (HD % 8) != 0 || HD > TRIPI_DRAFTER_MAX_H ||
        B <= 0 || B > TRIPI_DRAFTER_MAX_B || W_swa < 0 || mask_id < 0 ||
        !t_mk1 || !t_mk2 ||
        tripi_gguf_tensor_eff_ndims(t_mk1) != 2u || tripi_gguf_tensor_eff_ndims(t_mk2) != 2u ||
        t_mk1->dims[0] != t_mk2->dims[0] || t_mk1->dims[0] < 32u ||
        t_mk1->dims[0] > (uint64_t)TRIPI_DRAFTER_MAX_RANK || (t_mk1->dims[0] % 32u) != 0u ||
        t_mk1->dims[1] == 0 || t_mk1->dims[1] > (uint64_t)INT32_MAX ||
        t_mk2->dims[1] == 0 || t_mk2->dims[1] > (uint64_t)INT32_MAX ||
        !tl_kv || tl_kv->vtype != 9u || tl_kv->v.arr.count == 0 || tl_kv->v.arr.count > TRIPI_DRAFTER_MAX_AUX) {
        tripi_gguf_close(dg);
        dr_set_err(err, err_cap, "invalid DSpark GGUF metadata or tensors");
        return -1;
    }
    if (B > dr->cix_max_B) {
        tripi_gguf_close(dg);
        dr_set_err(err, err_cap, "libtripi_cix.so supports max block_size=%d (DSpark requires B=%d)",
                   dr->cix_max_B, B);
        return -1;
    }
    if (t_d2t && (t_d2t->ggml_type != 27u || t_d2t->ndims == 0 || t_d2t->dims[0] == 0 ||
                  t_d2t->dims[0] > (uint64_t)INT32_MAX || (t_d2t->dims[0] % 4u) != 0u ||
                  t_d2t->nbytes < t_d2t->dims[0] * sizeof(int64_t) ||
                  t_mk2->dims[1] != t_d2t->dims[0])) {
        tripi_gguf_close(dg);
        dr_set_err(err, err_cap, "invalid DSpark d2t/markov_w2 shape");
        return -1;
    }

    int d2t_hN = t_d2t ? (int)t_d2t->dims[0] : 0;
    int rank = (int)t_mk1->dims[0];
    int n_aux = (int)tl_kv->v.arr.count;
    size_t aux_dim = 0u, attn_dim = 0u;
    if (!dr_mul_le_size((size_t)n_aux, (size_t)H, TRIPI_DRAFTER_MAX_K, &aux_dim) ||
        !dr_mul_le_size((size_t)NH, (size_t)HD, TRIPI_DRAFTER_MAX_K, &attn_dim) ||
        aux_dim == 0u || attn_dim == 0u) {
        tripi_gguf_close(dg);
        dr_set_err(err, err_cap, "drafter concatenated aux/attn dimension exceeds kernel limit (%u)",
                   (unsigned)TRIPI_DRAFTER_MAX_K);
        return -1;
    }

    const int target_nl = target_gguf ? tripi_gguf_base_block_count(target_gguf, NULL) : 0;
    dr->info.nl = nl; dr->info.H = H; dr->info.FF = FF; dr->info.NH = NH;
    dr->info.NKV = NKV; dr->info.HD = HD; dr->info.B = B; dr->info.n_aux = n_aux;
    dr->info.mask_id = mask_id; dr->info.swa_causal = swa_causal; dr->info.sample_from_anchor = sample_anchor;
    for (int i = 0; i < n_aux; i++) {
        int64_t lid = tripi_gguf_arr_i64(&tl_kv->v.arr, (uint64_t)i);
        int64_t cap_l = target_is_gemma4 ? (lid - 1) : lid;
        if (cap_l < 0 || cap_l > INT32_MAX || (target_nl > 0 && cap_l >= (int64_t)target_nl)) {
            tripi_gguf_close(dg);
            dr_set_err(err, err_cap, "invalid DSpark target_layers[%d]=%lld (target_nl=%d)",
                       i, (long long)lid, target_nl);
            return -1;
        }
        for (int j = 0; j < i; j++) {
            if (dr->info.capture_layers[j] == (int32_t)cap_l) {
                tripi_gguf_close(dg);
                dr_set_err(err, err_cap, "duplicate DSpark target_layers entry %lld", (long long)lid);
                return -1;
            }
        }
        /* Gemma 4 NPU va_aux captures post-layer outputs (0-indexed), while libtripi_v4 captures pre-layer inputs. */
        dr->info.capture_layers[i] = (int32_t)cap_l;
    }

    int32_t is_swa[32];
    const TriPiGgufKv *swa_kv = tripi_gguf_find_kv(dg, "dflash.attention.sliding_window_pattern");
    for (int l = 0; l < nl; l++) {
        if (swa_kv && swa_kv->vtype == 9u && (uint64_t)l < swa_kv->v.arr.count) {
            is_swa[l] = (tripi_gguf_arr_i64(&swa_kv->v.arr, (uint64_t)l) != 0) ? 1 : 0;
        } else {
            is_swa[l] = (W_swa > 0) ? 1 : 0;
        }
    }

    /* Validate target embedding, mask_id, and Markov vocab bounds BEFORE any prepacked mmap fast path */
    const TriPiGgufTensor *t_emb = target_gguf ? tripi_gguf_find_tensor(target_gguf, "token_embd.weight") : NULL;
    if (!t_emb || tripi_gguf_tensor_eff_ndims(t_emb) != 2u ||
        t_emb->dims[0] != (uint64_t)H || t_emb->dims[1] == 0 || t_emb->dims[1] > (uint64_t)INT32_MAX) {
        tripi_gguf_close(dg);
        dr_set_err(err, err_cap, "target GGUF missing compatible token_embd.weight for DSpark");
        return -1;
    }
    int emb_vocab = (int)t_emb->dims[1];
    int mk1_vocab = (int)t_mk1->dims[1];
    int mk2_vocab = (int)t_mk2->dims[1];
    if (mask_id >= emb_vocab) {
        tripi_gguf_close(dg);
        dr_set_err(err, err_cap, "DSpark mask_token_id=%d out of range for target vocab=%d", mask_id, emb_vocab);
        return -1;
    }
    if (mk1_vocab < emb_vocab) {
        tripi_gguf_close(dg);
        dr_set_err(err, err_cap, "DSpark markov_w1 vocab=%d smaller than target vocab=%d", mk1_vocab, emb_vocab);
        return -1;
    }
    int max_vocab = emb_vocab;
    if (!t_d2t) {
        if (mk2_vocab < max_vocab) max_vocab = mk2_vocab;
        if (target_tok) {
            int tv = tripi_tok_vocab_size(target_tok);
            if (tv > 0 && tv < max_vocab) max_vocab = tv;
        }
    }
    const int q_dim   = NH * HD;
    const int qkv_dim = q_dim + 2 * NKV * HD;

    /* Fast path: zero-copy mmap of prepacked tripi_packed/dspark_*.{bin,json} next to GGUF */
    char parent[1024];
    snprintf(parent, sizeof(parent), "%s", gguf_path);
    char *sl = strrchr(parent, '/');
    if (sl) *sl = '\0'; else strcpy(parent, ".");

    char pj[1024], pb[1024];
    if (try_find_prepacked(parent, "dspark_", pj, sizeof(pj), pb, sizeof(pb))) {
        size_t jlen = 0;
        char *jtxt = dr_read_file(pj, &jlen);
        TriPiJson *root = jtxt ? tripi_json_parse(jtxt, jlen) : NULL;
        const TriPiJson *tens  = root ? tripi_json_get(root, "tensors") : NULL;
        const TriPiJson *extra = root ? tripi_json_get(root, "extra") : NULL;
        int fd = tens ? open(pb, O_RDONLY) : -1;
        struct stat sb;
        if (fd >= 0 && fstat(fd, &sb) == 0 && sb.st_size > 0) {
            uint8_t *mm = (uint8_t *)mmap(NULL, (size_t)sb.st_size, PROT_READ, MAP_SHARED, fd, 0);
            close(fd);
            if (mm != MAP_FAILED) {
                size_t d2t_nb = 0, fc_nb = 0, enc_nb = 0, out_nb = 0, hd_nb = 0, conf_nb = 0;
                size_t emb_wq_nb = 0, emb_ws_nb = 0, mk1_wq_nb = 0, mk1_ws_nb = 0;
                size_t mk2w_nb = 0, mk2_wq_nb = 0, mk2_ws_nb = 0;
                const int32_t  *d2t      = (const int32_t *)packed_json_ptr_aligned(tens, mm, (size_t)sb.st_size, "d2t_i32", 4u, &d2t_nb);
                const uint8_t  *fc_w     = (const uint8_t *)packed_json_ptr(tens, mm, (size_t)sb.st_size, "fc_w", &fc_nb);
                const float    *enc_norm = (const float *)packed_json_ptr_aligned(tens, mm, (size_t)sb.st_size, "enc_norm", 4u, &enc_nb);
                const float    *out_norm = (const float *)packed_json_ptr_aligned(tens, mm, (size_t)sb.st_size, "out_norm", 4u, &out_nb);
                const uint8_t  *head_w   = (const uint8_t *)packed_json_ptr(tens, mm, (size_t)sb.st_size, "head_w", &hd_nb);
                const float    *conf_w   = (const float *)packed_json_ptr_aligned(tens, mm, (size_t)sb.st_size, "conf_w", 4u, &conf_nb);
                const int8_t   *emb_wq   = (const int8_t *)packed_json_ptr(tens, mm, (size_t)sb.st_size, "emb_wq", &emb_wq_nb);
                const uint16_t *emb_ws   = (const uint16_t *)packed_json_ptr_aligned(tens, mm, (size_t)sb.st_size, "emb_ws", 2u, &emb_ws_nb);
                const int8_t   *mk1_wq   = (const int8_t *)packed_json_ptr(tens, mm, (size_t)sb.st_size, "mk1_wq", &mk1_wq_nb);
                const uint16_t *mk1_ws   = (const uint16_t *)packed_json_ptr_aligned(tens, mm, (size_t)sb.st_size, "mk1_ws", 2u, &mk1_ws_nb);
                const uint8_t  *mk_w2_w  = (const uint8_t *)packed_json_ptr(tens, mm, (size_t)sb.st_size, "mk_w2_w", &mk2w_nb);
                const int8_t   *mk2_wq   = (const int8_t *)packed_json_ptr(tens, mm, (size_t)sb.st_size, "mk2_wq", &mk2_wq_nb);
                const uint16_t *mk2_ws   = (const uint16_t *)packed_json_ptr_aligned(tens, mm, (size_t)sb.st_size, "mk2_ws", 2u, &mk2_ws_nb);
                float conf_b = (float)j_f64(extra ? tripi_json_get(extra, "conf_b") : NULL, 0.0);

                int pre_hN = (d2t && (d2t_nb % sizeof(int32_t)) == 0 &&
                              d2t_nb / sizeof(int32_t) <= (size_t)INT32_MAX)
                           ? (int)(d2t_nb / sizeof(int32_t)) : 0;
                int exp_auto_hN = 0;
                if (!t_d2t) {
                    int want = (head_vocab > 0 && head_vocab < max_vocab)
                             ? head_vocab : ((65536 < max_vocab) ? 65536 : max_vocab);
                    exp_auto_hN = (want / 64) * 64;
                    if (exp_auto_hN <= 0) exp_auto_hN = max_vocab;
                }
                bool pre_hN_ok = t_d2t
                    ? (pre_hN == d2t_hN)
                    : (pre_hN > 0 && pre_hN == exp_auto_hN && (pre_hN % 4) == 0 && pre_hN <= max_vocab);
                int det_bf = (fc_w && fc_nb == dr_packed_bytes(H, (int)aux_dim, 2)) ? 2
                           : (fc_w && fc_nb == dr_packed_bytes(H, (int)aux_dim, 1)) ? 1
                           : (fc_w && fc_nb == dr_packed_bytes(H, (int)aux_dim, 0)) ? 0 : -1;
                int det_hf = (head_w && pre_hN_ok && hd_nb == dr_packed_bytes(pre_hN, H, 2)) ? 2
                           : (head_w && pre_hN_ok && hd_nb == dr_packed_bytes(pre_hN, H, 1)) ? 1
                           : (head_w && pre_hN_ok && hd_nb == dr_packed_bytes(pre_hN, H, 0)) ? 0 : -1;
                int det_mf = 0;
                bool mk2_ok = false;
                if (pre_hN_ok && mk_w2_w) {
                    if (mk2w_nb == dr_packed_bytes(pre_hN, rank, 2))      { det_mf = 2; mk2_ok = true; }
                    else if (mk2w_nb == dr_packed_bytes(pre_hN, rank, 1)) { det_mf = 1; mk2_ok = true; }
                    else if (mk2w_nb == dr_packed_bytes(pre_hN, rank, 0)) { det_mf = 0; mk2_ok = true; }
                } else if (pre_hN_ok && mk2_wq && mk2_ws) {
                    mk2_ok = (mk2_wq_nb == (size_t)pre_hN * (size_t)rank &&
                              mk2_ws_nb == (size_t)pre_hN * (size_t)(rank / 32) * sizeof(uint16_t));
                }
                bool ok = (d2t && pre_hN_ok && det_bf >= 0 && det_hf >= 0 && mk2_ok &&
                           enc_norm && enc_nb == (size_t)H * sizeof(float) &&
                           out_norm && out_nb == (size_t)H * sizeof(float) &&
                           conf_w   && conf_nb == (size_t)(H + rank) * sizeof(float) &&
                           emb_wq   && emb_wq_nb == (size_t)emb_vocab * (size_t)H &&
                           emb_ws   && emb_ws_nb == (size_t)emb_vocab * (size_t)(H / 32) * sizeof(uint16_t) &&
                           mk1_wq   && mk1_wq_nb == (size_t)mk1_vocab * (size_t)rank &&
                           mk1_ws   && mk1_ws_nb == (size_t)mk1_vocab * (size_t)(rank / 32) * sizeof(uint16_t));
                if (ok) {
                    for (int i = 0; i < pre_hN; i++) {
                        int32_t v = d2t[i];
                        if (v < 0 || v >= emb_vocab || v >= mk1_vocab || (!t_d2t && v >= mk2_vocab)) {
                            ok = false; break;
                        }
                        if (t_d2t) {
                            int64_t ev = 0;
                            memcpy(&ev, (const uint8_t *)t_d2t->ptr + (size_t)i * sizeof(int64_t), sizeof(ev));
                            if ((int64_t)v != ev) { ok = false; break; }
                        }
                    }
                }
                TriPiDFlash2Layer cl[32];
                memset(cl, 0, sizeof(cl));
                const size_t exp_qkv = (det_bf >= 0) ? dr_packed_bytes(qkv_dim, H, det_bf) : 0u;
                const size_t exp_o   = (det_bf >= 0) ? dr_packed_bytes(H, q_dim, det_bf) : 0u;
                const size_t exp_gu  = (det_bf >= 0) ? dr_packed_bytes(2 * FF, H, det_bf) : 0u;
                const size_t exp_dn  = (det_bf >= 0) ? dr_packed_bytes(H, FF, det_bf) : 0u;
                for (int l = 0; l < nl && ok; l++) {
                    char nm[64];
                    size_t an_nb = 0, fn_nb = 0, qn_nb = 0, kn_nb = 0;
                    size_t qkv_nb = 0, o_nb = 0, gu_nb = 0, dn_nb = 0;
                    snprintf(nm, sizeof(nm), "L%d_an",  l); cl[l].attn_norm = (const float *)packed_json_ptr_aligned(tens, mm, (size_t)sb.st_size, nm, 4u, &an_nb);
                    snprintf(nm, sizeof(nm), "L%d_fn",  l); cl[l].ffn_norm  = (const float *)packed_json_ptr_aligned(tens, mm, (size_t)sb.st_size, nm, 4u, &fn_nb);
                    snprintf(nm, sizeof(nm), "L%d_qn",  l); cl[l].q_norm    = (const float *)packed_json_ptr_aligned(tens, mm, (size_t)sb.st_size, nm, 4u, &qn_nb);
                    snprintf(nm, sizeof(nm), "L%d_kn",  l); cl[l].k_norm    = (const float *)packed_json_ptr_aligned(tens, mm, (size_t)sb.st_size, nm, 4u, &kn_nb);
                    snprintf(nm, sizeof(nm), "L%d_qkv", l); cl[l].qkv_w     = (const uint8_t *)packed_json_ptr(tens, mm, (size_t)sb.st_size, nm, &qkv_nb);
                    snprintf(nm, sizeof(nm), "L%d_o",   l); cl[l].o_w       = (const uint8_t *)packed_json_ptr(tens, mm, (size_t)sb.st_size, nm, &o_nb);
                    snprintf(nm, sizeof(nm), "L%d_gu",  l); cl[l].gu_w      = (const uint8_t *)packed_json_ptr(tens, mm, (size_t)sb.st_size, nm, &gu_nb);
                    snprintf(nm, sizeof(nm), "L%d_dn",  l); cl[l].dn_w      = (const uint8_t *)packed_json_ptr(tens, mm, (size_t)sb.st_size, nm, &dn_nb);
                    if (!cl[l].attn_norm || an_nb != (size_t)H * sizeof(float) ||
                        !cl[l].ffn_norm  || fn_nb != (size_t)H * sizeof(float) ||
                        (cl[l].q_norm && qn_nb != (size_t)HD * sizeof(float)) ||
                        (cl[l].k_norm && kn_nb != (size_t)HD * sizeof(float)) ||
                        !cl[l].qkv_w || qkv_nb != exp_qkv ||
                        !cl[l].o_w   || o_nb   != exp_o   ||
                        !cl[l].gu_w  || gu_nb  != exp_gu  ||
                        !cl[l].dn_w  || dn_nb  != exp_dn) {
                        ok = false;
                    }
                }
                if (ok) {
                    int rc = dr->dspark_init(
                        nl, H, FF, NH, NKV, HD, B, n_aux, rank, W_swa, tmax, mask_id,
                        swa_causal, sample_anchor, eps, theta, 1.0f,
                        det_bf, det_hf, det_mf, pre_hN, d2t, is_swa,
                        fc_w, enc_norm, out_norm, head_w,
                        emb_wq, emb_ws, mk1_wq, mk1_ws,
                        mk_w2_w, mk2_wq, mk2_ws, conf_w, conf_b, cl);
                    if (rc == 0) {
                        dr->mm_base = mm;
                        dr->mm_size = (size_t)sb.st_size;
                        dr->info.head_N = pre_hN;
                        dr->info.used_mmap_cache = true;
                        tripi_json_free(root);
                        free(jtxt);
                        tripi_gguf_close(dg);
                        return 0;
                    }
                }
                munmap(mm, (size_t)sb.st_size);
            }
        } else if (fd >= 0) {
            close(fd);
        }
        tripi_json_free(root);
        free(jtxt);
    }

    /* Cold Pure-C NEON pack directly from DSpark GGUF + target GGUF */
    int hN = 0;
    int32_t *d2t_i32 = NULL;
    const int32_t *mk2_rows  = NULL;
    if (t_d2t) {
        hN = d2t_hN;
        d2t_i32 = (int32_t *)dr_alloc64((size_t)hN * sizeof(int32_t));
        if (!d2t_i32) { tripi_gguf_close(dg); return -1; }
        const uint8_t *d2t_raw = (const uint8_t *)t_d2t->ptr;
        for (int i = 0; i < hN; i++) {
            int64_t v = 0;
            memcpy(&v, d2t_raw + (size_t)i * sizeof(int64_t), sizeof(v));
            if (v < 0 || v >= (int64_t)emb_vocab || v >= (int64_t)mk1_vocab) {
                free(d2t_i32);
                tripi_gguf_close(dg);
                dr_set_err(err, err_cap, "DSpark d2t[%d]=%lld out of vocab bounds", i, (long long)v);
                return -1;
            }
            d2t_i32[i] = (int32_t)v;
        }
    } else {
        int eff_hv = (head_vocab > 0) ? head_vocab : 65536;
        d2t_i32 = build_hot_vocab_ids(target_tok, max_vocab, eff_hv, &hN);
        if (!d2t_i32 || hN <= 0 || (hN % 4) != 0) {
            free(d2t_i32);
            tripi_gguf_close(dg);
            dr_set_err(err, err_cap, "failed building hot vocab for full-vocab DSpark");
            return -1;
        }
        mk2_rows = d2t_i32;
    }
    if (dr_keep_add(&dr->keep, d2t_i32) != 0) {
        tripi_gguf_close(dg);
        dr_set_err(err, err_cap, "OOM tracking DSpark buffers");
        return -1;
    }

    int bf = (body_fmt == 0) ? 0 : 1;
    int hf = (head_fmt == 0) ? 0 : 1;

    int8_t *wq = NULL; uint16_t *ws = NULL; int rN = 0, rK = 0;
    const char *fc_n[1] = { "fc.weight" };
    if (dr_gguf_cat_q8(dg, fc_n, 1, NULL, 0, &wq, &ws, &rN, &rK) != 0 ||
        rN != H || (size_t)rK != aux_dim) {
        free(wq); free(ws);
        tripi_gguf_close(dg); dr_set_err(err, err_cap, "failed packing DSpark fc.weight"); return -1;
    }
    uint8_t *fc_w = dr_pack_q8_mat(dr, wq, ws, rN, rK, bf);
    free(wq); free(ws); wq = NULL; ws = NULL;
    dr_keep_add(&dr->keep, fc_w);
    if (!fc_w) { tripi_gguf_close(dg); dr_set_err(err, err_cap, "OOM packing DSpark fc.weight"); return -1; }

    size_t enc_ne = 0, out_ne = 0, conf_ne = 0;
    float *enc_norm = tripi_gguf_alloc_f32(dg, "enc.output_norm.weight", &enc_ne);
    float *out_norm = tripi_gguf_alloc_f32(dg, "output_norm.weight", &out_ne);
    float *conf_w   = tripi_gguf_alloc_f32(dg, "conf_proj.weight", &conf_ne);
    float *conf_ba  = tripi_gguf_alloc_f32(dg, "conf_proj.bias", NULL);
    float  conf_b   = conf_ba ? conf_ba[0] : 0.0f;
    free(conf_ba);
    dr_keep_add(&dr->keep, enc_norm); dr_keep_add(&dr->keep, out_norm); dr_keep_add(&dr->keep, conf_w);
    if (!enc_norm || !out_norm || enc_ne != (size_t)H || out_ne != (size_t)H) {
        tripi_gguf_close(dg); dr_set_err(err, err_cap, "DSpark GGUF missing or mismatched enc/output norm"); return -1;
    }
    if (conf_w && conf_ne != (size_t)(H + rank)) {
        tripi_gguf_close(dg);
        dr_set_err(err, err_cap, "DSpark conf_proj.weight length=%zu != H+rank=%d", conf_ne, H + rank);
        return -1;
    }

    const TriPiGgufTensor *dg_out = tripi_gguf_find_tensor(dg, "output.weight");
    const TriPiGgufTensor *tgt_out = tripi_gguf_find_tensor(target_gguf, "output.weight");
    const TriPiGguf *head_gf = dg_out ? dg : target_gguf;
    const TriPiGgufTensor *head_t = dg_out ? dg_out : (tgt_out ? tgt_out : t_emb);
    const char *out_n[1] = { dg_out ? "output.weight" : (tgt_out ? "output.weight" : "token_embd.weight") };
    const int32_t *use_head_rows = (dg_out && t_d2t) ? NULL : d2t_i32;
    if (!head_t || tripi_gguf_tensor_eff_ndims(head_t) != 2u || (int)head_t->dims[0] != H ||
        (use_head_rows ? (int64_t)head_t->dims[1] < (int64_t)max_vocab : (int)head_t->dims[1] != hN)) {
        tripi_gguf_close(dg); dr_set_err(err, err_cap, "incompatible DSpark output head tensor shape"); return -1;
    }
    if (dr_gguf_cat_q8(head_gf, out_n, 1, use_head_rows, use_head_rows ? hN : 0, &wq, &ws, &rN, &rK) != 0 ||
        rN != hN || rK != H) {
        free(wq); free(ws);
        tripi_gguf_close(dg); dr_set_err(err, err_cap, "failed packing DSpark output head"); return -1;
    }
    uint8_t *head_w = dr_pack_q8_mat(dr, wq, ws, rN, rK, hf);
    free(wq); free(ws); wq = NULL; ws = NULL;
    dr_keep_add(&dr->keep, head_w);
    if (!head_w) { tripi_gguf_close(dg); dr_set_err(err, err_cap, "OOM packing DSpark output head"); return -1; }

    const char *emb_n[1] = { "token_embd.weight" };
    int8_t *emb_wq = NULL; uint16_t *emb_ws = NULL;
    if (dr_gguf_cat_q8(target_gguf, emb_n, 1, NULL, 0, &emb_wq, &emb_ws, NULL, NULL) != 0) {
        tripi_gguf_close(dg); dr_set_err(err, err_cap, "failed packing target token_embd for DSpark"); return -1;
    }
    dr_keep_add(&dr->keep, emb_wq); dr_keep_add(&dr->keep, emb_ws);

    const char *mk1_n[1] = { "markov_w1.weight" };
    const char *mk2_n[1] = { "markov_w2.weight" };
    int8_t *mk1_wq = NULL, *mk2_wq = NULL;
    uint16_t *mk1_ws = NULL, *mk2_ws = NULL;
    if (dr_gguf_cat_q8(dg, mk1_n, 1, NULL, 0, &mk1_wq, &mk1_ws, NULL, NULL) != 0 ||
        dr_gguf_cat_q8(dg, mk2_n, 1, mk2_rows, mk2_rows ? hN : 0, &mk2_wq, &mk2_ws, NULL, NULL) != 0) {
        free(mk1_wq); free(mk1_ws); free(mk2_wq); free(mk2_ws);
        tripi_gguf_close(dg); dr_set_err(err, err_cap, "failed packing DSpark markov tables"); return -1;
    }
    dr_keep_add(&dr->keep, mk1_wq); dr_keep_add(&dr->keep, mk1_ws);
    dr_keep_add(&dr->keep, mk2_wq); dr_keep_add(&dr->keep, mk2_ws);

    TriPiDFlash2Layer cl[32];
    memset(cl, 0, sizeof(cl));
    for (int l = 0; l < nl; l++) {
        char n_an[64], n_fn[64], n_qn[64], n_kn[64], n_q[64], n_k[64], n_v[64], n_o[64], n_g[64], n_u[64], n_d[64];
        snprintf(n_an, sizeof(n_an), "blk.%d.attn_norm.weight", l);
        snprintf(n_fn, sizeof(n_fn), "blk.%d.ffn_norm.weight", l);
        snprintf(n_qn, sizeof(n_qn), "blk.%d.attn_q_norm.weight", l);
        snprintf(n_kn, sizeof(n_kn), "blk.%d.attn_k_norm.weight", l);
        snprintf(n_q,  sizeof(n_q),  "blk.%d.attn_q.weight", l);
        snprintf(n_k,  sizeof(n_k),  "blk.%d.attn_k.weight", l);
        snprintf(n_v,  sizeof(n_v),  "blk.%d.attn_v.weight", l);
        snprintf(n_o,  sizeof(n_o),  "blk.%d.attn_output.weight", l);
        snprintf(n_g,  sizeof(n_g),  "blk.%d.ffn_gate.weight", l);
        snprintf(n_u,  sizeof(n_u),  "blk.%d.ffn_up.weight", l);
        snprintf(n_d,  sizeof(n_d),  "blk.%d.ffn_down.weight", l);
        size_t an_ne = 0, fn_ne = 0, qn_ne = 0, kn_ne = 0;
        float *an = tripi_gguf_alloc_f32(dg, n_an, &an_ne);
        float *fn = tripi_gguf_alloc_f32(dg, n_fn, &fn_ne);
        float *qn = tripi_gguf_alloc_f32(dg, n_qn, &qn_ne);
        float *kn = tripi_gguf_alloc_f32(dg, n_kn, &kn_ne);
        dr_keep_add(&dr->keep, an); dr_keep_add(&dr->keep, fn);
        dr_keep_add(&dr->keep, qn); dr_keep_add(&dr->keep, kn);
        if (!an || !fn || !qn || !kn ||
            an_ne != (size_t)H || fn_ne != (size_t)H || qn_ne != (size_t)HD || kn_ne != (size_t)HD) {
            tripi_gguf_close(dg); dr_set_err(err, err_cap, "DSpark layer %d missing or mismatched norm", l); return -1;
        }
        cl[l].attn_norm = an; cl[l].ffn_norm = fn; cl[l].q_norm = qn; cl[l].k_norm = kn;

        const char *qkv_n[3] = { n_q, n_k, n_v };
        const char *o_n[1]   = { n_o };
        const char *gu_n[2]  = { n_g, n_u };
        const char *dn_n[1]  = { n_d };
        if (dr_gguf_cat_q8(dg, qkv_n, 3, NULL, 0, &wq, &ws, &rN, &rK) != 0 || rN != qkv_dim || rK != H) {
            free(wq); free(ws); tripi_gguf_close(dg); dr_set_err(err, err_cap, "DSpark layer %d qkv shape/pack error", l); return -1;
        }
        uint8_t *p_qkv = dr_pack_q8_mat(dr, wq, ws, rN, rK, bf); free(wq); free(ws); wq = NULL; ws = NULL; dr_keep_add(&dr->keep, p_qkv);
        if (dr_gguf_cat_q8(dg, o_n, 1, NULL, 0, &wq, &ws, &rN, &rK) != 0 || rN != H || rK != q_dim) {
            free(wq); free(ws); tripi_gguf_close(dg); dr_set_err(err, err_cap, "DSpark layer %d o_proj shape/pack error", l); return -1;
        }
        uint8_t *p_o   = dr_pack_q8_mat(dr, wq, ws, rN, rK, bf); free(wq); free(ws); wq = NULL; ws = NULL; dr_keep_add(&dr->keep, p_o);
        if (dr_gguf_cat_q8(dg, gu_n, 2, NULL, 0, &wq, &ws, &rN, &rK) != 0 || rN != 2 * FF || rK != H) {
            free(wq); free(ws); tripi_gguf_close(dg); dr_set_err(err, err_cap, "DSpark layer %d gate/up shape/pack error", l); return -1;
        }
        uint8_t *p_gu  = dr_pack_q8_mat(dr, wq, ws, rN, rK, bf); free(wq); free(ws); wq = NULL; ws = NULL; dr_keep_add(&dr->keep, p_gu);
        if (dr_gguf_cat_q8(dg, dn_n, 1, NULL, 0, &wq, &ws, &rN, &rK) != 0 || rN != H || rK != FF) {
            free(wq); free(ws); tripi_gguf_close(dg); dr_set_err(err, err_cap, "DSpark layer %d down shape/pack error", l); return -1;
        }
        uint8_t *p_dn  = dr_pack_q8_mat(dr, wq, ws, rN, rK, bf); free(wq); free(ws); wq = NULL; ws = NULL; dr_keep_add(&dr->keep, p_dn);
        if (!p_qkv || !p_o || !p_gu || !p_dn || dr->keep.oom) {
            tripi_gguf_close(dg); dr_set_err(err, err_cap, "OOM packing DSpark layer %d", l); return -1;
        }
        cl[l].qkv_w = p_qkv; cl[l].o_w = p_o; cl[l].gu_w = p_gu; cl[l].dn_w = p_dn;
    }
    if (dr->keep.oom) { tripi_gguf_close(dg); dr_set_err(err, err_cap, "OOM tracking DSpark buffers"); return -1; }

    int rc = dr->dspark_init(
        nl, H, FF, NH, NKV, HD, B, n_aux, rank, W_swa, tmax, mask_id,
        swa_causal, sample_anchor, eps, theta, 1.0f,
        bf, hf, 0, hN, d2t_i32, is_swa,
        fc_w, enc_norm, out_norm, head_w,
        emb_wq, emb_ws, mk1_wq, mk1_ws,
        NULL, mk2_wq, mk2_ws, conf_w, conf_b, cl);
    tripi_gguf_close(dg);
    if (rc != 0) { dr_set_err(err, err_cap, "tripi_dspark_init failed (%d)", rc); return -1; }
    dr->info.head_N = hN;
    return 0;
}

static int dr_init_from_gguf(TriPiDrafter *dr, const char *gguf_path, const TriPiGguf *target_gguf,
                             const TriPiTokenizer *target_tok, int tmax, int body_fmt, int head_fmt,
                             int head_vocab, char *err, size_t err_cap) {
    TriPiGguf *dg = tripi_gguf_open(gguf_path);
    if (!dg) { dr_set_err(err, err_cap, "cannot open drafter GGUF: %s", gguf_path); return -1; }
    if (tripi_gguf_find_tensor(dg, "markov_w1.weight") != NULL &&
        tripi_gguf_find_tensor(dg, "markov_w2.weight") != NULL) {
        return dr_init_dspark_gguf(dr, dg, gguf_path, target_gguf, target_tok, tmax,
                                   body_fmt, head_fmt, head_vocab, err, err_cap);
    }
    const char *arch = tripi_gguf_arch(dg);
    bool has_conv = (tripi_gguf_find_tensor(dg, "blk.0.attn_conv_base") != NULL);
    bool has_sel  = (tripi_gguf_find_tensor(dg, "selector_hidden.weight") != NULL &&
                     tripi_gguf_find_tensor(dg, "selector_predecessor.weight") != NULL &&
                     tripi_gguf_find_tensor(dg, "selector_successor.weight") != NULL);
    dr->info.kind = has_conv ? TRIPI_DRAFTER_DFLASH2 : TRIPI_DRAFTER_DFLASH;
    int nl  = (int)tripi_gguf_arch_i64(dg, "block_count", 0);
    int H   = (int)tripi_gguf_arch_i64(dg, "embedding_length", 0);
    int FF  = (int)tripi_gguf_arch_i64(dg, "feed_forward_length", 0);
    int NH  = (int)tripi_gguf_arch_i64(dg, "attention.head_count", 0);
    int NKV = (int)tripi_gguf_arch_i64(dg, "attention.head_count_kv", NH);
    int HD  = (int)tripi_gguf_arch_i64(dg, "attention.key_length", NH > 0 ? H / NH : 128);
    int B   = (int)tripi_gguf_arch_i64(dg, "block_size", 8);
    if (B > 16) B = 16; /* DFlash2 NEON USMMLA microkernels support up to M=16 (1..2 tiles of 8) */
    float eps   = (float)tripi_gguf_arch_f64(dg, "attention.layer_norm_rms_epsilon", 1e-6);
    float theta = (float)tripi_gguf_arch_f64(dg, "rope.freq_base", 10000000.0);
    float emb_scale = (float)tripi_gguf_arch_f64(dg, "embedding_scale", 1.0);
    int target_vocab = target_tok ? tripi_tok_vocab_size(target_tok) : 248320;
    int def_mask_id = (int)tripi_gguf_get_i64(dg, "tokenizer.ggml.mask_token_id",
                                              target_vocab > 248070 ? 248070 : 151669);
    int mask_id = (int)tripi_gguf_arch_i64(dg, "mask_token_id", def_mask_id);
    bool has_swa_kv = (tripi_gguf_arch_kv(dg, "attention.sliding_window") != NULL);
    int W_swa   = has_swa_kv ? (int)tripi_gguf_arch_i64(dg, "attention.sliding_window", 0) : 0;
    int rank    = (int)tripi_gguf_arch_i64(dg, "selector_rank", 256);
    int topk    = (int)tripi_gguf_arch_i64(dg, "selector_top_k", 16);
    int conv_g  = (int)tripi_gguf_arch_i64(dg, "conv_group_size", 16);
    int swa_causal = tripi_gguf_arch_bool(dg, "attention.causal", false)
                   ? 1 : (int)tripi_gguf_arch_i64(dg, "attention.causal", 0);
    (void)arch;

    if (nl <= 0 || nl > TRIPI_DRAFTER_MAX_NL || H <= 0 || H > TRIPI_DRAFTER_MAX_H ||
        FF <= 0 || FF > TRIPI_DRAFTER_MAX_FF ||
        NH <= 0 || NKV <= 0 || (NH % NKV) != 0 || HD <= 0 || (HD % 8) != 0 || HD > TRIPI_DRAFTER_MAX_H ||
        B <= 0 || B > TRIPI_DRAFTER_MAX_B || mask_id < 0 ||
        (has_conv && (conv_g <= 0 || (H % conv_g) != 0 || topk <= 0 || topk > TRIPI_DRAFTER_MAX_TOPK)) ||
        (has_conv && has_sel && (rank <= 0 || rank > TRIPI_DRAFTER_MAX_RANK || (rank % 4) != 0))) {
        tripi_gguf_close(dg);
        dr_set_err(err, err_cap, "invalid drafter GGUF dimensions (nl=%d H=%d FF=%d NH=%d NKV=%d HD=%d B=%d conv_g=%d topk=%d rank=%d)",
                   nl, H, FF, NH, NKV, HD, B, conv_g, topk, rank);
        return -1;
    }
    if (B > dr->cix_max_B) {
        tripi_gguf_close(dg);
        dr_set_err(err, err_cap, "libtripi_cix.so supports max block_size=%d (drafter requires B=%d)",
                   dr->cix_max_B, B);
        return -1;
    }

    const TriPiGgufKv *tl_kv = tripi_gguf_arch_kv(dg, "target_layers");
    if (!tl_kv || tl_kv->vtype != 9u || tl_kv->v.arr.count == 0 || tl_kv->v.arr.count > TRIPI_DRAFTER_MAX_AUX) {
        tripi_gguf_close(dg);
        dr_set_err(err, err_cap, "drafter GGUF missing target_layers array");
        return -1;
    }
    int n_aux = (int)tl_kv->v.arr.count;
    size_t aux_dim = 0u, attn_dim = 0u;
    if (!dr_mul_le_size((size_t)n_aux, (size_t)H, TRIPI_DRAFTER_MAX_K, &aux_dim) ||
        !dr_mul_le_size((size_t)NH, (size_t)HD, TRIPI_DRAFTER_MAX_K, &attn_dim) ||
        aux_dim == 0u || attn_dim == 0u) {
        tripi_gguf_close(dg);
        dr_set_err(err, err_cap, "drafter concatenated aux/attn dimension exceeds kernel limit (%u)",
                   (unsigned)TRIPI_DRAFTER_MAX_K);
        return -1;
    }
    bool target_is_gemma4 = (target_gguf && strcmp(tripi_gguf_arch(target_gguf), "gemma4") == 0);
    const int target_nl = target_gguf ? tripi_gguf_base_block_count(target_gguf, NULL) : 0;
    dr->info.nl = nl; dr->info.H = H; dr->info.FF = FF; dr->info.NH = NH;
    dr->info.NKV = NKV; dr->info.HD = HD; dr->info.B = B; dr->info.n_aux = n_aux;
    dr->info.mask_id = mask_id; dr->info.swa_causal = swa_causal; dr->info.sample_from_anchor = 0;
    for (int i = 0; i < n_aux; i++) {
        int64_t lid = tripi_gguf_arr_i64(&tl_kv->v.arr, (uint64_t)i);
        int64_t cap_l = target_is_gemma4 ? (lid - 1) : lid;
        if (cap_l < 0 || cap_l > INT32_MAX || (target_nl > 0 && cap_l >= (int64_t)target_nl)) {
            tripi_gguf_close(dg);
            dr_set_err(err, err_cap, "invalid drafter target_layers[%d]=%lld (target_nl=%d)",
                       i, (long long)lid, target_nl);
            return -1;
        }
        for (int j = 0; j < i; j++) {
            if (dr->info.capture_layers[j] == (int32_t)cap_l) {
                tripi_gguf_close(dg);
                dr_set_err(err, err_cap, "duplicate drafter target_layers entry %lld", (long long)lid);
                return -1;
            }
        }
        /* Gemma 4 NPU va_aux captures post-layer outputs (0-indexed), while libtripi_v4 captures pre-layer inputs. */
        dr->info.capture_layers[i] = (int32_t)cap_l;
    }

    int32_t is_swa[32];
    const TriPiGgufKv *swa_pat = tripi_gguf_arch_kv(dg, "attention.sliding_window_pattern");
    for (int l = 0; l < nl; l++) {
        if (swa_pat && swa_pat->vtype == 9u && (uint64_t)l < swa_pat->v.arr.count) {
            is_swa[l] = (tripi_gguf_arr_i64(&swa_pat->v.arr, (uint64_t)l) != 0) ? 1 : 0;
        } else {
            is_swa[l] = (W_swa > 0) ? 1 : 0;
        }
    }

    /* Try zero-copy prepacked tripi_packed/v2_dflash2_gguf .json+.bin next to GGUF first! */
    char parent[1024];
    snprintf(parent, sizeof(parent), "%s", gguf_path);
    char *sl = strrchr(parent, '/');
    if (sl) *sl = '\0'; else strcpy(parent, ".");

    char pj[1024], pb[1024];
    const char *pref = has_conv ? "v2_dflash2_gguf_" : "v2_dflash_gguf_";
    if (try_find_prepacked(parent, pref, pj, sizeof(pj), pb, sizeof(pb))) {
        size_t jlen = 0;
        char *jtxt = dr_read_file(pj, &jlen);
        TriPiJson *root = jtxt ? tripi_json_parse(jtxt, jlen) : NULL;
        const TriPiJson *tens = root ? tripi_json_get(root, "tensors") : NULL;
        int fd = tens ? open(pb, O_RDONLY) : -1;
        struct stat sb;
        if (fd >= 0 && fstat(fd, &sb) == 0 && sb.st_size > 0) {
            uint8_t *mm = (uint8_t *)mmap(NULL, (size_t)sb.st_size, PROT_READ, MAP_SHARED, fd, 0);
            close(fd);
            if (mm != MAP_FAILED) {
                size_t d2t_nb = 0;
                const int32_t  *d2t      = (const int32_t *)packed_json_ptr(tens, mm, (size_t)sb.st_size, "d2t_i32", &d2t_nb);
                const uint8_t  *fc_w     = (const uint8_t *)packed_json_ptr(tens, mm, (size_t)sb.st_size, "fc_w", NULL);
                const float    *enc_norm = (const float *)packed_json_ptr(tens, mm, (size_t)sb.st_size, "enc_norm", NULL);
                const float    *out_norm = (const float *)packed_json_ptr(tens, mm, (size_t)sb.st_size, "out_norm", NULL);
                const uint8_t  *head_w   = (const uint8_t *)packed_json_ptr(tens, mm, (size_t)sb.st_size, "head_w", NULL);
                const int8_t   *emb_wq   = (const int8_t *)packed_json_ptr(tens, mm, (size_t)sb.st_size, "emb_wq", NULL);
                const uint16_t *emb_ws   = (const uint16_t *)packed_json_ptr(tens, mm, (size_t)sb.st_size, "emb_ws", NULL);
                const uint8_t  *sel_hid  = (const uint8_t *)packed_json_ptr(tens, mm, (size_t)sb.st_size, "sel_hid_w", NULL);
                const int8_t   *sp_wq    = (const int8_t *)packed_json_ptr(tens, mm, (size_t)sb.st_size, "sel_pred_wq", NULL);
                const uint16_t *sp_ws    = (const uint16_t *)packed_json_ptr(tens, mm, (size_t)sb.st_size, "sel_pred_ws", NULL);
                const int8_t   *ss_wq    = (const int8_t *)packed_json_ptr(tens, mm, (size_t)sb.st_size, "sel_succ_wq", NULL);
                const uint16_t *ss_ws    = (const uint16_t *)packed_json_ptr(tens, mm, (size_t)sb.st_size, "sel_succ_ws", NULL);

                TriPiDFlash2Layer cl[32];
                memset(cl, 0, sizeof(cl));
                bool ok = (d2t && fc_w && enc_norm && out_norm && head_w && emb_wq && emb_ws);
                for (int l = 0; l < nl && ok; l++) {
                    char nm[64];
                    snprintf(nm, sizeof(nm), "L%d_an",  l); cl[l].attn_norm  = (const float *)packed_json_ptr(tens, mm, (size_t)sb.st_size, nm, NULL);
                    snprintf(nm, sizeof(nm), "L%d_fn",  l); cl[l].ffn_norm   = (const float *)packed_json_ptr(tens, mm, (size_t)sb.st_size, nm, NULL);
                    snprintf(nm, sizeof(nm), "L%d_qn",  l); cl[l].q_norm     = (const float *)packed_json_ptr(tens, mm, (size_t)sb.st_size, nm, NULL);
                    snprintf(nm, sizeof(nm), "L%d_kn",  l); cl[l].k_norm     = (const float *)packed_json_ptr(tens, mm, (size_t)sb.st_size, nm, NULL);
                    snprintf(nm, sizeof(nm), "L%d_qkv", l); cl[l].qkv_w      = (const uint8_t *)packed_json_ptr(tens, mm, (size_t)sb.st_size, nm, NULL);
                    snprintf(nm, sizeof(nm), "L%d_o",   l); cl[l].o_w        = (const uint8_t *)packed_json_ptr(tens, mm, (size_t)sb.st_size, nm, NULL);
                    snprintf(nm, sizeof(nm), "L%d_gu",  l); cl[l].gu_w       = (const uint8_t *)packed_json_ptr(tens, mm, (size_t)sb.st_size, nm, NULL);
                    snprintf(nm, sizeof(nm), "L%d_dn",  l); cl[l].dn_w       = (const uint8_t *)packed_json_ptr(tens, mm, (size_t)sb.st_size, nm, NULL);
                    if (has_conv) {
                        snprintf(nm, sizeof(nm), "L%d_acb", l); cl[l].attn_conv_base = (const float *)packed_json_ptr(tens, mm, (size_t)sb.st_size, nm, NULL);
                        snprintf(nm, sizeof(nm), "L%d_fcb", l); cl[l].ffn_conv_base  = (const float *)packed_json_ptr(tens, mm, (size_t)sb.st_size, nm, NULL);
                        snprintf(nm, sizeof(nm), "L%d_acw", l); cl[l].attn_conv_w    = (const uint8_t *)packed_json_ptr(tens, mm, (size_t)sb.st_size, nm, NULL);
                        snprintf(nm, sizeof(nm), "L%d_fcw", l); cl[l].ffn_conv_w     = (const uint8_t *)packed_json_ptr(tens, mm, (size_t)sb.st_size, nm, NULL);
                    }
                    if (!cl[l].attn_norm || !cl[l].ffn_norm || !cl[l].qkv_w || !cl[l].o_w || !cl[l].gu_w || !cl[l].dn_w) ok = false;
                }
                if (ok) {
                    int hN = (int)(d2t_nb / sizeof(int32_t));
                    size_t fc_nb = 0;
                    (void)packed_json_ptr(tens, mm, (size_t)sb.st_size, "fc_w", &fc_nb);
                    int det_bf = (fc_nb == dr_packed_bytes(H, n_aux * H, 1)) ? 1 : 0;
                    size_t hd_nb = 0;
                    (void)packed_json_ptr(tens, mm, (size_t)sb.st_size, "head_w", &hd_nb);
                    int det_hf = (hd_nb == dr_packed_bytes(hN, H, 1)) ? 1 : 0;

                    int rc = dr->dflash2_init_ex(
                        nl, H, FF, NH, NKV, HD, B, conv_g, n_aux, swa_causal,
                        rank, topk, W_swa, tmax, mask_id, eps, theta, 1.0f,
                        det_bf, det_hf, hN, d2t, is_swa,
                        fc_w, enc_norm, out_norm, head_w, sel_hid,
                        emb_wq, emb_ws, sp_wq, sp_ws, ss_wq, ss_ws, cl);
                    if (rc == 0) {
                        dr->mm_base = mm;
                        dr->mm_size = (size_t)sb.st_size;
                        dr->info.head_N = hN;
                        dr->info.used_mmap_cache = true;
                        tripi_json_free(root);
                        free(jtxt);
                        tripi_gguf_close(dg);
                        return 0;
                    }
                }
                munmap(mm, (size_t)sb.st_size);
            }
        } else if (fd >= 0) {
            close(fd);
        }
        tripi_json_free(root);
        free(jtxt);
    }

    /* Cold Pure-C NEON pack directly from GGUF drafter + target GGUF */
    int hN = 0;
    int eff_hv = (head_vocab > 0) ? head_vocab : ((has_conv && has_sel) ? target_vocab : 65536);
    int32_t *d2t = build_hot_vocab_ids(target_tok, target_vocab, eff_hv, &hN);
    if (!d2t || hN <= 0) {
        free(d2t);
        tripi_gguf_close(dg);
        dr_set_err(err, err_cap, "failed building drafter hot vocab");
        return -1;
    }
    if (dr_keep_add(&dr->keep, d2t) != 0) {
        tripi_gguf_close(dg);
        dr_set_err(err, err_cap, "OOM tracking drafter buffers");
        return -1;
    }

    const char *fc_name = tripi_gguf_find_tensor(dg, "dflash.fc.weight") ? "dflash.fc.weight" : "fc.weight";
    const char *fc_n[1] = { fc_name };
    int8_t *wq = NULL; uint16_t *ws = NULL; int rN = 0, rK = 0;
    if (dr_gguf_cat_q8(dg, fc_n, 1, NULL, 0, &wq, &ws, &rN, &rK) != 0) {
        tripi_gguf_close(dg); dr_set_err(err, err_cap, "failed packing %s", fc_name); return -1;
    }
    uint8_t *fc_w = dr_pack_q8_mat(dr, wq, ws, rN, rK, body_fmt);
    free(wq); free(ws); dr_keep_add(&dr->keep, fc_w);

    float *enc_norm = tripi_gguf_alloc_f32(dg, "dflash.hidden_norm.weight", NULL);
    if (!enc_norm) enc_norm = tripi_gguf_alloc_f32(dg, "enc.output_norm.weight", NULL);
    if (!enc_norm) enc_norm = tripi_gguf_alloc_f32(dg, "hidden_norm.weight", NULL);
    float *out_norm = tripi_gguf_alloc_f32(dg, "output_norm.weight", NULL);
    dr_keep_add(&dr->keep, enc_norm); dr_keep_add(&dr->keep, out_norm);
    if (!enc_norm || !out_norm) {
        tripi_gguf_close(dg); dr_set_err(err, err_cap, "drafter GGUF missing enc/output norm"); return -1;
    }

    const char *emb_n[1] = { "token_embd.weight" };
    const char *out_n[1] = { tripi_gguf_find_tensor(target_gguf, "output.weight") ? "output.weight" : "token_embd.weight" };
    int8_t *emb_wq = NULL; uint16_t *emb_ws = NULL;
    if (!target_gguf || dr_gguf_cat_q8(target_gguf, emb_n, 1, NULL, 0, &emb_wq, &emb_ws, NULL, NULL) != 0) {
        tripi_gguf_close(dg); dr_set_err(err, err_cap, "failed packing target token_embd"); return -1;
    }
    dr_keep_add(&dr->keep, emb_wq); dr_keep_add(&dr->keep, emb_ws);

    if (dr_gguf_cat_q8(target_gguf, out_n, 1, d2t, hN, &wq, &ws, &rN, &rK) != 0) {
        tripi_gguf_close(dg); dr_set_err(err, err_cap, "failed packing target output head"); return -1;
    }
    uint8_t *head_w = dr_pack_q8_mat(dr, wq, ws, rN, rK, head_fmt);
    free(wq); free(ws); dr_keep_add(&dr->keep, head_w);

    uint8_t *sel_hid_w = NULL;
    int8_t *sp_wq = NULL, *ss_wq = NULL;
    uint16_t *sp_ws = NULL, *ss_ws = NULL;
    if (has_conv && has_sel) {
        const char *sh_n[1] = { "selector_hidden.weight" };
        const char *sp_n[1] = { "selector_predecessor.weight" };
        const char *ss_n[1] = { "selector_successor.weight" };
        if (dr_gguf_cat_q8(dg, sh_n, 1, NULL, 0, &wq, &ws, &rN, &rK) == 0) {
            sel_hid_w = dr_pack_q8_mat(dr, wq, ws, rN, rK, 0 /* Q8_i8mm4 */);
            free(wq); free(ws); dr_keep_add(&dr->keep, sel_hid_w);
        }
        (void)dr_gguf_cat_q8(dg, sp_n, 1, NULL, 0, &sp_wq, &sp_ws, NULL, NULL);
        (void)dr_gguf_cat_q8(dg, ss_n, 1, NULL, 0, &ss_wq, &ss_ws, NULL, NULL);
        dr_keep_add(&dr->keep, sp_wq); dr_keep_add(&dr->keep, sp_ws);
        dr_keep_add(&dr->keep, ss_wq); dr_keep_add(&dr->keep, ss_ws);
    }

    TriPiDFlash2Layer cl[32];
    memset(cl, 0, sizeof(cl));
    for (int l = 0; l < nl; l++) {
        char n_an[64], n_fn[64], n_qn[64], n_kn[64], n_q[64], n_k[64], n_v[64], n_o[64], n_g[64], n_u[64], n_d[64];
        snprintf(n_an, sizeof(n_an), "blk.%d.attn_norm.weight", l);
        snprintf(n_fn, sizeof(n_fn), "blk.%d.ffn_norm.weight", l);
        snprintf(n_qn, sizeof(n_qn), "blk.%d.attn_q_norm.weight", l);
        snprintf(n_kn, sizeof(n_kn), "blk.%d.attn_k_norm.weight", l);
        snprintf(n_q,  sizeof(n_q),  "blk.%d.attn_q.weight", l);
        snprintf(n_k,  sizeof(n_k),  "blk.%d.attn_k.weight", l);
        snprintf(n_v,  sizeof(n_v),  "blk.%d.attn_v.weight", l);
        snprintf(n_o,  sizeof(n_o),  "blk.%d.attn_output.weight", l);
        snprintf(n_g,  sizeof(n_g),  "blk.%d.ffn_gate.weight", l);
        snprintf(n_u,  sizeof(n_u),  "blk.%d.ffn_up.weight", l);
        snprintf(n_d,  sizeof(n_d),  "blk.%d.ffn_down.weight", l);
        float *an = tripi_gguf_alloc_f32(dg, n_an, NULL);
        float *fn = tripi_gguf_alloc_f32(dg, n_fn, NULL);
        float *qn = tripi_gguf_alloc_f32(dg, n_qn, NULL);
        float *kn = tripi_gguf_alloc_f32(dg, n_kn, NULL);
        dr_keep_add(&dr->keep, an); dr_keep_add(&dr->keep, fn);
        dr_keep_add(&dr->keep, qn); dr_keep_add(&dr->keep, kn);
        cl[l].attn_norm = an; cl[l].ffn_norm = fn; cl[l].q_norm = qn; cl[l].k_norm = kn;

        const char *qkv_n[3] = { n_q, n_k, n_v };
        const char *o_n[1]   = { n_o };
        const char *gu_n[2]  = { n_g, n_u };
        const char *dn_n[1]  = { n_d };
        if (dr_gguf_cat_q8(dg, qkv_n, 3, NULL, 0, &wq, &ws, &rN, &rK) != 0) { tripi_gguf_close(dg); return -1; }
        uint8_t *p_qkv = dr_pack_q8_mat(dr, wq, ws, rN, rK, body_fmt); free(wq); free(ws); dr_keep_add(&dr->keep, p_qkv);
        if (dr_gguf_cat_q8(dg, o_n, 1, NULL, 0, &wq, &ws, &rN, &rK) != 0) { tripi_gguf_close(dg); return -1; }
        uint8_t *p_o   = dr_pack_q8_mat(dr, wq, ws, rN, rK, body_fmt); free(wq); free(ws); dr_keep_add(&dr->keep, p_o);
        if (dr_gguf_cat_q8(dg, gu_n, 2, NULL, 0, &wq, &ws, &rN, &rK) != 0) { tripi_gguf_close(dg); return -1; }
        uint8_t *p_gu  = dr_pack_q8_mat(dr, wq, ws, rN, rK, body_fmt); free(wq); free(ws); dr_keep_add(&dr->keep, p_gu);
        if (dr_gguf_cat_q8(dg, dn_n, 1, NULL, 0, &wq, &ws, &rN, &rK) != 0) { tripi_gguf_close(dg); return -1; }
        uint8_t *p_dn  = dr_pack_q8_mat(dr, wq, ws, rN, rK, body_fmt); free(wq); free(ws); dr_keep_add(&dr->keep, p_dn);
        cl[l].qkv_w = p_qkv; cl[l].o_w = p_o; cl[l].gu_w = p_gu; cl[l].dn_w = p_dn;

        if (has_conv) {
            char n_acb[64], n_fcb[64], n_acw[64], n_fcw[64];
            snprintf(n_acb, sizeof(n_acb), "blk.%d.attn_conv_base", l);
            snprintf(n_fcb, sizeof(n_fcb), "blk.%d.ffn_conv_base", l);
            snprintf(n_acw, sizeof(n_acw), "blk.%d.attn_conv_proj.weight", l);
            snprintf(n_fcw, sizeof(n_fcw), "blk.%d.ffn_conv_proj.weight", l);
            float *acb = tripi_gguf_alloc_f32(dg, n_acb, NULL);
            float *fcb = tripi_gguf_alloc_f32(dg, n_fcb, NULL);
            dr_keep_add(&dr->keep, acb); dr_keep_add(&dr->keep, fcb);
            cl[l].attn_conv_base = acb; cl[l].ffn_conv_base = fcb;
            const char *ac_n[1] = { n_acw };
            const char *fc_n2[1] = { n_fcw };
            if (dr_gguf_cat_q8(dg, ac_n, 1, NULL, 0, &wq, &ws, &rN, &rK) != 0) { tripi_gguf_close(dg); return -1; }
            uint8_t *pa = dr_pack_q8_mat(dr, wq, ws, rN, rK, body_fmt); free(wq); free(ws); dr_keep_add(&dr->keep, pa);
            cl[l].attn_conv_w = pa;
            if (dr_gguf_cat_q8(dg, fc_n2, 1, NULL, 0, &wq, &ws, &rN, &rK) != 0) { tripi_gguf_close(dg); return -1; }
            uint8_t *pf = dr_pack_q8_mat(dr, wq, ws, rN, rK, body_fmt); free(wq); free(ws); dr_keep_add(&dr->keep, pf);
            cl[l].ffn_conv_w = pf;
        }
    }

    if (dr->keep.oom) { tripi_gguf_close(dg); dr_set_err(err, err_cap, "OOM tracking drafter buffers"); return -1; }
    int rc = -1;
    if (has_conv) {
        rc = dr->dflash2_init_ex(
            nl, H, FF, NH, NKV, HD, B, conv_g, n_aux, swa_causal,
            rank, topk, W_swa, tmax, mask_id, eps, theta, emb_scale,
            body_fmt, head_fmt, hN, d2t, is_swa,
            fc_w, enc_norm, out_norm, head_w, sel_hid_w,
            emb_wq, emb_ws, sp_wq, sp_ws, ss_wq, ss_ws, cl);
        if (rc == 0 && head_fmt == 1 && hN > 65536 && dr->df_set_tier2) {
            dr->df_set_tier2(65536, 0.70f, NULL, NULL);
        }
    } else {
        /* Plain DFlash without dynamic conv (e.g. Nemotron-3.5-Bolt-E4B-DFlash): run fused no-conv body + unary argmax */
        rc = dr->dspark_init(
            nl, H, FF, NH, NKV, HD, B, n_aux, 0, W_swa, tmax, mask_id,
            swa_causal, 0, eps, theta, emb_scale,
            body_fmt, head_fmt, 0, hN, d2t, is_swa,
            fc_w, enc_norm, out_norm, head_w,
            emb_wq, emb_ws, NULL, NULL, NULL, NULL, NULL, NULL, 0.0f, cl);
    }
    tripi_gguf_close(dg);
    if (rc != 0) { dr_set_err(err, err_cap, "drafter cix init returned %d", rc); return -1; }
    dr->info.head_N = hN;
    return 0;
}

static int dr_init_from_safetensors(TriPiDrafter *dr, const char *dir, const TriPiGguf *target_gguf,
                                    const TriPiTokenizer *target_tok, int tmax, int body_fmt, int head_fmt,
                                    int head_vocab, char *err, size_t err_cap) {
    char cfg_path[1024];
    snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", dir);
    size_t clen = 0;
    char *ctxt = dr_read_file(cfg_path, &clen);
    if (!ctxt) { dr_set_err(err, err_cap, "cannot read %s", cfg_path); return -1; }
    TriPiJson *cfg = tripi_json_parse(ctxt, clen);
    free(ctxt);
    if (!cfg || cfg->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(cfg);
        dr_set_err(err, err_cap, "malformed config.json in %s", dir);
        return -1;
    }

    TriPiSafetensors *sf = tripi_st_open(dir, err, err_cap);
    if (!sf) { tripi_json_free(cfg); return -1; }

    const TriPiJson *tcfg = tripi_json_get(cfg, "transformer_layer_config");
    if (!tcfg || tcfg->type != TRIPI_JSON_OBJECT) tcfg = cfg;
    const TriPiJson *dcfg = tripi_json_get(cfg, "dflash_config");

    bool has_conv   = (tripi_st_find(sf, "layers.0.attention_conv.base_kernel") != NULL);
    bool has_markov = (tripi_st_find(sf, "markov_head.markov_w1.weight") != NULL);
    bool has_conf   = (tripi_st_find(sf, "confidence_head.proj.weight") != NULL);
    dr->info.kind   = has_conv ? TRIPI_DRAFTER_DFLASH2 : (has_markov ? TRIPI_DRAFTER_DSPARK : TRIPI_DRAFTER_DFLASH);

    int nl  = (int)j_i64(tripi_json_get(tcfg, "num_hidden_layers"), 0);
    int H   = (int)j_i64(tripi_json_get(tcfg, "hidden_size"), 0);
    int FF  = (int)j_i64(tripi_json_get(tcfg, "intermediate_size"), 0);
    int NH  = (int)j_i64(tripi_json_get(tcfg, "num_attention_heads"), 0);
    int NKV = (int)j_i64(tripi_json_get(tcfg, "num_key_value_heads"), NH);
    int HD  = (int)j_i64(tripi_json_get(tcfg, "head_dim"), NH > 0 ? H / NH : 128);
    int B   = (int)j_i64(tripi_json_get(cfg, "block_size"),
              (int)j_i64(dcfg ? tripi_json_get(dcfg, "block_size") : NULL, 8));
    float eps = (float)j_f64(tripi_json_get(tcfg, "rms_norm_eps"), 1e-6);
    const TriPiJson *rp = tripi_json_get(tcfg, "rope_parameters");
    float theta = (float)j_f64(rp ? tripi_json_get(rp, "rope_theta") : tripi_json_get(tcfg, "rope_theta"), 1000000.0);
    int mask_id = (int)j_i64(tripi_json_get(cfg, "mask_token_id"),
                  (int)j_i64(dcfg ? tripi_json_get(dcfg, "mask_token_id") : NULL, 151669));
    int W_swa   = (int)j_i64(tripi_json_get(tcfg, "sliding_window"),
                  (int)j_i64(dcfg ? tripi_json_get(dcfg, "swa_window_size") : NULL, 4096));
    int rank    = (int)j_i64(tripi_json_get(cfg, "markov_rank"),
                  (int)j_i64(dcfg ? tripi_json_get(dcfg, "markov_rank") : NULL,
                  (int)j_i64(dcfg ? tripi_json_get(dcfg, "selector_rank") : NULL, 0)));
    int topk    = (int)j_i64(dcfg ? tripi_json_get(dcfg, "selector_top_k") : NULL, 16);
    int conv_g  = (int)j_i64(dcfg ? tripi_json_get(dcfg, "conv_group_size") : NULL, 16);

    const TriPiJson *raw_l = tripi_json_get(cfg, "aux_hidden_state_layer_ids");
    int layer_off = 0;
    if (!raw_l) {
        raw_l = tripi_json_get(cfg, "target_layer_ids");
        if (!raw_l && dcfg) raw_l = tripi_json_get(dcfg, "target_layer_ids");
        layer_off = 1;
    }
    size_t raw_l_len = tripi_json_len(raw_l);
    if (!raw_l || raw_l->type != TRIPI_JSON_ARRAY || raw_l_len == 0 || raw_l_len > TRIPI_DRAFTER_MAX_AUX ||
        nl <= 0 || nl > TRIPI_DRAFTER_MAX_NL || H <= 0 || H > TRIPI_DRAFTER_MAX_H ||
        FF <= 0 || FF > TRIPI_DRAFTER_MAX_FF || NH <= 0 || NKV <= 0 || (NH % NKV) != 0 ||
        HD <= 0 || (HD % 8) != 0 || HD > TRIPI_DRAFTER_MAX_H || B <= 0 || B > TRIPI_DRAFTER_MAX_B) {
        tripi_st_close(sf); tripi_json_free(cfg);
        dr_set_err(err, err_cap, "invalid drafter config in %s", dir);
        return -1;
    }
    int n_aux = (int)raw_l_len;
    size_t aux_dim = 0u, attn_dim = 0u;
    if (!dr_mul_le_size((size_t)n_aux, (size_t)H, TRIPI_DRAFTER_MAX_K, &aux_dim) ||
        !dr_mul_le_size((size_t)NH, (size_t)HD, TRIPI_DRAFTER_MAX_K, &attn_dim) ||
        aux_dim == 0u || attn_dim == 0u) {
        tripi_st_close(sf); tripi_json_free(cfg);
        dr_set_err(err, err_cap, "drafter concatenated aux/attn dimension exceeds kernel limit (%u)",
                   (unsigned)TRIPI_DRAFTER_MAX_K);
        return -1;
    }
    const int target_nl = target_gguf ? tripi_gguf_base_block_count(target_gguf, NULL) : 0;
    dr->info.nl = nl; dr->info.H = H; dr->info.FF = FF; dr->info.NH = NH;
    dr->info.NKV = NKV; dr->info.HD = HD; dr->info.B = B; dr->info.n_aux = n_aux;
    dr->info.mask_id = mask_id;
    for (int i = 0; i < n_aux; i++) {
        int64_t cap_l = j_i64(tripi_json_at(raw_l, (size_t)i), -1) + layer_off;
        if (cap_l < 0 || cap_l > INT32_MAX || (target_nl > 0 && cap_l >= (int64_t)target_nl)) {
            tripi_st_close(sf); tripi_json_free(cfg);
            dr_set_err(err, err_cap, "invalid drafter capture layer[%d]=%lld (target_nl=%d)",
                       i, (long long)cap_l, target_nl);
            return -1;
        }
        for (int j = 0; j < i; j++) {
            if (dr->info.capture_layers[j] == (int32_t)cap_l) {
                tripi_st_close(sf); tripi_json_free(cfg);
                dr_set_err(err, err_cap, "duplicate drafter capture layer %lld", (long long)cap_l);
                return -1;
            }
        }
        dr->info.capture_layers[i] = (int32_t)cap_l;
    }

    int swa_causal = 0;
    if (tripi_json_get(tcfg, "is_causal")) swa_causal = j_bool(tripi_json_get(tcfg, "is_causal"), false) ? 1 : 0;
    else if (tripi_json_get(cfg, "is_causal")) swa_causal = j_bool(tripi_json_get(cfg, "is_causal"), false) ? 1 : 0;
    else if (dcfg && tripi_json_get(dcfg, "causal")) swa_causal = j_bool(tripi_json_get(dcfg, "causal"), false) ? 1 : 0;
    dr->info.swa_causal = swa_causal;

    int sample_anchor = 0;
    if (!has_conv) {
        const TriPiJson *sa_j = tripi_json_get(cfg, "sample_from_anchor");
        const char *proj_t = dcfg ? j_str(tripi_json_get(dcfg, "projector_type"), "") : "";
        if (sa_j) {
            sample_anchor = j_bool(sa_j, false) ? 1 : 0;
        } else if (has_markov || strcmp(proj_t, "dspark") == 0 ||
                   (dcfg && j_bool(tripi_json_get(dcfg, "shift_label"), false))) {
            sample_anchor = 1;
        }
    }
    dr->info.sample_from_anchor = sample_anchor;

    int32_t is_swa[32];
    const TriPiJson *ltypes = tripi_json_get(tcfg, "layer_types");
    size_t ltypes_len = tripi_json_len(ltypes);
    for (int l = 0; l < nl; l++) {
        if (ltypes && ltypes->type == TRIPI_JSON_ARRAY && (size_t)l < ltypes_len) {
            const char *lt = j_str(tripi_json_at(ltypes, (size_t)l), "sliding");
            is_swa[l] = (strstr(lt, "sliding") != NULL) ? 1 : 0;
        } else {
            is_swa[l] = 1;
        }
    }

    int target_vocab = target_tok ? tripi_tok_vocab_size(target_tok)
                                  : (int)j_i64(tripi_json_get(tcfg, "vocab_size"), 151936);

    int hN = 0;
    int32_t *d2t = NULL;
    const int32_t *head_src_rows = NULL;
    const TriPiStTensor *t_d2t = tripi_st_find(sf, "d2t");
    if (t_d2t && t_d2t->dtype == TRIPI_ST_I64 && t_d2t->n_elems > 0) {
        hN = (int)t_d2t->n_elems;
        d2t = (int32_t *)dr_alloc64((size_t)hN * sizeof(int32_t));
        if (!d2t) {
            tripi_st_close(sf); tripi_json_free(cfg);
            dr_set_err(err, err_cap, "OOM allocating drafter d2t map");
            return -1;
        }
        const int64_t *off = (const int64_t *)t_d2t->ptr;
        for (int i = 0; i < hN; i++) d2t[i] = (int32_t)((int64_t)i + off[i]);
    } else {
        int eff_hv = (head_vocab > 0) ? head_vocab : (has_conv ? 65536 : 32768);
        d2t = build_hot_vocab_ids(target_tok, target_vocab, eff_hv, &hN);
        head_src_rows = d2t;
    }
    if (!d2t || hN <= 0) {
        free(d2t);
        tripi_st_close(sf); tripi_json_free(cfg);
        dr_set_err(err, err_cap, "failed building drafter vocab map");
        return -1;
    }
    if (dr_keep_add(&dr->keep, d2t) != 0) {
        tripi_st_close(sf); tripi_json_free(cfg);
        dr_set_err(err, err_cap, "OOM tracking drafter buffers");
        return -1;
    }

    /* Pack fc, norms, embed, head, optional markov/conf/selector, and layers */
    const char *fc_name = tripi_st_find(sf, "fc.weight") ? "fc.weight" : "dflash.fc.weight";
    const char *fc_arr[1] = { fc_name };
    int8_t *wq = NULL; uint16_t *ws = NULL; int rN = 0, rK = 0;
    if (dr_st_cat_q8(sf, fc_arr, 1, NULL, 0, &wq, &ws, &rN, &rK) != 0) {
        tripi_st_close(sf); tripi_json_free(cfg);
        dr_set_err(err, err_cap, "failed packing %s", fc_name);
        return -1;
    }
    uint8_t *fc_w = dr_pack_q8_mat(dr, wq, ws, rN, rK, body_fmt);
    free(wq); free(ws); dr_keep_add(&dr->keep, fc_w);

    const TriPiStTensor *t_en = tripi_st_find(sf, "hidden_norm.weight");
    const TriPiStTensor *t_on = tripi_st_find(sf, "norm.weight");
    float *enc_norm = t_en ? tripi_st_alloc_f32(t_en) : NULL;
    float *out_norm = t_on ? tripi_st_alloc_f32(t_on) : NULL;
    dr_keep_add(&dr->keep, enc_norm); dr_keep_add(&dr->keep, out_norm);

    int8_t *emb_wq = NULL; uint16_t *emb_ws = NULL;
    if (tripi_st_find(sf, "embed_tokens.weight")) {
        const char *en[1] = { "embed_tokens.weight" };
        if (dr_st_cat_q8(sf, en, 1, NULL, 0, &emb_wq, &emb_ws, NULL, NULL) != 0) { tripi_st_close(sf); tripi_json_free(cfg); return -1; }
    } else if (target_gguf) {
        const char *en[1] = { "token_embd.weight" };
        if (dr_gguf_cat_q8(target_gguf, en, 1, NULL, 0, &emb_wq, &emb_ws, NULL, NULL) != 0) { tripi_st_close(sf); tripi_json_free(cfg); return -1; }
    }
    dr_keep_add(&dr->keep, emb_wq); dr_keep_add(&dr->keep, emb_ws);

    uint8_t *head_w = NULL;
    if (tripi_st_find(sf, "lm_head.weight")) {
        const char *hn[1] = { "lm_head.weight" };
        if (dr_st_cat_q8(sf, hn, 1, head_src_rows, head_src_rows ? hN : 0, &wq, &ws, &rN, &rK) != 0) {
            tripi_st_close(sf); tripi_json_free(cfg); return -1;
        }
        head_w = dr_pack_q8_mat(dr, wq, ws, rN, rK, head_fmt);
        free(wq); free(ws);
    } else if (target_gguf) {
        const char *hn[1] = { tripi_gguf_find_tensor(target_gguf, "output.weight") ? "output.weight" : "token_embd.weight" };
        if (dr_gguf_cat_q8(target_gguf, hn, 1, head_src_rows, head_src_rows ? hN : 0, &wq, &ws, &rN, &rK) != 0) {
            tripi_st_close(sf); tripi_json_free(cfg); return -1;
        }
        head_w = dr_pack_q8_mat(dr, wq, ws, rN, rK, head_fmt);
        free(wq); free(ws);
    }
    dr_keep_add(&dr->keep, head_w);

    int8_t *mk1_wq = NULL, *mk2_wq = NULL;
    uint16_t *mk1_ws = NULL, *mk2_ws = NULL;
    if (has_markov) {
        const char *m1[1] = { "markov_head.markov_w1.weight" };
        const char *m2[1] = { "markov_head.markov_w2.weight" };
        if (dr_st_cat_q8(sf, m1, 1, NULL, 0, &mk1_wq, &mk1_ws, NULL, NULL) != 0 ||
            dr_st_cat_q8(sf, m2, 1, head_src_rows, head_src_rows ? hN : 0, &mk2_wq, &mk2_ws, NULL, NULL) != 0) {
            tripi_st_close(sf); tripi_json_free(cfg); return -1;
        }
        dr_keep_add(&dr->keep, mk1_wq); dr_keep_add(&dr->keep, mk1_ws);
        dr_keep_add(&dr->keep, mk2_wq); dr_keep_add(&dr->keep, mk2_ws);
    }

    float *conf_w = NULL;
    float conf_b = 0.0f;
    if (has_conf) {
        conf_w = tripi_st_alloc_f32(tripi_st_find(sf, "confidence_head.proj.weight"));
        dr_keep_add(&dr->keep, conf_w);
        const TriPiStTensor *t_cb = tripi_st_find(sf, "confidence_head.proj.bias");
        if (t_cb) {
            float *cb = tripi_st_alloc_f32(t_cb);
            if (cb) { conf_b = cb[0]; free(cb); }
        }
    }

    uint8_t *sel_hid_w = NULL;
    int8_t *sp_wq = NULL, *ss_wq = NULL;
    uint16_t *sp_ws = NULL, *ss_ws = NULL;
    if (has_conv && tripi_st_find(sf, "candidate_selector.hidden_projection.weight")) {
        const char *sh[1] = { "candidate_selector.hidden_projection.weight" };
        const char *sp[1] = { "candidate_selector.predecessor_codebook" };
        const char *ss[1] = { "candidate_selector.successor_codebook" };
        if (dr_st_cat_q8(sf, sh, 1, NULL, 0, &wq, &ws, &rN, &rK) == 0) {
            sel_hid_w = dr_pack_q8_mat(dr, wq, ws, rN, rK, 0);
            free(wq); free(ws); dr_keep_add(&dr->keep, sel_hid_w);
        }
        (void)dr_st_cat_q8(sf, sp, 1, NULL, 0, &sp_wq, &sp_ws, NULL, NULL);
        (void)dr_st_cat_q8(sf, ss, 1, NULL, 0, &ss_wq, &ss_ws, NULL, NULL);
        dr_keep_add(&dr->keep, sp_wq); dr_keep_add(&dr->keep, sp_ws);
        dr_keep_add(&dr->keep, ss_wq); dr_keep_add(&dr->keep, ss_ws);
    }

    TriPiDFlash2Layer cl[32];
    memset(cl, 0, sizeof(cl));
    for (int l = 0; l < nl; l++) {
        char n_an[96], n_fn[96], n_qn[96], n_kn[96], n_q[96], n_k[96], n_v[96], n_o[96], n_g[96], n_u[96], n_d[96];
        snprintf(n_an, sizeof(n_an), "layers.%d.input_layernorm.weight", l);
        snprintf(n_fn, sizeof(n_fn), "layers.%d.post_attention_layernorm.weight", l);
        snprintf(n_qn, sizeof(n_qn), "layers.%d.self_attn.q_norm.weight", l);
        snprintf(n_kn, sizeof(n_kn), "layers.%d.self_attn.k_norm.weight", l);
        snprintf(n_q,  sizeof(n_q),  "layers.%d.self_attn.q_proj.weight", l);
        snprintf(n_k,  sizeof(n_k),  "layers.%d.self_attn.k_proj.weight", l);
        snprintf(n_v,  sizeof(n_v),  "layers.%d.self_attn.v_proj.weight", l);
        snprintf(n_o,  sizeof(n_o),  "layers.%d.self_attn.o_proj.weight", l);
        snprintf(n_g,  sizeof(n_g),  "layers.%d.mlp.gate_proj.weight", l);
        snprintf(n_u,  sizeof(n_u),  "layers.%d.mlp.up_proj.weight", l);
        snprintf(n_d,  sizeof(n_d),  "layers.%d.mlp.down_proj.weight", l);

        float *an = tripi_st_alloc_f32(tripi_st_find(sf, n_an));
        float *fn = tripi_st_alloc_f32(tripi_st_find(sf, n_fn));
        float *qn = tripi_st_alloc_f32(tripi_st_find(sf, n_qn));
        float *kn = tripi_st_alloc_f32(tripi_st_find(sf, n_kn));
        dr_keep_add(&dr->keep, an); dr_keep_add(&dr->keep, fn);
        dr_keep_add(&dr->keep, qn); dr_keep_add(&dr->keep, kn);
        cl[l].attn_norm = an; cl[l].ffn_norm = fn; cl[l].q_norm = qn; cl[l].k_norm = kn;

        const char *qkv_n[3] = { n_q, n_k, n_v };
        const char *o_n[1]   = { n_o };
        const char *gu_n[2]  = { n_g, n_u };
        const char *dn_n[1]  = { n_d };
        if (dr_st_cat_q8(sf, qkv_n, 3, NULL, 0, &wq, &ws, &rN, &rK) != 0) { tripi_st_close(sf); tripi_json_free(cfg); return -1; }
        uint8_t *p_qkv = dr_pack_q8_mat(dr, wq, ws, rN, rK, body_fmt); free(wq); free(ws); dr_keep_add(&dr->keep, p_qkv);
        if (dr_st_cat_q8(sf, o_n, 1, NULL, 0, &wq, &ws, &rN, &rK) != 0) { tripi_st_close(sf); tripi_json_free(cfg); return -1; }
        uint8_t *p_o   = dr_pack_q8_mat(dr, wq, ws, rN, rK, body_fmt); free(wq); free(ws); dr_keep_add(&dr->keep, p_o);
        if (dr_st_cat_q8(sf, gu_n, 2, NULL, 0, &wq, &ws, &rN, &rK) != 0) { tripi_st_close(sf); tripi_json_free(cfg); return -1; }
        uint8_t *p_gu  = dr_pack_q8_mat(dr, wq, ws, rN, rK, body_fmt); free(wq); free(ws); dr_keep_add(&dr->keep, p_gu);
        if (dr_st_cat_q8(sf, dn_n, 1, NULL, 0, &wq, &ws, &rN, &rK) != 0) { tripi_st_close(sf); tripi_json_free(cfg); return -1; }
        uint8_t *p_dn  = dr_pack_q8_mat(dr, wq, ws, rN, rK, body_fmt); free(wq); free(ws); dr_keep_add(&dr->keep, p_dn);
        cl[l].qkv_w = p_qkv; cl[l].o_w = p_o; cl[l].gu_w = p_gu; cl[l].dn_w = p_dn;

        if (has_conv) {
            char n_acb[96], n_fcb[96], n_acw[96], n_fcw[96];
            snprintf(n_acb, sizeof(n_acb), "layers.%d.attention_conv.base_kernel", l);
            snprintf(n_fcb, sizeof(n_fcb), "layers.%d.mlp_conv.base_kernel", l);
            snprintf(n_acw, sizeof(n_acw), "layers.%d.attention_conv.kernel_projection.weight", l);
            snprintf(n_fcw, sizeof(n_fcw), "layers.%d.mlp_conv.kernel_projection.weight", l);
            float *acb = tripi_st_alloc_f32(tripi_st_find(sf, n_acb));
            float *fcb = tripi_st_alloc_f32(tripi_st_find(sf, n_fcb));
            dr_keep_add(&dr->keep, acb); dr_keep_add(&dr->keep, fcb);
            cl[l].attn_conv_base = acb; cl[l].ffn_conv_base = fcb;
            const char *ac_n[1] = { n_acw };
            const char *fc_n2[1] = { n_fcw };
            if (dr_st_cat_q8(sf, ac_n, 1, NULL, 0, &wq, &ws, &rN, &rK) == 0) {
                uint8_t *pa = dr_pack_q8_mat(dr, wq, ws, rN, rK, body_fmt); free(wq); free(ws); dr_keep_add(&dr->keep, pa);
                cl[l].attn_conv_w = pa;
            }
            if (dr_st_cat_q8(sf, fc_n2, 1, NULL, 0, &wq, &ws, &rN, &rK) == 0) {
                uint8_t *pf = dr_pack_q8_mat(dr, wq, ws, rN, rK, body_fmt); free(wq); free(ws); dr_keep_add(&dr->keep, pf);
                cl[l].ffn_conv_w = pf;
            }
        }
    }

    if (dr->keep.oom) {
        tripi_st_close(sf); tripi_json_free(cfg);
        dr_set_err(err, err_cap, "OOM tracking drafter buffers");
        return -1;
    }
    int rc = -1;
    if (has_conv) {
        rc = dr->dflash2_init_ex(
            nl, H, FF, NH, NKV, HD, B, conv_g, n_aux, swa_causal,
            rank, topk, W_swa, tmax, mask_id, eps, theta, 1.0f,
            body_fmt, head_fmt, hN, d2t, is_swa,
            fc_w, enc_norm, out_norm, head_w, sel_hid_w,
            emb_wq, emb_ws, sp_wq, sp_ws, ss_wq, ss_ws, cl);
    } else {
        rc = dr->dspark_init(
            nl, H, FF, NH, NKV, HD, B, n_aux, rank, W_swa, tmax, mask_id,
            swa_causal, sample_anchor, eps, theta, 1.0f,
            body_fmt, head_fmt, 0, hN, d2t, is_swa,
            fc_w, enc_norm, out_norm, head_w,
            emb_wq, emb_ws, mk1_wq, mk1_ws, NULL, mk2_wq, mk2_ws,
            conf_w, conf_b, cl);
    }
    tripi_st_close(sf);
    tripi_json_free(cfg);
    if (rc != 0) {
        dr_set_err(err, err_cap, "drafter cix init failed (rc=%d)", rc);
        return -1;
    }
    dr->info.head_N = hN;
    return 0;
}

TriPiDrafter *tripi_drafter_open(
    const char *drafter_path,
    const TriPiGguf *target_gguf,
    const TriPiTokenizer *target_tok,
    const char *spv_dir,
    int tmax,
    int body_fmt,
    int head_fmt,
    int head_vocab,
    char *err_buf,
    size_t err_cap
) {
    if (!drafter_path || !drafter_path[0]) { dr_set_err(err_buf, err_cap, "empty drafter path"); return NULL; }
    double t0 = now_sec_dr();
    TriPiDrafter *dr = (TriPiDrafter *)calloc(1, sizeof(TriPiDrafter));
    if (!dr) return NULL;
    if (dr_bind_cix(dr, spv_dir, err_buf, err_cap) != 0) { tripi_drafter_close(dr); return NULL; }

    struct stat sb;
    if (stat(drafter_path, &sb) != 0) {
        dr_set_err(err_buf, err_cap, "drafter path not found: %s", drafter_path);
        tripi_drafter_close(dr);
        return NULL;
    }

    int rc = -1;
    if (S_ISREG(sb.st_mode)) {
        rc = dr_init_from_gguf(dr, drafter_path, target_gguf, target_tok, tmax > 0 ? tmax : 4096,
                               body_fmt, head_fmt, head_vocab, err_buf, err_cap);
    } else if (S_ISDIR(sb.st_mode)) {
        rc = dr_init_from_safetensors(dr, drafter_path, target_gguf, target_tok, tmax > 0 ? tmax : 4096,
                                      body_fmt, head_fmt, head_vocab, err_buf, err_cap);
    } else {
        dr_set_err(err_buf, err_cap, "unsupported drafter path: %s", drafter_path);
    }
    if (rc != 0) { tripi_drafter_close(dr); return NULL; }

    if (dr->mm_size > 0) dr->info.pack_bytes = (uint64_t)dr->mm_size;
    else if (dr->pack_cache) dr->info.pack_bytes = tripi_pack_cache_bytes(dr->pack_cache);
    else if (S_ISREG(sb.st_mode)) dr->info.pack_bytes = (uint64_t)sb.st_size;
    else dr->info.pack_bytes = (uint64_t)dr->info.nl * ((uint64_t)dr->info.H * (uint64_t)dr->info.FF * 3ULL / 2ULL)
                             + (uint64_t)dr->info.head_N * (uint64_t)dr->info.H / 2ULL;

    dr->info.can_tree_verify = false; /* Explicitly gated behind backend branch-aware support */
    dr->info.load_s = now_sec_dr() - t0;
    return dr;
}

void tripi_drafter_close(TriPiDrafter *dr) {
    if (!dr) return;
    if (dr->mm_base && dr->mm_size > 0) munmap(dr->mm_base, dr->mm_size);
    tripi_pack_cache_close(dr->pack_cache);
    dr_keep_free(&dr->keep);
    if (dr->cix_dl) dlclose(dr->cix_dl);
    free(dr);
}

void tripi_drafter_info(const TriPiDrafter *dr, TriPiDrafterInfo *out) {
    if (dr && out) *out = dr->info;
}

void tripi_drafter_reset(TriPiDrafter *dr) {
    if (dr && dr->df_reset) dr->df_reset();
}

void tripi_drafter_set_ctx_len(TriPiDrafter *dr, int n) {
    if (dr && dr->df_set_ctx) dr->df_set_ctx(n);
}

int tripi_drafter_get_ctx_len(const TriPiDrafter *dr) {
    return (dr && dr->df_get_ctx) ? dr->df_get_ctx() : 0;
}

int tripi_drafter_max_draft(const TriPiDrafter *dr) {
    if (!dr || dr->info.B <= 0) return 0;
    int max_d = dr->info.B - (dr->info.sample_from_anchor ? 0 : 1);
    return (max_d > 0) ? max_d : 0;
}

int tripi_drafter_step_linear_timed(
    TriPiDrafter *dr,
    const float *aux_new,
    int n_new_aux,
    int ctx_pos0,
    int32_t anchor_tok,
    int anchor_pos,
    int n_draft,
    int do_draft,
    int32_t *out_toks,
    double *out_ctx_ms,
    double *out_body_ms,
    double *out_head_ms,
    double *out_sel_ms
) {
    if (!dr || !dr->df_step) return -1;
    int max_d = tripi_drafter_max_draft(dr);
    if (n_draft < 0) n_draft = 0;
    if (n_draft > max_d) n_draft = max_d;
    int32_t dummy[32];
    dr->df_step(aux_new, n_new_aux, ctx_pos0, anchor_tok, anchor_pos, n_draft, do_draft, 1,
                out_toks ? out_toks : dummy, dr->out_unary, dr->out_probs,
                out_ctx_ms, out_body_ms, out_head_ms, out_sel_ms);
    return n_draft;
}

int tripi_drafter_step_linear(
    TriPiDrafter *dr,
    const float *aux_new,
    int n_new_aux,
    int ctx_pos0,
    int32_t anchor_tok,
    int anchor_pos,
    int n_draft,
    int do_draft,
    int32_t *out_toks
) {
    int rc = tripi_drafter_step_linear_timed(dr, aux_new, n_new_aux, ctx_pos0, anchor_tok, anchor_pos,
                                             n_draft, do_draft, out_toks, NULL, NULL, NULL, NULL);
    return (rc < 0) ? -1 : 0;
}

const float *tripi_drafter_last_probs(const TriPiDrafter *dr) {
    return dr ? dr->out_probs : NULL;
}

/* ============================================================================
 * Pure-C SoloSpec LoRA Adapter (BF16 + Exact HF-to-GGUF GDN V-Head Permutation)
 * ============================================================================ */
struct TriPiSoloSpecAdapter {
    int            nl;
    int            rank;
    int            H;
    int            wo_k;
    float          scale;
    uint16_t     **lora_a;
    uint16_t     **lora_b;
    const uint8_t **a_ptrs;
    const uint8_t **b_ptrs;
};

static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

TriPiSoloSpecAdapter *tripi_solospec_open(
    const char *adapter_dir,
    int nl,
    int H,
    int wo_k,
    int gdn_nk,
    int gdn_nv,
    int gdn_dv,
    char *err_buf,
    size_t err_cap
) {
    if (!adapter_dir || !adapter_dir[0] || nl <= 0 || H <= 0 || wo_k <= 0) {
        dr_set_err(err_buf, err_cap, "invalid solospec arguments");
        return NULL;
    }
    char cfg_p[1024], w_p[1024];
    snprintf(cfg_p, sizeof(cfg_p), "%s/adapter_config.json", adapter_dir);
    snprintf(w_p,   sizeof(w_p),   "%s/adapter_model.safetensors", adapter_dir);

    size_t clen = 0;
    char *ctxt = dr_read_file(cfg_p, &clen);
    if (!ctxt) { dr_set_err(err_buf, err_cap, "missing %s", cfg_p); return NULL; }
    TriPiJson *jcfg = tripi_json_parse(ctxt, clen);
    free(ctxt);
    if (!jcfg) { dr_set_err(err_buf, err_cap, "malformed adapter_config.json"); return NULL; }

    int rank = (int)j_i64(tripi_json_get(jcfg, "r"), 0);
    float alpha = (float)j_f64(tripi_json_get(jcfg, "lora_alpha"), (double)rank);
    tripi_json_free(jcfg);
    if (rank <= 0 || rank > 256) {
        dr_set_err(err_buf, err_cap, "invalid solospec rank=%d", rank);
        return NULL;
    }

    TriPiSafetensors *sf = tripi_st_open(w_p, err_buf, err_cap);
    if (!sf) return NULL;

    bool gdn_perm = (gdn_nk > 0 && gdn_nv > gdn_nk && (gdn_nv % gdn_nk) == 0 &&
                     gdn_dv > 0 && gdn_nv * gdn_dv == wo_k);

    TriPiSoloSpecAdapter *ss = (TriPiSoloSpecAdapter *)calloc(1, sizeof(TriPiSoloSpecAdapter));
    ss->nl     = nl;
    ss->rank   = rank;
    ss->H      = H;
    ss->wo_k   = wo_k;
    ss->scale  = alpha / (float)rank;
    ss->lora_a = (uint16_t **)calloc((size_t)nl, sizeof(uint16_t *));
    ss->lora_b = (uint16_t **)calloc((size_t)nl, sizeof(uint16_t *));
    ss->a_ptrs = (const uint8_t **)calloc((size_t)nl, sizeof(const uint8_t *));
    ss->b_ptrs = (const uint8_t **)calloc((size_t)nl, sizeof(const uint8_t *));

    for (int l = 0; l < nl; l++) {
        char pa_g[160], pb_g[160], pa_a[160], pb_a[160];
        snprintf(pa_g, sizeof(pa_g), "base_model.model.model.layers.%d.linear_attn.out_proj.lora_A.weight", l);
        snprintf(pb_g, sizeof(pb_g), "base_model.model.model.layers.%d.linear_attn.out_proj.lora_B.weight", l);
        snprintf(pa_a, sizeof(pa_a), "base_model.model.model.layers.%d.self_attn.o_proj.lora_A.weight", l);
        snprintf(pb_a, sizeof(pb_a), "base_model.model.model.layers.%d.self_attn.o_proj.lora_B.weight", l);

        const TriPiStTensor *ta = tripi_st_find(sf, pa_g);
        const TriPiStTensor *tb = tripi_st_find(sf, pb_g);
        bool is_gdn = (ta && tb);
        if (!is_gdn) {
            ta = tripi_st_find(sf, pa_a);
            tb = tripi_st_find(sf, pb_a);
        }
        if (!ta || !tb || ta->ndims != 2 || tb->ndims != 2 ||
            (int)ta->dims[0] != rank || (int)ta->dims[1] != wo_k ||
            (int)tb->dims[0] != H    || (int)tb->dims[1] != rank) {
            dr_set_err(err_buf, err_cap, "layer %d SoloSpec LoRA tensor missing or shape mismatch", l);
            tripi_st_close(sf);
            tripi_solospec_close(ss);
            return NULL;
        }
        float *fa = tripi_st_alloc_f32(ta);
        float *fb = tripi_st_alloc_f32(tb);
        uint16_t *ba = (uint16_t *)dr_alloc64((size_t)rank * (size_t)wo_k * sizeof(uint16_t));
        uint16_t *bb = (uint16_t *)dr_alloc64((size_t)H    * (size_t)rank * sizeof(uint16_t));
        if (!fa || !fb || !ba || !bb) {
            free(fa); free(fb); free(ba); free(bb);
            tripi_st_close(sf); tripi_solospec_close(ss);
            return NULL;
        }
        if (is_gdn && gdn_perm) {
            /* HF [rank, NK, rep, DV] -> GGUF tiled [rank, rep, NK, DV] */
            int rep = gdn_nv / gdn_nk;
            for (int r = 0; r < rank; r++) {
                for (int rp_i = 0; rp_i < rep; rp_i++) {
                    for (int nk_i = 0; nk_i < gdn_nk; nk_i++) {
                        size_t src_off = (((size_t)r * gdn_nk + nk_i) * rep + rp_i) * gdn_dv;
                        size_t dst_off = (((size_t)r * rep + rp_i) * gdn_nk + nk_i) * gdn_dv;
                        for (int d = 0; d < gdn_dv; d++) ba[dst_off + d] = f32_to_bf16_rne(fa[src_off + d]);
                    }
                }
            }
        } else {
            for (size_t i = 0; i < (size_t)rank * (size_t)wo_k; i++) ba[i] = f32_to_bf16_rne(fa[i]);
        }
        for (size_t i = 0; i < (size_t)H * (size_t)rank; i++) bb[i] = f32_to_bf16_rne(fb[i]);
        free(fa);
        free(fb);
        ss->lora_a[l] = ba;
        ss->lora_b[l] = bb;
        ss->a_ptrs[l] = (const uint8_t *)ba;
        ss->b_ptrs[l] = (const uint8_t *)bb;
    }

    tripi_st_close(sf);
    return ss;
}

int tripi_solospec_attach(const TriPiSoloSpecAdapter *ss) {
    /* Legacy TLS attach retired; callers bind explicitly via tripi_v4_moe_set_solospec_lora(). */
    (void)ss;
    return -1;
}

void tripi_solospec_detach(void) {
    /* Legacy TLS detach retired; callers unbind explicitly via tripi_v4_moe_set_solospec_lora(). */
}

void tripi_solospec_close(TriPiSoloSpecAdapter *ss) {
    if (!ss) return;
    for (int l = 0; l < ss->nl; l++) {
        free(ss->lora_a[l]);
        free(ss->lora_b[l]);
    }
    free(ss->lora_a);
    free(ss->lora_b);
    free(ss->a_ptrs);
    free(ss->b_ptrs);
    free(ss);
}

int tripi_solospec_rank(const TriPiSoloSpecAdapter *ss) {
    return ss ? ss->rank : 0;
}

float tripi_solospec_scale(const TriPiSoloSpecAdapter *ss) {
    return ss ? ss->scale : 0.0f;
}

/* ============================================================================
 * Pure-C ZAYA1.5 Single-Forward Diffusion Draft + Markov Heads
 * Loads draft-heads.safetensors, slices to target_vocab (262,147), packs
 * diffusion_output_layer to Q4_g128 (or Q8_i8mm4), quantizes w1 [V, rank]
 * and transposed w2^T [hN, rank] to Q8_0 directly from mmap.
 * ============================================================================ */
struct TriPiZayaHeads {
    TriPiZayaHeadsInfo        info;
    void                     *cix_dl;
    fn_cix_init_pool          init_pool;
    fn_cix_pack_i8mm4         pack_i8mm4;
    fn_cix_pack_q4_g128_gsq   pack_q4_gsq;
    fn_cix_zaya_init          zaya_init;
    fn_cix_zaya_step          zaya_step;
    fn_cix_zaya_free          zaya_free;
    DrKeep                    keep;
};

static inline float dr_st_elem_f32(const TriPiStTensor *t, size_t idx) {
    if (t->dtype == TRIPI_ST_BF16) {
        uint16_t b;
        memcpy(&b, t->ptr + idx * 2u, 2u);
        uint32_t u = (uint32_t)b << 16;
        float f;
        memcpy(&f, &u, 4u);
        return f;
    } else if (t->dtype == TRIPI_ST_F16) {
        uint16_t h;
        memcpy(&h, t->ptr + idx * 2u, 2u);
        uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
        uint32_t exp  = (h >> 10) & 0x1Fu;
        uint32_t mant = h & 0x03FFu;
        uint32_t u;
        if (exp == 0) {
            if (mant == 0) u = sign;
            else {
                exp = 1;
                while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
                mant &= 0x03FFu;
                u = sign | ((exp + 112u) << 23) | (mant << 13);
            }
        } else if (exp == 31u) {
            u = sign | 0x7F800000u | (mant << 13);
        } else {
            u = sign | ((exp + 112u) << 23) | (mant << 13);
        }
        float f;
        memcpy(&f, &u, 4u);
        return f;
    } else if (t->dtype == TRIPI_ST_F32) {
        float f;
        memcpy(&f, t->ptr + idx * 4u, 4u);
        return f;
    }
    return 0.0f;
}

static inline uint16_t dr_f32_to_fp16(float f) {
#if defined(__aarch64__)
    __fp16 h = (__fp16)f;
    uint16_t u;
    memcpy(&u, &h, 2u);
    return u;
#else
    uint32_t x;
    memcpy(&x, &f, 4u);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
#endif
}

static void dr_quant_f32_row_q8(const float *row, int K, int8_t *dst_q, uint16_t *dst_s) {
    int nb = K / 32;
    for (int b = 0; b < nb; b++) {
        const float *p = row + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float a = fabsf(p[j]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        dst_s[b] = dr_f32_to_fp16(d);
        int8_t *q = dst_q + b * 32;
        for (int j = 0; j < 32; j++) {
            int v = (int)lrintf(p[j] * inv);
            if (v > 127) v = 127;
            else if (v < -127) v = -127;
            q[j] = (int8_t)v;
        }
    }
}

static int dr_st_quant_selected_rows_q8(const TriPiStTensor *t, const int32_t *row_ids, int n_rows,
                                        int8_t **out_wq, uint16_t **out_ws) {
    if (!t || t->ndims != 2) return -1;
    int src_N = (int)t->dims[0];
    int K     = (int)t->dims[1];
    if (n_rows <= 0 || K <= 0 || (K & 31) != 0) return -1;
    int nb = K / 32;
    int8_t   *wq = (int8_t *)dr_alloc64((size_t)n_rows * (size_t)K);
    uint16_t *ws = (uint16_t *)dr_alloc64((size_t)n_rows * (size_t)nb * sizeof(uint16_t));
    float *tmp   = (float *)malloc((size_t)K * sizeof(float));
    if (!wq || !ws || !tmp) { free(wq); free(ws); free(tmp); return -1; }
    for (int r = 0; r < n_rows; r++) {
        int sr = row_ids ? row_ids[r] : r;
        if (sr < 0 || sr >= src_N) { free(wq); free(ws); free(tmp); return -1; }
        size_t base = (size_t)sr * (size_t)K;
        for (int k = 0; k < K; k++) tmp[k] = dr_st_elem_f32(t, base + (size_t)k);
        dr_quant_f32_row_q8(tmp, K, wq + (size_t)r * K, ws + (size_t)r * nb);
    }
    free(tmp);
    *out_wq = wq;
    *out_ws = ws;
    return 0;
}

static int dr_st_quant_transposed_cols_q8(const TriPiStTensor *t, const int32_t *col_ids, int n_cols,
                                          int8_t **out_wq, uint16_t **out_ws) {
    if (!t || t->ndims != 2) return -1;
    int rank   = (int)t->dims[0];
    int src_V  = (int)t->dims[1];
    if (n_cols <= 0 || rank <= 0 || (rank & 31) != 0) return -1;
    int nb = rank / 32;
    int8_t   *wq = (int8_t *)dr_alloc64((size_t)n_cols * (size_t)rank);
    uint16_t *ws = (uint16_t *)dr_alloc64((size_t)n_cols * (size_t)nb * sizeof(uint16_t));
    /* Tile 64 columns at once for cache-friendly transpose from [rank, src_V] */
    enum { TILE = 64 };
    float *tile = (float *)malloc((size_t)TILE * (size_t)rank * sizeof(float));
    if (!wq || !ws || !tile) { free(wq); free(ws); free(tile); return -1; }
    for (int c0 = 0; c0 < n_cols; c0 += TILE) {
        int cn = (n_cols - c0 < TILE) ? (n_cols - c0) : TILE;
        for (int k = 0; k < rank; k++) {
            size_t row_off = (size_t)k * (size_t)src_V;
            for (int j = 0; j < cn; j++) {
                int sc = col_ids ? col_ids[c0 + j] : (c0 + j);
                if (sc < 0 || sc >= src_V) { free(wq); free(ws); free(tile); return -1; }
                tile[(size_t)j * rank + k] = dr_st_elem_f32(t, row_off + (size_t)sc);
            }
        }
        for (int j = 0; j < cn; j++) {
            dr_quant_f32_row_q8(tile + (size_t)j * rank, rank,
                                wq + (size_t)(c0 + j) * rank,
                                ws + (size_t)(c0 + j) * nb);
        }
    }
    free(tile);
    *out_wq = wq;
    *out_ws = ws;
    return 0;
}

TriPiZayaHeads *tripi_zaya_heads_open(
    const char *safetensors_path,
    const TriPiTokenizer *target_tok,
    int target_vocab,
    int H,
    int head_fmt,
    int head_vocab,
    char *err_buf,
    size_t err_cap
) {
    if (!safetensors_path || !safetensors_path[0] || target_vocab <= 0 || H <= 0) {
        dr_set_err(err_buf, err_cap, "invalid zaya heads arguments");
        return NULL;
    }
    double t0 = now_sec_dr();
    TriPiZayaHeads *zh = (TriPiZayaHeads *)calloc(1, sizeof(TriPiZayaHeads));
    if (!zh) return NULL;

    TriPiCixOps cix;
    if (tripi_bind_cix_ops(NULL, &cix, err_buf, err_cap) != 0) {
        free(zh);
        return NULL;
    }
    zh->cix_dl      = cix.dl;
    zh->init_pool   = cix.init_pool;
    zh->pack_i8mm4  = cix.pack_i8mm4;
    zh->pack_q4_gsq = cix.pack_q4_g128_gsq_from_q8;
    zh->zaya_init   = cix.zaya_draft_init;
    zh->zaya_step   = cix.zaya_draft_step;
    zh->zaya_free   = cix.zaya_draft_free;
    if (!zh->init_pool || !zh->pack_i8mm4 || !zh->pack_q4_gsq || !zh->zaya_init || !zh->zaya_step) {
        dr_set_err(err_buf, err_cap, "libtripi_cix.so missing tripi_zaya_draft_* symbols");
        tripi_zaya_heads_close(zh);
        return NULL;
    }
    int cix_cpus[7] = { 9, 10, 11, 5, 6, 7, 8 };
    if (tripi_cpu_topo()->valid) memcpy(cix_cpus, tripi_cpu_topo()->workers, sizeof(cix_cpus));
    zh->init_pool(7, cix_cpus);

    TriPiSafetensors *sf = tripi_st_open(safetensors_path, err_buf, err_cap);
    if (!sf) { tripi_zaya_heads_close(zh); return NULL; }

    const TriPiStTensor *t_head = tripi_st_find(sf, "diffusion_output_layer.weight");
    const TriPiStTensor *t_w1   = tripi_st_find(sf, "diffusion_markov_head.w1");
    const TriPiStTensor *t_w2   = tripi_st_find(sf, "diffusion_markov_head.w2");
    if (!t_head || t_head->ndims != 2 || (int)t_head->dims[1] != H || (int)t_head->dims[0] < target_vocab) {
        dr_set_err(err_buf, err_cap, "draft-heads.safetensors missing or invalid diffusion_output_layer.weight");
        tripi_st_close(sf);
        tripi_zaya_heads_close(zh);
        return NULL;
    }
    int rank = 0;
    bool has_mk = (t_w1 && t_w2 && t_w1->ndims == 2 && t_w2->ndims == 2 &&
                   (int)t_w1->dims[0] >= target_vocab && (int)t_w2->dims[1] >= target_vocab &&
                   t_w1->dims[1] == t_w2->dims[0]);
    if (has_mk) rank = (int)t_w1->dims[1];

    int eff_hv = (head_vocab > 0) ? head_vocab : 65536;
    const char *full_env = getenv("TRIPI_ZAYA_FULL_HEAD");
    if (full_env && atoi(full_env) > 0) eff_hv = target_vocab;
    int hN = 0;
    int32_t *hids = build_hot_vocab_ids(target_tok, target_vocab, eff_hv, &hN);
    if (!hids || hN <= 0) {
        tripi_st_close(sf);
        tripi_zaya_heads_close(zh);
        dr_set_err(err_buf, err_cap, "failed building zaya hot vocab");
        return NULL;
    }
    if (dr_keep_add(&zh->keep, hids) != 0) {
        tripi_st_close(sf);
        tripi_zaya_heads_close(zh);
        dr_set_err(err_buf, err_cap, "OOM tracking zaya hot vocab");
        return NULL;
    }

    int fmt = (head_fmt == 0) ? 0 : 1;
    int8_t *hwq = NULL; uint16_t *hws = NULL;
    if (dr_st_quant_selected_rows_q8(t_head, hids, hN, &hwq, &hws) != 0) {
        tripi_st_close(sf);
        tripi_zaya_heads_close(zh);
        dr_set_err(err_buf, err_cap, "failed quantizing zaya diffusion_output_layer");
        return NULL;
    }
    size_t h_bytes = dr_packed_bytes(hN, H, fmt);
    uint8_t *head_w = (uint8_t *)dr_alloc64(h_bytes);
    if (!head_w) { free(hwq); free(hws); tripi_st_close(sf); tripi_zaya_heads_close(zh); return NULL; }
    if (fmt == 1) zh->pack_q4_gsq(hwq, hws, hN, H, head_w);
    else          zh->pack_i8mm4(hwq, hws, hN, H, head_w);
    free(hwq); free(hws);

    int8_t *mk1_wq = NULL, *mk2_wq = NULL;
    uint16_t *mk1_ws = NULL, *mk2_ws = NULL;
    if (has_mk) {
        if (dr_st_quant_selected_rows_q8(t_w1, NULL, target_vocab, &mk1_wq, &mk1_ws) != 0 ||
            dr_st_quant_transposed_cols_q8(t_w2, hids, hN, &mk2_wq, &mk2_ws) != 0) {
            free(head_w); free(mk1_wq); free(mk1_ws); free(mk2_wq); free(mk2_ws);
            tripi_st_close(sf);
            tripi_zaya_heads_close(zh);
            dr_set_err(err_buf, err_cap, "failed quantizing zaya markov w1/w2");
            return NULL;
        }
        dr_keep_add(&zh->keep, mk1_wq); dr_keep_add(&zh->keep, mk1_ws);
        dr_keep_add(&zh->keep, mk2_wq); dr_keep_add(&zh->keep, mk2_ws);
        if (zh->keep.oom) {
            free(head_w);
            tripi_st_close(sf);
            tripi_zaya_heads_close(zh);
            dr_set_err(err_buf, err_cap, "OOM tracking zaya markov buffers");
            return NULL;
        }
    }
    tripi_st_close(sf);

    int rc = zh->zaya_init(H, rank, target_vocab, fmt, hN, hids, head_w, mk1_wq, mk1_ws, mk2_wq, mk2_ws);
    free(head_w); /* tripi_zaya_draft_init copies head_w internally */
    if (rc != 0) {
        dr_set_err(err_buf, err_cap, "tripi_zaya_draft_init failed (%d)", rc);
        tripi_zaya_heads_close(zh);
        return NULL;
    }

    zh->info.H        = H;
    zh->info.rank     = rank;
    zh->info.vocab    = target_vocab;
    zh->info.head_N   = hN;
    zh->info.head_fmt = fmt;
    zh->info.pack_bytes = (uint64_t)h_bytes + (has_mk ? (uint64_t)(target_vocab + hN) * (uint64_t)rank : 0ULL);
    zh->info.load_s   = now_sec_dr() - t0;
    return zh;
}

void tripi_zaya_heads_info(const TriPiZayaHeads *zh, TriPiZayaHeadsInfo *out) {
    if (zh && out) *out = zh->info;
}

void tripi_zaya_heads_draft(
    TriPiZayaHeads *zh,
    const float *h_canvas,
    int n_draft,
    int32_t prev_tok,
    float temp,
    float draft_temp_scale,
    uint64_t *rng_state,
    int32_t *out_toks,
    float *out_q_probs,
    double *out_head_ms,
    double *out_mk_ms
) {
    if (!zh || !zh->zaya_step) return;
    zh->zaya_step(h_canvas, n_draft, prev_tok, temp, draft_temp_scale, rng_state,
                  out_toks, out_q_probs, out_head_ms, out_mk_ms);
}

void tripi_zaya_heads_close(TriPiZayaHeads *zh) {
    if (!zh) return;
    if (zh->zaya_free) zh->zaya_free();
    dr_keep_free(&zh->keep);
    if (zh->cix_dl) dlclose(zh->cix_dl);
    free(zh);
}
