/*
 * tripi_recall_plan.c - Pure-C Cortex-A520 MongrelDB v0.71.0 Recall Manager,
 *                       UTF-8 Coordinate Stitcher, Corpus-IDF Distillation,
 *                       HNSW Embeddings, and ToolOutputArchive.
 */
#define _GNU_SOURCE

#include "tripi_backend_bind.h"
#include "tripi_recall_plan.h"
#include "tripi_paths.h"

#include <ctype.h>
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "tripi_gguf.h"
#include "tripi_hash.h"
#include "tripi_v4.h"
#include "tripi_v4_families.h"

/* MongrelDB v0.71.0 C ABI subset */
#define MDB_OK                   0
#define MDB_COL_NULLABLE         1u
#define MDB_COL_PRIMARY_KEY      2u
#define MDB_TYPE_INT64           4
#define MDB_TYPE_BYTES          19
#define MDB_TYPE_EMBEDDING      20
#define MDB_INDEX_FM             1
#define MDB_INDEX_ANN            2
#define MDB_INDEX_LEARNED_RANGE  3
#define MDB_INDEX_SPARSE         5
#define MDB_INDEX_BM25           6

typedef struct {
    size_t      struct_size;
    uint32_t    version;
    const char *predicate;
    size_t      ann_m;
    size_t      ann_ef_construction;
    size_t      ann_ef_search;
    int32_t     ann_quantization;
    size_t      minhash_permutations;
    size_t      minhash_bands;
    size_t      learned_range_epsilon;
    int32_t     ann_algorithm;
    size_t      diskann_r;
    size_t      diskann_l;
    size_t      diskann_beam_width;
    uint32_t    diskann_alpha;
    size_t      ivf_nlist;
    size_t      ivf_nprobe;
    uint16_t    pq_num_subvectors;
    uint8_t     pq_bits;
    size_t      pq_training_samples;
    uint64_t    pq_seed;
    size_t      pq_rerank_factor;
    uint8_t     bm25_has_k1;
    float       bm25_k1;
    uint8_t     bm25_has_b;
    float       bm25_b;
    uint8_t     bm25_has_lowercase;
    uint8_t     bm25_lowercase;
    uint8_t     bm25_has_stopwords;
    uint8_t     bm25_stopwords;
    uint8_t     bm25_has_stemming;
    uint8_t     bm25_stemming;
} mdb_index_options_v3;

typedef struct {
    const char *const *items;
    size_t len;
} mdb_string_array;

typedef struct {
    uint16_t         id;
    const char      *name;
    int32_t          ty;
    uint32_t         flags;
    uint32_t         embedding_dim;
    uint8_t          decimal_precision;
    int8_t           decimal_scale;
    mdb_string_array enum_variants;
} mdb_column_def;

typedef struct {
    const char *name;
    uint16_t    column_id;
    int32_t     kind;
} mdb_index_def;

/* Exact tripi_recall_result_t from csrc/tripi_recall.c */
typedef struct {
    size_t    count;
    int64_t  *chunk_ids;
    int64_t  *pos_starts;
    int64_t  *pos_ends;
    uint8_t  *text_buf;
    uint64_t *text_offs;
    uint64_t *text_lens;
    uint32_t *tok_buf;
    uint64_t *tok_offs;
    uint64_t *tok_lens;
    size_t    text_total_bytes;
    size_t    tok_total_elems;
} tripi_recall_raw_result_t;

typedef void *(*fn_mdb_create_t)(const char *);
typedef void *(*fn_mdb_open_t)(const char *);
typedef int32_t (*fn_mdb_db_close_t)(void *);
typedef void  (*fn_mdb_db_free_t)(void *);
typedef int32_t (*fn_mdb_set_hist_t)(void *, uint64_t);
typedef void *(*fn_mdb_schema_begin_t)(void);
typedef int32_t (*fn_mdb_schema_add_col_t)(void *, const mdb_column_def *);
typedef int32_t (*fn_mdb_schema_add_idx_t)(void *, const mdb_index_def *);
typedef int32_t (*fn_mdb_schema_add_idx_v4_t)(void *, const mdb_index_def *, const mdb_index_options_v3 *);
typedef void *(*fn_mdb_schema_build_t)(void *);
typedef void  (*fn_mdb_schema_builder_free_t)(void *);
typedef int32_t (*fn_mdb_create_table_t)(void *, const char *, void *, uint64_t *);
typedef void *(*fn_mdb_db_table_t)(void *, const char *);
typedef void  (*fn_mdb_table_free_t)(void *);
typedef int32_t (*fn_mdb_table_flush_t)(void *);
typedef int32_t (*fn_mdb_table_count_t)(void *, uint64_t *);
typedef char *(*fn_mdb_build_info_t)(void);
typedef void  (*fn_mdb_free_string_t)(char *);

typedef void *(*fn_tr_init_t)(const char *);
typedef void  (*fn_tr_free_t)(void *);
typedef int32_t (*fn_tr_bulk_load_t)(
    void *, void *, int64_t, size_t,
    const int64_t *, const int64_t *,
    const uint8_t *, size_t, const uint64_t *, const uint64_t *,
    const uint32_t *, size_t, const uint64_t *, const uint64_t *,
    const float *, size_t, size_t, int);
typedef tripi_recall_raw_result_t *(*fn_tr_query_ex_t)(
    void *, void *, int, int,
    const uint8_t *, size_t, const uint8_t *, size_t,
    const float *, size_t, size_t, int64_t,
    double, double, uint32_t, int, int);
typedef int32_t (*fn_tr_ctx_has_bm25_t)(const void *);
typedef int32_t (*fn_tr_bulk_load_v2_t)(
    void *, void *, int64_t, size_t,
    const int64_t *, const int64_t *,
    const uint8_t *, size_t, const uint64_t *, const uint64_t *,
    const uint32_t *, size_t, const uint64_t *, const uint64_t *,
    const float *, size_t, size_t, int, int);
typedef tripi_recall_raw_result_t *(*fn_tr_query_v2_t)(
    void *, void *, int, int,
    const uint8_t *, size_t, const uint8_t *, size_t,
    const float *, size_t, size_t, int64_t,
    double, double, double, uint32_t, int, int);
typedef void (*fn_tr_res_free_t)(tripi_recall_raw_result_t *);
typedef size_t  (*fn_tr_export_df_t)(void *, uint64_t *, uint32_t *, uint32_t *, size_t);
typedef int32_t (*fn_tr_import_df_t)(void *, uint64_t, const uint32_t *, const uint32_t *, size_t);
typedef void *(*fn_tr_stats_create_t)(void);
typedef void *(*fn_tr_stats_create_scoped_t)(const char *);
typedef void  (*fn_tr_stats_reset_t)(void *);
typedef void  (*fn_tr_stats_free_t)(void *);
typedef int32_t (*fn_tr_stats_ingest_t)(void *, const uint8_t *, size_t, int);
typedef int32_t (*fn_tr_stats_import_t)(void *, const uint8_t *, size_t,
                                        const uint64_t *, const uint64_t *, const uint64_t *, size_t);
typedef uint64_t (*fn_tr_stats_term_count_t)(const void *, const uint8_t *, size_t);
typedef void  (*fn_tr_stats_summary_t)(const void *, uint64_t *, uint64_t *);
typedef void  (*fn_tr_stats_res_free_t)(TriPiRecallTermResult *);
typedef TriPiRecallTermResult *(*fn_tr_stats_top_terms_t)(const void *, size_t, int, int, size_t);

/* Per-chunk source coordinate record (indexed by chunk_id) */
typedef struct {
    int64_t chunk_id;
    char    doc_id[128];
    int64_t src_byte_start;
    int64_t src_byte_end;
    int64_t src_char_start;
    int64_t src_char_end;
    int32_t src_line_start;
    int32_t src_line_end;
    uint8_t deleted;
} ChunkMeta;

/* Per-file manifest entry for incremental re-indexing */
typedef struct {
    char    doc_id[128];
    int64_t mtime_sec;
    int64_t mtime_nsec;
    int64_t file_size;
    char    sha256_hex[TRIPI_SHA256_HEX];
    bool    has_mtime_nsec;
} FileManifestEntry;

/* Open-addressed Corpus Document-Frequency table for real-time IDF distillation */
#define DF_BUCKETS_INIT 4096u
#define DF_BUCKETS_MAX  131072u
#define DF_PROBE_MAX    32u
typedef struct {
    uint64_t hash;
    uint32_t df;
    uint32_t last_doc_seq;
} DfSlot;

typedef struct ScopePartition {
    TriPiRecallScope   scope;
    char               scope_key[TRIPI_RECALL_SCOPE_KEY_LEN];
    uint64_t           epoch;
    char               part_dir[1280];
    TriPiRecallStore  *store;
    atomic_int         refcount;
    bool               deleted;
    bool               active_in_reg;
} ScopePartition;

struct TriPiRecallStore {
    void *dl_mdb;
    void *dl_tr;
    void *db;
    void *tbl;
    void *tr_ctx;
    char    db_dir[1024];
    char    lib_dir[1024];
    char    mdb_lib_path[1280];
    char    embed_gguf_path[1024];
    int64_t  next_cid;
    int64_t  next_pos;
    uint64_t mutation_gen;
    int      embed_dim;
    bool    meta_dirty;
    bool    table_dirty;
    bool    is_partition;
    bool    emb_borrowed;
    bool    dl_mdb_is_self;
    TriPiRecallScope bound_scope;
    char    bound_scope_key[TRIPI_RECALL_SCOPE_KEY_LEN];

    /* Optional local GGUF embedding model for dense HNSW vectors */
    TriPiGguf             *emb_gguf;
    TriPiTokenizer        *emb_tok;
    const TriPiGgufTensor *emb_tensor;
    int                    emb_H;

    /* Source coordinate table + Corpus-IDF table + incremental manifest */
    ChunkMeta         *metas;
    size_t             n_metas;
    size_t             cap_metas;
    size_t             n_tombstones;
    FileManifestEntry *manifest;
    size_t             n_manifest;
    size_t             cap_manifest;
    DfSlot            *df_tab;
    uint32_t           df_cap;
    uint32_t           df_used;
    uint32_t           df_total_chunks;
    uint32_t           df_doc_seq;

    pthread_rwlock_t lock;

    /* R2: Bounded isolated private scope partition registry (root store only) */
    pthread_mutex_t   scope_mu;
    bool              scope_mu_init;
    ScopePartition  **scopes;
    size_t            n_scopes;
    size_t            cap_scopes;
    uint64_t          next_scope_epoch;
    bool              scopes_dirty;

    fn_mdb_db_close_t    mdb_db_close;
    fn_mdb_db_free_t     mdb_db_free;
    fn_mdb_table_free_t  mdb_table_free;
    fn_mdb_table_flush_t mdb_table_flush;
    fn_mdb_table_count_t mdb_table_count;
    fn_mdb_build_info_t  mdb_build_info;
    fn_mdb_free_string_t mdb_free_string;

    fn_tr_free_t          tr_free;
    fn_tr_bulk_load_t     tr_bulk_load;
    fn_tr_bulk_load_v2_t  tr_bulk_load_v2;
    fn_tr_query_ex_t      tr_query_ex;
    fn_tr_query_v2_t      tr_query_v2;
    fn_tr_ctx_has_bm25_t  tr_ctx_has_bm25;
    fn_tr_res_free_t      tr_res_free;
    fn_tr_export_df_t     tr_export_df;
    fn_tr_import_df_t     tr_import_df;

    /* Opt-in MongrelDB 0.71.0 in-engine BM25 fusion (default OFF). */
    bool                  has_bm25_index;
    bool                  bm25_enabled;
    double                bm25_weight;

    /* Opt-in programmatic lexical corpus counter (tripi_stats_* in libtripi_recall.so; default OFF) */
    bool                       corpus_stats_enabled;
    bool                       corpus_stats_dirty;
    void                      *corpus_stats;
    fn_tr_stats_create_t       stats_create;
    fn_tr_stats_create_scoped_t stats_create_scoped;
    fn_tr_stats_reset_t        stats_reset;
    fn_tr_stats_free_t         stats_free;
    fn_tr_stats_ingest_t       stats_ingest_utf8;
    fn_tr_stats_import_t       stats_import_counts;
    fn_tr_stats_term_count_t   stats_term_count;
    fn_tr_stats_summary_t      stats_summary;
    fn_tr_stats_res_free_t     stats_result_free;
    fn_tr_stats_top_terms_t    stats_top_terms;
};

/* ============================================================================
 * 1. Exact UTF-8 Byte <-> Char <-> Boundary Coordinate Conversion
 * ============================================================================ */
size_t tripi_utf8_byte_to_char(const char *s, size_t byte_len, size_t byte_off) {
    if (!s) return 0;
    if (byte_off > byte_len) byte_off = byte_len;
    size_t chars = 0;
    for (size_t i = 0; i < byte_off; i++) {
        if (((unsigned char)s[i] & 0xC0u) != 0x80u) chars++;
    }
    return chars;
}

size_t tripi_utf8_char_to_byte(const char *s, size_t byte_len, size_t char_off) {
    if (!s || char_off == 0) return 0;
    size_t chars = 0;
    for (size_t i = 0; i < byte_len; i++) {
        if (((unsigned char)s[i] & 0xC0u) != 0x80u) {
            if (chars == char_off) return i;
            chars++;
        }
    }
    return byte_len;
}

size_t tripi_utf8_snap_boundary(const char *s, size_t byte_len, size_t byte_off) {
    if (!s) return 0;
    if (byte_off >= byte_len) return byte_len;
    while (byte_off > 0 && (((unsigned char)s[byte_off] & 0xC0u) == 0x80u)) {
        byte_off--;
    }
    return byte_off;
}

/* ============================================================================
 * 2. Deterministic Hash & Optional Local GGUF Dense Embeddings (HNSW)
 * ============================================================================ */
static uint64_t fnv1a_lower(const char *s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)(unsigned char)tolower((unsigned char)s[i]);
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static void embed_hash_add_camel(const char *seg, size_t seg_len, float *out_vec, int dim, float wt) {
    if (seg_len < 4u) return;
    bool has_up = false, has_lo = false;
    for (size_t i = 0; i < seg_len; i++) {
        unsigned char c = (unsigned char)seg[i];
        if (c >= 'A' && c <= 'Z') has_up = true;
        else if (c >= 'a' && c <= 'z') has_lo = true;
    }
    if (!has_up || !has_lo) return;
    size_t ps = 0;
    size_t n_parts = 0;
    size_t starts[32], lens[32];
    for (size_t i = 1; i < seg_len; i++) {
        unsigned char c = (unsigned char)seg[i];
        unsigned char prev = (unsigned char)seg[i - 1];
        bool split = false;
        if (c >= 'A' && c <= 'Z') {
            if ((prev >= 'a' && prev <= 'z') || (prev >= '0' && prev <= '9')) {
                split = true;
            } else if ((prev >= 'A' && prev <= 'Z') && (i + 1u) < seg_len &&
                       (unsigned char)seg[i + 1u] >= 'a' && (unsigned char)seg[i + 1u] <= 'z') {
                split = true;
            }
        }
        if (split) {
            if (n_parts < 32u) { starts[n_parts] = ps; lens[n_parts] = i - ps; n_parts++; }
            ps = i;
        }
    }
    if (n_parts < 32u) { starts[n_parts] = ps; lens[n_parts] = seg_len - ps; n_parts++; }
    if (n_parts < 2u) return;
    for (size_t p = 0; p < n_parts; p++) {
        if (lens[p] >= 2u && lens[p] < seg_len) {
            uint64_t h = fnv1a_lower(seg + starts[p], lens[p]);
            out_vec[h % (uint64_t)dim] += ((h >> 63) == 0) ? wt : -wt;
        }
    }
}

void tripi_recall_embed_hash(const char *text, size_t len, float *out_vec, int dim) {
    if (!out_vec || dim <= 0) return;
    memset(out_vec, 0, (size_t)dim * sizeof(float));
    if (!text || len == 0) { out_vec[0] = 1.0f; return; }

    /* Char trigrams (lowercased) */
    for (size_t i = 0; i + 2u < len; i++) {
        uint32_t c0 = (uint32_t)(unsigned char)tolower((unsigned char)text[i]);
        uint32_t c1 = (uint32_t)(unsigned char)tolower((unsigned char)text[i + 1u]);
        uint32_t c2 = (uint32_t)(unsigned char)tolower((unsigned char)text[i + 2u]);
        uint32_t h  = (c0 * 2654435761u) ^ (c1 * 2246822519u) ^ (c2 * 3266489917u);
        out_vec[h % (uint32_t)dim] += ((h >> 31) == 0) ? 0.35f : -0.35f;
    }
    /* Word hashes + snake_case / CamelCase / <alpha>-<digits> sub-word hashes */
    size_t i = 0;
    while (i < len) {
        while (i < len && !(isalnum((unsigned char)text[i]) || text[i] == '_')) i++;
        size_t s = i;
        bool has_under = false;
        bool all_alpha = true;
        while (i < len && (isalnum((unsigned char)text[i]) || text[i] == '_')) {
            if (text[i] == '_') { has_under = true; all_alpha = false; }
            else if (!isalpha((unsigned char)text[i])) { all_alpha = false; }
            i++;
        }
        size_t wlen = i - s;
        if (wlen > 0u) {
            uint64_t h = fnv1a_lower(text + s, wlen);
            out_vec[h % (uint64_t)dim] += ((h >> 63) == 0) ? 1.0f : -1.0f;
            if (has_under) {
                size_t p = s;
                while (p < i) {
                    while (p < i && text[p] == '_') p++;
                    size_t ss = p;
                    while (p < i && text[p] != '_') p++;
                    size_t sl = p - ss;
                    if (sl >= 2u && sl < wlen) {
                        uint64_t sh = fnv1a_lower(text + ss, sl);
                        out_vec[sh % (uint64_t)dim] += ((sh >> 63) == 0) ? 0.5f : -0.5f;
                        embed_hash_add_camel(text + ss, sl, out_vec, dim, 0.5f);
                    }
                }
            } else {
                embed_hash_add_camel(text + s, wlen, out_vec, dim, 0.5f);
                if (all_alpha && wlen >= 2u && wlen <= 6u && (i + 1u) < len && text[i] == '-' &&
                    isdigit((unsigned char)text[i + 1u])) {
                    size_t ds = i + 1u, de = ds;
                    while (de < len && isdigit((unsigned char)text[de])) de++;
                    size_t dlen = de - ds;
                    if (dlen >= 1u && dlen <= 3u &&
                        (de >= len || !(isalnum((unsigned char)text[de]) || text[de] == '_'))) {
                        char joined[12];
                        memcpy(joined, text + s, wlen);
                        memcpy(joined + wlen, text + ds, dlen);
                        uint64_t jh = fnv1a_lower(joined, wlen + dlen);
                        out_vec[jh % (uint64_t)dim] += ((jh >> 63) == 0) ? 0.75f : -0.75f;
                    }
                }
            }
        }
    }
    double ss = 0.0;
    for (int d = 0; d < dim; d++) ss += (double)out_vec[d] * (double)out_vec[d];
    if (ss > 1e-12) {
        float inv = (float)(1.0 / sqrt(ss));
        for (int d = 0; d < dim; d++) out_vec[d] *= inv;
    } else {
        out_vec[0] = 1.0f;
    }
}

int tripi_recall_embed_from_table_checked(
    const TriPiTokenizer *tok,
    const TriPiGgufTensor *emb_tensor,
    const char *text,
    size_t len,
    float *out_vec,
    int dim
) {
    if (!tok || !emb_tensor || !emb_tensor->ptr || emb_tensor->ndims < 2u ||
        !text || len == 0u || !out_vec || dim <= 0 || dim > 8192) {
        return -EINVAL;
    }
    if (emb_tensor->dims[0] == 0u || emb_tensor->dims[0] > (uint64_t)INT32_MAX ||
        emb_tensor->dims[1] == 0u) {
        return -EINVAL;
    }
    int emb_H = (int)emb_tensor->dims[0];
    uint64_t vocab = emb_tensor->dims[1];

    int32_t *ids  = NULL;
    float   *rows = NULL;
    double  *acc  = NULL;
    int      rc   = -1;

    int32_t nt = tripi_tok_encode(tok, text, len, 0, false, &ids);
    if (nt <= 0 || !ids) {
        rc = -EINVAL;
        goto cleanup;
    }
    int cap = (nt > 256) ? 256 : nt;
    for (int r = 0; r < cap; r++) {
        if (ids[r] < 0 || (uint64_t)ids[r] >= vocab) {
            rc = -ERANGE;
            goto cleanup;
        }
    }

    size_t elem_cnt = 0u;
    if ((size_t)cap > SIZE_MAX / (size_t)emb_H) {
        rc = -EOVERFLOW;
        goto cleanup;
    }
    elem_cnt = (size_t)cap * (size_t)emb_H;
    if (elem_cnt > SIZE_MAX / sizeof(float)) {
        rc = -EOVERFLOW;
        goto cleanup;
    }

    rows = (float *)malloc(elem_cnt * sizeof(float));
    acc  = (double *)calloc((size_t)dim, sizeof(double));
    if (!rows || !acc) {
        rc = -ENOMEM;
        goto cleanup;
    }

    tripi_v4_dequant_rows_f32(NULL, emb_tensor->ptr, emb_tensor->ggml_type,
                              ids, cap, emb_H, rows);

    for (int r = 0; r < cap; r++) {
        const float *rv = rows + (size_t)r * (size_t)emb_H;
        for (int h = 0; h < emb_H; h++) {
            float v = rv[h];
            if (!isfinite(v)) {
                rc = -EDOM;
                goto cleanup;
            }
            /* Deterministic random-sign Johnson-Lindenstrauss fold to dim */
            int d = h % dim;
            double sgn = (((h / dim) ^ (h * 13)) & 1) ? -1.0 : 1.0;
            acc[d] += sgn * (double)v;
        }
    }

    double ss = 0.0;
    for (int d = 0; d < dim; d++) {
        if (!isfinite(acc[d])) {
            rc = -EDOM;
            goto cleanup;
        }
        ss += acc[d] * acc[d];
    }
    if (!isfinite(ss) || ss <= 1e-12) {
        rc = -EDOM;
        goto cleanup;
    }

    double inv = 1.0 / sqrt(ss);
    if (!isfinite(inv)) {
        rc = -EDOM;
        goto cleanup;
    }
    for (int d = 0; d < dim; d++) {
        float val = (float)(acc[d] * inv);
        if (!isfinite(val)) {
            rc = -EDOM;
            goto cleanup;
        }
        out_vec[d] = val;
    }
    rc = 0;

cleanup:
    free(acc);
    free(rows);
    free(ids);
    return rc;
}

static void recall_compute_embed(const TriPiRecallStore *rs, const char *text, size_t len, float *out_vec) {
    if (!rs || rs->embed_dim <= 0 || !out_vec) return;
    if (rs->emb_gguf && rs->emb_tok && rs->emb_tensor && rs->emb_H > 0) {
        if (tripi_recall_embed_from_table_checked(rs->emb_tok, rs->emb_tensor,
                                                  text, len, out_vec, rs->embed_dim) == 0) {
            return;
        }
    }
    /* Legacy hash fallback is strictly confined to internal recall HNSW indexing/querying. */
    tripi_recall_embed_hash(text, len, out_vec, rs->embed_dim);
}

/* ============================================================================
 * 2b. R2 Scope Validation, Server-Derived Partition Key & Reserved ep:: Guard
 * ============================================================================ */
static bool scope_is_alnum(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
}

static bool scope_is_safe_id_char(unsigned char c) {
    return scope_is_alnum(c) || c == '_' || c == '-' || c == '.';
}

static bool scope_id_valid(const char *s, size_t max_len) {
    if (!s) return false;
    size_t len = strnlen(s, max_len + 1u);
    if (len == 0u || len > max_len) return false;
    if (!scope_is_alnum((unsigned char)s[0])) return false;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (!scope_is_safe_id_char(c)) return false;
        if (i + 1u < len && s[i] == '.' && s[i + 1u] == '.') return false;
    }
    return true;
}

static bool ci_has_ep_prefix(const char *s) {
    if (!s) return false;
    return (tolower((unsigned char)s[0]) == 'e' &&
            tolower((unsigned char)s[1]) == 'p' &&
            s[2] == ':' && s[3] == ':');
}

bool tripi_recall_doc_id_has_reserved_ep(const char *doc_id) {
    if (!doc_id || !doc_id[0]) return false;
    const char *p = doc_id;
    while (*p) {
        if (isspace((unsigned char)*p) || *p == '/' || *p == '\\') {
            p++;
        } else if (p[0] == '.' && (p[1] == '/' || p[1] == '\\')) {
            p += 2;
        } else {
            break;
        }
    }
    if (ci_has_ep_prefix(p)) return true;
    /* Reject tool:ep::... spoofing as well */
    if (strncasecmp(p, "tool:", 5u) == 0 && ci_has_ep_prefix(p + 5u)) return true;
    /* Reject any path component or "::" segment starting with ep:: */
    for (const char *q = doc_id; *q; q++) {
        if (*q == '/' || *q == '\\') {
            const char *seg = q + 1;
            while (*seg && isspace((unsigned char)*seg)) seg++;
            if (ci_has_ep_prefix(seg)) return true;
        } else if (q[0] == ':' && q[1] == ':') {
            if (ci_has_ep_prefix(q + 2)) return true;
        }
    }
    return false;
}

TriPiRecallScope tripi_recall_scope_repo(void) {
    TriPiRecallScope sc;
    memset(&sc, 0, sizeof(sc));
    sc.mode = TRIPI_RECALL_SCOPE_REPO;
    sc.allow_repo = true;
    return sc;
}

int tripi_recall_scope_init_tenant(TriPiRecallScope *out, const char *tenant_id, bool allow_repo) {
    if (!out || !scope_id_valid(tenant_id, TRIPI_RECALL_TENANT_MAX_LEN)) return -EINVAL;
    memset(out, 0, sizeof(*out));
    out->mode = TRIPI_RECALL_SCOPE_TENANT;
    snprintf(out->tenant_id, sizeof(out->tenant_id), "%s", tenant_id);
    out->allow_repo = allow_repo;
    return 0;
}

int tripi_recall_scope_init_conversation(
    TriPiRecallScope *out,
    const char *tenant_id,
    const char *conv_id,
    bool allow_repo
) {
    if (!out ||
        !scope_id_valid(tenant_id, TRIPI_RECALL_TENANT_MAX_LEN) ||
        !scope_id_valid(conv_id, TRIPI_RECALL_CONV_MAX_LEN)) {
        return -EINVAL;
    }
    memset(out, 0, sizeof(*out));
    out->mode = TRIPI_RECALL_SCOPE_CONVERSATION;
    snprintf(out->tenant_id, sizeof(out->tenant_id), "%s", tenant_id);
    snprintf(out->conv_id, sizeof(out->conv_id), "%s", conv_id);
    out->allow_repo = allow_repo;
    return 0;
}

bool tripi_recall_scope_validate(const TriPiRecallScope *scope) {
    if (!scope) return false;
    switch (scope->mode) {
        case TRIPI_RECALL_SCOPE_REPO:
            return (scope->tenant_id[0] == '\0' && scope->conv_id[0] == '\0');
        case TRIPI_RECALL_SCOPE_TENANT:
            return (scope_id_valid(scope->tenant_id, TRIPI_RECALL_TENANT_MAX_LEN) &&
                    scope->conv_id[0] == '\0');
        case TRIPI_RECALL_SCOPE_CONVERSATION:
            return (scope_id_valid(scope->tenant_id, TRIPI_RECALL_TENANT_MAX_LEN) &&
                    scope_id_valid(scope->conv_id, TRIPI_RECALL_CONV_MAX_LEN));
        default:
            return false;
    }
}

bool tripi_recall_scope_is_private(const TriPiRecallScope *scope) {
    return (scope != NULL &&
            (scope->mode == TRIPI_RECALL_SCOPE_TENANT ||
             scope->mode == TRIPI_RECALL_SCOPE_CONVERSATION));
}

int tripi_recall_scope_derive_key(const TriPiRecallScope *scope, char out_key[TRIPI_RECALL_SCOPE_KEY_LEN]) {
    if (!out_key) return -EINVAL;
    out_key[0] = '\0';
    if (!tripi_recall_scope_validate(scope)) return -EINVAL;

    char canon[320];
    size_t pos = 0u;
    if (scope->mode == TRIPI_RECALL_SCOPE_REPO) {
        static const char kRepoTag[] = "tripi:recall:v1:repo";
        memcpy(canon, kRepoTag, sizeof(kRepoTag) - 1u);
        pos = sizeof(kRepoTag) - 1u;
    } else if (scope->mode == TRIPI_RECALL_SCOPE_TENANT) {
        static const char kTenTag[] = "tripi:recall:v1:tenant";
        size_t tlen = strlen(scope->tenant_id);
        memcpy(canon + pos, kTenTag, sizeof(kTenTag)); /* includes NUL separator */
        pos += sizeof(kTenTag);
        memcpy(canon + pos, scope->tenant_id, tlen);
        pos += tlen;
    } else {
        static const char kConvTag[] = "tripi:recall:v1:conv";
        size_t tlen = strlen(scope->tenant_id);
        size_t clen = strlen(scope->conv_id);
        memcpy(canon + pos, kConvTag, sizeof(kConvTag)); /* includes NUL separator */
        pos += sizeof(kConvTag);
        memcpy(canon + pos, scope->tenant_id, tlen + 1u); /* includes NUL separator */
        pos += tlen + 1u;
        memcpy(canon + pos, scope->conv_id, clen);
        pos += clen;
    }

    char sha[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(canon, pos, sha);
    memcpy(out_key, sha, TRIPI_RECALL_SCOPE_KEY_LEN - 1u);
    out_key[TRIPI_RECALL_SCOPE_KEY_LEN - 1u] = '\0';
    return 0;
}

/* ============================================================================
 * 3. Corpus-IDF Table Helpers
 * ============================================================================ */
static bool df_grow_locked(TriPiRecallStore *rs, uint32_t target_cap) {
    if (!rs || !rs->df_tab || rs->df_cap >= DF_BUCKETS_MAX) return false;
    uint32_t new_cap = rs->df_cap ? rs->df_cap : DF_BUCKETS_INIT;
    while (new_cap < target_cap && new_cap < DF_BUCKETS_MAX) {
        new_cap <<= 1u;
    }
    if (new_cap > DF_BUCKETS_MAX) new_cap = DF_BUCKETS_MAX;
    if (new_cap <= rs->df_cap) return false;

    DfSlot *ntab = (DfSlot *)calloc(new_cap, sizeof(DfSlot));
    if (!ntab) return false;

    uint32_t mask = new_cap - 1u;
    uint32_t used = 0u;
    for (uint32_t i = 0u; i < rs->df_cap; i++) {
        uint64_t h = rs->df_tab[i].hash;
        if (h == 0u) continue;
        uint32_t idx = (uint32_t)(h & mask);
        for (uint32_t probe = 0u; probe < new_cap; probe++) {
            DfSlot *sl = &ntab[(idx + probe) & mask];
            if (sl->hash == 0u) {
                *sl = rs->df_tab[i];
                used++;
                break;
            }
        }
    }
    free(rs->df_tab);
    rs->df_tab  = ntab;
    rs->df_cap  = new_cap;
    rs->df_used = used;
    return true;
}

static void df_put_raw_locked(TriPiRecallStore *rs, uint64_t h, uint32_t df, uint32_t last_doc_seq) {
    if (!rs || !rs->df_tab || rs->df_cap == 0u || h == 0u) return;
    if ((uint64_t)(rs->df_used + 1u) * 10u >= (uint64_t)rs->df_cap * 6u &&
        rs->df_cap < DF_BUCKETS_MAX) {
        (void)df_grow_locked(rs, rs->df_cap * 2u);
    }
    for (int attempt = 0; attempt < 2; attempt++) {
        uint32_t mask = rs->df_cap - 1u;
        uint32_t idx  = (uint32_t)(h & mask);
        for (uint32_t probe = 0u; probe < DF_PROBE_MAX; probe++) {
            DfSlot *sl = &rs->df_tab[(idx + probe) & mask];
            if (sl->hash == 0u) {
                sl->hash         = h;
                sl->df           = df;
                sl->last_doc_seq = last_doc_seq;
                rs->df_used++;
                return;
            }
            if (sl->hash == h) {
                sl->df           = df;
                sl->last_doc_seq = last_doc_seq;
                return;
            }
        }
        if (attempt == 0 && rs->df_cap < DF_BUCKETS_MAX && df_grow_locked(rs, rs->df_cap * 2u)) {
            continue;
        }
        break;
    }
}

static void df_record_chunk(TriPiRecallStore *rs, const char *text, size_t len) {
    if (!rs || !rs->df_tab || rs->df_cap == 0u || !text || len == 0) return;
    uint32_t seq = ++rs->df_doc_seq;
    rs->df_total_chunks++;
    size_t i = 0;
    while (i < len) {
        while (i < len && !(isalnum((unsigned char)text[i]) || text[i] == '_')) i++;
        size_t s = i;
        while (i < len && (isalnum((unsigned char)text[i]) || text[i] == '_')) i++;
        if (i - s >= 3u) {
            if ((uint64_t)(rs->df_used + 1u) * 10u >= (uint64_t)rs->df_cap * 6u &&
                rs->df_cap < DF_BUCKETS_MAX) {
                (void)df_grow_locked(rs, rs->df_cap * 2u);
            }
            uint64_t h = fnv1a_lower(text + s, i - s);
            for (int attempt = 0; attempt < 2; attempt++) {
                uint32_t mask = rs->df_cap - 1u;
                uint32_t idx  = (uint32_t)(h & mask);
                bool placed   = false;
                for (uint32_t probe = 0u; probe < DF_PROBE_MAX; probe++) {
                    DfSlot *sl = &rs->df_tab[(idx + probe) & mask];
                    if (sl->hash == 0u) {
                        sl->hash         = h;
                        sl->df           = 1u;
                        sl->last_doc_seq = seq;
                        rs->df_used++;
                        placed = true;
                        break;
                    }
                    if (sl->hash == h) {
                        if (sl->last_doc_seq != seq) {
                            sl->df++;
                            sl->last_doc_seq = seq;
                        }
                        placed = true;
                        break;
                    }
                }
                if (placed) break;
                if (attempt == 0 && rs->df_cap < DF_BUCKETS_MAX &&
                    df_grow_locked(rs, rs->df_cap * 2u)) {
                    continue;
                }
                break;
            }
        }
    }
}

static uint32_t df_lookup_raw(const TriPiRecallStore *rs, const char *term, size_t len) {
    if (!rs || !rs->df_tab || rs->df_cap == 0u || rs->df_total_chunks < 4u || !term || len < 2u) return 0u;
    uint64_t h    = fnv1a_lower(term, len);
    uint32_t mask = rs->df_cap - 1u;
    uint32_t idx  = (uint32_t)(h & mask);
    for (uint32_t probe = 0u; probe < DF_PROBE_MAX; probe++) {
        const DfSlot *sl = &rs->df_tab[(idx + probe) & mask];
        if (sl->hash == 0u) break;
        if (sl->hash == h) return sl->df;
    }
    return 0u;
}

static double df_term_idf(const TriPiRecallStore *rs, const char *term, size_t len) {
    if (!rs || !rs->df_tab || rs->df_cap == 0u || rs->df_total_chunks == 0 || len < 2u) return 1.0;
    uint64_t h    = fnv1a_lower(term, len);
    uint32_t mask = rs->df_cap - 1u;
    uint32_t idx  = (uint32_t)(h & mask);
    uint32_t df   = 0;
    for (uint32_t probe = 0u; probe < DF_PROBE_MAX; probe++) {
        const DfSlot *sl = &rs->df_tab[(idx + probe) & mask];
        if (sl->hash == 0u) break;
        if (sl->hash == h) { df = sl->df; break; }
    }
    return log(((double)rs->df_total_chunks + 1.0) / ((double)df + 1.0)) + 1.0;
}

/* ============================================================================
 * 3b. Atomic Checksummed Metadata & DF Sidecar (<db_dir>/tripi_recall_meta.bin)
 * ============================================================================ */
#define TRIPI_RECALL_META_MAGIC    0x314D5254u /* "TRM1" */
#define TRIPI_RECALL_META_VERSION  2u
#define TRIPI_RECALL_META_MAX_REC  4000000u
#define TRIPI_RECALL_META_MAX_MAN  1000000u

typedef struct {
    uint32_t magic;
    uint32_t version;
    int64_t  next_cid;
    int64_t  next_pos;
    int32_t  embed_dim;
    uint32_t df_total_chunks;
    uint32_t df_doc_seq;
    uint32_t n_metas;
    uint32_t n_plan_df;
    uint32_t n_recall_df;
    uint64_t recall_df_docs;
    uint64_t payload_fnv64;
} TriPiRecallMetaHdr;

#define TRIPI_RECALL_META_FLAG_HAS_BM25 1ULL

typedef struct {
    uint32_t n_manifest;
    uint32_t n_tombstones;
    uint64_t reserved; /* bit 0 = TRIPI_RECALL_META_FLAG_HAS_BM25 */
} TriPiRecallMetaV2Ext;

typedef struct {
    int64_t chunk_id;
    int64_t src_byte_start;
    int64_t src_byte_end;
    int64_t src_char_start;
    int64_t src_char_end;
    int32_t src_line_start;
    int32_t src_line_end;
    char    doc_id[128];
} ChunkMetaDisk;

typedef struct {
    uint64_t hash;
    uint32_t df;
    uint32_t last_doc_seq;
} PlanDfDisk;

typedef struct {
    uint32_t key;
    uint32_t val;
} RecallDfDisk;

#define FILE_MANIFEST_FLAG_HAS_NSEC 1u

typedef struct {
    int64_t  mtime_sec;
    int64_t  file_size;
    char     doc_id[128];
    char     sha256_hex[65];
    uint8_t  flags;
    uint8_t  pad[2];
    uint32_t mtime_nsec;
} FileManifestDisk;

_Static_assert(sizeof(TriPiRecallMetaHdr) == 64u, "TriPiRecallMetaHdr must be 64 bytes");
_Static_assert(sizeof(TriPiRecallMetaV2Ext) == 16u, "TriPiRecallMetaV2Ext must be 16 bytes");
_Static_assert(sizeof(ChunkMetaDisk) == 176u, "ChunkMetaDisk must be 176 bytes");
_Static_assert(sizeof(PlanDfDisk) == 16u, "PlanDfDisk must be 16 bytes");
_Static_assert(sizeof(RecallDfDisk) == 8u, "RecallDfDisk must be 8 bytes");
_Static_assert(sizeof(FileManifestDisk) == 216u, "FileManifestDisk must be 216 bytes");

static uint64_t fnv1a_bytes64(const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static int write_all_fd(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t w = write(fd, p + done, len - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        done += (size_t)w;
    }
    return 0;
}

static int read_all_fd(int fd, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t r = read(fd, p + done, len - done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        done += (size_t)r;
    }
    return 0;
}

static int recall_meta_save_locked(TriPiRecallStore *rs) {
    if (!rs || !rs->db_dir[0]) return -1;

    uint32_t n_plan_df = 0;
    if (rs->df_tab) {
        for (uint32_t i = 0; i < rs->df_cap; i++) {
            if (rs->df_tab[i].hash != 0) n_plan_df++;
        }
    }

    uint64_t recall_df_docs = 0;
    size_t   n_recall_df = 0;
    uint32_t *rkeys = NULL;
    uint32_t *rvals = NULL;
    if (rs->tr_ctx && rs->tr_export_df) {
        size_t sz = rs->tr_export_df(rs->tr_ctx, &recall_df_docs, NULL, NULL, 0);
        if (sz > 0 && sz <= TRIPI_RECALL_META_MAX_REC) {
            rkeys = (uint32_t *)malloc(sz * sizeof(uint32_t));
            rvals = (uint32_t *)malloc(sz * sizeof(uint32_t));
            if (rkeys && rvals) {
                size_t got = rs->tr_export_df(rs->tr_ctx, &recall_df_docs, rkeys, rvals, sz);
                n_recall_df = (got < sz) ? got : sz;
            } else {
                free(rkeys); free(rvals);
                rkeys = NULL; rvals = NULL;
            }
        }
    }

    size_t n_metas = rs->n_metas;
    if (n_metas > TRIPI_RECALL_META_MAX_REC) n_metas = TRIPI_RECALL_META_MAX_REC;
    size_t n_manifest = rs->n_manifest;
    if (n_manifest > TRIPI_RECALL_META_MAX_MAN) n_manifest = TRIPI_RECALL_META_MAX_MAN;

    size_t n_tombstones = 0;
    for (size_t i = 0; i < n_metas; i++) {
        if (rs->metas[i].deleted) n_tombstones++;
    }

    size_t payload_bytes = sizeof(TriPiRecallMetaV2Ext)
                         + n_metas * sizeof(ChunkMetaDisk)
                         + (size_t)n_plan_df * sizeof(PlanDfDisk)
                         + n_recall_df * sizeof(RecallDfDisk)
                         + n_manifest * sizeof(FileManifestDisk)
                         + n_tombstones * sizeof(int64_t);
    uint8_t *payload = (uint8_t *)calloc(1, payload_bytes);
    if (!payload) {
        free(rkeys); free(rvals);
        return -1;
    }

    size_t off = 0;
    TriPiRecallMetaV2Ext v2ext;
    memset(&v2ext, 0, sizeof(v2ext));
    v2ext.n_manifest   = (uint32_t)n_manifest;
    v2ext.n_tombstones = (uint32_t)n_tombstones;
    if (rs->has_bm25_index) {
        v2ext.reserved |= TRIPI_RECALL_META_FLAG_HAS_BM25;
    }
    memcpy(payload + off, &v2ext, sizeof(v2ext));
    off += sizeof(v2ext);

    for (size_t i = 0; i < n_metas; i++) {
        ChunkMetaDisk dm;
        memset(&dm, 0, sizeof(dm));
        dm.chunk_id       = rs->metas[i].chunk_id;
        dm.src_byte_start = rs->metas[i].src_byte_start;
        dm.src_byte_end   = rs->metas[i].src_byte_end;
        dm.src_char_start = rs->metas[i].src_char_start;
        dm.src_char_end   = rs->metas[i].src_char_end;
        dm.src_line_start = rs->metas[i].src_line_start;
        dm.src_line_end   = rs->metas[i].src_line_end;
        memcpy(dm.doc_id, rs->metas[i].doc_id, sizeof(dm.doc_id));
        dm.doc_id[sizeof(dm.doc_id) - 1u] = '\0';
        memcpy(payload + off, &dm, sizeof(dm));
        off += sizeof(dm);
    }
    if (rs->df_tab) {
        for (uint32_t i = 0; i < rs->df_cap; i++) {
            if (rs->df_tab[i].hash == 0) continue;
            PlanDfDisk pd;
            memset(&pd, 0, sizeof(pd));
            pd.hash         = rs->df_tab[i].hash;
            pd.df           = rs->df_tab[i].df;
            pd.last_doc_seq = rs->df_tab[i].last_doc_seq;
            memcpy(payload + off, &pd, sizeof(pd));
            off += sizeof(pd);
        }
    }
    for (size_t i = 0; i < n_recall_df; i++) {
        RecallDfDisk rd;
        rd.key = rkeys[i];
        rd.val = rvals[i];
        memcpy(payload + off, &rd, sizeof(rd));
        off += sizeof(rd);
    }
    free(rkeys);
    free(rvals);

    for (size_t i = 0; i < n_manifest; i++) {
        FileManifestDisk fm;
        memset(&fm, 0, sizeof(fm));
        fm.mtime_sec = rs->manifest[i].mtime_sec;
        fm.file_size = rs->manifest[i].file_size;
        memcpy(fm.doc_id, rs->manifest[i].doc_id, sizeof(fm.doc_id));
        fm.doc_id[sizeof(fm.doc_id) - 1u] = '\0';
        memcpy(fm.sha256_hex, rs->manifest[i].sha256_hex, sizeof(fm.sha256_hex));
        fm.sha256_hex[sizeof(fm.sha256_hex) - 1u] = '\0';
        if (rs->manifest[i].has_mtime_nsec &&
            rs->manifest[i].mtime_nsec >= 0 &&
            rs->manifest[i].mtime_nsec < 1000000000LL) {
            fm.flags      = FILE_MANIFEST_FLAG_HAS_NSEC;
            fm.mtime_nsec = (uint32_t)rs->manifest[i].mtime_nsec;
        }
        memcpy(payload + off, &fm, sizeof(fm));
        off += sizeof(fm);
    }
    for (size_t i = 0; i < n_metas; i++) {
        if (rs->metas[i].deleted) {
            int64_t cid = rs->metas[i].chunk_id;
            memcpy(payload + off, &cid, sizeof(cid));
            off += sizeof(cid);
        }
    }

    TriPiRecallMetaHdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic           = TRIPI_RECALL_META_MAGIC;
    hdr.version         = TRIPI_RECALL_META_VERSION;
    hdr.next_cid        = rs->next_cid;
    hdr.next_pos        = rs->next_pos;
    hdr.embed_dim       = (int32_t)rs->embed_dim;
    hdr.df_total_chunks = rs->df_total_chunks;
    hdr.df_doc_seq      = rs->df_doc_seq;
    hdr.n_metas         = (uint32_t)n_metas;
    hdr.n_plan_df       = n_plan_df;
    hdr.n_recall_df     = (uint32_t)n_recall_df;
    hdr.recall_df_docs  = recall_df_docs;
    hdr.payload_fnv64   = fnv1a_bytes64(payload, payload_bytes);

    char meta_path[1100];
    char tmp_path[1152];
    snprintf(meta_path, sizeof(meta_path), "%s/tripi_recall_meta.bin", rs->db_dir);
    snprintf(tmp_path, sizeof(tmp_path), "%s/tripi_recall_meta.bin.tmp.%ld",
             rs->db_dir, (long)getpid());

    int fd = open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        int err = errno ? -errno : -EIO;
        free(payload);
        return err;
    }
    int saved_err = 0;
    int rc = write_all_fd(fd, &hdr, sizeof(hdr));
    if (rc != 0) saved_err = errno ? -errno : -EIO;
    if (rc == 0 && payload_bytes > 0) {
        rc = write_all_fd(fd, payload, payload_bytes);
        if (rc != 0) saved_err = errno ? -errno : -EIO;
    }
    if (rc == 0 && fsync(fd) != 0) {
        rc = -1;
        saved_err = errno ? -errno : -EIO;
    }
    if (close(fd) != 0 && rc == 0) {
        rc = -1;
        saved_err = errno ? -errno : -EIO;
    }
    free(payload);

    if (rc != 0) {
        unlink(tmp_path);
        return saved_err ? saved_err : -EIO;
    }
    if (rename(tmp_path, meta_path) != 0) {
        int err = errno ? -errno : -EIO;
        unlink(tmp_path);
        return err;
    }
    return 0;
}

static int recall_meta_load_unlocked(TriPiRecallStore *rs, bool *out_loaded) {
    if (out_loaded) *out_loaded = false;
    if (!rs || !rs->db_dir[0]) return 0;
    char meta_path[1100];
    snprintf(meta_path, sizeof(meta_path), "%s/tripi_recall_meta.bin", rs->db_dir);
    int fd = open(meta_path, O_RDONLY);
    if (fd < 0) {
        if (errno == ENOENT) return 0;
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(TriPiRecallMetaHdr)) {
        close(fd);
        fprintf(stderr, "[tripi_recall_plan] ignoring truncated metadata sidecar %s\n", meta_path);
        return -1;
    }
    TriPiRecallMetaHdr hdr;
    if (read_all_fd(fd, &hdr, sizeof(hdr)) != 0) {
        close(fd);
        return -1;
    }
    if (hdr.magic != TRIPI_RECALL_META_MAGIC || (hdr.version != 1u && hdr.version != 2u) ||
        hdr.n_metas > TRIPI_RECALL_META_MAX_REC || hdr.n_plan_df > DF_BUCKETS_MAX ||
        hdr.n_recall_df > TRIPI_RECALL_META_MAX_REC || hdr.embed_dim < 0 || hdr.embed_dim > 8192) {
        close(fd);
        fprintf(stderr, "[tripi_recall_plan] ignoring invalid metadata sidecar %s\n", meta_path);
        return -1;
    }

    uint64_t base_payload = (uint64_t)hdr.n_metas * (uint64_t)sizeof(ChunkMetaDisk)
                          + (uint64_t)hdr.n_plan_df * (uint64_t)sizeof(PlanDfDisk)
                          + (uint64_t)hdr.n_recall_df * (uint64_t)sizeof(RecallDfDisk);
    uint64_t payload_bytes_u64 = (uint64_t)st.st_size - (uint64_t)sizeof(hdr);
    if (hdr.version == 1u) {
        if (payload_bytes_u64 != base_payload) {
            close(fd);
            fprintf(stderr, "[tripi_recall_plan] ignoring size-mismatched metadata sidecar %s\n", meta_path);
            return -1;
        }
    } else {
        if (payload_bytes_u64 < sizeof(TriPiRecallMetaV2Ext) + base_payload ||
            payload_bytes_u64 > (uint64_t)512u * 1024u * 1024u) {
            close(fd);
            fprintf(stderr, "[tripi_recall_plan] ignoring size-mismatched v2 metadata sidecar %s\n", meta_path);
            return -1;
        }
    }

    size_t payload_bytes = (size_t)payload_bytes_u64;
    uint8_t *payload = payload_bytes ? (uint8_t *)malloc(payload_bytes) : NULL;
    if (payload_bytes > 0 && !payload) {
        close(fd);
        return -1;
    }
    if (payload_bytes > 0 && read_all_fd(fd, payload, payload_bytes) != 0) {
        free(payload);
        close(fd);
        return -1;
    }
    close(fd);

    if (fnv1a_bytes64(payload, payload_bytes) != hdr.payload_fnv64) {
        free(payload);
        fprintf(stderr, "[tripi_recall_plan] ignoring checksum-failed metadata sidecar %s\n", meta_path);
        return -1;
    }

    size_t off = 0;
    uint32_t n_manifest = 0;
    uint32_t n_tombstones = 0;
    bool meta_has_bm25 = false;
    if (hdr.version == 2u) {
        TriPiRecallMetaV2Ext v2ext;
        memcpy(&v2ext, payload + off, sizeof(v2ext));
        off += sizeof(v2ext);
        n_manifest    = v2ext.n_manifest;
        n_tombstones  = v2ext.n_tombstones;
        meta_has_bm25 = ((v2ext.reserved & TRIPI_RECALL_META_FLAG_HAS_BM25) != 0u);
        uint64_t exp_v2 = (uint64_t)sizeof(v2ext) + base_payload
                        + (uint64_t)n_manifest * (uint64_t)sizeof(FileManifestDisk)
                        + (uint64_t)n_tombstones * (uint64_t)sizeof(int64_t);
        if (n_manifest > TRIPI_RECALL_META_MAX_MAN || n_tombstones > hdr.n_metas ||
            exp_v2 != payload_bytes_u64) {
            free(payload);
            fprintf(stderr, "[tripi_recall_plan] ignoring malformed v2 metadata sidecar %s\n", meta_path);
            return -1;
        }
    }
    rs->has_bm25_index = meta_has_bm25;
    if (out_loaded) *out_loaded = true;

    /* Decode ChunkMeta[] */
    if (hdr.n_metas > 0) {
        ChunkMeta *ms = (ChunkMeta *)calloc(hdr.n_metas, sizeof(ChunkMeta));
        if (!ms) { free(payload); return -1; }
        for (uint32_t i = 0; i < hdr.n_metas; i++) {
            ChunkMetaDisk dm;
            memcpy(&dm, payload + off, sizeof(dm));
            off += sizeof(dm);
            ms[i].chunk_id       = dm.chunk_id;
            ms[i].src_byte_start = dm.src_byte_start;
            ms[i].src_byte_end   = dm.src_byte_end;
            ms[i].src_char_start = dm.src_char_start;
            ms[i].src_char_end   = dm.src_char_end;
            ms[i].src_line_start = dm.src_line_start;
            ms[i].src_line_end   = dm.src_line_end;
            ms[i].deleted        = 0u;
            memcpy(ms[i].doc_id, dm.doc_id, sizeof(ms[i].doc_id));
            ms[i].doc_id[sizeof(ms[i].doc_id) - 1u] = '\0';
        }
        free(rs->metas);
        rs->metas        = ms;
        rs->n_metas      = hdr.n_metas;
        rs->cap_metas    = hdr.n_metas;
        rs->n_tombstones = 0;
    }

    /* Decode PlanDfDisk[] */
    if (rs->df_tab && hdr.n_plan_df > 0) {
        uint32_t want_cap = DF_BUCKETS_INIT;
        while (want_cap < DF_BUCKETS_MAX &&
               (uint64_t)hdr.n_plan_df * 10u >= (uint64_t)want_cap * 6u) {
            want_cap <<= 1u;
        }
        DfSlot *ntab = (DfSlot *)calloc(want_cap, sizeof(DfSlot));
        if (ntab) {
            free(rs->df_tab);
            rs->df_tab  = ntab;
            rs->df_cap  = want_cap;
            rs->df_used = 0u;
        } else {
            memset(rs->df_tab, 0, rs->df_cap * sizeof(DfSlot));
            rs->df_used = 0u;
        }
        for (uint32_t i = 0; i < hdr.n_plan_df; i++) {
            PlanDfDisk pd;
            memcpy(&pd, payload + off, sizeof(pd));
            off += sizeof(pd);
            if (pd.hash == 0u) continue;
            df_put_raw_locked(rs, pd.hash, pd.df, pd.last_doc_seq);
        }
    } else {
        off += (size_t)hdr.n_plan_df * sizeof(PlanDfDisk);
    }
    rs->df_total_chunks = hdr.df_total_chunks;
    rs->df_doc_seq      = hdr.df_doc_seq;

    /* Decode RecallDfDisk[] into libtripi_recall.so */
    if (hdr.n_recall_df > 0 && rs->tr_ctx && rs->tr_import_df) {
        uint32_t *rkeys = (uint32_t *)malloc(hdr.n_recall_df * sizeof(uint32_t));
        uint32_t *rvals = (uint32_t *)malloc(hdr.n_recall_df * sizeof(uint32_t));
        if (rkeys && rvals) {
            for (uint32_t i = 0; i < hdr.n_recall_df; i++) {
                RecallDfDisk rd;
                memcpy(&rd, payload + off, sizeof(rd));
                off += sizeof(rd);
                rkeys[i] = rd.key;
                rvals[i] = rd.val;
            }
            (void)rs->tr_import_df(rs->tr_ctx, hdr.recall_df_docs, rkeys, rvals, hdr.n_recall_df);
        } else {
            off += (size_t)hdr.n_recall_df * sizeof(RecallDfDisk);
        }
        free(rkeys);
        free(rvals);
    } else {
        off += (size_t)hdr.n_recall_df * sizeof(RecallDfDisk);
    }

    /* Decode v2 FileManifestDisk[] & Tombstones */
    if (n_manifest > 0) {
        FileManifestEntry *fm = (FileManifestEntry *)calloc(n_manifest, sizeof(FileManifestEntry));
        if (fm) {
            for (uint32_t i = 0; i < n_manifest; i++) {
                FileManifestDisk dm;
                memcpy(&dm, payload + off, sizeof(dm));
                off += sizeof(dm);
                fm[i].mtime_sec      = dm.mtime_sec;
                fm[i].file_size      = dm.file_size;
                fm[i].mtime_nsec     = (int64_t)dm.mtime_nsec;
                fm[i].has_mtime_nsec = ((dm.flags & FILE_MANIFEST_FLAG_HAS_NSEC) != 0u &&
                                        dm.mtime_nsec < 1000000000u);
                memcpy(fm[i].doc_id, dm.doc_id, sizeof(fm[i].doc_id));
                fm[i].doc_id[sizeof(fm[i].doc_id) - 1u] = '\0';
                memcpy(fm[i].sha256_hex, dm.sha256_hex, sizeof(fm[i].sha256_hex));
                fm[i].sha256_hex[sizeof(fm[i].sha256_hex) - 1u] = '\0';
            }
            free(rs->manifest);
            rs->manifest     = fm;
            rs->n_manifest   = n_manifest;
            rs->cap_manifest = n_manifest;
        } else {
            off += (size_t)n_manifest * sizeof(FileManifestDisk);
        }
    }
    for (uint32_t i = 0; i < n_tombstones; i++) {
        int64_t cid = 0;
        memcpy(&cid, payload + off, sizeof(cid));
        off += sizeof(cid);
        if (cid >= 0 && (size_t)cid < rs->n_metas && rs->metas[cid].chunk_id == cid) {
            if (!rs->metas[cid].deleted) {
                rs->metas[cid].deleted = 1u;
                rs->n_tombstones++;
            }
        } else {
            for (size_t j = 0; j < rs->n_metas; j++) {
                if (rs->metas[j].chunk_id == cid && !rs->metas[j].deleted) {
                    rs->metas[j].deleted = 1u;
                    rs->n_tombstones++;
                    break;
                }
            }
        }
    }
    free(payload);

    if (hdr.next_cid > rs->next_cid) rs->next_cid = hdr.next_cid;
    if (hdr.next_pos > rs->next_pos) rs->next_pos = hdr.next_pos;
    if (rs->embed_dim != (int)hdr.embed_dim) {
        if (rs->embed_dim > 0) {
            fprintf(stderr, "[tripi_recall_plan] adopting on-disk embed_dim=%d (requested %d) for %s\n",
                    (int)hdr.embed_dim, rs->embed_dim, rs->db_dir);
        }
        rs->embed_dim = (int)hdr.embed_dim;
    }
    return 0;
}

/* ============================================================================
 * 3b. Opt-In Corpus Lexical Counter Sidecar Persistence (tripi_corpus_stats.bin)
 * ============================================================================ */
#define TRIPI_CORPUS_STATS_MAGIC     0x31534354u /* "TCS1" */
#define TRIPI_CORPUS_STATS_VERSION   1u
#define TRIPI_CORPUS_STATS_MAX_TERMS 2000000u

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t n_terms;
    uint32_t reserved;
    uint64_t payload_fnv64;
} CorpusStatsDiskHdr;

typedef struct {
    uint32_t term_len;
    uint32_t reserved;
    uint64_t freq;
} CorpusStatsDiskRec;

static int corpus_stats_save_locked(TriPiRecallStore *rs) {
    if (!rs || !rs->corpus_stats_enabled || !rs->corpus_stats || !rs->db_dir[0] ||
        !rs->stats_summary || !rs->stats_top_terms || !rs->stats_result_free) {
        return 0;
    }
    uint64_t total_terms = 0u, distinct_terms = 0u;
    rs->stats_summary(rs->corpus_stats, &total_terms, &distinct_terms);
    (void)total_terms;
    if (distinct_terms > TRIPI_CORPUS_STATS_MAX_TERMS) {
        distinct_terms = TRIPI_CORPUS_STATS_MAX_TERMS;
    }
    TriPiRecallTermResult *tr = rs->stats_top_terms(rs->corpus_stats, (size_t)distinct_terms, 1, 0, 1u);
    if (!tr) return -1;

    size_t payload_bytes = 0u;
    for (size_t i = 0; i < tr->count; i++) {
        if (tr->text_lens[i] == 0u || tr->text_lens[i] > 256u) continue;
        payload_bytes += sizeof(CorpusStatsDiskRec) + (size_t)tr->text_lens[i];
    }
    uint8_t *payload = payload_bytes ? (uint8_t *)malloc(payload_bytes) : NULL;
    if (payload_bytes > 0u && !payload) {
        rs->stats_result_free(tr);
        return -1;
    }
    size_t off = 0u;
    uint32_t n_written = 0u;
    for (size_t i = 0; i < tr->count; i++) {
        uint64_t ln = tr->text_lens[i];
        if (ln == 0u || ln > 256u) continue;
        CorpusStatsDiskRec rec;
        rec.term_len = (uint32_t)ln;
        rec.reserved = 0u;
        rec.freq     = tr->freqs[i];
        memcpy(payload + off, &rec, sizeof(rec));
        off += sizeof(rec);
        memcpy(payload + off, tr->text_buf + tr->text_offs[i], (size_t)ln);
        off += (size_t)ln;
        n_written++;
    }
    rs->stats_result_free(tr);

    CorpusStatsDiskHdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic         = TRIPI_CORPUS_STATS_MAGIC;
    hdr.version       = TRIPI_CORPUS_STATS_VERSION;
    hdr.n_terms       = n_written;
    hdr.payload_fnv64 = payload_bytes ? fnv1a_bytes64(payload, off) : fnv1a_bytes64("", 0u);

    char path[1152], tmp[1216];
    int pn = snprintf(path, sizeof(path), "%s/tripi_corpus_stats.bin", rs->db_dir);
    int tn = snprintf(tmp,  sizeof(tmp),  "%s/tripi_corpus_stats.bin.tmp.%ld",
                      rs->db_dir, (long)getpid());
    if (pn < 0 || (size_t)pn >= sizeof(path) || tn < 0 || (size_t)tn >= sizeof(tmp)) {
        free(payload);
        return -1;
    }
    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        int err = errno ? -errno : -EIO;
        free(payload);
        return err;
    }
    int saved_err = 0;
    int rc = write_all_fd(fd, &hdr, sizeof(hdr));
    if (rc != 0) saved_err = errno ? -errno : -EIO;
    if (rc == 0 && off > 0u) {
        rc = write_all_fd(fd, payload, off);
        if (rc != 0) saved_err = errno ? -errno : -EIO;
    }
    if (rc == 0 && fsync(fd) != 0) {
        rc = -1;
        saved_err = errno ? -errno : -EIO;
    }
    if (close(fd) != 0 && rc == 0) {
        rc = -1;
        saved_err = errno ? -errno : -EIO;
    }
    free(payload);
    if (rc != 0) { unlink(tmp); return saved_err ? saved_err : -EIO; }
    if (rename(tmp, path) != 0) {
        int err = errno ? -errno : -EIO;
        unlink(tmp);
        return err;
    }
    return 0;
}

static int corpus_stats_load_locked(TriPiRecallStore *rs) {
    if (!rs || !rs->corpus_stats || !rs->db_dir[0] || !rs->stats_import_counts) return 0;
    char path[1152];
    int pn = snprintf(path, sizeof(path), "%s/tripi_corpus_stats.bin", rs->db_dir);
    if (pn < 0 || (size_t)pn >= sizeof(path)) return -1;

    int fd = open(path, O_RDONLY);
    if (fd < 0) return (errno == ENOENT) ? 0 : -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(CorpusStatsDiskHdr)) {
        close(fd);
        return -1;
    }
    CorpusStatsDiskHdr hdr;
    if (read_all_fd(fd, &hdr, sizeof(hdr)) != 0 ||
        hdr.magic != TRIPI_CORPUS_STATS_MAGIC || hdr.version != TRIPI_CORPUS_STATS_VERSION ||
        hdr.n_terms > TRIPI_CORPUS_STATS_MAX_TERMS) {
        close(fd);
        return -1;
    }
    uint64_t payload_u64 = (uint64_t)st.st_size - (uint64_t)sizeof(hdr);
    if (payload_u64 > (uint64_t)256u * 1024u * 1024u) {
        close(fd);
        return -1;
    }
    size_t payload_bytes = (size_t)payload_u64;
    uint8_t *payload = payload_bytes ? (uint8_t *)malloc(payload_bytes) : NULL;
    if (payload_bytes > 0u && !payload) {
        close(fd);
        return -1;
    }
    if (payload_bytes > 0u && read_all_fd(fd, payload, payload_bytes) != 0) {
        free(payload);
        close(fd);
        return -1;
    }
    close(fd);

    uint64_t expect_fnv = payload_bytes ? fnv1a_bytes64(payload, payload_bytes) : fnv1a_bytes64("", 0u);
    if (expect_fnv != hdr.payload_fnv64) {
        free(payload);
        return -1;
    }
    if (hdr.n_terms == 0u) {
        free(payload);
        return 0;
    }

    uint64_t *offs  = (uint64_t *)malloc((size_t)hdr.n_terms * sizeof(uint64_t));
    uint64_t *lens  = (uint64_t *)malloc((size_t)hdr.n_terms * sizeof(uint64_t));
    uint64_t *freqs = (uint64_t *)malloc((size_t)hdr.n_terms * sizeof(uint64_t));
    if (!offs || !lens || !freqs) {
        free(offs); free(lens); free(freqs); free(payload);
        return -1;
    }
    size_t off = 0u;
    size_t valid_cnt = 0u;
    for (uint32_t i = 0u; i < hdr.n_terms; i++) {
        if (off + sizeof(CorpusStatsDiskRec) > payload_bytes) {
            free(offs); free(lens); free(freqs); free(payload);
            return -1;
        }
        CorpusStatsDiskRec rec;
        memcpy(&rec, payload + off, sizeof(rec));
        off += sizeof(rec);
        if (rec.term_len == 0u || rec.term_len > 256u || off + (size_t)rec.term_len > payload_bytes) {
            free(offs); free(lens); free(freqs); free(payload);
            return -1;
        }
        offs[valid_cnt]  = (uint64_t)off;
        lens[valid_cnt]  = (uint64_t)rec.term_len;
        freqs[valid_cnt] = rec.freq;
        off += (size_t)rec.term_len;
        valid_cnt++;
    }
    int32_t irc = rs->stats_import_counts(rs->corpus_stats, payload, payload_bytes,
                                          offs, lens, freqs, valid_cnt);
    free(offs); free(lens); free(freqs); free(payload);
    return (irc == 0) ? 0 : -1;
}

bool tripi_recall_parse_chunk_header(
    const char *text, size_t text_len,
    char *out_doc_id, size_t doc_cap,
    int32_t *out_line_start, int32_t *out_line_end
) {
    if (!text || text_len < 6u || text[0] != '[') return false;
    size_t scan = (text_len < 256u) ? text_len : 256u;
    const char *nl = (const char *)memchr(text, '\n', scan);
    size_t hdr_end = nl ? (size_t)(nl - text) : text_len;
    if (hdr_end > 0 && text[hdr_end - 1u] == '\r') hdr_end--;
    if (hdr_end < 6u || text[hdr_end - 1u] != ']') return false;

    /* Scan backwards from ']' for ":L<digits>-L<digits>]" so doc_ids containing ':' work cleanly */
    size_t p = hdr_end - 1u; /* points at ']' */
    size_t le_end = p;
    while (p > 1u && isdigit((unsigned char)text[p - 1u])) p--;
    if (p == le_end || p < 3u || text[p - 1u] != 'L' || text[p - 2u] != '-') return false;
    int64_t le = 0;
    for (size_t k = p; k < le_end; k++) {
        le = le * 10 + (text[k] - '0');
        if (le > INT32_MAX) return false;
    }
    p -= 2u; /* points at '-' */
    size_t ls_end = p;
    while (p > 1u && isdigit((unsigned char)text[p - 1u])) p--;
    if (p == ls_end || p < 3u || text[p - 1u] != 'L' || text[p - 2u] != ':') return false;
    int64_t ls = 0;
    for (size_t k = p; k < ls_end; k++) {
        ls = ls * 10 + (text[k] - '0');
        if (ls > INT32_MAX) return false;
    }
    if (ls < 1 || le < ls) return false;

    size_t doc_end = p - 2u; /* points at ':' */
    if (doc_end <= 1u) return false;
    size_t doc_len = doc_end - 1u;

    if (out_doc_id && doc_cap > 0u) {
        size_t cp = (doc_len < doc_cap - 1u) ? doc_len : (doc_cap - 1u);
        memcpy(out_doc_id, text + 1u, cp);
        out_doc_id[cp] = '\0';
    }
    if (out_line_start) *out_line_start = (int32_t)ls;
    if (out_line_end)   *out_line_end   = (int32_t)le;
    return true;
}

static void meta_push(TriPiRecallStore *rs, const ChunkMeta *m) {
    if (rs->n_metas >= rs->cap_metas) {
        size_t nc = rs->cap_metas ? (rs->cap_metas * 2u) : 256u;
        ChunkMeta *nm = (ChunkMeta *)realloc(rs->metas, nc * sizeof(ChunkMeta));
        if (!nm) return;
        rs->metas     = nm;
        rs->cap_metas = nc;
    }
    rs->metas[rs->n_metas++] = *m;
}

static const ChunkMeta *meta_find(const TriPiRecallStore *rs, int64_t cid) {
    if (!rs || !rs->metas || rs->n_metas == 0) return NULL;
    if (cid >= 0 && (size_t)cid < rs->n_metas && rs->metas[cid].chunk_id == cid) return &rs->metas[cid];
    for (size_t i = 0; i < rs->n_metas; i++) {
        if (rs->metas[i].chunk_id == cid) return &rs->metas[i];
    }
    return NULL;
}

/* ============================================================================
 * 4. Store Open / Close / Ingest / Query
 * ============================================================================ */
static bool file_exists(const char *p) {
    struct stat st;
    return (p && p[0] && stat(p, &st) == 0 && S_ISREG(st.st_mode));
}

static bool dir_is_nonempty(const char *dir) {
    DIR *d = opendir(dir);
    if (!d) return false;
    struct dirent *e;
    bool any = false;
    while ((e = readdir(d)) != NULL) {
        if (strcmp(e->d_name, ".") != 0 && strcmp(e->d_name, "..") != 0) {
            any = true;
            break;
        }
    }
    closedir(d);
    return any;
}

static void rm_rf_dir(const char *path) {
    DIR *d = opendir(path);
    if (!d) return;
    struct dirent *e;
    char child[1536];
    while ((e = readdir(d)) != NULL) {
        if (strcmp(e->d_name, ".") == 0 || strcmp(e->d_name, "..") == 0) continue;
        int n = snprintf(child, sizeof(child), "%s/%s", path, e->d_name);
        if (n < 0 || (size_t)n >= sizeof(child)) continue;
        struct stat st;
        if (lstat(child, &st) == 0 && S_ISDIR(st.st_mode)) rm_rf_dir(child);
        else unlink(child);
    }
    closedir(d);
    rmdir(path);
}

static int mkdir_p(const char *dir) {
    char tmp[1408];
    int n = snprintf(tmp, sizeof(tmp), "%s", dir);
    if (n < 0 || (size_t)n >= sizeof(tmp)) return -1;
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            mkdir(tmp, 0755);
            *p = '/';
        }
    }
    return (mkdir(tmp, 0755) == 0 || errno == EEXIST) ? 0 : -1;
}

/* ============================================================================
 * 4a. R2 Checksummed Scope Binding & Scope Partition Registry Persistence
 * ============================================================================ */
#define TRIPI_SCOPE_BIND_MAGIC 0x31425354u /* "TSB1" */
#define TRIPI_SCOPE_BIND_VER   1u
#define TRIPI_SCOPE_REG_MAGIC  0x31535254u /* "TRS1" */
#define TRIPI_SCOPE_REG_VER    1u

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t mode;
    uint32_t reserved;
    uint64_t epoch;
    char     scope_key[36];
    char     tenant_id[64];
    char     conv_id[128];
    uint64_t payload_fnv64;
} ScopeBindDisk;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t n_entries;
    uint32_t reserved;
    uint64_t next_epoch;
    uint64_t payload_fnv64;
} ScopeRegHdrDisk;

typedef struct {
    uint32_t mode;
    uint32_t reserved;
    uint64_t epoch;
    char     scope_key[36];
    char     tenant_id[64];
    char     conv_id[128];
} ScopeRegEntryDisk;

_Static_assert(sizeof(ScopeBindDisk) == 260u || sizeof(ScopeBindDisk) == 264u,
               "ScopeBindDisk expected fixed layout");
_Static_assert(sizeof(ScopeRegHdrDisk) == 32u, "ScopeRegHdrDisk must be 32 bytes");
_Static_assert(sizeof(ScopeRegEntryDisk) == 248u || sizeof(ScopeRegEntryDisk) == 244u,
               "ScopeRegEntryDisk expected fixed layout");

static int scope_bind_save(const char *part_dir, const TriPiRecallScope *sc,
                           const char *scope_key, uint64_t epoch) {
    if (!part_dir || !sc || !scope_key) return -1;
    ScopeBindDisk rec;
    memset(&rec, 0, sizeof(rec));
    rec.magic   = TRIPI_SCOPE_BIND_MAGIC;
    rec.version = TRIPI_SCOPE_BIND_VER;
    rec.mode    = (uint32_t)sc->mode;
    rec.epoch   = epoch;
    snprintf(rec.scope_key, sizeof(rec.scope_key), "%s", scope_key);
    snprintf(rec.tenant_id, sizeof(rec.tenant_id), "%s", sc->tenant_id);
    snprintf(rec.conv_id,   sizeof(rec.conv_id),   "%s", sc->conv_id);
    rec.payload_fnv64 = fnv1a_bytes64(&rec, offsetof(ScopeBindDisk, payload_fnv64));

    char path[1408], tmp[1472];
    int pn = snprintf(path, sizeof(path), "%s/tripi_scope_bind.bin", part_dir);
    int tn = snprintf(tmp,  sizeof(tmp),  "%s/tripi_scope_bind.bin.tmp.%ld",
                      part_dir, (long)getpid());
    if (pn < 0 || (size_t)pn >= sizeof(path) || tn < 0 || (size_t)tn >= sizeof(tmp)) return -1;

    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return -1;
    int rc = write_all_fd(fd, &rec, sizeof(rec));
    if (rc == 0 && fsync(fd) != 0) rc = -1;
    if (close(fd) != 0) rc = -1;
    if (rc != 0) { unlink(tmp); return -1; }
    if (rename(tmp, path) != 0) { unlink(tmp); return -1; }
    return 0;
}

static bool scope_bind_verify(const char *part_dir, const TriPiRecallScope *sc,
                              const char *scope_key, uint64_t epoch) {
    if (!part_dir || !sc || !scope_key) return false;
    char path[1408];
    int pn = snprintf(path, sizeof(path), "%s/tripi_scope_bind.bin", part_dir);
    if (pn < 0 || (size_t)pn >= sizeof(path)) return false;

    int fd = open(path, O_RDONLY);
    if (fd < 0) return false;
    ScopeBindDisk rec;
    memset(&rec, 0, sizeof(rec));
    int rc = read_all_fd(fd, &rec, sizeof(rec));
    close(fd);
    if (rc != 0) return false;
    if (rec.magic != TRIPI_SCOPE_BIND_MAGIC || rec.version != TRIPI_SCOPE_BIND_VER) return false;
    uint64_t expect_fnv = fnv1a_bytes64(&rec, offsetof(ScopeBindDisk, payload_fnv64));
    if (rec.payload_fnv64 != expect_fnv) return false;
    rec.scope_key[sizeof(rec.scope_key) - 1u] = '\0';
    rec.tenant_id[sizeof(rec.tenant_id) - 1u] = '\0';
    rec.conv_id[sizeof(rec.conv_id) - 1u]     = '\0';
    if (rec.mode != (uint32_t)sc->mode || rec.epoch != epoch) return false;
    if (strcmp(rec.scope_key, scope_key) != 0) return false;
    if (strcmp(rec.tenant_id, sc->tenant_id) != 0) return false;
    if (strcmp(rec.conv_id, sc->conv_id) != 0) return false;
    return true;
}

static int scope_registry_save_locked(TriPiRecallStore *rs) {
    if (!rs || rs->is_partition || !rs->db_dir[0]) return 0;
    char sdir[1152], path[1216], tmp[1280];
    int dn = snprintf(sdir, sizeof(sdir), "%s/scopes", rs->db_dir);
    int pn = snprintf(path, sizeof(path), "%s/scopes/registry.bin", rs->db_dir);
    int tn = snprintf(tmp,  sizeof(tmp),  "%s/scopes/registry.bin.tmp.%ld",
                      rs->db_dir, (long)getpid());
    if (dn < 0 || (size_t)dn >= sizeof(sdir) ||
        pn < 0 || (size_t)pn >= sizeof(path) ||
        tn < 0 || (size_t)tn >= sizeof(tmp)) return -1;

    if (mkdir_p(sdir) != 0) return -1;

    size_t n_act = 0;
    for (size_t i = 0; i < rs->n_scopes; i++) {
        if (rs->scopes[i] && rs->scopes[i]->active_in_reg && !rs->scopes[i]->deleted) n_act++;
    }
    if (n_act > TRIPI_RECALL_MAX_SCOPES) n_act = TRIPI_RECALL_MAX_SCOPES;

    size_t pay_bytes = n_act * sizeof(ScopeRegEntryDisk);
    ScopeRegEntryDisk *ents = n_act ? (ScopeRegEntryDisk *)calloc(n_act, sizeof(ScopeRegEntryDisk)) : NULL;
    if (n_act > 0 && !ents) return -1;

    size_t w = 0;
    for (size_t i = 0; i < rs->n_scopes && w < n_act; i++) {
        const ScopePartition *p = rs->scopes[i];
        if (!p || !p->active_in_reg || p->deleted) continue;
        ents[w].mode  = (uint32_t)p->scope.mode;
        ents[w].epoch = p->epoch;
        snprintf(ents[w].scope_key, sizeof(ents[w].scope_key), "%s", p->scope_key);
        snprintf(ents[w].tenant_id, sizeof(ents[w].tenant_id), "%s", p->scope.tenant_id);
        snprintf(ents[w].conv_id,   sizeof(ents[w].conv_id),   "%s", p->scope.conv_id);
        w++;
    }

    ScopeRegHdrDisk hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic         = TRIPI_SCOPE_REG_MAGIC;
    hdr.version       = TRIPI_SCOPE_REG_VER;
    hdr.n_entries     = (uint32_t)w;
    hdr.next_epoch    = rs->next_scope_epoch;
    hdr.payload_fnv64 = pay_bytes ? fnv1a_bytes64(ents, pay_bytes) : fnv1a_bytes64("", 0);

    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
        int err = errno ? -errno : -EIO;
        free(ents);
        return err;
    }
    int saved_err = 0;
    int rc = write_all_fd(fd, &hdr, sizeof(hdr));
    if (rc != 0) saved_err = errno ? -errno : -EIO;
    if (rc == 0 && pay_bytes > 0) {
        rc = write_all_fd(fd, ents, pay_bytes);
        if (rc != 0) saved_err = errno ? -errno : -EIO;
    }
    if (rc == 0 && fsync(fd) != 0) {
        rc = -1;
        saved_err = errno ? -errno : -EIO;
    }
    if (close(fd) != 0 && rc == 0) {
        rc = -1;
        saved_err = errno ? -errno : -EIO;
    }
    free(ents);
    if (rc != 0) { unlink(tmp); return saved_err ? saved_err : -EIO; }
    if (rename(tmp, path) != 0) {
        int err = errno ? -errno : -EIO;
        unlink(tmp);
        return err;
    }
    rs->scopes_dirty = false;
    return 0;
}

static int scope_registry_load_unlocked(TriPiRecallStore *rs) {
    if (!rs || rs->is_partition || !rs->db_dir[0]) return 0;
    char path[1216];
    int pn = snprintf(path, sizeof(path), "%s/scopes/registry.bin", rs->db_dir);
    if (pn < 0 || (size_t)pn >= sizeof(path)) return -1;

    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        if (errno == ENOENT) return 0;
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(ScopeRegHdrDisk)) {
        close(fd);
        return -1;
    }
    ScopeRegHdrDisk hdr;
    if (read_all_fd(fd, &hdr, sizeof(hdr)) != 0) {
        close(fd);
        return -1;
    }
    if (hdr.magic != TRIPI_SCOPE_REG_MAGIC || hdr.version != TRIPI_SCOPE_REG_VER ||
        hdr.n_entries > TRIPI_RECALL_MAX_SCOPES) {
        close(fd);
        return -1;
    }
    uint64_t exp_pay = (uint64_t)hdr.n_entries * (uint64_t)sizeof(ScopeRegEntryDisk);
    uint64_t got_pay = (uint64_t)st.st_size - (uint64_t)sizeof(hdr);
    if (got_pay != exp_pay) {
        close(fd);
        return -1;
    }
    ScopeRegEntryDisk *ents = hdr.n_entries
        ? (ScopeRegEntryDisk *)malloc((size_t)exp_pay) : NULL;
    if (hdr.n_entries > 0 && !ents) { close(fd); return -1; }
    if (hdr.n_entries > 0 && read_all_fd(fd, ents, (size_t)exp_pay) != 0) {
        free(ents);
        close(fd);
        return -1;
    }
    close(fd);

    uint64_t got_fnv = exp_pay ? fnv1a_bytes64(ents, (size_t)exp_pay) : fnv1a_bytes64("", 0);
    if (got_fnv != hdr.payload_fnv64) {
        free(ents);
        return -1;
    }

    rs->next_scope_epoch = hdr.next_epoch;
    for (uint32_t i = 0; i < hdr.n_entries; i++) {
        TriPiRecallScope sc;
        memset(&sc, 0, sizeof(sc));
        sc.mode = (TriPiRecallScopeMode)ents[i].mode;
        ents[i].tenant_id[sizeof(ents[i].tenant_id) - 1u] = '\0';
        ents[i].conv_id[sizeof(ents[i].conv_id) - 1u]     = '\0';
        ents[i].scope_key[sizeof(ents[i].scope_key) - 1u] = '\0';
        snprintf(sc.tenant_id, sizeof(sc.tenant_id), "%s", ents[i].tenant_id);
        snprintf(sc.conv_id,   sizeof(sc.conv_id),   "%s", ents[i].conv_id);
        if (!tripi_recall_scope_is_private(&sc) || !tripi_recall_scope_validate(&sc)) continue;

        char derived[TRIPI_RECALL_SCOPE_KEY_LEN];
        if (tripi_recall_scope_derive_key(&sc, derived) != 0) continue;
        if (strcmp(derived, ents[i].scope_key) != 0) continue;

        char pdir[1280];
        int dn = snprintf(pdir, sizeof(pdir), "%s/scopes/%s_%llu",
                          rs->db_dir, derived, (unsigned long long)ents[i].epoch);
        if (dn < 0 || (size_t)dn >= sizeof(pdir)) continue;
        if (!scope_bind_verify(pdir, &sc, derived, ents[i].epoch)) continue;

        if (rs->n_scopes >= rs->cap_scopes) {
            size_t nc = rs->cap_scopes ? (rs->cap_scopes * 2u) : 16u;
            if (nc > TRIPI_RECALL_MAX_SCOPES) nc = TRIPI_RECALL_MAX_SCOPES;
            ScopePartition **ns = (ScopePartition **)realloc(rs->scopes, nc * sizeof(ScopePartition *));
            if (!ns) break;
            rs->scopes     = ns;
            rs->cap_scopes = nc;
        }
        ScopePartition *part = (ScopePartition *)calloc(1, sizeof(ScopePartition));
        if (!part) break;
        part->scope = sc;
        memcpy(part->scope_key, derived, sizeof(part->scope_key));
        part->epoch = ents[i].epoch;
        snprintf(part->part_dir, sizeof(part->part_dir), "%s", pdir);
        atomic_init(&part->refcount, 1);
        part->active_in_reg = true;
        rs->scopes[rs->n_scopes++] = part;
        if (ents[i].epoch >= rs->next_scope_epoch) rs->next_scope_epoch = ents[i].epoch + 1u;
    }
    free(ents);
    return 0;
}

static void scope_part_release(ScopePartition *part) {
    if (!part) return;
    if (atomic_fetch_sub_explicit(&part->refcount, 1, memory_order_acq_rel) == 1) {
        if (part->store) {
            if (part->deleted) {
                pthread_rwlock_wrlock(&part->store->lock);
                part->store->meta_dirty  = false;
                part->store->table_dirty = false;
                pthread_rwlock_unlock(&part->store->lock);
            }
            tripi_recall_store_close(part->store);
            part->store = NULL;
        }
        if (part->deleted && part->part_dir[0]) {
            rm_rf_dir(part->part_dir);
        }
        free(part);
    }
}

static bool resolve_mongrel_path(const char *override_path, char *out, size_t cap) {
    if (file_exists(override_path)) { snprintf(out, cap, "%s", override_path); return true; }
    const char *env = getenv("TRIPI_MONGRELDB_LIB");
    if (file_exists(env)) { snprintf(out, cap, "%s", env); return true; }
    char exe[1024], cand[1280];
    if (tripi_exe_dir(exe, sizeof(exe)) == 0) {
        static const char *EXE_RELS[] = {
            "libmongreldb.so",
            "../lib/libmongreldb.so",
            "../vendor/mongreldb/libmongreldb.so",
            "../vendor/mongreldb/lib/libmongreldb.so",
            "../vendor/mongreldb/mongreldb-native/lib/libmongreldb.so",
        };
        for (size_t i = 0; i < sizeof(EXE_RELS) / sizeof(EXE_RELS[0]); i++) {
            int cn = snprintf(cand, sizeof(cand), "%s/%s", exe, EXE_RELS[i]);
            if (cn > 0 && (size_t)cn < sizeof(cand) && file_exists(cand)) {
                snprintf(out, cap, "%s", cand);
                return true;
            }
        }
    }
    static const char *CANDS[] = {
        TRIPI_INSTALL_LIBDIR "/libmongreldb.so",
        "/usr/local/lib/libmongreldb.so",
    };
    for (size_t i = 0; i < sizeof(CANDS) / sizeof(CANDS[0]); i++) {
        if (file_exists(CANDS[i])) {
            return (tripi_copy_str(out, cap, CANDS[i]) == 0);
        }
    }
    return false;
}

static TriPiRecallStore *recall_store_open_internal(
    const char *db_dir,
    const char *lib_dir,
    const char *mongrel_lib_path,
    bool overwrite,
    int embed_dim,
    const char *embed_gguf_path,
    bool is_partition,
    const TriPiRecallScope *bound_scope_opt,
    const char *bound_scope_key_opt,
    TriPiRecallStore *parent_opt
) {
    if (!db_dir || !db_dir[0]) return NULL;
    bool self_mdb = (mongrel_lib_path && strcmp(mongrel_lib_path, "@self") == 0);
    char mdb_path[1280];
    mdb_path[0] = '\0';
    const char *eff_mdb_path = "libmongreldb.so";
    if (self_mdb) {
        eff_mdb_path = "@self";
    } else if (resolve_mongrel_path(mongrel_lib_path, mdb_path, sizeof(mdb_path))) {
        eff_mdb_path = mdb_path;
    }

    TriPiRecallStore *rs = (TriPiRecallStore *)calloc(1, sizeof(TriPiRecallStore));
    if (!rs) return NULL;
    pthread_rwlock_init(&rs->lock, NULL);
    rs->is_partition   = is_partition;
    rs->dl_mdb_is_self = self_mdb;
    if (!is_partition) {
        pthread_mutex_init(&rs->scope_mu, NULL);
        rs->scope_mu_init = true;
        rs->bound_scope = tripi_recall_scope_repo();
    } else if (bound_scope_opt && bound_scope_key_opt) {
        rs->bound_scope = *bound_scope_opt;
        snprintf(rs->bound_scope_key, sizeof(rs->bound_scope_key), "%s", bound_scope_key_opt);
    }
    rs->embed_dim = (embed_dim > 0) ? embed_dim : 0;
    rs->df_cap    = DF_BUCKETS_INIT;
    rs->df_used   = 0u;
    rs->df_tab    = (DfSlot *)calloc(rs->df_cap, sizeof(DfSlot));

    /* Optional external libmongreldb.so remains dynamically loaded; in-tree
     * libtripi_recall.so uses centralized typed binding (R4b). */
    rs->dl_mdb = self_mdb
               ? dlopen(NULL, RTLD_NOW | RTLD_LOCAL)
               : dlopen(eff_mdb_path, RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
    TriPiRecallOps rops;
    char rerr[256] = {0};
    int rbind_rc = tripi_bind_recall_ops(lib_dir, &rops, rerr, sizeof(rerr));
    rs->dl_tr = rops.dl;
    if (!rs->dl_mdb || rbind_rc != 0 || !rs->df_tab) {
        fprintf(stderr, "[tripi_recall_plan] load failed (%s): %s\n",
                eff_mdb_path, rbind_rc != 0 ? rerr : dlerror());
        tripi_recall_store_close(rs);
        return NULL;
    }

    fn_mdb_create_t              mdb_create        = (fn_mdb_create_t)dlsym(rs->dl_mdb, "mongreldb_create");
    fn_mdb_open_t                mdb_open          = (fn_mdb_open_t)dlsym(rs->dl_mdb, "mongreldb_open");
    fn_mdb_set_hist_t            mdb_set_hist      = (fn_mdb_set_hist_t)dlsym(rs->dl_mdb, "mongreldb_database_set_history_retention_epochs");
    fn_mdb_schema_begin_t        mdb_s_begin       = (fn_mdb_schema_begin_t)dlsym(rs->dl_mdb, "mongreldb_schema_begin");
    fn_mdb_schema_add_col_t      mdb_s_add_col     = (fn_mdb_schema_add_col_t)dlsym(rs->dl_mdb, "mongreldb_schema_add_column");
    fn_mdb_schema_add_idx_t      mdb_s_add_idx     = (fn_mdb_schema_add_idx_t)dlsym(rs->dl_mdb, "mongreldb_schema_add_index");
    fn_mdb_schema_add_idx_v4_t   mdb_s_add_idx_v4  = (fn_mdb_schema_add_idx_v4_t)dlsym(rs->dl_mdb, "mongreldb_schema_add_index_v4");
    bool                         mdb_has_search_v2 = (dlsym(rs->dl_mdb, "mongreldb_table_search_v2") != NULL);
    fn_mdb_schema_build_t        mdb_s_build       = (fn_mdb_schema_build_t)dlsym(rs->dl_mdb, "mongreldb_schema_build");
    fn_mdb_schema_builder_free_t mdb_sb_free       = (fn_mdb_schema_builder_free_t)dlsym(rs->dl_mdb, "mongreldb_schema_builder_free");
    fn_mdb_create_table_t        mdb_create_table  = (fn_mdb_create_table_t)dlsym(rs->dl_mdb, "mongreldb_create_table");
    fn_mdb_db_table_t            mdb_db_table      = (fn_mdb_db_table_t)dlsym(rs->dl_mdb, "mongreldb_database_table");

    rs->mdb_db_close    = (fn_mdb_db_close_t)dlsym(rs->dl_mdb, "mongreldb_database_close");
    rs->mdb_db_free     = (fn_mdb_db_free_t)dlsym(rs->dl_mdb, "mongreldb_database_free");
    rs->mdb_table_free  = (fn_mdb_table_free_t)dlsym(rs->dl_mdb, "mongreldb_table_free");
    rs->mdb_table_flush = (fn_mdb_table_flush_t)dlsym(rs->dl_mdb, "mongreldb_table_flush");
    rs->mdb_table_count = (fn_mdb_table_count_t)dlsym(rs->dl_mdb, "mongreldb_table_count");
    rs->mdb_build_info  = (fn_mdb_build_info_t)dlsym(rs->dl_mdb, "mongreldb_build_info");
    rs->mdb_free_string = (fn_mdb_free_string_t)dlsym(rs->dl_mdb, "mongreldb_free_string");

    fn_tr_init_t tr_init = rops.init;
    rs->tr_free          = rops.free_idx;
    rs->tr_bulk_load     = rops.bulk_load_flat;
    rs->tr_bulk_load_v2  = rops.bulk_load_flat_v2;
    rs->tr_query_ex      = (fn_tr_query_ex_t)(void *)rops.query_flat_ex;
    rs->tr_query_v2      = (fn_tr_query_v2_t)(void *)rops.query_flat_v2;
    rs->tr_ctx_has_bm25  = rops.ctx_has_bm25;
    rs->tr_res_free      = (fn_tr_res_free_t)(void *)rops.result_free;
    rs->tr_export_df     = rops.export_df;
    rs->tr_import_df     = rops.import_df;
    rs->bm25_weight      = TRIPI_RECALL_DEFAULT_BM25_WEIGHT;
    rs->stats_create        = rops.stats_create;
    rs->stats_create_scoped = rops.stats_create_scoped;
    rs->stats_reset         = rops.stats_reset;
    rs->stats_free          = rops.stats_free;
    rs->stats_ingest_utf8   = rops.stats_ingest_utf8;
    rs->stats_import_counts = rops.stats_import_counts;
    rs->stats_term_count    = rops.stats_term_count;
    rs->stats_summary       = rops.stats_summary;
    rs->stats_result_free   = rops.stats_result_free;
    rs->stats_top_terms     = rops.stats_top_terms;
    snprintf(rs->db_dir, sizeof(rs->db_dir), "%s", db_dir);
    if (lib_dir && lib_dir[0]) snprintf(rs->lib_dir, sizeof(rs->lib_dir), "%s", lib_dir);
    snprintf(rs->mdb_lib_path, sizeof(rs->mdb_lib_path), "%s", eff_mdb_path);
    if (embed_gguf_path && embed_gguf_path[0]) {
        snprintf(rs->embed_gguf_path, sizeof(rs->embed_gguf_path), "%s", embed_gguf_path);
    }

    if (!mdb_create || !mdb_open || !rs->mdb_db_close || !rs->mdb_db_free || !mdb_s_begin || !mdb_s_add_col ||
        !mdb_s_add_idx || !mdb_s_build || !mdb_sb_free || !mdb_create_table || !mdb_db_table ||
        !rs->mdb_table_free || !rs->mdb_table_count || !tr_init || !rs->tr_free ||
        !rs->tr_bulk_load || !rs->tr_query_ex || !rs->tr_res_free) {
        fprintf(stderr, "[tripi_recall_plan] missing symbols in libmongreldb/libtripi_recall\n");
        tripi_recall_store_close(rs);
        return NULL;
    }

    if (parent_opt && parent_opt->emb_gguf) {
        rs->emb_gguf     = parent_opt->emb_gguf;
        rs->emb_tok      = parent_opt->emb_tok;
        rs->emb_tensor   = parent_opt->emb_tensor;
        rs->emb_H        = parent_opt->emb_H;
        rs->emb_borrowed = true;
    } else if (embed_gguf_path && embed_gguf_path[0] && file_exists(embed_gguf_path)) {
        rs->emb_gguf = tripi_gguf_open(embed_gguf_path);
        if (rs->emb_gguf) {
            rs->emb_tok    = tripi_tok_from_gguf(rs->emb_gguf);
            rs->emb_tensor = tripi_gguf_find_tensor(rs->emb_gguf, "token_embd.weight");
            if (rs->emb_tensor) rs->emb_H = (int)rs->emb_tensor->dims[0];
            if (rs->embed_dim == 0) rs->embed_dim = 128;
        }
    }

    if (overwrite) rm_rf_dir(db_dir);
    bool is_new = !dir_is_nonempty(db_dir);
    mkdir_p(db_dir);

    if (is_new) {
        rs->db = mdb_create(db_dir);
        if (!rs->db) { tripi_recall_store_close(rs); return NULL; }
        if (mdb_set_hist) mdb_set_hist(rs->db, 1);

        void *b = mdb_s_begin();
        mdb_string_array empty_sa = { NULL, 0 };
        bool create_bm25 = (mdb_has_search_v2 && rs->tr_bulk_load_v2 != NULL);
        mdb_column_def cols[8] = {
            { 1, "chunk_id",  MDB_TYPE_INT64,     MDB_COL_PRIMARY_KEY, 0, 0, 0, empty_sa },
            { 2, "pos_start", MDB_TYPE_INT64,     0,                   0, 0, 0, empty_sa },
            { 3, "pos_end",   MDB_TYPE_INT64,     0,                   0, 0, 0, empty_sa },
            { 4, "text",      MDB_TYPE_BYTES,     0,                   0, 0, 0, empty_sa },
            { 5, "token_ids", MDB_TYPE_BYTES,     0,                   0, 0, 0, empty_sa },
            { 6, "sparse",    MDB_TYPE_BYTES,     0,                   0, 0, 0, empty_sa },
            { 7, "embedding", MDB_TYPE_EMBEDDING, 0, (uint32_t)rs->embed_dim, 0, 0, empty_sa },
            { 8, "bm25_text", MDB_TYPE_BYTES,     MDB_COL_NULLABLE,    0, 0, 0, empty_sa },
        };
        int n_base_cols = (rs->embed_dim > 0) ? 7 : 6;
        for (int i = 0; i < n_base_cols; i++) {
            if (mdb_s_add_col(b, &cols[i]) != MDB_OK) { mdb_sb_free(b); tripi_recall_store_close(rs); return NULL; }
        }
        if (create_bm25) {
            if (mdb_s_add_col(b, &cols[7]) != MDB_OK) { mdb_sb_free(b); tripi_recall_store_close(rs); return NULL; }
        }
        mdb_index_def idxs[4] = {
            { "pos_range",  2, MDB_INDEX_LEARNED_RANGE },
            { "sparse_idx", 6, MDB_INDEX_SPARSE },
            { "text_fm",    4, MDB_INDEX_FM },
            { "ann_idx",    7, MDB_INDEX_ANN },
        };
        int n_idxs = (rs->embed_dim > 0) ? 4 : 3;
        for (int i = 0; i < n_idxs; i++) {
            if (mdb_s_add_idx(b, &idxs[i]) != MDB_OK) { mdb_sb_free(b); tripi_recall_store_close(rs); return NULL; }
        }
        if (create_bm25) {
            mdb_index_def bm25_idx = { "bm25_idx", 8, MDB_INDEX_BM25 };
            int32_t brc;
            if (mdb_s_add_idx_v4) {
                mdb_index_options_v3 bopts;
                memset(&bopts, 0, sizeof(bopts));
                bopts.struct_size = sizeof(bopts);
                bopts.version     = 3u;
                brc = mdb_s_add_idx_v4(b, &bm25_idx, &bopts);
            } else {
                brc = mdb_s_add_idx(b, &bm25_idx);
            }
            if (brc != MDB_OK) { mdb_sb_free(b); tripi_recall_store_close(rs); return NULL; }
            rs->has_bm25_index = true;
            rs->meta_dirty     = true;
        }
        void *schema = mdb_s_build(b);
        mdb_sb_free(b);
        if (!schema) { tripi_recall_store_close(rs); return NULL; }
        uint64_t tid = 0;
        int32_t rc = mdb_create_table(rs->db, "chunks", schema, &tid);
        if (rc != MDB_OK) { tripi_recall_store_close(rs); return NULL; }
    } else {
        rs->db = mdb_open(db_dir);
        if (!rs->db) { tripi_recall_store_close(rs); return NULL; }
        if (mdb_set_hist) mdb_set_hist(rs->db, 1);
    }

    rs->tbl = mdb_db_table(rs->db, "chunks");
    if (!rs->tbl) { tripi_recall_store_close(rs); return NULL; }
    uint64_t cnt = 0;
    if (rs->mdb_table_count(rs->tbl, &cnt) == MDB_OK) rs->next_cid = (int64_t)cnt;

    rs->tr_ctx = tr_init(eff_mdb_path);
    if (!rs->tr_ctx) { tripi_recall_store_close(rs); return NULL; }
    if (!is_new) {
        bool meta_loaded = false;
        (void)recall_meta_load_unlocked(rs, &meta_loaded);
        if (!meta_loaded && rs->tr_query_v2 && rs->tr_ctx_has_bm25 && rs->tr_ctx_has_bm25(rs->tr_ctx)) {
            /* Sidecar absent (e.g. unsynced or externally created store): probe whether
             * chunks has MongrelDB 0.71.0 bm25_idx on column 8 without modifying the DB. */
            tripi_recall_raw_result_t *probe = rs->tr_query_v2(
                rs->tr_ctx, rs->tbl, 4, 0,
                (const uint8_t *)"a", 1u, NULL, 0u,
                NULL, 0u, 1u, -1,
                0.0, 0.0, 1.0, 60u, 0, 0
            );
            if (probe) {
                rs->tr_res_free(probe);
                rs->has_bm25_index = true;
            }
        }
        if (!is_partition) {
            (void)scope_registry_load_unlocked(rs);
        }
    }
    if (parent_opt) {
        rs->bm25_weight  = parent_opt->bm25_weight;
        rs->bm25_enabled = (parent_opt->bm25_enabled && rs->has_bm25_index &&
                            rs->tr_query_v2 != NULL && rs->tr_ctx_has_bm25 != NULL &&
                            rs->tr_ctx_has_bm25(rs->tr_ctx) != 0);
    }
    if (parent_opt && parent_opt->corpus_stats_enabled &&
        rs->stats_create && rs->stats_free && rs->stats_ingest_utf8 &&
        rs->stats_top_terms && rs->stats_result_free && rs->stats_summary) {
        rs->corpus_stats = (rs->is_partition && rs->bound_scope_key[0] && rs->stats_create_scoped)
                         ? rs->stats_create_scoped(rs->bound_scope_key)
                         : rs->stats_create();
        if (rs->corpus_stats) {
            rs->corpus_stats_enabled = true;
            if (!is_new) (void)corpus_stats_load_locked(rs);
        }
    }
    return rs;
}

static ScopePartition *scope_part_acquire(
    TriPiRecallStore *rs,
    const TriPiRecallScope *scope,
    bool create_if_missing,
    int *out_err_opt
) {
    if (out_err_opt) *out_err_opt = 0;
    if (!rs || rs->is_partition || !tripi_recall_scope_is_private(scope) ||
        !tripi_recall_scope_validate(scope)) {
        if (out_err_opt) *out_err_opt = -EINVAL;
        return NULL;
    }
    char key[TRIPI_RECALL_SCOPE_KEY_LEN];
    if (tripi_recall_scope_derive_key(scope, key) != 0) {
        if (out_err_opt) *out_err_opt = -EINVAL;
        return NULL;
    }

    pthread_mutex_lock(&rs->scope_mu);
    for (size_t i = 0; i < rs->n_scopes; i++) {
        ScopePartition *p = rs->scopes[i];
        if (!p || p->deleted || !p->active_in_reg) continue;
        if (strcmp(p->scope_key, key) == 0 && p->scope.mode == scope->mode &&
            strcmp(p->scope.tenant_id, scope->tenant_id) == 0 &&
            strcmp(p->scope.conv_id, scope->conv_id) == 0) {
            if (!p->store) {
                /* Lazy reopen after store restart: verify on-disk scope binding before opening. */
                if (!scope_bind_verify(p->part_dir, &p->scope, p->scope_key, p->epoch)) {
                    if (out_err_opt) *out_err_opt = -EIO;
                    pthread_mutex_unlock(&rs->scope_mu);
                    return NULL;
                }
                p->store = recall_store_open_internal(
                    p->part_dir,
                    rs->lib_dir[0] ? rs->lib_dir : NULL,
                    rs->mdb_lib_path[0] ? rs->mdb_lib_path : NULL,
                    false,
                    rs->embed_dim,
                    rs->embed_gguf_path[0] ? rs->embed_gguf_path : NULL,
                    true,
                    &p->scope,
                    p->scope_key,
                    rs
                );
                if (!p->store) {
                    if (out_err_opt) *out_err_opt = -EIO;
                    pthread_mutex_unlock(&rs->scope_mu);
                    return NULL;
                }
            }
            atomic_fetch_add_explicit(&p->refcount, 1, memory_order_relaxed);
            pthread_mutex_unlock(&rs->scope_mu);
            return p;
        }
    }

    if (!create_if_missing) {
        if (out_err_opt) *out_err_opt = -ENOENT;
        pthread_mutex_unlock(&rs->scope_mu);
        return NULL;
    }
    if (rs->n_scopes >= TRIPI_RECALL_MAX_SCOPES) {
        if (out_err_opt) *out_err_opt = -ENOSPC;
        pthread_mutex_unlock(&rs->scope_mu);
        return NULL;
    }

    uint64_t epoch = ++rs->next_scope_epoch;
    char pdir[1280];
    int dn = snprintf(pdir, sizeof(pdir), "%s/scopes/%s_%llu",
                      rs->db_dir, key, (unsigned long long)epoch);
    if (dn < 0 || (size_t)dn >= sizeof(pdir)) {
        if (out_err_opt) *out_err_opt = -ENAMETOOLONG;
        pthread_mutex_unlock(&rs->scope_mu);
        return NULL;
    }

    TriPiRecallStore *child = recall_store_open_internal(
        pdir,
        rs->lib_dir[0] ? rs->lib_dir : NULL,
        rs->mdb_lib_path[0] ? rs->mdb_lib_path : NULL,
        true,
        rs->embed_dim,
        rs->embed_gguf_path[0] ? rs->embed_gguf_path : NULL,
        true,
        scope,
        key,
        rs
    );
    if (!child) {
        if (out_err_opt) *out_err_opt = -EIO;
        pthread_mutex_unlock(&rs->scope_mu);
        return NULL;
    }
    if (scope_bind_save(pdir, scope, key, epoch) != 0) {
        tripi_recall_store_close(child);
        rm_rf_dir(pdir);
        if (out_err_opt) *out_err_opt = -EIO;
        pthread_mutex_unlock(&rs->scope_mu);
        return NULL;
    }

    if (rs->n_scopes >= rs->cap_scopes) {
        size_t nc = rs->cap_scopes ? (rs->cap_scopes * 2u) : 16u;
        if (nc > TRIPI_RECALL_MAX_SCOPES) nc = TRIPI_RECALL_MAX_SCOPES;
        ScopePartition **ns = (ScopePartition **)realloc(rs->scopes, nc * sizeof(ScopePartition *));
        if (!ns) {
            tripi_recall_store_close(child);
            rm_rf_dir(pdir);
            if (out_err_opt) *out_err_opt = -ENOMEM;
            pthread_mutex_unlock(&rs->scope_mu);
            return NULL;
        }
        rs->scopes     = ns;
        rs->cap_scopes = nc;
    }

    ScopePartition *part = (ScopePartition *)calloc(1, sizeof(ScopePartition));
    if (!part) {
        tripi_recall_store_close(child);
        rm_rf_dir(pdir);
        if (out_err_opt) *out_err_opt = -ENOMEM;
        pthread_mutex_unlock(&rs->scope_mu);
        return NULL;
    }
    part->scope = *scope;
    part->scope.allow_repo = false;
    memcpy(part->scope_key, key, sizeof(part->scope_key));
    part->epoch = epoch;
    snprintf(part->part_dir, sizeof(part->part_dir), "%s", pdir);
    part->store = child;
    /* refcount = 2: 1 owned by rs->scopes[], 1 returned to caller */
    atomic_init(&part->refcount, 2);
    part->active_in_reg = true;
    rs->scopes[rs->n_scopes++] = part;
    rs->scopes_dirty = true;
    (void)scope_registry_save_locked(rs);

    pthread_mutex_unlock(&rs->scope_mu);
    return part;
}

TriPiRecallStore *tripi_recall_store_open_ex(
    const char *db_dir,
    const char *lib_dir,
    const char *mongrel_lib_path,
    bool overwrite,
    int embed_dim,
    const char *embed_gguf_path
) {
    return recall_store_open_internal(
        db_dir, lib_dir, mongrel_lib_path, overwrite, embed_dim, embed_gguf_path,
        false, NULL, NULL, NULL);
}

static int recall_store_sync_single(TriPiRecallStore *rs) {
    if (!rs) return -EINVAL;
    pthread_rwlock_wrlock(&rs->lock);
    int rc = 0;
    if (rs->table_dirty && rs->mdb_table_flush) {
        if (rs->mdb_table_flush(rs->tbl) == MDB_OK) {
            rs->table_dirty = false;
        } else {
            rc = -EIO;
        }
    }
    if (rs->meta_dirty && rs->db_dir[0]) {
        int mrc = recall_meta_save_locked(rs);
        if (mrc == 0) rs->meta_dirty = false;
        else if (rc == 0) rc = mrc;
    }
    if (rs->corpus_stats_enabled && rs->corpus_stats_dirty && rs->db_dir[0]) {
        int src = corpus_stats_save_locked(rs);
        if (src == 0) rs->corpus_stats_dirty = false;
        else if (rc == 0) rc = src;
    }
    pthread_rwlock_unlock(&rs->lock);
    return rc;
}

int tripi_recall_plan_sync_all(TriPiRecallStore *rs) {
    if (!rs) return -EINVAL;
    int rc = recall_store_sync_single(rs);
    if (!rs->is_partition && rs->scope_mu_init) {
        /* Snapshot refs under scope_mu, then sync each partition without holding scope_mu */
        ScopePartition **snap = NULL;
        size_t n_snap = 0;
        pthread_mutex_lock(&rs->scope_mu);
        if (rs->scopes_dirty) {
            int rrc = scope_registry_save_locked(rs);
            if (rrc != 0 && rc == 0) rc = rrc;
        }
        if (rs->n_scopes > 0) {
            snap = (ScopePartition **)malloc(rs->n_scopes * sizeof(ScopePartition *));
            if (snap) {
                for (size_t i = 0; i < rs->n_scopes; i++) {
                    ScopePartition *p = rs->scopes[i];
                    if (p && !p->deleted && p->store) {
                        atomic_fetch_add_explicit(&p->refcount, 1, memory_order_relaxed);
                        snap[n_snap++] = p;
                    }
                }
            } else if (rc == 0) {
                rc = -ENOMEM;
            }
        }
        pthread_mutex_unlock(&rs->scope_mu);
        for (size_t i = 0; i < n_snap; i++) {
            int prc = recall_store_sync_single(snap[i]->store);
            if (prc != 0 && rc == 0) rc = prc;
            scope_part_release(snap[i]);
        }
        free(snap);
    }
    return rc;
}

int tripi_recall_store_sync(TriPiRecallStore *rs) {
    return tripi_recall_plan_sync_all(rs);
}

TriPiRecallStore *tripi_recall_store_open(
    const char *db_dir,
    const char *lib_dir,
    const char *mongrel_lib_path,
    bool overwrite
) {
    return tripi_recall_store_open_ex(db_dir, lib_dir, mongrel_lib_path, overwrite, 0, NULL);
}

void tripi_recall_store_close(TriPiRecallStore *rs) {
    if (!rs) return;
    if (!rs->is_partition && rs->scope_mu_init) {
        (void)tripi_recall_plan_sync_all(rs);
        pthread_mutex_lock(&rs->scope_mu);
        ScopePartition **parts = rs->scopes;
        size_t n_parts = rs->n_scopes;
        rs->scopes   = NULL;
        rs->n_scopes = 0;
        rs->cap_scopes = 0;
        pthread_mutex_unlock(&rs->scope_mu);
        for (size_t i = 0; i < n_parts; i++) {
            if (parts[i]) {
                parts[i]->active_in_reg = false;
                scope_part_release(parts[i]);
            }
        }
        free(parts);
        pthread_mutex_destroy(&rs->scope_mu);
        rs->scope_mu_init = false;
    }
    if ((rs->meta_dirty || rs->table_dirty || rs->corpus_stats_dirty) && rs->db_dir[0] && rs->tr_ctx) {
        (void)recall_store_sync_single(rs);
    }
    if (rs->corpus_stats && rs->stats_free) {
        rs->stats_free(rs->corpus_stats);
        rs->corpus_stats = NULL;
    }
    if (rs->tr_ctx && rs->tr_free) rs->tr_free(rs->tr_ctx);
    if (rs->tbl && rs->mdb_table_free) rs->mdb_table_free(rs->tbl);
    if (rs->db) {
        if (rs->mdb_db_close) rs->mdb_db_close(rs->db);
        if (rs->mdb_db_free)  rs->mdb_db_free(rs->db);
    }
    if (!rs->emb_borrowed) {
        if (rs->emb_tok)  tripi_tok_free(rs->emb_tok);
        if (rs->emb_gguf) tripi_gguf_close(rs->emb_gguf);
    }
    free(rs->metas);
    free(rs->manifest);
    free(rs->df_tab);
    if (rs->dl_tr)  dlclose(rs->dl_tr);
    if (rs->dl_mdb) dlclose(rs->dl_mdb);
    pthread_rwlock_destroy(&rs->lock);
    free(rs);
}

uint64_t tripi_recall_store_chunk_count(TriPiRecallStore *rs) {
    if (!rs) return 0;
    pthread_rwlock_rdlock(&rs->lock);
    uint64_t cnt = 0;
    rs->mdb_table_count(rs->tbl, &cnt);
    pthread_rwlock_unlock(&rs->lock);
    return cnt;
}

uint64_t tripi_recall_store_mutation_gen(TriPiRecallStore *rs) {
    if (!rs) return 0;
    pthread_rwlock_rdlock(&rs->lock);
    uint64_t gen = rs->mutation_gen;
    pthread_rwlock_unlock(&rs->lock);
    return gen;
}

int tripi_recall_store_embed_dim(const TriPiRecallStore *rs) {
    return rs ? rs->embed_dim : 0;
}

int tripi_recall_store_build_info(TriPiRecallStore *rs, char *out, size_t out_cap) {
    if (!rs || !out || out_cap == 0 || !rs->mdb_build_info) return -1;
    char *s = rs->mdb_build_info();
    if (!s) return -1;
    snprintf(out, out_cap, "%s", s);
    if (rs->mdb_free_string) rs->mdb_free_string(s);
    return 0;
}

static void scan_lines_and_chars(const char *s, size_t from, size_t to,
                                 int32_t *lines_io, size_t *chars_io) {
    int32_t ln = *lines_io;
    size_t ch = *chars_io;
    for (size_t i = from; i < to; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '\n') ln++;
        if ((c & 0xC0u) != 0x80u) ch++;
    }
    *lines_io = ln;
    *chars_io = ch;
}

static int tripi_recall_store_ingest_impl_ex(
    TriPiRecallStore *rs,
    const char *doc_id,
    const char *text,
    size_t text_len,
    const TriPiTokenizer *tok,
    TriPiPld *pld_opt,
    int chunk_chars,
    int overlap_chars,
    bool flush_now,
    bool allow_ep_internal,
    bool replace_existing
) {
    if (!rs || !text || text_len == 0) return -EINVAL;
    if (!allow_ep_internal && doc_id && tripi_recall_doc_id_has_reserved_ep(doc_id)) {
        return -EPERM;
    }
    /* R2 privacy guard: private partitions NEVER insert tokens into shared PLD caches. */
    if (rs->is_partition) {
        pld_opt = NULL;
    }
    if (chunk_chars <= 0) chunk_chars = 1200;
    if (overlap_chars < 0 || overlap_chars >= chunk_chars) overlap_chars = chunk_chars / 6;

    int step = chunk_chars - overlap_chars;
    int eff_step = (step > 256) ? (step - 200) : ((step > 1) ? (step / 2) : 1);
    size_t est_chunks = (text_len / (size_t)eff_step) + 8u;

    int64_t  *pos_s = (int64_t *)malloc(est_chunks * sizeof(int64_t));
    int64_t  *pos_e = (int64_t *)malloc(est_chunks * sizeof(int64_t));
    uint64_t *t_off = (uint64_t *)malloc(est_chunks * sizeof(uint64_t));
    uint64_t *t_len = (uint64_t *)malloc(est_chunks * sizeof(uint64_t));
    uint64_t *k_off = (uint64_t *)malloc(est_chunks * sizeof(uint64_t));
    uint64_t *k_len = (uint64_t *)malloc(est_chunks * sizeof(uint64_t));
    ChunkMeta *cmeta = (ChunkMeta *)calloc(est_chunks, sizeof(ChunkMeta));

    size_t tb_cap = text_len + est_chunks * (doc_id ? (strlen(doc_id) + 32u) : 16u) + 64u;
    uint8_t *t_buf = (uint8_t *)malloc(tb_cap);
    size_t tb_len = 0;

    size_t kb_cap = 1024u;
    uint32_t *k_buf = (uint32_t *)malloc(kb_cap * sizeof(uint32_t));
    size_t kb_len = 0;

    float *emb_buf = (rs->embed_dim > 0)
                   ? (float *)malloc(est_chunks * (size_t)rs->embed_dim * sizeof(float)) : NULL;

    if (!pos_s || !pos_e || !t_off || !t_len || !k_off || !k_len || !cmeta || !t_buf || !k_buf ||
        (rs->embed_dim > 0 && !emb_buf)) {
        free(pos_s); free(pos_e); free(t_off); free(t_len); free(k_off); free(k_len);
        free(cmeta); free(t_buf); free(k_buf); free(emb_buf);
        return -ENOMEM;
    }

    /* Phase 1 (unlocked): O(N) chunking with rolling UTF-8/line counters, embeddings, and tokenization.
     * Readers remain completely unblocked during heavy ingest preparation. */
    size_t n_rows = 0;
    size_t off = 0;
    size_t cur_off = 0;
    int32_t cur_line = 1;
    size_t cur_char = 0;
    int64_t rel_pos = 0;
    bool phase1_oom = false;

    while (off < text_len && n_rows < est_chunks) {
        off = tripi_utf8_snap_boundary(text, text_len, off);
        size_t end = off + (size_t)chunk_chars;
        if (end >= text_len) {
            end = text_len;
        } else {
            end = tripi_utf8_snap_boundary(text, text_len, end);
            size_t scan_lo = (end > off + 200u) ? (end - 200u) : off;
            for (size_t p = end; p > scan_lo; p--) {
                if (text[p - 1] == '\n') { end = p; break; }
            }
        }
        if (end <= off) end = (off + (size_t)chunk_chars <= text_len) ? (off + (size_t)chunk_chars) : text_len;
        end = tripi_utf8_snap_boundary(text, text_len, end);
        if (end <= off) end = text_len;

        if (off > cur_off) {
            scan_lines_and_chars(text, cur_off, off, &cur_line, &cur_char);
            cur_off = off;
        }
        int32_t line_start = cur_line;
        int32_t line_end   = cur_line;
        size_t  char_start = cur_char;
        size_t  char_end   = cur_char;
        scan_lines_and_chars(text, off, end, &line_end, &char_end);
        if (end > off && text[end - 1] == '\n' && line_end > line_start) line_end--;

        ChunkMeta *cm = &cmeta[n_rows];
        cm->chunk_id       = (int64_t)n_rows; /* rebased under write lock */
        snprintf(cm->doc_id, sizeof(cm->doc_id), "%s", (doc_id && doc_id[0]) ? doc_id : "session");
        cm->src_byte_start = (int64_t)off;
        cm->src_byte_end   = (int64_t)end;
        cm->src_char_start = (int64_t)char_start;
        cm->src_char_end   = (int64_t)char_end;
        cm->src_line_start = line_start;
        cm->src_line_end   = line_end;

        size_t hdr_len = 0;
        char hdr[256];
        if (doc_id && doc_id[0]) {
            hdr_len = (size_t)snprintf(hdr, sizeof(hdr), "[%s:L%d-L%d]\n", doc_id, line_start, line_end);
        }
        size_t piece_len = end - off;
        size_t need_tb = tb_len + hdr_len + piece_len;
        if (need_tb > tb_cap) {
            tb_cap = need_tb * 2u + 256u;
            uint8_t *ntb = (uint8_t *)realloc(t_buf, tb_cap);
            if (!ntb) { phase1_oom = true; break; }
            t_buf = ntb;
        }
        t_off[n_rows] = tb_len;
        if (hdr_len > 0) { memcpy(t_buf + tb_len, hdr, hdr_len); tb_len += hdr_len; }
        memcpy(t_buf + tb_len, text + off, piece_len);
        tb_len += piece_len;
        t_len[n_rows] = hdr_len + piece_len;

        if (rs->embed_dim > 0 && emb_buf) {
            recall_compute_embed(rs, (const char *)(t_buf + t_off[n_rows]), (size_t)t_len[n_rows],
                                 emb_buf + n_rows * (size_t)rs->embed_dim);
        }

        k_off[n_rows] = kb_len;
        k_len[n_rows] = 0;
        int32_t tok_cnt = (int32_t)((hdr_len + piece_len) / 4u + 1u);
        if (tok) {
            int32_t *ids = NULL;
            int32_t nt = tripi_tok_encode(tok, (const char *)(t_buf + t_off[n_rows]), (size_t)t_len[n_rows], 0, false, &ids);
            if (nt > 0 && ids) {
                tok_cnt = nt;
                if (kb_len + (size_t)nt > kb_cap) {
                    kb_cap = (kb_len + (size_t)nt) * 2u + 512u;
                    uint32_t *nkb = (uint32_t *)realloc(k_buf, kb_cap * sizeof(uint32_t));
                    if (nkb) k_buf = nkb;
                }
                if (kb_len + (size_t)nt <= kb_cap) {
                    for (int32_t j = 0; j < nt; j++) k_buf[kb_len++] = (uint32_t)ids[j];
                    k_len[n_rows] = (uint64_t)nt;
                }
                if (pld_opt) tripi_pld_add_corpus_block(pld_opt, ids, nt);
                free(ids);
            }
        }
        pos_s[n_rows] = rel_pos;
        pos_e[n_rows] = rel_pos + tok_cnt;
        rel_pos += tok_cnt;
        n_rows++;

        if (end >= text_len) break;
        size_t next_off = (end > (size_t)overlap_chars) ? (end - (size_t)overlap_chars) : end;
        next_off = tripi_utf8_snap_boundary(text, text_len, next_off);
        if (next_off <= off) next_off = end;
        off = next_off;
    }

    if (phase1_oom || n_rows == 0u) {
        free(pos_s); free(pos_e); free(t_off); free(t_len); free(k_off); free(k_len);
        free(cmeta); free(t_buf); free(k_buf); free(emb_buf);
        return phase1_oom ? -ENOMEM : -EINVAL;
    }

    /* Phase 2 (locked): pre-reserve metadata capacity, bulk-load into MongrelDB, then
     * atomically tombstone replaced doc chunks (C-E1) and publish new chunk metadata. */
    pthread_rwlock_wrlock(&rs->lock);
    if (rs->n_metas + n_rows > rs->cap_metas) {
        size_t nc = rs->cap_metas ? (rs->cap_metas * 2u) : 256u;
        while (nc < rs->n_metas + n_rows) nc *= 2u;
        ChunkMeta *nm = (ChunkMeta *)realloc(rs->metas, nc * sizeof(ChunkMeta));
        if (!nm) {
            pthread_rwlock_unlock(&rs->lock);
            free(pos_s); free(pos_e); free(t_off); free(t_len); free(k_off); free(k_len);
            free(cmeta); free(t_buf); free(k_buf); free(emb_buf);
            return -ENOMEM;
        }
        rs->metas     = nm;
        rs->cap_metas = nc;
    }
    int64_t base_cid = rs->next_cid;
    int64_t base_pos = rs->next_pos;
    size_t old_n_metas = rs->n_metas;
    for (size_t i = 0; i < n_rows; i++) {
        cmeta[i].chunk_id = base_cid + (int64_t)i;
        pos_s[i] += base_pos;
        pos_e[i] += base_pos;
    }

    int32_t rc;
    if (rs->has_bm25_index && rs->tr_bulk_load_v2) {
        rc = rs->tr_bulk_load_v2(
            rs->tr_ctx, rs->tbl, base_cid, n_rows,
            pos_s, pos_e,
            t_buf, tb_len, t_off, t_len,
            k_buf, kb_len, k_off, k_len,
            emb_buf, (rs->embed_dim > 0) ? (n_rows * (size_t)rs->embed_dim) : 0,
            (size_t)rs->embed_dim, 3 /* 3 Cortex-A520 cores (cpu2..4) */, 1
        );
    } else {
        rc = rs->tr_bulk_load(
            rs->tr_ctx, rs->tbl, base_cid, n_rows,
            pos_s, pos_e,
            t_buf, tb_len, t_off, t_len,
            k_buf, kb_len, k_off, k_len,
            emb_buf, (rs->embed_dim > 0) ? (n_rows * (size_t)rs->embed_dim) : 0,
            (size_t)rs->embed_dim, 3 /* 3 Cortex-A520 cores (cpu2..4) */
        );
    }
    if (rc == MDB_OK) {
        if (replace_existing && doc_id && doc_id[0]) {
            for (size_t i = 0; i < old_n_metas; i++) {
                if (!rs->metas[i].deleted && strcmp(rs->metas[i].doc_id, doc_id) == 0) {
                    rs->metas[i].deleted = 1u;
                    rs->n_tombstones++;
                }
            }
        }
        for (size_t i = 0; i < n_rows; i++) {
            df_record_chunk(rs, (const char *)(t_buf + t_off[i]), (size_t)t_len[i]);
            meta_push(rs, &cmeta[i]);
        }
        if (rs->corpus_stats_enabled && rs->corpus_stats && rs->stats_ingest_utf8) {
            if (rs->stats_ingest_utf8(rs->corpus_stats, (const uint8_t *)text, text_len, 1) == 0) {
                rs->corpus_stats_dirty = true;
            }
        }
        if (flush_now) {
            if (rs->mdb_table_flush) {
                if (rs->mdb_table_flush(rs->tbl) == MDB_OK) rs->table_dirty = false;
                else rs->table_dirty = true;
            } else {
                rs->table_dirty = false;
            }
        } else {
            rs->table_dirty = true;
        }
        rs->next_cid = base_cid + (int64_t)n_rows;
        rs->next_pos = base_pos + rel_pos;
        rs->meta_dirty = true;
        rs->mutation_gen++;
    }
    pthread_rwlock_unlock(&rs->lock);

    free(pos_s); free(pos_e); free(t_off); free(t_len); free(k_off); free(k_len);
    free(cmeta); free(t_buf); free(k_buf); free(emb_buf);
    return (rc == MDB_OK) ? (int)n_rows : -EIO;
}

static int tripi_recall_store_ingest_impl(
    TriPiRecallStore *rs,
    const char *doc_id,
    const char *text,
    size_t text_len,
    const TriPiTokenizer *tok,
    TriPiPld *pld_opt,
    int chunk_chars,
    int overlap_chars,
    bool flush_now,
    bool allow_ep_internal
) {
    return tripi_recall_store_ingest_impl_ex(
        rs, doc_id, text, text_len, tok, pld_opt,
        chunk_chars, overlap_chars, flush_now, allow_ep_internal, false);
}

int tripi_recall_store_ingest(
    TriPiRecallStore *rs,
    const char *doc_id,
    const char *text,
    size_t text_len,
    const TriPiTokenizer *tok,
    TriPiPld *pld_opt,
    int chunk_chars,
    int overlap_chars
) {
    return tripi_recall_store_ingest_impl(
        rs, doc_id, text, text_len, tok, pld_opt, chunk_chars, overlap_chars, true, false);
}

static bool meta_is_deleted(const TriPiRecallStore *rs, int64_t cid) {
    const ChunkMeta *cm = meta_find(rs, cid);
    return (cm && cm->deleted != 0u);
}

int tripi_recall_store_delete_doc(TriPiRecallStore *rs, const char *doc_id) {
    if (!rs || !doc_id || !doc_id[0]) return -1;
    if (!rs->is_partition && tripi_recall_doc_id_has_reserved_ep(doc_id)) return -EPERM;
    pthread_rwlock_wrlock(&rs->lock);
    int deleted_cnt = 0;
    for (size_t i = 0; i < rs->n_metas; i++) {
        if (!rs->metas[i].deleted && strcmp(rs->metas[i].doc_id, doc_id) == 0) {
            rs->metas[i].deleted = 1u;
            rs->n_tombstones++;
            deleted_cnt++;
        }
    }
    bool manifest_removed = false;
    for (size_t i = 0; i < rs->n_manifest; i++) {
        if (strcmp(rs->manifest[i].doc_id, doc_id) == 0) {
            if (i + 1u < rs->n_manifest) {
                rs->manifest[i] = rs->manifest[rs->n_manifest - 1u];
            }
            rs->n_manifest--;
            rs->meta_dirty = true;
            manifest_removed = true;
            break;
        }
    }
    if (deleted_cnt > 0 || manifest_removed) {
        rs->meta_dirty = true;
        rs->mutation_gen++;
    }
    pthread_rwlock_unlock(&rs->lock);
    return deleted_cnt;
}

static bool idx_dir_should_skip(const char *name) {
    static const char *const SKIP[] = {
        ".", "..", ".git", ".hg", ".svn", ".tripi-recall", "build", "build-san",
        "vendor", "node_modules", "__pycache__", ".venv", "venv", "dist", "target",
        ".cache", ".pytest_cache"
    };
    for (size_t i = 0; i < sizeof(SKIP) / sizeof(SKIP[0]); i++) {
        if (strcmp(name, SKIP[i]) == 0) return true;
    }
    return false;
}

static bool idx_ext_is_binary(const char *path) {
    const char *dot = strrchr(path, '.');
    if (!dot) return false;
    static const char *const BIN[] = {
        ".o", ".a", ".so", ".dylib", ".dll", ".exe", ".spv", ".gguf", ".bin",
        ".tnpu", ".tstream", ".ttrans", ".safetensors", ".pt", ".pth", ".onnx",
        ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".ico", ".pdf",
        ".mp4", ".mkv", ".mov", ".avi", ".webm", ".ivf", ".h264", ".h265", ".hevc",
        ".mp3", ".wav", ".flac", ".ogg", ".zip", ".tar", ".gz", ".bz2", ".xz", ".zst",
        ".7z", ".wasm", ".pyc", ".class", ".jar", ".sqlite", ".db", ".mdb", ".npz"
    };
    for (size_t i = 0; i < sizeof(BIN) / sizeof(BIN[0]); i++) {
        if (strcasecmp(dot, BIN[i]) == 0) return true;
    }
    return false;
}

static bool idx_buf_looks_binary(const uint8_t *buf, size_t len) {
    size_t check = (len < 4096u) ? len : 4096u;
    size_t ctrl = 0;
    for (size_t i = 0; i < check; i++) {
        uint8_t c = buf[i];
        if (c == 0) return true;
        if (c < 0x09u || (c > 0x0Du && c < 0x20u)) ctrl++;
    }
    return (check > 64u && ctrl * 10u > check);
}

typedef struct {
    TriPiRecallStore      *rs;
    const TriPiTokenizer  *tok;
    TriPiPld              *pld;
    int                    chunk_chars;
    int                    overlap_chars;
    size_t                 max_file_bytes;
    bool                   incremental;
    bool                   verbose;
    TriPiRecallIndexStats *st;
    char                 **seen;
    size_t                 n_seen;
    size_t                 cap_seen;
    int                    walk_err;
} RecallIdxWalk;

static inline int64_t stat_mtime_sec(const struct stat *st) {
#if defined(__APPLE__)
    return (int64_t)st->st_mtimespec.tv_sec;
#else
    return (int64_t)st->st_mtim.tv_sec;
#endif
}

static inline int64_t stat_mtime_nsec(const struct stat *st) {
#if defined(__APPLE__)
    return (int64_t)st->st_mtimespec.tv_nsec;
#else
    return (int64_t)st->st_mtim.tv_nsec;
#endif
}

static void idx_record_walk_err(RecallIdxWalk *w, int err) {
    if (w && err != 0 && w->walk_err == 0) {
        w->walk_err = (err < 0) ? err : -err;
    }
}

static int idx_format_doc_key(const char *rel_path, char out_key[128]) {
    if (!rel_path || !rel_path[0]) return -EINVAL;
    int n = snprintf(out_key, 128u, "%s", rel_path);
    if (n <= 0) return -EINVAL;
    if ((size_t)n < 128u) return 0;

    /* Relative path exceeds 127-byte doc_id cap: deterministically hash-disambiguate
     * with a 32-hex (128-bit) SHA-256 suffix fitting strictly within 127 bytes so
     * distinct deep paths never collide or overwrite each other. */
    size_t rel_len = (size_t)n;
    char path_sha[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(rel_path, rel_len, path_sha);

    const char *slash = strrchr(rel_path, '/');
    const char *base  = (slash && slash[1]) ? (slash + 1) : NULL;
    size_t base_len   = base ? strlen(base) : 0u;
    if (base && base_len > 0u && base_len <= 44u) {
        /* "<prefix>.../<base>#<32hex>" <= (90 - base_len) + 4 + base_len + 1 + 32 = 127 */
        size_t prefix_max = 90u - base_len;
        size_t prefix_len = tripi_utf8_snap_boundary(rel_path, rel_len, prefix_max);
        n = snprintf(out_key, 128u, "%.*s.../%s#%.32s",
                     (int)prefix_len, rel_path, base, path_sha);
    } else {
        /* "<prefix>#<32hex>" <= 94 + 1 + 32 = 127 */
        size_t prefix_len = tripi_utf8_snap_boundary(rel_path, rel_len, 94u);
        n = snprintf(out_key, 128u, "%.*s#%.32s",
                     (int)prefix_len, rel_path, path_sha);
    }
    if (n <= 0 || (size_t)n >= 128u) return -ENAMETOOLONG;
    if (tripi_recall_doc_id_has_reserved_ep(out_key)) return -EPERM;
    return 0;
}

static void idx_seen_add(RecallIdxWalk *w, const char *doc_id) {
    if (!w || !doc_id || !doc_id[0]) return;
    if (w->n_seen >= w->cap_seen) {
        size_t nc = w->cap_seen ? (w->cap_seen * 2u) : 128u;
        char **ns = (char **)realloc(w->seen, nc * sizeof(char *));
        if (!ns) {
            idx_record_walk_err(w, -ENOMEM);
            return;
        }
        w->seen     = ns;
        w->cap_seen = nc;
    }
    char *cp = strdup(doc_id);
    if (!cp) {
        idx_record_walk_err(w, -ENOMEM);
        return;
    }
    w->seen[w->n_seen++] = cp;
}

static bool idx_manifest_lookup_copy(TriPiRecallStore *rs, const char *doc_id, FileManifestEntry *out) {
    bool found = false;
    pthread_rwlock_rdlock(&rs->lock);
    for (size_t i = 0; i < rs->n_manifest; i++) {
        if (strcmp(rs->manifest[i].doc_id, doc_id) == 0) {
            if (out) *out = rs->manifest[i];
            found = true;
            break;
        }
    }
    pthread_rwlock_unlock(&rs->lock);
    return found;
}

static int idx_manifest_upsert(TriPiRecallStore *rs, const char *doc_id,
                               int64_t mtime_sec, int64_t mtime_nsec, int64_t file_size,
                               const char sha[TRIPI_SHA256_HEX]) {
    pthread_rwlock_wrlock(&rs->lock);
    for (size_t i = 0; i < rs->n_manifest; i++) {
        if (strcmp(rs->manifest[i].doc_id, doc_id) == 0) {
            rs->manifest[i].mtime_sec      = mtime_sec;
            rs->manifest[i].mtime_nsec     = mtime_nsec;
            rs->manifest[i].has_mtime_nsec = (mtime_nsec >= 0 && mtime_nsec < 1000000000LL);
            rs->manifest[i].file_size      = file_size;
            memcpy(rs->manifest[i].sha256_hex, sha, TRIPI_SHA256_HEX);
            rs->meta_dirty = true;
            pthread_rwlock_unlock(&rs->lock);
            return 0;
        }
    }
    if (rs->n_manifest >= rs->cap_manifest) {
        size_t nc = rs->cap_manifest ? (rs->cap_manifest * 2u) : 64u;
        FileManifestEntry *nm = (FileManifestEntry *)realloc(rs->manifest, nc * sizeof(FileManifestEntry));
        if (!nm) { pthread_rwlock_unlock(&rs->lock); return -ENOMEM; }
        rs->manifest     = nm;
        rs->cap_manifest = nc;
    }
    FileManifestEntry *e = &rs->manifest[rs->n_manifest++];
    memset(e, 0, sizeof(*e));
    snprintf(e->doc_id, sizeof(e->doc_id), "%s", doc_id);
    e->mtime_sec      = mtime_sec;
    e->mtime_nsec     = mtime_nsec;
    e->has_mtime_nsec = (mtime_nsec >= 0 && mtime_nsec < 1000000000LL);
    e->file_size      = file_size;
    memcpy(e->sha256_hex, sha, TRIPI_SHA256_HEX);
    rs->meta_dirty = true;
    pthread_rwlock_unlock(&rs->lock);
    return 0;
}

static int idx_fread_exact(FILE *fp, char *buf, size_t expected_size) {
    size_t nr = 0u;
    while (nr < expected_size) {
        errno = 0;
        size_t got = fread(buf + nr, 1u, expected_size - nr, fp);
        if (got > 0u) {
            nr += got;
            continue;
        }
        if (ferror(fp)) {
            if (errno == EINTR) {
                clearerr(fp);
                continue;
            }
            return errno ? -errno : -EIO;
        }
        if (feof(fp)) {
            /* Short read: file shrank or truncated before expected_size bytes. */
            return -EIO;
        }
        return -EIO;
    }
    /* Verify EOF immediately follows expected_size so concurrent growth is not indexed truncated. */
    unsigned char extra = 0u;
    for (;;) {
        errno = 0;
        size_t got = fread(&extra, 1u, 1u, fp);
        if (got > 0u) return -EIO;
        if (ferror(fp)) {
            if (errno == EINTR) {
                clearerr(fp);
                continue;
            }
            return errno ? -errno : -EIO;
        }
        break;
    }
    return 0;
}

static void idx_one_file(RecallIdxWalk *w, const char *full_path, const char *rel_path) {
    w->st->files_scanned++;
    if (tripi_recall_doc_id_has_reserved_ep(rel_path) ||
        tripi_recall_doc_id_has_reserved_ep(full_path)) {
        w->st->files_skipped++;
        return;
    }
    if (idx_ext_is_binary(full_path)) { w->st->files_skipped++; return; }

    struct stat st;
    if (stat(full_path, &st) != 0) {
        idx_record_walk_err(w, errno ? -errno : -EIO);
        w->st->files_skipped++;
        return;
    }
    if (!S_ISREG(st.st_mode)) { w->st->files_skipped++; return; }
    if (st.st_size <= 0 || (size_t)st.st_size > w->max_file_bytes) { w->st->files_skipped++; return; }

    char doc_key[128];
    int dk_rc = idx_format_doc_key(rel_path, doc_key);
    if (dk_rc != 0) {
        idx_record_walk_err(w, dk_rc);
        w->st->files_skipped++;
        return;
    }
    idx_seen_add(w, doc_key);

    int64_t mt_sec  = stat_mtime_sec(&st);
    int64_t mt_nsec = stat_mtime_nsec(&st);
    FileManifestEntry prev;
    bool had_prev = idx_manifest_lookup_copy(w->rs, doc_key, &prev);
    if (w->incremental && had_prev &&
        prev.has_mtime_nsec &&
        prev.mtime_sec == mt_sec &&
        prev.mtime_nsec == mt_nsec &&
        prev.file_size == (int64_t)st.st_size) {
        w->st->files_unchanged++;
        return;
    }

    FILE *fp = fopen(full_path, "rb");
    if (!fp) {
        idx_record_walk_err(w, errno ? -errno : -EIO);
        w->st->files_skipped++;
        return;
    }
    size_t fsz = (size_t)st.st_size;
    char *buf = (char *)malloc(fsz + 1u);
    if (!buf) {
        fclose(fp);
        idx_record_walk_err(w, -ENOMEM);
        w->st->files_skipped++;
        return;
    }
    /* C-E3: loop fread() until exact st.st_size + EOF, checking ferror() so short reads fail cleanly. */
    int read_rc = idx_fread_exact(fp, buf, fsz);
    fclose(fp);
    if (read_rc != 0) {
        free(buf);
        idx_record_walk_err(w, read_rc);
        w->st->files_skipped++;
        return;
    }
    size_t nr = fsz;
    buf[nr] = '\0';

    if (idx_buf_looks_binary((const uint8_t *)buf, nr)) {
        free(buf);
        w->st->files_skipped++;
        return;
    }

    char sha[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(buf, nr, sha);
    if (w->incremental && had_prev && strcmp(prev.sha256_hex, sha) == 0) {
        int mrc = idx_manifest_upsert(w->rs, doc_key, mt_sec, mt_nsec, (int64_t)nr, sha);
        if (mrc != 0) idx_record_walk_err(w, mrc);
        free(buf);
        w->st->files_unchanged++;
        return;
    }

    /* C-E1: Never delete the previous doc before ingest succeeds; replace atomically under write lock. */
    int nc = tripi_recall_store_ingest_impl_ex(
        w->rs, doc_key, buf, nr, w->tok, w->pld, w->chunk_chars, w->overlap_chars,
        false, false, true);
    free(buf);
    if (nc > 0) {
        int mrc = idx_manifest_upsert(w->rs, doc_key, mt_sec, mt_nsec, (int64_t)nr, sha);
        if (mrc != 0) idx_record_walk_err(w, mrc);
        w->st->files_indexed++;
        w->st->chunks_indexed += (uint64_t)nc;
        w->st->bytes_indexed  += (uint64_t)nr;
        if (w->verbose) {
            fprintf(stderr, "[tripi-index] %s (%zu bytes -> %d chunks)\n", doc_key, nr, nc);
        }
    } else {
        idx_record_walk_err(w, (nc < 0) ? nc : -EIO);
        w->st->files_skipped++;
    }
}

static void idx_walk_dir(RecallIdxWalk *w, const char *root, const char *sub) {
    char dir_path[2048];
    int dl;
    if (sub && sub[0]) {
        dl = (root[0] == '/' && root[1] == '\0')
           ? snprintf(dir_path, sizeof(dir_path), "/%s", sub)
           : snprintf(dir_path, sizeof(dir_path), "%s/%s", root, sub);
    } else {
        dl = snprintf(dir_path, sizeof(dir_path), "%s", root);
    }
    if (dl <= 0 || (size_t)dl >= sizeof(dir_path)) {
        idx_record_walk_err(w, -ENAMETOOLONG);
        return;
    }

    DIR *d = opendir(dir_path);
    if (!d) {
        idx_record_walk_err(w, errno ? -errno : -EIO);
        return;
    }
    struct dirent *ent;
    for (;;) {
        errno = 0;
        ent = readdir(d);
        if (!ent) {
            if (errno != 0) idx_record_walk_err(w, -errno);
            break;
        }
        if (idx_dir_should_skip(ent->d_name)) continue;
        if (tripi_recall_doc_id_has_reserved_ep(ent->d_name)) {
            w->st->files_scanned++;
            w->st->files_skipped++;
            continue;
        }
        char full[2400], rel[1400];
        int fl = (dir_path[0] == '/' && dir_path[1] == '\0')
               ? snprintf(full, sizeof(full), "/%s", ent->d_name)
               : snprintf(full, sizeof(full), "%s/%s", dir_path, ent->d_name);
        if (fl <= 0 || (size_t)fl >= sizeof(full)) {
            idx_record_walk_err(w, -ENAMETOOLONG);
            continue;
        }
        if (w->rs->db_dir[0] && strcmp(full, w->rs->db_dir) == 0) continue;
        int rl = (sub && sub[0])
               ? snprintf(rel, sizeof(rel), "%s/%s", sub, ent->d_name)
               : snprintf(rel, sizeof(rel), "%s", ent->d_name);
        if (rl <= 0 || (size_t)rl >= sizeof(rel)) {
            idx_record_walk_err(w, -ENAMETOOLONG);
            continue;
        }
        if (tripi_recall_doc_id_has_reserved_ep(rel)) {
            w->st->files_scanned++;
            w->st->files_skipped++;
            continue;
        }

        struct stat st;
        if (lstat(full, &st) != 0) {
            idx_record_walk_err(w, errno ? -errno : -EIO);
            continue;
        }
        if (S_ISLNK(st.st_mode)) continue;
        if (S_ISDIR(st.st_mode)) {
            idx_walk_dir(w, root, rel);
        } else if (S_ISREG(st.st_mode)) {
            idx_one_file(w, full, rel);
        }
    }
    closedir(d);
}

int tripi_recall_store_index_path_under_root(
    TriPiRecallStore *rs,
    const char *root_path,
    const char *target_path,
    const TriPiTokenizer *tok_opt,
    TriPiPld *pld_opt,
    int chunk_chars,
    int overlap_chars,
    size_t max_file_bytes,
    bool incremental,
    bool prune_missing,
    bool verbose,
    TriPiRecallIndexStats *out_stats
) {
    if (!rs || !target_path || !target_path[0]) return -EINVAL;

    char real_root[4096];
    char real_target[4096];
    const char *walk_root   = target_path;
    const char *walk_target = target_path;
    const char *rel_prefix  = "";
    bool is_full_root       = true;

    if (root_path && root_path[0]) {
        int rrc = tripi_recall_path_within_root(root_path, NULL, real_root, sizeof(real_root));
        if (rrc != 0) return rrc;
        int trc = tripi_recall_path_within_root(real_root, target_path, real_target, sizeof(real_target));
        if (trc != 0) return trc;
        walk_root    = real_root;
        walk_target  = real_target;
        is_full_root = (strcmp(real_target, real_root) == 0);
        if (!is_full_root) {
            if (prune_missing) return -EINVAL;
            size_t rlen = strlen(real_root);
            if (rlen == 1u && real_root[0] == '/') {
                rel_prefix = real_target + 1u;
            } else {
                rel_prefix = real_target + rlen + 1u;
            }
        }
    }

    struct stat st;
    if (stat(walk_target, &st) != 0) return errno ? -errno : -ENOENT;

    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);

    TriPiRecallIndexStats local_st;
    memset(&local_st, 0, sizeof(local_st));

    RecallIdxWalk w;
    memset(&w, 0, sizeof(w));
    w.rs             = rs;
    w.tok            = tok_opt;
    w.pld            = pld_opt;
    w.chunk_chars    = (chunk_chars > 0) ? chunk_chars : 1200;
    w.overlap_chars  = (overlap_chars >= 0) ? overlap_chars : 200;
    w.max_file_bytes = max_file_bytes ? max_file_bytes : (1024u * 1024u);
    w.incremental    = incremental;
    w.verbose        = verbose;
    w.st             = &local_st;

    bool is_dir = S_ISDIR(st.st_mode);
    if (is_dir) {
        if (rel_prefix[0] && tripi_recall_doc_id_has_reserved_ep(rel_prefix)) {
            return -EPERM;
        }
        idx_walk_dir(&w, walk_root, rel_prefix);
    } else if (S_ISREG(st.st_mode)) {
        const char *rel_name = NULL;
        if (rel_prefix[0]) {
            rel_name = rel_prefix;
        } else {
            const char *base = strrchr(walk_target, '/');
            rel_name = base ? (base + 1) : walk_target;
        }
        if (tripi_recall_doc_id_has_reserved_ep(rel_name) ||
            tripi_recall_doc_id_has_reserved_ep(walk_target)) {
            return -EPERM;
        }
        idx_one_file(&w, walk_target, rel_name);
    } else {
        return -EINVAL;
    }

    /* C-E4: Decouple prune_missing from incremental (!overwrite) on full-root walks,
     * while continuing to forbid pruning on strict subpaths (!is_full_root). */
    if (is_dir && is_full_root && prune_missing && w.walk_err == 0) {
        /* Collect missing manifest entries under rdlock, then delete */
        char **to_del = NULL;
        size_t n_del = 0;
        pthread_rwlock_rdlock(&rs->lock);
        if (rs->n_manifest > 0) {
            to_del = (char **)malloc(rs->n_manifest * sizeof(char *));
            if (!to_del) {
                idx_record_walk_err(&w, -ENOMEM);
            } else {
                for (size_t i = 0; i < rs->n_manifest; i++) {
                    bool found = false;
                    for (size_t j = 0; j < w.n_seen; j++) {
                        if (strcmp(rs->manifest[i].doc_id, w.seen[j]) == 0) { found = true; break; }
                    }
                    if (!found) {
                        char *cp = strdup(rs->manifest[i].doc_id);
                        if (!cp) {
                            idx_record_walk_err(&w, -ENOMEM);
                            break;
                        }
                        to_del[n_del++] = cp;
                    }
                }
            }
        }
        pthread_rwlock_unlock(&rs->lock);
        if (w.walk_err == 0) {
            for (size_t i = 0; i < n_del; i++) {
                (void)tripi_recall_store_delete_doc(rs, to_del[i]);
                local_st.files_deleted++;
                free(to_del[i]);
            }
        } else {
            for (size_t i = 0; i < n_del; i++) free(to_del[i]);
        }
        free(to_del);
    }

    for (size_t i = 0; i < w.n_seen; i++) free(w.seen[i]);
    free(w.seen);

    /* C-E2: Check and propagate store sync errors instead of discarding them. */
    int sync_rc = tripi_recall_store_sync(rs);
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    local_st.elapsed_ms = ((double)(ts1.tv_sec - ts0.tv_sec) + (double)(ts1.tv_nsec - ts0.tv_nsec) * 1e-9) * 1e3;
    if (out_stats) *out_stats = local_st;
    if (w.walk_err != 0) return w.walk_err;
    return sync_rc;
}

int tripi_recall_store_index_path(
    TriPiRecallStore *rs,
    const char *path,
    const TriPiTokenizer *tok_opt,
    TriPiPld *pld_opt,
    int chunk_chars,
    int overlap_chars,
    size_t max_file_bytes,
    bool incremental,
    bool prune_missing,
    bool verbose,
    TriPiRecallIndexStats *out_stats
) {
    return tripi_recall_store_index_path_under_root(
        rs, NULL, path, tok_opt, pld_opt, chunk_chars, overlap_chars,
        max_file_bytes, incremental, prune_missing, verbose, out_stats);
}

static bool mem_contains_ci(const char *hay, size_t hlen, const char *ndl, size_t nlen);

static bool is_recall_stopword(const char *s, size_t len) {
    static const char *const STOPS[] = {
        "the", "and", "for", "with", "from", "how", "does", "what", "which", "where",
        "when", "that", "this", "into", "are", "was", "were", "can", "not", "its",
        "after", "before", "using", "without", "about", "have", "has", "had", "will",
        "should", "would", "could", "there", "their", "them", "they", "been", "being",
        "only", "also", "than", "then", "each", "some", "such", "all", "any", "but",
        "use", "used", "uses", "check", "find", "show", "give", "tell", "list",
        "summarize", "explain", "describe", "helper", "function", "code", "source",
        "context", "padding", "valid",
        "one", "two", "you", "your", "our", "out", "now", "who", "why",
        "say", "please", "thanks", "thank", "hello", "hey"
    };
    if (len < 2u || len > 12u) return false;
    char low[16];
    for (size_t i = 0; i < len; i++) low[i] = (char)tolower((unsigned char)s[i]);
    low[len] = '\0';
    for (size_t i = 0; i < sizeof(STOPS) / sizeof(STOPS[0]); i++) {
        if (strcmp(low, STOPS[i]) == 0) return true;
    }
    return false;
}

static bool is_filename_tok(const char *p, size_t l) {
    if (!p || l < 4u) return false;
    size_t last_dot = 0;
    bool has_dot = false;
    for (size_t i = 0; i < l; i++) {
        if (p[i] == '.') { last_dot = i; has_dot = true; }
    }
    if (!has_dot || last_dot < 2u || last_dot + 1u >= l) return false;
    size_t ext_len = l - (last_dot + 1u);
    if (ext_len < 1u || ext_len > 5u) return false;
    for (size_t i = last_dot + 1u; i < l; i++) {
        if (!isalpha((unsigned char)p[i])) return false;
    }
    return true;
}

static bool is_ident_like_tok(const char *p, size_t l) {
    if (!p || l < 4u) return false;
    bool has_up = false, has_lo = false;
    for (size_t i = 0; i < l; i++) {
        unsigned char c = (unsigned char)p[i];
        if (c == '_' || c == '-' || isdigit(c)) return true;
        if (c >= 'A' && c <= 'Z') has_up = true;
        else if (c >= 'a' && c <= 'z') has_lo = true;
    }
    return (has_up && has_lo && l >= 6u);
}

static size_t pick_fm_pattern(const TriPiRecallStore *rs, const char *q, size_t qlen, char *out, size_t cap) {
    int      best_tier = -1;
    uint32_t best_df   = UINT32_MAX;
    size_t   best_len  = 0;
    const char *best_p = NULL;

    size_t i = 0;
    while (i < qlen) {
        while (i < qlen && !(isalnum((unsigned char)q[i]) || q[i] == '_' || q[i] == '-' || q[i] == '.')) i++;
        size_t s = i;
        while (i < qlen && (isalnum((unsigned char)q[i]) || q[i] == '_' || q[i] == '-' || q[i] == '.')) i++;
        size_t e = i;
        while (s < e && (q[s] == '.' || q[s] == '-')) s++;
        while (e > s && (q[e - 1u] == '.' || q[e - 1u] == '-')) e--;
        size_t l = e - s;
        if (l < 6u) continue;
        if (is_filename_tok(q + s, l)) continue;

        bool has_under = false, has_hyphen = false, has_digit = false;
        for (size_t k = s; k < e; k++) {
            if (q[k] == '_') has_under = true;
            else if (q[k] == '-') has_hyphen = true;
            else if (isdigit((unsigned char)q[k])) has_digit = true;
        }
        if (!has_under && !has_hyphen && !has_digit) continue;

        uint32_t df = has_hyphen ? 0u : df_lookup_raw(rs, q + s, l);
        int tier = (df > 0u) ? 2 : (has_hyphen ? 1 : 0);

        bool better = false;
        if (tier > best_tier) {
            better = true;
        } else if (tier == best_tier) {
            if (tier == 2) {
                if (df < best_df || (df == best_df && l > best_len)) better = true;
            } else {
                if (l > best_len) better = true;
            }
        }
        if (better) {
            best_tier = tier;
            best_df   = df;
            best_len  = l;
            best_p    = q + s;
        }
    }
    if (!best_p || best_len == 0u) return 0;
    if (best_len >= cap) best_len = cap - 1u;
    memcpy(out, best_p, best_len);
    out[best_len] = '\0';
    return best_len;
}

static bool mem_contains_word_ci(const char *hay, size_t hlen, const char *ndl, size_t nlen) {
    if (!hay || !ndl || nlen == 0u || nlen > hlen) return false;
    for (size_t i = 0; i + nlen <= hlen; i++) {
        size_t j = 0;
        while (j < nlen && tolower((unsigned char)hay[i + j]) == tolower((unsigned char)ndl[j])) j++;
        if (j == nlen) {
            bool left_ok  = (i == 0u) || !(isalnum((unsigned char)hay[i - 1u]) || hay[i - 1u] == '_');
            bool right_ok = (i + nlen == hlen) || !(isalnum((unsigned char)hay[i + nlen]) || hay[i + nlen] == '_');
            if (left_ok && right_ok) return true;
        }
    }
    return false;
}

static bool mem_contains_subtok_ci(const char *hay, size_t hlen, const char *ndl, size_t nlen) {
    if (!hay || !ndl || nlen == 0u || nlen > hlen) return false;
    for (size_t i = 0; i + nlen <= hlen; i++) {
        size_t j = 0;
        while (j < nlen && tolower((unsigned char)hay[i + j]) == tolower((unsigned char)ndl[j])) j++;
        if (j == nlen) {
            bool left_ok = (i == 0u) || !isalpha((unsigned char)hay[i - 1u]) ||
                           (islower((unsigned char)hay[i - 1u]) && isupper((unsigned char)hay[i]));
            bool right_ok = (i + nlen == hlen) || !isalpha((unsigned char)hay[i + nlen]) ||
                            (islower((unsigned char)hay[i + nlen - 1u]) && isupper((unsigned char)hay[i + nlen]));
            if (left_ok && right_ok) return true;
        }
    }
    return false;
}

static bool mem_contains_stem_ci(const char *hay, size_t hlen, const char *ndl, size_t nlen) {
    if (!hay || !ndl || nlen < 5u) return false;
    for (size_t i = 0; i < nlen; i++) {
        if (!isalpha((unsigned char)ndl[i])) return false;
    }
    char last = (char)tolower((unsigned char)ndl[nlen - 1u]);
    char prev = (char)tolower((unsigned char)ndl[nlen - 2u]);
    if (last == 's' && prev != 's' && nlen - 1u >= 4u) {
        if (mem_contains_ci(hay, hlen, ndl, nlen - 1u)) return true;
    }
    if (nlen >= 6u && prev == 'e' && last == 'd') {
        if (mem_contains_ci(hay, hlen, ndl, nlen - 1u)) return true;
        if (mem_contains_ci(hay, hlen, ndl, nlen - 2u)) return true;
    }
    if (nlen >= 6u &&
        tolower((unsigned char)ndl[nlen - 3u]) == 'i' &&
        prev == 'n' && last == 'g') {
        size_t base = nlen - 3u;
        if (base >= 4u && mem_contains_ci(hay, hlen, ndl, base)) return true;
        if (base >= 5u && tolower((unsigned char)ndl[base - 1u]) == tolower((unsigned char)ndl[base - 2u])) {
            if (mem_contains_ci(hay, hlen, ndl, base - 1u)) return true;
        }
    }
    return false;
}

typedef struct {
    char   term[64];
    size_t len;
    double idf;
    bool   is_ident;
    bool   is_filename;
} RerankTerm;

static void rerank_add_term(RerankTerm *arr, int *n, int cap, const TriPiRecallStore *rs,
                            const char *s, size_t l, bool is_ident, bool is_filename, double scale) {
    if (!s || l < 2u || *n >= cap) return;
    if (l > 63u) l = 63u;
    if (!is_ident && !is_filename && is_recall_stopword(s, l)) return;
    char low[64];
    for (size_t i = 0; i < l; i++) low[i] = (char)tolower((unsigned char)s[i]);
    low[l] = '\0';
    for (int i = 0; i < *n; i++) {
        if (arr[i].len == l && memcmp(arr[i].term, low, l) == 0) return;
    }
    double idf = (rs && rs->df_total_chunks >= 4u)
               ? df_term_idf(rs, low, l)
               : (is_ident ? 3.5 : 1.5);
    RerankTerm *t = &arr[(*n)++];
    memcpy(t->term, low, l + 1u);
    t->len         = l;
    t->idf         = idf * scale;
    t->is_ident    = is_ident;
    t->is_filename = is_filename;
}

static void rerank_extract_subterms(const TriPiRecallStore *rs, const char *s, size_t l,
                                    RerankTerm *subs, int *n_subs, int cap) {
    bool has_under = false;
    bool has_hyphen = false;
    for (size_t i = 0; i < l; i++) {
        if (s[i] == '_') has_under = true;
        else if (s[i] == '-') has_hyphen = true;
    }
    if (has_under) {
        size_t p = 0;
        while (p < l) {
            while (p < l && s[p] == '_') p++;
            size_t ss = p;
            while (p < l && s[p] != '_') p++;
            size_t sl = p - ss;
            if (sl >= 3u && sl < l) {
                rerank_add_term(subs, n_subs, cap, rs, s + ss, sl, false, false, 0.45);
            }
        }
    } else if (has_hyphen) {
        size_t dash = 0;
        while (dash < l && s[dash] != '-') dash++;
        if (dash >= 2u && dash <= 6u && dash + 1u < l) {
            bool all_a = true, all_d = true;
            for (size_t k = 0; k < dash; k++) if (!isalpha((unsigned char)s[k])) all_a = false;
            for (size_t k = dash + 1u; k < l; k++) if (!isdigit((unsigned char)s[k])) all_d = false;
            size_t dlen = l - (dash + 1u);
            if (all_a && all_d && dlen >= 1u && dlen <= 3u) {
                char joined[12];
                memcpy(joined, s, dash);
                memcpy(joined + dash, s + dash + 1u, dlen);
                rerank_add_term(subs, n_subs, cap, rs, joined, dash + dlen, false, false, 0.75);
            }
        }
    } else if (l >= 4u) {
        bool has_up = false, has_lo = false;
        for (size_t i = 0; i < l; i++) {
            if (isupper((unsigned char)s[i])) has_up = true;
            else if (islower((unsigned char)s[i])) has_lo = true;
        }
        if (has_up && has_lo) {
            size_t ps = 0;
            for (size_t i = 1; i < l; i++) {
                bool split = false;
                if (isupper((unsigned char)s[i])) {
                    if (islower((unsigned char)s[i - 1u]) || isdigit((unsigned char)s[i - 1u])) {
                        split = true;
                    } else if (isupper((unsigned char)s[i - 1u]) && (i + 1u) < l && islower((unsigned char)s[i + 1u])) {
                        split = true;
                    }
                }
                if (split) {
                    if (i - ps >= 3u) rerank_add_term(subs, n_subs, cap, rs, s + ps, i - ps, false, false, 0.45);
                    ps = i;
                }
            }
            if (ps > 0u && l - ps >= 3u) {
                rerank_add_term(subs, n_subs, cap, rs, s + ps, l - ps, false, false, 0.45);
            }
        }
    }
}

typedef struct {
    int     orig_idx;
    int64_t chunk_id;
    double  score;
    int     matched_primary;
    uint8_t in_fm;
    int     sp_rank;
} RerankEntry;

static int cmp_rerank_entry(const void *a, const void *b) {
    const RerankEntry *ra = (const RerankEntry *)a;
    const RerankEntry *rb = (const RerankEntry *)b;
    if (ra->score != rb->score) return (ra->score > rb->score) ? -1 : 1;
    if (ra->matched_primary != rb->matched_primary) return (ra->matched_primary > rb->matched_primary) ? -1 : 1;
    if (ra->in_fm != rb->in_fm) return (ra->in_fm > rb->in_fm) ? -1 : 1;
    int spa = (ra->sp_rank >= 0) ? ra->sp_rank : INT32_MAX;
    int spb = (rb->sp_rank >= 0) ? rb->sp_rank : INT32_MAX;
    if (spa != spb) return (spa < spb) ? -1 : 1;
    if (ra->chunk_id != rb->chunk_id) return (ra->chunk_id < rb->chunk_id) ? -1 : 1;
    return (ra->orig_idx < rb->orig_idx) ? -1 : ((ra->orig_idx > rb->orig_idx) ? 1 : 0);
}

void tripi_recall_rerank_hits(
    const TriPiRecallStore *rs,
    const char *query, size_t query_len,
    TriPiRecallHit *hits,
    const uint8_t *in_fm_opt,
    const int *sp_rank_opt,
    int n_hits
) {
    if (!query || query_len == 0u || !hits || n_hits <= 0) return;

    RerankTerm prim[32];
    RerankTerm subs[32];
    int n_prim = 0;
    int n_subs = 0;

    size_t qi = 0;
    while (qi < query_len) {
        while (qi < query_len && !(isalnum((unsigned char)query[qi]) || query[qi] == '_' ||
                                   query[qi] == '-' || query[qi] == '.')) qi++;
        size_t s = qi;
        while (qi < query_len && (isalnum((unsigned char)query[qi]) || query[qi] == '_' ||
                                  query[qi] == '-' || query[qi] == '.')) qi++;
        size_t e = qi;
        while (s < e && (query[s] == '.' || query[s] == '-')) s++;
        while (e > s && (query[e - 1u] == '.' || query[e - 1u] == '-')) e--;
        size_t l = e - s;
        if (l < 2u) continue;
        bool is_fn = is_filename_tok(query + s, l);
        bool is_id = !is_fn && is_ident_like_tok(query + s, l);
        if (is_fn) {
            rerank_add_term(prim, &n_prim, 32, rs, query + s, l, false, true, 1.0);
            const char *dot = (const char *)memrchr(query + s, '.', l);
            if (dot && (size_t)(dot - (query + s)) >= 2u) {
                size_t sl = (size_t)(dot - (query + s));
                rerank_add_term(subs, &n_subs, 32, rs, query + s, sl, false, false, 0.45);
                rerank_extract_subterms(rs, query + s, sl, subs, &n_subs, 32);
            }
        } else {
            if (l >= 3u || is_id) {
                rerank_add_term(prim, &n_prim, 32, rs, query + s, l, is_id, false, 1.0);
            }
            rerank_extract_subterms(rs, query + s, l, subs, &n_subs, 32);
        }
    }

    int n_content_primary = 0;
    for (int t = 0; t < n_prim; t++) {
        if (!prim[t].is_filename) n_content_primary++;
    }

    RerankEntry *entries = (RerankEntry *)malloc((size_t)n_hits * sizeof(RerankEntry));
    TriPiRecallHit *tmp  = (TriPiRecallHit *)malloc((size_t)n_hits * sizeof(TriPiRecallHit));
    if (!entries || !tmp) {
        free(entries);
        free(tmp);
        return;
    }

    for (int i = 0; i < n_hits; i++) {
        const TriPiRecallHit *h = &hits[i];
        const char *body = h->text ? h->text : "";
        size_t body_len  = h->text ? h->text_len : 0u;
        if (body_len > 0u && body[0] == '[') {
            size_t scan = (body_len < 256u) ? body_len : 256u;
            const char *nl = (const char *)memchr(body, '\n', scan);
            if (nl) {
                body_len -= (size_t)(nl + 1 - body);
                body = nl + 1;
            }
        }

        double body_score = 0.0;
        int matched_primary = 0;
        int matched_ident = 0;
        int matched_subs = 0;
        size_t max_matched_prim_len = 0;
        for (int t = 0; t < n_prim; t++) {
            if (prim[t].is_filename) continue;
            if (mem_contains_word_ci(body, body_len, prim[t].term, prim[t].len)) {
                body_score += prim[t].idf * (prim[t].is_ident ? 1.4 : 1.0);
                matched_primary++;
                if (prim[t].is_ident) matched_ident++;
                if (prim[t].len > max_matched_prim_len) max_matched_prim_len = prim[t].len;
            } else if ((prim[t].len >= 5u
                            ? mem_contains_ci(body, body_len, prim[t].term, prim[t].len)
                            : mem_contains_subtok_ci(body, body_len, prim[t].term, prim[t].len)) ||
                       (!prim[t].is_ident && mem_contains_stem_ci(body, body_len, prim[t].term, prim[t].len))) {
                body_score += prim[t].idf * 0.55;
                matched_primary++;
                if (prim[t].is_ident) matched_ident++;
                if (prim[t].len > max_matched_prim_len) max_matched_prim_len = prim[t].len;
            }
        }
        for (int t = 0; t < n_subs; t++) {
            if (mem_contains_ci(body, body_len, subs[t].term, subs[t].len)) {
                body_score += subs[t].idf;
                matched_subs++;
            }
        }
        if (n_content_primary >= 2 && matched_primary >= 2) {
            body_score += 2.5 * ((double)matched_primary / (double)n_content_primary)
                        * log2((double)matched_primary + 1.0);
        }

        /* Body-gated doc_id / basename / sub-token boost */
        double doc_score = 0.0;
        if (h->doc_id[0]) {
            const char *base = strrchr(h->doc_id, '/');
            base = base ? (base + 1) : h->doc_id;
            size_t base_len = strlen(base);
            const char *dot = strrchr(base, '.');
            size_t stem_len = (dot && dot > base) ? (size_t)(dot - base) : base_len;

            bool exact_base = false;
            bool exact_stem = false;
            for (int t = 0; t < n_prim; t++) {
                if (!exact_base && prim[t].len == base_len &&
                    strncasecmp(base, prim[t].term, base_len) == 0) {
                    exact_base = true;
                }
                if (!exact_stem && prim[t].len == stem_len &&
                    strncasecmp(base, prim[t].term, stem_len) == 0) {
                    exact_stem = true;
                }
            }
            if (exact_base) doc_score += 3.0;
            else if (exact_stem) doc_score += 2.2;

            /* Distinct basename sub-token matches (len >= 4, non-stopword) */
            double sub_doc_bonus = 0.0;
            size_t p = 0;
            while (p < stem_len && sub_doc_bonus < 1.8) {
                while (p < stem_len && !(isalnum((unsigned char)base[p]))) p++;
                size_t ss = p;
                while (p < stem_len && isalnum((unsigned char)base[p])) p++;
                size_t sl = p - ss;
                if (sl < 4u || is_recall_stopword(base + ss, sl)) continue;
                bool hit_sub = false;
                for (int t = 0; t < n_prim && !hit_sub; t++) {
                    if (mem_contains_ci(prim[t].term, prim[t].len, base + ss, sl)) hit_sub = true;
                }
                for (int t = 0; t < n_subs && !hit_sub; t++) {
                    if (subs[t].len == sl && strncasecmp(subs[t].term, base + ss, sl) == 0) hit_sub = true;
                }
                if (hit_sub) sub_doc_bonus += 0.45;
            }
            if (sub_doc_bonus > 1.8) sub_doc_bonus = 1.8;
            doc_score += sub_doc_bonus;

            doc_score *= (body_score > 0.0) ? 1.0 : 0.4;
        }

        uint8_t is_fm = (in_fm_opt && in_fm_opt[i]) ? 1u : 0u;
        int spr = sp_rank_opt ? sp_rank_opt[i] : -1;
        double evidence = body_score + doc_score + (is_fm ? 1.5 : 0.0);
        double sp_prior = (spr >= 0) ? (20.0 / (10.0 + (double)spr)) : 0.0;
        double rel_score = evidence;
        if (!is_fm && matched_ident == 0 && doc_score <= 0.0 && matched_subs == 0 &&
            matched_primary <= 1 && (n_content_primary >= 2 || max_matched_prim_len <= 6u)) {
            rel_score *= 0.20;
            if (rel_score > 2.0) rel_score = 2.0;
        }
        hits[i].relevance_score = rel_score;

        entries[i].orig_idx        = i;
        entries[i].chunk_id        = h->chunk_id;
        entries[i].score           = evidence + sp_prior;
        entries[i].matched_primary = matched_primary;
        entries[i].in_fm           = is_fm;
        entries[i].sp_rank         = spr;
    }

    if (n_hits > 1) {
        qsort(entries, (size_t)n_hits, sizeof(RerankEntry), cmp_rerank_entry);
        /* Per-file diversity damping over top-64 entries: preserves rank #0 strictly,
         * keeps relevance_score untouched, and prevents one file's chunks from crowding
         * out corroborating files in multi-file queries. */
        int div_n = (n_hits < 64) ? n_hits : 64;
        bool picked[64];
        int  order[64];
        memset(picked, 0, sizeof(picked));
        picked[0] = true;
        order[0]  = 0;

        for (int pos = 1; pos < div_n; pos++) {
            int    best_j   = -1;
            double best_eff = -1e30;
            for (int j = 0; j < div_n; j++) {
                if (picked[j]) continue;
                const char *cdoc = hits[entries[j].orig_idx].doc_id;
                const char *cbase = strrchr(cdoc, '/');
                cbase = cbase ? (cbase + 1) : cdoc;
                const char *cdot = strrchr(cbase, '.');
                size_t cstem_len = (cdot && cdot > cbase) ? (size_t)(cdot - cbase) : strlen(cbase);

                int doc_cnt  = 0;
                int stem_cnt = 0;
                if (cdoc[0]) {
                    for (int p = 0; p < pos; p++) {
                        const char *pdoc = hits[entries[order[p]].orig_idx].doc_id;
                        if (!pdoc[0]) continue;
                        if (strcmp(cdoc, pdoc) == 0) doc_cnt++;
                        const char *pbase = strrchr(pdoc, '/');
                        pbase = pbase ? (pbase + 1) : pdoc;
                        const char *pdot = strrchr(pbase, '.');
                        size_t pstem_len = (pdot && pdot > pbase) ? (size_t)(pdot - pbase) : strlen(pbase);
                        if (cstem_len > 0u && cstem_len == pstem_len &&
                            memcmp(cbase, pbase, cstem_len) == 0) {
                            stem_cnt++;
                        }
                    }
                }
                double mul = 1.0;
                for (int k = 0; k < doc_cnt; k++) mul *= 0.65;
                if (stem_cnt >= 2) {
                    for (int k = 1; k < stem_cnt; k++) mul *= 0.85;
                }
                double eff = entries[j].score * mul;
                if (best_j < 0 || eff > best_eff + 1e-12) {
                    best_j   = j;
                    best_eff = eff;
                }
            }
            picked[best_j] = true;
            order[pos]     = best_j;
        }
        for (int i = 0; i < div_n; i++) tmp[i] = hits[entries[order[i]].orig_idx];
        for (int i = div_n; i < n_hits; i++) tmp[i] = hits[entries[i].orig_idx];
        memcpy(hits, tmp, (size_t)n_hits * sizeof(TriPiRecallHit));
    }
    free(entries);
    free(tmp);
}

static void populate_hit_from_raw(
    const TriPiRecallStore *rs,
    const tripi_recall_raw_result_t *res,
    size_t idx,
    TriPiRecallHit *dst
) {
    memset(dst, 0, sizeof(*dst));
    dst->chunk_id  = res->chunk_ids[idx];
    dst->pos_start = res->pos_starts[idx];
    dst->pos_end   = res->pos_ends[idx];

    size_t tl = (size_t)res->text_lens[idx];
    dst->text = (char *)malloc(tl + 1u);
    if (dst->text) {
        if (tl > 0) memcpy(dst->text, res->text_buf + res->text_offs[idx], tl);
        dst->text[tl] = '\0';
        dst->text_len = tl;
    }

    const ChunkMeta *cm = meta_find(rs, dst->chunk_id);
    if (cm) {
        snprintf(dst->doc_id, sizeof(dst->doc_id), "%s", cm->doc_id);
        dst->src_byte_start = cm->src_byte_start;
        dst->src_byte_end   = cm->src_byte_end;
        dst->src_char_start = cm->src_char_start;
        dst->src_char_end   = cm->src_char_end;
        dst->src_line_start = cm->src_line_start;
        dst->src_line_end   = cm->src_line_end;
    } else if (dst->text && dst->text_len > 0u) {
        int32_t ls = 0, le = 0;
        if (tripi_recall_parse_chunk_header(dst->text, dst->text_len,
                                            dst->doc_id, sizeof(dst->doc_id), &ls, &le)) {
            dst->src_line_start = ls;
            dst->src_line_end   = le;
        }
    }

    if (rs->is_partition) {
        snprintf(dst->scope_key, sizeof(dst->scope_key), "%s", rs->bound_scope_key);
        dst->is_private = true;
    } else {
        dst->scope_key[0] = '\0';
        dst->is_private = false;
    }

    size_t kl = (size_t)res->tok_lens[idx];
    if (kl > 0 && res->tok_buf) {
        dst->token_ids = (int32_t *)malloc(kl * sizeof(int32_t));
        if (dst->token_ids) {
            for (size_t j = 0; j < kl; j++) {
                dst->token_ids[j] = (int32_t)res->tok_buf[res->tok_offs[idx] + j];
            }
            dst->n_tokens = (int32_t)kl;
        }
    }
}

static bool raw_chunk_is_ep_excluded(const TriPiRecallStore *rs, int64_t cid,
                                     const tripi_recall_raw_result_t *res, size_t idx) {
    const ChunkMeta *cm = meta_find(rs, cid);
    if (cm && tripi_recall_doc_id_has_reserved_ep(cm->doc_id)) return true;
    if (res && res->text_buf && res->text_lens[idx] > 0) {
        char hdr_doc[128];
        int32_t ls = 0, le = 0;
        const char *txt = (const char *)(res->text_buf + res->text_offs[idx]);
        size_t tlen = (size_t)res->text_lens[idx];
        if (tripi_recall_parse_chunk_header(txt, tlen, hdr_doc, sizeof(hdr_doc), &ls, &le) &&
            tripi_recall_doc_id_has_reserved_ep(hdr_doc)) {
            return true;
        }
    }
    return false;
}

static int recall_store_query_single(
    TriPiRecallStore *rs,
    const char *query,
    size_t query_len,
    int top_k,
    bool allow_fm,
    bool exclude_ep,
    TriPiRecallHit **out_hits,
    int *out_n_hits
) {
    if (!rs || !query || query_len == 0 || !out_hits || !out_n_hits) return -1;
    *out_hits   = NULL;
    *out_n_hits = 0;
    if (top_k <= 0) top_k = 4;

    size_t cand_k = (size_t)top_k * 8u;
    if (cand_k < 32u) cand_k = 32u;
    if (cand_k > 64u) cand_k = 64u;
    if (cand_k < (size_t)top_k) cand_k = (size_t)top_k;

    pthread_rwlock_rdlock(&rs->lock);
    if (rs->n_tombstones > 0u) {
        size_t pad = (rs->n_tombstones < 64u) ? rs->n_tombstones : 64u;
        cand_k += pad;
        if (cand_k > 128u) cand_k = 128u;
    }

    char fm_pat[128];
    fm_pat[0] = '\0';
    size_t fm_len = allow_fm ? pick_fm_pattern(rs, query, query_len, fm_pat, sizeof(fm_pat)) : 0u;

    /* Count extra query signals beyond fm_pat to decide whether to fuse Sparse/Hybrid with FM */
    int other_ident_or_file = 0;
    int other_content_words = 0;
    if (fm_len > 0u) {
        size_t qi = 0;
        while (qi < query_len) {
            while (qi < query_len && !(isalnum((unsigned char)query[qi]) || query[qi] == '_' ||
                                       query[qi] == '-' || query[qi] == '.')) qi++;
            size_t s = qi;
            while (qi < query_len && (isalnum((unsigned char)query[qi]) || query[qi] == '_' ||
                                      query[qi] == '-' || query[qi] == '.')) qi++;
            size_t e = qi;
            while (s < e && (query[s] == '.' || query[s] == '-')) s++;
            while (e > s && (query[e - 1u] == '.' || query[e - 1u] == '-')) e--;
            size_t l = e - s;
            if (l < 3u) continue;
            if (l == fm_len && strncasecmp(query + s, fm_pat, fm_len) == 0) continue;
            if (is_filename_tok(query + s, l) || is_ident_like_tok(query + s, l)) {
                other_ident_or_file++;
                other_content_words++;
            } else if (!is_recall_stopword(query + s, l)) {
                other_content_words++;
            }
        }
    }

    tripi_recall_raw_result_t *fm_res = NULL;
    tripi_recall_raw_result_t *sp_res = NULL;

    if (fm_len > 0u) {
        fm_res = rs->tr_query_ex(
            rs->tr_ctx, rs->tbl, 1, 0,
            (const uint8_t *)query, query_len,
            (const uint8_t *)fm_pat, fm_len,
            NULL, 0, cand_k, -1,
            1.0, 0.0, 60, 1, 0
        );
    }

    bool need_sparse = (fm_len == 0u) || (!fm_res) || (fm_res->count == 0u) ||
                       (fm_res->count >= cand_k) || (other_ident_or_file >= 1) ||
                       (other_content_words >= 2);
    if (need_sparse) {
        float *qemb = NULL;
        int mode = 0;
        double ann_w = 0.0;
        if (rs->embed_dim > 0) {
            qemb = (float *)malloc((size_t)rs->embed_dim * sizeof(float));
            if (qemb) {
                recall_compute_embed(rs, query, query_len, qemb);
                mode  = 3; /* Hybrid Sparse BM25 + Native Rust HNSW Dense ANN via RRF */
                ann_w = 0.6;
            }
        }
        if (rs->bm25_enabled && rs->has_bm25_index && rs->tr_query_v2 && rs->bm25_weight > 0.0) {
            sp_res = rs->tr_query_v2(
                rs->tr_ctx, rs->tbl, mode, 0,
                (const uint8_t *)query, query_len,
                NULL, 0,
                qemb, qemb ? (size_t)rs->embed_dim : 0, cand_k, -1,
                1.0, ann_w, rs->bm25_weight, 60, 1, 0
            );
        } else {
            sp_res = rs->tr_query_ex(
                rs->tr_ctx, rs->tbl, mode, 0,
                (const uint8_t *)query, query_len,
                NULL, 0,
                qemb, qemb ? (size_t)rs->embed_dim : 0, cand_k, -1,
                1.0, ann_w, 60, 1, 0
            );
        }
        free(qemb);
    }

    size_t fm_cnt = fm_res ? fm_res->count : 0u;
    size_t sp_cnt = sp_res ? sp_res->count : 0u;
    if (!fm_res && !sp_res) {
        pthread_rwlock_unlock(&rs->lock);
        return -1;
    }
    if (fm_cnt == 0u && sp_cnt == 0u) {
        if (fm_res) rs->tr_res_free(fm_res);
        if (sp_res) rs->tr_res_free(sp_res);
        pthread_rwlock_unlock(&rs->lock);
        return 0;
    }

    size_t max_cand = fm_cnt + sp_cnt;
    TriPiRecallHit *cands = (TriPiRecallHit *)calloc(max_cand, sizeof(TriPiRecallHit));
    uint8_t *in_fm        = (uint8_t *)calloc(max_cand, sizeof(uint8_t));
    int     *sp_rank      = (int *)malloc(max_cand * sizeof(int));
    if (!cands || !in_fm || !sp_rank) {
        free(cands); free(in_fm); free(sp_rank);
        if (fm_res) rs->tr_res_free(fm_res);
        if (sp_res) rs->tr_res_free(sp_res);
        pthread_rwlock_unlock(&rs->lock);
        return -1;
    }

    size_t n_cand = 0;
    for (size_t i = 0; i < fm_cnt; i++) {
        int64_t cid = fm_res->chunk_ids[i];
        if (meta_is_deleted(rs, cid)) continue;
        if (exclude_ep && raw_chunk_is_ep_excluded(rs, cid, fm_res, i)) continue;
        bool dup = false;
        for (size_t j = 0; j < n_cand; j++) {
            if (cands[j].chunk_id == cid) { in_fm[j] = 1u; dup = true; break; }
        }
        if (!dup) {
            populate_hit_from_raw(rs, fm_res, i, &cands[n_cand]);
            in_fm[n_cand]   = 1u;
            sp_rank[n_cand] = -1;
            n_cand++;
        }
    }
    for (size_t i = 0; i < sp_cnt; i++) {
        int64_t cid = sp_res->chunk_ids[i];
        if (meta_is_deleted(rs, cid)) continue;
        if (exclude_ep && raw_chunk_is_ep_excluded(rs, cid, sp_res, i)) continue;
        bool dup = false;
        for (size_t j = 0; j < n_cand; j++) {
            if (cands[j].chunk_id == cid) {
                if (sp_rank[j] < 0) sp_rank[j] = (int)i;
                dup = true;
                break;
            }
        }
        if (!dup) {
            populate_hit_from_raw(rs, sp_res, i, &cands[n_cand]);
            in_fm[n_cand]   = 0u;
            sp_rank[n_cand] = (int)i;
            n_cand++;
        }
    }

    if (n_cand >= 1u) {
        tripi_recall_rerank_hits(rs, query, query_len, cands, in_fm, sp_rank, (int)n_cand);
    }

    pthread_rwlock_unlock(&rs->lock);
    if (fm_res) rs->tr_res_free(fm_res);
    if (sp_res) rs->tr_res_free(sp_res);
    free(in_fm);
    free(sp_rank);

    size_t keep = (n_cand < (size_t)top_k) ? n_cand : (size_t)top_k;
    for (size_t i = keep; i < n_cand; i++) {
        free(cands[i].text);
        free(cands[i].token_ids);
    }
    if (keep == 0u) {
        free(cands);
        cands = NULL;
    }

    *out_hits   = cands;
    *out_n_hits = (int)keep;
    return 0;
}

int tripi_recall_store_query(
    TriPiRecallStore *rs,
    const char *query,
    size_t query_len,
    int top_k,
    bool allow_fm,
    TriPiRecallHit **out_hits,
    int *out_n_hits
) {
    /* Legacy unscoped callers query ONLY the trusted repository partition and exclude ep:: entries. */
    return recall_store_query_single(rs, query, query_len, top_k, allow_fm, true, out_hits, out_n_hits);
}

/* ============================================================================
 * 4b. R2 Scoped Recall Operations (Partitioned Pre-Candidate Isolation)
 * ============================================================================ */
typedef struct {
    TriPiRecallHit hit;
    int            orig_rank;
} MergedScopedHit;

static int cmp_merged_scoped_hit(const void *a, const void *b) {
    const MergedScopedHit *ma = (const MergedScopedHit *)a;
    const MergedScopedHit *mb = (const MergedScopedHit *)b;
    if (ma->hit.relevance_score != mb->hit.relevance_score) {
        return (ma->hit.relevance_score > mb->hit.relevance_score) ? -1 : 1;
    }
    if (ma->hit.is_private != mb->hit.is_private) {
        return ma->hit.is_private ? -1 : 1;
    }
    if (ma->orig_rank != mb->orig_rank) {
        return (ma->orig_rank < mb->orig_rank) ? -1 : 1;
    }
    if (ma->hit.chunk_id != mb->hit.chunk_id) {
        return (ma->hit.chunk_id < mb->hit.chunk_id) ? -1 : 1;
    }
    return strcmp(ma->hit.doc_id, mb->hit.doc_id);
}

int tripi_recall_plan_ingest_scoped(
    TriPiRecallStore *rs,
    const TriPiRecallScope *scope,
    const char *doc_id,
    const char *text,
    size_t text_len,
    const TriPiTokenizer *tok,
    TriPiPld *pld_opt,
    int chunk_chars,
    int overlap_chars
) {
    if (!rs || rs->is_partition || !tripi_recall_scope_validate(scope) || !text || text_len == 0) {
        return -EINVAL;
    }
    if (doc_id && tripi_recall_doc_id_has_reserved_ep(doc_id)) {
        return -EPERM;
    }
    if (scope->mode == TRIPI_RECALL_SCOPE_REPO) {
        return tripi_recall_store_ingest_impl(
            rs, doc_id, text, text_len, tok, pld_opt, chunk_chars, overlap_chars, true, false);
    }
    int acq_err = 0;
    ScopePartition *part = scope_part_acquire(rs, scope, true, &acq_err);
    if (!part || !part->store) {
        scope_part_release(part);
        return (acq_err < 0) ? acq_err : -EIO;
    }
    /* Private scopes NEVER insert tokens into shared PLD caches. */
    int nc = tripi_recall_store_ingest_impl(
        part->store, doc_id, text, text_len, tok, NULL, chunk_chars, overlap_chars, true, false);
    if (nc > 0) {
        (void)recall_store_sync_single(part->store);
    }
    scope_part_release(part);
    return nc;
}

int tripi_recall_plan_ingest_episodic(
    TriPiRecallStore *rs,
    const TriPiRecallScope *scope,
    const char *turn_key,
    const char *text,
    size_t text_len,
    const TriPiTokenizer *tok,
    int chunk_chars,
    int overlap_chars
) {
    if (!rs || rs->is_partition || !tripi_recall_scope_is_private(scope) ||
        !tripi_recall_scope_validate(scope) || !scope_id_valid(turn_key, 64u) ||
        !text || text_len == 0) {
        return -EINVAL;
    }
    char skey[TRIPI_RECALL_SCOPE_KEY_LEN];
    if (tripi_recall_scope_derive_key(scope, skey) != 0) return -EINVAL;

    char ep_doc[128];
    int n = snprintf(ep_doc, sizeof(ep_doc), "ep::%.16s::%s", skey, turn_key);
    if (n <= 0 || (size_t)n >= sizeof(ep_doc)) return -EINVAL;

    int acq_err = 0;
    ScopePartition *part = scope_part_acquire(rs, scope, true, &acq_err);
    if (!part || !part->store) {
        scope_part_release(part);
        return (acq_err < 0) ? acq_err : -EIO;
    }
    /* Episodic private turns NEVER enter shared PLD. */
    int nc = tripi_recall_store_ingest_impl(
        part->store, ep_doc, text, text_len, tok, NULL, chunk_chars, overlap_chars, true, true);
    if (nc > 0) {
        (void)recall_store_sync_single(part->store);
    }
    scope_part_release(part);
    return nc;
}

int tripi_recall_plan_query_scoped(
    TriPiRecallStore *rs,
    const TriPiRecallScope *scope,
    const char *query,
    size_t query_len,
    int top_k,
    bool allow_fm,
    TriPiRecallHit **out_hits,
    int *out_n_hits
) {
    if (!rs || rs->is_partition || !tripi_recall_scope_validate(scope) ||
        !query || query_len == 0 || !out_hits || !out_n_hits) {
        return -EINVAL;
    }
    *out_hits   = NULL;
    *out_n_hits = 0;
    if (top_k <= 0) top_k = 4;

    if (scope->mode == TRIPI_RECALL_SCOPE_REPO) {
        return recall_store_query_single(rs, query, query_len, top_k, allow_fm, true, out_hits, out_n_hits);
    }

    TriPiRecallHit *priv_hits = NULL;
    int n_priv = 0;
    ScopePartition *part = scope_part_acquire(rs, scope, false, NULL);
    if (part && part->store) {
        /* Private partition owns ONLY this scope's chunks (incl. its own server-bound ep:: turns). */
        int rc = recall_store_query_single(part->store, query, query_len, top_k, allow_fm,
                                           false, &priv_hits, &n_priv);
        scope_part_release(part);
        if (rc != 0) return rc;
    } else if (part) {
        scope_part_release(part);
    }

    if (!scope->allow_repo) {
        *out_hits   = priv_hits;
        *out_n_hits = n_priv;
        return 0;
    }

    TriPiRecallHit *repo_hits = NULL;
    int n_repo = 0;
    int rc_repo = recall_store_query_single(rs, query, query_len, top_k, allow_fm,
                                            true, &repo_hits, &n_repo);
    if (rc_repo != 0) {
        tripi_recall_hits_free(priv_hits, n_priv);
        return rc_repo;
    }
    if (n_priv == 0) {
        tripi_recall_hits_free(priv_hits, n_priv);
        *out_hits   = repo_hits;
        *out_n_hits = n_repo;
        return 0;
    }
    if (n_repo == 0) {
        tripi_recall_hits_free(repo_hits, n_repo);
        *out_hits   = priv_hits;
        *out_n_hits = n_priv;
        return 0;
    }

    /* Merge independently-scored private + repo hit lists without mixing DF stats */
    size_t tot = (size_t)n_priv + (size_t)n_repo;
    MergedScopedHit *mh = (MergedScopedHit *)calloc(tot, sizeof(MergedScopedHit));
    TriPiRecallHit  *res = (TriPiRecallHit *)calloc((size_t)top_k, sizeof(TriPiRecallHit));
    if (!mh || !res) {
        free(mh); free(res);
        tripi_recall_hits_free(priv_hits, n_priv);
        tripi_recall_hits_free(repo_hits, n_repo);
        return -ENOMEM;
    }
    size_t k = 0;
    for (int i = 0; i < n_priv; i++) { mh[k].hit = priv_hits[i]; mh[k].orig_rank = i; k++; }
    for (int i = 0; i < n_repo; i++) { mh[k].hit = repo_hits[i]; mh[k].orig_rank = i; k++; }
    free(priv_hits);
    free(repo_hits);

    qsort(mh, tot, sizeof(MergedScopedHit), cmp_merged_scoped_hit);
    size_t keep = (tot < (size_t)top_k) ? tot : (size_t)top_k;
    for (size_t i = 0; i < keep; i++) res[i] = mh[i].hit;
    for (size_t i = keep; i < tot; i++) {
        free(mh[i].hit.text);
        free(mh[i].hit.token_ids);
    }
    free(mh);

    *out_hits   = res;
    *out_n_hits = (int)keep;
    return 0;
}

int tripi_recall_plan_delete_doc_scoped(
    TriPiRecallStore *rs,
    const TriPiRecallScope *scope,
    const char *doc_id
) {
    if (!rs || rs->is_partition || !tripi_recall_scope_validate(scope) || !doc_id || !doc_id[0]) {
        return -EINVAL;
    }
    if (scope->mode == TRIPI_RECALL_SCOPE_REPO) {
        return tripi_recall_store_delete_doc(rs, doc_id);
    }
    ScopePartition *part = scope_part_acquire(rs, scope, false, NULL);
    if (!part || !part->store) {
        scope_part_release(part);
        return 0;
    }
    int rc = tripi_recall_store_delete_doc(part->store, doc_id);
    if (rc > 0) (void)recall_store_sync_single(part->store);
    scope_part_release(part);
    return rc;
}

int tripi_recall_plan_delete_scope(
    TriPiRecallStore *rs,
    const TriPiRecallScope *scope
) {
    if (!rs || rs->is_partition || !tripi_recall_scope_is_private(scope) ||
        !tripi_recall_scope_validate(scope)) {
        return -EPERM;
    }
    char target_key[TRIPI_RECALL_SCOPE_KEY_LEN];
    if (tripi_recall_scope_derive_key(scope, target_key) != 0) return -EINVAL;

    ScopePartition **detached = NULL;
    size_t n_det = 0;

    pthread_mutex_lock(&rs->scope_mu);
    if (rs->n_scopes > 0) {
        detached = (ScopePartition **)malloc(rs->n_scopes * sizeof(ScopePartition *));
        if (!detached) {
            pthread_mutex_unlock(&rs->scope_mu);
            return -ENOMEM;
        }
        size_t keep = 0;
        for (size_t i = 0; i < rs->n_scopes; i++) {
            ScopePartition *p = rs->scopes[i];
            bool match = false;
            if (p && !p->deleted) {
                if (scope->mode == TRIPI_RECALL_SCOPE_CONVERSATION) {
                    match = (strcmp(p->scope_key, target_key) == 0 &&
                             p->scope.mode == TRIPI_RECALL_SCOPE_CONVERSATION &&
                             strcmp(p->scope.tenant_id, scope->tenant_id) == 0 &&
                             strcmp(p->scope.conv_id, scope->conv_id) == 0);
                } else {
                    /* TENANT deletion deletes tenant partition + all conversations of that tenant */
                    match = (strcmp(p->scope.tenant_id, scope->tenant_id) == 0);
                }
            }
            if (match) {
                p->deleted       = true;
                p->active_in_reg = false;
                detached[n_det++] = p;
            } else {
                rs->scopes[keep++] = p;
            }
        }
        rs->n_scopes = keep;
        if (n_det > 0) {
            rs->scopes_dirty = true;
            (void)scope_registry_save_locked(rs);
        }
    }
    pthread_mutex_unlock(&rs->scope_mu);

    for (size_t i = 0; i < n_det; i++) {
        scope_part_release(detached[i]);
    }
    free(detached);
    return (int)n_det;
}

int tripi_recall_plan_reindex_scoped_under_root(
    TriPiRecallStore *rs,
    const TriPiRecallScope *scope,
    const char *root_path,
    const char *target_path,
    const TriPiTokenizer *tok_opt,
    TriPiPld *pld_opt,
    int chunk_chars,
    int overlap_chars,
    size_t max_file_bytes,
    bool incremental,
    bool prune_missing,
    bool verbose,
    TriPiRecallIndexStats *out_stats
) {
    if (!rs || rs->is_partition || !tripi_recall_scope_validate(scope)) return -EINVAL;
    /* R2: Private scopes are NEVER allowed to index client-chosen filesystem paths. */
    if (tripi_recall_scope_is_private(scope)) return -EPERM;
    return tripi_recall_store_index_path_under_root(
        rs, root_path, target_path, tok_opt, pld_opt, chunk_chars, overlap_chars,
        max_file_bytes, incremental, prune_missing, verbose, out_stats);
}

int tripi_recall_plan_reindex_scoped(
    TriPiRecallStore *rs,
    const TriPiRecallScope *scope,
    const char *path,
    const TriPiTokenizer *tok_opt,
    TriPiPld *pld_opt,
    int chunk_chars,
    int overlap_chars,
    size_t max_file_bytes,
    bool incremental,
    bool prune_missing,
    bool verbose,
    TriPiRecallIndexStats *out_stats
) {
    return tripi_recall_plan_reindex_scoped_under_root(
        rs, scope, NULL, path, tok_opt, pld_opt, chunk_chars, overlap_chars,
        max_file_bytes, incremental, prune_missing, verbose, out_stats);
}

int tripi_recall_plan_stitch_and_distill_scoped(
    TriPiRecallStore *rs,
    const TriPiRecallScope *scope,
    const char *query,
    size_t query_len,
    const TriPiRecallHit *hits,
    int n_hits,
    size_t max_chars,
    TriPiRecallSpan **out_spans,
    int *out_n_spans
) {
    if (!out_spans || !out_n_spans || !tripi_recall_scope_validate(scope)) return -EINVAL;
    *out_spans   = NULL;
    *out_n_spans = 0;
    if (!hits || n_hits <= 0) return 0;

    char skey[TRIPI_RECALL_SCOPE_KEY_LEN];
    if (tripi_recall_scope_derive_key(scope, skey) != 0) return -EINVAL;

    TriPiRecallHit *allowed = (TriPiRecallHit *)calloc((size_t)n_hits, sizeof(TriPiRecallHit));
    if (!allowed) return -ENOMEM;
    int n_allowed = 0;
    for (int i = 0; i < n_hits; i++) {
        const TriPiRecallHit *h = &hits[i];
        bool ok = false;
        if (scope->mode == TRIPI_RECALL_SCOPE_REPO) {
            ok = (!h->is_private && h->scope_key[0] == '\0' &&
                  !tripi_recall_doc_id_has_reserved_ep(h->doc_id));
        } else {
            if (h->is_private && strcmp(h->scope_key, skey) == 0) {
                ok = true;
            } else if (scope->allow_repo && !h->is_private && h->scope_key[0] == '\0' &&
                       !tripi_recall_doc_id_has_reserved_ep(h->doc_id)) {
                ok = true;
            }
        }
        if (ok) allowed[n_allowed++] = *h;
    }

    if (n_allowed == 0) {
        free(allowed);
        return 0;
    }

    TriPiRecallStore *df_store = rs;
    ScopePartition *part = NULL;
    if (rs && !rs->is_partition && tripi_recall_scope_is_private(scope)) {
        part = scope_part_acquire(rs, scope, false, NULL);
        df_store = (part && part->store) ? part->store : NULL;
    }
    int rc = tripi_recall_stitch_and_distill(df_store, query, query_len,
                                             allowed, n_allowed, max_chars,
                                             out_spans, out_n_spans);
    scope_part_release(part);
    free(allowed);
    return rc;
}

uint64_t tripi_recall_plan_scope_chunk_count(TriPiRecallStore *rs, const TriPiRecallScope *scope) {
    if (!rs || rs->is_partition || !tripi_recall_scope_validate(scope)) return 0u;
    if (scope->mode == TRIPI_RECALL_SCOPE_REPO) return tripi_recall_store_chunk_count(rs);
    ScopePartition *part = scope_part_acquire(rs, scope, false, NULL);
    if (!part || !part->store) {
        scope_part_release(part);
        return 0u;
    }
    uint64_t c = tripi_recall_store_chunk_count(part->store);
    scope_part_release(part);
    return c;
}

uint32_t tripi_recall_plan_scope_df_chunks(TriPiRecallStore *rs, const TriPiRecallScope *scope) {
    if (!rs || rs->is_partition || !tripi_recall_scope_validate(scope)) return 0u;
    if (scope->mode == TRIPI_RECALL_SCOPE_REPO) {
        pthread_rwlock_rdlock(&rs->lock);
        uint32_t v = rs->df_total_chunks;
        pthread_rwlock_unlock(&rs->lock);
        return v;
    }
    ScopePartition *part = scope_part_acquire(rs, scope, false, NULL);
    if (!part || !part->store) {
        scope_part_release(part);
        return 0u;
    }
    pthread_rwlock_rdlock(&part->store->lock);
    uint32_t v = part->store->df_total_chunks;
    pthread_rwlock_unlock(&part->store->lock);
    scope_part_release(part);
    return v;
}

double tripi_recall_plan_scope_term_idf(
    TriPiRecallStore *rs,
    const TriPiRecallScope *scope,
    const char *term,
    size_t term_len
) {
    if (!rs || rs->is_partition || !tripi_recall_scope_validate(scope) || !term || term_len == 0u) {
        return 1.0;
    }
    if (scope->mode == TRIPI_RECALL_SCOPE_REPO) {
        pthread_rwlock_rdlock(&rs->lock);
        double idf = df_term_idf(rs, term, term_len);
        pthread_rwlock_unlock(&rs->lock);
        return idf;
    }
    ScopePartition *part = scope_part_acquire(rs, scope, false, NULL);
    if (!part || !part->store) {
        scope_part_release(part);
        return 1.0;
    }
    pthread_rwlock_rdlock(&part->store->lock);
    double idf = df_term_idf(part->store, term, term_len);
    pthread_rwlock_unlock(&part->store->lock);
    scope_part_release(part);
    return idf;
}

void tripi_recall_hits_free(TriPiRecallHit *hits, int n_hits) {
    if (!hits) return;
    for (int i = 0; i < n_hits; i++) {
        free(hits[i].text);
        free(hits[i].token_ids);
    }
    free(hits);
}

/* ============================================================================
 * 5. Coordinate Stitching & Corpus-IDF Distillation
 * ============================================================================ */
typedef struct {
    const TriPiRecallHit *hit;
    int orig_idx;
} HitRef;

static int cmp_hit_coord(const void *a, const void *b) {
    const HitRef *ra = (const HitRef *)a;
    const HitRef *rb = (const HitRef *)b;
    const TriPiRecallHit *ha = ra->hit;
    const TriPiRecallHit *hb = rb->hit;
    if (ha->is_private != hb->is_private) return ha->is_private ? 1 : -1;
    int sc = strcmp(ha->scope_key, hb->scope_key);
    if (sc != 0) return sc;
    int dc = strcmp(ha->doc_id, hb->doc_id);
    if (dc != 0) return dc;
    if (ha->src_byte_start != hb->src_byte_start) return (ha->src_byte_start < hb->src_byte_start) ? -1 : 1;
    if (ha->pos_start != hb->pos_start) return (ha->pos_start < hb->pos_start) ? -1 : 1;
    return (ra->orig_idx < rb->orig_idx) ? -1 : ((ra->orig_idx > rb->orig_idx) ? 1 : 0);
}

static int cmp_span_rank(const void *a, const void *b) {
    const TriPiRecallSpan *sa = (const TriPiRecallSpan *)a;
    const TriPiRecallSpan *sb = (const TriPiRecallSpan *)b;
    if (sa->best_rank != sb->best_rank) return (sa->best_rank < sb->best_rank) ? -1 : 1;
    if (sa->idf_score != sb->idf_score) return (sa->idf_score > sb->idf_score) ? -1 : 1;
    if (sa->hit_count != sb->hit_count) return (sa->hit_count > sb->hit_count) ? -1 : 1;
    int dc = strcmp(sa->doc_id, sb->doc_id);
    if (dc != 0) return dc;
    if (sa->src_byte_start != sb->src_byte_start) return (sa->src_byte_start < sb->src_byte_start) ? -1 : 1;
    return (sa->pos_start < sb->pos_start) ? -1 : ((sa->pos_start > sb->pos_start) ? 1 : 0);
}

static bool mem_contains_ci(const char *hay, size_t hlen, const char *ndl, size_t nlen) {
    if (!hay || !ndl || nlen == 0 || nlen > hlen) return false;
    for (size_t i = 0; i + nlen <= hlen; i++) {
        size_t j = 0;
        while (j < nlen && tolower((unsigned char)hay[i + j]) == tolower((unsigned char)ndl[j])) j++;
        if (j == nlen) return true;
    }
    return false;
}

static double score_text_idf(const TriPiRecallStore *rs, const char *q, size_t qlen,
                             const char *txt, size_t tlen) {
    if (!txt || tlen == 0) return 0.0;
    double score = 0.0;
    size_t i = 0;
    while (i < qlen) {
        while (i < qlen && !(isalnum((unsigned char)q[i]) || q[i] == '_' || q[i] == '-')) i++;
        size_t s = i;
        while (i < qlen && (isalnum((unsigned char)q[i]) || q[i] == '_' || q[i] == '-')) i++;
        size_t wl = i - s;
        if (wl >= 3u) {
            if (wl > 63u) wl = 63u;
            if (mem_contains_ci(txt, tlen, q + s, wl)) {
                score += df_term_idf(rs, q + s, wl);
            }
        }
    }
    return score;
}

int tripi_recall_stitch_and_distill(
    TriPiRecallStore *rs,
    const char *query,
    size_t query_len,
    const TriPiRecallHit *hits,
    int n_hits,
    size_t max_chars,
    TriPiRecallSpan **out_spans,
    int *out_n_spans
) {
    if (!out_spans || !out_n_spans) return -1;
    *out_spans   = NULL;
    *out_n_spans = 0;
    if (!hits || n_hits <= 0) return 0;
    if (max_chars == 0) max_chars = 6000u;

    HitRef *refs = (HitRef *)malloc((size_t)n_hits * sizeof(HitRef));
    if (!refs) return -1;
    for (int i = 0; i < n_hits; i++) { refs[i].hit = &hits[i]; refs[i].orig_idx = i; }
    qsort(refs, (size_t)n_hits, sizeof(HitRef), cmp_hit_coord);

    TriPiRecallSpan *spans = (TriPiRecallSpan *)calloc((size_t)n_hits, sizeof(TriPiRecallSpan));
    if (!spans) { free(refs); return -1; }
    int ns = 0;

    if (rs) pthread_rwlock_rdlock(&rs->lock);
    for (int i = 0; i < n_hits; i++) {
        const TriPiRecallHit *h = refs[i].hit;
        if (!h->text || h->text_len == 0) continue;
        bool merge = false;
        if (ns > 0) {
            TriPiRecallSpan *prev = &spans[ns - 1];
            if (prev->is_private == h->is_private &&
                strcmp(prev->scope_key, h->scope_key) == 0 &&
                strcmp(prev->doc_id, h->doc_id) == 0 && prev->src_byte_end > 0 && h->src_byte_start > 0 &&
                h->src_byte_start <= prev->src_byte_end + 64) {
                merge = true;
            }
        }
        if (merge) {
            TriPiRecallSpan *prev = &spans[ns - 1];
            /* Strip redundant header line and overlapping byte prefix cleanly on UTF-8 boundary */
            const char *add = h->text;
            size_t add_len  = h->text_len;
            if (add[0] == '[') {
                const char *nl = memchr(add, '\n', add_len);
                if (nl) { add_len -= (size_t)(nl + 1 - add); add = nl + 1; }
            }
            if (h->src_byte_start < prev->src_byte_end) {
                size_t ov = (size_t)(prev->src_byte_end - h->src_byte_start);
                if (ov < add_len) {
                    ov = tripi_utf8_snap_boundary(add, add_len, ov);
                    add += ov;
                    add_len -= ov;
                } else {
                    add_len = 0;
                }
            }
            if (add_len > 0) {
                char *nb = (char *)realloc(prev->text, prev->text_len + add_len + 2u);
                if (nb) {
                    memcpy(nb + prev->text_len, add, add_len);
                    prev->text_len += add_len;
                    nb[prev->text_len] = '\0';
                    prev->text = nb;
                }
            }
            if (h->pos_end > prev->pos_end)               prev->pos_end        = h->pos_end;
            if (h->src_byte_end > prev->src_byte_end)     prev->src_byte_end   = h->src_byte_end;
            if (h->src_char_end > prev->src_char_end)     prev->src_char_end   = h->src_char_end;
            if (h->src_line_end > prev->src_line_end)     prev->src_line_end   = h->src_line_end;
            prev->idf_score += score_text_idf(rs, query, query_len, h->text, h->text_len);
            if (refs[i].orig_idx < prev->best_rank)       prev->best_rank      = refs[i].orig_idx;
            prev->hit_count++;
        } else {
            TriPiRecallSpan *sp = &spans[ns++];
            snprintf(sp->doc_id, sizeof(sp->doc_id), "%s", h->doc_id);
            sp->pos_start      = h->pos_start;
            sp->pos_end        = h->pos_end;
            sp->src_byte_start = h->src_byte_start;
            sp->src_byte_end   = h->src_byte_end;
            sp->src_char_start = h->src_char_start;
            sp->src_char_end   = h->src_char_end;
            sp->src_line_start = h->src_line_start;
            sp->src_line_end   = h->src_line_end;
            sp->text = (char *)malloc(h->text_len + 1u);
            if (sp->text) {
                memcpy(sp->text, h->text, h->text_len);
                sp->text[h->text_len] = '\0';
                sp->text_len = h->text_len;
            }
            sp->idf_score  = score_text_idf(rs, query, query_len, h->text, h->text_len);
            sp->best_rank  = refs[i].orig_idx;
            sp->hit_count  = 1;
            snprintf(sp->scope_key, sizeof(sp->scope_key), "%s", h->scope_key);
            sp->is_private = h->is_private;
        }
    }

    /* Restore retrieval rank + corroboration order after temporary coordinate stitching */
    if (ns > 1) {
        qsort(spans, (size_t)ns, sizeof(TriPiRecallSpan), cmp_span_rank);
    }

    /* Relevance-weighted packing + non-aborting Corpus-IDF distillation (strict <= max_chars) */
    size_t total_chars = 0;
    for (int i = 0; i < ns; i++) total_chars += spans[i].text_len;
    if (total_chars > max_chars && ns > 0) {
        size_t rem = max_chars;
        int kept_ns = 0;
        for (int i = 0; i < ns; i++) {
            TriPiRecallSpan *sp = &spans[i];
            if (!sp->text || sp->text_len == 0 || rem == 0 || (i > 0 && rem < 16u)) {
                free(sp->text);
                sp->text = NULL;
                sp->text_len = 0;
                continue;
            }
            /* Rank-weighted share over the spans that can be meaningfully funded */
            int max_funded = (int)(rem / 64u);
            if (max_funded < 1) max_funded = 1;
            int end_k = (i + max_funded < ns) ? (i + max_funded) : ns;
            double w_self = 1.0 / (double)(i + 1);
            double w_sum  = 0.0;
            for (int k = i; k < end_k; k++) {
                w_sum += 1.0 / (double)(k + 1);
            }
            size_t span_budget = (w_sum > 0.0) ? (size_t)((double)rem * (w_self / w_sum)) : rem;
            if (span_budget == 0) span_budget = 1u;
            if (span_budget > rem) span_budget = rem;

            if (sp->text_len > span_budget) {
                /* Score lines by IDF and retain highest-IDF lines that fit, preserving doc order */
                size_t cap_l = 128, nl = 0;
                const char **ls = (const char **)malloc(cap_l * sizeof(const char *));
                size_t *ll = (size_t *)malloc(cap_l * sizeof(size_t));
                double *sc = (double *)malloc(cap_l * sizeof(double));
                bool oom = (!ls || !ll || !sc);
                if (!oom) {
                    const char *p = sp->text, *end = sp->text + sp->text_len;
                    while (p < end) {
                        const char *e = memchr(p, '\n', (size_t)(end - p));
                        size_t l = e ? (size_t)(e - p + 1) : (size_t)(end - p);
                        if (nl >= cap_l) {
                            size_t ncap = cap_l * 2u;
                            const char **nls = (const char **)realloc(ls, ncap * sizeof(const char *));
                            if (!nls) { oom = true; break; }
                            ls = nls;
                            size_t *nll = (size_t *)realloc(ll, ncap * sizeof(size_t));
                            if (!nll) { oom = true; break; }
                            ll = nll;
                            double *nsc = (double *)realloc(sc, ncap * sizeof(double));
                            if (!nsc) { oom = true; break; }
                            sc = nsc;
                            cap_l = ncap;
                        }
                        ls[nl] = p; ll[nl] = l;
                        sc[nl] = (nl == 0 && p[0] == '[') ? 1e6 : score_text_idf(rs, query, query_len, p, l);
                        nl++;
                        p += l;
                    }
                }
                uint8_t *state = (!oom && nl > 0) ? (uint8_t *)calloc(nl, sizeof(uint8_t)) : NULL;
                if (state) {
                    size_t used = 0;
                    for (;;) {
                        int best = -1; double bv = -1.0;
                        for (size_t j = 0; j < nl; j++) {
                            if (state[j] == 0 && sc[j] > bv) { bv = sc[j]; best = (int)j; }
                        }
                        if (best < 0) break;
                        if (used + ll[best] > span_budget) {
                            state[best] = 2; /* skip oversized line and continue checking smaller lines */
                            continue;
                        }
                        state[best] = 1;
                        used += ll[best];
                    }
                    if (used > 0) {
                        char *dist = (char *)malloc(used + 1u);
                        if (dist) {
                            size_t o = 0;
                            for (size_t j = 0; j < nl; j++) {
                                if (state[j] == 1) { memcpy(dist + o, ls[j], ll[j]); o += ll[j]; }
                            }
                            dist[o] = '\0';
                            free(sp->text);
                            sp->text     = dist;
                            sp->text_len = o;
                        } else {
                            oom = true;
                        }
                    } else {
                        /* No single line fit: UTF-8-snap-truncate the highest-IDF line */
                        size_t best_j = 0;
                        double bv = sc[0];
                        for (size_t j = 1; j < nl; j++) {
                            if (sc[j] > bv) { bv = sc[j]; best_j = j; }
                        }
                        size_t cut = tripi_utf8_snap_boundary(ls[best_j], ll[best_j], span_budget);
                        if (cut > 0) {
                            char *dist = (char *)malloc(cut + 1u);
                            if (dist) {
                                memcpy(dist, ls[best_j], cut);
                                dist[cut] = '\0';
                                free(sp->text);
                                sp->text     = dist;
                                sp->text_len = cut;
                            } else {
                                oom = true;
                            }
                        } else {
                            free(sp->text);
                            sp->text     = NULL;
                            sp->text_len = 0;
                        }
                    }
                    free(state);
                } else {
                    oom = true;
                }
                free(ls); free(ll); free(sc);
                /* Fallback on OOM: enforce span_budget in-place on UTF-8 boundary */
                if (oom && sp->text && sp->text_len > span_budget) {
                    size_t cut = tripi_utf8_snap_boundary(sp->text, sp->text_len, span_budget);
                    sp->text[cut] = '\0';
                    sp->text_len  = cut;
                    if (cut == 0) {
                        free(sp->text);
                        sp->text = NULL;
                    }
                }
            }

            if (sp->text && sp->text_len > 0) {
                if (sp->text_len <= rem) rem -= sp->text_len;
                else rem = 0;
                if (kept_ns != i) {
                    spans[kept_ns] = *sp;
                    memset(sp, 0, sizeof(*sp));
                }
                kept_ns++;
            } else {
                free(sp->text);
                sp->text = NULL;
                sp->text_len = 0;
            }
        }
        ns = kept_ns;
    }
    if (rs) pthread_rwlock_unlock(&rs->lock);
    free(refs);

    *out_spans   = spans;
    *out_n_spans = ns;
    return 0;
}

void tripi_recall_spans_free(TriPiRecallSpan *spans, int n_spans) {
    if (!spans) return;
    for (int i = 0; i < n_spans; i++) free(spans[i].text);
    free(spans);
}

/* ============================================================================
 * 5b. Context/Headroom-Aware Recall Budgeting & Bounded Injection Packer
 * ============================================================================ */
typedef struct {
    char  *buf;
    size_t len;
    size_t cap;
    bool   oom;
} RecallStrBuf;

static void rsb_init(RecallStrBuf *b, size_t init_cap) {
    b->cap = init_cap ? init_cap : 512u;
    b->buf = (char *)malloc(b->cap);
    b->len = 0;
    b->oom = (b->buf == NULL);
    if (b->buf) b->buf[0] = '\0';
}

static void rsb_append(RecallStrBuf *b, const char *s, size_t n) {
    if (b->oom || !s || n == 0) return;
    if (b->len + n + 1u > b->cap) {
        size_t ncap = b->cap ? b->cap : 512u;
        while (ncap < b->len + n + 1u) ncap *= 2u;
        char *nb = (char *)realloc(b->buf, ncap);
        if (!nb) { b->oom = true; return; }
        b->buf = nb;
        b->cap = ncap;
    }
    memcpy(b->buf + b->len, s, n);
    b->len += n;
    b->buf[b->len] = '\0';
}

static void rsb_puts(RecallStrBuf *b, const char *s) {
    if (s) rsb_append(b, s, strlen(s));
}

int32_t tripi_recall_compute_budget(
    int32_t tmax,
    int32_t effective_ctx,
    int32_t base_toks,
    int32_t max_new,
    int32_t *out_max_prompt_toks,
    size_t  *out_max_chars
) {
    if (out_max_prompt_toks) *out_max_prompt_toks = 0;
    if (out_max_chars) *out_max_chars = 0;
    if (tmax <= 1 || base_toks <= 0) return 0;

    int32_t ctx_lim = (effective_ctx > 0 && effective_ctx < tmax) ? effective_ctx : tmax;
    if (ctx_lim <= 1) return 0;

    int32_t gen_headroom = (max_new > 0) ? max_new : 256;
    int32_t max_headroom = ctx_lim / 4;
    if (max_headroom < 64) max_headroom = (ctx_lim > 64) ? 64 : (ctx_lim / 2);
    if (gen_headroom > max_headroom) gen_headroom = max_headroom;
    if (gen_headroom < 1) gen_headroom = 1;

    int32_t max_prompt = ctx_lim - gen_headroom;
    if (max_prompt >= tmax) max_prompt = tmax - 1;
    if (max_prompt <= 0) return 0;

    if (out_max_prompt_toks) *out_max_prompt_toks = max_prompt;

    int32_t avail = max_prompt - base_toks - 16;
    int32_t cap = ctx_lim / 2;
    if (avail > cap) avail = cap;
    if (avail <= 0) return 0;

    size_t mc = (size_t)avail * 3u;
    if (mc > 32768u) mc = 32768u;
    if (out_max_chars) *out_max_chars = mc;
    return avail;
}

static size_t recall_toks_to_chars_cap(int32_t toks) {
    if (toks <= 0) return 0u;
    uint64_t c = (uint64_t)toks * 3u;
    if (c > 32768u) c = 32768u;
    return (size_t)c;
}

int tripi_recall_split_dual_budget(
    int32_t total_budget_toks,
    int32_t episodic_pct,
    int32_t episodic_demand_toks,
    int32_t repo_demand_toks,
    TriPiRecallDualBudget *out
) {
    if (!out) return -EINVAL;
    memset(out, 0, sizeof(*out));

    int32_t pct = (episodic_pct < 0)
                ? TRIPI_RECALL_DEFAULT_EPISODIC_PCT
                : ((episodic_pct > 100) ? 100 : episodic_pct);
    out->episodic_pct         = pct;
    out->episodic_demand_toks = episodic_demand_toks;
    out->repo_demand_toks     = repo_demand_toks;

    if (total_budget_toks <= 0) {
        return 0;
    }

    out->total_budget_toks  = total_budget_toks;
    int32_t ep_base         = (int32_t)(((int64_t)total_budget_toks * (int64_t)pct) / 100);
    int32_t repo_base       = total_budget_toks - ep_base;
    out->episodic_base_toks = ep_base;
    out->repo_base_toks     = repo_base;

    int32_t ep_dem = (episodic_demand_toks < 0 || episodic_demand_toks > total_budget_toks)
                   ? total_budget_toks : episodic_demand_toks;
    int32_t rp_dem = (repo_demand_toks < 0 || repo_demand_toks > total_budget_toks)
                   ? total_budget_toks : repo_demand_toks;

    int32_t ep_alloc = (ep_dem < ep_base) ? ep_dem : ep_base;
    int32_t rp_alloc = (rp_dem < repo_base) ? rp_dem : repo_base;

    int32_t ep_unused = ep_base - ep_alloc;
    int32_t rp_unused = repo_base - rp_alloc;

    /* Bidirectional unused-budget rollover: unused episodic -> repo, unused repo -> episodic */
    int32_t rp_extra_need   = rp_dem - rp_alloc;
    int32_t roll_ep_to_repo = (ep_unused < rp_extra_need) ? ep_unused : rp_extra_need;
    if (roll_ep_to_repo < 0) roll_ep_to_repo = 0;
    rp_alloc += roll_ep_to_repo;

    int32_t ep_extra_need   = ep_dem - ep_alloc;
    int32_t roll_repo_to_ep = (rp_unused < ep_extra_need) ? rp_unused : ep_extra_need;
    if (roll_repo_to_ep < 0) roll_repo_to_ep = 0;
    ep_alloc += roll_repo_to_ep;

    out->episodic_budget_toks = ep_alloc;
    out->repo_budget_toks     = rp_alloc;
    out->rollover_ep_to_repo  = roll_ep_to_repo;
    out->rollover_repo_to_ep  = roll_repo_to_ep;
    out->unused_total_toks    = total_budget_toks - ep_alloc - rp_alloc;
    out->episodic_max_chars   = recall_toks_to_chars_cap(ep_alloc);
    out->repo_max_chars       = recall_toks_to_chars_cap(rp_alloc);
    return 0;
}

int32_t tripi_recall_compute_dual_budget(
    int32_t tmax,
    int32_t effective_ctx,
    int32_t base_toks,
    int32_t max_new,
    int32_t episodic_pct,
    int32_t episodic_demand_toks,
    int32_t repo_demand_toks,
    TriPiRecallDualBudget *out
) {
    if (!out) return 0;
    int32_t max_prompt = 0;
    size_t  total_chars = 0u;
    int32_t avail = tripi_recall_compute_budget(tmax, effective_ctx, base_toks, max_new,
                                                &max_prompt, &total_chars);
    (void)total_chars;
    (void)tripi_recall_split_dual_budget(avail, episodic_pct,
                                         episodic_demand_toks, repo_demand_toks, out);
    out->max_prompt_toks = max_prompt;
    return avail;
}

int32_t tripi_recall_budget_rollover_after_pack(
    int32_t total_budget_toks,
    int32_t first_budget_toks,
    int32_t first_used_toks,
    int32_t second_base_toks
) {
    if (total_budget_toks <= 0) return 0;
    if (first_used_toks < 0) first_used_toks = 0;
    if (first_used_toks >= total_budget_toks) return 0;
    if (first_budget_toks < 0) first_budget_toks = 0;
    if (second_base_toks < 0) second_base_toks = 0;

    int32_t unused_first = (first_budget_toks > first_used_toks)
                         ? (first_budget_toks - first_used_toks) : 0;
    int64_t combined = (int64_t)second_base_toks + (int64_t)unused_first;
    int64_t rem_cap  = (int64_t)total_budget_toks - (int64_t)first_used_toks;
    if (combined > rem_cap) combined = rem_cap;
    if (combined < 0) combined = 0;
    return (int32_t)combined;
}

static size_t recall_spans_total_chars(const TriPiRecallSpan *spans, int n_spans) {
    size_t sum = 0u;
    for (int i = 0; i < n_spans; i++) {
        if (spans[i].text) sum += spans[i].text_len;
    }
    return sum;
}

static void append_sanitized_csv_item(char *dst, size_t cap, size_t *io_len, const char *item);

int tripi_recall_pack_dual_user_turn_scoped(
    TriPiRecallStore *rs,
    const TriPiRecallScope *episodic_scope_opt,
    const char *user_query,
    size_t user_query_len,
    const TriPiRecallHit *ep_hits,
    int n_ep_hits,
    const TriPiRecallHit *repo_hits,
    int n_repo_hits,
    const TriPiRecallDualBudget *budget,
    TriPiRecallCountToksFn count_toks_fn,
    void *count_ctx,
    char **out_merged,
    size_t *out_merged_len,
    char *out_sources_csv,
    size_t sources_cap,
    size_t *out_ep_chars_used_opt,
    size_t *out_repo_chars_used_opt
) {
    if (out_merged) *out_merged = NULL;
    if (out_merged_len) *out_merged_len = 0u;
    if (out_sources_csv && sources_cap > 0u) out_sources_csv[0] = '\0';
    if (out_ep_chars_used_opt) *out_ep_chars_used_opt = 0u;
    if (out_repo_chars_used_opt) *out_repo_chars_used_opt = 0u;

    if (!out_merged || !out_merged_len || !budget) return -EINVAL;
    if (!user_query || user_query_len == 0u || budget->total_budget_toks <= 0) return 0;

    bool has_ep   = (ep_hits != NULL && n_ep_hits > 0 &&
                     episodic_scope_opt != NULL &&
                     tripi_recall_scope_is_private(episodic_scope_opt) &&
                     tripi_recall_scope_validate(episodic_scope_opt));
    bool has_repo = (repo_hits != NULL && n_repo_hits > 0);
    if (!has_ep && !has_repo) return 0;

    TriPiRecallScope repo_sc = tripi_recall_scope_repo();

    /* Compute initial total char ceiling & 40/60 base targets with rollover when one source is absent */
    size_t total_max_chars = recall_toks_to_chars_cap(budget->total_budget_toks);
    if (total_max_chars < 32u) return 0;

    size_t base_ep_chars   = has_ep   ? budget->episodic_max_chars : 0u;
    size_t base_repo_chars = has_repo ? budget->repo_max_chars     : 0u;
    if (has_ep && !has_repo) {
        base_ep_chars   = total_max_chars;
        base_repo_chars = 0u;
    } else if (!has_ep && has_repo) {
        base_ep_chars   = 0u;
        base_repo_chars = total_max_chars;
    } else if (base_ep_chars + base_repo_chars > total_max_chars) {
        size_t ep_c = (total_max_chars * (size_t)budget->episodic_pct) / 100u;
        base_ep_chars   = ep_c;
        base_repo_chars = total_max_chars - ep_c;
    }

    size_t cur_total_chars = total_max_chars;
    size_t cur_ep_cap      = base_ep_chars;
    size_t cur_repo_cap    = base_repo_chars;

    while (cur_total_chars >= 32u) {
        TriPiRecallSpan *ep_spans = NULL;
        int n_ep_sp = 0;
        TriPiRecallSpan *rp_spans = NULL;
        int n_rp_sp = 0;

        /* Pass 1: stitch & distill episodic within its strict private scope, then roll unused chars into repo */
        size_t ep_used = 0u;
        if (has_ep && cur_ep_cap >= 16u) {
            if (tripi_recall_plan_stitch_and_distill_scoped(
                    rs, episodic_scope_opt, user_query, user_query_len,
                    ep_hits, n_ep_hits, cur_ep_cap, &ep_spans, &n_ep_sp) == 0 && n_ep_sp > 0) {
                ep_used = recall_spans_total_chars(ep_spans, n_ep_sp);
            }
        }

        size_t eff_repo_cap = cur_repo_cap;
        if (has_repo && ep_used < cur_ep_cap) {
            size_t extra = cur_ep_cap - ep_used;
            if (eff_repo_cap + extra <= cur_total_chars) eff_repo_cap += extra;
            else eff_repo_cap = cur_total_chars - ep_used;
        }

        size_t rp_used = 0u;
        if (has_repo && eff_repo_cap >= 16u) {
            if (tripi_recall_plan_stitch_and_distill_scoped(
                    rs, &repo_sc, user_query, user_query_len,
                    repo_hits, n_repo_hits, eff_repo_cap, &rp_spans, &n_rp_sp) == 0 && n_rp_sp > 0) {
                rp_used = recall_spans_total_chars(rp_spans, n_rp_sp);
            }
        }

        /* Reverse rollover: if repo used less than its share and episodic was capped, expand episodic! */
        if (has_ep && has_repo && rp_used < cur_repo_cap && ep_used >= cur_ep_cap) {
            size_t eff_ep_cap = cur_total_chars - rp_used;
            if (eff_ep_cap > cur_ep_cap) {
                tripi_recall_spans_free(ep_spans, n_ep_sp);
                ep_spans = NULL;
                n_ep_sp  = 0;
                if (tripi_recall_plan_stitch_and_distill_scoped(
                        rs, episodic_scope_opt, user_query, user_query_len,
                        ep_hits, n_ep_hits, eff_ep_cap, &ep_spans, &n_ep_sp) == 0 && n_ep_sp > 0) {
                    ep_used = recall_spans_total_chars(ep_spans, n_ep_sp);
                }
            }
        }

        if (n_ep_sp > 0 || n_rp_sp > 0) {
            RecallStrBuf rb;
            rsb_init(&rb, cur_total_chars + user_query_len + 320u);
            rsb_puts(&rb, "<tripi_recall>\nRelevant retrieved context from local memory:\n");
            for (int si = 0; si < n_ep_sp; si++) {
                char hdr[208];
                int hl = snprintf(hdr, sizeof(hdr), "--- [episodic] %s:L%d-L%d ---\n",
                                  ep_spans[si].doc_id[0] ? ep_spans[si].doc_id : "ep",
                                  ep_spans[si].src_line_start, ep_spans[si].src_line_end);
                if (hl > 0) rsb_append(&rb, hdr, (size_t)hl < sizeof(hdr) ? (size_t)hl : sizeof(hdr) - 1u);
                if (ep_spans[si].text && ep_spans[si].text_len > 0u) {
                    rsb_append(&rb, ep_spans[si].text, ep_spans[si].text_len);
                }
                rsb_puts(&rb, "\n");
            }
            for (int si = 0; si < n_rp_sp; si++) {
                char hdr[200];
                int hl = snprintf(hdr, sizeof(hdr), "--- %s:L%d-L%d ---\n",
                                  rp_spans[si].doc_id[0] ? rp_spans[si].doc_id : "repo",
                                  rp_spans[si].src_line_start, rp_spans[si].src_line_end);
                if (hl > 0) rsb_append(&rb, hdr, (size_t)hl < sizeof(hdr) ? (size_t)hl : sizeof(hdr) - 1u);
                if (rp_spans[si].text && rp_spans[si].text_len > 0u) {
                    rsb_append(&rb, rp_spans[si].text, rp_spans[si].text_len);
                }
                rsb_puts(&rb, "\n");
            }
            rsb_puts(&rb, "</tripi_recall>\n\nUser query:\n");
            rsb_append(&rb, user_query, user_query_len);

            if (!rb.oom && rb.buf) {
                bool fits = true;
                if (count_toks_fn && budget->max_prompt_toks > 0) {
                    int32_t nt = count_toks_fn(rb.buf, rb.len, count_ctx);
                    fits = (nt > 0 && nt <= budget->max_prompt_toks);
                }
                if (fits) {
                    if (out_sources_csv && sources_cap > 0u) {
                        size_t slen = 0u;
                        out_sources_csv[0] = '\0';
                        for (int si = 0; si < n_ep_sp; si++) {
                            char item[192];
                            snprintf(item, sizeof(item), "episodic:%s:L%d-L%d",
                                     ep_spans[si].doc_id[0] ? ep_spans[si].doc_id : "ep",
                                     ep_spans[si].src_line_start, ep_spans[si].src_line_end);
                            append_sanitized_csv_item(out_sources_csv, sources_cap, &slen, item);
                        }
                        for (int si = 0; si < n_rp_sp; si++) {
                            char item[176];
                            snprintf(item, sizeof(item), "%s:L%d-L%d",
                                     rp_spans[si].doc_id[0] ? rp_spans[si].doc_id : "repo",
                                     rp_spans[si].src_line_start, rp_spans[si].src_line_end);
                            append_sanitized_csv_item(out_sources_csv, sources_cap, &slen, item);
                        }
                    }
                    if (out_ep_chars_used_opt)   *out_ep_chars_used_opt   = ep_used;
                    if (out_repo_chars_used_opt) *out_repo_chars_used_opt = rp_used;
                    tripi_recall_spans_free(ep_spans, n_ep_sp);
                    tripi_recall_spans_free(rp_spans, n_rp_sp);
                    *out_merged     = rb.buf;
                    *out_merged_len = rb.len;
                    return 0;
                }
            }
            free(rb.buf);
        }

        tripi_recall_spans_free(ep_spans, n_ep_sp);
        tripi_recall_spans_free(rp_spans, n_rp_sp);
        cur_total_chars /= 2u;
        cur_ep_cap      /= 2u;
        cur_repo_cap    /= 2u;
    }

    return 0;
}

static void append_sanitized_csv_item(char *dst, size_t cap, size_t *io_len, const char *item) {
    if (!dst || cap == 0u || !io_len || !item || !item[0]) return;
    size_t cur = *io_len;
    if (cur + 2u >= cap) return;
    if (cur > 0u) dst[cur++] = ',';
    for (const char *p = item; *p && cur + 1u < cap; p++) {
        unsigned char c = (unsigned char)*p;
        if (c == '\r' || c == '\n' || c < 0x20u || c == 0x7Fu) continue;
        dst[cur++] = (c == ',') ? '_' : (char)c;
    }
    dst[cur] = '\0';
    *io_len = cur;
}

int tripi_recall_pack_user_turn_ex(
    TriPiRecallStore *rs,
    const char *user_query,
    size_t user_query_len,
    const TriPiRecallHit *hits,
    int n_hits,
    size_t init_max_chars,
    int32_t max_prompt_toks,
    TriPiRecallCountToksFn count_toks_fn,
    void *count_ctx,
    bool force_raw_fallback,
    char **out_merged,
    size_t *out_merged_len,
    char *out_sources_csv,
    size_t sources_cap
) {
    if (!out_merged || !out_merged_len) return -1;
    *out_merged = NULL;
    *out_merged_len = 0;
    if (out_sources_csv && sources_cap > 0u) out_sources_csv[0] = '\0';
    if (!user_query || user_query_len == 0 || !hits || n_hits <= 0 || init_max_chars == 0) {
        return 0;
    }

    size_t cur_max_chars = init_max_chars;
    while (cur_max_chars >= 32u) {
        TriPiRecallSpan *spans = NULL;
        int ns = 0;
        bool used_spans = false;
        if (!force_raw_fallback &&
            tripi_recall_stitch_and_distill(rs, user_query, user_query_len,
                                            hits, n_hits, cur_max_chars, &spans, &ns) == 0 &&
            ns > 0) {
            used_spans = true;
            for (int use_ns = ns; use_ns >= 1; use_ns--) {
                RecallStrBuf rb;
                rsb_init(&rb, cur_max_chars + user_query_len + 256u);
                rsb_puts(&rb, "Relevant retrieved context from local memory:\n");
                for (int si = 0; si < use_ns; si++) {
                    char hdr[200];
                    int hl = snprintf(hdr, sizeof(hdr), "--- %s:L%d-L%d ---\n",
                                      spans[si].doc_id[0] ? spans[si].doc_id : "mem",
                                      spans[si].src_line_start, spans[si].src_line_end);
                    if (hl > 0) rsb_append(&rb, hdr, (size_t)hl < sizeof(hdr) ? (size_t)hl : sizeof(hdr) - 1u);
                    if (spans[si].text && spans[si].text_len > 0) {
                        rsb_append(&rb, spans[si].text, spans[si].text_len);
                    }
                    rsb_puts(&rb, "\n");
                }
                rsb_puts(&rb, "\nUser query:\n");
                rsb_append(&rb, user_query, user_query_len);
                if (!rb.oom && rb.buf) {
                    bool fits = true;
                    if (count_toks_fn && max_prompt_toks > 0) {
                        int32_t nt = count_toks_fn(rb.buf, rb.len, count_ctx);
                        fits = (nt > 0 && nt <= max_prompt_toks);
                    }
                    if (fits) {
                        if (out_sources_csv && sources_cap > 0u) {
                            size_t slen = 0u;
                            out_sources_csv[0] = '\0';
                            for (int si = 0; si < use_ns; si++) {
                                char item[176];
                                snprintf(item, sizeof(item), "%s:L%d-L%d",
                                         spans[si].doc_id[0] ? spans[si].doc_id : "mem",
                                         spans[si].src_line_start, spans[si].src_line_end);
                                append_sanitized_csv_item(out_sources_csv, sources_cap, &slen, item);
                            }
                        }
                        tripi_recall_spans_free(spans, ns);
                        *out_merged = rb.buf;
                        *out_merged_len = rb.len;
                        return 0;
                    }
                }
                free(rb.buf);
            }
            tripi_recall_spans_free(spans, ns);
        }

        if (!used_spans) {
            /* Bounded raw-hits fallback: strictly <= cur_max_chars on UTF-8 boundary */
            RecallStrBuf rb;
            rsb_init(&rb, cur_max_chars + user_query_len + 256u);
            rsb_puts(&rb, "Relevant retrieved context from local memory:\n");
            size_t used_ch = 0;
            int added = 0;
            char raw_src[512];
            size_t raw_slen = 0u;
            raw_src[0] = '\0';
            for (int h = 0; h < n_hits && used_ch < cur_max_chars; h++) {
                if (!hits[h].text || hits[h].text_len == 0) continue;
                size_t rem_ch = cur_max_chars - used_ch;
                size_t take = hits[h].text_len;
                if (take > rem_ch) {
                    take = tripi_utf8_snap_boundary(hits[h].text, hits[h].text_len, rem_ch);
                }
                if (take == 0) break;
                char hdr[96];
                int hl = snprintf(hdr, sizeof(hdr), "--- Chunk %lld ---\n", (long long)hits[h].chunk_id);
                if (hl > 0) rsb_append(&rb, hdr, (size_t)hl < sizeof(hdr) ? (size_t)hl : sizeof(hdr) - 1u);
                rsb_append(&rb, hits[h].text, take);
                rsb_puts(&rb, "\n");
                used_ch += take;
                added++;
                char item[176];
                if (hits[h].doc_id[0]) {
                    snprintf(item, sizeof(item), "%s:L%d-L%d",
                             hits[h].doc_id, hits[h].src_line_start, hits[h].src_line_end);
                } else {
                    snprintf(item, sizeof(item), "chunk_%lld", (long long)hits[h].chunk_id);
                }
                append_sanitized_csv_item(raw_src, sizeof(raw_src), &raw_slen, item);
            }
            if (added == 0) {
                free(rb.buf);
                break;
            }
            rsb_puts(&rb, "\nUser query:\n");
            rsb_append(&rb, user_query, user_query_len);
            if (!rb.oom && rb.buf) {
                bool fits = true;
                if (count_toks_fn && max_prompt_toks > 0) {
                    int32_t nt = count_toks_fn(rb.buf, rb.len, count_ctx);
                    fits = (nt > 0 && nt <= max_prompt_toks);
                }
                if (fits) {
                    if (out_sources_csv && sources_cap > 0u) {
                        snprintf(out_sources_csv, sources_cap, "%s", raw_src);
                    }
                    *out_merged = rb.buf;
                    *out_merged_len = rb.len;
                    return 0;
                }
            }
            free(rb.buf);
        }

        cur_max_chars /= 2u;
    }

    return 0;
}

int tripi_recall_pack_user_turn(
    TriPiRecallStore *rs,
    const char *user_query,
    size_t user_query_len,
    const TriPiRecallHit *hits,
    int n_hits,
    size_t init_max_chars,
    int32_t max_prompt_toks,
    TriPiRecallCountToksFn count_toks_fn,
    void *count_ctx,
    bool force_raw_fallback,
    char **out_merged,
    size_t *out_merged_len
) {
    return tripi_recall_pack_user_turn_ex(
        rs, user_query, user_query_len, hits, n_hits,
        init_max_chars, max_prompt_toks, count_toks_fn, count_ctx,
        force_raw_fallback, out_merged, out_merged_len, NULL, 0u);
}

/* ============================================================================
 * 5b. Opt-In Programmatic Lexical Corpus Statistics (--recall-corpus-stats)
 * ============================================================================ */
static int recall_store_set_corpus_stats_single(TriPiRecallStore *rs, bool enabled) {
    if (!rs) return -EINVAL;
    pthread_rwlock_wrlock(&rs->lock);
    if (!enabled) {
        rs->corpus_stats_enabled = false;
        rs->corpus_stats_dirty   = false;
        if (rs->corpus_stats && rs->stats_free) {
            rs->stats_free(rs->corpus_stats);
        }
        rs->corpus_stats = NULL;
        pthread_rwlock_unlock(&rs->lock);
        return 0;
    }
    if (!rs->stats_create || !rs->stats_free || !rs->stats_ingest_utf8 ||
        !rs->stats_top_terms || !rs->stats_result_free || !rs->stats_summary) {
        pthread_rwlock_unlock(&rs->lock);
        return -ENOTSUP;
    }
    if (!rs->corpus_stats) {
        rs->corpus_stats = (rs->is_partition && rs->bound_scope_key[0] && rs->stats_create_scoped)
                         ? rs->stats_create_scoped(rs->bound_scope_key)
                         : rs->stats_create();
        if (!rs->corpus_stats) {
            pthread_rwlock_unlock(&rs->lock);
            return -ENOMEM;
        }
        (void)corpus_stats_load_locked(rs);
    }
    rs->corpus_stats_enabled = true;
    pthread_rwlock_unlock(&rs->lock);
    return 0;
}

int tripi_recall_store_set_corpus_stats(TriPiRecallStore *rs, bool enabled) {
    if (!rs) return -EINVAL;
    int rc = recall_store_set_corpus_stats_single(rs, enabled);
    if (rc != 0) return rc;
    if (!rs->is_partition && rs->scope_mu_init) {
        ScopePartition **snap = NULL;
        size_t n_snap = 0u;
        pthread_mutex_lock(&rs->scope_mu);
        if (rs->n_scopes > 0u) {
            snap = (ScopePartition **)malloc(rs->n_scopes * sizeof(ScopePartition *));
            if (snap) {
                for (size_t i = 0u; i < rs->n_scopes; i++) {
                    ScopePartition *p = rs->scopes[i];
                    if (p && !p->deleted && p->store) {
                        atomic_fetch_add_explicit(&p->refcount, 1, memory_order_relaxed);
                        snap[n_snap++] = p;
                    }
                }
            }
        }
        pthread_mutex_unlock(&rs->scope_mu);
        for (size_t i = 0u; i < n_snap; i++) {
            (void)recall_store_set_corpus_stats_single(snap[i]->store, enabled);
            scope_part_release(snap[i]);
        }
        free(snap);
    }
    return 0;
}

bool tripi_recall_store_corpus_stats_enabled(const TriPiRecallStore *rs) {
    if (!rs) return false;
    TriPiRecallStore *m = (TriPiRecallStore *)rs;
    pthread_rwlock_rdlock(&m->lock);
    bool en = m->corpus_stats_enabled && m->corpus_stats != NULL;
    pthread_rwlock_unlock(&m->lock);
    return en;
}

static int recall_store_set_bm25_single(TriPiRecallStore *rs, bool enabled) {
    if (!rs) return -EINVAL;
    pthread_rwlock_wrlock(&rs->lock);
    if (!enabled) {
        rs->bm25_enabled = false;
        pthread_rwlock_unlock(&rs->lock);
        return 0;
    }
    if (!rs->has_bm25_index || !rs->tr_query_v2 || !rs->tr_ctx_has_bm25 ||
        rs->tr_ctx_has_bm25(rs->tr_ctx) == 0) {
        pthread_rwlock_unlock(&rs->lock);
        return -ENOTSUP;
    }
    if (!isfinite(rs->bm25_weight) || rs->bm25_weight <= 0.0) {
        rs->bm25_weight = TRIPI_RECALL_DEFAULT_BM25_WEIGHT;
    }
    rs->bm25_enabled = true;
    pthread_rwlock_unlock(&rs->lock);
    return 0;
}

int tripi_recall_store_set_bm25(TriPiRecallStore *rs, bool enabled) {
    if (!rs) return -EINVAL;
    int rc = recall_store_set_bm25_single(rs, enabled);
    if (rc != 0) return rc;
    if (!rs->is_partition && rs->scope_mu_init) {
        ScopePartition **snap = NULL;
        size_t n_snap = 0u;
        pthread_mutex_lock(&rs->scope_mu);
        if (rs->n_scopes > 0u) {
            snap = (ScopePartition **)malloc(rs->n_scopes * sizeof(ScopePartition *));
            if (snap) {
                for (size_t i = 0u; i < rs->n_scopes; i++) {
                    ScopePartition *p = rs->scopes[i];
                    if (p && !p->deleted && p->store) {
                        atomic_fetch_add_explicit(&p->refcount, 1, memory_order_relaxed);
                        snap[n_snap++] = p;
                    }
                }
            }
        }
        pthread_mutex_unlock(&rs->scope_mu);
        for (size_t i = 0u; i < n_snap; i++) {
            (void)recall_store_set_bm25_single(snap[i]->store, enabled);
            scope_part_release(snap[i]);
        }
        free(snap);
    }
    return 0;
}

int tripi_recall_store_set_bm25_weight(TriPiRecallStore *rs, double weight) {
    if (!rs || !isfinite(weight) || weight <= 0.0 || weight > 100.0) return -EINVAL;
    pthread_rwlock_wrlock(&rs->lock);
    rs->bm25_weight = weight;
    pthread_rwlock_unlock(&rs->lock);
    if (!rs->is_partition && rs->scope_mu_init) {
        ScopePartition **snap = NULL;
        size_t n_snap = 0u;
        pthread_mutex_lock(&rs->scope_mu);
        if (rs->n_scopes > 0u) {
            snap = (ScopePartition **)malloc(rs->n_scopes * sizeof(ScopePartition *));
            if (snap) {
                for (size_t i = 0u; i < rs->n_scopes; i++) {
                    ScopePartition *p = rs->scopes[i];
                    if (p && !p->deleted && p->store) {
                        atomic_fetch_add_explicit(&p->refcount, 1, memory_order_relaxed);
                        snap[n_snap++] = p;
                    }
                }
            }
        }
        pthread_mutex_unlock(&rs->scope_mu);
        for (size_t i = 0u; i < n_snap; i++) {
            pthread_rwlock_wrlock(&snap[i]->store->lock);
            snap[i]->store->bm25_weight = weight;
            pthread_rwlock_unlock(&snap[i]->store->lock);
            scope_part_release(snap[i]);
        }
        free(snap);
    }
    return 0;
}

bool tripi_recall_store_bm25_enabled(const TriPiRecallStore *rs) {
    if (!rs) return false;
    TriPiRecallStore *m = (TriPiRecallStore *)rs;
    pthread_rwlock_rdlock(&m->lock);
    bool en = m->bm25_enabled && m->has_bm25_index && m->tr_query_v2 != NULL;
    pthread_rwlock_unlock(&m->lock);
    return en;
}

bool tripi_recall_store_has_bm25_index(const TriPiRecallStore *rs) {
    if (!rs) return false;
    TriPiRecallStore *m = (TriPiRecallStore *)rs;
    pthread_rwlock_rdlock(&m->lock);
    bool has = m->has_bm25_index;
    pthread_rwlock_unlock(&m->lock);
    return has;
}

static size_t parse_top_k_from_query(const char *q, size_t qlen) {
    size_t best_k = 10u;
    for (size_t i = 0u; i < qlen; i++) {
        if (!isdigit((unsigned char)q[i])) continue;
        if (i > 0u && (isalnum((unsigned char)q[i - 1u]) || q[i - 1u] == '_')) continue;
        size_t j = i;
        uint64_t val = 0u;
        while (j < qlen && isdigit((unsigned char)q[j]) && val < 1000u) {
            val = val * 10u + (uint64_t)(q[j] - '0');
            j++;
        }
        if (j < qlen && (isalnum((unsigned char)q[j]) || q[j] == '_')) {
            i = j;
            continue;
        }
        if (val >= 1u && val <= 64u) {
            /* Accept numbers preceded by "top " or followed by " most"/" common"/" frequent"/" word"/" term" */
            bool ctx_ok = false;
            size_t lo = (i >= 12u) ? (i - 12u) : 0u;
            size_t hi = (j + 24u <= qlen) ? (j + 24u) : qlen;
            if (mem_contains_ci(q + lo, i - lo, "top", 3u) ||
                mem_contains_ci(q + lo, i - lo, "list", 4u) ||
                mem_contains_ci(q + j, hi - j, "most", 4u) ||
                mem_contains_ci(q + j, hi - j, "common", 6u) ||
                mem_contains_ci(q + j, hi - j, "frequent", 8u) ||
                mem_contains_ci(q + j, hi - j, "word", 4u) ||
                mem_contains_ci(q + j, hi - j, "term", 4u)) {
                ctx_ok = true;
            }
            if (ctx_ok) {
                best_k = (size_t)val;
                break;
            }
        }
        i = j;
    }
    if (best_k < 1u) best_k = 1u;
    if (best_k > 64u) best_k = 64u;
    return best_k;
}

bool tripi_recall_query_wants_corpus_stats(
    const char *query,
    size_t query_len,
    size_t *out_top_k_opt
) {
    if (out_top_k_opt) *out_top_k_opt = 10u;
    if (!query || query_len < 8u) return false;

    static const char *const DIRECT_PHRASES[] = {
        "most common word",
        "most frequent word",
        "most common term",
        "most frequent term",
        "most common token",
        "most frequent token",
        "common words",
        "frequent words",
        "common terms",
        "frequent terms",
        "word frequency",
        "word frequencies",
        "term frequency",
        "term frequencies",
        "frequency count",
        "lexical frequency",
        "corpus stats",
        "corpus statistics",
    };
    bool matched = false;
    for (size_t i = 0u; i < sizeof(DIRECT_PHRASES) / sizeof(DIRECT_PHRASES[0]); i++) {
        size_t plen = strlen(DIRECT_PHRASES[i]);
        if (mem_contains_ci(query, query_len, DIRECT_PHRASES[i], plen)) {
            matched = true;
            break;
        }
    }
    if (!matched && mem_contains_ci(query, query_len, "top ", 4u)) {
        if (mem_contains_ci(query, query_len, "word", 4u) ||
            mem_contains_ci(query, query_len, "term", 4u) ||
            mem_contains_ci(query, query_len, "frequent", 8u) ||
            mem_contains_ci(query, query_len, "common", 6u)) {
            matched = true;
        }
    }
    if (matched && out_top_k_opt) {
        *out_top_k_opt = parse_top_k_from_query(query, query_len);
    }
    return matched;
}

void tripi_recall_corpus_stats_result_free(TriPiRecallCorpusStatsResult *res) {
    if (!res) return;
    if (res->terms) {
        for (size_t i = 0u; i < res->count; i++) {
            free(res->terms[i].term);
        }
        free(res->terms);
    }
    memset(res, 0, sizeof(*res));
}

static int recall_store_query_corpus_stats_single(
    TriPiRecallStore *rs,
    size_t top_k,
    bool include_numeric,
    bool exclude_stopwords,
    size_t min_len,
    TriPiRecallCorpusStatsResult *out
) {
    if (!rs || !out) return -EINVAL;
    memset(out, 0, sizeof(*out));
    snprintf(out->mode, sizeof(out->mode), "%s", TRIPI_RECALL_CORPUS_STATS_MODE);
    out->include_numeric   = include_numeric;
    out->exclude_stopwords = exclude_stopwords;
    out->min_len           = (min_len > 0u) ? min_len : 1u;
    if (top_k == 0u) top_k = 10u;
    if (top_k > 64u) top_k = 64u;

    pthread_rwlock_rdlock(&rs->lock);
    if (!rs->corpus_stats_enabled || !rs->corpus_stats) {
        pthread_rwlock_unlock(&rs->lock);
        return -EPERM;
    }
    if (!rs->stats_top_terms || !rs->stats_result_free) {
        pthread_rwlock_unlock(&rs->lock);
        return -ENOTSUP;
    }
    TriPiRecallTermResult *tr = rs->stats_top_terms(
        rs->corpus_stats, top_k, include_numeric ? 1 : 0,
        exclude_stopwords ? 1 : 0, out->min_len);
    pthread_rwlock_unlock(&rs->lock);

    if (!tr) return -ENOMEM;
    out->total_terms    = tr->total_terms;
    out->distinct_terms = tr->distinct_terms;
    if (tr->count > 0u) {
        out->terms = (TriPiRecallCorpusTerm *)calloc(tr->count, sizeof(TriPiRecallCorpusTerm));
        if (!out->terms) {
            rs->stats_result_free(tr);
            return -ENOMEM;
        }
        for (size_t i = 0u; i < tr->count; i++) {
            size_t tlen = (size_t)tr->text_lens[i];
            char *cp = (char *)malloc(tlen + 1u);
            if (!cp) {
                rs->stats_result_free(tr);
                tripi_recall_corpus_stats_result_free(out);
                return -ENOMEM;
            }
            if (tlen > 0u) memcpy(cp, tr->text_buf + tr->text_offs[i], tlen);
            cp[tlen] = '\0';
            out->terms[i].term = cp;
            out->terms[i].freq = tr->freqs[i];
            out->count++;
        }
    }
    rs->stats_result_free(tr);
    return 0;
}

int tripi_recall_store_query_corpus_stats(
    TriPiRecallStore *rs,
    const TriPiRecallScope *scope_opt,
    size_t top_k,
    bool include_numeric,
    bool exclude_stopwords,
    size_t min_len,
    TriPiRecallCorpusStatsResult *out
) {
    if (!rs || !out) return -EINVAL;
    if (!scope_opt || scope_opt->mode == TRIPI_RECALL_SCOPE_REPO) {
        return recall_store_query_corpus_stats_single(
            rs, top_k, include_numeric, exclude_stopwords, min_len, out);
    }
    if (!tripi_recall_scope_validate(scope_opt)) return -EINVAL;
    if (!tripi_recall_store_corpus_stats_enabled(rs)) return -EPERM;

    ScopePartition *part = scope_part_acquire(rs, scope_opt, false, NULL);
    if (!part || !part->store) {
        if (part) scope_part_release(part);
        if (scope_opt->allow_repo) {
            return recall_store_query_corpus_stats_single(
                rs, top_k, include_numeric, exclude_stopwords, min_len, out);
        }
        memset(out, 0, sizeof(*out));
        snprintf(out->mode, sizeof(out->mode), "%s", TRIPI_RECALL_CORPUS_STATS_MODE);
        out->include_numeric   = include_numeric;
        out->exclude_stopwords = exclude_stopwords;
        out->min_len           = (min_len > 0u) ? min_len : 1u;
        return 0;
    }
    int rc = recall_store_query_corpus_stats_single(
        part->store, top_k, include_numeric, exclude_stopwords, min_len, out);
    scope_part_release(part);
    return rc;
}

uint64_t tripi_recall_store_corpus_term_count(
    TriPiRecallStore *rs,
    const TriPiRecallScope *scope_opt,
    const char *term,
    size_t term_len
) {
    if (!rs || !term || term_len == 0u) return 0u;
    TriPiRecallStore *target = rs;
    ScopePartition *part = NULL;
    if (scope_opt && tripi_recall_scope_is_private(scope_opt)) {
        if (!tripi_recall_scope_validate(scope_opt)) return 0u;
        part = scope_part_acquire(rs, scope_opt, false, NULL);
        if (!part || !part->store) {
            if (part) scope_part_release(part);
            return 0u;
        }
        target = part->store;
    }
    uint64_t freq = 0u;
    pthread_rwlock_rdlock(&target->lock);
    if (target->corpus_stats_enabled && target->corpus_stats && target->stats_term_count) {
        freq = target->stats_term_count(target->corpus_stats, (const uint8_t *)term, term_len);
    }
    pthread_rwlock_unlock(&target->lock);
    if (part) scope_part_release(part);
    return freq;
}

int tripi_recall_pack_corpus_stats_turn(
    const TriPiRecallCorpusStatsResult *stats,
    const char *user_query,
    size_t user_query_len,
    size_t init_max_chars,
    int32_t max_prompt_toks,
    TriPiRecallCountToksFn count_toks_fn,
    void *count_ctx,
    char **out_merged,
    size_t *out_merged_len,
    char *out_sources_csv,
    size_t sources_cap
) {
    if (!out_merged || !out_merged_len) return -EINVAL;
    *out_merged     = NULL;
    *out_merged_len = 0u;
    if (out_sources_csv && sources_cap > 0u) out_sources_csv[0] = '\0';
    if (!stats || stats->count == 0u || !user_query || user_query_len == 0u || init_max_chars == 0u) {
        return 0;
    }

    const char *mode_tag = stats->mode[0] ? stats->mode : TRIPI_RECALL_CORPUS_STATS_MODE;
    for (size_t take = stats->count; take >= 1u; take--) {
        RecallStrBuf rb;
        rsb_init(&rb, init_max_chars + user_query_len + 256u);
        char hdr[320];
        int hl = snprintf(
            hdr, sizeof(hdr),
            "<tripi_recall>\n"
            "<tripi_corpus_stats mode=\"%s\" source=\"tripi_stats_top_terms\" "
            "distinct_from_llm_aggregation=\"true\" total_terms=\"%llu\" distinct_terms=\"%llu\" "
            "exclude_stopwords=\"%s\" include_numeric=\"%s\" min_len=\"%zu\">\n"
            "Programmatic lexical term counts (computed by tripi_stats_top_terms, not LLM-only aggregation):\n",
            mode_tag,
            (unsigned long long)stats->total_terms,
            (unsigned long long)stats->distinct_terms,
            stats->exclude_stopwords ? "true" : "false",
            stats->include_numeric ? "true" : "false",
            stats->min_len);
        if (hl > 0) rsb_append(&rb, hdr, (size_t)hl < sizeof(hdr) ? (size_t)hl : sizeof(hdr) - 1u);
        for (size_t i = 0u; i < take; i++) {
            char line[320];
            int ll = snprintf(line, sizeof(line), "%zu. %s: %llu\n",
                              i + 1u,
                              stats->terms[i].term ? stats->terms[i].term : "",
                              (unsigned long long)stats->terms[i].freq);
            if (ll > 0) rsb_append(&rb, line, (size_t)ll < sizeof(line) ? (size_t)ll : sizeof(line) - 1u);
        }
        rsb_puts(&rb, "</tripi_corpus_stats>\n</tripi_recall>\n\nUser query:\n");
        rsb_append(&rb, user_query, user_query_len);

        if (!rb.oom && rb.buf) {
            size_t stats_block_len = (rb.len > user_query_len) ? (rb.len - user_query_len) : 0u;
            bool fits_chars = (stats_block_len <= init_max_chars + 256u);
            bool fits_toks  = true;
            if (fits_chars && count_toks_fn && max_prompt_toks > 0) {
                int32_t nt = count_toks_fn(rb.buf, rb.len, count_ctx);
                fits_toks = (nt > 0 && nt <= max_prompt_toks);
            }
            if (fits_chars && fits_toks) {
                if (out_sources_csv && sources_cap > 0u) {
                    size_t slen = 0u;
                    out_sources_csv[0] = '\0';
                    append_sanitized_csv_item(out_sources_csv, sources_cap, &slen,
                                              "programmatic_lexical_counter:corpus_stats");
                }
                *out_merged     = rb.buf;
                *out_merged_len = rb.len;
                return 0;
            }
        }
        free(rb.buf);
    }
    return 0;
}

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

int tripi_recall_path_within_root(
    const char *root_dir,
    const char *cand_path,
    char *out_real,
    size_t out_cap
) {
    if (out_real && out_cap > 0u) out_real[0] = '\0';
    if (!root_dir || !root_dir[0]) return -EINVAL;

    char real_root[PATH_MAX];
    if (!realpath(root_dir, real_root)) {
        return (errno == ENOENT || errno == ENOTDIR) ? -ENOENT : -EACCES;
    }

    char joined[PATH_MAX];
    const char *target = real_root;
    if (cand_path && cand_path[0]) {
        if (cand_path[0] == '/') {
            target = cand_path;
        } else {
            int n;
            if (real_root[0] == '/' && real_root[1] == '\0') {
                n = snprintf(joined, sizeof(joined), "/%s", cand_path);
            } else {
                n = snprintf(joined, sizeof(joined), "%s/%s", real_root, cand_path);
            }
            if (n < 0 || (size_t)n >= sizeof(joined)) return -ENAMETOOLONG;
            target = joined;
        }
    }

    char real_cand[PATH_MAX];
    if (!realpath(target, real_cand)) {
        return (errno == ENOENT || errno == ENOTDIR) ? -ENOENT : -EACCES;
    }

    size_t rlen = strlen(real_root);
    bool contained = false;
    if (rlen == 1u && real_root[0] == '/') {
        contained = (real_cand[0] == '/');
    } else {
        contained = (strncmp(real_cand, real_root, rlen) == 0 &&
                     (real_cand[rlen] == '\0' || real_cand[rlen] == '/'));
    }
    if (!contained) return -EACCES;

    if (out_real) {
        size_t clen = strlen(real_cand);
        if (out_cap == 0u || clen + 1u > out_cap) return -ENAMETOOLONG;
        memcpy(out_real, real_cand, clen + 1u);
    }
    return 0;
}

/* ============================================================================
 * 6. Pure-C ToolOutputArchive (/v1/recall/compress & /v1/recall/range)
 * ============================================================================ */
typedef struct {
    bool                       valid;
    bool                       is_private;
    bool                       ingested_to_recall;
    TriPiRecallScopeMode       scope_mode;
    char                       scope_key[TRIPI_RECALL_SCOPE_KEY_LEN];
    char                       tenant_id[TRIPI_RECALL_TENANT_MAX_LEN + 1u];
    char                       conv_id[TRIPI_RECALL_CONV_MAX_LEN + 1u];
    char                       archive_id[40];
    char                       tool_name[64];
    char                       doc_tag[128];
    TriPiToolObsType           obs_type;
    TriPiToolInvalidationClass invalidation_class;
    uint64_t                   repo_gen;
    char                       source_path[TRIPI_TOOL_SOURCE_PATH_MAX_LEN + 1u];
    char                      *raw;
    size_t                     raw_len;
    size_t                    *line_offs;     /* [n_lines + 1] byte offsets */
    int32_t                    n_lines;
    uint64_t                   lru_tick;
} ArchiveEntry;

/* Durable record for persistent workspace entries evicted from arc->entries[] via LRU
 * while still present in MongrelDB so subsequent invalidation still tombstones them. */
typedef struct {
    bool                 is_private;
    TriPiRecallScopeMode scope_mode;
    char                 scope_key[TRIPI_RECALL_SCOPE_KEY_LEN];
    char                 tenant_id[TRIPI_RECALL_TENANT_MAX_LEN + 1u];
    char                 conv_id[TRIPI_RECALL_CONV_MAX_LEN + 1u];
    char                 archive_id[40];
    char                 doc_tag[128];
    char                 source_path[TRIPI_TOOL_SOURCE_PATH_MAX_LEN + 1u];
    uint64_t             repo_gen;
} PersistentDocRec;

struct TriPiToolArchive {
    pthread_mutex_t   mu;
    ArchiveEntry     *entries;
    size_t            max_entries;
    size_t            max_bytes;
    size_t            cur_bytes;
    size_t            compress_threshold;
    size_t            max_summary_chars;
    uint64_t          clock;
    uint64_t          seq;
    uint64_t          repo_inval_gen;
    PersistentDocRec *evicted_docs;
    size_t            n_evicted_docs;
    size_t            cap_evicted_docs;
};

char tripi_tool_obs_type_tag(TriPiToolObsType t) {
    switch (t) {
        case TRIPI_TOOL_OBS_SEARCH: return 's';
        case TRIPI_TOOL_OBS_READ:   return 'r';
        case TRIPI_TOOL_OBS_TEST:   return 't';
        case TRIPI_TOOL_OBS_EDIT:   return 'e';
        case TRIPI_TOOL_OBS_EXEC:
        default:                    return 'x';
    }
}

const char *tripi_tool_obs_type_name(TriPiToolObsType t) {
    switch (t) {
        case TRIPI_TOOL_OBS_SEARCH: return "search";
        case TRIPI_TOOL_OBS_READ:   return "read";
        case TRIPI_TOOL_OBS_TEST:   return "test";
        case TRIPI_TOOL_OBS_EDIT:   return "edit";
        case TRIPI_TOOL_OBS_EXEC:
        default:                    return "exec";
    }
}

int tripi_tool_obs_type_parse(const char *s, TriPiToolObsType *out) {
    if (!s || !s[0] || !out) return -EINVAL;
    if (strcasecmp(s, "auto") == 0)                              { *out = TRIPI_TOOL_OBS_AUTO;   return 0; }
    if (strcasecmp(s, "s") == 0 || strcasecmp(s, "search") == 0) { *out = TRIPI_TOOL_OBS_SEARCH; return 0; }
    if (strcasecmp(s, "r") == 0 || strcasecmp(s, "read") == 0)   { *out = TRIPI_TOOL_OBS_READ;   return 0; }
    if (strcasecmp(s, "t") == 0 || strcasecmp(s, "test") == 0)   { *out = TRIPI_TOOL_OBS_TEST;   return 0; }
    if (strcasecmp(s, "e") == 0 || strcasecmp(s, "edit") == 0)   { *out = TRIPI_TOOL_OBS_EDIT;   return 0; }
    if (strcasecmp(s, "x") == 0 || strcasecmp(s, "exec") == 0)   { *out = TRIPI_TOOL_OBS_EXEC;   return 0; }
    return -EINVAL;
}

static bool tool_name_is_delim(char c) {
    return c == '_' || c == '-' || c == '.' || c == '/' || c == ':' || c == ' ' || c == '\t';
}

/* Case-insensitive token-boundary alias matcher: prevents substring false positives such as
 * "latest_file" matching "test" or "credit_check" matching "edit", while supporting both
 * delimiter-separated ("read_file", "mindfall_get") and lower->upper camelCase ("readFile",
 * "editFile", "writeFile", "searchCode", "runTests") tool names. */
static bool tool_name_has_token(const char *name, const char *alias) {
    if (!name || !alias || !alias[0]) return false;
    size_t nlen = strlen(name);
    size_t alen = strlen(alias);
    if (alen > nlen) return false;
    for (size_t i = 0u; i + alen <= nlen; i++) {
        bool left_ok = (i == 0u) || tool_name_is_delim(name[i - 1u]) ||
                       (islower((unsigned char)name[i - 1u]) && isupper((unsigned char)name[i]));
        bool right_ok = (i + alen == nlen) || tool_name_is_delim(name[i + alen]) ||
                        (islower((unsigned char)name[i + alen - 1u]) &&
                         isupper((unsigned char)name[i + alen]));
        if (!left_ok || !right_ok) continue;
        bool eq = true;
        for (size_t j = 0u; j < alen; j++) {
            if (tolower((unsigned char)name[i + j]) != tolower((unsigned char)alias[j])) {
                eq = false;
                break;
            }
        }
        if (eq) return true;
    }
    return false;
}

TriPiToolObsType tripi_tool_obs_type_infer(const char *tool_name) {
    if (!tool_name || !tool_name[0]) return TRIPI_TOOL_OBS_EXEC;
    if (tool_name_has_token(tool_name, "test") ||
        tool_name_has_token(tool_name, "tests") ||
        tool_name_has_token(tool_name, "pytest") ||
        tool_name_has_token(tool_name, "ctest") ||
        tool_name_has_token(tool_name, "jest") ||
        tool_name_has_token(tool_name, "vitest") ||
        tool_name_has_token(tool_name, "unittest") ||
        tool_name_has_token(tool_name, "clippy") ||
        tool_name_has_token(tool_name, "lint") ||
        tool_name_has_token(tool_name, "linter")) {
        return TRIPI_TOOL_OBS_TEST;
    }
    if (tool_name_has_token(tool_name, "search") ||
        tool_name_has_token(tool_name, "grep") ||
        tool_name_has_token(tool_name, "ripgrep") ||
        tool_name_has_token(tool_name, "rg") ||
        tool_name_has_token(tool_name, "find") ||
        tool_name_has_token(tool_name, "glob") ||
        tool_name_has_token(tool_name, "query") ||
        tool_name_has_token(tool_name, "recall") ||
        tool_name_has_token(tool_name, "explore")) {
        return TRIPI_TOOL_OBS_SEARCH;
    }
    if (tool_name_has_token(tool_name, "edit") ||
        tool_name_has_token(tool_name, "write") ||
        tool_name_has_token(tool_name, "patch") ||
        tool_name_has_token(tool_name, "replace")) {
        return TRIPI_TOOL_OBS_EDIT;
    }
    if (tool_name_has_token(tool_name, "read") ||
        tool_name_has_token(tool_name, "view") ||
        tool_name_has_token(tool_name, "cat") ||
        tool_name_has_token(tool_name, "open_file") ||
        tool_name_has_token(tool_name, "get_file") ||
        tool_name_has_token(tool_name, "mindfall_get")) {
        return TRIPI_TOOL_OBS_READ;
    }
    return TRIPI_TOOL_OBS_EXEC;
}

TriPiToolInvalidationClass tripi_tool_inval_class_default(TriPiToolObsType t) {
    if (t == TRIPI_TOOL_OBS_READ || t == TRIPI_TOOL_OBS_EDIT) {
        return TRIPI_TOOL_INVAL_PERSISTENT_WORKSPACE;
    }
    return TRIPI_TOOL_INVAL_EPHEMERAL_SNAPSHOT;
}

const char *tripi_tool_inval_class_name(TriPiToolInvalidationClass c) {
    switch (c) {
        case TRIPI_TOOL_INVAL_PERSISTENT_WORKSPACE: return "persistent_workspace";
        case TRIPI_TOOL_INVAL_EPHEMERAL_SNAPSHOT:
        default:                                    return "ephemeral_snapshot";
    }
}

int tripi_tool_inval_class_parse(const char *s, TriPiToolInvalidationClass *out) {
    if (!s || !s[0] || !out) return -EINVAL;
    if (strcasecmp(s, "auto") == 0) {
        *out = TRIPI_TOOL_INVAL_AUTO;
        return 0;
    }
    if (strcasecmp(s, "ephemeral") == 0 || strcasecmp(s, "ephemeral_snapshot") == 0) {
        *out = TRIPI_TOOL_INVAL_EPHEMERAL_SNAPSHOT;
        return 0;
    }
    if (strcasecmp(s, "persistent") == 0 || strcasecmp(s, "persistent_workspace") == 0) {
        *out = TRIPI_TOOL_INVAL_PERSISTENT_WORKSPACE;
        return 0;
    }
    return -EINVAL;
}

const char *tripi_tool_compress_mode_name(TriPiToolCompressMode m) {
    switch (m) {
        case TRIPI_TOOL_COMPRESS_STAGE0_STUB: return "stage0_stub";
        case TRIPI_TOOL_COMPRESS_SUMMARY:
        default:                              return "summary";
    }
}

int tripi_tool_compress_mode_parse(const char *s, TriPiToolCompressMode *out) {
    if (!s || !s[0] || !out) return -EINVAL;
    if (strcasecmp(s, "summary") == 0 || strcasecmp(s, "extractive") == 0) {
        *out = TRIPI_TOOL_COMPRESS_SUMMARY;
        return 0;
    }
    if (strcasecmp(s, "stage0_stub") == 0 || strcasecmp(s, "stage0") == 0 || strcasecmp(s, "stub") == 0) {
        *out = TRIPI_TOOL_COMPRESS_STAGE0_STUB;
        return 0;
    }
    return -EINVAL;
}

static bool archive_source_path_valid(const char *p) {
    if (!p || !p[0]) return true;
    size_t n = 0u;
    for (; p[n] != '\0'; n++) {
        if (n >= TRIPI_TOOL_SOURCE_PATH_MAX_LEN) return false;
        unsigned char c = (unsigned char)p[n];
        if (c <= 0x20u || c >= 0x7Fu || c == ']') return false;
    }
    return true;
}

static void archive_sanitize_stub_token(const char *src, char *dst, size_t cap) {
    if (!dst || cap == 0u) return;
    if (!src || !src[0]) {
        snprintf(dst, cap, "tool");
        return;
    }
    size_t j = 0u;
    for (size_t i = 0u; src[i] != '\0' && j + 1u < cap; i++) {
        unsigned char c = (unsigned char)src[i];
        dst[j++] = (c <= 0x20u || c >= 0x7Fu || c == ']') ? '_' : (char)c;
    }
    dst[j] = '\0';
}

/* Lexical path normalizer ("./src//a/" -> "src/a", "src/x/../a" -> "src/a", "." -> ""). */
static bool archive_normalize_path(const char *raw, char *out, size_t out_cap) {
    if (!out || out_cap == 0u) return false;
    out[0] = '\0';
    if (!raw || !raw[0]) return true;
    if (!archive_source_path_valid(raw)) return false;

    bool is_abs = (raw[0] == '/');
    const char *seg_ptr[TRIPI_TOOL_SOURCE_PATH_MAX_LEN + 1u];
    size_t      seg_len[TRIPI_TOOL_SOURCE_PATH_MAX_LEN + 1u];
    size_t      n_seg = 0u;

    const char *p = raw;
    while (*p) {
        while (*p == '/') p++;
        if (!*p) break;
        const char *start = p;
        while (*p && *p != '/') p++;
        size_t len = (size_t)(p - start);
        if (len == 1u && start[0] == '.') continue;
        if (len == 2u && start[0] == '.' && start[1] == '.') {
            if (n_seg > 0u && !(seg_len[n_seg - 1u] == 2u &&
                                seg_ptr[n_seg - 1u][0] == '.' &&
                                seg_ptr[n_seg - 1u][1] == '.')) {
                n_seg--;
            } else if (!is_abs) {
                seg_ptr[n_seg] = start;
                seg_len[n_seg] = len;
                n_seg++;
            }
            continue;
        }
        seg_ptr[n_seg] = start;
        seg_len[n_seg] = len;
        n_seg++;
    }

    size_t pos = 0u;
    if (is_abs) {
        if (pos + 1u >= out_cap) return false;
        out[pos++] = '/';
    }
    for (size_t i = 0u; i < n_seg; i++) {
        if (i > 0u) {
            if (pos + 1u >= out_cap) return false;
            out[pos++] = '/';
        }
        if (pos + seg_len[i] >= out_cap) return false;
        memcpy(out + pos, seg_ptr[i], seg_len[i]);
        pos += seg_len[i];
    }
    out[pos] = '\0';
    return true;
}

static bool archive_path_matches_prefix(const char *entry_path, const char *prefix) {
    char norm_pref[TRIPI_TOOL_SOURCE_PATH_MAX_LEN + 1u];
    char norm_ent[TRIPI_TOOL_SOURCE_PATH_MAX_LEN + 1u];
    if (!archive_normalize_path(prefix, norm_pref, sizeof(norm_pref))) return false;
    if (!norm_pref[0]) return true;
    /* Fail closed on unknown/empty source_path for persistent workspace entries. */
    if (!entry_path || !entry_path[0]) return true;
    if (!archive_normalize_path(entry_path, norm_ent, sizeof(norm_ent))) return true;
    if (!norm_ent[0]) return true;
    size_t plen = strlen(norm_pref);
    if (strncmp(norm_ent, norm_pref, plen) != 0) return false;
    if (norm_ent[plen] == '\0') return true;
    if (norm_pref[plen - 1u] == '/' || norm_ent[plen] == '/') return true;
    return false;
}

TriPiToolArchive *tripi_tool_archive_create(size_t max_entries, size_t max_bytes,
                                            size_t compress_threshold_chars, size_t max_summary_chars) {
    TriPiToolArchive *arc = (TriPiToolArchive *)calloc(1, sizeof(TriPiToolArchive));
    if (!arc) return NULL;
    if (pthread_mutex_init(&arc->mu, NULL) != 0) {
        free(arc);
        return NULL;
    }
    arc->max_entries        = max_entries ? max_entries : 256u;
    arc->max_bytes          = max_bytes   ? max_bytes   : (32u * 1024u * 1024u);
    arc->compress_threshold = compress_threshold_chars ? compress_threshold_chars : 2400u;
    arc->max_summary_chars  = max_summary_chars ? max_summary_chars : 1200u;
    arc->entries            = (ArchiveEntry *)calloc(arc->max_entries, sizeof(ArchiveEntry));
    if (!arc->entries) {
        pthread_mutex_destroy(&arc->mu);
        free(arc);
        return NULL;
    }
    return arc;
}

static void archive_stash_evicted_persistent_locked(TriPiToolArchive *arc, const ArchiveEntry *e) {
    if (!arc || !e || !e->valid || !e->ingested_to_recall || !e->doc_tag[0] ||
        e->invalidation_class != TRIPI_TOOL_INVAL_PERSISTENT_WORKSPACE) {
        return;
    }
    if (arc->n_evicted_docs >= arc->cap_evicted_docs) {
        size_t ncap = arc->cap_evicted_docs ? (arc->cap_evicted_docs * 2u) : 32u;
        if (ncap > 8192u) ncap = 8192u;
        if (arc->n_evicted_docs >= ncap) return; /* bounded cap */
        PersistentDocRec *nr = (PersistentDocRec *)realloc(arc->evicted_docs, ncap * sizeof(*nr));
        if (!nr) return;
        arc->evicted_docs = nr;
        arc->cap_evicted_docs = ncap;
    }
    PersistentDocRec *rec = &arc->evicted_docs[arc->n_evicted_docs++];
    memset(rec, 0, sizeof(*rec));
    rec->is_private = e->is_private;
    rec->scope_mode = e->scope_mode;
    rec->repo_gen   = e->repo_gen;
    snprintf(rec->scope_key,   sizeof(rec->scope_key),   "%s", e->scope_key);
    snprintf(rec->tenant_id,   sizeof(rec->tenant_id),   "%s", e->tenant_id);
    snprintf(rec->conv_id,     sizeof(rec->conv_id),     "%s", e->conv_id);
    snprintf(rec->archive_id,  sizeof(rec->archive_id),  "%s", e->archive_id);
    snprintf(rec->doc_tag,     sizeof(rec->doc_tag),     "%s", e->doc_tag);
    snprintf(rec->source_path, sizeof(rec->source_path), "%s", e->source_path);
}

static void archive_entry_clear(TriPiToolArchive *arc, ArchiveEntry *e) {
    if (!e->valid) return;
    if (arc->cur_bytes >= e->raw_len) arc->cur_bytes -= e->raw_len;
    else arc->cur_bytes = 0;
    if (e->raw && e->is_private && e->raw_len > 0) {
        volatile char *vp = (volatile char *)e->raw;
        for (size_t i = 0; i < e->raw_len; i++) vp[i] = 0;
    }
    free(e->raw);
    free(e->line_offs);
    memset(e, 0, sizeof(*e));
}

void tripi_tool_archive_destroy(TriPiToolArchive *arc) {
    if (!arc) return;
    for (size_t i = 0; i < arc->max_entries; i++) archive_entry_clear(arc, &arc->entries[i]);
    free(arc->entries);
    free(arc->evicted_docs);
    pthread_mutex_destroy(&arc->mu);
    free(arc);
}

static bool line_is_salient(const char *s, size_t len, const char *query_opt) {
    static const char *PATS[] = {
        "ERROR", "FAILED", "FAIL", "FATAL", "CRITICAL", "PANIC", "EXCEPTION", "TRACEBACK",
        "AssertionError", "RuntimeError", "ValueError", "TypeError", "KeyError", "OSError",
        "undefined reference", "segmentation fault", "cannot find", "no such file",
        "permission denied", "diff --git", "@@ -", "exit code", "exited with"
    };
    char buf[512];
    size_t cl = (len < sizeof(buf) - 1u) ? len : (sizeof(buf) - 1u);
    memcpy(buf, s, cl);
    buf[cl] = '\0';
    for (size_t i = 0; i < sizeof(PATS) / sizeof(PATS[0]); i++) {
        if (strcasestr(buf, PATS[i]) != NULL) return true;
    }
    if (strstr(buf, ": error:") != NULL || strstr(buf, ": warning:") != NULL ||
        strstr(buf, "File \"") != NULL) return true;
    if (query_opt && query_opt[0]) {
        const char *q = query_opt;
        while (*q) {
            while (*q && !(isalnum((unsigned char)*q) || *q == '_')) q++;
            const char *qs = q;
            while (*q && (isalnum((unsigned char)*q) || *q == '_')) q++;
            size_t wl = (size_t)(q - qs);
            if (wl >= 4u && wl < 64u) {
                char term[64];
                memcpy(term, qs, wl);
                term[wl] = '\0';
                if (strcasestr(buf, term) != NULL) return true;
            }
        }
    }
    return false;
}

int tripi_tool_archive_compress_scoped_ex(
    TriPiToolArchive *arc,
    const TriPiRecallScope *scope,
    TriPiRecallStore *recall_opt,
    const TriPiTokenizer *tok_opt,
    TriPiPld *pld_opt,
    const char *tool_name,
    const char *query_opt,
    const char *text,
    size_t text_len,
    const TriPiToolCompressOptions *opts_opt,
    TriPiToolCompressResult *out
) {
    if (!arc || !tripi_recall_scope_validate(scope) || !text || !out) return -EINVAL;
    memset(out, 0, sizeof(*out));
    const char *tname = (tool_name && tool_name[0]) ? tool_name : "tool";
    if (tripi_recall_doc_id_has_reserved_ep(tname)) return -EPERM;

    TriPiToolCompressMode eff_mode = TRIPI_TOOL_COMPRESS_SUMMARY;
    TriPiToolObsType req_obs = TRIPI_TOOL_OBS_AUTO;
    TriPiToolInvalidationClass req_inval = TRIPI_TOOL_INVAL_AUTO;
    bool force_stub = false;
    char norm_src_path[TRIPI_TOOL_SOURCE_PATH_MAX_LEN + 1u];
    norm_src_path[0] = '\0';
    const char *src_path = NULL;
    if (opts_opt) {
        if (opts_opt->mode != TRIPI_TOOL_COMPRESS_SUMMARY &&
            opts_opt->mode != TRIPI_TOOL_COMPRESS_STAGE0_STUB) {
            return -EINVAL;
        }
        if ((int)opts_opt->obs_type < (int)TRIPI_TOOL_OBS_AUTO ||
            (int)opts_opt->obs_type > (int)TRIPI_TOOL_OBS_EXEC) {
            return -EINVAL;
        }
        if ((int)opts_opt->invalidation_class < (int)TRIPI_TOOL_INVAL_AUTO ||
            (int)opts_opt->invalidation_class > (int)TRIPI_TOOL_INVAL_PERSISTENT_WORKSPACE) {
            return -EINVAL;
        }
        if (!archive_normalize_path(opts_opt->source_path_opt, norm_src_path, sizeof(norm_src_path))) {
            return -EINVAL;
        }
        eff_mode   = opts_opt->mode;
        req_obs    = opts_opt->obs_type;
        req_inval  = opts_opt->invalidation_class;
        force_stub = opts_opt->force_stub_below_threshold;
        src_path   = norm_src_path[0] ? norm_src_path : NULL;
    }

    TriPiToolObsType eff_obs = (req_obs == TRIPI_TOOL_OBS_AUTO)
                             ? tripi_tool_obs_type_infer(tname) : req_obs;
    TriPiToolInvalidationClass eff_inval = (req_inval == TRIPI_TOOL_INVAL_AUTO)
                                         ? tripi_tool_inval_class_default(eff_obs) : req_inval;

    if (text_len > arc->max_bytes) return -E2BIG;

    char skey[TRIPI_RECALL_SCOPE_KEY_LEN];
    if (tripi_recall_scope_derive_key(scope, skey) != 0) return -EINVAL;
    bool is_priv = tripi_recall_scope_is_private(scope);

    /* R2: Compressed private tool outputs NEVER enter shared PLD caches. */
    if (is_priv) pld_opt = NULL;

    snprintf(out->tool_name, sizeof(out->tool_name), "%s", tname);
    out->mode               = eff_mode;
    out->obs_type           = eff_obs;
    out->obs_type_tag       = tripi_tool_obs_type_tag(eff_obs);
    out->invalidation_class = eff_inval;
    if (src_path) {
        snprintf(out->source_path, sizeof(out->source_path), "%s", src_path);
    }

    /* Index exact 1-based line boundaries */
    size_t lcap = 64u;
    size_t *loffs = (size_t *)malloc((lcap + 1u) * sizeof(size_t));
    if (!loffs) return -ENOMEM;
    int32_t nl = 0;
    loffs[0] = 0;
    for (size_t i = 0; i < text_len; i++) {
        if (text[i] == '\n') {
            if ((size_t)(nl + 2) > lcap) {
                lcap *= 2u;
                size_t *nl2 = (size_t *)realloc(loffs, (lcap + 1u) * sizeof(size_t));
                if (!nl2) { free(loffs); return -ENOMEM; }
                loffs = nl2;
            }
            loffs[++nl] = i + 1u;
        }
    }
    if (text_len == 0 || loffs[nl] < text_len) loffs[++nl] = text_len;

    out->original_lines = nl;
    out->original_bytes = text_len;
    out->original_chars = tripi_utf8_byte_to_char(text, text_len, text_len);

    /* Generate deterministic-prefix unique archive_id (domain-separated by scope_key) */
    char sha[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(text, text_len, sha);

    char *raw_cp = (char *)malloc(text_len + 1u);
    if (!raw_cp) { free(loffs); return -ENOMEM; }
    if (text_len > 0) memcpy(raw_cp, text, text_len);
    raw_cp[text_len] = '\0';

    pthread_mutex_lock(&arc->mu);
    uint64_t seq = ++arc->seq;
    pthread_mutex_unlock(&arc->mu);
    snprintf(out->archive_id, sizeof(out->archive_id), "arc_%llu_%.12s", (unsigned long long)seq, sha);

    /* Build compressed representation BEFORE inserting into arc->entries so `loffs` stays
     * exclusively owned by this thread (zero UAF risk under concurrent eviction/invalidation)
     * and allocation failure leaves archive state untouched. */
    const bool below_threshold = (out->original_chars <= arc->compress_threshold);
    char *comp_text = NULL;
    size_t comp_bytes = 0u;
    bool was_compressed = false;
    if (below_threshold && !(eff_mode == TRIPI_TOOL_COMPRESS_STAGE0_STUB && force_stub)) {
        comp_text = (char *)malloc(text_len + 1u);
        if (!comp_text) { free(raw_cp); free(loffs); return -ENOMEM; }
        if (text_len > 0) memcpy(comp_text, text, text_len);
        comp_text[text_len] = '\0';
        comp_bytes = text_len;
        was_compressed = false;
    } else if (eff_mode == TRIPI_TOOL_COMPRESS_STAGE0_STUB) {
        /* Stage-0 zero-cost typed pointer stub (arXiv:2612.12493 Table 5): O(1) masking,
         * zero line-salience scan; full exact byte/line range recoverable via /v1/recall/range. */
        char safe_tool[64];
        archive_sanitize_stub_token(tname, safe_tool, sizeof(safe_tool));
        const char *cls_short = (eff_inval == TRIPI_TOOL_INVAL_PERSISTENT_WORKSPACE)
                              ? "persistent" : "ephemeral";
        size_t stub_cap = 512u;
        char *stub = (char *)malloc(stub_cap);
        if (!stub) { free(raw_cp); free(loffs); return -ENOMEM; }
        int n = 0;
        if (src_path) {
            n = snprintf(stub, stub_cap,
                         "[obs:%c id=%s lines=%d bytes=%zu class=%s tool=%s path=%s | /v1/recall/range]",
                         out->obs_type_tag, out->archive_id, nl, text_len,
                         cls_short, safe_tool, src_path);
        } else {
            n = snprintf(stub, stub_cap,
                         "[obs:%c id=%s lines=%d bytes=%zu class=%s tool=%s | /v1/recall/range]",
                         out->obs_type_tag, out->archive_id, nl, text_len,
                         cls_short, safe_tool);
        }
        if (n < 0) {
            free(stub);
            free(raw_cp);
            free(loffs);
            return -EIO;
        }
        size_t slen = ((size_t)n >= stub_cap) ? (stub_cap - 1u) : (size_t)n;
        stub[slen] = '\0';
        comp_text = stub;
        comp_bytes = slen;
        was_compressed = true;
    } else {
        /* Build salient summary: head(4) + salient failure/error lines (up to 24) + tail(6) + range handle */
        size_t scap = arc->max_summary_chars + 512u;
        char *sum = (char *)malloc(scap);
        if (!sum) { free(raw_cp); free(loffs); return -ENOMEM; }
        int hn = snprintf(sum, scap,
            "[tool:%s archive_id=%s lines=%d bytes=%zu | recover via /v1/recall/range]\n",
            out->tool_name, out->archive_id, nl, text_len);
        if (hn < 0) {
            free(sum);
            free(raw_cp);
            free(loffs);
            return -EIO;
        }
        size_t slen = ((size_t)hn >= scap) ? (scap - 1u) : (size_t)hn;
        sum[slen] = '\0';

        bool *emitted = (bool *)calloc((size_t)nl, sizeof(bool));
        int sal_cnt = 0;
        for (int32_t i = 0; i < nl && slen + 80u < arc->max_summary_chars && slen + 1u < scap; i++) {
            size_t s0 = loffs[i], s1 = loffs[i + 1];
            size_t ll = s1 - s0;
            while (ll > 0 && (text[s0 + ll - 1u] == '\n' || text[s0 + ll - 1u] == '\r')) ll--;
            bool want = (i < 4) || (i >= nl - 6);
            if (!want && sal_cnt < 24 && line_is_salient(text + s0, ll, query_opt)) {
                want = true;
                sal_cnt++;
            }
            if (!want || (emitted && emitted[i])) continue;
            if (emitted) emitted[i] = true;
            size_t clip = (ll > 180u) ? tripi_utf8_snap_boundary(text + s0, ll, 180u) : ll;
            size_t rem = scap - slen;
            if (rem <= clip + 24u) break;
            int ln = snprintf(sum + slen, rem, "L%d: ", i + 1);
            if (ln < 0) break;
            size_t lused = ((size_t)ln >= rem) ? (rem - 1u) : (size_t)ln;
            slen += lused;
            if (slen + clip + 2u > scap) {
                size_t avail = (scap > slen + 2u) ? (scap - slen - 2u) : 0u;
                clip = (avail > 0u) ? tripi_utf8_snap_boundary(text + s0, clip, avail) : 0u;
            }
            if (clip > 0u) {
                memcpy(sum + slen, text + s0, clip);
                slen += clip;
            }
            if (slen + 1u < scap) sum[slen++] = '\n';
            if (slen + 1u >= scap) break;
        }
        free(emitted);
        if (slen >= scap) slen = scap - 1u;
        sum[slen] = '\0';
        comp_text = sum;
        comp_bytes = slen;
        was_compressed = true;
    }

    char doc_tag[128];
    doc_tag[0] = '\0';
    if (recall_opt && text_len > 0) {
        /* Use bounded out->tool_name (<=63B) so out->archive_id (<=39B) is never truncated off doc_tag. */
        snprintf(doc_tag, sizeof(doc_tag), "tool:%s:%s", out->tool_name, out->archive_id);
    }

    pthread_mutex_lock(&arc->mu);
    uint64_t gen_before = arc->repo_inval_gen;
    out->repo_gen = gen_before;

    /* Store raw text in bounded LRU archive (overflow-safe; prefer evicting same-scope oldest first) */
    while (arc->cur_bytes > arc->max_bytes || text_len > arc->max_bytes - arc->cur_bytes) {
        size_t victim = arc->max_entries;
        uint64_t best_same = UINT64_MAX;
        size_t victim_same = arc->max_entries;
        uint64_t best_any = UINT64_MAX;
        for (size_t i = 0; i < arc->max_entries; i++) {
            if (!arc->entries[i].valid) continue;
            if (arc->entries[i].is_private == is_priv &&
                strcmp(arc->entries[i].scope_key, skey) == 0 &&
                arc->entries[i].lru_tick < best_same) {
                best_same = arc->entries[i].lru_tick;
                victim_same = i;
            }
            if (arc->entries[i].lru_tick < best_any) {
                best_any = arc->entries[i].lru_tick;
                victim = i;
            }
        }
        if (victim_same != arc->max_entries) victim = victim_same;
        if (victim == arc->max_entries) break;
        archive_stash_evicted_persistent_locked(arc, &arc->entries[victim]);
        archive_entry_clear(arc, &arc->entries[victim]);
    }
    size_t slot = 0;
    uint64_t best_t = UINT64_MAX;
    for (size_t i = 0; i < arc->max_entries; i++) {
        if (!arc->entries[i].valid) { slot = i; break; }
        if (arc->entries[i].lru_tick < best_t) { best_t = arc->entries[i].lru_tick; slot = i; }
    }
    archive_stash_evicted_persistent_locked(arc, &arc->entries[slot]);
    archive_entry_clear(arc, &arc->entries[slot]);

    ArchiveEntry *e = &arc->entries[slot];
    e->valid              = true;
    e->is_private         = is_priv;
    e->ingested_to_recall = (doc_tag[0] != '\0');
    e->scope_mode         = scope->mode;
    e->obs_type           = eff_obs;
    e->invalidation_class = eff_inval;
    e->repo_gen           = gen_before;
    snprintf(e->scope_key,   sizeof(e->scope_key),   "%s", skey);
    snprintf(e->tenant_id,   sizeof(e->tenant_id),   "%s", scope->tenant_id);
    snprintf(e->conv_id,     sizeof(e->conv_id),     "%s", scope->conv_id);
    snprintf(e->archive_id,  sizeof(e->archive_id),  "%s", out->archive_id);
    snprintf(e->tool_name,   sizeof(e->tool_name),   "%s", out->tool_name);
    snprintf(e->doc_tag,     sizeof(e->doc_tag),     "%s", doc_tag);
    if (src_path) {
        snprintf(e->source_path, sizeof(e->source_path), "%s", src_path);
    } else {
        e->source_path[0] = '\0';
    }
    e->raw       = raw_cp;
    e->raw_len   = text_len;
    e->line_offs = loffs;
    e->n_lines   = nl;
    e->lru_tick  = ++arc->clock;
    arc->cur_bytes += text_len;
    pthread_mutex_unlock(&arc->mu);

    /* Optional ingest into authorized scope partition of MongrelDB Recall store (outside arc->mu). */
    if (recall_opt && text_len > 0 && doc_tag[0]) {
        int nc = tripi_recall_plan_ingest_scoped(
            recall_opt, scope, doc_tag, text, text_len, tok_opt,
            is_priv ? NULL : pld_opt, 1200, 128);
        if (nc > 0 && eff_inval == TRIPI_TOOL_INVAL_PERSISTENT_WORKSPACE) {
            /* Close publish/ingest vs invalidation race: if repo_inval_gen advanced while
             * ingesting outside arc->mu and our entry was invalidated, immediately tombstone
             * the just-ingested doc from recall_opt so no stale chunks survive! */
            bool invalidated_concurrently = false;
            pthread_mutex_lock(&arc->mu);
            if (arc->repo_inval_gen != gen_before) {
                bool still_present = false;
                for (size_t i = 0; i < arc->max_entries; i++) {
                    if (arc->entries[i].valid &&
                        arc->entries[i].repo_gen == gen_before &&
                        strcmp(arc->entries[i].archive_id, out->archive_id) == 0) {
                        still_present = true;
                        break;
                    }
                }
                if (!still_present) {
                    for (size_t i = 0; i < arc->n_evicted_docs; i++) {
                        if (arc->evicted_docs[i].repo_gen == gen_before &&
                            strcmp(arc->evicted_docs[i].archive_id, out->archive_id) == 0) {
                            still_present = true;
                            break;
                        }
                    }
                }
                if (!still_present) invalidated_concurrently = true;
            }
            pthread_mutex_unlock(&arc->mu);
            if (invalidated_concurrently) {
                (void)tripi_recall_plan_delete_doc_scoped(recall_opt, scope, doc_tag);
                nc = 0;
            }
        }
        if (nc > 0) out->ingested_chunks = nc;
    }

    out->was_compressed   = was_compressed;
    out->compressed_text  = comp_text;
    out->compressed_bytes = comp_bytes;
    return 0;
}

int tripi_tool_archive_compress_scoped(
    TriPiToolArchive *arc,
    const TriPiRecallScope *scope,
    TriPiRecallStore *recall_opt,
    const TriPiTokenizer *tok_opt,
    TriPiPld *pld_opt,
    const char *tool_name,
    const char *query_opt,
    const char *text,
    size_t text_len,
    TriPiToolCompressResult *out
) {
    return tripi_tool_archive_compress_scoped_ex(
        arc, scope, recall_opt, tok_opt, pld_opt, tool_name, query_opt, text, text_len, NULL, out);
}

typedef struct {
    TriPiRecallScope scope;
    char             doc_tag[128];
} ArchiveDeleteItem;

int tripi_tool_archive_invalidate_persistent_ex(TriPiToolArchive *arc,
                                                const char *path_prefix_opt,
                                                TriPiRecallStore *recall_opt,
                                                uint64_t *out_repo_gen) {
    if (out_repo_gen) *out_repo_gen = 0u;
    if (!arc) return -EINVAL;

    char norm_prefix[TRIPI_TOOL_SOURCE_PATH_MAX_LEN + 1u];
    if (!archive_normalize_path(path_prefix_opt, norm_prefix, sizeof(norm_prefix))) {
        return -EINVAL;
    }
    const char *eff_prefix = norm_prefix[0] ? norm_prefix : NULL;

    ArchiveDeleteItem *to_del = NULL;
    size_t n_del = 0u;
    int invalidated = 0;

    pthread_mutex_lock(&arc->mu);
    if (recall_opt) {
        size_t max_del = arc->max_entries + arc->n_evicted_docs;
        if (max_del > 0u) {
            to_del = (ArchiveDeleteItem *)calloc(max_del, sizeof(*to_del));
            if (!to_del) {
                pthread_mutex_unlock(&arc->mu);
                return -ENOMEM;
            }
        }
    }

    uint64_t new_gen = ++arc->repo_inval_gen;
    for (size_t i = 0; i < arc->max_entries; i++) {
        ArchiveEntry *e = &arc->entries[i];
        if (!e->valid) continue;
        /* Strictly preserve immutable EPHEMERAL_SNAPSHOT observations across repo reindex! */
        if (e->invalidation_class != TRIPI_TOOL_INVAL_PERSISTENT_WORKSPACE) continue;
        if (archive_path_matches_prefix(e->source_path, eff_prefix)) {
            if (to_del && e->ingested_to_recall && e->doc_tag[0]) {
                ArchiveDeleteItem *it = &to_del[n_del++];
                memset(&it->scope, 0, sizeof(it->scope));
                it->scope.mode = e->scope_mode;
                snprintf(it->scope.tenant_id, sizeof(it->scope.tenant_id), "%s", e->tenant_id);
                snprintf(it->scope.conv_id,   sizeof(it->scope.conv_id),   "%s", e->conv_id);
                it->scope.allow_repo = false;
                snprintf(it->doc_tag, sizeof(it->doc_tag), "%s", e->doc_tag);
            }
            archive_entry_clear(arc, e);
            invalidated++;
        }
    }
    if (arc->n_evicted_docs > 0u) {
        size_t keep = 0u;
        for (size_t i = 0; i < arc->n_evicted_docs; i++) {
            PersistentDocRec *rec = &arc->evicted_docs[i];
            if (archive_path_matches_prefix(rec->source_path, eff_prefix)) {
                if (to_del && rec->doc_tag[0]) {
                    ArchiveDeleteItem *it = &to_del[n_del++];
                    memset(&it->scope, 0, sizeof(it->scope));
                    it->scope.mode = rec->scope_mode;
                    snprintf(it->scope.tenant_id, sizeof(it->scope.tenant_id), "%s", rec->tenant_id);
                    snprintf(it->scope.conv_id,   sizeof(it->scope.conv_id),   "%s", rec->conv_id);
                    it->scope.allow_repo = false;
                    snprintf(it->doc_tag, sizeof(it->doc_tag), "%s", rec->doc_tag);
                }
                continue; /* remove invalidated record */
            }
            if (keep != i) arc->evicted_docs[keep] = *rec;
            keep++;
        }
        arc->n_evicted_docs = keep;
    }
    if (out_repo_gen) *out_repo_gen = new_gen;
    pthread_mutex_unlock(&arc->mu);

    /* Delete/tombstone invalidated persistent docs from MongrelDB outside arc->mu. */
    if (recall_opt && to_del) {
        for (size_t i = 0; i < n_del; i++) {
            (void)tripi_recall_plan_delete_doc_scoped(recall_opt, &to_del[i].scope, to_del[i].doc_tag);
        }
    }
    free(to_del);
    return invalidated;
}

int tripi_tool_archive_invalidate_persistent(TriPiToolArchive *arc,
                                             const char *path_prefix_opt,
                                             uint64_t *out_repo_gen) {
    return tripi_tool_archive_invalidate_persistent_ex(arc, path_prefix_opt, NULL, out_repo_gen);
}

uint64_t tripi_tool_archive_repo_gen(TriPiToolArchive *arc) {
    if (!arc) return 0u;
    pthread_mutex_lock(&arc->mu);
    uint64_t g = arc->repo_inval_gen;
    pthread_mutex_unlock(&arc->mu);
    return g;
}

int tripi_tool_archive_compress(
    TriPiToolArchive *arc,
    TriPiRecallStore *recall_opt,
    const TriPiTokenizer *tok_opt,
    TriPiPld *pld_opt,
    const char *tool_name,
    const char *query_opt,
    const char *text,
    size_t text_len,
    TriPiToolCompressResult *out
) {
    TriPiRecallScope repo = tripi_recall_scope_repo();
    return tripi_tool_archive_compress_scoped(
        arc, &repo, recall_opt, tok_opt, pld_opt, tool_name, query_opt, text, text_len, out);
}

void tripi_tool_compress_free(TriPiToolCompressResult *res) {
    if (!res) return;
    free(res->compressed_text);
    memset(res, 0, sizeof(*res));
}

int tripi_tool_archive_range_scoped(
    TriPiToolArchive *arc,
    const TriPiRecallScope *scope,
    const char *archive_id,
    int32_t start_line,
    int32_t end_line,
    TriPiToolRangeResult *out
) {
    if (!arc || !tripi_recall_scope_validate(scope) || !archive_id || !archive_id[0] || !out) {
        return -EINVAL;
    }
    memset(out, 0, sizeof(*out));

    char skey[TRIPI_RECALL_SCOPE_KEY_LEN];
    if (tripi_recall_scope_derive_key(scope, skey) != 0) return -EINVAL;
    bool is_priv = tripi_recall_scope_is_private(scope);

    pthread_mutex_lock(&arc->mu);
    ArchiveEntry *found = NULL;
    for (size_t i = 0; i < arc->max_entries; i++) {
        ArchiveEntry *e = &arc->entries[i];
        if (!e->valid || strcmp(e->archive_id, archive_id) != 0) continue;
        bool authorized = false;
        if (!is_priv) {
            /* Legacy / REPO scope strictly excludes private entries. */
            authorized = (!e->is_private);
        } else {
            if (e->is_private) {
                authorized = (strcmp(e->scope_key, skey) == 0 &&
                              e->scope_mode == scope->mode &&
                              strcmp(e->tenant_id, scope->tenant_id) == 0 &&
                              strcmp(e->conv_id, scope->conv_id) == 0);
            } else {
                authorized = scope->allow_repo;
            }
        }
        if (authorized) {
            found = e;
            found->lru_tick = ++arc->clock;
        }
        break;
    }
    if (!found) {
        pthread_mutex_unlock(&arc->mu);
        return -ENOENT;
    }
    if (start_line < 1) start_line = 1;
    if (end_line <= 0 || end_line > found->n_lines) end_line = found->n_lines;
    if (start_line > found->n_lines) start_line = found->n_lines;
    if (end_line < start_line) end_line = start_line;

    size_t b0 = found->line_offs[start_line - 1];
    size_t b1 = found->line_offs[end_line];
    size_t n  = (b1 > b0) ? (b1 - b0) : 0u;
    char *cp  = (char *)malloc(n + 1u);
    if (!cp) { pthread_mutex_unlock(&arc->mu); return -ENOMEM; }
    if (n > 0) memcpy(cp, found->raw + b0, n);
    cp[n] = '\0';

    snprintf(out->archive_id, sizeof(out->archive_id), "%s", found->archive_id);
    out->start_line         = start_line;
    out->end_line           = end_line;
    out->total_lines        = found->n_lines;
    out->src_byte_start     = b0;
    out->src_byte_end       = b1;
    out->src_char_start     = tripi_utf8_byte_to_char(found->raw, found->raw_len, b0);
    out->src_char_end       = tripi_utf8_byte_to_char(found->raw, found->raw_len, b1);
    out->text               = cp;
    out->text_len           = n;
    out->obs_type           = found->obs_type;
    out->obs_type_tag       = tripi_tool_obs_type_tag(found->obs_type);
    out->invalidation_class = found->invalidation_class;
    out->repo_gen           = found->repo_gen;
    snprintf(out->source_path, sizeof(out->source_path), "%s", found->source_path);
    pthread_mutex_unlock(&arc->mu);
    return 0;
}

int tripi_tool_archive_range(
    TriPiToolArchive *arc,
    const char *archive_id,
    int32_t start_line,
    int32_t end_line,
    TriPiToolRangeResult *out
) {
    /* Legacy unscoped range lookup strictly excludes private tool archive entries. */
    TriPiRecallScope repo = tripi_recall_scope_repo();
    return tripi_tool_archive_range_scoped(arc, &repo, archive_id, start_line, end_line, out);
}

int tripi_tool_archive_delete_scope(
    TriPiToolArchive *arc,
    const TriPiRecallScope *scope
) {
    if (!arc || !tripi_recall_scope_is_private(scope) || !tripi_recall_scope_validate(scope)) {
        return -EPERM;
    }
    char skey[TRIPI_RECALL_SCOPE_KEY_LEN];
    if (tripi_recall_scope_derive_key(scope, skey) != 0) return -EINVAL;

    int deleted = 0;
    pthread_mutex_lock(&arc->mu);
    for (size_t i = 0; i < arc->max_entries; i++) {
        ArchiveEntry *e = &arc->entries[i];
        if (!e->valid || !e->is_private) continue;
        bool match = false;
        if (scope->mode == TRIPI_RECALL_SCOPE_CONVERSATION) {
            match = (strcmp(e->scope_key, skey) == 0 &&
                     e->scope_mode == TRIPI_RECALL_SCOPE_CONVERSATION &&
                     strcmp(e->tenant_id, scope->tenant_id) == 0 &&
                     strcmp(e->conv_id, scope->conv_id) == 0);
        } else {
            match = (strcmp(e->tenant_id, scope->tenant_id) == 0);
        }
        if (match) {
            archive_entry_clear(arc, e);
            deleted++;
        }
    }
    if (arc->n_evicted_docs > 0u) {
        size_t keep = 0u;
        for (size_t i = 0; i < arc->n_evicted_docs; i++) {
            PersistentDocRec *rec = &arc->evicted_docs[i];
            bool match = false;
            if (rec->is_private) {
                if (scope->mode == TRIPI_RECALL_SCOPE_CONVERSATION) {
                    match = (strcmp(rec->scope_key, skey) == 0 &&
                             rec->scope_mode == TRIPI_RECALL_SCOPE_CONVERSATION &&
                             strcmp(rec->tenant_id, scope->tenant_id) == 0 &&
                             strcmp(rec->conv_id, scope->conv_id) == 0);
                } else {
                    match = (strcmp(rec->tenant_id, scope->tenant_id) == 0);
                }
            }
            if (!match) {
                if (keep != i) arc->evicted_docs[keep] = *rec;
                keep++;
            }
        }
        arc->n_evicted_docs = keep;
    }
    pthread_mutex_unlock(&arc->mu);
    return deleted;
}

void tripi_tool_range_free(TriPiToolRangeResult *res) {
    if (!res) return;
    free(res->text);
    memset(res, 0, sizeof(*res));
}
