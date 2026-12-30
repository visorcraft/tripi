/*
 * tripi_recall.c - Low-level C fast path for TriPi Cortex-A520 MongrelDB v0.71.0 Recall.
 *
 * Eliminates Python ctypes per-row struct marshalling during bulk ingest and query
 * decoding by driving `libmongreldb.so` directly via `dlopen` in compiled C, with
 * multi-threaded sparse encoding across the 3 Cortex-A520 efficiency cores (cpu2..4),
 * native HNSW ANN vector ingestion/search, and configurable Hybrid Sparse+ANN RRF.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "tripi_affinity.h"
#include "tripi_recall.h"

#if defined(__GNUC__) || defined(__clang__)
#define TRIPI_RECALL_API __attribute__((visibility("default")))
#else
#define TRIPI_RECALL_API
#endif

/* Exact MongrelDB v0.71.0 C ABI subset (from crates/mongreldb-ffi/include/mongreldb.h) */

#define MDB_OK 0

#define MDB_COND_FM_CONTAINS 5
#define MDB_COND_RANGE_INT   7

#define MDB_VALUE_NULL      0
#define MDB_VALUE_BOOL      1
#define MDB_VALUE_INT64     2
#define MDB_VALUE_FLOAT64   3
#define MDB_VALUE_BYTES     4
#define MDB_VALUE_EMBEDDING 5

#define MDB_RETRIEVER_ANN      0
#define MDB_RETRIEVER_SPARSE   1
#define MDB_RETRIEVER_BM25     3
#define MDB_SEARCH_METRIC_COSINE 0
#define MDB_FUSION_RECIPROCAL_RANK 0

typedef struct mongreldb_query  mongreldb_query_t;
typedef struct mongreldb_result mongreldb_result_t;

typedef struct {
    const uint8_t *data;
    size_t len;
} mdb_bytes_view;

typedef struct {
    const float *data;
    size_t len;
} mdb_embedding_view;

typedef struct {
    const mdb_bytes_view *items;
    size_t len;
} mdb_bytes_view_array;

typedef struct {
    uint32_t token;
    float weight;
} mdb_sparse_term;

typedef struct {
    const mdb_sparse_term *items;
    size_t len;
} mdb_sparse_term_array;

typedef struct {
    const char *const *items;
    size_t len;
} mdb_minhash_members;

typedef struct {
    int64_t months;
    int32_t days;
    int64_t nanos;
} mdb_interval;

typedef struct {
    int32_t tag;
    union {
        uint8_t b;
        int64_t i64;
        double f64;
        mdb_bytes_view bytes;
        mdb_embedding_view embedding;
        uint8_t decimal[16];
        mdb_interval interval;
        uint8_t uuid[16];
    } v;
} mdb_value;

typedef struct {
    uint16_t column_id;
    mdb_value value;
} mdb_cell;

typedef struct {
    const mdb_cell *data;
    size_t len;
} mdb_cell_slice;

typedef struct {
    uint64_t row_id;
    mdb_cell_slice cells;
} mdb_row;

typedef struct {
    const mdb_cell_slice *data;
    size_t len;
} mdb_row_input_array;

typedef struct {
    int32_t kind;
    uint16_t column_id;
    int64_t int64_lo;
    int64_t int64_hi;
    double float64_lo;
    double float64_hi;
    uint8_t lo_inclusive;
    uint8_t hi_inclusive;
    uint32_t k;
    mdb_bytes_view bytes;
    mdb_bytes_view_array byte_values;
    mdb_embedding_view embedding;
    mdb_sparse_term_array sparse;
    mdb_minhash_members minhash_members;
} mdb_condition;

typedef struct {
    int32_t kind;
    uint16_t column_id;
    const char *name;
    double weight;
    uint32_t k;
    mdb_embedding_view embedding;
    mdb_sparse_term_array sparse_terms;
    mdb_minhash_members minhash_members;
} mdb_retriever;

typedef struct {
    const mdb_retriever *data;
    size_t len;
} mdb_retriever_array;

typedef struct {
    size_t struct_size;
    uint32_t version;
    int32_t kind;
    uint16_t column_id;
    const char *name;
    double weight;
    uint32_t k;
    mdb_embedding_view embedding;
    mdb_sparse_term_array sparse_terms;
    mdb_minhash_members minhash_members;
    const char *bm25_query;
} mdb_retriever_v2;

typedef struct {
    const mdb_retriever_v2 *data;
    size_t len;
} mdb_retriever_v2_array;

typedef struct {
    int32_t kind;
    uint32_t reciprocal_rank_constant;
} mdb_fusion;

typedef struct {
    int32_t kind;
    uint16_t embedding_column;
    mdb_embedding_view query;
    int32_t metric;
    uint32_t candidate_limit;
    double weight;
} mdb_rerank;

typedef struct {
    const mdb_condition *data;
    size_t len;
} mdb_condition_array;

typedef struct {
    const uint16_t *data;
    size_t len;
} mdb_projection;

typedef struct {
    mdb_condition_array must;
    mdb_retriever_array retrievers;
    mdb_fusion fusion;
    const mdb_rerank *rerank;
    size_t limit;
    mdb_projection projection;
} mdb_search_request;

typedef struct {
    size_t struct_size;
    uint32_t version;
    mdb_condition_array must;
    mdb_retriever_v2_array retrievers;
    mdb_fusion fusion;
    const mdb_rerank *rerank;
    size_t limit;
    mdb_projection projection;
} mdb_search_request_v2;

/* ── Dynamic symbol table for libmongreldb.so ── */

typedef int32_t (*fn_sparse_encode_t)(const uint8_t *, size_t, uint32_t, uint8_t **, size_t *);
typedef void    (*fn_free_bytes_t)(uint8_t *, size_t);
typedef int32_t (*fn_table_bulk_load_t)(mongreldb_table_t *, const mdb_row_input_array *);
typedef mongreldb_query_t  *(*fn_query_begin_t)(void);
typedef int32_t (*fn_query_add_t)(mongreldb_query_t *, const mdb_condition *);
typedef int32_t (*fn_query_set_proj_t)(mongreldb_query_t *, const uint16_t *, size_t);
typedef int32_t (*fn_query_set_limit_t)(mongreldb_query_t *, uint64_t);
typedef void    (*fn_query_free_t)(mongreldb_query_t *);
typedef mongreldb_result_t *(*fn_table_query_t)(mongreldb_table_t *, mongreldb_query_t *);
typedef mongreldb_result_t *(*fn_table_search_t)(mongreldb_table_t *, const mdb_search_request *);
typedef mongreldb_result_t *(*fn_table_search_v2_t)(mongreldb_table_t *, const mdb_search_request_v2 *);
typedef size_t  (*fn_result_count_t)(mongreldb_result_t *);
typedef int32_t (*fn_result_row_t)(mongreldb_result_t *, size_t, mdb_row *);
typedef size_t  (*fn_row_cell_count_t)(const mdb_row *);
typedef int32_t (*fn_row_cell_t)(const mdb_row *, size_t, mdb_cell *);
typedef void    (*fn_result_free_t)(mongreldb_result_t *);

struct tripi_recall_ctx {
    void *dl;
    fn_sparse_encode_t   sparse_encode;
    fn_free_bytes_t      free_bytes;
    fn_table_bulk_load_t table_bulk_load;
    fn_query_begin_t     query_begin;
    fn_query_add_t       query_add;
    fn_query_set_proj_t  query_set_proj;
    fn_query_set_limit_t query_set_limit;
    fn_query_free_t      query_free;
    fn_table_query_t     table_query;
    fn_table_search_t    table_search;
    fn_table_search_v2_t table_search_v2; /* optional: MongrelDB 0.71.0+ BM25 search v2 */
    fn_result_count_t    result_count;
    fn_result_row_t      result_row;
    fn_row_cell_count_t  row_cell_count;
    fn_row_cell_t        row_cell;
    fn_result_free_t     result_free;
    /* Corpus chunk document-frequency (DF) hash table for BM25 IDF query weighting */
    pthread_rwlock_t     df_lock;
    bool                 df_lock_init;
    uint32_t            *df_keys;
    uint32_t            *df_vals;
    uint8_t             *df_used;
    size_t               df_cap;
    size_t               df_size;
    uint64_t             df_docs;
    /* R2: Immutable server-derived scope binding (empty for trusted repo partition) */
    char                 scope_key[65];
    bool                 is_scoped;
};

static bool recall_scope_key_valid(const char *k) {
    if (!k || !k[0]) return false;
    size_t len = 0;
    for (; k[len]; len++) {
        unsigned char c = (unsigned char)k[len];
        bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                  (c >= '0' && c <= '9') || c == '_' || c == '-';
        if (!ok || len >= 64u) return false;
    }
    return len > 0u;
}

static bool recall_ctx_matches_scope(const tripi_recall_ctx_t *ctx, const char *expected_scope_key) {
    if (!ctx) return false;
    if (ctx->is_scoped) {
        return (expected_scope_key && expected_scope_key[0] &&
                strcmp(ctx->scope_key, expected_scope_key) == 0);
    }
    return (!expected_scope_key || !expected_scope_key[0]);
}

#define LOAD_SYM(ctx, field, sym)                                      \
    do {                                                               \
        void *_p = dlsym((ctx)->dl, (sym));                            \
        if (!_p) {                                                     \
            dlclose((ctx)->dl);                                        \
            free(ctx);                                                 \
            return NULL;                                               \
        }                                                              \
        memcpy(&(ctx)->field, &_p, sizeof(_p));                        \
    } while (0)

TRIPI_RECALL_API tripi_recall_ctx_t *tripi_recall_init(const char *libmongreldb_path) {
    if (!libmongreldb_path || !libmongreldb_path[0]) return NULL;
    tripi_recall_ctx_t *ctx = (tripi_recall_ctx_t *)calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;
    bool is_self = (strcmp(libmongreldb_path, "@self") == 0);
    ctx->dl = dlopen(is_self ? NULL : libmongreldb_path, RTLD_NOW | RTLD_LOCAL);
    if (!ctx->dl) {
        free(ctx);
        return NULL;
    }
    LOAD_SYM(ctx, sparse_encode,   "mongreldb_sparse_encode_text_v1");
    LOAD_SYM(ctx, free_bytes,      "mongreldb_free_bytes");
    LOAD_SYM(ctx, table_bulk_load, "mongreldb_table_bulk_load");
    LOAD_SYM(ctx, query_begin,     "mongreldb_query_begin");
    LOAD_SYM(ctx, query_add,       "mongreldb_query_add");
    LOAD_SYM(ctx, query_set_proj,  "mongreldb_query_set_projection");
    LOAD_SYM(ctx, query_set_limit, "mongreldb_query_set_limit");
    LOAD_SYM(ctx, query_free,      "mongreldb_query_free");
    LOAD_SYM(ctx, table_query,     "mongreldb_table_query");
    LOAD_SYM(ctx, table_search,    "mongreldb_table_search");
    LOAD_SYM(ctx, result_count,    "mongreldb_result_count");
    LOAD_SYM(ctx, result_row,      "mongreldb_result_row");
    LOAD_SYM(ctx, row_cell_count,  "mongreldb_row_cell_count");
    LOAD_SYM(ctx, row_cell,        "mongreldb_row_cell");
    LOAD_SYM(ctx, result_free,     "mongreldb_result_free");
    {
        void *_p_v2 = dlsym(ctx->dl, "mongreldb_table_search_v2");
        if (_p_v2) {
            memcpy(&ctx->table_search_v2, &_p_v2, sizeof(_p_v2));
        }
    }
    if (pthread_rwlock_init(&ctx->df_lock, NULL) != 0) {
        dlclose(ctx->dl);
        free(ctx);
        return NULL;
    }
    ctx->df_lock_init = true;
    return ctx;
}

TRIPI_RECALL_API void tripi_recall_free(tripi_recall_ctx_t *ctx);

TRIPI_RECALL_API tripi_recall_ctx_t *tripi_recall_init_scoped(
    const char *libmongreldb_path,
    const char *scope_key
) {
    if (!recall_scope_key_valid(scope_key)) return NULL;
    tripi_recall_ctx_t *ctx = tripi_recall_init(libmongreldb_path);
    if (!ctx) return NULL;
    size_t klen = strlen(scope_key);
    if (klen >= sizeof(ctx->scope_key)) {
        tripi_recall_free(ctx);
        return NULL;
    }
    memcpy(ctx->scope_key, scope_key, klen + 1u);
    ctx->is_scoped = true;
    return ctx;
}

TRIPI_RECALL_API const char *tripi_recall_ctx_scope_key(const tripi_recall_ctx_t *ctx) {
    if (!ctx) return "";
    return ctx->scope_key;
}

TRIPI_RECALL_API int32_t tripi_recall_ctx_has_bm25(const tripi_recall_ctx_t *ctx) {
    return (ctx && ctx->table_search_v2 != NULL) ? 1 : 0;
}

TRIPI_RECALL_API void tripi_recall_reset_df(tripi_recall_ctx_t *ctx) {
    if (!ctx) return;
    pthread_rwlock_wrlock(&ctx->df_lock);
    if (ctx->df_used && ctx->df_cap > 0) {
        memset(ctx->df_used, 0, ctx->df_cap);
    }
    ctx->df_size = 0;
    ctx->df_docs = 0;
    pthread_rwlock_unlock(&ctx->df_lock);
}

static int df_grow_unlocked(tripi_recall_ctx_t *ctx, size_t new_cap) {
    uint32_t *nk = (uint32_t *)calloc(new_cap, sizeof(uint32_t));
    uint32_t *nv = (uint32_t *)calloc(new_cap, sizeof(uint32_t));
    uint8_t  *nu = (uint8_t *)calloc(new_cap, sizeof(uint8_t));
    if (!nk || !nv || !nu) {
        free(nk);
        free(nv);
        free(nu);
        return -1;
    }
    const size_t mask = new_cap - 1;
    for (size_t i = 0; i < ctx->df_cap; i++) {
        if (!ctx->df_used[i]) continue;
        uint32_t k = ctx->df_keys[i];
        size_t s = (size_t)(k * 2654435761u) & mask;
        while (nu[s]) s = (s + 1) & mask;
        nk[s] = k;
        nv[s] = ctx->df_vals[i];
        nu[s] = 1;
    }
    free(ctx->df_keys);
    free(ctx->df_vals);
    free(ctx->df_used);
    ctx->df_keys = nk;
    ctx->df_vals = nv;
    ctx->df_used = nu;
    ctx->df_cap = new_cap;
    return 0;
}

static void df_add_unlocked(tripi_recall_ctx_t *ctx, uint32_t key, uint32_t delta) {
    if (!ctx || delta == 0u) return;
    if (ctx->df_cap == 0) {
        if (df_grow_unlocked(ctx, 8192) != 0) return;
    } else if ((ctx->df_size + 1) * 10 >= ctx->df_cap * 7) {
        if (df_grow_unlocked(ctx, ctx->df_cap * 2) != 0) return;
    }
    const size_t mask = ctx->df_cap - 1;
    size_t s = (size_t)(key * 2654435761u) & mask;
    while (ctx->df_used[s]) {
        if (ctx->df_keys[s] == key) {
            ctx->df_vals[s] += delta;
            return;
        }
        s = (s + 1) & mask;
    }
    ctx->df_keys[s] = key;
    ctx->df_vals[s] = delta;
    ctx->df_used[s] = 1;
    ctx->df_size++;
}

static uint32_t df_lookup_unlocked(const tripi_recall_ctx_t *ctx, uint32_t term_hash) {
    if (!ctx || ctx->df_cap == 0) return 0u;
    const size_t mask = ctx->df_cap - 1;
    size_t s = (size_t)(term_hash * 2654435761u) & mask;
    while (ctx->df_used[s]) {
        if (ctx->df_keys[s] == term_hash) return ctx->df_vals[s];
        s = (s + 1) & mask;
    }
    return 0u;
}

TRIPI_RECALL_API uint32_t tripi_recall_term_df(tripi_recall_ctx_t *ctx, uint32_t term_hash) {
    if (!ctx) return 0u;
    pthread_rwlock_rdlock(&ctx->df_lock);
    uint32_t v = df_lookup_unlocked(ctx, term_hash);
    pthread_rwlock_unlock(&ctx->df_lock);
    return v;
}

TRIPI_RECALL_API uint64_t tripi_recall_doc_count(tripi_recall_ctx_t *ctx) {
    if (!ctx) return 0u;
    pthread_rwlock_rdlock(&ctx->df_lock);
    uint64_t d = ctx->df_docs;
    pthread_rwlock_unlock(&ctx->df_lock);
    return d;
}

TRIPI_RECALL_API int32_t tripi_recall_df_batch(
    tripi_recall_ctx_t *ctx,
    const uint32_t *hashes,
    size_t count,
    uint32_t *out_df,
    uint64_t *out_docs
) {
    if (!ctx) return -1;
    if (count > 0 && (!hashes || !out_df)) return -1;
    pthread_rwlock_rdlock(&ctx->df_lock);
    if (out_docs) *out_docs = ctx->df_docs;
    for (size_t i = 0; i < count; i++) {
        out_df[i] = df_lookup_unlocked(ctx, hashes[i]);
    }
    pthread_rwlock_unlock(&ctx->df_lock);
    return 0;
}

TRIPI_RECALL_API size_t tripi_recall_export_df(
    tripi_recall_ctx_t *ctx,
    uint64_t *out_docs,
    uint32_t *out_keys,
    uint32_t *out_vals,
    size_t cap
) {
    if (!ctx) return 0;
    pthread_rwlock_rdlock(&ctx->df_lock);
    if (out_docs) *out_docs = ctx->df_docs;
    size_t sz = ctx->df_size;
    if (out_keys && out_vals && cap > 0) {
        size_t w = 0;
        for (size_t i = 0; i < ctx->df_cap && w < cap; i++) {
            if (ctx->df_used[i]) {
                out_keys[w] = ctx->df_keys[i];
                out_vals[w] = ctx->df_vals[i];
                w++;
            }
        }
    }
    pthread_rwlock_unlock(&ctx->df_lock);
    return sz;
}

TRIPI_RECALL_API int32_t tripi_recall_import_df(
    tripi_recall_ctx_t *ctx,
    uint64_t docs,
    const uint32_t *keys,
    const uint32_t *vals,
    size_t count
) {
    if (!ctx) return -1;
    if (count > 0 && (!keys || !vals)) return -1;
    /* Build replacement hash table BEFORE modifying existing DF state (P2-09 atomic swap) */
    size_t new_cap = 0;
    uint32_t *nk = NULL;
    uint32_t *nv = NULL;
    uint8_t  *nu = NULL;
    size_t new_size = 0;
    if (count > 0) {
        new_cap = 8192;
        while (new_cap * 7 < (count + 1) * 10 && new_cap < (1u << 26)) new_cap <<= 1;
        nk = (uint32_t *)malloc(new_cap * sizeof(uint32_t));
        nv = (uint32_t *)malloc(new_cap * sizeof(uint32_t));
        nu = (uint8_t  *)calloc(new_cap, 1);
        if (!nk || !nv || !nu) {
            free(nk); free(nv); free(nu);
            return -8;
        }
        const size_t mask = new_cap - 1;
        for (size_t i = 0; i < count; i++) {
            if (vals[i] == 0u) continue;
            uint32_t key = keys[i];
            size_t s = (size_t)(key * 2654435761u) & mask;
            while (nu[s]) {
                if (nk[s] == key) {
                    nv[s] += vals[i];
                    goto next_imp;
                }
                s = (s + 1) & mask;
            }
            nk[s] = key;
            nv[s] = vals[i];
            nu[s] = 1;
            new_size++;
        next_imp: ;
        }
    }
    pthread_rwlock_wrlock(&ctx->df_lock);
    free(ctx->df_keys);
    free(ctx->df_vals);
    free(ctx->df_used);
    ctx->df_keys = nk;
    ctx->df_vals = nv;
    ctx->df_used = nu;
    ctx->df_cap  = new_cap;
    ctx->df_size = new_size;
    ctx->df_docs = docs;
    pthread_rwlock_unlock(&ctx->df_lock);
    return 0;
}

TRIPI_RECALL_API void tripi_recall_free(tripi_recall_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->df_lock_init) {
        pthread_rwlock_destroy(&ctx->df_lock);
        ctx->df_lock_init = false;
    }
    free(ctx->df_keys);
    free(ctx->df_vals);
    free(ctx->df_used);
    if (ctx->dl) dlclose(ctx->dl);
    free(ctx);
}

/* ── Hyphenated compound-identifier sparse hashing (exact UUID / compound key match) ── */

static inline bool is_comp_alnum(uint8_t c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_';
}

static int cmp_sp_term_asc(const void *a, const void *b) {
    const mdb_sparse_term *pa = (const mdb_sparse_term *)a;
    const mdb_sparse_term *pb = (const mdb_sparse_term *)b;
    return (pa->token < pb->token) ? -1 : (pa->token > pb->token ? 1 : 0);
}

static uint32_t fnv1a_plain_lower(const uint8_t *s, size_t len) {
    /* Bit-exact with mongreldb_sparse_encode_text_v1 (vocab_mod=0). */
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < len; i++) {
        uint8_t c = s[i];
        if (c >= 'A' && c <= 'Z') c = (uint8_t)(c + 32u);
        h = (h ^ (uint32_t)c) * 16777619u;
    }
    return h;
}

static uint32_t fnv1a_compound_hash(const uint8_t *s, size_t len) {
    /* Domain-separated 0x1F prefix prevents collisions with plain MongrelDB word hashes */
    uint32_t h = (2166136261u ^ 0x1Fu) * 16777619u;
    for (size_t i = 0; i < len; i++) {
        uint8_t c = s[i];
        if (c >= 'A' && c <= 'Z') c = (uint8_t)(c + 32u);
        h = (h ^ (uint32_t)c) * 16777619u;
    }
    return h;
}

static void subtok_add_uniq(uint32_t *uniq_h, uint32_t *uniq_tf, size_t *n_uniq, uint32_t h) {
    size_t n = *n_uniq;
    for (size_t u = 0; u < n; u++) {
        if (uniq_h[u] == h) {
            uniq_tf[u]++;
            return;
        }
    }
    if (n < 256u) {
        uniq_h[n] = h;
        uniq_tf[n] = 1u;
        *n_uniq = n + 1u;
    }
}

static inline bool is_ascii_alpha(uint8_t c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

static inline bool is_ascii_upper(uint8_t c) { return c >= 'A' && c <= 'Z'; }
static inline bool is_ascii_lower(uint8_t c) { return c >= 'a' && c <= 'z'; }
static inline bool is_ascii_digit(uint8_t c) { return c >= '0' && c <= '9'; }

static bool has_any_alpha(const uint8_t *s, size_t len) {
    for (size_t i = 0; i < len; i++) {
        if (is_ascii_alpha(s[i])) return true;
    }
    return false;
}

static void emit_camel_subtokens(
    const uint8_t *seg,
    size_t seg_len,
    uint32_t *uniq_h,
    uint32_t *uniq_tf,
    size_t *n_uniq
) {
    if (seg_len < 4) return;
    bool has_up = false, has_lo = false;
    for (size_t i = 0; i < seg_len; i++) {
        if (is_ascii_upper(seg[i])) has_up = true;
        else if (is_ascii_lower(seg[i])) has_lo = true;
    }
    if (!has_up || !has_lo) return;

    size_t starts[32], lens[32];
    size_t n_parts = 0;
    size_t ps = 0;
    for (size_t i = 1; i < seg_len; i++) {
        bool split = false;
        if (is_ascii_upper(seg[i])) {
            if (is_ascii_lower(seg[i - 1]) || is_ascii_digit(seg[i - 1])) {
                split = true;
            } else if (is_ascii_upper(seg[i - 1]) && (i + 1) < seg_len && is_ascii_lower(seg[i + 1])) {
                split = true;
            }
        }
        if (split) {
            if (n_parts < 32) {
                starts[n_parts] = ps;
                lens[n_parts] = i - ps;
                n_parts++;
            }
            ps = i;
        }
    }
    if (n_parts < 32) {
        starts[n_parts] = ps;
        lens[n_parts] = seg_len - ps;
        n_parts++;
    }
    if (n_parts < 2) return;
    for (size_t p = 0; p < n_parts; p++) {
        if (lens[p] >= 2 && lens[p] < seg_len && has_any_alpha(seg + starts[p], lens[p])) {
            subtok_add_uniq(uniq_h, uniq_tf, n_uniq, fnv1a_plain_lower(seg + starts[p], lens[p]));
        }
    }
}

/* Decompose snake_case, CamelCase, and <alpha>-<digits> (e.g. UTF-8 -> utf8) into plain
 * FNV-1a 32-bit sub-tokens so natural-language queries match code identifiers in Sparse BM25. */
static size_t extract_ident_subtokens(
    const uint8_t *text,
    size_t text_len,
    mdb_sparse_term *out_pairs,
    size_t cap
) {
    if (!text || text_len < 3 || !out_pairs || cap == 0) return 0;
    uint32_t uniq_h[256];
    uint32_t uniq_tf[256];
    size_t n_uniq = 0;
    size_t i = 0;
    while (i < text_len) {
        if (!is_comp_alnum(text[i])) {
            i++;
            continue;
        }
        size_t s = i;
        bool has_under = false;
        bool all_alpha = true;
        while (i < text_len && is_comp_alnum(text[i])) {
            if (text[i] == '_') { has_under = true; all_alpha = false; }
            else if (!is_ascii_alpha(text[i])) { all_alpha = false; }
            i++;
        }
        size_t tok_len = i - s;
        if (has_under) {
            size_t p = s;
            while (p < i) {
                while (p < i && text[p] == '_') p++;
                size_t ss = p;
                while (p < i && text[p] != '_') p++;
                size_t sl = p - ss;
                if (sl >= 2 && sl < tok_len && has_any_alpha(text + ss, sl)) {
                    subtok_add_uniq(uniq_h, uniq_tf, &n_uniq, fnv1a_plain_lower(text + ss, sl));
                    emit_camel_subtokens(text + ss, sl, uniq_h, uniq_tf, &n_uniq);
                }
            }
        } else {
            emit_camel_subtokens(text + s, tok_len, uniq_h, uniq_tf, &n_uniq);
            /* Normalize <alpha>-<digits> (e.g. UTF-8 -> utf8, FP-16 -> fp16) */
            if (all_alpha && tok_len >= 2 && tok_len <= 6 && (i + 1) < text_len && text[i] == '-' &&
                is_ascii_digit(text[i + 1])) {
                size_t ds = i + 1;
                size_t de = ds;
                while (de < text_len && is_ascii_digit(text[de])) de++;
                size_t dlen = de - ds;
                if (dlen >= 1 && dlen <= 3 && (de >= text_len || !is_comp_alnum(text[de]))) {
                    uint8_t joined[12];
                    memcpy(joined, text + s, tok_len);
                    memcpy(joined + tok_len, text + ds, dlen);
                    subtok_add_uniq(uniq_h, uniq_tf, &n_uniq, fnv1a_plain_lower(joined, tok_len + dlen));
                }
            }
        }
    }
    if (n_uniq == 0) return 0;
    size_t out_n = (n_uniq < cap) ? n_uniq : cap;
    for (size_t k = 0; k < out_n; k++) {
        float tf = (float)uniq_tf[k];
        out_pairs[k].token = uniq_h[k];
        out_pairs[k].weight = (tf / (tf + 1.2f)) * 0.55f;
    }
    qsort(out_pairs, out_n, sizeof(mdb_sparse_term), cmp_sp_term_asc);
    return out_n;
}

/* Scan UTF-8 text for intact hyphenated identifiers/UUIDs (e.g. jade-island, UUIDv4, max-batch-size).
 * Emits sorted deduplicated (token_hash, saturated_tf_weight) pairs into out_pairs[0..cap-1]. */
static size_t extract_compound_pairs(
    const uint8_t *text,
    size_t text_len,
    mdb_sparse_term *out_pairs,
    size_t cap
) {
    if (!text || text_len < 3 || !out_pairs || cap == 0) return 0;
    /* P2-08: Deduplicate in-place while scanning so repeated compounds never suppress later rare IDs */
    uint32_t uniq_h[256];
    uint32_t uniq_tf[256];
    size_t n_uniq = 0;
    size_t i = 0;
    while (i < text_len) {
        if (!is_comp_alnum(text[i])) {
            i++;
            continue;
        }
        size_t s = i;
        bool has_hyphen = false;
        bool has_alpha = false;
        bool bad_hyphen = false;
        while (i < text_len) {
            uint8_t c = text[i];
            if (is_comp_alnum(c)) {
                if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) has_alpha = true;
                i++;
            } else if (c == '-') {
                if (i == s || text[i - 1] == '-' || (i + 1) >= text_len || !is_comp_alnum(text[i + 1])) {
                    bad_hyphen = true;
                    break;
                }
                has_hyphen = true;
                i++;
            } else {
                break;
            }
        }
        size_t tok_len = i - s;
        if (has_hyphen && has_alpha && !bad_hyphen && tok_len >= 3 && tok_len <= 96) {
            uint32_t h = fnv1a_compound_hash(text + s, tok_len);
            bool found = false;
            for (size_t u = 0; u < n_uniq; u++) {
                if (uniq_h[u] == h) {
                    uniq_tf[u]++;
                    found = true;
                    break;
                }
            }
            if (!found && n_uniq < 256) {
                uniq_h[n_uniq] = h;
                uniq_tf[n_uniq] = 1u;
                n_uniq++;
            }
        }
        if (bad_hyphen && i < text_len) i++;
    }
    if (n_uniq == 0) return 0;
    size_t out_n = (n_uniq < cap) ? n_uniq : cap;
    for (size_t k = 0; k < out_n; k++) {
        float tf = (float)uniq_tf[k];
        out_pairs[k].token = uniq_h[k];
        out_pairs[k].weight = (tf / (tf + 1.2f)) * 1.6f;
    }
    qsort(out_pairs, out_n, sizeof(mdb_sparse_term), cmp_sp_term_asc);
    return out_n;
}

static bool augment_sparse_blob_with_compounds(
    const uint8_t *text,
    size_t text_len,
    const uint8_t *base_sp,
    size_t base_len,
    uint8_t **out_buf,
    size_t *out_len
) {
    mdb_sparse_term comp[128];
    mdb_sparse_term sub[256];
    size_t n_comp = extract_compound_pairs(text, text_len, comp, 128);
    size_t n_sub  = extract_ident_subtokens(text, text_len, sub, 256);
    if (n_comp == 0 && n_sub == 0) return false;

    size_t n_base = 0;
    if (base_sp && base_len >= 8) {
        uint64_t c64 = 0;
        memcpy(&c64, base_sp, 8);
        if ((size_t)c64 <= (base_len - 8) / 8) n_base = (size_t)c64;
    }
    size_t total = n_base + n_comp + n_sub;
    mdb_sparse_term *merged = (mdb_sparse_term *)malloc(total * sizeof(mdb_sparse_term));
    if (!merged) return false;
    for (size_t k = 0; k < n_base; k++) {
        memcpy(&merged[k].token,  base_sp + 8 + k * 8,     4);
        memcpy(&merged[k].weight, base_sp + 8 + k * 8 + 4, 4);
    }
    for (size_t k = 0; k < n_comp; k++) {
        merged[n_base + k] = comp[k];
    }
    for (size_t k = 0; k < n_sub; k++) {
        merged[n_base + n_comp + k] = sub[k];
    }
    qsort(merged, total, sizeof(mdb_sparse_term), cmp_sp_term_asc);
    size_t uniq = 0;
    for (size_t k = 0; k < total; k++) {
        if (uniq > 0 && merged[uniq - 1].token == merged[k].token) {
            if (merged[k].weight > merged[uniq - 1].weight) {
                merged[uniq - 1].weight = merged[k].weight;
            }
        } else {
            merged[uniq++] = merged[k];
        }
    }
    size_t blen = 8 + uniq * 8;
    uint8_t *buf = (uint8_t *)malloc(blen);
    if (!buf) {
        free(merged);
        return false;
    }
    uint64_t u64 = (uint64_t)uniq;
    memcpy(buf, &u64, 8);
    for (size_t k = 0; k < uniq; k++) {
        memcpy(buf + 8 + k * 8,     &merged[k].token,  4);
        memcpy(buf + 8 + k * 8 + 4, &merged[k].weight, 4);
    }
    free(merged);
    *out_buf = buf;
    *out_len = blen;
    return true;
}

/* ── Parallel sparse-encode worker (explicitly pinned to Cortex-A520 recall cores) ── */

typedef struct {
    const tripi_recall_ctx_t *ctx;
    size_t start;
    size_t end;
    int64_t start_cid;
    size_t ncols;
    size_t embed_dim;
    int    write_bm25_col;
    const int64_t  *pos_start;
    const int64_t  *pos_end;
    const uint8_t  *text_buf;
    const uint64_t *text_offs;
    const uint64_t *text_lens;
    const uint32_t *tok_buf;
    const uint64_t *tok_offs;
    const uint64_t *tok_lens;
    const float    *embs;
    mdb_cell       *cells;
    mdb_cell_slice *row_slices;
    uint8_t       **sp_ptrs;
    size_t         *sp_lens;
    uint8_t        *sp_owned;
    int32_t         rc;
} encode_job_t;

static const uint8_t k_empty_sparse_sentinel[16] = {
    1, 0, 0, 0, 0, 0, 0, 0, /* count = 1 (u64 LE) */
    0, 0, 0, 0,             /* token_id = 0 (u32 LE) */
    0xbd, 0x37, 0x86, 0x35  /* weight = 1e-6f (IEEE-754 LE) */
};

static void encode_worker_run(encode_job_t *j) {
    const size_t ncols = j->ncols;
    const size_t edim  = j->embed_dim;
    fn_sparse_encode_t enc = j->ctx->sparse_encode;

    for (size_t i = j->start; i < j->end; i++) {
        const uint8_t *tptr = j->text_buf ? (j->text_buf + j->text_offs[i]) : NULL;
        const size_t   tlen = (size_t)j->text_lens[i];
        uint8_t *sp_ptr = NULL;
        size_t   sp_len = 0;
        int32_t rc = enc(tptr, tlen, 0u, &sp_ptr, &sp_len);
        if (rc != MDB_OK) {
            j->rc = rc;
            return;
        }
        uint8_t *aug_ptr = NULL;
        size_t   aug_len = 0;
        if (augment_sparse_blob_with_compounds(tptr, tlen, sp_ptr, sp_len, &aug_ptr, &aug_len)) {
            if (sp_ptr) j->ctx->free_bytes(sp_ptr, sp_len);
            sp_ptr = aug_ptr;
            sp_len = aug_len;
            j->sp_owned[i] = 1;
        } else {
            j->sp_owned[i] = 0;
        }
        j->sp_ptrs[i] = sp_ptr;
        j->sp_lens[i] = sp_len;

        const uint8_t *sp_cell_ptr = sp_ptr;
        size_t         sp_cell_len = sp_len;
        if (sp_len <= 8) {
            /* MongrelDB sparse-indexed columns require at least one finite term;
             * whitespace/punctuation-only chunks emit a negligible sentinel term. */
            sp_cell_ptr = k_empty_sparse_sentinel;
            sp_cell_len = sizeof(k_empty_sparse_sentinel);
        }

        mdb_cell *c = j->cells + i * ncols;

        c[0].column_id   = 1;
        c[0].value.tag   = MDB_VALUE_INT64;
        c[0].value.v.i64 = j->start_cid + (int64_t)i;

        c[1].column_id   = 2;
        c[1].value.tag   = MDB_VALUE_INT64;
        c[1].value.v.i64 = j->pos_start[i];

        c[2].column_id   = 3;
        c[2].value.tag   = MDB_VALUE_INT64;
        c[2].value.v.i64 = j->pos_end[i];

        c[3].column_id          = 4;
        c[3].value.tag          = MDB_VALUE_BYTES;
        c[3].value.v.bytes.data = tptr;
        c[3].value.v.bytes.len  = tlen;

        const uint8_t *kptr = NULL;
        size_t klen = 0;
        if (j->tok_buf && j->tok_offs && j->tok_lens) {
            klen = (size_t)j->tok_lens[i] * sizeof(uint32_t);
            if (klen > 0) {
                kptr = (const uint8_t *)(j->tok_buf + j->tok_offs[i]);
            }
        }
        c[4].column_id          = 5;
        c[4].value.tag          = MDB_VALUE_BYTES;
        c[4].value.v.bytes.data = kptr;
        c[4].value.v.bytes.len  = klen;

        c[5].column_id          = 6;
        c[5].value.tag          = MDB_VALUE_BYTES;
        c[5].value.v.bytes.data = sp_cell_ptr;
        c[5].value.v.bytes.len  = sp_cell_len;

        size_t col_idx = 6;
        if (edim > 0 && j->embs) {
            c[col_idx].column_id              = 7;
            c[col_idx].value.tag              = MDB_VALUE_EMBEDDING;
            c[col_idx].value.v.embedding.data = j->embs + i * edim;
            c[col_idx].value.v.embedding.len  = edim;
            col_idx++;
        }
        if (j->write_bm25_col) {
            c[col_idx].column_id          = 8;
            c[col_idx].value.tag          = MDB_VALUE_BYTES;
            c[col_idx].value.v.bytes.data = tptr;
            c[col_idx].value.v.bytes.len  = tlen;
            col_idx++;
        }

        j->row_slices[i].data = c;
        j->row_slices[i].len  = col_idx;
    }
    j->rc = MDB_OK;
}

static void *encode_worker_thread(void *arg) {
    tripi_pin_recall_a520();
    encode_worker_run((encode_job_t *)arg);
    return NULL;
}

static int32_t bulk_load_flat_impl(
    tripi_recall_ctx_t *ctx,
    mongreldb_table_t *tbl,
    int64_t start_cid,
    size_t n_rows,
    const int64_t  *pos_start,
    const int64_t  *pos_end,
    const uint8_t  *text_buf,
    size_t          text_buf_len,
    const uint64_t *text_offs,
    const uint64_t *text_lens,
    const uint32_t *tok_buf,
    size_t          tok_buf_elems,
    const uint64_t *tok_offs,
    const uint64_t *tok_lens,
    const float    *embs,
    size_t          emb_buf_elems,
    size_t          embed_dim,
    int             n_threads,
    int             write_bm25_col
) {
    if (!ctx || !tbl) return -1;
    if (n_rows == 0) return MDB_OK;
    if (!pos_start || !pos_end || !text_offs || !text_lens) return -1;

    /* Validate all caller buffer bounds and arithmetic up front (overflow-safe). */
    if (n_rows > 0 && start_cid > INT64_MAX - (int64_t)(n_rows - 1)) {
        return -1;
    }
    for (size_t i = 0; i < n_rows; i++) {
        uint64_t tl = text_lens[i];
        uint64_t to = text_offs[i];
        if (tl > (uint64_t)text_buf_len || to > (uint64_t)text_buf_len - tl) {
            return -1;
        }
        if (tl > 0 && !text_buf) return -1;
    }
    if (tok_offs && tok_lens) {
        for (size_t i = 0; i < n_rows; i++) {
            uint64_t kl = tok_lens[i];
            uint64_t ko = tok_offs[i];
            if (kl > (uint64_t)tok_buf_elems || ko > (uint64_t)tok_buf_elems - kl) {
                return -1;
            }
            if (kl > (uint64_t)(SIZE_MAX / sizeof(uint32_t))) {
                return -1;
            }
            if (kl > 0 && !tok_buf) return -1;
        }
    } else if (tok_offs || tok_lens) {
        return -1;
    }
    if (embs != NULL || embed_dim > 0) {
        if (!embs || embed_dim == 0 || n_rows > emb_buf_elems / embed_dim) {
            return -1;
        }
    }

    const int bm25_col = write_bm25_col ? 1 : 0;
    const size_t ncols = ((embed_dim > 0 && embs != NULL) ? 7u : 6u) + (size_t)bm25_col;
    if (n_rows > SIZE_MAX / ncols) {
        return -1;
    }

    mdb_cell       *cells      = (mdb_cell *)calloc(n_rows * ncols, sizeof(mdb_cell));
    mdb_cell_slice *row_slices = (mdb_cell_slice *)calloc(n_rows, sizeof(mdb_cell_slice));
    uint8_t       **sp_ptrs    = (uint8_t **)calloc(n_rows, sizeof(uint8_t *));
    size_t         *sp_lens    = (size_t *)calloc(n_rows, sizeof(size_t));
    uint8_t        *sp_owned   = (uint8_t *)calloc(n_rows, sizeof(uint8_t));

    if (!cells || !row_slices || !sp_ptrs || !sp_lens || !sp_owned) {
        free(cells);
        free(row_slices);
        free(sp_ptrs);
        free(sp_lens);
        free(sp_owned);
        return -8;
    }

    int nt = n_threads;
    if (nt < 1) nt = 1;
    if (nt > 3) nt = 3; /* strictly bounded to the 3 Cortex-A520 cores */
    if (n_rows < 256) nt = 1;

    int32_t rc = MDB_OK;
    bool worker_join_failed = false;
    encode_job_t *heap_jobs = NULL;
    if (nt == 1) {
        encode_job_t job = {
            .ctx = ctx, .start = 0, .end = n_rows, .start_cid = start_cid,
            .ncols = ncols, .embed_dim = (embs ? embed_dim : 0), .write_bm25_col = bm25_col,
            .pos_start = pos_start, .pos_end = pos_end,
            .text_buf = text_buf, .text_offs = text_offs, .text_lens = text_lens,
            .tok_buf = tok_buf, .tok_offs = tok_offs, .tok_lens = tok_lens,
            .embs = embs, .cells = cells, .row_slices = row_slices,
            .sp_ptrs = sp_ptrs, .sp_lens = sp_lens, .sp_owned = sp_owned, .rc = MDB_OK,
        };
        encode_worker_run(&job);
        rc = job.rc;
    } else {
        heap_jobs = (encode_job_t *)calloc(3, sizeof(encode_job_t));
        if (!heap_jobs) {
            free(cells);
            free(row_slices);
            free(sp_ptrs);
            free(sp_lens);
            free(sp_owned);
            return -8;
        }
        pthread_t th[3];
        bool spawned[3] = { false, false, false };
        size_t chunk = (n_rows + (size_t)nt - 1) / (size_t)nt;
        int n_jobs = 0;
        for (int t = 0; t < nt; t++) {
            size_t s = (size_t)t * chunk;
            size_t e = s + chunk;
            if (s >= n_rows) break;
            if (e > n_rows) e = n_rows;
            heap_jobs[t] = (encode_job_t){
                .ctx = ctx, .start = s, .end = e, .start_cid = start_cid,
                .ncols = ncols, .embed_dim = (embs ? embed_dim : 0), .write_bm25_col = bm25_col,
                .pos_start = pos_start, .pos_end = pos_end,
                .text_buf = text_buf, .text_offs = text_offs, .text_lens = text_lens,
                .tok_buf = tok_buf, .tok_offs = tok_offs, .tok_lens = tok_lens,
                .embs = embs, .cells = cells, .row_slices = row_slices,
                .sp_ptrs = sp_ptrs, .sp_lens = sp_lens, .sp_owned = sp_owned, .rc = MDB_OK,
            };
            n_jobs = t + 1;
            if (t > 0) {
                if (pthread_create(&th[t], NULL, encode_worker_thread, &heap_jobs[t]) == 0) {
                    spawned[t] = true;
                } else {
                    encode_worker_run(&heap_jobs[t]);
                }
            }
        }
        if (n_jobs > 0) {
            encode_worker_run(&heap_jobs[0]);
        }
        for (int t = 1; t < n_jobs; t++) {
            if (spawned[t]) {
                int jrc = pthread_join(th[t], NULL);
                if (jrc != 0) {
                    /* Fail safely without terminating the process or causing UAF on buffers an unjoined worker could still touch. */
                    worker_join_failed = true;
                    rc = -1;
                }
            }
        }
        if (!worker_join_failed) {
            for (int t = 0; t < n_jobs; t++) {
                if (heap_jobs[t].rc != MDB_OK && rc == MDB_OK) rc = heap_jobs[t].rc;
            }
        }
    }

    if (worker_join_failed) {
        return -1;
    }
    free(heap_jobs);

    if (rc == MDB_OK) {
        mdb_row_input_array batch_in = { .data = row_slices, .len = n_rows };
        rc = ctx->table_bulk_load(tbl, &batch_in);
    }

    if (rc == MDB_OK) {
        pthread_rwlock_wrlock(&ctx->df_lock);
        for (size_t i = 0; i < n_rows; i++) {
            ctx->df_docs++;
            const uint8_t *sp = sp_ptrs[i];
            const size_t   sl = sp_lens[i];
            if (!sp || sl <= 8) continue;
            uint64_t cnt64 = 0;
            memcpy(&cnt64, sp, 8);
            size_t nt_sp = (size_t)cnt64;
            if (nt_sp > (sl - 8) / 8) nt_sp = (sl - 8) / 8;
            for (size_t j = 0; j < nt_sp; j++) {
                uint32_t tok_h = 0;
                memcpy(&tok_h, sp + 8 + j * 8, 4);
                df_add_unlocked(ctx, tok_h, 1u);
            }
        }
        pthread_rwlock_unlock(&ctx->df_lock);
    }

    for (size_t i = 0; i < n_rows; i++) {
        if (sp_ptrs[i]) {
            if (sp_owned[i]) {
                free(sp_ptrs[i]);
            } else {
                ctx->free_bytes(sp_ptrs[i], sp_lens[i]);
            }
        }
    }
    free(cells);
    free(row_slices);
    free(sp_ptrs);
    free(sp_lens);
    free(sp_owned);
    return rc;
}

TRIPI_RECALL_API int32_t tripi_recall_bulk_load_flat_v2(
    tripi_recall_ctx_t *ctx,
    mongreldb_table_t *tbl,
    int64_t start_cid,
    size_t n_rows,
    const int64_t  *pos_start,
    const int64_t  *pos_end,
    const uint8_t  *text_buf,
    size_t          text_buf_len,
    const uint64_t *text_offs,
    const uint64_t *text_lens,
    const uint32_t *tok_buf,
    size_t          tok_buf_elems,
    const uint64_t *tok_offs,
    const uint64_t *tok_lens,
    const float    *embs,
    size_t          emb_buf_elems,
    size_t          embed_dim,
    int             n_threads,
    int             write_bm25_col
) {
    return bulk_load_flat_impl(
        ctx, tbl, start_cid, n_rows,
        pos_start, pos_end,
        text_buf, text_buf_len, text_offs, text_lens,
        tok_buf, tok_buf_elems, tok_offs, tok_lens,
        embs, emb_buf_elems, embed_dim, n_threads, write_bm25_col
    );
}

TRIPI_RECALL_API int32_t tripi_recall_bulk_load_flat(
    tripi_recall_ctx_t *ctx,
    mongreldb_table_t *tbl,
    int64_t start_cid,
    size_t n_rows,
    const int64_t  *pos_start,
    const int64_t  *pos_end,
    const uint8_t  *text_buf,
    size_t          text_buf_len,
    const uint64_t *text_offs,
    const uint64_t *text_lens,
    const uint32_t *tok_buf,
    size_t          tok_buf_elems,
    const uint64_t *tok_offs,
    const uint64_t *tok_lens,
    const float    *embs,
    size_t          emb_buf_elems,
    size_t          embed_dim,
    int             n_threads
) {
    return bulk_load_flat_impl(
        ctx, tbl, start_cid, n_rows,
        pos_start, pos_end,
        text_buf, text_buf_len, text_offs, text_lens,
        tok_buf, tok_buf_elems, tok_offs, tok_lens,
        embs, emb_buf_elems, embed_dim, n_threads, 0
    );
}

/* ── Flat C Query Result + One-Shot Query Path ── */

TRIPI_RECALL_API void tripi_recall_result_free(tripi_recall_result_t *r) {
    if (!r) return;
    free(r->chunk_ids);
    free(r->pos_starts);
    free(r->pos_ends);
    free(r->text_buf);
    free(r->text_offs);
    free(r->text_lens);
    free(r->tok_buf);
    free(r->tok_offs);
    free(r->tok_lens);
    free(r);
}

static tripi_recall_result_t *decode_mdb_result(
    const tripi_recall_ctx_t *ctx,
    mongreldb_result_t *rptr,
    int64_t filter_max_pos,
    size_t max_keep,
    size_t *out_raw_count
) {
    if (!rptr) {
        if (out_raw_count) *out_raw_count = 0;
        return NULL;
    }
    const size_t raw_cnt = ctx->result_count(rptr);
    if (out_raw_count) *out_raw_count = raw_cnt;

    tripi_recall_result_t *out = (tripi_recall_result_t *)calloc(1, sizeof(*out));
    if (!out) return NULL;
    if (raw_cnt == 0 || max_keep == 0) return out;

    const size_t cap = raw_cnt < max_keep ? raw_cnt : max_keep;
    out->chunk_ids  = (int64_t  *)calloc(cap, sizeof(int64_t));
    out->pos_starts = (int64_t  *)calloc(cap, sizeof(int64_t));
    out->pos_ends   = (int64_t  *)calloc(cap, sizeof(int64_t));
    out->text_offs  = (uint64_t *)calloc(cap, sizeof(uint64_t));
    out->text_lens  = (uint64_t *)calloc(cap, sizeof(uint64_t));
    out->tok_offs   = (uint64_t *)calloc(cap, sizeof(uint64_t));
    out->tok_lens   = (uint64_t *)calloc(cap, sizeof(uint64_t));
    const uint8_t **tptrs = (const uint8_t **)calloc(cap, sizeof(uint8_t *));
    const uint8_t **kptrs = (const uint8_t **)calloc(cap, sizeof(uint8_t *));

    if (!out->chunk_ids || !out->pos_starts || !out->pos_ends ||
        !out->text_offs || !out->text_lens || !out->tok_offs ||
        !out->tok_lens || !tptrs || !kptrs) {
        free(tptrs);
        free(kptrs);
        tripi_recall_result_free(out);
        return NULL;
    }

    size_t kept = 0;
    size_t tot_txt = 0;
    size_t tot_tok = 0;

    mdb_row row;
    mdb_cell cell;
    for (size_t i = 0; i < raw_cnt && kept < cap; i++) {
        if (ctx->result_row(rptr, i, &row) != MDB_OK) {
            free(tptrs);
            free(kptrs);
            tripi_recall_result_free(out);
            return NULL;
        }
        const size_t nc = ctx->row_cell_count(&row);
        int64_t cid = 0, ps = 0, pe = 0;
        const uint8_t *tp = NULL, *kp = NULL;
        size_t tl = 0, kl = 0;
        for (size_t j = 0; j < nc; j++) {
            if (ctx->row_cell(&row, j, &cell) != MDB_OK) {
                free(tptrs);
                free(kptrs);
                tripi_recall_result_free(out);
                return NULL;
            }
            if (cell.column_id == 1 && cell.value.tag == MDB_VALUE_INT64) {
                cid = cell.value.v.i64;
            } else if (cell.column_id == 2 && cell.value.tag == MDB_VALUE_INT64) {
                ps = cell.value.v.i64;
            } else if (cell.column_id == 3 && cell.value.tag == MDB_VALUE_INT64) {
                pe = cell.value.v.i64;
            } else if (cell.column_id == 4 && cell.value.tag == MDB_VALUE_BYTES) {
                tp = cell.value.v.bytes.data;
                tl = cell.value.v.bytes.len;
            } else if (cell.column_id == 5 && cell.value.tag == MDB_VALUE_BYTES) {
                kp = cell.value.v.bytes.data;
                kl = cell.value.v.bytes.len;
            }
        }
        if (filter_max_pos >= 0 && ps >= filter_max_pos) {
            continue;
        }
        size_t kl_elems = kl / sizeof(uint32_t);
        if (tl > SIZE_MAX - tot_txt || kl_elems > SIZE_MAX - tot_tok ||
            (tot_tok + kl_elems) > SIZE_MAX / sizeof(uint32_t)) {
            free(tptrs);
            free(kptrs);
            tripi_recall_result_free(out);
            return NULL;
        }
        out->chunk_ids[kept]  = cid;
        out->pos_starts[kept] = ps;
        out->pos_ends[kept]   = pe;
        tptrs[kept]           = tp;
        out->text_offs[kept]  = (uint64_t)tot_txt;
        out->text_lens[kept]  = (uint64_t)tl;
        kptrs[kept]           = kp;
        out->tok_offs[kept]   = (uint64_t)tot_tok;
        out->tok_lens[kept]   = (uint64_t)kl_elems;
        tot_txt += tl;
        tot_tok += kl_elems;
        kept++;
    }

    out->count = kept;
    out->text_total_bytes = tot_txt;
    out->tok_total_elems  = tot_tok;

    if (tot_txt > 0) {
        out->text_buf = (uint8_t *)malloc(tot_txt);
        if (!out->text_buf) {
            free(tptrs);
            free(kptrs);
            tripi_recall_result_free(out);
            return NULL;
        }
        for (size_t i = 0; i < kept; i++) {
            if (out->text_lens[i] > 0 && tptrs[i]) {
                memcpy(out->text_buf + out->text_offs[i], tptrs[i], (size_t)out->text_lens[i]);
            }
        }
    }
    if (tot_tok > 0) {
        out->tok_buf = (uint32_t *)malloc(tot_tok * sizeof(uint32_t));
        if (!out->tok_buf) {
            free(tptrs);
            free(kptrs);
            tripi_recall_result_free(out);
            return NULL;
        }
        for (size_t i = 0; i < kept; i++) {
            if (out->tok_lens[i] > 0 && kptrs[i]) {
                memcpy(out->tok_buf + out->tok_offs[i], kptrs[i], (size_t)out->tok_lens[i] * sizeof(uint32_t));
            }
        }
    }

    free(tptrs);
    free(kptrs);
    return out;
}

/* Sorted FNV-1a 32-bit hashes of common English query stopwords
 * (bit-exact with mongreldb_sparse_encode_text_v1 / vocab_mod=0).
 * Applied on query-only sparse terms to prevent stopword noise ("the", "of",
 * "before") from polluting Hybrid RRF or scanning high-DF posting lists. */
static const uint32_t k_query_stopword_hashes[] = {
    0x00f0e6aau, 0x01c3ac8du, 0x056c1458u, 0x08d2ece2u, 0x0c4afe69u, 0x0f29c2a6u,
    0x10106d8du, 0x13254bc4u, 0x147aa128u, 0x16e2c1f2u, 0x18f40e39u, 0x1b6e7dc9u,
    0x20dc1db0u, 0x213b65cbu, 0x23b19318u, 0x2622055eu, 0x29b19c8au, 0x2af42a8fu,
    0x2c29f04du, 0x2d9cbce8u, 0x2db6483eu, 0x2f91a723u, 0x31f6520fu, 0x382ba080u,
    0x3845ff3eu, 0x39386e06u, 0x3db9b915u, 0x3ff21de3u, 0x4024f153u, 0x406f344du,
    0x4124f2e6u, 0x41387a9eu, 0x42454824u, 0x42521417u, 0x43430b20u, 0x46430fd9u,
    0x47388410u, 0x4c2dfe93u, 0x4e388f15u, 0x50b8d09cu, 0x542bcc94u, 0x57251588u,
    0x5c3ae3b6u, 0x5c47afa9u, 0x5d342984u, 0x5e25208du, 0x60d56f8cu, 0x61342fd0u,
    0x621cd814u, 0x62366ffau, 0x69343c68u, 0x6a430b08u, 0x7ac4d962u, 0x7bb48a88u,
    0x7f778519u, 0x805f81c6u, 0x80f867d9u, 0x856e942fu, 0x89193acdu, 0x8b63d679u,
    0x8f259e5fu, 0x9188b0c4u, 0x9253c0f2u, 0x95cd8075u, 0x9d9e89f7u, 0x9e10ce11u,
    0xa4213c0au, 0xa4ee076fu, 0xa65b72c3u, 0xa91a3339u, 0xab1a365fu, 0xab3a8a0au,
    0xacf38390u, 0xb323923eu, 0xb40eb21cu, 0xb8ebd55du, 0xc508c328u, 0xc5c23c2au,
    0xc67ef52du, 0xc7eb512cu, 0xc87d8df5u, 0xcb18332cu, 0xcbfd3c67u, 0xcec76752u,
    0xd12fe57cu, 0xd4ee4008u, 0xd599e703u, 0xd6a2e186u, 0xd762953eu, 0xd822d4ffu,
    0xda2bd281u, 0xe1978fa2u, 0xe2befe92u, 0xe40c292cu, 0xe422e7e3u, 0xe5185c1au,
    0xe522e976u, 0xe85541e0u, 0xe92df9e1u, 0xea81eea2u, 0xed354321u, 0xedbf0fe3u,
    0xf0743965u, 0xf3611c71u, 0xf4b48d8cu, 0xf5ce03fbu, 0xf8aa942au, 0xfb532132u,
    0xfd8fc87au, 0xfdd2b0cbu,
};

static bool is_query_stopword_hash(uint32_t h) {
    size_t lo = 0;
    size_t hi = sizeof(k_query_stopword_hashes) / sizeof(k_query_stopword_hashes[0]);
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        uint32_t v = k_query_stopword_hashes[mid];
        if (v == h) return true;
        if (v < h) lo = mid + 1;
        else hi = mid;
    }
    return false;
}

static tripi_recall_result_t *run_search_once(
    const tripi_recall_ctx_t *ctx,
    mongreldb_table_t *tbl,
    const mdb_retriever *retrievers,
    size_t n_retrievers,
    uint32_t rrf_k,
    const mdb_rerank *rerank,
    int64_t must_max_pos,
    int64_t filter_max_pos,
    size_t req_limit,
    size_t max_keep,
    size_t *out_raw_count
) {
    static const uint16_t proj[5] = { 1, 2, 3, 4, 5 };
    mdb_condition mc;
    memset(&mc, 0, sizeof(mc));
    mdb_condition_array must = { .data = NULL, .len = 0 };
    if (must_max_pos >= 0) {
        mc.kind = MDB_COND_RANGE_INT;
        mc.column_id = 2;
        mc.int64_lo = 0;
        mc.int64_hi = must_max_pos;
        mc.lo_inclusive = 1;
        mc.hi_inclusive = 0;
        must.data = &mc;
        must.len = 1;
    }

    mdb_search_request req;
    memset(&req, 0, sizeof(req));
    req.must = must;
    req.retrievers.data = retrievers;
    req.retrievers.len  = n_retrievers;
    req.fusion.kind = MDB_FUSION_RECIPROCAL_RANK;
    req.fusion.reciprocal_rank_constant = (rrf_k > 0u) ? rrf_k : 60u;
    req.rerank = rerank;
    req.limit = req_limit;
    req.projection.data = proj;
    req.projection.len  = 5;

    mongreldb_result_t *rptr = ctx->table_search(tbl, &req);
    if (!rptr) return NULL;
    tripi_recall_result_t *out = decode_mdb_result(ctx, rptr, filter_max_pos, max_keep, out_raw_count);
    ctx->result_free(rptr);
    return out;
}

static tripi_recall_result_t *run_search_once_v2(
    const tripi_recall_ctx_t *ctx,
    mongreldb_table_t *tbl,
    const mdb_retriever_v2 *retrievers,
    size_t n_retrievers,
    uint32_t rrf_k,
    const mdb_rerank *rerank,
    int64_t must_max_pos,
    int64_t filter_max_pos,
    size_t req_limit,
    size_t max_keep,
    size_t *out_raw_count
) {
    if (!ctx->table_search_v2) return NULL;
    static const uint16_t proj[5] = { 1, 2, 3, 4, 5 };
    mdb_condition mc;
    memset(&mc, 0, sizeof(mc));
    mdb_condition_array must = { .data = NULL, .len = 0 };
    if (must_max_pos >= 0) {
        mc.kind = MDB_COND_RANGE_INT;
        mc.column_id = 2;
        mc.int64_lo = 0;
        mc.int64_hi = must_max_pos;
        mc.lo_inclusive = 1;
        mc.hi_inclusive = 0;
        must.data = &mc;
        must.len = 1;
    }

    mdb_search_request_v2 req;
    memset(&req, 0, sizeof(req));
    req.struct_size = sizeof(req);
    req.version = 2u;
    req.must = must;
    req.retrievers.data = retrievers;
    req.retrievers.len  = n_retrievers;
    req.fusion.kind = MDB_FUSION_RECIPROCAL_RANK;
    req.fusion.reciprocal_rank_constant = (rrf_k > 0u) ? rrf_k : 60u;
    req.rerank = rerank;
    req.limit = req_limit;
    req.projection.data = proj;
    req.projection.len  = 5;

    mongreldb_result_t *rptr = ctx->table_search_v2(tbl, &req);
    if (!rptr) return NULL;
    tripi_recall_result_t *out = decode_mdb_result(ctx, rptr, filter_max_pos, max_keep, out_raw_count);
    ctx->result_free(rptr);
    return out;
}

/* Produce a valid, NUL-terminated UTF-8 copy for MongrelDB 0.71.0 BM25 queries
 * (replacing embedded NULs and invalid UTF-8 bytes with ASCII space). */
static char *sanitize_utf8_for_bm25(const uint8_t *src, size_t len) {
    if (!src || len == 0u) return NULL;
    char *out = (char *)malloc(len + 1u);
    if (!out) return NULL;
    size_t i = 0u;
    while (i < len) {
        uint8_t b0 = src[i];
        if (b0 == 0u) {
            out[i++] = ' ';
        } else if (b0 < 0x80u) {
            out[i++] = (char)b0;
        } else if ((b0 & 0xE0u) == 0xC0u && i + 1u < len &&
                   b0 >= 0xC2u && (src[i + 1u] & 0xC0u) == 0x80u) {
            out[i]     = (char)b0;
            out[i + 1] = (char)src[i + 1u];
            i += 2u;
        } else if ((b0 & 0xF0u) == 0xE0u && i + 2u < len &&
                   (src[i + 1u] & 0xC0u) == 0x80u && (src[i + 2u] & 0xC0u) == 0x80u &&
                   !(b0 == 0xE0u && src[i + 1u] < 0xA0u) &&
                   !(b0 == 0xEDu && src[i + 1u] >= 0xA0u)) {
            out[i]     = (char)b0;
            out[i + 1] = (char)src[i + 1u];
            out[i + 2] = (char)src[i + 2u];
            i += 3u;
        } else if ((b0 & 0xF8u) == 0xF0u && i + 3u < len &&
                   b0 <= 0xF4u &&
                   (src[i + 1u] & 0xC0u) == 0x80u &&
                   (src[i + 2u] & 0xC0u) == 0x80u &&
                   (src[i + 3u] & 0xC0u) == 0x80u &&
                   !(b0 == 0xF0u && src[i + 1u] < 0x90u) &&
                   !(b0 == 0xF4u && src[i + 1u] >= 0x90u)) {
            out[i]     = (char)b0;
            out[i + 1] = (char)src[i + 1u];
            out[i + 2] = (char)src[i + 2u];
            out[i + 3] = (char)src[i + 3u];
            i += 4u;
        } else {
            out[i++] = ' ';
        }
    }
    out[len] = '\0';
    return out;
}

/*
 * mode: 0 = sparse (+ optional BM25 RRF when bm25_weight > 0),
 *       1 = fm (with optional fallback to mode 0 if allow_fm_fallback != 0),
 *       2 = ann,
 *       3 = hybrid (sparse + ann + optional BM25 RRF when bm25_weight > 0),
 *       4 = bm25 (pure in-engine MongrelDB 0.71.0 BM25)
 * max_pos: < 0 disables max_pos filtering.
 */
static tripi_recall_result_t *query_flat_impl(
    tripi_recall_ctx_t *ctx,
    mongreldb_table_t *tbl,
    int mode,
    int allow_fm_fallback,
    const uint8_t *query_text,
    size_t query_text_len,
    const uint8_t *fm_pat,
    size_t fm_pat_len,
    const float *query_emb,
    size_t embed_dim,
    size_t top_k,
    int64_t max_pos,
    double sparse_weight,
    double ann_weight,
    double bm25_weight,
    uint32_t rrf_k,
    int filter_stopwords,
    int ann_rerank
) {
    if (!ctx || !tbl || top_k == 0 || top_k > 65536) return NULL;
    if (!isfinite(bm25_weight) || bm25_weight < 0.0) return NULL;
    static const uint16_t proj[5] = { 1, 2, 3, 4, 5 };

    /* 1. FM-Index exact substring path */
    if (mode == 1 && fm_pat && fm_pat_len > 0) {
        mongreldb_query_t *q = ctx->query_begin();
        if (!q) return NULL;
        mdb_condition c1;
        memset(&c1, 0, sizeof(c1));
        c1.kind = MDB_COND_FM_CONTAINS;
        c1.column_id = 4;
        c1.bytes.data = fm_pat;
        c1.bytes.len  = fm_pat_len;
        int32_t rc = ctx->query_add(q, &c1);
        if (rc == MDB_OK && max_pos >= 0) {
            mdb_condition c2;
            memset(&c2, 0, sizeof(c2));
            c2.kind = MDB_COND_RANGE_INT;
            c2.column_id = 2;
            c2.int64_lo = 0;
            c2.int64_hi = max_pos;
            c2.lo_inclusive = 1;
            c2.hi_inclusive = 0;
            rc = ctx->query_add(q, &c2);
        }
        if (rc == MDB_OK) rc = ctx->query_set_proj(q, proj, 5);
        if (rc == MDB_OK) rc = ctx->query_set_limit(q, (uint64_t)top_k);
        tripi_recall_result_t *fm_res = NULL;
        if (rc == MDB_OK) {
            mongreldb_result_t *rptr = ctx->table_query(tbl, q);
            if (rptr) {
                fm_res = decode_mdb_result(ctx, rptr, -1, top_k, NULL);
                ctx->result_free(rptr);
            }
        }
        ctx->query_free(q);
        if (!fm_res) return NULL;
        if (fm_res->count > 0 || !allow_fm_fallback) {
            return fm_res;
        }
        tripi_recall_result_free(fm_res);
        mode = 0; /* fall back to sparse (+ optional bm25) */
    }

    if (mode == 4 && !ctx->table_search_v2) {
        return NULL;
    }

    /* 2. Sparse / ANN / BM25 / Hybrid RRF path */
    mdb_retriever    retrievers[2];
    mdb_retriever_v2 retrievers_v2[3];
    size_t n_ret = 0;
    bool use_v2 = false;

    uint8_t *sp_raw = NULL;
    size_t   sp_raw_len = 0;
    mdb_sparse_term *sp_terms = NULL;
    size_t   sp_n_terms = 0;
    char    *bm25_q = NULL;

    size_t ret_k = (top_k * 4 > 32) ? (top_k * 4) : 32;
    if (ret_k > 1024) ret_k = 1024;
    if (ret_k < top_k) ret_k = top_k;

    if (mode == 0 || mode == 3) {
        if (query_text && query_text_len > 0 && sparse_weight > 0.0) {
            int32_t rc = ctx->sparse_encode(query_text, query_text_len, 0u, &sp_raw, &sp_raw_len);
            if (rc != MDB_OK || !sp_raw || sp_raw_len < 8) {
                if (sp_raw) ctx->free_bytes(sp_raw, sp_raw_len);
                return NULL;
            }
            uint64_t cnt64 = 0;
            memcpy(&cnt64, sp_raw, 8);
            if ((size_t)cnt64 > (sp_raw_len - 8) / 8) {
                ctx->free_bytes(sp_raw, sp_raw_len);
                return NULL;
            }
            mdb_sparse_term q_comp[64];
            mdb_sparse_term q_sub[64];
            size_t n_q_comp = extract_compound_pairs(query_text, query_text_len, q_comp, 64);
            size_t n_q_sub  = extract_ident_subtokens(query_text, query_text_len, q_sub, 64);
            if (cnt64 > 0 || n_q_comp > 0 || n_q_sub > 0) {
                const size_t raw_terms = (size_t)cnt64;
                sp_terms = (mdb_sparse_term *)malloc((raw_terms + n_q_comp + n_q_sub) * sizeof(mdb_sparse_term));
                if (!sp_terms) {
                    ctx->free_bytes(sp_raw, sp_raw_len);
                    return NULL;
                }
                size_t kept = 0;
                pthread_rwlock_rdlock(&ctx->df_lock);
                uint64_t df_docs_snap = ctx->df_docs;
                for (size_t i = 0; i < raw_terms; i++) {
                    uint32_t tok_h = 0;
                    float wt = 0.0f;
                    memcpy(&tok_h, sp_raw + 8 + i * 8,     4);
                    memcpy(&wt,    sp_raw + 8 + i * 8 + 4, 4);
                    if (filter_stopwords && is_query_stopword_hash(tok_h)) {
                        continue;
                    }
                    if (df_docs_snap >= 4) {
                        uint32_t df = df_lookup_unlocked(ctx, tok_h);
                        double n_docs = (double)df_docs_snap;
                        double idf = log(1.0 + (n_docs - (double)df + 0.5) / ((double)df + 0.5));
                        if (idf < 0.05) idf = 0.05;
                        wt = (float)((double)wt * idf);
                    }
                    sp_terms[kept].token = tok_h;
                    sp_terms[kept].weight = wt;
                    kept++;
                }
                for (size_t i = 0; i < n_q_comp; i++) {
                    uint32_t tok_h = q_comp[i].token;
                    double wt = (double)q_comp[i].weight * 2.5;
                    if (df_docs_snap >= 4) {
                        uint32_t df = df_lookup_unlocked(ctx, tok_h);
                        double n_docs = (double)df_docs_snap;
                        double idf = log(1.0 + (n_docs - (double)df + 0.5) / ((double)df + 0.5));
                        if (idf < 0.05) idf = 0.05;
                        wt *= idf;
                    }
                    sp_terms[kept].token = tok_h;
                    sp_terms[kept].weight = (float)wt;
                    kept++;
                }
                for (size_t i = 0; i < n_q_sub; i++) {
                    uint32_t tok_h = q_sub[i].token;
                    if (filter_stopwords && is_query_stopword_hash(tok_h)) {
                        continue;
                    }
                    double wt = (double)q_sub[i].weight * 0.75;
                    if (df_docs_snap >= 4) {
                        uint32_t df = df_lookup_unlocked(ctx, tok_h);
                        double n_docs = (double)df_docs_snap;
                        double idf = log(1.0 + (n_docs - (double)df + 0.5) / ((double)df + 0.5));
                        if (idf < 0.05) idf = 0.05;
                        wt *= idf;
                    }
                    sp_terms[kept].token = tok_h;
                    sp_terms[kept].weight = (float)wt;
                    kept++;
                }
                pthread_rwlock_unlock(&ctx->df_lock);
                /* In pure sparse mode, if all query tokens were stopwords, keep unfiltered terms.
                 * In hybrid mode, let ANN answer cleanly without stopword pollution. */
                if (kept == 0 && mode == 0) {
                    for (size_t i = 0; i < raw_terms; i++) {
                        memcpy(&sp_terms[i].token,  sp_raw + 8 + i * 8,     4);
                        memcpy(&sp_terms[i].weight, sp_raw + 8 + i * 8 + 4, 4);
                    }
                    kept = raw_terms;
                }
                if (kept > 0) {
                    /* Ensure ascending unique token order for MongrelDB sparse retriever */
                    if ((n_q_comp > 0 || n_q_sub > 0) && kept > 1) {
                        qsort(sp_terms, kept, sizeof(mdb_sparse_term), cmp_sp_term_asc);
                        size_t uniq = 0;
                        for (size_t i = 0; i < kept; i++) {
                            if (uniq > 0 && sp_terms[uniq - 1].token == sp_terms[i].token) {
                                if (sp_terms[i].weight > sp_terms[uniq - 1].weight) {
                                    sp_terms[uniq - 1].weight = sp_terms[i].weight;
                                }
                            } else {
                                sp_terms[uniq++] = sp_terms[i];
                            }
                        }
                        kept = uniq;
                    }
                    sp_n_terms = kept;
                    memset(&retrievers[n_ret], 0, sizeof(mdb_retriever));
                    retrievers[n_ret].kind = MDB_RETRIEVER_SPARSE;
                    retrievers[n_ret].column_id = 6;
                    retrievers[n_ret].name = "sparse";
                    retrievers[n_ret].weight = sparse_weight;
                    retrievers[n_ret].k = (uint32_t)ret_k;
                    retrievers[n_ret].sparse_terms.items = sp_terms;
                    retrievers[n_ret].sparse_terms.len   = sp_n_terms;

                    memset(&retrievers_v2[n_ret], 0, sizeof(mdb_retriever_v2));
                    retrievers_v2[n_ret].struct_size = sizeof(mdb_retriever_v2);
                    retrievers_v2[n_ret].version = 2u;
                    retrievers_v2[n_ret].kind = MDB_RETRIEVER_SPARSE;
                    retrievers_v2[n_ret].column_id = 6;
                    retrievers_v2[n_ret].name = "sparse";
                    retrievers_v2[n_ret].weight = sparse_weight;
                    retrievers_v2[n_ret].k = (uint32_t)ret_k;
                    retrievers_v2[n_ret].sparse_terms.items = sp_terms;
                    retrievers_v2[n_ret].sparse_terms.len   = sp_n_terms;
                    n_ret++;
                }
            }
        }
    }

    if ((mode == 2 || mode == 3) && query_emb && embed_dim > 0 && ann_weight > 0.0) {
        memset(&retrievers[n_ret], 0, sizeof(mdb_retriever));
        retrievers[n_ret].kind = MDB_RETRIEVER_ANN;
        retrievers[n_ret].column_id = 7;
        retrievers[n_ret].name = "ann";
        retrievers[n_ret].weight = ann_weight;
        retrievers[n_ret].k = (uint32_t)ret_k;
        retrievers[n_ret].embedding.data = query_emb;
        retrievers[n_ret].embedding.len  = embed_dim;

        memset(&retrievers_v2[n_ret], 0, sizeof(mdb_retriever_v2));
        retrievers_v2[n_ret].struct_size = sizeof(mdb_retriever_v2);
        retrievers_v2[n_ret].version = 2u;
        retrievers_v2[n_ret].kind = MDB_RETRIEVER_ANN;
        retrievers_v2[n_ret].column_id = 7;
        retrievers_v2[n_ret].name = "ann";
        retrievers_v2[n_ret].weight = ann_weight;
        retrievers_v2[n_ret].k = (uint32_t)ret_k;
        retrievers_v2[n_ret].embedding.data = query_emb;
        retrievers_v2[n_ret].embedding.len  = embed_dim;
        n_ret++;
    }

    if ((mode == 0 || mode == 3 || mode == 4) && bm25_weight > 0.0 &&
        ctx->table_search_v2 != NULL && query_text && query_text_len > 0) {
        bm25_q = sanitize_utf8_for_bm25(query_text, query_text_len);
        if (!bm25_q) {
            free(sp_terms);
            if (sp_raw) ctx->free_bytes(sp_raw, sp_raw_len);
            return NULL;
        }
        memset(&retrievers_v2[n_ret], 0, sizeof(mdb_retriever_v2));
        retrievers_v2[n_ret].struct_size = sizeof(mdb_retriever_v2);
        retrievers_v2[n_ret].version = 2u;
        retrievers_v2[n_ret].kind = MDB_RETRIEVER_BM25;
        retrievers_v2[n_ret].column_id = 8;
        retrievers_v2[n_ret].name = "bm25";
        retrievers_v2[n_ret].weight = bm25_weight;
        retrievers_v2[n_ret].k = (uint32_t)ret_k;
        retrievers_v2[n_ret].bm25_query = bm25_q;
        n_ret++;
        use_v2 = true;
    }

    mdb_rerank rr;
    const mdb_rerank *rr_ptr = NULL;
    if (ann_rerank && (mode == 2 || mode == 3) && query_emb && embed_dim > 0) {
        memset(&rr, 0, sizeof(rr));
        rr.kind = 0;
        rr.embedding_column = 7;
        rr.query.data = query_emb;
        rr.query.len  = embed_dim;
        rr.metric = MDB_SEARCH_METRIC_COSINE;
        rr.candidate_limit = (uint32_t)ret_k;
        rr.weight = 1.0;
        rr_ptr = &rr;
    }

    tripi_recall_result_t *res = NULL;
    if (n_ret > 0) {
        if (use_v2) {
            if (max_pos >= 0) {
                const size_t cand_lim = ret_k;
                size_t raw_cnt = 0;
                res = run_search_once_v2(ctx, tbl, retrievers_v2, n_ret, rrf_k, rr_ptr, -1, max_pos, cand_lim, top_k, &raw_cnt);
                if (res && res->count < top_k && raw_cnt >= cand_lim) {
                    tripi_recall_result_free(res);
                    res = run_search_once_v2(ctx, tbl, retrievers_v2, n_ret, rrf_k, rr_ptr, max_pos, -1, top_k, top_k, NULL);
                }
            } else {
                res = run_search_once_v2(ctx, tbl, retrievers_v2, n_ret, rrf_k, rr_ptr, -1, -1, top_k, top_k, NULL);
            }
        } else {
            if (max_pos >= 0) {
                const size_t cand_lim = ret_k;
                size_t raw_cnt = 0;
                res = run_search_once(ctx, tbl, retrievers, n_ret, rrf_k, rr_ptr, -1, max_pos, cand_lim, top_k, &raw_cnt);
                if (res && res->count < top_k && raw_cnt >= cand_lim) {
                    tripi_recall_result_free(res);
                    res = run_search_once(ctx, tbl, retrievers, n_ret, rrf_k, rr_ptr, max_pos, -1, top_k, top_k, NULL);
                }
            } else {
                res = run_search_once(ctx, tbl, retrievers, n_ret, rrf_k, rr_ptr, -1, -1, top_k, top_k, NULL);
            }
        }
    } else {
        res = (tripi_recall_result_t *)calloc(1, sizeof(*res));
    }

    free(bm25_q);
    free(sp_terms);
    if (sp_raw) ctx->free_bytes(sp_raw, sp_raw_len);
    return res;
}

TRIPI_RECALL_API tripi_recall_result_t *tripi_recall_query_flat_v2(
    tripi_recall_ctx_t *ctx,
    mongreldb_table_t *tbl,
    int mode,
    int allow_fm_fallback,
    const uint8_t *query_text,
    size_t query_text_len,
    const uint8_t *fm_pat,
    size_t fm_pat_len,
    const float *query_emb,
    size_t embed_dim,
    size_t top_k,
    int64_t max_pos,
    double sparse_weight,
    double ann_weight,
    double bm25_weight,
    uint32_t rrf_k,
    int filter_stopwords,
    int ann_rerank
) {
    return query_flat_impl(
        ctx, tbl, mode, allow_fm_fallback,
        query_text, query_text_len, fm_pat, fm_pat_len,
        query_emb, embed_dim, top_k, max_pos,
        sparse_weight, ann_weight, bm25_weight, rrf_k, filter_stopwords, ann_rerank
    );
}

TRIPI_RECALL_API tripi_recall_result_t *tripi_recall_query_flat_ex(
    tripi_recall_ctx_t *ctx,
    mongreldb_table_t *tbl,
    int mode,
    int allow_fm_fallback,
    const uint8_t *query_text,
    size_t query_text_len,
    const uint8_t *fm_pat,
    size_t fm_pat_len,
    const float *query_emb,
    size_t embed_dim,
    size_t top_k,
    int64_t max_pos,
    double sparse_weight,
    double ann_weight,
    uint32_t rrf_k,
    int filter_stopwords,
    int ann_rerank
) {
    return query_flat_impl(
        ctx, tbl, mode, allow_fm_fallback,
        query_text, query_text_len, fm_pat, fm_pat_len,
        query_emb, embed_dim, top_k, max_pos,
        sparse_weight, ann_weight, 0.0, rrf_k, filter_stopwords, ann_rerank
    );
}

TRIPI_RECALL_API int32_t tripi_recall_bulk_load_scoped(
    tripi_recall_ctx_t *ctx,
    const char *expected_scope_key,
    mongreldb_table_t *tbl,
    int64_t start_cid,
    size_t n_rows,
    const int64_t  *pos_start,
    const int64_t  *pos_end,
    const uint8_t  *text_buf,
    size_t          text_buf_len,
    const uint64_t *text_offs,
    const uint64_t *text_lens,
    const uint32_t *tok_buf,
    size_t          tok_buf_elems,
    const uint64_t *tok_offs,
    const uint64_t *tok_lens,
    const float    *embs,
    size_t          emb_buf_elems,
    size_t          embed_dim,
    int             n_threads
) {
    if (!recall_ctx_matches_scope(ctx, expected_scope_key)) return -2;
    return tripi_recall_bulk_load_flat(
        ctx, tbl, start_cid, n_rows,
        pos_start, pos_end,
        text_buf, text_buf_len, text_offs, text_lens,
        tok_buf, tok_buf_elems, tok_offs, tok_lens,
        embs, emb_buf_elems, embed_dim, n_threads
    );
}

TRIPI_RECALL_API tripi_recall_result_t *tripi_recall_query_scoped_ex(
    tripi_recall_ctx_t *ctx,
    const char *expected_scope_key,
    mongreldb_table_t *tbl,
    int mode,
    int allow_fm_fallback,
    const uint8_t *query_text,
    size_t query_text_len,
    const uint8_t *fm_pat,
    size_t fm_pat_len,
    const float *query_emb,
    size_t embed_dim,
    size_t top_k,
    int64_t max_pos,
    double sparse_weight,
    double ann_weight,
    uint32_t rrf_k,
    int filter_stopwords,
    int ann_rerank
) {
    if (!recall_ctx_matches_scope(ctx, expected_scope_key)) return NULL;
    return tripi_recall_query_flat_ex(
        ctx, tbl, mode, allow_fm_fallback,
        query_text, query_text_len, fm_pat, fm_pat_len,
        query_emb, embed_dim, top_k, max_pos,
        sparse_weight, ann_weight, rrf_k, filter_stopwords, ann_rerank
    );
}

TRIPI_RECALL_API int32_t tripi_recall_bulk_load_scoped_v2(
    tripi_recall_ctx_t *ctx,
    const char *expected_scope_key,
    mongreldb_table_t *tbl,
    int64_t start_cid,
    size_t n_rows,
    const int64_t  *pos_start,
    const int64_t  *pos_end,
    const uint8_t  *text_buf,
    size_t          text_buf_len,
    const uint64_t *text_offs,
    const uint64_t *text_lens,
    const uint32_t *tok_buf,
    size_t          tok_buf_elems,
    const uint64_t *tok_offs,
    const uint64_t *tok_lens,
    const float    *embs,
    size_t          emb_buf_elems,
    size_t          embed_dim,
    int             n_threads,
    int             write_bm25_col
) {
    if (!recall_ctx_matches_scope(ctx, expected_scope_key)) return -2;
    return bulk_load_flat_impl(
        ctx, tbl, start_cid, n_rows,
        pos_start, pos_end,
        text_buf, text_buf_len, text_offs, text_lens,
        tok_buf, tok_buf_elems, tok_offs, tok_lens,
        embs, emb_buf_elems, embed_dim, n_threads, write_bm25_col
    );
}

TRIPI_RECALL_API tripi_recall_result_t *tripi_recall_query_scoped_v2(
    tripi_recall_ctx_t *ctx,
    const char *expected_scope_key,
    mongreldb_table_t *tbl,
    int mode,
    int allow_fm_fallback,
    const uint8_t *query_text,
    size_t query_text_len,
    const uint8_t *fm_pat,
    size_t fm_pat_len,
    const float *query_emb,
    size_t embed_dim,
    size_t top_k,
    int64_t max_pos,
    double sparse_weight,
    double ann_weight,
    double bm25_weight,
    uint32_t rrf_k,
    int filter_stopwords,
    int ann_rerank
) {
    if (!recall_ctx_matches_scope(ctx, expected_scope_key)) return NULL;
    return query_flat_impl(
        ctx, tbl, mode, allow_fm_fallback,
        query_text, query_text_len, fm_pat, fm_pat_len,
        query_emb, embed_dim, top_k, max_pos,
        sparse_weight, ann_weight, bm25_weight, rrf_k, filter_stopwords, ann_rerank
    );
}

TRIPI_RECALL_API tripi_recall_result_t *tripi_recall_query_flat(
    tripi_recall_ctx_t *ctx,
    mongreldb_table_t *tbl,
    int mode,
    int allow_fm_fallback,
    const uint8_t *query_text,
    size_t query_text_len,
    const uint8_t *fm_pat,
    size_t fm_pat_len,
    const float *query_emb,
    size_t embed_dim,
    size_t top_k,
    int64_t max_pos
) {
    return tripi_recall_query_flat_ex(
        ctx, tbl, mode, allow_fm_fallback,
        query_text, query_text_len, fm_pat, fm_pat_len,
        query_emb, embed_dim, top_k, max_pos,
        1.0, 1.0, 60u, 1, 0
    );
}

/* Exact single-pass lexical corpus statistics engine (independent of retrieval chunk overlap). */

#define TRIPI_TERM_FLAG_NUMERIC  1u
#define TRIPI_TERM_FLAG_STOPWORD 2u
#define TRIPI_STATS_MAX_TERM_LEN 128u

typedef struct {
    uint64_t hash;
    uint32_t off;
    uint32_t len;
    uint64_t freq;
    uint8_t  flags;
    uint8_t  used;
} tripi_term_slot_t;

struct tripi_stats {
    tripi_term_slot_t *slots;
    size_t             cap;
    size_t             size;
    char              *arena;
    size_t             arena_len;
    size_t             arena_cap;
    uint8_t            carry[TRIPI_STATS_MAX_TERM_LEN];
    size_t             carry_len;
    uint64_t           total_terms;
    uint64_t           distinct_terms;
    char               scope_key[65];
    bool               is_scoped;
};

static inline uint32_t stats_fnv1a_32(const uint8_t *s, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint32_t)s[i];
        h *= 16777619u;
    }
    return h;
}

static inline uint64_t stats_fnv1a_64(const uint8_t *s, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline int stats_is_word_byte(uint8_t b) {
    if (b >= 'a' && b <= 'z') return 1;
    if (b >= 'A' && b <= 'Z') return 1;
    if (b >= '0' && b <= '9') return 1;
    if (b == '_') return 1;
    if (b >= 0x80u) return 1;
    return 0;
}

static inline uint8_t stats_lower_byte(uint8_t b) {
    return (b >= 'A' && b <= 'Z') ? (uint8_t)(b + 32u) : b;
}

TRIPI_RECALL_API tripi_stats_t *tripi_stats_create(void) {
    return (tripi_stats_t *)calloc(1, sizeof(tripi_stats_t));
}

TRIPI_RECALL_API tripi_stats_t *tripi_stats_create_scoped(const char *scope_key) {
    if (!recall_scope_key_valid(scope_key)) return NULL;
    tripi_stats_t *st = (tripi_stats_t *)calloc(1, sizeof(tripi_stats_t));
    if (!st) return NULL;
    size_t klen = strlen(scope_key);
    if (klen >= sizeof(st->scope_key)) {
        free(st);
        return NULL;
    }
    memcpy(st->scope_key, scope_key, klen + 1u);
    st->is_scoped = true;
    return st;
}

TRIPI_RECALL_API const char *tripi_stats_scope_key(const tripi_stats_t *st) {
    return st ? st->scope_key : "";
}

TRIPI_RECALL_API void tripi_stats_reset(tripi_stats_t *st) {
    if (!st) return;
    if (st->slots && st->cap > 0) {
        memset(st->slots, 0, st->cap * sizeof(tripi_term_slot_t));
    }
    st->size = 0;
    st->arena_len = 0;
    st->carry_len = 0;
    st->total_terms = 0;
    st->distinct_terms = 0;
}

TRIPI_RECALL_API void tripi_stats_free(tripi_stats_t *st) {
    if (!st) return;
    free(st->slots);
    free(st->arena);
    free(st);
}

static int stats_grow_slots(tripi_stats_t *st, size_t new_cap) {
    tripi_term_slot_t *ns = (tripi_term_slot_t *)calloc(new_cap, sizeof(tripi_term_slot_t));
    if (!ns) return -1;
    const size_t mask = new_cap - 1;
    for (size_t i = 0; i < st->cap; i++) {
        if (!st->slots[i].used) continue;
        size_t pos = (size_t)st->slots[i].hash & mask;
        while (ns[pos].used) pos = (pos + 1) & mask;
        ns[pos] = st->slots[i];
    }
    free(st->slots);
    st->slots = ns;
    st->cap = new_cap;
    return 0;
}

static int stats_ensure_arena(tripi_stats_t *st, size_t extra) {
    if (extra > SIZE_MAX - st->arena_len) return -1;
    const size_t need = st->arena_len + extra;
    if (need <= st->arena_cap) return 0;
    size_t ncap = st->arena_cap ? st->arena_cap : 65536u;
    while (ncap < need) {
        if (ncap > SIZE_MAX / 2u) {
            ncap = need;
            break;
        }
        ncap *= 2u;
    }
    char *na = (char *)realloc(st->arena, ncap);
    if (!na) return -1;
    st->arena = na;
    st->arena_cap = ncap;
    return 0;
}

static int stats_record_term(tripi_stats_t *st, const uint8_t *tok, size_t len) {
    if (len == 0) return 0;
    if (st->cap == 0) {
        if (stats_grow_slots(st, 8192u) != 0) return -1;
    } else if ((st->size + 1u) * 10u >= st->cap * 7u) {
        if (stats_grow_slots(st, st->cap * 2u) != 0) return -1;
    }

    const uint64_t h64 = stats_fnv1a_64(tok, len);
    const size_t mask = st->cap - 1u;
    size_t pos = (size_t)h64 & mask;
    while (st->slots[pos].used) {
        tripi_term_slot_t *sl = &st->slots[pos];
        if (sl->hash == h64 && sl->len == (uint32_t)len &&
            memcmp(st->arena + sl->off, tok, len) == 0) {
            sl->freq++;
            st->total_terms++;
            return 0;
        }
        pos = (pos + 1u) & mask;
    }

    if (st->arena_len > (size_t)UINT32_MAX - len) return -1;
    if (stats_ensure_arena(st, len) != 0) return -1;
    const uint32_t off = (uint32_t)st->arena_len;
    memcpy(st->arena + off, tok, len);
    st->arena_len += len;

    uint8_t flags = 0;
    int all_digits = 1;
    for (size_t i = 0; i < len; i++) {
        if (tok[i] < '0' || tok[i] > '9') {
            all_digits = 0;
            break;
        }
    }
    if (all_digits) flags |= TRIPI_TERM_FLAG_NUMERIC;
    if (is_query_stopword_hash(stats_fnv1a_32(tok, len))) {
        flags |= TRIPI_TERM_FLAG_STOPWORD;
    }

    st->slots[pos].hash  = h64;
    st->slots[pos].off   = off;
    st->slots[pos].len   = (uint32_t)len;
    st->slots[pos].freq  = 1u;
    st->slots[pos].flags = flags;
    st->slots[pos].used  = 1u;
    st->size++;
    st->distinct_terms++;
    st->total_terms++;
    return 0;
}

TRIPI_RECALL_API int32_t tripi_stats_ingest_utf8(
    tripi_stats_t *st,
    const uint8_t *text,
    size_t len,
    int end_of_doc
) {
    if (!st) return -1;
    if (len > 0 && !text) return -1;
    for (size_t i = 0; i < len; i++) {
        const uint8_t b = text[i];
        if (stats_is_word_byte(b)) {
            if (st->carry_len < TRIPI_STATS_MAX_TERM_LEN) {
                st->carry[st->carry_len++] = stats_lower_byte(b);
            }
        } else if (st->carry_len > 0) {
            if (stats_record_term(st, st->carry, st->carry_len) != 0) return -2;
            st->carry_len = 0;
        }
    }
    if (end_of_doc && st->carry_len > 0) {
        if (stats_record_term(st, st->carry, st->carry_len) != 0) return -2;
        st->carry_len = 0;
    }
    return 0;
}

TRIPI_RECALL_API int32_t tripi_stats_import_counts(
    tripi_stats_t *st,
    const uint8_t *text_buf,
    size_t text_buf_len,
    const uint64_t *offs,
    const uint64_t *lens,
    const uint64_t *freqs,
    size_t count
) {
    if (!st) return -1;
    tripi_stats_reset(st);
    if (count == 0) return 0;
    if (!text_buf || !offs || !lens || !freqs) return -1;
    for (size_t i = 0; i < count; i++) {
        uint64_t off = offs[i];
        uint64_t ln = lens[i];
        uint64_t freq = freqs[i];
        if (ln == 0 || freq == 0) continue;
        if (off > text_buf_len || ln > text_buf_len - off) return -2;
        if (ln > TRIPI_STATS_MAX_TERM_LEN) ln = TRIPI_STATS_MAX_TERM_LEN;
        uint8_t low[TRIPI_STATS_MAX_TERM_LEN];
        for (size_t j = 0; j < (size_t)ln; j++) low[j] = stats_lower_byte(text_buf[off + j]);
        /* Insert once then add remaining (freq - 1) directly in O(1) */
        if (stats_record_term(st, low, (size_t)ln) != 0) return -3;
        if (freq > 1u) {
            const uint64_t h64 = stats_fnv1a_64(low, (size_t)ln);
            const size_t mask = st->cap - 1u;
            size_t pos = (size_t)h64 & mask;
            while (st->slots[pos].used) {
                tripi_term_slot_t *sl = &st->slots[pos];
                if (sl->hash == h64 && sl->len == (uint32_t)ln &&
                    memcmp(st->arena + sl->off, low, (size_t)ln) == 0) {
                    sl->freq += (freq - 1u);
                    st->total_terms += (freq - 1u);
                    break;
                }
                pos = (pos + 1u) & mask;
            }
        }
    }
    return 0;
}

TRIPI_RECALL_API uint64_t tripi_stats_term_count(const tripi_stats_t *st, const uint8_t *term, size_t len) {
    if (!st || !term || len == 0 || st->cap == 0) return 0u;
    if (len > TRIPI_STATS_MAX_TERM_LEN) len = TRIPI_STATS_MAX_TERM_LEN;
    uint8_t low[TRIPI_STATS_MAX_TERM_LEN];
    for (size_t i = 0; i < len; i++) low[i] = stats_lower_byte(term[i]);
    const uint64_t h64 = stats_fnv1a_64(low, len);
    const size_t mask = st->cap - 1u;
    size_t pos = (size_t)h64 & mask;
    while (st->slots[pos].used) {
        const tripi_term_slot_t *sl = &st->slots[pos];
        if (sl->hash == h64 && sl->len == (uint32_t)len &&
            memcmp(st->arena + sl->off, low, len) == 0) {
            return sl->freq;
        }
        pos = (pos + 1u) & mask;
    }
    return 0u;
}

TRIPI_RECALL_API void tripi_stats_summary(const tripi_stats_t *st, uint64_t *out_total, uint64_t *out_distinct) {
    if (out_total) *out_total = st ? st->total_terms : 0u;
    if (out_distinct) *out_distinct = st ? st->distinct_terms : 0u;
}

typedef struct {
    const char *text;
    uint32_t    len;
    uint64_t    freq;
} stats_rank_item_t;

static int cmp_stats_rank_desc(const void *a, const void *b) {
    const stats_rank_item_t *x = (const stats_rank_item_t *)a;
    const stats_rank_item_t *y = (const stats_rank_item_t *)b;
    if (x->freq != y->freq) return (x->freq > y->freq) ? -1 : 1;
    const uint32_t m = (x->len < y->len) ? x->len : y->len;
    int c = memcmp(x->text, y->text, m);
    if (c != 0) return c;
    if (x->len != y->len) return (x->len < y->len) ? -1 : 1;
    return 0;
}

TRIPI_RECALL_API void tripi_stats_result_free(tripi_term_result_t *res) {
    if (!res) return;
    free(res->text_buf);
    free(res->text_offs);
    free(res->text_lens);
    free(res->freqs);
    free(res);
}

TRIPI_RECALL_API tripi_term_result_t *tripi_stats_top_terms(
    const tripi_stats_t *st,
    size_t k,
    int include_numeric,
    int exclude_stopwords,
    size_t min_len
) {
    if (!st) return NULL;
    tripi_term_result_t *out = (tripi_term_result_t *)calloc(1, sizeof(*out));
    if (!out) return NULL;
    out->total_terms = st->total_terms;
    out->distinct_terms = st->distinct_terms;
    if (k == 0 || st->size == 0) return out;

    stats_rank_item_t *items = (stats_rank_item_t *)malloc(st->size * sizeof(stats_rank_item_t));
    if (!items) {
        free(out);
        return NULL;
    }
    size_t n_cand = 0;
    for (size_t i = 0; i < st->cap; i++) {
        const tripi_term_slot_t *sl = &st->slots[i];
        if (!sl->used) continue;
        if (sl->len < min_len) continue;
        if (!include_numeric && (sl->flags & TRIPI_TERM_FLAG_NUMERIC)) continue;
        if (exclude_stopwords && (sl->flags & TRIPI_TERM_FLAG_STOPWORD)) continue;
        items[n_cand].text = st->arena + sl->off;
        items[n_cand].len  = sl->len;
        items[n_cand].freq = sl->freq;
        n_cand++;
    }
    if (n_cand == 0) {
        free(items);
        return out;
    }

    qsort(items, n_cand, sizeof(stats_rank_item_t), cmp_stats_rank_desc);
    const size_t take = (k < n_cand) ? k : n_cand;
    size_t total_bytes = 0;
    for (size_t i = 0; i < take; i++) total_bytes += items[i].len;

    out->text_buf  = (char *)malloc(total_bytes > 0 ? total_bytes : 1u);
    out->text_offs = (uint64_t *)malloc(take * sizeof(uint64_t));
    out->text_lens = (uint64_t *)malloc(take * sizeof(uint64_t));
    out->freqs     = (uint64_t *)malloc(take * sizeof(uint64_t));
    if (!out->text_buf || !out->text_offs || !out->text_lens || !out->freqs) {
        free(items);
        tripi_stats_result_free(out);
        return NULL;
    }

    size_t off = 0;
    for (size_t i = 0; i < take; i++) {
        out->text_offs[i] = (uint64_t)off;
        out->text_lens[i] = (uint64_t)items[i].len;
        out->freqs[i]     = items[i].freq;
        if (items[i].len > 0) {
            memcpy(out->text_buf + off, items[i].text, items[i].len);
            off += items[i].len;
        }
    }
    out->count = take;
    free(items);
    return out;
}

TRIPI_RECALL_API uint32_t tripi_recall_abi_version(void) {
    return TRIPI_RECALL_ABI_VERSION;
}
