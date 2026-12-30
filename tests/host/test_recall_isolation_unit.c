/*
 * Host-native ASan+UBSan+LSan + TSan end-to-end isolation test suite for R2:
 *   - 4 concurrent tenants with overlapping identical doc_ids & identifiers
 *     across HNSW vector, Sparse BM25, FM substring, reranking, stitching,
 *     tool archive compress/range, metadata, reindex, and deletion
 *   - Zero candidate starvation & zero cross-tenant DF/IDF statistics leakage
 *   - 2 conversations within 1 tenant isolated
 *   - Reload / recovery persistence & tampered scope-binding rejection
 *   - Forged `ep::` rejected in ordinary ingest, scoped ingest, and imported filenames
 *   - Legacy unscoped callers strictly exclude private & `ep::` entries while
 *     retaining exact trusted repository retrieval quality
 *   - Private conversation tokens & compressed private tool outputs NEVER enter
 *     shared PLD caches (plus L1 scrubbing after private requests)
 *   - Low-level tripi_recall.c scoped API & DF isolation
 */
#define _GNU_SOURCE

#include "tripi_backend_bind.h"
#include "tripi_gguf.h"
#include "tripi_hash.h"
#include "tripi_pld.h"
#include "tripi_recall_plan.h"
#include "tripi_tokenizer.h"
#include "tripi_v4_families.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* ============================================================================
 * Link Real csrc/tripi_recall.c Directly & Stub Only Unused GGUF/V2 Helpers
 * ============================================================================ */
extern void *tripi_recall_init(const char *libmongreldb_path);
extern void *tripi_recall_init_scoped(const char *libmongreldb_path, const char *scope_key);
extern const char *tripi_recall_ctx_scope_key(const void *ctx);
extern void  tripi_recall_free(void *ctx);
extern int32_t tripi_recall_bulk_load_flat(
    void *, void *, int64_t, size_t,
    const int64_t *, const int64_t *,
    const uint8_t *, size_t, const uint64_t *, const uint64_t *,
    const uint32_t *, size_t, const uint64_t *, const uint64_t *,
    const float *, size_t, size_t, int);
extern int32_t tripi_recall_bulk_load_scoped(
    void *, const char *, void *, int64_t, size_t,
    const int64_t *, const int64_t *,
    const uint8_t *, size_t, const uint64_t *, const uint64_t *,
    const uint32_t *, size_t, const uint64_t *, const uint64_t *,
    const float *, size_t, size_t, int);
extern void *tripi_recall_query_flat_ex(
    void *, void *, int, int,
    const uint8_t *, size_t, const uint8_t *, size_t,
    const float *, size_t, size_t, int64_t,
    double, double, uint32_t, int, int);
extern void *tripi_recall_query_scoped_ex(
    void *, const char *, void *, int, int,
    const uint8_t *, size_t, const uint8_t *, size_t,
    const float *, size_t, size_t, int64_t,
    double, double, uint32_t, int, int);
extern void    tripi_recall_result_free(void *res);
extern size_t  tripi_recall_export_df(void *, uint64_t *, uint32_t *, uint32_t *, size_t);
extern int32_t tripi_recall_import_df(void *, uint64_t, const uint32_t *, const uint32_t *, size_t);
extern uint64_t tripi_recall_doc_count(void *ctx);
extern void   *tripi_stats_create(void);
extern void   *tripi_stats_create_scoped(const char *scope_key);
extern const char *tripi_stats_scope_key(const void *st);
extern void    tripi_stats_reset(void *st);
extern void    tripi_stats_free(void *st);
extern int32_t tripi_stats_ingest_utf8(void *st, const uint8_t *text, size_t len, int end_of_doc);
extern int32_t tripi_stats_import_counts(void *st, const uint8_t *text_buf, size_t text_buf_len,
                                         const uint64_t *offs, const uint64_t *lens,
                                         const uint64_t *freqs, size_t count);
extern uint64_t tripi_stats_term_count(const void *st, const uint8_t *term, size_t len);
extern void    tripi_stats_summary(const void *st, uint64_t *out_total, uint64_t *out_distinct);
extern void    tripi_stats_result_free(TriPiRecallTermResult *res);
extern TriPiRecallTermResult *tripi_stats_top_terms(const void *st, size_t k, int include_numeric,
                                                    int exclude_stopwords, size_t min_len);

int tripi_bind_recall_ops(const char *lib_dir_opt, TriPiRecallOps *out, char *err, size_t err_cap) {
    (void)lib_dir_opt;
    if (err && err_cap > 0) err[0] = '\0';
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    out->dl             = NULL; /* statically linked into test binary */
    out->abi_version    = TRIPI_BACKEND_BIND_ABI_VERSION;
    out->init           = tripi_recall_init;
    out->free_idx       = tripi_recall_free;
    out->bulk_load_flat = tripi_recall_bulk_load_flat;
    out->query_flat_ex  = tripi_recall_query_flat_ex;
    out->result_free    = tripi_recall_result_free;
    out->export_df      = tripi_recall_export_df;
    out->import_df      = tripi_recall_import_df;
    out->stats_create        = tripi_stats_create;
    out->stats_create_scoped = tripi_stats_create_scoped;
    out->stats_reset         = tripi_stats_reset;
    out->stats_free          = tripi_stats_free;
    out->stats_ingest_utf8   = tripi_stats_ingest_utf8;
    out->stats_import_counts = tripi_stats_import_counts;
    out->stats_term_count    = tripi_stats_term_count;
    out->stats_summary       = tripi_stats_summary;
    out->stats_result_free   = tripi_stats_result_free;
    out->stats_top_terms     = tripi_stats_top_terms;
    return 0;
}

void tripi_v4_dequant_rows_f32(TriPiRuntime *rt, const uint8_t *src, int type, const int32_t *row_ids,
                               int n_rows, int K, float *out_f32) {
    (void)rt; (void)src; (void)type; (void)row_ids; (void)n_rows; (void)K; (void)out_f32;
}

/* ============================================================================
 * Faithful File-Persisted In-Process MongrelDB v0.71.0 ABI Test Engine
 * (exported via -rdynamic and resolved by tripi_recall_plan + tripi_recall via "@self")
 * ============================================================================ */
#define MDB_OK                   0
#define MDB_COND_FM_CONTAINS     5
#define MDB_COND_RANGE_INT       7
#define MDB_VALUE_INT64          2
#define MDB_VALUE_BYTES          4
#define MDB_VALUE_EMBEDDING      5
#define MDB_RETRIEVER_ANN        0
#define MDB_RETRIEVER_SPARSE     1

typedef struct { const uint8_t *data; size_t len; } mdb_bytes_view;
typedef struct { const float *data; size_t len; } mdb_embedding_view;
typedef struct { const mdb_bytes_view *items; size_t len; } mdb_bytes_view_array;
typedef struct { uint32_t token; float weight; } mdb_sparse_term;
typedef struct { const mdb_sparse_term *items; size_t len; } mdb_sparse_term_array;
typedef struct { const char *const *items; size_t len; } mdb_minhash_members;
typedef struct { int64_t months; int32_t days; int64_t nanos; } mdb_interval;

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

typedef struct { uint16_t column_id; mdb_value value; } mdb_cell;
typedef struct { const mdb_cell *data; size_t len; } mdb_cell_slice;
typedef struct { uint64_t row_id; mdb_cell_slice cells; } mdb_row;
typedef struct { const mdb_cell_slice *data; size_t len; } mdb_row_input_array;

typedef struct {
    int32_t kind; uint16_t column_id;
    int64_t int64_lo; int64_t int64_hi;
    double float64_lo; double float64_hi;
    uint8_t lo_inclusive; uint8_t hi_inclusive;
    uint32_t k;
    mdb_bytes_view bytes;
    mdb_bytes_view_array byte_values;
    mdb_embedding_view embedding;
    mdb_sparse_term_array sparse;
    mdb_minhash_members minhash_members;
} mdb_condition;

typedef struct {
    int32_t kind; uint16_t column_id; const char *name;
    double weight; uint32_t k;
    mdb_embedding_view embedding;
    mdb_sparse_term_array sparse_terms;
    mdb_minhash_members minhash_members;
} mdb_retriever;

typedef struct { const mdb_retriever *data; size_t len; } mdb_retriever_array;
typedef struct { int32_t kind; uint32_t reciprocal_rank_constant; } mdb_fusion;
typedef struct {
    int32_t kind; uint16_t embedding_column; mdb_embedding_view query;
    int32_t metric; uint32_t candidate_limit; double weight;
} mdb_rerank;
typedef struct { const mdb_condition *data; size_t len; } mdb_condition_array;
typedef struct { const uint16_t *data; size_t len; } mdb_projection;
typedef struct {
    mdb_condition_array must;
    mdb_retriever_array retrievers;
    mdb_fusion fusion;
    const mdb_rerank *rerank;
    size_t limit;
    mdb_projection projection;
} mdb_search_request;

typedef struct {
    int64_t  chunk_id;
    int64_t  pos_start;
    int64_t  pos_end;
    uint8_t *text;
    size_t   text_len;
    uint8_t *toks;
    size_t   toks_len;
    uint8_t *sparse;
    size_t   sparse_len;
    float   *emb;
    size_t   emb_dim;
} MockRow;

typedef struct {
    pthread_rwlock_t lock;
    char     dir[1408];
    MockRow *rows;
    size_t   n_rows;
    size_t   cap_rows;
} MockTable;

typedef struct {
    char       dir[1408];
    MockTable *tbl;
} MockDb;

typedef struct {
    uint8_t *fm_pat;
    size_t   fm_len;
    int64_t  max_pos;
    uint64_t limit;
} MockQuery;

typedef struct {
    MockRow  *rows;
    mdb_cell *cells; /* 5 cells per row */
    size_t    count;
} MockResult;

static uint32_t mock_fnv1a_lower(const uint8_t *s, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) {
        uint8_t c = s[i];
        if (c >= 'A' && c <= 'Z') c = (uint8_t)(c + 32u);
        h = (h ^ (uint32_t)c) * 16777619u;
    }
    return h;
}

static int mock_cmp_term(const void *a, const void *b) {
    const mdb_sparse_term *x = (const mdb_sparse_term *)a;
    const mdb_sparse_term *y = (const mdb_sparse_term *)b;
    return (x->token < y->token) ? -1 : ((x->token > y->token) ? 1 : 0);
}

int32_t mongreldb_sparse_encode_text_v1(const uint8_t *text, size_t len, uint32_t vocab_mod,
                                        uint8_t **out_ptr, size_t *out_len) {
    (void)vocab_mod;
    if (!out_ptr || !out_len) return -1;
    mdb_sparse_term terms[512];
    size_t nt = 0;
    size_t i = 0;
    while (text && i < len) {
        while (i < len && !(isalnum(text[i]) || text[i] == '_')) i++;
        size_t s = i;
        while (i < len && (isalnum(text[i]) || text[i] == '_')) i++;
        if (i > s) {
            uint32_t h = mock_fnv1a_lower(text + s, i - s);
            bool found = false;
            for (size_t k = 0; k < nt; k++) {
                if (terms[k].token == h) { terms[k].weight += 1.0f; found = true; break; }
            }
            if (!found && nt < 512u) {
                terms[nt].token  = h;
                terms[nt].weight = 1.0f;
                nt++;
            }
        }
    }
    if (nt > 1u) qsort(terms, nt, sizeof(mdb_sparse_term), mock_cmp_term);
    for (size_t k = 0; k < nt; k++) {
        float tf = terms[k].weight;
        terms[k].weight = tf / (tf + 1.2f);
    }
    size_t blen = 8u + nt * 8u;
    uint8_t *buf = (uint8_t *)malloc(blen);
    if (!buf) return -1;
    uint64_t c64 = (uint64_t)nt;
    memcpy(buf, &c64, 8u);
    for (size_t k = 0; k < nt; k++) {
        memcpy(buf + 8u + k * 8u,      &terms[k].token,  4u);
        memcpy(buf + 8u + k * 8u + 4u, &terms[k].weight, 4u);
    }
    *out_ptr = buf;
    *out_len = blen;
    return MDB_OK;
}

void mongreldb_free_bytes(uint8_t *ptr, size_t len) { (void)len; free(ptr); }

static void mock_row_free(MockRow *r) {
    free(r->text);
    free(r->toks);
    free(r->sparse);
    free(r->emb);
    memset(r, 0, sizeof(*r));
}

static int mock_table_save_locked(MockTable *t) {
    char path[1536], tmp[1600];
    snprintf(path, sizeof(path), "%s/mock_chunks.bin", t->dir);
    snprintf(tmp,  sizeof(tmp),  "%s/mock_chunks.bin.tmp.%ld", t->dir, (long)getpid());
    FILE *fp = fopen(tmp, "wb");
    if (!fp) return -1;
    uint64_t n = (uint64_t)t->n_rows;
    if (fwrite(&n, sizeof(n), 1, fp) != 1) { fclose(fp); unlink(tmp); return -1; }
    for (size_t i = 0; i < t->n_rows; i++) {
        const MockRow *r = &t->rows[i];
        uint64_t meta[7] = {
            (uint64_t)r->chunk_id, (uint64_t)r->pos_start, (uint64_t)r->pos_end,
            (uint64_t)r->text_len, (uint64_t)r->toks_len, (uint64_t)r->sparse_len,
            (uint64_t)r->emb_dim
        };
        if (fwrite(meta, sizeof(meta), 1, fp) != 1) { fclose(fp); unlink(tmp); return -1; }
        if (r->text_len   > 0 && fwrite(r->text,   1, r->text_len,   fp) != r->text_len)   { fclose(fp); unlink(tmp); return -1; }
        if (r->toks_len   > 0 && fwrite(r->toks,   1, r->toks_len,   fp) != r->toks_len)   { fclose(fp); unlink(tmp); return -1; }
        if (r->sparse_len > 0 && fwrite(r->sparse, 1, r->sparse_len, fp) != r->sparse_len) { fclose(fp); unlink(tmp); return -1; }
        if (r->emb_dim    > 0 && fwrite(r->emb, sizeof(float), r->emb_dim, fp) != r->emb_dim) { fclose(fp); unlink(tmp); return -1; }
    }
    fclose(fp);
    return (rename(tmp, path) == 0) ? 0 : -1;
}

static void mock_table_load(MockTable *t) {
    char path[1536];
    snprintf(path, sizeof(path), "%s/mock_chunks.bin", t->dir);
    FILE *fp = fopen(path, "rb");
    if (!fp) return;
    uint64_t n = 0;
    if (fread(&n, sizeof(n), 1, fp) != 1 || n > 1000000u) { fclose(fp); return; }
    if (n > 0) {
        t->rows = (MockRow *)calloc((size_t)n, sizeof(MockRow));
        t->cap_rows = (size_t)n;
        for (size_t i = 0; i < (size_t)n; i++) {
            uint64_t meta[7];
            if (fread(meta, sizeof(meta), 1, fp) != 1) break;
            MockRow *r = &t->rows[t->n_rows];
            r->chunk_id   = (int64_t)meta[0];
            r->pos_start  = (int64_t)meta[1];
            r->pos_end    = (int64_t)meta[2];
            r->text_len   = (size_t)meta[3];
            r->toks_len   = (size_t)meta[4];
            r->sparse_len = (size_t)meta[5];
            r->emb_dim    = (size_t)meta[6];
            if (r->text_len)   { r->text   = (uint8_t *)malloc(r->text_len);   if (fread(r->text, 1, r->text_len, fp) != r->text_len) break; }
            if (r->toks_len)   { r->toks   = (uint8_t *)malloc(r->toks_len);   if (fread(r->toks, 1, r->toks_len, fp) != r->toks_len) break; }
            if (r->sparse_len) { r->sparse = (uint8_t *)malloc(r->sparse_len); if (fread(r->sparse, 1, r->sparse_len, fp) != r->sparse_len) break; }
            if (r->emb_dim)    { r->emb    = (float   *)malloc(r->emb_dim * sizeof(float)); if (fread(r->emb, sizeof(float), r->emb_dim, fp) != r->emb_dim) break; }
            t->n_rows++;
        }
    }
    fclose(fp);
}

void *mongreldb_create(const char *dir) {
    MockDb *db = (MockDb *)calloc(1, sizeof(MockDb));
    if (!db) return NULL;
    snprintf(db->dir, sizeof(db->dir), "%s", dir);
    db->tbl = (MockTable *)calloc(1, sizeof(MockTable));
    if (!db->tbl) { free(db); return NULL; }
    pthread_rwlock_init(&db->tbl->lock, NULL);
    snprintf(db->tbl->dir, sizeof(db->tbl->dir), "%s", dir);
    return db;
}

void *mongreldb_open(const char *dir) {
    MockDb *db = (MockDb *)mongreldb_create(dir);
    if (!db) return NULL;
    mock_table_load(db->tbl);
    return db;
}

int32_t mongreldb_database_set_history_retention_epochs(void *db, uint64_t e) { (void)db; (void)e; return MDB_OK; }
void   *mongreldb_schema_begin(void) { return malloc(1); }
int32_t mongreldb_schema_add_column(void *b, const void *c) { (void)b; (void)c; return MDB_OK; }
int32_t mongreldb_schema_add_index(void *b, const void *i) { (void)b; (void)i; return MDB_OK; }
void   *mongreldb_schema_build(void *b) { (void)b; return malloc(1); }
void    mongreldb_schema_builder_free(void *b) { free(b); }
int32_t mongreldb_create_table(void *db, const char *name, void *schema, uint64_t *tid) {
    (void)db; (void)name;
    free(schema);
    if (tid) *tid = 1;
    return MDB_OK;
}
void *mongreldb_database_table(void *vdb, const char *name) {
    (void)name;
    MockDb *db = (MockDb *)vdb;
    return db ? db->tbl : NULL;
}
void mongreldb_table_free(void *tbl) { (void)tbl; /* owned by db */ }
int32_t mongreldb_table_flush(void *vtbl) {
    MockTable *t = (MockTable *)vtbl;
    if (!t) return -1;
    pthread_rwlock_rdlock(&t->lock);
    int rc = mock_table_save_locked(t);
    pthread_rwlock_unlock(&t->lock);
    return rc;
}
int32_t mongreldb_table_count(void *vtbl, uint64_t *out) {
    MockTable *t = (MockTable *)vtbl;
    if (!t || !out) return -1;
    pthread_rwlock_rdlock(&t->lock);
    *out = (uint64_t)t->n_rows;
    pthread_rwlock_unlock(&t->lock);
    return MDB_OK;
}
int32_t mongreldb_database_close(void *vdb) {
    MockDb *db = (MockDb *)vdb;
    if (db && db->tbl) (void)mongreldb_table_flush(db->tbl);
    return MDB_OK;
}
void mongreldb_database_free(void *vdb) {
    MockDb *db = (MockDb *)vdb;
    if (!db) return;
    if (db->tbl) {
        for (size_t i = 0; i < db->tbl->n_rows; i++) mock_row_free(&db->tbl->rows[i]);
        free(db->tbl->rows);
        pthread_rwlock_destroy(&db->tbl->lock);
        free(db->tbl);
    }
    free(db);
}
char *mongreldb_build_info(void) { return strdup("mock-mongreldb-v0.71.0"); }
void  mongreldb_free_string(char *s) { free(s); }

static atomic_int g_inject_bulk_load_fail = 0;

int32_t mongreldb_table_bulk_load(void *vtbl, const mdb_row_input_array *batch) {
    MockTable *t = (MockTable *)vtbl;
    if (!t || !batch) return -1;
    if (atomic_load(&g_inject_bulk_load_fail) != 0) return -1;
    pthread_rwlock_wrlock(&t->lock);
    if (t->n_rows + batch->len > t->cap_rows) {
        size_t nc = t->cap_rows ? t->cap_rows * 2u : 64u;
        while (nc < t->n_rows + batch->len) nc *= 2u;
        MockRow *nr = (MockRow *)realloc(t->rows, nc * sizeof(MockRow));
        if (!nr) { pthread_rwlock_unlock(&t->lock); return -1; }
        t->rows = nr;
        t->cap_rows = nc;
    }
    for (size_t i = 0; i < batch->len; i++) {
        MockRow *r = &t->rows[t->n_rows];
        memset(r, 0, sizeof(*r));
        const mdb_cell_slice *cs = &batch->data[i];
        for (size_t c = 0; c < cs->len; c++) {
            const mdb_cell *cell = &cs->data[c];
            if (cell->column_id == 1) r->chunk_id = cell->value.v.i64;
            else if (cell->column_id == 2) r->pos_start = cell->value.v.i64;
            else if (cell->column_id == 3) r->pos_end   = cell->value.v.i64;
            else if (cell->column_id == 4 && cell->value.v.bytes.len > 0) {
                r->text_len = cell->value.v.bytes.len;
                r->text = (uint8_t *)malloc(r->text_len);
                memcpy(r->text, cell->value.v.bytes.data, r->text_len);
            } else if (cell->column_id == 5 && cell->value.v.bytes.len > 0) {
                r->toks_len = cell->value.v.bytes.len;
                r->toks = (uint8_t *)malloc(r->toks_len);
                memcpy(r->toks, cell->value.v.bytes.data, r->toks_len);
            } else if (cell->column_id == 6 && cell->value.v.bytes.len > 0) {
                r->sparse_len = cell->value.v.bytes.len;
                r->sparse = (uint8_t *)malloc(r->sparse_len);
                memcpy(r->sparse, cell->value.v.bytes.data, r->sparse_len);
            } else if (cell->column_id == 7 && cell->value.v.embedding.len > 0) {
                r->emb_dim = cell->value.v.embedding.len;
                r->emb = (float *)malloc(r->emb_dim * sizeof(float));
                memcpy(r->emb, cell->value.v.embedding.data, r->emb_dim * sizeof(float));
            }
        }
        t->n_rows++;
    }
    pthread_rwlock_unlock(&t->lock);
    return MDB_OK;
}

void *mongreldb_query_begin(void) {
    MockQuery *q = (MockQuery *)calloc(1, sizeof(MockQuery));
    if (q) { q->max_pos = -1; q->limit = 64; }
    return q;
}
int32_t mongreldb_query_add(void *vq, const mdb_condition *c) {
    MockQuery *q = (MockQuery *)vq;
    if (!q || !c) return -1;
    if (c->kind == MDB_COND_FM_CONTAINS && c->bytes.data && c->bytes.len > 0) {
        free(q->fm_pat);
        q->fm_pat = (uint8_t *)malloc(c->bytes.len);
        memcpy(q->fm_pat, c->bytes.data, c->bytes.len);
        q->fm_len = c->bytes.len;
    } else if (c->kind == MDB_COND_RANGE_INT) {
        q->max_pos = c->int64_hi;
    }
    return MDB_OK;
}
int32_t mongreldb_query_set_projection(void *vq, const uint16_t *p, size_t n) { (void)vq; (void)p; (void)n; return MDB_OK; }
int32_t mongreldb_query_set_limit(void *vq, uint64_t lim) { ((MockQuery *)vq)->limit = lim; return MDB_OK; }
void    mongreldb_query_free(void *vq) {
    MockQuery *q = (MockQuery *)vq;
    if (!q) return;
    free(q->fm_pat);
    free(q);
}

static MockResult *build_mock_result(const MockRow *src_rows, const size_t *idxs, size_t n) {
    MockResult *res = (MockResult *)calloc(1, sizeof(MockResult));
    if (!res) return NULL;
    if (n == 0) return res;
    res->rows  = (MockRow  *)calloc(n, sizeof(MockRow));
    res->cells = (mdb_cell *)calloc(n * 5u, sizeof(mdb_cell));
    res->count = n;
    for (size_t i = 0; i < n; i++) {
        const MockRow *s = &src_rows[idxs[i]];
        MockRow *d = &res->rows[i];
        d->chunk_id  = s->chunk_id;
        d->pos_start = s->pos_start;
        d->pos_end   = s->pos_end;
        if (s->text_len) { d->text = (uint8_t *)malloc(s->text_len); memcpy(d->text, s->text, s->text_len); d->text_len = s->text_len; }
        if (s->toks_len) { d->toks = (uint8_t *)malloc(s->toks_len); memcpy(d->toks, s->toks, s->toks_len); d->toks_len = s->toks_len; }
        mdb_cell *c = res->cells + i * 5u;
        c[0].column_id = 1; c[0].value.tag = MDB_VALUE_INT64; c[0].value.v.i64 = d->chunk_id;
        c[1].column_id = 2; c[1].value.tag = MDB_VALUE_INT64; c[1].value.v.i64 = d->pos_start;
        c[2].column_id = 3; c[2].value.tag = MDB_VALUE_INT64; c[2].value.v.i64 = d->pos_end;
        c[3].column_id = 4; c[3].value.tag = MDB_VALUE_BYTES; c[3].value.v.bytes.data = d->text; c[3].value.v.bytes.len = d->text_len;
        c[4].column_id = 5; c[4].value.tag = MDB_VALUE_BYTES; c[4].value.v.bytes.data = d->toks; c[4].value.v.bytes.len = d->toks_len;
    }
    return res;
}

void *mongreldb_table_query(void *vtbl, void *vq) {
    MockTable *t = (MockTable *)vtbl;
    MockQuery *q = (MockQuery *)vq;
    if (!t || !q) return NULL;
    pthread_rwlock_rdlock(&t->lock);
    size_t *hits = t->n_rows ? (size_t *)malloc(t->n_rows * sizeof(size_t)) : NULL;
    size_t nh = 0;
    for (size_t i = 0; i < t->n_rows && nh < q->limit; i++) {
        const MockRow *r = &t->rows[i];
        if (q->max_pos >= 0 && r->pos_start >= q->max_pos) continue;
        if (q->fm_pat && q->fm_len > 0) {
            if (!r->text || r->text_len < q->fm_len) continue;
            if (!memmem(r->text, r->text_len, q->fm_pat, q->fm_len)) continue;
        }
        hits[nh++] = i;
    }
    MockResult *res = build_mock_result(t->rows, hits, nh);
    free(hits);
    pthread_rwlock_unlock(&t->lock);
    return res;
}

typedef struct { size_t idx; double score; } ScoredIdx;
static int cmp_scored_desc(const void *a, const void *b) {
    const ScoredIdx *x = (const ScoredIdx *)a;
    const ScoredIdx *y = (const ScoredIdx *)b;
    if (x->score != y->score) return (x->score > y->score) ? -1 : 1;
    return (x->idx < y->idx) ? -1 : ((x->idx > y->idx) ? 1 : 0);
}

static double sparse_dot(const uint8_t *blob, size_t blen, const mdb_sparse_term *qt, size_t nq) {
    if (!blob || blen < 8u || !qt || nq == 0u) return 0.0;
    uint64_t cnt = 0;
    memcpy(&cnt, blob, 8u);
    if ((size_t)cnt > (blen - 8u) / 8u) cnt = (blen - 8u) / 8u;
    double sum = 0.0;
    size_t a = 0, b = 0;
    while (a < (size_t)cnt && b < nq) {
        uint32_t dt = 0;
        float dw = 0.0f;
        memcpy(&dt, blob + 8u + a * 8u, 4u);
        memcpy(&dw, blob + 8u + a * 8u + 4u, 4u);
        if (dt == qt[b].token) { sum += (double)dw * (double)qt[b].weight; a++; b++; }
        else if (dt < qt[b].token) a++;
        else b++;
    }
    return sum;
}

void *mongreldb_table_search(void *vtbl, const mdb_search_request *req) {
    MockTable *t = (MockTable *)vtbl;
    if (!t || !req) return NULL;
    pthread_rwlock_rdlock(&t->lock);
    if (t->n_rows == 0) {
        pthread_rwlock_unlock(&t->lock);
        return build_mock_result(NULL, NULL, 0);
    }

    double *rrf = (double *)calloc(t->n_rows, sizeof(double));
    ScoredIdx *tmp = (ScoredIdx *)malloc(t->n_rows * sizeof(ScoredIdx));
    uint32_t rrf_k = req->fusion.reciprocal_rank_constant ? req->fusion.reciprocal_rank_constant : 60u;

    for (size_t ri = 0; ri < req->retrievers.len; ri++) {
        const mdb_retriever *ret = &req->retrievers.data[ri];
        size_t n_sc = 0;
        for (size_t i = 0; i < t->n_rows; i++) {
            const MockRow *r = &t->rows[i];
            double s = 0.0;
            if (ret->kind == MDB_RETRIEVER_SPARSE) {
                s = sparse_dot(r->sparse, r->sparse_len, ret->sparse_terms.items, ret->sparse_terms.len);
                if (s <= 0.0) continue;
            } else if (ret->kind == MDB_RETRIEVER_ANN) {
                if (!r->emb || r->emb_dim != ret->embedding.len || r->emb_dim == 0) continue;
                for (size_t d = 0; d < r->emb_dim; d++) s += (double)r->emb[d] * (double)ret->embedding.data[d];
            }
            tmp[n_sc].idx = i;
            tmp[n_sc].score = s;
            n_sc++;
        }
        qsort(tmp, n_sc, sizeof(ScoredIdx), cmp_scored_desc);
        size_t lim = (ret->k > 0 && ret->k < n_sc) ? (size_t)ret->k : n_sc;
        for (size_t rank = 0; rank < lim; rank++) {
            rrf[tmp[rank].idx] += ret->weight / ((double)rrf_k + (double)(rank + 1u));
        }
    }

    size_t n_out = 0;
    for (size_t i = 0; i < t->n_rows; i++) {
        if (rrf[i] > 0.0) { tmp[n_out].idx = i; tmp[n_out].score = rrf[i]; n_out++; }
    }
    qsort(tmp, n_out, sizeof(ScoredIdx), cmp_scored_desc);
    size_t keep = (req->limit < n_out) ? req->limit : n_out;
    size_t *idxs = keep ? (size_t *)malloc(keep * sizeof(size_t)) : NULL;
    for (size_t i = 0; i < keep; i++) idxs[i] = tmp[i].idx;
    MockResult *res = build_mock_result(t->rows, idxs, keep);
    free(idxs);
    free(tmp);
    free(rrf);
    pthread_rwlock_unlock(&t->lock);
    return res;
}

size_t  mongreldb_result_count(void *vres) { return vres ? ((MockResult *)vres)->count : 0u; }
int32_t mongreldb_result_row(void *vres, size_t idx, mdb_row *out) {
    MockResult *r = (MockResult *)vres;
    if (!r || idx >= r->count || !out) return -1;
    out->row_id = (uint64_t)idx;
    out->cells.data = r->cells + idx * 5u;
    out->cells.len  = 5u;
    return MDB_OK;
}
size_t  mongreldb_row_cell_count(const mdb_row *row) { return row ? row->cells.len : 0u; }
int32_t mongreldb_row_cell(const mdb_row *row, size_t idx, mdb_cell *out) {
    if (!row || idx >= row->cells.len || !out) return -1;
    *out = row->cells.data[idx];
    return MDB_OK;
}
void mongreldb_result_free(void *vres) {
    MockResult *r = (MockResult *)vres;
    if (!r) return;
    for (size_t i = 0; i < r->count; i++) mock_row_free(&r->rows[i]);
    free(r->rows);
    free(r->cells);
    free(r);
}

/* ============================================================================
 * Test Harness Helpers
 * ============================================================================ */
static atomic_int g_pass = 0;
static atomic_int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { atomic_fetch_add(&g_pass, 1); } \
    else { \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        atomic_fetch_add(&g_fail, 1); \
    } \
} while (0)

static void rm_tree(const char *path) {
    char cmd[1536];
    snprintf(cmd, sizeof(cmd), "rm -rf '%s'", path);
    int rc = system(cmd);
    (void)rc;
}

/* 1. Scope validation, server-derived keys, and ep:: forgery detection */
static void test_scope_validation_and_ep_guards(void) {
    TriPiRecallScope sc;
    char k1[TRIPI_RECALL_SCOPE_KEY_LEN], k2[TRIPI_RECALL_SCOPE_KEY_LEN];

    TriPiRecallScope repo = tripi_recall_scope_repo();
    CHECK(tripi_recall_scope_validate(&repo) && !tripi_recall_scope_is_private(&repo), "repo scope valid");

    CHECK(tripi_recall_scope_init_tenant(&sc, "tenant_alpha", false) == 0, "valid tenant");
    CHECK(tripi_recall_scope_validate(&sc) && tripi_recall_scope_is_private(&sc), "tenant private");
    CHECK(tripi_recall_scope_derive_key(&sc, k1) == 0 && strlen(k1) == 32u, "derived 32-hex key");

    TriPiRecallScope sc_conv;
    CHECK(tripi_recall_scope_init_conversation(&sc_conv, "tenant_alpha", "conv_1", false) == 0, "valid conv");
    CHECK(tripi_recall_scope_derive_key(&sc_conv, k2) == 0 && strcmp(k1, k2) != 0,
          "tenant key and conv key must differ");

    /* Reject path traversal, slashes, control chars, empty, oversized */
    const char *bad_ids[] = { "", "../etc", "a/b", "a\\b", ".hidden", "foo..bar", "has space", "ep::forged" };
    for (size_t i = 0; i < sizeof(bad_ids) / sizeof(bad_ids[0]); i++) {
        CHECK(tripi_recall_scope_init_tenant(&sc, bad_ids[i], false) != 0,
              "invalid tenant_id '%s' must be rejected", bad_ids[i]);
    }
    CHECK(tripi_recall_scope_init_conversation(&sc_conv, "tenant_a", "../escape", false) != 0,
          "traversal conv_id rejected");

    /* Reserved ep:: forgery variants */
    const char *forged[] = {
        "ep::turn1", "EP::turn1", "Ep::turn1", "  ep::turn1",
        "/ep::turn1", "./ep::turn1", "src/ep::turn1", "a\\EP::turn1",
        "tenant::ep::turn1", "tool:ep::arc_1"
    };
    for (size_t i = 0; i < sizeof(forged) / sizeof(forged[0]); i++) {
        CHECK(tripi_recall_doc_id_has_reserved_ep(forged[i]),
              "forged ep:: '%s' must be detected", forged[i]);
    }
    CHECK(!tripi_recall_doc_id_has_reserved_ep("csrc/tripi_recall_plan.c"), "normal path allowed");
    CHECK(!tripi_recall_doc_id_has_reserved_ep("deep_sleep.c"), "normal word containing ep allowed");
}

/* 2. 4 Tenants overlapping identical doc_ids & symbols: zero cross-reads, starvation, DF/IDF leakage */
static void test_four_tenants_isolation_and_zero_df_leakage(const char *root_dir) {
    char db_dir[1024];
    snprintf(db_dir, sizeof(db_dir), "%s/db_4tenants", root_dir);

    TriPiRecallStore *rs = tripi_recall_store_open_ex(db_dir, NULL, "@self", true, 128, NULL);
    CHECK(rs != NULL, "open store with in-process mock MongrelDB");

    TriPiRecallScope t[4];
    for (int i = 0; i < 4; i++) {
        char tid[32];
        snprintf(tid, sizeof(tid), "tenant_%d", i);
        CHECK(tripi_recall_scope_init_tenant(&t[i], tid, false) == 0, "init tenant %d", i);
    }

    /* Trusted repo baseline doc */
    const char *repo_txt = "size_t tripi_utf8_snap_boundary(const char *s) { /* OVERLAP_KEY_999 REPO_ONLY_9001 */ }\n";
    CHECK(tripi_recall_store_ingest(rs, "csrc/tripi_recall_plan.c", repo_txt, strlen(repo_txt),
                                    NULL, NULL, 1200, 128) == 1, "repo ingest");

    /* Tenant 0 ingests its overlapping document */
    const char *t0_txt = "int OVERLAP_KEY_999 = 100; /* SECRET_PAYLOAD_T0 FLOOD_TERM_ALPHA */\n";
    CHECK(tripi_recall_plan_ingest_scoped(rs, &t[0], "shared_config.c", t0_txt, strlen(t0_txt),
                                          NULL, NULL, 1200, 128) == 1, "tenant 0 ingest");

    /* Record Tenant 0's exact baseline DF/IDF and query relevance score BEFORE Tenants 1..3 flood */
    uint32_t t0_df_before = tripi_recall_plan_scope_df_chunks(rs, &t[0]);
    double t0_idf_key_before = tripi_recall_plan_scope_term_idf(rs, &t[0], "OVERLAP_KEY_999", 15);
    double t0_idf_flood_before = tripi_recall_plan_scope_term_idf(rs, &t[0], "FLOOD_TERM_ALPHA", 16);

    TriPiRecallHit *hits_before = NULL;
    int nh_before = 0;
    const char *q_ov = "OVERLAP_KEY_999 FLOOD_TERM_ALPHA";
    CHECK(tripi_recall_plan_query_scoped(rs, &t[0], q_ov, strlen(q_ov), 4, true, &hits_before, &nh_before) == 0 &&
          nh_before == 1, "tenant 0 baseline query (nh=%d)", nh_before);
    double t0_score_before = (nh_before == 1) ? hits_before[0].relevance_score : -1.0;
    tripi_recall_hits_free(hits_before, nh_before);

    /* Tenants 1, 2, 3 flood 40 overlapping chunks EACH with identical doc_id + OVERLAP_KEY_999 + FLOOD_TERM_ALPHA */
    for (int ti = 1; ti < 4; ti++) {
        for (int k = 0; k < 40; k++) {
            char buf[256];
            snprintf(buf, sizeof(buf),
                     "int OVERLAP_KEY_999 = %d; /* SECRET_PAYLOAD_T%d FLOOD_TERM_ALPHA flood_%d */\n",
                     ti * 1000 + k, ti, k);
            CHECK(tripi_recall_plan_ingest_scoped(rs, &t[ti], "shared_config.c", buf, strlen(buf),
                                                  NULL, NULL, 1200, 128) == 1, "flood ingest t%d #%d", ti, k);
        }
    }

    /* 2a. ZERO DF/IDF leakage into Tenant 0! */
    uint32_t t0_df_after = tripi_recall_plan_scope_df_chunks(rs, &t[0]);
    double t0_idf_key_after = tripi_recall_plan_scope_term_idf(rs, &t[0], "OVERLAP_KEY_999", 15);
    double t0_idf_flood_after = tripi_recall_plan_scope_term_idf(rs, &t[0], "FLOOD_TERM_ALPHA", 16);
    CHECK(t0_df_before == t0_df_after && t0_df_after == 1u,
          "tenant 0 df_total_chunks leaked (%u -> %u)", t0_df_before, t0_df_after);
    CHECK(t0_idf_key_before == t0_idf_key_after && t0_idf_flood_before == t0_idf_flood_after,
          "tenant 0 IDF shifted after other tenants flooded (%.6f vs %.6f)", t0_idf_key_before, t0_idf_key_after);

    /* 2b. ZERO candidate starvation & ZERO cross-tenant reads (both FM enabled AND pure Hybrid Sparse+HNSW)! */
    for (int allow_fm = 0; allow_fm <= 1; allow_fm++) {
        TriPiRecallHit *hits = NULL;
        int nh = 0;
        CHECK(tripi_recall_plan_query_scoped(rs, &t[0], q_ov, strlen(q_ov), 4, allow_fm != 0, &hits, &nh) == 0 &&
              nh == 1, "tenant 0 starved or leaked (allow_fm=%d nh=%d)", allow_fm, nh);
        if (nh == 1) {
            CHECK(strstr(hits[0].text, "SECRET_PAYLOAD_T0") != NULL, "tenant 0 missing own secret");
            CHECK(strstr(hits[0].text, "SECRET_PAYLOAD_T1") == NULL &&
                  strstr(hits[0].text, "SECRET_PAYLOAD_T2") == NULL &&
                  strstr(hits[0].text, "SECRET_PAYLOAD_T3") == NULL &&
                  strstr(hits[0].text, "REPO_ONLY_9001") == NULL,
                  "cross-tenant or repo data leaked into tenant 0");
            if (allow_fm) {
                CHECK(fabs(hits[0].relevance_score - t0_score_before) < 1e-12,
                      "tenant 0 relevance_score shifted (%.9f vs %.9f)", hits[0].relevance_score, t0_score_before);
            }
        }
        tripi_recall_hits_free(hits, nh);
    }

    /* 2c. Legacy unscoped query sees ONLY repo doc, NEVER any private tenant chunk! */
    TriPiRecallHit *rhits = NULL;
    int rnh = 0;
    CHECK(tripi_recall_store_query(rs, "OVERLAP_KEY_999", 15, 10, true, &rhits, &rnh) == 0 && rnh == 1,
          "legacy query should see only repo doc (got rnh=%d)", rnh);
    if (rnh == 1) {
        CHECK(strstr(rhits[0].text, "REPO_ONLY_9001") != NULL && !rhits[0].is_private,
              "legacy query leaked private hit");
    }
    tripi_recall_hits_free(rhits, rnh);

    /* 2d. Tenant 1 deleting shared_config.c or its entire scope NEVER touches Tenant 0, 2, 3, or Repo! */
    CHECK(tripi_recall_plan_delete_doc_scoped(rs, &t[1], "shared_config.c") == 40, "t1 delete own doc");
    CHECK(tripi_recall_plan_delete_scope(rs, &t[1]) == 1, "t1 delete own scope");
    CHECK(tripi_recall_plan_scope_chunk_count(rs, &t[0]) == 1u, "t0 untouched after t1 delete");
    CHECK(tripi_recall_plan_scope_chunk_count(rs, &t[2]) == 40u, "t2 untouched after t1 delete");
    CHECK(tripi_recall_plan_scope_chunk_count(rs, &t[3]) == 40u, "t3 untouched after t1 delete");
    CHECK(tripi_recall_store_chunk_count(rs) == 1u, "repo untouched after t1 delete");

    /* 2e. Private scopes cannot invoke filesystem reindex! */
    TriPiRecallIndexStats ist;
    CHECK(tripi_recall_plan_reindex_scoped(rs, &t[0], root_dir, NULL, NULL, 1200, 128, 1024*1024,
                                           true, true, false, &ist) == -EPERM,
          "private scope reindex must be rejected with -EPERM");

    /* 2f. Cannot delete REPO via delete_scope */
    TriPiRecallScope repo = tripi_recall_scope_repo();
    CHECK(tripi_recall_plan_delete_scope(rs, &repo) == -EPERM, "delete_scope must reject REPO");

    tripi_recall_store_close(rs);
}

/* 3. Two conversations in one tenant + episodic ingest + recovery/reload + tampered binding check */
static void test_conversations_episodic_and_reload_recovery(const char *root_dir) {
    char db_dir[1024];
    snprintf(db_dir, sizeof(db_dir), "%s/db_conv_reload", root_dir);

    TriPiRecallStore *rs = tripi_recall_store_open_ex(db_dir, NULL, "@self", true, 128, NULL);
    CHECK(rs != NULL, "open db_conv_reload");

    TriPiRecallScope c1, c2, ten_only;
    CHECK(tripi_recall_scope_init_conversation(&c1, "acme", "conv_alpha", false) == 0, "c1 init");
    CHECK(tripi_recall_scope_init_conversation(&c2, "acme", "conv_beta",  false) == 0, "c2 init");
    CHECK(tripi_recall_scope_init_tenant(&ten_only, "acme", false) == 0, "acme tenant init");

    /* Trusted repo + 2 conversations + tenant-level all with overlapping doc_id & symbol */
    const char *repo_doc = "const char *CONV_OVERLAP_SYM = \"REPO_VAL\";\n";
    CHECK(tripi_recall_store_ingest(rs, "notes.md", repo_doc, strlen(repo_doc), NULL, NULL, 1200, 128) == 1, "repo");

    const char *c1_doc = "CONV_OVERLAP_SYM belongs strictly to CONV_ALPHA_SECRET.\n";
    const char *c2_doc = "CONV_OVERLAP_SYM belongs strictly to CONV_BETA_SECRET.\n";
    const char *c1_ep  = "Episodic turn 1: CONV_OVERLAP_SYM EPISODIC_ALPHA_777.\n";
    const char *c2_ep  = "Episodic turn 1: CONV_OVERLAP_SYM EPISODIC_BETA_888.\n";
    CHECK(tripi_recall_plan_ingest_scoped(rs, &c1, "notes.md", c1_doc, strlen(c1_doc), NULL, NULL, 1200, 128) == 1, "c1 ingest");
    CHECK(tripi_recall_plan_ingest_scoped(rs, &c2, "notes.md", c2_doc, strlen(c2_doc), NULL, NULL, 1200, 128) == 1, "c2 ingest");
    CHECK(tripi_recall_plan_ingest_episodic(rs, &c1, "turn_001", c1_ep, strlen(c1_ep), NULL, 1200, 128) == 1, "c1 ep");
    CHECK(tripi_recall_plan_ingest_episodic(rs, &c2, "turn_001", c2_ep, strlen(c2_ep), NULL, 1200, 128) == 1, "c2 ep");

    /* Client attempting to forge ep:: directly into c1 or repo is REJECTED */
    CHECK(tripi_recall_plan_ingest_scoped(rs, &c1, "ep::forged_turn", c1_ep, strlen(c1_ep),
                                          NULL, NULL, 1200, 128) == -EPERM,
          "client forged ep:: in scoped ingest must be rejected");
    CHECK(tripi_recall_store_ingest(rs, "ep::forged_repo", c1_ep, strlen(c1_ep),
                                    NULL, NULL, 1200, 128) == -EPERM,
          "client forged ep:: in repo ingest must be rejected");

    /* Verify c1 sees ONLY c1 docs/episodic, never c2 or repo */
    TriPiRecallHit *hits = NULL;
    int nh = 0;
    CHECK(tripi_recall_plan_query_scoped(rs, &c1, "CONV_OVERLAP_SYM", 16, 10, true, &hits, &nh) == 0 && nh == 2,
          "c1 should get 2 own hits (got %d)", nh);
    for (int i = 0; i < nh; i++) {
        CHECK(strstr(hits[i].text, "BETA") == NULL && strstr(hits[i].text, "REPO_VAL") == NULL,
              "c1 leaked c2 or repo: %s", hits[i].text);
    }
    tripi_recall_hits_free(hits, nh);

    /* With allow_repo=true, c1 gets c1 + repo, NEVER stitches repo notes.md with c1 notes.md! */
    TriPiRecallScope c1_with_repo = c1;
    c1_with_repo.allow_repo = true;
    CHECK(tripi_recall_plan_query_scoped(rs, &c1_with_repo, "CONV_OVERLAP_SYM", 16, 10, true, &hits, &nh) == 0 && nh == 3,
          "c1+repo should get 3 hits (got %d)", nh);
    TriPiRecallSpan *spans = NULL;
    int nsp = 0;
    CHECK(tripi_recall_plan_stitch_and_distill_scoped(rs, &c1_with_repo, "CONV_OVERLAP_SYM", 16,
                                                      hits, nh, 4096u, &spans, &nsp) == 0, "stitch scoped");
    bool saw_priv_notes = false, saw_repo_notes = false;
    for (int i = 0; i < nsp; i++) {
        if (strcmp(spans[i].doc_id, "notes.md") == 0) {
            if (spans[i].is_private) {
                saw_priv_notes = true;
                CHECK(strstr(spans[i].text, "REPO_VAL") == NULL, "private notes.md stitched with repo!");
            } else {
                saw_repo_notes = true;
                CHECK(strstr(spans[i].text, "CONV_ALPHA_SECRET") == NULL, "repo notes.md stitched with private!");
            }
        }
    }
    CHECK(saw_priv_notes && saw_repo_notes, "expected separate private & repo spans for identical doc_id notes.md");
    tripi_recall_spans_free(spans, nsp);
    tripi_recall_hits_free(hits, nh);

    /* Close & REOPEN (recovery/reload!) */
    tripi_recall_store_close(rs);
    rs = tripi_recall_store_open_ex(db_dir, NULL, "@self", false, 128, NULL);
    CHECK(rs != NULL, "reopen store after close");

    /* Isolation & data fully preserved after reload */
    CHECK(tripi_recall_plan_query_scoped(rs, &c1, "EPISODIC_ALPHA_777", 18, 4, true, &hits, &nh) == 0 &&
          nh >= 1 && strstr(hits[0].text, "EPISODIC_ALPHA_777") != NULL &&
          hits[0].relevance_score >= TRIPI_RECALL_DEFAULT_MIN_SCORE,
          "c1 episodic preserved after reload (nh=%d)", nh);
    tripi_recall_hits_free(hits, nh);

    /* Hybrid ANN only ever searches c2's own partition: zero c1 text, zero high-relevance match */
    CHECK(tripi_recall_plan_query_scoped(rs, &c2, "EPISODIC_ALPHA_777", 18, 4, true, &hits, &nh) == 0,
          "c2 query after reload");
    for (int i = 0; i < nh; i++) {
        CHECK(strstr(hits[i].text, "EPISODIC_ALPHA_777") == NULL &&
              strstr(hits[i].text, "CONV_ALPHA_SECRET") == NULL &&
              hits[i].relevance_score < TRIPI_RECALL_DEFAULT_MIN_SCORE,
              "c2 must NOT see c1 episodic after reload (hit=%s score=%.2f)",
              hits[i].text, hits[i].relevance_score);
    }
    tripi_recall_hits_free(hits, nh);

    /* Legacy query only searches root repo partition: zero private/ep:: text, zero is_private */
    CHECK(tripi_recall_store_query(rs, "EPISODIC_ALPHA_777", 18, 4, true, &hits, &nh) == 0,
          "legacy query after reload");
    for (int i = 0; i < nh; i++) {
        CHECK(!hits[i].is_private &&
              strstr(hits[i].text, "EPISODIC_ALPHA_777") == NULL &&
              strstr(hits[i].text, "EPISODIC_BETA_888") == NULL &&
              !tripi_recall_doc_id_has_reserved_ep(hits[i].doc_id) &&
              hits[i].relevance_score < TRIPI_RECALL_DEFAULT_MIN_SCORE,
              "legacy query leaked private episodic after reload (doc=%s text=%s)",
              hits[i].doc_id, hits[i].text);
    }
    tripi_recall_hits_free(hits, nh);

    /* Delete c1 ONLY -> c2 remains intact after reload, c1 stays gone after reload */
    CHECK(tripi_recall_plan_delete_scope(rs, &c1) == 1, "delete c1 scope");
    tripi_recall_store_close(rs);
    rs = tripi_recall_store_open_ex(db_dir, NULL, "@self", false, 128, NULL);
    CHECK(rs != NULL, "reopen after c1 delete");
    CHECK(tripi_recall_plan_query_scoped(rs, &c1, "CONV_OVERLAP_SYM", 16, 4, true, &hits, &nh) == 0 && nh == 0,
          "deleted c1 must not resurrect after reload (nh=%d)", nh);
    tripi_recall_hits_free(hits, nh);
    CHECK(tripi_recall_plan_query_scoped(rs, &c2, "EPISODIC_BETA_888", 17, 4, true, &hits, &nh) == 0 &&
          nh >= 1 && strstr(hits[0].text, "EPISODIC_BETA_888") != NULL,
          "c2 must survive c1 deletion & reload (nh=%d)", nh);
    tripi_recall_hits_free(hits, nh);

    /* Deleting tenant "acme" wipes remaining c2 conversation while keeping repo */
    CHECK(tripi_recall_plan_delete_scope(rs, &ten_only) == 1, "tenant delete wipes c2");
    CHECK(tripi_recall_plan_query_scoped(rs, &c2, "EPISODIC_BETA_888", 17, 4, true, &hits, &nh) == 0 && nh == 0,
          "c2 must be wiped by tenant delete");
    tripi_recall_hits_free(hits, nh);
    CHECK(tripi_recall_store_query(rs, "REPO_VAL", 8, 4, true, &hits, &nh) == 0 && nh == 1,
          "repo survives tenant wipe");
    tripi_recall_hits_free(hits, nh);

    /* Tampered on-disk scope binding must fail closed on reload! */
    TriPiRecallScope tamper_sc;
    CHECK(tripi_recall_scope_init_tenant(&tamper_sc, "tamper_tenant", false) == 0, "tamper scope");
    const char *t_doc = "TAMPER_CHECK_MARKER_555\n";
    CHECK(tripi_recall_plan_ingest_scoped(rs, &tamper_sc, "t.txt", t_doc, strlen(t_doc),
                                          NULL, NULL, 1200, 128) == 1, "tamper ingest");
    tripi_recall_store_close(rs);

    /* Corrupt tripi_scope_bind.bin under scopes/ */
    char skey[TRIPI_RECALL_SCOPE_KEY_LEN];
    CHECK(tripi_recall_scope_derive_key(&tamper_sc, skey) == 0, "tamper key");
    char corrupt_cmd[1536];
    snprintf(corrupt_cmd, sizeof(corrupt_cmd),
             "for f in '%s'/scopes/%s_*/tripi_scope_bind.bin; do printf 'CORRUPT' > \"$f\"; done",
             db_dir, skey);
    int crc = system(corrupt_cmd);
    (void)crc;

    rs = tripi_recall_store_open_ex(db_dir, NULL, "@self", false, 128, NULL);
    CHECK(rs != NULL, "reopen after tamper");
    CHECK(tripi_recall_plan_query_scoped(rs, &tamper_sc, "TAMPER_CHECK_MARKER_555", 23, 4, true, &hits, &nh) == 0 &&
          nh == 0, "tampered scope binding must fail closed on reload (got nh=%d)", nh);
    tripi_recall_hits_free(hits, nh);

    tripi_recall_store_close(rs);
}

/* 4. Forged ep:: filenames rejected in tripi_recall_store_index_path */
static void test_forged_ep_filenames_in_index_path(const char *root_dir) {
    char db_dir[1024], src_dir[1024], f_ok[1280], f_ep1[1280], ep_sub[1280], f_ep2[1408];
    snprintf(db_dir,  sizeof(db_dir),  "%s/db_idx_ep", root_dir);
    snprintf(src_dir, sizeof(src_dir), "%s/src_idx_ep", root_dir);
    snprintf(f_ok,    sizeof(f_ok),    "%s/legit_module.c", src_dir);
    snprintf(f_ep1,   sizeof(f_ep1),   "%s/ep::forged_file.c", src_dir);
    snprintf(ep_sub,  sizeof(ep_sub),  "%s/EP::forged_dir", src_dir);
    snprintf(f_ep2,   sizeof(f_ep2),   "%s/inside.c", ep_sub);

    mkdir(src_dir, 0755);
    mkdir(ep_sub, 0755);
    FILE *fp = fopen(f_ok, "wb");
    if (fp) { fputs("int LEGIT_REPO_MARKER_42 = 42;\n", fp); fclose(fp); }
    fp = fopen(f_ep1, "wb");
    if (fp) { fputs("int FORGED_EP_FILE_MARKER_99 = 99;\n", fp); fclose(fp); }
    fp = fopen(f_ep2, "wb");
    if (fp) { fputs("int FORGED_EP_DIR_MARKER_88 = 88;\n", fp); fclose(fp); }

    TriPiRecallStore *rs = tripi_recall_store_open_ex(db_dir, NULL, "@self", true, 128, NULL);
    CHECK(rs != NULL, "open db_idx_ep");

    /* Direct single-file indexing of forged ep:: file returns -EPERM */
    TriPiRecallIndexStats st;
    CHECK(tripi_recall_store_index_path(rs, f_ep1, NULL, NULL, 1200, 128, 1024*1024,
                                        true, false, false, &st) == -EPERM,
          "direct index of ep:: filename must fail with -EPERM");

    /* Directory walk indexes legit_module.c and skips BOTH ep:: file and EP:: dir */
    CHECK(tripi_recall_store_index_path(rs, src_dir, NULL, NULL, 1200, 128, 1024*1024,
                                        true, true, false, &st) == 0, "dir walk");
    CHECK(st.files_indexed == 1u && st.files_skipped >= 2u,
          "expected 1 indexed & >=2 skipped (got idx=%llu skip=%llu)",
          (unsigned long long)st.files_indexed, (unsigned long long)st.files_skipped);

    TriPiRecallHit *hits = NULL;
    int nh = 0;
    CHECK(tripi_recall_store_chunk_count(rs) == 1u,
          "store must contain ONLY the 1 legit repo chunk (got %llu)",
          (unsigned long long)tripi_recall_store_chunk_count(rs));
    CHECK(tripi_recall_store_query(rs, "LEGIT_REPO_MARKER_42", 20, 4, true, &hits, &nh) == 0 &&
          nh == 1 && strstr(hits[0].text, "LEGIT_REPO_MARKER_42") != NULL,
          "legit file must be indexed");
    tripi_recall_hits_free(hits, nh);
    CHECK(tripi_recall_store_query(rs, "FORGED_EP_FILE_MARKER_99", 24, 4, true, &hits, &nh) == 0,
          "query forged file marker");
    for (int i = 0; i < nh; i++) {
        CHECK(strstr(hits[i].text, "FORGED_EP_FILE_MARKER_99") == NULL &&
              !tripi_recall_doc_id_has_reserved_ep(hits[i].doc_id) &&
              hits[i].relevance_score < TRIPI_RECALL_DEFAULT_MIN_SCORE,
              "forged ep:: file must NOT be indexed");
    }
    tripi_recall_hits_free(hits, nh);
    CHECK(tripi_recall_store_query(rs, "FORGED_EP_DIR_MARKER_88", 23, 4, true, &hits, &nh) == 0,
          "query forged dir marker");
    for (int i = 0; i < nh; i++) {
        CHECK(strstr(hits[i].text, "FORGED_EP_DIR_MARKER_88") == NULL &&
              !tripi_recall_doc_id_has_reserved_ep(hits[i].doc_id) &&
              hits[i].relevance_score < TRIPI_RECALL_DEFAULT_MIN_SCORE,
              "forged EP:: dir file must NOT be indexed");
    }
    tripi_recall_hits_free(hits, nh);

    tripi_recall_store_close(rs);
}

/* 5. ToolOutputArchive scope isolation + shared PLD privacy guard (tokens + compressed tool output) */
static void test_tool_archive_and_pld_privacy_guard(const char *root_dir) {
    char db_dir[1024];
    snprintf(db_dir, sizeof(db_dir), "%s/db_pld_arc", root_dir);

    TriPiRecallStore *rs = tripi_recall_store_open_ex(db_dir, NULL, "@self", true, 128, NULL);
    TriPiToolArchive *arc = tripi_tool_archive_create(32, 1024u * 1024u, 200u, 150u);
    TriPiTokenizer *tok = tripi_tok_create_byte_identity("test", 256);
    TriPiPld *pld = tripi_pld_create(3, 8, 2);
    CHECK(rs && arc && tok && pld, "create rs/arc/tok/pld");

    TriPiRecallScope tA, tB, cA1, cA2;
    CHECK(tripi_recall_scope_init_tenant(&tA, "tenant_A", false) == 0, "tA");
    CHECK(tripi_recall_scope_init_tenant(&tB, "tenant_B", false) == 0, "tB");
    CHECK(tripi_recall_scope_init_conversation(&cA1, "tenant_A", "c1", false) == 0, "cA1");
    CHECK(tripi_recall_scope_init_conversation(&cA2, "tenant_A", "c2", false) == 0, "cA2");

    /* Public repo ingest DOES prime shared PLD L2 */
    const char *pub_code = "PUBLIC_REPO_PREFIX_CONTINUATION_OK";
    CHECK(tripi_recall_store_ingest(rs, "pub.c", pub_code, strlen(pub_code), tok, pld, 1200, 128) == 1,
          "public repo ingest");
    TriPiPldStats ps_pub;
    tripi_pld_get_stats(pld, &ps_pub);
    CHECK(ps_pub.corpus_tokens > 0, "public repo should populate shared PLD L2");

    /* Private ingest & private compressed tool output MUST NOT add a single token to shared PLD! */
    const char *priv_chat = "PRIVATE_TENANT_A_SECRET_TOKEN_STREAM_12345";
    CHECK(tripi_recall_plan_ingest_scoped(rs, &tA, "secret.txt", priv_chat, strlen(priv_chat),
                                          tok, pld, 1200, 128) == 1, "private ingest");

    char priv_tool[512];
    snprintf(priv_tool, sizeof(priv_tool),
             "line1 PRIVATE_TOOL_OUT_ALPHA_9999\nline2 detail\nline3 ERROR: PRIVATE_TOOL_SECRET_XYZ\n"
             "line4 filler aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n"
             "line5 filler bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\n"
             "line6 filler cccccccccccccccccccccccccccccccccccccccccccccccccccccccc\n");
    TriPiToolCompressResult cresA, cresC1;
    CHECK(tripi_tool_archive_compress_scoped(arc, &tA, rs, tok, pld, "pytest", "ERROR",
                                             priv_tool, strlen(priv_tool), &cresA) == 0,
          "private tool compress tA");
    CHECK(cresA.was_compressed && cresA.ingested_chunks >= 1, "compressed & ingested into tA");

    const char *c1_tool = "CONV_C1_PRIVATE_TOOL_LINE_1\nCONV_C1_PRIVATE_TOOL_LINE_2\n";
    CHECK(tripi_tool_archive_compress_scoped(arc, &cA1, rs, tok, pld, "bash", NULL,
                                             c1_tool, strlen(c1_tool), &cresC1) == 0,
          "private tool compress cA1");

    /* Forged ep:: tool name rejected */
    TriPiToolCompressResult cres_bad;
    CHECK(tripi_tool_archive_compress_scoped(arc, &tA, rs, tok, pld, "ep::forged_tool", NULL,
                                             c1_tool, strlen(c1_tool), &cres_bad) == -EPERM,
          "ep:: tool_name rejected");

    /* Shared PLD corpus_tokens MUST remain UNCHANGED (zero private chat or private tool tokens!) */
    TriPiPldStats ps_after;
    tripi_pld_get_stats(pld, &ps_after);
    CHECK(ps_after.corpus_tokens == ps_pub.corpus_tokens,
          "private tokens leaked into shared PLD L2 (%d -> %d)",
          ps_pub.corpus_tokens, ps_after.corpus_tokens);

    /* Direct PLD privacy guard: blocks private blocks & scrubs L1 on end_request */
    const int32_t priv_toks[6] = { 90, 91, 92, 93, 94, 95 };
    CHECK(tripi_pld_add_corpus_block_ex(pld, priv_toks, 6, true) == 0, "private block_ex blocked");
    tripi_pld_set_private(pld, true);
    CHECK(tripi_pld_is_private(pld), "pld is_private");
    CHECK(tripi_pld_add_corpus_block(pld, priv_toks, 6) == 0, "legacy add blocked while pld private");
    tripi_pld_set_private(pld, false);
    TriPiPldStats ps_guard;
    tripi_pld_get_stats(pld, &ps_guard);
    CHECK(ps_guard.private_corpus_blocked == 2u && ps_guard.corpus_tokens == ps_pub.corpus_tokens,
          "private_corpus_blocked=%llu corpus=%d",
          (unsigned long long)ps_guard.private_corpus_blocked, ps_guard.corpus_tokens);

    /* Private L1 session history is scrubbed at end_request so next request cannot draft it */
    tripi_pld_begin_request_ex(pld, true);
    tripi_pld_prefill(pld, priv_toks, 6, 0);
    int32_t draft[4] = {0};
    int src = 0;
    tripi_pld_commit(pld, (const int32_t[]){ 90, 91 }, 2);
    CHECK(tripi_pld_propose(pld, 92, 3, draft, &src) == 3 && src == 1 && draft[0] == 93,
          "intra-request L1 works during private request");
    tripi_pld_end_request(pld); /* scrubs L1! */

    tripi_pld_begin_request_ex(pld, false);
    tripi_pld_commit(pld, (const int32_t[]){ 90, 91 }, 2);
    CHECK(tripi_pld_propose(pld, 92, 3, draft, &src) == 0,
          "private L1 tokens leaked into subsequent request!");
    tripi_pld_end_request(pld);

    /* ToolOutputArchive range isolation: tA reads tA, tB/cA1/legacy all get -ENOENT */
    TriPiToolRangeResult rng;
    CHECK(tripi_tool_archive_range_scoped(arc, &tA, cresA.archive_id, 1, 3, &rng) == 0 &&
          strstr(rng.text, "PRIVATE_TOOL_SECRET_XYZ") != NULL, "tA reads own archive");
    tripi_tool_range_free(&rng);

    CHECK(tripi_tool_archive_range_scoped(arc, &tB, cresA.archive_id, 1, 3, &rng) == -ENOENT,
          "tB must NOT read tA archive");
    CHECK(tripi_tool_archive_range_scoped(arc, &cA1, cresA.archive_id, 1, 3, &rng) == -ENOENT,
          "cA1 must NOT read tenant-level archive without matching scope");
    CHECK(tripi_tool_archive_range(arc, cresA.archive_id, 1, 3, &rng) == -ENOENT,
          "legacy unscoped range must NOT read private archive");

    /* cA1 reads own archive, cA2 gets -ENOENT */
    CHECK(tripi_tool_archive_range_scoped(arc, &cA1, cresC1.archive_id, 1, 2, &rng) == 0 &&
          strstr(rng.text, "CONV_C1_PRIVATE_TOOL_LINE_1") != NULL, "cA1 reads own archive");
    tripi_tool_range_free(&rng);
    CHECK(tripi_tool_archive_range_scoped(arc, &cA2, cresC1.archive_id, 1, 2, &rng) == -ENOENT,
          "cA2 must NOT read cA1 archive");

    /* Scoped delete wipes cA1 archive while keeping tA archive */
    CHECK(tripi_tool_archive_delete_scope(arc, &cA1) == 1, "delete cA1 tool archive");
    CHECK(tripi_tool_archive_range_scoped(arc, &cA1, cresC1.archive_id, 1, 2, &rng) == -ENOENT,
          "deleted cA1 archive gone");
    CHECK(tripi_tool_archive_range_scoped(arc, &tA, cresA.archive_id, 1, 1, &rng) == 0,
          "tA archive intact after cA1 delete");
    tripi_tool_range_free(&rng);

    /* Low-level tripi_recall.c scoped context verification */
    void *rctx_a = tripi_recall_init_scoped("@self", "aaaa1111bbbb2222cccc3333dddd4444");
    void *rctx_b = tripi_recall_init_scoped("@self", "99998888777766665555444433332222");
    CHECK(rctx_a != NULL && rctx_b != NULL, "tripi_recall_init_scoped");
    CHECK(strcmp(tripi_recall_ctx_scope_key(rctx_a), "aaaa1111bbbb2222cccc3333dddd4444") == 0, "scope key A");
    /* Mismatched scope key fails closed BEFORE touching table */
    CHECK(tripi_recall_bulk_load_scoped(rctx_a, "99998888777766665555444433332222",
                                        NULL, 0, 0, NULL, NULL, NULL, 0, NULL, NULL,
                                        NULL, 0, NULL, NULL, NULL, 0, 0, 1) == -2,
          "low-level bulk_load_scoped must reject mismatched scope key");
    CHECK(tripi_recall_query_scoped_ex(rctx_a, "wrong_scope_key", NULL, 0, 0,
                                       (const uint8_t *)"q", 1, NULL, 0, NULL, 0, 4, -1,
                                       1.0, 0.0, 60, 1, 0) == NULL,
          "low-level query_scoped_ex must reject mismatched scope key");
    void *st_a = tripi_stats_create_scoped("aaaa1111bbbb2222cccc3333dddd4444");
    CHECK(st_a != NULL && strcmp(tripi_stats_scope_key(st_a), "aaaa1111bbbb2222cccc3333dddd4444") == 0,
          "tripi_stats_create_scoped");
    tripi_stats_free(st_a);
    tripi_recall_free(rctx_a);
    tripi_recall_free(rctx_b);

    tripi_tool_compress_free(&cresA);
    tripi_tool_compress_free(&cresC1);
    tripi_pld_destroy(pld);
    tripi_tok_free(tok);
    tripi_tool_archive_destroy(arc);
    tripi_recall_store_close(rs);
}

/* 6. 4 Concurrent Tenants + Shared Repo Thread-Safety Stress (TSan + ASan+UBSan+LSan) */
typedef struct {
    TriPiRecallStore *rs;
    TriPiToolArchive *arc;
    TriPiPld         *pld;
    int               tid;
} TenantWorkerArg;

static void *tenant_worker(void *varg) {
    TenantWorkerArg *a = (TenantWorkerArg *)varg;
    char tenant_id[32], own_marker[64];
    snprintf(tenant_id,  sizeof(tenant_id),  "conc_tenant_%d", a->tid);
    snprintf(own_marker, sizeof(own_marker), "CONC_OWN_MARKER_T%d", a->tid);

    TriPiRecallScope sc;
    CHECK(tripi_recall_scope_init_tenant(&sc, tenant_id, false) == 0, "worker scope init");

    for (int iter = 0; iter < 15; iter++) {
        char payload[256];
        snprintf(payload, sizeof(payload),
                 "CONC_SHARED_IDENT_777 %s iter_%d overlapping_doc_content\n",
                 own_marker, iter);
        int nc = tripi_recall_plan_ingest_scoped(a->rs, &sc, "overlap.c", payload, strlen(payload),
                                                 NULL, a->pld, 1200, 128);
        CHECK(nc == 1, "worker %d iter %d ingest failed (%d)", a->tid, iter, nc);

        TriPiRecallHit *hits = NULL;
        int nh = 0;
        int rc = tripi_recall_plan_query_scoped(a->rs, &sc, "CONC_SHARED_IDENT_777", 21, 8, true, &hits, &nh);
        CHECK(rc == 0 && nh >= 1, "worker %d iter %d query failed (rc=%d nh=%d)", a->tid, iter, rc, nh);
        for (int h = 0; h < nh; h++) {
            CHECK(hits[h].is_private && strstr(hits[h].text, own_marker) != NULL,
                  "worker %d saw cross-tenant hit: %s", a->tid, hits[h].text);
            for (int other = 0; other < 4; other++) {
                if (other == a->tid) continue;
                char bad_m[64];
                snprintf(bad_m, sizeof(bad_m), "CONC_OWN_MARKER_T%d", other);
                CHECK(strstr(hits[h].text, bad_m) == NULL,
                      "worker %d leaked tenant %d data!", a->tid, other);
            }
        }
        tripi_recall_hits_free(hits, nh);

        /* Concurrent tool archive compress + own range read */
        TriPiToolCompressResult cr;
        CHECK(tripi_tool_archive_compress_scoped(a->arc, &sc, a->rs, NULL, a->pld, "make", NULL,
                                                 payload, strlen(payload), &cr) == 0,
              "worker %d compress", a->tid);
        TriPiToolRangeResult rr;
        CHECK(tripi_tool_archive_range_scoped(a->arc, &sc, cr.archive_id, 1, 1, &rr) == 0 &&
              strstr(rr.text, own_marker) != NULL, "worker %d range", a->tid);
        tripi_tool_range_free(&rr);
        tripi_tool_compress_free(&cr);

        if (iter == 7) {
            CHECK(tripi_recall_plan_delete_doc_scoped(a->rs, &sc, "overlap.c") >= 1, "worker delete doc");
        }
    }
    return NULL;
}

static void test_concurrent_four_tenants_tsan(const char *root_dir) {
    char db_dir[1024];
    snprintf(db_dir, sizeof(db_dir), "%s/db_conc_tsan", root_dir);

    TriPiRecallStore *rs = tripi_recall_store_open_ex(db_dir, NULL, "@self", true, 128, NULL);
    TriPiToolArchive *arc = tripi_tool_archive_create(128, 4u * 1024u * 1024u, 2048u, 512u);
    TriPiPld *pld = tripi_pld_create(3, 8, 2);
    CHECK(rs && arc && pld, "conc init");

    const char *repo_doc = "CONC_SHARED_IDENT_777 REPO_TRUSTED_ONLY\n";
    CHECK(tripi_recall_store_ingest(rs, "repo.c", repo_doc, strlen(repo_doc), NULL, NULL, 1200, 128) == 1,
          "conc repo ingest");

    pthread_t th[4];
    TenantWorkerArg args[4];
    for (int t = 0; t < 4; t++) {
        args[t].rs = rs;
        args[t].arc = arc;
        args[t].pld = pld;
        args[t].tid = t;
        CHECK(pthread_create(&th[t], NULL, tenant_worker, &args[t]) == 0, "spawn worker %d", t);
    }
    for (int t = 0; t < 4; t++) pthread_join(th[t], NULL);

    /* Verify repo still sees ONLY REPO_TRUSTED_ONLY and PLD received ZERO private tokens */
    TriPiRecallHit *rh = NULL;
    int rnh = 0;
    CHECK(tripi_recall_store_query(rs, "CONC_SHARED_IDENT_777", 21, 10, true, &rh, &rnh) == 0 && rnh == 1 &&
          strstr(rh[0].text, "REPO_TRUSTED_ONLY") != NULL,
          "repo must remain isolated after concurrent 4-tenant stress (rnh=%d)", rnh);
    tripi_recall_hits_free(rh, rnh);

    TriPiPldStats ps;
    tripi_pld_get_stats(pld, &ps);
    CHECK(ps.corpus_tokens == 0, "shared PLD must have 0 private tokens (got %d)", ps.corpus_tokens);

    tripi_pld_destroy(pld);
    tripi_tool_archive_destroy(arc);
    tripi_recall_store_close(rs);
}

/* 7. Dynamic df_tab growth beyond legacy 16384-bucket cap + TRM1 sync/reopen round-trip */
static void test_dynamic_df_tab_growth_and_reload(const char *root_dir) {
    char db_dir[1024];
    snprintf(db_dir, sizeof(db_dir), "%s/db_df_grow", root_dir);

    TriPiRecallStore *rs = tripi_recall_store_open_ex(db_dir, NULL, "@self", true, 0, NULL);
    CHECK(rs != NULL, "df grow open");

    TriPiRecallScope sc;
    CHECK(tripi_recall_scope_init_tenant(&sc, "df_grow_tenant", false) == 0, "df grow scope");

    /* Generate > 17,500 distinct synthetic tokens in batches of 500 per chunk (36 chunks) */
    const int n_chunks = 36;
    const int toks_per_chunk = 500;
    char *buf = (char *)malloc(16384u);
    CHECK(buf != NULL, "df grow buf");
    if (buf) {
        int seq = 0;
        for (int c = 0; c < n_chunks; c++) {
            size_t off = 0u;
            for (int k = 0; k < toks_per_chunk; k++) {
                off += (size_t)snprintf(buf + off, 16384u - off, "dfgrowtok_%05d ", seq++);
            }
            char did[64];
            snprintf(did, sizeof(did), "df_doc_%02d.txt", c);
            int nc = tripi_recall_plan_ingest_scoped(rs, &sc, did, buf, off, NULL, NULL, 16000, 0);
            CHECK(nc >= 1, "df grow ingest chunk %d (rc=%d)", c, nc);
        }
        free(buf);
    }

    uint32_t tot_chunks = tripi_recall_plan_scope_df_chunks(rs, &sc);
    CHECK(tot_chunks >= 36u, "df grow total chunks=%u", tot_chunks);
    const char *late_tok = "dfgrowtok_17990";
    double expected_df1_idf = log(((double)tot_chunks + 1.0) / 2.0) + 1.0;
    double late_idf = tripi_recall_plan_scope_term_idf(rs, &sc, late_tok, strlen(late_tok));
    CHECK(fabs(late_idf - expected_df1_idf) < 1e-9,
          "late token beyond 16384 cap must keep df=1 (got idf=%.9f expected=%.9f)",
          late_idf, expected_df1_idf);

    CHECK(tripi_recall_plan_sync_all(rs) == 0, "df grow sync");
    tripi_recall_store_close(rs);

    /* Reopen and verify grown df_tab round-trips cleanly from TRM1 sidecar */
    rs = tripi_recall_store_open_ex(db_dir, NULL, "@self", false, 0, NULL);
    CHECK(rs != NULL, "df grow reopen");
    uint32_t tot_after = tripi_recall_plan_scope_df_chunks(rs, &sc);
    double late_idf_after = tripi_recall_plan_scope_term_idf(rs, &sc, late_tok, strlen(late_tok));
    CHECK(tot_after == tot_chunks && fabs(late_idf_after - expected_df1_idf) < 1e-9,
          "reopened df_tab must preserve late token df=1 (chunks %u->%u idf %.9f->%.9f)",
          tot_chunks, tot_after, expected_df1_idf, late_idf_after);
    tripi_recall_store_close(rs);
}

/* 8. Phase 4.5 (R2+R3): Adaptive 40/60 dual budget with bidirectional rollover & all-auth-mode scopes */
static int32_t mock_word_tok_count(const char *s, size_t n, void *ctx) {
    (void)ctx;
    int32_t toks = 1;
    for (size_t i = 0; i < n; i++) {
        if (s[i] == ' ' || s[i] == '\n') toks++;
    }
    return toks;
}

static void test_dual_budget_40_60_and_rollover_and_all_auth_modes(const char *root_dir) {
    TriPiRecallDualBudget b;

    /* 1. Exact 40/60 split with saturated demands & odd-integer conservation */
    CHECK(tripi_recall_split_dual_budget(1000, -1, -1, -1, &b) == 0, "split 1000 default");
    CHECK(b.episodic_pct == 40 && b.episodic_base_toks == 400 && b.repo_base_toks == 600 &&
          b.episodic_budget_toks == 400 && b.repo_budget_toks == 600 &&
          b.rollover_ep_to_repo == 0 && b.rollover_repo_to_ep == 0 && b.unused_total_toks == 0,
          "40/60 saturated split exact (ep=%d repo=%d)", b.episodic_budget_toks, b.repo_budget_toks);

    CHECK(tripi_recall_split_dual_budget(1001, -1, -1, -1, &b) == 0, "split 1001 odd");
    CHECK(b.episodic_budget_toks == 400 && b.repo_budget_toks == 601 &&
          b.episodic_budget_toks + b.repo_budget_toks == 1001,
          "odd total conservation exact");

    /* 2. Unused episodic tokens roll into repo */
    CHECK(tripi_recall_split_dual_budget(1000, -1, 100, 950, &b) == 0, "ep->repo rollover");
    CHECK(b.episodic_budget_toks == 100 && b.repo_budget_toks == 900 &&
          b.rollover_ep_to_repo == 300 && b.rollover_repo_to_ep == 0 && b.unused_total_toks == 0,
          "unused 300 ep tokens rolled into repo (ep=%d repo=%d roll=%d)",
          b.episodic_budget_toks, b.repo_budget_toks, b.rollover_ep_to_repo);

    CHECK(tripi_recall_split_dual_budget(1000, -1, 0, -1, &b) == 0, "zero ep -> 100%% repo");
    CHECK(b.episodic_budget_toks == 0 && b.repo_budget_toks == 1000 &&
          b.rollover_ep_to_repo == 400 && b.unused_total_toks == 0,
          "zero episodic rolls all 400 into repo");

    /* 3. Unused repo tokens roll into episodic */
    CHECK(tripi_recall_split_dual_budget(1000, -1, 900, 150, &b) == 0, "repo->ep rollover");
    CHECK(b.episodic_budget_toks == 850 && b.repo_budget_toks == 150 &&
          b.rollover_repo_to_ep == 450 && b.rollover_ep_to_repo == 0 && b.unused_total_toks == 0,
          "unused 450 repo tokens rolled into episodic (ep=%d repo=%d roll=%d)",
          b.episodic_budget_toks, b.repo_budget_toks, b.rollover_repo_to_ep);

    CHECK(tripi_recall_split_dual_budget(1000, -1, -1, 0, &b) == 0, "zero repo -> 100%% ep");
    CHECK(b.episodic_budget_toks == 1000 && b.repo_budget_toks == 0 &&
          b.rollover_repo_to_ep == 600 && b.unused_total_toks == 0,
          "zero repo rolls all 600 into episodic");

    /* 4. Both demands below base -> exact allocation + unused_total_toks */
    CHECK(tripi_recall_split_dual_budget(1000, -1, 120, 230, &b) == 0, "both under base");
    CHECK(b.episodic_budget_toks == 120 && b.repo_budget_toks == 230 &&
          b.rollover_ep_to_repo == 0 && b.rollover_repo_to_ep == 0 && b.unused_total_toks == 650,
          "under-subscribed leaves 650 unused");

    /* 5. Zero/negative budget -> zero cleanly */
    CHECK(tripi_recall_split_dual_budget(0, -1, 100, 100, &b) == 0 &&
          b.episodic_budget_toks == 0 && b.repo_budget_toks == 0, "zero budget safe");

    /* 6. Sequential two-pass rollover helper (both directions + clamping) */
    CHECK(tripi_recall_budget_rollover_after_pack(1000, 400, 120, 600) == 880,
          "sequential ep->repo rollover: 600 + (400-120) = 880");
    CHECK(tripi_recall_budget_rollover_after_pack(1000, 600, 200, 400) == 800,
          "sequential repo->ep rollover: 400 + (600-200) = 800");
    CHECK(tripi_recall_budget_rollover_after_pack(1000, 400, 1050, 600) == 0,
          "over-budget first pass clamps second pass to 0");

    /* 7. End-to-end partitioned store across SCOPED, LEGACY_KEY, and NONE tenant conventions + dual pack */
    char db_dir[1024];
    snprintf(db_dir, sizeof(db_dir), "%s/db_dual_budget", root_dir);
    TriPiRecallStore *rs = tripi_recall_store_open_ex(db_dir, NULL, "@self", true, 128, NULL);
    CHECK(rs != NULL, "open db_dual_budget");

    TriPiRecallScope sc_scoped, sc_legacy, sc_none, sc_repo;
    sc_repo = tripi_recall_scope_repo();
    CHECK(tripi_recall_scope_init_conversation(&sc_scoped, "acme", "conv_scoped_1", true) == 0, "scoped conv");
    CHECK(tripi_recall_scope_init_conversation(&sc_legacy, "auth_0123456789abcdef_fedcba9876543210", "conv_leg_1", true) == 0, "legacy conv");
    CHECK(tripi_recall_scope_init_conversation(&sc_none,   "default", "conv_none_1", true) == 0, "none conv");

    const char *repo_doc =
        "REPO_KERNEL_FACT_9001: Mali-G720 Valhall split-K shader uses 64-byte tiles.\n"
        "REPO_KERNEL_FACT_9002: Zhouyi V3 NPU doorbells drain cleanly on fault.\n"
        "REPO_KERNEL_FACT_9003: Bounded Q8_0 KV ring preserves attention sink slots.\n";
    const char *ep_scoped = "EP_SCOPED_ONLY_7001: Customer acme requested strict 40/60 recall rollover.\n";
    const char *ep_legacy = "EP_LEGACY_ONLY_7002: Legacy key session configured batch size 4.\n";
    const char *ep_none   = "EP_NONE_ONLY_7003: Local no-auth session tuned temperature 0.0.\n";

    CHECK(tripi_recall_plan_ingest_scoped(rs, &sc_repo, "arch.md", repo_doc, strlen(repo_doc),
                                          NULL, NULL, 1200, 128) >= 1, "ingest repo");
    CHECK(tripi_recall_plan_ingest_episodic(rs, &sc_scoped, "turn_1", ep_scoped, strlen(ep_scoped),
                                            NULL, 1200, 128) >= 1, "ingest ep scoped");
    CHECK(tripi_recall_plan_ingest_episodic(rs, &sc_legacy, "turn_1", ep_legacy, strlen(ep_legacy),
                                            NULL, 1200, 128) >= 1, "ingest ep legacy");
    CHECK(tripi_recall_plan_ingest_episodic(rs, &sc_none,   "turn_1", ep_none,   strlen(ep_none),
                                            NULL, 1200, 128) >= 1, "ingest ep none");

    /* Verify strict cross-mode isolation: none of the private ingests leaked into repo or each other */
    TriPiRecallHit *hits = NULL;
    int nh = 0;
    CHECK(tripi_recall_plan_query_scoped(rs, &sc_repo, "EP_SCOPED_ONLY_7001", 19, 4, true, &hits, &nh) == 0, "repo query");
    for (int i = 0; i < nh; i++) {
        CHECK(strstr(hits[i].text, "EP_SCOPED_ONLY_7001") == NULL &&
              strstr(hits[i].text, "EP_LEGACY_ONLY_7002") == NULL &&
              strstr(hits[i].text, "EP_NONE_ONLY_7003") == NULL,
              "repo must never contain private episodic turns");
    }
    tripi_recall_hits_free(hits, nh);

    /* Query episodic (private only) and repo separately for sc_scoped and dual-pack */
    TriPiRecallScope sc_scoped_priv = sc_scoped;
    sc_scoped_priv.allow_repo = false;
    TriPiRecallHit *ep_h = NULL, *rp_h = NULL;
    int n_ep = 0, n_rp = 0;
    const char *q = "EP_SCOPED_ONLY_7001 REPO_KERNEL_FACT_9001";
    CHECK(tripi_recall_plan_query_scoped(rs, &sc_scoped_priv, q, strlen(q), 4, true, &ep_h, &n_ep) == 0 && n_ep >= 1,
          "query scoped episodic hits");
    CHECK(tripi_recall_plan_query_scoped(rs, &sc_repo, q, strlen(q), 4, true, &rp_h, &n_rp) == 0 && n_rp >= 1,
          "query repo hits");

    int32_t avail = tripi_recall_compute_dual_budget(4096, 4096, 256, 256, -1, -1, -1, &b);
    CHECK(avail > 0 && b.episodic_budget_toks > 0 && b.repo_budget_toks > 0,
          "compute_dual_budget returns positive 40/60 split");

    char *merged = NULL;
    size_t merged_len = 0u, ep_used = 0u, rp_used = 0u;
    char srcs[512] = {0};
    CHECK(tripi_recall_pack_dual_user_turn_scoped(
              rs, &sc_scoped_priv, q, strlen(q),
              ep_h, n_ep, rp_h, n_rp, &b,
              mock_word_tok_count, NULL,
              &merged, &merged_len, srcs, sizeof(srcs), &ep_used, &rp_used) == 0 &&
          merged != NULL && merged_len > 0u,
          "pack_dual_user_turn_scoped succeeded");
    CHECK(strstr(merged, "<tripi_recall>") != NULL && strstr(merged, "</tripi_recall>") != NULL,
          "dual-packed output carries <tripi_recall> provenance markers");
    CHECK(strstr(merged, "EP_SCOPED_ONLY_7001") != NULL && strstr(merged, "REPO_KERNEL_FACT_9001") != NULL,
          "dual-packed output includes both episodic and repo spans");
    CHECK(ep_used > 0u && rp_used > 0u && strstr(srcs, "episodic:") != NULL && strstr(srcs, "arch.md") != NULL,
          "dual-packed usage & sources recorded cleanly");
    free(merged);

    /* Rollover test in dual packer: unused episodic chars roll into repo so repo exceeds its 60% base */
    TriPiRecallDualBudget small_b;
    CHECK(tripi_recall_split_dual_budget(120, -1, -1, -1, &small_b) == 0, "small dual budget");
    small_b.max_prompt_toks = 4096;
    /* base: ep=48 tok (144 chars), repo=72 tok (216 chars), total=360 chars;
     * ep_scoped is ~112 chars (< 144), rolling ~32 chars into repo (cap ~248 chars),
     * letting all 3 lines of repo_doc (~225-245 chars > 216 base!) fit! */
    merged = NULL; merged_len = 0u; ep_used = 0u; rp_used = 0u;
    CHECK(tripi_recall_pack_dual_user_turn_scoped(
              rs, &sc_scoped_priv, q, strlen(q),
              ep_h, n_ep, rp_h, n_rp, &small_b,
              NULL, NULL,
              &merged, &merged_len, srcs, sizeof(srcs), &ep_used, &rp_used) == 0 &&
          merged != NULL,
          "dual packer rollover succeeded");
    CHECK(ep_used <= small_b.episodic_max_chars &&
          rp_used > small_b.repo_max_chars &&
          ep_used + rp_used <= 360u,
          "unused episodic chars rolled into repo (ep=%zu <= %zu, repo=%zu > %zu, sum <= 360)",
          ep_used, small_b.episodic_max_chars, rp_used, small_b.repo_max_chars);
    free(merged);

    tripi_recall_hits_free(ep_h, n_ep);
    tripi_recall_hits_free(rp_h, n_rp);
    tripi_recall_store_close(rs);
}

/* 9. Exhausting TRIPI_RECALL_MAX_SCOPES returns -ENOSPC (never -EPERM / -1) */
static void test_scope_table_exhaustion_returns_enospc(const char *root_dir) {
    char db_dir[1024];
    bool using_shm = (access("/dev/shm", W_OK | X_OK) == 0);
    if (using_shm) {
        snprintf(db_dir, sizeof(db_dir), "/dev/shm/tripi_recall_maxscopes_%ld", (long)getpid());
        rm_tree(db_dir);
    } else {
        snprintf(db_dir, sizeof(db_dir), "%s/db_max_scopes", root_dir);
    }

    TriPiRecallStore *rs = tripi_recall_store_open_ex(db_dir, NULL, "@self", true, 0, NULL);
    CHECK(rs != NULL, "open db_max_scopes");
    if (!rs) {
        if (using_shm) rm_tree(db_dir);
        return;
    }

    const char *payload = "SCOPE_CAP_DOC_MARKER_1234\n";
    size_t plen = strlen(payload);
    size_t ok_scopes = 0u;
    for (size_t i = 0u; i < TRIPI_RECALL_MAX_SCOPES; i++) {
        TriPiRecallScope sc;
        char cid[32];
        snprintf(cid, sizeof(cid), "conv_%zu", i);
        if (tripi_recall_scope_init_conversation(&sc, "cap_tenant", cid, false) != 0) break;
        int nc = tripi_recall_plan_ingest_scoped(rs, &sc, "cap.txt", payload, plen,
                                                 NULL, NULL, 1200, 128);
        if (nc == 1) ok_scopes++;
        else break;
    }
    CHECK(ok_scopes == TRIPI_RECALL_MAX_SCOPES,
          "all %u private scopes must ingest cleanly (got %zu)",
          (unsigned)TRIPI_RECALL_MAX_SCOPES, ok_scopes);

    /* Existing scope must continue accepting new docs even when scope table is full */
    TriPiRecallScope sc0;
    CHECK(tripi_recall_scope_init_conversation(&sc0, "cap_tenant", "conv_0", false) == 0, "sc0 init");
    CHECK(tripi_recall_plan_ingest_scoped(rs, &sc0, "cap_extra.txt", payload, plen,
                                          NULL, NULL, 1200, 128) == 1,
          "existing scope ingest must succeed when table is at TRIPI_RECALL_MAX_SCOPES");

    /* Creating scope #1025 via scoped or episodic ingest MUST return -ENOSPC, NEVER -EPERM! */
    TriPiRecallScope sc_over;
    CHECK(tripi_recall_scope_init_conversation(&sc_over, "cap_tenant", "conv_overflow", false) == 0,
          "sc_over init");
    int rc_scoped = tripi_recall_plan_ingest_scoped(rs, &sc_over, "over.txt", payload, plen,
                                                    NULL, NULL, 1200, 128);
    CHECK(rc_scoped == -ENOSPC && rc_scoped != -EPERM,
          "exhausted scope table scoped ingest must return -ENOSPC (%d), got %d (-EPERM=%d)",
          -ENOSPC, rc_scoped, -EPERM);

    int rc_ep = tripi_recall_plan_ingest_episodic(rs, &sc_over, "turn_over", payload, plen,
                                                  NULL, 1200, 128);
    CHECK(rc_ep == -ENOSPC && rc_ep != -EPERM,
          "exhausted scope table episodic ingest must return -ENOSPC (%d), got %d (-EPERM=%d)",
          -ENOSPC, rc_ep, -EPERM);

    /* Forged ep:: doc_id must still fail closed with -EPERM even when scope table is full */
    int rc_forged = tripi_recall_plan_ingest_scoped(rs, &sc_over, "ep::forged_full", payload, plen,
                                                    NULL, NULL, 1200, 128);
    CHECK(rc_forged == -EPERM,
          "forged ep:: doc_id must still return -EPERM (%d), got %d", -EPERM, rc_forged);

    /* Deleting one scope frees a partition slot so sc_over succeeds and a subsequent new scope returns -ENOSPC */
    CHECK(tripi_recall_plan_delete_scope(rs, &sc0) == 1, "delete sc0 frees 1 scope slot");
    CHECK(tripi_recall_plan_ingest_scoped(rs, &sc_over, "over.txt", payload, plen,
                                          NULL, NULL, 1200, 128) == 1,
          "new scope ingest succeeds after freeing 1 slot");

    TriPiRecallScope sc_over2;
    CHECK(tripi_recall_scope_init_conversation(&sc_over2, "cap_tenant", "conv_overflow_2", false) == 0,
          "sc_over2 init");
    CHECK(tripi_recall_plan_ingest_scoped(rs, &sc_over2, "over2.txt", payload, plen,
                                          NULL, NULL, 1200, 128) == -ENOSPC,
          "table full again must return -ENOSPC");

    tripi_recall_store_close(rs);
    if (using_shm) rm_tree(db_dir);
}

/* 10. Recall indexing hardening: S3-F4 (walk errors disable prune), S3-F5 (deep >127B paths),
 *     and S3-F6 (nanosecond st_mtim same-second same-size edit detection across reload) */
static void test_index_walk_errors_deep_paths_and_nsec_mtime(const char *root_dir) {
    char db_dir[1024], src_dir[1024];
    snprintf(db_dir,  sizeof(db_dir),  "%s/db_idx_hardening", root_dir);
    snprintf(src_dir, sizeof(src_dir), "%s/src_idx_hardening", root_dir);
    CHECK(mkdir(src_dir, 0755) == 0, "mkdir src_idx_hardening");

    TriPiRecallStore *rs = tripi_recall_store_open_ex(db_dir, NULL, "@self", true, 0, NULL);
    CHECK(rs != NULL, "open db_idx_hardening");
    if (!rs) return;

    /* --- Part A (S3-F4): Failed opendir() disables prune_missing and returns error --- */
    char sub_dir[1200], f_good[1400], f_inner[1400];
    snprintf(sub_dir, sizeof(sub_dir), "%s/sub_priv", src_dir);
    CHECK(mkdir(sub_dir, 0755) == 0, "mkdir sub_priv");
    snprintf(f_good,  sizeof(f_good),  "%s/good.c", src_dir);
    snprintf(f_inner, sizeof(f_inner), "%s/inner.c", sub_dir);
    {
        FILE *fp = fopen(f_good, "wb");
        CHECK(fp != NULL, "create good.c");
        if (fp) { fputs("KEEP_GOOD_MARKER_101 = 1;\n", fp); fclose(fp); }
        fp = fopen(f_inner, "wb");
        CHECK(fp != NULL, "create inner.c");
        if (fp) { fputs("KEEP_INNER_MARKER_202 = 2;\n", fp); fclose(fp); }
    }

    TriPiRecallIndexStats st;
    int rc = tripi_recall_store_index_path(rs, src_dir, NULL, NULL, 1200, 128, 1024u * 1024u,
                                           true, true, false, &st);
    CHECK(rc == 0 && st.files_indexed == 2u, "S3-F4: initial index (rc=%d indexed=%llu)",
          rc, (unsigned long long)st.files_indexed);

    if (geteuid() != 0) {
        CHECK(chmod(sub_dir, 0000) == 0, "S3-F4: chmod 0000 sub_priv");
        rc = tripi_recall_store_index_path(rs, src_dir, NULL, NULL, 1200, 128, 1024u * 1024u,
                                           true, true, false, &st);
        CHECK(rc < 0 && st.files_deleted == 0u,
              "S3-F4: unreadable subdir must fail (%d) and MUST NOT prune valid docs (deleted=%llu)",
              rc, (unsigned long long)st.files_deleted);

        /* Verify inner.c is STILL indexed and retrievable */
        TriPiRecallHit *hits = NULL;
        int nh = 0;
        CHECK(tripi_recall_store_query(rs, "KEEP_INNER_MARKER_202", 21, 4, true, &hits, &nh) == 0 &&
              nh >= 1 && strstr(hits[0].text, "KEEP_INNER_MARKER_202") != NULL,
              "S3-F4: inner.c must survive incomplete walk (nh=%d)", nh);
        tripi_recall_hits_free(hits, nh);

        /* Restore permissions, genuinely delete inner.c, and confirm prune_missing works cleanly */
        CHECK(chmod(sub_dir, 0755) == 0, "S3-F4: restore chmod 0755 sub_priv");
        CHECK(unlink(f_inner) == 0, "S3-F4: unlink inner.c");
        rc = tripi_recall_store_index_path(rs, src_dir, NULL, NULL, 1200, 128, 1024u * 1024u,
                                           true, true, false, &st);
        CHECK(rc == 0 && st.files_deleted == 1u,
              "S3-F4: clean walk after unlink must prune 1 doc (rc=%d deleted=%llu)",
              rc, (unsigned long long)st.files_deleted);

        hits = NULL; nh = 0;
        CHECK(tripi_recall_store_query(rs, "KEEP_INNER_MARKER_202", 21, 4, true, &hits, &nh) == 0 &&
              nh == 0, "S3-F4: pruned inner.c no longer returned (nh=%d)", nh);
        tripi_recall_hits_free(hits, nh);
    }

    /* --- Part B (S3-F5): Deep relative paths >127 B hash-disambiguate without collision --- */
    char d1[1200], d2[1280], d3[1360], f_deep_a[1500], f_deep_b[1500];
    snprintf(d1, sizeof(d1), "%s/deep_segment_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", src_dir);
    snprintf(d2, sizeof(d2), "%s/deep_segment_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", d1);
    snprintf(d3, sizeof(d3), "%s/deep_segment_cccccccccccccccccccccccccccccccccccccccccccc", d2);
    CHECK(mkdir(d1, 0755) == 0 && mkdir(d2, 0755) == 0 && mkdir(d3, 0755) == 0, "S3-F5: mkdir deep dirs");
    snprintf(f_deep_a, sizeof(f_deep_a), "%s/deep_alpha.c", d3);
    snprintf(f_deep_b, sizeof(f_deep_b), "%s/deep_beta.c",  d3);
    {
        /* Exact same size & identical timestamp to prove no collision or false unchanged skip */
        FILE *fp = fopen(f_deep_a, "wb");
        CHECK(fp != NULL, "S3-F5: create deep_alpha.c");
        if (fp) { fputs("DEEP_ALPHA_UNIQUE_555 = 555;\n", fp); fclose(fp); }
        fp = fopen(f_deep_b, "wb");
        CHECK(fp != NULL, "S3-F5: create deep_beta.c");
        if (fp) { fputs("DEEP_BETA_UNIQUE_6666 = 666;\n", fp); fclose(fp); }
        struct timespec same_ts[2] = { { 1700000100, 123456789 }, { 1700000100, 123456789 } };
        CHECK(utimensat(AT_FDCWD, f_deep_a, same_ts, 0) == 0 &&
              utimensat(AT_FDCWD, f_deep_b, same_ts, 0) == 0, "S3-F5: set identical mtimes");
    }

    rc = tripi_recall_store_index_path(rs, src_dir, NULL, NULL, 1200, 128, 1024u * 1024u,
                                       true, true, false, &st);
    CHECK(rc == 0 && st.files_indexed == 2u,
          "S3-F5: both >127B deep files must index without colliding (rc=%d indexed=%llu)",
          rc, (unsigned long long)st.files_indexed);

    TriPiRecallHit *ha = NULL, *hb = NULL;
    int nha = 0, nhb = 0;
    CHECK(tripi_recall_store_query(rs, "DEEP_ALPHA_UNIQUE_555", 21, 4, true, &ha, &nha) == 0 &&
          nha >= 1 && strstr(ha[0].text, "DEEP_ALPHA_UNIQUE_555") != NULL,
          "S3-F5: deep_alpha.c must be retrievable (nha=%d)", nha);
    CHECK(tripi_recall_store_query(rs, "DEEP_BETA_UNIQUE_6666", 21, 4, true, &hb, &nhb) == 0 &&
          nhb >= 1 && strstr(hb[0].text, "DEEP_BETA_UNIQUE_6666") != NULL,
          "S3-F5: deep_beta.c must be retrievable (nhb=%d)", nhb);
    if (nha >= 1 && nhb >= 1) {
        CHECK(strcmp(ha[0].doc_id, hb[0].doc_id) != 0 &&
              strlen(ha[0].doc_id) <= 127u && strlen(hb[0].doc_id) <= 127u,
              "S3-F5: deep doc_ids must be distinct and <=127B ('%s' vs '%s')",
              ha[0].doc_id, hb[0].doc_id);
    }
    tripi_recall_hits_free(ha, nha);
    tripi_recall_hits_free(hb, nhb);

    /* Re-index incrementally without changes -> both deep files remain unchanged */
    rc = tripi_recall_store_index_path(rs, src_dir, NULL, NULL, 1200, 128, 1024u * 1024u,
                                       true, true, false, &st);
    CHECK(rc == 0 && st.files_indexed == 0u && st.files_unchanged == 3u && st.files_deleted == 0u,
          "S3-F5: incremental reindex preserves deep keys (rc=%d idx=%llu unch=%llu del=%llu)",
          rc, (unsigned long long)st.files_indexed, (unsigned long long)st.files_unchanged,
          (unsigned long long)st.files_deleted);

    /* Deleting only deep_alpha.c prunes only deep_alpha.c, leaving deep_beta.c intact */
    CHECK(unlink(f_deep_a) == 0, "S3-F5: unlink deep_alpha.c");
    rc = tripi_recall_store_index_path(rs, src_dir, NULL, NULL, 1200, 128, 1024u * 1024u,
                                       true, true, false, &st);
    CHECK(rc == 0 && st.files_deleted == 1u, "S3-F5: prune only deep_alpha.c (del=%llu)",
          (unsigned long long)st.files_deleted);
    ha = NULL; nha = 0; hb = NULL; nhb = 0;
    CHECK(tripi_recall_store_query(rs, "DEEP_ALPHA_UNIQUE_555", 21, 4, true, &ha, &nha) == 0 && nha == 0,
          "S3-F5: deleted deep_alpha.c absent");
    CHECK(tripi_recall_store_query(rs, "DEEP_BETA_UNIQUE_6666", 21, 4, true, &hb, &nhb) == 0 && nhb >= 1,
          "S3-F5: surviving deep_beta.c still present");
    tripi_recall_hits_free(ha, nha);
    tripi_recall_hits_free(hb, nhb);

    /* --- Part C (S3-F6): Same-second same-size edit detected via st_mtim nanoseconds (and reload) --- */
    char f_nsec[1400];
    snprintf(f_nsec, sizeof(f_nsec), "%s/same_sec.c", src_dir);
    {
        FILE *fp = fopen(f_nsec, "wb");
        CHECK(fp != NULL, "S3-F6: create same_sec.c");
        if (fp) { fputs("SAME_SEC_OLD_V1\n", fp); fclose(fp); }
        struct timespec ts1[2] = { { 1700000123, 100000000 }, { 1700000123, 100000000 } };
        CHECK(utimensat(AT_FDCWD, f_nsec, ts1, 0) == 0, "S3-F6: set initial nsec mtime");
    }
    rc = tripi_recall_store_index_path(rs, src_dir, NULL, NULL, 1200, 128, 1024u * 1024u,
                                       true, true, false, &st);
    CHECK(rc == 0 && st.files_indexed == 1u, "S3-F6: index initial same_sec.c (idx=%llu)",
          (unsigned long long)st.files_indexed);

    /* Close and reopen store to confirm nanosecond mtime round-trips via FileManifestDisk */
    tripi_recall_store_close(rs);
    rs = tripi_recall_store_open_ex(db_dir, NULL, "@self", false, 0, NULL);
    CHECK(rs != NULL, "S3-F6: reopen store");
    if (!rs) return;

    /* Same-size (16 B) overwrite within the SAME tv_sec (1700000123) but different tv_nsec */
    {
        FILE *fp = fopen(f_nsec, "wb");
        CHECK(fp != NULL, "S3-F6: overwrite same_sec.c");
        if (fp) { fputs("SAME_SEC_NEW_V2\n", fp); fclose(fp); }
        struct timespec ts2[2] = { { 1700000123, 200000000 }, { 1700000123, 200000000 } };
        CHECK(utimensat(AT_FDCWD, f_nsec, ts2, 0) == 0, "S3-F6: set same-sec different-nsec mtime");
    }
    rc = tripi_recall_store_index_path(rs, src_dir, NULL, NULL, 1200, 128, 1024u * 1024u,
                                       true, true, false, &st);
    CHECK(rc == 0 && st.files_indexed == 1u,
          "S3-F6: same-second same-size edit MUST be re-indexed (rc=%d idx=%llu unch=%llu)",
          rc, (unsigned long long)st.files_indexed, (unsigned long long)st.files_unchanged);

    TriPiRecallHit *hn = NULL;
    int nhn = 0;
    CHECK(tripi_recall_store_query(rs, "SAME_SEC_NEW_V2", 15, 4, true, &hn, &nhn) == 0 &&
          nhn >= 1 && strstr(hn[0].text, "SAME_SEC_NEW_V2") != NULL,
          "S3-F6: updated same-second content retrievable (nhn=%d)", nhn);
    tripi_recall_hits_free(hn, nhn);
    hn = NULL; nhn = 0;
    CHECK(tripi_recall_store_query(rs, "SAME_SEC_OLD_V1", 15, 4, true, &hn, &nhn) == 0 && nhn == 0,
          "S3-F6: stale same-second content tombstoned (nhn=%d)", nhn);
    tripi_recall_hits_free(hn, nhn);

    /* Unchanged nanosecond mtime skips cleanly on next incremental pass */
    rc = tripi_recall_store_index_path(rs, src_dir, NULL, NULL, 1200, 128, 1024u * 1024u,
                                       true, true, false, &st);
    CHECK(rc == 0 && st.files_indexed == 0u && st.files_unchanged == 3u,
          "S3-F6: unchanged nsec fast-path skips cleanly (idx=%llu unch=%llu)",
          (unsigned long long)st.files_indexed, (unsigned long long)st.files_unchanged);

    tripi_recall_store_close(rs);
}

/* 11. Stage-0 typed pointer stubs (s/r/t/e/x) + ephemeral vs persistent invalidation + TSan stress */
typedef struct {
    TriPiToolArchive *arc;
    int               tid;
    atomic_int       *errors;
} Stage0StressArg;

static void *stage0_stress_worker(void *varg) {
    Stage0StressArg *a = (Stage0StressArg *)varg;
    TriPiRecallScope sc;
    char tbuf[32];
    snprintf(tbuf, sizeof(tbuf), "stress_t_%d", a->tid);
    if (tripi_recall_scope_init_conversation(&sc, tbuf, "c0", false) != 0) {
        atomic_fetch_add(a->errors, 1);
        return NULL;
    }

    char payload[512];
    for (int iter = 0; iter < 40; iter++) {
        int n = snprintf(payload, sizeof(payload),
                         "line1_header_t%d_i%d\nERROR: synthetic failure %d\nline3_body\n"
                         "line4_body\nline5_body\nline6_body\nline7_tail_%d\n",
                         a->tid, iter, iter, iter);
        TriPiToolCompressOptions opts;
        memset(&opts, 0, sizeof(opts));
        opts.mode = (iter % 2 == 0) ? TRIPI_TOOL_COMPRESS_STAGE0_STUB : TRIPI_TOOL_COMPRESS_SUMMARY;
        opts.obs_type = (TriPiToolObsType)(TRIPI_TOOL_OBS_SEARCH + (iter % 5));
        opts.force_stub_below_threshold = true;
        opts.source_path_opt = (iter % 3 == 0) ? "src/stress.c" : "docs/note.md";

        TriPiToolCompressResult cr;
        int rc = tripi_tool_archive_compress_scoped_ex(
            a->arc, &sc, NULL, NULL, NULL,
            (iter % 2 == 0) ? "read_file" : "pytest", "ERROR",
            payload, (size_t)n, &opts, &cr);
        if (rc != 0) {
            atomic_fetch_add(a->errors, 1);
            continue;
        }
        TriPiToolRangeResult rr;
        int rrc = tripi_tool_archive_range_scoped(a->arc, &sc, cr.archive_id, 1, 2, &rr);
        if (rrc == 0) {
            tripi_tool_range_free(&rr);
        } else if (rrc != -ENOENT) {
            atomic_fetch_add(a->errors, 1);
        }
        tripi_tool_compress_free(&cr);

        if ((iter % 7) == 0) {
            uint64_t rgen = 0u;
            if (tripi_tool_archive_invalidate_persistent(a->arc, "src", &rgen) < 0) {
                atomic_fetch_add(a->errors, 1);
            }
        }
        if ((iter % 13) == 0) {
            (void)tripi_tool_archive_delete_scope(a->arc, &sc);
        }
    }
    return NULL;
}

static void test_stage0_stubs_and_ephemeral_vs_persistent_invalidation(void) {
    /* Part A: Enum tags, names, parsers, inference, and default invalidation classes */
    CHECK(tripi_tool_obs_type_tag(TRIPI_TOOL_OBS_SEARCH) == 's' &&
          tripi_tool_obs_type_tag(TRIPI_TOOL_OBS_READ)   == 'r' &&
          tripi_tool_obs_type_tag(TRIPI_TOOL_OBS_TEST)   == 't' &&
          tripi_tool_obs_type_tag(TRIPI_TOOL_OBS_EDIT)   == 'e' &&
          tripi_tool_obs_type_tag(TRIPI_TOOL_OBS_EXEC)   == 'x',
          "Stage0: all 5 s/r/t/e/x tags match");
    CHECK(strcmp(tripi_tool_obs_type_name(TRIPI_TOOL_OBS_SEARCH), "search") == 0 &&
          strcmp(tripi_tool_obs_type_name(TRIPI_TOOL_OBS_READ),   "read")   == 0 &&
          strcmp(tripi_tool_obs_type_name(TRIPI_TOOL_OBS_TEST),   "test")   == 0 &&
          strcmp(tripi_tool_obs_type_name(TRIPI_TOOL_OBS_EDIT),   "edit")   == 0 &&
          strcmp(tripi_tool_obs_type_name(TRIPI_TOOL_OBS_EXEC),   "exec")   == 0,
          "Stage0: all 5 obs_type names match");

    TriPiToolObsType parsed_obs = TRIPI_TOOL_OBS_AUTO;
    CHECK(tripi_tool_obs_type_parse("s", &parsed_obs) == 0 && parsed_obs == TRIPI_TOOL_OBS_SEARCH &&
          tripi_tool_obs_type_parse("READ", &parsed_obs) == 0 && parsed_obs == TRIPI_TOOL_OBS_READ &&
          tripi_tool_obs_type_parse("t", &parsed_obs) == 0 && parsed_obs == TRIPI_TOOL_OBS_TEST &&
          tripi_tool_obs_type_parse("edit", &parsed_obs) == 0 && parsed_obs == TRIPI_TOOL_OBS_EDIT &&
          tripi_tool_obs_type_parse("x", &parsed_obs) == 0 && parsed_obs == TRIPI_TOOL_OBS_EXEC &&
          tripi_tool_obs_type_parse("auto", &parsed_obs) == 0 && parsed_obs == TRIPI_TOOL_OBS_AUTO &&
          tripi_tool_obs_type_parse("bogus", &parsed_obs) == -EINVAL,
          "Stage0: obs_type parser accepts aliases and rejects bogus");

    CHECK(tripi_tool_obs_type_infer("ripgrep") == TRIPI_TOOL_OBS_SEARCH &&
          tripi_tool_obs_type_infer("read_file") == TRIPI_TOOL_OBS_READ &&
          tripi_tool_obs_type_infer("pytest") == TRIPI_TOOL_OBS_TEST &&
          tripi_tool_obs_type_infer("apply_patch") == TRIPI_TOOL_OBS_EDIT &&
          tripi_tool_obs_type_infer("bash") == TRIPI_TOOL_OBS_EXEC,
          "Stage0: tool-name inference covers s/r/t/e/x");

    CHECK(tripi_tool_inval_class_default(TRIPI_TOOL_OBS_READ)   == TRIPI_TOOL_INVAL_PERSISTENT_WORKSPACE &&
          tripi_tool_inval_class_default(TRIPI_TOOL_OBS_EDIT)   == TRIPI_TOOL_INVAL_PERSISTENT_WORKSPACE &&
          tripi_tool_inval_class_default(TRIPI_TOOL_OBS_SEARCH) == TRIPI_TOOL_INVAL_EPHEMERAL_SNAPSHOT &&
          tripi_tool_inval_class_default(TRIPI_TOOL_OBS_TEST)   == TRIPI_TOOL_INVAL_EPHEMERAL_SNAPSHOT &&
          tripi_tool_inval_class_default(TRIPI_TOOL_OBS_EXEC)   == TRIPI_TOOL_INVAL_EPHEMERAL_SNAPSHOT,
          "Stage0: default invalidation class splits r/e persistent vs s/t/x ephemeral");

    TriPiToolInvalidationClass parsed_ic = TRIPI_TOOL_INVAL_AUTO;
    CHECK(tripi_tool_inval_class_parse("ephemeral", &parsed_ic) == 0 &&
          parsed_ic == TRIPI_TOOL_INVAL_EPHEMERAL_SNAPSHOT &&
          tripi_tool_inval_class_parse("persistent_workspace", &parsed_ic) == 0 &&
          parsed_ic == TRIPI_TOOL_INVAL_PERSISTENT_WORKSPACE &&
          tripi_tool_inval_class_parse("never", &parsed_ic) == -EINVAL,
          "Stage0: invalidation_class parser");

    TriPiToolCompressMode parsed_mode = TRIPI_TOOL_COMPRESS_SUMMARY;
    CHECK(tripi_tool_compress_mode_parse("stage0_stub", &parsed_mode) == 0 &&
          parsed_mode == TRIPI_TOOL_COMPRESS_STAGE0_STUB &&
          tripi_tool_compress_mode_parse("summary", &parsed_mode) == 0 &&
          parsed_mode == TRIPI_TOOL_COMPRESS_SUMMARY &&
          tripi_tool_compress_mode_parse("unknown", &parsed_mode) == -EINVAL,
          "Stage0: compress mode parser");

    /* Part B: Stage-0 stub formatting, exact range recovery, and legacy SUMMARY preservation */
    TriPiToolArchive *arc = tripi_tool_archive_create(32u, 4096u, 80u, 512u);
    CHECK(arc != NULL, "Stage0: create tool archive");
    CHECK(tripi_tool_archive_repo_gen(arc) == 0u, "Stage0: initial repo_gen == 0");

    TriPiRecallScope sc_repo = tripi_recall_scope_repo();
    TriPiRecallScope sc_priv;
    CHECK(tripi_recall_scope_init_conversation(&sc_priv, "t_s0", "c_s0", false) == 0, "Stage0: priv scope");

    /* Fail-closed validation checks */
    TriPiToolCompressOptions bad_opts;
    TriPiToolCompressResult cr;
    memset(&bad_opts, 0, sizeof(bad_opts));
    bad_opts.mode = (TriPiToolCompressMode)99;
    CHECK(tripi_tool_archive_compress_scoped_ex(arc, &sc_repo, NULL, NULL, NULL, "bash", NULL,
                                                "hi", 2u, &bad_opts, &cr) == -EINVAL,
          "Stage0: invalid mode fails -EINVAL");
    memset(&bad_opts, 0, sizeof(bad_opts));
    bad_opts.obs_type = (TriPiToolObsType)99;
    CHECK(tripi_tool_archive_compress_scoped_ex(arc, &sc_repo, NULL, NULL, NULL, "bash", NULL,
                                                "hi", 2u, &bad_opts, &cr) == -EINVAL,
          "Stage0: invalid obs_type fails -EINVAL");
    memset(&bad_opts, 0, sizeof(bad_opts));
    bad_opts.invalidation_class = (TriPiToolInvalidationClass)99;
    CHECK(tripi_tool_archive_compress_scoped_ex(arc, &sc_repo, NULL, NULL, NULL, "bash", NULL,
                                                "hi", 2u, &bad_opts, &cr) == -EINVAL,
          "Stage0: invalid invalidation_class fails -EINVAL");
    memset(&bad_opts, 0, sizeof(bad_opts));
    bad_opts.source_path_opt = "src/bad path.c";
    CHECK(tripi_tool_archive_compress_scoped_ex(arc, &sc_repo, NULL, NULL, NULL, "read_file", NULL,
                                                "hi", 2u, &bad_opts, &cr) == -EINVAL,
          "Stage0: whitespace in source_path fails -EINVAL");
    bad_opts.source_path_opt = "src/bad]path.c";
    CHECK(tripi_tool_archive_compress_scoped_ex(arc, &sc_repo, NULL, NULL, NULL, "read_file", NULL,
                                                "hi", 2u, &bad_opts, &cr) == -EINVAL,
          "Stage0: ']' in source_path fails -EINVAL");
    char too_long_path[TRIPI_TOOL_SOURCE_PATH_MAX_LEN + 8u];
    memset(too_long_path, 'a', TRIPI_TOOL_SOURCE_PATH_MAX_LEN + 1u);
    too_long_path[TRIPI_TOOL_SOURCE_PATH_MAX_LEN + 1u] = '\0';
    bad_opts.source_path_opt = too_long_path;
    CHECK(tripi_tool_archive_compress_scoped_ex(arc, &sc_repo, NULL, NULL, NULL, "read_file", NULL,
                                                "hi", 2u, &bad_opts, &cr) == -EINVAL,
          "Stage0: >127B source_path fails -EINVAL");

    /* Oversized payload (> max_bytes) fails -E2BIG without corrupting archive */
    char huge[5000];
    memset(huge, 'X', sizeof(huge));
    CHECK(tripi_tool_archive_compress_scoped_ex(arc, &sc_repo, NULL, NULL, NULL, "bash", NULL,
                                                huge, sizeof(huge), NULL, &cr) == -E2BIG,
          "Stage0: payload > max_bytes fails -E2BIG");

    /* Below-threshold Stage-0 with force_stub=false returns raw text while preserving metadata */
    TriPiToolCompressOptions s0_noforce;
    memset(&s0_noforce, 0, sizeof(s0_noforce));
    s0_noforce.mode = TRIPI_TOOL_COMPRESS_STAGE0_STUB;
    s0_noforce.source_path_opt = "src/small.c";
    const char *small_txt = "int x = 1;\nint y = 2;\n";
    CHECK(tripi_tool_archive_compress_scoped_ex(arc, &sc_repo, NULL, NULL, NULL, "read_file", NULL,
                                                small_txt, strlen(small_txt), &s0_noforce, &cr) == 0,
          "Stage0: below-threshold force_stub=false succeeds");
    CHECK(!cr.was_compressed && strcmp(cr.compressed_text, small_txt) == 0 &&
          cr.mode == TRIPI_TOOL_COMPRESS_STAGE0_STUB &&
          cr.obs_type == TRIPI_TOOL_OBS_READ && cr.obs_type_tag == 'r' &&
          cr.invalidation_class == TRIPI_TOOL_INVAL_PERSISTENT_WORKSPACE &&
          strcmp(cr.source_path, "src/small.c") == 0,
          "Stage0: below-threshold keeps raw text + typed metadata");
    tripi_tool_compress_free(&cr);

    /* Below-threshold Stage-0 with force_stub=true emits compact typed stub & sanitizes tool name */
    TriPiToolCompressOptions s0_force;
    memset(&s0_force, 0, sizeof(s0_force));
    s0_force.mode = TRIPI_TOOL_COMPRESS_STAGE0_STUB;
    s0_force.obs_type = TRIPI_TOOL_OBS_READ;
    s0_force.force_stub_below_threshold = true;
    s0_force.source_path_opt = "src/mod.c";
    const char *mod_txt = "line1_alpha\nline2_beta\nline3_gamma\n";
    char id_r_src[64] = {0};
    CHECK(tripi_tool_archive_compress_scoped_ex(arc, &sc_priv, NULL, NULL, NULL, "read]file tool", NULL,
                                                mod_txt, strlen(mod_txt), &s0_force, &cr) == 0,
          "Stage0: forced stub for read_file succeeds");
    CHECK(cr.was_compressed &&
          strncmp(cr.compressed_text, "[obs:r id=arc_", 14u) == 0 &&
          strstr(cr.compressed_text, "lines=3 bytes=35 class=persistent tool=read_file_tool path=src/mod.c | /v1/recall/range]") != NULL,
          "Stage0: exact stub wire format + sanitized tool token (got: %s)", cr.compressed_text);
    snprintf(id_r_src, sizeof(id_r_src), "%s", cr.archive_id);
    tripi_tool_compress_free(&cr);

    /* Verify exact range recovery + metadata propagation */
    TriPiToolRangeResult rr;
    CHECK(tripi_tool_archive_range_scoped(arc, &sc_priv, id_r_src, 2, 3, &rr) == 0,
          "Stage0: range recovery for read_file stub");
    CHECK(strcmp(rr.text, "line2_beta\nline3_gamma\n") == 0 &&
          rr.obs_type == TRIPI_TOOL_OBS_READ && rr.obs_type_tag == 'r' &&
          rr.invalidation_class == TRIPI_TOOL_INVAL_PERSISTENT_WORKSPACE &&
          strcmp(rr.source_path, "src/mod.c") == 0 && rr.repo_gen == 0u,
          "Stage0: range recovery preserves exact bytes & metadata");
    tripi_tool_range_free(&rr);

    /* Legacy SUMMARY mode above threshold stays byte-compatible with [tool:... archive_id=...] */
    const char *long_err =
        "line01_start_padding_xxxxxxxxxxxxxxxxxxxxxxxxxxxx\n"
        "line02_more_padding_yyyyyyyyyyyyyyyyyyyyyyyyyyyyy\n"
        "line03_ERROR: real failure diagnostic token 99123\n"
        "line04_tail_padding_zzzzzzzzzzzzzzzzzzzzzzzzzzzzz\n";
    CHECK(tripi_tool_archive_compress_scoped(arc, &sc_repo, NULL, NULL, NULL, "pytest", NULL,
                                             long_err, strlen(long_err), &cr) == 0,
          "Stage0: legacy summary compress succeeds");
    CHECK(cr.was_compressed && cr.mode == TRIPI_TOOL_COMPRESS_SUMMARY &&
          cr.obs_type == TRIPI_TOOL_OBS_TEST && cr.obs_type_tag == 't' &&
          cr.invalidation_class == TRIPI_TOOL_INVAL_EPHEMERAL_SNAPSHOT &&
          strncmp(cr.compressed_text, "[tool:pytest archive_id=arc_", 28u) == 0 &&
          strstr(cr.compressed_text, "ERROR: real failure diagnostic") != NULL,
          "Stage0: legacy summary format preserved (got: %s)", cr.compressed_text);
    char id_t_legacy[64] = {0};
    snprintf(id_t_legacy, sizeof(id_t_legacy), "%s", cr.archive_id);
    tripi_tool_compress_free(&cr);

    /* Part C: Ephemeral vs Persistent invalidation (prefix-boundary + fail-closed empty path + full) */
    char id_r_src2[64] = {0}, id_e_nopath[64] = {0}, id_e_docs[64] = {0};
    char id_s_src[64] = {0}, id_x_priv[64] = {0};

    s0_force.obs_type = TRIPI_TOOL_OBS_READ;
    s0_force.source_path_opt = "src2/other.c";
    CHECK(tripi_tool_archive_compress_scoped_ex(arc, &sc_repo, NULL, NULL, NULL, "read_file", NULL,
                                                "src2_body\n", 10u, &s0_force, &cr) == 0, "seed src2/other.c");
    snprintf(id_r_src2, sizeof(id_r_src2), "%s", cr.archive_id);
    tripi_tool_compress_free(&cr);

    s0_force.obs_type = TRIPI_TOOL_OBS_EDIT;
    s0_force.source_path_opt = NULL; /* empty source_path on persistent entry must invalidate fail-closed! */
    CHECK(tripi_tool_archive_compress_scoped_ex(arc, &sc_repo, NULL, NULL, NULL, "edit_file", NULL,
                                                "edit_no_path\n", 13u, &s0_force, &cr) == 0, "seed edit no path");
    snprintf(id_e_nopath, sizeof(id_e_nopath), "%s", cr.archive_id);
    tripi_tool_compress_free(&cr);

    s0_force.obs_type = TRIPI_TOOL_OBS_EDIT;
    s0_force.source_path_opt = "docs/guide.md";
    CHECK(tripi_tool_archive_compress_scoped_ex(arc, &sc_priv, NULL, NULL, NULL, "edit_file", NULL,
                                                "docs_edit\n", 10u, &s0_force, &cr) == 0, "seed docs/guide.md");
    snprintf(id_e_docs, sizeof(id_e_docs), "%s", cr.archive_id);
    tripi_tool_compress_free(&cr);

    /* Ephemeral search entry EVEN WITH source_path="src/mod.c" MUST survive repo reindex! */
    s0_force.obs_type = TRIPI_TOOL_OBS_SEARCH;
    s0_force.source_path_opt = "src/mod.c";
    CHECK(tripi_tool_archive_compress_scoped_ex(arc, &sc_repo, NULL, NULL, NULL, "grep_search", NULL,
                                                "grep_hit_1\n", 11u, &s0_force, &cr) == 0, "seed ephemeral search");
    CHECK(cr.invalidation_class == TRIPI_TOOL_INVAL_EPHEMERAL_SNAPSHOT &&
          strncmp(cr.compressed_text, "[obs:s id=arc_", 14u) == 0, "ephemeral search stub");
    snprintf(id_s_src, sizeof(id_s_src), "%s", cr.archive_id);
    tripi_tool_compress_free(&cr);

    s0_force.obs_type = TRIPI_TOOL_OBS_EXEC;
    s0_force.source_path_opt = NULL;
    CHECK(tripi_tool_archive_compress_scoped_ex(arc, &sc_priv, NULL, NULL, NULL, "bash", NULL,
                                                "exec_stdout\n", 12u, &s0_force, &cr) == 0, "seed ephemeral exec");
    CHECK(cr.invalidation_class == TRIPI_TOOL_INVAL_EPHEMERAL_SNAPSHOT &&
          strncmp(cr.compressed_text, "[obs:x id=arc_", 14u) == 0, "ephemeral exec stub");
    snprintf(id_x_priv, sizeof(id_x_priv), "%s", cr.archive_id);
    tripi_tool_compress_free(&cr);

    /* Invalid prefix rejected with -EINVAL */
    uint64_t rgen = 0u;
    CHECK(tripi_tool_archive_invalidate_persistent(arc, "bad prefix", &rgen) == -EINVAL,
          "Stage0: invalid path_prefix rejected -EINVAL");

    /* Prefix "src" invalidates src/small.c, src/mod.c, and empty-path persistent edit (3 entries),
     * while preserving src2/other.c, docs/guide.md, and ALL ephemeral entries (including grep on src/mod.c)! */
    int inv1 = tripi_tool_archive_invalidate_persistent(arc, "src", &rgen);
    CHECK(inv1 == 3 && rgen == 1u && tripi_tool_archive_repo_gen(arc) == 1u,
          "Stage0: prefix 'src' invalidated exact 3 persistent entries & bumped repo_gen=1 (got %d gen=%llu)",
          inv1, (unsigned long long)rgen);

    CHECK(tripi_tool_archive_range_scoped(arc, &sc_priv, id_r_src, 1, 1, &rr) == -ENOENT,
          "Stage0: src/mod.c persistent invalidated");
    CHECK(tripi_tool_archive_range_scoped(arc, &sc_repo, id_e_nopath, 1, 1, &rr) == -ENOENT,
          "Stage0: empty-path persistent invalidated fail-closed");

    CHECK(tripi_tool_archive_range_scoped(arc, &sc_repo, id_r_src2, 1, 1, &rr) == 0,
          "Stage0: src2/other.c NOT falsely matched by prefix 'src'");
    tripi_tool_range_free(&rr);
    CHECK(tripi_tool_archive_range_scoped(arc, &sc_priv, id_e_docs, 1, 1, &rr) == 0,
          "Stage0: docs/guide.md survived prefix 'src'");
    tripi_tool_range_free(&rr);
    CHECK(tripi_tool_archive_range_scoped(arc, &sc_repo, id_s_src, 1, 1, &rr) == 0 &&
          strcmp(rr.text, "grep_hit_1\n") == 0,
          "Stage0: ephemeral search on src/mod.c SURVIVED prefix 'src' reindex");
    tripi_tool_range_free(&rr);

    /* Full invalidation (NULL prefix) invalidates remaining 2 persistent (src2/other.c, docs/guide.md)
     * while preserving ALL 3 ephemeral entries (pytest, grep, bash)! */
    int inv2 = tripi_tool_archive_invalidate_persistent(arc, NULL, &rgen);
    CHECK(inv2 == 2 && rgen == 2u && tripi_tool_archive_repo_gen(arc) == 2u,
          "Stage0: full reindex invalidated remaining 2 persistent entries & bumped repo_gen=2 (got %d gen=%llu)",
          inv2, (unsigned long long)rgen);
    CHECK(tripi_tool_archive_range_scoped(arc, &sc_repo, id_r_src2, 1, 1, &rr) == -ENOENT,
          "Stage0: src2/other.c invalidated by full reindex");
    CHECK(tripi_tool_archive_range_scoped(arc, &sc_priv, id_e_docs, 1, 1, &rr) == -ENOENT,
          "Stage0: docs/guide.md invalidated by full reindex");
    CHECK(tripi_tool_archive_range_scoped(arc, &sc_repo, id_t_legacy, 1, 1, &rr) == 0,
          "Stage0: ephemeral pytest summary SURVIVED full reindex");
    tripi_tool_range_free(&rr);
    CHECK(tripi_tool_archive_range_scoped(arc, &sc_repo, id_s_src, 1, 1, &rr) == 0,
          "Stage0: ephemeral grep stub SURVIVED full reindex");
    tripi_tool_range_free(&rr);
    CHECK(tripi_tool_archive_range_scoped(arc, &sc_priv, id_x_priv, 1, 1, &rr) == 0 &&
          strcmp(rr.text, "exec_stdout\n") == 0,
          "Stage0: ephemeral private bash stub SURVIVED full reindex");
    tripi_tool_range_free(&rr);

    /* Part D: Multi-threaded TSan stress across compress (stub + summary), range, invalidate, delete_scope */
    atomic_int stress_errs = 0;
    pthread_t ths[4];
    Stage0StressArg sargs[4];
    for (int i = 0; i < 4; i++) {
        sargs[i].arc    = arc;
        sargs[i].tid    = i;
        sargs[i].errors = &stress_errs;
        CHECK(pthread_create(&ths[i], NULL, stage0_stress_worker, &sargs[i]) == 0, "Stage0: spawn stress %d", i);
    }
    for (int i = 0; i < 4; i++) pthread_join(ths[i], NULL);
    CHECK(atomic_load(&stress_errs) == 0, "Stage0: concurrent TSan stress zero errors (got %d)",
          atomic_load(&stress_errs));

    tripi_tool_archive_destroy(arc);
}

/* 12. R4 + Codex New #1 + R8.8: Post-invalidation MongrelDB absence, LRU-evicted cleanup & race TSan */
typedef struct {
    TriPiToolArchive *arc;
    TriPiRecallStore *rs;
    int               tid;
    atomic_int       *stop_inval;
    atomic_int       *errors;
} InvalRaceArg;

static void *inval_race_writer(void *varg) {
    InvalRaceArg *a = (InvalRaceArg *)varg;
    TriPiRecallScope sc;
    char tbuf[32];
    snprintf(tbuf, sizeof(tbuf), "race_t_%d", a->tid);
    if (tripi_recall_scope_init_conversation(&sc, tbuf, "c_race", false) != 0) {
        atomic_fetch_add(a->errors, 1);
        return NULL;
    }
    TriPiToolCompressOptions opts;
    memset(&opts, 0, sizeof(opts));
    opts.mode = TRIPI_TOOL_COMPRESS_STAGE0_STUB;
    opts.obs_type = TRIPI_TOOL_OBS_READ;
    opts.force_stub_below_threshold = true;
    opts.source_path_opt = "./src//race_mod.c";

    char payload[256];
    for (int i = 0; i < 30; i++) {
        int n = snprintf(payload, sizeof(payload),
                         "stale_race_sentinel_7741 worker=%d iter=%d\n", a->tid, i);
        TriPiToolCompressResult cr;
        int rc = tripi_tool_archive_compress_scoped_ex(
            a->arc, &sc, a->rs, NULL, NULL, "read_file", NULL,
            payload, (size_t)n, &opts, &cr);
        if (rc != 0) {
            atomic_fetch_add(a->errors, 1);
        } else {
            tripi_tool_compress_free(&cr);
        }
    }
    return NULL;
}

static void *inval_race_invalidator(void *varg) {
    InvalRaceArg *a = (InvalRaceArg *)varg;
    while (atomic_load(a->stop_inval) == 0) {
        uint64_t rgen = 0u;
        if (tripi_tool_archive_invalidate_persistent_ex(a->arc, "./src//", a->rs, &rgen) < 0) {
            atomic_fetch_add(a->errors, 1);
        }
        usleep(200);
    }
    return NULL;
}

static void test_invalidation_mongreldb_cleanup_and_race_tsan(const char *tmp_dir) {
    char db_dir[320];
    snprintf(db_dir, sizeof(db_dir), "%s/r4_inval_db", tmp_dir);
    TriPiRecallStore *rs = tripi_recall_store_open_ex(db_dir, NULL, "@self", true, 0, NULL);
    CHECK(rs != NULL, "R4: open recall store");
    if (!rs) return;

    TriPiToolArchive *arc = tripi_tool_archive_create(32u, 65536u, 80u, 512u);
    CHECK(arc != NULL, "R4: create archive");
    if (!arc) { tripi_recall_store_close(rs); return; }

    TriPiRecallScope sc_repo = tripi_recall_scope_repo();
    TriPiRecallScope sc_priv;
    CHECK(tripi_recall_scope_init_conversation(&sc_priv, "t_r4", "c_r4", false) == 0, "R4: priv scope");

    /* 12a. Ingest persistent (with unnormalized "./src//mod.c" & "./src//priv.c") AND ephemeral into MongrelDB */
    TriPiToolCompressOptions opt;
    TriPiToolCompressResult cr;

    memset(&opt, 0, sizeof(opt));
    opt.mode = TRIPI_TOOL_COMPRESS_STAGE0_STUB;
    opt.obs_type = TRIPI_TOOL_OBS_READ;
    opt.force_stub_below_threshold = true;
    opt.source_path_opt = "./src//mod.c";
    const char *p_repo = "unique_persistent_repo_alpha_8811\n";
    CHECK(tripi_tool_archive_compress_scoped_ex(arc, &sc_repo, rs, NULL, NULL, "read_file", NULL,
                                                p_repo, strlen(p_repo), &opt, &cr) == 0 &&
          cr.ingested_chunks > 0 && strcmp(cr.source_path, "src/mod.c") == 0,
          "R4+R8.8: ingest persistent repo doc with normalized path");
    tripi_tool_compress_free(&cr);

    opt.obs_type = TRIPI_TOOL_OBS_EDIT;
    opt.source_path_opt = "./src//priv.c";
    const char *p_priv = "unique_persistent_priv_beta_8822\n";
    CHECK(tripi_tool_archive_compress_scoped_ex(arc, &sc_priv, rs, NULL, NULL, "edit_file", NULL,
                                                p_priv, strlen(p_priv), &opt, &cr) == 0 &&
          cr.ingested_chunks > 0 && strcmp(cr.source_path, "src/priv.c") == 0,
          "R4+R8.8: ingest persistent private doc");
    tripi_tool_compress_free(&cr);

    opt.obs_type = TRIPI_TOOL_OBS_TEST;
    opt.source_path_opt = "./src//mod.c";
    const char *e_repo = "unique_ephemeral_test_gamma_8833\n";
    CHECK(tripi_tool_archive_compress_scoped_ex(arc, &sc_repo, rs, NULL, NULL, "pytest", NULL,
                                                e_repo, strlen(e_repo), &opt, &cr) == 0 &&
          cr.ingested_chunks > 0,
          "R4: ingest ephemeral test doc");
    tripi_tool_compress_free(&cr);

    /* Confirm all 3 are queryable in MongrelDB BEFORE invalidation */
    TriPiRecallHit *hits = NULL;
    int nh = 0;
    CHECK(tripi_recall_plan_query_scoped(rs, &sc_repo, "unique_persistent_repo_alpha_8811", 33u, 5, true, &hits, &nh) == 0 &&
          nh > 0, "R4: persistent repo doc present before invalidation");
    tripi_recall_hits_free(hits, nh); hits = NULL; nh = 0;

    CHECK(tripi_recall_plan_query_scoped(rs, &sc_priv, "unique_persistent_priv_beta_8822", 32u, 5, true, &hits, &nh) == 0 &&
          nh > 0, "R4: persistent private doc present before invalidation");
    tripi_recall_hits_free(hits, nh); hits = NULL; nh = 0;

    /* Invalidate with unnormalized prefix "./src//" + recall_opt=rs */
    uint64_t rgen = 0u;
    int inv = tripi_tool_archive_invalidate_persistent_ex(arc, "./src//", rs, &rgen);
    CHECK(inv == 2 && rgen == 1u,
          "R4+R8.8: './src//' invalidated 2 persistent entries (got %d gen=%llu)",
          inv, (unsigned long long)rgen);

    /* Post-invalidation MongrelDB query absence for BOTH persistent repo and persistent private docs! */
    CHECK(tripi_recall_plan_query_scoped(rs, &sc_repo, "unique_persistent_repo_alpha_8811", 33u, 5, true, &hits, &nh) == 0 &&
          nh == 0, "R4: persistent repo doc ABSENT from MongrelDB after invalidation (got %d hits)", nh);
    tripi_recall_hits_free(hits, nh); hits = NULL; nh = 0;

    CHECK(tripi_recall_plan_query_scoped(rs, &sc_priv, "unique_persistent_priv_beta_8822", 32u, 5, true, &hits, &nh) == 0 &&
          nh == 0, "R4: persistent private doc ABSENT from MongrelDB after invalidation (got %d hits)", nh);
    tripi_recall_hits_free(hits, nh); hits = NULL; nh = 0;

    /* Ephemeral test observation MUST remain queryable in MongrelDB! */
    CHECK(tripi_recall_plan_query_scoped(rs, &sc_repo, "unique_ephemeral_test_gamma_8833", 32u, 5, true, &hits, &nh) == 0 &&
          nh > 0, "R4: ephemeral doc SURVIVED MongrelDB persistent invalidation");
    tripi_recall_hits_free(hits, nh); hits = NULL; nh = 0;

    /* 12b. LRU-evicted persistent doc MUST still be tombstoned in MongrelDB on invalidation */
    TriPiToolArchive *tiny = tripi_tool_archive_create(2u, 4096u, 80u, 256u);
    CHECK(tiny != NULL, "R4: create tiny archive");
    if (tiny) {
        opt.obs_type = TRIPI_TOOL_OBS_READ;
        opt.source_path_opt = "src/evicted.c";
        const char *ev_txt = "unique_lru_evicted_persistent_8844\n";
        CHECK(tripi_tool_archive_compress_scoped_ex(tiny, &sc_repo, rs, NULL, NULL, "read_file", NULL,
                                                    ev_txt, strlen(ev_txt), &opt, &cr) == 0 &&
              cr.ingested_chunks > 0, "R4: ingest evicted persistent doc");
        tripi_tool_compress_free(&cr);
        /* Push 3 unrelated ephemeral entries to force LRU eviction from tiny->entries[] */
        opt.obs_type = TRIPI_TOOL_OBS_EXEC;
        opt.source_path_opt = NULL;
        for (int k = 0; k < 3; k++) {
            CHECK(tripi_tool_archive_compress_scoped_ex(tiny, &sc_repo, NULL, NULL, NULL, "bash", NULL,
                                                        "filler\n", 7u, &opt, &cr) == 0, "R4: filler %d", k);
            tripi_tool_compress_free(&cr);
        }
        CHECK(tripi_tool_archive_invalidate_persistent_ex(tiny, "src", rs, &rgen) >= 0,
              "R4: invalidate after LRU eviction");
        CHECK(tripi_recall_plan_query_scoped(rs, &sc_repo, "unique_lru_evicted_persistent_8844", 34u, 5, true, &hits, &nh) == 0 &&
              nh == 0, "R4: LRU-evicted persistent doc tombstoned from MongrelDB (got %d hits)", nh);
        tripi_recall_hits_free(hits, nh); hits = NULL; nh = 0;
        tripi_tool_archive_destroy(tiny);
    }

    /* 12c. Codex New #1: Concurrent ingest vs invalidation TSan race (zero stale docs survive!) */
    atomic_int stop_inval = 0;
    atomic_int race_errs = 0;
    pthread_t writers[3], inval_th;
    InvalRaceArg wargs[3], iarg;
    memset(&iarg, 0, sizeof(iarg));
    iarg.arc = arc; iarg.rs = rs; iarg.stop_inval = &stop_inval; iarg.errors = &race_errs;
    CHECK(pthread_create(&inval_th, NULL, inval_race_invalidator, &iarg) == 0, "R4 race: spawn invalidator");
    for (int i = 0; i < 3; i++) {
        memset(&wargs[i], 0, sizeof(wargs[i]));
        wargs[i].arc = arc; wargs[i].rs = rs; wargs[i].tid = i;
        wargs[i].stop_inval = &stop_inval; wargs[i].errors = &race_errs;
        CHECK(pthread_create(&writers[i], NULL, inval_race_writer, &wargs[i]) == 0, "R4 race: spawn writer %d", i);
    }
    for (int i = 0; i < 3; i++) pthread_join(writers[i], NULL);
    atomic_store(&stop_inval, 1);
    pthread_join(inval_th, NULL);
    CHECK(atomic_load(&race_errs) == 0, "R4 race: zero errors during concurrent ingest/inval (got %d)",
          atomic_load(&race_errs));

    /* Final invalidation after writers quiesce -> EVERY writer's private partition must have 0 stale hits */
    CHECK(tripi_tool_archive_invalidate_persistent_ex(arc, "src", rs, &rgen) >= 0, "R4 race: final invalidate");
    for (int i = 0; i < 3; i++) {
        TriPiRecallScope wsc;
        char tbuf[32];
        snprintf(tbuf, sizeof(tbuf), "race_t_%d", i);
        CHECK(tripi_recall_scope_init_conversation(&wsc, tbuf, "c_race", false) == 0, "R4 race: init wsc %d", i);
        CHECK(tripi_recall_plan_query_scoped(rs, &wsc, "stale_race_sentinel_7741", 24u, 5, true, &hits, &nh) == 0 &&
              nh == 0, "R4 race: zero stale hits for writer %d after final invalidate (got %d)", i, nh);
        tripi_recall_hits_free(hits, nh); hits = NULL; nh = 0;
    }

    tripi_tool_archive_destroy(arc);
    tripi_recall_store_close(rs);
}

/* 13. v2.1.0 V2 + C-E1 + C-E2 + C-E3 + C-E4:
 *     - V2: subpath dir & single-file reindex preserves root-relative doc_id ("csrc/foo.c"),
 *           never clobbers root "foo.c", rejects prune_missing=true on strict subpaths
 *     - C-E4: overwrite=true (incremental=false) + prune_missing=true on full root still prunes deleted files
 *     - C-E1: failed ingest (bulk_load error) preserves previous doc untouched (never pre-deleted)
 *     - C-E2: store sync failure (unwritable db_dir) propagates negative errno instead of returning 0
 *     - C-E3: unreadable regular file fails walk cleanly and preserves prior indexed doc */
static void test_v203_subpath_reindex_atomic_replace_prune_and_sync_err(const char *root_dir) {
    char db_dir[1024], repo_dir[1024], csrc_dir[1152], other_dir[1152];
    char f_root_foo[1280], f_csrc_foo[1280], f_csrc_bar[1280], f_other_baz[1280];
    snprintf(db_dir,      sizeof(db_dir),      "%s/db_v203_reidx", root_dir);
    snprintf(repo_dir,    sizeof(repo_dir),    "%s/repo_v203",     root_dir);
    snprintf(csrc_dir,    sizeof(csrc_dir),    "%s/csrc",          repo_dir);
    snprintf(other_dir,   sizeof(other_dir),   "%s/other",         repo_dir);
    snprintf(f_root_foo,  sizeof(f_root_foo),  "%s/foo.c",         repo_dir);
    snprintf(f_csrc_foo,  sizeof(f_csrc_foo),  "%s/foo.c",         csrc_dir);
    snprintf(f_csrc_bar,  sizeof(f_csrc_bar),  "%s/bar.c",         csrc_dir);
    snprintf(f_other_baz, sizeof(f_other_baz), "%s/baz.c",         other_dir);

    CHECK(mkdir(repo_dir, 0755) == 0 && mkdir(csrc_dir, 0755) == 0 && mkdir(other_dir, 0755) == 0,
          "V2: mkdir repo layout");
    {
        FILE *fp = fopen(f_root_foo, "wb");
        CHECK(fp != NULL, "V2: create root foo.c");
        if (fp) { fputs("int ROOT_FOO_MARKER_V1 = 1001;\n", fp); fclose(fp); }
        fp = fopen(f_csrc_foo, "wb");
        CHECK(fp != NULL, "V2: create csrc/foo.c");
        if (fp) { fputs("int CSRC_FOO_MARKER_V1 = 2001;\n", fp); fclose(fp); }
        fp = fopen(f_csrc_bar, "wb");
        CHECK(fp != NULL, "V2: create csrc/bar.c");
        if (fp) { fputs("int CSRC_BAR_MARKER_V1 = 3001;\n", fp); fclose(fp); }
        fp = fopen(f_other_baz, "wb");
        CHECK(fp != NULL, "V2: create other/baz.c");
        if (fp) { fputs("int OTHER_BAZ_MARKER_V1 = 4001;\n", fp); fclose(fp); }
    }

    TriPiRecallStore *rs = tripi_recall_store_open_ex(db_dir, NULL, "@self", true, 0, NULL);
    CHECK(rs != NULL, "V2: open recall store");
    if (!rs) return;

    TriPiRecallIndexStats st;
    int rc = tripi_recall_store_index_path_under_root(
        rs, repo_dir, repo_dir, NULL, NULL, 1200, 128, 1024u * 1024u, true, true, false, &st);
    CHECK(rc == 0 && st.files_indexed == 4u, "V2: full-root index 4 files (rc=%d idx=%llu)",
          rc, (unsigned long long)st.files_indexed);

    /* V2a: Subpath with prune_missing=true MUST fail closed with -EINVAL */
    rc = tripi_recall_store_index_path_under_root(
        rs, repo_dir, csrc_dir, NULL, NULL, 1200, 128, 1024u * 1024u, true, true, false, &st);
    CHECK(rc == -EINVAL, "V2a: subpath with prune_missing=true rejected with -EINVAL (got %d)", rc);

    /* V2b: Modify csrc/foo.c and reindex ONLY subpath directory "csrc" */
    {
        FILE *fp = fopen(f_csrc_foo, "wb");
        CHECK(fp != NULL, "V2b: update csrc/foo.c");
        if (fp) { fputs("int CSRC_FOO_MARKER_V2_DIR = 2002;\n", fp); fclose(fp); }
    }
    rc = tripi_recall_store_index_path_under_root(
        rs, repo_dir, csrc_dir, NULL, NULL, 1200, 128, 1024u * 1024u, true, false, false, &st);
    CHECK(rc == 0 && st.files_indexed == 1u && st.files_unchanged == 1u,
          "V2b: subdir reindex updates only csrc/foo.c (rc=%d idx=%llu unch=%llu)",
          rc, (unsigned long long)st.files_indexed, (unsigned long long)st.files_unchanged);

    TriPiRecallHit *hits = NULL;
    int nh = 0;
    CHECK(tripi_recall_store_query(rs, "CSRC_FOO_MARKER_V2_DIR", 22, 4, true, &hits, &nh) == 0 &&
          nh == 1 && strcmp(hits[0].doc_id, "csrc/foo.c") == 0,
          "V2b: subdir reindex keeps doc_id=='csrc/foo.c' (nh=%d doc='%s')",
          nh, nh > 0 ? hits[0].doc_id : "");
    tripi_recall_hits_free(hits, nh);

    /* Stale V1 content of csrc/foo.c must be tombstoned (zero duplicate hits) */
    hits = NULL; nh = 0;
    CHECK(tripi_recall_store_query(rs, "CSRC_FOO_MARKER_V1", 18, 4, true, &hits, &nh) == 0 && nh == 0,
          "V2b: old csrc/foo.c V1 replaced cleanly (nh=%d)", nh);
    tripi_recall_hits_free(hits, nh);

    /* Root foo.c MUST NOT be overwritten or clobbered! */
    hits = NULL; nh = 0;
    CHECK(tripi_recall_store_query(rs, "ROOT_FOO_MARKER_V1", 18, 4, true, &hits, &nh) == 0 &&
          nh == 1 && strcmp(hits[0].doc_id, "foo.c") == 0,
          "V2b: root foo.c untouched (nh=%d doc='%s')", nh, nh > 0 ? hits[0].doc_id : "");
    tripi_recall_hits_free(hits, nh);

    /* V2c: Modify csrc/foo.c again and reindex ONLY single file "csrc/foo.c" */
    {
        FILE *fp = fopen(f_csrc_foo, "wb");
        CHECK(fp != NULL, "V2c: update csrc/foo.c single-file");
        if (fp) { fputs("int CSRC_FOO_MARKER_V3_SINGLE = 2003;\n", fp); fclose(fp); }
    }
    rc = tripi_recall_store_index_path_under_root(
        rs, repo_dir, f_csrc_foo, NULL, NULL, 1200, 128, 1024u * 1024u, true, false, false, &st);
    CHECK(rc == 0 && st.files_indexed == 1u, "V2c: single-file reindex succeeded (rc=%d idx=%llu)",
          rc, (unsigned long long)st.files_indexed);

    hits = NULL; nh = 0;
    CHECK(tripi_recall_store_query(rs, "CSRC_FOO_MARKER_V3_SINGLE", 25, 4, true, &hits, &nh) == 0 &&
          nh == 1 && strcmp(hits[0].doc_id, "csrc/foo.c") == 0,
          "V2c: single-file reindex keeps doc_id=='csrc/foo.c' (nh=%d doc='%s')",
          nh, nh > 0 ? hits[0].doc_id : "");
    tripi_recall_hits_free(hits, nh);

    hits = NULL; nh = 0;
    CHECK(tripi_recall_store_query(rs, "CSRC_FOO_MARKER_V2_DIR", 22, 4, true, &hits, &nh) == 0 && nh == 0,
          "V2c: old V2 content replaced cleanly (nh=%d)", nh);
    tripi_recall_hits_free(hits, nh);

    hits = NULL; nh = 0;
    CHECK(tripi_recall_store_query(rs, "ROOT_FOO_MARKER_V1", 18, 4, true, &hits, &nh) == 0 &&
          nh == 1 && strcmp(hits[0].doc_id, "foo.c") == 0,
          "V2c: root foo.c STILL untouched after single-file csrc/foo.c reindex (nh=%d)", nh);
    tripi_recall_hits_free(hits, nh);

    /* C-E1: Failed ingest during modification MUST preserve prior V3 doc untouched! */
    {
        FILE *fp = fopen(f_csrc_foo, "wb");
        CHECK(fp != NULL, "C-E1: update csrc/foo.c to V4");
        if (fp) { fputs("int CSRC_FOO_MARKER_V4_FAIL = 2004;\n", fp); fclose(fp); }
    }
    atomic_store(&g_inject_bulk_load_fail, 1);
    rc = tripi_recall_store_index_path_under_root(
        rs, repo_dir, f_csrc_foo, NULL, NULL, 1200, 128, 1024u * 1024u, true, false, false, &st);
    atomic_store(&g_inject_bulk_load_fail, 0);
    CHECK(rc < 0 && st.files_indexed == 0u,
          "C-E1: failed bulk_load returns error (rc=%d idx=%llu)", rc, (unsigned long long)st.files_indexed);

    hits = NULL; nh = 0;
    CHECK(tripi_recall_store_query(rs, "CSRC_FOO_MARKER_V3_SINGLE", 25, 4, true, &hits, &nh) == 0 &&
          nh == 1 && strcmp(hits[0].doc_id, "csrc/foo.c") == 0,
          "C-E1: prior V3 doc MUST survive failed replacement ingest (nh=%d)", nh);
    tripi_recall_hits_free(hits, nh);

    /* Now let V4 ingest succeed cleanly */
    rc = tripi_recall_store_index_path_under_root(
        rs, repo_dir, f_csrc_foo, NULL, NULL, 1200, 128, 1024u * 1024u, true, false, false, &st);
    CHECK(rc == 0 && st.files_indexed == 1u, "C-E1: retry succeeds cleanly (rc=%d)", rc);
    hits = NULL; nh = 0;
    CHECK(tripi_recall_store_query(rs, "CSRC_FOO_MARKER_V4_FAIL", 23, 4, true, &hits, &nh) == 0 && nh == 1,
          "C-E1: retry indexed V4 cleanly (nh=%d)", nh);
    tripi_recall_hits_free(hits, nh);

    /* C-E4: overwrite=true (incremental=false) + prune_missing=true on full root MUST prune deleted files! */
    CHECK(unlink(f_other_baz) == 0, "C-E4: unlink other/baz.c");
    rc = tripi_recall_store_index_path_under_root(
        rs, repo_dir, repo_dir, NULL, NULL, 1200, 128, 1024u * 1024u,
        false /* overwrite=true */, true /* prune_missing=true */, false, &st);
    CHECK(rc == 0 && st.files_indexed == 3u && st.files_deleted == 1u,
          "C-E4: overwrite=true + prune=true reindexes 3 & prunes 1 deleted (rc=%d idx=%llu del=%llu)",
          rc, (unsigned long long)st.files_indexed, (unsigned long long)st.files_deleted);
    hits = NULL; nh = 0;
    CHECK(tripi_recall_store_query(rs, "OTHER_BAZ_MARKER_V1", 19, 4, true, &hits, &nh) == 0 && nh == 0,
          "C-E4: deleted other/baz.c pruned even with incremental=false (nh=%d)", nh);
    tripi_recall_hits_free(hits, nh);

    /* C-E3/C-E2 (non-root): unreadable regular file preserves old doc & fails; read-only db_dir propagates sync err */
    if (geteuid() != 0) {
        CHECK(chmod(f_csrc_bar, 0000) == 0, "C-E3: chmod 0000 csrc/bar.c");
        rc = tripi_recall_store_index_path_under_root(
            rs, repo_dir, repo_dir, NULL, NULL, 1200, 128, 1024u * 1024u, false, true, false, &st);
        CHECK(rc < 0 && st.files_deleted == 0u,
              "C-E3: unreadable regular file fails walk and disables prune (rc=%d del=%llu)",
              rc, (unsigned long long)st.files_deleted);
        CHECK(chmod(f_csrc_bar, 0644) == 0, "C-E3: restore chmod 0644 csrc/bar.c");
        hits = NULL; nh = 0;
        CHECK(tripi_recall_store_query(rs, "CSRC_BAR_MARKER_V1", 18, 4, true, &hits, &nh) == 0 && nh == 1,
              "C-E3: previously indexed csrc/bar.c survives read error (nh=%d)", nh);
        tripi_recall_hits_free(hits, nh);

        /* C-E2: make db_dir read-only so sidecar sync fails with -EACCES -> index_path must return < 0! */
        {
            FILE *fp = fopen(f_csrc_bar, "wb");
            if (fp) { fputs("int CSRC_BAR_MARKER_SYNC_ERR = 3002;\n", fp); fclose(fp); }
        }
        CHECK(chmod(db_dir, 0555) == 0, "C-E2: chmod 0555 db_dir");
        rc = tripi_recall_store_index_path_under_root(
            rs, repo_dir, f_csrc_bar, NULL, NULL, 1200, 128, 1024u * 1024u, true, false, false, &st);
        CHECK(rc < 0, "C-E2: read-only db_dir MUST propagate sync failure (got rc=%d)", rc);
        CHECK(chmod(db_dir, 0755) == 0, "C-E2: restore chmod 0755 db_dir");
        CHECK(tripi_recall_store_sync(rs) == 0, "C-E2: sync succeeds after restoring db_dir permissions");
        /* Legacy pre-0.71.0 library (no mongreldb_table_search_v2): BM25 opt-in must fail closed (-ENOTSUP) */
        CHECK(!tripi_recall_store_has_bm25_index(rs) && !tripi_recall_store_bm25_enabled(rs),
              "BM25: non-v2 library must report has_bm25_index=false & bm25_enabled=false");
        CHECK(tripi_recall_store_set_bm25(rs, true) == -ENOTSUP,
              "BM25: enabling BM25 on non-v2 library must fail closed (-ENOTSUP)");
    }

    tripi_recall_store_close(rs);
}

int main(void) {
    char tmp_dir[256];
    snprintf(tmp_dir, sizeof(tmp_dir), "/tmp/tripi_recall_iso_test_%ld", (long)getpid());
    rm_tree(tmp_dir);
    if (mkdir(tmp_dir, 0755) != 0) {
        fprintf(stderr, "mkdir %s failed\n", tmp_dir);
        return 1;
    }

    test_scope_validation_and_ep_guards();
    test_four_tenants_isolation_and_zero_df_leakage(tmp_dir);
    test_conversations_episodic_and_reload_recovery(tmp_dir);
    test_forged_ep_filenames_in_index_path(tmp_dir);
    test_tool_archive_and_pld_privacy_guard(tmp_dir);
    test_concurrent_four_tenants_tsan(tmp_dir);
    test_dynamic_df_tab_growth_and_reload(tmp_dir);
    test_dual_budget_40_60_and_rollover_and_all_auth_modes(tmp_dir);
    test_scope_table_exhaustion_returns_enospc(tmp_dir);
    test_index_walk_errors_deep_paths_and_nsec_mtime(tmp_dir);
    test_stage0_stubs_and_ephemeral_vs_persistent_invalidation();
    test_invalidation_mongreldb_cleanup_and_race_tsan(tmp_dir);
    test_v203_subpath_reindex_atomic_replace_prune_and_sync_err(tmp_dir);

    rm_tree(tmp_dir);

    int pass = atomic_load(&g_pass);
    int fail = atomic_load(&g_fail);
    if (fail == 0) {
        printf("PASS: test_recall_isolation_unit (%d checks)\n", pass);
        return 0;
    }
    fprintf(stderr, "FAIL: test_recall_isolation_unit (%d passed, %d failed)\n", pass, fail);
    return 1;
}
