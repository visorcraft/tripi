/*
 * Host-native ASan+UBSan+LSan + TSan test suite for R3 (tripi_episodic_archive.{h,c}):
 *   1. Config defaults (`--episodic-archive` OFF), validation, logical pressure vs non-positive ctx,
 *      OpenAI/Ollama request metadata parsing (conversation_id & archive_opt_out)
 *   2. Immutable pre-augmentation capture, provenance-only recall stripping, hidden reasoning
 *      filtering, and strict refusals (drafts, incomplete tools, failed/cancelled, injected evidence)
 *   3. Recurrence & deduplication on resent histories, oversized UTF-8 tool trigger (2,048 chars),
 *      and batch sync policy (8 writes OR idle timer)
 *   4. 4 concurrent tenants with overlapping IDs + 2 conversations in 1 tenant (strict R2 isolation)
 *   5. Queue overflow (>64 jobs & >8 MiB / oversize) drop-oldest with exact loss counters & zero leaks
 *   6. Wipe-vs-in-flight-write deterministic barrier race + multi-threaded TSan torture -> ZERO resurrection
 *   7. Restart recovery (persisted FIFO retention metadata + deletion epochs + corrupt fail-closed),
 *      per-session & global retention cap eviction, logical deletion vs physical compaction,
 *      authorized DELETE /v1/memory/session HTTP JSON handler & unaffected stores, independent lifetime
 *   8. 12-turn recovery on 2,048-token budget (archive OFF vs ON, ingest lag, zero blocked inference owner)
 */
#define _GNU_SOURCE

#include "tripi_backend_bind.h"
#include "tripi_episodic_archive.h"
#include "tripi_gguf.h"
#include "tripi_hash.h"
#include "tripi_json.h"
#include "tripi_pld.h"
#include "tripi_recall_plan.h"
#include "tripi_tokenizer.h"
#include "tripi_v4_families.h"

#include <ctype.h>
#include <dirent.h>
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
 * Link Real csrc/tripi_recall.c Directly & Stub Only Unused V2 Dequant Helper
 * ============================================================================ */
extern void *tripi_recall_init(const char *libmongreldb_path);
extern void  tripi_recall_free(void *ctx);
extern int32_t tripi_recall_bulk_load_flat(
    void *, void *, int64_t, size_t,
    const int64_t *, const int64_t *,
    const uint8_t *, size_t, const uint64_t *, const uint64_t *,
    const uint32_t *, size_t, const uint64_t *, const uint64_t *,
    const float *, size_t, size_t, int);
extern void *tripi_recall_query_flat_ex(
    void *, void *, int, int,
    const uint8_t *, size_t, const uint8_t *, size_t,
    const float *, size_t, size_t, int64_t,
    double, double, uint32_t, int, int);
extern void    tripi_recall_result_free(void *res);
extern size_t  tripi_recall_export_df(void *, uint64_t *, uint32_t *, uint32_t *, size_t);
extern int32_t tripi_recall_import_df(void *, uint64_t, const uint32_t *, const uint32_t *, size_t);

int tripi_bind_recall_ops(const char *lib_dir_opt, TriPiRecallOps *out, char *err, size_t err_cap) {
    (void)lib_dir_opt;
    if (err && err_cap > 0) err[0] = '\0';
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    out->dl             = NULL;
    out->abi_version    = TRIPI_BACKEND_BIND_ABI_VERSION;
    out->init           = tripi_recall_init;
    out->free_idx       = tripi_recall_free;
    out->bulk_load_flat = tripi_recall_bulk_load_flat;
    out->query_flat_ex  = tripi_recall_query_flat_ex;
    out->result_free    = tripi_recall_result_free;
    out->export_df      = tripi_recall_export_df;
    out->import_df      = tripi_recall_import_df;
    return 0;
}

void tripi_v4_dequant_rows_f32(TriPiRuntime *rt, const uint8_t *src, int type, const int32_t *row_ids,
                               int n_rows, int K, float *out_f32) {
    (void)rt; (void)src; (void)type; (void)row_ids; (void)n_rows; (void)K; (void)out_f32;
}

/* ============================================================================
 * Faithful File-Persisted In-Process MongrelDB v0.70.4 ABI Engine (-rdynamic)
 * ============================================================================ */
#define MDB_OK                   0
#define MDB_COND_FM_CONTAINS     5
#define MDB_COND_RANGE_INT       7
#define MDB_VALUE_INT64          2
#define MDB_VALUE_BYTES          4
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
    mdb_cell *cells;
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
    snprintf(tmp,  sizeof(tmp),  "%s/mock_chunks.bin.tmp.%ld.%lu",
             t->dir, (long)getpid(), (unsigned long)pthread_self());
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
void mongreldb_table_free(void *tbl) { (void)tbl; }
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
char *mongreldb_build_info(void) { return strdup("mock-mongreldb-v0.70.4"); }
void  mongreldb_free_string(char *s) { free(s); }

int32_t mongreldb_table_bulk_load(void *vtbl, const mdb_row_input_array *batch) {
    MockTable *t = (MockTable *)vtbl;
    if (!t || !batch) return -1;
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
 * Test Harness Utilities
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
    struct stat st;
    if (lstat(path, &st) != 0) return;
    if (S_ISDIR(st.st_mode)) {
        DIR *d = opendir(path);
        if (d) {
            struct dirent *e;
            while ((e = readdir(d)) != NULL) {
                if (strcmp(e->d_name, ".") == 0 || strcmp(e->d_name, "..") == 0) continue;
                char sub[1536];
                snprintf(sub, sizeof(sub), "%s/%s", path, e->d_name);
                rm_tree(sub);
            }
            closedir(d);
        }
        rmdir(path);
    } else {
        unlink(path);
    }
}

static void make_tmp_dir(char *out, size_t cap, const char *tag) {
    static atomic_uint g_seq = 0;
    unsigned seq = atomic_fetch_add(&g_seq, 1u) + 1u;
    snprintf(out, cap, "/tmp/tripi_ep_unit_%ld_%u_%s", (long)getpid(), seq, tag);
    rm_tree(out);
    mkdir(out, 0755);
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static void sleep_ms(uint32_t ms) {
    struct timespec ts;
    ts.tv_sec  = (time_t)(ms / 1000u);
    ts.tv_nsec = (long)((ms % 1000u) * 1000000u);
    nanosleep(&ts, NULL);
}

static TriPiEpisodicTurnInput make_turn(TriPiEpisodicRole role, const char *id, const char *text) {
    TriPiEpisodicTurnInput in;
    memset(&in, 0, sizeof(in));
    in.role            = role;
    in.status          = TRIPI_EP_TURN_COMMITTED;
    in.turn_or_tool_id = id;
    in.text            = text;
    in.text_len        = text ? strlen(text) : 0u;
    return in;
}

static bool hits_contain(const TriPiRecallHit *hits, int n_hits, const char *needle) {
    for (int i = 0; i < n_hits; i++) {
        if (hits[i].text && strstr(hits[i].text, needle) != NULL) return true;
    }
    return false;
}

/* ============================================================================
 * Test 1: Config Defaults, Validation, Logical Pressure & Request Meta
 * ============================================================================ */
static void test_config_defaults_and_pressure(void) {
    TriPiEpisodicConfig cfg;
    tripi_episodic_config_default(&cfg);

    CHECK(cfg.enabled == false, "--episodic-archive must be OFF by default");
    CHECK(fabs(cfg.pressure_ratio - 0.70) < 1e-9, "default pressure_ratio == 0.70");
    CHECK(cfg.tool_output_trigger_chars == 2048u, "default tool_output_trigger_chars == 2048");
    CHECK(cfg.queue_max_jobs == 64u, "default queue_max_jobs == 64");
    CHECK(cfg.queue_max_bytes == 8u * 1024u * 1024u, "default queue_max_bytes == 8 MiB");
    CHECK(cfg.batch_sync_writes == 8u, "default batch_sync_writes == 8");
    CHECK(cfg.batch_sync_idle_ms == 2000u, "default batch_sync_idle_ms == 2000 ms");
    CHECK(cfg.session_max_docs == 256u, "default session_max_docs == 256");
    CHECK(cfg.session_max_bytes == 64u * 1024u * 1024u, "default session_max_bytes == 64 MiB");
    CHECK(cfg.global_max_docs == 4096u, "default global_max_docs == 4096");
    CHECK(cfg.global_max_bytes == 512u * 1024u * 1024u, "default global_max_bytes == 512 MiB");
    CHECK(cfg.pin_a520 == true, "default pin_a520 == true");

    char err[192] = {0};
    CHECK(tripi_episodic_config_validate(&cfg, err, sizeof(err)) == 0, "default cfg valid: %s", err);

    /* Invalid config rejection */
    TriPiEpisodicConfig bad = cfg;
    bad.pressure_ratio = 0.0;
    CHECK(tripi_episodic_config_validate(&bad, err, sizeof(err)) != 0, "reject ratio 0.0");
    bad = cfg; bad.pressure_ratio = 1.1;
    CHECK(tripi_episodic_config_validate(&bad, err, sizeof(err)) != 0, "reject ratio > 1.0");
    bad = cfg; bad.pressure_ratio = NAN;
    CHECK(tripi_episodic_config_validate(&bad, err, sizeof(err)) != 0, "reject NaN ratio");
    bad = cfg; bad.global_max_docs = cfg.session_max_docs - 1u;
    CHECK(tripi_episodic_config_validate(&bad, err, sizeof(err)) != 0, "reject global_max_docs < session");

    /* Logical history pressure: NEVER inferred from non-positive effective_ctx_limit / KV ring wrap */
    double ratio = 0.0;
    CHECK(!tripi_episodic_check_pressure(&cfg, 99999, 0, &ratio), "effective_ctx=0 never triggers");
    CHECK(!tripi_episodic_check_pressure(&cfg, 99999, -2048, &ratio), "negative effective_ctx never triggers");
    CHECK(!tripi_episodic_check_pressure(&cfg, 0, 2048, &ratio), "0 logical tokens never triggers");
    CHECK(!tripi_episodic_check_pressure(&cfg, 1433, 2048, &ratio), "1433/2048 (69.97%%) below 70%%");
    CHECK(tripi_episodic_check_pressure(&cfg, 1434, 2048, &ratio), "1434/2048 (70.02%%) triggers");
    CHECK(ratio >= 0.70, "computed ratio >= 0.70");

    /* Disabled archive spawns NO worker and returns DISABLED immediately */
    TriPiEpisodicArchive *arch = tripi_episodic_archive_create(&cfg, NULL, err, sizeof(err));
    CHECK(arch != NULL, "disabled archive created cleanly");
    TriPiEpisodicStats st;
    tripi_episodic_get_stats(arch, &st);
    CHECK(!st.enabled && !st.worker_running, "disabled archive runs no worker");

    TriPiRecallScope sc;
    CHECK(tripi_recall_scope_init_conversation(&sc, "t_off", "c_off", false) == 0, "init conv scope");
    TriPiEpisodicTurnInput in = make_turn(TRIPI_EP_ROLE_USER, "turn-1", "secret fact off");
    TriPiEpisodicTriggerCtx trig = { .logical_history_tokens = 2000, .effective_ctx_limit = 2048, .force_archive = true };
    TriPiEpisodicEnqueueResult er;
    CHECK(tripi_episodic_enqueue_committed(arch, &sc, &in, &trig, &er) == 0, "disabled enqueue succeeds cleanly");
    CHECK(er.status == TRIPI_EP_ENQUEUE_DISABLED, "disabled enqueue status == DISABLED");
    tripi_episodic_archive_destroy(arch);

    /* OpenAI + Ollama request metadata parsing (conversation_id & archive_opt_out) */
    const char *oai_json = "{\"metadata\":{\"conversation_id\":\"conv_oai_1\"},\"archive_opt_out\":true}";
    TriPiJson *j1 = tripi_json_parse(oai_json, strlen(oai_json));
    CHECK(j1 != NULL, "parse OpenAI meta JSON");
    TriPiEpisodicRequestMeta rm;
    CHECK(tripi_episodic_parse_request_meta(j1, NULL, false, &rm, err, sizeof(err)) == 0, "parse OpenAI meta");
    CHECK(rm.has_conversation_id && strcmp(rm.conversation_id, "conv_oai_1") == 0, "OpenAI conv_id extracted");
    CHECK(rm.archive_opt_out && rm.explicit_opt_out, "OpenAI opt-out extracted");
    CHECK(tripi_episodic_parse_request_meta(j1, "conv_other", false, &rm, err, sizeof(err)) != 0,
          "conflicting header vs JSON conv_id rejected");
    tripi_json_free(j1);

    const char *oll_json = "{\"options\":{\"conversation_id\":\"conv_oll_2\",\"archive_opt_out\":false}}";
    TriPiJson *j2 = tripi_json_parse(oll_json, strlen(oll_json));
    CHECK(j2 != NULL, "parse Ollama meta JSON");
    CHECK(tripi_episodic_parse_request_meta(j2, "conv_oll_2", true, &rm, err, sizeof(err)) == 0, "parse Ollama meta");
    CHECK(rm.has_conversation_id && strcmp(rm.conversation_id, "conv_oll_2") == 0, "Ollama conv_id extracted");
    CHECK(!rm.archive_opt_out && rm.explicit_opt_out, "Ollama opt-out=false extracted");
    tripi_json_free(j2);

    size_t n_unaff = 0;
    const char *const *unaff = tripi_episodic_unaffected_stores(&n_unaff);
    CHECK(n_unaff == 3u && unaff != NULL, "3 unaffected separate stores explicitly documented");
}

/* ============================================================================
 * Test 2: Immutable Span Capture, Provenance-Only Stripping & Strict Refusals
 * ============================================================================ */
static void test_capture_provenance_and_refusals(void) {
    TriPiRecallScope sc;
    CHECK(tripi_recall_scope_init_conversation(&sc, "tenant_cap", "conv_cap", false) == 0, "init scope");
    char skey[TRIPI_RECALL_SCOPE_KEY_LEN];
    CHECK(tripi_recall_scope_derive_key(&sc, skey) == 0, "derive scope key");

    /* 2a. Immutable original buffer + provenance-only recall stripping */
    const char *orig =
        "Relevant retrieved context from local memory:\n"
        "--- docs/guide.md:L1-L4 ---\n"
        "Injected context chunk alpha.\n"
        "\nUser query:\n"
        "<tripi_recall source=\"old\">Old recall noise</tripi_recall>"
        "Keep [user brackets] and <think_fast> intact! "
        "<!-- tripi:recall:start -->More injected recall<!-- tripi:recall:end -->"
        "Final query token: NEBULA-42.";
    char *copy_check = strdup(orig);
    TriPiEpisodicTurnInput in = make_turn(TRIPI_EP_ROLE_USER, "turn-10", copy_check);
    TriPiEpisodicSpan span;
    TriPiEpisodicRejectReason rej = TRIPI_EP_REJECT_NONE;
    CHECK(tripi_episodic_capture_turn(&sc, &in, &span, &rej) == 0, "capture valid turn with recall tags");
    CHECK(strcmp(copy_check, orig) == 0, "caller input buffer remained 100%% immutable");
    CHECK(span.stripped_recall == true, "stripped_recall flag set");
    CHECK(span.stripped_reasoning == false, "stripped_reasoning false");
    CHECK(strstr(span.text, "Injected context") == NULL, "recall-pack prefix stripped");
    CHECK(strstr(span.text, "Old recall noise") == NULL, "<tripi_recall> stripped");
    CHECK(strstr(span.text, "More injected recall") == NULL, "<!-- tripi:recall --> stripped");
    CHECK(strstr(span.text, "Keep [user brackets] and <think_fast> intact!") != NULL,
          "non-provenance user brackets/tags preserved verbatim");
    CHECK(strstr(span.text, "NEBULA-42") != NULL, "actual user query preserved");

    char expected_prefix[32];
    snprintf(expected_prefix, sizeof(expected_prefix), "ep::%.16s::", skey);
    CHECK(strncmp(span.ep_doc_id, expected_prefix, strlen(expected_prefix)) == 0,
          "ep_doc_id bound to ep::<scope_key[:16]>::... (%s)", span.ep_doc_id);
    tripi_episodic_span_free(&span);
    free(copy_check);

    /* 2b. [Retrieved context] separated wrapper */
    const char *sep_msg = "[Retrieved context]\nOld doc text\n\n[User question]\nActual user question.";
    in = make_turn(TRIPI_EP_ROLE_USER, "turn-11", sep_msg);
    CHECK(tripi_episodic_capture_turn(&sc, &in, &span, &rej) == 0, "capture separated recall wrapper");
    CHECK(strcmp(span.text, "Actual user question.") == 0 && span.stripped_recall,
          "separated wrapper stripped cleanly: '%s'", span.text);
    tripi_episodic_span_free(&span);

    /* 2c. Hidden reasoning stripped from mixed assistant reply, reasoning_text ignored */
    const char *asst_mix =
        "<think>Secret chain-of-thought: do NOT store</think>\n"
        "<|channel>thought\nInternal Gemma thought<channel|>\n"
        "The verified port is 8443.";
    in = make_turn(TRIPI_EP_ROLE_ASSISTANT, "turn-12", asst_mix);
    in.reasoning_text = "Separate hidden reasoning field NEVER archived";
    in.reasoning_len  = strlen(in.reasoning_text);
    CHECK(tripi_episodic_capture_turn(&sc, &in, &span, &rej) == 0, "capture assistant with stripped reasoning");
    CHECK(span.stripped_reasoning == true, "stripped_reasoning set");
    CHECK(strcmp(span.text, "The verified port is 8443.") == 0, "only visible answer retained: '%s'", span.text);
    CHECK(strstr(span.text, "Secret") == NULL && strstr(span.text, "Internal Gemma") == NULL,
          "zero hidden reasoning retained");
    tripi_episodic_span_free(&span);

    /* 2d. Strict refusals */
    /* Hidden reasoning only (closed & unclosed) */
    in = make_turn(TRIPI_EP_ROLE_ASSISTANT, "r1", "<think>Only secret thought here</think>");
    CHECK(tripi_episodic_capture_turn(&sc, &in, &span, &rej) != 0 && rej == TRIPI_EP_REJECT_HIDDEN_REASONING,
          "pure <think> refused as HIDDEN_REASONING");
    in = make_turn(TRIPI_EP_ROLE_ASSISTANT, "r2", "<think>Unclosed partial thought without end");
    CHECK(tripi_episodic_capture_turn(&sc, &in, &span, &rej) != 0 && rej == TRIPI_EP_REJECT_HIDDEN_REASONING,
          "unclosed <think> refused as HIDDEN_REASONING");
    in = make_turn(TRIPI_EP_ROLE_ASSISTANT, "r3", "Flagged reasoning");
    in.is_hidden_reasoning = true;
    CHECK(tripi_episodic_capture_turn(&sc, &in, &span, &rej) != 0 && rej == TRIPI_EP_REJECT_HIDDEN_REASONING,
          "is_hidden_reasoning refused");

    /* Pure injected recall evidence (flagged or wrapper without user query) */
    in = make_turn(TRIPI_EP_ROLE_USER, "r4", "Relevant retrieved context from local memory:\nOnly evidence chunk");
    CHECK(tripi_episodic_capture_turn(&sc, &in, &span, &rej) != 0 && rej == TRIPI_EP_REJECT_INJECTED_EVIDENCE,
          "pure recall wrapper refused as INJECTED_EVIDENCE");
    in = make_turn(TRIPI_EP_ROLE_USER, "r5", "<tripi_recall>Repeated injected evidence</tripi_recall>");
    CHECK(tripi_episodic_capture_turn(&sc, &in, &span, &rej) != 0 && rej == TRIPI_EP_REJECT_INJECTED_EVIDENCE,
          "pure <tripi_recall> refused as INJECTED_EVIDENCE");
    in = make_turn(TRIPI_EP_ROLE_USER, "r6", "Some evidence");
    in.is_injected_evidence = true;
    CHECK(tripi_episodic_capture_turn(&sc, &in, &span, &rej) != 0 && rej == TRIPI_EP_REJECT_INJECTED_EVIDENCE,
          "is_injected_evidence refused");

    /* Rejected speculative draft */
    in = make_turn(TRIPI_EP_ROLE_ASSISTANT, "r7", "Draft token text");
    in.status = TRIPI_EP_TURN_DRAFT_REJECTED;
    CHECK(tripi_episodic_capture_turn(&sc, &in, &span, &rej) != 0 && rej == TRIPI_EP_REJECT_DRAFT_REJECTED,
          "DRAFT_REJECTED refused");
    in = make_turn(TRIPI_EP_ROLE_ASSISTANT, "r8", "Speculative draft");
    in.is_speculative_draft = true;
    CHECK(tripi_episodic_capture_turn(&sc, &in, &span, &rej) != 0 && rej == TRIPI_EP_REJECT_DRAFT_REJECTED,
          "is_speculative_draft refused");

    /* Incomplete tool calls (status, flag, and unclosed tag) */
    in = make_turn(TRIPI_EP_ROLE_ASSISTANT, "r9", "Calling tool");
    in.status = TRIPI_EP_TURN_INCOMPLETE_TOOL;
    CHECK(tripi_episodic_capture_turn(&sc, &in, &span, &rej) != 0 && rej == TRIPI_EP_REJECT_INCOMPLETE_TOOL,
          "INCOMPLETE_TOOL refused");
    in = make_turn(TRIPI_EP_ROLE_ASSISTANT, "r10", "<tool_call>{\"name\":\"read\",\"args\":");
    CHECK(tripi_episodic_capture_turn(&sc, &in, &span, &rej) != 0 && rej == TRIPI_EP_REJECT_INCOMPLETE_TOOL,
          "unclosed <tool_call> refused");

    /* Failed & cancelled turns */
    in = make_turn(TRIPI_EP_ROLE_ASSISTANT, "r11", "Partial output before error");
    in.status = TRIPI_EP_TURN_FAILED;
    CHECK(tripi_episodic_capture_turn(&sc, &in, &span, &rej) != 0 && rej == TRIPI_EP_REJECT_TURN_FAILED,
          "TURN_FAILED refused");
    in = make_turn(TRIPI_EP_ROLE_ASSISTANT, "r12", "Partial output before cancel");
    in.status = TRIPI_EP_TURN_CANCELLED;
    CHECK(tripi_episodic_capture_turn(&sc, &in, &span, &rej) != 0 && rej == TRIPI_EP_REJECT_TURN_CANCELLED,
          "TURN_CANCELLED refused");

    /* System role, opt-out, repo scope, embedded NUL */
    in = make_turn(TRIPI_EP_ROLE_SYSTEM, "r13", "You are a helpful assistant.");
    CHECK(tripi_episodic_capture_turn(&sc, &in, &span, &rej) != 0 && rej == TRIPI_EP_REJECT_ROLE_EXCLUDED,
          "SYSTEM role excluded");
    in = make_turn(TRIPI_EP_ROLE_USER, "r14", "Opted out turn");
    in.archive_opt_out = true;
    CHECK(tripi_episodic_capture_turn(&sc, &in, &span, &rej) != 0 && rej == TRIPI_EP_REJECT_OPT_OUT,
          "archive_opt_out refused");
    TriPiRecallScope repo = tripi_recall_scope_repo();
    in = make_turn(TRIPI_EP_ROLE_USER, "r15", "Repo scope forbidden");
    CHECK(tripi_episodic_capture_turn(&repo, &in, &span, &rej) != 0 && rej == TRIPI_EP_REJECT_INVALID_SCOPE,
          "REPO scope strictly refused");
    const char nul_buf[8] = { 'a', 'b', '\0', 'c', 'd', 'e', 'f', 'g' };
    in = make_turn(TRIPI_EP_ROLE_USER, "r16", NULL);
    in.text = nul_buf; in.text_len = sizeof(nul_buf);
    CHECK(tripi_episodic_capture_turn(&sc, &in, &span, &rej) != 0 && rej == TRIPI_EP_REJECT_INVALID_INPUT,
          "embedded NUL strictly refused");
}

/* ============================================================================
 * Test 3: Recurrence Deduplication, Oversized UTF-8 Tool Trigger & Batch Sync
 * ============================================================================ */
static void test_recurrence_dedup_tool_trigger_and_batch_sync(void) {
    char db_dir[256], state_dir[256];
    make_tmp_dir(db_dir, sizeof(db_dir), "dedup_db");
    make_tmp_dir(state_dir, sizeof(state_dir), "dedup_st");

    TriPiRecallStore *rs = tripi_recall_store_open_ex(db_dir, NULL, "@self", true, 128, NULL);
    CHECK(rs != NULL, "open recall store for dedup test");

    TriPiEpisodicConfig cfg;
    tripi_episodic_config_default(&cfg);
    cfg.enabled            = true;
    cfg.batch_sync_writes  = 8u;
    cfg.batch_sync_idle_ms = 120u; /* fast idle sync test */
    snprintf(cfg.state_dir, sizeof(cfg.state_dir), "%s", state_dir);

    TriPiEpisodicBackendOps ops;
    memset(&ops, 0, sizeof(ops));
    ops.recall_store = rs;

    char err[192] = {0};
    TriPiEpisodicArchive *arch = tripi_episodic_archive_create(&cfg, &ops, err, sizeof(err));
    CHECK(arch != NULL, "create episodic archive: %s", err);

    TriPiRecallScope sc;
    CHECK(tripi_recall_scope_init_conversation(&sc, "tenant_dedup", "conv_d1", false) == 0, "init scope");

    /* Resent multi-turn history with NO explicit IDs + explicit IDs + rejected turns mixed in */
    TriPiEpisodicTurnInput hist[5];
    hist[0] = make_turn(TRIPI_EP_ROLE_USER,      NULL, "First message about QUARTZ-101.");
    hist[1] = make_turn(TRIPI_EP_ROLE_ASSISTANT, NULL, "Confirmed QUARTZ-101.");
    hist[2] = make_turn(TRIPI_EP_ROLE_ASSISTANT, "bad-draft", "Rejected draft NEVER stored");
    hist[2].status = TRIPI_EP_TURN_DRAFT_REJECTED;
    hist[3] = make_turn(TRIPI_EP_ROLE_ASSISTANT, "bad-cancel", "Cancelled output NEVER stored");
    hist[3].status = TRIPI_EP_TURN_CANCELLED;
    hist[4] = make_turn(TRIPI_EP_ROLE_USER,      "explicit-3", "Third message about BERYL-202.");

    TriPiEpisodicTriggerCtx trig_hi = { .logical_history_tokens = 1500, .effective_ctx_limit = 2048 };
    size_t enq = 0, jrn = 0, dup = 0, rej = 0;
    CHECK(tripi_episodic_observe_history(arch, &sc, hist, 5, &trig_hi, &enq, &jrn, &dup, &rej) == 0, "observe pass 1");
    CHECK(enq == 3u && dup == 0u && rej == 2u, "pass 1: enq=%zu dup=%zu rej=%zu", enq, jrn, dup);

    /* Resend the exact same history after front-truncating hist[0] (indices shifted!) -> still deduplicated */
    CHECK(tripi_episodic_observe_history(arch, &sc, hist + 1, 4, &trig_hi, &enq, &jrn, &dup, &rej) == 0, "observe pass 2");
    CHECK(enq == 0u && dup == 2u && rej == 2u, "pass 2 shifted resend: enq=%zu dup=%zu rej=%zu", enq, dup, rej);

    /* Different explicit turn_id with identical text is NOT falsely merged */
    TriPiEpisodicTurnInput dup_txt_new_id = make_turn(TRIPI_EP_ROLE_USER, "explicit-4", "Third message about BERYL-202.");
    TriPiEpisodicEnqueueResult er;
    CHECK(tripi_episodic_enqueue_committed(arch, &sc, &dup_txt_new_id, &trig_hi, &er) == 0, "distinct turn_id accepted");
    CHECK(er.status == TRIPI_EP_ENQUEUE_QUEUED && er.assigned_seq == 4u, "distinct turn_id queued seq=4");

    /* Oversized UTF-8 tool output trigger: 2047 multi-byte chars (< 2048) vs 2048 chars (>= 2048) */
    /* Use 2-byte UTF-8 'é' (0xC3 0xA9): 2047 chars = 4094 bytes (< 2048 chars!) */
    char *tool_2047 = (char *)malloc(2047u * 2u + 1u);
    for (size_t i = 0; i < 2047u; i++) { tool_2047[2u * i] = (char)0xC3; tool_2047[2u * i + 1u] = (char)0xA9; }
    tool_2047[2047u * 2u] = '\0';

    TriPiEpisodicTriggerCtx trig_lo = { .logical_history_tokens = 100, .effective_ctx_limit = 2048 };
    TriPiEpisodicTurnInput tin_short = make_turn(TRIPI_EP_ROLE_TOOL, "tool-short", tool_2047);
    tin_short.tool_name = "grep_utf8";
    CHECK(tripi_episodic_enqueue_committed(arch, &sc, &tin_short, &trig_lo, &er) == 0, "2047 UTF-8 char tool");
    CHECK(er.status == TRIPI_EP_ENQUEUE_JOURNALED && !er.tool_size_triggered,
          "2047 UTF-8 chars (4094 bytes) must NOT trigger 2048-char tool threshold");
    free(tool_2047);

    char *tool_2048 = (char *)malloc(2048u + 64u);
    memcpy(tool_2048, "TOOL_NEEDLE_TITAN_8821 ", 23u);
    memset(tool_2048 + 23u, 'X', 2025u);
    tool_2048[2048u] = '\0';
    TriPiEpisodicTurnInput tin_big = make_turn(TRIPI_EP_ROLE_TOOL, "tool-big", tool_2048);
    tin_big.tool_name = "build_log";
    CHECK(tripi_episodic_enqueue_committed(arch, &sc, &tin_big, &trig_lo, &er) == 0, "2048 char tool");
    CHECK(er.status == TRIPI_EP_ENQUEUE_QUEUED && er.tool_size_triggered,
          "2048-char tool output triggered immediate async archive at low context pressure");
    free(tool_2048);

    /* Push 3 more turns to hit exactly 8 indexed writes -> triggers batch_sync_writes == 8! */
    for (int k = 0; k < 3; k++) {
        char tid[32], txt[64];
        snprintf(tid, sizeof(tid), "batch-turn-%d", k);
        snprintf(txt, sizeof(txt), "Batch write item %d for sync check.", k);
        TriPiEpisodicTurnInput bt = make_turn(TRIPI_EP_ROLE_USER, tid, txt);
        CHECK(tripi_episodic_enqueue_committed(arch, &sc, &bt, &trig_hi, &er) == 0, "batch turn %d", k);
    }
    CHECK(tripi_episodic_archive_flush(arch, 5000u) == 0, "flush after 8 writes");
    TriPiEpisodicStats st;
    tripi_episodic_get_stats(arch, &st);
    CHECK(st.sync_by_write_batch >= 1u, "batch sync fired after 8 writes (got %llu)",
          (unsigned long long)st.sync_by_write_batch);

    /* Push 1 more write (< 8), do NOT call flush -> verify idle timer triggers sync! */
    uint64_t idle_before = st.sync_by_idle_timer;
    TriPiEpisodicTurnInput idle_t = make_turn(TRIPI_EP_ROLE_USER, "idle-turn", "Idle timer sync payload ZINC-99.");
    CHECK(tripi_episodic_enqueue_committed(arch, &sc, &idle_t, &trig_hi, &er) == 0, "enqueue idle turn");
    bool idle_synced = false;
    for (int w = 0; w < 30; w++) {
        sleep_ms(30u);
        tripi_episodic_get_stats(arch, &st);
        if (st.sync_by_idle_timer > idle_before) { idle_synced = true; break; }
    }
    CHECK(idle_synced, "idle timer batch sync fired automatically (%llu -> %llu)",
          (unsigned long long)idle_before, (unsigned long long)st.sync_by_idle_timer);

    /* Verify rejected drafts/cancelled turns never entered recall store */
    TriPiRecallHit *hits = NULL;
    int nh = 0;
    CHECK(tripi_episodic_query_scoped(arch, &sc, "Rejected draft NEVER stored", 27, 4, true, &hits, &nh) == 0, "query draft");
    CHECK(!hits_contain(hits, nh, "Rejected draft"), "rejected draft never indexed");
    tripi_recall_hits_free(hits, nh);

    CHECK(tripi_episodic_query_scoped(arch, &sc, "TOOL_NEEDLE_TITAN_8821", 22, 4, true, &hits, &nh) == 0, "query big tool");
    CHECK(hits_contain(hits, nh, "TOOL_NEEDLE_TITAN_8821"), "oversized tool output indexed & recoverable");
    tripi_recall_hits_free(hits, nh);

    tripi_episodic_archive_destroy(arch);
    tripi_recall_store_close(rs);
    rm_tree(db_dir);
    rm_tree(state_dir);
}

/* ============================================================================
 * Test 4: 4 Concurrent Tenants + 2 Conversations Within 1 Tenant Isolation
 * ============================================================================ */
typedef struct {
    TriPiEpisodicArchive *arch;
    const char           *tenant_id;
    const char           *conv_id;
    const char           *secret;
    int                   idx;
} TenantWorkerArg;

static void *tenant_writer_thread(void *arg) {
    TenantWorkerArg *a = (TenantWorkerArg *)arg;
    TriPiRecallScope sc;
    if (tripi_recall_scope_init_conversation(&sc, a->tenant_id, a->conv_id, false) != 0) return NULL;
    TriPiEpisodicTriggerCtx trig = { .logical_history_tokens = 1800, .effective_ctx_limit = 2048 };
    for (int k = 0; k < 6; k++) {
        /* Intentionally overlapping turn IDs and shared words across all 4 tenants & 2 convs! */
        char tid[32], txt[256];
        snprintf(tid, sizeof(tid), "shared-turn-%d", k);
        snprintf(txt, sizeof(txt),
                 "deployment_config_token shared_cluster_param step_%d secret=%s_K%d",
                 k, a->secret, k);
        TriPiEpisodicTurnInput in = make_turn((k % 2 == 0) ? TRIPI_EP_ROLE_USER : TRIPI_EP_ROLE_ASSISTANT, tid, txt);
        (void)tripi_episodic_enqueue_committed(a->arch, &sc, &in, &trig, NULL);
    }
    return NULL;
}

static void test_four_tenants_and_two_conversations_isolation(void) {
    char db_dir[256], state_dir[256];
    make_tmp_dir(db_dir, sizeof(db_dir), "iso_db");
    make_tmp_dir(state_dir, sizeof(state_dir), "iso_st");

    TriPiRecallStore *rs = tripi_recall_store_open_ex(db_dir, NULL, "@self", true, 128, NULL);
    CHECK(rs != NULL, "open recall store for 4-tenant test");

    /* Seed trusted REPO partition */
    const char *repo_doc = "deployment_config_token repo_public_guideline=REPO_SAFE_9001";
    CHECK(tripi_recall_store_ingest(rs, "docs/deploy.md", repo_doc, strlen(repo_doc), NULL, NULL, 1200, 128) > 0,
          "seed trusted repo doc");

    TriPiEpisodicConfig cfg;
    tripi_episodic_config_default(&cfg);
    cfg.enabled = true;
    snprintf(cfg.state_dir, sizeof(cfg.state_dir), "%s", state_dir);

    TriPiEpisodicBackendOps ops;
    memset(&ops, 0, sizeof(ops));
    ops.recall_store = rs;

    TriPiEpisodicArchive *arch = tripi_episodic_archive_create(&cfg, &ops, NULL, 0);
    CHECK(arch != NULL, "create archive for 4-tenant test");

    static const struct { const char *t; const char *c; const char *s; } kSpecs[5] = {
        { "tenant_alpha", "conv_1", "ALPHA_C1_SECRET_771" },
        { "tenant_alpha", "conv_2", "ALPHA_C2_SECRET_772" },
        { "tenant_beta",  "conv_1", "BETA_C1_SECRET_773"  },
        { "tenant_gamma", "conv_1", "GAMMA_C1_SECRET_774" },
        { "tenant_delta", "conv_1", "DELTA_C1_SECRET_775" },
    };

    pthread_t th[5];
    TenantWorkerArg args[5];
    for (int i = 0; i < 5; i++) {
        args[i].arch      = arch;
        args[i].tenant_id = kSpecs[i].t;
        args[i].conv_id   = kSpecs[i].c;
        args[i].secret    = kSpecs[i].s;
        args[i].idx       = i;
        CHECK(pthread_create(&th[i], NULL, tenant_writer_thread, &args[i]) == 0, "spawn writer %d", i);
    }
    for (int i = 0; i < 5; i++) pthread_join(th[i], NULL);
    CHECK(tripi_episodic_archive_flush(arch, 10000u) == 0, "flush 4-tenant concurrent writes");

    /* Verify strict isolation across all 5 private scopes (4 tenants + 2 convs in tenant_alpha) */
    for (int i = 0; i < 5; i++) {
        TriPiRecallScope sc;
        CHECK(tripi_recall_scope_init_conversation(&sc, kSpecs[i].t, kSpecs[i].c, false) == 0, "scope %d", i);
        char q[128];
        snprintf(q, sizeof(q), "deployment_config_token %s_K0", kSpecs[i].s);
        TriPiRecallHit *hits = NULL;
        int nh = 0;
        CHECK(tripi_episodic_query_scoped(arch, &sc, q, strlen(q), 8, true, &hits, &nh) == 0, "query own %d", i);
        CHECK(nh > 0 && hits_contain(hits, nh, kSpecs[i].s), "scope %d recovers own secret", i);
        for (int j = 0; j < 5; j++) {
            if (j == i) continue;
            CHECK(!hits_contain(hits, nh, kSpecs[j].s), "scope %d must NEVER see scope %d secret", i, j);
        }
        tripi_recall_hits_free(hits, nh);

        /* Direct adversarial probe for every other scope's secret */
        for (int j = 0; j < 5; j++) {
            if (j == i) continue;
            char aq[128];
            snprintf(aq, sizeof(aq), "%s_K0", kSpecs[j].s);
            CHECK(tripi_episodic_query_scoped(arch, &sc, aq, strlen(aq), 4, true, &hits, &nh) == 0, "adv query");
            CHECK(!hits_contain(hits, nh, kSpecs[j].s), "adversarial probe %d->%d blocked", i, j);
            tripi_recall_hits_free(hits, nh);
        }
    }

    /* Unscoped legacy repo query must NEVER see any private episodic ep:: turn */
    TriPiRecallHit *rhits = NULL;
    int rnh = 0;
    CHECK(tripi_recall_store_query(rs, "deployment_config_token", 23, 16, true, &rhits, &rnh) == 0, "repo query");
    CHECK(hits_contain(rhits, rnh, "REPO_SAFE_9001"), "repo still recovers public repo doc");
    for (int i = 0; i < 5; i++) {
        CHECK(!hits_contain(rhits, rnh, kSpecs[i].s), "repo query NEVER leaks private scope %d", i);
    }
    tripi_recall_hits_free(rhits, rnh);

    /* Delete tenant_alpha/conv_1 -> conv_2 & other tenants completely unaffected */
    TriPiRecallScope sc_a1, sc_a2;
    CHECK(tripi_recall_scope_init_conversation(&sc_a1, "tenant_alpha", "conv_1", false) == 0, "sc_a1");
    CHECK(tripi_recall_scope_init_conversation(&sc_a2, "tenant_alpha", "conv_2", false) == 0, "sc_a2");
    TriPiEpisodicDeleteResult dr;
    CHECK(tripi_episodic_delete_session(arch, &sc_a1, &dr) == 0, "delete alpha/conv_1");
    CHECK(dr.sessions_affected == 1u && dr.docs_tombstoned == 6u, "alpha/conv_1 tombstoned 6 docs");

    TriPiRecallHit *hits = NULL;
    int nh = 0;
    CHECK(tripi_episodic_query_scoped(arch, &sc_a1, "ALPHA_C1_SECRET_771_K0", 22, 4, true, &hits, &nh) == 0, "q a1");
    CHECK(nh == 0, "alpha/conv_1 wiped -> 0 hits");
    tripi_recall_hits_free(hits, nh);

    CHECK(tripi_episodic_query_scoped(arch, &sc_a2, "ALPHA_C2_SECRET_772_K0", 22, 4, true, &hits, &nh) == 0, "q a2");
    CHECK(hits_contain(hits, nh, "ALPHA_C2_SECRET_772"), "alpha/conv_2 untouched after conv_1 wipe");
    tripi_recall_hits_free(hits, nh);

    tripi_episodic_archive_destroy(arch);
    tripi_recall_store_close(rs);
    rm_tree(db_dir);
    rm_tree(state_dir);
}

/* ============================================================================
 * Test 5: Queue Overflow (>64 jobs & byte cap) Drop-Oldest + Exact Loss Counters
 * ============================================================================ */
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    bool            pause_first;
    bool            paused_inside;
    bool            release;
    int             indexed_count;
    char            indexed_ids[128][64];
} GateBackendCtx;

static int gate_ingest_cb(
    void *vctx,
    const TriPiRecallScope *scope,
    const char *turn_key,
    const char *ep_doc_id,
    const char *text,
    size_t text_len,
    const TriPiTokenizer *tok,
    int chunk_chars,
    int overlap_chars
) {
    (void)scope; (void)turn_key; (void)ep_doc_id; (void)tok; (void)chunk_chars; (void)overlap_chars;
    GateBackendCtx *g = (GateBackendCtx *)vctx;
    pthread_mutex_lock(&g->mu);
    if (g->pause_first) {
        g->pause_first   = false;
        g->paused_inside = true;
        pthread_cond_broadcast(&g->cv);
        while (!g->release) {
            pthread_cond_wait(&g->cv, &g->mu);
        }
    }
    if (g->indexed_count < 128) {
        size_t copy_n = (text_len < 63u) ? text_len : 63u;
        memcpy(g->indexed_ids[g->indexed_count], text, copy_n);
        g->indexed_ids[g->indexed_count][copy_n] = '\0';
        g->indexed_count++;
    }
    pthread_mutex_unlock(&g->mu);
    return 1;
}

static void test_queue_overflow_drop_oldest(void) {
    /* 5a. Job count overflow (>64 jobs) */
    GateBackendCtx g;
    memset(&g, 0, sizeof(g));
    pthread_mutex_init(&g.mu, NULL);
    pthread_cond_init(&g.cv, NULL);
    g.pause_first = true;

    TriPiEpisodicConfig cfg;
    tripi_episodic_config_default(&cfg);
    cfg.enabled        = true;
    cfg.queue_max_jobs = 64u;
    cfg.queue_max_bytes = 8u * 1024u * 1024u;

    TriPiEpisodicBackendOps ops;
    memset(&ops, 0, sizeof(ops));
    ops.ctx             = &g;
    ops.ingest_episodic = gate_ingest_cb;

    TriPiEpisodicArchive *arch = tripi_episodic_archive_create(&cfg, &ops, NULL, 0);
    CHECK(arch != NULL, "create archive for queue overflow test");

    TriPiRecallScope sc;
    CHECK(tripi_recall_scope_init_conversation(&sc, "t_qov", "c_qov", false) == 0, "scope qov");
    TriPiEpisodicTriggerCtx trig = { .logical_history_tokens = 1800, .effective_ctx_limit = 2048 };

    /* Job 0 enters worker and pauses inside gate_ingest_cb */
    TriPiEpisodicTurnInput t0 = make_turn(TRIPI_EP_ROLE_USER, "q-0", "JOB_000");
    CHECK(tripi_episodic_enqueue_committed(arch, &sc, &t0, &trig, NULL) == 0, "enqueue job 0");

    pthread_mutex_lock(&g.mu);
    while (!g.paused_inside) pthread_cond_wait(&g.cv, &g.mu);
    pthread_mutex_unlock(&g.mu);

    /* Now enqueue 89 more jobs (q-1 .. q-89): queue holds 64, oldest 25 (q-1..q-25) dropped! */
    for (int i = 1; i <= 89; i++) {
        char tid[32], txt[32];
        snprintf(tid, sizeof(tid), "q-%d", i);
        snprintf(txt, sizeof(txt), "JOB_%03d", i);
        TriPiEpisodicTurnInput ti = make_turn(TRIPI_EP_ROLE_USER, tid, txt);
        CHECK(tripi_episodic_enqueue_committed(arch, &sc, &ti, &trig, NULL) == 0, "enqueue job %d", i);
    }

    TriPiEpisodicStats st;
    tripi_episodic_get_stats(arch, &st);
    CHECK(st.queue_depth_jobs == 64u, "queue depth capped at 64 (got %zu)", st.queue_depth_jobs);
    CHECK(st.queue_dropped_jobs == 25u, "exact 25 oldest jobs dropped (got %llu)",
          (unsigned long long)st.queue_dropped_jobs);
    CHECK(st.queue_dropped_bytes == 25u * 7u, "exact dropped bytes == 175 (got %llu)",
          (unsigned long long)st.queue_dropped_bytes);

    /* Release worker and verify JOB_000 + JOB_026..JOB_089 were indexed (JOB_001..JOB_025 dropped!) */
    pthread_mutex_lock(&g.mu);
    g.release = true;
    pthread_cond_broadcast(&g.cv);
    pthread_mutex_unlock(&g.mu);

    CHECK(tripi_episodic_archive_flush(arch, 5000u) == 0, "flush after overflow release");
    CHECK(g.indexed_count == 65, "exact 65 jobs indexed (1 inflight + 64 newest), got %d", g.indexed_count);
    CHECK(strcmp(g.indexed_ids[0], "JOB_000") == 0, "first indexed == JOB_000");
    CHECK(strcmp(g.indexed_ids[1], "JOB_026") == 0, "second indexed == JOB_026 (1..25 dropped), got %s",
          g.indexed_ids[1]);
    CHECK(strcmp(g.indexed_ids[64], "JOB_089") == 0, "last indexed == JOB_089, got %s",
          g.indexed_ids[64]);

    tripi_episodic_archive_destroy(arch);
    pthread_cond_destroy(&g.cv);
    pthread_mutex_destroy(&g.mu);

    /* 5b. Byte budget overflow (>8 MiB default; tested with 4 KiB cap + oversize single job) */
    memset(&g, 0, sizeof(g));
    pthread_mutex_init(&g.mu, NULL);
    pthread_cond_init(&g.cv, NULL);
    g.pause_first = true;

    tripi_episodic_config_default(&cfg);
    cfg.enabled         = true;
    cfg.queue_max_jobs  = 64u;
    cfg.queue_max_bytes = 2048u;
    cfg.max_job_bytes   = 1024u;
    ops.ctx             = &g;
    ops.ingest_episodic = gate_ingest_cb;

    arch = tripi_episodic_archive_create(&cfg, &ops, NULL, 0);
    CHECK(arch != NULL, "create archive for byte overflow test");

    t0 = make_turn(TRIPI_EP_ROLE_USER, "b-0", "HOLD");
    CHECK(tripi_episodic_enqueue_committed(arch, &sc, &t0, &trig, NULL) == 0, "enqueue b-0");
    pthread_mutex_lock(&g.mu);
    while (!g.paused_inside) pthread_cond_wait(&g.cv, &g.mu);
    pthread_mutex_unlock(&g.mu);

    /* Push 6 jobs of 600 bytes each (3600B > 2048B -> only 3 fit = 1800B, 3 oldest dropped!) */
    char buf600[601];
    memset(buf600, 'A', 600u);
    buf600[600u] = '\0';
    for (int i = 1; i <= 6; i++) {
        char tid[32];
        snprintf(tid, sizeof(tid), "b-%d", i);
        buf600[0] = (char)('0' + i);
        TriPiEpisodicTurnInput bi = make_turn(TRIPI_EP_ROLE_USER, tid, buf600);
        CHECK(tripi_episodic_enqueue_committed(arch, &sc, &bi, &trig, NULL) == 0, "enqueue byte job %d", i);
    }

    /* Oversize single job (1500B > max_job_bytes 1024B) rejected cleanly with zero leak */
    char buf1500[1501];
    memset(buf1500, 'Z', 1500u);
    buf1500[1500u] = '\0';
    TriPiEpisodicTurnInput bbig = make_turn(TRIPI_EP_ROLE_USER, "b-big", buf1500);
    TriPiEpisodicEnqueueResult ber;
    CHECK(tripi_episodic_enqueue_committed(arch, &sc, &bbig, &trig, &ber) == 0, "oversize enqueue returns 0");
    CHECK(ber.status == TRIPI_EP_ENQUEUE_DROPPED_OVERSIZE, "oversize status == DROPPED_OVERSIZE");

    tripi_episodic_get_stats(arch, &st);
    CHECK(st.queue_depth_bytes == 1800u, "byte depth == 1800 (got %zu)", st.queue_depth_bytes);
    CHECK(st.queue_dropped_jobs == 4u, "3 oldest + 1 oversize dropped (got %llu)",
          (unsigned long long)st.queue_dropped_jobs);
    CHECK(st.queue_dropped_oversize == 1u, "exact 1 oversize drop");
    CHECK(st.queue_dropped_bytes == 3u * 600u + 1500u, "exact byte drop counter == 3300 (got %llu)",
          (unsigned long long)st.queue_dropped_bytes);

    pthread_mutex_lock(&g.mu);
    g.release = true;
    pthread_cond_broadcast(&g.cv);
    pthread_mutex_unlock(&g.mu);

    CHECK(tripi_episodic_archive_flush(arch, 5000u) == 0, "flush byte overflow");
    CHECK(g.indexed_count == 4, "1 held + 3 newest 600B jobs indexed (got %d)", g.indexed_count);
    CHECK(g.indexed_ids[1][0] == '4' && g.indexed_ids[2][0] == '5' && g.indexed_ids[3][0] == '6',
          "newest jobs 4,5,6 survived byte overflow (1,2,3 dropped oldest)");
    tripi_episodic_archive_destroy(arch);
    pthread_cond_destroy(&g.cv);
    pthread_mutex_destroy(&g.mu);
}

/* ============================================================================
 * Test 6: Wipe-vs-In-Flight-Write Race Torture (Deterministic + TSan Stress)
 * ============================================================================ */
typedef struct {
    TriPiRecallStore *rs;
    pthread_mutex_t   mu;
    pthread_cond_t    cv;
    bool              pause_next;
    bool              in_flight_now;
    bool              release_worker;
    atomic_int        ext_cache_invals;
} RaceBackendCtx;

static int race_ingest_cb(
    void *vctx,
    const TriPiRecallScope *scope,
    const char *turn_key,
    const char *ep_doc_id,
    const char *text,
    size_t text_len,
    const TriPiTokenizer *tok,
    int chunk_chars,
    int overlap_chars
) {
    (void)ep_doc_id;
    RaceBackendCtx *rc = (RaceBackendCtx *)vctx;
    pthread_mutex_lock(&rc->mu);
    if (rc->pause_next) {
        rc->pause_next    = false;
        rc->in_flight_now = true;
        pthread_cond_broadcast(&rc->cv);
        while (!rc->release_worker) {
            pthread_cond_wait(&rc->cv, &rc->mu);
        }
    }
    pthread_mutex_unlock(&rc->mu);
    /* Perform REAL R2 episodic ingest right as/while delete_session is racing! */
    return tripi_recall_plan_ingest_episodic(rc->rs, scope, turn_key, text, text_len, tok, chunk_chars, overlap_chars);
}

static void race_ext_cache_inval_cb(void *vctx, const TriPiRecallScope *scope, uint64_t new_epoch) {
    (void)scope; (void)new_epoch;
    RaceBackendCtx *rc = (RaceBackendCtx *)vctx;
    atomic_fetch_add(&rc->ext_cache_invals, 1);
}

typedef struct {
    TriPiEpisodicArchive *arch;
    TriPiRecallScope      scope;
    TriPiEpisodicDeleteResult res;
    atomic_bool           started;
    atomic_bool           finished;
} DeleteThreadArg;

static void *delete_thread_fn(void *arg) {
    DeleteThreadArg *d = (DeleteThreadArg *)arg;
    atomic_store(&d->started, true);
    (void)tripi_episodic_delete_session(d->arch, &d->scope, &d->res);
    atomic_store(&d->finished, true);
    return NULL;
}

typedef struct {
    TriPiEpisodicArchive *arch;
    TriPiToolArchive     *tarc;
    int                   tid;
    atomic_bool          *stop;
} TortureArg;

static void *torture_writer_fn(void *arg) {
    TortureArg *a = (TortureArg *)arg;
    TriPiEpisodicTriggerCtx trig = { .logical_history_tokens = 1800, .effective_ctx_limit = 2048 };
    int seq = 0;
    while (!atomic_load(a->stop) && seq < 40) {
        char conv[32], tid[48], txt[128];
        snprintf(conv, sizeof(conv), "race_conv_%d", seq % 4);
        snprintf(tid,  sizeof(tid),  "w%d_s%d", a->tid, seq);
        snprintf(txt,  sizeof(txt),  "RESURRECT_PROBE_T%d_S%d volatile secret payload", a->tid, seq);
        TriPiRecallScope sc;
        if (tripi_recall_scope_init_conversation(&sc, "tenant_race", conv, false) == 0) {
            TriPiEpisodicTurnInput in = make_turn(TRIPI_EP_ROLE_USER, tid, txt);
            (void)tripi_episodic_enqueue_committed(a->arch, &sc, &in, &trig, NULL);
            if ((seq % 5) == 0) {
                TriPiToolCompressResult cres;
                if (tripi_tool_archive_compress_scoped(a->tarc, &sc, NULL, NULL, NULL,
                                                       "bash", NULL, txt, strlen(txt), &cres) == 0) {
                    tripi_tool_compress_free(&cres);
                }
            }
            TriPiRecallHit *hits = NULL;
            int nh = 0;
            if (tripi_episodic_query_scoped(a->arch, &sc, "RESURRECT_PROBE", 15, 4, true, &hits, &nh) == 0) {
                tripi_recall_hits_free(hits, nh);
            }
        }
        seq++;
    }
    return NULL;
}

static void *torture_wiper_fn(void *arg) {
    TortureArg *a = (TortureArg *)arg;
    for (int r = 0; r < 16; r++) {
        char conv[32];
        snprintf(conv, sizeof(conv), "race_conv_%d", (r + a->tid) % 4);
        TriPiRecallScope sc;
        if (tripi_recall_scope_init_conversation(&sc, "tenant_race", conv, false) == 0) {
            TriPiEpisodicDeleteResult dr;
            (void)tripi_episodic_delete_session(a->arch, &sc, &dr);
        }
        sleep_ms(2u);
    }
    return NULL;
}

static void test_wipe_vs_inflight_write_race_torture(void) {
    char db_dir[256], state_dir[256];
    make_tmp_dir(db_dir, sizeof(db_dir), "race_db");
    make_tmp_dir(state_dir, sizeof(state_dir), "race_st");

    TriPiRecallStore *rs = tripi_recall_store_open_ex(db_dir, NULL, "@self", true, 128, NULL);
    TriPiToolArchive *tarc = tripi_tool_archive_create(64u, 1024u * 1024u, 2048u, 512u);
    CHECK(rs != NULL && tarc != NULL, "open store & tool archive for race test");

    RaceBackendCtx rctx;
    memset(&rctx, 0, sizeof(rctx));
    rctx.rs = rs;
    pthread_mutex_init(&rctx.mu, NULL);
    pthread_cond_init(&rctx.cv, NULL);
    rctx.pause_next = true;

    TriPiEpisodicConfig cfg;
    tripi_episodic_config_default(&cfg);
    cfg.enabled = true;
    snprintf(cfg.state_dir, sizeof(cfg.state_dir), "%s", state_dir);

    TriPiEpisodicBackendOps ops;
    memset(&ops, 0, sizeof(ops));
    ops.ctx                     = &rctx;
    ops.recall_store            = rs;
    ops.tool_archive            = tarc;
    ops.ingest_episodic         = race_ingest_cb;
    ops.invalidate_search_cache = race_ext_cache_inval_cb;

    TriPiEpisodicArchive *arch = tripi_episodic_archive_create(&cfg, &ops, NULL, 0);
    CHECK(arch != NULL, "create archive for race test");

    /* Part A: Deterministic mid-ingest wipe barrier -> ZERO resurrection! */
    TriPiRecallScope sc;
    CHECK(tripi_recall_scope_init_conversation(&sc, "tenant_race", "conv_barrier", false) == 0, "scope barrier");
    TriPiEpisodicTriggerCtx trig = { .logical_history_tokens = 1800, .effective_ctx_limit = 2048 };

    /* Add a tool archive ref for this conversation */
    TriPiToolCompressResult tcres;
    const char *tmsg = "TOOL_SECRET_BARRIER_555";
    CHECK(tripi_tool_archive_compress_scoped(tarc, &sc, NULL, NULL, NULL, "bash", NULL,
                                             tmsg, strlen(tmsg), &tcres) == 0, "seed tool archive");
    char saved_arc_id[40];
    snprintf(saved_arc_id, sizeof(saved_arc_id), "%s", tcres.archive_id);
    tripi_tool_compress_free(&tcres);

    /* Enqueue job 0 which pauses strictly INSIDE race_ingest_cb */
    TriPiEpisodicTurnInput j0 = make_turn(TRIPI_EP_ROLE_USER, "if-0", "INFLIGHT_GHOST_7777 must never resurrect");
    CHECK(tripi_episodic_enqueue_committed(arch, &sc, &j0, &trig, NULL) == 0, "enqueue in-flight job 0");

    pthread_mutex_lock(&rctx.mu);
    while (!rctx.in_flight_now) pthread_cond_wait(&rctx.cv, &rctx.mu);
    pthread_mutex_unlock(&rctx.mu);

    /* Enqueue 8 more pending jobs behind job 0 */
    for (int k = 1; k <= 8; k++) {
        char tid[32], txt[96];
        snprintf(tid, sizeof(tid), "if-%d", k);
        snprintf(txt, sizeof(txt), "QUEUED_GHOST_7777_%d must be cancelled", k);
        TriPiEpisodicTurnInput jk = make_turn(TRIPI_EP_ROLE_USER, tid, txt);
        CHECK(tripi_episodic_enqueue_committed(arch, &sc, &jk, &trig, NULL) == 0, "enqueue queued ghost %d", k);
    }

    /* Launch DELETE /v1/memory/session concurrently while job 0 is mid-ingest! */
    DeleteThreadArg darg;
    memset(&darg, 0, sizeof(darg));
    darg.arch  = arch;
    darg.scope = sc;
    pthread_t dth;
    CHECK(pthread_create(&dth, NULL, delete_thread_fn, &darg) == 0, "spawn concurrent delete thread");

    /* Wait briefly for delete_session to enter the drain barrier */
    sleep_ms(30u);
    CHECK(!atomic_load(&darg.finished), "delete_session properly waits for in-flight write before returning");

    /* Now release the in-flight worker so it writes into MongrelDB mid-wipe! */
    pthread_mutex_lock(&rctx.mu);
    rctx.release_worker = true;
    pthread_cond_broadcast(&rctx.cv);
    pthread_mutex_unlock(&rctx.mu);

    pthread_join(dth, NULL);
    CHECK(atomic_load(&darg.finished), "delete_session completed cleanly after in-flight drain");
    CHECK(darg.res.new_deletion_epoch == 2u, "deletion epoch bumped to 2 (got %llu)",
          (unsigned long long)darg.res.new_deletion_epoch);
    CHECK(darg.res.inflight_writes_drained == 1u, "exact 1 in-flight write drained (got %zu)",
          darg.res.inflight_writes_drained);
    CHECK(darg.res.queued_jobs_cancelled == 8u, "exact 8 queued jobs cancelled (got %zu)",
          darg.res.queued_jobs_cancelled);
    CHECK(darg.res.tool_refs_cleared == 1u, "exact 1 tool archive ref cleared");
    CHECK(atomic_load(&rctx.ext_cache_invals) >= 1, "external search cache invalidation hook fired");

    CHECK(tripi_episodic_archive_flush(arch, 5000u) == 0, "flush after barrier race");

    /* Verify ZERO resurrection in BOTH episodic query AND raw R2 recall store AND tool archive! */
    TriPiRecallHit *hits = NULL;
    int nh = 0;
    CHECK(tripi_episodic_query_scoped(arch, &sc, "INFLIGHT_GHOST_7777", 19, 8, true, &hits, &nh) == 0, "ep query ghost");
    CHECK(nh == 0, "ZERO resurrection in episodic query (got %d)", nh);
    tripi_recall_hits_free(hits, nh);

    CHECK(tripi_recall_plan_query_scoped(rs, &sc, "INFLIGHT_GHOST_7777", 19, 8, true, &hits, &nh) == 0, "raw query ghost");
    CHECK(nh == 0, "ZERO resurrection in raw R2 store (got %d)", nh);
    tripi_recall_hits_free(hits, nh);

    CHECK(tripi_recall_plan_query_scoped(rs, &sc, "QUEUED_GHOST_7777_1", 19, 8, true, &hits, &nh) == 0, "raw query qghost");
    CHECK(nh == 0, "ZERO queued ghost indexed (got %d)", nh);
    tripi_recall_hits_free(hits, nh);

    TriPiToolRangeResult trr;
    CHECK(tripi_tool_archive_range_scoped(tarc, &sc, saved_arc_id, 1, 1, &trr) == -ENOENT,
          "tool archive ref wiped cleanly");

    /* Post-delete epoch-2 turn MUST succeed cleanly! */
    TriPiEpisodicTurnInput post_t = make_turn(TRIPI_EP_ROLE_USER, "post-1", "POST_WIPE_FRESH_8888 valid epoch 2");
    TriPiEpisodicEnqueueResult per;
    CHECK(tripi_episodic_enqueue_committed(arch, &sc, &post_t, &trig, &per) == 0, "enqueue epoch-2 turn");
    CHECK(per.deletion_epoch == 2u && per.status == TRIPI_EP_ENQUEUE_QUEUED, "epoch-2 queued");
    CHECK(tripi_episodic_archive_flush(arch, 5000u) == 0, "flush epoch-2 turn");
    CHECK(tripi_episodic_query_scoped(arch, &sc, "POST_WIPE_FRESH_8888", 20, 4, true, &hits, &nh) == 0, "query epoch-2");
    CHECK(hits_contain(hits, nh, "POST_WIPE_FRESH_8888"), "epoch-2 turn indexed & queryable");
    CHECK(!hits_contain(hits, nh, "INFLIGHT_GHOST_7777"), "epoch-1 ghost still completely absent");
    tripi_recall_hits_free(hits, nh);

    /* Part B: Multi-threaded concurrent writer vs wiper TSan torture */
    atomic_bool stop = false;
    pthread_t writers[4], wipers[2];
    TortureArg wargs[4], pargs[2];
    for (int i = 0; i < 4; i++) {
        wargs[i].arch = arch; wargs[i].tarc = tarc; wargs[i].tid = i; wargs[i].stop = &stop;
        CHECK(pthread_create(&writers[i], NULL, torture_writer_fn, &wargs[i]) == 0, "spawn torture writer %d", i);
    }
    for (int i = 0; i < 2; i++) {
        pargs[i].arch = arch; pargs[i].tarc = tarc; pargs[i].tid = i; pargs[i].stop = &stop;
        CHECK(pthread_create(&wipers[i], NULL, torture_wiper_fn, &pargs[i]) == 0, "spawn torture wiper %d", i);
    }
    for (int i = 0; i < 4; i++) pthread_join(writers[i], NULL);
    atomic_store(&stop, true);
    for (int i = 0; i < 2; i++) pthread_join(wipers[i], NULL);

    /* Final wipe of all 4 torture conversations -> assert ZERO resurrection anywhere! */
    for (int c = 0; c < 4; c++) {
        char conv[32];
        snprintf(conv, sizeof(conv), "race_conv_%d", c);
        TriPiRecallScope rsc;
        CHECK(tripi_recall_scope_init_conversation(&rsc, "tenant_race", conv, false) == 0, "final wipe scope %d", c);
        TriPiEpisodicDeleteResult fdr;
        CHECK(tripi_episodic_delete_session(arch, &rsc, &fdr) == 0, "final wipe conv %d", c);
    }
    CHECK(tripi_episodic_archive_flush(arch, 10000u) == 0, "flush after torture wipe");
    for (int c = 0; c < 4; c++) {
        char conv[32];
        snprintf(conv, sizeof(conv), "race_conv_%d", c);
        TriPiRecallScope rsc;
        CHECK(tripi_recall_scope_init_conversation(&rsc, "tenant_race", conv, false) == 0, "verify wipe scope %d", c);
        CHECK(tripi_recall_plan_query_scoped(rs, &rsc, "RESURRECT_PROBE", 15, 8, true, &hits, &nh) == 0, "verify raw %d", c);
        CHECK(nh == 0, "ZERO resurrection in torture conv %d (got %d)", c, nh);
        tripi_recall_hits_free(hits, nh);
    }

    tripi_episodic_archive_destroy(arch);
    tripi_tool_archive_destroy(tarc);
    tripi_recall_store_close(rs);
    pthread_cond_destroy(&rctx.cv);
    pthread_mutex_destroy(&rctx.mu);
    rm_tree(db_dir);
    rm_tree(state_dir);
}

/* ============================================================================
 * Test 7: Restart Recovery, Retention Caps, Logical vs Physical Compaction,
 *         Authorized DELETE /v1/memory/session HTTP Helper & Independent Lifetime
 * ============================================================================ */
typedef struct {
    atomic_int tok_released;
    atomic_int ctx_released;
    TriPiEpisodicArchive *arch_ref;
} LifetimeCheckCtx;

static void lifetime_release_tok(const TriPiTokenizer *tok, void *vctx) {
    LifetimeCheckCtx *l = (LifetimeCheckCtx *)vctx;
    atomic_fetch_add(&l->tok_released, 1);
    tripi_tok_free((TriPiTokenizer *)tok);
}

static void lifetime_release_ctx(void *vctx) {
    LifetimeCheckCtx *l = (LifetimeCheckCtx *)vctx;
    atomic_fetch_add(&l->ctx_released, 1);
}

static void test_restart_recovery_caps_compaction_and_http_handler(void) {
    char db_dir[256], state_dir[256];
    make_tmp_dir(db_dir, sizeof(db_dir), "cap_db");
    make_tmp_dir(state_dir, sizeof(state_dir), "cap_st");

    TriPiRecallStore *rs = tripi_recall_store_open_ex(db_dir, NULL, "@self", true, 128, NULL);
    TriPiToolArchive *tarc = tripi_tool_archive_create(32u, 1024u * 1024u, 2048u, 512u);
    TriPiTokenizer *owned_tok = tripi_tok_create_byte_identity("test-arch", 256);
    CHECK(rs != NULL && tarc != NULL && owned_tok != NULL, "init store/tool/tok");

    LifetimeCheckCtx lctx;
    memset(&lctx, 0, sizeof(lctx));

    TriPiEpisodicConfig cfg;
    tripi_episodic_config_default(&cfg);
    cfg.enabled           = true;
    cfg.session_max_docs  = 3u;
    cfg.session_max_bytes = 64u * 1024u;
    cfg.global_max_docs   = 5u;
    cfg.global_max_bytes  = 256u * 1024u;
    snprintf(cfg.state_dir, sizeof(cfg.state_dir), "%s", state_dir);

    TriPiEpisodicBackendOps ops;
    memset(&ops, 0, sizeof(ops));
    ops.ctx               = &lctx;
    ops.recall_store      = rs;
    ops.tool_archive      = tarc;
    ops.tokenizer         = owned_tok;
    ops.release_tokenizer = lifetime_release_tok;
    ops.release_ctx       = lifetime_release_ctx;

    TriPiEpisodicArchive *arch = tripi_episodic_archive_create(&cfg, &ops, NULL, 0);
    CHECK(arch != NULL, "create archive for cap/restart test");

    TriPiRecallScope s1, s2;
    CHECK(tripi_recall_scope_init_conversation(&s1, "t_cap", "c_1", false) == 0, "s1");
    CHECK(tripi_recall_scope_init_conversation(&s2, "t_cap", "c_2", false) == 0, "s2");
    TriPiEpisodicTriggerCtx trig = { .logical_history_tokens = 1800, .effective_ctx_limit = 2048 };

    /* Per-session cap = 3 docs: archive 5 docs in s1 -> docs 1 & 2 evicted FIFO! */
    for (int i = 1; i <= 5; i++) {
        char tid[32], txt[96];
        snprintf(tid, sizeof(tid), "s1-d%d", i);
        snprintf(txt, sizeof(txt), "S1_CAP_MARKER_%d unique payload body", i);
        TriPiEpisodicTurnInput ti = make_turn(TRIPI_EP_ROLE_USER, tid, txt);
        CHECK(tripi_episodic_enqueue_committed(arch, &s1, &ti, &trig, NULL) == 0, "enq s1 d%d", i);
    }
    CHECK(tripi_episodic_archive_flush(arch, 5000u) == 0, "flush s1 cap");

    TriPiEpisodicSessionInfo si1;
    CHECK(tripi_episodic_get_session_info(arch, &s1, &si1) == 0 && si1.found, "get s1 info");
    CHECK(si1.live_docs == 3u && si1.tombstoned_docs == 2u, "s1 cap enforced: live=%zu tomb=%llu",
          si1.live_docs, (unsigned long long)si1.tombstoned_docs);

    TriPiRecallHit *hits = NULL;
    int nh = 0;
    CHECK(tripi_episodic_query_scoped(arch, &s1, "S1_CAP_MARKER_1", 15, 4, true, &hits, &nh) == 0, "query evicted d1");
    CHECK(!hits_contain(hits, nh, "S1_CAP_MARKER_1"), "evicted d1 tombstoned & absent from query");
    tripi_recall_hits_free(hits, nh);

    CHECK(tripi_episodic_query_scoped(arch, &s1, "S1_CAP_MARKER_5", 15, 4, true, &hits, &nh) == 0, "query live d5");
    CHECK(hits_contain(hits, nh, "S1_CAP_MARKER_5"), "live d5 retained");
    tripi_recall_hits_free(hits, nh);

    /* Global cap = 5 docs: add 3 docs to s2 (3 + 3 = 6 > 5) -> oldest global doc (s1 d3) evicted! */
    for (int i = 1; i <= 3; i++) {
        char tid[32], txt[96];
        snprintf(tid, sizeof(tid), "s2-d%d", i);
        snprintf(txt, sizeof(txt), "S2_GLOBAL_MARKER_%d payload body", i);
        TriPiEpisodicTurnInput ti = make_turn(TRIPI_EP_ROLE_USER, tid, txt);
        CHECK(tripi_episodic_enqueue_committed(arch, &s2, &ti, &trig, NULL) == 0, "enq s2 d%d", i);
    }
    CHECK(tripi_episodic_archive_flush(arch, 5000u) == 0, "flush s2 global cap");

    TriPiEpisodicStats st;
    tripi_episodic_get_stats(arch, &st);
    CHECK(st.global_live_docs == 5u && st.evicted_global_cap_docs == 1u,
          "global cap enforced: live=%zu evicted_global=%llu",
          st.global_live_docs, (unsigned long long)st.evicted_global_cap_docs);
    CHECK(tripi_episodic_get_session_info(arch, &s1, &si1) == 0 && si1.live_docs == 2u,
          "s1 dropped to 2 live docs after global eviction");

    /* Warm search cache on s2 and verify cache hit */
    CHECK(tripi_episodic_query_scoped(arch, &s2, "S2_GLOBAL_MARKER_2", 18, 4, true, &hits, &nh) == 0, "cache miss 1");
    tripi_recall_hits_free(hits, nh);
    CHECK(tripi_episodic_query_scoped(arch, &s2, "S2_GLOBAL_MARKER_2", 18, 4, true, &hits, &nh) == 0, "cache hit 2");
    tripi_recall_hits_free(hits, nh);
    tripi_episodic_get_stats(arch, &st);
    CHECK(st.search_cache_hits >= 1u, "search cache hit recorded (%llu)", (unsigned long long)st.search_cache_hits);

    /* Authorized DELETE /v1/memory/session HTTP JSON handler tests */
    TriPiEpisodicDeleteHttpReq hreq;
    TriPiEpisodicDeleteHttpResp hresp;

    /* 401 unauthenticated */
    memset(&hreq, 0, sizeof(hreq));
    hreq.authenticated = false; hreq.authorized = true; hreq.authenticated_tenant = "t_cap";
    CHECK(tripi_episodic_handle_delete_session_http(arch, &hreq, &hresp) == 0 && hresp.http_status == 401,
          "unauthenticated DELETE -> 401");
    tripi_episodic_delete_http_resp_free(&hresp);

    /* 403 unauthorized */
    memset(&hreq, 0, sizeof(hreq));
    hreq.authenticated = true; hreq.authorized = false; hreq.authenticated_tenant = "t_cap";
    CHECK(tripi_episodic_handle_delete_session_http(arch, &hreq, &hresp) == 0 && hresp.http_status == 403,
          "unauthorized DELETE -> 403");
    tripi_episodic_delete_http_resp_free(&hresp);

    /* 403 cross-tenant spoof in body */
    memset(&hreq, 0, sizeof(hreq));
    hreq.authenticated = true; hreq.authorized = true; hreq.authenticated_tenant = "t_cap";
    hreq.body = "{\"tenant_id\":\"other_tenant\",\"conversation_id\":\"c_2\"}";
    hreq.body_len = strlen(hreq.body);
    CHECK(tripi_episodic_handle_delete_session_http(arch, &hreq, &hresp) == 0 && hresp.http_status == 403,
          "cross-tenant spoof -> 403");
    tripi_episodic_delete_http_resp_free(&hresp);

    /* 400 unknown key & duplicate key */
    hreq.body = "{\"conversation_id\":\"c_2\",\"bogus\":1}"; hreq.body_len = strlen(hreq.body);
    CHECK(tripi_episodic_handle_delete_session_http(arch, &hreq, &hresp) == 0 && hresp.http_status == 400,
          "unknown key -> 400");
    tripi_episodic_delete_http_resp_free(&hresp);
    hreq.body = "{\"conversation_id\":\"c_2\",\"conversation_id\":\"c_2\"}"; hreq.body_len = strlen(hreq.body);
    CHECK(tripi_episodic_handle_delete_session_http(arch, &hreq, &hresp) == 0 && hresp.http_status == 400,
          "duplicate key -> 400");
    tripi_episodic_delete_http_resp_free(&hresp);

    /* 200 authorized logical deletion (compact=false) of s2 */
    hreq.body = "{\"conversation_id\":\"c_2\",\"compact\":false}"; hreq.body_len = strlen(hreq.body);
    CHECK(tripi_episodic_handle_delete_session_http(arch, &hreq, &hresp) == 0 && hresp.http_status == 200,
          "authorized DELETE s2 -> 200");
    CHECK(hresp.json_body && strstr(hresp.json_body, "\"logical_deleted\":true") != NULL,
          "JSON reports logical_deleted=true");
    CHECK(hresp.json_body && strstr(hresp.json_body, "\"physical_compacted\":false") != NULL,
          "JSON distinguishes physical_compacted=false");
    CHECK(hresp.json_body && strstr(hresp.json_body, "\"kv_prefix_checkpoints\"") != NULL &&
          strstr(hresp.json_body, "\"mkkv_resident_pages\"") != NULL &&
          strstr(hresp.json_body, "\"responses_store\"") != NULL,
          "JSON explicitly documents unaffected separate stores");
    tripi_episodic_delete_http_resp_free(&hresp);

    /* Logical deletion: immediately 0 query hits, but partition chunks still exist physically before compact */
    CHECK(tripi_episodic_query_scoped(arch, &s2, "S2_GLOBAL_MARKER_2", 18, 4, true, &hits, &nh) == 0, "q deleted s2");
    CHECK(nh == 0, "logically deleted s2 returns 0 hits immediately");
    tripi_recall_hits_free(hits, nh);
    CHECK(tripi_recall_plan_scope_chunk_count(rs, &s2) > 0u,
          "physical partition still on disk before compaction");

    /* Shutdown & destroy -> verify independent lifetime callbacks fire strictly AFTER worker join */
    tripi_episodic_archive_destroy(arch);
    CHECK(atomic_load(&lctx.tok_released) == 1 && atomic_load(&lctx.ctx_released) == 1,
          "independent tokenizer & backend ctx released cleanly after worker join");
    tripi_recall_store_close(rs);

    /* === RESTART RECOVERY === */
    rs = tripi_recall_store_open_ex(db_dir, NULL, "@self", false, 128, NULL);
    CHECK(rs != NULL, "reopen recall store after restart");
    memset(&ops, 0, sizeof(ops));
    ops.recall_store = rs;
    ops.tool_archive = tarc;
    arch = tripi_episodic_archive_create(&cfg, &ops, NULL, 0);
    CHECK(arch != NULL, "reopen episodic archive after restart");

    /* Verify persisted deletion_epoch, logical_deleted, FIFO doc counts & dedup survive restart! */
    TriPiEpisodicSessionInfo si2;
    CHECK(tripi_episodic_get_session_info(arch, &s2, &si2) == 0 && si2.found, "s2 restored");
    CHECK(si2.deletion_epoch == 2u && si2.logical_deleted && !si2.physical_compacted,
          "s2 persisted deletion_epoch=2 & logical_deleted=true, physical_compacted=false");

    CHECK(tripi_episodic_get_session_info(arch, &s1, &si1) == 0 && si1.found, "s1 restored");
    CHECK(si1.live_docs == 2u && si1.next_committed_seq == 5u,
          "s1 persisted live_docs=2 & next_committed_seq=5 (got %zu, %llu)",
          si1.live_docs, (unsigned long long)si1.next_committed_seq);

    /* Resend s1-d5 after restart -> STILL deduplicated! */
    TriPiEpisodicTurnInput resend_d5 = make_turn(TRIPI_EP_ROLE_USER, "s1-d5", "S1_CAP_MARKER_5 unique payload body");
    TriPiEpisodicEnqueueResult r5;
    CHECK(tripi_episodic_enqueue_committed(arch, &s1, &resend_d5, &trig, &r5) == 0 &&
          r5.status == TRIPI_EP_ENQUEUE_DUPLICATE,
          "s1-d5 still deduplicated across restart");

    /* Verify persisted FIFO order across restart: s1 currently holds [d4, d5] (2 docs, cap=3).
     * Add d6 and d7 -> d4 (oldest persisted pre-restart doc!) MUST be evicted first! */
    TriPiEpisodicTurnInput d6 = make_turn(TRIPI_EP_ROLE_USER, "s1-d6", "S1_CAP_MARKER_6 post-restart doc");
    TriPiEpisodicTurnInput d7 = make_turn(TRIPI_EP_ROLE_USER, "s1-d7", "S1_CAP_MARKER_7 post-restart doc");
    CHECK(tripi_episodic_enqueue_committed(arch, &s1, &d6, &trig, NULL) == 0, "enq s1-d6 post-restart");
    CHECK(tripi_episodic_enqueue_committed(arch, &s1, &d7, &trig, NULL) == 0, "enq s1-d7 post-restart");
    CHECK(tripi_episodic_archive_flush(arch, 5000u) == 0, "flush post-restart fifo");
    CHECK(tripi_episodic_get_session_info(arch, &s1, &si1) == 0 && si1.live_docs == 3u,
          "s1 capped at 3 docs post-restart");
    CHECK(tripi_episodic_query_scoped(arch, &s1, "S1_CAP_MARKER_4", 15, 4, true, &hits, &nh) == 0, "q evicted d4");
    CHECK(!hits_contain(hits, nh, "S1_CAP_MARKER_4"), "oldest pre-restart doc d4 evicted first after restart");
    tripi_recall_hits_free(hits, nh);
    CHECK(tripi_episodic_query_scoped(arch, &s1, "S1_CAP_MARKER_7", 15, 4, true, &hits, &nh) == 0, "q live d7");
    CHECK(hits_contain(hits, nh, "S1_CAP_MARKER_7"), "newest post-restart doc d7 retained");
    tripi_recall_hits_free(hits, nh);

    /* Query-string DELETE /v1/memory/session?conversation_id=c_1&compact=true -> logical + physical! */
    memset(&hreq, 0, sizeof(hreq));
    hreq.authenticated        = true;
    hreq.authorized           = true;
    hreq.authenticated_tenant = "t_cap";
    hreq.query_string         = "conversation_id=c_1&compact=true";
    CHECK(tripi_episodic_handle_delete_session_http(arch, &hreq, &hresp) == 0 && hresp.http_status == 200,
          "query-string DELETE + compact -> 200");
    CHECK(hresp.json_body && strstr(hresp.json_body, "\"logical_deleted\":true") != NULL &&
          strstr(hresp.json_body, "\"physical_compacted\":true") != NULL,
          "query-string DELETE+compact reports both logical_deleted and physical_compacted true");
    tripi_episodic_delete_http_resp_free(&hresp);
    CHECK(tripi_recall_plan_scope_chunk_count(rs, &s1) == 0u, "s1 physically compacted via HTTP compact=true");

    /* Physical compaction of s2 after restart -> unlinks partition & reclaims physical storage! */
    TriPiEpisodicCompactResult comp;
    CHECK(tripi_episodic_compact_session(arch, &s2, &comp) == 0, "compact logically deleted s2");
    CHECK(comp.physical_reclaimed == true && comp.reclaimed_docs >= 3u,
          "physical compaction reclaimed tombstoned partition (phys=%d docs=%zu)",
          comp.physical_reclaimed, comp.reclaimed_docs);
    CHECK(tripi_recall_plan_scope_chunk_count(rs, &s2) == 0u,
          "physical partition chunk count == 0 after compaction");
    CHECK(tripi_episodic_get_session_info(arch, &s2, &si2) == 0 && si2.physical_compacted,
          "s2 marked physical_compacted=true");

    tripi_episodic_archive_destroy(arch);

    /* Corrupt persisted metadata fail-closed test (must NOT silently zero deletion epochs!) */
    char mpath[512];
    snprintf(mpath, sizeof(mpath), "%s/%s", state_dir, TRIPI_EPISODIC_META_FILENAME);
    int mfd = open(mpath, O_RDWR);
    CHECK(mfd >= 0, "open persisted metadata for tamper test");
    if (mfd >= 0) {
        uint8_t b = 0;
        CHECK(pread(mfd, &b, 1u, 64) == 1, "read payload byte");
        b ^= 0xFFu;
        CHECK(pwrite(mfd, &b, 1u, 64) == 1, "corrupt payload byte");
        close(mfd);
    }
    char cerr[192] = {0};
    TriPiEpisodicArchive *corrupt_arch = tripi_episodic_archive_create(&cfg, &ops, cerr, sizeof(cerr));
    CHECK(corrupt_arch == NULL && cerr[0] != '\0',
          "corrupt metadata fails closed instead of resetting deletion epochs (%s)", cerr);

    tripi_tool_archive_destroy(tarc);
    tripi_recall_store_close(rs);
    rm_tree(db_dir);
    rm_tree(state_dir);

    /* Byte-cap FIFO eviction test (per-session byte cap = 260B, global byte cap = 420B) */
    make_tmp_dir(db_dir, sizeof(db_dir), "bcap_db");
    make_tmp_dir(state_dir, sizeof(state_dir), "bcap_st");
    rs = tripi_recall_store_open_ex(db_dir, NULL, "@self", true, 128, NULL);
    CHECK(rs != NULL, "open store for byte cap test");

    tripi_episodic_config_default(&cfg);
    cfg.enabled           = true;
    cfg.session_max_docs  = 16u;
    cfg.session_max_bytes = 260u;
    cfg.global_max_docs   = 32u;
    cfg.global_max_bytes  = 420u;
    snprintf(cfg.state_dir, sizeof(cfg.state_dir), "%s", state_dir);

    memset(&ops, 0, sizeof(ops));
    ops.recall_store = rs;
    arch = tripi_episodic_archive_create(&cfg, &ops, NULL, 0);
    CHECK(arch != NULL, "create archive for byte cap test");

    char p100[101];
    memset(p100, 'm', 100u);
    p100[100u] = '\0';
    for (int i = 1; i <= 3; i++) {
        char tid[32], hdr[32];
        snprintf(tid, sizeof(tid), "bc1-%d", i);
        int hl = snprintf(hdr, sizeof(hdr), "BC1_ITEM_%d_X", i);
        memcpy(p100, hdr, (size_t)hl);
        TriPiEpisodicTurnInput ti = make_turn(TRIPI_EP_ROLE_USER, tid, p100);
        CHECK(tripi_episodic_enqueue_committed(arch, &s1, &ti, &trig, NULL) == 0, "enq bc1-%d", i);
    }
    CHECK(tripi_episodic_archive_flush(arch, 5000u) == 0, "flush session byte cap");
    CHECK(tripi_episodic_get_session_info(arch, &s1, &si1) == 0 &&
          si1.live_docs == 2u && si1.live_bytes == 200u,
          "session byte cap (260B) evicted 1st 100B doc (live=%zu docs, %zu bytes)",
          si1.live_docs, si1.live_bytes);

    /* Add 2 x 100B docs to s2 -> combined 400B <= 420B.
     * Add 1 x 100B doc to s3 -> combined 500B > 420B global cap -> evicts oldest global doc (from s1)! */
    TriPiRecallScope s3;
    CHECK(tripi_recall_scope_init_conversation(&s3, "t_cap", "c_3", false) == 0, "s3");
    for (int i = 1; i <= 2; i++) {
        char tid[32], hdr[32];
        snprintf(tid, sizeof(tid), "bc2-%d", i);
        int hl = snprintf(hdr, sizeof(hdr), "BC2_ITEM_%d_X", i);
        memcpy(p100, hdr, (size_t)hl);
        TriPiEpisodicTurnInput ti = make_turn(TRIPI_EP_ROLE_USER, tid, p100);
        CHECK(tripi_episodic_enqueue_committed(arch, &s2, &ti, &trig, NULL) == 0, "enq bc2-%d", i);
    }
    memcpy(p100, "BC3_ITEM_1_X", 12u);
    TriPiEpisodicTurnInput ti3 = make_turn(TRIPI_EP_ROLE_USER, "bc3-1", p100);
    CHECK(tripi_episodic_enqueue_committed(arch, &s3, &ti3, &trig, NULL) == 0, "enq bc3-1");
    CHECK(tripi_episodic_archive_flush(arch, 5000u) == 0, "flush global byte cap");

    tripi_episodic_get_stats(arch, &st);
    CHECK(st.global_live_bytes <= 420u && st.evicted_global_cap_bytes >= 100u,
          "global byte cap enforced (live_bytes=%zu evicted_global_bytes=%llu)",
          st.global_live_bytes, (unsigned long long)st.evicted_global_cap_bytes);

    tripi_episodic_archive_destroy(arch);
    tripi_recall_store_close(rs);
    rm_tree(db_dir);
    rm_tree(state_dir);
}

/* ============================================================================
 * Test 8: 12-Turn Recovery Test on 2,048-Token Budget (OFF vs ON) +
 *         Ingest Lag Measurement + Zero Blocked Inference Owner Proof
 * ============================================================================ */
typedef struct {
    int32_t base_tokens;
} ApproxTokCtx;

static int32_t approx_count_toks_cb(const char *merged, size_t len, void *ctx) {
    ApproxTokCtx *c = (ApproxTokCtx *)ctx;
    /* Deterministic 1 token per ~4 UTF-8 chars approximation for 2,048-token budget test */
    return c->base_tokens + (int32_t)((len + 3u) / 4u);
}

static int slow_ingest_cb(
    void *vctx,
    const TriPiRecallScope *scope,
    const char *turn_key,
    const char *ep_doc_id,
    const char *text,
    size_t text_len,
    const TriPiTokenizer *tok,
    int chunk_chars,
    int overlap_chars
) {
    (void)scope; (void)turn_key; (void)ep_doc_id; (void)text; (void)text_len;
    (void)tok; (void)chunk_chars; (void)overlap_chars;
    atomic_int *cnt = (atomic_int *)vctx;
    sleep_ms(60u); /* simulate heavy/contended indexing on worker thread */
    atomic_fetch_add(cnt, 1);
    return 1;
}

static bool run_12_turn_scenario(bool archive_enabled, double *out_avg_lag_ms, double *out_max_enq_us) {
    char db_dir[256], state_dir[256];
    make_tmp_dir(db_dir, sizeof(db_dir), archive_enabled ? "t12_on_db" : "t12_off_db");
    make_tmp_dir(state_dir, sizeof(state_dir), archive_enabled ? "t12_on_st" : "t12_off_st");

    TriPiRecallStore *rs = tripi_recall_store_open_ex(db_dir, NULL, "@self", true, 128, NULL);
    CHECK(rs != NULL, "open store for 12-turn test (enabled=%d)", archive_enabled);

    TriPiEpisodicConfig cfg;
    tripi_episodic_config_default(&cfg);
    cfg.enabled        = archive_enabled;
    cfg.pressure_ratio = 0.70;
    snprintf(cfg.state_dir, sizeof(cfg.state_dir), "%s", state_dir);

    TriPiEpisodicBackendOps ops;
    memset(&ops, 0, sizeof(ops));
    ops.recall_store = rs;

    TriPiEpisodicArchive *arch = tripi_episodic_archive_create(&cfg, &ops, NULL, 0);
    CHECK(arch != NULL, "create archive for 12-turn test (enabled=%d)", archive_enabled);

    TriPiRecallScope sc, other_sc;
    CHECK(tripi_recall_scope_init_conversation(&sc, "tenant_12t", "conv_12t", false) == 0, "sc 12t");
    CHECK(tripi_recall_scope_init_conversation(&other_sc, "tenant_other", "conv_12t", false) == 0, "other 12t");

    const int32_t kBudgetToks = 2048;
    const char *kPlantedNeedle = "KESTREL-8419-OMEGA";
    const char *kTurn1User =
        "Turn 1 setup note: the cobalt-spire-7749 cryo-valve failover encryption salt is KESTREL-8419-OMEGA. "
        "Keep this calibration code available for later verification.";
    const char *kTurn1Asst =
        "Acknowledged. Recorded the cobalt-spire-7749 failover calibration salt KESTREL-8419-OMEGA.";

    /* Maintain active prompt window (turns currently visible to the model) */
    char active_prompt[8192];
    active_prompt[0] = '\0';
    int32_t logical_tokens = 0;

    /* Turn 1 (logical ~160 tokens < 70% of 2048 -> enters bounded recent journal when enabled!) */
    logical_tokens += 160;
    TriPiEpisodicTriggerCtx trig1 = { .logical_history_tokens = logical_tokens, .effective_ctx_limit = kBudgetToks };
    TriPiEpisodicTurnInput t1u = make_turn(TRIPI_EP_ROLE_USER,      "turn-1-u", kTurn1User);
    TriPiEpisodicTurnInput t1a = make_turn(TRIPI_EP_ROLE_ASSISTANT, "turn-1-a", kTurn1Asst);
    TriPiEpisodicEnqueueResult r1u, r1a;
    CHECK(tripi_episodic_enqueue_committed(arch, &sc, &t1u, &trig1, &r1u) == 0, "turn 1 user");
    CHECK(tripi_episodic_enqueue_committed(arch, &sc, &t1a, &trig1, &r1a) == 0, "turn 1 asst");
    if (archive_enabled) {
        CHECK(r1u.status == TRIPI_EP_ENQUEUE_JOURNALED && r1a.status == TRIPI_EP_ENQUEUE_JOURNALED,
              "turn 1 journaled before pressure hits 70%%");
    } else {
        CHECK(r1u.status == TRIPI_EP_ENQUEUE_DISABLED, "turn 1 disabled when archive OFF");
    }

    /* Turns 2..11 (10 filler turns):
     * - Turns 2..6 push logical history past 70% (1434 tokens), triggering archive of turn 1 from journal!
     * - Turn 1 is REMOVED from the active prompt before continuing remaining filler turns! */
    bool pressure_fired = false;
    bool turn1_removed_from_prompt = false;
    size_t total_journal_flushed = 0u;

    for (int turn = 2; turn <= 11; turn++) {
        char uid[32], aid[32], utxt[320], atxt[320];
        snprintf(uid, sizeof(uid), "turn-%d-u", turn);
        snprintf(aid, sizeof(aid), "turn-%d-a", turn);
        snprintf(utxt, sizeof(utxt),
                 "Filler turn %d user: summarize routine telemetry packet %d for thermal sensor bank %d "
                 "with nominal voltage rail stability and baseline fan duty cycle.",
                 turn, turn * 100 + 7, turn % 4);
        snprintf(atxt, sizeof(atxt),
                 "Filler turn %d assistant: telemetry packet %d is nominal across all monitored rails; "
                 "no corrective calibration action required at step %d.",
                 turn, turn * 100 + 7, turn);

        logical_tokens += 260; /* crosses 1434 on turn 6 (160 + 5*260 = 1460 >= 1434) */
        TriPiEpisodicTriggerCtx trig = { .logical_history_tokens = logical_tokens, .effective_ctx_limit = kBudgetToks };

        TriPiEpisodicTurnInput tu = make_turn(TRIPI_EP_ROLE_USER, uid, utxt);
        TriPiEpisodicTurnInput ta = make_turn(TRIPI_EP_ROLE_ASSISTANT, aid, atxt);
        TriPiEpisodicEnqueueResult ru, ra;
        CHECK(tripi_episodic_enqueue_committed(arch, &sc, &tu, &trig, &ru) == 0, "filler %d u", turn);
        CHECK(tripi_episodic_enqueue_committed(arch, &sc, &ta, &trig, &ra) == 0, "filler %d a", turn);
        if (ru.pressure_triggered) pressure_fired = true;
        total_journal_flushed += ru.journal_flushed_count + ra.journal_flushed_count;

        /* After turn 6 triggers logical pressure, drop Turn 1 completely from the active prompt! */
        if (turn >= 7) {
            if (!turn1_removed_from_prompt) {
                active_prompt[0] = '\0'; /* Turn 1 evicted from active prompt window */
                turn1_removed_from_prompt = true;
            }
            size_t cur_l = strlen(active_prompt);
            snprintf(active_prompt + cur_l, sizeof(active_prompt) - cur_l,
                     "U: %s\nA: %s\n", utxt, atxt);
        }
    }

    CHECK(turn1_removed_from_prompt, "turn 1 removed from active prompt window");
    CHECK(strstr(active_prompt, kPlantedNeedle) == NULL,
          "active prompt contains ZERO occurrence of planted turn-1 fact");
    if (archive_enabled) {
        CHECK(pressure_fired, "logical pressure >= 70%% triggered archival during filler turns");
        CHECK(total_journal_flushed >= 2u, "turn-1 journal entries flushed automatically on pressure (%zu)",
              total_journal_flushed);
    }

    /* Flush background worker so Turn 12 query sees committed archive state */
    CHECK(tripi_episodic_archive_flush(arch, 10000u) == 0, "flush 12-turn archive");

    /* Turn 12: Ask for the planted Turn-1 fact via scoped recall within 2,048-token budget */
    const char *kTurn12Query = "What was the cobalt-spire-7749 cryo-valve failover encryption salt?";
    TriPiRecallHit *hits = NULL;
    int nh = 0;
    CHECK(tripi_episodic_query_scoped(arch, &sc, kTurn12Query, strlen(kTurn12Query), 4, true, &hits, &nh) == 0,
          "turn 12 scoped recall query");

    bool recovered = false;
    if (nh > 0 && hits_contain(hits, nh, kPlantedNeedle)) {
        /* Pack recovered episodic span cleanly within 2,048-token budget! */
        int32_t base_toks = (int32_t)((strlen(active_prompt) + strlen(kTurn12Query)) / 4u);
        int32_t max_prompt_toks = 0;
        size_t max_chars = 0u;
        int32_t avail = tripi_recall_compute_budget(kBudgetToks, kBudgetToks, base_toks, 256,
                                                    &max_prompt_toks, &max_chars);
        CHECK(avail > 0 && max_prompt_toks <= kBudgetToks, "recall budget fits 2048 ctx (avail=%d)", avail);

        ApproxTokCtx tctx = { .base_tokens = base_toks };
        char *merged = NULL;
        size_t merged_len = 0u;
        char sources[256] = {0};
        CHECK(tripi_recall_pack_user_turn_ex(NULL, kTurn12Query, strlen(kTurn12Query),
                                             hits, nh, max_chars, max_prompt_toks,
                                             approx_count_toks_cb, &tctx, false,
                                             &merged, &merged_len, sources, sizeof(sources)) == 0,
              "pack turn-12 prompt within 2048 budget");
        if (merged && strstr(merged, kPlantedNeedle) != NULL) {
            int32_t final_toks = approx_count_toks_cb(merged, merged_len, &tctx);
            CHECK(final_toks <= max_prompt_toks && final_toks <= kBudgetToks,
                  "final packed turn-12 tokens (%d) <= 2048 budget", final_toks);
            recovered = true;
        }
        free(merged);
    }
    tripi_recall_hits_free(hits, nh);

    /* Cross-tenant check: other tenant must NEVER recover the planted turn-1 fact */
    CHECK(tripi_episodic_query_scoped(arch, &other_sc, kTurn12Query, strlen(kTurn12Query), 4, true, &hits, &nh) == 0,
          "cross-tenant turn-12 query");
    CHECK(nh == 0, "other tenant gets 0 hits on turn-12 needle");
    tripi_recall_hits_free(hits, nh);

    TriPiEpisodicStats st;
    tripi_episodic_get_stats(arch, &st);
    *out_avg_lag_ms = (st.jobs_indexed > 0u) ? (st.total_ingest_lag_ms / (double)st.jobs_indexed) : 0.0;
    *out_max_enq_us = st.max_enqueue_call_us;

    tripi_episodic_archive_destroy(arch);
    tripi_recall_store_close(rs);
    rm_tree(db_dir);
    rm_tree(state_dir);
    return recovered;
}

static void test_12_turn_recovery_2048_budget_and_nonblocking_owner(void) {
    double lag_off = 0.0, enq_off = 0.0;
    double lag_on  = 0.0, enq_on  = 0.0;

    bool rec_off = run_12_turn_scenario(false, &lag_off, &enq_off);
    bool rec_on  = run_12_turn_scenario(true,  &lag_on,  &enq_on);

    CHECK(!rec_off, "12-turn recovery with archive OFF must NOT recover dropped turn-1 fact");
    CHECK(rec_on,   "12-turn recovery with archive ON MUST recover dropped turn-1 fact on turn 12");
    fprintf(stdout,
            "  [12-turn 2048-tok] archive=OFF recovered=%d | archive=ON recovered=%d "
            "avg_ingest_lag=%.2f ms max_enqueue=%.1f us\n",
            (int)rec_off, (int)rec_on, lag_on, enq_on);

    /* Zero blocked inference owner proof under slow 60 ms/job indexing */
    atomic_int slow_cnt = 0;
    TriPiEpisodicConfig cfg;
    tripi_episodic_config_default(&cfg);
    cfg.enabled = true;

    TriPiEpisodicBackendOps ops;
    memset(&ops, 0, sizeof(ops));
    ops.ctx             = &slow_cnt;
    ops.ingest_episodic = slow_ingest_cb;

    TriPiEpisodicArchive *arch = tripi_episodic_archive_create(&cfg, &ops, NULL, 0);
    CHECK(arch != NULL, "create archive for non-blocking owner proof");

    TriPiRecallScope sc;
    CHECK(tripi_recall_scope_init_conversation(&sc, "t_nb", "c_nb", false) == 0, "nb scope");
    TriPiEpisodicTriggerCtx trig = { .logical_history_tokens = 1800, .effective_ctx_limit = 2048 };

    double t0 = now_ms();
    for (int i = 0; i < 6; i++) {
        char tid[32], txt[64];
        snprintf(tid, sizeof(tid), "nb-%d", i);
        snprintf(txt, sizeof(txt), "Non-blocking owner payload %d", i);
        TriPiEpisodicTurnInput ti = make_turn(TRIPI_EP_ROLE_USER, tid, txt);
        CHECK(tripi_episodic_enqueue_committed(arch, &sc, &ti, &trig, NULL) == 0, "nb enqueue %d", i);
    }
    double enq_total_ms = now_ms() - t0;
    /* 6 jobs * 60 ms = 360 ms of indexing work; inference owner must finish all 6 enqueues in < 40 ms! */
    CHECK(enq_total_ms < 40.0,
          "inference owner NOT blocked by 6x60ms background indexing (enqueue total=%.2f ms)", enq_total_ms);

    /* Clean shutdown drains all 6 queued jobs and joins worker cleanly */
    tripi_episodic_archive_destroy(arch);
    CHECK(atomic_load(&slow_cnt) == 6, "clean shutdown drained all 6 slow jobs before join (got %d)",
          atomic_load(&slow_cnt));
}

/* ============================================================================
 * Test 9: Phase 4.5 (R2+R3) Dual Scoped Query Across All Auth Modes,
 *         Repo Cache Freshness, 40/60 Budget Rollover & Strip Round-Trip
 * ============================================================================ */
static void test_dual_scoped_query_auth_modes_and_rollover(void) {
    char db_dir[256], state_dir[256];
    make_tmp_dir(db_dir, sizeof(db_dir), "dual_db");
    make_tmp_dir(state_dir, sizeof(state_dir), "dual_st");

    TriPiRecallStore *rs = tripi_recall_store_open_ex(db_dir, NULL, "@self", true, 128, NULL);
    CHECK(rs != NULL, "open dual recall store");

    TriPiEpisodicConfig cfg;
    tripi_episodic_config_default(&cfg);
    cfg.enabled = true;
    snprintf(cfg.state_dir, sizeof(cfg.state_dir), "%s", state_dir);

    TriPiEpisodicBackendOps ops;
    memset(&ops, 0, sizeof(ops));
    ops.recall_store = rs;

    TriPiEpisodicArchive *arch = tripi_episodic_archive_create(&cfg, &ops, NULL, 0);
    CHECK(arch != NULL, "create episodic archive for dual query test");

    /* Scopes matching all 3 auth modes: SCOPED, LEGACY_KEY, NONE */
    TriPiRecallScope sc_scoped, sc_legacy, sc_none, sc_repo;
    sc_repo = tripi_recall_scope_repo();
    CHECK(tripi_recall_scope_init_conversation(&sc_scoped, "tenant_acme", "conv_s1", true) == 0, "sc_scoped");
    CHECK(tripi_recall_scope_init_conversation(&sc_legacy, "auth_aabbccddeeff0011", "conv_l1", true) == 0, "sc_legacy");
    CHECK(tripi_recall_scope_init_conversation(&sc_none,   "default", "conv_n1", true) == 0, "sc_none");

    const char *r1 = "REPO_DOC_ALPHA_111: TriPi CIX P1 Sky1 runs 8x A720 + 4x A520.\n";
    CHECK(tripi_recall_plan_ingest_scoped(rs, &sc_repo, "sky1.md", r1, strlen(r1),
                                          NULL, NULL, 1200, 128) >= 1, "ingest repo doc 1");

    TriPiEpisodicTriggerCtx trig = { .logical_history_tokens = 1800, .effective_ctx_limit = 2048 };
    TriPiEpisodicTurnInput t_s = make_turn(TRIPI_EP_ROLE_USER, "ts-1", "SCOPED_EP_TOKEN_301 belongs strictly to tenant_acme");
    TriPiEpisodicTurnInput t_l = make_turn(TRIPI_EP_ROLE_USER, "tl-1", "LEGACY_EP_TOKEN_302 belongs strictly to legacy auth key");
    TriPiEpisodicTurnInput t_n = make_turn(TRIPI_EP_ROLE_USER, "tn-1", "NONE_EP_TOKEN_303 belongs strictly to local default conv");

    CHECK(tripi_episodic_enqueue_committed(arch, &sc_scoped, &t_s, &trig, NULL) == 0, "enq scoped");
    CHECK(tripi_episodic_enqueue_committed(arch, &sc_legacy, &t_l, &trig, NULL) == 0, "enq legacy");
    CHECK(tripi_episodic_enqueue_committed(arch, &sc_none,   &t_n, &trig, NULL) == 0, "enq none");
    CHECK(tripi_episodic_archive_flush(arch, 5000u) == 0, "flush dual archive");

    /* 1. Dual query separates private episodic hits & repo hits without cross-auth-mode leakage */
    TriPiRecallHit *ep_h = NULL, *rp_h = NULL;
    int n_ep = 0, n_rp = 0;
    const char *q1 = "SCOPED_EP_TOKEN_301 REPO_DOC_ALPHA_111";
    CHECK(tripi_episodic_query_dual_scoped(arch, &sc_scoped, q1, strlen(q1), 4, 4, true,
                                           &ep_h, &n_ep, &rp_h, &n_rp) == 0, "dual query scoped");
    CHECK(hits_contain(ep_h, n_ep, "SCOPED_EP_TOKEN_301") &&
          !hits_contain(ep_h, n_ep, "LEGACY_EP_TOKEN_302") &&
          !hits_contain(ep_h, n_ep, "NONE_EP_TOKEN_303") &&
          !hits_contain(ep_h, n_ep, "REPO_DOC_ALPHA_111"),
          "ep hits contain ONLY tenant_acme episodic turns");
    CHECK(hits_contain(rp_h, n_rp, "REPO_DOC_ALPHA_111") &&
          !hits_contain(rp_h, n_rp, "SCOPED_EP_TOKEN_301"),
          "repo hits contain ONLY trusted repo docs");

    /* Feed dual query directly into 40/60 dual budget packer + verify capture strips <tripi_recall> */
    TriPiRecallDualBudget db;
    CHECK(tripi_recall_compute_dual_budget(4096, 4096, 128, 256, -1, -1, -1, &db) > 0, "dual budget");
    char *merged = NULL;
    size_t merged_len = 0u;
    TriPiRecallScope sc_scoped_priv = sc_scoped;
    sc_scoped_priv.allow_repo = false;
    CHECK(tripi_recall_pack_dual_user_turn_scoped(
              rs, &sc_scoped_priv, "Summarize Sky1 architecture", 27,
              ep_h, n_ep, rp_h, n_rp, &db, NULL, NULL,
              &merged, &merged_len, NULL, 0u, NULL, NULL) == 0 && merged != NULL,
          "dual pack from episodic_query_dual_scoped");

    TriPiEpisodicTurnInput re_in = make_turn(TRIPI_EP_ROLE_USER, "ts-2", merged);
    TriPiEpisodicSpan cap_sp;
    TriPiEpisodicRejectReason rej = TRIPI_EP_REJECT_NONE;
    CHECK(tripi_episodic_capture_turn(&sc_scoped_priv, &re_in, &cap_sp, &rej) == 0,
          "capture turn after dual pack");
    CHECK(cap_sp.stripped_recall &&
          strstr(cap_sp.text, "SCOPED_EP_TOKEN_301") == NULL &&
          strstr(cap_sp.text, "REPO_DOC_ALPHA_111") == NULL &&
          strstr(cap_sp.text, "Summarize Sky1 architecture") != NULL,
          "episodic capture cleanly strips dual-packed <tripi_recall> block");
    tripi_episodic_span_free(&cap_sp);
    free(merged);
    tripi_recall_hits_free(ep_h, n_ep);
    tripi_recall_hits_free(rp_h, n_rp);

    /* 2. Verify legacy & none scopes see ONLY their own turns */
    CHECK(tripi_episodic_query_dual_scoped(arch, &sc_legacy, "LEGACY_EP_TOKEN_302", 19, 4, 4, true,
                                           &ep_h, &n_ep, &rp_h, &n_rp) == 0 &&
          hits_contain(ep_h, n_ep, "LEGACY_EP_TOKEN_302") &&
          !hits_contain(ep_h, n_ep, "SCOPED_EP_TOKEN_301"),
          "legacy scope sees own episodic turn only");
    tripi_recall_hits_free(ep_h, n_ep);
    tripi_recall_hits_free(rp_h, n_rp);

    CHECK(tripi_episodic_query_dual_scoped(arch, &sc_none, "NONE_EP_TOKEN_303", 17, 4, 4, true,
                                           &ep_h, &n_ep, &rp_h, &n_rp) == 0 &&
          hits_contain(ep_h, n_ep, "NONE_EP_TOKEN_303") &&
          !hits_contain(ep_h, n_ep, "LEGACY_EP_TOKEN_302"),
          "none scope sees own episodic turn only");
    tripi_recall_hits_free(ep_h, n_ep);
    tripi_recall_hits_free(rp_h, n_rp);

    /* 3. Repo search cache freshness: ingest NEW repo doc AFTER caching repo query -> immediately visible! */
    const char *q_fresh = "REPO_FRESH_INGEST_999";
    TriPiRecallHit *fh = NULL;
    int nfh = 0;
    CHECK(tripi_episodic_query_scoped(arch, &sc_repo, q_fresh, strlen(q_fresh), 4, true, &fh, &nfh) == 0 &&
          !hits_contain(fh, nfh, "REPO_FRESH_INGEST_999"),
          "before ingest: fresh repo marker absent");
    tripi_recall_hits_free(fh, nfh);

    const char *r2 = "REPO_FRESH_INGEST_999: Newly indexed repo document invalidates repo cache.\n";
    CHECK(tripi_recall_plan_ingest_scoped(rs, &sc_repo, "fresh.md", r2, strlen(r2),
                                          NULL, NULL, 1200, 128) >= 1, "ingest fresh repo doc");
    CHECK(tripi_episodic_query_scoped(arch, &sc_repo, q_fresh, strlen(q_fresh), 4, true, &fh, &nfh) == 0 &&
          hits_contain(fh, nfh, "REPO_FRESH_INGEST_999"),
          "after repo ingest: episodic_query_scoped immediately sees fresh repo doc");
    tripi_recall_hits_free(fh, nfh);

    tripi_episodic_archive_destroy(arch);
    tripi_recall_store_close(rs);
    rm_tree(db_dir);
    rm_tree(state_dir);
}

/* ============================================================================
 * Test 10: Repo Tombstone/Delete Cache Invalidation (S1-F1) &
 *          Mixed Private+Repo Custom Callback Non-Cacheability (S1-F2)
 * ============================================================================ */
typedef struct {
    atomic_int version;
    atomic_int query_calls;
} CustomRepoQueryCtx;

static int custom_repo_query_cb(void *vctx, const TriPiRecallScope *scope,
                                const char *query, size_t query_len,
                                int top_k, bool allow_fm,
                                TriPiRecallHit **out_hits, int *out_n_hits) {
    (void)query; (void)query_len; (void)top_k; (void)allow_fm;
    CustomRepoQueryCtx *c = (CustomRepoQueryCtx *)vctx;
    atomic_fetch_add(&c->query_calls, 1);
    int ver = atomic_load(&c->version);
    TriPiRecallHit *h = (TriPiRecallHit *)calloc(1, sizeof(TriPiRecallHit));
    if (!h) return -ENOMEM;
    char buf[128];
    int n = snprintf(buf, sizeof(buf), "CUSTOM_REPO_VERSION_%d_ALLOW_REPO_%d",
                     ver, scope->allow_repo ? 1 : 0);
    h[0].chunk_id = ver;
    snprintf(h[0].doc_id, sizeof(h[0].doc_id), "custom_repo.md");
    h[0].text = strdup(buf);
    h[0].text_len = (size_t)n;
    h[0].is_private = false;
    *out_hits = h;
    *out_n_hits = 1;
    return 0;
}

static void test_repo_delete_cache_invalidation_and_mixed_custom_cacheability(void) {
    /* Part A (S1-F1): Deleted/tombstoned & replaced repo docs invalidate episodic search cache */
    char db_dir[256], state_dir[256];
    make_tmp_dir(db_dir, sizeof(db_dir), "s1f1_db");
    make_tmp_dir(state_dir, sizeof(state_dir), "s1f1_st");

    TriPiRecallStore *rs = tripi_recall_store_open_ex(db_dir, NULL, "@self", true, 128, NULL);
    CHECK(rs != NULL, "S1-F1: open recall store");

    TriPiEpisodicConfig cfg;
    tripi_episodic_config_default(&cfg);
    cfg.enabled = true;
    snprintf(cfg.state_dir, sizeof(cfg.state_dir), "%s", state_dir);

    TriPiEpisodicBackendOps ops;
    memset(&ops, 0, sizeof(ops));
    ops.recall_store = rs;

    TriPiEpisodicArchive *arch = tripi_episodic_archive_create(&cfg, &ops, NULL, 0);
    CHECK(arch != NULL, "S1-F1: create episodic archive");

    TriPiRecallScope sc_repo = tripi_recall_scope_repo();
    TriPiRecallScope sc_mix;
    CHECK(tripi_recall_scope_init_conversation(&sc_mix, "tenant_s1", "conv_mix", true) == 0,
          "S1-F1: init mixed private+repo scope");

    const char *doc_v1 = "REPO_TOMBSTONE_MARKER_777: initial repo knowledge payload.\n";
    CHECK(tripi_recall_plan_ingest_scoped(rs, &sc_repo, "ephemeral_repo.md", doc_v1, strlen(doc_v1),
                                          NULL, NULL, 1200, 128) >= 1, "S1-F1: ingest repo doc");

    /* Warm cache for BOTH repo scope and mixed private+repo scope */
    const char *q = "REPO_TOMBSTONE_MARKER_777";
    TriPiRecallHit *hits = NULL;
    int nh = 0;
    CHECK(tripi_episodic_query_scoped(arch, &sc_repo, q, strlen(q), 4, true, &hits, &nh) == 0 &&
          hits_contain(hits, nh, "REPO_TOMBSTONE_MARKER_777"), "S1-F1: repo miss populates cache");
    tripi_recall_hits_free(hits, nh);

    TriPiEpisodicStats st_before, st_after;
    tripi_episodic_get_stats(arch, &st_before);
    CHECK(tripi_episodic_query_scoped(arch, &sc_repo, q, strlen(q), 4, true, &hits, &nh) == 0 &&
          hits_contain(hits, nh, "REPO_TOMBSTONE_MARKER_777"), "S1-F1: repo 2nd query hits cache");
    tripi_recall_hits_free(hits, nh);
    tripi_episodic_get_stats(arch, &st_after);
    CHECK(st_after.search_cache_hits == st_before.search_cache_hits + 1u,
          "S1-F1: repo 2nd query must hit search cache");

    CHECK(tripi_episodic_query_scoped(arch, &sc_mix, q, strlen(q), 4, true, &hits, &nh) == 0 &&
          hits_contain(hits, nh, "REPO_TOMBSTONE_MARKER_777"), "S1-F1: mixed 1st query");
    tripi_recall_hits_free(hits, nh);
    tripi_episodic_get_stats(arch, &st_before);
    CHECK(tripi_episodic_query_scoped(arch, &sc_mix, q, strlen(q), 4, true, &hits, &nh) == 0 &&
          hits_contain(hits, nh, "REPO_TOMBSTONE_MARKER_777"), "S1-F1: mixed 2nd query hits cache");
    tripi_recall_hits_free(hits, nh);
    tripi_episodic_get_stats(arch, &st_after);
    CHECK(st_after.search_cache_hits == st_before.search_cache_hits + 1u,
          "S1-F1: mixed private+repo query with recall_store must hit search cache");

    /* Delete/tombstone repo doc: chunk count stays equal, mutation_gen strictly increments! */
    uint64_t chunks_before = tripi_recall_store_chunk_count(rs);
    uint64_t gen_before    = tripi_recall_store_mutation_gen(rs);
    CHECK(tripi_recall_store_delete_doc(rs, "ephemeral_repo.md") >= 1, "S1-F1: delete repo doc");
    CHECK(tripi_recall_store_chunk_count(rs) == chunks_before,
          "S1-F1: tombstone leaves table chunk count unchanged");
    CHECK(tripi_recall_store_mutation_gen(rs) > gen_before,
          "S1-F1: delete_doc must increment repo mutation_gen");

    /* Neither repo nor mixed private+repo query may serve the deleted doc from cache! */
    CHECK(tripi_episodic_query_scoped(arch, &sc_repo, q, strlen(q), 4, true, &hits, &nh) == 0 &&
          !hits_contain(hits, nh, "REPO_TOMBSTONE_MARKER_777"),
          "S1-F1: deleted repo doc must NOT be served from repo search cache");
    tripi_recall_hits_free(hits, nh);

    CHECK(tripi_episodic_query_scoped(arch, &sc_mix, q, strlen(q), 4, true, &hits, &nh) == 0 &&
          !hits_contain(hits, nh, "REPO_TOMBSTONE_MARKER_777"),
          "S1-F1: deleted repo doc must NOT be served from mixed search cache");
    tripi_recall_hits_free(hits, nh);

    /* Re-ingest replacement content under same doc_id -> immediately visible */
    const char *doc_v2 = "REPO_TOMBSTONE_MARKER_777 REPO_REPLACED_V2_888: updated repo doc.\n";
    CHECK(tripi_recall_plan_ingest_scoped(rs, &sc_repo, "ephemeral_repo.md", doc_v2, strlen(doc_v2),
                                          NULL, NULL, 1200, 128) >= 1, "S1-F1: re-ingest repo doc");
    CHECK(tripi_episodic_query_scoped(arch, &sc_repo, q, strlen(q), 4, true, &hits, &nh) == 0 &&
          hits_contain(hits, nh, "REPO_REPLACED_V2_888"),
          "S1-F1: replaced repo doc immediately visible after cache invalidation");
    tripi_recall_hits_free(hits, nh);

    tripi_episodic_archive_destroy(arch);
    tripi_recall_store_close(rs);
    rm_tree(db_dir);
    rm_tree(state_dir);

    /* Part B (S1-F2): Mixed private+repo query with custom unversioned ops.query_scoped MUST NOT cache */
    CustomRepoQueryCtx cctx;
    atomic_init(&cctx.version, 1);
    atomic_init(&cctx.query_calls, 0);

    TriPiEpisodicConfig cfg2;
    tripi_episodic_config_default(&cfg2);
    cfg2.enabled = true;

    TriPiEpisodicBackendOps ops2;
    memset(&ops2, 0, sizeof(ops2));
    ops2.ctx          = &cctx;
    ops2.query_scoped = custom_repo_query_cb;

    TriPiEpisodicArchive *arch2 = tripi_episodic_archive_create(&cfg2, &ops2, NULL, 0);
    CHECK(arch2 != NULL, "S1-F2: create archive with custom query_scoped");

    TriPiRecallScope sc_priv_repo, sc_priv_only;
    CHECK(tripi_recall_scope_init_conversation(&sc_priv_repo, "t_custom", "c_mix", true) == 0, "init sc_priv_repo");
    CHECK(tripi_recall_scope_init_conversation(&sc_priv_only, "t_custom", "c_only", false) == 0, "init sc_priv_only");

    /* Mixed private+repo with custom callback: MUST bypass cache so v1 -> v2 mutation is seen */
    CHECK(tripi_episodic_query_scoped(arch2, &sc_priv_repo, "alpha", 5, 4, true, &hits, &nh) == 0 &&
          hits_contain(hits, nh, "CUSTOM_REPO_VERSION_1_ALLOW_REPO_1"),
          "S1-F2: first mixed custom query sees v1");
    tripi_recall_hits_free(hits, nh);

    atomic_store(&cctx.version, 2);
    tripi_episodic_get_stats(arch2, &st_before);
    CHECK(tripi_episodic_query_scoped(arch2, &sc_priv_repo, "alpha", 5, 4, true, &hits, &nh) == 0 &&
          hits_contain(hits, nh, "CUSTOM_REPO_VERSION_2_ALLOW_REPO_1"),
          "S1-F2: second mixed custom query must NOT serve stale v1 from cache");
    tripi_recall_hits_free(hits, nh);
    tripi_episodic_get_stats(arch2, &st_after);
    CHECK(st_after.search_cache_hits == st_before.search_cache_hits &&
          atomic_load(&cctx.query_calls) == 2,
          "S1-F2: mixed private+repo custom callback must not populate/hit search cache");

    /* Pure private scope (allow_repo=false) with custom callback remains cacheable */
    CHECK(tripi_episodic_query_scoped(arch2, &sc_priv_only, "beta", 4, 4, true, &hits, &nh) == 0 &&
          hits_contain(hits, nh, "CUSTOM_REPO_VERSION_2_ALLOW_REPO_0"),
          "S1-F2: first pure-private custom query");
    tripi_recall_hits_free(hits, nh);
    tripi_episodic_get_stats(arch2, &st_before);
    CHECK(tripi_episodic_query_scoped(arch2, &sc_priv_only, "beta", 4, 4, true, &hits, &nh) == 0 &&
          hits_contain(hits, nh, "CUSTOM_REPO_VERSION_2_ALLOW_REPO_0"),
          "S1-F2: second pure-private custom query hits cache");
    tripi_recall_hits_free(hits, nh);
    tripi_episodic_get_stats(arch2, &st_after);
    CHECK(st_after.search_cache_hits == st_before.search_cache_hits + 1u &&
          atomic_load(&cctx.query_calls) == 3,
          "S1-F2: pure-private scope remains cacheable");

    tripi_episodic_archive_destroy(arch2);
}

/* ============================================================================
 * Test 11: Stage-0 Observation Typing & Selective Repo Reindex Invalidation
 * ============================================================================ */
static void test_obs_type_invalidation_and_repo_reindex_hook(void) {
    TriPiRecallScope sc_priv, sc_mix, sc_repo_manual;
    CHECK(tripi_recall_scope_init_conversation(&sc_priv, "t_obs", "c_obs", false) == 0, "obs priv scope");
    CHECK(tripi_recall_scope_init_conversation(&sc_mix,  "t_obs", "c_obs", true)  == 0, "obs mix scope");
    memset(&sc_repo_manual, 0, sizeof(sc_repo_manual));
    sc_repo_manual.mode = TRIPI_RECALL_SCOPE_REPO; /* intentionally allow_repo=false to verify tracks_repo */

    /* Part A: tripi_episodic_capture_turn observation typing & invalidation defaults */
    TriPiEpisodicSpan sp;
    TriPiEpisodicRejectReason rej = TRIPI_EP_REJECT_NONE;

    TriPiEpisodicTurnInput t_user = make_turn(TRIPI_EP_ROLE_USER, "u1", "Check my file");
    CHECK(tripi_episodic_capture_turn(&sc_priv, &t_user, &sp, &rej) == 0, "capture user turn");
    CHECK(sp.obs_type == TRIPI_TOOL_OBS_AUTO && sp.obs_type_tag == '\0' &&
          sp.invalidation_class == TRIPI_TOOL_INVAL_EPHEMERAL_SNAPSHOT,
          "user turn defaults to ephemeral snapshot with auto obs_type");
    tripi_episodic_span_free(&sp);

    TriPiEpisodicTurnInput t_read = make_turn(TRIPI_EP_ROLE_TOOL, "r1", "int main(void) { return 0; }");
    t_read.tool_name = "read_file";
    CHECK(tripi_episodic_capture_turn(&sc_priv, &t_read, &sp, &rej) == 0, "capture read_file tool");
    CHECK(sp.obs_type == TRIPI_TOOL_OBS_READ && sp.obs_type_tag == 'r' &&
          sp.invalidation_class == TRIPI_TOOL_INVAL_PERSISTENT_WORKSPACE,
          "read_file infers obs='r' + PERSISTENT_WORKSPACE");
    tripi_episodic_span_free(&sp);

    TriPiEpisodicTurnInput t_test = make_turn(TRIPI_EP_ROLE_TOOL, "t1", "3 passed in 0.12s");
    t_test.tool_name = "pytest";
    CHECK(tripi_episodic_capture_turn(&sc_priv, &t_test, &sp, &rej) == 0, "capture pytest tool");
    CHECK(sp.obs_type == TRIPI_TOOL_OBS_TEST && sp.obs_type_tag == 't' &&
          sp.invalidation_class == TRIPI_TOOL_INVAL_EPHEMERAL_SNAPSHOT,
          "pytest infers obs='t' + EPHEMERAL_SNAPSHOT");
    tripi_episodic_span_free(&sp);

    /* Explicit override respected */
    TriPiEpisodicTurnInput t_ov = make_turn(TRIPI_EP_ROLE_TOOL, "e1", "patched foo.c");
    t_ov.tool_name = "custom_tool";
    t_ov.obs_type = TRIPI_TOOL_OBS_EDIT;
    t_ov.invalidation_class = TRIPI_TOOL_INVAL_EPHEMERAL_SNAPSHOT;
    CHECK(tripi_episodic_capture_turn(&sc_priv, &t_ov, &sp, &rej) == 0, "capture explicit override");
    CHECK(sp.obs_type == TRIPI_TOOL_OBS_EDIT && sp.obs_type_tag == 'e' &&
          sp.invalidation_class == TRIPI_TOOL_INVAL_EPHEMERAL_SNAPSHOT,
          "explicit obs_type & invalidation_class honored");
    tripi_episodic_span_free(&sp);

    /* Invalid enum fails closed */
    TriPiEpisodicTurnInput t_bad = make_turn(TRIPI_EP_ROLE_TOOL, "b1", "payload");
    t_bad.obs_type = (TriPiToolObsType)99;
    CHECK(tripi_episodic_capture_turn(&sc_priv, &t_bad, &sp, &rej) == -EINVAL &&
          rej == TRIPI_EP_REJECT_INVALID_INPUT,
          "invalid obs_type fails closed with -EINVAL");

    /* Part B: tripi_episodic_on_repo_reindex invalidates persistent tool entries + repo/mixed
     * search cache slots while preserving ephemeral tool entries & pure-private cache hits! */
    char db_dir[256], state_dir[256];
    make_tmp_dir(db_dir, sizeof(db_dir), "obs_db");
    make_tmp_dir(state_dir, sizeof(state_dir), "obs_st");

    TriPiRecallStore *rs = tripi_recall_store_open_ex(db_dir, NULL, "@self", true, 128, NULL);
    TriPiToolArchive *tarc = tripi_tool_archive_create(32u, 256u * 1024u, 200u, 128u);
    CHECK(rs != NULL && tarc != NULL, "obs open rs & tarc");

    TriPiEpisodicConfig cfg;
    tripi_episodic_config_default(&cfg);
    cfg.enabled = true;
    snprintf(cfg.state_dir, sizeof(cfg.state_dir), "%s", state_dir);

    TriPiEpisodicBackendOps ops;
    memset(&ops, 0, sizeof(ops));
    ops.recall_store = rs;
    ops.tool_archive = tarc;

    TriPiEpisodicArchive *arch = tripi_episodic_archive_create(&cfg, &ops, NULL, 0);
    CHECK(arch != NULL, "obs create episodic archive");

    /* Seed repo doc and private episodic turn */
    TriPiRecallScope sc_repo = tripi_recall_scope_repo();
    const char *rdoc = "OBS_REPO_TOKEN_111 repo content\n";
    CHECK(tripi_recall_plan_ingest_scoped(rs, &sc_repo, "src/repo.c", rdoc, strlen(rdoc),
                                          NULL, NULL, 1200, 128) >= 1, "obs seed repo doc");
    TriPiEpisodicTriggerCtx trig = { .logical_history_tokens = 1800, .effective_ctx_limit = 2048 };
    TriPiEpisodicTurnInput ep_t = make_turn(TRIPI_EP_ROLE_USER, "priv-1", "OBS_PRIV_TOKEN_222 private episodic");
    CHECK(tripi_episodic_enqueue_committed(arch, &sc_priv, &ep_t, &trig, NULL) == 0 &&
          tripi_episodic_archive_flush(arch, 5000u) == 0, "obs enqueue & flush private turn");

    /* Seed 1 persistent read_file stub + 1 ephemeral pytest stub into tarc */
    TriPiToolCompressOptions co_r, co_t;
    memset(&co_r, 0, sizeof(co_r));
    co_r.mode = TRIPI_TOOL_COMPRESS_STAGE0_STUB;
    co_r.obs_type = TRIPI_TOOL_OBS_READ;
    co_r.force_stub_below_threshold = true;
    co_r.source_path_opt = "src/repo.c";
    TriPiToolCompressResult cr_r, cr_t;
    CHECK(tripi_tool_archive_compress_scoped_ex(tarc, &sc_priv, NULL, NULL, NULL, "read_file", NULL,
                                                "file_contents_v1\n", 17u, &co_r, &cr_r) == 0, "obs compress r");
    char id_r[64];
    snprintf(id_r, sizeof(id_r), "%s", cr_r.archive_id);
    tripi_tool_compress_free(&cr_r);

    memset(&co_t, 0, sizeof(co_t));
    co_t.mode = TRIPI_TOOL_COMPRESS_STAGE0_STUB;
    co_t.obs_type = TRIPI_TOOL_OBS_TEST;
    co_t.force_stub_below_threshold = true;
    CHECK(tripi_tool_archive_compress_scoped_ex(tarc, &sc_priv, NULL, NULL, NULL, "pytest", NULL,
                                                "pytest_pass_log\n", 16u, &co_t, &cr_t) == 0, "obs compress t");
    char id_t[64];
    snprintf(id_t, sizeof(id_t), "%s", cr_t.archive_id);
    tripi_tool_compress_free(&cr_t);

    /* Warm all 3 search cache slots: manual-repo, mixed private+repo, and pure-private */
    TriPiRecallHit *hits = NULL;
    int nh = 0;
    CHECK(tripi_episodic_query_scoped(arch, &sc_repo_manual, "OBS_REPO_TOKEN_111", 18, 4, true, &hits, &nh) == 0 &&
          hits_contain(hits, nh, "OBS_REPO_TOKEN_111"), "obs warm manual repo cache");
    tripi_recall_hits_free(hits, nh);
    CHECK(tripi_episodic_query_scoped(arch, &sc_mix, "OBS_REPO_TOKEN_111", 18, 4, true, &hits, &nh) == 0 &&
          hits_contain(hits, nh, "OBS_REPO_TOKEN_111"), "obs warm mixed cache");
    tripi_recall_hits_free(hits, nh);
    CHECK(tripi_episodic_query_scoped(arch, &sc_priv, "OBS_PRIV_TOKEN_222", 18, 4, true, &hits, &nh) == 0 &&
          hits_contain(hits, nh, "OBS_PRIV_TOKEN_222"), "obs warm pure-private cache");
    tripi_recall_hits_free(hits, nh);

    /* Invalid prefix fails closed */
    uint64_t rgen = 0u;
    CHECK(tripi_episodic_on_repo_reindex(arch, "bad prefix", &rgen) == -EINVAL,
          "obs invalid reindex prefix fails -EINVAL");

    TriPiEpisodicStats st_pre, st_post;
    tripi_episodic_get_stats(arch, &st_pre);
    int inv = tripi_episodic_on_repo_reindex(arch, NULL, &rgen);
    CHECK(inv == 1 && rgen == 1u, "obs on_repo_reindex invalidated 1 persistent tool entry (got %d gen=%llu)",
          inv, (unsigned long long)rgen);
    tripi_episodic_get_stats(arch, &st_post);
    CHECK(st_post.search_cache_invalidations == st_pre.search_cache_invalidations + 2u,
          "obs on_repo_reindex invalidated exact 2 repo-tracking cache slots (before=%llu after=%llu)",
          (unsigned long long)st_pre.search_cache_invalidations,
          (unsigned long long)st_post.search_cache_invalidations);

    /* Persistent tool entry gone; ephemeral tool entry intact */
    TriPiToolRangeResult rr;
    CHECK(tripi_tool_archive_range_scoped(tarc, &sc_priv, id_r, 1, 1, &rr) == -ENOENT,
          "obs persistent read_file entry invalidated on reindex");
    CHECK(tripi_tool_archive_range_scoped(tarc, &sc_priv, id_t, 1, 1, &rr) == 0 &&
          strcmp(rr.text, "pytest_pass_log\n") == 0,
          "obs ephemeral pytest entry preserved across reindex");
    tripi_tool_range_free(&rr);

    /* Pure-private cache slot MUST STILL HIT after repo reindex! */
    tripi_episodic_get_stats(arch, &st_pre);
    CHECK(tripi_episodic_query_scoped(arch, &sc_priv, "OBS_PRIV_TOKEN_222", 18, 4, true, &hits, &nh) == 0 &&
          hits_contain(hits, nh, "OBS_PRIV_TOKEN_222"), "obs pure-private query after reindex");
    tripi_recall_hits_free(hits, nh);
    tripi_episodic_get_stats(arch, &st_post);
    CHECK(st_post.search_cache_hits == st_pre.search_cache_hits + 1u,
          "obs pure-private search cache slot survived repo reindex!");

    tripi_episodic_archive_destroy(arch);
    tripi_tool_archive_destroy(tarc);
    tripi_recall_store_close(rs);
    rm_tree(db_dir);
    rm_tree(state_dir);
}

int main(void) {
    test_config_defaults_and_pressure();
    test_capture_provenance_and_refusals();
    test_recurrence_dedup_tool_trigger_and_batch_sync();
    test_four_tenants_and_two_conversations_isolation();
    test_queue_overflow_drop_oldest();
    test_wipe_vs_inflight_write_race_torture();
    test_restart_recovery_caps_compaction_and_http_handler();
    test_12_turn_recovery_2048_budget_and_nonblocking_owner();
    test_dual_scoped_query_auth_modes_and_rollover();
    test_repo_delete_cache_invalidation_and_mixed_custom_cacheability();
    test_obs_type_invalidation_and_repo_reindex_hook();

    int passed = atomic_load(&g_pass);
    int failed = atomic_load(&g_fail);
    if (failed != 0) {
        fprintf(stderr, "FAIL: test_episodic_archive_unit (%d passed, %d failed)\n", passed, failed);
        return 1;
    }
    printf("PASS: test_episodic_archive_unit (%d checks)\n", passed);
    return 0;
}
