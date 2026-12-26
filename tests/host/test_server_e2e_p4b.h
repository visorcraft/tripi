/*
 * test_server_e2e_p4b.h - Phase 4B Real Loopback HTTP E2E Suites (F through K)
 *                         included by tests/host/test_server_e2e_unit.c.
 *
 * Covers every Phase 4B server deliverable over real TCP loopback sockets under
 * ASan+UBSan+LSan AND ThreadSanitizer (TSan):
 *   - Suite F: Opt-in Default OFF Gate Matrix (files/batches/rerank/WebUI/Ollama-Hub/media/PDF)
 *   - Suite G: 4.1 Streaming Files (chunked + RFC 7578 multipart) + Real Scheduler Batches +
 *              4.3 Static WebUI with strict CSP / X-Frame-Options / nosniff
 *   - Suite H: 4.2 Real TriPiBertEncoder Contextual/Batched Embeddings + Cross-Encoder Rerank
 *              (including 400 embed-not-reranker refusal) + /v1/admin/recall/migrate +
 *              4.6 /props & /v1/admin/kv-profile telemetry
 *   - Suite I: 4.3 Guarded Remote Media Fetch (SSRF / local-path block + pinned-IP HTTPS fetch) +
 *              Bounded PDF on /v1/chat/completions, /v1/responses, /v1/messages, /v1beta/models/{m}:{a},
 *              and private conversation-scoped /v1/recall/ingest
 *   - Suite J: 4.4 Opt-In Ollama Hub (/api/blobs/{digest} streaming HEAD/PUT + /api/{create,copy,delete,pull,push})
 *   - Suite K: 4.5 R2 Scoped Recall Isolation across ALL 3 auth modes (SCOPED, LEGACY_KEY, NONE) +
 *              40/60 Dual Episodic/Repo Readback + Live scripts/tripi_recall_mcp.py E2E in
 *              repo, tenant, and conversation modes against the running loopback server!
 */
#ifndef TRIPI_TEST_SERVER_E2E_P4B_H
#define TRIPI_TEST_SERVER_E2E_P4B_H

#include "tripi_bert_enc.h"
#include "tripi_embed.h"
#include "tripi_embed_batch.h"
#include "tripi_episodic_archive.h"
#include "tripi_media_fetch.h"
#include "tripi_ollama_hub.h"
#include "tripi_pdf.h"
#include "tripi_png.h"
#include "tripi_recall_plan.h"
#include "tripi_rerank.h"
#include "tripi_server_routes_int.h"

/* ============================================================================
 * Additional Clean Engine Seam Stubs Needed by Phase 4B Server Routes
 * ============================================================================ */

const TriPiArchDescriptor *tripi_engine_descriptor(const TriPiEngine *eng) {
    (void)eng;
    static const TriPiArchDescriptor k_syn_desc = {
        .name          = "syn-e2e",
        .family        = TRIPI_FAMILY_DENSE,
        .caps          = TRIPI_CAP_LOGITS,
    };
    return &k_syn_desc;
}

int tripi_engine_prefill_all_h_ex(TriPiEngine *eng, const int32_t *ids, int n, int pos0,
                                  float *out_all_h) {
    (void)pos0;
    if (!eng || !ids || n <= 0 || !out_all_h) return -1;
    int H = eng->info.H > 0 ? eng->info.H : SYN_H;
    for (int t = 0; t < n; t++) {
        for (int d = 0; d < H; d++) {
            out_all_h[(size_t)t * (size_t)H + (size_t)d] =
                0.25f + 0.01f * (float)((ids[t] + d * 7 + t * 3) & 63);
        }
    }
    return 0;
}

/* ============================================================================
 * In-Process File-Persisted MongrelDB v0.70.4 ABI Engine (Exported via -rdynamic)
 * Resolved by libtripi_recall.so when recall_mongrel_lib_path == "@self".
 * ============================================================================ */
#define P4B_MDB_OK               0
#define P4B_MDB_COND_FM_CONTAINS 5
#define P4B_MDB_COND_RANGE_INT   7
#define P4B_MDB_VALUE_INT64      2
#define P4B_MDB_VALUE_BYTES      4
#define P4B_MDB_RETRIEVER_ANN    0
#define P4B_MDB_RETRIEVER_SPARSE 1

typedef struct { const uint8_t *data; size_t len; } p4b_mdb_bytes_view;
typedef struct { const float *data; size_t len; } p4b_mdb_embedding_view;
typedef struct { const p4b_mdb_bytes_view *items; size_t len; } p4b_mdb_bytes_view_array;
typedef struct { uint32_t token; float weight; } p4b_mdb_sparse_term;
typedef struct { const p4b_mdb_sparse_term *items; size_t len; } p4b_mdb_sparse_term_array;
typedef struct { const char *const *items; size_t len; } p4b_mdb_minhash_members;
typedef struct { int64_t months; int32_t days; int64_t nanos; } p4b_mdb_interval;

typedef struct {
    int32_t tag;
    union {
        uint8_t b;
        int64_t i64;
        double f64;
        p4b_mdb_bytes_view bytes;
        p4b_mdb_embedding_view embedding;
        uint8_t decimal[16];
        p4b_mdb_interval interval;
        uint8_t uuid[16];
    } v;
} p4b_mdb_value;

typedef struct { uint16_t column_id; p4b_mdb_value value; } p4b_mdb_cell;
typedef struct { const p4b_mdb_cell *data; size_t len; } p4b_mdb_cell_slice;
typedef struct { uint64_t row_id; p4b_mdb_cell_slice cells; } p4b_mdb_row;
typedef struct { const p4b_mdb_cell_slice *data; size_t len; } p4b_mdb_row_input_array;

typedef struct {
    int32_t kind; uint16_t column_id;
    int64_t int64_lo; int64_t int64_hi;
    double float64_lo; double float64_hi;
    uint8_t lo_inclusive; uint8_t hi_inclusive;
    uint32_t k;
    p4b_mdb_bytes_view bytes;
    p4b_mdb_bytes_view_array byte_values;
    p4b_mdb_embedding_view embedding;
    p4b_mdb_sparse_term_array sparse;
    p4b_mdb_minhash_members minhash_members;
} p4b_mdb_condition;

typedef struct {
    int32_t kind; uint16_t column_id; const char *name;
    double weight; uint32_t k;
    p4b_mdb_embedding_view embedding;
    p4b_mdb_sparse_term_array sparse_terms;
    p4b_mdb_minhash_members minhash_members;
} p4b_mdb_retriever;

typedef struct { const p4b_mdb_retriever *data; size_t len; } p4b_mdb_retriever_array;
typedef struct { int32_t kind; uint32_t reciprocal_rank_constant; } p4b_mdb_fusion;
typedef struct {
    int32_t kind; uint16_t embedding_column; p4b_mdb_embedding_view query;
    int32_t metric; uint32_t candidate_limit; double weight;
} p4b_mdb_rerank;
typedef struct { const p4b_mdb_condition *data; size_t len; } p4b_mdb_condition_array;
typedef struct { const uint16_t *data; size_t len; } p4b_mdb_projection;
typedef struct {
    p4b_mdb_condition_array must;
    p4b_mdb_retriever_array retrievers;
    p4b_mdb_fusion fusion;
    const p4b_mdb_rerank *rerank;
    size_t limit;
    p4b_mdb_projection projection;
} p4b_mdb_search_request;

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
} P4bMockRow;

typedef struct {
    pthread_rwlock_t lock;
    char       dir[1408];
    P4bMockRow *rows;
    size_t     n_rows;
    size_t     cap_rows;
} P4bMockTable;

typedef struct {
    char          dir[1408];
    P4bMockTable *tbl;
} P4bMockDb;

typedef struct {
    uint8_t *fm_pat;
    size_t   fm_len;
    int64_t  max_pos;
    uint64_t limit;
} P4bMockQuery;

typedef struct {
    P4bMockRow   *rows;
    p4b_mdb_cell *cells;
    size_t        count;
} P4bMockResult;

static uint32_t p4b_fnv1a_lower(const uint8_t *s, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) {
        uint8_t c = s[i];
        if (c >= 'A' && c <= 'Z') c = (uint8_t)(c + 32u);
        h = (h ^ (uint32_t)c) * 16777619u;
    }
    return h;
}

static int p4b_cmp_term(const void *a, const void *b) {
    const p4b_mdb_sparse_term *x = (const p4b_mdb_sparse_term *)a;
    const p4b_mdb_sparse_term *y = (const p4b_mdb_sparse_term *)b;
    return (x->token < y->token) ? -1 : ((x->token > y->token) ? 1 : 0);
}

int32_t mongreldb_sparse_encode_text_v1(const uint8_t *text, size_t len, uint32_t vocab_mod,
                                        uint8_t **out_ptr, size_t *out_len) {
    (void)vocab_mod;
    if (!out_ptr || !out_len) return -1;
    p4b_mdb_sparse_term terms[512];
    size_t nt = 0u, i = 0u;
    while (text && i < len) {
        while (i < len && !(isalnum(text[i]) || text[i] == '_')) i++;
        size_t s = i;
        while (i < len && (isalnum(text[i]) || text[i] == '_')) i++;
        if (i > s) {
            uint32_t h = p4b_fnv1a_lower(text + s, i - s);
            bool found = false;
            for (size_t k = 0; k < nt; k++) {
                if (terms[k].token == h) { terms[k].weight += 1.0f; found = true; break; }
            }
            if (!found && nt < 512u) {
                terms[nt].token = h;
                terms[nt].weight = 1.0f;
                nt++;
            }
        }
    }
    if (nt > 1u) qsort(terms, nt, sizeof(p4b_mdb_sparse_term), p4b_cmp_term);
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
    return P4B_MDB_OK;
}

void mongreldb_free_bytes(uint8_t *ptr, size_t len) { (void)len; free(ptr); }

static void p4b_mock_row_free(P4bMockRow *r) {
    free(r->text);
    free(r->toks);
    free(r->sparse);
    free(r->emb);
    memset(r, 0, sizeof(*r));
}

static int p4b_mock_table_save_locked(P4bMockTable *t) {
    char path[1536], tmp[1600];
    snprintf(path, sizeof(path), "%s/mock_chunks.bin", t->dir);
    snprintf(tmp,  sizeof(tmp),  "%s/mock_chunks.bin.tmp.%ld", t->dir, (long)getpid());
    FILE *fp = fopen(tmp, "wb");
    if (!fp) return -1;
    uint64_t n = (uint64_t)t->n_rows;
    if (fwrite(&n, sizeof(n), 1, fp) != 1) { fclose(fp); unlink(tmp); return -1; }
    for (size_t i = 0; i < t->n_rows; i++) {
        const P4bMockRow *r = &t->rows[i];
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

static void p4b_mock_table_load(P4bMockTable *t) {
    char path[1536];
    snprintf(path, sizeof(path), "%s/mock_chunks.bin", t->dir);
    FILE *fp = fopen(path, "rb");
    if (!fp) return;
    uint64_t n = 0;
    if (fread(&n, sizeof(n), 1, fp) != 1 || n > 1000000u) { fclose(fp); return; }
    if (n > 0) {
        t->rows = (P4bMockRow *)calloc((size_t)n, sizeof(P4bMockRow));
        t->cap_rows = (size_t)n;
        for (size_t i = 0; i < (size_t)n; i++) {
            uint64_t meta[7];
            if (fread(meta, sizeof(meta), 1, fp) != 1) break;
            P4bMockRow *r = &t->rows[t->n_rows];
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
    P4bMockDb *db = (P4bMockDb *)calloc(1u, sizeof(P4bMockDb));
    if (!db) return NULL;
    snprintf(db->dir, sizeof(db->dir), "%s", dir ? dir : "");
    db->tbl = (P4bMockTable *)calloc(1u, sizeof(P4bMockTable));
    if (!db->tbl) { free(db); return NULL; }
    pthread_rwlock_init(&db->tbl->lock, NULL);
    snprintf(db->tbl->dir, sizeof(db->tbl->dir), "%s", db->dir);
    return db;
}

void *mongreldb_open(const char *dir) {
    P4bMockDb *db = (P4bMockDb *)mongreldb_create(dir);
    if (!db) return NULL;
    p4b_mock_table_load(db->tbl);
    return db;
}

int32_t mongreldb_database_set_history_retention_epochs(void *db, uint64_t e) { (void)db; (void)e; return P4B_MDB_OK; }
void   *mongreldb_schema_begin(void) { return malloc(1); }
int32_t mongreldb_schema_add_column(void *b, const void *c) { (void)b; (void)c; return P4B_MDB_OK; }
int32_t mongreldb_schema_add_index(void *b, const void *i) { (void)b; (void)i; return P4B_MDB_OK; }
void   *mongreldb_schema_build(void *b) { (void)b; return malloc(1); }
void    mongreldb_schema_builder_free(void *b) { free(b); }
int32_t mongreldb_create_table(void *db, const char *name, void *schema, uint64_t *tid) {
    (void)db; (void)name; free(schema);
    if (tid) *tid = 1;
    return P4B_MDB_OK;
}
void   *mongreldb_database_table(void *vdb, const char *name) {
    (void)name;
    P4bMockDb *db = (P4bMockDb *)vdb;
    return db ? db->tbl : NULL;
}
void    mongreldb_table_free(void *tbl) { (void)tbl; }
int32_t mongreldb_table_flush(void *vtbl) {
    P4bMockTable *t = (P4bMockTable *)vtbl;
    if (!t) return -1;
    pthread_rwlock_rdlock(&t->lock);
    int rc = p4b_mock_table_save_locked(t);
    pthread_rwlock_unlock(&t->lock);
    return rc;
}
int32_t mongreldb_table_count(void *vtbl, uint64_t *out) {
    P4bMockTable *t = (P4bMockTable *)vtbl;
    if (!t || !out) return -1;
    pthread_rwlock_rdlock(&t->lock);
    *out = (uint64_t)t->n_rows;
    pthread_rwlock_unlock(&t->lock);
    return P4B_MDB_OK;
}
int32_t mongreldb_database_close(void *vdb) {
    P4bMockDb *db = (P4bMockDb *)vdb;
    if (db && db->tbl) (void)mongreldb_table_flush(db->tbl);
    return P4B_MDB_OK;
}
void mongreldb_database_free(void *vdb) {
    P4bMockDb *db = (P4bMockDb *)vdb;
    if (!db) return;
    if (db->tbl) {
        for (size_t i = 0; i < db->tbl->n_rows; i++) p4b_mock_row_free(&db->tbl->rows[i]);
        free(db->tbl->rows);
        pthread_rwlock_destroy(&db->tbl->lock);
        free(db->tbl);
    }
    free(db);
}
char *mongreldb_build_info(void) { return strdup("p4b-e2e-mongreldb-v0.70.4"); }
void  mongreldb_free_string(char *s) { free(s); }

int32_t mongreldb_table_bulk_load(void *vtbl, const p4b_mdb_row_input_array *batch) {
    P4bMockTable *t = (P4bMockTable *)vtbl;
    if (!t || !batch) return -1;
    pthread_rwlock_wrlock(&t->lock);
    if (t->n_rows + batch->len > t->cap_rows) {
        size_t nc = t->cap_rows ? t->cap_rows * 2u : 64u;
        while (nc < t->n_rows + batch->len) nc *= 2u;
        P4bMockRow *nr = (P4bMockRow *)realloc(t->rows, nc * sizeof(P4bMockRow));
        if (!nr) { pthread_rwlock_unlock(&t->lock); return -1; }
        t->rows = nr;
        t->cap_rows = nc;
    }
    for (size_t i = 0; i < batch->len; i++) {
        P4bMockRow *r = &t->rows[t->n_rows];
        memset(r, 0, sizeof(*r));
        const p4b_mdb_cell_slice *cs = &batch->data[i];
        for (size_t c = 0; c < cs->len; c++) {
            const p4b_mdb_cell *cell = &cs->data[c];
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
    return P4B_MDB_OK;
}

void *mongreldb_query_begin(void) {
    P4bMockQuery *q = (P4bMockQuery *)calloc(1u, sizeof(P4bMockQuery));
    if (q) { q->max_pos = -1; q->limit = 64u; }
    return q;
}
int32_t mongreldb_query_add(void *vq, const p4b_mdb_condition *c) {
    P4bMockQuery *q = (P4bMockQuery *)vq;
    if (!q || !c) return -1;
    if (c->kind == P4B_MDB_COND_FM_CONTAINS && c->bytes.data && c->bytes.len > 0) {
        free(q->fm_pat);
        q->fm_pat = (uint8_t *)malloc(c->bytes.len);
        memcpy(q->fm_pat, c->bytes.data, c->bytes.len);
        q->fm_len = c->bytes.len;
    } else if (c->kind == P4B_MDB_COND_RANGE_INT) {
        q->max_pos = c->int64_hi;
    }
    return P4B_MDB_OK;
}
int32_t mongreldb_query_set_projection(void *vq, const uint16_t *p, size_t n) { (void)vq; (void)p; (void)n; return P4B_MDB_OK; }
int32_t mongreldb_query_set_limit(void *vq, uint64_t lim) { ((P4bMockQuery *)vq)->limit = lim; return P4B_MDB_OK; }
void    mongreldb_query_free(void *vq) {
    P4bMockQuery *q = (P4bMockQuery *)vq;
    if (!q) return;
    free(q->fm_pat);
    free(q);
}

static P4bMockResult *p4b_build_mock_result(const P4bMockRow *src_rows, const size_t *idxs, size_t n) {
    P4bMockResult *res = (P4bMockResult *)calloc(1u, sizeof(P4bMockResult));
    if (!res || n == 0u) return res;
    res->rows  = (P4bMockRow   *)calloc(n, sizeof(P4bMockRow));
    res->cells = (p4b_mdb_cell *)calloc(n * 5u, sizeof(p4b_mdb_cell));
    res->count = n;
    for (size_t i = 0; i < n; i++) {
        const P4bMockRow *s = &src_rows[idxs[i]];
        P4bMockRow *d = &res->rows[i];
        d->chunk_id  = s->chunk_id;
        d->pos_start = s->pos_start;
        d->pos_end   = s->pos_end;
        if (s->text_len) { d->text = (uint8_t *)malloc(s->text_len); memcpy(d->text, s->text, s->text_len); d->text_len = s->text_len; }
        if (s->toks_len) { d->toks = (uint8_t *)malloc(s->toks_len); memcpy(d->toks, s->toks, s->toks_len); d->toks_len = s->toks_len; }
        p4b_mdb_cell *c = res->cells + i * 5u;
        c[0].column_id = 1; c[0].value.tag = P4B_MDB_VALUE_INT64; c[0].value.v.i64 = d->chunk_id;
        c[1].column_id = 2; c[1].value.tag = P4B_MDB_VALUE_INT64; c[1].value.v.i64 = d->pos_start;
        c[2].column_id = 3; c[2].value.tag = P4B_MDB_VALUE_INT64; c[2].value.v.i64 = d->pos_end;
        c[3].column_id = 4; c[3].value.tag = P4B_MDB_VALUE_BYTES; c[3].value.v.bytes.data = d->text; c[3].value.v.bytes.len = d->text_len;
        c[4].column_id = 5; c[4].value.tag = P4B_MDB_VALUE_BYTES; c[4].value.v.bytes.data = d->toks; c[4].value.v.bytes.len = d->toks_len;
    }
    return res;
}

void *mongreldb_table_query(void *vtbl, void *vq) {
    P4bMockTable *t = (P4bMockTable *)vtbl;
    P4bMockQuery *q = (P4bMockQuery *)vq;
    if (!t || !q) return NULL;
    pthread_rwlock_rdlock(&t->lock);
    size_t *hits = t->n_rows ? (size_t *)malloc(t->n_rows * sizeof(size_t)) : NULL;
    size_t nh = 0u;
    for (size_t i = 0; i < t->n_rows && nh < q->limit; i++) {
        const P4bMockRow *r = &t->rows[i];
        if (q->max_pos >= 0 && r->pos_start >= q->max_pos) continue;
        if (q->fm_pat && q->fm_len > 0) {
            if (!r->text || r->text_len < q->fm_len) continue;
            if (!memmem(r->text, r->text_len, q->fm_pat, q->fm_len)) continue;
        }
        hits[nh++] = i;
    }
    P4bMockResult *res = p4b_build_mock_result(t->rows, hits, nh);
    free(hits);
    pthread_rwlock_unlock(&t->lock);
    return res;
}

typedef struct { size_t idx; double score; } P4bScoredIdx;
static int p4b_cmp_scored_desc(const void *a, const void *b) {
    const P4bScoredIdx *x = (const P4bScoredIdx *)a;
    const P4bScoredIdx *y = (const P4bScoredIdx *)b;
    if (x->score != y->score) return (x->score > y->score) ? -1 : 1;
    return (x->idx < y->idx) ? -1 : ((x->idx > y->idx) ? 1 : 0);
}

static double p4b_sparse_dot(const uint8_t *blob, size_t blen, const p4b_mdb_sparse_term *qt, size_t nq) {
    if (!blob || blen < 8u || !qt || nq == 0u) return 0.0;
    uint64_t cnt = 0;
    memcpy(&cnt, blob, 8u);
    if ((size_t)cnt > (blen - 8u) / 8u) cnt = (blen - 8u) / 8u;
    double sum = 0.0;
    size_t a = 0u, b = 0u;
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

void *mongreldb_table_search(void *vtbl, const p4b_mdb_search_request *req) {
    P4bMockTable *t = (P4bMockTable *)vtbl;
    if (!t || !req) return NULL;
    pthread_rwlock_rdlock(&t->lock);
    if (t->n_rows == 0u) {
        pthread_rwlock_unlock(&t->lock);
        return p4b_build_mock_result(NULL, NULL, 0u);
    }
    double *rrf = (double *)calloc(t->n_rows, sizeof(double));
    P4bScoredIdx *tmp = (P4bScoredIdx *)malloc(t->n_rows * sizeof(P4bScoredIdx));
    uint32_t rrf_k = req->fusion.reciprocal_rank_constant ? req->fusion.reciprocal_rank_constant : 60u;
    for (size_t ri = 0; ri < req->retrievers.len; ri++) {
        const p4b_mdb_retriever *ret = &req->retrievers.data[ri];
        size_t n_sc = 0u;
        for (size_t i = 0; i < t->n_rows; i++) {
            const P4bMockRow *r = &t->rows[i];
            double s = 0.0;
            if (ret->kind == P4B_MDB_RETRIEVER_SPARSE) {
                s = p4b_sparse_dot(r->sparse, r->sparse_len, ret->sparse_terms.items, ret->sparse_terms.len);
                if (s <= 0.0) continue;
            } else if (ret->kind == P4B_MDB_RETRIEVER_ANN) {
                if (!r->emb || r->emb_dim != ret->embedding.len || r->emb_dim == 0u) continue;
                for (size_t d = 0; d < r->emb_dim; d++) s += (double)r->emb[d] * (double)ret->embedding.data[d];
            }
            tmp[n_sc].idx   = i;
            tmp[n_sc].score = s;
            n_sc++;
        }
        qsort(tmp, n_sc, sizeof(P4bScoredIdx), p4b_cmp_scored_desc);
        size_t lim = (ret->k > 0 && ret->k < n_sc) ? (size_t)ret->k : n_sc;
        for (size_t rank = 0; rank < lim; rank++) {
            rrf[tmp[rank].idx] += ret->weight / ((double)rrf_k + (double)(rank + 1u));
        }
    }
    size_t n_out = 0u;
    for (size_t i = 0; i < t->n_rows; i++) {
        if (rrf[i] > 0.0) { tmp[n_out].idx = i; tmp[n_out].score = rrf[i]; n_out++; }
    }
    qsort(tmp, n_out, sizeof(P4bScoredIdx), p4b_cmp_scored_desc);
    size_t keep = (req->limit < n_out) ? req->limit : n_out;
    size_t *idxs = keep ? (size_t *)malloc(keep * sizeof(size_t)) : NULL;
    for (size_t i = 0; i < keep; i++) idxs[i] = tmp[i].idx;
    P4bMockResult *res = p4b_build_mock_result(t->rows, idxs, keep);
    free(idxs);
    free(tmp);
    free(rrf);
    pthread_rwlock_unlock(&t->lock);
    return res;
}

size_t  mongreldb_result_count(void *vres) { return vres ? ((P4bMockResult *)vres)->count : 0u; }
int32_t mongreldb_result_row(void *vres, size_t idx, p4b_mdb_row *out) {
    P4bMockResult *r = (P4bMockResult *)vres;
    if (!r || idx >= r->count || !out) return -1;
    out->row_id = (uint64_t)idx;
    out->cells.data = r->cells + idx * 5u;
    out->cells.len  = 5u;
    return P4B_MDB_OK;
}
size_t  mongreldb_row_cell_count(const p4b_mdb_row *row) { return row ? row->cells.len : 0u; }
int32_t mongreldb_row_cell(const p4b_mdb_row *row, size_t idx, p4b_mdb_cell *out) {
    if (!row || idx >= row->cells.len || !out) return -1;
    *out = row->cells.data[idx];
    return P4B_MDB_OK;
}
void mongreldb_result_free(void *vres) {
    P4bMockResult *r = (P4bMockResult *)vres;
    if (!r) return;
    for (size_t i = 0; i < r->count; i++) p4b_mock_row_free(&r->rows[i]);
    free(r->rows);
    free(r->cells);
    free(r);
}

/* ============================================================================
 * Raw/Chunked/Multipart HTTP Client Helper + Auth/Catalog/PDF Helpers
 * ============================================================================ */

static int e2e_http_request_raw(uint16_t port,
                                const char *method,
                                const char *path,
                                const char *content_type_opt,
                                const char *extra_headers,
                                const void *body,
                                size_t body_len,
                                bool chunked,
                                HttpResp *out) {
    memset(out, 0, sizeof(*out));
    int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return -1;
    int one = 1;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port        = htons(port);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }

    TriPiTransport tp;
    memset(&tp, 0, sizeof(tp));
    volatile sig_atomic_t shut = 0;
    if (tripi_transport_init_plain(&tp, fd, true, &shut, -1) != 0) {
        close(fd);
        return -1;
    }

    char *req = NULL;
    size_t rlen = 0u, rcap = 0u;
    char hdr[1536];
    int hn = 0;
    if (chunked) {
        hn = snprintf(hdr, sizeof(hdr),
                      "%s %s HTTP/1.1\r\n"
                      "Host: 127.0.0.1:%u\r\n"
                      "Connection: close\r\n"
                      "%s%s%s"
                      "%s"
                      "Transfer-Encoding: chunked\r\n\r\n",
                      method, path, (unsigned)port,
                      content_type_opt ? "Content-Type: " : "",
                      content_type_opt ? content_type_opt : "",
                      content_type_opt ? "\r\n" : "",
                      (extra_headers && extra_headers[0]) ? extra_headers : "");
    } else {
        hn = snprintf(hdr, sizeof(hdr),
                      "%s %s HTTP/1.1\r\n"
                      "Host: 127.0.0.1:%u\r\n"
                      "Connection: close\r\n"
                      "%s%s%s"
                      "%s"
                      "Content-Length: %zu\r\n\r\n",
                      method, path, (unsigned)port,
                      content_type_opt ? "Content-Type: " : "",
                      content_type_opt ? content_type_opt : "",
                      content_type_opt ? "\r\n" : "",
                      (extra_headers && extra_headers[0]) ? extra_headers : "",
                      body_len);
    }
    if (hn <= 0 || (size_t)hn >= sizeof(hdr) ||
        !append_bytes(&req, &rlen, &rcap, hdr, (size_t)hn)) {
        free(req);
        tripi_transport_destroy(&tp);
        return -1;
    }

    if (chunked) {
        const uint8_t *p = (const uint8_t *)body;
        size_t off = 0u;
        while (off < body_len) {
            size_t step = body_len - off;
            if (step > 19u) step = 19u;
            char chdr[32];
            int cn = snprintf(chdr, sizeof(chdr), "%zx\r\n", step);
            if (cn <= 0 ||
                !append_bytes(&req, &rlen, &rcap, chdr, (size_t)cn) ||
                !append_bytes(&req, &rlen, &rcap, (const char *)(p + off), step) ||
                !append_bytes(&req, &rlen, &rcap, "\r\n", 2u)) {
                free(req);
                tripi_transport_destroy(&tp);
                return -1;
            }
            off += step;
        }
        if (!append_bytes(&req, &rlen, &rcap, "0\r\n\r\n", 5u)) {
            free(req);
            tripi_transport_destroy(&tp);
            return -1;
        }
    } else if (body_len > 0u && body) {
        if (!append_bytes(&req, &rlen, &rcap, (const char *)body, body_len)) {
            free(req);
            tripi_transport_destroy(&tp);
            return -1;
        }
    }

    TriPiTransportIoStatus iost = TRIPI_TP_IO_OK;
    if (tripi_transport_write_all(&tp, req, rlen, 8000, &iost) != 0) {
        free(req);
        tripi_transport_destroy(&tp);
        return -1;
    }
    free(req);

    char *raw = NULL;
    size_t raw_len = 0u, raw_cap = 0u;
    char tmp[8192];
    for (;;) {
        iost = TRIPI_TP_IO_OK;
        ssize_t nr = tripi_transport_read(&tp, tmp, sizeof(tmp), 8000, &iost);
        if (nr > 0) {
            if (!append_bytes(&raw, &raw_len, &raw_cap, tmp, (size_t)nr)) {
                free(raw);
                tripi_transport_destroy(&tp);
                return -1;
            }
        } else if (iost == TRIPI_TP_IO_EOF || iost == TRIPI_TP_IO_SHUTDOWN) {
            break;
        } else if (iost == TRIPI_TP_IO_WOULD_BLOCK) {
            continue;
        } else {
            break;
        }
    }
    (void)tripi_transport_shutdown(&tp, 500);
    tripi_transport_destroy(&tp);

    if (!raw || raw_len == 0u) { free(raw); return -1; }
    const char *sep = (const char *)memmem(raw, raw_len, "\r\n\r\n", 4u);
    if (!sep) { free(raw); return -1; }
    size_t hlen = (size_t)(sep - raw);
    out->headers = (char *)malloc(hlen + 1u);
    if (!out->headers) { free(raw); return -1; }
    memcpy(out->headers, raw, hlen);
    out->headers[hlen] = '\0';
    out->headers_len = hlen;

    int status = 0;
    if (sscanf(out->headers, "HTTP/%*d.%*d %d", &status) != 1) {
        free(raw);
        http_resp_free(out);
        return -1;
    }
    out->status = status;

    const char *bstart = sep + 4u;
    size_t rem = raw_len - (size_t)(bstart - raw);
    if (strcmp(method, "HEAD") == 0) {
        out->body = strdup("");
        out->body_len = 0u;
    } else if (header_contains_ci(out->headers, "transfer-encoding: chunked")) {
        if (decode_chunked_body(bstart, rem, &out->body, &out->body_len) != 0) {
            free(raw);
            http_resp_free(out);
            return -1;
        }
    } else {
        out->body = (char *)malloc(rem + 1u);
        if (!out->body) { free(raw); http_resp_free(out); return -1; }
        if (rem > 0u) memcpy(out->body, bstart, rem);
        out->body[rem] = '\0';
        out->body_len = rem;
    }
    free(raw);
    return 0;
}

static const char k_p4b_key_a[]     = "tripi-p4b-tenant-a-secret-token-0123456789abcdef";
static const char k_p4b_key_b[]     = "tripi-p4b-tenant-b-secret-token-fedcba9876543210";
static const char k_p4b_key_admin[] = "tripi-p4b-admin-secret-token-aa55cc33ee11ff9900";

static int p4b_write_scoped_auth_json(const char *path) {
    char ha[TRIPI_SHA256_HEX], hb[TRIPI_SHA256_HEX], hadm[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(k_p4b_key_a,     strlen(k_p4b_key_a),     ha);
    tripi_sha256_bytes_hex(k_p4b_key_b,     strlen(k_p4b_key_b),     hb);
    tripi_sha256_bytes_hex(k_p4b_key_admin, strlen(k_p4b_key_admin), hadm);
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    fprintf(fp,
        "{\n"
        "  \"version\": 1,\n"
        "  \"admin_enabled\": true,\n"
        "  \"keys\": [\n"
        "    {\"key_id\":\"k-a\",\"key_sha256\":\"%s\",\"tenant_id\":\"tenant-a\","
        "\"scopes\":[\"inference\",\"metrics\"],\"rpm\":600,\"max_concurrent\":16,\"tpm\":1000000},\n"
        "    {\"key_id\":\"k-b\",\"key_sha256\":\"%s\",\"tenant_id\":\"tenant-b\","
        "\"scopes\":[\"inference\",\"metrics\"],\"rpm\":600,\"max_concurrent\":16,\"tpm\":1000000},\n"
        "    {\"key_id\":\"k-adm\",\"key_sha256\":\"%s\",\"tenant_id\":\"ops-admin\","
        "\"scopes\":[\"inference\",\"metrics\",\"admin\"],\"rpm\":600,\"max_concurrent\":16,\"tpm\":1000000}\n"
        "  ]\n"
        "}\n",
        ha, hb, hadm);
    fclose(fp);
    return 0;
}

static int p4b_build_minimal_pdf(const char *text, uint8_t **out_buf, size_t *out_len) {
    char stream_body[512];
    int slen = snprintf(stream_body, sizeof(stream_body),
                        "BT /F1 12 Tf 72 720 Td (%s) Tj ET\n", text);
    if (slen <= 0 || (size_t)slen >= sizeof(stream_body)) return -1;

    TriPiJsonBuf pb;
    tripi_jb_init(&pb, 2048u);
    tripi_jb_puts(&pb, "%PDF-1.4\n");
    size_t off1 = pb.len;
    tripi_jb_puts(&pb, "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    size_t off2 = pb.len;
    tripi_jb_puts(&pb, "2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");
    size_t off3 = pb.len;
    tripi_jb_puts(&pb, "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>\nendobj\n");
    size_t off4 = pb.len;
    tripi_jb_printf(&pb, "4 0 obj\n<< /Length %d >>\nstream\n%sendstream\nendobj\n", slen, stream_body);
    size_t xref_off = pb.len;
    tripi_jb_printf(&pb,
        "xref\n0 5\n"
        "0000000000 65535 f \n"
        "%010zu 00000 n \n"
        "%010zu 00000 n \n"
        "%010zu 00000 n \n"
        "%010zu 00000 n \n"
        "trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n%zu\n%%%%EOF\n",
        off1, off2, off3, off4, xref_off);
    if (!pb.buf) { tripi_jb_free(&pb); return -1; }
    *out_buf = (uint8_t *)malloc(pb.len);
    if (!*out_buf) { tripi_jb_free(&pb); return -1; }
    memcpy(*out_buf, pb.buf, pb.len);
    *out_len = pb.len;
    tripi_jb_free(&pb);
    return 0;
}

static int p4b_init_single_chat_catalog(const char *gguf_path, const char *model_id,
                                        TriPiModelCatalog *cat) {
    tripi_model_catalog_init(cat);
    TriPiLegacyModelOpts lopts;
    tripi_legacy_model_opts_default(&lopts);
    lopts.model_path = gguf_path;
    lopts.alias      = model_id;
    lopts.role       = TRIPI_MODEL_ROLE_CHAT;
    char cerr[256] = {0};
    return tripi_model_catalog_synth_legacy(&lopts, cat, cerr, sizeof(cerr));
}

/* ============================================================================
 * Suite F: Phase 4B Opt-In Default OFF Gate Matrix
 * ============================================================================ */
static void run_p4b_default_off_gate_suite(const char *gguf_path) {
    printf("  [Suite F] Phase 4B opt-in default OFF gate matrix...\n");
    TriPiModelCatalog cat;
    REQUIRE(p4b_init_single_chat_catalog(gguf_path, "p4b-default", &cat) == 0, "Suite F catalog");

    E2eFactoryCtx fc;
    memset(&fc, 0, sizeof(fc));
    snprintf(fc.gguf_path, sizeof(fc.gguf_path), "%s", gguf_path);
    TriPiServerBackendFactory bf = {
        .load_backend   = e2e_load_backend,
        .destroy_aux    = e2e_destroy_aux,
        .destroy_engine = e2e_destroy_engine,
        .user           = &fc,
    };

    TriPiServerAppConfig cfg;
    tripi_server_app_config_default(&cfg);
    cfg.catalog         = &cat;
    cfg.backend_factory = &bf;
    cfg.ignore_env_auth = true;

    TriPiServerApp *app = NULL;
    uint16_t port = 0u;
    char err[256] = {0};
    REQUIRE(tripi_server_app_init(&app, &cfg, err, sizeof(err)) == 0, "Suite F init: %s", err);
    tripi_model_catalog_free(&cat);
    REQUIRE(tripi_server_app_start_loopback(app, &port, err, sizeof(err)) == 0, "Suite F bind: %s", err);

    HttpResp r;
    /* Files & Batches OFF -> 503 */
    CHECK(e2e_http_request(port, false, NULL, "GET",  "/v1/files",   NULL, NULL, &r) == 0 && r.status == 503,
          "F1 GET /v1/files default OFF -> 503 (got %d)", r.status);
    http_resp_free(&r);
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/files?purpose=batch&filename=a.jsonl", NULL, "{}", &r) == 0 && r.status == 503,
          "F1 POST /v1/files default OFF -> 503 (got %d)", r.status);
    http_resp_free(&r);
    CHECK(e2e_http_request(port, false, NULL, "GET",  "/v1/batches", NULL, NULL, &r) == 0 && r.status == 503,
          "F1 GET /v1/batches default OFF -> 503 (got %d)", r.status);
    http_resp_free(&r);
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/batches", NULL, "{}", &r) == 0 && r.status == 503,
          "F1 POST /v1/batches default OFF -> 503 (got %d)", r.status);
    http_resp_free(&r);

    /* Rerank with no rerank model -> 501 */
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/rerank", NULL,
                           "{\"query\":\"q\",\"documents\":[\"d1\"]}", &r) == 0 && r.status == 501,
          "F2 POST /v1/rerank without rerank model -> 501 (got %d body=%s)", r.status, r.body ? r.body : "");
    http_resp_free(&r);
    CHECK(e2e_http_request(port, false, NULL, "POST", "/rerank", NULL,
                           "{\"query\":\"q\",\"documents\":[\"d1\"]}", &r) == 0 && r.status == 501,
          "F2 POST /rerank without rerank model -> 501 (got %d)", r.status);
    http_resp_free(&r);

    /* Static WebUI OFF -> 404 */
    CHECK(e2e_http_request(port, false, NULL, "GET", "/",          NULL, NULL, &r) == 0 && r.status == 404,
          "F3 GET / WebUI default OFF -> 404 (got %d)", r.status);
    http_resp_free(&r);
    CHECK(e2e_http_request(port, false, NULL, "GET", "/app.js",    NULL, NULL, &r) == 0 && r.status == 404,
          "F3 GET /app.js WebUI default OFF -> 404 (got %d)", r.status);
    http_resp_free(&r);
    CHECK(e2e_http_request(port, false, NULL, "GET", "/style.css", NULL, NULL, &r) == 0 && r.status == 404,
          "F3 GET /style.css WebUI default OFF -> 404 (got %d)", r.status);
    http_resp_free(&r);

    /* Ollama Hub OFF -> 503 */
    CHECK(e2e_http_request_raw(port, "HEAD", "/api/blobs/sha256:0000000000000000000000000000000000000000000000000000000000000000",
                               NULL, NULL, NULL, 0u, false, &r) == 0 && r.status == 503,
          "F4 HEAD /api/blobs/... default OFF -> 503 (got %d)", r.status);
    http_resp_free(&r);
    CHECK(e2e_http_request(port, false, NULL, "POST", "/api/create", NULL, "{\"model\":\"x\"}", &r) == 0 && r.status == 503,
          "F4 POST /api/create default OFF -> 503 (got %d)", r.status);
    http_resp_free(&r);
    CHECK(e2e_http_request(port, false, NULL, "POST", "/api/pull",   NULL, "{\"model\":\"x\"}", &r) == 0 && r.status == 503,
          "F4 POST /api/pull default OFF -> 503 (got %d)", r.status);
    http_resp_free(&r);

    /* Remote media & PDF OFF -> fail-closed 403 across all 4 endpoints */
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL,
                           "{\"model\":\"p4b-default\",\"messages\":[{\"role\":\"user\",\"content\":["
                           "{\"type\":\"image_url\",\"image_url\":{\"url\":\"https://example.com/a.png\"}}]}]}",
                           &r) == 0 && r.status == 403,
          "F5 remote media default OFF on /v1/chat/completions -> 403 (got %d body=%s)", r.status, r.body ? r.body : "");
    http_resp_free(&r);
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/messages",
                           "anthropic-version: 2023-06-01\r\n",
                           "{\"model\":\"p4b-default\",\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":["
                           "{\"type\":\"document\",\"source\":{\"type\":\"base64\",\"media_type\":\"application/pdf\",\"data\":\"JVBERi0xLjQK\"}}]}]}",
                           &r) == 0 && r.status == 503,
          "F5 PDF default OFF on /v1/messages -> 503 (got %d body=%s)", r.status, r.body ? r.body : "");
    http_resp_free(&r);
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/responses", NULL,
                           "{\"model\":\"p4b-default\",\"input\":[{\"role\":\"user\",\"content\":["
                           "{\"type\":\"input_file\",\"filename\":\"a.pdf\",\"file_data\":\"data:application/pdf;base64,JVBERi0xLjQK\"}]}]}",
                           &r) == 0 && r.status == 503,
          "F5 PDF default OFF on /v1/responses -> 503 (got %d body=%s)", r.status, r.body ? r.body : "");
    http_resp_free(&r);
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1beta/models/p4b-default:generateContent", NULL,
                           "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"inlineData\":{\"mimeType\":\"application/pdf\",\"data\":\"JVBERi0xLjQK\"}}]}]}",
                           &r) == 0 && r.status == 503,
          "F5 PDF default OFF on /v1beta/models/* -> 503 (got %d body=%s)", r.status, r.body ? r.body : "");
    http_resp_free(&r);

    /* /props always includes kv_profile & batch_backends telemetry */
    CHECK(e2e_http_request(port, false, NULL, "GET", "/props", NULL, NULL, &r) == 0 && r.status == 200 &&
          r.body && strstr(r.body, "\"kv_profile\"") != NULL && strstr(r.body, "\"batch_backends\"") != NULL,
          "F6 GET /props includes kv_profile & batch_backends (status=%d)", r.status);
    http_resp_free(&r);

    CHECK(tripi_server_app_shutdown(app) == 0, "Suite F graceful shutdown");
    printf("  [PASS] Suite F Phase 4B opt-in default OFF gate matrix\n");
}

/* ============================================================================
 * Suite G: 4.1 Streaming Files (Chunked + Multipart) + Durable Batches + 4.3 WebUI
 * ============================================================================ */
static void run_p4b_files_batches_webui_suite(const char *workdir, const char *gguf_path) {
    printf("  [Suite G] 4.1 streaming files/batches + 4.3 static WebUI CSP...\n");
    const char *repo_root = getenv("TRIPI_E2E_REPO_ROOT");
    char webui_dir[512];
    snprintf(webui_dir, sizeof(webui_dir), "%s/webui", (repo_root && repo_root[0]) ? repo_root : ".");

    char auth_path[512], art_dir[512];
    snprintf(auth_path, sizeof(auth_path), "%s/suite_g_auth.json", workdir);
    snprintf(art_dir,   sizeof(art_dir),   "%s/suite_g_artifacts", workdir);
    REQUIRE(p4b_write_scoped_auth_json(auth_path) == 0, "Suite G write auth config");

    TriPiModelCatalog cat;
    REQUIRE(p4b_init_single_chat_catalog(gguf_path, "p4b-batch-qwen", &cat) == 0, "Suite G catalog");

    E2eFactoryCtx fc;
    memset(&fc, 0, sizeof(fc));
    snprintf(fc.gguf_path, sizeof(fc.gguf_path), "%s", gguf_path);
    TriPiServerBackendFactory bf = {
        .load_backend   = e2e_load_backend,
        .destroy_aux    = e2e_destroy_aux,
        .destroy_engine = e2e_destroy_engine,
        .user           = &fc,
    };

    TriPiServerAppConfig cfg;
    tripi_server_app_config_default(&cfg);
    cfg.catalog          = &cat;
    cfg.backend_factory  = &bf;
    cfg.auth_config_path = auth_path;
    cfg.enable_admin     = true;
    cfg.artifacts_dir    = art_dir;
    cfg.enable_webui     = true;
    cfg.webui_dir        = webui_dir;

    TriPiServerApp *app = NULL;
    uint16_t port = 0u;
    char err[256] = {0};
    REQUIRE(tripi_server_app_init(&app, &cfg, err, sizeof(err)) == 0, "Suite G init: %s", err);
    tripi_model_catalog_free(&cat);
    REQUIRE(tripi_server_app_start_loopback(app, &port, err, sizeof(err)) == 0, "Suite G bind: %s", err);

    HttpResp r;
    /* G1: Static WebUI public routes + exact strict CSP / X-Frame-Options / nosniff headers */
    const char *ui_paths[3] = { "/", "/app.js", "/style.css" };
    for (int i = 0; i < 3; i++) {
        CHECK(e2e_http_request(port, false, NULL, "GET", ui_paths[i], NULL, NULL, &r) == 0 && r.status == 200,
              "G1 GET %s -> 200 without auth (got %d)", ui_paths[i], r.status);
        CHECK(header_contains_ci(r.headers,
              "content-security-policy: default-src 'self'; connect-src 'self'; frame-ancestors 'none'"),
              "G1 %s exact CSP header", ui_paths[i]);
        CHECK(header_contains_ci(r.headers, "x-frame-options: deny"),
              "G1 %s X-Frame-Options: DENY", ui_paths[i]);
        CHECK(header_contains_ci(r.headers, "x-content-type-options: nosniff"),
              "G1 %s X-Content-Type-Options: nosniff", ui_paths[i]);
        CHECK(r.body && r.body_len > 64u, "G1 %s non-empty asset (%zu bytes)", ui_paths[i], r.body_len);
        http_resp_free(&r);
    }

    char hdr_a[256], hdr_b[256];
    snprintf(hdr_a, sizeof(hdr_a), "Authorization: Bearer %s\r\n", k_p4b_key_a);
    snprintf(hdr_b, sizeof(hdr_b), "Authorization: Bearer %s\r\n", k_p4b_key_b);

    /* G2: Streaming chunked POST /v1/files upload for batch JSONL (incl. S9 sampler/stop/response_format) */
    const char *jsonl_payload =
        "{\"custom_id\":\"job-1\",\"method\":\"POST\",\"url\":\"/v1/chat/completions\","
        "\"body\":{\"model\":\"p4b-batch-qwen\",\"messages\":[{\"role\":\"user\",\"content\":\"hi 1\"}],\"max_tokens\":16}}\n"
        "{\"custom_id\":\"job-2\",\"method\":\"POST\",\"url\":\"/v1/chat/completions\","
        "\"body\":{\"model\":\"p4b-batch-qwen\",\"messages\":[{\"role\":\"user\",\"content\":\"hi 2\"}],\"max_tokens\":16,"
        "\"temperature\":0.2,\"top_p\":0.9,\"top_k\":20,\"seed\":42,\"stop\":[\"END\"],\"response_format\":{\"type\":\"text\"}}}\n";
    char batch_file_id[128] = {0};
    CHECK(e2e_http_request_raw(port, "POST", "/v1/files?purpose=batch&filename=jobs.jsonl",
                               "application/jsonl", hdr_a,
                               jsonl_payload, strlen(jsonl_payload), true, &r) == 0 &&
          (r.status == 200 || r.status == 201),
          "G2 chunked streaming POST /v1/files -> 200/201 (got %d body=%s)", r.status, r.body ? r.body : "");
    if (r.body) {
        TriPiJson *jf = tripi_json_parse(r.body, r.body_len);
        const char *fid = jf ? tripi_json_get_str(jf, "id", "") : "";
        snprintf(batch_file_id, sizeof(batch_file_id), "%s", fid);
        CHECK(strncmp(batch_file_id, "file-", 5u) == 0, "G2 file id starts with file- (got '%s')", batch_file_id);
        tripi_json_free(jf);
    }
    http_resp_free(&r);
    REQUIRE(batch_file_id[0] != '\0', "G2 captured batch_file_id");

    /* G3: RFC 7578 multipart/form-data streaming upload (WebUI FormData path) */
    const char *mp_body =
        "--TriPiBound42\r\n"
        "Content-Disposition: form-data; name=\"purpose\"\r\n\r\n"
        "user_data\r\n"
        "--TriPiBound42\r\n"
        "Content-Disposition: form-data; name=\"file\"; filename=\"note.txt\"\r\n"
        "Content-Type: text/plain\r\n\r\n"
        "Multipart streaming payload OK!\r\n"
        "--TriPiBound42--\r\n";
    char mp_file_id[128] = {0};
    CHECK(e2e_http_request_raw(port, "POST", "/v1/files",
                               "multipart/form-data; boundary=TriPiBound42", hdr_a,
                               mp_body, strlen(mp_body), true, &r) == 0 &&
          (r.status == 200 || r.status == 201),
          "G3 multipart streaming POST /v1/files -> 200/201 (got %d body=%s)", r.status, r.body ? r.body : "");
    if (r.body) {
        TriPiJson *jf = tripi_json_parse(r.body, r.body_len);
        snprintf(mp_file_id, sizeof(mp_file_id), "%s", jf ? tripi_json_get_str(jf, "id", "") : "");
        tripi_json_free(jf);
    }
    http_resp_free(&r);
    REQUIRE(mp_file_id[0] != '\0', "G3 captured multipart file id");

    /* G3b (S8): Reversed multipart field order (file BEFORE purpose=batch) must honor trailing purpose! */
    const char *mp_rev_body =
        "--TriPiRev42\r\n"
        "Content-Disposition: form-data; name=\"file\"; filename=\"rev.jsonl\"\r\n"
        "Content-Type: application/x-ndjson\r\n\r\n"
        "{\"custom_id\":\"rev-1\"}\n\r\n"
        "--TriPiRev42\r\n"
        "Content-Disposition: form-data; name=\"purpose\"\r\n\r\n"
        "batch\r\n"
        "--TriPiRev42--\r\n";
    char rev_file_id[128] = {0};
    CHECK(e2e_http_request_raw(port, "POST", "/v1/files",
                               "multipart/form-data; boundary=TriPiRev42", hdr_a,
                               mp_rev_body, strlen(mp_rev_body), true, &r) == 0 &&
          (r.status == 200 || r.status == 201) && r.body &&
          strstr(r.body, "\"purpose\":\"batch\"") != NULL,
          "G3b S8 reversed multipart (file before purpose=batch) -> 200/201 with purpose=batch (got %d body=%s)",
          r.status, r.body ? r.body : "");
    if (r.body) {
        TriPiJson *jf = tripi_json_parse(r.body, r.body_len);
        snprintf(rev_file_id, sizeof(rev_file_id), "%s", jf ? tripi_json_get_str(jf, "id", "") : "");
        tripi_json_free(jf);
    }
    http_resp_free(&r);
    if (rev_file_id[0]) {
        char rcpath[256];
        snprintf(rcpath, sizeof(rcpath), "/v1/files/%s/content", rev_file_id);
        CHECK(e2e_http_request(port, false, NULL, "GET", rcpath, hdr_a, NULL, &r) == 0 && r.status == 200 &&
              r.body && strcmp(r.body, "{\"custom_id\":\"rev-1\"}\n") == 0,
              "G3b S8 reversed multipart content matches exact bytes (got '%s')", r.body ? r.body : "");
        http_resp_free(&r);
    }

    /* Verify GET /v1/files, GET /v1/files/{id}, GET /v1/files/{id}/content & cross-tenant 403 */
    char fpath[256], fcpath[256];
    snprintf(fpath,  sizeof(fpath),  "/v1/files/%s", mp_file_id);
    snprintf(fcpath, sizeof(fcpath), "/v1/files/%s/content", mp_file_id);
    CHECK(e2e_http_request(port, false, NULL, "GET", "/v1/files", hdr_a, NULL, &r) == 0 && r.status == 200 &&
          r.body && strstr(r.body, mp_file_id) != NULL && strstr(r.body, batch_file_id) != NULL,
          "G3 GET /v1/files lists tenant-a files");
    http_resp_free(&r);
    CHECK(e2e_http_request(port, false, NULL, "GET", fcpath, hdr_a, NULL, &r) == 0 && r.status == 200 &&
          r.body && strcmp(r.body, "Multipart streaming payload OK!") == 0,
          "G3 GET /v1/files/{id}/content matches exact multipart bytes (got '%s')", r.body ? r.body : "");
    http_resp_free(&r);
    CHECK(e2e_http_request(port, false, NULL, "GET", fpath, hdr_b, NULL, &r) == 0 && r.status == 403,
          "G3 cross-tenant GET /v1/files/{id} -> 403 (got %d)", r.status);
    http_resp_free(&r);
    CHECK(e2e_http_request(port, false, NULL, "DELETE", fpath, hdr_b, NULL, &r) == 0 && r.status == 403,
          "G3 cross-tenant DELETE /v1/files/{id} -> 403 (got %d)", r.status);
    http_resp_free(&r);

    /* G4: POST /v1/batches -> real TriPiScheduler execution -> JSONL output artifact */
    char breq[512], batch_id[128] = {0}, out_file_id[128] = {0};
    snprintf(breq, sizeof(breq),
             "{\"input_file_id\":\"%s\",\"endpoint\":\"/v1/chat/completions\","
             "\"completion_window\":\"24h\",\"model\":\"p4b-batch-qwen\"}",
             batch_file_id);
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/batches", hdr_a, breq, &r) == 0 &&
          (r.status == 200 || r.status == 201),
          "G4 POST /v1/batches -> 200/201 (got %d body=%s)", r.status, r.body ? r.body : "");
    if (r.body) {
        TriPiJson *jb = tripi_json_parse(r.body, r.body_len);
        snprintf(batch_id, sizeof(batch_id), "%s", jb ? tripi_json_get_str(jb, "id", "") : "");
        tripi_json_free(jb);
    }
    http_resp_free(&r);
    REQUIRE(strncmp(batch_id, "batch-", 6u) == 0, "G4 batch_id starts with batch- (got '%s')", batch_id);

    char bpath[256];
    snprintf(bpath, sizeof(bpath), "/v1/batches/%s", batch_id);
    bool completed = false;
    for (int poll = 0; poll < 100 && !completed; poll++) {
        if (e2e_http_request(port, false, NULL, "GET", bpath, hdr_a, NULL, &r) == 0 && r.status == 200 && r.body) {
            TriPiJson *jb = tripi_json_parse(r.body, r.body_len);
            const char *st = jb ? tripi_json_get_str(jb, "status", "") : "";
            if (strcmp(st, "completed") == 0) {
                completed = true;
                snprintf(out_file_id, sizeof(out_file_id), "%s",
                         tripi_json_get_str(jb, "output_file_id", ""));
            }
            tripi_json_free(jb);
        }
        http_resp_free(&r);
        if (!completed) usleep(25000);
    }
    CHECK(completed && strncmp(out_file_id, "file-", 5u) == 0,
          "G4 batch completed with output_file_id='%s'", out_file_id);

    if (out_file_id[0]) {
        char out_cpath[256];
        snprintf(out_cpath, sizeof(out_cpath), "/v1/files/%s/content", out_file_id);
        CHECK(e2e_http_request(port, false, NULL, "GET", out_cpath, hdr_a, NULL, &r) == 0 && r.status == 200 &&
              r.body && strstr(r.body, "job-1") != NULL && strstr(r.body, "job-2") != NULL &&
              strstr(r.body, k_expected_reply) != NULL,
              "G4 batch output JSONL contains both completed scheduler items (body=%s)", r.body ? r.body : "");
        http_resp_free(&r);
    }

    CHECK(e2e_http_request(port, false, NULL, "GET", "/v1/batches", hdr_a, NULL, &r) == 0 && r.status == 200 &&
          r.body && strstr(r.body, batch_id) != NULL,
          "G4 GET /v1/batches lists completed batch");
    http_resp_free(&r);
    char cpath[256];
    snprintf(cpath, sizeof(cpath), "/v1/batches/%s/cancel", batch_id);
    CHECK(e2e_http_request(port, false, NULL, "POST", cpath, hdr_a, "{}", &r) == 0 &&
          (r.status == 200 || r.status == 409),
          "G4 POST /v1/batches/{id}/cancel handled cleanly (got %d)", r.status);
    http_resp_free(&r);

    /* DELETE multipart user file */
    CHECK(e2e_http_request(port, false, NULL, "DELETE", fpath, hdr_a, NULL, &r) == 0 && r.status == 200 &&
          r.body && strstr(r.body, "\"deleted\":true") != NULL,
          "G5 DELETE /v1/files/{id} -> 200 deleted=true (got %d)", r.status);
    http_resp_free(&r);
    CHECK(e2e_http_request(port, false, NULL, "GET", fpath, hdr_a, NULL, &r) == 0 && r.status == 404,
          "G5 GET deleted file -> 404 (got %d)", r.status);
    http_resp_free(&r);

    CHECK(tripi_server_app_shutdown(app) == 0, "Suite G graceful shutdown");
    printf("  [PASS] Suite G streaming files/batches + static WebUI CSP\n");
}

/* ============================================================================
 * Suite H: 4.2 Contextual/BERT Embeddings, Cross-Encoder Rerank, Recall Migrate + 4.6 KV-Profile
 * ============================================================================ */

typedef struct {
    float *token_embd;
    float *pos_embd;
    float *type_embd;
    float *embd_norm_w;
    float *embd_norm_b;
    float *wq, *wk, *wv, *wo;
    float *attn_norm_w, *attn_norm_b;
    float *w_up, *w_down;
    float *ffn_norm_w, *ffn_norm_b;
    float *head_w;
    float *head_b;
    TriPiBertLayerWeights layer;
    TriPiBertVocab *vocab;
} P4bSynBertHolder;

static void p4b_syn_bert_free(P4bSynBertHolder *h) {
    if (!h) return;
    tripi_bert_vocab_destroy(h->vocab);
    free(h->token_embd); free(h->pos_embd); free(h->type_embd);
    free(h->embd_norm_w); free(h->embd_norm_b);
    free(h->wq); free(h->wk); free(h->wv); free(h->wo);
    free(h->attn_norm_w); free(h->attn_norm_b);
    free(h->w_up); free(h->w_down);
    free(h->ffn_norm_w); free(h->ffn_norm_b);
    free(h->head_w); free(h->head_b);
    free(h);
}

static TriPiBertEncoder *p4b_create_syn_bert(int32_t vocab_size, P4bSynBertHolder **out_holder) {
    const int32_t V = vocab_size, H = 8, FF = 16, MAXP = 64;
    P4bSynBertHolder *bh = (P4bSynBertHolder *)calloc(1u, sizeof(P4bSynBertHolder));
    if (!bh) return NULL;
    bh->token_embd  = (float *)calloc((size_t)(V * H),    sizeof(float));
    bh->pos_embd    = (float *)calloc((size_t)(MAXP * H), sizeof(float));
    bh->type_embd   = (float *)calloc((size_t)(2 * H),    sizeof(float));
    bh->embd_norm_w = (float *)calloc((size_t)H,          sizeof(float));
    bh->embd_norm_b = (float *)calloc((size_t)H,          sizeof(float));
    bh->wq          = (float *)calloc((size_t)(H * H),    sizeof(float));
    bh->wk          = (float *)calloc((size_t)(H * H),    sizeof(float));
    bh->wv          = (float *)calloc((size_t)(H * H),    sizeof(float));
    bh->wo          = (float *)calloc((size_t)(H * H),    sizeof(float));
    bh->attn_norm_w = (float *)calloc((size_t)H,          sizeof(float));
    bh->attn_norm_b = (float *)calloc((size_t)H,          sizeof(float));
    bh->w_up        = (float *)calloc((size_t)(FF * H),   sizeof(float));
    bh->w_down      = (float *)calloc((size_t)(H * FF),   sizeof(float));
    bh->ffn_norm_w  = (float *)calloc((size_t)H,          sizeof(float));
    bh->ffn_norm_b  = (float *)calloc((size_t)H,          sizeof(float));
    bh->head_w      = (float *)calloc((size_t)H,          sizeof(float));
    bh->head_b      = (float *)calloc(1u,                 sizeof(float));

    for (int32_t v = 0; v < V; v++) {
        for (int32_t d = 0; d < H; d++) {
            bh->token_embd[v * H + d] = 0.15f * sinf((float)(v + 1) * 0.7f + (float)d * 0.4f);
        }
    }
    for (int32_t p = 0; p < MAXP; p++) {
        for (int32_t d = 0; d < H; d++) {
            bh->pos_embd[p * H + d] = 0.03f * cosf((float)(p + 1) * 0.2f + (float)d);
        }
    }
    for (int32_t d = 0; d < H; d++) {
        bh->embd_norm_w[d] = 1.0f;
        bh->attn_norm_w[d] = 1.0f;
        bh->ffn_norm_w[d]  = 1.0f;
        bh->wq[d * H + d]  = 0.5f;
        bh->wk[d * H + d]  = 0.5f;
        bh->wv[d * H + d]  = 0.5f;
        bh->wo[d * H + d]  = 0.5f;
        bh->head_w[d]      = (d % 2 == 0) ? 0.8f : -0.3f;
    }
    for (int32_t i = 0; i < FF; i++) {
        bh->w_up[i * H + (i % H)]   = 0.25f;
        bh->w_down[(i % H) * FF + i] = 0.25f;
    }
    bh->head_b[0] = 0.1f;

    if (V == 16) {
        static const char *const k_toks[16] = {
            "[PAD]", "[UNK]", "[CLS]", "[SEP]",
            "tripi", "npu", "vulkan", "mali",
            "recall", "scoped", "batch", "rerank",
            "hello", "world", "alpha", "beta"
        };
        char verr[128] = {0};
        bh->vocab = tripi_bert_vocab_create(TRIPI_BERT_TOK_WORDPIECE, k_toks, NULL, V, 1, true, verr, sizeof(verr));
    }

    TriPiBertConfig bcfg;
    tripi_bert_config_init(&bcfg, TRIPI_BERT_ARCH_BERT);
    bcfg.n_layers                = 1;
    bcfg.hidden_dim              = H;
    bcfg.n_heads                 = 2;
    bcfg.ffn_dim                 = FF;
    bcfg.vocab_size              = V;
    bcfg.max_position_embeddings = MAXP;
    bcfg.type_vocab_size         = 2;
    bcfg.pad_id                  = 0;
    bcfg.unk_id                  = 1;
    bcfg.cls_id                  = 2;
    bcfg.sep_id                  = 3;
    bcfg.weight_dtype            = TRIPI_BERT_DTYPE_F32;

    bh->layer.wq          = (TriPiBertMatrix){ bh->wq,     (size_t)(H * H) * sizeof(float),  H,  H,  TRIPI_BERT_DTYPE_F32 };
    bh->layer.wk          = (TriPiBertMatrix){ bh->wk,     (size_t)(H * H) * sizeof(float),  H,  H,  TRIPI_BERT_DTYPE_F32 };
    bh->layer.wv          = (TriPiBertMatrix){ bh->wv,     (size_t)(H * H) * sizeof(float),  H,  H,  TRIPI_BERT_DTYPE_F32 };
    bh->layer.wo          = (TriPiBertMatrix){ bh->wo,     (size_t)(H * H) * sizeof(float),  H,  H,  TRIPI_BERT_DTYPE_F32 };
    bh->layer.attn_norm_w = bh->attn_norm_w;
    bh->layer.attn_norm_b = bh->attn_norm_b;
    bh->layer.w_up        = (TriPiBertMatrix){ bh->w_up,   (size_t)(FF * H) * sizeof(float), FF, H,  TRIPI_BERT_DTYPE_F32 };
    bh->layer.w_down      = (TriPiBertMatrix){ bh->w_down, (size_t)(H * FF) * sizeof(float), H,  FF, TRIPI_BERT_DTYPE_F32 };
    bh->layer.ffn_norm_w  = bh->ffn_norm_w;
    bh->layer.ffn_norm_b  = bh->ffn_norm_b;

    TriPiBertWeights w;
    memset(&w, 0, sizeof(w));
    w.token_embd  = (TriPiBertMatrix){ bh->token_embd, (size_t)(V * H) * sizeof(float),    V,    H, TRIPI_BERT_DTYPE_F32 };
    w.pos_embd    = (TriPiBertMatrix){ bh->pos_embd,   (size_t)(MAXP * H) * sizeof(float), MAXP, H, TRIPI_BERT_DTYPE_F32 };
    w.type_embd   = (TriPiBertMatrix){ bh->type_embd,  (size_t)(2 * H) * sizeof(float),    2,    H, TRIPI_BERT_DTYPE_F32 };
    w.embd_norm_w = bh->embd_norm_w;
    w.embd_norm_b = bh->embd_norm_b;
    w.layers      = &bh->layer;

    char berr[128] = {0};
    TriPiBertEncoder *enc = tripi_bert_enc_create(&bcfg, &w, berr, sizeof(berr));
    if (!enc) {
        p4b_syn_bert_free(bh);
        return NULL;
    }
    *out_holder = bh;
    return enc;
}

typedef struct {
    E2eFactoryCtx     base;
    P4bSynBertHolder *embed_holder;
    P4bSynBertHolder *rerank_holder;
} P4bMultiRoleFactoryCtx;

static int p4b_multi_load_backend(const TriPiCatalogModelSpec *spec,
                                  void *dev_handle,
                                  TriPiModelRuntime *rt,
                                  uint64_t *out_actual_bytes,
                                  char *err_buf, size_t err_cap,
                                  void *user) {
    P4bMultiRoleFactoryCtx *mfc = (P4bMultiRoleFactoryCtx *)user;
    if (spec->role == TRIPI_MODEL_ROLE_EMBED) {
        P4bSynBertHolder *bh = NULL;
        TriPiBertEncoder *enc = p4b_create_syn_bert(SYN_VOCAB, &bh);
        if (!enc) { snprintf(err_buf, err_cap, "failed creating syn BERT embedder"); return -1; }
        mfc->embed_holder = bh;

        TriPiServerP4RtExt *ext = (TriPiServerP4RtExt *)calloc(1u, sizeof(TriPiServerP4RtExt));
        ext->magic = TRIPI_P4_RT_EXT_MAGIC;
        ext->kind  = TRIPI_P4_RT_EXT_EMBED;

        TriPiEmbedConfig ecfg;
        tripi_embed_config_init(&ecfg);
        ecfg.meta.arch_kind       = TRIPI_EMBED_ARCH_BERT;
        snprintf(ecfg.meta.arch_name, sizeof(ecfg.meta.arch_name), "bert");
        ecfg.meta.pooling         = TRIPI_EMBED_POOL_MEAN;
        ecfg.meta.hidden_dim      = 8;
        ecfg.meta.vocab_size      = SYN_VOCAB;
        ecfg.meta.context_length  = 64;
        ecfg.meta.cls_id          = 2;
        ecfg.meta.sep_id          = 3;
        ecfg.meta.pad_id          = 0;
        ecfg.meta.metadata_valid  = true;
        ecfg.default_dim          = 8;
        ecfg.max_tokens_per_input = 64;
        ecfg.probe_on_create      = true;

        TriPiEmbedBackendOps ops;
        memset(&ops, 0, sizeof(ops));
        ops.forward_hidden = tripi_bert_enc_forward_hidden_cb;

        TriPiGguf *gguf = tripi_gguf_open(mfc->base.gguf_path);
        TriPiTokenizer *tok = gguf ? tripi_tok_from_gguf(gguf) : NULL;
        tripi_gguf_close(gguf);
        rt->owned_tok = tok;
        rt->tok       = tok;

        rt->bert_enc  = enc;
        rt->embed_ctx = tripi_embed_provider_create(spec->id, tok, &ops, enc, &ecfg, err_buf, err_cap);
        if (!rt->embed_ctx) { free(ext); return -1; }
        TriPiEmbedOwnerConfig ocfg = { .max_queue_depth = 32u, .own_provider = false };
        rt->embed_owner = tripi_embed_owner_create(rt->embed_ctx, &ocfg, err_buf, err_cap);
        if (!rt->embed_owner) { free(ext); return -1; }

        TriPiEmbedBatchBackendOps bops;
        memset(&bops, 0, sizeof(bops));
        bops.forward_single_hidden = tripi_bert_enc_forward_hidden_cb;
        TriPiEmbedBatchConfig bcfg;
        tripi_embed_batch_config_init(&bcfg);
        bcfg.meta            = ecfg.meta;
        bcfg.default_dim     = 8;
        bcfg.exec_mode       = TRIPI_EMBED_BATCH_EXEC_AUTO;
        bcfg.max_batch_slots = 4u;
        ext->embed_batch_sched = tripi_embed_batch_scheduler_create(
            spec->id, tok, &bops, enc, &bcfg, err_buf, err_cap);
        if (!ext->embed_batch_sched) { free(ext); return -1; }

        rt->user_runtime              = ext;
        rt->embed_is_bidirectional    = true;
        rt->embed_dim                 = 8;
        rt->supports_embed_contextual = true;
        rt->skip_default_sched        = true;
        snprintf(rt->info.arch, sizeof(rt->info.arch), "bert");
        rt->info.H     = 8;
        rt->info.vocab = SYN_VOCAB;
        rt->info.tmax  = 64;
        if (out_actual_bytes) *out_actual_bytes = spec->resident_bytes;
        return 0;
    }
    if (spec->role == TRIPI_MODEL_ROLE_RERANK) {
        P4bSynBertHolder *bh = NULL;
        TriPiBertEncoder *enc = p4b_create_syn_bert(16, &bh);
        if (!enc) { snprintf(err_buf, err_cap, "failed creating syn BERT reranker"); return -1; }
        mfc->rerank_holder = bh;

        TriPiServerP4RtExt *ext = (TriPiServerP4RtExt *)calloc(1u, sizeof(TriPiServerP4RtExt));
        ext->magic = TRIPI_P4_RT_EXT_MAGIC;
        ext->kind  = TRIPI_P4_RT_EXT_RERANK;

        TriPiRerankBertCtx *bctx = (TriPiRerankBertCtx *)calloc(1u, sizeof(TriPiRerankBertCtx));
        bctx->encoder       = enc;
        bctx->vocab_opt     = bh->vocab;
        bctx->pooling       = TRIPI_BERT_POOL_CLS;
        bctx->head_weight   = bh->head_w;
        bctx->head_bias_opt = bh->head_b;
        bctx->hidden_dim    = 8;
        bctx->num_classes   = 1;
        ext->rerank_bert_ctx = bctx;

        TriPiRerankConfig rcfg;
        tripi_rerank_config_init(&rcfg);
        rcfg.role        = TRIPI_RERANK_ROLE_CROSS_ENCODER;
        rcfg.score_mode  = TRIPI_RERANK_SCORE_CLS_SIGMOID;
        rcfg.own_backend = false;

        rt->bert_enc     = enc;
        rt->reranker     = tripi_reranker_create(spec->id, tripi_rerank_bert_score_fn,
                                                 bctx, &rcfg, err_buf, err_cap);
        if (!rt->reranker) { free(bctx); free(ext); return -1; }
        rt->user_runtime       = ext;
        rt->supports_rerank    = true;
        rt->skip_default_sched = true;
        snprintf(rt->info.arch, sizeof(rt->info.arch), "bert-rerank");
        rt->info.H     = 8;
        rt->info.vocab = 16;
        rt->info.tmax  = 64;
        if (out_actual_bytes) *out_actual_bytes = spec->resident_bytes;
        return 0;
    }
    return e2e_load_backend(spec, dev_handle, rt, out_actual_bytes, err_buf, err_cap, &mfc->base);
}

static void p4b_multi_destroy_aux(const TriPiCatalogModelSpec *spec, TriPiModelRuntime *rt, void *user) {
    (void)spec;
    P4bMultiRoleFactoryCtx *mfc = (P4bMultiRoleFactoryCtx *)user;
    bool was_embed  = (rt && rt->role == TRIPI_MODEL_ROLE_EMBED);
    bool was_rerank = (rt && rt->role == TRIPI_MODEL_ROLE_RERANK);
    tripi_server_p4_factory_destroy_embed_rerank(rt);
    if (rt && rt->owned_tok && (was_embed || was_rerank)) {
        tripi_tok_free(rt->owned_tok);
        rt->owned_tok = NULL;
        rt->tok       = NULL;
    }
    if (was_embed && mfc->embed_holder) {
        p4b_syn_bert_free(mfc->embed_holder);
        mfc->embed_holder = NULL;
    }
    if (was_rerank && mfc->rerank_holder) {
        p4b_syn_bert_free(mfc->rerank_holder);
        mfc->rerank_holder = NULL;
    }
}

static void p4b_multi_destroy_engine(const TriPiCatalogModelSpec *spec, TriPiModelRuntime *rt, void *user) {
    P4bMultiRoleFactoryCtx *mfc = (P4bMultiRoleFactoryCtx *)user;
    if (spec && (spec->role == TRIPI_MODEL_ROLE_EMBED || spec->role == TRIPI_MODEL_ROLE_RERANK)) return;
    e2e_destroy_engine(spec, rt, &mfc->base);
}

static void run_p4b_embed_rerank_migrate_kv_suite(const char *workdir, const char *gguf_path) {
    printf("  [Suite H] 4.2 BERT/contextual embed, rerank, recall migrate + 4.6 KV-profile...\n");
    char auth_path[512], cat_path[512], recall_dir[512];
    snprintf(auth_path,  sizeof(auth_path),  "%s/suite_h_auth.json",   workdir);
    snprintf(cat_path,   sizeof(cat_path),   "%s/suite_h_models.json", workdir);
    snprintf(recall_dir, sizeof(recall_dir), "%s/suite_h_recall",      workdir);
    REQUIRE(p4b_write_scoped_auth_json(auth_path) == 0, "Suite H write auth");

    FILE *cfp = fopen(cat_path, "wb");
    REQUIRE(cfp != NULL, "Suite H open catalog");
    fprintf(cfp,
        "{\n"
        "  \"ram_budget_bytes\": 1073741824,\n"
        "  \"models\": [\n"
        "    {\"id\":\"syn-chat\",\"model_path\":\"%s\",\"role\":\"chat\",\"resident_bytes\":67108864,\"preload\":true,\"device_policy\":\"cpu\"},\n"
        "    {\"id\":\"syn-bert-embed\",\"model_path\":\"%s\",\"role\":\"embed\",\"resident_bytes\":33554432,\"preload\":true,\"device_policy\":\"cpu\"},\n"
        "    {\"id\":\"syn-rerank\",\"model_path\":\"%s\",\"role\":\"rerank\",\"resident_bytes\":33554432,\"preload\":true,\"device_policy\":\"cpu\"}\n"
        "  ]\n"
        "}\n",
        gguf_path, gguf_path, gguf_path);
    fclose(cfp);

    P4bMultiRoleFactoryCtx mfc;
    memset(&mfc, 0, sizeof(mfc));
    snprintf(mfc.base.gguf_path, sizeof(mfc.base.gguf_path), "%s", gguf_path);
    TriPiServerBackendFactory bf = {
        .load_backend   = p4b_multi_load_backend,
        .destroy_aux    = p4b_multi_destroy_aux,
        .destroy_engine = p4b_multi_destroy_engine,
        .user           = &mfc,
    };

    TriPiServerAppConfig cfg;
    tripi_server_app_config_default(&cfg);
    cfg.models_catalog_path     = cat_path;
    cfg.backend_factory         = &bf;
    cfg.auth_config_path        = auth_path;
    cfg.enable_admin            = true;
    cfg.recall_dir              = recall_dir;
    cfg.recall_mongrel_lib_path = "@self";
    cfg.recall_overwrite        = true;
    cfg.recall_embed_dim        = 8;

    TriPiServerApp *app = NULL;
    uint16_t port = 0u;
    char err[256] = {0};
    REQUIRE(tripi_server_app_init(&app, &cfg, err, sizeof(err)) == 0, "Suite H init: %s", err);
    REQUIRE(tripi_server_app_start_loopback(app, &port, err, sizeof(err)) == 0, "Suite H bind: %s", err);

    char hdr_a[256], hdr_adm[256];
    snprintf(hdr_a,   sizeof(hdr_a),   "Authorization: Bearer %s\r\n", k_p4b_key_a);
    snprintf(hdr_adm, sizeof(hdr_adm), "Authorization: Bearer %s\r\n", k_p4b_key_admin);

    HttpResp r;
    /* H1: Contextual/BERT embeddings across all 4 endpoints */
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/embeddings", hdr_a,
                           "{\"model\":\"syn-bert-embed\",\"input\":[\"tripi npu\",\"vulkan mali\"]}",
                           &r) == 0 && r.status == 200 && r.body && strstr(r.body, "\"embedding\"") != NULL,
          "H1 POST /v1/embeddings BERT contextual -> 200 (got %d body=%s)", r.status, r.body ? r.body : "");
    http_resp_free(&r);
    CHECK(e2e_http_request(port, false, NULL, "POST", "/embedding", hdr_a,
                           "{\"model\":\"syn-bert-embed\",\"input\":\"hello world\"}",
                           &r) == 0 && r.status == 200 && r.body && strstr(r.body, "\"embedding\"") != NULL,
          "H1 POST /embedding BERT contextual -> 200 (got %d)", r.status);
    http_resp_free(&r);
    CHECK(e2e_http_request(port, false, NULL, "POST", "/api/embed", hdr_a,
                           "{\"model\":\"syn-bert-embed\",\"input\":[\"tripi\",\"recall\"]}",
                           &r) == 0 && r.status == 200 && r.body && strstr(r.body, "\"embeddings\"") != NULL,
          "H1 POST /api/embed BERT contextual -> 200 (got %d body=%s)", r.status, r.body ? r.body : "");
    http_resp_free(&r);
    CHECK(e2e_http_request(port, false, NULL, "POST", "/api/embeddings", hdr_a,
                           "{\"model\":\"syn-bert-embed\",\"prompt\":\"tripi npu\"}",
                           &r) == 0 && r.status == 200 && r.body && strstr(r.body, "\"embedding\"") != NULL,
          "H1 POST /api/embeddings BERT contextual -> 200 (got %d body=%s)", r.status, r.body ? r.body : "");
    http_resp_free(&r);

    /* H2: Cross-encoder reranking (/v1/rerank & /rerank) + strict 400 embed-not-reranker check */
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/rerank", hdr_a,
                           "{\"model\":\"syn-rerank\",\"query\":\"tripi npu\","
                           "\"documents\":[\"tripi npu vulkan\",\"alpha beta\",\"mali recall\"],"
                           "\"return_documents\":true}",
                           &r) == 0 && r.status == 200 && r.body &&
          strstr(r.body, "\"relevance_score\"") != NULL && strstr(r.body, "\"results\"") != NULL,
          "H2 POST /v1/rerank -> 200 with scores (got %d body=%s)", r.status, r.body ? r.body : "");
    http_resp_free(&r);
    CHECK(e2e_http_request(port, false, NULL, "POST", "/rerank", hdr_a,
                           "{\"model\":\"syn-rerank\",\"query\":\"recall\",\"documents\":[\"scoped\",\"batch\"]}",
                           &r) == 0 && r.status == 200 && r.body && strstr(r.body, "\"relevance_score\"") != NULL,
          "H2 POST /rerank -> 200 (got %d)", r.status);
    http_resp_free(&r);
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/rerank", hdr_a,
                           "{\"model\":\"syn-bert-embed\",\"query\":\"q\",\"documents\":[\"d1\"]}",
                           &r) == 0 && r.status == 400,
          "H2 POST /v1/rerank rejects embed model with HTTP 400 (got %d body=%s)", r.status, r.body ? r.body : "");
    http_resp_free(&r);

    /* H3: /v1/admin/recall/migrate (scoped admin auth + inspect + migrate + rollback) */
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/ingest", hdr_a,
                           "{\"doc_id\":\"doc1.md\",\"text\":\"TriPi recall migration test content\","
                           "\"scope\":{\"mode\":\"tenant\",\"tenant_id\":\"tenant-a\"}}",
                           &r) == 0 && r.status == 200,
          "H3 seed recall chunk for migration (got %d body=%s)", r.status, r.body ? r.body : "");
    http_resp_free(&r);

    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/admin/recall/migrate", NULL,
                           "{\"action\":\"inspect\"}", &r) == 0 && r.status == 401,
          "H3 unauth /v1/admin/recall/migrate -> 401 (got %d)", r.status);
    http_resp_free(&r);
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/admin/recall/migrate", hdr_a,
                           "{\"action\":\"inspect\"}", &r) == 0 && r.status == 403,
          "H3 non-admin /v1/admin/recall/migrate -> 403 (got %d)", r.status);
    http_resp_free(&r);
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/admin/recall/migrate", hdr_adm,
                           "{\"action\":\"inspect\"}", &r) == 0 && r.status == 200 &&
          r.body && strstr(r.body, "\"store_kind\"") != NULL,
          "H3 admin inspect -> 200 (got %d body=%s)", r.status, r.body ? r.body : "");
    http_resp_free(&r);
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/admin/recall/migrate", hdr_adm,
                           "{\"action\":\"migrate\",\"provider\":\"bert_encoder\",\"pooling\":\"mean\","
                           "\"norm\":\"l2\",\"model_id\":\"syn-bert-embed\",\"vector_dim\":8,"
                           "\"docs\":["
                             "{\"doc_id\":\"doc1.md\",\"text\":\"TriPi recall migration repo doc\"},"
                             "{\"doc_id\":\"priv1.md\",\"text\":\"TriPi recall migration tenant doc\","
                              "\"scope\":{\"mode\":\"tenant\",\"tenant_id\":\"tenant-a\"}}"
                           "]}",
                           &r) == 0 && r.status == 200 && r.body && strstr(r.body, "\"new_generation\":1") != NULL,
          "H3 admin migrate gen 1 (real BERT encoder) -> 200 (got %d body=%s)", r.status, r.body ? r.body : "");
    http_resp_free(&r);
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/admin/recall/migrate", hdr_adm,
                           "{\"action\":\"migrate\",\"provider\":\"bert_encoder\",\"pooling\":\"mean\","
                           "\"norm\":\"l2\",\"model_id\":\"syn-bert-embed\",\"vector_dim\":8,"
                           "\"instruction\":\"v2\",\"read_from_active_gen\":true}",
                           &r) == 0 && r.status == 200 && r.body && strstr(r.body, "\"new_generation\":2") != NULL,
          "H3 admin migrate gen 2 -> 200 (got %d body=%s)", r.status, r.body ? r.body : "");
    http_resp_free(&r);
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/admin/recall/migrate", hdr_adm,
                           "{\"action\":\"rollback\"}", &r) == 0 && r.status == 200 &&
          r.body && strstr(r.body, "\"restored_generation\":1") != NULL,
          "H3 admin rollback -> 200 restored_generation=1 (got %d body=%s)", r.status, r.body ? r.body : "");
    http_resp_free(&r);

    /* H4: 4.6 KV-profile & batch_backends admin endpoint + /props */
    CHECK(e2e_http_request(port, false, NULL, "GET", "/v1/admin/kv-profile?codec=q8_0&tmax=2048",
                           hdr_a, NULL, &r) == 0 && r.status == 403,
          "H4 non-admin /v1/admin/kv-profile -> 403 (got %d)", r.status);
    http_resp_free(&r);
    CHECK(e2e_http_request(port, false, NULL, "GET", "/v1/admin/kv-profile?codec=q8_0&tmax=2048",
                           hdr_adm, NULL, &r) == 0 && r.status == 200 &&
          r.body && strstr(r.body, "\"codec\":\"q8_0\"") != NULL &&
          strstr(r.body, "\"slot_bytes\"") != NULL && strstr(r.body, "\"layout_digest\"") != NULL,
          "H4 admin /v1/admin/kv-profile -> 200 with exact profile (got %d body=%s)",
          r.status, r.body ? r.body : "");
    http_resp_free(&r);

    CHECK(tripi_server_app_shutdown(app) == 0, "Suite H graceful shutdown");
    printf("  [PASS] Suite H contextual/BERT embed, rerank, recall migrate + KV-profile\n");
}

/* ============================================================================
 * Suite I: 4.3 Guarded Remote Media Fetch (D6) + Bounded PDF (D7) Across All 4 APIs & Recall
 * ============================================================================ */

typedef struct {
    uint8_t     *png_bytes;
    size_t       png_len;
    _Atomic int  fetch_calls;
} P4bMediaMockCtx;

static int p4b_mock_resolve(const char *host, uint16_t port,
                            TriPiMediaResolvedAddr *out_addrs,
                            size_t max_addrs, size_t *out_count, void *ctx) {
    (void)port; (void)ctx;
    if (!host || !out_addrs || max_addrs < 1u || !out_count) return -1;
    if (strcmp(host, "allowed.example") == 0) {
        out_addrs[0].family = AF_INET;
        snprintf(out_addrs[0].ip_str, sizeof(out_addrs[0].ip_str), "93.184.216.34");
        *out_count = 1u;
        return 0;
    }
    if (strcmp(host, "ssrf.example") == 0) {
        out_addrs[0].family = AF_INET;
        snprintf(out_addrs[0].ip_str, sizeof(out_addrs[0].ip_str), "127.0.0.1");
        *out_count = 1u;
        return 0;
    }
    return -1;
}

static TriPiMediaFetchError p4b_mock_transport(const TriPiMediaHopRequest *hop_req,
                                               TriPiMediaHopResponse *out_resp,
                                               TriPiMediaBodySinkFn sink_fn,
                                               void *sink_ctx,
                                               char *err_buf, size_t err_cap,
                                               void *ctx) {
    (void)err_buf; (void)err_cap;
    P4bMediaMockCtx *mc = (P4bMediaMockCtx *)ctx;
    if (!hop_req || !out_resp || !sink_fn || !mc) return TRIPI_MFETCH_ERR_TRANSPORT;
    /* Verify pinned IP is the resolved public IP and scheme is https */
    if (strcmp(hop_req->parsed.scheme, "https") != 0 ||
        strcmp(hop_req->pinned_addr.ip_str, "93.184.216.34") != 0) {
        return TRIPI_MFETCH_ERR_SSRF_BLOCKED;
    }
    atomic_fetch_add(&mc->fetch_calls, 1);
    memset(out_resp, 0, sizeof(*out_resp));
    out_resp->http_status        = 200;
    out_resp->has_content_length = true;
    out_resp->content_length     = mc->png_len;
    snprintf(out_resp->content_type, sizeof(out_resp->content_type), "image/png");
    return sink_fn(mc->png_bytes, mc->png_len, sink_ctx);
}

static void run_p4b_media_pdf_suite(const char *workdir, const char *gguf_path) {
    printf("  [Suite I] 4.3 guarded remote media fetch (D6) + bounded PDF (D7)...\n");
    uint8_t rgb[4 * 4 * 3];
    memset(rgb, 0x7Fu, sizeof(rgb));
    P4bMediaMockCtx mc;
    memset(&mc, 0, sizeof(mc));
    REQUIRE(tripi_png_encode_mem(rgb, 4, 4, 3, &mc.png_bytes, &mc.png_len) == 0 && mc.png_bytes,
            "Suite I encode valid 4x4 PNG");

    uint8_t *pdf_bytes = NULL;
    size_t   pdf_len   = 0u;
    REQUIRE(p4b_build_minimal_pdf("TriPi PDF Secret Token 42", &pdf_bytes, &pdf_len) == 0,
            "Suite I build valid 1-page PDF");
    size_t pdf_b64_len = 0u;
    char *pdf_b64 = tripi_base64_encode(pdf_bytes, pdf_len, &pdf_b64_len);
    free(pdf_bytes);
    REQUIRE(pdf_b64 != NULL, "Suite I base64 PDF");

    char auth_path[512], recall_dir[512];
    snprintf(auth_path,  sizeof(auth_path),  "%s/suite_i_auth.json", workdir);
    snprintf(recall_dir, sizeof(recall_dir), "%s/suite_i_recall",    workdir);
    REQUIRE(p4b_write_scoped_auth_json(auth_path) == 0, "Suite I write auth");

    TriPiModelCatalog cat;
    REQUIRE(p4b_init_single_chat_catalog(gguf_path, "p4b-media-qwen", &cat) == 0, "Suite I catalog");
    E2eFactoryCtx fc;
    memset(&fc, 0, sizeof(fc));
    snprintf(fc.gguf_path, sizeof(fc.gguf_path), "%s", gguf_path);
    TriPiServerBackendFactory bf = {
        .load_backend   = e2e_load_backend,
        .destroy_aux    = e2e_destroy_aux,
        .destroy_engine = e2e_destroy_engine,
        .user           = &fc,
    };

    TriPiMediaFetchConfig mf_cfg;
    tripi_media_fetch_config_default(&mf_cfg);
    mf_cfg.enabled               = true;
    mf_cfg.allowed_origins[0]    = "https://allowed.example";
    mf_cfg.allowed_origins[1]    = "https://ssrf.example";
    mf_cfg.n_allowed_origins     = 2u;
    mf_cfg.hooks.resolve_fn      = p4b_mock_resolve;
    mf_cfg.hooks.transport_fn    = p4b_mock_transport;
    mf_cfg.hooks.ctx             = &mc;

    TriPiServerAppConfig cfg;
    tripi_server_app_config_default(&cfg);
    cfg.catalog                  = &cat;
    cfg.backend_factory          = &bf;
    cfg.auth_config_path         = auth_path;
    cfg.allow_remote_media       = true;
    cfg.media_fetch_cfg_override = &mf_cfg;
    cfg.enable_pdf               = true;
    cfg.pdf_cfg.enabled          = true;
    cfg.recall_dir               = recall_dir;
    cfg.recall_mongrel_lib_path  = "@self";
    cfg.recall_overwrite         = true;

    TriPiServerApp *app = NULL;
    uint16_t port = 0u;
    char err[256] = {0};
    REQUIRE(tripi_server_app_init(&app, &cfg, err, sizeof(err)) == 0, "Suite I init: %s", err);
    tripi_model_catalog_free(&cat);
    REQUIRE(tripi_server_app_start_loopback(app, &port, err, sizeof(err)) == 0, "Suite I bind: %s", err);

    char hdr_a[256];
    snprintf(hdr_a, sizeof(hdr_a), "Authorization: Bearer %s\r\n", k_p4b_key_a);
    HttpResp r;

    /* I1: SSRF / local path / unallowlisted origin fail-closed 403 */
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", hdr_a,
                           "{\"model\":\"p4b-media-qwen\",\"messages\":[{\"role\":\"user\",\"content\":["
                           "{\"type\":\"image_url\",\"image_url\":{\"url\":\"https://ssrf.example/p.png\"}}]}]}",
                           &r) == 0 && r.status == 403,
          "I1 SSRF loopback DNS resolution blocked 403 (got %d body=%s)", r.status, r.body ? r.body : "");
    http_resp_free(&r);
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", hdr_a,
                           "{\"model\":\"p4b-media-qwen\",\"messages\":[{\"role\":\"user\",\"content\":["
                           "{\"type\":\"image_url\",\"image_url\":{\"url\":\"file:///etc/passwd\"}}]}]}",
                           &r) == 0 && r.status == 403,
          "I1 local file:// path blocked 403 (got %d)", r.status);
    http_resp_free(&r);
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", hdr_a,
                           "{\"model\":\"p4b-media-qwen\",\"messages\":[{\"role\":\"user\",\"content\":["
                           "{\"type\":\"image_url\",\"image_url\":{\"url\":\"https://evil.example/x.png\"}}]}]}",
                           &r) == 0 && r.status == 403,
          "I1 unallowlisted origin blocked 403 (got %d)", r.status);
    http_resp_free(&r);
    CHECK(atomic_load(&mc.fetch_calls) == 0, "I1 zero outbound fetches on blocked SSRF/origin/file URLs");

    /* I2: Allowed HTTPS origin fetches PNG via pinned IP and rewrites to data URI */
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", hdr_a,
                           "{\"model\":\"p4b-media-qwen\",\"messages\":[{\"role\":\"user\",\"content\":["
                           "{\"type\":\"image_url\",\"image_url\":{\"url\":\"https://allowed.example/ok.png\"}}]}]}",
                           &r) == 0 && r.status == 200 && r.body && strstr(r.body, k_expected_reply) != NULL,
          "I2 allowed HTTPS PNG fetched via pinned IP & completed 200 (status=%d body=%s)",
          r.status, r.body ? r.body : "");
    http_resp_free(&r);
    CHECK(atomic_load(&mc.fetch_calls) == 1, "I2 mock pinned-IP transport invoked exactly once (got %d)",
          atomic_load(&mc.fetch_calls));

    /* I3: Bounded PDF extraction succeeds across ALL 4 inference endpoints! */
    char *body_buf = (char *)malloc(pdf_b64_len + 1024u);
    REQUIRE(body_buf != NULL, "Suite I alloc body_buf");

    snprintf(body_buf, pdf_b64_len + 1024u,
             "{\"model\":\"p4b-media-qwen\",\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":["
             "{\"type\":\"text\",\"text\":\"Summarize\"},"
             "{\"type\":\"file\",\"file\":{\"filename\":\"spec.pdf\",\"file_data\":\"data:application/pdf;base64,%s\"}}]}]}",
             pdf_b64);
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", hdr_a, body_buf, &r) == 0 &&
          r.status == 200 && r.body && strstr(r.body, k_expected_reply) != NULL,
          "I3 PDF on /v1/chat/completions -> 200 (got %d body=%s)", r.status, r.body ? r.body : "");
    http_resp_free(&r);

    snprintf(body_buf, pdf_b64_len + 1024u,
             "{\"model\":\"p4b-media-qwen\",\"max_output_tokens\":16,\"input\":[{\"role\":\"user\",\"content\":["
             "{\"type\":\"input_file\",\"filename\":\"spec.pdf\",\"file_data\":\"data:application/pdf;base64,%s\"}]}]}",
             pdf_b64);
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/responses", hdr_a, body_buf, &r) == 0 &&
          r.status == 200 && r.body && strstr(r.body, k_expected_reply) != NULL,
          "I3 PDF on /v1/responses -> 200 (got %d body=%s)", r.status, r.body ? r.body : "");
    http_resp_free(&r);

    char hdr_a_anth[320];
    snprintf(hdr_a_anth, sizeof(hdr_a_anth), "Authorization: Bearer %s\r\nanthropic-version: 2023-06-01\r\n", k_p4b_key_a);
    snprintf(body_buf, pdf_b64_len + 1024u,
             "{\"model\":\"p4b-media-qwen\",\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":["
             "{\"type\":\"document\",\"title\":\"Spec\",\"source\":{\"type\":\"base64\",\"media_type\":\"application/pdf\",\"data\":\"%s\"}}]}]}",
             pdf_b64);
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/messages", hdr_a_anth, body_buf, &r) == 0 &&
          r.status == 200 && r.body && strstr(r.body, k_expected_reply) != NULL,
          "I3 Anthropic document PDF on /v1/messages -> 200 (got %d body=%s)", r.status, r.body ? r.body : "");
    http_resp_free(&r);

    snprintf(body_buf, pdf_b64_len + 1024u,
             "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"inlineData\":{\"mimeType\":\"application/pdf\",\"data\":\"%s\"}}]}],"
             "\"generationConfig\":{\"maxOutputTokens\":16}}",
             pdf_b64);
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1beta/models/p4b-media-qwen:generateContent",
                           hdr_a, body_buf, &r) == 0 &&
          r.status == 200 && r.body && strstr(r.body, k_expected_reply) != NULL,
          "I3 PDF on /v1beta/models/* -> 200 (got %d body=%s)", r.status, r.body ? r.body : "");
    http_resp_free(&r);

    /* Corrupt PDF fail-closed 415 Unsupported Media Type */
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/messages", hdr_a_anth,
                           "{\"model\":\"p4b-media-qwen\",\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":["
                           "{\"type\":\"document\",\"source\":{\"type\":\"base64\",\"media_type\":\"application/pdf\",\"data\":\"bm90LWEtcGRm\"}}]}]}",
                           &r) == 0 && r.status == 415,
          "I3 corrupt PDF rejected 415 (got %d)", r.status);
    http_resp_free(&r);

    /* I3b (S7): >32 media/PDF parts rejected pre-fetch with HTTP 400 and ZERO remote fetches! */
    {
        int calls_before = atomic_load(&mc.fetch_calls);
        TriPiJsonBuf many;
        tripi_jb_init(&many, 4096u);
        tripi_jb_puts(&many, "{\"model\":\"p4b-media-qwen\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":[");
        for (int pi = 0; pi < 33; pi++) {
            if (pi > 0) tripi_jb_putc(&many, ',');
            tripi_jb_puts(&many, "{\"type\":\"image_url\",\"image_url\":{\"url\":\"https://allowed.example/p.png\"}}");
        }
        tripi_jb_puts(&many, "]}]}");
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", hdr_a,
                               many.buf, &r) == 0 && r.status == 400 &&
              atomic_load(&mc.fetch_calls) == calls_before,
              "I3b S7 33 image_url parts rejected 400 with zero remote fetches (got %d calls_delta=%d)",
              r.status, atomic_load(&mc.fetch_calls) - calls_before);
        http_resp_free(&r);
        tripi_jb_free(&many);
    }

    /* I4: Private conversation-scoped PDF ingest into R2 recall (repo scope denied 403!) */
    snprintf(body_buf, pdf_b64_len + 1024u,
             "{\"doc_id\":\"spec.pdf\",\"pdf_b64\":\"%s\",\"scope\":{\"mode\":\"repo\"}}", pdf_b64);
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/ingest", hdr_a, body_buf, &r) == 0 &&
          r.status == 403,
          "I4 PDF recall ingest requires conversation scope (repo rejected 403, got %d)", r.status);
    http_resp_free(&r);

    snprintf(body_buf, pdf_b64_len + 1024u,
             "{\"doc_id\":\"spec.pdf\",\"pdf_b64\":\"%s\","
             "\"scope\":{\"mode\":\"conversation\",\"tenant_id\":\"tenant-a\",\"conv_id\":\"pdf-conv-1\"}}",
             pdf_b64);
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/ingest", hdr_a, body_buf, &r) == 0 &&
          r.status == 200 && r.body && strstr(r.body, "\"chunks_ingested\":1") != NULL,
          "I4 conversation-scoped PDF ingest -> 200 (got %d body=%s)", r.status, r.body ? r.body : "");
    http_resp_free(&r);

    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/query", hdr_a,
                           "{\"query\":\"Secret Token 42\",\"top_k\":4,"
                           "\"scope\":{\"mode\":\"conversation\",\"tenant_id\":\"tenant-a\",\"conv_id\":\"pdf-conv-1\"}}",
                           &r) == 0 && r.status == 200 && r.body &&
          strstr(r.body, "TriPi PDF Secret Token 42") != NULL,
          "I4 conversation-scoped recall query finds ingested PDF text (body=%s)", r.body ? r.body : "");
    http_resp_free(&r);

    free(body_buf);
    free(pdf_b64);
    free(mc.png_bytes);
    CHECK(tripi_server_app_shutdown(app) == 0, "Suite I graceful shutdown");
    printf("  [PASS] Suite I guarded remote media fetch (D6) + bounded PDF (D7)\n");
}

/* ============================================================================
 * Suite J: 4.4 Opt-In Ollama Hub (/api/blobs/{digest} streaming + /api/{create,copy,delete,pull,push})
 * ============================================================================ */
static void run_p4b_ollama_hub_suite(const char *workdir, const char *gguf_path) {
    printf("  [Suite J] 4.4 opt-in Ollama Hub blobs & registry routes...\n");
    char auth_path[512], hub_dir[512];
    snprintf(auth_path, sizeof(auth_path), "%s/suite_j_auth.json", workdir);
    snprintf(hub_dir,   sizeof(hub_dir),   "%s/suite_j_hub",       workdir);
    REQUIRE(p4b_write_scoped_auth_json(auth_path) == 0, "Suite J write auth");

    TriPiModelCatalog cat;
    REQUIRE(p4b_init_single_chat_catalog(gguf_path, "p4b-hub-qwen", &cat) == 0, "Suite J catalog");
    E2eFactoryCtx fc;
    memset(&fc, 0, sizeof(fc));
    snprintf(fc.gguf_path, sizeof(fc.gguf_path), "%s", gguf_path);
    TriPiServerBackendFactory bf = {
        .load_backend   = e2e_load_backend,
        .destroy_aux    = e2e_destroy_aux,
        .destroy_engine = e2e_destroy_engine,
        .user           = &fc,
    };

    TriPiServerAppConfig cfg;
    tripi_server_app_config_default(&cfg);
    cfg.catalog           = &cat;
    cfg.backend_factory   = &bf;
    cfg.auth_config_path  = auth_path;
    cfg.enable_admin      = true;
    cfg.enable_ollama_hub = true;
    cfg.ollama_hub_dir    = hub_dir;

    TriPiServerApp *app = NULL;
    uint16_t port = 0u;
    char err[256] = {0};
    REQUIRE(tripi_server_app_init(&app, &cfg, err, sizeof(err)) == 0, "Suite J init: %s", err);
    tripi_model_catalog_free(&cat);
    REQUIRE(tripi_server_app_start_loopback(app, &port, err, sizeof(err)) == 0, "Suite J bind: %s", err);

    char hdr_a[256], hdr_adm[256];
    snprintf(hdr_a,   sizeof(hdr_a),   "Authorization: Bearer %s\r\n", k_p4b_key_a);
    snprintf(hdr_adm, sizeof(hdr_adm), "Authorization: Bearer %s\r\n", k_p4b_key_admin);

    const char *blob_data = "GGUF\x03\x00\x00\x00TriPi-Ollama-Hub-Synthetic-Blob-Payload-0123456789";
    size_t blob_len = strlen(blob_data);
    char hex[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(blob_data, blob_len, hex);
    char blob_path[256], wrong_path[256];
    snprintf(blob_path,  sizeof(blob_path),  "/api/blobs/sha256:%s", hex);
    snprintf(wrong_path, sizeof(wrong_path), "/api/blobs/sha256:0000000000000000000000000000000000000000000000000000000000000000");

    HttpResp r;
    /* Auth enforcement: 401 unauth, 403 non-admin */
    CHECK(e2e_http_request_raw(port, "PUT", blob_path, "application/octet-stream", NULL,
                               blob_data, blob_len, true, &r) == 0 && r.status == 401,
          "J1 unauth PUT /api/blobs/... -> 401 (got %d)", r.status);
    http_resp_free(&r);
    CHECK(e2e_http_request_raw(port, "PUT", blob_path, "application/octet-stream", hdr_a,
                               blob_data, blob_len, true, &r) == 0 && r.status == 403,
          "J1 non-admin PUT /api/blobs/... -> 403 (got %d)", r.status);
    http_resp_free(&r);

    /* HEAD before upload -> 404; PUT mismatch -> 400; PUT streaming chunked valid -> 201; HEAD -> 200 */
    CHECK(e2e_http_request_raw(port, "HEAD", blob_path, NULL, hdr_adm, NULL, 0u, false, &r) == 0 &&
          r.status == 404, "J2 HEAD missing blob -> 404 (got %d)", r.status);
    http_resp_free(&r);
    CHECK(e2e_http_request_raw(port, "PUT", wrong_path, "application/octet-stream", hdr_adm,
                               blob_data, blob_len, true, &r) == 0 && r.status == 400,
          "J2 PUT mismatched sha256 -> 400 (got %d body=%s)", r.status, r.body ? r.body : "");
    http_resp_free(&r);
    CHECK(e2e_http_request_raw(port, "PUT", blob_path, "application/octet-stream", hdr_adm,
                               blob_data, blob_len, true, &r) == 0 && r.status == 201,
          "J2 streaming chunked PUT /api/blobs/sha256:... -> 201 (got %d body=%s)", r.status, r.body ? r.body : "");
    http_resp_free(&r);
    CHECK(e2e_http_request_raw(port, "HEAD", blob_path, NULL, hdr_adm, NULL, 0u, false, &r) == 0 &&
          r.status == 200, "J2 HEAD uploaded blob -> 200 (got %d)", r.status);
    http_resp_free(&r);

    /* /api/create, /api/copy, /api/delete, /api/pull (503 remote off), /api/push (503 remote off) */
    char creq[512];
    snprintf(creq, sizeof(creq),
             "{\"model\":\"my-custom:latest\",\"files\":{\"model.gguf\":\"sha256:%s\"}}", hex);
    CHECK(e2e_http_request(port, false, NULL, "POST", "/api/create", hdr_adm, creq, &r) == 0 &&
          r.status == 200 && r.body && strstr(r.body, "\"status\":\"success\"") != NULL,
          "J3 POST /api/create -> 200 (got %d body=%s)", r.status, r.body ? r.body : "");
    http_resp_free(&r);
    CHECK(e2e_http_request(port, false, NULL, "POST", "/api/copy", hdr_adm,
                           "{\"source\":\"my-custom:latest\",\"destination\":\"my-copy:v1\"}", &r) == 0 &&
          r.status == 200, "J3 POST /api/copy -> 200 (got %d body=%s)", r.status, r.body ? r.body : "");
    http_resp_free(&r);
    CHECK(e2e_http_request(port, false, NULL, "DELETE", "/api/delete", hdr_adm,
                           "{\"model\":\"my-copy:v1\"}", &r) == 0 && r.status == 200,
          "J3 DELETE /api/delete -> 200 (got %d body=%s)", r.status, r.body ? r.body : "");
    http_resp_free(&r);
    CHECK(e2e_http_request(port, false, NULL, "POST", "/api/pull", hdr_adm,
                           "{\"model\":\"llama3:latest\"}", &r) == 0 && r.status == 503,
          "J3 POST /api/pull with remote OFF -> 503 (got %d)", r.status);
    http_resp_free(&r);
    CHECK(e2e_http_request(port, false, NULL, "POST", "/api/push", hdr_adm,
                           "{\"model\":\"my-custom:latest\",\"registry\":\"registry.example.com\"}", &r) == 0 &&
          r.status == 503, "J3 POST /api/push with remote OFF -> 503 (got %d)", r.status);
    http_resp_free(&r);

    CHECK(tripi_server_app_shutdown(app) == 0, "Suite J graceful shutdown");
    printf("  [PASS] Suite J opt-in Ollama Hub blobs & registry routes\n");
}

/* ============================================================================
 * Suite K: 4.5 R2 Scoped Recall Isolation (SCOPED + LEGACY_KEY + NONE) +
 *          40/60 Dual Episodic/Repo Readback + Live scripts/tripi_recall_mcp.py E2E
 * ============================================================================ */

static int p4b_run_live_mcp_check(const char *repo_root,
                                  uint16_t port,
                                  const char *scope_mode,
                                  const char *api_key_opt,
                                  const char *tenant_opt,
                                  const char *conv_opt,
                                  const char *doc_id,
                                  const char *secret_token,
                                  const char *forbidden_token_opt) {
    char py_cmd[4096];
    snprintf(py_cmd, sizeof(py_cmd),
        "python3 - '%s/scripts/tripi_recall_mcp.py' '%u' '%s' '%s' '%s' '%s' '%s' '%s' '%s' << 'PY'\n"
        "import json, subprocess, sys\n"
        "mcp, port, mode, key, ten, conv, doc_id, secret, forbid = sys.argv[1:10]\n"
        "cmd = [sys.executable, mcp, '--url', f'http://127.0.0.1:{port}', '--scope-mode', mode]\n"
        "if key:  cmd += ['--api-key', key]\n"
        "if ten:  cmd += ['--tenant-id', ten]\n"
        "if conv: cmd += ['--conv-id', conv]\n"
        "reqs = [\n"
        "  {'jsonrpc':'2.0','id':1,'method':'initialize','params':{'protocolVersion':'2024-11-05'}},\n"
        "  {'jsonrpc':'2.0','id':2,'method':'tools/call','params':{'name':'recall_ingest','arguments':{'doc_id':doc_id,'text':f'MCP live test {secret} payload'}}},\n"
        "  {'jsonrpc':'2.0','id':3,'method':'tools/call','params':{'name':'recall_search','arguments':{'query':secret,'top_k':4}}},\n"
        "  {'jsonrpc':'2.0','id':4,'method':'tools/call','params':{'name':'recall_compress','arguments':{'tool_name':'bash','text':'line1\\nline2\\n' + ('x'*2600)}}},\n"
        "]\n"
        "if forbid:\n"
        "  reqs.append({'jsonrpc':'2.0','id':5,'method':'tools/call','params':{'name':'recall_search','arguments':{'query':forbid,'top_k':4}}})\n"
        "p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)\n"
        "out, err = p.communicate('\\n'.join(json.dumps(r) for r in reqs) + '\\n', timeout=20)\n"
        "if p.returncode != 0:\n"
        "  sys.stderr.write(f'mcp rc={p.returncode} err={err}\\n'); sys.exit(1)\n"
        "resps = {json.loads(l)['id']: json.loads(l) for l in out.splitlines() if l.strip()}\n"
        "assert not resps[2]['result'].get('isError'), f'ingest err: {resps[2]}'\n"
        "assert not resps[3]['result'].get('isError'), f'search err: {resps[3]}'\n"
        "s3 = resps[3]['result']['content'][0]['text']\n"
        "assert secret in s3, f'missing secret {secret} in {s3}'\n"
        "assert not resps[4]['result'].get('isError'), f'compress err: {resps[4]}'\n"
        "c4 = json.loads(resps[4]['result']['content'][0]['text'])\n"
        "arc_id = c4.get('archive_id', '')\n"
        "assert arc_id.startswith('arc_'), f'bad archive_id: {c4}'\n"
        "if forbid:\n"
        "  s5 = resps[5]['result']['content'][0]['text']\n"
        "  assert forbid not in s5, f'CROSS-TENANT LEAK {forbid} in {s5}'\n"
        "PY\n",
        (repo_root && repo_root[0]) ? repo_root : ".",
        (unsigned)port,
        scope_mode,
        api_key_opt ? api_key_opt : "",
        tenant_opt  ? tenant_opt  : "",
        conv_opt    ? conv_opt    : "",
        doc_id,
        secret_token,
        forbidden_token_opt ? forbidden_token_opt : "");
    int rc = system(py_cmd);
    return (rc == 0) ? 0 : -1;
}

static void run_p4b_scoped_recall_episodic_mcp_suite(const char *workdir, const char *gguf_path) {
    printf("  [Suite K] 4.5 R2 scoped recall isolation (3 auth modes) + 40/60 episodic + live MCP E2E...\n");
    const char *repo_root = getenv("TRIPI_E2E_REPO_ROOT");

    /* --- Part K1: SCOPED auth mode + --episodic-archive ON + live MCP (tenant & conversation) --- */
    {
        char auth_path[512], recall_dir[512], k1_index_dir[512];
        snprintf(auth_path,    sizeof(auth_path),    "%s/suite_k1_auth.json", workdir);
        snprintf(recall_dir,   sizeof(recall_dir),   "%s/suite_k1_recall",    workdir);
        snprintf(k1_index_dir, sizeof(k1_index_dir), "%s/suite_k1_repo_src",  workdir);
        (void)mkdir(k1_index_dir, 0700);
        REQUIRE(p4b_write_scoped_auth_json(auth_path) == 0, "Suite K1 write auth");

        TriPiModelCatalog cat;
        REQUIRE(p4b_init_single_chat_catalog(gguf_path, "p4b-recall-qwen", &cat) == 0, "Suite K1 catalog");
        E2eFactoryCtx fc;
        memset(&fc, 0, sizeof(fc));
        snprintf(fc.gguf_path, sizeof(fc.gguf_path), "%s", gguf_path);
        TriPiServerBackendFactory bf = {
            .load_backend   = e2e_load_backend,
            .destroy_aux    = e2e_destroy_aux,
            .destroy_engine = e2e_destroy_engine,
            .user           = &fc,
        };

        TriPiServerAppConfig cfg;
        tripi_server_app_config_default(&cfg);
        cfg.catalog                 = &cat;
        cfg.backend_factory         = &bf;
        cfg.auth_config_path        = auth_path;
        cfg.enable_admin            = true;
        cfg.recall_dir              = recall_dir;
        cfg.recall_index_dir        = k1_index_dir;
        cfg.recall_mongrel_lib_path = "@self";
        cfg.recall_overwrite        = true;
        cfg.recall_auto             = true;
        cfg.episodic_cfg.enabled    = true;

        TriPiServerApp *app = NULL;
        uint16_t port = 0u;
        char err[256] = {0};
        REQUIRE(tripi_server_app_init(&app, &cfg, err, sizeof(err)) == 0, "Suite K1 init: %s", err);
        tripi_model_catalog_free(&cat);
        REQUIRE(tripi_server_app_start_loopback(app, &port, err, sizeof(err)) == 0, "Suite K1 bind: %s", err);

        char hdr_a[256], hdr_b[256];
        snprintf(hdr_a, sizeof(hdr_a), "Authorization: Bearer %s\r\n", k_p4b_key_a);
        snprintf(hdr_b, sizeof(hdr_b), "Authorization: Bearer %s\r\n", k_p4b_key_b);
        HttpResp r;

        /* Forged ep:: rejected 403 */
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/ingest", hdr_a,
                               "{\"doc_id\":\"ep::forged_doc\",\"text\":\"bad\","
                               "\"scope\":{\"mode\":\"conversation\",\"tenant_id\":\"tenant-a\",\"conv_id\":\"c1\"}}",
                               &r) == 0 && r.status == 403,
              "K1 forged ep:: doc_id rejected 403 (got %d)", r.status);
        http_resp_free(&r);

        /* Ingest private docs for tenant-a/c1, tenant-a/c2, tenant-b/c1 */
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/ingest", hdr_a,
                               "{\"doc_id\":\"notes.md\",\"text\":\"ALPHA_CONV1_UNIQUE_KEY_991\","
                               "\"scope\":{\"mode\":\"conversation\",\"tenant_id\":\"tenant-a\",\"conv_id\":\"c1\"}}",
                               &r) == 0 && r.status == 200, "K1 ingest tenant-a/c1 -> 200");
        http_resp_free(&r);
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/ingest", hdr_a,
                               "{\"doc_id\":\"notes.md\",\"text\":\"ALPHA_CONV2_UNIQUE_KEY_992\","
                               "\"scope\":{\"mode\":\"conversation\",\"tenant_id\":\"tenant-a\",\"conv_id\":\"c2\"}}",
                               &r) == 0 && r.status == 200, "K1 ingest tenant-a/c2 -> 200");
        http_resp_free(&r);
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/ingest", hdr_b,
                               "{\"doc_id\":\"notes.md\",\"text\":\"BETA_CONV1_UNIQUE_KEY_993\","
                               "\"scope\":{\"mode\":\"conversation\",\"tenant_id\":\"tenant-b\",\"conv_id\":\"c1\"}}",
                               &r) == 0 && r.status == 200, "K1 ingest tenant-b/c1 -> 200");
        http_resp_free(&r);

        /* Verify strict isolation + is_private/scope_key fields + distill 40/60 dual budget */
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/query", hdr_a,
                               "{\"query\":\"ALPHA_CONV1_UNIQUE_KEY_991\",\"top_k\":4,\"distill\":true,"
                               "\"scope\":{\"mode\":\"conversation\",\"tenant_id\":\"tenant-a\",\"conv_id\":\"c1\"}}",
                               &r) == 0 && r.status == 200 && r.body &&
              strstr(r.body, "ALPHA_CONV1_UNIQUE_KEY_991") != NULL &&
              strstr(r.body, "\"is_private\":true") != NULL &&
              strstr(r.body, "\"scope_key\":\"") != NULL &&
              strstr(r.body, "\"episodic_budget_toks\"") != NULL &&
              strstr(r.body, "BETA_CONV1_UNIQUE_KEY_993") == NULL,
              "K1 tenant-a/c1 sees own private doc with 40/60 budget metadata (body=%s)", r.body ? r.body : "");
        http_resp_free(&r);

        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/query", hdr_a,
                               "{\"query\":\"ALPHA_CONV2_UNIQUE_KEY_992\",\"top_k\":4,"
                               "\"scope\":{\"mode\":\"conversation\",\"tenant_id\":\"tenant-a\",\"conv_id\":\"c1\"}}",
                               &r) == 0 && r.status == 200 && r.body &&
              strstr(r.body, "ALPHA_CONV2_UNIQUE_KEY_992") == NULL,
              "K1 conv c1 cannot see conv c2 doc");
        http_resp_free(&r);

        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/query", hdr_b,
                               "{\"query\":\"ALPHA_CONV1_UNIQUE_KEY_991\",\"top_k\":4,"
                               "\"scope\":{\"mode\":\"conversation\",\"tenant_id\":\"tenant-b\",\"conv_id\":\"c1\"}}",
                               &r) == 0 && r.status == 200 && r.body &&
              strstr(r.body, "ALPHA_CONV1_UNIQUE_KEY_991") == NULL,
              "K1 tenant-b cannot see tenant-a doc");
        http_resp_free(&r);

        /* Cross-tenant /v1/recall/compress -> /v1/recall/range isolation */
        char arc_id[128] = {0};
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/compress", hdr_a,
                               "{\"tool_name\":\"bash\",\"text\":\"SECRET_ARCHIVE_LINE_A\\nLINE_2\\nLINE_3\","
                               "\"scope\":{\"mode\":\"tenant\",\"tenant_id\":\"tenant-a\"}}",
                               &r) == 0 && r.status == 200, "K1 tenant-a compress -> 200");
        if (r.body) {
            TriPiJson *jc = tripi_json_parse(r.body, r.body_len);
            snprintf(arc_id, sizeof(arc_id), "%s", jc ? tripi_json_get_str(jc, "archive_id", "") : "");
            tripi_json_free(jc);
        }
        http_resp_free(&r);
        REQUIRE(arc_id[0] != '\0', "K1 captured archive_id");

        char range_req[512];
        snprintf(range_req, sizeof(range_req),
                 "{\"archive_id\":\"%s\",\"start_line\":1,\"end_line\":3,"
                 "\"scope\":{\"mode\":\"tenant\",\"tenant_id\":\"tenant-b\"}}", arc_id);
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/range", hdr_b, range_req, &r) == 0 &&
              r.status == 404, "K1 tenant-b range read of tenant-a archive denied 404 (got %d)", r.status);
        http_resp_free(&r);

        /* Non-admin /v1/recall/reindex denied 403 */
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/reindex", hdr_a, "{}", &r) == 0 &&
              r.status == 403, "K1 non-admin /v1/recall/reindex -> 403 (got %d)", r.status);
        http_resp_free(&r);

        /* Stage-0 typed pointer stubs (s/r/t/e/x) + strict 400 validation + selective
         * ephemeral vs persistent invalidation on admin /v1/recall/reindex */
        {
            char hdr_adm[256], repo_src_dir[512], repo_file[600];
            snprintf(hdr_adm, sizeof(hdr_adm), "Authorization: Bearer %s\r\n", k_p4b_key_admin);
            snprintf(repo_src_dir, sizeof(repo_src_dir), "%s/suite_k1_repo_src", workdir);
            (void)mkdir(repo_src_dir, 0700);
            snprintf(repo_file, sizeof(repo_file), "%s/mod.c", repo_src_dir);
            FILE *rfp = fopen(repo_file, "wb");
            REQUIRE(rfp != NULL, "K1 write temp repo file");
            fputs("int tripi_stage0_repo_sentinel = 42;\n", rfp);
            fclose(rfp);

            /* Strict 400 on malformed Stage-0 parameters */
            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/compress", hdr_a,
                                   "{\"tool_name\":\"read_file\",\"text\":\"abc\",\"mode\":\"invalid_mode\","
                                   "\"scope\":{\"mode\":\"tenant\",\"tenant_id\":\"tenant-a\"}}", &r) == 0 &&
                  r.status == 400, "K1 invalid mode -> 400 (got %d)", r.status);
            http_resp_free(&r);
            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/compress", hdr_a,
                                   "{\"tool_name\":\"read_file\",\"text\":\"abc\",\"obs_type\":\"z\","
                                   "\"scope\":{\"mode\":\"tenant\",\"tenant_id\":\"tenant-a\"}}", &r) == 0 &&
                  r.status == 400, "K1 invalid obs_type -> 400 (got %d)", r.status);
            http_resp_free(&r);
            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/compress", hdr_a,
                                   "{\"tool_name\":\"read_file\",\"text\":\"abc\",\"invalidation_class\":\"bogus\","
                                   "\"scope\":{\"mode\":\"tenant\",\"tenant_id\":\"tenant-a\"}}", &r) == 0 &&
                  r.status == 400, "K1 invalid invalidation_class -> 400 (got %d)", r.status);
            http_resp_free(&r);
            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/compress", hdr_a,
                                   "{\"tool_name\":\"read_file\",\"text\":\"abc\",\"force_stub\":\"yes\","
                                   "\"scope\":{\"mode\":\"tenant\",\"tenant_id\":\"tenant-a\"}}", &r) == 0 &&
                  r.status == 400, "K1 non-bool force_stub -> 400 (got %d)", r.status);
            http_resp_free(&r);
            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/compress", hdr_a,
                                   "{\"tool_name\":\"read_file\",\"text\":\"abc\",\"source_path\":\"src/a]b.c\","
                                   "\"scope\":{\"mode\":\"tenant\",\"tenant_id\":\"tenant-a\"}}", &r) == 0 &&
                  r.status == 400, "K1 invalid source_path -> 400 (got %d)", r.status);
            http_resp_free(&r);

            /* Compress persistent 'r' (src/mod.c), persistent 'e' (docs/notes.md), ephemeral 't' (pytest) */
            char id_r[128] = {0}, id_e[128] = {0}, id_t[128] = {0};
            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/compress", hdr_a,
                                   "{\"tool_name\":\"read_file\",\"mode\":\"stage0_stub\",\"obs_type\":\"r\","
                                   "\"force_stub\":true,\"source_path\":\"src/mod.c\","
                                   "\"text\":\"LINE_R1\\nLINE_R2\\n\","
                                   "\"scope\":{\"mode\":\"tenant\",\"tenant_id\":\"tenant-a\"}}", &r) == 0 &&
                  r.status == 200 && r.body != NULL,
                  "K1 Stage-0 persistent 'r' compress -> 200 (got %d body=%s)", r.status, r.body ? r.body : "");
            if (r.body) {
                TriPiJson *jr = tripi_json_parse_ex(r.body, r.body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
                const char *id = jr ? tripi_json_get_str(jr, "archive_id", NULL) : NULL;
                const char *ct = jr ? tripi_json_get_str(jr, "compressed_text", NULL) : NULL;
                if (id) snprintf(id_r, sizeof(id_r), "%s", id);
                CHECK(jr != NULL &&
                      strcmp(tripi_json_get_str(jr, "mode", ""), "stage0_stub") == 0 &&
                      strcmp(tripi_json_get_str(jr, "obs_type", ""), "r") == 0 &&
                      strcmp(tripi_json_get_str(jr, "invalidation_class", ""), "persistent_workspace") == 0 &&
                      strcmp(tripi_json_get_str(jr, "source_path", ""), "src/mod.c") == 0 &&
                      tripi_json_get_bool(jr, "was_compressed", false) == true &&
                      ct != NULL && strncmp(ct, "[obs:r id=arc_", 14u) == 0 &&
                      strstr(ct, "class=persistent tool=read_file path=src/mod.c | /v1/recall/range]") != NULL,
                      "K1 Stage-0 'r' metadata & typed pointer stub exact (body=%s)", r.body);
                tripi_json_free(jr);
            }
            http_resp_free(&r);
            REQUIRE(id_r[0] != '\0', "K1 captured id_r");

            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/compress", hdr_a,
                                   "{\"tool_name\":\"edit_file\",\"mode\":\"stage0_stub\",\"obs_type\":\"e\","
                                   "\"force_stub\":true,\"source_path\":\"docs/notes.md\","
                                   "\"text\":\"LINE_E1\\n\","
                                   "\"scope\":{\"mode\":\"tenant\",\"tenant_id\":\"tenant-a\"}}", &r) == 0 &&
                  r.status == 200 && r.body != NULL,
                  "K1 Stage-0 persistent 'e' compress -> 200");
            if (r.body) {
                TriPiJson *je = tripi_json_parse_ex(r.body, r.body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
                const char *id = je ? tripi_json_get_str(je, "archive_id", NULL) : NULL;
                if (id) snprintf(id_e, sizeof(id_e), "%s", id);
                tripi_json_free(je);
            }
            http_resp_free(&r);
            REQUIRE(id_e[0] != '\0', "K1 captured id_e");

            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/compress", hdr_a,
                                   "{\"tool_name\":\"pytest\",\"mode\":\"stage0_stub\",\"obs_type\":\"t\","
                                   "\"force_stub\":true,\"text\":\"TEST_PASS_1\\nTEST_PASS_2\\n\","
                                   "\"scope\":{\"mode\":\"tenant\",\"tenant_id\":\"tenant-a\"}}", &r) == 0 &&
                  r.status == 200 && r.body != NULL,
                  "K1 Stage-0 ephemeral 't' compress -> 200");
            if (r.body) {
                TriPiJson *jt = tripi_json_parse_ex(r.body, r.body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
                const char *id = jt ? tripi_json_get_str(jt, "archive_id", NULL) : NULL;
                const char *ct = jt ? tripi_json_get_str(jt, "compressed_text", NULL) : NULL;
                if (id) snprintf(id_t, sizeof(id_t), "%s", id);
                CHECK(jt != NULL &&
                      strcmp(tripi_json_get_str(jt, "obs_type", ""), "t") == 0 &&
                      strcmp(tripi_json_get_str(jt, "invalidation_class", ""), "ephemeral_snapshot") == 0 &&
                      ct != NULL && strncmp(ct, "[obs:t id=arc_", 14u) == 0 &&
                      strstr(ct, "class=ephemeral tool=pytest | /v1/recall/range]") != NULL,
                      "K1 Stage-0 't' ephemeral stub exact (body=%s)", r.body);
                tripi_json_free(jt);
            }
            http_resp_free(&r);
            REQUIRE(id_t[0] != '\0', "K1 captured id_t");

            /* Range readback recovers exact bytes + additive metadata before reindex */
            char rr_buf[512];
            snprintf(rr_buf, sizeof(rr_buf),
                     "{\"archive_id\":\"%s\",\"start_line\":1,\"end_line\":2,"
                     "\"scope\":{\"mode\":\"tenant\",\"tenant_id\":\"tenant-a\"}}", id_r);
            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/range", hdr_a, rr_buf, &r) == 0 &&
                  r.status == 200 && r.body != NULL &&
                  strstr(r.body, "LINE_R1\\nLINE_R2\\n") != NULL &&
                  strstr(r.body, "\"obs_type\":\"r\"") != NULL &&
                  strstr(r.body, "\"invalidation_class\":\"persistent_workspace\"") != NULL &&
                  strstr(r.body, "\"source_path\":\"src/mod.c\"") != NULL,
                  "K1 Stage-0 range readback before reindex (body=%s)", r.body ? r.body : "");
            http_resp_free(&r);

            /* R4 + episodic search-cache check: /v1/recall/query finds ingested persistent 'r' BEFORE reindex */
            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/query", hdr_a,
                                   "{\"query\":\"LINE_R1\",\"top_k\":4,"
                                   "\"scope\":{\"mode\":\"tenant\",\"tenant_id\":\"tenant-a\",\"allow_repo\":false}}",
                                   &r) == 0 &&
                  r.status == 200 && r.body != NULL && strstr(r.body, "LINE_R1") != NULL,
                  "K1 R4 /v1/recall/query finds ingested persistent read_file BEFORE reindex (got %d body=%s)",
                  r.status, r.body ? r.body : "");
            http_resp_free(&r);

            /* Admin /v1/recall/reindex S1 path confinement checks: /etc, ../ traversal, symlink escape -> 403 */
            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/reindex", hdr_adm,
                                   "{\"path\":\"/etc\"}", &r) == 0 &&
                  r.status == 403, "K1 S1 admin reindex absolute outside path -> 403 (got %d)", r.status);
            http_resp_free(&r);
            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/reindex", hdr_adm,
                                   "{\"path\":\"../suite_k1_recall\"}", &r) == 0 &&
                  r.status == 403, "K1 S1 admin reindex dotdot traversal -> 403 (got %d)", r.status);
            http_resp_free(&r);
            {
                char esc_link[640];
                snprintf(esc_link, sizeof(esc_link), "%s/escape_link", repo_src_dir);
                (void)unlink(esc_link);
                if (symlink("/tmp", esc_link) == 0) {
                    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/reindex", hdr_adm,
                                           "{\"path\":\"escape_link\"}", &r) == 0 &&
                          r.status == 403, "K1 S1 admin reindex symlink escape -> 403 (got %d)", r.status);
                    http_resp_free(&r);
                    (void)unlink(esc_link);
                }
            }

            /* Admin /v1/recall/reindex with invalid invalidate_path_prefix -> 400 */
            char reidx_buf[1024];
            snprintf(reidx_buf, sizeof(reidx_buf),
                     "{\"path\":\"%s\",\"invalidate_path_prefix\":\"bad prefix\"}", repo_src_dir);
            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/reindex", hdr_adm, reidx_buf, &r) == 0 &&
                  r.status == 400, "K1 admin reindex invalid invalidate_path_prefix -> 400 (got %d)", r.status);
            http_resp_free(&r);

            /* Prefix-scoped admin reindex ("src"): invalidates id_r ONLY, preserves id_e & id_t */
            snprintf(reidx_buf, sizeof(reidx_buf),
                     "{\"path\":\"%s\",\"invalidate_path_prefix\":\"src\"}", repo_src_dir);
            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/reindex", hdr_adm, reidx_buf, &r) == 0 &&
                  r.status == 200 && r.body != NULL,
                  "K1 admin prefix reindex -> 200 (got %d body=%s)", r.status, r.body ? r.body : "");
            if (r.body) {
                TriPiJson *jrx = tripi_json_parse_ex(r.body, r.body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
                CHECK(jrx != NULL &&
                      tripi_json_get_i64(jrx, "invalidated_persistent_tool_entries", -1) == 1 &&
                      tripi_json_get_i64(jrx, "archive_repo_gen", 0) == 1,
                      "K1 prefix reindex reports invalidated=1 repo_gen=1 (body=%s)", r.body);
                tripi_json_free(jrx);
            }
            http_resp_free(&r);

            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/range", hdr_a, rr_buf, &r) == 0 &&
                  r.status == 404, "K1 id_r ('r' src/mod.c) invalidated -> 404 (got %d)", r.status);
            http_resp_free(&r);

            /* R4: /v1/recall/query MUST NO LONGER return stale invalidated persistent 'r' (MongrelDB + episodic cache) */
            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/query", hdr_a,
                                   "{\"query\":\"LINE_R1\",\"top_k\":4,"
                                   "\"scope\":{\"mode\":\"tenant\",\"tenant_id\":\"tenant-a\",\"allow_repo\":false}}",
                                   &r) == 0 &&
                  r.status == 200 && r.body != NULL &&
                  strstr(r.body, "\"count\":0") != NULL &&
                  strstr(r.body, "LINE_R1") == NULL,
                  "K1 R4 /v1/recall/query no longer returns invalidated persistent 'r' (got %d body=%s)",
                  r.status, r.body ? r.body : "");
            http_resp_free(&r);

            snprintf(rr_buf, sizeof(rr_buf),
                     "{\"archive_id\":\"%s\",\"start_line\":1,\"end_line\":1,"
                     "\"scope\":{\"mode\":\"tenant\",\"tenant_id\":\"tenant-a\"}}", id_e);
            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/range", hdr_a, rr_buf, &r) == 0 &&
                  r.status == 200, "K1 id_e ('e' docs/notes.md) survived prefix 'src' -> 200 (got %d)", r.status);
            http_resp_free(&r);

            /* Full admin reindex (no prefix): invalidates id_e, strictly preserves ephemeral id_t! */
            snprintf(reidx_buf, sizeof(reidx_buf), "{\"path\":\"%s\"}", repo_src_dir);
            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/reindex", hdr_adm, reidx_buf, &r) == 0 &&
                  r.status == 200 && r.body != NULL,
                  "K1 admin full reindex -> 200 (got %d body=%s)", r.status, r.body ? r.body : "");
            if (r.body) {
                TriPiJson *jrx = tripi_json_parse_ex(r.body, r.body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
                CHECK(jrx != NULL &&
                      tripi_json_get_i64(jrx, "invalidated_persistent_tool_entries", -1) == 1 &&
                      tripi_json_get_i64(jrx, "archive_repo_gen", 0) == 2,
                      "K1 full reindex reports invalidated=1 repo_gen=2 (body=%s)", r.body);
                tripi_json_free(jrx);
            }
            http_resp_free(&r);

            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/range", hdr_a, rr_buf, &r) == 0 &&
                  r.status == 404, "K1 id_e invalidated by full reindex -> 404 (got %d)", r.status);
            http_resp_free(&r);

            snprintf(rr_buf, sizeof(rr_buf),
                     "{\"archive_id\":\"%s\",\"start_line\":1,\"end_line\":2,"
                     "\"scope\":{\"mode\":\"tenant\",\"tenant_id\":\"tenant-a\"}}", id_t);
            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/range", hdr_a, rr_buf, &r) == 0 &&
                  r.status == 200 && r.body != NULL &&
                  strstr(r.body, "TEST_PASS_1\\nTEST_PASS_2\\n") != NULL &&
                  strstr(r.body, "\"invalidation_class\":\"ephemeral_snapshot\"") != NULL,
                  "K1 ephemeral 't' SURVIVED full reindex with exact bytes -> 200 (got %d body=%s)",
                  r.status, r.body ? r.body : "");
            http_resp_free(&r);

            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/query", hdr_a,
                                   "{\"query\":\"TEST_PASS_1\",\"top_k\":4,"
                                   "\"scope\":{\"mode\":\"tenant\",\"tenant_id\":\"tenant-a\",\"allow_repo\":false}}",
                                   &r) == 0 &&
                  r.status == 200 && r.body != NULL && strstr(r.body, "TEST_PASS_1") != NULL,
                  "K1 R4 ephemeral 't' STILL queryable in MongrelDB after full reindex (got %d body=%s)",
                  r.status, r.body ? r.body : "");
            http_resp_free(&r);

            /* S1 (#300): subpath reindex with explicit prune=true -> 400; subpath without prune preserves root manifest */
            {
                char sub_dir[640];
                snprintf(sub_dir, sizeof(sub_dir), "%s/sub_only", repo_src_dir);
                (void)mkdir(sub_dir, 0700);
                CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/reindex", hdr_adm,
                                       "{\"path\":\"sub_only\",\"prune\":true}", &r) == 0 &&
                      r.status == 400, "K1 S1 subpath reindex prune=true -> 400 (got %d)", r.status);
                http_resp_free(&r);
                CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/reindex", hdr_adm,
                                       "{\"path\":\"sub_only\"}", &r) == 0 &&
                      r.status == 200 && r.body && strstr(r.body, "\"files_deleted\":0") != NULL,
                      "K1 S1 subpath reindex omits prune -> 200 without wiping root (got %d body=%s)",
                      r.status, r.body ? r.body : "");
                http_resp_free(&r);
            }
        }

        /* Chat completion with use_recall=true exercises 40/60 dual episodic/repo readback */
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", hdr_a,
                               "{\"model\":\"p4b-recall-qwen\",\"conversation_id\":\"c1\","
                               "\"use_recall\":true,\"include_tripi_stats\":true,\"max_tokens\":16,"
                               "\"messages\":[{\"role\":\"user\",\"content\":\"Find ALPHA_CONV1_UNIQUE_KEY_991\"}]}",
                               &r) == 0 && r.status == 200 && r.body && strstr(r.body, k_expected_reply) != NULL,
              "K1 chat with scoped 40/60 dual recall -> 200 (got %d body=%s)", r.status, r.body ? r.body : "");
        http_resp_free(&r);

        /* LIVE scripts/tripi_recall_mcp.py E2E against running loopback server in tenant & conversation modes! */
        CHECK(p4b_run_live_mcp_check(repo_root, port, "tenant", k_p4b_key_a, "tenant-a", NULL,
                                     "mcp_ten_a.md", "MCP_TENANT_A_SECRET_771", "BETA_CONV1_UNIQUE_KEY_993") == 0,
              "K1 LIVE tripi_recall_mcp.py E2E (SCOPED tenant mode + zero cross-tenant leak)");
        CHECK(p4b_run_live_mcp_check(repo_root, port, "conversation", k_p4b_key_a, "tenant-a", "mcp-conv-77",
                                     "mcp_conv_a.md", "MCP_CONV_A_SECRET_772", "BETA_CONV1_UNIQUE_KEY_993") == 0,
              "K1 LIVE tripi_recall_mcp.py E2E (SCOPED conversation mode + zero cross-tenant leak)");
        CHECK(p4b_run_live_mcp_check(repo_root, port, "tenant", k_p4b_key_b, "tenant-b", NULL,
                                     "mcp_ten_b.md", "MCP_TENANT_B_SECRET_773", "MCP_TENANT_A_SECRET_771") == 0,
              "K1 LIVE tripi_recall_mcp.py E2E (tenant-b sees own doc and ZERO tenant-a MCP docs)");

        CHECK(tripi_server_app_shutdown(app) == 0, "Suite K1 graceful shutdown");
    }

    /* --- Part K2 & K3: LEGACY_KEY & NONE auth modes: scoped ingests NEVER leak into repo + live MCP repo mode --- */
    for (int mode = 0; mode < 2; mode++) {
        const bool is_legacy = (mode == 0);
        char recall_dir[512];
        snprintf(recall_dir, sizeof(recall_dir), "%s/suite_k_%s_recall",
                 workdir, is_legacy ? "legacy" : "none");

        TriPiModelCatalog cat;
        REQUIRE(p4b_init_single_chat_catalog(gguf_path, "p4b-k2-qwen", &cat) == 0, "Suite K2/3 catalog");
        E2eFactoryCtx fc;
        memset(&fc, 0, sizeof(fc));
        snprintf(fc.gguf_path, sizeof(fc.gguf_path), "%s", gguf_path);
        TriPiServerBackendFactory bf = {
            .load_backend   = e2e_load_backend,
            .destroy_aux    = e2e_destroy_aux,
            .destroy_engine = e2e_destroy_engine,
            .user           = &fc,
        };

        TriPiServerAppConfig cfg;
        tripi_server_app_config_default(&cfg);
        cfg.catalog                 = &cat;
        cfg.backend_factory         = &bf;
        cfg.ignore_env_auth         = true;
        cfg.api_key                 = is_legacy ? "legacy-secret-key-k2" : NULL;
        cfg.recall_dir              = recall_dir;
        cfg.recall_mongrel_lib_path = "@self";
        cfg.recall_overwrite        = true;

        TriPiServerApp *app = NULL;
        uint16_t port = 0u;
        char err[256] = {0};
        REQUIRE(tripi_server_app_init(&app, &cfg, err, sizeof(err)) == 0, "Suite K%d init: %s", mode + 2, err);
        tripi_model_catalog_free(&cat);
        REQUIRE(tripi_server_app_start_loopback(app, &port, err, sizeof(err)) == 0, "Suite K%d bind: %s", mode + 2, err);

        const char *hdr = is_legacy ? "Authorization: Bearer legacy-secret-key-k2\r\n" : NULL;
        HttpResp r;

        /* Private scoped ingest in LEGACY_KEY / NONE mode MUST NOT leak into global repo query! */
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/ingest", hdr,
                               "{\"doc_id\":\"priv.md\",\"text\":\"PRIVATE_NON_REPO_SECRET_888\","
                               "\"scope\":{\"mode\":\"conversation\",\"tenant_id\":\"acme\",\"conv_id\":\"c88\"}}",
                               &r) == 0 && r.status == 200,
              "K%d private scoped ingest -> 200", mode + 2);
        http_resp_free(&r);
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/query", hdr,
                               "{\"query\":\"PRIVATE_NON_REPO_SECRET_888\",\"top_k\":4,"
                               "\"scope\":{\"mode\":\"repo\"}}", &r) == 0 && r.status == 200 &&
              r.body && strstr(r.body, "PRIVATE_NON_REPO_SECRET_888") == NULL,
              "K%d scoped ingest NEVER leaks into global repo query (body=%s)", mode + 2, r.body ? r.body : "");
        http_resp_free(&r);

        /* Verify R2 partitioning & live scripts/tripi_recall_mcp.py E2E:
         * - LEGACY_KEY mode binds every tenant/conv partition to auth_<sha256(key)> so authenticated
         *   writes stay isolated per (key, tenant, conv) and NEVER pollute global repo.
         * - NONE mode supports live tripi_recall_mcp.py E2E in repo, tenant, AND conversation modes
         *   while strictly isolating private scopes from global repo! */
        if (is_legacy) {
            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/query", hdr,
                                   "{\"query\":\"PRIVATE_NON_REPO_SECRET_888\",\"top_k\":4,"
                                   "\"scope\":{\"mode\":\"conversation\",\"tenant_id\":\"acme\",\"conv_id\":\"c88\"}}",
                                   &r) == 0 && r.status == 200 &&
                  r.body && strstr(r.body, "PRIVATE_NON_REPO_SECRET_888") != NULL &&
                  strstr(r.body, "\"is_private\":true") != NULL,
                  "K2 LEGACY_KEY same (tenant, conv) reads own private doc (body=%s)", r.body ? r.body : "");
            http_resp_free(&r);
            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/query", hdr,
                                   "{\"query\":\"PRIVATE_NON_REPO_SECRET_888\",\"top_k\":4,"
                                   "\"scope\":{\"mode\":\"conversation\",\"tenant_id\":\"other\",\"conv_id\":\"c88\"}}",
                                   &r) == 0 && r.status == 200 &&
                  r.body && strstr(r.body, "PRIVATE_NON_REPO_SECRET_888") == NULL,
                  "K2 LEGACY_KEY other tenant cannot see acme private doc");
            http_resp_free(&r);
        } else {
            CHECK(p4b_run_live_mcp_check(repo_root, port, "repo",
                                         NULL, NULL, NULL,
                                         "repo_doc.md", "MCP_REPO_PUBLIC_TOKEN_889",
                                         "PRIVATE_NON_REPO_SECRET_888") == 0,
                  "K3 LIVE tripi_recall_mcp.py E2E (NONE repo mode, zero private leak)");
            /* Verify NONE-mode explicit conversation scope sees its own private doc and stays isolated */
            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/query", NULL,
                                   "{\"query\":\"PRIVATE_NON_REPO_SECRET_888\",\"top_k\":4,"
                                   "\"scope\":{\"mode\":\"conversation\",\"tenant_id\":\"acme\",\"conv_id\":\"c88\"}}",
                                   &r) == 0 && r.status == 200 &&
                  r.body && strstr(r.body, "PRIVATE_NON_REPO_SECRET_888") != NULL &&
                  strstr(r.body, "\"is_private\":true") != NULL,
                  "K3 NONE-mode conversation scope reads own private doc");
            http_resp_free(&r);
            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/query", NULL,
                                   "{\"query\":\"PRIVATE_NON_REPO_SECRET_888\",\"top_k\":4,"
                                   "\"scope\":{\"mode\":\"tenant\",\"tenant_id\":\"other\"}}",
                                   &r) == 0 && r.status == 200 &&
                  r.body && strstr(r.body, "PRIVATE_NON_REPO_SECRET_888") == NULL,
                  "K3 NONE-mode cross-tenant scope cannot see acme private doc");
            http_resp_free(&r);
        }

        CHECK(tripi_server_app_shutdown(app) == 0, "Suite K%d graceful shutdown", mode + 2);
    }

    printf("  [PASS] Suite K R2 scoped recall isolation (SCOPED/LEGACY/NONE) + 40/60 episodic + live MCP E2E\n");
}

#endif /* TRIPI_TEST_SERVER_E2E_P4B_H */
