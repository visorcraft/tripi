/*
 * Host-native ASan/UBSan unit tests for TriPi recall stitching, rank restoration,
 * relevance-weighted packing, non-aborting IDF line picker, UTF-8-safe truncation,
 * context/headroom token budgeting, and bounded raw-hits fallback.
 */
#define _GNU_SOURCE
#include "tripi_backend_bind.h"
#include "tripi_gguf.h"
#include "tripi_hash.h"
#include "tripi_pld.h"
#include "tripi_recall_plan.h"
#include "tripi_tokenizer.h"
#include "tripi_v4_families.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <errno.h>
#include <math.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* Real tripi_recall.c symbols linked directly into this ASan+UBSan host test binary */
extern void *tripi_recall_init(const char *libmongreldb_path);
extern void  tripi_recall_free(void *ctx);
extern int32_t tripi_recall_ctx_has_bm25(const void *ctx);
extern int32_t tripi_recall_bulk_load_flat(
    void *, void *, int64_t, size_t,
    const int64_t *, const int64_t *,
    const uint8_t *, size_t, const uint64_t *, const uint64_t *,
    const uint32_t *, size_t, const uint64_t *, const uint64_t *,
    const float *, size_t, size_t, int);
extern int32_t tripi_recall_bulk_load_flat_v2(
    void *, void *, int64_t, size_t,
    const int64_t *, const int64_t *,
    const uint8_t *, size_t, const uint64_t *, const uint64_t *,
    const uint32_t *, size_t, const uint64_t *, const uint64_t *,
    const float *, size_t, size_t, int, int);
extern void *tripi_recall_query_flat_ex(
    void *, void *, int, int,
    const uint8_t *, size_t, const uint8_t *, size_t,
    const float *, size_t, size_t, int64_t,
    double, double, uint32_t, int, int);
extern void *tripi_recall_query_flat_v2(
    void *, void *, int, int,
    const uint8_t *, size_t, const uint8_t *, size_t,
    const float *, size_t, size_t, int64_t,
    double, double, double, uint32_t, int, int);
extern void    tripi_recall_result_free(void *res);
extern size_t  tripi_recall_export_df(void *, uint64_t *, uint32_t *, uint32_t *, size_t);
extern int32_t tripi_recall_import_df(void *, uint64_t, const uint32_t *, const uint32_t *, size_t);
extern void   *tripi_stats_create(void);
extern void   *tripi_stats_create_scoped(const char *scope_key);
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

/* Minimal in-process MongrelDB ABI stub exported via -rdynamic for "@self" store tests */
typedef struct { uint64_t rows; } StubMdbDb;
typedef struct { const char *name; uint16_t column_id; int32_t kind; } StubMdbIndexDef;
typedef struct { size_t struct_size; uint32_t version; } StubMdbVersionedHdr;
typedef struct { const uint8_t *data; size_t len; } StubBytesView;
typedef struct { const float *data; size_t len; } StubEmbdView;
typedef struct { uint32_t token; float weight; } StubSparseTerm;
typedef struct { const StubSparseTerm *items; size_t len; } StubSparseTermArr;
typedef struct { const char *const *items; size_t len; } StubMinHashMembers;
typedef struct { int64_t months; int32_t days; int64_t nanos; } StubInterval;
typedef struct {
    int32_t tag;
    union {
        uint8_t b; int64_t i64; double f64;
        StubBytesView bytes; StubEmbdView embedding;
        uint8_t decimal[16]; StubInterval interval; uint8_t uuid[16];
    } v;
} StubMdbVal;
typedef struct { uint16_t column_id; StubMdbVal value; } StubMdbCell;
typedef struct { const StubMdbCell *data; size_t len; } StubMdbCellSlice;
typedef struct { const StubMdbCellSlice *data; size_t len; } StubMdbRowInputArr;
typedef struct {
    size_t struct_size; uint32_t version; int32_t kind; uint16_t column_id;
    const char *name; double weight; uint32_t k;
    StubEmbdView embedding; StubSparseTermArr sparse_terms; StubMinHashMembers minhash_members;
    const char *bm25_query;
} StubMdbRetrieverV2;
typedef struct { const StubMdbRetrieverV2 *data; size_t len; } StubMdbRetrieverV2Arr;
typedef struct { const void *data; size_t len; } StubMdbCondArr;
typedef struct { int32_t kind; uint32_t rrf_k; } StubMdbFusion;
typedef struct { const uint16_t *data; size_t len; } StubMdbProj;
typedef struct {
    size_t struct_size; uint32_t version;
    StubMdbCondArr must; StubMdbRetrieverV2Arr retrievers; StubMdbFusion fusion;
    const void *rerank; size_t limit; StubMdbProj projection;
} StubMdbSearchReqV2;

static int    g_stub_bm25_idx_v4_calls = 0;
static int    g_stub_col8_rows         = 0;
static int    g_stub_search_v1_calls   = 0;
static int    g_stub_search_v2_calls   = 0;
static int    g_stub_v2_had_bm25       = 0;
static int    g_stub_v2_had_sparse     = 0;
static double g_stub_v2_bm25_weight    = 0.0;
static char   g_stub_v2_bm25_query[256];

void *mongreldb_create(const char *dir) { (void)dir; return calloc(1, sizeof(StubMdbDb)); }
void *mongreldb_open(const char *dir) { (void)dir; return calloc(1, sizeof(StubMdbDb)); }
int32_t mongreldb_database_close(void *db) { (void)db; return 0; }
void mongreldb_database_free(void *db) { free(db); }
int32_t mongreldb_database_set_history_retention_epochs(void *db, uint64_t e) { (void)db; (void)e; return 0; }
void *mongreldb_schema_begin(void) { return calloc(1, 8); }
int32_t mongreldb_schema_add_column(void *b, const void *c) { (void)b; (void)c; return 0; }
int32_t mongreldb_schema_add_index(void *b, const void *idx) { (void)b; (void)idx; return 0; }
int32_t mongreldb_schema_add_index_v4(void *b, const StubMdbIndexDef *idx, const StubMdbVersionedHdr *opts) {
    (void)b;
    if (!idx || !opts || opts->version != 3u || opts->struct_size < sizeof(StubMdbVersionedHdr)) return -1;
    if (idx->kind == 6 && idx->column_id == 8u) {
        g_stub_bm25_idx_v4_calls++;
    }
    return 0;
}
void *mongreldb_schema_build(void *b) { (void)b; return calloc(1, 8); }
void mongreldb_schema_builder_free(void *b) { free(b); }
int32_t mongreldb_create_table(void *db, const char *name, void *schema, uint64_t *tid) {
    (void)db; (void)name; free(schema); if (tid) *tid = 1u; return 0;
}
void *mongreldb_database_table(void *db, const char *name) {
    (void)name;
    StubMdbDb *copy = (StubMdbDb *)calloc(1, sizeof(StubMdbDb));
    if (copy && db) copy->rows = ((StubMdbDb *)db)->rows;
    return copy;
}
void mongreldb_table_free(void *tbl) { free(tbl); }
int32_t mongreldb_table_flush(void *tbl) { (void)tbl; return 0; }
int32_t mongreldb_table_count(void *tbl, uint64_t *out) {
    if (out) *out = tbl ? ((StubMdbDb *)tbl)->rows : 0u;
    return 0;
}
int32_t mongreldb_table_insert_batch(void *tbl, const void *rows, size_t n_rows) {
    (void)rows;
    if (tbl) ((StubMdbDb *)tbl)->rows += (uint64_t)n_rows;
    return 0;
}
int32_t mongreldb_sparse_encode_text_v1(const uint8_t *text, size_t text_len, uint32_t max_terms,
                                        uint8_t **out_bytes, size_t *out_len) {
    (void)text; (void)text_len; (void)max_terms;
    uint8_t *buf = (uint8_t *)calloc(1, 16);
    if (!buf) return -1;
    uint64_t cnt = 1u;
    uint32_t tok = 0x12345678u;
    float    wt  = 1.0f;
    memcpy(buf, &cnt, 8);
    memcpy(buf + 8, &tok, 4);
    memcpy(buf + 12, &wt, 4);
    if (out_bytes) *out_bytes = buf; else free(buf);
    if (out_len) *out_len = 16u;
    return 0;
}
void mongreldb_free_bytes(uint8_t *p, size_t len) { (void)len; free(p); }
int32_t mongreldb_table_bulk_load(void *tbl, const StubMdbRowInputArr *rows) {
    if (tbl && rows) {
        ((StubMdbDb *)tbl)->rows += (uint64_t)rows->len;
        for (size_t i = 0; i < rows->len; i++) {
            const StubMdbCellSlice *cs = &rows->data[i];
            for (size_t c = 0; c < cs->len; c++) {
                if (cs->data[c].column_id == 8u && cs->data[c].value.tag == 4) {
                    g_stub_col8_rows++;
                }
            }
        }
    }
    return 0;
}
void *mongreldb_query_begin(void) { return NULL; }
int32_t mongreldb_query_add(void *q, const void *c) { (void)q; (void)c; return 0; }
int32_t mongreldb_query_set_projection(void *q, const uint16_t *cols, size_t n) { (void)q; (void)cols; (void)n; return 0; }
int32_t mongreldb_query_set_limit(void *q, uint64_t l) { (void)q; (void)l; return 0; }
void mongreldb_query_free(void *q) { (void)q; }
void *mongreldb_table_query(void *tbl, void *q) { (void)tbl; (void)q; return NULL; }
void *mongreldb_table_search(void *tbl, const void *req) {
    (void)tbl; (void)req;
    g_stub_search_v1_calls++;
    return calloc(1, 8);
}
void *mongreldb_table_search_v2(void *tbl, const StubMdbSearchReqV2 *req) {
    (void)tbl;
    if (!req || req->struct_size != sizeof(StubMdbSearchReqV2) || req->version != 2u ||
        !req->retrievers.data || req->retrievers.len == 0u) {
        return NULL;
    }
    g_stub_search_v2_calls++;
    g_stub_v2_had_bm25 = 0;
    g_stub_v2_had_sparse = 0;
    g_stub_v2_bm25_weight = 0.0;
    g_stub_v2_bm25_query[0] = '\0';
    for (size_t i = 0; i < req->retrievers.len; i++) {
        const StubMdbRetrieverV2 *r = &req->retrievers.data[i];
        if (r->struct_size != sizeof(StubMdbRetrieverV2) || r->version != 2u) return NULL;
        if (r->kind == 1 && r->column_id == 6u) g_stub_v2_had_sparse = 1;
        if (r->kind == 3 && r->column_id == 8u && r->bm25_query != NULL) {
            g_stub_v2_had_bm25 = 1;
            g_stub_v2_bm25_weight = r->weight;
            snprintf(g_stub_v2_bm25_query, sizeof(g_stub_v2_bm25_query), "%s", r->bm25_query);
        }
    }
    return calloc(1, 8);
}
size_t mongreldb_result_count(void *r) { (void)r; return 0u; }
int32_t mongreldb_result_row(void *r, size_t i, void *out) { (void)r; (void)i; (void)out; return -1; }
size_t mongreldb_row_cell_count(const void *row) { (void)row; return 0u; }
int32_t mongreldb_row_cell(const void *row, size_t i, void *out) { (void)row; (void)i; (void)out; return -1; }
void mongreldb_result_free(void *r) { free(r); }
char *mongreldb_build_info(void) { return strdup("stub-mdb-pack-unit"); }
void mongreldb_free_string(char *s) { free(s); }

/* Bind real tripi_recall.c + tripi_stats_* functions into tripi_recall_plan.c */
int tripi_bind_recall_ops(const char *lib_dir_opt, TriPiRecallOps *out, char *err, size_t err_cap) {
    (void)lib_dir_opt;
    if (err && err_cap > 0) err[0] = '\0';
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    out->abi_version         = TRIPI_BACKEND_BIND_ABI_VERSION;
    out->init                = tripi_recall_init;
    out->free_idx            = tripi_recall_free;
    out->bulk_load_flat      = tripi_recall_bulk_load_flat;
    out->query_flat_ex       = tripi_recall_query_flat_ex;
    out->result_free         = tripi_recall_result_free;
    out->export_df           = tripi_recall_export_df;
    out->import_df           = tripi_recall_import_df;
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
    out->ctx_has_bm25        = tripi_recall_ctx_has_bm25;
    out->bulk_load_flat_v2   = tripi_recall_bulk_load_flat_v2;
    out->query_flat_v2       = tripi_recall_query_flat_v2;
    return 0;
}
TriPiGguf *tripi_gguf_open(const char *path) { (void)path; return NULL; }
void tripi_gguf_close(TriPiGguf *g) { (void)g; }
const TriPiGgufTensor *tripi_gguf_find_tensor(const TriPiGguf *g, const char *name) {
    (void)g; (void)name; return NULL;
}
void tripi_sha256_bytes_hex(const void *data, size_t len, char out_hex[TRIPI_SHA256_HEX]) {
    (void)data; (void)len;
    memset(out_hex, '0', TRIPI_SHA256_HEX - 1);
    out_hex[TRIPI_SHA256_HEX - 1] = '\0';
}
int tripi_pld_add_corpus_block(TriPiPld *pld, const int32_t *tokens, int n_tokens) {
    (void)pld; (void)tokens; (void)n_tokens; return 0;
}
TriPiTokenizer *tripi_tok_from_gguf(const TriPiGguf *g) { (void)g; return NULL; }
void tripi_tok_free(TriPiTokenizer *tok) { (void)tok; }
int32_t tripi_tok_encode(const TriPiTokenizer *tok, const char *text, size_t text_len,
                         int add_bos, bool allow_special, int32_t **out_ids) {
    (void)tok; (void)text; (void)text_len; (void)add_bos; (void)allow_special;
    if (out_ids) *out_ids = NULL;
    return 0;
}
void tripi_v4_dequant_rows_f32(TriPiRuntime *rt, const uint8_t *src, int type, const int32_t *row_ids,
                               int n_rows, int K, float *out_f32) {
    (void)rt; (void)src; (void)type; (void)row_ids; (void)n_rows; (void)K; (void)out_f32;
}

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        g_fail++; \
    } \
} while (0)

static bool is_valid_utf8(const char *s, size_t len) {
    const unsigned char *p = (const unsigned char *)s;
    size_t i = 0;
    while (i < len) {
        unsigned char c = p[i];
        if (c < 0x80u) {
            i += 1u;
        } else if ((c & 0xE0u) == 0xC0u) {
            if (i + 1u >= len || (p[i + 1u] & 0xC0u) != 0x80u) return false;
            i += 2u;
        } else if ((c & 0xF0u) == 0xE0u) {
            if (i + 2u >= len || (p[i + 1u] & 0xC0u) != 0x80u || (p[i + 2u] & 0xC0u) != 0x80u) return false;
            i += 3u;
        } else if ((c & 0xF8u) == 0xF0u) {
            if (i + 3u >= len || (p[i + 1u] & 0xC0u) != 0x80u ||
                (p[i + 2u] & 0xC0u) != 0x80u || (p[i + 3u] & 0xC0u) != 0x80u) return false;
            i += 4u;
        } else {
            return false;
        }
    }
    return true;
}

static TriPiRecallHit make_hit(int64_t cid, const char *doc_id, int64_t bstart, int64_t bend,
                               int32_t lstart, int32_t lend, const char *text) {
    TriPiRecallHit h;
    memset(&h, 0, sizeof(h));
    h.chunk_id = cid;
    h.pos_start = bstart;
    h.pos_end = bend;
    snprintf(h.doc_id, sizeof(h.doc_id), "%s", doc_id);
    h.src_byte_start = bstart;
    h.src_byte_end = bend;
    h.src_char_start = bstart;
    h.src_char_end = bend;
    h.src_line_start = lstart;
    h.src_line_end = lend;
    h.text = (char *)text;
    h.text_len = strlen(text);
    return h;
}

/* 1. Rank restoration + corroboration after coordinate stitching */
static void test_rank_restoration_and_corroboration(void) {
    const char *q = "tripi_spec_hysteresis threshold_gamma";
    TriPiRecallHit hits[4];
    /* Rank 0: z_zeta.c (alphabetically LAST, must lead after stitching!) */
    hits[0] = make_hit(10, "z_zeta.c", 100, 180, 10, 15,
                       "[z_zeta.c:L10-L15]\nint tripi_spec_hysteresis = 42;\n");
    /* Rank 1: a_alpha.c (alphabetically FIRST, must be #2!) */
    hits[1] = make_hit(20, "a_alpha.c", 10, 80, 1, 5,
                       "[a_alpha.c:L1-L5]\nint unrelated_alpha = 1;\n");
    /* Rank 2: z_zeta.c adjacent/overlapping chunk -> merges with rank 0 (hit_count=2, best_rank=0) */
    hits[2] = make_hit(11, "z_zeta.c", 170, 260, 14, 22,
                       "[z_zeta.c:L14-L22]\nint threshold_gamma = 99;\n");
    /* Rank 3: m_mid.c */
    hits[3] = make_hit(30, "m_mid.c", 50, 120, 5, 9,
                       "[m_mid.c:L5-L9]\nint mid_val = 7;\n");

    TriPiRecallSpan *spans = NULL;
    int ns = 0;
    int rc = tripi_recall_stitch_and_distill(NULL, q, strlen(q), hits, 4, 4096u, &spans, &ns);
    CHECK(rc == 0 && ns == 3, "expected 3 stitched spans, got rc=%d ns=%d", rc, ns);
    if (rc == 0 && ns == 3) {
        CHECK(strcmp(spans[0].doc_id, "z_zeta.c") == 0,
              "rank #0 z_zeta.c must lead instead of alphabetical a_alpha.c (got %s)", spans[0].doc_id);
        CHECK(spans[0].best_rank == 0 && spans[0].hit_count == 2,
              "z_zeta.c expected best_rank=0 hit_count=2, got rank=%d count=%d",
              spans[0].best_rank, spans[0].hit_count);
        CHECK(spans[0].src_line_start == 10 && spans[0].src_line_end == 22,
              "merged line range expected 10..22, got %d..%d",
              spans[0].src_line_start, spans[0].src_line_end);
        CHECK(strcmp(spans[1].doc_id, "a_alpha.c") == 0 && spans[1].best_rank == 1 && spans[1].hit_count == 1,
              "span[1] expected a_alpha.c rank=1 count=1, got %s rank=%d count=%d",
              spans[1].doc_id, spans[1].best_rank, spans[1].hit_count);
        CHECK(strcmp(spans[2].doc_id, "m_mid.c") == 0 && spans[2].best_rank == 3 && spans[2].hit_count == 1,
              "span[2] expected m_mid.c rank=3 count=1, got %s rank=%d count=%d",
              spans[2].doc_id, spans[2].best_rank, spans[2].hit_count);
    }
    tripi_recall_spans_free(spans, ns);
}

/* 2. Strict <= max_chars when ns * 160 > max_chars + rank-weighted allocation */
static void test_strict_max_chars_and_rank_weights(void) {
    const char *q = "salient_token_xyz";
    char buf[8][512];
    TriPiRecallHit hits[8];
    for (int i = 0; i < 8; i++) {
        char doc[64];
        snprintf(doc, sizeof(doc), "doc_%02d.c", 8 - i); /* reverse alphabetical vs rank */
        snprintf(buf[i], sizeof(buf[i]),
                 "[%s:L1-L8]\n"
                 "line1 salient_token_xyz rank_%d aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n"
                 "line2 salient_token_xyz rank_%d bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\n"
                 "line3 salient_token_xyz rank_%d cccccccccccccccccccccccccccccccc\n"
                 "line4 salient_token_xyz rank_%d dddddddddddddddddddddddddddddddd\n"
                 "line5 filler_line_extra rank_%d eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee\n",
                 doc, i, i, i, i, i);
        hits[i] = make_hit(100 + i, doc, 10, 400, 1, 8, buf[i]);
    }

    /* 8 * 160 = 1280 >> 350! Old code overflowed 1280 > 350. New code MUST stay <= 350. */
    size_t max_chars = 350u;
    TriPiRecallSpan *spans = NULL;
    int ns = 0;
    int rc = tripi_recall_stitch_and_distill(NULL, q, strlen(q), hits, 8, max_chars, &spans, &ns);
    CHECK(rc == 0 && ns >= 1 && ns < 8, "expected tail spans dropped under tight budget (rc=%d ns=%d)", rc, ns);
    size_t total = 0;
    for (int i = 0; i < ns; i++) total += spans[i].text_len;
    CHECK(total <= max_chars, "total stitched len %zu exceeded max_chars %zu", total, max_chars);
    if (ns >= 1) {
        CHECK(strcmp(spans[0].doc_id, "doc_08.c") == 0 && spans[0].best_rank == 0,
              "rank #0 doc_08.c must be preserved first (got %s rank=%d)",
              spans[0].doc_id, spans[0].best_rank);
    }
    if (ns >= 2) {
        CHECK(spans[0].text_len >= spans[1].text_len,
              "rank #0 should receive >= budget than rank #1 (%zu vs %zu)",
              spans[0].text_len, spans[1].text_len);
    }
    tripi_recall_spans_free(spans, ns);
}

/* 3. Non-aborting IDF line picker: skip oversized high-IDF line instead of breaking immediately */
static void test_long_line_skip_not_early_break(void) {
    const char *q = "target_alpha target_beta";
    char long_line[512];
    memset(long_line, 'x', 300);
    long_line[300] = '\0';

    char text[1024];
    snprintf(text, sizeof(text),
             "[skip_test.c:L1-L4]\n"
             "target_alpha target_beta %s\n"
             "short_hit target_beta = 777;\n"
             "trailing_noise_line_0000\n",
             long_line);

    TriPiRecallHit hit = make_hit(1, "skip_test.c", 10, (int64_t)strlen(text) + 10, 1, 4, text);
    TriPiRecallSpan *spans = NULL;
    int ns = 0;
    size_t max_chars = 100u; /* smaller than 326-byte line 1, large enough for header + short_hit */
    int rc = tripi_recall_stitch_and_distill(NULL, q, strlen(q), &hit, 1, max_chars, &spans, &ns);
    CHECK(rc == 0 && ns == 1, "expected 1 distilled span (rc=%d ns=%d)", rc, ns);
    if (rc == 0 && ns == 1) {
        CHECK(spans[0].text_len <= max_chars, "span len %zu > max_chars %zu", spans[0].text_len, max_chars);
        CHECK(spans[0].text && strstr(spans[0].text, "short_hit target_beta = 777;") != NULL,
              "line picker broke early on oversized line instead of picking smaller high-IDF line: [%s]",
              spans[0].text ? spans[0].text : "(null)");
    }
    tripi_recall_spans_free(spans, ns);
}

/* 4. UTF-8-safe single-line truncation when no single line fits */
static void test_utf8_single_line_truncation(void) {
    /* Single minified line with 3-byte (中 = E4 B8 AD) and 4-byte (🚀 = F0 9F 9A 80) UTF-8 chars */
    const char *q = "minified_key";
    char single[512];
    size_t pos = 0;
    const char *prefix = "minified_key=";
    memcpy(single + pos, prefix, strlen(prefix));
    pos += strlen(prefix);
    for (int i = 0; i < 30; i++) {
        const char *u = "\xE4\xB8\xAD\xF0\x9F\x9A\x80"; /* 7 bytes: 3-byte + 4-byte */
        memcpy(single + pos, u, 7);
        pos += 7;
    }
    single[pos] = '\0';

    TriPiRecallHit hit = make_hit(2, "minified.js", 10, (int64_t)pos + 10, 1, 1, single);
    for (size_t budget = 17u; budget <= 45u; budget += 3u) {
        TriPiRecallSpan *spans = NULL;
        int ns = 0;
        int rc = tripi_recall_stitch_and_distill(NULL, q, strlen(q), &hit, 1, budget, &spans, &ns);
        CHECK(rc == 0 && ns == 1, "single-line truncation failed for budget=%zu (rc=%d ns=%d)", budget, rc, ns);
        if (rc == 0 && ns == 1) {
            CHECK(spans[0].text_len > 0 && spans[0].text_len <= budget,
                  "truncated len %zu out of (0, %zu]", spans[0].text_len, budget);
            CHECK(is_valid_utf8(spans[0].text, spans[0].text_len),
                  "truncated single line split a UTF-8 codepoint at budget=%zu", budget);
        }
        tripi_recall_spans_free(spans, ns);
    }
}

/* 5. Token-budget calculation, iterative shrinking, omission on overflow, and bounded raw fallback */
typedef struct {
    int32_t base_overhead_toks;
    size_t  bytes_per_tok;
    int     calls;
} MockTokCtx;

static int32_t mock_count_toks(const char *merged_user, size_t merged_len, void *vctx) {
    (void)merged_user;
    MockTokCtx *c = (MockTokCtx *)vctx;
    c->calls++;
    size_t bpt = c->bytes_per_tok ? c->bytes_per_tok : 2u;
    return c->base_overhead_toks + (int32_t)((merged_len + bpt - 1u) / bpt);
}

static void test_token_budget_shrinking_and_bounded_fallback(void) {
    /* 5a. tripi_recall_compute_budget respects effective_context_window & headroom */
    int32_t max_prompt = 0;
    size_t  max_chars = 0;
    int32_t avail = tripi_recall_compute_budget(4096, 1024, 120, 2048, &max_prompt, &max_chars);
    /* ctx_lim = 1024, gen_headroom clamped to 256, max_prompt = 768, avail = min(768-120-16=632, 512) = 512 */
    CHECK(avail == 512 && max_prompt == 768 && max_chars == 1536u,
          "budget expected avail=512 max_prompt=768 max_chars=1536, got avail=%d mp=%d mc=%zu",
          avail, max_prompt, max_chars);

    /* Tight base prompt near effective_context_window -> must skip recall cleanly (avail == 0) */
    avail = tripi_recall_compute_budget(4096, 512, 420, 128, &max_prompt, &max_chars);
    CHECK(avail == 0 && max_chars == 0,
          "tight base prompt should skip recall cleanly (got avail=%d mc=%zu)", avail, max_chars);

    /* 5b. Iterative shrinking: drops tail spans / shrinks max_chars to fit max_prompt_toks */
    const char *q = "check_budget_shrinking";
    char hbuf[3][384];
    TriPiRecallHit hits[3];
    for (int i = 0; i < 3; i++) {
        snprintf(hbuf[i], sizeof(hbuf[i]),
                 "[rank_%d.c:L1-L4]\ncheck_budget_shrinking payload_%d "
                 "11111111112222222222333333333344444444445555555555\n"
                 "extra_line_%d 6666666666777777777788888888889999999999\n",
                 i, i, i);
        hits[i] = make_hit(i + 1, i == 0 ? "rank_0.c" : (i == 1 ? "rank_1.c" : "rank_2.c"),
                           10, 220, 1, 4, hbuf[i]);
    }

    MockTokCtx mctx = { 100, 2u, 0 }; /* 100 base overhead + 1 tok per 2 bytes */
    char *merged = NULL;
    size_t merged_len = 0;
    /* Allow max_prompt_toks = 230 => at most ~260 bytes of merged_user; all 3 spans (~650B) won't fit */
    int rc = tripi_recall_pack_user_turn(NULL, q, strlen(q), hits, 3, 1200u, 230,
                                         mock_count_toks, &mctx, false, &merged, &merged_len);
    CHECK(rc == 0 && merged != NULL, "shrinking pack should succeed (rc=%d merged=%p)", rc, (void *)merged);
    if (merged) {
        int32_t final_toks = mock_count_toks(merged, merged_len, &mctx);
        CHECK(final_toks <= 230, "packed prompt tokens %d exceeded max_prompt_toks 230", final_toks);
        CHECK(strstr(merged, "rank_0.c") != NULL, "rank #0 span must be kept when shrinking");
        CHECK(strstr(merged, "rank_2.c") == NULL, "tail span rank_2.c should be dropped under tight budget");
        free(merged);
    }

    /* 5c. Ultra-tight budget: cannot fit even minimal recall -> cleanly omits recall (merged == NULL) */
    MockTokCtx tight_ctx = { 225, 2u, 0 };
    merged = NULL;
    merged_len = 0;
    rc = tripi_recall_pack_user_turn(NULL, q, strlen(q), hits, 3, 1200u, 230,
                                     mock_count_toks, &tight_ctx, false, &merged, &merged_len);
    CHECK(rc == 0 && merged == NULL && merged_len == 0,
          "ultra-tight budget must cleanly omit recall instead of overflowing (rc=%d merged=%p len=%zu)",
          rc, (void *)merged, merged_len);

    /* 5d. Bounded raw-hits fallback: UTF-8-safe truncation, never dumps unbounded hit text */
    char huge[2048];
    size_t hp = 0;
    while (hp + 7u < sizeof(huge) - 1u) {
        memcpy(huge + hp, "\xE4\xB8\xAD\xF0\x9F\x9A\x80", 7u);
        hp += 7u;
    }
    huge[hp] = '\0';
    TriPiRecallHit huge_hit = make_hit(99, "huge_utf8.txt", 1, (int64_t)hp, 1, 1, huge);
    MockTokCtx fb_ctx = { 50, 2u, 0 };
    merged = NULL;
    merged_len = 0;
    rc = tripi_recall_pack_user_turn(NULL, q, strlen(q), &huge_hit, 1, 512u, 150,
                                     mock_count_toks, &fb_ctx, true, &merged, &merged_len);
    CHECK(rc == 0 && merged != NULL, "bounded raw fallback should fit after shrinking (rc=%d)", rc);
    if (merged) {
        int32_t final_toks = mock_count_toks(merged, merged_len, &fb_ctx);
        CHECK(final_toks <= 150, "raw fallback tokens %d exceeded max_prompt_toks 150", final_toks);
        CHECK(merged_len < 300u, "raw fallback dumped unbounded text (%zu bytes)", merged_len);
        CHECK(is_valid_utf8(merged, merged_len), "raw fallback produced invalid UTF-8");
        free(merged);
    }
}

/* 6. Chunk header fallback parsing ("[doc_id:Lstart-Lend]\n") */
static void test_parse_chunk_header_fallback(void) {
    char doc[128];
    int32_t ls = 0, le = 0;

    const char *h1 = "[csrc/tripi_recall_plan.c:L10-L25]\nint x = 1;\n";
    CHECK(tripi_recall_parse_chunk_header(h1, strlen(h1), doc, sizeof(doc), &ls, &le) &&
          strcmp(doc, "csrc/tripi_recall_plan.c") == 0 && ls == 10 && le == 25,
          "valid standard header failed (doc=%s ls=%d le=%d)", doc, ls, le);

    /* doc_id containing colons (e.g. tool archive ingest) */
    const char *h2 = "[tool:cc:arc_1_abcdef012345:L40-L45]\nerror line\n";
    CHECK(tripi_recall_parse_chunk_header(h2, strlen(h2), doc, sizeof(doc), &ls, &le) &&
          strcmp(doc, "tool:cc:arc_1_abcdef012345") == 0 && ls == 40 && le == 45,
          "colon doc_id header failed (doc=%s ls=%d le=%d)", doc, ls, le);

    /* Malformed headers must be rejected cleanly */
    const char *bad[] = {
        "no_brackets:L1-L2\n",
        "[missing_close:L1-L2\n",
        "[reversed.c:L20-L10]\n",
        "[:L1-L2]\n",
        "[no_dash.c:L1]\n",
        "[zero_line.c:L0-L5]\n",
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        CHECK(!tripi_recall_parse_chunk_header(bad[i], strlen(bad[i]), doc, sizeof(doc), &ls, &le),
              "malformed header #%zu should fail: %s", i, bad[i]);
    }
}

/* 7. Multi-signal re-ranking (multi-term code symbols, filename+body vs header spam, NL snake_case/UTF-8) */
static void test_rerank_multi_signal_and_doc_boost(void) {
    /* 7a. Multi-term code symbol query: 4/4 impl chunk must beat earlier 1/4 FM call sites */
    const char *q1 = "tripi_recall_stitch_and_distill cmp_span_rank best_rank hit_count";
    TriPiRecallHit h1[4];
    h1[0] = make_hit(1, "csrc/tripi_server.c", 100, 300, 10, 20,
                     "[csrc/tripi_server.c:L10-L20]\ntripi_recall_stitch_and_distill(srv, q, len, hits, nh, 2048, &sp, &ns);\n");
    h1[1] = make_hit(2, "csrc/tripi_recall_plan.h", 200, 400, 110, 125,
                     "[csrc/tripi_recall_plan.h:L110-L125]\nint tripi_recall_stitch_and_distill(TriPiRecallStore *rs, ...);\n");
    h1[2] = make_hit(3, "csrc/tripi_recall_plan.c", 5000, 5600, 955, 1015,
                     "[csrc/tripi_recall_plan.c:L955-L1015]\n"
                     "static int cmp_span_rank(const void *a, const void *b) { /* best_rank, hit_count */ }\n"
                     "int tripi_recall_stitch_and_distill(...) { qsort(spans, ns, sizeof(*spans), cmp_span_rank); }\n");
    h1[3] = make_hit(4, "tests/test_serving.c", 400, 600, 370, 385,
                     "[tests/test_serving.c:L370-L385]\nEXPECT(tripi_recall_stitch_and_distill(rs, ...) == 0);\n");
    uint8_t fm1[4] = { 1, 1, 1, 1 };
    int     sp1[4] = { 2, 3, 1, 4 };
    tripi_recall_rerank_hits(NULL, q1, strlen(q1), h1, fm1, sp1, 4);
    CHECK(h1[0].chunk_id == 3 && strcmp(h1[0].doc_id, "csrc/tripi_recall_plan.c") == 0,
          "4/4 impl chunk must rank #0 (got cid=%lld doc=%s)", (long long)h1[0].chunk_id, h1[0].doc_id);

    /* 7b. Filename + concept query: matching body in named file beats line-1 header in same file */
    const char *q2 = "In csrc/tripi_spec_econ.h check hysteresis threshold";
    TriPiRecallHit h2[3];
    h2[0] = make_hit(10, "csrc/tripi_spec_econ.h", 0, 200, 1, 15,
                     "[csrc/tripi_spec_econ.h:L1-L15]\n/* Copyright header and struct forward declarations */\n");
    h2[1] = make_hit(11, "csrc/tripi_other.c", 100, 300, 20, 35,
                     "[csrc/tripi_other.c:L20-L35]\ndouble hysteresis = 0.05; double threshold = 1.0;\n");
    h2[2] = make_hit(12, "csrc/tripi_spec_econ.h", 1200, 1500, 140, 165,
                     "[csrc/tripi_spec_econ.h:L140-L165]\n/* hysteresis window threshold for spec auto-gate */\n");
    int sp2[3] = { 0, 1, 2 };
    tripi_recall_rerank_hits(NULL, q2, strlen(q2), h2, NULL, sp2, 3);
    CHECK(h2[0].chunk_id == 12,
          "filename+body chunk (cid=12) must beat header-only (10) and other file (11), got cid=%lld",
          (long long)h2[0].chunk_id);

    /* 7c. Natural-language query with UTF-8 -> utf8 & snake_case decomposition */
    const char *q3 = "Which TriPi helper snaps a byte offset to a valid UTF-8 codepoint boundary?";
    TriPiRecallHit h3[3];
    h3[0] = make_hit(20, "csrc/tripi_server.c", 10, 200, 1, 10,
                     "[csrc/tripi_server.c:L1-L10]\n/* HTTP server helper dispatch loop */\n");
    h3[1] = make_hit(21, "csrc/tripi_recall_plan.c", 400, 900, 170, 205,
                     "[csrc/tripi_recall_plan.c:L170-L205]\n"
                     "size_t tripi_utf8_snap_boundary(const char *s, size_t byte_len, size_t byte_off) {\n"
                     "    /* Snap byte offset to valid UTF-8 codepoint boundary */\n}\n");
    h3[2] = make_hit(22, "csrc/tripi_v4_moe.c", 50, 250, 10, 25,
                     "[csrc/tripi_v4_moe.c:L10-L25]\n/* matrix quantization tile boundary */\n");
    int sp3[3] = { 0, 2, 1 };
    tripi_recall_rerank_hits(NULL, q3, strlen(q3), h3, NULL, sp3, 3);
    CHECK(h3[0].chunk_id == 21,
          "NL UTF-8 boundary query must rank tripi_utf8_snap_boundary #0 (got cid=%lld)",
          (long long)h3[0].chunk_id);

    /* Determinism check */
    TriPiRecallHit h3_copy[3] = { h3[2], h3[0], h3[1] };
    int sp3_copy[3] = { 1, 2, 0 };
    tripi_recall_rerank_hits(NULL, q3, strlen(q3), h3_copy, NULL, sp3_copy, 3);
    CHECK(h3_copy[0].chunk_id == 21, "rerank determinism check failed (got cid=%lld)",
          (long long)h3_copy[0].chunk_id);
}

/* 8. Sub-word hash embeddings: unit norm + higher similarity for snake_case <-> plain words */
static void test_embed_hash_subword_similarity(void) {
    float v_q[128], v_good[128], v_bad[128];
    const char *q = "UTF-8 snap byte boundary";
    const char *g = "size_t tripi_utf8_snap_boundary(const char *s, size_t byte_off)";
    const char *b = "vkCmdDispatch compute shader workgroup barrier descriptor";
    tripi_recall_embed_hash(q, strlen(q), v_q, 128);
    tripi_recall_embed_hash(g, strlen(g), v_good, 128);
    tripi_recall_embed_hash(b, strlen(b), v_bad, 128);

    double norm_q = 0.0, cos_good = 0.0, cos_bad = 0.0;
    for (int d = 0; d < 128; d++) {
        norm_q   += (double)v_q[d] * (double)v_q[d];
        cos_good += (double)v_q[d] * (double)v_good[d];
        cos_bad  += (double)v_q[d] * (double)v_bad[d];
    }
    CHECK(norm_q > 0.99 && norm_q < 1.01, "embed_hash not L2 normalized (norm^2=%.4f)", norm_q);
    CHECK(cos_good > cos_bad + 0.15,
          "expected higher cosine for snake_case match (good=%.3f bad=%.3f)", cos_good, cos_bad);
}

/* 9. Relevance score (single-hit + casual chatter cutoff) & sources CSV output */
static void test_relevance_floor_and_sources_csv(void) {
    /* Casual chatter must produce relevance_score < TRIPI_RECALL_DEFAULT_MIN_SCORE even with sp_rank=0 */
    const char *casual = "hello write a poem about cats";
    TriPiRecallHit ch = make_hit(50, "csrc/tripi_v4_moe.c", 10, 200, 1, 10,
                                 "[csrc/tripi_v4_moe.c:L1-L10]\nint tripi_v4_forward_layer(void *ctx);\n");
    int spr0 = 0;
    tripi_recall_rerank_hits(NULL, casual, strlen(casual), &ch, NULL, &spr0, 1);
    CHECK(ch.relevance_score < TRIPI_RECALL_DEFAULT_MIN_SCORE,
          "casual chatter should fall below default relevance floor (got %.3f)", ch.relevance_score);

    /* Single accidental plain-word hit ("Hello" inside C test string) must stay below default floor */
    const char *casual_hello = "Hello! Reply with one word: hi.";
    TriPiRecallHit hh1 = make_hit(52, "tripi_bench.c", 650, 720, 650, 678,
                                  "[tripi_bench.c:L650-L678]\nstatic const char PROMPT_PIXELLM[] = \"Hello \";\n");
    tripi_recall_rerank_hits(NULL, casual_hello, strlen(casual_hello), &hh1, NULL, &spr0, 1);
    CHECK(hh1.relevance_score < TRIPI_RECALL_DEFAULT_MIN_SCORE,
          "single accidental plain-word greeting hit should stay below default floor (got %.3f)",
          hh1.relevance_score);

    const char *short_greet = "Hello!";
    TriPiRecallHit hh2 = make_hit(53, "tripi_bench.c", 650, 720, 650, 678,
                                  "[tripi_bench.c:L650-L678]\nstatic const char PROMPT_PIXELLM[] = \"Hello \";\n");
    tripi_recall_rerank_hits(NULL, short_greet, strlen(short_greet), &hh2, NULL, &spr0, 1);
    CHECK(hh2.relevance_score < TRIPI_RECALL_DEFAULT_MIN_SCORE,
          "short greeting hit should stay below default floor (got %.3f)", hh2.relevance_score);

    /* Short 3-char word ("cat") must not substring-match "strcat", while subtok ("byte"/"snap") matches snake_case */
    const char *cat_q = "Write a quick cat joke";
    TriPiRecallHit hh3 = make_hit(54, "csrc/util.c", 10, 80, 1, 5,
                                  "[csrc/util.c:L1-L5]\nstrcat(dst, src);\n");
    tripi_recall_rerank_hits(NULL, cat_q, strlen(cat_q), &hh3, NULL, &spr0, 1);
    CHECK(hh3.relevance_score < TRIPI_RECALL_DEFAULT_MIN_SCORE,
          "3-char word should not substring-match inside strcat (got %.3f)", hh3.relevance_score);

    const char *sub_q = "snap byte offset";
    TriPiRecallHit hh4 = make_hit(55, "csrc/tripi_recall_plan.c", 10, 120, 1, 5,
                                  "[csrc/tripi_recall_plan.c:L1-L5]\nsize_t tripi_utf8_snap_boundary(size_t byte_off);\n");
    tripi_recall_rerank_hits(NULL, sub_q, strlen(sub_q), &hh4, NULL, &spr0, 1);
    CHECK(hh4.relevance_score >= TRIPI_RECALL_DEFAULT_MIN_SCORE,
          "subtok match on snake_case (snap/byte) should exceed relevance floor (got %.3f)", hh4.relevance_score);

    /* Real single-hit exact symbol query must score well above TRIPI_RECALL_DEFAULT_MIN_SCORE */
    const char *realq = "Where is ZV3_INDEX_OK_616 defined?";
    TriPiRecallHit rh = make_hit(51, "kernel_notes.md", 0, 80, 1, 3,
                                 "[kernel_notes.md:L1-L3]\nThe Zhouyi V3 scheduler key is ZV3_INDEX_OK_616.\n");
    uint8_t fm1 = 1u;
    tripi_recall_rerank_hits(NULL, realq, strlen(realq), &rh, &fm1, NULL, 1);
    CHECK(rh.relevance_score >= TRIPI_RECALL_DEFAULT_MIN_SCORE,
          "single-hit exact symbol must exceed relevance floor (got %.3f)", rh.relevance_score);

    /* tripi_recall_pack_user_turn_ex populates sanitized comma-separated sources CSV */
    TriPiRecallHit hits[2];
    hits[0] = make_hit(60, "csrc/tripi_recall_plan.c", 100, 220, 10, 22,
                       "[csrc/tripi_recall_plan.c:L10-L22]\nint tripi_utf8_snap_boundary(void);\n");
    hits[1] = make_hit(61, "csrc/tripi_server.c\r\n", 10, 90, 5, 9,
                       "[csrc/tripi_server.c:L5-L9]\ntripi_utf8_snap_boundary();\n");
    char *merged = NULL;
    size_t mlen = 0;
    char csv[256];
    int rc = tripi_recall_pack_user_turn_ex(NULL, "tripi_utf8_snap_boundary", 24,
                                            hits, 2, 2048u, 0, NULL, NULL, false,
                                            &merged, &mlen, csv, sizeof(csv));
    CHECK(rc == 0 && merged != NULL, "pack_user_turn_ex failed");
    CHECK(strstr(csv, "csrc/tripi_recall_plan.c:L10-L22") != NULL &&
          strstr(csv, "csrc/tripi_server.c:L5-L9") != NULL &&
          strchr(csv, '\r') == NULL && strchr(csv, '\n') == NULL,
          "sources_csv unexpected or unsanitized: [%s]", csv);
    free(merged);
}

/* 10. R2 scope boundary in stitching + ep:: reserved prefix guard */
static void test_scope_stitch_isolation_and_ep_guard(void) {
    const char *q = "shared_symbol_xyz";
    TriPiRecallHit hits[3];
    /* Same doc_id & overlapping byte coordinates across repo, tenant A, and tenant B */
    hits[0] = make_hit(100, "shared.c", 10, 110, 1, 5, "[shared.c:L1-L5]\nint shared_symbol_xyz = 1; /* REPO */\n");
    hits[0].is_private = false;
    hits[0].scope_key[0] = '\0';

    hits[1] = make_hit(101, "shared.c", 60, 160, 4, 9, "[shared.c:L4-L9]\nint shared_symbol_xyz = 2; /* TENANT_A */\n");
    hits[1].is_private = true;
    snprintf(hits[1].scope_key, sizeof(hits[1].scope_key), "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa");

    hits[2] = make_hit(102, "shared.c", 90, 190, 6, 12, "[shared.c:L6-L12]\nint shared_symbol_xyz = 3; /* TENANT_B */\n");
    hits[2].is_private = true;
    snprintf(hits[2].scope_key, sizeof(hits[2].scope_key), "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb");

    TriPiRecallSpan *spans = NULL;
    int ns = 0;
    int rc = tripi_recall_stitch_and_distill(NULL, q, strlen(q), hits, 3, 4096u, &spans, &ns);
    CHECK(rc == 0 && ns == 3,
          "overlapping hits from different scopes MUST NOT stitch together (got rc=%d ns=%d)", rc, ns);
    if (rc == 0 && ns == 3) {
        CHECK(strstr(spans[0].text, "TENANT_A") == NULL && strstr(spans[0].text, "TENANT_B") == NULL,
              "repo span stitched private tenant text");
        CHECK(strstr(spans[1].text, "REPO") == NULL && strstr(spans[1].text, "TENANT_B") == NULL,
              "tenant A span stitched repo or tenant B text");
        CHECK(strstr(spans[2].text, "REPO") == NULL && strstr(spans[2].text, "TENANT_A") == NULL,
              "tenant B span stitched repo or tenant A text");
    }
    tripi_recall_spans_free(spans, ns);

    /* Scoped stitch filters out unauthorized scopes */
    TriPiRecallScope repo_sc = tripi_recall_scope_repo();
    spans = NULL;
    ns = 0;
    rc = tripi_recall_plan_stitch_and_distill_scoped(NULL, &repo_sc, q, strlen(q), hits, 3, 4096u, &spans, &ns);
    CHECK(rc == 0 && ns == 1 && !spans[0].is_private && strstr(spans[0].text, "REPO") != NULL,
          "repo scoped stitch must retain only repo hit (rc=%d ns=%d)", rc, ns);
    tripi_recall_spans_free(spans, ns);

    CHECK(tripi_recall_doc_id_has_reserved_ep("ep::turn1") &&
          tripi_recall_doc_id_has_reserved_ep("dir/EP::turn2") &&
          !tripi_recall_doc_id_has_reserved_ep("csrc/tripi_recall_plan.c"),
          "reserved ep:: prefix detection failed");
}

/* 11. Per-file diversity damping preserves rank #0, promotes corroborating files, and is deterministic */
static void test_rerank_per_file_diversity(void) {
    const char *q = "tripi_div_symbol_alpha";
    TriPiRecallHit h[5];
    h[0] = make_hit(201, "csrc/tripi_mod_a.c",   0, 100,  1, 10, "[csrc/tripi_mod_a.c:L1-L10]\ntripi_div_symbol_alpha();\n");
    h[1] = make_hit(202, "csrc/tripi_mod_a.c", 100, 200, 11, 20, "[csrc/tripi_mod_a.c:L11-L20]\ntripi_div_symbol_alpha();\n");
    h[2] = make_hit(203, "csrc/tripi_mod_a.c", 200, 300, 21, 30, "[csrc/tripi_mod_a.c:L21-L30]\ntripi_div_symbol_alpha();\n");
    h[3] = make_hit(204, "csrc/tripi_mod_a.c", 300, 400, 31, 40, "[csrc/tripi_mod_a.c:L31-L40]\ntripi_div_symbol_alpha();\n");
    h[4] = make_hit(205, "csrc/tripi_mod_b.c",   0, 100,  1, 10, "[csrc/tripi_mod_b.c:L1-L10]\ntripi_div_symbol_alpha();\n");
    uint8_t fm[5] = { 1, 1, 1, 1, 1 };
    int     sp[5] = { 0, 1, 2, 3, 4 };
    tripi_recall_rerank_hits(NULL, q, strlen(q), h, fm, sp, 5);

    /* Rank #0 stays best tripi_mod_a.c chunk (201) */
    CHECK(h[0].chunk_id == 201, "diversity must preserve rank #0 (got %lld)", (long long)h[0].chunk_id);
    /* Second distinct file (205) must rise ahead of 2nd/3rd/4th chunks of tripi_mod_a.c into top-2 */
    CHECK(h[1].chunk_id == 205, "corroborating file tripi_mod_b.c (205) must rise to rank #1 (got %lld)",
          (long long)h[1].chunk_id);
    /* Standalone relevance_score preserved identically for identical body evidence */
    CHECK(fabs(h[0].relevance_score - h[1].relevance_score) < 1e-9,
          "diversity must not mutate relevance_score (%.4f vs %.4f)",
          h[0].relevance_score, h[1].relevance_score);

    /* Permutation determinism */
    TriPiRecallHit hp[5];
    hp[0] = make_hit(204, "csrc/tripi_mod_a.c", 300, 400, 31, 40, "[csrc/tripi_mod_a.c:L31-L40]\ntripi_div_symbol_alpha();\n");
    hp[1] = make_hit(205, "csrc/tripi_mod_b.c",   0, 100,  1, 10, "[csrc/tripi_mod_b.c:L1-L10]\ntripi_div_symbol_alpha();\n");
    hp[2] = make_hit(202, "csrc/tripi_mod_a.c", 100, 200, 11, 20, "[csrc/tripi_mod_a.c:L11-L20]\ntripi_div_symbol_alpha();\n");
    hp[3] = make_hit(201, "csrc/tripi_mod_a.c",   0, 100,  1, 10, "[csrc/tripi_mod_a.c:L1-L10]\ntripi_div_symbol_alpha();\n");
    hp[4] = make_hit(203, "csrc/tripi_mod_a.c", 200, 300, 21, 30, "[csrc/tripi_mod_a.c:L21-L30]\ntripi_div_symbol_alpha();\n");
    int spp[5] = { 3, 4, 1, 0, 2 };
    tripi_recall_rerank_hits(NULL, q, strlen(q), hp, fm, spp, 5);
    for (int i = 0; i < 5; i++) {
        CHECK(hp[i].chunk_id == h[i].chunk_id,
              "diversity order mismatch at pos %d (%lld vs %lld)",
              i, (long long)hp[i].chunk_id, (long long)h[i].chunk_id);
    }
}

/* 12. Opt-in --recall-corpus-stats: default OFF, real tripi_stats_top_terms,
 *     explicit programmatic_lexical_counter tagging, persistence, scope isolation & budget shrinking */
static void test_opt_in_recall_corpus_stats(void) {
    /* 12a. Intent detector + top-K extraction */
    size_t k = 0u;
    CHECK(tripi_recall_query_wants_corpus_stats(
              "What are the top 5 most common words in this corpus?", 51u, &k) && k == 5u,
          "expected corpus-stats intent match with k=5 (got k=%zu)", k);
    CHECK(tripi_recall_query_wants_corpus_stats(
              "List the most frequent terms.", 29u, &k) && k == 10u,
          "expected default k=10 for most frequent terms (got k=%zu)", k);
    CHECK(tripi_recall_query_wants_corpus_stats(
              "Show word frequency counts for the indexed files", 48u, &k) && k == 10u,
          "expected word frequency intent match");
    CHECK(!tripi_recall_query_wants_corpus_stats(
              "Where is tripi_utf8_snap_boundary defined?", 42u, &k),
          "ordinary symbol lookup must NOT trigger corpus stats");

    /* 12b. Store default OFF fails closed with -EPERM */
    char db_dir[128];
    snprintf(db_dir, sizeof(db_dir), "/tmp/tripi_corpus_stats_unit_%ld", (long)getpid());
    TriPiRecallStore *rs = tripi_recall_store_open_ex(db_dir, NULL, "@self", true, 0, NULL);
    CHECK(rs != NULL, "failed to open @self recall store for corpus stats test");
    if (!rs) return;

    CHECK(!tripi_recall_store_corpus_stats_enabled(rs), "corpus stats MUST default to OFF");
    TriPiRecallCorpusStatsResult cstats;
    memset(&cstats, 0, sizeof(cstats));
    int rc = tripi_recall_store_query_corpus_stats(rs, NULL, 5u, false, true, 2u, &cstats);
    CHECK(rc == -EPERM, "query_corpus_stats must fail closed (-EPERM) when OFF (got %d)", rc);
    CHECK(tripi_recall_store_corpus_term_count(rs, NULL, "quartz", 6u) == 0u,
          "term_count must return 0 when OFF");

    /* 12c. Opt-in ON: ingest documents and verify real tripi_stats_top_terms ranking */
    rc = tripi_recall_store_set_corpus_stats(rs, true);
    CHECK(rc == 0 && tripi_recall_store_corpus_stats_enabled(rs),
          "enabling corpus stats failed (rc=%d)", rc);

    const char *doc1 =
        "The quartz engine runs quartz quartz quartz quartz on 12345 12345 12345 12345 12345.\n"
        "The cobalt scheduler runs cobalt cobalt cobalt with the and for.\n";
    const char *doc2 =
        "amber amber quartz cobalt scheduler scheduler\n";
    CHECK(tripi_recall_store_mutation_gen(NULL) == 0u, "mutation_gen(NULL) must return 0");
    uint64_t g0 = tripi_recall_store_mutation_gen(rs);
    CHECK(tripi_recall_store_ingest(rs, "doc1.txt", doc1, strlen(doc1), NULL, NULL, 200, 40) > 0,
          "doc1 ingest failed");
    uint64_t g1 = tripi_recall_store_mutation_gen(rs);
    CHECK(g1 > g0, "ingest must increment mutation_gen (%llu -> %llu)",
          (unsigned long long)g0, (unsigned long long)g1);
    CHECK(tripi_recall_store_ingest(rs, "doc2.txt", doc2, strlen(doc2), NULL, NULL, 200, 40) > 0,
          "doc2 ingest failed");
    uint64_t g2 = tripi_recall_store_mutation_gen(rs);
    CHECK(g2 > g1, "second ingest must increment mutation_gen (%llu -> %llu)",
          (unsigned long long)g1, (unsigned long long)g2);
    CHECK(tripi_recall_store_ingest(rs, "tmp_del.txt", "ephemeral token\n", 16u, NULL, NULL, 200, 40) > 0,
          "tmp_del ingest failed");
    uint64_t g3 = tripi_recall_store_mutation_gen(rs);
    CHECK(tripi_recall_store_delete_doc(rs, "tmp_del.txt") >= 1, "tmp_del delete failed");
    uint64_t g4 = tripi_recall_store_mutation_gen(rs);
    CHECK(g4 > g3, "delete_doc must increment mutation_gen (%llu -> %llu)",
          (unsigned long long)g3, (unsigned long long)g4);

    /* Exact term frequencies (quartz=6, cobalt=5, scheduler=3, amber=2, 12345=5) */
    CHECK(tripi_recall_store_corpus_term_count(rs, NULL, "quartz", 6u) == 6u,
          "expected quartz=6 (got %llu)",
          (unsigned long long)tripi_recall_store_corpus_term_count(rs, NULL, "quartz", 6u));
    CHECK(tripi_recall_store_corpus_term_count(rs, NULL, "cobalt", 6u) == 5u,
          "expected cobalt=5");
    CHECK(tripi_recall_store_corpus_term_count(rs, NULL, "scheduler", 9u) == 3u,
          "expected scheduler=3");

    /* Exclude numeric + stopwords: quartz(6) > cobalt(5) > scheduler(3) > amber(2) */
    rc = tripi_recall_store_query_corpus_stats(rs, NULL, 4u, false, true, 2u, &cstats);
    CHECK(rc == 0 && cstats.count == 4u, "expected 4 top terms (rc=%d count=%zu)", rc, cstats.count);
    CHECK(strcmp(cstats.mode, TRIPI_RECALL_CORPUS_STATS_MODE) == 0,
          "mode tag must be programmatic_lexical_counter (got %s)", cstats.mode);
    if (rc == 0 && cstats.count >= 4u) {
        CHECK(strcmp(cstats.terms[0].term, "quartz") == 0 && cstats.terms[0].freq == 6u,
              "rank 0 expected quartz:6, got %s:%llu",
              cstats.terms[0].term, (unsigned long long)cstats.terms[0].freq);
        CHECK(strcmp(cstats.terms[1].term, "cobalt") == 0 && cstats.terms[1].freq == 5u,
              "rank 1 expected cobalt:5, got %s:%llu",
              cstats.terms[1].term, (unsigned long long)cstats.terms[1].freq);
        CHECK(strcmp(cstats.terms[2].term, "scheduler") == 0 && cstats.terms[2].freq == 3u,
              "rank 2 expected scheduler:3, got %s:%llu",
              cstats.terms[2].term, (unsigned long long)cstats.terms[2].freq);
        CHECK(strcmp(cstats.terms[3].term, "amber") == 0 && cstats.terms[3].freq == 2u,
              "rank 3 expected amber:2, got %s:%llu",
              cstats.terms[3].term, (unsigned long long)cstats.terms[3].freq);
    }

    /* 12d. Pack corpus stats turn: explicit provenance tags + budget shrinking */
    char *merged = NULL;
    size_t mlen = 0u;
    char csv[256] = {0};
    const char *q = "What are the top 4 most common words?";
    rc = tripi_recall_pack_corpus_stats_turn(
        &cstats, q, strlen(q), 2048u, 0, NULL, NULL, &merged, &mlen, csv, sizeof(csv));
    CHECK(rc == 0 && merged != NULL && mlen > 0u, "pack_corpus_stats_turn failed");
    if (merged) {
        CHECK(strstr(merged, "<tripi_recall>") != NULL &&
              strstr(merged, "mode=\"programmatic_lexical_counter\"") != NULL &&
              strstr(merged, "distinct_from_llm_aggregation=\"true\"") != NULL &&
              strstr(merged, "source=\"tripi_stats_top_terms\"") != NULL &&
              strstr(merged, "1. quartz: 6") != NULL,
              "packed corpus stats missing explicit provenance or top term: %s", merged);
        CHECK(strcmp(csv, "programmatic_lexical_counter:corpus_stats") == 0,
              "unexpected sources_csv: [%s]", csv);
        free(merged);
    }

    /* Tight token budget: shrinks term list or cleanly omits without overflowing */
    MockTokCtx tight = { 490, 2u, 0 };
    merged = NULL;
    mlen = 0u;
    rc = tripi_recall_pack_corpus_stats_turn(
        &cstats, q, strlen(q), 2048u, 500, mock_count_toks, &tight, &merged, &mlen, csv, sizeof(csv));
    CHECK(rc == 0 && merged == NULL && mlen == 0u,
          "ultra-tight corpus stats pack must omit cleanly instead of overflowing");
    tripi_recall_corpus_stats_result_free(&cstats);

    /* 12e. Scope isolation: private scope terms MUST NOT leak into repo corpus stats */
    TriPiRecallScope sc_a;
    CHECK(tripi_recall_scope_init_conversation(&sc_a, "tenant_alpha", "conv_1", false) == 0,
          "init private scope failed");
    const char *priv_doc = "secret_obsidian secret_obsidian secret_obsidian secret_obsidian\n";
    CHECK(tripi_recall_plan_ingest_scoped(rs, &sc_a, "priv.txt", priv_doc, strlen(priv_doc),
                                          NULL, NULL, 200, 40) > 0,
          "private scoped ingest failed");
    CHECK(tripi_recall_store_corpus_term_count(rs, NULL, "secret_obsidian", 15u) == 0u,
          "private scope term leaked into repo corpus stats!");
    CHECK(tripi_recall_store_corpus_term_count(rs, &sc_a, "secret_obsidian", 15u) == 4u,
          "private scope corpus stats missing expected term count");

    /* 12f. Persistence round-trip via tripi_corpus_stats.bin */
    CHECK(tripi_recall_store_sync(rs) == 0, "sync failed");
    tripi_recall_store_close(rs);

    rs = tripi_recall_store_open_ex(db_dir, NULL, "@self", false, 0, NULL);
    CHECK(rs != NULL, "reopen failed");
    if (rs) {
        CHECK(!tripi_recall_store_corpus_stats_enabled(rs),
              "reopened store must still default OFF until opted in");
        CHECK(tripi_recall_store_set_corpus_stats(rs, true) == 0, "re-enable corpus stats failed");
        CHECK(tripi_recall_store_corpus_term_count(rs, NULL, "quartz", 6u) == 6u,
              "persisted quartz frequency mismatch after reopen (got %llu)",
              (unsigned long long)tripi_recall_store_corpus_term_count(rs, NULL, "quartz", 6u));
        tripi_recall_store_close(rs);
    }
    /* Cleanup temp directory */
    char cmd[256];
    snprintf(cmd, sizeof(cmd), "rm -rf %s", db_dir);
    if (system(cmd) != 0) {}
}

/* 13. ToolArchive R1 long tool_name (4096B), R8.6 classifier, R8.8 path norm & S1 path_within_root */
static void test_tool_archive_remediation_and_path_confinement(void) {
    /* 13a. R1: 4096-byte tool_name in SUMMARY and STAGE0_STUB must never overflow heap buffer */
    TriPiToolArchive *arc = tripi_tool_archive_create(16u, 65536u, 32u, 256u);
    CHECK(arc != NULL, "create archive for R1");
    if (arc) {
        char long_tool[4097];
        memset(long_tool, 't', 4096u);
        long_tool[4096] = '\0';

        char payload[256];
        snprintf(payload, sizeof(payload),
                 "line1_alpha\nERROR: long tool name sentinel\nline3_beta\nline4_gamma\nline5_delta\n");

        TriPiRecallScope sc = tripi_recall_scope_repo();
        TriPiToolCompressResult cr;
        int rc = tripi_tool_archive_compress_scoped_ex(
            arc, &sc, NULL, NULL, NULL, long_tool, "ERROR", payload, strlen(payload), NULL, &cr);
        CHECK(rc == 0, "R1: SUMMARY compress with 4096B tool_name failed rc=%d", rc);
        CHECK(cr.was_compressed && cr.compressed_text != NULL, "R1: SUMMARY compressed");
        CHECK(cr.compressed_bytes == strlen(cr.compressed_text) && cr.compressed_bytes < 256u + 512u,
              "R1: SUMMARY comp_bytes=%zu strictly bounded < scap (%u)",
              cr.compressed_bytes, 256u + 512u);
        CHECK(strlen(cr.tool_name) == 63u, "R1: tool_name bounded to 63B (got %zu)", strlen(cr.tool_name));
        tripi_tool_compress_free(&cr);

        TriPiToolCompressOptions s0;
        memset(&s0, 0, sizeof(s0));
        s0.mode = TRIPI_TOOL_COMPRESS_STAGE0_STUB;
        s0.force_stub_below_threshold = true;
        s0.source_path_opt = "./src//sub/../mod.c";
        rc = tripi_tool_archive_compress_scoped_ex(
            arc, &sc, NULL, NULL, NULL, long_tool, NULL, payload, strlen(payload), &s0, &cr);
        CHECK(rc == 0, "R1: STAGE0_STUB compress with 4096B tool_name failed rc=%d", rc);
        CHECK(cr.was_compressed && cr.compressed_text != NULL &&
              cr.compressed_bytes == strlen(cr.compressed_text) && cr.compressed_bytes < 512u,
              "R1: STAGE0_STUB comp_bytes=%zu strictly bounded < 512", cr.compressed_bytes);
        CHECK(strcmp(cr.source_path, "src/mod.c") == 0,
              "R8.8: source_path lexically normalized to 'src/mod.c' (got '%s')", cr.source_path);
        tripi_tool_compress_free(&cr);
        tripi_tool_archive_destroy(arc);
    }

    /* 13b. R8.6: Token-boundary tool-name classifier (no false substring matches!) */
    CHECK(tripi_tool_obs_type_infer("latest_file") == TRIPI_TOOL_OBS_EXEC,
          "R8.6: latest_file must NOT match 'test'");
    CHECK(tripi_tool_obs_type_infer("credit_check") == TRIPI_TOOL_OBS_EXEC,
          "R8.6: credit_check must NOT match 'edit'");
    CHECK(tripi_tool_obs_type_infer("thread_dump") == TRIPI_TOOL_OBS_EXEC,
          "R8.6: thread_dump must NOT match 'read'");
    CHECK(tripi_tool_obs_type_infer("contest_runner") == TRIPI_TOOL_OBS_EXEC,
          "R8.6: contest_runner must NOT match 'test'");
    CHECK(tripi_tool_obs_type_infer("mindfall_get") == TRIPI_TOOL_OBS_READ,
          "R8.6: mindfall_get preserved as READ");
    CHECK(tripi_tool_obs_type_infer("mcp__mindfall_get") == TRIPI_TOOL_OBS_READ,
          "R8.6: mcp__mindfall_get preserved as READ");
    CHECK(tripi_tool_obs_type_infer("open_file") == TRIPI_TOOL_OBS_READ &&
          tripi_tool_obs_type_infer("get_file") == TRIPI_TOOL_OBS_READ &&
          tripi_tool_obs_type_infer("read_file") == TRIPI_TOOL_OBS_READ,
          "R8.6: read aliases preserved");
    CHECK(tripi_tool_obs_type_infer("run_test") == TRIPI_TOOL_OBS_TEST &&
          tripi_tool_obs_type_infer("pytest") == TRIPI_TOOL_OBS_TEST &&
          tripi_tool_obs_type_infer("cargo-clippy") == TRIPI_TOOL_OBS_TEST,
          "R8.6: test aliases preserved");
    CHECK(tripi_tool_obs_type_infer("edit_file") == TRIPI_TOOL_OBS_EDIT &&
          tripi_tool_obs_type_infer("apply_patch") == TRIPI_TOOL_OBS_EDIT &&
          tripi_tool_obs_type_infer("file.write") == TRIPI_TOOL_OBS_EDIT,
          "R8.6: edit aliases preserved");
    CHECK(tripi_tool_obs_type_infer("ripgrep") == TRIPI_TOOL_OBS_SEARCH &&
          tripi_tool_obs_type_infer("rg") == TRIPI_TOOL_OBS_SEARCH &&
          tripi_tool_obs_type_infer("code:search") == TRIPI_TOOL_OBS_SEARCH,
          "R8.6: search aliases preserved");

    /* 13b-2. V6: camelCase lower->upper boundary detection (persistent READ/EDIT, ephemeral SEARCH/TEST,
     *            while keeping all-lowercase substrings like latest_file / credit_check / latestFile safe!) */
    CHECK(tripi_tool_obs_type_infer("readFile") == TRIPI_TOOL_OBS_READ &&
          tripi_tool_inval_class_default(tripi_tool_obs_type_infer("readFile")) == TRIPI_TOOL_INVAL_PERSISTENT_WORKSPACE,
          "V6: readFile -> persistent READ");
    CHECK(tripi_tool_obs_type_infer("ReadFile") == TRIPI_TOOL_OBS_READ &&
          tripi_tool_obs_type_infer("mcp__readFile") == TRIPI_TOOL_OBS_READ &&
          tripi_tool_obs_type_infer("viewDocument") == TRIPI_TOOL_OBS_READ,
          "V6: ReadFile/mcp__readFile/viewDocument -> READ");
    CHECK(tripi_tool_obs_type_infer("editFile") == TRIPI_TOOL_OBS_EDIT &&
          tripi_tool_obs_type_infer("writeFile") == TRIPI_TOOL_OBS_EDIT &&
          tripi_tool_obs_type_infer("applyPatch") == TRIPI_TOOL_OBS_EDIT &&
          tripi_tool_obs_type_infer("fileEditTool") == TRIPI_TOOL_OBS_EDIT &&
          tripi_tool_inval_class_default(tripi_tool_obs_type_infer("editFile")) == TRIPI_TOOL_INVAL_PERSISTENT_WORKSPACE &&
          tripi_tool_inval_class_default(tripi_tool_obs_type_infer("writeFile")) == TRIPI_TOOL_INVAL_PERSISTENT_WORKSPACE,
          "V6: editFile/writeFile/applyPatch/fileEditTool -> persistent EDIT");
    CHECK(tripi_tool_obs_type_infer("searchCode") == TRIPI_TOOL_OBS_SEARCH &&
          tripi_tool_obs_type_infer("codeSearch") == TRIPI_TOOL_OBS_SEARCH &&
          tripi_tool_inval_class_default(tripi_tool_obs_type_infer("searchCode")) == TRIPI_TOOL_INVAL_EPHEMERAL_SNAPSHOT,
          "V6: searchCode/codeSearch -> ephemeral SEARCH");
    CHECK(tripi_tool_obs_type_infer("runTests") == TRIPI_TOOL_OBS_TEST &&
          tripi_tool_obs_type_infer("runTest") == TRIPI_TOOL_OBS_TEST &&
          tripi_tool_obs_type_infer("runLinter") == TRIPI_TOOL_OBS_TEST &&
          tripi_tool_inval_class_default(tripi_tool_obs_type_infer("runTests")) == TRIPI_TOOL_INVAL_EPHEMERAL_SNAPSHOT,
          "V6: runTests/runTest/runLinter -> ephemeral TEST");
    CHECK(tripi_tool_obs_type_infer("latestFile") == TRIPI_TOOL_OBS_EXEC &&
          tripi_tool_obs_type_infer("LATEST_FILE") == TRIPI_TOOL_OBS_EXEC &&
          tripi_tool_obs_type_infer("creditCheck") == TRIPI_TOOL_OBS_EXEC &&
          tripi_tool_obs_type_infer("CREDIT_CHECK") == TRIPI_TOOL_OBS_EXEC &&
          tripi_tool_obs_type_infer("threadDump") == TRIPI_TOOL_OBS_EXEC &&
          tripi_tool_obs_type_infer("contestRunner") == TRIPI_TOOL_OBS_EXEC,
          "V6: latestFile/LATEST_FILE/creditCheck/threadDump/contestRunner remain EXEC (no false positives)");

    /* 13c. S1 helper: tripi_recall_path_within_root (realpath + strict '/' containment) */
    char base[128];
    snprintf(base, sizeof(base), "/tmp/tripi_s1_root_%ld", (long)getpid());
    char cmd[512];
    snprintf(cmd, sizeof(cmd), "rm -rf %s %s2", base, base);
    if (system(cmd) != 0) {}

    char root_dir[160], sib_dir[160], sub_dir[192], in_file[224], out_file[224];
    char link_in[224], link_out[224];
    snprintf(root_dir, sizeof(root_dir), "%s", base);
    snprintf(sib_dir,  sizeof(sib_dir),  "%s2", base);
    snprintf(sub_dir,  sizeof(sub_dir),  "%s/sub", root_dir);
    snprintf(in_file,  sizeof(in_file),  "%s/ok.txt", sub_dir);
    snprintf(out_file, sizeof(out_file), "%s/secret.txt", sib_dir);
    snprintf(link_in,  sizeof(link_in),  "%s/link_in", root_dir);
    snprintf(link_out, sizeof(link_out), "%s/link_out", root_dir);

    CHECK(mkdir(root_dir, 0755) == 0 && mkdir(sib_dir, 0755) == 0 && mkdir(sub_dir, 0755) == 0,
          "S1: mkdir test dirs");
    FILE *f1 = fopen(in_file, "wb");
    if (f1) { fputs("ok\n", f1); fclose(f1); }
    FILE *f2 = fopen(out_file, "wb");
    if (f2) { fputs("secret\n", f2); fclose(f2); }
    CHECK(symlink(in_file, link_in) == 0 && symlink(out_file, link_out) == 0,
          "S1: create inside/outside symlinks");

    char resolved[512];
    CHECK(tripi_recall_path_within_root(NULL, ".", resolved, sizeof(resolved)) == -EINVAL,
          "S1: NULL root rejected");
    CHECK(tripi_recall_path_within_root(root_dir, NULL, resolved, sizeof(resolved)) == 0,
          "S1: NULL cand resolves to root");
    CHECK(tripi_recall_path_within_root(root_dir, ".", resolved, sizeof(resolved)) == 0,
          "S1: '.' resolves to root");
    CHECK(tripi_recall_path_within_root(root_dir, "./sub//ok.txt", resolved, sizeof(resolved)) == 0 &&
          strstr(resolved, "/sub/ok.txt") != NULL,
          "S1: relative nested file contained (got '%s')", resolved);
    CHECK(tripi_recall_path_within_root(root_dir, in_file, resolved, sizeof(resolved)) == 0,
          "S1: absolute path inside root contained");
    CHECK(tripi_recall_path_within_root(root_dir, "link_in", resolved, sizeof(resolved)) == 0,
          "S1: symlink pointing inside root contained");
    CHECK(tripi_recall_path_within_root(root_dir, "link_out", resolved, sizeof(resolved)) == -EACCES,
          "S1: symlink escaping root rejected -EACCES");
    CHECK(tripi_recall_path_within_root(root_dir, out_file, resolved, sizeof(resolved)) == -EACCES,
          "S1: sibling prefix /tmp/...2 rejected -EACCES");
    CHECK(tripi_recall_path_within_root(root_dir, "../", resolved, sizeof(resolved)) == -EACCES,
          "S1: parent '..' escape rejected -EACCES");
    CHECK(tripi_recall_path_within_root(root_dir, "does_not_exist.txt", resolved, sizeof(resolved)) == -ENOENT,
          "S1: missing target rejected -ENOENT");
    CHECK(tripi_recall_path_within_root(root_dir, "sub/ok.txt", resolved, 4u) == -ENAMETOOLONG,
          "S1: tiny output buffer rejected -ENAMETOOLONG");

    if (system(cmd) != 0) {}
}

/* 14. Opt-in MongrelDB 0.71.0 in-engine BM25 (MDB_INDEX_BM25 + mongreldb_table_search_v2):
 *     default OFF, col 8 population, v1 vs v2 dispatch, UTF-8 sanitization, restart persistence,
 *     and scoped private partition propagation. */
static void test_opt_in_recall_bm25(void) {
    g_stub_bm25_idx_v4_calls = 0;
    g_stub_col8_rows         = 0;
    g_stub_search_v1_calls   = 0;
    g_stub_search_v2_calls   = 0;

    char db_dir[128];
    snprintf(db_dir, sizeof(db_dir), "/tmp/tripi_bm25_unit_%ld", (long)getpid());
    TriPiRecallStore *rs = tripi_recall_store_open_ex(db_dir, NULL, "@self", true, 0, NULL);
    CHECK(rs != NULL, "BM25: failed to open @self store");
    if (!rs) return;

    CHECK(g_stub_bm25_idx_v4_calls == 1,
          "BM25: new 0.71.0 store must register MDB_INDEX_BM25 via add_index_v4 (got %d)",
          g_stub_bm25_idx_v4_calls);
    CHECK(tripi_recall_store_has_bm25_index(rs), "BM25: has_bm25_index must be true on new 0.71.0 store");
    CHECK(!tripi_recall_store_bm25_enabled(rs), "BM25: MUST default to OFF");

    const char *doc = "MongrelDB 0.71.0 adds native in-engine BM25 alongside Sparse and HNSW.\n";
    CHECK(tripi_recall_store_ingest(rs, "bm25.txt", doc, strlen(doc), NULL, NULL, 400, 40) > 0,
          "BM25: ingest failed");
    CHECK(g_stub_col8_rows > 0, "BM25: ingest must populate col 8 bm25_text (got %d)", g_stub_col8_rows);

    /* Default OFF query must use v1 mongreldb_table_search, NEVER v2 */
    TriPiRecallHit *hits = NULL;
    int nh = 0;
    int rc = tripi_recall_store_query(rs, "native bm25 engine", 18u, 4, false, &hits, &nh);
    CHECK(rc == 0, "BM25: default OFF query failed (rc=%d)", rc);
    CHECK(g_stub_search_v1_calls == 1 && g_stub_search_v2_calls == 0,
          "BM25: default OFF must call search v1 only (v1=%d v2=%d)",
          g_stub_search_v1_calls, g_stub_search_v2_calls);
    tripi_recall_hits_free(hits, nh);

    /* Weight validation */
    CHECK(tripi_recall_store_set_bm25_weight(rs, 0.0) == -EINVAL &&
          tripi_recall_store_set_bm25_weight(rs, -1.0) == -EINVAL &&
          tripi_recall_store_set_bm25_weight(rs, NAN) == -EINVAL &&
          tripi_recall_store_set_bm25_weight(rs, 101.0) == -EINVAL,
          "BM25: invalid weights must fail with -EINVAL");
    CHECK(tripi_recall_store_set_bm25_weight(rs, 0.75) == 0, "BM25: valid weight 0.75 rejected");

    /* Opt-in ON: query routes through mongreldb_table_search_v2 with Sparse + BM25 RRF */
    CHECK(tripi_recall_store_set_bm25(rs, true) == 0 && tripi_recall_store_bm25_enabled(rs),
          "BM25: enabling opt-in BM25 failed");
    const uint8_t dirty_q[] = { 'b', 'm', '2', '5', '\0', 0xFFu, 'q', 'u', 'e', 'r', 'y' };
    hits = NULL; nh = 0;
    rc = tripi_recall_store_query(rs, (const char *)dirty_q, sizeof(dirty_q), 4, false, &hits, &nh);
    CHECK(rc == 0, "BM25: opt-in ON query failed (rc=%d)", rc);
    CHECK(g_stub_search_v1_calls == 1 && g_stub_search_v2_calls == 1,
          "BM25: opt-in ON must route through search_v2 (v1=%d v2=%d)",
          g_stub_search_v1_calls, g_stub_search_v2_calls);
    CHECK(g_stub_v2_had_sparse == 1 && g_stub_v2_had_bm25 == 1 &&
          fabs(g_stub_v2_bm25_weight - 0.75) < 1e-9,
          "BM25: search_v2 must include sparse + bm25 at weight 0.75 (sp=%d bm=%d w=%.2f)",
          g_stub_v2_had_sparse, g_stub_v2_had_bm25, g_stub_v2_bm25_weight);
    CHECK(strcmp(g_stub_v2_bm25_query, "bm25  query") == 0 &&
          is_valid_utf8(g_stub_v2_bm25_query, strlen(g_stub_v2_bm25_query)),
          "BM25: query must be UTF-8/NUL sanitized (got '%s')", g_stub_v2_bm25_query);
    tripi_recall_hits_free(hits, nh);

    /* Private scoped partition inherits bm25_enabled & bm25_weight */
    TriPiRecallScope sc;
    CHECK(tripi_recall_scope_init_conversation(&sc, "tenant_bm25", "conv_1", false) == 0,
          "BM25: init scope failed");
    CHECK(tripi_recall_plan_ingest_scoped(rs, &sc, "priv.txt", "private bm25 note\n", 18u,
                                          NULL, NULL, 200, 40) > 0,
          "BM25: private ingest failed");
    hits = NULL; nh = 0;
    rc = tripi_recall_plan_query_scoped(rs, &sc, "private bm25", 12u, 4, false, &hits, &nh);
    CHECK(rc == 0 && g_stub_search_v2_calls == 2 && g_stub_v2_had_bm25 == 1,
          "BM25: scoped partition must inherit opt-in BM25 (rc=%d v2=%d bm=%d)",
          rc, g_stub_search_v2_calls, g_stub_v2_had_bm25);
    tripi_recall_hits_free(hits, nh);

    /* Toggle back OFF restores v1 search */
    CHECK(tripi_recall_store_set_bm25(rs, false) == 0 && !tripi_recall_store_bm25_enabled(rs),
          "BM25: disabling BM25 failed");
    hits = NULL; nh = 0;
    rc = tripi_recall_store_query(rs, "after toggle off", 16u, 4, false, &hits, &nh);
    CHECK(rc == 0 && g_stub_search_v1_calls == 2 && g_stub_search_v2_calls == 2,
          "BM25: toggled OFF must revert to search v1 (v1=%d v2=%d)",
          g_stub_search_v1_calls, g_stub_search_v2_calls);
    tripi_recall_hits_free(hits, nh);

    /* Sync, close, reopen: TRM1 v2 preserves has_bm25_index=true while defaulting bm25_enabled=false */
    CHECK(tripi_recall_store_sync(rs) == 0, "BM25: sync failed");
    tripi_recall_store_close(rs);

    rs = tripi_recall_store_open_ex(db_dir, NULL, "@self", false, 0, NULL);
    CHECK(rs != NULL, "BM25: reopen failed");
    if (rs) {
        CHECK(tripi_recall_store_has_bm25_index(rs),
              "BM25: reopen must preserve has_bm25_index via TRM1 v2");
        CHECK(!tripi_recall_store_bm25_enabled(rs),
              "BM25: reopen must STILL default bm25_enabled to OFF");
        CHECK(tripi_recall_store_set_bm25(rs, true) == 0 && tripi_recall_store_bm25_enabled(rs),
              "BM25: re-enabling after reopen failed");
        tripi_recall_store_close(rs);
    }

    char rm_cmd[256];
    snprintf(rm_cmd, sizeof(rm_cmd), "rm -rf %s", db_dir);
    if (system(rm_cmd) != 0) {}
}

int main(void) {
    test_rank_restoration_and_corroboration();
    test_strict_max_chars_and_rank_weights();
    test_long_line_skip_not_early_break();
    test_utf8_single_line_truncation();
    test_token_budget_shrinking_and_bounded_fallback();
    test_parse_chunk_header_fallback();
    test_rerank_multi_signal_and_doc_boost();
    test_embed_hash_subword_similarity();
    test_relevance_floor_and_sources_csv();
    test_scope_stitch_isolation_and_ep_guard();
    test_rerank_per_file_diversity();
    test_opt_in_recall_corpus_stats();
    test_tool_archive_remediation_and_path_confinement();
    test_opt_in_recall_bm25();

    if (g_fail == 0) {
        printf("PASS: test_recall_pack_unit (%d checks)\n", g_pass);
        return 0;
    }
    fprintf(stderr, "FAIL: test_recall_pack_unit (%d passed, %d failed)\n", g_pass, g_fail);
    return 1;
}
