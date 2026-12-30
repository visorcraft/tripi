/*
 * tripi_recall.h - Public C11 API for libtripi_recall (Cortex-A520 MongrelDB
 *                  v0.71.0 fast recall & corpus lexical term statistics).
 *
 * Self-contained header installed under <prefix>/include/tripi/tripi_recall.h.
 */
#ifndef TRIPI_RECALL_H
#define TRIPI_RECALL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility push(default)
#endif

#define TRIPI_RECALL_ABI_VERSION 0x00010000u

typedef struct mongreldb_table  mongreldb_table_t;
typedef struct tripi_recall_ctx tripi_recall_ctx_t;
typedef struct tripi_stats      tripi_stats_t;

typedef struct tripi_recall_result {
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
} tripi_recall_result_t;

typedef struct tripi_term_result {
    size_t    count;
    uint64_t  total_terms;
    uint64_t  distinct_terms;
    char     *text_buf;
    uint64_t *text_offs;
    uint64_t *text_lens;
    uint64_t *freqs;
} tripi_term_result_t;

/* DSO ABI version handshake (checked by tripi_bind_recall_ops). */
uint32_t tripi_recall_abi_version(void);

/* Recall context lifecycle & optional R2 scope binding. */
tripi_recall_ctx_t *tripi_recall_init(const char *libmongreldb_path);
tripi_recall_ctx_t *tripi_recall_init_scoped(const char *libmongreldb_path, const char *scope_key);
const char         *tripi_recall_ctx_scope_key(const tripi_recall_ctx_t *ctx);
int32_t             tripi_recall_ctx_has_bm25(const tripi_recall_ctx_t *ctx);
void                tripi_recall_free(tripi_recall_ctx_t *ctx);

/* Document-frequency (DF) BM25 state management & persistence helpers. */
void     tripi_recall_reset_df(tripi_recall_ctx_t *ctx);
uint32_t tripi_recall_term_df(tripi_recall_ctx_t *ctx, uint32_t term_hash);
uint64_t tripi_recall_doc_count(tripi_recall_ctx_t *ctx);
int32_t  tripi_recall_df_batch(
    tripi_recall_ctx_t *ctx,
    const uint32_t *hashes,
    size_t count,
    uint32_t *out_df,
    uint64_t *out_docs
);
size_t tripi_recall_export_df(
    tripi_recall_ctx_t *ctx,
    uint64_t *out_docs,
    uint32_t *out_keys,
    uint32_t *out_vals,
    size_t cap
);
int32_t tripi_recall_import_df(
    tripi_recall_ctx_t *ctx,
    uint64_t docs,
    const uint32_t *keys,
    const uint32_t *vals,
    size_t count
);

/* Bulk ingest & query APIs (unscoped repo partition and scoped tenant/conversation partition). */
int32_t tripi_recall_bulk_load_flat(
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
);

int32_t tripi_recall_bulk_load_scoped(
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
);

int32_t tripi_recall_bulk_load_flat_v2(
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
);

int32_t tripi_recall_bulk_load_scoped_v2(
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
);

void tripi_recall_result_free(tripi_recall_result_t *r);

tripi_recall_result_t *tripi_recall_query_flat_ex(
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
);

tripi_recall_result_t *tripi_recall_query_scoped_ex(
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
);

tripi_recall_result_t *tripi_recall_query_flat(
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
);

tripi_recall_result_t *tripi_recall_query_flat_v2(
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
);

tripi_recall_result_t *tripi_recall_query_scoped_v2(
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
);

/* Corpus lexical term-frequency counter API. */
tripi_stats_t *tripi_stats_create(void);
tripi_stats_t *tripi_stats_create_scoped(const char *scope_key);
const char    *tripi_stats_scope_key(const tripi_stats_t *st);
void           tripi_stats_reset(tripi_stats_t *st);
void           tripi_stats_free(tripi_stats_t *st);
int32_t        tripi_stats_ingest_utf8(
    tripi_stats_t *st,
    const uint8_t *text,
    size_t len,
    int end_of_doc
);
int32_t tripi_stats_import_counts(
    tripi_stats_t *st,
    const uint8_t *text_buf,
    size_t text_buf_len,
    const uint64_t *offs,
    const uint64_t *lens,
    const uint64_t *freqs,
    size_t count
);
uint64_t tripi_stats_term_count(const tripi_stats_t *st, const uint8_t *term, size_t len);
void     tripi_stats_summary(const tripi_stats_t *st, uint64_t *out_total, uint64_t *out_distinct);
void     tripi_stats_result_free(tripi_term_result_t *res);
tripi_term_result_t *tripi_stats_top_terms(
    const tripi_stats_t *st,
    size_t k,
    int include_numeric,
    int exclude_stopwords,
    size_t min_len
);

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility pop
#endif

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_RECALL_H */
