/*
 * tripi_recall_plan.h - Pure-C Cortex-A520 MongrelDB v0.70.4 Recall, Coordinate Stitcher,
 *                       Corpus-IDF Distillation, ToolOutputArchive & HNSW Embedder.
 */
#ifndef TRIPI_RECALL_PLAN_H
#define TRIPI_RECALL_PLAN_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_pld.h"
#include "tripi_tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int64_t  chunk_id;
    int64_t  pos_start;
    int64_t  pos_end;
    char     doc_id[128];
    int64_t  src_byte_start;
    int64_t  src_byte_end;
    int64_t  src_char_start;
    int64_t  src_char_end;
    int32_t  src_line_start;  /* 1-based inclusive */
    int32_t  src_line_end;    /* 1-based inclusive */
    char    *text;
    size_t   text_len;
    int32_t *token_ids;
    int32_t  n_tokens;
} TriPiRecallHit;

typedef struct {
    char     doc_id[128];
    int64_t  pos_start;
    int64_t  pos_end;
    int64_t  src_byte_start;
    int64_t  src_byte_end;
    int64_t  src_char_start;
    int64_t  src_char_end;
    int32_t  src_line_start;
    int32_t  src_line_end;
    double   idf_score;
    char    *text;
    size_t   text_len;
} TriPiRecallSpan;

typedef struct TriPiRecallStore TriPiRecallStore;
typedef struct TriPiToolArchive TriPiToolArchive;

/* Exact UTF-8 coordinate conversion helpers (zero mid-codepoint splits) */
size_t tripi_utf8_byte_to_char(const char *s, size_t byte_len, size_t byte_off);
size_t tripi_utf8_char_to_byte(const char *s, size_t byte_len, size_t char_off);
size_t tripi_utf8_snap_boundary(const char *s, size_t byte_len, size_t byte_off);

/* Deterministic 128-dim L2-normalized dense embedding (char-trigram + word-hash, or GGUF embd) */
void   tripi_recall_embed_hash(const char *text, size_t len, float *out_vec, int dim);

/* Open or create a MongrelDB v0.70.4 recall store at db_dir.
 * embed_dim: 0 = sparse+FM only, >0 (e.g. 128) = enable HNSW vector column + hybrid RRF.
 */
TriPiRecallStore *tripi_recall_store_open_ex(
    const char *db_dir,
    const char *lib_dir,
    const char *mongrel_lib_path,
    bool overwrite,
    int embed_dim,
    const char *embed_gguf_path
);
TriPiRecallStore *tripi_recall_store_open(
    const char *db_dir,
    const char *lib_dir,
    const char *mongrel_lib_path,
    bool overwrite
);
void tripi_recall_store_close(TriPiRecallStore *rs);

uint64_t tripi_recall_store_chunk_count(TriPiRecallStore *rs);
int      tripi_recall_store_embed_dim(const TriPiRecallStore *rs);
int      tripi_recall_store_build_info(TriPiRecallStore *rs, char *out, size_t out_cap);

/* Chunk UTF-8 text preserving exact original source byte/char/line coordinates,
 * update corpus-IDF stats, bulk-load into MongrelDB on A520 cores, and optionally prime L2 PLD.
 */
int tripi_recall_store_ingest(
    TriPiRecallStore *rs,
    const char *doc_id,
    const char *text,
    size_t text_len,
    const TriPiTokenizer *tok,
    TriPiPld *pld_opt,
    int chunk_chars,
    int overlap_chars
);

/* Query MongrelDB using Sparse BM25 (+ FM-index exact substring + optional HNSW hybrid RRF). */
int tripi_recall_store_query(
    TriPiRecallStore *rs,
    const char *query,
    size_t query_len,
    int top_k,
    bool allow_fm,
    TriPiRecallHit **out_hits,
    int *out_n_hits
);
void tripi_recall_hits_free(TriPiRecallHit *hits, int n_hits);

/* Stitch overlapping/adjacent retrieved hits by source coordinates and distill lines via corpus-IDF
 * within max_chars budget, returning stitched spans with preserved original byte/char/line coords.
 */
int tripi_recall_stitch_and_distill(
    TriPiRecallStore *rs,
    const char *query,
    size_t query_len,
    const TriPiRecallHit *hits,
    int n_hits,
    size_t max_chars,
    TriPiRecallSpan **out_spans,
    int *out_n_spans
);
void tripi_recall_spans_free(TriPiRecallSpan *spans, int n_spans);

/* ============================================================================
 * Pure-C ToolOutputArchive (/v1/recall/compress & /v1/recall/range)
 * ============================================================================ */
typedef struct {
    char     archive_id[40];
    char     tool_name[64];
    int32_t  original_lines;
    size_t   original_bytes;
    size_t   original_chars;
    size_t   compressed_bytes;
    bool     was_compressed;
    int      ingested_chunks;
    char    *compressed_text;   /* caller frees via tripi_tool_compress_free */
} TriPiToolCompressResult;

typedef struct {
    char     archive_id[40];
    int32_t  start_line;        /* 1-based inclusive */
    int32_t  end_line;          /* 1-based inclusive */
    int32_t  total_lines;
    size_t   src_byte_start;
    size_t   src_byte_end;
    size_t   src_char_start;
    size_t   src_char_end;
    char    *text;              /* caller frees via tripi_tool_range_free */
    size_t   text_len;
} TriPiToolRangeResult;

TriPiToolArchive *tripi_tool_archive_create(size_t max_entries, size_t max_bytes,
                                            size_t compress_threshold_chars, size_t max_summary_chars);
void              tripi_tool_archive_destroy(TriPiToolArchive *arc);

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
);
void tripi_tool_compress_free(TriPiToolCompressResult *res);

int tripi_tool_archive_range(
    TriPiToolArchive *arc,
    const char *archive_id,
    int32_t start_line,
    int32_t end_line,
    TriPiToolRangeResult *out
);
void tripi_tool_range_free(TriPiToolRangeResult *res);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_RECALL_PLAN_H */
