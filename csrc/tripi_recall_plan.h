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
    double   relevance_score; /* evidence score from tripi_recall_rerank_hits (excl. constant sp_rank prior) */
} TriPiRecallHit;

#define TRIPI_RECALL_DEFAULT_MIN_SCORE 2.5

typedef struct {
    uint64_t files_scanned;
    uint64_t files_indexed;
    uint64_t files_unchanged;
    uint64_t files_deleted;
    uint64_t files_skipped;
    uint64_t chunks_indexed;
    uint64_t bytes_indexed;
    double   elapsed_ms;
} TriPiRecallIndexStats;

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
    int      best_rank;
    int      hit_count;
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
int      tripi_recall_store_sync(TriPiRecallStore *rs);
int      tripi_recall_store_delete_doc(TriPiRecallStore *rs, const char *doc_id);

/* Recursively index a directory or single file into rs.
 * When incremental=true, unchanged files (matching mtime+size or SHA-256) are skipped,
 * modified files tombstone old chunks before re-ingest, and when prune_missing=true
 * deleted files from a directory root are tombstoned. Syncs sidecar on completion.
 */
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
);

/* Parse synthetic chunk provenance header "[doc_id:Lstart-Lend]\n" (fallback for legacy stores). */
bool tripi_recall_parse_chunk_header(
    const char *text, size_t text_len,
    char *out_doc_id, size_t doc_cap,
    int32_t *out_line_start, int32_t *out_line_end
);

/* Re-rank candidate hits in-place using corpus-IDF body coverage, multi-term co-occurrence,
 * body-gated doc_id/basename matching, and FM/Sparse retrieval priors (works with rs == NULL).
 */
void tripi_recall_rerank_hits(
    const TriPiRecallStore *rs,
    const char *query, size_t query_len,
    TriPiRecallHit *hits,
    const uint8_t *in_fm_opt,
    const int *sp_rank_opt,
    int n_hits
);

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

typedef int32_t (*TriPiRecallCountToksFn)(const char *merged_user, size_t merged_len, void *ctx);

/* Compute context/headroom-aware recall budget.
 * Returns available recall token budget (> 0 to inject recall, 0 to skip recall cleanly).
 */
int32_t tripi_recall_compute_budget(
    int32_t tmax,
    int32_t effective_ctx,
    int32_t base_toks,
    int32_t max_new,
    int32_t *out_max_prompt_toks,
    size_t  *out_max_chars
);

/* Stitch, distill, and pack recall into a user turn bounded by init_max_chars and verified
 * against max_prompt_toks via count_toks_fn (if non-NULL). Drops tail spans or shrinks
 * max_chars down to 0 (omitting recall cleanly with *out_merged=NULL) so recall injection
 * never overflows context. Raw-hits fallback is bounded to the same budget (UTF-8-safe).
 */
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
);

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
);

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
