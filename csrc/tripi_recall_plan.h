/*
 * tripi_recall_plan.h - Pure-C Cortex-A520 MongrelDB v0.71.0 Recall, Coordinate Stitcher,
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

#define TRIPI_RECALL_DEFAULT_MIN_SCORE 2.5
#define TRIPI_RECALL_TENANT_MAX_LEN    63u
#define TRIPI_RECALL_CONV_MAX_LEN      127u
#define TRIPI_RECALL_SCOPE_KEY_LEN     33u /* 32 lowercase hex chars + NUL */
#define TRIPI_RECALL_EP_PREFIX         "ep::"
#define TRIPI_RECALL_MAX_SCOPES        1024u

typedef enum {
    TRIPI_RECALL_SCOPE_REPO         = 0, /* Trusted repository index only */
    TRIPI_RECALL_SCOPE_TENANT       = 1, /* Authenticated tenant-scoped private store */
    TRIPI_RECALL_SCOPE_CONVERSATION = 2, /* Authenticated tenant + conversation private store */
} TriPiRecallScopeMode;

typedef struct {
    TriPiRecallScopeMode mode;
    char                 tenant_id[TRIPI_RECALL_TENANT_MAX_LEN + 1u];
    char                 conv_id[TRIPI_RECALL_CONV_MAX_LEN + 1u];
    bool                 allow_repo;
} TriPiRecallScope;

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
    char     scope_key[TRIPI_RECALL_SCOPE_KEY_LEN]; /* "" for trusted repo; server-derived hex key for private scope */
    bool     is_private;
} TriPiRecallHit;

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
    char     scope_key[TRIPI_RECALL_SCOPE_KEY_LEN];
    bool     is_private;
} TriPiRecallSpan;

typedef struct TriPiRecallStore TriPiRecallStore;
typedef struct TriPiToolArchive TriPiToolArchive;

/* Exact UTF-8 coordinate conversion helpers (zero mid-codepoint splits) */
size_t tripi_utf8_byte_to_char(const char *s, size_t byte_len, size_t byte_off);
size_t tripi_utf8_char_to_byte(const char *s, size_t byte_len, size_t char_off);
size_t tripi_utf8_snap_boundary(const char *s, size_t byte_len, size_t byte_off);

/* Deterministic 128-dim L2-normalized dense embedding (char-trigram + word-hash, or GGUF embd) */
void   tripi_recall_embed_hash(const char *text, size_t len, float *out_vec, int dim);

/* Checked static token-table pooling for recall (single cleanup path, strict finite/norm/ID checks).
 * Returns 0 on valid normalized vector, <0 on invalid input, invalid ID, nonfinite value,
 * degenerate/zero norm, or OOM (caller in recall may fall back to hash; public embeddings must not). */
int    tripi_recall_embed_from_table_checked(
    const TriPiTokenizer *tok,
    const TriPiGgufTensor *emb_tensor,
    const char *text,
    size_t len,
    float *out_vec,
    int dim
);

/* ============================================================================
 * R2: Server-Derived Scope Validation, Isolation & Reserved Prefix Enforcement
 * ============================================================================ */
TriPiRecallScope tripi_recall_scope_repo(void);
int  tripi_recall_scope_init_tenant(TriPiRecallScope *out, const char *tenant_id, bool allow_repo);
int  tripi_recall_scope_init_conversation(TriPiRecallScope *out, const char *tenant_id,
                                          const char *conv_id, bool allow_repo);
bool tripi_recall_scope_validate(const TriPiRecallScope *scope);
bool tripi_recall_scope_is_private(const TriPiRecallScope *scope);
int  tripi_recall_scope_derive_key(const TriPiRecallScope *scope,
                                   char out_key[TRIPI_RECALL_SCOPE_KEY_LEN]);
bool tripi_recall_doc_id_has_reserved_ep(const char *doc_id);

/* Open or create a MongrelDB v0.71.0 recall store at db_dir.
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
uint64_t tripi_recall_store_mutation_gen(TriPiRecallStore *rs);
int      tripi_recall_store_embed_dim(const TriPiRecallStore *rs);
int      tripi_recall_store_build_info(TriPiRecallStore *rs, char *out, size_t out_cap);
int      tripi_recall_store_sync(TriPiRecallStore *rs);
int      tripi_recall_store_delete_doc(TriPiRecallStore *rs, const char *doc_id);

typedef int32_t (*TriPiRecallCountToksFn)(const char *merged_user, size_t merged_len, void *ctx);

/* ============================================================================
 * Opt-in Programmatic Lexical Corpus Statistics (--recall-corpus-stats, default OFF)
 *
 * Wired directly to tripi_stats_top_terms() in libtripi_recall.so. Explicitly
 * tagged as "programmatic_lexical_counter" and distinct from LLM-only aggregation.
 * ============================================================================ */
#define TRIPI_RECALL_CORPUS_STATS_MODE "programmatic_lexical_counter"

typedef struct {
    char    *term;
    uint64_t freq;
} TriPiRecallCorpusTerm;

typedef struct {
    size_t                 count;
    uint64_t               total_terms;
    uint64_t               distinct_terms;
    TriPiRecallCorpusTerm *terms;
    bool                   exclude_stopwords;
    bool                   include_numeric;
    size_t                 min_len;
    char                   mode[48]; /* TRIPI_RECALL_CORPUS_STATS_MODE */
} TriPiRecallCorpusStatsResult;

/* Enable or disable opt-in programmatic lexical term counting on `rs` (default OFF).
 * Returns 0 on success, -EINVAL on NULL store, or -ENOTSUP if libtripi_recall stats
 * symbols are unavailable. */
int  tripi_recall_store_set_corpus_stats(TriPiRecallStore *rs, bool enabled);
bool tripi_recall_store_corpus_stats_enabled(const TriPiRecallStore *rs);

/* ============================================================================
 * Opt-in MongrelDB 0.71.0 In-Engine BM25 Fusion (--recall-bm25, default OFF)
 *
 * Newly created stores on MongrelDB 0.71.0+ maintain a dedicated nullable
 * `bm25_text` column (id=8) with an `MDB_INDEX_BM25` index alongside the
 * existing FM-Index (`text`, id=4), C Sparse-BM25 (`sparse`, id=6), and
 * optional HNSW ANN (`embedding`, id=7). Query-time fusion via
 * `mongreldb_table_search_v2` is strictly opt-in (default OFF) so existing
 * sparse+ANN weights and legacy pre-0.71.0 stores remain completely unchanged.
 * ============================================================================ */
#define TRIPI_RECALL_DEFAULT_BM25_WEIGHT 0.5

int    tripi_recall_store_set_bm25(TriPiRecallStore *rs, bool enabled);
int    tripi_recall_store_set_bm25_weight(TriPiRecallStore *rs, double weight);
bool   tripi_recall_store_bm25_enabled(const TriPiRecallStore *rs);
bool   tripi_recall_store_has_bm25_index(const TriPiRecallStore *rs);

/* Conservative intent detector for corpus-wide lexical frequency queries
 * (e.g. "most common words", "most frequent terms", "top 10 words", "word frequency").
 * Writes clamped requested top-K in [1..64] (default 10) into *out_top_k_opt if non-NULL. */
bool tripi_recall_query_wants_corpus_stats(
    const char *query,
    size_t query_len,
    size_t *out_top_k_opt
);

/* Query top-K lexical terms via tripi_stats_top_terms() on `rs` (or the authorized private
 * partition when `scope_opt` is a private scope). Fails closed with -EPERM when corpus stats
 * is not enabled on `rs` and -ENOTSUP when the stats backend is absent. */
int  tripi_recall_store_query_corpus_stats(
    TriPiRecallStore *rs,
    const TriPiRecallScope *scope_opt,
    size_t top_k,
    bool include_numeric,
    bool exclude_stopwords,
    size_t min_len,
    TriPiRecallCorpusStatsResult *out
);

/* Query exact count for a single lexical term (returns 0 when disabled or not found). */
uint64_t tripi_recall_store_corpus_term_count(
    TriPiRecallStore *rs,
    const TriPiRecallScope *scope_opt,
    const char *term,
    size_t term_len
);

void tripi_recall_corpus_stats_result_free(TriPiRecallCorpusStatsResult *res);

/* Format programmatic lexical corpus stats into a <tripi_recall>-wrapped user turn
 * explicitly tagged as mode="programmatic_lexical_counter" (distinct from LLM-only
 * aggregation), respecting init_max_chars and max_prompt_toks via count_toks_fn. */
int  tripi_recall_pack_corpus_stats_turn(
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
);

/* Recursively index a directory or single file into rs.
 * When incremental=true, unchanged files (matching mtime+size or SHA-256) are skipped,
 * modified files replace old chunks atomically only after new chunks ingest cleanly,
 * and when prune_missing=true deleted files from a full directory root are tombstoned
 * (even when incremental=false / overwrite=true). Syncs sidecar on completion and
 * propagates walk or sync errors.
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

/* Root-anchored variant of tripi_recall_store_index_path(): canonicalizes root_path and
 * verifies target_path is contained within root_path so subpath reindexes (directory or
 * single file) preserve exact root-relative doc_ids (e.g. "csrc/foo.c", never "foo.c").
 * Rejects prune_missing=true when target_path is a strict subpath of root_path (-EINVAL). */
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

/* Query MongrelDB using Sparse BM25 (+ FM-index exact substring + optional HNSW hybrid RRF).
 * Legacy unscoped query searches ONLY the trusted repository partition and excludes private/ep:: entries. */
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

/* ============================================================================
 * R2: Scoped Partitioned Recall Operations (Pre-Candidate Isolation)
 * ============================================================================ */

/* Ingest into the server-derived partition for `scope`. Rejects forged `ep::` doc_ids (-EPERM)
 * and returns -ENOSPC if the private scope partition table (TRIPI_RECALL_MAX_SCOPES) is full.
 * Private scopes NEVER insert tokens into shared `pld_opt`. */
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
);

/* Server-internal episodic archival ingest (binds server-derived "ep::<key>::<turn_key>" inside
 * the private scope partition; rejects REPO scope, returns -ENOSPC when TRIPI_RECALL_MAX_SCOPES
 * is exhausted, and NEVER inserts into shared PLD). */
int tripi_recall_plan_ingest_episodic(
    TriPiRecallStore *rs,
    const TriPiRecallScope *scope,
    const char *turn_key,
    const char *text,
    size_t text_len,
    const TriPiTokenizer *tok,
    int chunk_chars,
    int overlap_chars
);

/* Query ONLY the authorized scope partition BEFORE candidate selection across HNSW, Sparse BM25,
 * FM-index, DF/IDF stats, and reranking. When scope->allow_repo is true, searches the trusted repo
 * partition independently and merges without sharing DF stats or stitching across scopes. */
int tripi_recall_plan_query_scoped(
    TriPiRecallStore *rs,
    const TriPiRecallScope *scope,
    const char *query,
    size_t query_len,
    int top_k,
    bool allow_fm,
    TriPiRecallHit **out_hits,
    int *out_n_hits
);

/* Delete a document ONLY within the authorized scope partition. */
int tripi_recall_plan_delete_doc_scoped(
    TriPiRecallStore *rs,
    const TriPiRecallScope *scope,
    const char *doc_id
);

/* Permanently delete an entire private scope partition (or all conversations of a tenant when
 * mode == TRIPI_RECALL_SCOPE_TENANT). Rejects REPO scope. Returns count of deleted partitions or <0. */
int tripi_recall_plan_delete_scope(
    TriPiRecallStore *rs,
    const TriPiRecallScope *scope
);

/* Scoped reindex: permitted ONLY for trusted REPO scope; rejects private scopes (-EPERM) so
 * client-chosen filesystem paths can never be indexed into private partitions. */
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
);

/* Root-anchored scoped reindex preserving exact root-relative doc_ids on subpath reindexes. */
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
);

/* Scope-aware stitch & distill: enforces scope boundary and uses only the scope's DF/IDF table. */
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
);

/* Scope-isolated inspection & persistence helpers. */
uint64_t tripi_recall_plan_scope_chunk_count(TriPiRecallStore *rs, const TriPiRecallScope *scope);
uint32_t tripi_recall_plan_scope_df_chunks(TriPiRecallStore *rs, const TriPiRecallScope *scope);
double   tripi_recall_plan_scope_term_idf(TriPiRecallStore *rs, const TriPiRecallScope *scope,
                                          const char *term, size_t term_len);
int      tripi_recall_plan_sync_all(TriPiRecallStore *rs);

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

/* ============================================================================
 * Phase 4.5 (R2+R3): Adaptive 40/60 Episodic/Repo Token Budget with Rollover
 * ============================================================================ */
#define TRIPI_RECALL_DEFAULT_EPISODIC_PCT 40
#define TRIPI_RECALL_DEFAULT_REPO_PCT     60

typedef struct {
    int32_t total_budget_toks;    /* Total available recall token budget */
    int32_t max_prompt_toks;      /* Context-safe max prompt tokens (0 if computed from total) */
    int32_t episodic_pct;         /* Target episodic share in [0..100] (default 40) */
    int32_t episodic_base_toks;   /* Initial 40% share before rollover */
    int32_t repo_base_toks;       /* Initial 60% share before rollover */
    int32_t episodic_demand_toks; /* Caller-reported episodic demand (-1 = saturate available) */
    int32_t repo_demand_toks;     /* Caller-reported repo demand (-1 = saturate available) */
    int32_t episodic_budget_toks; /* Final episodic token allocation (incl. rollover from repo) */
    int32_t repo_budget_toks;     /* Final repo token allocation (incl. rollover from episodic) */
    int32_t rollover_ep_to_repo;  /* Unused episodic tokens rolled over into repo */
    int32_t rollover_repo_to_ep;  /* Unused repo tokens rolled over into episodic */
    int32_t unused_total_toks;    /* Remaining tokens unallocated when both demands < total */
    size_t  episodic_max_chars;   /* UTF-8 char ceiling for episodic packing (3*toks, <= 32768) */
    size_t  repo_max_chars;       /* UTF-8 char ceiling for repo packing (3*toks, <= 32768) */
} TriPiRecallDualBudget;

/* Split total_budget_toks into adaptive episodic/repo shares (default 40/60 when
 * episodic_pct < 0) with exact bidirectional unused-budget rollover:
 *   - Unused episodic tokens (< episodic_base_toks) roll into repo up to repo_demand_toks.
 *   - Unused repo tokens (< repo_base_toks) roll into episodic up to episodic_demand_toks.
 * Pass demand < 0 to indicate unbounded/full demand; 0 to indicate no hits from that source.
 * Guarantees episodic_budget_toks + repo_budget_toks <= total_budget_toks with zero waste. */
int tripi_recall_split_dual_budget(
    int32_t total_budget_toks,
    int32_t episodic_pct,
    int32_t episodic_demand_toks,
    int32_t repo_demand_toks,
    TriPiRecallDualBudget *out
);

/* Compute total recall budget via tripi_recall_compute_budget() and split 40/60 with rollover.
 * Returns total available recall token budget (>0 to inject, 0 to skip). */
int32_t tripi_recall_compute_dual_budget(
    int32_t tmax,
    int32_t effective_ctx,
    int32_t base_toks,
    int32_t max_new,
    int32_t episodic_pct,
    int32_t episodic_demand_toks,
    int32_t repo_demand_toks,
    TriPiRecallDualBudget *out
);

/* Two-pass sequential rollover helper: after packing the first source (episodic OR repo)
 * with actual consumption `first_used_toks`, returns the exact rolled-over token budget
 * available to the second source (never exceeding `total_budget_toks - first_used_toks`). */
int32_t tripi_recall_budget_rollover_after_pack(
    int32_t total_budget_toks,
    int32_t first_budget_toks,
    int32_t first_used_toks,
    int32_t second_base_toks
);

/* Stitch, distill, and pack scoped episodic hits + trusted repo hits into one user turn
 * using the adaptive 40/60 dual budget with automatic unused-char rollover. Wraps injected
 * context in <tripi_recall>...</tripi_recall> so R3 episodic capture strips it cleanly,
 * keeps private episodic & repo DF/IDF and span stitching strictly isolated, and verifies
 * total tokens <= budget->max_prompt_toks via count_toks_fn (if non-NULL). */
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
 *
 * Supports both legacy extractive head+salient+tail summaries and zero-cost
 * Stage-0 typed pointer stubs (`s/r/t/e/x`, arXiv:2612.12493 Table 5) with
 * explicit ephemeral-snapshot vs persistent-workspace invalidation classes.
 * ============================================================================ */
typedef enum {
    TRIPI_TOOL_COMPRESS_SUMMARY     = 0, /* Default: extractive head+salient+tail summary */
    TRIPI_TOOL_COMPRESS_STAGE0_STUB = 1, /* Stage-0 zero-cost typed pointer stub (O(1) masking) */
} TriPiToolCompressMode;

typedef enum {
    TRIPI_TOOL_OBS_AUTO   = 0, /* Infer conservatively from tool_name; defaults to 'x' */
    TRIPI_TOOL_OBS_SEARCH = 1, /* 's': search / grep / recall / query output (ephemeral) */
    TRIPI_TOOL_OBS_READ   = 2, /* 'r': file / workspace read (persistent workspace) */
    TRIPI_TOOL_OBS_TEST   = 3, /* 't': test / build / lint output (ephemeral) */
    TRIPI_TOOL_OBS_EDIT   = 4, /* 'e': edit / patch / write output (persistent workspace) */
    TRIPI_TOOL_OBS_EXEC   = 5, /* 'x': shell / bash / generic exec output (ephemeral) */
} TriPiToolObsType;

typedef enum {
    TRIPI_TOOL_INVAL_AUTO                 = 0, /* Derived from obs_type: 'r'/'e' -> PERSISTENT, 's'/'t'/'x' -> EPHEMERAL */
    TRIPI_TOOL_INVAL_EPHEMERAL_SNAPSHOT   = 1, /* Immutable snapshot: preserved across repo reindex */
    TRIPI_TOOL_INVAL_PERSISTENT_WORKSPACE = 2, /* Workspace-derived: invalidated on repo reindex */
} TriPiToolInvalidationClass;

#define TRIPI_TOOL_SOURCE_PATH_MAX_LEN 127u

typedef struct {
    TriPiToolCompressMode      mode;                      /* 0 = SUMMARY, 1 = STAGE0_STUB */
    TriPiToolObsType           obs_type;                  /* 0 = AUTO, or explicit s/r/t/e/x */
    TriPiToolInvalidationClass invalidation_class;        /* 0 = AUTO, or explicit class */
    bool                       force_stub_below_threshold;/* In STAGE0_STUB mode, emit stub even <= threshold */
    const char                *source_path_opt;           /* Optional sanitized workspace path/target */
} TriPiToolCompressOptions;

typedef struct {
    char                       archive_id[40];
    char                       tool_name[64];
    int32_t                    original_lines;
    size_t                     original_bytes;
    size_t                     original_chars;
    size_t                     compressed_bytes;
    bool                       was_compressed;
    int                        ingested_chunks;
    char                      *compressed_text;   /* caller frees via tripi_tool_compress_free */
    /* Stage-0 typed stub & invalidation class metadata (additive tail): */
    TriPiToolCompressMode      mode;
    TriPiToolObsType           obs_type;
    char                       obs_type_tag;      /* 's', 'r', 't', 'e', or 'x' */
    TriPiToolInvalidationClass invalidation_class;
    uint64_t                   repo_gen;          /* archive repo_inval_gen when stored */
    char                       source_path[TRIPI_TOOL_SOURCE_PATH_MAX_LEN + 1u];
} TriPiToolCompressResult;

typedef struct {
    char                       archive_id[40];
    int32_t                    start_line;        /* 1-based inclusive */
    int32_t                    end_line;          /* 1-based inclusive */
    int32_t                    total_lines;
    size_t                     src_byte_start;
    size_t                     src_byte_end;
    size_t                     src_char_start;
    size_t                     src_char_end;
    char                      *text;              /* caller frees via tripi_tool_range_free */
    size_t                     text_len;
    /* Stage-0 typed stub & invalidation class metadata (additive tail): */
    TriPiToolObsType           obs_type;
    char                       obs_type_tag;      /* 's', 'r', 't', 'e', or 'x' */
    TriPiToolInvalidationClass invalidation_class;
    uint64_t                   repo_gen;
    char                       source_path[TRIPI_TOOL_SOURCE_PATH_MAX_LEN + 1u];
} TriPiToolRangeResult;

/* Enum label / parser / conservative inference helpers (fail closed on invalid strings). */
char                       tripi_tool_obs_type_tag(TriPiToolObsType t);
const char                *tripi_tool_obs_type_name(TriPiToolObsType t);
int                        tripi_tool_obs_type_parse(const char *s, TriPiToolObsType *out);
TriPiToolObsType           tripi_tool_obs_type_infer(const char *tool_name);
TriPiToolInvalidationClass tripi_tool_inval_class_default(TriPiToolObsType t);
const char                *tripi_tool_inval_class_name(TriPiToolInvalidationClass c);
int                        tripi_tool_inval_class_parse(const char *s, TriPiToolInvalidationClass *out);
const char                *tripi_tool_compress_mode_name(TriPiToolCompressMode m);
int                        tripi_tool_compress_mode_parse(const char *s, TriPiToolCompressMode *out);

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
);

/* Extended scoped compress supporting Stage-0 typed pointer stubs and explicit
 * ephemeral vs persistent invalidation classes (opts_opt == NULL matches legacy defaults). */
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
);

/* Canonicalize `root_dir` and `cand_path` via realpath() and enforce strict `/` directory
 * boundary containment (resolved target == real_root OR begins with real_root + "/").
 * Relative `cand_path` values are resolved against `real_root`; NULL/empty resolves to `real_root`.
 * Writes the canonical path into `out_real` when non-NULL and `out_cap > 0`.
 * Returns 0 if safely contained, -EINVAL on bad args, -ENOENT if unresolvable,
 * -EACCES if target escapes `root_dir`, or -ENAMETOOLONG if buffer is too small. */
int tripi_recall_path_within_root(
    const char *root_dir,
    const char *cand_path,
    char *out_real,
    size_t out_cap
);

/* Invalidate PERSISTENT_WORKSPACE archive entries on repo reindex / workspace edit while
 * strictly preserving immutable EPHEMERAL_SNAPSHOT observations (search/test/exec).
 * When path_prefix_opt is non-empty, normalizes it lexically (e.g. "./src//a/" -> "src/a")
 * and invalidates persistent entries matching that path or directory boundary, plus
 * persistent entries with unknown/empty source_path.
 * When recall_opt is non-NULL, also deletes/tombstones invalidated persistent `doc_tag`s
 * from their authorized scope partitions in `recall_opt` outside `arc->mu`.
 * Bumps monotonic repo_inval_gen and returns count invalidated >= 0, or < 0 on error. */
int      tripi_tool_archive_invalidate_persistent_ex(TriPiToolArchive *arc,
                                                     const char *path_prefix_opt,
                                                     TriPiRecallStore *recall_opt,
                                                     uint64_t *out_repo_gen);
int      tripi_tool_archive_invalidate_persistent(TriPiToolArchive *arc,
                                                  const char *path_prefix_opt,
                                                  uint64_t *out_repo_gen);
uint64_t tripi_tool_archive_repo_gen(TriPiToolArchive *arc);

int tripi_tool_archive_range(
    TriPiToolArchive *arc,
    const char *archive_id,
    int32_t start_line,
    int32_t end_line,
    TriPiToolRangeResult *out
);
int tripi_tool_archive_range_scoped(
    TriPiToolArchive *arc,
    const TriPiRecallScope *scope,
    const char *archive_id,
    int32_t start_line,
    int32_t end_line,
    TriPiToolRangeResult *out
);
int tripi_tool_archive_delete_scope(
    TriPiToolArchive *arc,
    const TriPiRecallScope *scope
);
void tripi_tool_range_free(TriPiToolRangeResult *res);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_RECALL_PLAN_H */
