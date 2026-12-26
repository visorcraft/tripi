/*
 * tripi_episodic_archive.h - Off-Path Episodic Turn & Large Tool Output Archival (R3).
 *
 * Server-only module (never exported in libtripi_engine.map, zero abort()/exit()).
 * Archives committed conversation turns and oversized tool outputs asynchronously off
 * the inference critical path into R2's private per-conversation recall partitions
 * (`ep::<scope_key[:16]>::<turn_key>`).
 *
 * Key Design Invariants:
 *   1. Opt-in by default (`--episodic-archive` OFF, `enabled = false`) with per-request
 *      opt-out (`archive_opt_out = true`) and explicit authenticated private scope
 *      (never `TRIPI_RECALL_SCOPE_REPO`).
 *   2. Logical pressure trigger is computed strictly against a positive effective context
 *      limit (`logical_history_tokens / effective_ctx_limit >= pressure_ratio`, default
 *      0.70) — NEVER inferred from physical KV ring wrap or sliding-window eviction.
 *      Oversized tool outputs trigger independently at >= `tool_output_trigger_chars`
 *      UTF-8 codepoints (default 2,048 chars, adjustable to ToolOutputArchive policy).
 *   3. Immutable pre-augmentation capture (`tripi_episodic_capture_turn`):
 *      - Never mutates caller message buffers.
 *      - Strips ONLY known provenance-tagged recall blocks (`<tripi_recall>...</tripi_recall>`,
 *        `<!-- tripi:recall:start -->...<!-- tripi:recall:end -->`, and TriPi recall-pack /
 *        separated-context wrapper headers).
 *      - Strictly refuses to archive rejected speculative drafts, incomplete tool calls,
 *        failed/cancelled turns, repeated injected evidence, or hidden reasoning
 *        (`<think>...</think>`, `<thought>...</thought>`, `<reasoning>...</reasoning>`,
 *        `<|thought|>...<|/thought|>`, `<|channel>thought...<channel|>`).
 *      - Deduplicates resent multi-turn histories using stable identity
 *        `(scope_key, turn_or_tool_id, content_sha256)` + monotonic `committed_seq`.
 *      - Maintains a bounded per-session recent journal so turns later dropped from the
 *        client's active prompt can still be archived when logical pressure triggers.
 *        Retention trade-off: the bounded in-memory recent journal retains at most
 *        `journal_max_turns` / `journal_max_bytes` uncommitted-to-store turns per session
 *        (cleared immediately on `DELETE /v1/memory/session`); older turns dropped by a
 *        client before pressure triggers and evicted from the journal require resent
 *        history or earlier pressure/explicit archival.
 *   4. Dedicated background worker pinned via `tripi_pin_recall_a520()` (with safe portable
 *      fallback on non-ARM64 hosts):
 *      - Bounded async queue (default 64 jobs / 8 MiB pending), drop-oldest on overflow
 *        with exact loss counters (`queue_dropped_jobs`, `queue_dropped_bytes`).
 *      - Independent store/tokenizer lifetime (worker drains and joins cleanly before any
 *        owned store/tokenizer release).
 *      - Never blocks generation on indexing, disk sync, or contended store locks.
 *      - Batch syncs recall store + atomic persisted FIFO metadata after 8 writes OR 2 s idle.
 *   5. Retention & Erasure (`DELETE /v1/memory/session`):
 *      - Per-session FIFO caps (default 256 docs / 64 MiB) + global caps (default 4,096 docs /
 *        512 MiB), persisted atomically with FNV-64 checksum and monotonic deletion epochs.
 *      - `tripi_episodic_delete_session()` performs immediate LOGICAL deletion: atomically
 *        bumps `deletion_epoch` (invalidating all queued AND in-flight writes with zero
 *        resurrection), drains any in-flight write for that scope, tombstones all indexed
 *        documents, clears the session journal, clears scoped ToolOutputArchive refs, and
 *        invalidates dependent search caches.
 *      - `tripi_episodic_compact_session()` performs PHYSICAL storage reclamation (unlinking
 *        tombstoned scope partitions or invoking backend compaction), explicitly distinguishing
 *        immediate logical deletion from physical space reclamation.
 *      - Separate stores UNAFFECTED by `DELETE /v1/memory/session` (must be managed via their
 *        own scoped delete APIs):
 *          * `kv_prefix_checkpoints` (R7 cross-process KV prefix checkpoint index)
 *          * `mkkv_resident_pages`   (R4 resident Gemma-4 MKKV page cache)
 *          * `responses_store`       (P6 `/v1/responses` continuation store)
 *          * Trusted repository recall partition (`TRIPI_RECALL_SCOPE_REPO`) and other scopes.
 */
#ifndef TRIPI_EPISODIC_ARCHIVE_H
#define TRIPI_EPISODIC_ARCHIVE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_hash.h"
#include "tripi_json.h"
#include "tripi_recall_plan.h"
#include "tripi_tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Default Limits, Caps & Provenance Markers
 * ============================================================================ */

#define TRIPI_EPISODIC_DEFAULT_PRESSURE_RATIO      0.70
#define TRIPI_EPISODIC_DEFAULT_TOOL_TRIGGER_CHARS  2048u
#define TRIPI_EPISODIC_DEFAULT_QUEUE_MAX_JOBS      64u
#define TRIPI_EPISODIC_DEFAULT_QUEUE_MAX_BYTES     (8u * 1024u * 1024u)
#define TRIPI_EPISODIC_DEFAULT_MAX_JOB_BYTES       (2u * 1024u * 1024u)
#define TRIPI_EPISODIC_DEFAULT_BATCH_SYNC_WRITES   8u
#define TRIPI_EPISODIC_DEFAULT_BATCH_SYNC_IDLE_MS  2000u
#define TRIPI_EPISODIC_DEFAULT_SESSION_MAX_DOCS    256u
#define TRIPI_EPISODIC_DEFAULT_SESSION_MAX_BYTES   (64u * 1024u * 1024u)
#define TRIPI_EPISODIC_DEFAULT_GLOBAL_MAX_DOCS     4096u
#define TRIPI_EPISODIC_DEFAULT_GLOBAL_MAX_BYTES    (512u * 1024u * 1024u)
#define TRIPI_EPISODIC_DEFAULT_MAX_SESSIONS        1024u
#define TRIPI_EPISODIC_DEFAULT_JOURNAL_MAX_TURNS   32u
#define TRIPI_EPISODIC_DEFAULT_JOURNAL_MAX_BYTES   (2u * 1024u * 1024u)
#define TRIPI_EPISODIC_DEFAULT_CHUNK_CHARS         1200
#define TRIPI_EPISODIC_DEFAULT_OVERLAP_CHARS       128

#define TRIPI_EPISODIC_TURN_ID_MAX_LEN             95u
#define TRIPI_EPISODIC_TOOL_NAME_MAX_LEN           63u
#define TRIPI_EPISODIC_TURN_KEY_MAX_LEN            64u
#define TRIPI_EPISODIC_META_FILENAME               "tripi_episodic_meta.bin"

/* Explicit provenance delimiters stripped by tripi_episodic_capture_turn(). */
#define TRIPI_EPISODIC_RECALL_TAG_OPEN             "<tripi_recall>"
#define TRIPI_EPISODIC_RECALL_TAG_CLOSE            "</tripi_recall>"
#define TRIPI_EPISODIC_RECALL_CMT_OPEN             "<!-- tripi:recall:start -->"
#define TRIPI_EPISODIC_RECALL_CMT_CLOSE            "<!-- tripi:recall:end -->"

/* ============================================================================
 * Enums
 * ============================================================================ */

typedef enum {
    TRIPI_EP_ROLE_USER      = 0,
    TRIPI_EP_ROLE_ASSISTANT = 1,
    TRIPI_EP_ROLE_TOOL      = 2,
    TRIPI_EP_ROLE_SYSTEM    = 3, /* excluded from episodic turn archival */
} TriPiEpisodicRole;

typedef enum {
    TRIPI_EP_TURN_COMMITTED       = 0, /* ONLY status eligible for capture/archival */
    TRIPI_EP_TURN_DRAFT_REJECTED  = 1, /* rejected speculative draft */
    TRIPI_EP_TURN_INCOMPLETE_TOOL = 2, /* incomplete / unclosed tool call */
    TRIPI_EP_TURN_FAILED          = 3, /* generation or execution error */
    TRIPI_EP_TURN_CANCELLED       = 4, /* client disconnect / deadline / cancel */
} TriPiEpisodicTurnStatus;

typedef enum {
    TRIPI_EP_REJECT_NONE              = 0,
    TRIPI_EP_REJECT_INVALID_INPUT     = 1,
    TRIPI_EP_REJECT_INVALID_SCOPE     = 2,
    TRIPI_EP_REJECT_DISABLED          = 3,
    TRIPI_EP_REJECT_OPT_OUT           = 4,
    TRIPI_EP_REJECT_ROLE_EXCLUDED     = 5,
    TRIPI_EP_REJECT_DRAFT_REJECTED    = 6,
    TRIPI_EP_REJECT_INCOMPLETE_TOOL   = 7,
    TRIPI_EP_REJECT_TURN_FAILED       = 8,
    TRIPI_EP_REJECT_TURN_CANCELLED    = 9,
    TRIPI_EP_REJECT_INJECTED_EVIDENCE = 10,
    TRIPI_EP_REJECT_HIDDEN_REASONING  = 11,
    TRIPI_EP_REJECT_EMPTY_AFTER_STRIP = 12,
    TRIPI_EP_REJECT_OVERSIZE          = 13,
    TRIPI_EP_REJECT_COUNT             = 14,
} TriPiEpisodicRejectReason;

typedef enum {
    TRIPI_EP_ENQUEUE_QUEUED           = 0, /* accepted and queued for background worker */
    TRIPI_EP_ENQUEUE_JOURNALED        = 1, /* recorded in bounded session journal (awaiting trigger) */
    TRIPI_EP_ENQUEUE_DUPLICATE        = 2, /* deduplicated against existing identity in current epoch */
    TRIPI_EP_ENQUEUE_REJECTED         = 3, /* refused by provenance/status filter */
    TRIPI_EP_ENQUEUE_DISABLED         = 4, /* cfg.enabled == false */
    TRIPI_EP_ENQUEUE_OPT_OUT          = 5, /* per-request archive_opt_out == true */
    TRIPI_EP_ENQUEUE_DROPPED_OVERSIZE = 6, /* exceeded queue/job/retention byte limit */
    TRIPI_EP_ENQUEUE_SHUTTING_DOWN    = 7, /* archive shutting down */
    TRIPI_EP_ENQUEUE_ERROR            = 8, /* invalid scope/args/OOM/session-table cap */
} TriPiEpisodicEnqueueStatus;

/* ============================================================================
 * Configuration & Pluggable Backend Operations
 * ============================================================================ */

typedef struct {
    bool     enabled;                   /* default false (--episodic-archive OFF) */
    double   pressure_ratio;            /* default 0.70 of positive effective_ctx_limit */
    size_t   tool_output_trigger_chars; /* default 2048 UTF-8 chars (0 disables size trigger) */
    size_t   queue_max_jobs;            /* default 64 */
    size_t   queue_max_bytes;           /* default 8 MiB */
    size_t   max_job_bytes;             /* default 2 MiB (clamped <= queue_max_bytes) */
    uint32_t batch_sync_writes;         /* default 8 writes */
    uint32_t batch_sync_idle_ms;        /* default 2000 ms */
    uint32_t session_max_docs;          /* default 256 docs per session */
    size_t   session_max_bytes;         /* default 64 MiB per session */
    uint32_t global_max_docs;           /* default 4096 docs globally */
    size_t   global_max_bytes;          /* default 512 MiB globally */
    uint32_t max_sessions;              /* default 1024 tracked sessions */
    uint32_t journal_max_turns;         /* default 32 recent turns per session */
    size_t   journal_max_bytes;         /* default 2 MiB recent journal per session */
    int      chunk_chars;               /* default 1200 */
    int      overlap_chars;             /* default 128 */
    bool     pin_a520;                  /* default true: pin worker via tripi_pin_recall_a520() */
    char     state_dir[1024];           /* optional dir for atomic persisted FIFO/epoch metadata */
} TriPiEpisodicConfig;

/* Pluggable backend callbacks + independent store/tokenizer ownership hooks.
 * Any NULL callback falls back cleanly to the attached `recall_store` / `tool_archive`.
 * Ownership (`own_*` flags and `release_*` hooks) transfers ONLY on a successful non-NULL
 * return from `tripi_episodic_archive_create()`. */
typedef struct {
    void                 *ctx;
    TriPiRecallStore     *recall_store;  /* optional R2 store (borrowed unless own_recall_store=true) */
    TriPiToolArchive     *tool_archive;  /* optional R2 tool archive (borrowed unless own_tool_archive=true) */
    const TriPiTokenizer *tokenizer;     /* optional independent tokenizer (borrowed unless own_tokenizer=true) */
    bool                  own_recall_store;
    bool                  own_tool_archive;
    bool                  own_tokenizer;

    /* Index an episodic span into R2's private scope partition (`ep_doc_id = "ep::<key[:16]>::<turn_key>"`).
     * Returns number of chunks indexed (>= 1) on success, or < 0 on error. */
    int (*ingest_episodic)(
        void *ctx,
        const TriPiRecallScope *scope,
        const char *turn_key,
        const char *ep_doc_id,
        const char *text,
        size_t text_len,
        const TriPiTokenizer *tok,
        int chunk_chars,
        int overlap_chars
    );

    /* Tombstone a single episodic doc within `scope` (logical delete / FIFO eviction). */
    int (*delete_doc)(
        void *ctx,
        const TriPiRecallScope *scope,
        const char *ep_doc_id
    );

    /* Permanently remove/reclaim an entire private scope partition (physical deletion/compaction). */
    int (*delete_scope)(
        void *ctx,
        const TriPiRecallScope *scope
    );

    /* Optional physical storage compaction hook for `scope`.
     * Returns 0 on success (setting *out_physical_reclaimed and *out_reclaimed_bytes), or < 0. */
    int (*compact_scope)(
        void *ctx,
        const TriPiRecallScope *scope,
        bool session_is_empty,
        bool *out_physical_reclaimed,
        size_t *out_reclaimed_bytes
    );

    /* Optional scoped query override (defaults to tripi_recall_plan_query_scoped). */
    int (*query_scoped)(
        void *ctx,
        const TriPiRecallScope *scope,
        const char *query,
        size_t query_len,
        int top_k,
        bool allow_fm,
        TriPiRecallHit **out_hits,
        int *out_n_hits
    );

    /* Sync/flush underlying store (defaults to tripi_recall_plan_sync_all). */
    int (*sync_store)(void *ctx);

    /* Clear ToolOutputArchive references for `scope` (defaults to tripi_tool_archive_delete_scope).
     * Returns count of cleared refs >= 0 or < 0 on error. */
    int (*clear_tool_refs)(void *ctx, const TriPiRecallScope *scope);

    /* Notify dependent external search caches of scope deletion/epoch bump. */
    void (*invalidate_search_cache)(void *ctx, const TriPiRecallScope *scope, uint64_t new_epoch);

    /* Optional worker pinning override (NULL uses safe tripi_pin_recall_a520() wrapper). */
    void (*worker_pin)(void *ctx);

    /* Independent lifetime release hooks invoked strictly AFTER worker drain & join. */
    void (*release_tokenizer)(const TriPiTokenizer *tok, void *ctx);
    void (*release_ctx)(void *ctx);
} TriPiEpisodicBackendOps;

/* ============================================================================
 * Turn Capture, Enqueue, Delete, Compaction & HTTP Helper Types
 * ============================================================================ */

typedef struct {
    TriPiEpisodicRole       role;
    TriPiEpisodicTurnStatus status;
    bool                    archive_opt_out;          /* per-request opt-out */
    bool                    is_speculative_draft;     /* defense-in-depth -> refused */
    bool                    has_incomplete_tool_call; /* defense-in-depth -> refused */
    bool                    is_injected_evidence;     /* pure recall payload -> refused */
    bool                    is_hidden_reasoning;      /* pure reasoning payload -> refused */
    const char             *turn_or_tool_id;          /* optional stable turn/tool_call ID */
    const char             *tool_name;                /* optional tool name for TOOL role */
    const char             *text;                     /* immutable original pre-augmentation text */
    size_t                  text_len;
    const char             *reasoning_text;           /* NEVER archived; explicitly ignored */
    size_t                  reasoning_len;
    uint64_t                committed_seq;            /* optional monotonic sequence (0 = auto) */
    /* Stage-0 observation tag & invalidation class (additive tail, 0 = AUTO): */
    TriPiToolObsType           obs_type;
    TriPiToolInvalidationClass invalidation_class;
} TriPiEpisodicTurnInput;

typedef struct {
    TriPiRecallScope           scope;
    char                       scope_key[TRIPI_RECALL_SCOPE_KEY_LEN];
    TriPiEpisodicRole          role;
    char                       turn_or_tool_id[TRIPI_EPISODIC_TURN_ID_MAX_LEN + 1u];
    char                       tool_name[TRIPI_EPISODIC_TOOL_NAME_MAX_LEN + 1u];
    char                       turn_key[TRIPI_EPISODIC_TURN_KEY_MAX_LEN + 1u];
    char                       ep_doc_id[128];
    char                       content_sha256[TRIPI_SHA256_HEX];
    uint64_t                   committed_seq;
    char                      *text;       /* owned sanitized UTF-8 span; free via tripi_episodic_span_free */
    size_t                     text_len;
    size_t                     text_chars; /* exact UTF-8 codepoint count */
    bool                       stripped_recall;
    bool                       stripped_reasoning;
    /* Stage-0 observation tag & invalidation class (additive tail): */
    TriPiToolObsType           obs_type;
    char                       obs_type_tag;          /* 's'/'r'/'t'/'e'/'x' for TOOL role, '\0' otherwise */
    TriPiToolInvalidationClass invalidation_class;
} TriPiEpisodicSpan;

typedef struct {
    int32_t logical_history_tokens; /* logical conversation token count (NOT physical KV ring fill!) */
    int32_t effective_ctx_limit;    /* positive effective context limit (<= 0 disables pressure trigger) */
    bool    force_archive;          /* explicit trigger override (still honors enabled & opt-out) */
} TriPiEpisodicTriggerCtx;

typedef struct {
    TriPiEpisodicEnqueueStatus status;
    TriPiEpisodicRejectReason  reject_reason;
    bool                       pressure_triggered;
    bool                       tool_size_triggered;
    double                     pressure_ratio;
    uint64_t                   assigned_seq;
    uint64_t                   deletion_epoch;
    size_t                     journal_flushed_count;
    char                       ep_doc_id[128];
    char                       content_sha256[TRIPI_SHA256_HEX];
} TriPiEpisodicEnqueueResult;

typedef struct {
    size_t   sessions_affected;
    uint64_t new_deletion_epoch;
    size_t   queued_jobs_cancelled;
    size_t   inflight_writes_drained;
    size_t   docs_tombstoned;
    size_t   tombstoned_bytes;
    size_t   journal_entries_cleared;
    size_t   tool_refs_cleared;
    bool     search_cache_invalidated;
    bool     logical_deleted;    /* true: immediately invisible to all queries & future writes */
    bool     physical_reclaimed; /* false until tripi_episodic_compact_session() runs */
} TriPiEpisodicDeleteResult;

typedef struct {
    size_t sessions_compacted;
    size_t reclaimed_docs;
    size_t reclaimed_bytes;
    size_t live_docs_retained;
    bool   physical_reclaimed;   /* true when backing partition storage was physically reclaimed */
} TriPiEpisodicCompactResult;

typedef struct {
    bool        authenticated;        /* false -> 401 Unauthorized */
    bool        authorized;           /* false -> 403 Forbidden */
    const char *authenticated_tenant; /* server-resolved principal tenant_id */
    const char *header_conv_id;       /* optional X-Conversation-Id header */
    const char *query_string;         /* optional query string (e.g. "conversation_id=c1&compact=true") */
    const char *body;                 /* optional JSON body */
    size_t      body_len;
} TriPiEpisodicDeleteHttpReq;

typedef struct {
    int                        http_status;
    TriPiEpisodicDeleteResult  delete_res;
    TriPiEpisodicCompactResult compact_res;
    bool                       compact_requested;
    char                      *json_body; /* caller frees via tripi_episodic_delete_http_resp_free */
    size_t                     json_len;
} TriPiEpisodicDeleteHttpResp;

typedef struct {
    char conversation_id[TRIPI_RECALL_CONV_MAX_LEN + 1u];
    bool has_conversation_id;
    bool archive_opt_out;
    bool explicit_opt_out;
} TriPiEpisodicRequestMeta;

typedef struct {
    bool     found;
    uint64_t deletion_epoch;
    uint64_t next_committed_seq;
    size_t   live_docs;
    size_t   live_bytes;
    uint64_t tombstoned_docs;
    size_t   tombstoned_bytes;
    size_t   journal_entries;
    size_t   journal_bytes;
    bool     logical_deleted;
    bool     physical_compacted;
    uint64_t search_cache_epoch;
} TriPiEpisodicSessionInfo;

typedef struct {
    bool     enabled;
    bool     worker_running;
    bool     worker_pin_attempted;
    uint64_t turns_captured;
    uint64_t turns_rejected;
    uint64_t turns_rejected_by_reason[TRIPI_EP_REJECT_COUNT];
    uint64_t dedup_skipped;
    uint64_t opt_out_skipped;
    uint64_t journal_recorded;
    uint64_t journal_flushed;
    uint64_t pressure_triggers;
    uint64_t tool_size_triggers;
    uint64_t jobs_enqueued;
    uint64_t jobs_indexed;
    uint64_t jobs_failed;
    uint64_t chunks_indexed;
    uint64_t queue_dropped_jobs;
    uint64_t queue_dropped_bytes;
    uint64_t queue_dropped_oversize;
    uint64_t cap_rejected_oversize;
    uint64_t stale_epoch_dropped;
    uint64_t evicted_session_cap_docs;
    uint64_t evicted_session_cap_bytes;
    uint64_t evicted_global_cap_docs;
    uint64_t evicted_global_cap_bytes;
    uint64_t sync_count;
    uint64_t sync_by_write_batch;
    uint64_t sync_by_idle_timer;
    uint64_t delete_calls;
    uint64_t compact_calls;
    uint64_t search_cache_hits;
    uint64_t search_cache_misses;
    uint64_t search_cache_invalidations;
    size_t   queue_depth_jobs;
    size_t   queue_depth_bytes;
    size_t   queue_high_water_jobs;
    size_t   queue_high_water_bytes;
    size_t   active_sessions;
    size_t   global_live_docs;
    size_t   global_live_bytes;
    double   last_ingest_lag_ms;
    double   max_ingest_lag_ms;
    double   total_ingest_lag_ms;
    double   last_enqueue_call_us;
    double   max_enqueue_call_us;
} TriPiEpisodicStats;

typedef struct TriPiEpisodicArchive TriPiEpisodicArchive;

/* ============================================================================
 * Public API
 * ============================================================================ */

void        tripi_episodic_config_default(TriPiEpisodicConfig *cfg);
void        tripi_episodic_config_from_env(TriPiEpisodicConfig *cfg);
int         tripi_episodic_config_validate(const TriPiEpisodicConfig *cfg,
                                           char *err_buf, size_t err_cap);
const char *tripi_episodic_reject_reason_name(TriPiEpisodicRejectReason reason);

/* Returns static list of separate response/checkpoint stores explicitly unaffected
 * by DELETE /v1/memory/session (kv_prefix_checkpoints, mkkv_resident_pages, responses_store). */
const char *const *tripi_episodic_unaffected_stores(size_t *out_count);

/* Pure logical history pressure check against positive effective context limit.
 * Never infers pressure from physical KV ring wrap (effective_ctx_limit <= 0 returns false). */
bool tripi_episodic_check_pressure(const TriPiEpisodicConfig *cfg,
                                   int32_t logical_history_tokens,
                                   int32_t effective_ctx_limit,
                                   double *out_ratio);

/* Parse validated explicit conversation_id and per-request archive_opt_out for both
 * OpenAI and Ollama JSON requests (rejecting NULs, invalid IDs, or header/body conflicts). */
int tripi_episodic_parse_request_meta(const TriPiJson *req_json,
                                      const char *header_conv_id,
                                      bool is_ollama_api,
                                      TriPiEpisodicRequestMeta *out,
                                      char *err_buf, size_t err_cap);

/* Immutable pre-augmentation turn capture, provenance-tagged recall stripping, hidden
 * reasoning & refusal filtering, and stable identity/content SHA-256 derivation.
 * Returns 0 on accepted span (caller frees via tripi_episodic_span_free), < 0 on refusal/error. */
int  tripi_episodic_capture_turn(const TriPiRecallScope *scope,
                                 const TriPiEpisodicTurnInput *in,
                                 TriPiEpisodicSpan *out,
                                 TriPiEpisodicRejectReason *out_reason);
void tripi_episodic_span_free(TriPiEpisodicSpan *span);

/* Create/shutdown/destroy the off-path episodic archive service.
 * Loads persisted FIFO retention metadata & deletion epochs from cfg->state_dir if present
 * (failing closed if persisted metadata is corrupt/tampered). */
TriPiEpisodicArchive *tripi_episodic_archive_create(const TriPiEpisodicConfig *cfg,
                                                    const TriPiEpisodicBackendOps *ops_opt,
                                                    char *err_buf, size_t err_cap);
void                  tripi_episodic_archive_shutdown(TriPiEpisodicArchive *arch);
void                  tripi_episodic_archive_destroy(TriPiEpisodicArchive *arch);

/* Non-blocking post-commit enqueue / journal record.
 * Never performs store indexing, disk sync, or contended store locks on the caller thread. */
int tripi_episodic_enqueue_committed(TriPiEpisodicArchive *arch,
                                     const TriPiRecallScope *scope,
                                     const TriPiEpisodicTurnInput *in,
                                     const TriPiEpisodicTriggerCtx *trig_opt,
                                     TriPiEpisodicEnqueueResult *out_res);

/* Convenience helper to ingest/deduplicate a resent multi-turn history cleanly. */
int tripi_episodic_observe_history(TriPiEpisodicArchive *arch,
                                   const TriPiRecallScope *scope,
                                   const TriPiEpisodicTurnInput *turns,
                                   size_t n_turns,
                                   const TriPiEpisodicTriggerCtx *trig_opt,
                                   size_t *out_enqueued,
                                   size_t *out_journaled,
                                   size_t *out_deduped,
                                   size_t *out_rejected);

/* Wait for all currently queued/in-flight jobs to drain and sync (bounded by timeout_ms;
 * 0 waits until drained). Returns 0 on clean drain, -ETIMEDOUT on timeout. */
int tripi_episodic_archive_flush(TriPiEpisodicArchive *arch, uint32_t timeout_ms);

/* Epoch-checked scoped query with bounded per-archive search cache (automatically invalidated
 * on writes, evictions, repo mutations, and session deletions). Caller frees hits via tripi_recall_hits_free(). */
int tripi_episodic_query_scoped(TriPiEpisodicArchive *arch,
                                const TriPiRecallScope *scope,
                                const char *query,
                                size_t query_len,
                                int top_k,
                                bool allow_fm,
                                TriPiRecallHit **out_hits,
                                int *out_n_hits);

/* Dual-source scoped query for adaptive 40/60 episodic/repo packing (Phase 4.5 R2+R3):
 * Queries private episodic hits strictly within `private_scope` (with allow_repo forced false)
 * and, when `private_scope->allow_repo && repo_top_k > 0`, separately queries the trusted repo
 * partition so callers can apply tripi_recall_compute_dual_budget() + rollover without mixing
 * DF/IDF statistics or stitching across scope boundaries. Works cleanly across all auth modes. */
int tripi_episodic_query_dual_scoped(TriPiEpisodicArchive *arch,
                                     const TriPiRecallScope *private_scope,
                                     const char *query,
                                     size_t query_len,
                                     int ep_top_k,
                                     int repo_top_k,
                                     bool allow_fm,
                                     TriPiRecallHit **out_ep_hits,
                                     int *out_n_ep_hits,
                                     TriPiRecallHit **out_repo_hits,
                                     int *out_n_repo_hits);

/* Immediate LOGICAL session wipe: atomically bumps deletion_epoch, purges pending jobs,
 * drains in-flight writes (preventing resurrection), tombstones indexed docs, clears
 * session journal, clears scoped ToolOutputArchive refs, and invalidates search caches. */
int tripi_episodic_delete_session(TriPiEpisodicArchive *arch,
                                  const TriPiRecallScope *scope,
                                  TriPiEpisodicDeleteResult *out_res);

/* PHYSICAL storage reclamation for logically deleted / tombstoned sessions. */
int tripi_episodic_compact_session(TriPiEpisodicArchive *arch,
                                   const TriPiRecallScope *scope,
                                   TriPiEpisodicCompactResult *out_res);

/* Authorized JSON HTTP helper for DELETE /v1/memory/session. */
int  tripi_episodic_handle_delete_session_http(TriPiEpisodicArchive *arch,
                                               const TriPiEpisodicDeleteHttpReq *req,
                                               TriPiEpisodicDeleteHttpResp *resp);
void tripi_episodic_delete_http_resp_free(TriPiEpisodicDeleteHttpResp *resp);

/* Notify episodic archive of a repository reindex / workspace edit:
 * - Invalidates ONLY PERSISTENT_WORKSPACE entries in ops.tool_archive (preserving immutable
 *   EPHEMERAL_SNAPSHOT search/test/exec outputs and all private episodic conversation turns!).
 * - Clears repo-merged (allow_repo == true) entries from the bounded search cache while
 *   preserving pure-private episodic search cache hits.
 * Returns count of invalidated persistent tool-archive entries >= 0, or < 0 on error. */
int  tripi_episodic_on_repo_reindex(TriPiEpisodicArchive *arch,
                                    const char *path_prefix_opt,
                                    uint64_t *out_repo_gen);

/* Thread-safe session & service inspection snapshots. */
int  tripi_episodic_get_session_info(TriPiEpisodicArchive *arch,
                                     const TriPiRecallScope *scope,
                                     TriPiEpisodicSessionInfo *out_info);
void tripi_episodic_get_stats(TriPiEpisodicArchive *arch, TriPiEpisodicStats *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_EPISODIC_ARCHIVE_H */
