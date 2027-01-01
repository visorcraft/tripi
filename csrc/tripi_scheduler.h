/*
 * tripi_scheduler.h - Single-Owner Continuous Batching Scheduler (B=1..8),
 *                     Split-Prefix Checkpoint Cache, and Non-Blocking Backpressured SSE Queues.
 */
#ifndef TRIPI_SCHEDULER_H
#define TRIPI_SCHEDULER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_engine_c.h"
#include "tripi_hash.h"
#include "tripi_mkkv.h"
#include "tripi_req_opts.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_SCHED_MAX_BATCH               8
#define TRIPI_SCHED_MAX_CAP_BATCH           64     /* Max backend capability batch (e.g. PixelLM B=64) */
#define TRIPI_SCHED_MAX_SLOTS               16
#define TRIPI_SCHED_MAX_FLAT_ROWS           512
#define TRIPI_SCHED_MAX_VERIFY_ROW          16     /* draft_k + 1 <= 16 */

/* S1 centralized admission, fairness, and queue-expiry bounds (aligned with the 256-slot table) */
#define TRIPI_SCHED_MAX_QUEUED_CAP          256    /* Global wait+pending cap per scheduler (1..256) */
#define TRIPI_SCHED_MAX_QUEUED_TENANT_CAP   64     /* Per-tenant wait+pending cap (1..64) */
#define TRIPI_SCHED_MAX_QUEUE_TIMEOUT_MS    300000 /* Maximum queue timeout policy / request cap (5 min) */
#define TRIPI_SCHED_STARVATION_MAX_TURNS    4      /* Max consecutive higher-priority admissions before promoting waiting lower-priority work */
#define TRIPI_SCHED_TENANT_ID_MAX           64     /* Fits TriPiPrefixIdentity.tenant_id[64] / TRIPI_AUTH_TENANT_MAX_LEN+1 */

typedef enum {
    TRIPI_SCHED_OK              = 0, /* Accepted and published (200) */
    TRIPI_SCHED_ERR_INVALID     = 1, /* Invalid arguments, options, priority, tenant, or timeout (400) */
    TRIPI_SCHED_ERR_FULL_GLOBAL = 2, /* Global wait+pending queue cap reached (503) */
    TRIPI_SCHED_ERR_FULL_TENANT = 3, /* Per-tenant wait+pending queue cap reached (429) */
    TRIPI_SCHED_ERR_SHUTDOWN    = 4, /* Scheduler is stopping or stopped (503) */
    TRIPI_SCHED_ERR_OOM         = 5, /* Allocation or OS resource failure (500) */
    TRIPI_SCHED_ERR_EXPIRED     = 6, /* Monotonic deadline elapsed before publication (408) */
} TriPiSchedSubmitStatus;

/* Zero-init safe priority classes (0 == TRIPI_PRIO_NORMAL preserves legacy defaults). */
typedef enum {
    TRIPI_PRIO_BATCH       = -1,
    TRIPI_PRIO_NORMAL      = 0,
    TRIPI_PRIO_INTERACTIVE = 1,
} TriPiSchedPriority;

/* Typed terminal finish reason (explicitly distinguishes queue timeout from client disconnect). */
typedef enum {
    TRIPI_FINISH_NONE         = 0,
    TRIPI_FINISH_STOP         = 1,
    TRIPI_FINISH_LENGTH       = 2,
    TRIPI_FINISH_CANCELLED    = 3,
    TRIPI_FINISH_TIMEOUT      = 4,
    TRIPI_FINISH_SHUTDOWN     = 5,
    TRIPI_FINISH_BACKPRESSURE = 6,
    TRIPI_FINISH_ERROR        = 7,
} TriPiSchedFinishReason;

typedef struct {
    int    max_batch;             /* Requested max batch B (1..8; clamped to backend cap) */
    int    max_total_slots;       /* Backend slot pool budget (default 16 on MoE/Qwen4, 1 otherwise) */
    int    max_prefix_slots;      /* Max slots usable for immutable split-prefix checkpoints (default 8) */
    size_t kv_mem_budget_bytes;   /* 0 = auto from physical RAM headroom */
    size_t sse_high_water_bytes;  /* Pause scheduling client above this queued byte threshold (default 64 KiB) */
    size_t sse_hard_water_bytes;  /* Cancel stalled client above this byte threshold (default 256 KiB) */
    int    sse_stall_deadline_ms; /* Cancel client paused continuously past deadline (default 5000 ms) */
    int    coalesce_us;           /* Adaptive coalescing cap in us (default 0 = zero idle stall) */
    bool   force_batch_path;      /* Always route batch-capable text requests through multi-slot batcher */
    const char *checkpoint_dir;   /* Optional persistent prefix checkpoint directory (NULL = RAM-only) */
    /* S1 centralized queue admission, fairness & expiry policy (0 preserves legacy defaults) */
    int    max_queued;            /* Global wait+pending cap per scheduler (0 = default 256, valid 1..256) */
    int    max_queued_per_tenant; /* Per-tenant wait+pending cap (0 = disabled, valid 1..64) */
    int    queue_timeout_ms;      /* Default wait-queue expiry timeout in ms (0 = disabled, valid 0..300000) */
} TriPiSchedulerConfig;

typedef struct {
    char template_id[64];
    bool enable_thinking;
    char media_digest[TRIPI_SHA256_HEX];
    char tenant_id[64];
    char conversation_id[128];
    char recall_digest[TRIPI_SHA256_HEX]; /* "" for split-prefix checkpoint boundary */
} TriPiPrefixIdentity;

typedef struct {
    const int32_t       *prompt_ids;
    const float         *prompt_embeds;    /* Optional [n_prompt, H] for multimodal (forces B=1) */
    int32_t              n_prompt;
    int32_t              prefix_len;       /* Stable prefix boundary (0 = no checkpoint attempt) */
    TriPiPrefixIdentity  prefix_id;
    bool                 pin_checkpoint;   /* Hold checkpoint pin while active (also testable) */
    bool                 save_turn_checkpoint; /* Zero-copy save active slot at turn end for multi-turn reuse */
    bool                 stream;
    TriPiGenParams       gp;
    /* Optional immutable request options (deep-copied into owned request state on publication;
     * NULL preserves exact zero-initialized legacy behavior with empty default options). */
    const TriPiReqOptions *opts;
    /* Optional Tier 2 #8 MKKV v1/v2 page payload (deep-copied by submit(), single-stream only) */
    const uint8_t       *mkkv_v2_blob;
    size_t               mkkv_v2_len;
    int32_t              mkkv_pos_offset;
    /* Optional Tier 2 #10 flat -1-delimited literal-hint token blocks (deep-copied by submit()) */
    const int32_t       *literal_hint_ids;
    int32_t              literal_hint_len;
    /* Optional zero-copy ref-counted MKKV page handle (borrowed when mkkv_v2_ref_release != NULL;
     * ownership transfers to TriPiSchedReq ONLY on TRIPI_SCHED_OK / non-NULL return). */
    void                *mkkv_v2_ref;
    void                *mkkv_v2_ref_ctx;
    void               (*mkkv_v2_ref_release)(void *ctx, void *ref);
    /* S1 per-request fairness & queue-expiry controls (zero-init safe: 0/NULL inherits defaults/policy) */
    TriPiSchedPriority   priority;         /* TRIPI_PRIO_BATCH (-1), TRIPI_PRIO_NORMAL (0), TRIPI_PRIO_INTERACTIVE (1) */
    uint32_t             queue_timeout_ms; /* 0 = inherit server policy; >0 = capped by server policy when policy > 0 */
    const char          *tenant_id;        /* Optional authenticated tenant ID (must not conflict with prefix_id/opts) */
    /* Optional custom stop strings copied internally by submit() */
    /* T2B-1 append-only hybrid-state continuation payload. NEVER insert or reorder
     * fields above this point: TriPiSchedSubmit offsets are ABI-stable. */
    const uint8_t       *hybrid_state_blob;      /* Borrowed or deep-copied page bytes */
    size_t               hybrid_state_len;
    int32_t              hybrid_state_n_pos;     /* Positions already owned by the page */
    int                  hybrid_state_family;    /* 0 = none, 1 = cascade, 2 = qwen4 */
    uint8_t              hybrid_expected_model_fp[32];
    uint8_t              hybrid_expected_tok_fp[32];
    void                *hybrid_state_ref;       /* Optional zero-copy handle (ownership
                                                  * transfers ONLY on TRIPI_SCHED_OK) */
    void                *hybrid_state_ref_ctx;
    void               (*hybrid_state_ref_release)(void *ctx, void *ref);
    /* Appended last: expected loaded-adapter fingerprint enforced on restore
     * (all-zero when no adapter is loaded). */
    uint8_t              hybrid_expected_adapter_fp[32];
    /* p10b append-only MongrelKV attention-sculpting & live cite-lock config (NULL = off). */
    const TriPiMkkvAttnSculpt *mkkv_attn_sculpt;
    /* Wave 1 append-only MongrelKV origin & single-pass hydrated FP16 page ownership
     * (transfers to TriPiSchedReq ONLY on TRIPI_SCHED_OK / non-NULL return). */
    int64_t              mkkv_captured_token_origin;
    const void          *mkkv_hydrated_page;
    void                *mkkv_hydrated_ctx;
    void               (*mkkv_hydrated_release)(void *ctx, void *page);
    /* Append-only: optional Canvas M-RoPE [3 * n_prompt] positions + generation delta */
    const int32_t       *prompt_mrope_pos;
    int32_t              prompt_mrope_delta;
    int32_t              prompt_mrope_sec[3];
} TriPiSchedSubmit;

typedef struct {
    int      effective_batch_cap;
    int      compat_batch_cap;
    int      mem_batch_cap;
    int      slot_pool_cap;
    int      active_requests;
    int      queued_requests;
    int      spec_k_current;
    uint64_t total_submitted;
    uint64_t total_completed;
    uint64_t total_cancelled;
    uint64_t batched_steps;
    uint64_t batched_tokens;
    int      max_observed_batch;
    uint64_t prefix_hits;
    uint64_t prefix_misses;
    uint64_t prefix_saves;
    uint64_t prefix_evictions;
    uint64_t prefix_evict_blocked;
    int      prefix_entries;
    int      prefix_pinned;
    uint64_t sse_pauses;
    uint64_t sse_cancels;
    uint64_t req_gen_last;
    uint64_t single_to_batch_migrations;
    uint64_t mixed_prefill_decode_steps;
    uint64_t meminfo_reads;
    uint64_t meminfo_cache_hits;
    uint64_t disk_ckpt_hits;
    uint64_t disk_ckpt_saves;
    uint64_t disk_ckpt_rejects;
    uint64_t disk_ckpt_last_bytes;
    /* W9.2 adaptive batch size. Append-only tail: never reorder or rename earlier fields
     * (the /metrics schema is positional-stable and prints these separately). */
    int      adaptive_b_enabled;         /* 1 when TRIPI_SCHED_ADAPTIVE_B=1 and the backend can batch (default 0) */
    int      adaptive_b_class;           /* Admission cap class (0:B=1, 1:B=2, 2:B=3..4, 3:B=5..8); -1 = no cap yet */
    uint64_t adaptive_b_switches;        /* Hysteresis-confirmed changes of adaptive_b_class */
    double   ewma_plain_ms_class[4];     /* EWMA ms per committed token per request, per class (plain decode steps) */
    double   mean_b_class[4];            /* EWMA of the observed decode batch size, per class */
    uint32_t samples_class[4];           /* Plain decode steps observed per class (class is trusted at >= 8) */
    /* W9.1 separate batched LM-head and sampler timings (append-only tail). */
    double   batch_head_ms;              /* Cumulative batched LM-head time (ms) */
    double   batch_sampler_ms;           /* Cumulative batched sampler time (ms) */
    uint64_t batch_head_calls;           /* Number of batched LM-head calls */
    uint64_t batch_sampler_calls;        /* Number of batched sampler calls */
    /* S1 centralized queue admission, fairness & expiry telemetry (append-only tail). */
    int      pending_requests;           /* Pre-publication in-flight submit reservations */
    int      max_queued_cap;             /* Effective global wait+pending cap (1..256) */
    int      max_queued_per_tenant_cap;  /* Effective per-tenant wait+pending cap (0 = disabled, 1..64) */
    int      queue_timeout_policy_ms;    /* Effective default policy timeout in ms (0 = disabled) */
    uint64_t total_expired;              /* Submitted requests expired in queue (TRIPI_FINISH_TIMEOUT) */
    uint64_t queue_rejections_global;    /* Rejections due to TRIPI_SCHED_ERR_FULL_GLOBAL (503) */
    uint64_t queue_rejections_tenant;    /* Rejections due to TRIPI_SCHED_ERR_FULL_TENANT (429) */
    uint64_t queue_rejections_shutdown;  /* Rejections due to TRIPI_SCHED_ERR_SHUTDOWN (503) */
    uint64_t queue_timeouts;             /* Total queue timeouts (pre-publish 408 + in-queue TRIPI_FINISH_TIMEOUT) */
    uint64_t queue_starvation_boosts;    /* Anti-starvation promotions of waiting lower-priority work */
    uint64_t queue_batch_drains;         /* Active batch admission pauses to drain for incompatible waiters */
} TriPiSchedStats;

typedef struct TriPiScheduler TriPiScheduler;
typedef struct TriPiSchedReq  TriPiSchedReq;

void        tripi_scheduler_config_default(TriPiSchedulerConfig *cfg);
int         tripi_scheduler_config_validate(const TriPiSchedulerConfig *cfg,
                                            char *err_buf, size_t err_cap);
int         tripi_sched_submit_status_http(TriPiSchedSubmitStatus status);
const char *tripi_sched_submit_status_str(TriPiSchedSubmitStatus status);
const char *tripi_sched_finish_reason_str(TriPiSchedFinishReason reason);

/* Create scheduler that exclusively owns `eng` on its single inference thread. */
TriPiScheduler *tripi_scheduler_create(TriPiEngine *eng, const TriPiSchedulerConfig *cfg);
void            tripi_scheduler_destroy(TriPiScheduler *sched);

/* Signal shutdown, cancel all queued/active requests cleanly, and join inference + timer threads. */
void            tripi_scheduler_stop(TriPiScheduler *sched);

/* Run an exclusive callback on the scheduler thread (e.g. Mali-G720 vision encode) so
 * GPU/NPU hardware never contends with language inference. */
int             tripi_scheduler_run_exclusive(TriPiScheduler *sched, int (*fn)(void *ctx), void *ctx);

/* Submit an inference request with typed admission outcome (S1).
 * Returns a refcounted handle on TRIPI_SCHED_OK (caller holds 1 ref and MUST release it via
 * tripi_sched_req_release()). On any non-OK status returns NULL, sets *out_status if non-NULL,
 * leaves caller's borrowed mkkv_v2_ref untouched, and releases any pending reservation. */
TriPiSchedReq  *tripi_scheduler_submit_ex(TriPiScheduler *sched, const TriPiSchedSubmit *sub,
                                          TriPiSchedSubmitStatus *out_status);

/* Legacy wrapper around tripi_scheduler_submit_ex(). Returns NULL on any error. */
TriPiSchedReq  *tripi_scheduler_submit(TriPiScheduler *sched, const TriPiSchedSubmit *sub);

/* Request handle API (thread-safe, dual-refcounted between network worker and inference thread) */
uint64_t               tripi_sched_req_gen(const TriPiSchedReq *req);
int                    tripi_sched_req_wake_fd(const TriPiSchedReq *req);
bool                   tripi_sched_req_is_done(const TriPiSchedReq *req);
bool                   tripi_sched_req_was_cancelled(const TriPiSchedReq *req);
bool                   tripi_sched_req_was_timed_out(const TriPiSchedReq *req);
TriPiSchedFinishReason tripi_sched_req_finish_reason(const TriPiSchedReq *req);
TriPiSchedPriority     tripi_sched_req_priority(const TriPiSchedReq *req);
const char            *tripi_sched_req_tenant_id(const TriPiSchedReq *req);
bool            tripi_sched_req_was_prefix_hit(const TriPiSchedReq *req);
int             tripi_sched_req_cached_tokens(const TriPiSchedReq *req);
const char     *tripi_sched_req_prefix_key(const TriPiSchedReq *req);
const char     *tripi_sched_req_ctx_key(const TriPiSchedReq *req);
const TriPiReqOptions *tripi_sched_req_options(const TriPiSchedReq *req);
bool            tripi_sched_req_was_mkkv_injected(const TriPiSchedReq *req);
int             tripi_sched_req_mkkv_tokens(const TriPiSchedReq *req);
double          tripi_sched_req_mkkv_dequant_ms(const TriPiSchedReq *req);
double          tripi_sched_req_mkkv_inject_ms(const TriPiSchedReq *req);
bool            tripi_sched_req_mkkv_attn_sculpt_active(const TriPiSchedReq *req);
int32_t         tripi_sched_req_mkkv_decode_pos_shift(const TriPiSchedReq *req);
bool            tripi_sched_req_mkkv_cite_lock_triggered(const TriPiSchedReq *req);
const char     *tripi_sched_req_mkkv_cited_chunk_id(const TriPiSchedReq *req);
bool            tripi_sched_req_was_hybrid_restored(const TriPiSchedReq *req);
double          tripi_sched_req_hybrid_inject_ms(const TriPiSchedReq *req);

/* Pop the next complete UTF-8 token fragment from the non-blocking SSE queue.
 * Returns:
 *   1 if a fragment was popped (caller frees *out_data),
 *   0 if queue is currently empty and request is still running,
 *  -1 if queue is empty and request is finished (check tripi_sched_req_result()).
 */
int             tripi_sched_req_pop_chunk(TriPiSchedReq *req, int32_t *out_tok,
                                          char **out_data, size_t *out_len);

/* Callback for allocation-free coalesced drain of queued SSE fragments. `data` is NUL-terminated
 * and valid only for the duration of the call. */
typedef void (*TriPiSseChunkCb)(int32_t tok_id, const char *data, size_t len, void *user);

/* Drain every complete UTF-8 fragment queued at call time, exactly once each and in order
 * (fragments queued later stay queued). Deep queues are detached in slices so the callbacks
 * never run under the request lock. Token-sized fragments are delivered without any heap
 * allocation.
 * Returns:
 *   >0 : number of fragments delivered to cb,
 *    0 : queue was empty and request is still running,
 *   -1 : queue was empty and request is finished.
 */
int             tripi_sched_req_drain_chunks(TriPiSchedReq *req, TriPiSseChunkCb cb, void *user);

/* Signal client disconnect or server shutdown from network thread. */
void            tripi_sched_req_cancel(TriPiSchedReq *req, const char *reason);

/* Block until request finishes (for non-streaming callers or final usage/stats collection). */
int             tripi_sched_req_wait_done(TriPiSchedReq *req, int32_t **out_ids_opt,
                                          int *out_n_ids_opt, TriPiGenStats *out_stats_opt);

/* Decrement caller refcount; frees request + remaining buffers when both sides release. */
void            tripi_sched_req_release(TriPiSchedReq *req);

/* Prefix checkpoint pin/unpin controls (for active restoration & deterministic pressure tests) */
int             tripi_scheduler_pin_prefix(TriPiScheduler *sched, const char *key_hex);
int             tripi_scheduler_unpin_prefix(TriPiScheduler *sched, const char *key_hex);
void            tripi_scheduler_stats(TriPiScheduler *sched, TriPiSchedStats *out);
void            tripi_scheduler_tenant_counts(TriPiScheduler *sched, const char *tenant_id,
                                              int *out_pending, int *out_queued, int *out_active);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_SCHEDULER_H */
