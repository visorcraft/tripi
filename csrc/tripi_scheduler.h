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
#include "tripi_req_opts.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_SCHED_MAX_BATCH      8
#define TRIPI_SCHED_MAX_CAP_BATCH  64   /* Max backend capability batch (e.g. PixelLM B=64) */
#define TRIPI_SCHED_MAX_SLOTS      16
#define TRIPI_SCHED_MAX_FLAT_ROWS  512
#define TRIPI_SCHED_MAX_VERIFY_ROW 16   /* draft_k + 1 <= 16 */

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
     * ownership transfers to TriPiSchedReq only when tripi_scheduler_submit() returns non-NULL). */
    void                *mkkv_v2_ref;
    void                *mkkv_v2_ref_ctx;
    void               (*mkkv_v2_ref_release)(void *ctx, void *ref);
    /* Optional custom stop strings copied internally by submit() */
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
} TriPiSchedStats;

typedef struct TriPiScheduler TriPiScheduler;
typedef struct TriPiSchedReq  TriPiSchedReq;

void tripi_scheduler_config_default(TriPiSchedulerConfig *cfg);

/* Create scheduler that exclusively owns `eng` on its single inference thread. */
TriPiScheduler *tripi_scheduler_create(TriPiEngine *eng, const TriPiSchedulerConfig *cfg);
void            tripi_scheduler_destroy(TriPiScheduler *sched);

/* Signal shutdown, cancel all queued/active requests cleanly, and join the inference thread. */
void            tripi_scheduler_stop(TriPiScheduler *sched);

/* Run an exclusive callback on the scheduler thread (e.g. Mali-G720 vision encode) so
 * GPU/NPU hardware never contends with language inference. */
int             tripi_scheduler_run_exclusive(TriPiScheduler *sched, int (*fn)(void *ctx), void *ctx);

/* Submit an inference request. Returns a refcounted handle (caller holds 1 ref and MUST
 * release it via tripi_sched_req_release()). Returns NULL on shutdown or OOM. */
TriPiSchedReq  *tripi_scheduler_submit(TriPiScheduler *sched, const TriPiSchedSubmit *sub);

/* Request handle API (thread-safe, dual-refcounted between network worker and inference thread) */
uint64_t        tripi_sched_req_gen(const TriPiSchedReq *req);
int             tripi_sched_req_wake_fd(const TriPiSchedReq *req);
bool            tripi_sched_req_is_done(const TriPiSchedReq *req);
bool            tripi_sched_req_was_cancelled(const TriPiSchedReq *req);
bool            tripi_sched_req_was_prefix_hit(const TriPiSchedReq *req);
int             tripi_sched_req_cached_tokens(const TriPiSchedReq *req);
const char     *tripi_sched_req_prefix_key(const TriPiSchedReq *req);
const char     *tripi_sched_req_ctx_key(const TriPiSchedReq *req);
const TriPiReqOptions *tripi_sched_req_options(const TriPiSchedReq *req);
bool            tripi_sched_req_was_mkkv_injected(const TriPiSchedReq *req);
int             tripi_sched_req_mkkv_tokens(const TriPiSchedReq *req);
double          tripi_sched_req_mkkv_dequant_ms(const TriPiSchedReq *req);
double          tripi_sched_req_mkkv_inject_ms(const TriPiSchedReq *req);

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

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_SCHEDULER_H */
