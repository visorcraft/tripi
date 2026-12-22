/*
 * tripi_embed_batch.h - Micro-Batched Embedding Scheduler & Co-Residency Admission (V3).
 *
 * Composes cleanly on top of V1/V2 embedding contracts (tripi_embed_static.h, tripi_embed.h),
 * S2 device leases (tripi_device_lease.h), and S3/S4 model management (tripi_model_manager.h):
 *
 *   - Splits multi-input embedding requests (including 16, 32, 64+ inputs) into bounded
 *     compatible micro-batches respecting native slot cap (max_batch_slots, e.g. 4 or 8)
 *     and token/padding compatibility bounds.
 *   - Two-level fair round-robin scheduling (across active tenants, then across concurrent
 *     jobs within a tenant) guarantees single-input interactive requests and competing
 *     tenants are never starved behind large multi-input arrays.
 *   - Preserves per-input attention masks, sequence lengths, authoritative pooling positions,
 *     original output indices, hidden-buffer 0x7FC0BEEF sentinel verification, and
 *     cooperative cancellation checks between micro-batch passes.
 *   - Maintains strictly separate telemetry for single-owner serial execution versus
 *     true kernel-batched execution (never conflating the two throughput measurements).
 *   - Provides tripi_embed_coresidency_check() for optional `--embed-model` co-residency
 *     alongside a primary generation model via TriPiModelManager and TriPiDeviceLease
 *     budgets, defaulting fail-safe to dedicated mode whenever RAM/headroom budgets are
 *     exceeded or an exclusive accelerator lease / quarantine conflict exists.
 *
 * Pure C11, C++17-header compatible; returns typed error codes and never terminates the process.
 */
#ifndef TRIPI_EMBED_BATCH_H
#define TRIPI_EMBED_BATCH_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_device_lease.h"
#include "tripi_embed.h"
#include "tripi_embed_static.h"
#include "tripi_model_manager.h"
#include "tripi_tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_EMBED_BATCH_DEFAULT_SLOTS        4u
#define TRIPI_EMBED_BATCH_HARD_MAX_SLOTS       64u
#define TRIPI_EMBED_BATCH_DEFAULT_QUEUE_DEPTH  64u
#define TRIPI_EMBED_BATCH_HARD_MAX_QUEUE_DEPTH 1024u
#define TRIPI_EMBED_BATCH_TENANT_MAX_LEN       63u

/* ============================================================================
 * Execution Mode & Kernel-Batched Backend Interface
 * ============================================================================ */
typedef enum {
    TRIPI_EMBED_BATCH_EXEC_AUTO         = 0, /* Kernel-batch when forward_batch_hidden != NULL, else serial */
    TRIPI_EMBED_BATCH_EXEC_SERIAL       = 1, /* Force single-owner serial path (1 slot per backend call) */
    TRIPI_EMBED_BATCH_EXEC_KERNEL_BATCH = 2, /* Force true kernel-batched passes (requires forward_batch_hidden) */
} TriPiEmbedBatchExecMode;

/* Per-slot metadata delivered to the kernel-batched backend callback. */
typedef struct {
    const int32_t *token_ids;      /* [seq_len] validated token IDs */
    const uint8_t *attention_mask; /* [seq_len], 1 = active token, 0 = pad token */
    int32_t        seq_len;        /* total tokens in this slot */
    int32_t        active_len;     /* number of non-pad tokens (attention_mask[t] == 1) */
    int32_t        pool_pos;       /* authoritative pooling index: last active for LAST, 0 for CLS, -1 for MEAN/MAX */
    size_t         orig_index;     /* original caller input index (0 .. n_inputs - 1) */
    uint64_t       request_id;     /* scheduler-assigned monotonic request ID */
} TriPiEmbedBatchSlotInput;

/* True kernel-batched forward callback:
 *   - slots[0 .. n_slots-1] holds compatible micro-batch slots (1 <= n_slots <= max_batch_slots).
 *   - Each out_slot_hidden[s] is pre-filled by the scheduler with TRIPI_EMBED_SENTINEL_U32 (0x7FC0BEEF):
 *       * want_all_hidden == false -> [hidden_dim] floats for slot s's pooled/last active position.
 *       * want_all_hidden == true  -> [slots[s].seq_len * hidden_dim] floats for slot s.
 *   - Returns 0 on success, <0 on backend error. */
typedef int (*TriPiEmbedBatchForwardFn)(
    void *ctx,
    const TriPiEmbedBatchSlotInput *slots,
    size_t n_slots,
    bool want_all_hidden,
    float *const *out_slot_hidden,
    char *err_buf,
    size_t err_cap
);

typedef struct {
    /* Optional true kernel-batched forward callback (required for EXEC_KERNEL_BATCH). */
    TriPiEmbedBatchForwardFn forward_batch_hidden;

    /* Optional single-input serial forward callback (matches V2 TriPiEmbedBackendOps::forward_hidden).
     * Used in EXEC_SERIAL mode or as fallback when forward_batch_hidden == NULL. */
    int (*forward_single_hidden)(
        void *ctx,
        const int32_t *token_ids,
        const uint8_t *attention_mask_opt,
        int32_t n_tokens,
        bool want_all_hidden,
        float *out_hidden,
        char *err_buf,
        size_t err_cap
    );

    /* Optional reset invoked between independent passes/sequences. */
    void (*reset)(void *ctx);

    /* Optional destroy hook (called only when cfg.own_backend == true). */
    void (*destroy)(void *ctx);
} TriPiEmbedBatchBackendOps;

/* ============================================================================
 * Separate Serial vs Kernel-Batched Throughput Telemetry
 * ============================================================================ */
typedef struct {
    uint64_t passes;           /* number of backend forward invocations */
    uint64_t multi_slot_passes;/* number of passes with n_slots > 1 (kernel-batch path) */
    uint64_t inputs_encoded;   /* total individual inputs processed by this path */
    uint64_t tokens_encoded;   /* total active tokens processed by this path */
    uint64_t total_exec_ns;    /* cumulative monotonic execution time inside backend+pool */
    size_t   max_slots_used;   /* peak slots packed into a single pass */
    double   avg_slots_per_pass;
    double   inputs_per_sec;
    double   tokens_per_sec;
} TriPiEmbedThroughputStats;

typedef struct {
    TriPiEmbedThroughputStats serial_stats;       /* single-owner serial path telemetry */
    TriPiEmbedThroughputStats kernel_batch_stats; /* true kernel-batched path telemetry */
    uint64_t                  requests_submitted;
    uint64_t                  requests_completed;
    uint64_t                  requests_failed;
    uint64_t                  requests_cancelled;
    uint64_t                  requests_rejected_full;
    uint64_t                  requests_rejected_shutdown;
    uint64_t                  sentinel_failures;
    uint64_t                  fairness_interleaves; /* passes mixing slots from >= 2 jobs or tenants */
    size_t                    active_jobs;
    size_t                    peak_active_jobs;
    size_t                    max_batch_slots;
    bool                      shutting_down;
} TriPiEmbedBatchTelemetry;

/* ============================================================================
 * Batch Scheduler Configuration & Lifecycle
 * ============================================================================ */
typedef struct {
    TriPiEmbedModelMeta     meta;                 /* architecture, pooling, BOS/EOS, MRL, dims */
    int32_t                 default_dim;          /* 0 -> meta.hidden_dim */
    int32_t                 max_tokens_per_input; /* 0 -> min(meta.context_length, 512) or 512 */
    size_t                  max_inputs;           /* 0 -> TRIPI_EMBED_DEFAULT_MAX_INPUTS */
    size_t                  max_total_tokens;     /* 0 -> TRIPI_EMBED_DEFAULT_MAX_TOTAL_TOKENS */
    size_t                  max_input_bytes;      /* 0 -> TRIPI_EMBED_DEFAULT_MAX_INPUT_BYTES */
    size_t                  max_total_bytes;      /* 0 -> TRIPI_EMBED_DEFAULT_MAX_TOTAL_BYTES */
    size_t                  max_output_floats;    /* 0 -> TRIPI_EMBED_DEFAULT_MAX_OUTPUT_FLOATS */
    size_t                  max_mem_bytes;        /* 0 -> 64 MiB */

    /* Micro-batching & fairness controls */
    TriPiEmbedBatchExecMode exec_mode;            /* AUTO (default), SERIAL, or KERNEL_BATCH */
    size_t                  max_batch_slots;      /* native slot cap (0 -> 4, clamped [1, 64]) */
    size_t                  max_batch_tokens;     /* sum of seq_len cap per pass (0 -> max_batch_slots * max_tokens) */
    size_t                  max_seq_len_delta;    /* max(len)-min(len) within one micro-batch (0 = ragged / unlimited) */
    size_t                  max_queue_depth;      /* bounded active/queued jobs (0 -> 64, clamped [1, 1024]) */
    bool                    own_backend;          /* true -> destroy calls ops.destroy(backend_ctx) */
    TriPiEmbedAllocOps      alloc;                /* optional allocator hooks */
} TriPiEmbedBatchConfig;

typedef struct TriPiEmbedBatchScheduler TriPiEmbedBatchScheduler;
typedef struct TriPiEmbedBatchJob       TriPiEmbedBatchJob;

void tripi_embed_batch_config_init(TriPiEmbedBatchConfig *cfg);

TriPiEmbedBatchScheduler *tripi_embed_batch_scheduler_create(
    const char *model_id,
    const TriPiTokenizer *tok_opt,
    const TriPiEmbedBatchBackendOps *ops,
    void *backend_ctx,
    const TriPiEmbedBatchConfig *cfg,
    char *err_buf,
    size_t err_cap
);

/* Shut down worker thread cleanly:
 *   - drain == true  : finishes already admitted jobs unless individually cancelled.
 *   - drain == false : cancels all unfinished jobs immediately between passes.
 * Always joins the worker thread before returning. */
void tripi_embed_batch_scheduler_shutdown(TriPiEmbedBatchScheduler *sched, bool drain);
void tripi_embed_batch_scheduler_destroy(TriPiEmbedBatchScheduler *sched);

/* Submit an embedding request for a tenant (tenant_id_opt == NULL/empty -> "default").
 * Deep-copies all input buffers; returns TRIPI_EMBED_CTX_OK with *out_job on admission. */
TriPiEmbedCtxDetail tripi_embed_batch_submit(
    TriPiEmbedBatchScheduler *sched,
    const char *tenant_id_opt,
    const TriPiEmbedRequest *req,
    TriPiEmbedBatchJob **out_job,
    char *err_buf,
    size_t err_cap
);

/* Cooperative cancellation: takes effect immediately before the next micro-batch pass. */
void tripi_embed_batch_cancel(TriPiEmbedBatchScheduler *sched, TriPiEmbedBatchJob *job);

/* Wait for job completion (timeout_ms == 0 waits indefinitely).
 * On TRIPI_EMBED_OK, moves ownership of the TriPiEmbedResponse into *out_resp. */
TriPiEmbedStatus tripi_embed_batch_wait(
    TriPiEmbedBatchJob *job,
    uint32_t timeout_ms,
    TriPiEmbedResponse *out_resp,
    TriPiEmbedCtxDetail *out_detail_opt,
    char *err_buf,
    size_t err_cap
);

void tripi_embed_batch_job_release(TriPiEmbedBatchJob *job);

/* Convenience synchronous encode through the fair micro-batch scheduler (thread-safe). */
TriPiEmbedStatus tripi_embed_batch_encode_sync(
    TriPiEmbedBatchScheduler *sched,
    const char *tenant_id_opt,
    const TriPiEmbedRequest *req,
    uint32_t timeout_ms,
    TriPiEmbedResponse *out_resp,
    TriPiEmbedCtxDetail *out_detail_opt,
    char *err_buf,
    size_t err_cap
);

/* Snapshot & reset separate serial vs kernel-batched telemetry. */
void tripi_embed_batch_telemetry_snapshot(
    const TriPiEmbedBatchScheduler *sched,
    TriPiEmbedBatchTelemetry *out_tel
);
void tripi_embed_batch_telemetry_reset(TriPiEmbedBatchScheduler *sched);

/* ============================================================================
 * Optional `--embed-model` Co-Residency Admission Helper
 *
 * Evaluates whether an embedding model can safely co-reside alongside a primary
 * chat/generation model under TriPiModelManager RAM/headroom budgets and
 * TriPiDeviceLease accelerator exclusivity / quarantine constraints.
 *
 * Fail-safe default: returns TRIPI_EMBED_RESIDENCY_DEDICATED whenever opt-in is
 * off, budgets are exceeded, headroom is insufficient, or an accelerator lease /
 * quarantine conflict exists.
 * ============================================================================ */
typedef enum {
    TRIPI_EMBED_RESIDENCY_DEDICATED  = 0, /* Safe default: run in dedicated mode, do not co-reside */
    TRIPI_EMBED_RESIDENCY_CORESIDENT = 1, /* Approved to co-reside alongside primary model */
} TriPiEmbedResidencyMode;

typedef enum {
    TRIPI_EMBED_CORES_ADMITTED               = 0,
    TRIPI_EMBED_CORES_DENIED_DISABLED        = 1, /* --embed-model co-residency not enabled */
    TRIPI_EMBED_CORES_DENIED_INVALID_ARGS    = 2, /* missing/invalid budgets or zero memory estimate */
    TRIPI_EMBED_CORES_DENIED_WRONG_ROLE      = 3, /* role is not EMBED or EMBED_STATIC */
    TRIPI_EMBED_CORES_DENIED_RAM_BUDGET      = 4, /* primary + embed peak exceeds shared RAM budget */
    TRIPI_EMBED_CORES_DENIED_HEADROOM        = 5, /* remaining RAM after peak falls below headroom */
    TRIPI_EMBED_CORES_DENIED_ACCEL_CONFLICT  = 6, /* exclusive accelerator lease conflict (NPU/GPU/VPU) */
    TRIPI_EMBED_CORES_DENIED_DEV_QUARANTINED = 7, /* requested accelerator domain is quarantined */
    TRIPI_EMBED_CORES_DENIED_MGR_SHUTDOWN    = 8, /* model manager is shutting down */
} TriPiEmbedCoresidencyReason;

typedef struct {
    bool                  enable_coresidency;     /* opt-in (--embed-model co-residency); false -> DEDICATED */
    TriPiModelRole        embed_role;             /* must be TRIPI_MODEL_ROLE_EMBED or EMBED_STATIC */
    TriPiDevicePolicy     embed_device_policy;    /* CPU strongly preferred for co-residency */
    uint32_t              embed_device_domains;   /* explicit TriPiLeaseDeviceDomain mask (0 -> derive from policy) */
    TriPiModelMemEstimate embed_mem;              /* RAM estimate breakdown (model + peak + kv + buffers) */
    uint64_t              primary_reserved_bytes; /* optional floor when mgr_opt == NULL or primary pre-load */
    uint32_t              primary_device_domains; /* optional active primary device mask when lease_reg_opt == NULL */
    uint64_t              ram_budget_bytes;       /* optional override (0 -> query mgr_opt stats) */
    uint64_t              min_headroom_bytes;     /* minimum free RAM headroom required after peak co-residency */
} TriPiEmbedCoresidencyRequest;

typedef struct {
    TriPiEmbedResidencyMode     mode;
    TriPiEmbedCoresidencyReason reason;
    uint64_t                    ram_budget_bytes;
    uint64_t                    current_reserved_bytes;
    uint64_t                    embed_steady_bytes;
    uint64_t                    embed_peak_bytes;
    uint64_t                    projected_peak_bytes;
    uint64_t                    required_headroom_bytes;
    uint64_t                    remaining_after_steady_bytes;
    uint64_t                    remaining_after_peak_bytes;
    uint32_t                    active_accel_domains;
    uint32_t                    requested_embed_domains;
    uint32_t                    quarantined_domains;
    char                        diagnostic[256];
} TriPiEmbedCoresidencyDecision;

void tripi_embed_coresidency_request_init(TriPiEmbedCoresidencyRequest *req);

TriPiEmbedResidencyMode tripi_embed_coresidency_check(
    TriPiModelManager *mgr_opt,
    TriPiDeviceLeaseRegistry *lease_reg_opt,
    const TriPiEmbedCoresidencyRequest *req,
    TriPiEmbedCoresidencyDecision *out_decision
);

const char *tripi_embed_residency_mode_name(TriPiEmbedResidencyMode mode);
const char *tripi_embed_coresidency_reason_name(TriPiEmbedCoresidencyReason reason);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_EMBED_BATCH_H */
