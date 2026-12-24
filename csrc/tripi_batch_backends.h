/*
 * tripi_batch_backends.h - Per-backend continuous batching coordinators (B=2,4,8)
 *                          and capability/eligibility predicates (X4).
 *
 * Covers:
 *   1. Per-backend capability & eligibility gate (tripi_batch_backend_eligible)
 *      enforcing explicit MKKV, literal-hint, KV layout, fixed-graph & geometry guards.
 *   2. NVMe-streamed MoE coordinator (TriPiMoeBatchCoord): ref-counted cross-slot
 *      expert pins, deduplicated read planning, deterministic B=1 parity reduction,
 *      and strict per-slot activation isolation.
 *   3. LoopRes coordinator (TriPiLoopResBatchCoord): per-sequence loop pass (0..R-1),
 *      owned residual banks, KV & recurrent snapshots, ragged batching, rollback &
 *      mid-pass cancellation matching serialized execution.
 *   4. FLUNG coordinator (TriPiFlungBatchCoord): per-sequence flow step, deterministic
 *      per-sequence RNG seed, owned latent/hint state, per-sequence stopping, and
 *      compatible-step grouping matching per-seed isolated execution.
 *   5. Multimodal prefill coordinator (TriPiMmPrefillBatchCoord): per-input media
 *      placeholder spans, embedding offsets, SHA-256 media identity, compatible-shape
 *      grouping, collision-free cache keys, and sticky vision_gpu_faulted CPU fallback.
 */
#ifndef TRIPI_BATCH_BACKENDS_H
#define TRIPI_BATCH_BACKENDS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_hash.h"
#include "tripi_stream_policy.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_BATCH_MAX_B            8
#define TRIPI_BATCH_MAX_SLOTS        16
#define TRIPI_BATCH_MAX_EXPERTS_K    32
#define TRIPI_BATCH_MAX_LOOPS        16
#define TRIPI_BATCH_MAX_SUPERBLOCKS  32
#define TRIPI_BATCH_FLUNG_MAX_BLOCK  256
#define TRIPI_BATCH_MM_MAX_SPANS     16
#define TRIPI_BATCH_MM_CACHE_DEFAULT 64

typedef enum {
    TRIPI_BATCH_OK               =  0,
    TRIPI_BATCH_ERR_INVALID      = -1,
    TRIPI_BATCH_ERR_OOM          = -2,
    TRIPI_BATCH_ERR_CAPACITY     = -3,
    TRIPI_BATCH_ERR_PIN_PRESSURE = -4,
    TRIPI_BATCH_ERR_INCOMPATIBLE = -5,
    TRIPI_BATCH_ERR_CANCELLED    = -6,
    TRIPI_BATCH_ERR_BOUNDS       = -7,
    TRIPI_BATCH_ERR_STATE        = -8,
    TRIPI_BATCH_ERR_FAULT        = -9,
} TriPiBatchStatus;

/* ============================================================================
 * 1. Per-Backend Capability & Eligibility Predicates
 * ============================================================================ */

typedef enum {
    TRIPI_BATCH_BACKEND_NVME_MOE   = 0,
    TRIPI_BATCH_BACKEND_LOOPRES    = 1,
    TRIPI_BATCH_BACKEND_FLUNG      = 2,
    TRIPI_BATCH_BACKEND_MM_PREFILL = 3,
} TriPiBatchBackendKind;

typedef enum {
    TRIPI_BATCH_ELIGIBLE                    = 0,
    TRIPI_BATCH_REJECT_INVALID_ARG          = 1,
    TRIPI_BATCH_REJECT_UNSUPPORTED_BACKEND  = 2,
    TRIPI_BATCH_REJECT_BATCH_SIZE           = 3,
    TRIPI_BATCH_REJECT_MKKV_ACTIVE          = 4,
    TRIPI_BATCH_REJECT_LITERAL_HINT         = 5,
    TRIPI_BATCH_REJECT_MIXED_KV_LAYOUT      = 6,
    TRIPI_BATCH_REJECT_FIXED_GRAPH          = 7,
    TRIPI_BATCH_REJECT_SPEC_UNVERIFIED      = 8,
    TRIPI_BATCH_REJECT_UNSUPPORTED_GEOMETRY = 9,
    TRIPI_BATCH_REJECT_HYBRID_STATE_ACTIVE  = 10, /* Append-only: hybrid-state turns are B=1 */
} TriPiBatchRejectReason;

typedef struct {
    TriPiBatchBackendKind backend;
    int32_t               requested_batch;          /* Requested B (1..8; batching tests 2,4,8) */
    int32_t               backend_max_batch;        /* Proven backend cap (must be 1, 2, 4, or 8) */
    int32_t               max_slots;                /* Available slot capacity */
    bool                  has_mkkv;                 /* Explicit restriction: rejects B > 1 */
    bool                  has_literal_hints;        /* Explicit restriction: rejects B > 1 */
    bool                  has_mixed_kv_layout;      /* Rejects B > 1 on incompatible KV profiles */
    bool                  is_fixed_graph;           /* Fixed compiled graph (e.g. .tnpu) */
    bool                  fixed_graph_batch_proven; /* Only true if fixed graph proves this B */
    bool                  speculative_verify;       /* Batched speculative verification requested */
    bool                  verify_batch_proven;      /* Only true if batched verify is proven */

    /* Backend-specific geometry parameters */
    int32_t               hidden_dim;
    int32_t               n_layers;
    int32_t               n_experts;                /* NVMe-MoE */
    int32_t               top_k;                    /* NVMe-MoE */
    int32_t               num_loops;                /* LoopRes (>= 2) */
    int32_t               block_size;               /* FLUNG */
    int32_t               flow_steps;               /* FLUNG (>= 2) */
    int32_t               proj_dim;                 /* MM prefill */
    int32_t               patch_step;               /* MM prefill (patch_size * n_merge) */
    bool                  has_hybrid_state;          /* Append-only: rejects B > 1 */
} TriPiBatchEligibilityQuery;

bool tripi_batch_backend_eligible(
    const TriPiBatchEligibilityQuery *q,
    TriPiBatchRejectReason *out_reason,
    char *err_buf,
    size_t err_cap
);

const char *tripi_batch_reject_reason_str(TriPiBatchRejectReason reason);
const char *tripi_batch_backend_name(TriPiBatchBackendKind kind);

/* ============================================================================
 * 2. NVMe-Streamed MoE Continuous Batching Coordinator (TriPiMoeBatchCoord)
 * ============================================================================ */

typedef struct {
    int32_t max_slots;      /* 1..TRIPI_BATCH_MAX_SLOTS */
    int32_t max_batch;      /* Proven cap: 2, 4, or 8 (or 1) */
    int32_t n_layers;       /* > 0 */
    int32_t n_experts;      /* > 0 */
    int32_t top_k;          /* 1..TRIPI_BATCH_MAX_EXPERTS_K, <= n_experts */
    int32_t hidden_dim;     /* > 0 */
    int32_t cache_capacity; /* Resident expert cache entries (>= top_k) */
} TriPiMoeBatchConfig;

typedef struct {
    int32_t layer;
    int32_t n_slots;
    int32_t total_slot_refs;
    int32_t n_unique_experts;
    int32_t n_cache_hits;
    int32_t n_reads_to_issue;
    int32_t dedup_reads_saved;
    int32_t unique_experts[TRIPI_BATCH_MAX_B * TRIPI_BATCH_MAX_EXPERTS_K];
    int32_t read_experts[TRIPI_BATCH_MAX_B * TRIPI_BATCH_MAX_EXPERTS_K];
} TriPiMoeReadPlan;

typedef struct {
    uint64_t pin_hits;
    uint64_t pin_misses;
    uint64_t evictions;
    uint64_t evictions_blocked_by_pin;
    uint64_t pin_pressure_rejects;
    uint64_t total_reads_scheduled;
    uint64_t dedup_reads_saved;
    uint64_t layers_executed;
    int32_t  cached_entries;
    int32_t  pinned_entries;
} TriPiMoeBatchStats;

/* Deterministic per-expert compute kernel callback for parity testing & execution.
 * Must NOT mutate in_act; writes expert output into out_partial[0..hidden_dim-1]. */
typedef int (*TriPiMoeExpertKernelFn)(
    int32_t layer,
    int32_t expert_id,
    const float *in_act,
    float *out_partial,
    int32_t hidden_dim,
    void *user
);

typedef struct TriPiMoeBatchCoord TriPiMoeBatchCoord;

TriPiMoeBatchCoord *tripi_moe_batch_create(const TriPiMoeBatchConfig *cfg);
void                tripi_moe_batch_destroy(TriPiMoeBatchCoord *coord);

/* Attach an optional opt-in TriPiRoutingPrefetcher (NULL detaches). */
void tripi_moe_batch_attach_prefetcher(TriPiMoeBatchCoord *coord, TriPiRoutingPrefetcher *pf);

int  tripi_moe_batch_alloc_slot(TriPiMoeBatchCoord *coord, uint32_t seq_id, int32_t *out_slot);
int  tripi_moe_batch_free_slot(TriPiMoeBatchCoord *coord, int32_t slot_id);

/* Expose distinct, per-slot owned input/output activation buffer pointers. */
int  tripi_moe_batch_slot_buffers(
    TriPiMoeBatchCoord *coord,
    int32_t slot_id,
    float **out_in_act,
    float **out_out_act,
    int32_t *out_hidden_dim
);

/* Populate a slot's per-layer routing table (validates IDs, uniqueness, finite weights). */
int  tripi_moe_batch_set_route(
    TriPiMoeBatchCoord *coord,
    int32_t slot_id,
    int32_t layer,
    const int32_t *expert_ids,
    const float *expert_wts,
    int32_t top_k
);

/* Acquire/release ref-counted expert pins for a single slot (never evicts pinned experts). */
int  tripi_moe_batch_pin_slot(TriPiMoeBatchCoord *coord, int32_t slot_id);
int  tripi_moe_batch_unpin_slot(TriPiMoeBatchCoord *coord, int32_t slot_id);

/* Query resident state and pin refcount for (layer, expert_id). */
int  tripi_moe_batch_expert_pin_count(
    TriPiMoeBatchCoord *coord,
    int32_t layer,
    int32_t expert_id,
    bool *out_resident
);

/* Compute deduplicated read schedule across active slots without executing kernels. */
int  tripi_moe_batch_schedule_reads(
    TriPiMoeBatchCoord *coord,
    int32_t layer,
    const int32_t *slot_ids,
    int32_t n_slots,
    TriPiMoeReadPlan *out_plan
);

/* Execute one MoE layer across slot_ids[0..n_slots-1]:
 *   1. Plans deduplicated reads and atomically pins all experts across the batch.
 *   2. Processes unique experts in `completion_order_opt` (or ascending expert_id if NULL),
 *      writing into strictly isolated per-slot partial buffers.
 *   3. Reduces each slot strictly in canonical k=0..top_k-1 order (bit-exact B=1 parity).
 *   4. Unpins batch experts cleanly on exit (even on error). */
int  tripi_moe_batch_execute_layer(
    TriPiMoeBatchCoord *coord,
    int32_t layer,
    const int32_t *slot_ids,
    int32_t n_slots,
    const int32_t *completion_order_opt,
    int32_t n_completion_order,
    TriPiMoeExpertKernelFn kernel_fn,
    void *user,
    TriPiMoeReadPlan *out_plan_opt
);

void tripi_moe_batch_stats(TriPiMoeBatchCoord *coord, TriPiMoeBatchStats *out);

/* ============================================================================
 * 3. LoopRes Continuous Batching Coordinator (TriPiLoopResBatchCoord)
 * ============================================================================ */

typedef struct {
    int32_t  max_slots;              /* 1..TRIPI_BATCH_MAX_SLOTS */
    int32_t  max_batch;              /* Proven cap: 1, 2, 4, or 8 */
    int32_t  num_loops;              /* R >= 2, <= TRIPI_BATCH_MAX_LOOPS */
    int32_t  num_superblocks;        /* 1..TRIPI_BATCH_MAX_SUPERBLOCKS */
    int32_t  hidden_dim;             /* > 0 */
    uint32_t max_kv_tokens;          /* > 0 */
    int32_t  kv_state_floats;        /* Per-token KV floats owned by slot (> 0) */
    int32_t  recurrent_state_floats; /* Per-slot recurrent state floats (>= 0) */
} TriPiLoopResBatchConfig;

typedef struct {
    bool     active;
    bool     cancelled;
    uint32_t seq_id;
    int32_t  cur_pass;
    int32_t  cur_sb;
    uint32_t kv_pos;
    uint32_t committed_kv_pos;
    uint64_t tokens_committed;
    bool     has_snapshot;
} TriPiLoopResSlotInfo;

/* Callback executed for one (slot, token_idx, pass, superblock) step on isolated slot state.
 * Return TRIPI_BATCH_OK to continue, or TRIPI_BATCH_ERR_CANCELLED to simulate mid-pass cancel. */
typedef int (*TriPiLoopResPassFn)(
    uint32_t seq_id,
    int32_t slot_id,
    int32_t token_idx,
    int32_t pass_idx,
    int32_t sb_idx,
    float *hidden,
    const float *residual_bank,
    int32_t bank_slots_valid,
    float *kv_row_cur,
    float *recurrent_state,
    int32_t hidden_dim,
    int32_t kv_state_floats,
    int32_t recurrent_state_floats,
    void *user
);

typedef struct TriPiLoopResBatchCoord TriPiLoopResBatchCoord;

TriPiLoopResBatchCoord *tripi_loopres_batch_create(const TriPiLoopResBatchConfig *cfg);
void                    tripi_loopres_batch_destroy(TriPiLoopResBatchCoord *coord);

int tripi_loopres_batch_alloc_slot(
    TriPiLoopResBatchCoord *coord,
    uint32_t seq_id,
    const float *init_hidden,
    const float *init_recurrent_opt,
    int32_t *out_slot
);
int tripi_loopres_batch_free_slot(TriPiLoopResBatchCoord *coord, int32_t slot_id);

/* Capture / restore explicit KV + recurrent + residual + hidden snapshot checkpoint. */
int tripi_loopres_batch_snapshot(TriPiLoopResBatchCoord *coord, int32_t slot_id);
int tripi_loopres_batch_rollback(TriPiLoopResBatchCoord *coord, int32_t slot_id);

/* Cancel a sequence cleanly (rolls back any uncommitted mid-pass mutations if snapshotted). */
int tripi_loopres_batch_cancel(TriPiLoopResBatchCoord *coord, int32_t slot_id);

/* Execute ragged batch across slot_ids[0..n_slots-1] with per-slot token_counts[i] across
 * passes 0..R-1 synchronously per token wave without sharing mutable buffers across slots. */
int tripi_loopres_batch_step_ragged(
    TriPiLoopResBatchCoord *coord,
    const int32_t *slot_ids,
    const int32_t *token_counts,
    int32_t n_slots,
    TriPiLoopResPassFn pass_fn,
    void *user
);

int tripi_loopres_batch_get_state(
    TriPiLoopResBatchCoord *coord,
    int32_t slot_id,
    TriPiLoopResSlotInfo *out_info,
    float *out_hidden_opt,
    float *out_residual_bank_opt,
    float *out_kv_buf_opt,
    float *out_recurrent_opt
);

/* ============================================================================
 * 4. FLUNG Continuous Batching Coordinator (TriPiFlungBatchCoord)
 * ============================================================================ */

typedef enum {
    TRIPI_FLUNG_STOP_NONE      = 0,
    TRIPI_FLUNG_STOP_MAX_STEPS = 1,
    TRIPI_FLUNG_STOP_STABLE    = 2,
    TRIPI_FLUNG_STOP_EOT       = 3,
    TRIPI_FLUNG_STOP_CANCELLED = 4,
} TriPiFlungStopReason;

typedef struct {
    int32_t max_slots;  /* 1..TRIPI_BATCH_MAX_SLOTS */
    int32_t max_batch;  /* Proven cap: 1, 2, 4, or 8 */
    int32_t hidden_dim; /* > 0 */
} TriPiFlungBatchConfig;

typedef struct {
    uint32_t seq_id;
    int32_t  block_size;  /* 1..TRIPI_BATCH_FLUNG_MAX_BLOCK */
    int32_t  total_steps; /* >= 2 */
    int32_t  stable_stop; /* 0 = disabled, >0 = consecutive unchanged steps */
    int32_t  stop_id;     /* <0 = disabled, >=0 = EOT token id */
    int32_t  kv_type;     /* 0=Q8_0, 1=F16 */
    uint64_t seed;        /* Deterministic per-sequence RNG seed */
} TriPiFlungSlotSpec;

typedef struct {
    int32_t flow_step;
    int32_t total_steps;
    int32_t block_size;
    int32_t kv_type;
    int32_t n_slots;
    int32_t slot_ids[TRIPI_BATCH_MAX_B];
} TriPiFlungStepGroup;

typedef struct {
    bool                 active;
    bool                 stopped;
    TriPiFlungStopReason stop_reason;
    uint32_t             seq_id;
    int32_t              flow_step;
    int32_t              total_steps;
    int32_t              block_size;
    int32_t              kv_type;
    int32_t              stable_streak;
    uint64_t             rng_state;
} TriPiFlungSlotInfo;

/* Denoiser step callback operating strictly on one slot's isolated x_t, hint, and rng_state. */
typedef int (*TriPiFlungStepFn)(
    uint32_t seq_id,
    int32_t slot_id,
    int32_t flow_step,
    int32_t total_steps,
    int32_t block_size,
    int32_t hidden_dim,
    float *x_t,
    float *hint,
    uint64_t *rng_state,
    int32_t *out_tokens,
    void *user
);

typedef struct TriPiFlungBatchCoord TriPiFlungBatchCoord;

/* Deterministic SplitMix64 helpers for per-sequence isolated RNG. */
uint64_t tripi_flung_batch_splitmix64(uint64_t *state);
float    tripi_flung_batch_uniform_f32(uint64_t *state);

TriPiFlungBatchCoord *tripi_flung_batch_create(const TriPiFlungBatchConfig *cfg);
void                  tripi_flung_batch_destroy(TriPiFlungBatchCoord *coord);

int  tripi_flung_batch_alloc_slot(
    TriPiFlungBatchCoord *coord,
    const TriPiFlungSlotSpec *spec,
    const float *init_x_opt,
    const float *init_hint_opt,
    int32_t *out_slot
);
int  tripi_flung_batch_free_slot(TriPiFlungBatchCoord *coord, int32_t slot_id);
int  tripi_flung_batch_cancel_slot(TriPiFlungBatchCoord *coord, int32_t slot_id);

/* Compatible-step predicate & batch grouping (groups only identical unstopped flow steps). */
bool tripi_flung_batch_slots_compatible(
    TriPiFlungBatchCoord *coord,
    int32_t slot_a,
    int32_t slot_b
);
int  tripi_flung_batch_group_compatible(
    TriPiFlungBatchCoord *coord,
    TriPiFlungStepGroup *out_groups,
    int32_t max_groups
);

/* Execute one denoiser step for a verified compatible group. */
int  tripi_flung_batch_step_group(
    TriPiFlungBatchCoord *coord,
    const TriPiFlungStepGroup *group,
    TriPiFlungStepFn step_fn,
    void *user
);

int  tripi_flung_batch_get_state(
    TriPiFlungBatchCoord *coord,
    int32_t slot_id,
    TriPiFlungSlotInfo *out_info,
    float *out_x_opt,
    int32_t *out_tokens_opt
);

/* ============================================================================
 * 5. Multimodal Prefill Batch Coordinator (TriPiMmPrefillBatchCoord)
 * ============================================================================ */

typedef struct {
    uint32_t token_offset; /* Placeholder start offset in prompt tokens */
    uint32_t n_tokens;     /* Placeholder token count (> 0) */
    uint32_t embed_offset; /* Start row offset in input's visual embeddings */
    int32_t  img_w;        /* Aligned width (multiple of patch_step) */
    int32_t  img_h;        /* Aligned height (multiple of patch_step) */
    int32_t  n_frames;     /* >= 1 (1 for image, >1 for video) */
    char     media_digest[TRIPI_SHA256_HEX]; /* Content SHA-256 identity */
} TriPiMmSpan;

typedef struct {
    uint32_t    input_id;
    char        tenant_id[64];     /* Scopes projection cache keys */
    uint32_t    n_text_tokens;     /* Total prompt length including media placeholders */
    uint32_t    total_vis_tokens;  /* Total visual embedding rows across all spans */
    bool        has_media;         /* False for pure-text input in mixed text+media batch */
    int32_t     n_spans;           /* 0..TRIPI_BATCH_MM_MAX_SPANS */
    TriPiMmSpan spans[TRIPI_BATCH_MM_MAX_SPANS];
} TriPiMmPrefillInputSpec;

typedef struct {
    int32_t max_slots;      /* 1..TRIPI_BATCH_MAX_SLOTS */
    int32_t max_batch;      /* Proven cap: 1, 2, 4, or 8 */
    int32_t arch;           /* Vision arch ID (> 0) */
    int32_t proj_dim;       /* Output LLM embedding dim (> 0) */
    int32_t patch_step;     /* patch_size * n_merge (> 0) */
    int32_t cache_capacity; /* Bounded projection cache entries (0 -> default 64) */
} TriPiMmPrefillConfig;

typedef struct {
    bool    is_media_group;
    int32_t n_slots;
    int32_t slot_ids[TRIPI_BATCH_MAX_B];
    int32_t n_spans_per_input;
} TriPiMmPrefillGroup;

typedef struct {
    bool    used_gpu;
    bool    used_cpu_fallback;
    bool    gpu_faulted_this_call;
    bool    vision_gpu_faulted_after;
    int32_t spans_from_cache;
    int32_t spans_projected_gpu;
    int32_t spans_projected_cpu;
} TriPiMmExecReport;

typedef struct {
    bool     vision_gpu_faulted;
    uint64_t gpu_batches_attempted;
    uint64_t gpu_batches_succeeded;
    uint64_t gpu_faults_triggered;
    uint64_t cpu_fallback_batches;
    uint64_t cpu_fallback_spans;
    uint64_t cache_hits;
    uint64_t cache_misses;
} TriPiMmPrefillStats;

/* Projection callback for a single media span (writes span->n_tokens * proj_dim floats).
 * Return 0 on success, non-zero on GPU fence/timeout/fault. */
typedef int (*TriPiMmProjectFn)(
    uint32_t input_id,
    int32_t slot_id,
    int32_t span_idx,
    const TriPiMmSpan *span,
    int32_t proj_dim,
    float *out_span_embeds,
    void *user
);

typedef struct TriPiMmPrefillBatchCoord TriPiMmPrefillBatchCoord;

TriPiMmPrefillBatchCoord *tripi_mm_prefill_create(const TriPiMmPrefillConfig *cfg);
void                      tripi_mm_prefill_destroy(TriPiMmPrefillBatchCoord *coord);

/* Sticky vision-GPU quarantine controls (mirrors gpu->faulted in tripi_vision.c). */
void tripi_mm_prefill_set_vision_gpu_faulted(TriPiMmPrefillBatchCoord *coord, bool faulted);
bool tripi_mm_prefill_is_vision_gpu_faulted(TriPiMmPrefillBatchCoord *coord);

int  tripi_mm_prefill_validate_input(
    const TriPiMmPrefillConfig *cfg,
    const TriPiMmPrefillInputSpec *spec,
    char *err_buf,
    size_t err_cap
);

int  tripi_mm_prefill_add_input(
    TriPiMmPrefillBatchCoord *coord,
    const TriPiMmPrefillInputSpec *spec,
    int32_t *out_slot,
    char *err_buf,
    size_t err_cap
);
int  tripi_mm_prefill_free_input(TriPiMmPrefillBatchCoord *coord, int32_t slot_id);

/* Compatible-shape predicate & grouping (separates text-only and incompatible ViT shapes). */
bool tripi_mm_prefill_shapes_compatible(
    TriPiMmPrefillBatchCoord *coord,
    int32_t slot_a,
    int32_t slot_b
);
int  tripi_mm_prefill_group_inputs(
    TriPiMmPrefillBatchCoord *coord,
    TriPiMmPrefillGroup *out_groups,
    int32_t max_groups
);

/* Execute projection for a verified compatible group with explicit vision-quarantine gate:
 *   - If vision_gpu_faulted is true, NEVER invokes gpu_proj_fn; runs full cpu_proj_fn.
 *   - If gpu_proj_fn fails mid-batch, latches vision_gpu_faulted = true, wipes partial GPU
 *     outputs without caching them, and runs full cpu_proj_fn for ALL affected inputs. */
int  tripi_mm_prefill_execute_group(
    TriPiMmPrefillBatchCoord *coord,
    const TriPiMmPrefillGroup *group,
    TriPiMmProjectFn gpu_proj_fn,
    TriPiMmProjectFn cpu_proj_fn,
    void *user,
    TriPiMmExecReport *out_report
);

/* Read back an input's projected embeddings & canonical composite cache key. */
int  tripi_mm_prefill_get_output(
    TriPiMmPrefillBatchCoord *coord,
    int32_t slot_id,
    float *out_embeds_opt,
    size_t max_floats,
    uint32_t *out_total_vis_tokens_opt,
    char out_cache_key_opt[TRIPI_SHA256_HEX]
);

void tripi_mm_prefill_stats(TriPiMmPrefillBatchCoord *coord, TriPiMmPrefillStats *out);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_BATCH_BACKENDS_H */
