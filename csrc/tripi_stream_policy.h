#ifndef TRIPI_STREAM_POLICY_H
#define TRIPI_STREAM_POLICY_H

#include <stdint.h>
#include <stddef.h>
#include "tripi_stream.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility push(default)
#endif

// ============================================================================
// TriPi Shared Routing-Event Observer & Cost-Aware NVMe Admission Policy
// (csrc/tripi_stream_policy.h)
//
// Model-neutral policy layer above TriPiStreamStore (does NOT alter the store's
// I/O or cache core). Shared by MoE (tripi_v4_moe.c), Qwen4 (tripi_v4_qwen4.c), and
// GPT-OSS (tripi_v4_gptoss.c), plus model-specific PLE cache sizing/prewarming.
// ============================================================================

#define TRIPI_STREAM_POLICY_MAX_K          32
#define TRIPI_STREAM_POLICY_MAX_LOOKAHEAD   6
#define TRIPI_STREAM_POLICY_ONLINE_FANOUT   4

typedef enum {
    TRIPI_STREAM_MODEL_GENERIC = 0,
    TRIPI_STREAM_MODEL_MOE     = 1,
    TRIPI_STREAM_MODEL_QWEN4   = 2,
    TRIPI_STREAM_MODEL_GPTOSS  = 3,
} TriPiStreamModelKind;

// Binary-compatible with TriPiV4TransitionEntry in tripi_v4_families.h
typedef struct {
    uint16_t expert_id;
    uint16_t prob_q15;
} TriPiStreamTransitionEntry;

// Model-neutral routing event published by MoE, Qwen4, or GPT-OSS
typedef struct {
    int32_t        layer;
    int32_t        pos;
    int32_t        top_k;
    int32_t        is_decode;    // 1 = M=1 decode, 0 = verify/prefill
    const int32_t *expert_ids;   // [top_k]
    const float   *expert_wts;   // optional [top_k]
    uint64_t       context_hash; // optional (e.g. Qwen4 PLE trigram hash)
} TriPiRouteEvent;

// Candidate speculative prefetch proposed by a model adapter or multi-layer planner
typedef struct {
    int32_t target_layer;
    int32_t expert_id;
    int32_t lookahead_dist; // 1 = l+1, 2 = l+2, ...
    float   est_prob;       // estimated probability in [0.0, 1.0]
} TriPiPrefetchCandidate;

// Configuration for the shared cost-aware admission policy
typedef struct {
    int32_t  model_kind;              // TriPiStreamModelKind
    int32_t  n_layers;
    int32_t  n_experts;
    int32_t  top_k;
    uint32_t expert_bytes;            // average aligned bytes per expert read
    int32_t  store_queue_depth;       // configured io_uring QD (default 32)

    // Policy controls
    int32_t  enable_cost_gate;        // 1 = cost-aware admission ON (default), 0 = pass-through A/B
    int32_t  max_lookahead_layers;    // 1..TRIPI_STREAM_POLICY_MAX_LOOKAHEAD
    int32_t  max_candidates_per_layer;// cap per target layer (default top_k)
    int32_t  target_qd;               // target in-flight QD for speculative pipeline (default 8)
    uint32_t reprobe_interval;        // periodic re-probe interval when gated off (default 64)

    // Explicit budgets & cost-model parameters
    double   max_read_amp_ratio;      // max admitted_prefetch_bytes / demand_bytes (default 0.25)
    double   max_fg_wait_frac;        // max foreground/residual wait fraction of io_stall (default 0.35)
    double   high_hit_suppress_rate;  // suppress speculative prefetch when cache_hit_rate >= this (default 0.93)
    double   min_stall_frac_to_pf;    // suppress speculative prefetch when io_stall_frac < this (default 0.15)
    double   min_precision_floor;     // minimum EWMA precision before gating off (default 0.30)
    double   nvme_bw_gbps;            // baseline NVMe bandwidth in GB/s (default 5.0)
    double   eviction_cost_weight;    // multiplier on cache eviction penalty (default 1.0)
    double   min_net_benefit_ns;      // minimum expected net stall saved in ns (default 0.0)
    uint64_t bootstrap_demand_bytes;  // initial demand-byte credit before read-amp budget tightens
} TriPiStreamPolicyConfig;

// Unified telemetry snapshot for W10 acceptance & /metrics reporting
typedef struct {
    uint64_t route_events_observed;
    uint64_t pred_total;
    uint64_t pred_hits;
    uint64_t actual_total;
    double   prefetch_precision;
    double   prefetch_recall;

    uint64_t admit_considered;
    uint64_t admit_accepted;
    uint64_t admit_rejected_total;
    uint64_t reject_high_hit;
    uint64_t reject_read_amp_budget;
    uint64_t reject_fg_wait_budget;
    uint64_t reject_low_precision;
    uint64_t reject_cost_benefit;
    uint64_t reject_qd_cap;
    uint64_t reprobes_issued;

    uint64_t demand_bytes_observed;
    uint64_t admitted_prefetch_bytes;
    double   read_amp_ratio;

    // Store-synced NVMe telemetry
    uint64_t late_bytes;
    uint64_t wasted_bytes;
    uint64_t residual_wait_ns;
    uint64_t foreground_wait_ns;
    double   cache_hit_rate;
    double   io_stall_frac;
    double   achieved_qd;
    int32_t  active_lookahead_depth;
    double   ewma_precision[TRIPI_STREAM_POLICY_MAX_LOOKAHEAD];
} TriPiStreamPolicyStats;

// Model-specific PLE cache sizing & prewarming admission input/output
typedef struct {
    int32_t  model_kind;
    int32_t  is_resident_mode;         // 1 = resident weights (e.g. Qwen4 RCO), 0 = NVMe streaming
    uint64_t ple_table_bytes;          // total on-disk PLE table size
    uint32_t ple_row_bytes;            // bytes per PLE row
    uint64_t requested_cache_bytes;    // user/default requested PLE cache size
    uint64_t available_ram_bytes;      // current MemAvailable (0 if unknown)
    double   expected_ple_io_stall_frac; // expected fraction of wall time in PLE I/O
    double   rss_overhead_factor;      // RSS multiplier over raw cache budget (default 2.0)
    double   min_speedup_per_gib;      // minimum expected wall-time gain per GiB RSS (default 0.02)
    int32_t  force_enable;             // 1 = explicit user override
} TriPiPlePolicyInput;

typedef struct {
    int32_t  admit_cache;              // 1 = allocate PLE cache, 0 = disable (0 bytes)
    uint64_t recommended_cache_bytes;  // admitted PLE cache budget in bytes
    int32_t  admit_prewarm;            // 1 = prewarm hot PLE rows, 0 = skip
    uint32_t prewarm_rows;             // bounded number of hot PLE rows to prewarm
    double   expected_gain_frac;       // estimated wall-time gain fraction
    double   estimated_rss_gib;        // estimated RSS cost in GiB
    const char *reason;                // short static reason tag
} TriPiPlePolicyDecision;

typedef struct TriPiStreamPolicy TriPiStreamPolicy;

// Populate sensible model-specific defaults (and optionally apply env overrides)
void tripi_stream_policy_config_default(
    TriPiStreamPolicyConfig *cfg,
    int32_t model_kind,
    int32_t n_layers,
    int32_t n_experts,
    int32_t top_k,
    uint32_t expert_bytes
);
void tripi_stream_policy_apply_env(TriPiStreamPolicyConfig *cfg);

// Lifecycle
TriPiStreamPolicy *tripi_stream_policy_create(const TriPiStreamPolicyConfig *cfg);
void               tripi_stream_policy_destroy(TriPiStreamPolicy *pol);
void               tripi_stream_policy_reset(TriPiStreamPolicy *pol);
void               tripi_stream_policy_reset_stats(TriPiStreamPolicy *pol);

// Optional offline transition tables
int tripi_stream_policy_set_transition_table(
    TriPiStreamPolicy *pol,
    const TriPiStreamTransitionEntry *entries,
    int32_t n_layers,
    int32_t n_experts,
    int32_t top_k,
    uint16_t min_prob_q15
);

// Update runtime lookahead cap (clamped to [1, TRIPI_STREAM_POLICY_MAX_LOOKAHEAD])
void tripi_stream_policy_set_max_lookahead(TriPiStreamPolicy *pol, int32_t max_lookahead);

// Sync store telemetry snapshot (and optional observed wall-time ns for stall fraction)
void tripi_stream_policy_sync_stats(
    TriPiStreamPolicy *pol,
    const TriPiStreamStats *store_stats,
    double observed_io_stall_frac
);

// Publish a routing event from MoE / Qwen4 / GPT-OSS:
// scores pending predictions for ev->layer and updates online transition tables.
void tripi_stream_policy_observe_route(TriPiStreamPolicy *pol, const TriPiRouteEvent *ev);

// Evaluate a list of candidates through the cost-aware admission gate.
// Writes admitted candidates into out_admitted (up to max_out) and records them
// as pending predictions for precision/recall tracking.
// Returns number of admitted candidates.
int tripi_stream_policy_admit(
    TriPiStreamPolicy *pol,
    const TriPiPrefetchCandidate *cands,
    int n_cands,
    TriPiPrefetchCandidate *out_admitted,
    int max_out
);

// Plan and admit multi-layer speculative prefetches starting from layer `cur_layer`.
// Combines optional early-router candidates for cur_layer+1 with online/offline
// chained transitions for cur_layer+1 .. cur_layer+active_lookahead_depth.
// Returns number of admitted candidates written to out_admitted.
int tripi_stream_policy_plan_lookahead(
    TriPiStreamPolicy *pol,
    int32_t cur_layer,
    const int32_t *cur_ids,
    int32_t cur_k,
    const int32_t *early_l1_ids,
    const float *early_l1_probs,
    int32_t n_early_l1,
    TriPiPrefetchCandidate *out_admitted,
    int max_out
);

typedef int (*TriPiStreamResidentFn)(const void *ctx, int layer, int expert);

// Same as tripi_stream_policy_plan_lookahead(), but filters out candidates for which
// is_resident_fn(res_ctx, target_layer, expert_id) != 0 BEFORE the admission cost gate.
int tripi_stream_policy_plan_lookahead_filtered(
    TriPiStreamPolicy *pol,
    int32_t cur_layer,
    const int32_t *cur_ids,
    int32_t cur_k,
    const int32_t *early_l1_ids,
    const float *early_l1_probs,
    int32_t n_early_l1,
    TriPiStreamResidentFn is_resident_fn,
    const void *res_ctx,
    TriPiPrefetchCandidate *out_admitted,
    int max_out
);

// Read unified telemetry snapshot
void tripi_stream_policy_get_stats(const TriPiStreamPolicy *pol, TriPiStreamPolicyStats *out);

// Model-specific PLE cache sizing & prewarming admission decision
void tripi_stream_policy_recommend_ple(
    const TriPiPlePolicyInput *in,
    TriPiPlePolicyDecision *out
);

// ============================================================================
// X4 Opt-In Routing-History Expert Prefetch Predictor (default OFF)
//
// Tracks bounded per-layer and per-slot recent expert co-occurrence history to
// propose bounded prefetch candidates across active batch slots without
// starving foreground demand reads. All telemetry lives outside TriPiStreamStats
// so sizeof(TriPiStreamStats) == 312 remains strictly ABI-frozen.
// ============================================================================

#define TRIPI_ROUTING_PREFETCH_MAX_SLOTS   16
#define TRIPI_ROUTING_PREFETCH_MAX_HIST    32
#define TRIPI_ROUTING_PREFETCH_MAX_FANOUT  16
#define TRIPI_ROUTING_PREFETCH_MAX_TOPK    16
#define TRIPI_ROUTING_PREFETCH_MAX_CANDS   16
#define TRIPI_ROUTING_PREFETCH_MAX_PENDING 64

typedef struct {
    int32_t  enabled;                 // 0 = OFF (default, opt-in), 1 = ON
    int32_t  n_layers;                // Model layers (1..256)
    int32_t  n_experts;               // Experts per layer (1..1024)
    int32_t  max_slots;               // Concurrent batch slots (1..TRIPI_ROUTING_PREFETCH_MAX_SLOTS)
    int32_t  history_window;          // Bounded recent steps per (slot, layer) (default 8, max 32)
    int32_t  max_cooccur_per_expert;  // Bounded fanout per expert (default 8, max 16)
    int32_t  max_candidates_per_call; // Max prefetches proposed per call (default 4, max 16)
    int32_t  max_inflight_prefetch;   // Max concurrent in-flight prefetches (default 4)
    int32_t  total_qd;                // Total NVMe I/O queue depth (default 16)
    int32_t  demand_headroom_qd;      // Queue slots strictly reserved for demand reads (default 4)
    double   min_confidence;          // Minimum score in [0, 1] to propose (default 0.35)
    double   max_waste_ratio;         // Circuit breaker ceiling in [0, 1] (default 0.60)
    uint32_t decay_interval;          // Count threshold for periodic halving (default 128)
    uint32_t reprobe_interval;        // Re-probe cadence when waste-gated (default 32)
    uint32_t expert_bytes;            // Aligned bytes per expert (informational)
} TriPiRoutingPrefetchConfig;

typedef struct {
    int32_t target_layer;
    int32_t expert_id;
    float   score;                    // Aggregated co-occurrence / recency score in [0, 1]
    int32_t support_slots;            // Number of active slots supporting this candidate
} TriPiRoutingPrefetchCandidate;

// Standalone telemetry (kept outside ABI-frozen 312-byte TriPiStreamStats)
typedef struct {
    int32_t  enabled;
    uint64_t routes_observed;
    uint64_t proposals_evaluated;
    uint64_t prefetches_proposed;
    uint64_t prefetches_useful;
    uint64_t prefetches_wasted;
    uint64_t demand_stalls;
    uint64_t demand_stall_ns;
    uint64_t demand_reads_total;
    uint64_t demand_guard_deferrals;
    uint64_t cache_pollution_events;
    uint64_t waste_gate_suppressions;
    uint64_t deduplicated_skips;
    double   useful_ratio;
    double   waste_ratio;
} TriPiRoutingPrefetchStats;

typedef struct TriPiRoutingPrefetcher TriPiRoutingPrefetcher;

// Populate safe defaults (enabled = 0, strictly opt-in).
void tripi_stream_routing_prefetch_config_default(
    TriPiRoutingPrefetchConfig *cfg,
    int32_t n_layers,
    int32_t n_experts,
    int32_t max_slots
);

// Apply opt-in environment overrides (TRIPI_STREAM_ROUTING_PREFETCH, etc.).
void tripi_stream_routing_prefetch_apply_env(TriPiRoutingPrefetchConfig *cfg);

// Lifecycle (thread-safe across slots and I/O completion callbacks).
TriPiRoutingPrefetcher *tripi_stream_routing_prefetch_create(
    const TriPiRoutingPrefetchConfig *cfg
);
void tripi_stream_routing_prefetch_destroy(TriPiRoutingPrefetcher *pf);
void tripi_stream_routing_prefetch_reset(TriPiRoutingPrefetcher *pf);
void tripi_stream_routing_prefetch_reset_slot(TriPiRoutingPrefetcher *pf, int32_t slot_id);

// Record actual routed experts for (slot_id, layer). Resolves matching pending
// prefetches as useful and updates bounded cross-layer and temporal co-occurrence.
void tripi_stream_routing_prefetch_observe(
    TriPiRoutingPrefetcher *pf,
    int32_t slot_id,
    int32_t layer,
    const int32_t *expert_ids,
    int32_t top_k
);

// Propose bounded prefetch candidates for target_layer across active slots.
// Returns 0 immediately when disabled (default OFF) or when demand_pending > 0
// or queue headroom would starve foreground demand reads.
int tripi_stream_routing_prefetch_propose(
    TriPiRoutingPrefetcher *pf,
    int32_t target_layer,
    const int32_t *slot_ids,
    int32_t n_slots,
    int32_t demand_pending,
    int32_t demand_inflight,
    int32_t prefetch_inflight,
    TriPiStreamResidentFn is_resident_fn,
    const void *res_ctx,
    TriPiRoutingPrefetchCandidate *out_cands,
    int32_t max_out
);

// Record a foreground demand read (and optional I/O stall) for telemetry & pending hit resolution.
void tripi_stream_routing_prefetch_record_demand(
    TriPiRoutingPrefetcher *pf,
    int32_t layer,
    int32_t expert_id,
    int was_stall,
    uint64_t stall_ns
);

// Record eviction/expiry of an unused prefetched expert (and whether it displaced a hot entry).
void tripi_stream_routing_prefetch_record_eviction(
    TriPiRoutingPrefetcher *pf,
    int32_t layer,
    int32_t expert_id,
    int displaced_hot_entry
);

// Expire all remaining pending prefetches for a layer as wasted (optional pollution count).
int tripi_stream_routing_prefetch_flush_unused(
    TriPiRoutingPrefetcher *pf,
    int32_t layer,
    int count_as_pollution
);

// Thread-safe telemetry snapshot.
void tripi_stream_routing_prefetch_get_stats(
    const TriPiRoutingPrefetcher *pf,
    TriPiRoutingPrefetchStats *out
);

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility pop
#endif

#ifdef __cplusplus
}
#endif

#endif // TRIPI_STREAM_POLICY_H
