/*
 * tripi_spec_study.h - Unified Speculation Economics Comparator, Confidence-Based
 *                      Tree Pruning, Authorized Literal Hints, and Bounded Post-Commit
 *                      Tenant-Scoped Recall Utility Predictor (X6).
 *
 * Pure GNU C11, C++17 header compatible, zero abort()/exit() in library code.
 * Integrates T1 speculative prefill cost attribution (`tripi_spec_prefill.h`) with
 * all 7 speculative decoding paths:
 *   PLAIN, PLD, PLD_LITERAL_HINTS, MTP, DSPARK, DFLASH2, EAGLE3.
 */
#ifndef TRIPI_SPEC_STUDY_H
#define TRIPI_SPEC_STUDY_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_spec_prefill.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. Unified Speculation Economics Comparator (7 Methods + T1 Prefill Cost)
 * ============================================================================ */

typedef enum {
    TRIPI_SPEC_METHOD_PLAIN             = 0,
    TRIPI_SPEC_METHOD_PLD               = 1,
    TRIPI_SPEC_METHOD_PLD_LITERAL_HINTS = 2,
    TRIPI_SPEC_METHOD_MTP               = 3,
    TRIPI_SPEC_METHOD_DSPARK            = 4,
    TRIPI_SPEC_METHOD_DFLASH2           = 5,
    TRIPI_SPEC_METHOD_EAGLE3            = 6,
    TRIPI_SPEC_METHOD_COUNT             = 7
} TriPiSpecMethod;

#define TRIPI_SPEC_STUDY_LAT_RING 256u

/* T1 speculative prefill priming cost attached to a method trial. */
typedef struct {
    double  prefill_base_ms;        /* Matched plain uncached prefill time (ms) */
    double  priming_overhead_ms;    /* Extra prefill latency vs plain (ms) */
    double  aux_capture_ms;         /* Auxiliary hidden capture time (ms) */
    double  drafter_priming_ms;     /* Drafter priming time (ms) */
    int32_t uncached_prompt_tokens; /* Actual uncached prompt tokens processed */
    int32_t actual_aux_rows;        /* Post-clamp auxiliary rows captured */
    bool    drafter_state_reused;   /* True only when reuse validation succeeded */
} TriPiSpecPrefillCost;

typedef struct {
    int32_t drafted_tokens;    /* Draft tokens proposed in this pass (0 for PLAIN) */
    int32_t accepted_tokens;   /* Accepted draft tokens in [0, drafted_tokens] */
    int32_t committed_tokens;  /* Committed target tokens (>= 1) */
    double  draft_ms;          /* Draft generation latency (ms) */
    double  verify_ms;         /* Target verification latency (ms) */
    double  rollback_ms;       /* State snapshot/rollback overhead (ms) */
    double  total_pass_ms;     /* End-to-end pass wall time (ms); if <=0 uses sum */
} TriPiSpecPassObs;

typedef struct {
    TriPiSpecMethod      method;
    bool                 observed;
    TriPiSpecPrefillCost prefill;
    uint64_t             passes;
    uint64_t             drafted_tokens;
    uint64_t             accepted_tokens;
    uint64_t             rejected_tokens;
    uint64_t             committed_tokens;
    uint64_t             literal_hint_queries;
    uint64_t             literal_hint_hits;
    uint64_t             peak_memory_bytes;
    double               draft_ms;
    double               verify_ms;
    double               rollback_ms;
    double               total_decode_ms;
    /* Bounded latency ring for p95 pass wall time (zero heap allocations) */
    double               pass_ms_ring[TRIPI_SPEC_STUDY_LAT_RING];
    uint32_t             pass_ms_count;
    uint32_t             pass_ms_cursor;
} TriPiSpecMethodAccum;

typedef struct {
    TriPiSpecMethodAccum methods[TRIPI_SPEC_METHOD_COUNT];
    int32_t              matched_prompt_tokens;
    int32_t              matched_output_tokens;
} TriPiSpecStudy;

typedef struct {
    TriPiSpecMethod method;
    bool            observed;
    uint64_t        passes;
    uint64_t        drafted_tokens;
    uint64_t        accepted_tokens;
    uint64_t        rejected_tokens;
    uint64_t        committed_tokens;
    double          acceptance_rate;         /* accepted / drafted */
    double          committed_per_pass;      /* committed / passes */
    double          rejected_work_ratio;     /* rejected / drafted (0 for PLAIN) */
    double          committed_ms_per_tok;    /* total_decode_ms / committed_tokens */
    double          decode_tps;              /* 1000 / committed_ms_per_tok */
    double          prefill_total_ms;        /* prefill_base_ms + priming_overhead_ms */
    double          priming_overhead_ms;     /* extra prefill cost vs plain */
    double          total_request_ms;        /* prefill_total_ms + total_decode_ms */
    double          e2e_ms_per_tok;          /* total_request_ms / committed_tokens */
    double          p95_pass_ms;             /* p95 pass latency from bounded ring */
    double          breakeven_tokens;        /* T1 break-even tokens vs PLAIN */
    double          speedup_decode_vs_plain; /* plain_decode_ms_tok / method_decode_ms_tok */
    double          speedup_e2e_vs_plain;    /* plain_total_req_ms / method_total_req_ms */
    double          literal_hint_hit_rate;   /* literal_hint_hits / literal_hint_queries */
    uint64_t        peak_memory_bytes;
    bool            beats_plain_e2e;
} TriPiSpecMethodReport;

typedef struct {
    TriPiSpecMethodReport reports[TRIPI_SPEC_METHOD_COUNT];
    bool                  has_plain_baseline;
    TriPiSpecMethod       best_decode_method;
    TriPiSpecMethod       best_e2e_method;
    double                best_decode_ms_per_tok;
    double                best_e2e_total_ms;
    double                pld_hints_vs_pld_speedup; /* >1.0 when literal hints beat bare PLD */
} TriPiSpecComparison;

const char *tripi_spec_method_name(TriPiSpecMethod m);
bool        tripi_spec_method_from_str(const char *s, TriPiSpecMethod *out);

void tripi_spec_prefill_cost_from_profile(const TriPiSpecPrefillProfile *prof,
                                          double plain_prefill_ms,
                                          TriPiSpecPrefillCost *out);
void tripi_spec_prefill_cost_from_decision(const TriPiSpecPrefillDecision *dec,
                                           double plain_prefill_ms,
                                           TriPiSpecPrefillCost *out);

void tripi_spec_study_init(TriPiSpecStudy *study,
                           int32_t matched_prompt_tokens,
                           int32_t matched_output_tokens);
int  tripi_spec_study_set_prefill_cost(TriPiSpecStudy *study,
                                       TriPiSpecMethod method,
                                       const TriPiSpecPrefillCost *cost);
int  tripi_spec_study_record_pass(TriPiSpecStudy *study,
                                  TriPiSpecMethod method,
                                  const TriPiSpecPassObs *obs);
int  tripi_spec_study_record_literal_hint(TriPiSpecStudy *study,
                                          TriPiSpecMethod method,
                                          bool hit);
int  tripi_spec_study_set_peak_memory(TriPiSpecStudy *study,
                                      TriPiSpecMethod method,
                                      uint64_t peak_bytes);
int  tripi_spec_study_compare(const TriPiSpecStudy *study,
                              TriPiSpecComparison *out);
size_t tripi_spec_study_format_json(const TriPiSpecComparison *cmp,
                                    char *buf, size_t cap);

/* ============================================================================
 * 2. Adaptive Confidence-Based Speculative Tree Pruning & Geometry Selection
 * ============================================================================ */

typedef struct {
    int32_t token_id;
    int32_t parent_idx; /* -1 for root; strictly < node index (topological order) */
    int32_t depth;      /* 0-based depth (computed/validated by pruner) */
    float   token_conf; /* Per-position draft probability/confidence in [0, 1] */
    float   cum_conf;   /* Output: path cumulative confidence */
    bool    keep;       /* Output: true if node survives pruning */
} TriPiSpecTreeNode;

typedef struct {
    float   min_token_conf;   /* Drop node if token_conf < min_token_conf (default 0.25) */
    float   min_cum_conf;     /* Drop node if cum_conf < min_cum_conf (default 0.12) */
    float   depth_decay;      /* Per-depth multiplicative discount in (0, 1] (default 1.0) */
    int32_t max_verify_nodes; /* Hard verification budget cap (0 = unlimited) */
    bool    always_keep_root; /* Keep best root if all nodes fall below floor (default true) */
} TriPiSpecTreePruneCfg;

typedef struct {
    int32_t input_nodes;
    int32_t kept_nodes;
    int32_t pruned_nodes;
    double  expected_accepted_before;
    double  expected_accepted_after;
    double  expected_rejected_before;
    double  expected_rejected_after;
    double  rejection_reduction_frac; /* (rej_before - rej_after) / rej_before */
} TriPiSpecTreePruneStats;

void tripi_spec_tree_prune_cfg_default(TriPiSpecTreePruneCfg *cfg);

/*
 * Prune a topologically ordered speculative draft tree/chain by per-position and
 * cumulative confidence, honoring `max_verify_nodes` while preserving parent closure.
 * Returns 0 on success, -1 on invalid tree/cycle/out-of-range inputs.
 */
int tripi_spec_prune_tree_by_conf(TriPiSpecTreeNode *nodes,
                                  int32_t n_nodes,
                                  const TriPiSpecTreePruneCfg *cfg,
                                  TriPiSpecTreePruneStats *out_stats);

/* Select smallest legal verify geometry >= kept_nodes (or largest available). */
int32_t tripi_spec_recommend_verify_geom(int32_t kept_nodes,
                                         const int32_t *supported_geoms,
                                         int32_t n_geoms);

/* ============================================================================
 * 3. Bounded Post-Commit Tenant-Scoped Recall Utility Predictor
 * ============================================================================ */

#define TRIPI_RECALL_UTIL_DIM          8
#define TRIPI_RECALL_UTIL_MAX_TENANTS  256u
#define TRIPI_RECALL_UTIL_TENANT_CAP   128u

/*
 * Explicit commit phase guard: updates are strictly permitted ONLY in POST_COMMIT.
 * Calls during speculative drafting or recurrent rollback are rejected fail-closed.
 */
typedef enum {
    TRIPI_RECALL_PHASE_SPEC_DRAFT         = 0,
    TRIPI_RECALL_PHASE_RECURRENT_ROLLBACK = 1,
    TRIPI_RECALL_PHASE_POST_COMMIT        = 2
} TriPiRecallCommitPhase;

/* Scalar numeric feature vector (NEVER retains prompt text or raw identifiers). */
typedef struct {
    float x[TRIPI_RECALL_UTIL_DIM];
} TriPiRecallUtilityFeatures;

typedef struct {
    uint32_t max_tenants;              /* Bounded tenant slots [1..256] (default 64) */
    uint64_t max_memory_bytes;         /* Hard RAM budget ceiling (0 -> default 1 MiB) */
    float    lr;                       /* Online logistic SGD learning rate (default 0.25) */
    float    l2_reg;                   /* L2 regularization strength (default 1e-3) */
    float    weight_clip;              /* Per-weight magnitude bound (default 8.0) */
    float    decision_threshold;       /* Recall trigger threshold in (0,1) (default 0.5) */
    uint32_t min_updates_before_active;/* Neutral prior until this many commits (default 1) */
} TriPiRecallUtilityConfig;

typedef struct {
    float    probability;         /* Predicted recall utility probability in (0, 1) */
    float    logit;               /* Raw linear score w . x + b */
    bool     recommend_recall;    /* probability >= decision_threshold */
    bool     used_learned_weights;/* false if tenant unseen or below min_updates */
    uint32_t tenant_updates;      /* Committed updates observed for this tenant */
} TriPiRecallUtilityPrediction;

typedef struct {
    uint32_t active_tenants;
    uint32_t max_tenants;
    uint64_t memory_bytes;
    uint64_t total_post_commit_updates;
    uint64_t rejected_non_commit_updates;
    uint64_t tenant_erasures;
    uint64_t lru_evictions;
} TriPiRecallUtilityStats;

typedef struct TriPiRecallUtilityModel TriPiRecallUtilityModel;

void     tripi_recall_utility_config_default(TriPiRecallUtilityConfig *cfg);
uint64_t tripi_recall_utility_estimate_bytes(uint32_t max_tenants);

/*
 * Allocate a bounded, thread-safe, strictly tenant-scoped recall utility model.
 * Rejects configs whose memory footprint exceeds `cfg->max_memory_bytes`.
 */
TriPiRecallUtilityModel *tripi_recall_utility_create(const TriPiRecallUtilityConfig *cfg,
                                                     char *err, size_t err_cap);
void tripi_recall_utility_destroy(TriPiRecallUtilityModel *m);

/*
 * Predict recall utility for `tenant_id` using ONLY that tenant's isolated weights.
 * Rejects NULL/empty `tenant_id` or non-finite features (returns -1).
 */
int tripi_recall_utility_predict(TriPiRecallUtilityModel *m,
                                 const char *tenant_id,
                                 const TriPiRecallUtilityFeatures *feat,
                                 TriPiRecallUtilityPrediction *out);

/*
 * Update `tenant_id`'s isolated logistic weights.
 * INVARIANT: `phase` MUST be `TRIPI_RECALL_PHASE_POST_COMMIT`. Any attempt to update
 * during `SPEC_DRAFT` or `RECURRENT_ROLLBACK` fails closed (-1), mutates ZERO weights,
 * and increments `rejected_non_commit_updates`.
 * `utility_target` is in [0.0, 1.0] (1.0 = recall improved net utility, 0.0 = waste/harm).
 */
int tripi_recall_utility_update(TriPiRecallUtilityModel *m,
                                const char *tenant_id,
                                TriPiRecallCommitPhase phase,
                                const TriPiRecallUtilityFeatures *feat,
                                float utility_target);

/*
 * Immediately and completely erase `tenant_id`'s weights and metadata (volatile scrub).
 * Returns 1 if tenant existed and was erased, 0 if not present, -1 on invalid input.
 */
int tripi_recall_utility_erase_tenant(TriPiRecallUtilityModel *m,
                                      const char *tenant_id);

int tripi_recall_utility_stats(TriPiRecallUtilityModel *m,
                               TriPiRecallUtilityStats *out);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_SPEC_STUDY_H */
