/*
 * tripi_recall_arbiter.h - Cost-Aware Adaptive Recall Arbiter (R1).
 *
 * Server-only module (never exported in libtripi_engine.map, zero abort()/exit()).
 * Hooked at `server_prepare_recall_for_json_msgs` for both OpenAI and Ollama APIs,
 * controlled by `--recall-arbiter off|balanced|strict` (default `off`).
 *
 * Design invariants:
 *   1. Pre-search fast skip runs BEFORE extra recall token counting or store lookup:
 *      skips high-confidence acknowledgements and trivial formatting requests while
 *      strictly protecting short identifiers, file paths, code, error numbers,
 *      non-English queries, and explicit overrides (`use_recall=true` or
 *      `recall_budget_mode="full"` within authorization and hard context limits).
 *   2. Post-search scoring & filtering enforces calibrated score floors (default 2.5
 *      balanced / 3.5 strict), score separation margin, case-sensitive exact identifier
 *      evidence, document diversity, and bounded case-sensitive answer-line overlap
 *      against the visible active window (80% default configurable threshold; bare
 *      symbol mention alone NEVER proves the answer is present).
 *   3. Per-tier utility scoring over `skip`, `compact` (<=256 extra tokens), `medium`
 *      (<=512 extra tokens), and `full` within `tripi_recall_compute_budget`: estimates
 *      extra evidence per tier and subtracts incremental packing & prefill cost using
 *      measured per-model prefill EWMA and likely prefix reuse. Predicted query latency
 *      is used before search and measured latency for learning/reporting; once search
 *      has run, its cost is sunk and never subtracted from post-search tier utility.
 *   4. Final chosen tier is re-rendered and counted against exact token/char caps,
 *      headroom, and UTF-8 boundaries without altering the stable checkpoint split.
 *   5. Exposes bounded decision reason, score, overlap, chosen tier, actual injected
 *      tokens, query time, and false-skip tracking metadata for request stats and H3
 *      metrics (including pre-search skips when no store query ran).
 */
#ifndef TRIPI_RECALL_ARBITER_H
#define TRIPI_RECALL_ARBITER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_metrics.h"
#include "tripi_recall_plan.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Default Tuning Constants & Hard Bounds
 * ============================================================================ */

#define TRIPI_RECALL_ARBITER_COMPACT_MAX_TOKS  256
#define TRIPI_RECALL_ARBITER_MEDIUM_MAX_TOKS   512

#define TRIPI_RECALL_ARBITER_BALANCED_FLOOR    2.5
#define TRIPI_RECALL_ARBITER_STRICT_FLOOR      3.5
#define TRIPI_RECALL_ARBITER_BALANCED_MARGIN   0.25
#define TRIPI_RECALL_ARBITER_STRICT_MARGIN     0.50
#define TRIPI_RECALL_ARBITER_DEFAULT_OVERLAP   0.80

#define TRIPI_RECALL_ARBITER_MAX_MODELS        32u
#define TRIPI_RECALL_ARBITER_MAX_VISIBLE_BYTES 65536u
#define TRIPI_RECALL_ARBITER_MAX_VISIBLE_LINES 512u
#define TRIPI_RECALL_ARBITER_MAX_HIT_LINES     64u
#define TRIPI_RECALL_ARBITER_MAX_HITS_SCAN     16

/* ============================================================================
 * Modes, Budget Tiers & Bounded Decision Reasons
 * ============================================================================ */

typedef enum {
    TRIPI_RECALL_ARBITER_OFF      = 0, /* Default: preserve legacy recall behavior */
    TRIPI_RECALL_ARBITER_BALANCED = 1, /* Cost-aware balanced gating & tier selection */
    TRIPI_RECALL_ARBITER_STRICT   = 2, /* Stricter floors, margins & utility threshold */
} TriPiRecallArbiterMode;

typedef enum {
    TRIPI_RECALL_TIER_SKIP    = 0, /* 0 extra tokens */
    TRIPI_RECALL_TIER_COMPACT = 1, /* <= 256 extra tokens */
    TRIPI_RECALL_TIER_MEDIUM  = 2, /* <= 512 extra tokens */
    TRIPI_RECALL_TIER_FULL    = 3, /* full available tripi_recall_compute_budget */
    TRIPI_RECALL_TIER_COUNT   = 4,
} TriPiRecallBudgetTier;

typedef enum {
    TRIPI_RECALL_BUDGET_AUTO    = 0, /* Arbiter picks tier */
    TRIPI_RECALL_BUDGET_SKIP    = 1, /* Explicit skip */
    TRIPI_RECALL_BUDGET_COMPACT = 2, /* Explicit compact cap */
    TRIPI_RECALL_BUDGET_MEDIUM  = 3, /* Explicit medium cap */
    TRIPI_RECALL_BUDGET_FULL    = 4, /* Explicit full override (within hard context limits) */
} TriPiRecallBudgetMode;

typedef enum {
    TRIPI_RECALL_REASON_NONE               = 0,
    TRIPI_RECALL_REASON_ARBITER_OFF        = 1,
    TRIPI_RECALL_REASON_EXPLICIT_DISABLED  = 2,
    TRIPI_RECALL_REASON_EXPLICIT_OVERRIDE  = 3,
    TRIPI_RECALL_REASON_PRE_SKIP_ACK       = 4,
    TRIPI_RECALL_REASON_PRE_SKIP_TRIVIAL   = 5,
    TRIPI_RECALL_REASON_NO_BUDGET          = 6,
    TRIPI_RECALL_REASON_NO_HITS            = 7,
    TRIPI_RECALL_REASON_LOW_SCORE          = 8,
    TRIPI_RECALL_REASON_NOISY_MARGIN       = 9,
    TRIPI_RECALL_REASON_VISIBLE_OVERLAP    = 10,
    TRIPI_RECALL_REASON_LOW_UTILITY        = 11,
    TRIPI_RECALL_REASON_INJECT_COMPACT     = 12,
    TRIPI_RECALL_REASON_INJECT_MEDIUM      = 13,
    TRIPI_RECALL_REASON_INJECT_FULL        = 14,
    TRIPI_RECALL_REASON_PACK_FAILED        = 15,
    TRIPI_RECALL_REASON_COUNT              = 16,
} TriPiRecallArbiterReason;

/* ============================================================================
 * Configuration, Request Inputs, Decision & Bounded Stats
 * ============================================================================ */

typedef struct {
    TriPiRecallArbiterMode mode;
    double                 min_score_balanced;         /* default 2.5 */
    double                 min_score_strict;           /* default 3.5 */
    double                 min_margin_balanced;        /* default 0.25 */
    double                 min_margin_strict;          /* default 0.50 */
    double                 visible_overlap_threshold;  /* default 0.80 (configurable hypothesis) */
    int32_t                compact_max_tokens;         /* default 256 */
    int32_t                medium_max_tokens;          /* default 512 */
    double                 default_prefill_ms_per_tok; /* default 2.0 (500 tok/s prior) */
    double                 default_query_ms;           /* default 15.0 */
    double                 default_pack_ms_per_tok;    /* default 0.02 */
    double                 ewma_alpha;                 /* default 0.20 */
    double                 evidence_value_ms_balanced; /* default 160.0 */
    double                 evidence_value_ms_strict;   /* default 110.0 */
    double                 strict_utility_margin_ms;   /* default 20.0 */
    double                 explicit_min_score;         /* CLI --recall-min-score override */
    bool                   explicit_min_score_set;
} TriPiRecallArbiterConfig;

typedef struct {
    const char           *model_id;
    const char           *query;
    size_t                query_len;
    bool                  use_recall_explicit;
    bool                  use_recall;
    bool                  auto_triggered;
    TriPiRecallBudgetMode budget_mode;
    bool                  budget_mode_explicit;
} TriPiRecallArbiterPreInput;

typedef struct {
    const char            *model_id;
    const char            *query;
    size_t                 query_len;
    const char            *visible_window;     /* active window text (bounded, case-sensitive) */
    size_t                 visible_window_len;
    const TriPiRecallHit  *hits;
    int                    n_hits;
    int32_t                tmax;
    int32_t                effective_ctx;
    int32_t                base_tokens;
    int32_t                max_new;
    int32_t                stable_prefix_tokens; /* informational for prefix reuse; never modified */
    double                 prefix_reuse_prob;    /* [0,1] or <0 for auto from stable_prefix_tokens */
    double                 measured_query_ms;    /* sunk for post-search choice; used for EWMA/reporting */
    bool                   use_recall_explicit;
    bool                   use_recall;
    bool                   auto_triggered;
    TriPiRecallBudgetMode  budget_mode;
    bool                   budget_mode_explicit;
    TriPiRecallStore      *store_opt;            /* optional (may be NULL in host tests) */
    TriPiRecallCountToksFn count_toks_fn;
    void                  *count_ctx;
    bool                   force_raw_fallback;
} TriPiRecallArbiterPostInput;

typedef struct {
    TriPiRecallArbiterMode   mode;
    TriPiRecallArbiterReason reason;
    TriPiRecallBudgetTier    chosen_tier;

    bool   should_search;
    bool   search_executed;
    bool   injected;
    bool   pre_skipped;
    bool   explicit_override;
    bool   has_protected_signal;
    bool   has_non_english;
    bool   has_exact_ident_match;
    bool   false_skip_tracked; /* true whenever skipped (pre- or post-search) for offline/live accounting */

    double top_score;
    double second_score;
    double score_margin;
    double visible_overlap;
    int    distinct_docs;
    int    matched_answer_lines;
    int    total_answer_lines;

    double predicted_query_ms;
    double measured_query_ms;
    double pack_ms;
    double prefill_ewma_ms_per_tok;

    double tier_utility[TRIPI_RECALL_TIER_COUNT];
    double tier_evidence_ms[TRIPI_RECALL_TIER_COUNT];
    double tier_cost_ms[TRIPI_RECALL_TIER_COUNT];

    int32_t base_tokens;
    int32_t max_prompt_tokens;
    int32_t avail_tokens;
    int32_t tier_max_tokens;
    int32_t actual_injected_tokens;

    char sources_csv[512];
} TriPiRecallArbiterDecision;

typedef struct {
    TriPiRecallArbiterMode mode;
    uint64_t decisions_total;
    uint64_t by_reason[TRIPI_RECALL_REASON_COUNT];
    uint64_t by_tier[TRIPI_RECALL_TIER_COUNT];
    uint64_t pre_skips_total;
    uint64_t post_skips_total;
    uint64_t searches_executed_total;
    uint64_t injections_total;
    uint64_t injected_tokens_total;
    uint64_t overlap_skips_total;
    uint64_t noisy_margin_skips_total;
    uint64_t low_score_skips_total;
    uint64_t low_utility_skips_total;
    uint64_t explicit_overrides_total;
    uint64_t false_skips_total;
    uint64_t false_skips_pre_search_total;
    uint64_t false_skips_post_search_total;
    uint64_t bad_timing_observations_total;
    double   last_prefill_ewma_ms_per_tok;
    double   last_query_ewma_ms;
} TriPiRecallArbiterStats;

typedef struct TriPiRecallArbiter TriPiRecallArbiter;

/* ============================================================================
 * Enum Parsers & String Converters
 * ============================================================================ */

void        tripi_recall_arbiter_config_default(TriPiRecallArbiterConfig *cfg);
int         tripi_recall_arbiter_mode_parse(const char *s, TriPiRecallArbiterMode *out);
const char *tripi_recall_arbiter_mode_name(TriPiRecallArbiterMode mode);
int         tripi_recall_budget_mode_parse(const char *s, TriPiRecallBudgetMode *out);
const char *tripi_recall_budget_mode_name(TriPiRecallBudgetMode bm);
const char *tripi_recall_budget_tier_name(TriPiRecallBudgetTier tier);
const char *tripi_recall_arbiter_reason_str(TriPiRecallArbiterReason r);

/* ============================================================================
 * Lifecycle & Core Arbitration API
 * ============================================================================ */

TriPiRecallArbiter    *tripi_recall_arbiter_create(const TriPiRecallArbiterConfig *cfg);
void                   tripi_recall_arbiter_destroy(TriPiRecallArbiter *arb);
TriPiRecallArbiterMode tripi_recall_arbiter_mode(const TriPiRecallArbiter *arb);

/* Pre-search fast skip check (runs BEFORE extra recall token count and store lookup).
 * Returns true if caller should proceed to budget/search, or false if cleanly skipped.
 * When returning false, `out` is populated with decision reason, predicted_query_ms,
 * false_skip_tracked=true, and arbiter stats are updated. */
bool tripi_recall_arbiter_pre_check(TriPiRecallArbiter *arb,
                                    const TriPiRecallArbiterPreInput *in,
                                    TriPiRecallArbiterDecision *out);

/* Bounded case-sensitive visible-window answer-line overlap estimator.
 * Bare query-symbol mentions NEVER count as answer presence; returns fraction in [0, 1]. */
double tripi_recall_arbiter_compute_visible_overlap(const char *query, size_t query_len,
                                                    const char *visible_window, size_t visible_len,
                                                    const TriPiRecallHit *hits, int n_hits,
                                                    int *out_matched_lines,
                                                    int *out_total_lines);

/* Post-search scoring, filtering, per-tier utility selection, packing & exact token recount.
 * Search latency in `in->measured_query_ms` is treated as SUNK for tier choice and used
 * only for EWMA learning and reporting.
 * On injection, allocates *out_merged (caller frees) and sets out_dec->injected = true.
 * Returns 0 on normal decision (skip or inject), -1 only on invalid arguments. */
int tripi_recall_arbiter_evaluate_and_pack(TriPiRecallArbiter *arb,
                                           const TriPiRecallArbiterPostInput *in,
                                           TriPiRecallArbiterDecision *out_dec,
                                           char **out_merged,
                                           size_t *out_merged_len);

/* ============================================================================
 * Per-Model Timing EWMA Learning, False-Skip Tracking & Metrics Export
 * ============================================================================ */

void tripi_recall_arbiter_observe_prefill(TriPiRecallArbiter *arb,
                                          const char *model_id,
                                          int32_t uncached_tokens,
                                          double prefill_ms);

void tripi_recall_arbiter_observe_query(TriPiRecallArbiter *arb,
                                        const char *model_id,
                                        double query_ms);

void tripi_recall_arbiter_get_model_ewma(TriPiRecallArbiter *arb,
                                         const char *model_id,
                                         double *out_prefill_ms_per_tok,
                                         double *out_query_ms,
                                         double *out_pack_ms_per_tok);

/* Record a confirmed false skip (works identically whether search ran or was pre-skipped). */
void tripi_recall_arbiter_record_false_skip(TriPiRecallArbiter *arb,
                                            const TriPiRecallArbiterDecision *dec);

/* Mirror arbiter outcome into H3 TriPiMetrics bounded recall counters & query histogram. */
void tripi_recall_arbiter_record_metrics(TriPiMetrics *metrics,
                                         const TriPiRecallArbiterDecision *dec);

void tripi_recall_arbiter_snapshot(TriPiRecallArbiter *arb, TriPiRecallArbiterStats *out);

/* Render bounded Prometheus 0.0.4 families for arbiter decisions, tiers, overlap & false skips.
 * Uses snprintf semantics (returns exact required length excluding NUL). */
size_t tripi_recall_arbiter_format_prometheus(const TriPiRecallArbiterStats *snap,
                                              char *out, size_t out_cap);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_RECALL_ARBITER_H */
