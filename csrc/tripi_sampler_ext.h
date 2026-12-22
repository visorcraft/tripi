/*
 * tripi_sampler_ext.h - Wave 5 / X2 Advanced Sampling & Accelerated Exact Paths
 *
 * Pure C11, strictly request-local, fail-closed (no process termination) library providing:
 *   1. TriPiPenaltyWindow: bounded O(1) frequency/presence count table supporting
 *      penalty windows beyond 64 (e.g. 256, 1024, 4096, up to 131072) with O(1)
 *      active-set enumeration, O(1) snapshot, and O(1)-per-token rollback.
 *   2. Individual opt-in advanced samplers (with explicit RNG draw order & policy):
 *        - DRY (Don't Repeat Yourself) suffix-matching penalty (0 RNG draws)
 *        - XTC (eXclude Top Choices) probability truncation (1 SplitMix64 draw when active)
 *        - Mirostat v2 adaptive surprisal sampling with request-local mu state (1 SplitMix64 draw)
 *        - Combined opt-in tripi_engine_sample_advanced() entry point
 *   3. Exact sparse bias / penalty-aware fast top-k (tripi_sampler_sparse_topk_exact):
 *      computes the exact transformed top-k / greedy result without scanning the full
 *      vocabulary whenever a provable mathematical dominance bound holds, and returns
 *      TRIPI_SPARSE_TOPK_FALLBACK_FULL whenever the bound fails (never approximates).
 *   4. Speculative verification with per-position penalty & pluggable grammar snapshots
 *      (tripi_spec_verify_ex): supports greedy, seed-coupled exact parity, and lossless
 *      rejection sampling with residual distribution norm(max(0, P - Q)), advancing
 *      tentative snapshots position-by-position, rolling back cleanly on rejection/error,
 *      and matching plain serial tripi_engine_sample_ex() logprobs bit-for-bit.
 *
 * All SplitMix64 uniform draws use the identical 53-bit formula as csrc/tripi_sampler.c:
 *   u01 = (double)(splitmix64_next(rng_state) >> 11) * (1.0 / 9007199254740992.0)
 *
 * Documented RNG Draw Order & Policy Notes (vs upstream llama.cpp / Basu et al.):
 *   - Disabled controls (dry.multiplier == 0, xtc.probability == 0, !mirostat.enabled)
 *     are strict no-ops consuming 0 RNG draws and producing bit-identical outputs to
 *     tripi_engine_sample_ex().
 *   - DRY: deterministic pre-ranking logit transform applied AFTER E4 presence/frequency
 *     penalties (Stage 5) and BEFORE log-softmax scoring and stochastic truncation.
 *     Matches upstream suffix-matching semantics (backward scan from most recent token,
 *     stopped at sequence breakers, max match length per next token, subtracting
 *     multiplier * base^(match_len - allowed_length) when match_len >= allowed_length).
 *     Consumes 0 RNG draws.
 *   - XTC: operates on temperature-scaled probabilities (or unit-temperature softmax
 *     when temperature == 0 and xtc_probability > 0, followed by argmax on survivors).
 *     When xtc_probability > 0, consumes exactly 1 SplitMix64 draw for the activation
 *     coin flip (trigger iff u_xtc < xtc_probability) BEFORE the final categorical draw,
 *     matching llama.cpp's unconditional per-step draw for stream determinism. When
 *     triggered with >= 2 tokens at p >= xtc_threshold, excludes all above-threshold
 *     tokens EXCEPT the lowest-ranked one under tripi_sampler_cand_worse(), then
 *     renormalizes surviving probabilities in float64.
 *   - Mirostat v2: matches Basu et al. (ICLR 2021, Alg. 2) and llama.cpp using base-2
 *     surprisal s_i = -log2(p_i), initial mu = 2 * tau, truncating candidates with
 *     -log2(p_i) > mu (always keeping at least rank 0), renormalizing surviving
 *     probabilities p' in float64, consuming 1 SplitMix64 draw for the categorical draw,
 *     and updating request-local state->mu = mu - eta * (-log2(p'[chosen]) - tau).
 *     When Mirostat v2 is enabled it supersedes top_k/min_p/typical_p/top_p/XTC.
 *     Deliberate policy note: if temperature <= 1e-6f with Mirostat v2 enabled, unit
 *     temperature (1.0f) is used for softmax so Mirostat v2 remains active; negative
 *     temperature is rejected.
 */
#ifndef TRIPI_SAMPLER_EXT_H
#define TRIPI_SAMPLER_EXT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_engine_c.h"
#include "tripi_req_opts.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. Extended Request-Local Penalty History (TriPiPenaltyWindow)
 * ============================================================================ */

#define TRIPI_PENALTY_WINDOW_DEFAULT        64
#define TRIPI_PENALTY_WINDOW_EXT_DEFAULT    4096
#define TRIPI_PENALTY_WINDOW_MAX            TRIPI_REQ_OPTS_MAX_PENALTY_WINDOW
#define TRIPI_PENALTY_ROLLBACK_DEFAULT_CAP  256
#define TRIPI_PENALTY_ROLLBACK_MAX_CAP      65536

typedef struct {
    int32_t  token_id;
    int32_t  count;
    uint32_t active_pos;
} TriPiPenaltySlot;

/* O(1) snapshot token for TriPiPenaltyWindow rollback (zero allocations/copies). */
typedef struct {
    uint64_t total_pushed;
    uint64_t generation;
    bool     valid;
} TriPiPenaltySnapshot;

/*
 * Strictly request-local bounded O(1) frequency/presence count table.
 * Maintains:
 *   - Circular ring buffer of capacity (window_size + rollback_cap) preserving exact
 *     chronological order and up to rollback_cap evicted tokens for exact O(1)-per-token
 *     speculative rollback without overwriting evicted entries.
 *   - Open-addressing hash table with backward-shift deletion (zero tombstones; load
 *     factor strictly < 0.5) for O(1) count/presence lookup, push, and eviction.
 *   - Dense active_ids[0..n_active-1] array for O(n_distinct) sparse iteration.
 */
typedef struct {
    int32_t           window_size;
    int32_t           vocab;         /* <= 0 means accept any token_id >= 0 */
    int32_t           rollback_cap;
    uint32_t          ring_cap;
    uint32_t          table_cap;     /* power of 2, strictly > 2 * window_size */
    uint32_t          table_mask;
    uint64_t          total_pushed;
    uint64_t          generation;
    uint32_t          n_active;
    int32_t          *ring;          /* [ring_cap] chronological token IDs */
    TriPiPenaltySlot *slots;         /* [table_cap] hash table slots (count == 0 -> empty) */
    int32_t          *active_ids;    /* [window_size] dense distinct valid IDs with count > 0 */
    bool              initialized;
} TriPiPenaltyWindow;

/* Initialize penalty window with default rollback headroom (256 speculative tokens).
 * window_size == 0 selects TRIPI_PENALTY_WINDOW_DEFAULT (64).
 * vocab <= 0 allows any non-negative token_id; vocab > 0 counts only IDs in [0, vocab).
 * Returns 0 on success, -1 on invalid arguments or OOM. */
int  tripi_penalty_window_init(TriPiPenaltyWindow *w, int32_t window_size, int32_t vocab);

/* Initialize penalty window with explicit speculative rollback headroom [0..65536].
 * Returns 0 on success, -1 on invalid arguments or OOM. */
int  tripi_penalty_window_init_ex(TriPiPenaltyWindow *w,
                                  int32_t window_size,
                                  int32_t vocab,
                                  int32_t rollback_cap);

/* Deep-copy an initialized TriPiPenaltyWindow into uninitialized/destroyed dst. */
int  tripi_penalty_window_clone(const TriPiPenaltyWindow *src, TriPiPenaltyWindow *dst);

/* Idempotently release all heap allocations and zero *w. */
void tripi_penalty_window_destroy(TriPiPenaltyWindow *w);

/* Clear history and counts without reallocating (invalidates prior snapshots). */
void tripi_penalty_window_reset(TriPiPenaltyWindow *w);

/* O(1) push of one generated token (evicting oldest active token when full).
 * Returns 0 on success, -1 if w is NULL/uninitialized. */
int  tripi_penalty_window_push(TriPiPenaltyWindow *w, int32_t token_id);

/* Push n tokens in chronological order. Returns 0 on success, -1 on error. */
int  tripi_penalty_window_push_batch(TriPiPenaltyWindow *w, const int32_t *ids, int32_t n);

/* O(1) frequency count of token_id within the active window (0 if absent or OOB). */
int32_t tripi_penalty_window_count(const TriPiPenaltyWindow *w, int32_t token_id);

/* O(1) presence query (true iff count > 0 in active window). */
bool tripi_penalty_window_present(const TriPiPenaltyWindow *w, int32_t token_id);

/* Number of active positions currently in the window: min(total_pushed, window_size). */
int32_t tripi_penalty_window_len(const TriPiPenaltyWindow *w);

/* Number of distinct valid token IDs currently in the window with count > 0. */
int32_t tripi_penalty_window_distinct_count(const TriPiPenaltyWindow *w);

/* Borrowed pointer to dense array of distinct valid token IDs [0..distinct_count-1]. */
const int32_t *tripi_penalty_window_distinct_ids(const TriPiPenaltyWindow *w);

/* Copy up to max_out most-recent chronological tokens (oldest-to-newest) into out_ids.
 * Returns number of tokens copied (0 if w is empty or invalid). */
int32_t tripi_penalty_window_copy_recent(const TriPiPenaltyWindow *w,
                                         int32_t *out_ids,
                                         int32_t max_out);

/* O(1) snapshot capturing the current position (zero alloc/copy). */
TriPiPenaltySnapshot tripi_penalty_window_snapshot(const TriPiPenaltyWindow *w);

/* Roll back to a prior snapshot in O(k) time (O(1) per rolled-back token).
 * Fails closed (-1) without mutating *w if snap is invalid, stale (wrong generation),
 * ahead of current position, or exceeds rollback_cap. */
int tripi_penalty_window_rollback(TriPiPenaltyWindow *w, TriPiPenaltySnapshot snap);

/* Extended full-vocab E4 sampler backed directly by O(1) TriPiPenaltyWindow counts
 * (avoids O(W log W) per-step history sorting for large windows > 64).
 * Produces bit-identical results to tripi_engine_sample_ex(). */
int tripi_engine_sample_ex_window(
    const float *logits,
    int vocab,
    const TriPiGenParams *p,
    const TriPiReqOptions *opts,
    const TriPiPenaltyWindow *win,
    uint64_t *rng_state,
    TriPiSamplerAllowFn allow_fn,
    void *allow_user,
    TriPiSampleResult *out_res
);

/* ============================================================================
 * 2. Individual Opt-In Advanced Samplers (DRY, XTC, Mirostat v2)
 * ============================================================================ */

#define TRIPI_DRY_DEFAULT_BASE            1.75f
#define TRIPI_DRY_DEFAULT_ALLOWED_LENGTH  2
#define TRIPI_DRY_DEFAULT_PENALTY_LAST_N  256

typedef struct {
    float          multiplier;      /* 0.0 = disabled (no-op), > 0.0 = active */
    float          base;            /* 0.0 = default (1.75), >= 1.0 = explicit exponential base */
    int32_t        allowed_length;  /* 0 = default (2), >= 1 = min match length to penalize */
    int32_t        penalty_last_n;  /* 0 = disabled (no-op), -1 = full history, > 0 = last N tokens */
    const int32_t *seq_breakers;    /* optional [n_seq_breakers] token IDs that reset suffix match */
    size_t         n_seq_breakers;
} TriPiDryParams;

typedef struct {
    float probability; /* 0.0 = disabled (no-op, 0 RNG draws), valid [0.0, 1.0] */
    float threshold;   /* valid (0.0, 0.5] when probability > 0; 0.0 allowed when probability == 0 */
} TriPiXtcParams;

typedef struct {
    bool  enabled;     /* false = disabled (no-op, 0 state mutation) */
    float tau;         /* target surprisal in bits (base-2), > 0.0 when enabled (default 5.0) */
    float eta;         /* learning rate, > 0.0 when enabled (default 0.1) */
} TriPiMirostatV2Params;

typedef struct {
    float    mu;             /* adaptive surprisal ceiling (initialized to 2.0 * tau) */
    float    last_surprisal; /* observed -log2(p'[chosen]) from most recent Mirostat step */
    uint64_t steps;          /* number of Mirostat v2 steps applied */
    bool     initialized;
} TriPiMirostatV2State;

/* Combined opt-in advanced sampler configuration (all zero = disabled, E4 parity). */
typedef struct {
    TriPiDryParams        dry;
    TriPiXtcParams        xtc;
    TriPiMirostatV2Params mirostat_v2;
} TriPiAdvancedSamplerParams;

/* Default initializers & strict validators */
void tripi_dry_params_default(TriPiDryParams *p);
int  tripi_dry_params_validate(const TriPiDryParams *p);

void tripi_xtc_params_default(TriPiXtcParams *p);
int  tripi_xtc_params_validate(const TriPiXtcParams *p);

void tripi_mirostat_v2_params_default(TriPiMirostatV2Params *p);
int  tripi_mirostat_v2_params_validate(const TriPiMirostatV2Params *p);
int  tripi_mirostat_v2_state_init(TriPiMirostatV2State *st, float tau);

void tripi_advanced_sampler_params_default(TriPiAdvancedSamplerParams *p);

/* DRY pre-ranking logit penalty (0 RNG draws; modifies logits[] in place for non-NaN entries).
 * Runs in O(L) worst-case time via descending suffix scan with upper-bound pruning.
 * Returns 0 on success, -1 on validation error or OOM. */
int tripi_sampler_apply_dry(
    float *logits,
    int vocab,
    const int32_t *recent_ids,
    int n_recent,
    const TriPiDryParams *params,
    int32_t *out_n_penalized_opt
);

/* DRY applied directly from a TriPiPenaltyWindow chronological history (0 RNG draws). */
int tripi_sampler_apply_dry_window(
    float *logits,
    int vocab,
    const TriPiPenaltyWindow *win,
    const TriPiDryParams *params,
    int32_t *out_n_penalized_opt
);

/* Standalone opt-in DRY sampler (E4 pre-ranking + DRY + E4 truncation + optional logprobs).
 * When dry == NULL or dry->multiplier == 0, bit-identical to tripi_engine_sample_ex(). */
int tripi_sampler_sample_dry(
    const float *logits,
    int vocab,
    const TriPiGenParams *p,
    const TriPiReqOptions *opts,
    const TriPiDryParams *dry,
    const TriPiPenaltyWindow *win_opt,
    const int32_t *recent_ids,
    int n_recent,
    uint64_t *rng_state,
    TriPiSamplerAllowFn allow_fn,
    void *allow_user,
    TriPiSampleResult *out_res
);

/* XTC probability-level operator on descending-sorted (ids, probs) arrays (sum(probs) == 1).
 * Consumes 0 SplitMix64 draws when probability == 0; consumes 1 SplitMix64 draw when
 * probability > 0. Modifies ids/probs in place, compacting survivors to [0..*io_n-1] and
 * renormalizing their float64 probabilities to sum to 1.0.
 * Returns 0 on success, -1 on validation error (without mutating *rng_state). */
int tripi_sampler_apply_xtc_probs(
    int32_t *ids,
    double *probs,
    int *io_n,
    const TriPiXtcParams *params,
    uint64_t *rng_state,
    bool *out_triggered_opt,
    int32_t *out_n_excluded_opt
);

/* Standalone opt-in XTC sampler (E4 pre-ranking + E4 truncation + XTC + SplitMix64 draw).
 * When xtc == NULL or xtc->probability == 0, bit-identical to tripi_engine_sample_ex(). */
int tripi_sampler_sample_xtc(
    const float *logits,
    int vocab,
    const TriPiGenParams *p,
    const TriPiReqOptions *opts,
    const TriPiXtcParams *xtc,
    const TriPiPenaltyWindow *win_opt,
    const int32_t *recent_ids,
    int n_recent,
    uint64_t *rng_state,
    TriPiSamplerAllowFn allow_fn,
    void *allow_user,
    TriPiSampleResult *out_res
);

/* Standalone opt-in Mirostat v2 sampler with explicit request-local state update.
 * When mirostat == NULL or !mirostat->enabled, state is untouched and behavior is
 * bit-identical to tripi_engine_sample_ex().
 * When enabled, requires state != NULL; auto-initializes state->mu = 2 * tau if
 * !state->initialized; consumes 1 SplitMix64 draw and updates mu = mu - eta * (s - tau). */
int tripi_sampler_sample_mirostat_v2(
    const float *logits,
    int vocab,
    const TriPiGenParams *p,
    const TriPiReqOptions *opts,
    const TriPiMirostatV2Params *mirostat,
    TriPiMirostatV2State *state,
    const TriPiPenaltyWindow *win_opt,
    const int32_t *recent_ids,
    int n_recent,
    uint64_t *rng_state,
    TriPiSamplerAllowFn allow_fn,
    void *allow_user,
    TriPiSampleResult *out_res
);

/* Combined opt-in advanced sampler composing E4 + TriPiPenaltyWindow + DRY + XTC / Mirostat v2.
 * Rejects simultaneously enabling both XTC and Mirostat v2 (mutually exclusive terminal
 * selection policies). */
int tripi_engine_sample_advanced(
    const float *logits,
    int vocab,
    const TriPiGenParams *p,
    const TriPiReqOptions *opts,
    const TriPiAdvancedSamplerParams *adv,
    TriPiMirostatV2State *mirostat_state_opt,
    const TriPiPenaltyWindow *win_opt,
    const int32_t *recent_ids,
    int n_recent,
    uint64_t *rng_state,
    TriPiSamplerAllowFn allow_fn,
    void *allow_user,
    TriPiSampleResult *out_res
);

/* ============================================================================
 * 3. Exact Sparse Bias / Penalty-Aware Fast Top-K
 * ============================================================================ */

typedef enum {
    TRIPI_SPARSE_TOPK_OK            = 0,  /* Provably exact result computed without full scan */
    TRIPI_SPARSE_TOPK_FALLBACK_FULL = 1,  /* Exactness bound failed; caller MUST scan full row */
    TRIPI_SPARSE_TOPK_ERR_INVALID   = -1, /* Validation error, all-masked, or OOM */
} TriPiSparseTopkStatus;

/* Optional lazy raw-logit lookup for sparse affected tokens outside raw_top.
 * Return 0 on success (writing *out_logit), non-zero if unavailable. */
typedef int (*TriPiSparseRawLogitFn)(int32_t token_id, void *user, float *out_logit);

typedef struct {
    const int32_t            *raw_top_ids;    /* [n_raw_top] exact raw top-M token IDs */
    const float              *raw_top_vals;   /* [n_raw_top] exact raw top-M logits */
    int32_t                   n_raw_top;      /* M >= 1 */

    /* Optional pre-fetched raw logits for affected tokens (bias/penalty IDs). */
    const int32_t            *affected_ids;   /* [n_affected] optional */
    const float              *affected_vals;  /* [n_affected] optional */
    int32_t                   n_affected;

    /* Optional lazy raw-logit lookup callback for affected tokens not in raw_top/affected. */
    TriPiSparseRawLogitFn     raw_logit_fn;
    void                     *raw_logit_user;

    /* Penalty history source: penalty_win takes precedence when non-NULL; else recent_ids. */
    const TriPiPenaltyWindow *penalty_win;
    const int32_t            *recent_ids;
    int32_t                   n_recent;

    /* Optional allowed-token mask (E5 hook). */
    TriPiSamplerAllowFn       allow_fn;
    void                     *allow_user;
} TriPiSparseTopkInput;

typedef struct {
    int32_t candidates_evaluated;
    int32_t allowed_candidates;
    int32_t required_k;
    int32_t unseen_positive_affected;
    float   min_raw_topk_logit;
    int32_t min_raw_topk_id;
    float   unseen_upper_bound;
    float   kth_adjusted_logit;
    int32_t kth_adjusted_id;
    bool    bound_verified;
    bool    full_vocab_covered;
} TriPiSparseTopkDiag;

/*
 * Computes the EXACT transformed distribution and sample WITHOUT scanning the full
 * vocabulary whenever a provable mathematical upper-bound guarantees that no unseen
 * token outside (raw_top U affected) can enter the required top-K (K=1 for greedy,
 * K=top_k for stochastic top-k) or alter the E4 sampling branch.
 *
 * Returns:
 *   - TRIPI_SPARSE_TOPK_OK: *out_res and *rng_state match full-row tripi_engine_sample_ex()
 *     bit-for-bit.
 *   - TRIPI_SPARSE_TOPK_FALLBACK_FULL: exactness bound did not hold (or full-vocab logprobs /
 *     full-vocab top_k==0 normalization required with partial coverage). *rng_state is UNTOUCHED;
 *     caller MUST fall back safely to full-row tripi_engine_sample_ex().
 *   - TRIPI_SPARSE_TOPK_ERR_INVALID: invalid inputs, all tokens masked, or OOM. *rng_state is UNTOUCHED.
 */
TriPiSparseTopkStatus tripi_sampler_sparse_topk_exact(
    int vocab,
    const TriPiGenParams *p,
    const TriPiReqOptions *opts,
    const TriPiSparseTopkInput *in,
    uint64_t *rng_state,
    TriPiSampleResult *out_res,
    TriPiSparseTopkDiag *diag_opt
);

/* ============================================================================
 * 4. Speculative Verification with Per-Position Penalty & Grammar Snapshots
 * ============================================================================ */

#define TRIPI_SPEC_VERIFY_MAX_K 64

typedef enum {
    /* Exact seed-coupled parity:
     *   - Greedy (temp <= 1e-6): 0 RNG draws, exact argmax match.
     *   - Stochastic (temp > 1e-6): exact SplitMix64 inverse-CDF coupled verification
     *     guaranteeing bit-identical token, RNG-state, draw_prob, and logprob parity
     *     with plain serial tripi_engine_sample_ex(). */
    TRIPI_SPEC_VERIFY_SEEDED_EXACT = 0,

    /* Lossless Leviathan et al. rejection sampling with exact residual norm(max(0, P - Q)):
     *   - Greedy (temp <= 1e-6): 0 RNG draws, exact argmax match (identical to serial).
     *   - Stochastic (temp > 1e-6): accepts draft[j] with prob min(1, P_j(d_j) / Q_j(d_j)),
     *     resamples correction token from exact residual norm(max(0, P_j - Q_j)) on
     *     rejection, and samples bonus token from exact P_K on full accept.
     *     Exact marginal distribution P_j and bit-identical unit-temp logprobs on every
     *     committed row! */
    TRIPI_SPEC_VERIFY_REJECTION    = 1,
} TriPiSpecVerifyMode;

/* Pluggable per-position grammar state hooks (designed for direct E5 TriPiGrammarState integration). */
typedef struct {
    /* Return newly owned clone of `state`, or NULL on OOM/error. */
    void *(*clone)(const void *state, void *user);
    /* Return true iff token_id is permitted in `state`. */
    bool  (*allow)(const void *state, int32_t token_id, void *user);
    /* Advance `state` by one committed token_id. Return 0 on success, non-zero on error/dead. */
    int   (*advance)(void *state, int32_t token_id, void *user);
    /* Destroy a grammar state returned by `clone` (must tolerate NULL). */
    void  (*destroy)(void *state, void *user);
    /* Opaque user context passed to all four hooks. */
    void *user;
} TriPiSpecGrammarHooks;

typedef struct {
    int32_t             n_drafted;        /* K drafted tokens [0..TRIPI_SPEC_VERIFY_MAX_K] */
    const int32_t      *draft_tokens;     /* [K] drafted token IDs (may be NULL iff K == 0) */
    const float        *target_logits;    /* [(K + 1) * row_stride] FP32 target logit rows */
    int32_t             vocab;            /* V > 0 */
    int32_t             row_stride;       /* >= vocab (0 = vocab) */

    TriPiSpecVerifyMode mode;
    bool                commit_final_token; /* true: also commit correction/bonus token into penalty_win & grammar */

    /* Optional sparse draft probability table Q_j for REJECTION mode (NULL = point-mass Q_j(d_j) = 1.0).
     * Row j occupies indices [j * draft_q_width .. (j+1) * draft_q_width - 1].
     * Unused slots in a row may set draft_q_ids = -1 and draft_q_probs = 0.0f. */
    const int32_t      *draft_q_ids;
    const float        *draft_q_probs;
    int32_t             draft_q_width;

    /* Optional fallback recent history used ONLY when io_penalty_win == NULL. */
    const int32_t      *recent_ids;
    int32_t             n_recent;
} TriPiSpecVerifyInput;

typedef struct {
    int32_t n_drafted;
    int32_t n_accepted;       /* number of accepted drafted tokens [0..n_drafted] */
    int32_t n_committed;      /* n_accepted + 1 (accepted drafts + correction/bonus) */
    bool    rejected;         /* true iff n_accepted < n_drafted */
    int32_t rejected_pos;     /* first rejected draft index [0..K-1], or -1 on full accept */
    int32_t correction_token; /* correction token (on rejection) or bonus token (on full accept) */
    bool    committed_final;  /* echoes commit_final_token */
} TriPiSpecVerifySummary;

/*
 * Verify K drafted tokens against [K+1][V] target logit rows with per-position
 * TriPiPenaltyWindow and optional pluggable TriPiSpecGrammarHooks snapshots.
 *
 * Outputs:
 *   - out_committed[0 .. out_summary->n_accepted - 1]: exact accepted-row TriPiSampleResult
 *   - out_committed[out_summary->n_accepted]: exact correction/bonus-row TriPiSampleResult
 *   - *io_penalty_win (if non-NULL): advanced strictly by accepted tokens (+ final token if
 *     in->commit_final_token is true); rejected drafts leave zero trace; rolled back atomically
 *     on any error.
 *   - *io_grammar_state (if grammar_hooks non-NULL): atomically replaced with cloned & advanced
 *     committed state (old handle destroyed); untouched on error.
 *   - *rng_state: advanced deterministically; untouched on error.
 *
 * out_committed_cap MUST be >= in->n_drafted + 1.
 * Returns 0 on success, -1 on validation error, all-masked row, grammar failure, or OOM.
 */
int tripi_spec_verify_ex(
    const TriPiSpecVerifyInput *in,
    const TriPiGenParams *p,
    const TriPiReqOptions *opts,
    TriPiPenaltyWindow *io_penalty_win,
    const TriPiSpecGrammarHooks *grammar_hooks,
    void **io_grammar_state,
    uint64_t *rng_state,
    TriPiSampleResult *out_committed,
    int32_t out_committed_cap,
    TriPiSpecVerifySummary *out_summary
);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_SAMPLER_EXT_H */
