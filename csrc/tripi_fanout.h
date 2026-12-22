/*
 * tripi_fanout.h - Bounded Multi-Choice (`n > 1`) & `best_of` Candidate Fan-Out,
 *                  Deterministic Seed Derivation, Aggregate Quota Reservation,
 *                  Partial-Admission Rollback, Interleaved SSE Streaming, Exact
 *                  Logprob Sequence Ranking, and Atomic Cascade Cancellation (X1).
 *
 * Pure GNU C11 server/runtime module (zero abort()/exit(), zero libtripi_engine.map
 * exports, C++17 header compatible).
 *
 * Key Invariants:
 *   1. Bounded fan-out: `1 <= n <= policy.max_n <= 16` and
 *      `n <= best_of <= policy.max_best_of <= 32`.
 *   2. Deterministic per-choice seed derivation: when a request supplies `seed`,
 *      choice `i` derives `eff_base + i` (wrapping 0 -> 1; choice 0 == `eff_base`,
 *      matching serial seeded runs bit-for-bit). Unseeded requests derive distinct
 *      non-zero SplitMix64 seeds per choice.
 *   3. Independent per-choice slots: each candidate receives its own `choice_index`,
 *      RNG seed, stop-matcher state, E5 grammar state, and mutex-guarded
 *      `TriPiOpenAiLogprobsBuf` / exact logprob accumulator while sharing immutable
 *      prompt tokens & exact split-prefix checkpoints across choices.
 *   4. Aggregate tenant token/concurrency reservation & atomic partial-admission
 *      rollback: reserves aggregate work (`n_prompt + best_of * max_new`, `best_of`
 *      slots) before admitting child slots; if ANY child fails admission, cancels
 *      and releases all previously admitted children and rolls back the reservation
 *      with zero leaked tokens, leases, or FDs.
 *   5. Streaming vs buffered ranking contract:
 *        - `stream == true && best_of > n`: explicitly rejected PRE-HEADER with HTTP
 *          400 (`param="best_of"`) because winners cannot be known during streaming.
 *        - `stream == true && best_of == n`: interleaved round-robin SSE streaming
 *          over all `n` child wake_fds with stable output indices `0..n-1`.
 *        - `stream == false && best_of >= n`: buffers all `best_of` candidates,
 *          computes sequence score `sum_logprob / pow(len, alpha)` (default
 *          `alpha = 1.0`, exact mean chosen-token logprob), breaks ties
 *          deterministically (higher score, then lower original candidate index),
 *          and re-indexes top `n` winners as `0..n-1`.
 *   6. Billed usage ALWAYS sums ALL generated candidate tokens across all `best_of`
 *      candidates (never only winners), keeping `prompt_tokens` exact.
 *   7. Cascade cancellation: client disconnect or parent cancel cancels ALL child
 *      slots atomically and idempotently.
 */
#ifndef TRIPI_FANOUT_H
#define TRIPI_FANOUT_H

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_auth.h"
#include "tripi_engine_c.h"
#include "tripi_gen_compat.h"
#include "tripi_json.h"
#include "tripi_req_opts.h"
#include "tripi_scheduler.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Constants & Bounds
 * ============================================================================ */

#define TRIPI_FANOUT_DEFAULT_MAX_N        16
#define TRIPI_FANOUT_HARD_MAX_N           16
#define TRIPI_FANOUT_DEFAULT_MAX_BEST_OF  16
#define TRIPI_FANOUT_HARD_MAX_BEST_OF     32
#define TRIPI_FANOUT_DEFAULT_LEN_ALPHA    1.0
#define TRIPI_FANOUT_MAX_LEN_ALPHA        2.0

/* ============================================================================
 * Policy, Parsed Request Spec & Structured Error
 * ============================================================================ */

typedef struct {
    int    max_n;             /* Configurable cap [1..16], default 16 */
    int    max_best_of;       /* Configurable cap [max_n..32], default 16 */
    double length_norm_alpha; /* Default 1.0 (mean chosen-token logprob), [0.0..2.0] */
} TriPiFanoutPolicy;

typedef struct {
    int      n;                  /* Number of returned choices [1..max_n] */
    int      best_of;            /* Number of generated candidates [n..max_best_of] */
    bool     has_n;
    bool     has_best_of;
    bool     stream;
    bool     is_chat;
    bool     has_base_seed;
    uint64_t base_seed;
    double   length_norm_alpha;  /* Effective length normalization exponent alpha */
} TriPiFanoutSpec;

typedef struct {
    int  http_status;  /* 400 / 408 / 429 / 500 / 503 */
    int  retry_after_s;
    char param[64];    /* Offending parameter name (e.g. "n", "best_of") or "" */
    char message[256];
} TriPiFanoutError;

void tripi_fanout_policy_default(TriPiFanoutPolicy *pol);
int  tripi_fanout_policy_validate(const TriPiFanoutPolicy *pol,
                                  char *err_buf, size_t err_cap);

void tripi_fanout_spec_default(TriPiFanoutSpec *spec);

/* Parse `n`, `best_of`, `stream`, `seed`, and optional `best_of_length_penalty`
 * from an OpenAI `/v1/chat/completions` or `/v1/completions` JSON object.
 * Rejects out-of-range values, `best_of < n`, and `stream && best_of > n` (400).
 * Returns 0 on success, -1 on error (populating *err). */
int  tripi_fanout_parse_json(const TriPiJson *body,
                             bool is_chat,
                             const TriPiFanoutPolicy *policy_opt,
                             TriPiFanoutSpec *out_spec,
                             TriPiFanoutError *err);

/* Validate an explicitly populated TriPiFanoutSpec against policy bounds. */
int  tripi_fanout_validate_spec(const TriPiFanoutSpec *spec,
                                const TriPiFanoutPolicy *policy_opt,
                                TriPiFanoutError *err);

/* Returns true iff this request requires multi-candidate fan-out (`n > 1 || best_of > 1`). */
static inline bool tripi_fanout_is_multi(const TriPiFanoutSpec *spec) {
    return spec != NULL && (spec->n > 1 || spec->best_of > 1);
}

/* ============================================================================
 * Deterministic Seed Derivation & Sequence Ranking
 * ============================================================================ */

/* Derive a deterministic per-choice RNG seed.
 * When `has_base_seed` is true:
 *   eff_base = (base_seed != 0) ? base_seed : 42ULL
 *   seed(choice_idx) = eff_base + choice_idx (wrapping 0 -> 1), so choice 0
 *   matches a serial seeded run with `seed = base_seed` bit-for-bit!
 * When `has_base_seed` is false:
 *   Mixes a process-unique atomic salt with `choice_idx` via SplitMix64 (non-zero). */
uint64_t tripi_fanout_derive_seed(uint64_t base_seed,
                                  bool has_base_seed,
                                  uint32_t choice_idx);

/* Compute the defined sequence ranking score for `best_of`:
 *   - n_tokens <= 0 or !isfinite(sum_logprob) -> -INFINITY
 *   - alpha == 0.0 -> sum_logprob
 *   - alpha == 1.0 -> sum_logprob / (double)n_tokens  (exact mean logprob)
 *   - otherwise    -> sum_logprob / pow((double)n_tokens, alpha) */
double tripi_fanout_score_sequence(double sum_logprob,
                                   int32_t n_tokens,
                                   double alpha);

typedef struct {
    uint32_t orig_index;   /* Original candidate index 0..best_of-1 */
    bool     completed_ok; /* True iff candidate completed without error/cancel */
    double   sum_logprob;  /* Sum of exact chosen-token unit-temp logprobs */
    int32_t  n_tokens;     /* Number of scored generated tokens */
    double   score;        /* Computed sequence ranking score */
} TriPiFanoutRankItem;

/* Deterministically rank `n_cands` candidates:
 *   1. completed_ok == true strictly beats completed_ok == false
 *   2. higher finite score strictly wins (non-finite treated as -INFINITY)
 *   3. exact tie broken by LOWER orig_index
 * Writes top `n_select` winning original indices into `out_winner_indices[0..n_select-1]`
 * and optionally sorted items into `out_sorted_opt[0..n_cands-1]`.
 * Returns 0 on success, -1 on invalid arguments. */
int tripi_fanout_rank_candidates(const TriPiFanoutRankItem *cands,
                                 int n_cands,
                                 int n_select,
                                 uint32_t *out_winner_indices,
                                 TriPiFanoutRankItem *out_sorted_opt);

/* Compute checked aggregate token reservation: `n_prompt + best_of * max_new`.
 * Returns 0 on success, -1 on negative inputs or uint64 overflow. */
int tripi_fanout_calc_reserve_tokens(int32_t n_prompt,
                                     int32_t max_new,
                                     int best_of,
                                     uint64_t *out_tokens);

/* ============================================================================
 * Aggregate Tenant Quota Reservation Ops & Direct TriPiAuth Adapter
 * ============================================================================ */

typedef struct {
    /* Reserve aggregate `n_slots` concurrency units and `reserve_tokens` token budget.
     * Return 0 on allow (storing opaque handle in *out_handle), or -1 on deny
     * (setting err->http_status, err->retry_after_s, err->message). */
    int  (*reserve)(void *user,
                    int n_slots,
                    uint64_t reserve_tokens,
                    void **out_handle,
                    TriPiFanoutError *err);
    /* Reconcile actual prompt + ALL generated candidate tokens and release reservation.
     * Must be idempotent and safe to call with (0, 0) on rollback. */
    void (*reconcile_and_release)(void *user,
                                  void *handle,
                                  uint64_t actual_prompt_tokens,
                                  uint64_t actual_all_completion_tokens);
} TriPiFanoutQuotaOps;

/* Built-in H2 TriPiAuth quota adapter for `TriPiFanoutQuotaOps`. */
typedef struct {
    TriPiAuth                *auth;
    const TriPiAuthPrincipal *principal;
    TriPiAuthRouteClass       route_class; /* default TRIPI_AUTH_ROUTE_INFERENCE */
} TriPiFanoutAuthQuotaCtx;

extern const TriPiFanoutQuotaOps k_tripi_fanout_auth_quota_ops;

/* ============================================================================
 * Per-Choice Thread-Safe Logprob Collector & Execution Vtable
 * ============================================================================ */

typedef struct {
    pthread_mutex_t        mu;
    bool                   mu_init;
    bool                   collect_entries; /* true when client requested logprobs */
    bool                   accumulate_sum;  /* true when best_of > n or logprobs requested */
    double                 sum_logprob;
    int32_t                n_scored_tokens;
    size_t                 stream_cursor;   /* next unread entry index for SSE streaming */
    TriPiOpenAiLogprobsBuf buf;
} TriPiFanoutLogprobCollector;

int  tripi_fanout_lp_init(TriPiFanoutLogprobCollector *c,
                          bool collect_entries,
                          bool accumulate_sum);
void tripi_fanout_lp_destroy(TriPiFanoutLogprobCollector *c);

/* Thread-safe `TriPiLogprobSink` callback (`user` == `TriPiFanoutLogprobCollector *`). */
int  tripi_fanout_lp_sink_cb(const TriPiTokenLogprob *entry, void *user);

void tripi_fanout_lp_snapshot_sum(TriPiFanoutLogprobCollector *c,
                                  double *out_sum_logprob,
                                  int32_t *out_n_tokens);

/* Execution backend vtable bridging TriPiFanoutManager to TriPiScheduler or test mocks. */
typedef struct {
    /* Submit one candidate choice slot.
     * `child_gp` has derived per-choice seed; `child_opts` has `choice_index`,
     * per-choice `logprob_sink` (when needed), and immutable prompt/prefix options.
     * Return 0 on admission (populating *out_handle), or -1 on error (populating *err). */
    int  (*submit_choice)(void *user,
                          uint32_t choice_index,
                          const TriPiGenParams *child_gp,
                          const TriPiReqOptions *child_opts,
                          bool stream,
                          bool pin_shared_prefix,
                          void **out_handle,
                          TriPiFanoutError *err);
    int  (*wake_fd)(void *user, void *handle);
    int  (*drain_chunks)(void *user, void *handle, TriPiSseChunkCb cb, void *cb_user);
    bool (*is_done)(void *user, void *handle);
    bool (*was_cancelled)(void *user, void *handle);
    bool (*was_timed_out)(void *user, void *handle);
    void (*cancel)(void *user, void *handle, const char *reason);
    int  (*wait_done)(void *user, void *handle,
                      int32_t **out_ids_opt, int *out_n_ids_opt,
                      char **out_text_opt, size_t *out_text_len_opt,
                      TriPiGenStats *out_stats_opt);
    void (*release)(void *user, void *handle);
    int  (*cached_tokens)(void *user, void *handle);
    bool (*was_prefix_hit)(void *user, void *handle);
} TriPiFanoutExecOps;

/* ============================================================================
 * Fan-Out Manager, Streaming Events & Buffered Ranked Result
 * ============================================================================ */

typedef enum {
    TRIPI_FANOUT_EV_CHUNK       = 0, /* Incremental UTF-8 chunk for choice_index */
    TRIPI_FANOUT_EV_CHOICE_DONE = 1, /* Choice choice_index reached terminal state */
} TriPiFanoutEventKind;

typedef struct {
    TriPiFanoutEventKind         kind;
    uint32_t                     choice_index;   /* Stable output index 0..n-1 */
    int32_t                      tok_id;         /* For EV_CHUNK */
    const char                  *piece;          /* For EV_CHUNK (NUL-terminated, borrowed) */
    size_t                       piece_len;      /* For EV_CHUNK */
    TriPiFanoutLogprobCollector *lp_collector;   /* Borrowed per-choice collector (for stream logprobs) */
    const char                  *finish_reason;  /* For EV_CHOICE_DONE */
    TriPiGenStats                stats;          /* For EV_CHOICE_DONE */
    bool                         ok;             /* For EV_CHOICE_DONE */
    bool                         cancelled;      /* For EV_CHOICE_DONE */
    bool                         timed_out;      /* For EV_CHOICE_DONE */
} TriPiFanoutStreamEvent;

/* Stream event callback. Return 0 to continue, non-zero to trigger atomic cascade cancel. */
typedef int (*TriPiFanoutStreamCb)(const TriPiFanoutStreamEvent *ev, void *user);

typedef struct {
    int32_t prompt_tokens;                  /* Shared prompt tokens (billed once) */
    int32_t cached_tokens;                  /* Max/representative cached prompt tokens */
    int32_t completion_tokens;              /* Sum across ALL best_of candidates (billed!) */
    int32_t total_tokens;                   /* prompt_tokens + completion_tokens */
    int32_t winner_completion_tokens;       /* Sum across top n winners only (diagnostic) */
    int     candidates_generated;           /* == best_of */
    int     winners_returned;               /* == n */
} TriPiFanoutUsage;

typedef struct {
    uint32_t                output_index;   /* Stable 0..n-1 */
    uint32_t                orig_index;     /* Original candidate 0..best_of-1 */
    uint64_t                derived_seed;
    bool                    ok;
    bool                    cancelled;
    bool                    timed_out;
    bool                    prefix_hit;
    int32_t                 cached_tokens;
    int32_t                *gen_ids;        /* Owned (or NULL) */
    int                     n_gen;
    char                   *text;           /* Owned NUL-terminated text (or NULL) */
    size_t                  text_len;
    TriPiGenStats           stats;
    double                  sum_logprob;
    int32_t                 n_scored_tokens;
    double                  rank_score;
    TriPiOpenAiLogprobsBuf  logprobs;       /* Populated iff client requested logprobs */
} TriPiFanoutChoiceResult;

typedef struct {
    int                      n_winners;      /* == spec.n */
    int                      n_candidates;   /* == spec.best_of */
    TriPiFanoutChoiceResult *winners;        /* Owned [n_winners], ordered by output_index 0..n-1 */
    TriPiFanoutUsage         usage;
    bool                     any_cancelled;
    bool                     any_timed_out;
    bool                     all_ok;
} TriPiFanoutResult;

typedef struct TriPiFanoutManager TriPiFanoutManager;

/* Create fan-out manager, validate spec, reserve aggregate tenant quota, and submit
 * all `spec->best_of` independent choice slots.
 * On partial admission failure at ANY slot `j < best_of`, cancels & releases all
 * already-admitted slots `0..j-1` and rolls back the aggregate quota reservation
 * cleanly with zero leaks, returning NULL and populating *err. */
TriPiFanoutManager *tripi_fanout_create(const TriPiFanoutSpec *spec,
                                        const TriPiFanoutPolicy *policy_opt,
                                        int32_t n_prompt,
                                        const TriPiGenParams *base_gp,
                                        const TriPiReqOptions *base_opts_opt,
                                        const TriPiFanoutQuotaOps *quota_ops_opt,
                                        void *quota_user_opt,
                                        const TriPiFanoutExecOps *exec_ops,
                                        void *exec_user,
                                        TriPiFanoutError *err);

/* Atomically cancel ALL child slots (idempotent, thread-safe). */
void tripi_fanout_cancel_all(TriPiFanoutManager *mgr, const char *reason);

bool tripi_fanout_is_cancelled(const TriPiFanoutManager *mgr);
int  tripi_fanout_num_candidates(const TriPiFanoutManager *mgr);
int  tripi_fanout_num_winners(const TriPiFanoutManager *mgr);
uint64_t tripi_fanout_slot_seed(const TriPiFanoutManager *mgr, int slot_idx);

/* Interleaved round-robin streaming driver for `stream == true && best_of == n`.
 * Polls all active child wake_fds plus optional `client_fd` (for disconnect detection)
 * and optional `stop_efd` (for shutdown). Triggers `tripi_fanout_cancel_all()` on any
 * callback non-zero return, client disconnect, or shutdown wake.
 * Populates *out_usage with aggregate billed usage across all choices.
 * Returns 0 on clean completion, -1 on error or cancellation. */
int tripi_fanout_run_stream(TriPiFanoutManager *mgr,
                            int client_fd,
                            int stop_efd,
                            TriPiFanoutStreamCb cb,
                            void *cb_user,
                            TriPiFanoutUsage *out_usage);

/* Buffered execution + offline `best_of` ranking driver for `stream == false`.
 * Monitors optional `client_fd` / `stop_efd` while waiting; triggers atomic cascade
 * cancel on disconnect/shutdown. Ranks all `best_of` candidates by exact chosen-token
 * logprob score (`sum_logprob / pow(len, alpha)`), selects top `n` with stable indices
 * `0..n-1`, and reconciles aggregate billed usage across ALL `best_of` candidates.
 * Caller releases `*out_result` via `tripi_fanout_result_free()`.
 * Returns 0 on success, -1 on failure/cancellation. */
int tripi_fanout_run_buffered(TriPiFanoutManager *mgr,
                              int client_fd,
                              int stop_efd,
                              TriPiFanoutResult *out_result);

void tripi_fanout_result_free(TriPiFanoutResult *res);

/* Release all child handles, reconcile/release quota if still held (with 0 on error),
 * and free manager memory. Safe on NULL. */
void tripi_fanout_destroy(TriPiFanoutManager *mgr);

/* ============================================================================
 * Scheduler Cross-Process Prefix Index Attachment Helper (R7, implemented in
 * csrc/tripi_scheduler.c so tripi_scheduler.h remains unmodified).
 * ============================================================================ */
int tripi_scheduler_attach_prefix_index(TriPiScheduler *sched, const char *dir);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_FANOUT_H */
