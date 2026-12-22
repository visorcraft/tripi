/*
 * tripi_spec_prefill.h - Speculative Prefill Cost Attribution, Break-Even Policy,
 *                        Priming Modes, Tail-Aux Clamping, and Drafter-State Reuse Validation (T1).
 *
 * Portable C11, zero heap allocations, zero prompt-text retention, zero overhead when
 * disabled (prof == NULL or TRIPI_SPEC_PREFILL_POLICY=off).
 */
#ifndef TRIPI_SPEC_PREFILL_H
#define TRIPI_SPEC_PREFILL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_hash.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Policy mode controlled by TRIPI_SPEC_PREFILL_POLICY=off|auto|adaptive (default: off). */
typedef enum {
    TRIPI_SPEC_PREFILL_POLICY_OFF      = 0, /* default: preserve legacy behavior with zero overhead */
    TRIPI_SPEC_PREFILL_POLICY_AUTO     = 1, /* break-even using max_new cap + measured/prior costs */
    TRIPI_SPEC_PREFILL_POLICY_ADAPTIVE = 2, /* break-even + conservative realized-length estimator */
} TriPiSpecPrefillPolicyMode;

/* Drafter priming strategy enum (controlled by optional TRIPI_SPEC_PRIMING_MODE). */
typedef enum {
    TRIPI_PRIMING_EAGER             = 0, /* default: eager priming during prefill before T1 */
    TRIPI_PRIMING_REDUCED_TAIL      = 1, /* KV-only prefix + reduced full-depth tail before T1 */
    TRIPI_PRIMING_DEFERRED_AFTER_T1 = 2, /* emit verified T1 first, prime drafter before T2 */
} TriPiSpecPrimingMode;

/* Non-overlapping phase buckets for TriPiSpecPrefillProfile exclusive accounting. */
typedef enum {
    TRIPI_SPF_PHASE_NONE            = 0,
    TRIPI_SPF_PHASE_PREFIX_RESTORE  = 1,
    TRIPI_SPF_PHASE_KV_ONLY_PREFIX  = 2,
    TRIPI_SPF_PHASE_FULL_DEPTH_TAIL = 3,
    TRIPI_SPF_PHASE_AUX_CAPTURE     = 4,
    TRIPI_SPF_PHASE_TARGET_HEAD     = 5,
    TRIPI_SPF_PHASE_DRAFTER_PRIMING = 6,
    TRIPI_SPF_PHASE_SYNC            = 7,
    TRIPI_SPF_PHASE_VERIFICATION    = 8,
    TRIPI_SPF_PHASE_ROLLBACK        = 9,
    TRIPI_SPF_PHASE_COUNT           = 10,
} TriPiSpecPrefillPhase;

/* Request-level routing decision reason codes. */
typedef enum {
    TRIPI_SPF_REASON_POLICY_OFF_LEGACY      = 0, /* TRIPI_SPEC_PREFILL_POLICY=off (default) */
    TRIPI_SPF_REASON_INELIGIBLE             = 1, /* no drafter or incompatible backend/mode */
    TRIPI_SPF_REASON_DISABLED_ALL           = 2, /* spec_disable_all set */
    TRIPI_SPF_REASON_TRIVIAL_OUTPUT_CAP     = 3, /* max_new <= 1 */
    TRIPI_SPF_REASON_EXPLICIT_DRAFTER_OFF   = 4, /* drafter_policy == OFF */
    TRIPI_SPF_REASON_EXPLICIT_DRAFTER_ON    = 5, /* drafter_policy == ON */
    TRIPI_SPF_REASON_EXPLICIT_PREFILL_OFF   = 6, /* req opts spec_prefill_mode == OFF */
    TRIPI_SPF_REASON_EXPLICIT_PREFILL_ON    = 7, /* req opts spec_prefill_mode == ON */
    TRIPI_SPF_REASON_SPEC_GATE_DISABLED     = 8, /* TRIPI_SPEC_GATE=0 disables economics gating */
    TRIPI_SPF_REASON_NO_DECODE_SAVINGS      = 9, /* spec_ms_per_tok >= plain_ms_per_tok or gate parked */
    TRIPI_SPF_REASON_CAP_BELOW_BREAKEVEN    = 10,/* max_new cannot amortize priming overhead -> plain */
    TRIPI_SPF_REASON_ADAPTIVE_SHORT_EST     = 11,/* conservative realized-length estimate < break-even -> plain */
    TRIPI_SPF_REASON_AMORTIZED_SPEC         = 12,/* predicted savings exceed priming overhead -> spec */
} TriPiSpecPrefillReason;

/* Mirror constants matching TriPiPolicy (-1/0/1) and TriPiSpecPrefillMode (0/1/2) without header coupling. */
#define TRIPI_SPF_DRAFTER_POLICY_AUTO  (-1)
#define TRIPI_SPF_DRAFTER_POLICY_OFF   (0)
#define TRIPI_SPF_DRAFTER_POLICY_ON    (1)

#define TRIPI_SPF_OVERRIDE_AUTO        (0)
#define TRIPI_SPF_OVERRIDE_ON          (1)
#define TRIPI_SPF_OVERRIDE_OFF         (2)

#define TRIPI_SPF_PHASE_STACK_MAX      16
#define TRIPI_SPF_TENANT_MAX           128

/*
 * Non-overlapping phase cost attribution profile.
 *
 * Nested phase transitions use an explicit exclusive phase stack: pushing an inner
 * phase pauses the enclosing phase and credits its elapsed time before switching,
 * and popping resumes the enclosing phase. Consequently, the sum of all phase
 * buckets never double-counts nested work.
 */
typedef struct TriPiSpecPrefillProfile {
    /* Exclusive non-overlapping phase durations (ms) */
    double prefix_restore_ms;
    double kv_only_prefix_ms;
    double full_depth_tail_ms;
    double target_head_ms;
    double aux_capture_ms;
    double drafter_priming_ms;
    double sync_ms;
    double verification_ms;
    double rollback_ms;

    /* End-to-end milestone timings (ms) */
    double ttft_ms;             /* time to first emitted token (T1 - T0) */
    double t2_minus_t1_ms;      /* first-to-second-token gap (T2 - T1) */
    double total_completion_ms; /* total request completion time (Tend - T0) */

    /* Token & tail-aux accounting */
    int32_t logical_prompt_tokens;
    int32_t cached_prefix_tokens;
    int32_t uncached_prompt_tokens;
    int32_t kv_only_tokens;
    int32_t full_depth_tokens;
    int32_t requested_tail_aux; /* caller TRIPI_G4_TAIL_AUX (0 = full prompt where legal) */
    int32_t effective_tail_aux; /* post-clamp tail_aux_keep passed to prefill (0 = full) */
    int32_t actual_aux_rows;    /* exact aux rows written/captured after clamping */
    int32_t decoded_tokens;     /* realized emitted output tokens */

    /* Speculative decode quality & efficiency counters */
    int32_t drafted_tokens;
    int32_t accepted_tokens;
    int32_t committed_tokens;
    int32_t verify_passes;
    double  acceptance_rate;         /* drafted > 0 ? accepted / drafted : 0.0 */
    double  committed_toks_per_pass; /* verify_passes > 0 ? committed / verify_passes : ... */

    /* Memory telemetry */
    uint64_t peak_rss_bytes;
    uint64_t peak_memory_bytes; /* peak_rss_bytes + accelerator wbuf/dma if reported */

    /* Policy & mode metadata */
    TriPiSpecPrefillPolicyMode policy_mode;
    TriPiSpecPrimingMode       priming_mode;
    TriPiSpecPrefillReason     decision_reason;
    bool                       routed_plain;
    bool                       drafter_state_reused;

    /* Internal exclusive phase stack & milestone timestamps (private to helpers) */
    TriPiSpecPrefillPhase phase_stack[TRIPI_SPF_PHASE_STACK_MAX];
    int32_t               phase_depth;
    double                active_start_ms;
    double                req_start_ms;
    double                t1_ms;
    double                t2_ms;
    bool                  has_req_start;
    bool                  has_t1;
    bool                  has_t2;
    uint32_t              phase_mismatch_count;
} TriPiSpecPrefillProfile;

/* Clamped TRIPI_G4_TAIL_AUX plan (preserves 0 == full prompt where legal). */
typedef struct {
    int32_t uncached_prompt_tokens;
    int32_t requested_tail_aux;
    int32_t effective_tail_aux; /* passed to tripi_gemma4_prefill(..., tail_aux_keep) */
    int32_t actual_aux_rows;    /* exact rows captured */
    int32_t kv_only_prefix_rows;
    int32_t full_depth_rows;
    bool    clamped_by_capacity;
} TriPiG4TailAuxPlan;

/*
 * Private engine-local speculative prefill policy & online EWMA cost model.
 *
 * PRIVACY INVARIANT: This struct stores ONLY model/drafter SHA-256 fingerprints
 * and scalar numeric EWMAs/counts. It NEVER stores prompt text, token IDs, or
 * user content.
 */
typedef struct TriPiSpecPrefillPolicy {
    TriPiSpecPrefillPolicyMode mode;
    TriPiSpecPrimingMode       default_priming_mode;

    /* Bound model/drafter identity (mismatch resets EWMA cleanly; never mixes models) */
    char model_fp[TRIPI_SHA256_HEX];
    char drafter_fp[TRIPI_SHA256_HEX];
    bool has_cost_model;

    /* Measured or seeded per-model cost EWMAs (all in milliseconds) */
    double priming_fixed_ms;          /* fixed overhead of spec prefill vs plain prefill */
    double priming_per_aux_tok_ms;    /* marginal overhead per captured aux row */
    double priming_per_uncached_ms;   /* optional extra per uncached prompt token */
    double plain_ms_per_tok;          /* EWMA plain decode ms/tok (1000 / plain_tps) */
    double spec_ms_per_tok;           /* EWMA speculative decode ms/tok (1000 / spec_tps) */
    double plain_prefill_ms_per_tok;  /* EWMA plain prefill ms/tok (for delta estimation) */

    /* Conservative realized-length estimator (used only in ADAPTIVE mode; counts only) */
    double   ema_realized_len;        /* EWMA of actual emitted tokens */
    double   ema_realized_mad;        /* EWMA mean absolute deviation for conservative lower bound */
    double   ema_realized_ratio;      /* EWMA of (realized / max_new) in (0, 1] */
    uint32_t n_realized_obs;
    uint32_t min_realized_obs;        /* minimum samples before adaptive shortening activates (default 3) */

    /* Tunables & observation counts */
    double   ewma_alpha;              /* default 0.20 */
    double   adaptive_safety_margin;  /* default 1.05 in ADAPTIVE, 1.00 in AUTO */
    uint32_t n_plain_obs;
    uint32_t n_spec_obs;
    uint32_t n_priming_obs;
} TriPiSpecPrefillPolicy;

/* Request inputs for pre-priming routing decision. */
typedef struct {
    int32_t logical_prompt_tokens;
    int32_t cached_prefix_tokens;
    int32_t max_new;
    int32_t requested_tail_aux;       /* TRIPI_G4_TAIL_AUX (0 = full prompt where legal) */
    int32_t drafter_tmax;             /* drafter context cap (0 -> default 4096) */

    int     drafter_policy;           /* -1=AUTO, 0=OFF, 1=ON (TriPiPolicy) */
    int     spec_prefill_override;    /* 0=AUTO, 1=ON, 2=OFF (TriPiSpecPrefillMode) */
    bool    spec_disable_all;         /* TriPiReqOptions.spec_disable_all == ON */
    bool    drafter_loaded;
    bool    backend_compatible;
    bool    spec_gate_enabled;        /* mirrors TRIPI_SPEC_GATE (default true) */
    bool    decode_gate_off_prior;    /* true if decode governor already parked spec */
    bool    drafter_state_reused;     /* true ONLY if tripi_drafter_reuse_is_compatible() passed */
    int32_t expected_output_hint;     /* optional caller conservative length hint (0 = unset) */

    const char *model_fp;             /* optional model fingerprint to check EWMA binding */
    const char *drafter_fp;           /* optional drafter fingerprint to check EWMA binding */
} TriPiSpecPrefillRequest;

/* Pre-priming routing decision output. */
typedef struct {
    bool                       use_spec;
    TriPiSpecPrimingMode       priming_mode;
    TriPiSpecPrefillReason     reason;
    int32_t                    uncached_prompt_tokens;
    int32_t                    effective_tail_aux;
    int32_t                    expected_aux_rows;
    double                     estimated_overhead_ms;
    double                     savings_ms_per_tok;
    double                     breakeven_tokens;      /* exact N* (INFINITY if unamortizable) */
    int32_t                    breakeven_tokens_ceil; /* ceil(N*) (INT32_MAX if unamortizable) */
    double                     effective_expected_tokens;
    double                     net_predicted_gain_ms;
} TriPiSpecPrefillDecision;

/*
 * Validated drafter-state reuse compatibility key.
 *
 * SAFETY INVARIANTS:
 * - A target KV checkpoint alone NEVER establishes valid drafter state
 *   (`drafter_state_captured` MUST be true).
 * - No speculative output or unverified state may precede target verification
 *   (`target_verified` MUST be true).
 * - Exact match is required on model, drafter, tokenizer, tenant scope/ID,
 *   exact prefix token digest, KV position, drafter context alignment,
 *   rollback epoch, KV rebase count, and auxiliary layer layout.
 * - Any mismatch triggers invalidation, rollback epoch bump, drafter reset,
 *   and fallback to the known-good fresh priming path.
 */
typedef struct {
    bool     drafter_state_captured;
    bool     target_verified;
    char     model_fp[TRIPI_SHA256_HEX];
    char     drafter_fp[TRIPI_SHA256_HEX];
    char     tokenizer_fp[TRIPI_SHA256_HEX];
    char     tenant_id[TRIPI_SPF_TENANT_MAX];
    bool     tenant_scoped;
    char     prefix_token_digest[TRIPI_SHA256_HEX];
    int32_t  kv_pos;
    int32_t  drafter_ctx_len;
    int32_t  drafter_pos_offset;
    int32_t  tail_aux_rows;
    uint64_t rollback_epoch;
    uint64_t kv_rebase_count;
    uint32_t aux_layer_hash;
} TriPiDrafterReuseKey;

typedef enum {
    TRIPI_DRAFTER_REUSE_OK                     = 0,
    TRIPI_DRAFTER_REUSE_ERR_NULL               = 1,
    TRIPI_DRAFTER_REUSE_ERR_NO_DRAFTER_STATE   = 2,
    TRIPI_DRAFTER_REUSE_ERR_UNVERIFIED_STATE   = 3,
    TRIPI_DRAFTER_REUSE_ERR_MODEL_MISMATCH     = 4,
    TRIPI_DRAFTER_REUSE_ERR_DRAFTER_MISMATCH   = 5,
    TRIPI_DRAFTER_REUSE_ERR_TOKENIZER_MISMATCH = 6,
    TRIPI_DRAFTER_REUSE_ERR_TENANT_MISMATCH    = 7,
    TRIPI_DRAFTER_REUSE_ERR_PREFIX_MISMATCH    = 8,
    TRIPI_DRAFTER_REUSE_ERR_KV_POS_MISMATCH    = 9,
    TRIPI_DRAFTER_REUSE_ERR_ROLLBACK_EPOCH     = 10,
    TRIPI_DRAFTER_REUSE_ERR_ALIGNMENT_MISMATCH = 11,
    TRIPI_DRAFTER_REUSE_ERR_EMPTY_IDENTITY     = 12,
} TriPiDrafterReuseResult;

/* ---- Monotonic clock & RSS sampling ---- */
double   tripi_spec_prefill_now_ms(void);
uint64_t tripi_spec_prefill_sample_peak_rss_bytes(void);

/* ---- Mode & reason string helpers ---- */
const char *tripi_spec_prefill_policy_mode_name(TriPiSpecPrefillPolicyMode mode);
bool        tripi_spec_prefill_policy_mode_from_str(const char *s, TriPiSpecPrefillPolicyMode *out);
TriPiSpecPrefillPolicyMode tripi_spec_prefill_policy_mode_from_env(void);

const char *tripi_spec_priming_mode_name(TriPiSpecPrimingMode mode);
bool        tripi_spec_priming_mode_from_str(const char *s, TriPiSpecPrimingMode *out);
TriPiSpecPrimingMode tripi_spec_priming_mode_from_env(void);

const char *tripi_spec_prefill_reason_name(TriPiSpecPrefillReason reason);
const char *tripi_drafter_reuse_result_name(TriPiDrafterReuseResult res);

/* ---- Non-overlapping phase profile API ---- */
void   tripi_spec_prefill_profile_reset(TriPiSpecPrefillProfile *prof);
void   tripi_spec_prefill_mark_request_start(TriPiSpecPrefillProfile *prof, double now_ms);
void   tripi_spec_prefill_mark_token_emitted(TriPiSpecPrefillProfile *prof, int32_t token_index_1based, double now_ms);
void   tripi_spec_prefill_mark_complete(TriPiSpecPrefillProfile *prof, double now_ms);

/* Exclusive push/pop timers (explicit timestamp for deterministic testing, or *_now for live runs). */
int    tripi_spec_prefill_phase_push(TriPiSpecPrefillProfile *prof, TriPiSpecPrefillPhase phase, double now_ms);
int    tripi_spec_prefill_phase_pop(TriPiSpecPrefillProfile *prof, TriPiSpecPrefillPhase phase, double now_ms);
void   tripi_spec_prefill_phase_add_ms(TriPiSpecPrefillProfile *prof, TriPiSpecPrefillPhase phase, double delta_ms);

static inline void tripi_spec_prefill_phase_push_now(TriPiSpecPrefillProfile *prof, TriPiSpecPrefillPhase phase) {
    if (prof) (void)tripi_spec_prefill_phase_push(prof, phase, tripi_spec_prefill_now_ms());
}

static inline void tripi_spec_prefill_phase_pop_now(TriPiSpecPrefillProfile *prof, TriPiSpecPrefillPhase phase) {
    if (prof) (void)tripi_spec_prefill_phase_pop(prof, phase, tripi_spec_prefill_now_ms());
}

void   tripi_spec_prefill_record_verify_pass(TriPiSpecPrefillProfile *prof,
                                             int32_t drafted,
                                             int32_t accepted,
                                             int32_t committed);
double tripi_spec_prefill_profile_sum_ms(const TriPiSpecPrefillProfile *prof);
double tripi_spec_prefill_profile_unattributed_ms(const TriPiSpecPrefillProfile *prof);
size_t tripi_spec_prefill_profile_format_json(const TriPiSpecPrefillProfile *prof, char *buf, size_t cap);

/* ---- TRIPI_G4_TAIL_AUX clamping planner (0 == full prompt where legal) ---- */
int tripi_spec_prefill_plan_tail_aux(int32_t uncached_prompt_tokens,
                                     int32_t requested_tail_aux,
                                     int32_t drafter_tmax,
                                     int32_t max_new,
                                     TriPiG4TailAuxPlan *out_plan);

/* ---- Break-even math & opt-in policy API ---- */
double  tripi_spec_prefill_breakeven_tokens(double overhead_ms,
                                            double plain_ms_per_tok,
                                            double spec_ms_per_tok);
int32_t tripi_spec_prefill_breakeven_ceil(double overhead_ms,
                                          double plain_ms_per_tok,
                                          double spec_ms_per_tok);

void   tripi_spec_prefill_policy_init(TriPiSpecPrefillPolicy *pol, TriPiSpecPrefillPolicyMode mode);
void   tripi_spec_prefill_policy_init_from_env(TriPiSpecPrefillPolicy *pol);
void   tripi_spec_prefill_policy_seed_model_prior(TriPiSpecPrefillPolicy *pol,
                                                  const char *model_fp,
                                                  const char *drafter_fp,
                                                  double priming_fixed_ms,
                                                  double priming_per_aux_tok_ms,
                                                  double plain_ms_per_tok,
                                                  double spec_ms_per_tok);

double tripi_spec_prefill_estimate_overhead_ms(const TriPiSpecPrefillPolicy *pol,
                                               int32_t uncached_prompt_tokens,
                                               int32_t expected_aux_rows,
                                               bool drafter_state_reused);

void   tripi_spec_prefill_decide(const TriPiSpecPrefillPolicy *pol,
                                 const TriPiSpecPrefillRequest *req,
                                 TriPiSpecPrefillDecision *out_dec);

/* Online EWMA observations (scalar timings/counts ONLY; never retains prompt text). */
void   tripi_spec_prefill_policy_observe_plain(TriPiSpecPrefillPolicy *pol,
                                               const char *model_fp,
                                               const char *drafter_fp,
                                               int32_t uncached_prompt_tokens,
                                               double prefill_ms,
                                               int32_t decoded_tokens,
                                               double decode_ms,
                                               int32_t max_new);

void   tripi_spec_prefill_policy_observe_spec(TriPiSpecPrefillPolicy *pol,
                                              const char *model_fp,
                                              const char *drafter_fp,
                                              const TriPiSpecPrefillProfile *prof,
                                              int32_t max_new);

/* ---- Validated drafter-state reuse checker ---- */
int      tripi_drafter_reuse_hash_tokens(const int32_t *tokens,
                                         int32_t n_tokens,
                                         char out_hex[TRIPI_SHA256_HEX]);
uint32_t tripi_drafter_reuse_hash_aux_layers(const int32_t *aux_layers, int32_t n_aux);

bool     tripi_drafter_reuse_is_compatible(const TriPiDrafterReuseKey *cached,
                                           const TriPiDrafterReuseKey *req,
                                           TriPiDrafterReuseResult *out_reason);

void     tripi_drafter_reuse_invalidate(TriPiDrafterReuseKey *cached);

/* Validate compatibility; on ANY mismatch invalidates cached state, bumps rollback_epoch,
 * sets *out_need_reset = true, and returns false so caller resets drafter cleanly. */
bool     tripi_drafter_reuse_validate_or_reset(TriPiDrafterReuseKey *cached,
                                               const TriPiDrafterReuseKey *req,
                                               bool *out_need_reset,
                                               TriPiDrafterReuseResult *out_reason);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_SPEC_PREFILL_H */
