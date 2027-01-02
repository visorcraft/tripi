/*
 * tripi_req_opts.h - Immutable per-request execution options, lowering helpers,
 *                    canonical versioned context/prefix key encoding (v2), and
 *                    options-carrying generation entry points (E2).
 */
#ifndef TRIPI_REQ_OPTS_H
#define TRIPI_REQ_OPTS_H

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_engine_abi.h"
#include "tripi_engine_c.h"
#include "tripi_hash.h"
#include "tripi_stop_match.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_REQ_OPTS_VERSION            1u
#define TRIPI_KEY_ENCODING_VERSION        2u

#define TRIPI_REQ_OPTS_MAX_LOGIT_BIAS     300u
#define TRIPI_REQ_OPTS_MAX_STOPS          64u
#define TRIPI_REQ_OPTS_MAX_STOP_LEN       4096u
#define TRIPI_REQ_OPTS_MAX_ADAPTERS       16u
#define TRIPI_REQ_OPTS_MAX_SPEC_BYTES     (1024u * 1024u)
#define TRIPI_REQ_OPTS_MAX_ID_LEN         255u
#define TRIPI_REQ_OPTS_MAX_DIGEST_LEN     1024u
#define TRIPI_REQ_OPTS_MAX_PENALTY_WINDOW 131072
#define TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS   20
#define TRIPI_REQ_OPTS_MAX_DRAFT_K        15
#define TRIPI_REQ_OPTS_MIN_PRIORITY      -100
#define TRIPI_REQ_OPTS_MAX_PRIORITY       100
#define TRIPI_REQ_OPTS_MAX_G4_TAIL_AUX    65536

/* Zero-init-safe tri-state override (0 = inherit default/policy). */
typedef enum {
    TRIPI_OPT_TRI_DEFAULT = 0,
    TRIPI_OPT_TRI_OFF     = 1,
    TRIPI_OPT_TRI_ON      = 2,
} TriPiOptTriState;

/* Constrained decoding format kind (reserved for E5). */
typedef enum {
    TRIPI_CONSTRAINT_NONE        = 0,
    TRIPI_CONSTRAINT_JSON_SCHEMA = 1,
    TRIPI_CONSTRAINT_GBNF        = 2,
    TRIPI_CONSTRAINT_REGEX       = 3,
} TriPiConstraintKind;

/* Request-level speculative prefill policy (T1). */
typedef enum {
    TRIPI_SPEC_PREFILL_AUTO = 0,
    TRIPI_SPEC_PREFILL_ON   = 1,
    TRIPI_SPEC_PREFILL_OFF  = 2,
} TriPiSpecPrefillMode;

/* Bitmask constants for TriPiReqOptions.flags (all zero in E2). */
enum {
    TRIPI_REQ_OPT_FLAG_NONE = 0ULL,
};

/* Bitmask constants for state-changing execution options hashed into v2 keys. */
enum {
    TRIPI_STATE_OPT_NONE            = 0ULL,
    TRIPI_STATE_OPT_EXACT_KV        = (1ULL << 0),
    TRIPI_STATE_OPT_BOUNDED_KV      = (1ULL << 1),
    TRIPI_STATE_OPT_NO_PREFIX_REUSE = (1ULL << 2),
};

typedef struct {
    int32_t token_id;
    float   bias;
} TriPiLogitBias;

/* ---- E4 Extended Sampler & Exact Logprob Reporting Types ---- */

/* Canonical strict total order shared by tripi_sampler.c and eng_extract_topk_from_logits():
 * returns non-zero iff candidate (va, ia) ranks strictly WORSE than (vb, ib).
 * Order: +Inf (id asc) > finite desc (id asc on ties, +0.0 == -0.0) > -Inf (id asc) > NaN (id asc). */
static inline int tripi_sampler_cand_worse(float va, int32_t ia, float vb, int32_t ib) {
    int na = isnan(va), nb = isnan(vb);
    if (na != nb) return na;
    if (na) return ia > ib;
    return (va < vb) || (va == vb && ia > ib);
}

/* Optional allowed-token mask callback for E4/E5 constrained decoding.
 * Return true iff token_id is permitted at the current step. */
typedef bool (*TriPiSamplerAllowFn)(int32_t token_id, void *user);

typedef struct {
    int32_t token_id;
    float   logprob;
} TriPiLogprobAlt;

/* Output of tripi_engine_sample_ex() and tripi_engine_sample_topk_ex(). */
typedef struct {
    int32_t         token_id;
    float           logprob;      /* chosen-token log-softmax (unit-temp, post-mask/transform, pre-truncation) */
    float           draw_prob;    /* actual post-truncation sampling draw probability (distinct from exp(logprob)) */
    int32_t         n_top_logprobs;
    TriPiLogprobAlt top_logprobs[TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS];
    bool            has_logprobs; /* true iff logprob & top_logprobs were computed */
} TriPiSampleResult;

typedef struct {
    int32_t     token_id;
    const char *utf8_bytes;       /* borrowed bytes valid during TriPiLogprobSink call */
    size_t      utf8_len;
    float       logprob;
} TriPiLogprobAltInfo;

typedef struct {
    int32_t                    token_id;
    const char                *utf8_bytes; /* borrowed bytes aligned with emitted UTF-8 stream */
    size_t                     utf8_len;
    float                      logprob;    /* unit-temp post-mask/transform pre-truncation log-softmax */
    float                      draw_prob;  /* actual sampling draw probability (distinct from exp(logprob)) */
    const TriPiLogprobAltInfo *top_alternatives;
    int32_t                    n_top_alternatives;
} TriPiTokenLogprob;

/* Optional per-token logprob sink callback. Return non-zero to cancel generation.
 * Legacy TriPiTokenCallback remains completely unchanged. */
typedef int (*TriPiLogprobSink)(const TriPiTokenLogprob *entry, void *user);

typedef struct {
    char  *adapter_digest; /* owned NUL-terminated adapter digest / canonical ID */
    float  scale;          /* finite adapter scale multiplier */
} TriPiAdapterSpec;

/*
 * Immutable-once-published per-request execution options.
 *
 * Both zero-initialization (`TriPiReqOptions o = {0};`) and
 * `tripi_req_opts_init_default(&o)` represent empty/default options matching
 * exact legacy A4 behavior. Variable-length buffers are deep-copied by
 * `tripi_req_opts_clone()` and released idempotently by `tripi_req_opts_destroy()`.
 */
typedef struct TriPiReqOptions {
    uint32_t             version;          /* 0 (zero-init) or TRIPI_REQ_OPTS_VERSION */
    uint64_t             flags;            /* reserved option flag bitmask (0 in E2) */

    /* Sampling extensions (reserved for E4/X2; EXCLUDED from v2 ctx/prefix keys) */
    float                min_p;            /* 0.0 = off, valid [0.0, 1.0] */
    float                typical_p;        /* 0.0 or 1.0 = off, valid [0.0, 1.0] */
    float                presence_penalty; /* 0.0 = off, valid [-2.0, 2.0] */
    float                frequency_penalty;/* 0.0 = off, valid [-2.0, 2.0] */
    int32_t              penalty_window;   /* 0 = legacy default (64) */
    float                dry_multiplier;   /* 0.0 = off, >= 0.0 (X2) */
    float                dry_base;         /* 0.0 = default, >= 0.0 (X2) */
    int32_t              dry_allowed_length;/* 0 = default, >= 0 (X2) */
    float                xtc_probability;  /* 0.0 = off, [0.0, 1.0] (X2) */
    float                xtc_threshold;    /* 0.0 = default, [0.0, 1.0] (X2) */
    int32_t              mirostat_mode;    /* 0 = off, 1..2 (X2) */
    float                mirostat_tau;     /* 0.0 = default, >= 0.0 (X2) */
    float                mirostat_eta;     /* 0.0 = default, >= 0.0 (X2) */
    TriPiLogitBias      *logit_biases;     /* owned [n_logit_biases], canonical sorted by token_id */
    size_t               n_logit_biases;

    /* Logprobs controls (E4/P2; EXCLUDED from v2 ctx/prefix keys) */
    bool                 logprobs;
    int32_t              top_logprobs;     /* 0..TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS (requires logprobs) */

    /* Grammar / schema / regex constraint (reserved for E5; EXCLUDED from v2 keys) */
    TriPiConstraintKind  constraint_kind;
    char                *constraint_spec;  /* owned NUL-terminated UTF-8 spec */
    size_t               constraint_spec_len;
    bool                 constraint_strict;

    /* Extra request-owned stop strings (EXCLUDED from v2 keys) */
    char               **stop_strings;     /* owned array [n_stop_strings] of owned C strings */
    size_t               n_stop_strings;

    /* Speculation & T1 prefill controls (EXCLUDED from v2 keys) */
    TriPiSpecPrefillMode spec_prefill_mode;
    TriPiOptTriState     spec_gate_override;
    TriPiOptTriState     spec_disable_all;
    int32_t              spec_max_draft_k; /* 0 = unset, 1..TRIPI_REQ_OPTS_MAX_DRAFT_K */
    bool                 spec_g4_tail_aux_set;
    int32_t              spec_g4_tail_aux; /* >= 0 when spec_g4_tail_aux_set */

    /* State-changing / cache-partitioning identity (INCLUDED in v2 ctx/prefix keys) */
    char                *model_namespace;      /* owned optional model namespace */
    char                *renderer_digest;      /* owned optional renderer/template digest */
    TriPiAdapterSpec    *adapters;             /* owned [n_adapters] effective adapter weights/scales */
    size_t               n_adapters;
    uint64_t             state_option_flags;   /* state-changing execution option bitmask */
    char                *state_options_digest; /* owned optional digest of state-changing options */

    /* Tenant, conversation & scheduling metadata */
    char                *tenant_id;            /* owned; INCLUDED in v2 keys */
    char                *conversation_id;      /* owned; INCLUDED in v2 keys */
    char                *request_id;           /* owned correlation ID; EXCLUDED from v2 keys */
    int32_t              priority;             /* [-100, 100]; EXCLUDED from v2 keys */
    uint64_t             timeout_ms;           /* 0 = unset; EXCLUDED from v2 keys */
    uint32_t             choice_index;         /* X1 choice index; EXCLUDED from v2 keys */

    /* Logprob delivery callback (E4 append-only; EXCLUDED from v2 ctx/prefix keys) */
    TriPiLogprobSink     logprob_sink;         /* optional borrowed sink callback (requires logprobs) */
    void                *logprob_sink_user;    /* optional opaque user context for logprob_sink */
} TriPiReqOptions;

/* Context/prefix identity inputs (decoupled from TriPiPrefixIdentity). */
typedef struct {
    const char *template_id;
    bool        enable_thinking;
    const char *media_digest;
    const char *tenant_id;
    const char *conversation_id;
    const char *recall_digest;         /* "" at split-prefix checkpoint boundary */
    int64_t     captured_token_origin; /* 0 for standard prompts; isolates MKKV prompt-cache salt */
} TriPiKeyIdentity;

/* ---- Lifecycle, validation & lowering helpers ---- */

/* Initialize `opts` to default empty options (zero heap allocations). */
void tripi_req_opts_init_default(TriPiReqOptions *opts);

/* Deep-copy `src` (NULL treated as empty defaults) into uninitialized/destroyed `dst`.
 * Validates `src`, canonicalizes logit_biases by token_id, and cleans up all partial
 * allocations on OOM/error (leaving `*dst` safely zeroed). Returns 0 or -1. */
int  tripi_req_opts_clone(const TriPiReqOptions *src, TriPiReqOptions *dst);

/* Idempotently free all owned buffers in `opts` and zero the struct. */
void tripi_req_opts_destroy(TriPiReqOptions *opts);

/* Validate `opts` (NULL is valid). If `vocab_opt > 0`, checks logit_bias token IDs < vocab_opt.
 * Writes an actionable reason into `err_buf` on failure if provided. Returns 0 or -1. */
int  tripi_req_opts_validate(const TriPiReqOptions *opts, int vocab_opt,
                             char *err_buf, size_t err_cap);

/* Lower ABI v1.1 `TriPiAbiGenOptions` (and optional `TriPiAbiGenParams`) into validated
 * owned `TriPiReqOptions`. Safe on tight 16-byte header-only allocations. Returns 0 or -1. */
int  tripi_req_opts_from_abi(const TriPiAbiGenOptions *abi_opts,
                             const TriPiAbiGenParams *abi_params_opt,
                             TriPiReqOptions *out_opts);

/* ---- Inspection & builder helpers ---- */

bool tripi_req_opts_is_empty(const TriPiReqOptions *opts);
bool tripi_req_opts_has_sampling_extensions(const TriPiReqOptions *opts);
bool tripi_req_opts_equal(const TriPiReqOptions *a, const TriPiReqOptions *b);

int  tripi_req_opts_set_model_namespace(TriPiReqOptions *opts, const char *ns);
int  tripi_req_opts_set_renderer_digest(TriPiReqOptions *opts, const char *digest);
int  tripi_req_opts_set_state_options_digest(TriPiReqOptions *opts, const char *digest);
int  tripi_req_opts_set_tenant_id(TriPiReqOptions *opts, const char *tenant_id);
int  tripi_req_opts_set_conversation_id(TriPiReqOptions *opts, const char *conversation_id);
int  tripi_req_opts_set_request_id(TriPiReqOptions *opts, const char *request_id);
int  tripi_req_opts_set_constraint(TriPiReqOptions *opts, TriPiConstraintKind kind,
                                   const char *spec, size_t spec_len, bool strict);
int  tripi_req_opts_add_stop(TriPiReqOptions *opts, const char *stop_str);
int  tripi_req_opts_add_logit_bias(TriPiReqOptions *opts, int32_t token_id, float bias);
int  tripi_req_opts_add_adapter(TriPiReqOptions *opts, const char *adapter_digest, float scale);

/* ---- Canonical versioned v2 context & prefix key encoders ---- */

int  tripi_req_opts_hash_ctx_key_v2(const TriPiEngineInfo *info,
                                    const TriPiKeyIdentity *id,
                                    const TriPiReqOptions *opts,
                                    char out_hex[TRIPI_SHA256_HEX]);

int  tripi_req_opts_hash_prefix_key_v2(const TriPiEngineInfo *info,
                                       const TriPiKeyIdentity *id,
                                       const TriPiReqOptions *opts,
                                       const int32_t *tokens,
                                       int32_t n_tokens,
                                       char out_hex[TRIPI_SHA256_HEX]);

/* ---- E4 Extended Sampler API (implemented in csrc/tripi_sampler.c) ---- */

/*
 * Extended full-vocabulary sampler applying pre-ranking transforms in canonical order:
 *   1. allowed-token mask (`allow_fn` if non-NULL; disallowed tokens forced to -INF)
 *   2. repeat penalty over recent window (`penalty_window`, default 64 when 0)
 *   3. logit bias (validated finite [-100, 100], <= 300 unique in-vocab IDs, canonical sorted)
 *   4. presence penalty ([-2, 2]) and frequency penalty ([-2, 2]) over penalty window
 *
 * Logprob scoring policy (when `opts->logprobs == true`):
 *   - Computes unit-temperature log-softmax AFTER allowed-token masking and logit transforms,
 *     BEFORE stochastic truncation (top_k / min_p / typical_p / top_p), including for greedy.
 *   - Keeps actual post-truncation draw probability distinct in `out_res->draw_prob`.
 *
 * Stochastic truncation order (when temperature > 1e-6f):
 *   top_k (exact for any k including k > 256) -> min_p -> typical_p -> top_p -> SplitMix64 draw,
 *   with exact renormalization between stages and exact nuclei beyond 256.
 *
 * Returns 0 on success, -1 on validation error, all-tokens-masked, or OOM (without mutating *rng_state).
 */
int tripi_engine_sample_ex(
    const float *logits,
    int vocab,
    const TriPiGenParams *p,
    const TriPiReqOptions *opts,
    uint64_t *rng_state,
    const int32_t *recent_ids,
    int n_recent,
    TriPiSamplerAllowFn allow_fn,
    void *allow_user,
    TriPiSampleResult *out_res
);

/*
 * Extended pre-ranked descending top-k sampler supporting arbitrary n_top (including > 256),
 * min_p, typical_p, top_p, and optional unit-temp log-softmax over the supplied candidate row.
 * Returns 0 on success, -1 on validation error or OOM (without mutating *rng_state).
 */
int tripi_engine_sample_topk_ex(
    const int32_t *top_ids,
    const float *top_vals,
    int n_top,
    int vocab,
    const TriPiGenParams *p,
    const TriPiReqOptions *opts,
    uint64_t *rng_state,
    TriPiSampleResult *out_res
);

/* ---- Options-carrying generation entry points (implemented in tripi_generate.c) ---- */

int tripi_engine_generate_embeds_handoff_opts(
    TriPiEngine *eng,
    const int32_t *prompt_ids,
    const float *prompt_embeds_opt,
    int n_prompt,
    const TriPiGenParams *params,
    const TriPiReqOptions *opts,
    TriPiTokenCallback cb,
    void *cb_user,
    TriPiYieldCheck yield_fn,
    void *yield_user,
    uint64_t *io_rng_state,
    TriPiGenEmitHandoff *handoff_opt,
    int32_t **out_ids_opt,
    int *out_n_ids_opt,
    TriPiGenStats *out_stats
);

int tripi_engine_generate_gemma4_resume_opts(
    TriPiEngine *eng,
    const int32_t *prompt_ids,
    int n_prompt,
    int resume_pos,
    const TriPiGenParams *params,
    const TriPiReqOptions *opts,
    TriPiTokenCallback cb,
    void *cb_user,
    TriPiYieldCheck yield_fn,
    void *yield_user,
    uint64_t *io_rng_state,
    TriPiGenEmitHandoff *handoff_opt,
    int32_t **out_ids_opt,
    int *out_n_ids_opt,
    TriPiGenStats *out_stats
);

int tripi_engine_generate_embeds_resume_opts(
    TriPiEngine *eng,
    const int32_t *prompt_ids,
    const float *prompt_embeds_opt,
    int n_prompt,
    int resume_pos,
    const TriPiGenParams *params,
    const TriPiReqOptions *opts,
    TriPiTokenCallback cb,
    void *cb_user,
    TriPiYieldCheck yield_fn,
    void *yield_user,
    uint64_t *io_rng_state,
    TriPiGenEmitHandoff *handoff_opt,
    int32_t **out_ids_opt,
    int *out_n_ids_opt,
    TriPiGenStats *out_stats
);

int tripi_engine_generate_from_kv_opts(
    TriPiEngine *eng,
    const int32_t *prompt_ids,
    int n_prompt,
    int kv_injected_pos,
    const TriPiGenParams *params,
    const TriPiReqOptions *opts,
    TriPiTokenCallback cb,
    void *cb_user,
    TriPiYieldCheck yield_fn,
    void *yield_user,
    uint64_t *io_rng_state,
    TriPiGenEmitHandoff *handoff_opt,
    int32_t **out_ids_opt,
    int *out_n_ids_opt,
    TriPiGenStats *out_stats
);

int tripi_engine_generate_gemma4_from_kv_opts(
    TriPiEngine *eng,
    const int32_t *prompt_ids,
    int n_prompt,
    int kv_injected_pos,
    const TriPiGenParams *params,
    const TriPiReqOptions *opts,
    TriPiTokenCallback cb,
    void *cb_user,
    TriPiYieldCheck yield_fn,
    void *yield_user,
    uint64_t *io_rng_state,
    TriPiGenEmitHandoff *handoff_opt,
    int32_t **out_ids_opt,
    int *out_n_ids_opt,
    TriPiGenStats *out_stats
);

int tripi_engine_generate_embeds_opts(
    TriPiEngine *eng,
    const int32_t *prompt_ids,
    const float *prompt_embeds_opt,
    int n_prompt,
    const TriPiGenParams *params,
    const TriPiReqOptions *opts,
    TriPiTokenCallback cb,
    void *cb_user,
    int32_t **out_ids_opt,
    int *out_n_ids_opt,
    TriPiGenStats *out_stats
);

int tripi_engine_generate_ids_opts(
    TriPiEngine *eng,
    const int32_t *prompt_ids,
    int n_prompt,
    const TriPiGenParams *params,
    const TriPiReqOptions *opts,
    TriPiTokenCallback cb,
    void *cb_user,
    int32_t **out_ids_opt,
    int *out_n_ids_opt,
    TriPiGenStats *out_stats
);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_REQ_OPTS_H */
