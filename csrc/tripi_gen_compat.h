/*
 * tripi_gen_compat.h - Unified Generation Parameter Validator, OpenAI & Ollama Request
 *                      Compat Parser, OpenAI Logprobs JSON Formatter (Non-Stream &
 *                      Stream), Programmatic Capability Matrix, and H3 Fallback/Mask
 *                      Metrics Recorder (Wave 6 / P2).
 *
 * Pure C11 library: zero abort()/exit() anywhere.
 * Linked by BOTH `tripi-cli` and `tripi-server`.
 */
#ifndef TRIPI_GEN_COMPAT_H
#define TRIPI_GEN_COMPAT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_engine_c.h"
#include "tripi_head_select.h"
#include "tripi_json.h"
#include "tripi_metrics.h"
#include "tripi_req_opts.h"
#include "tripi_spec_prefill.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Distinct finish_reason emitted when strict grammar generation exhausts max_tokens/context
 * before reaching an accepting EOS state (E5/P2). */
#define TRIPI_FINISH_GRAMMAR_INCOMPLETE "incomplete"

/* ============================================================================
 * 1. Surfaces, Structured Validation Errors & Parsed Result
 * ============================================================================ */

typedef enum {
    TRIPI_COMPAT_SURFACE_CLI    = 0,
    TRIPI_COMPAT_SURFACE_C_ABI  = 1,
    TRIPI_COMPAT_SURFACE_OPENAI = 2,
    TRIPI_COMPAT_SURFACE_OLLAMA = 3,
} TriPiGenCompatSurface;

typedef enum {
    TRIPI_COMPAT_CONSTRAINT_NONE                      = 0,
    TRIPI_COMPAT_CONSTRAINT_OPENAI_JSON_OBJECT        = 1,
    TRIPI_COMPAT_CONSTRAINT_OPENAI_JSON_SCHEMA_STRICT = 2,
    TRIPI_COMPAT_CONSTRAINT_OPENAI_JSON_SCHEMA_PROMPT = 3,
    TRIPI_COMPAT_CONSTRAINT_OLLAMA_FORMAT_JSON        = 4,
    TRIPI_COMPAT_CONSTRAINT_OLLAMA_FORMAT_SCHEMA      = 5,
    TRIPI_COMPAT_CONSTRAINT_EXPLICIT_GBNF             = 6,
    TRIPI_COMPAT_CONSTRAINT_EXPLICIT_REGEX            = 7,
    TRIPI_COMPAT_CONSTRAINT_STRICT_TOOL_ARGS          = 8,
} TriPiGenCompatConstraintOrigin;

typedef struct {
    int  http_status;  /* 400 (Bad Request) on validation/capability failure, 500 on OOM */
    char type[64];     /* OpenAI error type, e.g. "invalid_request_error" */
    char code[64];     /* Machine code, e.g. "unsupported_parameter", "invalid_value", "invalid_grammar" */
    char param[64];    /* Exact offending parameter name */
    char message[256]; /* Actionable human-readable error description */
} TriPiGenCompatError;

typedef struct {
    TriPiGenParams                 gp;
    TriPiReqOptions                opts; /* Owned; release via tripi_gen_compat_result_free() */
    TriPiSpecPrefillPolicyMode     spec_prefill_policy;
    bool                           spec_prefill_policy_set;
    TriPiGenCompatConstraintOrigin constraint_origin;
    bool                           prompt_only_response_format;
    char                           constrained_tool_name[256];
    TriPiHeadSelectDecision        head_decision;
    TriPiSpecGateDecision          spec_decision;
    bool                           spec_gate_evaluated;
    bool                           spec_bypassed;
    TriPiSpecBypassReason          spec_bypass_reason;
    double                         grammar_compile_ms;
} TriPiGenCompatResult;

void tripi_gen_compat_result_init(TriPiGenCompatResult *r);
void tripi_gen_compat_result_free(TriPiGenCompatResult *r);

/* Parse speculation tri-state policy string ("auto" | "off" | "on"). Returns 0 or -1. */
int tripi_gen_compat_parse_policy_str(const char *s, TriPiPolicy *out);

/* Parse spec_prefill_policy string ("off" | "auto" | "adaptive") into both
 * TriPiSpecPrefillPolicyMode (T1) and TriPiSpecPrefillMode (TriPiReqOptions).
 * Returns 0 on success, -1 on invalid string. */
int tripi_gen_compat_parse_spec_prefill_policy(
    const char *s,
    TriPiSpecPrefillPolicyMode *out_policy,
    TriPiSpecPrefillMode *out_req_mode
);

/* Normalize an engine finish_reason string for OpenAI/protocol responses while preserving
 * TRIPI_FINISH_GRAMMAR_INCOMPLETE ("incomplete") distinctly from "length" and "stop". */
const char *tripi_gen_compat_finish_reason_str(const char *engine_finish_reason, bool has_tool_calls);

/*
 * Shared E3/E5 pre-header capability & constraint validator for CLI, OpenAI, and Ollama.
 *
 * Checks:
 *   1. TriPiReqOptions structural/range bounds (with vocab from model_info_opt if > 0).
 *   2. X2 mutual exclusion (XTC + Mirostat v2) and Mirostat mode == 0 or 2.
 *   3. E3 family-by-phase head routing (rejecting strict masks, logprobs, logit_bias,
 *      penalties, and X2 controls on incapable families such as FLUNG BEFORE headers!).
 *   4. E3 capability-first speculation gating: rejects explicitly forced speculation
 *      routes unsupported by the model family/assets, and records correctness bypasses
 *      (strict mask, logprobs, pre-rank transforms, stochastic sampling) cleanly.
 *   5. E5 strict grammar pre-compilation and stop-sequence compatibility validation
 *      (if opts->constraint_strict && opts->constraint_kind != NONE).
 *
 * Returns 0 on success, -1 on validation/capability rejection (populating *err).
 */
int tripi_gen_compat_validate_request(
    const TriPiEngineInfo *model_info_opt,
    const TriPiGenParams *gp,
    const TriPiReqOptions *opts,
    bool explicit_mtp_on,
    bool explicit_pld_on,
    bool explicit_drafter_on,
    bool explicit_eagle3_on,
    const char *const *stops_opt,
    int n_stops,
    TriPiGenCompatResult *out_opt,
    TriPiGenCompatError *err
);

/*
 * Parse & validate an OpenAI `/v1/chat/completions` (is_chat=true) or `/v1/completions`
 * (is_chat=false) JSON request body into TriPiGenParams + TriPiReqOptions.
 *
 * Replaces unsupported-parameter rejections ONLY for actually supported features while
 * preserving accepted defaults (empty logit_bias={}, zero penalties, min_p=0,
 * typical_p=1.0, logprobs=false) and continuing to reject unsupported OpenAI fields
 * (`n != 1`, `modalities`, `audio`, `prediction`, `best_of`, `echo=true`, non-empty `suffix`).
 *
 * Returns 0 on success (caller must call tripi_gen_compat_result_free(out)), or -1 on
 * rejection (populating *err with HTTP status + exact parameter name).
 */
int tripi_gen_compat_parse_openai(
    const TriPiJson *body,
    bool is_chat,
    const TriPiEngineInfo *model_info_opt,
    const TriPiGenParams *default_gp_opt,
    const char *const *extra_stops_opt,
    int n_extra_stops,
    TriPiGenCompatResult *out,
    TriPiGenCompatError *err
);

/*
 * Parse & validate an Ollama `/api/chat` (is_chat=true) or `/api/generate` (is_chat=false)
 * JSON request body (including `options`, `format`, `grammar`, `regex`, `tools`/`tool_choice`,
 * and speculation policies) into TriPiGenParams + TriPiReqOptions.
 *
 * Produces identical TriPiGenParams + TriPiReqOptions to OpenAI & CLI for equivalent seeded
 * requests. Returns 0 on success (caller calls tripi_gen_compat_result_free(out)), or -1 on
 * rejection (populating *err).
 */
int tripi_gen_compat_parse_ollama(
    const TriPiJson *body,
    bool is_chat,
    const TriPiEngineInfo *model_info_opt,
    const TriPiGenParams *default_gp_opt,
    const char *const *extra_stops_opt,
    int n_extra_stops,
    TriPiGenCompatResult *out,
    TriPiGenCompatError *err
);

/* ============================================================================
 * 2. Shared OpenAI Logprobs Collector & JSON Formatter (Non-Stream + Stream)
 * ============================================================================ */

typedef struct {
    int32_t token_id;
    char   *bytes;
    size_t  len;
    float   logprob;
} TriPiOpenAiLogprobAlt;

typedef struct {
    int32_t                token_id;
    char                  *bytes;
    size_t                 len;
    float                  logprob;
    float                  draw_prob;
    TriPiOpenAiLogprobAlt *top_logprobs;
    int32_t                n_top_logprobs;
} TriPiOpenAiLogprobEntry;

typedef struct {
    TriPiOpenAiLogprobEntry *items;
    size_t                   count;
    size_t                   cap;
    bool                     oom;
} TriPiOpenAiLogprobsBuf;

void tripi_openai_logprobs_init(TriPiOpenAiLogprobsBuf *buf);
void tripi_openai_logprobs_free(TriPiOpenAiLogprobsBuf *buf);
void tripi_openai_logprobs_clear(TriPiOpenAiLogprobsBuf *buf);

/* Deep-copy one TriPiTokenLogprob event into `buf`. Returns 0 on success, -1 on OOM. */
int  tripi_openai_logprobs_push(TriPiOpenAiLogprobsBuf *buf, const TriPiTokenLogprob *entry);

/* Direct TriPiLogprobSink callback adapter (`user` must be `TriPiOpenAiLogprobsBuf *`).
 * Returns 0 to continue generation, 1 on OOM to cancel cleanly. */
int  tripi_openai_logprobs_sink_cb(const TriPiTokenLogprob *entry, void *user);

/* Strip trailing `n_bytes` from collected logprob entries (e.g. post-hoc stop stripping)
 * while maintaining exact byte alignment across multi-byte UTF-8 and multi-token boundaries.
 * Returns number of bytes actually stripped. */
size_t tripi_openai_logprobs_trim_trailing_bytes(TriPiOpenAiLogprobsBuf *buf, size_t n_bytes);

/* Format a single OpenAI logprob content item:
 *   {"token":"...","logprob":-0.123456,"bytes":[...],"top_logprobs":[...]}
 * Preserves exact raw byte integers in `bytes[]` (0..255) and RFC-8259 valid UTF-8 in `token`
 * (substituting U+FFFD for lone/incomplete partial UTF-8 bytes so output JSON is always valid). */
void tripi_openai_logprobs_format_entry_json(TriPiJsonBuf *jb, const TriPiTokenLogprob *entry);

/* Format non-streaming OpenAI `choices[].logprobs` object: `{"content":[...]}`. */
void tripi_openai_logprobs_format_nonstream(TriPiJsonBuf *jb, const TriPiOpenAiLogprobsBuf *buf);

/* Format OpenAI SSE streaming chunk `choices[0].logprobs`: `{"content":[...]}`
 * (or `null` when `n_entries == 0`). */
void tripi_openai_logprobs_format_stream_chunk(TriPiJsonBuf *jb,
                                               const TriPiTokenLogprob *entries,
                                               size_t n_entries);

/* Format a slice `[start_idx .. start_idx + count)` from a collected buffer as a streaming
 * chunk `logprobs` object (or `null` when count == 0 / out of range). */
void tripi_openai_logprobs_format_stream_slice(TriPiJsonBuf *jb,
                                               const TriPiOpenAiLogprobsBuf *buf,
                                               size_t start_idx,
                                               size_t count);

/* ============================================================================
 * 3. Programmatic Capability Matrix (CLI, C ABI, OpenAI, Ollama x Families)
 * ============================================================================ */

/* Render deterministic JSON capability matrix into `out` using snprintf semantics
 * (returns exact required length excluding NUL; NUL-terminates when out && out_cap > 0). */
size_t tripi_gen_compat_matrix_json(char *out, size_t out_cap);

/* ============================================================================
 * 4. H3 Fallback & Grammar Mask Cost Metrics Bridge
 * ============================================================================ */

typedef struct {
    bool                  spec_bypassed;
    TriPiSpecBypassReason spec_bypass_reason;
    uint64_t              fallback_plain_steps;
    double                fallback_plain_ms;
    bool                  grammar_active;
    double                grammar_compile_ms;
    double                grammar_mask_ms;
    uint64_t              grammar_mask_calls;
    uint64_t              grammar_mask_cache_hits;
    uint64_t              grammar_mask_cache_misses;
} TriPiGenCompatMetricObs;

typedef struct {
    uint64_t total_fallback_events;
    uint64_t total_fallback_plain_steps;
    double   total_fallback_plain_ms;
    uint64_t total_grammar_requests;
    double   total_grammar_compile_ms;
    double   total_grammar_mask_ms;
    uint64_t total_grammar_mask_calls;
    uint64_t total_grammar_mask_cache_hits;
    uint64_t total_grammar_mask_cache_misses;
} TriPiGenCompatMetricSummary;

/* Map E3 TriPiSpecBypassReason onto bounded H3 TriPiMetricsSpecBypassReason. */
TriPiMetricsSpecBypassReason tripi_gen_compat_map_bypass_to_h3(TriPiSpecBypassReason r);

/* Record fallback and grammar mask costs into H3 metrics registry (if linked/non-NULL),
 * optional per-request H3 trace guard, and the thread-safe compat metrics summary. */
void tripi_gen_compat_record_h3_metrics(
    TriPiMetrics *metrics_opt,
    TriPiMetricsGuard *guard_opt,
    const TriPiGenCompatMetricObs *obs
);

void tripi_gen_compat_metrics_snapshot(TriPiGenCompatMetricSummary *out);
void tripi_gen_compat_metrics_reset(void);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_GEN_COMPAT_H */
