/*
 * tripi_fim_ctx.h - llama-server Conveniences (/props, Scoped/Redacted /slots,
 *                   /tokenize, /detokenize, echo), Built-In Per-Model FIM
 *                   (Independent of Jinja), and Context Overflow Policies (P4).
 *
 * Pure GNU C11 shared CLI/server module. Never exported in libtripi_engine.map.
 * Zero abort() or exit() calls anywhere in this module.
 *
 * Key Invariants:
 *   1. GET /props emits sanitized model, template, context, capability, and slot
 *      metadata with ZERO secrets, filesystem paths, credentials, or user data.
 *   2. GET /slots enforces auth/scope (in scoped mode requires METRICS or ADMIN
 *      scope; inference-only receives 403, unauthenticated receives 401) and
 *      STRICTLY REDACTS prompt text, tenant IDs, conversation IDs, and all
 *      private user content in every auth mode.
 *   3. POST /tokenize (with add_special, parse_special, with_pieces) and
 *      POST /detokenize validate bounds and types strictly (HTTP 400 on bad
 *      token IDs, non-integers, or malformed payloads) and guarantee UTF-8 safe
 *      JSON round-trips.
 *   4. OpenAI `echo` helper explicitly separates `prompt_tokens` from
 *      `completion_tokens`: echoed prompt prefix is NEVER double-counted into
 *      `completion_tokens`.
 *   5. Built-in per-model Fill-In-The-Middle (FIM) is completely independent of
 *      Jinja: resolves exact distinct sentinel token IDs from TriPiTokenizer,
 *      supports PSM and SPM orderings, rejects incapable models or missing
 *      sentinels cleanly with HTTP 400, and guarantees sentinel-collision
 *      immunity when user prefix/suffix literally contains sentinel strings.
 *   6. Context overflow policy defaults strictly to TRIPI_CTX_OVERFLOW_REJECT
 *      (HTTP 400), preserving existing defaults:
 *        - Opt-in TRUNCATE preserves system/developer text and atomic
 *          (assistant tool_call + matching tool_result) pairs, invalidates
 *          altered checkpoints, recomputes prompt length, and rejects an
 *          impossible budget (system + reserve > limit) BEFORE submit.
 *        - Opt-in SUMMARIZE enforces non-recursive depth <= 1 (never loops),
 *          stamps an explicit provenance marker, reserves output tokens, and
 *          tracks summary input/output token cost accounting.
 *        - Experimental SHIFT is gated strictly to validated positional,
 *          non-recurrent KV layouts and rejects GDN/ShortConv/Mamba/LoopRes
 *          recurrent families cleanly so recurrent state is never corrupted.
 */
#ifndef TRIPI_FIM_CTX_H
#define TRIPI_FIM_CTX_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_auth.h"
#include "tripi_engine_c.h"
#include "tripi_gguf.h"
#include "tripi_json.h"
#include "tripi_tokenizer.h"
#include "tripi_version.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Bounds & Constants
 * ============================================================================ */

#define TRIPI_FIM_MAX_STOPS                 16u
#define TRIPI_FIM_MAX_EXTRA_FILES           16u
#define TRIPI_FIM_MAX_SENTINEL_LEN          64u
#define TRIPI_TOKENIZE_MAX_INPUT_BYTES      (4u * 1024u * 1024u)
#define TRIPI_DETOKENIZE_MAX_TOKENS         262144u
#define TRIPI_CTX_MAX_SUMMARIZATION_DEPTH   1u
#define TRIPI_CTX_SUMMARY_PROVENANCE_PREFIX "[tripi:context_summary"
#define TRIPI_CTX_DEFAULT_SUMMARY_MAX_TOKS  256

/* ============================================================================
 * 1. llama-server Compatibility Endpoints: /props, /slots, /tokenize, /detokenize
 * ============================================================================ */

/* Non-secret snapshot for GET /props (never holds credentials, paths, or user text). */
typedef struct TriPiPropsSnapshot {
    char             model_id[128];
    char             model_alias[128];
    char             arch[64];
    TriPiModelFamily family;
    char             default_template[64];
    char             active_template[64];
    const char      *chat_template_source; /* Optional borrowed non-secret template string */
    int32_t          total_slots;
    int32_t          n_ctx;                /* Effective context window */
    int32_t          tmax;                 /* Model maximum context length */
    int32_t          vocab_size;
    int32_t          bos_token_id;
    int32_t          eos_token_id;
    char             bos_token[64];
    char             eos_token[64];
    bool             add_bos_token;

    /* Default generation parameters */
    int32_t          default_n_predict;
    float            default_temperature;
    int32_t          default_top_k;
    float            default_top_p;
    float            default_min_p;
    float            default_repeat_penalty;
    uint64_t         default_seed;

    /* Modalities & capabilities */
    bool             has_vision;
    bool             has_audio;
    bool             supports_fim;
    char             fim_family[32];
    bool             supports_tools;
    bool             supports_embeddings;
    bool             supports_rerank;
    bool             can_batch;
    char             build_info[128];
} TriPiPropsSnapshot;

typedef enum {
    TRIPI_SLOT_STATE_IDLE       = 0,
    TRIPI_SLOT_STATE_PROCESSING = 1,
    TRIPI_SLOT_STATE_DRAINING   = 2,
} TriPiSlotState;

/* Raw slot view that MAY contain private fields internally; tripi_fim_ctx_format_slots()
 * strictly ignores and redacts all private fields and emits ONLY safe operational metadata. */
typedef struct TriPiSlotSnapshot {
    int32_t        slot_id;
    uint64_t       task_id;
    int32_t        n_ctx;
    bool           speculative;
    TriPiSlotState state;
    int32_t        n_prompt_tokens;
    int32_t        n_decoded_tokens;
    int32_t        n_past;
    int32_t        n_cached;
    bool           has_next_token;
    bool           truncated;
    bool           stopped_eos;
    bool           stopped_word;
    bool           stopped_limit;
    char           model_id[128];

    /* Private operational fields that MUST NEVER be serialized into GET /slots output */
    const char    *private_prompt_text;
    const char    *private_tenant_id;
    const char    *private_conversation_id;
    const char    *private_user_content;
    const char    *private_api_key_id;
} TriPiSlotSnapshot;

/* Populate a sanitized TriPiPropsSnapshot from engine/tokenizer metadata. */
void tripi_fim_ctx_props_init(TriPiPropsSnapshot *snap);
void tripi_fim_ctx_props_from_engine_info(
    const TriPiEngineInfo *info,
    const TriPiTokenizer *tok_opt,
    const TriPiGenParams *default_gp_opt,
    const char *model_id,
    const char *model_alias,
    int32_t total_slots,
    bool has_vision,
    bool supports_tools,
    bool supports_embeddings,
    bool supports_rerank,
    TriPiPropsSnapshot *out
);

/* Format GET /props JSON response (zero secrets). Returns 0 on success, -1 on error. */
int tripi_fim_ctx_format_props(const TriPiPropsSnapshot *snap, TriPiJsonBuf *jb);

/* Authorize GET /slots according to H2 auth mode & scopes:
 *   - SCOPED: requires authenticated principal with METRICS or ADMIN scope (else 401/403).
 *   - LEGACY_KEY: requires authenticated principal (else 401).
 *   - NONE: allowed (200), still strictly redacted.
 * Returns 0 on allow, -1 on deny (setting *out_http_status and err_buf). */
int tripi_fim_ctx_authorize_slots(
    TriPiAuthMode auth_mode,
    const TriPiAuthPrincipal *principal,
    int *out_http_status,
    char *err_buf,
    size_t err_cap
);

/* Format strictly redacted GET /slots JSON array (never emits prompt, tenant, or user data). */
int tripi_fim_ctx_format_slots(
    const TriPiSlotSnapshot *slots,
    size_t n_slots,
    TriPiJsonBuf *jb
);

/* Combined auth + redacted formatter for GET /slots. Sets *out_http_status (200/401/403/400). */
int tripi_fim_ctx_handle_slots(
    TriPiAuthMode auth_mode,
    const TriPiAuthPrincipal *principal,
    const TriPiSlotSnapshot *slots,
    size_t n_slots,
    TriPiJsonBuf *out_json,
    int *out_http_status,
    char *err_buf,
    size_t err_cap
);

/* Handle POST /tokenize JSON body:
 *   {"content": "...", "add_special": false, "parse_special": false, "with_pieces": false}
 * Emits {"tokens": [id, ...]} or {"tokens": [{"id": id, "piece": "..." | [b0,...]}, ...]}.
 * Returns 0 on success (*out_http_status = 200), -1 on error (400/500). */
int tripi_fim_ctx_handle_tokenize(
    const TriPiTokenizer *tok,
    const char *body_json,
    size_t body_len,
    TriPiJsonBuf *out_json,
    int *out_http_status,
    char *err_buf,
    size_t err_cap
);

/* Handle POST /detokenize JSON body:
 *   {"tokens": [id, ...], "skip_special": false}
 * Validates exact integer token IDs in [0, vocab_size). Emits valid UTF-8 {"content": "..."}.
 * Returns 0 on success (*out_http_status = 200), -1 on error (400/500). */
int tripi_fim_ctx_handle_detokenize(
    const TriPiTokenizer *tok,
    const char *body_json,
    size_t body_len,
    TriPiJsonBuf *out_json,
    int *out_http_status,
    char *err_buf,
    size_t err_cap
);

/* ============================================================================
 * 2. OpenAI `echo` Completion Helper (Explicit Usage & Echoed Prefix Semantics)
 * ============================================================================
 *
 * Semantics contract:
 *   - echo == false:
 *       output_text          = completion_text
 *       prompt_tokens        = n_prompt_tokens
 *       completion_tokens    = n_completion_tokens
 *       total_tokens         = n_prompt_tokens + n_completion_tokens
 *       echoed_prefix_bytes  = 0
 *       echoed_prefix_tokens = 0
 *   - echo == true:
 *       output_text          = prompt_prefix || completion_text
 *       prompt_tokens        = n_prompt_tokens (full prefilled prompt count)
 *       completion_tokens    = n_completion_tokens (ONLY newly generated tokens;
 *                              NEVER double-counts echoed prompt tokens!)
 *       total_tokens         = n_prompt_tokens + n_completion_tokens
 *       echoed_prefix_bytes  = prompt_prefix_len
 *       echoed_prefix_tokens = n_prompt_tokens
 *       completion_byte_off  = prompt_prefix_len (offset where completion begins)
 *   - Combined with FIM (`suffix != NULL`):
 *       Caller supplies user `prefix` as `prompt_prefix` (internal FIM sentinels
 *       and `suffix` are NOT echoed into completion text), while `n_prompt_tokens`
 *       records the full formatted FIM prompt tokens actually evaluated.
 */
typedef struct TriPiEchoResult {
    char   *output_text;          /* Owned NUL-terminated text (free via tripi_echo_result_free) */
    size_t  output_len;
    bool    echoed;
    size_t  echoed_prefix_bytes;
    size_t  completion_byte_offset;
    int32_t echoed_prefix_tokens;
    int32_t prompt_tokens;
    int32_t completion_tokens;
    int32_t total_tokens;
} TriPiEchoResult;

int  tripi_fim_ctx_apply_echo(
    bool echo,
    const char *prompt_prefix,
    size_t prompt_prefix_len,
    const char *completion_text,
    size_t completion_len,
    int32_t n_prompt_tokens,
    int32_t n_completion_tokens,
    TriPiEchoResult *out,
    char *err_buf,
    size_t err_cap
);
void tripi_echo_result_free(TriPiEchoResult *res);

/* ============================================================================
 * 3. Built-In Per-Model Fill-In-The-Middle (FIM) — Independent of Jinja
 * ============================================================================ */

typedef enum {
    TRIPI_FIM_FAMILY_NONE      = 0,
    TRIPI_FIM_FAMILY_QWEN      = 1, /* Qwen2.5/3/3.5/4: <|fim_prefix|>, <|fim_suffix|>, <|fim_middle|> */
    TRIPI_FIM_FAMILY_STARCODER = 2, /* StarCoder/StarCoder2: <fim_prefix>, <fim_suffix>, <fim_middle> */
    TRIPI_FIM_FAMILY_DEEPSEEK  = 3, /* DeepSeek-Coder: <｜fim▁begin｜>, <｜fim▁hole｜>, <｜fim▁end｜> */
    TRIPI_FIM_FAMILY_CODELLAMA = 4, /* CodeLlama / Codestral / Llama-FIM variants */
    TRIPI_FIM_FAMILY_GEMMA_CODE= 5, /* CodeGemma: <|fim_prefix|>, <|fim_suffix|>, <|fim_middle|> */
    TRIPI_FIM_FAMILY_GGUF_META = 6, /* Explicit GGUF tokenizer.ggml.fim_* metadata IDs */
} TriPiFimFamily;

typedef enum {
    TRIPI_FIM_ORDER_DEFAULT       = 0, /* Inherit policy default (PSM) */
    TRIPI_FIM_ORDER_PSM           = 1, /* [BOS?] PRE + prefix + SUF + suffix + MID */
    TRIPI_FIM_ORDER_SPM           = 2, /* [BOS?] SUF + suffix + PRE + prefix + MID (llama.cpp spm_infill) */
    TRIPI_FIM_ORDER_SPM_CODELLAMA = 3, /* [BOS?] PRE + SUF + suffix + MID + prefix (CodeLlama SPM) */
} TriPiFimOrder;

typedef struct TriPiFimPolicy {
    bool           supported;
    TriPiFimFamily family;
    char           family_name[32];
    char           arch[64];
    TriPiFimOrder  default_order;
    bool           default_add_bos;

    /* Validated distinct sentinel token IDs resolved directly from TriPiTokenizer */
    int32_t        bos_id;
    int32_t        eos_id;
    int32_t        prefix_id;
    int32_t        suffix_id;
    int32_t        middle_id;
    int32_t        pad_id;       /* optional (-1 if absent) */
    int32_t        file_sep_id;  /* optional (-1 if absent) */
    int32_t        repo_name_id; /* optional (-1 if absent) */
    int32_t        eot_id;       /* optional (-1 if absent) */

    /* Exact sentinel strings (for collision detection & stop matching) */
    char           prefix_str[TRIPI_FIM_MAX_SENTINEL_LEN];
    char           suffix_str[TRIPI_FIM_MAX_SENTINEL_LEN];
    char           middle_str[TRIPI_FIM_MAX_SENTINEL_LEN];
    char           pad_str[TRIPI_FIM_MAX_SENTINEL_LEN];
    char           file_sep_str[TRIPI_FIM_MAX_SENTINEL_LEN];
    char           repo_name_str[TRIPI_FIM_MAX_SENTINEL_LEN];

    /* Default FIM stop strings & stop token IDs */
    char           stop_strings[TRIPI_FIM_MAX_STOPS][TRIPI_FIM_MAX_SENTINEL_LEN];
    size_t         n_stop_strings;
    int32_t        stop_token_ids[TRIPI_FIM_MAX_STOPS];
    size_t         n_stop_token_ids;
} TriPiFimPolicy;

typedef struct TriPiFimExtraFile {
    const char *filename;
    size_t      filename_len;
    const char *text;
    size_t      text_len;
} TriPiFimExtraFile;

typedef struct TriPiFimRequest {
    const char              *prefix;
    size_t                   prefix_len;
    const char              *suffix;
    size_t                   suffix_len;
    TriPiFimOrder            order;
    int                      add_bos;        /* -1 = policy default, 0 = off, 1 = on */
    const TriPiFimExtraFile *extra_files;    /* Optional llama-server /infill input_extra */
    size_t                   n_extra_files;
    int32_t                  max_prompt_toks;/* 0 = no limit check here */
    /* Internal owned strings for JSON extraction helpers */
    char                    *_owned_prefix;
    char                    *_owned_suffix;
    TriPiFimExtraFile       *_owned_extras;
    char                   **_owned_extra_bufs;
    size_t                   _n_owned_extra_bufs;
} TriPiFimRequest;

typedef struct TriPiFimPrepared {
    TriPiFimFamily  family;
    TriPiFimOrder   order_used;
    int32_t        *prompt_ids;
    int32_t         n_prompt;
    int32_t         n_bos_tokens;
    int32_t         n_prefix_tokens;
    int32_t         n_suffix_tokens;
    int32_t         n_extra_tokens;
    int32_t         n_sentinel_tokens;
    int32_t         prefix_sentinel_pos;
    int32_t         suffix_sentinel_pos;
    int32_t         middle_sentinel_pos;
    bool            sentinel_collision_detected;
    bool            sentinel_collision_neutralized;
    char            stop_strings[TRIPI_FIM_MAX_STOPS][TRIPI_FIM_MAX_SENTINEL_LEN];
    const char     *stop_ptrs[TRIPI_FIM_MAX_STOPS];
    size_t          n_stops;
    int32_t         stop_token_ids[TRIPI_FIM_MAX_STOPS];
    size_t          n_stop_token_ids;
} TriPiFimPrepared;

const char *tripi_fim_family_name(TriPiFimFamily fam);
const char *tripi_fim_order_name(TriPiFimOrder order);

/* Resolve and validate per-model FIM policy from tokenizer (+ optional arch/GGUF metadata).
 * Rejects incapable models (PixelLM, FLUNG, Gemma-4 without FIM sentinels, etc.) or missing/
 * duplicate sentinel token IDs cleanly with -1 and *out_http_status = 400. */
int tripi_fim_resolve_policy(
    const TriPiTokenizer *tok,
    const char *arch_opt,
    const TriPiGguf *gguf_opt,
    TriPiFimPolicy *out_policy,
    int *out_http_status,
    char *err_buf,
    size_t err_cap
);

/* Build exact FIM token sequence independent of Jinja.
 * Guarantees sentinel collision immunity (user prefix/suffix can never inject sentinel IDs),
 * handles empty spans and multi-byte UTF-8, and records exact sentinel positions & stops. */
int tripi_fim_build(
    const TriPiTokenizer *tok,
    const TriPiFimPolicy *policy,
    const TriPiFimRequest *req,
    TriPiFimPrepared *out,
    int *out_http_status,
    char *err_buf,
    size_t err_cap
);

void tripi_fim_request_init(TriPiFimRequest *req);
void tripi_fim_request_free(TriPiFimRequest *req);
void tripi_fim_prepared_free(TriPiFimPrepared *prep);

/* Surface helpers: CLI --suffix, OpenAI /v1/completions suffix, llama-server POST /infill */
int tripi_fim_from_cli_suffix(
    const char *prompt,
    const char *suffix,
    TriPiFimOrder order,
    TriPiFimRequest *out_req,
    char *err_buf,
    size_t err_cap
);

/* Extracts OpenAI /v1/completions `prompt` + `suffix`. Sets *out_has_fim=false if `suffix`
 * is absent or null (normal completion). Rejects non-string suffix with HTTP 400. */
int tripi_fim_from_openai_completion_json(
    const TriPiJson *j,
    TriPiFimRequest *out_req,
    bool *out_has_fim,
    int *out_http_status,
    char *err_buf,
    size_t err_cap
);

/* Extracts llama-server POST /infill JSON (`input_prefix`, `input_suffix`, optional `prompt`,
 * `spm_infill`, `input_extra`). Returns 0 on success, -1 with *out_http_status=400 on error. */
int tripi_fim_from_infill_json(
    const TriPiJson *j,
    TriPiFimRequest *out_req,
    int *out_http_status,
    char *err_buf,
    size_t err_cap
);

/* Format llama-server POST /infill JSON response. */
int tripi_fim_format_infill_response(
    const char *model_id,
    const char *content,
    size_t content_len,
    int32_t tokens_evaluated,
    int32_t tokens_predicted,
    bool stopped,
    bool truncated,
    const char *stopping_word_opt,
    TriPiJsonBuf *jb
);

/* ============================================================================
 * 4. Context Overflow Policies (Reject Default, Truncate, Summarize, Shift)
 * ============================================================================ */

typedef enum {
    TRIPI_CTX_OVERFLOW_REJECT    = 0, /* DEFAULT: strict HTTP 400 on overflow */
    TRIPI_CTX_OVERFLOW_TRUNCATE  = 1, /* Opt-in: drop oldest non-system atomic groups */
    TRIPI_CTX_OVERFLOW_SUMMARIZE = 2, /* Opt-in: bounded non-recursive depth<=1 summary */
    TRIPI_CTX_OVERFLOW_SHIFT     = 3, /* Experimental: pure positional non-recurrent KV shift */
} TriPiContextOverflowMode;

typedef enum {
    TRIPI_CTX_OK                          =  0,
    TRIPI_CTX_ERR_INVALID_ARGS            = -1, /* HTTP 400 */
    TRIPI_CTX_ERR_OVERFLOW                = -2, /* HTTP 400: prompt + reserve > limit */
    TRIPI_CTX_ERR_IMPOSSIBLE_BUDGET       = -3, /* HTTP 400: system + reserve > limit pre-submit */
    TRIPI_CTX_ERR_RECURSIVE_SUMMARY       = -4, /* HTTP 400: summarization_depth >= 1 or re-summary */
    TRIPI_CTX_ERR_SUMMARIZER_FAILED       = -5, /* HTTP 500: summarizer hook error */
    TRIPI_CTX_ERR_SHIFT_UNSUPPORTED_LAYOUT= -6, /* HTTP 400: recurrent/hybrid/LoopRes KV layout */
    TRIPI_CTX_ERR_OOM                     = -7, /* HTTP 500 */
} TriPiCtxPolicyStatus;

typedef struct TriPiContextPolicy {
    TriPiContextOverflowMode mode;                  /* Default TRIPI_CTX_OVERFLOW_REJECT */
    int32_t                  tmax;                  /* Model max context length */
    int32_t                  effective_window;      /* Optional bounded window (0 -> tmax) */
    int32_t                  output_reserve_tokens; /* Reserved output budget (>= 1 for gen) */
    int32_t                  keep_recent_messages;  /* Min trailing atomic turns to keep (default 1) */
    int32_t                  summary_max_tokens;    /* Summary output cap (default 256) */
    uint32_t                 summarization_depth;   /* MUST be 0 on entry; capped at 1 */
    int32_t                  shift_keep_sinks;      /* Sink tokens kept at start for SHIFT (default 4) */
    int32_t                  shift_keep_recent;     /* 0 = fill remaining budget, >0 = explicit cap */
} TriPiContextPolicy;

/* KV & recurrence layout descriptor for SHIFT policy gating. */
typedef struct TriPiCtxKvLayoutInfo {
    TriPiModelFamily family;
    char             arch[64];
    bool             has_recurrent; /* true for GDN / ShortConv / Mamba / hybrid SSM */
    bool             has_loopres;   /* true for LoopRes */
    int32_t          kv_window;
    int32_t          tmax;
    int32_t          kv_type;
} TriPiCtxKvLayoutInfo;

/* Owned structured conversation message for truncation/summarization with atomic tool pairs. */
typedef struct TriPiCtxMessage {
    char   *role;           /* "system", "developer", "user", "assistant", "tool" */
    char   *content;        /* UTF-8 text content (may be empty) */
    char   *name;           /* Optional function/tool name */
    char   *tool_call_id;   /* For role == "tool": matching call ID */
    char  **tool_call_ids;  /* For role == "assistant": emitted tool call IDs */
    size_t  n_tool_call_ids;
    char   *tool_calls_json;/* Optional raw JSON string of assistant tool_calls */
    bool    is_summary;     /* True if synthesized by TRIPI_CTX_OVERFLOW_SUMMARIZE */
    int32_t orig_index;     /* Original 0-based index in caller history */
} TriPiCtxMessage;

/* Exact token counter callback for a message list. Must return >= 0 or < 0 on error. */
typedef int32_t (*TriPiCtxCountTokensFn)(
    const TriPiCtxMessage *msgs,
    size_t n_msgs,
    void *user
);

/* Bounded non-recursive summarization hook (invoked ONLY at depth == 1).
 * Must write NUL-terminated UTF-8 summary into out_summary (<= out_cap), populate
 * *out_summary_input_tokens and *out_summary_output_tokens, and return 0 on success. */
typedef int (*TriPiCtxSummarizeFn)(
    const TriPiCtxMessage *omitted_msgs,
    size_t n_omitted,
    int32_t max_summary_tokens,
    uint32_t depth,
    char *out_summary,
    size_t out_cap,
    int32_t *out_summary_input_tokens,
    int32_t *out_summary_output_tokens,
    void *user
);

typedef struct TriPiCtxPolicyResult {
    TriPiCtxPolicyStatus     status;
    int                      http_status; /* 200, 400, or 500 */
    TriPiContextOverflowMode mode_used;
    bool                     modified;
    bool                     invalidate_checkpoints; /* true whenever history/tokens changed */
    bool                     disable_prefix_reuse;   /* true whenever history/tokens changed */

    int32_t                  effective_limit;
    int32_t                  output_reserve_tokens;
    int32_t                  system_tokens;
    int32_t                  original_prompt_tokens;
    int32_t                  final_prompt_tokens;    /* Exact recomputed prompt length */

    size_t                   original_messages;
    size_t                   final_messages;
    size_t                   omitted_messages;
    size_t                   omitted_atomic_groups;
    int32_t                  omitted_tokens;         /* original_prompt_tokens - final_prompt_tokens */
    int32_t                  omitted_standalone_tokens;

    /* Bounded summarization accounting & provenance */
    bool                     summary_applied;
    uint32_t                 summary_depth_used;     /* 0 or 1 (NEVER > 1) */
    int32_t                  summary_input_tokens;
    int32_t                  summary_output_tokens;
    int32_t                  summary_message_tokens;
    int32_t                  total_accounting_prompt_tokens;
    int32_t                  total_accounting_completion_tokens;
    char                     summary_provenance[160];

    /* Experimental token-level shift outputs (when mode == SHIFT) */
    int32_t                  shift_sinks_kept;
    int32_t                  shift_discard_start;
    int32_t                  shift_discard_count;
    int32_t                  shift_tail_kept;

    /* Owned resulting messages (for message-level REJECT/TRUNCATE/SUMMARIZE) */
    TriPiCtxMessage         *out_msgs;
    size_t                   n_out_msgs;

    /* Owned resulting token IDs (for token-level SHIFT) */
    int32_t                 *out_tokens;
    int32_t                  n_out_tokens;

    char                     detail[256];
} TriPiCtxPolicyResult;

/* Default policy & CLI > config > TRIPI_CTX_OVERFLOW_POLICY > REJECT resolution */
void        tripi_ctx_policy_default(TriPiContextPolicy *p, int32_t tmax);
const char *tripi_ctx_overflow_mode_name(TriPiContextOverflowMode mode);
int         tripi_ctx_overflow_mode_parse(const char *s, TriPiContextOverflowMode *out);
int         tripi_ctx_overflow_resolve_mode(
    const char *cli_opt,
    const char *cfg_opt,
    const char *env_opt,
    TriPiContextOverflowMode *out_mode
);

/* KV layout helper & strict SHIFT gate (rejects GDN/ShortConv/Mamba/LoopRes/Gemma4/Qwen4/FLUNG/PixelLM) */
void tripi_ctx_kv_layout_from_engine_info(const TriPiEngineInfo *info, TriPiCtxKvLayoutInfo *out);
bool tripi_ctx_shift_is_layout_supported(
    const TriPiCtxKvLayoutInfo *layout,
    char *err_buf,
    size_t err_cap
);

/* Message list helpers (immutable conversion from/to OpenAI JSON arrays) */
int  tripi_ctx_messages_from_json(
    const TriPiJson *jmsgs,
    TriPiCtxMessage **out_msgs,
    size_t *out_n_msgs,
    char *err_buf,
    size_t err_cap
);
int  tripi_ctx_messages_to_json(
    const TriPiCtxMessage *msgs,
    size_t n_msgs,
    TriPiJsonBuf *jb
);
void tripi_ctx_messages_free(TriPiCtxMessage *msgs, size_t n_msgs);
void tripi_ctx_policy_result_free(TriPiCtxPolicyResult *res);

/* Default built-in tokenizer-backed counter for TriPiCtxMessage arrays (pass TriPiTokenizer* as user) */
int32_t tripi_ctx_default_count_tokens(
    const TriPiCtxMessage *msgs,
    size_t n_msgs,
    void *tok_user
);

/* Apply context overflow policy (REJECT / TRUNCATE / SUMMARIZE) to an immutable message array.
 * Always recomputes final_prompt_tokens via count_fn and sets invalidate_checkpoints on modification. */
TriPiCtxPolicyStatus tripi_ctx_apply_message_policy(
    const TriPiContextPolicy *policy,
    const TriPiCtxMessage *msgs,
    size_t n_msgs,
    TriPiCtxCountTokensFn count_fn,
    void *count_user,
    TriPiCtxSummarizeFn summarize_fn_opt,
    void *summarize_user_opt,
    TriPiCtxPolicyResult *out
);

/* Apply experimental SHIFT policy (or REJECT) to a token-ID prompt after strict KV-layout gating. */
TriPiCtxPolicyStatus tripi_ctx_apply_token_shift_policy(
    const TriPiContextPolicy *policy,
    const TriPiCtxKvLayoutInfo *layout,
    const int32_t *prompt_ids,
    int32_t n_prompt,
    TriPiCtxPolicyResult *out
);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_FIM_CTX_H */
