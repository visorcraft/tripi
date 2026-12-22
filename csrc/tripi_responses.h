/*
 * tripi_responses.h - OpenAI Responses API (/v1/responses) Handler, Translator,
 *                     Non-Streaming Formatter, Ordered SSE Emitter, and P6
 *                     Tenant-Owned Continuation Store Integration (P5 + P6).
 *
 * Server-only module (never exported in libtripi_engine.map, zero abort()/exit()).
 *
 * Endpoints:
 *   - POST   /v1/responses       (stateless P5, plus P6 store/previous_response_id when enabled)
 *   - GET    /v1/responses/{id}  (tenant-scoped retrieval when P6 store enabled)
 *   - DELETE /v1/responses/{id}  (tenant-scoped deletion breaking continuation when P6 store enabled)
 *
 * Integrates directly with:
 *   - P1 (`tripi_prompt.{h,c}`): shared prompt rendering, tokenization, exact
 *     split-prefix checkpoint selection, decoupled tool parsing, and protocol-neutral
 *     execution lifecycle (`TriPiPromptExecOps`).
 *   - P2 (`tripi_req_opts.h`): populates `TriPiReqOptions` constraint hooks from
 *     `text.format` (`json_object` / `json_schema`) and `top_logprobs`.
 *   - P6 (`tripi_response_store.{h,c}`): opt-in durable tenant-owned continuation
 *     store (`--responses-store-dir`, OFF by default; honors `store: false` opt-out).
 *   - H1 (`tripi_server_http.{h,c}`): single-response headers_sent guard, X-Request-ID,
 *     non-blocking backpressured SSE transport, and OpenAI-shaped error envelopes.
 */
#ifndef TRIPI_RESPONSES_H
#define TRIPI_RESPONSES_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_engine_c.h"
#include "tripi_hash.h"
#include "tripi_json.h"
#include "tripi_prompt.h"
#include "tripi_req_opts.h"
#include "tripi_response_store.h"
#include "tripi_server_http.h"
#include "tripi_tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_RESP_MAX_METADATA_KEYS    16u
#define TRIPI_RESP_MAX_METADATA_KEY_LEN 64u
#define TRIPI_RESP_MAX_METADATA_VAL_LEN 512u
#define TRIPI_RESP_MAX_INPUT_ITEMS      512u

/* ============================================================================
 * Enums & Error Envelope
 * ============================================================================ */

typedef enum {
    TRIPI_RESP_STATUS_IN_PROGRESS = 0,
    TRIPI_RESP_STATUS_COMPLETED   = 1,
    TRIPI_RESP_STATUS_INCOMPLETE  = 2,
    TRIPI_RESP_STATUS_FAILED      = 3,
    TRIPI_RESP_STATUS_CANCELLED   = 4,
} TriPiRespStatus;

typedef enum {
    TRIPI_RESP_TEXT_FMT_TEXT        = 0,
    TRIPI_RESP_TEXT_FMT_JSON_OBJECT = 1,
    TRIPI_RESP_TEXT_FMT_JSON_SCHEMA = 2,
} TriPiRespTextFormatKind;

typedef enum {
    TRIPI_RESP_ITEM_REASONING     = 0,
    TRIPI_RESP_ITEM_MESSAGE       = 1,
    TRIPI_RESP_ITEM_FUNCTION_CALL = 2,
} TriPiRespOutputItemKind;

typedef struct {
    int  http_status; /* e.g. 400, 404, 500 */
    char type[64];    /* e.g. "invalid_request_error", "not_found_error", "server_error" */
    char code[64];    /* e.g. "unsupported_parameter", "unsupported_tool_type" */
    char param[128];  /* optional offending parameter name ("" -> JSON null) */
    char message[384];
} TriPiResponsesError;

const char *tripi_responses_status_str(TriPiRespStatus status);

/* Format an OpenAI-shaped error envelope matching tripi_format_error(). */
void tripi_responses_format_error(TriPiJsonBuf *jb, const TriPiResponsesError *err);

/* ============================================================================
 * Parsed Request Representation (POST /v1/responses)
 * ============================================================================ */

typedef struct {
    char                    model[128];
    char                   *instructions;          /* owned optional instructions */
    size_t                  instructions_len;
    char                    previous_response_id[TRIPI_RESP_STORE_ID_MAX_LEN];
    bool                    has_previous_response_id;

    bool                    store_explicit;
    bool                    store_requested;       /* raw JSON boolean if store_explicit */
    bool                    effective_store;       /* true iff store_enabled && (!explicit || requested) */
    bool                    stream;
    bool                    parallel_tool_calls;   /* default true */

    int32_t                 max_output_tokens;     /* 0 = unset */
    bool                    has_max_output_tokens;
    int32_t                 max_tool_calls;        /* 0 = unset */
    float                   temperature;
    bool                    has_temperature;
    float                   top_p;
    bool                    has_top_p;
    int32_t                 top_logprobs;
    bool                    has_top_logprobs;
    uint64_t                seed;
    bool                    has_seed;

    char                    reasoning_effort[16];  /* "" if unset */
    bool                    has_reasoning_effort;
    char                    reasoning_summary[16]; /* "" if unset */
    bool                    has_reasoning_summary;

    TriPiRespTextFormatKind text_format_kind;
    char                    text_format_name[128];
    bool                    text_format_strict;
    char                   *text_format_schema_json; /* owned canonical schema JSON for P2 hook */
    size_t                  text_format_schema_len;

    char                    truncation[16];        /* always "disabled" */
    char                    user[128];
    bool                    has_inline_media;

    /* Owned normalized & raw JSON snapshots (freed by tripi_responses_parsed_req_free) */
    TriPiJson              *jdelta_input_msgs;     /* canonical OpenAI messages array for THIS turn */
    TriPiJson              *jtools_norm;           /* OpenAI Chat-format tools for P1 */
    TriPiJson              *jtools_raw;            /* Responses-format tools echoed in response */
    TriPiJson              *jtool_choice_norm;     /* OpenAI Chat-format tool_choice for P1 */
    TriPiJson              *jtool_choice_raw;      /* Responses-format tool_choice echoed in response */
    TriPiJson              *jresponse_format;      /* OpenAI response_format for P1 */
    TriPiJson              *jtext_format_raw;      /* text.format object echoed in response */
    TriPiJson              *jmetadata;             /* validated metadata object echoed in response */
    TriPiJson              *jstop;                 /* optional stop string/array */
} TriPiResponsesParsedReq;

/* Parse and strictly validate a POST /v1/responses JSON request body.
 * Explicitly rejects unsupported parameters (background, truncation != "disabled",
 * hosted tools like file_search/web_search/code_interpreter, remote image URLs,
 * input_file/input_audio, encrypted_content, duplicate keys, embedded NULs, and
 * storage/continuation parameters when store_enabled == false).
 * Returns 0 on success, -1 on error (populating *err with OpenAI-shaped 400). */
int  tripi_responses_parse_request(const char *body,
                                   size_t body_len,
                                   bool store_enabled,
                                   TriPiResponsesParsedReq *out,
                                   TriPiResponsesError *err);
void tripi_responses_parsed_req_free(TriPiResponsesParsedReq *req);

/* Compute canonical 64-hex SHA-256 config_digest binding model weights, tokenizer,
 * architecture, template, namespace, and optional server/adapter digest for P6. */
int  tripi_responses_compute_config_digest(const TriPiPromptModelCtx *model,
                                           const char *extra_digest_opt,
                                           char out_hex[TRIPI_SHA256_HEX]);

/* Lower parsed Responses request (+ optional reconstructed P6 ancestor chain) into P1
 * TriPiPromptRequest, TriPiGenParams, and P2 TriPiReqOptions (wiring text.format schema
 * constraint & top_logprobs hooks, deduplicating idempotent resent tool results, and
 * rejecting conflicting duplicate function_call_output call_ids).
 * Caller owns *out_owned_jmsgs (free with tripi_json_free), optional *out_persist_delta_opt
 * (deduplicated canonical delta input messages for P6 persistence), out_preq owned fields
 * (tripi_prompt_req_free_owned), and out_opts (tripi_req_opts_destroy). */
int  tripi_responses_build_prompt_req(const TriPiResponsesParsedReq *parsed,
                                      const TriPiResponseChain *chain_opt,
                                      const char *tenant_id,
                                      const TriPiGenParams *default_gp_opt,
                                      TriPiPromptRequest *out_preq,
                                      TriPiGenParams *out_gp,
                                      TriPiReqOptions *out_opts,
                                      TriPiJson **out_owned_jmsgs,
                                      TriPiJson **out_persist_delta_opt,
                                      TriPiResponsesError *err);

/* ============================================================================
 * Output Items & Non-Streaming Response Formatting
 * ============================================================================ */

typedef struct {
    TriPiRespOutputItemKind kind;
    char                    id[TRIPI_RESP_STORE_ID_MAX_LEN]; /* rs_/msg_/fc_<hex> */
    char                    status[24];                      /* in_progress/completed/incomplete */
    char                   *text;                            /* REASONING summary or MESSAGE text */
    size_t                  text_len;
    char                    call_id[TRIPI_RESP_STORE_ID_MAX_LEN]; /* FUNCTION_CALL: call_<hex> */
    char                   *name;                            /* FUNCTION_CALL name */
    char                   *arguments;                       /* FUNCTION_CALL JSON args string */
    size_t                  arguments_len;
} TriPiRespOutputItem;

typedef struct {
    char                    id[TRIPI_RESP_STORE_ID_MAX_LEN]; /* resp_<hex> */
    char                    model[128];
    int64_t                 created_at;
    TriPiRespStatus         status;
    char                    incomplete_reason[32];           /* e.g. "max_output_tokens" */
    char                    error_code[64];
    char                    error_message[384];

    /* Request echo fields (borrowed or copied cleanly; freed in result_free) */
    char                   *instructions;
    size_t                  instructions_len;
    char                    previous_response_id[TRIPI_RESP_STORE_ID_MAX_LEN];
    bool                    store;
    bool                    parallel_tool_calls;
    int32_t                 max_output_tokens;
    bool                    has_max_output_tokens;
    float                   temperature;
    bool                    has_temperature;
    float                   top_p;
    bool                    has_top_p;
    char                    truncation[16];
    char                    reasoning_effort[16];
    char                    reasoning_summary[16];
    TriPiJson              *jtools_raw;
    TriPiJson              *jtool_choice_raw;
    TriPiJson              *jtext_format_raw;
    TriPiJson              *jmetadata;

    TriPiRespOutputItem    *items;
    size_t                  n_items;

    bool                    has_usage;
    int32_t                 input_tokens;
    int32_t                 cached_tokens;
    int32_t                 output_tokens;
    int32_t                 reasoning_tokens;
    int32_t                 total_tokens;
} TriPiResponsesResult;

/* Build a complete TriPiResponsesResult from a P1 completion result, assigning stable
 * opaque hex IDs (`resp_`, `rs_`, `msg_`, `fc_`, `call_`) and exact reasoning_tokens. */
int  tripi_responses_build_result(const TriPiResponsesParsedReq *parsed,
                                  const TriPiPromptCompletionResult *comp,
                                  const TriPiTokenizer *tok_opt,
                                  const char *response_id,
                                  const char *model_id,
                                  int64_t created_at,
                                  TriPiResponsesResult *out);
void tripi_responses_result_free(TriPiResponsesResult *res);

/* Format a full OpenAI Responses JSON object into jb. */
int  tripi_responses_format_json(const TriPiResponsesResult *res, TriPiJsonBuf *jb);

/* Build canonical assistant output_msgs JSON array (ONLY visible message text +
 * tool_calls; NEVER hidden reasoning as user text) for P6 persistence. */
int  tripi_responses_build_canonical_output_msgs(const TriPiResponsesResult *res,
                                                 TriPiJson **out_msgs);

/* ============================================================================
 * Strictly Ordered OpenAI Responses SSE Emitter (TriPiResponsesStream)
 * ============================================================================ */

typedef void (*TriPiResponsesSseSinkFn)(const char *data, size_t len, void *user);

typedef struct TriPiResponsesStream TriPiResponsesStream;

TriPiResponsesStream *tripi_responses_stream_create(const TriPiResponsesParsedReq *req,
                                                    const char *response_id,
                                                    const char *model_id,
                                                    int64_t created_at,
                                                    TriPiResponsesSseSinkFn sink,
                                                    void *sink_user);

/* Emit initial `response.created` (seq 0) and `response.in_progress` (seq 1). */
int  tripi_responses_stream_begin(TriPiResponsesStream *st);

/* Feed an incremental P1 delta (THINKING, TEXT, TOOL_HEAD, TOOL_ARGS).
 * Handles arbitrary chunk fragmentation, transitions between items, and multiple
 * parallel function calls while emitting strictly ordered SSE events. */
int  tripi_responses_stream_on_delta(TriPiResponsesStream *st, const TriPiPromptDelta *delta);

/* Finalize open items and emit the single terminal event:
 *   - COMPLETED  -> response.completed
 *   - INCOMPLETE -> response.incomplete
 *   - FAILED     -> response.failed (error after headers; never a second HTTP status)
 *   - CANCELLED  -> response.cancelled
 * Idempotent: subsequent calls after terminal emission are no-ops returning 0. */
int  tripi_responses_stream_complete(TriPiResponsesStream *st,
                                     TriPiRespStatus terminal_status,
                                     const char *incomplete_reason,
                                     const char *err_code,
                                     const char *err_msg,
                                     int32_t input_tokens,
                                     int32_t cached_tokens,
                                     int32_t output_tokens,
                                     int32_t reasoning_tokens);

uint64_t    tripi_responses_stream_seq(const TriPiResponsesStream *st);
bool        tripi_responses_stream_is_terminal(const TriPiResponsesStream *st);
const char *tripi_responses_stream_reasoning_text(const TriPiResponsesStream *st, size_t *out_len);
const char *tripi_responses_stream_message_text(const TriPiResponsesStream *st, size_t *out_len);

/* Export canonical assistant output_msgs and final Response JSON snapshot from a
 * completed stream for P6 persistence. */
int  tripi_responses_stream_export_canonical(const TriPiResponsesStream *st,
                                             TriPiJson **out_output_msgs,
                                             char **out_response_json,
                                             size_t *out_response_len);

void tripi_responses_stream_destroy(TriPiResponsesStream *st);

/* ============================================================================
 * HTTP Server Integration (POST / GET / DELETE /v1/responses)
 * ============================================================================ */

typedef struct {
    /* Resolve target model, P1 context, 64-hex config_digest, default gen params,
     * optional prefix cache, and optional S5 model lease. Returns 0 or <0. */
    int  (*resolve_model)(void *user,
                          const char *requested_model,
                          const char *tenant_id,
                          TriPiPromptModelCtx *out_model,
                          char out_config_digest[TRIPI_SHA256_HEX],
                          TriPiGenParams *out_default_gp,
                          TriPiPromptPrefixCache **out_prefix_cache,
                          void **out_lease,
                          int *out_http_status,
                          char *err,
                          size_t err_cap);
    void (*release_model)(void *user, void *lease);

    /* Optional authenticated tenant resolver (NULL -> req->tenant_hdr or "default"). */
    int  (*resolve_tenant)(void *user,
                           TriPiHttpConn *conn,
                           const TriPiHttpReq *req,
                           char out_tenant[TRIPI_RESP_STORE_TENANT_MAX_LEN + 1u],
                           int *out_http_status,
                           char *err,
                           size_t err_cap);

    /* Protocol-neutral P1 execution backend (required for POST /v1/responses). */
    TriPiPromptExecOps exec_ops;
    void              *exec_ops_user;

    /* Optional wall-clock hook in Unix seconds (NULL -> time(NULL)). */
    int64_t (*now_sec)(void *user);

    /* Optional recall-injection hook invoked on TriPiPromptRequest BEFORE prepare
     * (P6 strictly excludes any injected recall evidence from persisted history). */
    void (*attach_recall)(void *user, const char *tenant_id, TriPiPromptRequest *preq);
} TriPiResponsesBackend;

typedef struct {
    const TriPiHttpTransport *tp;
    TriPiResponsesBackend     backend;
    void                     *backend_user;
    TriPiResponseStore       *store;           /* NULL = stateless P5 mode (store OFF) */
    uint32_t                  max_chain_depth; /* 0 -> TRIPI_RESP_STORE_DEFAULT_MAX_DEPTH */
    uint64_t                  req_seq;         /* atomic monotonic counter */
} TriPiResponsesContext;

void tripi_responses_ctx_init(TriPiResponsesContext *ctx,
                              const TriPiHttpTransport *tp,
                              const TriPiResponsesBackend *backend,
                              void *backend_user,
                              TriPiResponseStore *store_opt);
void tripi_responses_ctx_destroy(TriPiResponsesContext *ctx);

/* Register POST /v1/responses, GET /v1/responses/{id}, DELETE /v1/responses/{id}. */
int  tripi_responses_register_routes(TriPiHttpRouter *router, TriPiResponsesContext *ctx);

/* Direct H1 TriPiHttpConn route handlers. */
void tripi_responses_handle_post(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx);
void tripi_responses_handle_get(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx);
void tripi_responses_handle_delete(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_RESPONSES_H */
