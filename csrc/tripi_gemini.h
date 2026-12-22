/*
 * tripi_gemini.h - Pure-C Pinned Gemini v1beta REST Adapter over P1 Shared
 *                  Prompt Preparation (P8).
 *
 * Server-only module (zero libtripi_engine.map changes; never calls abort()/exit()).
 *
 * Pinned REST endpoints:
 *   POST /v1beta/models/{model}:generateContent
 *   POST /v1beta/models/{model}:streamGenerateContent   (optional ?alt=sse)
 *   POST /v1beta/models/{model}:countTokens
 *
 * Security & protocol invariants:
 *   1. Normalizes `x-goog-api-key` and `Authorization: Bearer` identically at
 *      dispatch via H2 `TriPiAuth`, rejecting duplicate/malformed/conflicting
 *      credentials without retaining plaintext secrets.
 *   2. STRICTLY REJECTS API keys in URL query strings (?key=, ?api_key=,
 *      ?access_token=, ?token=, etc.) pre-dispatch and provides URL/log
 *      redaction helpers so secrets NEVER leak into URLs, errors, or logs.
 *   3. Explicitly rejects unsupported non-default `safetySettings` blocking
 *      rules, `fileData`/remote URI media, `cachedContent`, hosted search/code
 *      tools, and audio/video parts with Gemini-shaped 400 INVALID_ARGUMENT:
 *      {"error":{"code":400,"message":"...","status":"INVALID_ARGUMENT"}}.
 *   4. Reuses P1 `tripi_prompt_prepare()` / `tripi_prompt_count_only()` so
 *      `:countTokens` returns exact `{"totalTokens": N}` matching actual
 *      `:generateContent` / `:streamGenerateContent` `promptTokenCount` with
 *      zero generation, archival, history mutation, or output billing.
 *   5. Never double-counts cached tokens in `usageMetadata`:
 *      `cachedContentTokenCount <= promptTokenCount` and
 *      `totalTokenCount == promptTokenCount + candidatesTokenCount`.
 */
#ifndef TRIPI_GEMINI_H
#define TRIPI_GEMINI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_auth.h"
#include "tripi_engine_c.h"
#include "tripi_json.h"
#include "tripi_prompt.h"
#include "tripi_req_opts.h"
#include "tripi_server_http.h"
#include "tripi_tools.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_GEMINI_MAX_OUTPUT_TOKENS_CAP  1048576
#define TRIPI_GEMINI_MAX_STOPS              TRIPI_PROMPT_MAX_STOPS
#define TRIPI_GEMINI_MAX_TOOLS              128u
#define TRIPI_GEMINI_MAX_TOOL_REFS          256u

typedef enum {
    TRIPI_GEMINI_ACTION_NONE            = 0,
    TRIPI_GEMINI_ACTION_GENERATE        = 1, /* :generateContent */
    TRIPI_GEMINI_ACTION_STREAM_GENERATE = 2, /* :streamGenerateContent */
    TRIPI_GEMINI_ACTION_COUNT_TOKENS    = 3, /* :countTokens */
} TriPiGeminiAction;

typedef enum {
    TRIPI_GEMINI_STATUS_OK = 0,
    TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
    TRIPI_GEMINI_STATUS_UNAUTHENTICATED,
    TRIPI_GEMINI_STATUS_PERMISSION_DENIED,
    TRIPI_GEMINI_STATUS_NOT_FOUND,
    TRIPI_GEMINI_STATUS_RESOURCE_EXHAUSTED,
    TRIPI_GEMINI_STATUS_DEADLINE_EXCEEDED,
    TRIPI_GEMINI_STATUS_INTERNAL,
    TRIPI_GEMINI_STATUS_UNAVAILABLE,
} TriPiGeminiStatus;

typedef struct {
    int               http_status;
    TriPiGeminiStatus status;
    char              message[256];
} TriPiGeminiError;

typedef struct {
    TriPiGeminiAction action;
    char              model[128];
} TriPiGeminiRoute;

typedef struct {
    const char *name;
    size_t      name_len;
    const char *value;
    size_t      value_len;
} TriPiGeminiRawHeader;

/* Extracted & normalized credentials + request metadata (zero plaintext secret retention). */
typedef struct {
    bool                      has_goog_api_key;
    bool                      dup_goog_api_key;
    bool                      has_request_id;
    char                      request_id[TRIPI_HTTP_MAX_REQ_ID_LEN + 1u];
    TriPiAuthExtractedHeaders auth_ext;
} TriPiGeminiHeaders;

/* Validated & translated Gemini v1beta request built over P1 TriPiPromptRequest. */
typedef struct {
    TriPiGeminiAction   action;
    char                model[128];
    bool                has_max_output_tokens;
    bool                has_temperature;
    bool                has_top_p;
    bool                has_top_k;
    bool                has_seed;
    TriPiGenParams      gp;
    TriPiReqOptions     req_opts;
    TriPiPromptRequest  prompt_req;
    bool                has_images;
    bool                has_response_schema;

    /* Owned intermediate allocations (freed by tripi_gemini_request_free) */
    TriPiJson          *_owned_jmsgs;
    TriPiJson          *_owned_jtools;
    TriPiJson          *_owned_jtool_choice;
    TriPiJson          *_owned_jstop;
    TriPiJson          *_owned_jresponse_format;
    char               *_owned_system;
    char               *_owned_forced_tool;
} TriPiGeminiRequest;

/* Ordered SSE stream emitter for :streamGenerateContent (data: <JSON>\n\n). */
typedef struct {
    char         model_version[128];
    bool         finished;
    bool         errored;
    bool         emitted_any;
    bool         has_pending_fc;
    char         pending_fc_name[256];
    TriPiJsonBuf pending_fc_args;
    int          n_function_calls;
} TriPiGeminiStream;

/* Optional header extraction hook for TriPiHttpRouter callbacks. */
typedef int (*TriPiGeminiHeaderHook)(const TriPiHttpReq *req,
                                     TriPiGeminiHeaders *out_hdrs,
                                     void *user);

/* Backend hooks bridging tripi_gemini to tripi-server / host test harnesses. */
typedef struct {
    int (*resolve_model)(void *user,
                         const char *requested_model,
                         TriPiPromptModelCtx *out_model,
                         TriPiGenParams *out_default_gp,
                         TriPiGeminiError *out_err);
    void (*release_model)(void *user, TriPiPromptModelCtx *model);

    const TriPiPromptExecOps *exec_ops;
    void                     *exec_ops_user;

    TriPiAuth *auth;

    uint64_t (*next_req_seq)(void *user);
    void (*on_count_only)(void *user, const TriPiPromptCountResult *res);
    void (*on_complete)(void *user, bool ok, bool cancelled,
                        const TriPiPromptCompletionResult *res);

    TriPiGeminiHeaderHook header_hook;
    void                 *header_hook_user;

    TriPiPromptPrefixCache *prefix_cache;
} TriPiGeminiBackend;

typedef struct {
    const TriPiHttpTransport *tp;
    TriPiHttpLimits           limits;
    TriPiGeminiBackend        backend;
    void                     *backend_user;
    uint64_t                  seq_counter;
} TriPiGeminiContext;

/* ============================================================================
 * Error Helpers, Route/Query Security, Redaction & Usage Accounting
 * ============================================================================ */

const char        *tripi_gemini_status_str(TriPiGeminiStatus st);
TriPiGeminiStatus  tripi_gemini_status_for_http(int http_status);
void               tripi_gemini_set_error(TriPiGeminiError *err,
                                          int http_status,
                                          TriPiGeminiStatus st,
                                          const char *fmt, ...)
                                          __attribute__((format(printf, 4, 5)));

void tripi_gemini_format_error(TriPiJsonBuf *jb,
                               int code,
                               TriPiGeminiStatus status,
                               const char *message);

int  tripi_gemini_send_error(TriPiHttpConn *conn,
                             int http_status,
                             TriPiGeminiStatus status,
                             const char *message,
                             int retry_after_s);

/* Parse /v1beta/models/{model}:{action} into TriPiGeminiRoute. Returns 0 on match, -1 on error. */
int  tripi_gemini_parse_path(const char *path,
                             TriPiGeminiRoute *out_route,
                             TriPiGeminiError *out_err);

/* Validate query string: STRICTLY REJECTS any API key / token query parameters
 * (?key=, ?api_key=, ?apikey=, ?access_token=, ?token=, ?x-goog-api-key=),
 * accepts ?alt=sse on :streamGenerateContent, and fails closed on truncation. */
int  tripi_gemini_validate_query(const char *query,
                                 bool query_truncated,
                                 TriPiGeminiAction action,
                                 bool *out_alt_sse,
                                 TriPiGeminiError *out_err);

/* Redact any secret-bearing query parameter values in a raw URL/target with "[REDACTED]"
 * so credentials NEVER leak into logs, diagnostics, or error strings. */
void tripi_gemini_redact_url(const char *raw_url, char *out, size_t out_cap);

/* Sanitize a Gemini route target for structured logs (strips query string entirely). */
void tripi_gemini_sanitize_log_route(const char *raw_target, char *out, size_t out_cap);

/* Compute non-double-counted Gemini usageMetadata:
 *   cached = clamp(cached_tokens, 0, prompt_tokens)
 *   total  = prompt_tokens + candidates_tokens  (cached is a subset of prompt_tokens). */
void tripi_gemini_compute_usage(int32_t prompt_tokens,
                                int32_t cached_tokens,
                                int32_t candidates_tokens,
                                int32_t *out_prompt,
                                int32_t *out_cached,
                                int32_t *out_candidates,
                                int32_t *out_total);

const char *tripi_gemini_finish_reason(const TriPiPromptCompletionResult *comp);

/* ============================================================================
 * Header Normalization (x-goog-api-key / Authorization: Bearer)
 * ============================================================================ */

int tripi_gemini_parse_raw_headers(const TriPiGeminiRawHeader *hdrs,
                                   size_t n_hdrs,
                                   TriPiGeminiHeaders *out_hdrs,
                                   TriPiGeminiError *out_err);

int tripi_gemini_parse_header_block(const char *block,
                                    size_t len,
                                    TriPiGeminiHeaders *out_hdrs,
                                    TriPiGeminiError *out_err);

int tripi_gemini_validate_headers(const TriPiGeminiHeaders *hdrs,
                                  TriPiGeminiError *out_err);

int tripi_gemini_headers_from_http_req(const TriPiHttpReq *req,
                                       const char *goog_api_key_opt,
                                       TriPiGeminiHeaders *out_hdrs,
                                       TriPiGeminiError *out_err);

/* ============================================================================
 * Request Translation & Response Formatting
 * ============================================================================ */

int  tripi_gemini_translate_request(const char *model_from_path,
                                    TriPiGeminiAction action,
                                    const char *json_body,
                                    size_t json_len,
                                    const TriPiGenParams *default_gp_opt,
                                    TriPiGeminiRequest *out_req,
                                    TriPiGeminiError *out_err);
void tripi_gemini_request_free(TriPiGeminiRequest *req);

int  tripi_gemini_format_generate_response(TriPiJsonBuf *jb,
                                           const char *model_version,
                                           const TriPiPromptCompletionResult *comp);

int  tripi_gemini_format_count_tokens_response(TriPiJsonBuf *jb,
                                               int32_t total_tokens);

/* ============================================================================
 * Streaming SSE Emitter (TriPiGeminiStream)
 * ============================================================================ */

void tripi_gemini_stream_init(TriPiGeminiStream *st, const char *model_version);
void tripi_gemini_stream_free(TriPiGeminiStream *st);

int  tripi_gemini_stream_text_delta(TriPiGeminiStream *st,
                                    const char *text,
                                    size_t len,
                                    TriPiJsonBuf *out);

int  tripi_gemini_stream_fc_start(TriPiGeminiStream *st,
                                  const char *name,
                                  TriPiJsonBuf *out);

int  tripi_gemini_stream_fc_args_delta(TriPiGeminiStream *st,
                                       const char *partial_json,
                                       size_t len);

int  tripi_gemini_stream_fc_flush(TriPiGeminiStream *st, TriPiJsonBuf *out);

int  tripi_gemini_stream_feed_delta(TriPiGeminiStream *st,
                                    const TriPiPromptDelta *delta,
                                    TriPiJsonBuf *out);

int  tripi_gemini_stream_finish(TriPiGeminiStream *st,
                                const char *finish_reason,
                                int32_t prompt_tokens,
                                int32_t cached_tokens,
                                int32_t candidates_tokens,
                                TriPiJsonBuf *out);

int  tripi_gemini_stream_error(TriPiGeminiStream *st,
                               int http_status,
                               TriPiGeminiStatus status,
                               const char *message,
                               TriPiJsonBuf *out);

/* ============================================================================
 * Context Lifecycle, Router Registration & Socket Dispatch
 * ============================================================================ */

void tripi_gemini_ctx_init(TriPiGeminiContext *ctx,
                           const TriPiHttpTransport *tp,
                           const TriPiHttpLimits *limits_opt,
                           const TriPiGeminiBackend *backend,
                           void *backend_user);
void tripi_gemini_ctx_destroy(TriPiGeminiContext *ctx);

/* Register POST /v1beta/models/ prefix route on TriPiHttpRouter. */
int  tripi_gemini_register_routes(TriPiHttpRouter *router,
                                  TriPiGeminiContext *ctx);

/* Unified request handler over an initialized TriPiHttpConn + extracted headers. */
int  tripi_gemini_handle_request(TriPiGeminiContext *ctx,
                                 TriPiHttpConn *conn,
                                 const TriPiGeminiHeaders *hdrs,
                                 const char *path,
                                 const char *query,
                                 bool query_truncated,
                                 const char *body,
                                 size_t body_len);

/* Full-wire HTTP/1.1 socket dispatcher preserving x-goog-api-key / Authorization,
 * enforcing URL key rejection pre-body, and executing over TriPiHttpConn. */
int  tripi_gemini_dispatch_fd(TriPiGeminiContext *ctx, int fd);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_GEMINI_H */
