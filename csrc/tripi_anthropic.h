/*
 * tripi_anthropic.h - Pure-C Anthropic Messages API (2023-06-01) Adapter &
 *                     Token Counter over P1 Shared Prompt Preparation (P7).
 *
 * Server-only module (zero libtripi_engine.map changes; never calls abort()/exit()).
 *
 * Served endpoints:
 *   POST /v1/messages
 *   POST /v1/messages/count_tokens
 *
 * Pinned contract invariants:
 *   1. Validates `anthropic-version: 2023-06-01` header pre-dispatch; returns
 *      Anthropic-shaped `{"type":"error","error":{"type":"...","message":"..."}}`
 *      on missing, duplicate, or unsupported versions.
 *   2. Rejects unsupported `anthropic-beta` flags, `document` blocks (until D7),
 *      remote URL image sources (until D6), hosted/beta tools, and signed
 *      `thinking` signature / `redacted_thinking` blocks pre-dispatch.
 *   3. Normalizes `x-api-key` and `Authorization: Bearer` via H2 `TriPiAuth`
 *      (rejecting duplicate, malformed, or conflicting credentials).
 *   4. Uses the exact same translation and P1 `tripi_prompt_prepare()` /
 *      `tripi_prompt_count_only()` pipeline for `/v1/messages` and
 *      `/v1/messages/count_tokens`, guaranteeing exact input token parity with
 *      zero generation, archival, history mutation, or output token billing.
 *   5. Never double-counts cached tokens: `usage.input_tokens` reports uncached
 *      input tokens and `usage.cache_read_input_tokens` reports cached tokens so
 *      `input_tokens + cache_read_input_tokens == total_prompt_tokens`.
 *   6. Emits strictly ordered SSE events: `message_start`, indexed
 *      `content_block_start` -> `content_block_delta` (`text_delta` /
 *      `input_json_delta`) -> `content_block_stop`, `message_delta`,
 *      `message_stop`, plus post-header `error` events and clean cancellation.
 */
#ifndef TRIPI_ANTHROPIC_H
#define TRIPI_ANTHROPIC_H

#include <pthread.h>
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

#define TRIPI_ANTHROPIC_VERSION_PINNED   "2023-06-01"
#define TRIPI_ANTHROPIC_MAX_TOKENS_CAP   1048576
#define TRIPI_ANTHROPIC_MAX_STOPS        TRIPI_PROMPT_MAX_STOPS
#define TRIPI_ANTHROPIC_MAX_TOOLS        128u
#define TRIPI_ANTHROPIC_MAX_TOOL_REFS    256u
#define TRIPI_ANTHROPIC_MAX_ID_LEN       40u

typedef enum {
    TRIPI_ANTHROPIC_ERR_NONE = 0,
    TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
    TRIPI_ANTHROPIC_ERR_AUTHENTICATION,
    TRIPI_ANTHROPIC_ERR_PERMISSION,
    TRIPI_ANTHROPIC_ERR_NOT_FOUND,
    TRIPI_ANTHROPIC_ERR_REQUEST_TOO_LARGE,
    TRIPI_ANTHROPIC_ERR_RATE_LIMIT,
    TRIPI_ANTHROPIC_ERR_API,
    TRIPI_ANTHROPIC_ERR_OVERLOADED,
} TriPiAnthropicErrorType;

typedef struct {
    int                     http_status;
    TriPiAnthropicErrorType type;
    char                    message[256];
} TriPiAnthropicError;

typedef struct {
    const char *name;
    size_t      name_len;
    const char *value;
    size_t      value_len;
} TriPiAnthropicRawHeader;

/* Extracted & validated protocol headers (zero plaintext secret storage). */
typedef struct {
    bool                      has_version;
    bool                      dup_version;
    bool                      version_oversized;
    char                      version[64];
    bool                      has_beta;
    bool                      beta_empty;
    bool                      beta_oversized;
    char                      beta[256];
    bool                      has_request_id;
    char                      request_id[TRIPI_HTTP_MAX_REQ_ID_LEN + 1u];
    TriPiAuthExtractedHeaders auth_ext;
} TriPiAnthropicHeaders;

/* Translated & validated Anthropic Messages / CountTokens request. */
typedef struct {
    bool                 is_count_tokens;
    bool                 stream;
    char                 model[128];
    int32_t              max_tokens;
    bool                 has_max_tokens;
    bool                 has_temperature;
    bool                 has_top_p;
    bool                 has_top_k;
    TriPiGenParams       gp;
    TriPiReqOptions      req_opts;
    TriPiPromptRequest   prompt_req;
    bool                 has_images;
    char                 user_id[128];

    /* Caller-supplied stop_sequences (kept distinct from template default EOT stops) */
    char               **user_stops;
    int                  n_user_stops;

    /* Owned intermediate allocations (freed by tripi_anthropic_request_free) */
    TriPiJson           *_owned_jmsgs;
    TriPiJson           *_owned_jtools;
    TriPiJson           *_owned_jtool_choice;
    TriPiJson           *_owned_jstop;
    char                *_owned_system;
    char                *_owned_prefill;
    char                *_owned_forced_tool;
} TriPiAnthropicRequest;

/* Ordered SSE stream state machine for POST /v1/messages. */
typedef enum {
    TRIPI_ANTHROPIC_BLK_NONE     = 0,
    TRIPI_ANTHROPIC_BLK_TEXT     = 1,
    TRIPI_ANTHROPIC_BLK_TOOL_USE = 2,
} TriPiAnthropicBlockKind;

typedef struct {
    char                    msg_id[TRIPI_ANTHROPIC_MAX_ID_LEN];
    char                    model_id[128];
    uint64_t                req_seq;
    int32_t                 uncached_input_tokens;
    int32_t                 cache_read_input_tokens;
    int32_t                 output_tokens;
    bool                    started;
    bool                    finished;
    bool                    errored;
    TriPiAnthropicBlockKind active_kind;
    int                     active_index;
    int                     next_index;
    int                     n_tool_calls;
    char                    active_tool_id[TRIPI_ANTHROPIC_MAX_ID_LEN];
    char                    active_tool_name[256];
    size_t                  tool_delta_chunk_bytes; /* 0 = emit delta verbatim */
} TriPiAnthropicStream;

/* Optional header extraction hook for TriPiHttpRouter integration. */
typedef int (*TriPiAnthropicHeaderHook)(const TriPiHttpReq *req,
                                        TriPiAnthropicHeaders *out_hdrs,
                                        void *user);

/* Backend hooks bridging tripi_anthropic to tripi-server / host test harnesses. */
typedef struct {
    /* Resolve model context & default generation params for requested model name.
     * Return 0 on success, <0 on error (populating out_err, e.g. 404 not_found_error). */
    int (*resolve_model)(void *user,
                         const char *requested_model,
                         TriPiPromptModelCtx *out_model,
                         TriPiGenParams *out_default_gp,
                         TriPiAnthropicError *out_err);

    /* Optional model lease release callback paired with resolve_model(). */
    void (*release_model)(void *user, TriPiPromptModelCtx *model);

    /* P1 protocol-neutral execution backend for /v1/messages. */
    const TriPiPromptExecOps *exec_ops;
    void                     *exec_ops_user;

    /* Optional H2 authentication/authorization instance (NULL -> no auth). */
    TriPiAuth *auth;

    /* Optional monotonic request sequence generator. */
    uint64_t (*next_req_seq)(void *user);

    /* Optional observability hooks (invoked once per request). */
    void (*on_count_only)(void *user, const TriPiPromptCountResult *res);
    void (*on_complete)(void *user, bool ok, bool cancelled,
                        const TriPiPromptCompletionResult *res);

    /* Optional protocol header bridge for TriPiHttpRouter callbacks. */
    TriPiAnthropicHeaderHook header_hook;
    void                    *header_hook_user;

    /* Optional prefix token cache shared with P1. */
    TriPiPromptPrefixCache  *prefix_cache;

    /* Optional chunk size for input_json_delta fragmentation (0 = verbatim). */
    size_t                   stream_tool_json_chunk_bytes;
} TriPiAnthropicBackend;

typedef struct {
    const TriPiHttpTransport *tp;
    TriPiHttpLimits           limits;
    TriPiAnthropicBackend     backend;
    void                     *backend_user;
    uint64_t                  seq_counter; /* atomic fallback if backend.next_req_seq == NULL */
} TriPiAnthropicContext;

/* ============================================================================
 * Error Helpers, Stable IDs & Usage Accounting
 * ============================================================================ */

const char             *tripi_anthropic_error_type_str(TriPiAnthropicErrorType t);
TriPiAnthropicErrorType tripi_anthropic_error_type_for_status(int http_status);
void                    tripi_anthropic_set_error(TriPiAnthropicError *err,
                                                  int http_status,
                                                  TriPiAnthropicErrorType type,
                                                  const char *fmt, ...)
                                                  __attribute__((format(printf, 4, 5)));

void tripi_anthropic_format_msg_id(uint64_t req_seq, char out[TRIPI_ANTHROPIC_MAX_ID_LEN]);
void tripi_anthropic_format_tool_id(uint64_t req_seq, int tool_index,
                                    char out[TRIPI_ANTHROPIC_MAX_ID_LEN]);

/* Compute non-double-counted Anthropic token usage:
 *   out_cache_read    = clamp(cached_tokens, 0, prompt_tokens)
 *   out_uncached_input = prompt_tokens - out_cache_read
 * Guarantees: (*out_uncached_input) + (*out_cache_read) == prompt_tokens. */
void tripi_anthropic_compute_usage(int32_t prompt_tokens,
                                   int32_t cached_tokens,
                                   int32_t output_tokens,
                                   int32_t *out_uncached_input,
                                   int32_t *out_cache_read,
                                   int32_t *out_output);

void tripi_anthropic_format_error(TriPiJsonBuf *jb,
                                  TriPiAnthropicErrorType type,
                                  const char *message);

int  tripi_anthropic_send_error(TriPiHttpConn *conn,
                                int http_status,
                                TriPiAnthropicErrorType type,
                                const char *message,
                                int retry_after_s);

/* ============================================================================
 * Header Parsing & Validation
 * ============================================================================ */

int tripi_anthropic_parse_raw_headers(const TriPiAnthropicRawHeader *hdrs,
                                      size_t n_hdrs,
                                      TriPiAnthropicHeaders *out_hdrs,
                                      TriPiAnthropicError *out_err);

int tripi_anthropic_parse_header_block(const char *block,
                                       size_t len,
                                       TriPiAnthropicHeaders *out_hdrs,
                                       TriPiAnthropicError *out_err);

int tripi_anthropic_validate_headers(const TriPiAnthropicHeaders *hdrs,
                                     TriPiAnthropicError *out_err);

int tripi_anthropic_headers_from_http_req(const TriPiHttpReq *req,
                                          const char *anthropic_version_opt,
                                          const char *anthropic_beta_opt,
                                          TriPiAnthropicHeaders *out_hdrs,
                                          TriPiAnthropicError *out_err);

/* ============================================================================
 * Request Translation & Response Formatting
 * ============================================================================ */

int  tripi_anthropic_translate_request(const char *json_body,
                                       size_t json_len,
                                       bool is_count_tokens,
                                       const TriPiGenParams *default_gp_opt,
                                       TriPiAnthropicRequest *out_req,
                                       TriPiAnthropicError *out_err);
void tripi_anthropic_request_free(TriPiAnthropicRequest *req);

void tripi_anthropic_resolve_stop_reason(const TriPiAnthropicRequest *req,
                                         const TriPiPromptCompletionResult *comp,
                                         const char **out_stop_reason,
                                         const char **out_stop_sequence);

int  tripi_anthropic_format_message_response(TriPiJsonBuf *jb,
                                             const char *msg_id,
                                             const char *model_id,
                                             uint64_t req_seq,
                                             const TriPiAnthropicRequest *req,
                                             const TriPiPromptCompletionResult *comp);

int  tripi_anthropic_format_count_tokens_response(TriPiJsonBuf *jb,
                                                  int32_t input_tokens);

/* ============================================================================
 * Streaming SSE Emitter (Strictly Ordered Anthropic Event Sequence)
 * ============================================================================ */

void tripi_anthropic_stream_init(TriPiAnthropicStream *st,
                                 const char *msg_id,
                                 const char *model_id,
                                 uint64_t req_seq,
                                 int32_t prompt_tokens,
                                 int32_t cached_tokens);

int  tripi_anthropic_stream_start(TriPiAnthropicStream *st, TriPiJsonBuf *out);

int  tripi_anthropic_stream_text_delta(TriPiAnthropicStream *st,
                                       const char *text,
                                       size_t len,
                                       TriPiJsonBuf *out);

int  tripi_anthropic_stream_tool_start(TriPiAnthropicStream *st,
                                       const char *tool_id_opt,
                                       const char *name,
                                       TriPiJsonBuf *out);

int  tripi_anthropic_stream_tool_json_delta(TriPiAnthropicStream *st,
                                            const char *partial_json,
                                            size_t len,
                                            TriPiJsonBuf *out);

int  tripi_anthropic_stream_feed_delta(TriPiAnthropicStream *st,
                                       const TriPiPromptDelta *delta,
                                       TriPiJsonBuf *out);

int  tripi_anthropic_stream_finish(TriPiAnthropicStream *st,
                                   const char *stop_reason,
                                   const char *stop_sequence_opt,
                                   int32_t output_tokens,
                                   TriPiJsonBuf *out);

int  tripi_anthropic_stream_error(TriPiAnthropicStream *st,
                                  TriPiAnthropicErrorType type,
                                  const char *message,
                                  TriPiJsonBuf *out);

/* ============================================================================
 * Context Lifecycle, Router Registration & Socket Dispatch
 * ============================================================================ */

void tripi_anthropic_ctx_init(TriPiAnthropicContext *ctx,
                              const TriPiHttpTransport *tp,
                              const TriPiHttpLimits *limits_opt,
                              const TriPiAnthropicBackend *backend,
                              void *backend_user);
void tripi_anthropic_ctx_destroy(TriPiAnthropicContext *ctx);

/* Register POST /v1/messages and POST /v1/messages/count_tokens on TriPiHttpRouter. */
int  tripi_anthropic_register_routes(TriPiHttpRouter *router,
                                     TriPiAnthropicContext *ctx);

/* Unified request handler over an initialized TriPiHttpConn + extracted headers. */
int  tripi_anthropic_handle_request(TriPiAnthropicContext *ctx,
                                    TriPiHttpConn *conn,
                                    const TriPiAnthropicHeaders *hdrs,
                                    const char *path,
                                    const char *body,
                                    size_t body_len);

/* Full-wire HTTP/1.1 socket dispatcher preserving all protocol headers
 * (anthropic-version, anthropic-beta, x-api-key, Authorization, X-Request-ID)
 * and executing over TriPiHttpConn (ideal for loopback socketpair tests and
 * protocol-native listeners). Returns 0 on clean response, -1 on I/O error. */
int  tripi_anthropic_dispatch_fd(TriPiAnthropicContext *ctx, int fd);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_ANTHROPIC_H */
