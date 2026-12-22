/*
 * tripi_ollama.h - Pure-C Ollama-Compatible HTTP API (/api/...) for tripi-server.
 *
 * Exposes /api/version, /api/tags, /api/ps, /api/show, /api/generate,
 * /api/chat, /api/embed, and /api/embeddings on the same TriPiHttpRouter
 * alongside OpenAI /v1/... endpoints.
 */
#ifndef TRIPI_OLLAMA_H
#define TRIPI_OLLAMA_H

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <time.h>

#include "tripi_engine_c.h"
#include "tripi_json.h"
#include "tripi_scheduler.h"
#include "tripi_server_http.h"
#include "tripi_tools.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    char           model_name[128];
    char           arch[64];
    char           active_template[64];
    char           digest[65];
    uint64_t       size_bytes;
    uint64_t       size_vram;
    int32_t        tmax;
    int32_t        H;
    int32_t        nl;
    int32_t        NH;
    int32_t        NKV;
    int32_t        vocab;
    int64_t        load_duration_ns;
    bool           has_vision;
    bool           has_tools;
    bool           is_image_gen;
    bool           supports_embeddings;
    TriPiGenParams default_gp;
} TriPiOllamaModelInfo;

typedef struct {
    bool             is_chat;
    bool             raw;
    bool             stream;
    bool             enable_thinking;
    bool             enable_thinking_explicit;
    bool             keep_alive_present;
    int64_t          keep_alive_s;
    const char      *prompt;            /* borrowed from parsed request JSON */
    size_t           prompt_len;
    const char      *system;            /* borrowed from parsed request JSON */
    TriPiJson       *jmsgs;             /* owned normalized OpenAI-style messages array (or NULL) */
    const TriPiJson *jtools;            /* borrowed from parsed request JSON */
    TriPiJson       *jresponse_format;  /* owned translated OpenAI response_format (or NULL) */
    bool             has_images;
    TriPiGenParams   gp;
    const char      *custom_stops[16];
    int              n_custom_stops;
    char             tenant_hdr[64];
    bool             tenant_hdr_truncated;
    char             auth[320];
    char             api_key_hdr[256];
    char             request_id[TRIPI_HTTP_MAX_REQ_ID_LEN + 1u];
    bool             use_recall_explicit;
    bool             use_recall;
    /* P1 / R1 / H2 extensions (append-only, safe to zero-init) */
    const TriPiJson *jtool_choice;              /* borrowed from parsed request JSON */
    bool             parallel_tool_calls_present;
    bool             parallel_tool_calls;
    bool             recall_budget_mode_explicit;
    char             recall_budget_mode[16];
    const char      *body_tenant;               /* borrowed from parsed request JSON */
    size_t           body_tenant_len;
    /* S5 / S1 extensions (append-only, safe to zero-init) */
    const char        *requested_model;         /* borrowed from parsed request JSON "model" */
    const TriPiJson   *joptions;                /* borrowed from parsed request JSON "options" */
    TriPiSchedPriority priority;                /* optional "tripi_priority" (default NORMAL) */
    uint32_t           queue_timeout_ms;        /* optional "tripi_queue_timeout_ms" (0 = inherit) */
    /* S6 / R3 extensions (append-only, safe to zero-init) */
    int64_t            keep_alive_ms;           /* exact ms (-1 = pin, 0 = unload, >0 = idle ms) */
    const char        *conversation_id;         /* optional borrowed conversation_id (R3) */
    size_t             conversation_id_len;
    bool               archive_opt_out_explicit;
    bool               archive_opt_out;
} TriPiOllamaGenReq;

typedef struct {
    void               *handle;                 /* backend-owned opaque request handle */
    bool                parse_tools;
    bool                glimmer_mode;
    bool                starts_in_think;
    uint64_t            req_seq;
    char                recall_sources[512];
    /* P1 / H2 extensions (append-only, zero-init == AUTO / no forced tool / no Retry-After) */
    TriPiToolParserMode tool_parser_mode;
    char                forced_tool_name[256];
    int                 max_tool_calls;
    int                 retry_after_s;
    /* S5 extensions (append-only, zero-init falls back to legacy model_info) */
    char                resolved_model[128];
    char                resolved_arch[64];
    int64_t             load_duration_ns;
} TriPiOllamaSubmitOut;

typedef struct {
    void (*get_model_info)(void *user, TriPiOllamaModelInfo *out);

    /* Submit a generation request (chat or generate).
     * Returns 0 on success (populating *out), or <0 on error (setting err_status & err_msg). */
    int  (*submit)(void *user, const TriPiOllamaGenReq *req, TriPiOllamaSubmitOut *out,
                   int *err_status, char *err_msg, size_t err_cap);

    /* Streaming transport hooks (mirroring TriPiSchedReq semantics). */
    int  (*wake_fd)(void *user, void *handle);
    int  (*drain_chunks)(void *user, void *handle, TriPiSseChunkCb cb, void *cb_user);
    bool (*is_done)(void *user, void *handle);
    bool (*was_cancelled)(void *user, void *handle);
    void (*cancel)(void *user, void *handle, const char *reason);

    /* Wait for completion. For non-streaming, decodes text into *out_text (malloc'd, caller frees). */
    int  (*wait_done)(void *user, void *handle, char **out_text, size_t *out_text_len,
                      TriPiGenStats *out_stats);
    void (*release)(void *user, void *handle);

    /* Optional accounting callback when a request finishes. */
    void (*record_result)(void *user, bool ok, const TriPiGenStats *st);

    /* Optional embedding callback. NULL -> return Ollama "does not support embeddings" error. */
    int  (*embed)(void *user, const char *const *inputs, size_t n_inputs,
                  float **out_vecs, int *out_dim, int *out_prompt_tokens,
                  char *err_msg, size_t err_cap);

    /* Optional H3/H2 wire-chunk and single-observation inference completion callbacks
     * (append-only; NULL in standalone unit tests). Invoked BEFORE release(). */
    void (*on_wire_chunk)(void *user, void *handle, size_t bytes_written);
    void (*on_infer_done)(void *user, void *handle, bool ok, bool cancelled,
                          const TriPiGenStats *st);

    /* Optional S5 multi-model & S1 timeout extensions (append-only; NULL/false in legacy tests). */
    bool multi_model_mode;
    bool (*was_timed_out)(void *user, void *handle);
    int  (*format_tags)(void *user, TriPiJsonBuf *jb);
    int  (*format_ps)(void *user, TriPiJsonBuf *jb);
    int  (*format_show)(void *user, const char *req_model_opt, TriPiJsonBuf *jb,
                        int *err_status, char *err_msg, size_t err_cap);
    int  (*handle_embed)(void *user, bool legacy_single, const char *body, size_t body_len,
                         int *out_http_status, TriPiJsonBuf *out_jb);
    int  (*handle_keep_alive_ping)(void *user, const char *req_model_opt, bool is_chat,
                                   bool keep_alive_present, int64_t keep_alive_s,
                                   char *out_model, size_t out_model_cap,
                                   int64_t *out_load_ns,
                                   int *err_status, char *err_msg, size_t err_cap);

    /* Optional S6 extended keep_alive ping hook (append-only; NULL falls back to
     * handle_keep_alive_ping). Receives connection, HTTP request, and parsed TriPiOllamaGenReq
     * (including exact keep_alive_ms and auth headers) for real manager residency + policy checks. */
    int  (*handle_keep_alive_ping_ex)(void *user, TriPiHttpConn *conn,
                                      const TriPiHttpReq *http_req,
                                      const TriPiOllamaGenReq *oreq,
                                      char *out_model, size_t out_model_cap,
                                      int64_t *out_load_ns,
                                      int *err_status, char *err_msg, size_t err_cap);
} TriPiOllamaBackend;

typedef struct {
    const TriPiHttpTransport *tp;
    TriPiOllamaBackend        backend;
    void                     *backend_user;
    pthread_mutex_t           mu;
    int64_t                   keep_alive_s; /* default 300 (5m); -1 = forever; 0 = unloaded */
    time_t                    last_used_epoch;
} TriPiOllamaContext;

void tripi_ollama_ctx_init(TriPiOllamaContext *ctx, const TriPiHttpTransport *tp,
                           const TriPiOllamaBackend *backend, void *backend_user);
void tripi_ollama_ctx_destroy(TriPiOllamaContext *ctx);

/* Register all /api/... Ollama endpoints on the shared TriPiHttpRouter. */
int  tripi_ollama_register_routes(TriPiHttpRouter *router, TriPiOllamaContext *ctx);

/* ============================================================================
 * Pure Helpers (exposed for host unit testing & reuse)
 * ============================================================================ */

/* Match requested Ollama model name against served model name (handles optional ":latest" suffix). */
bool tripi_ollama_model_matches(const char *requested, const char *served);

/* Parse Ollama keep_alive JSON value (number of seconds or duration string like "5m", "1h30m", "0s", "-1").
 * Returns 0 on success, -1 on invalid format or overflow. */
int  tripi_ollama_parse_keep_alive(const TriPiJson *jval, int64_t *out_seconds);

/* Exact millisecond variant of tripi_ollama_parse_keep_alive: preserves sub-second positive
 * durations (e.g. "250ms" -> 250) instead of truncating to 0. Returns -1 on pin, 0 on unload. */
int  tripi_ollama_parse_keep_alive_ms(const TriPiJson *jval, int64_t *out_ms);

/* Format UTC ISO-8601 timestamp with microsecond precision: "YYYY-MM-DDTHH:MM:SS.uuuuuuZ". */
void tripi_ollama_format_timestamp(time_t sec, long nsec, char out[36]);
void tripi_ollama_now_timestamp(char out[36]);

/* Map Ollama "options" object onto TriPiGenParams + custom_stops. Returns 0 on success, -1 on error. */
int  tripi_ollama_apply_options(const TriPiJson *jopts, int model_tmax,
                                TriPiGenParams *gp,
                                const char *custom_stops[16], int *io_n_stops,
                                char *err, size_t err_cap);

/* Translate Ollama "format" ("json" or JSON Schema object) into OpenAI response_format TriPiJson.
 * Returns NULL when jfmt is NULL/null or on error (sets err[0] on error). */
TriPiJson *tripi_ollama_translate_format(const TriPiJson *jfmt, char *err, size_t err_cap);

/* Translate Ollama chat messages (with optional per-message "images":[b64...] and object tool_calls
 * arguments) into an OpenAI-compatible TriPiJson messages array for tripi_mm and tripi_tools. */
TriPiJson *tripi_ollama_normalize_messages(const TriPiJson *ollama_msgs,
                                           bool *out_has_images,
                                           char *err, size_t err_cap);

/* Build a normalized OpenAI-style messages array from /api/generate (system, prompt, images). */
TriPiJson *tripi_ollama_build_generate_messages(const char *system, const char *prompt,
                                                const TriPiJson *jimages,
                                                bool *out_has_images,
                                                char *err, size_t err_cap);

/* Append Ollama tool_calls JSON array (with arguments as JSON objects) to jb. */
void tripi_ollama_format_tool_calls(TriPiJsonBuf *jb,
                                    const TriPiParsedToolCall *calls, int n_calls);

/* Format a single Ollama NDJSON streaming chunk (terminated by '\n'). */
void tripi_ollama_format_stream_chunk(TriPiJsonBuf *jb, bool is_chat,
                                      const char *model, const char *created_at,
                                      const char *content, size_t content_len,
                                      const char *thinking, size_t thinking_len);

/* Format an Ollama NDJSON streaming tool-call chunk for /api/chat (terminated by '\n'). */
void tripi_ollama_format_stream_tool_chunk(TriPiJsonBuf *jb,
                                           const char *model, const char *created_at,
                                           int tool_index, const char *name,
                                           const char *args_json, size_t args_len);

/* Format the final Ollama response object (for both streaming final NDJSON line and non-streaming JSON). */
void tripi_ollama_format_done_object(TriPiJsonBuf *jb, bool is_chat, bool trailing_nl,
                                     const char *model, const char *created_at,
                                     const char *content, size_t content_len,
                                     const char *thinking, size_t thinking_len,
                                     const TriPiParsedToolCall *calls, int n_calls,
                                     const char *done_reason,
                                     int64_t total_ns, int64_t load_ns,
                                     int32_t prompt_eval_count, int64_t prompt_eval_ns,
                                     int32_t eval_count, int64_t eval_ns);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_OLLAMA_H */
