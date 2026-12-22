/*
 * tripi_server.c - Pure-C OpenAI + Ollama-Compatible HTTP/1.1 + SSE/NDJSON Server.
 *
 * OpenAI / TriPi Endpoints:
 *   GET  /health               - Liveness & hardware/engine/scheduler status JSON
 *   GET  /v1/models            - OpenAI model listing
 *   GET  /metrics              - Runtime latency, throughput, scheduler, prefix cache & recall metrics
 *   POST /v1/chat/completions  - OpenAI chat completions (SSE streaming + non-streaming, split-prefix)
 *   POST /v1/completions       - OpenAI text completions (SSE streaming + non-streaming)
 *   POST /v1/images/generations - OpenAI text-to-image generation (Anima-Gem-2.9B, b64_json PNG)
 *   POST /v1/detect            - EcoSlop-9B AI-text classification
 *   POST /v1/recall/ingest     - Ingest document into Cortex-A520 MongrelDB v0.70.4 + L2 Repo-PLD
 *   POST /v1/recall/query      - Query Cortex-A520 MongrelDB recall store (coords + optional IDF distill)
 *   POST /v1/recall/compress   - Compress verbose tool output into Pure-C ToolOutputArchive + recall
 *   POST /v1/recall/range      - Recover exact 1-based line range & UTF-8 coordinates from archive_id
 *   POST /v1/recall/reindex    - Incrementally re-index configured (or specified) directory into recall store
 *
 * Ollama Endpoints (csrc/tripi_ollama.c):
 *   GET  /api/version          - Server version
 *   GET  /api/tags             - Local model inventory
 *   GET  /api/ps               - Loaded model & keep-alive status
 *   POST /api/show             - Model metadata, template & capabilities
 *   POST /api/generate         - Text/vision generation (NDJSON streaming + non-streaming)
 *   POST /api/chat             - Chat completions with tools & vision (NDJSON streaming + non-streaming)
 *   POST /api/embed            - Embeddings (Ollama-formatted error if unsupported)
 *   POST /api/embeddings       - Legacy embeddings (Ollama-formatted error if unsupported)
 */
#define _GNU_SOURCE

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include "tripi_affinity.h"
#include "tripi_anima.h"
#include "tripi_auth.h"
#include "tripi_embed_static.h"
#include "tripi_episodic_archive.h"
#include "tripi_ideogram4.h"
#include "tripi_detect.h"
#include "tripi_engine_c.h"
#include "tripi_gemma4.h"
#include "tripi_lora.h"
#include "tripi_metrics.h"
#include "tripi_model_manager.h"
#include "tripi_v2.h"
#include "tripi_hash.h"
#include "tripi_json.h"
#include "tripi_mkkv.h"
#include "tripi_mkkv_cache.h"
#include "tripi_mkkv_route.h"
#include "tripi_mm.h"
#include "tripi_ollama.h"
#include "tripi_pld.h"
#include "tripi_png.h"
#include "tripi_prompt.h"
#include "tripi_recall_arbiter.h"
#include "tripi_recall_plan.h"
#include "tripi_req_opts.h"
#include "tripi_scheduler.h"
#include "tripi_server_admin.h"
#include "tripi_server_http.h"
#include "tripi_server_lifecycle.h"
#include "tripi_server_models.h"
#include "tripi_time.h"
#include "tripi_tokenizer.h"
#include "tripi_tools.h"
#include "tripi_version.h"

#include <limits.h>
#include <math.h>

static TriPiHttpTransport server_http_tp(TriPiServerLifecycle *lc, size_t max_body_bytes, const char *api_key) {
    TriPiHttpTransport tp;
    tp.shutdown_flag  = NULL;
    tp.stop_efd       = -1;
    tp.max_body_bytes = max_body_bytes;
    tp.api_key        = api_key;
    tripi_lifecycle_bind_transport(lc, &tp);
    return tp;
}

static int send_http_json(TriPiHttpConn *conn, int status, const char *status_text,
                          const char *body, size_t body_len) {
    return tripi_http_conn_send_json(conn, status, status_text, body, body_len);
}

static int send_http_json_ex(TriPiHttpConn *conn, int status, const char *status_text,
                             const char *extra_headers, const char *body, size_t body_len) {
    return tripi_http_conn_send_json_ex(conn, status, status_text, extra_headers, body, body_len);
}

static int send_http_error(TriPiHttpConn *conn, int status, const char *status_text, const char *msg) {
    return tripi_http_conn_send_openai_error(conn, status, status_text, msg);
}

static int send_http_error_param(TriPiHttpConn *conn, int status, const char *status_text,
                                 const char *param, const char *msg) {
    return tripi_http_conn_send_openai_error_param(conn, status, status_text, param, msg);
}

static const char *server_http_status_text(int status) {
    switch (status) {
        case 200: return "OK";
        case 202: return "Accepted";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 408: return "Request Timeout";
        case 409: return "Conflict";
        case 413: return "Payload Too Large";
        case 422: return "Unprocessable Entity";
        case 429: return "Too Many Requests";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 503: return "Service Unavailable";
        case 507: return "Insufficient Storage";
        default:  return "Error";
    }
}

static int send_http_error_ex(TriPiHttpConn *conn, int status, const char *status_text,
                              int retry_after_s, const char *param, const char *msg) {
    const char *st_txt = (status_text && status_text[0]) ? status_text : server_http_status_text(status);
    const char *m = (msg && msg[0]) ? msg : st_txt;
    if (retry_after_s <= 0) {
        if (param && param[0]) return send_http_error_param(conn, status, st_txt, param, m);
        return send_http_error(conn, status, st_txt, m);
    }
    char extra[64];
    snprintf(extra, sizeof(extra), "Retry-After: %d\r\n", retry_after_s);
    const char *etype = (status == 429) ? "rate_limit_error"
                      : (status == 408) ? "timeout_error"
                      : (status >= 500) ? "server_error" : "invalid_request_error";
    const char *ecode = (status == 429) ? "rate_limit_exceeded"
                      : (status == 408) ? "queue_timeout"
                      : (status == 404) ? "model_not_found" : NULL;
    TriPiJsonBuf ejb;
    tripi_jb_init(&ejb, strlen(m) + 128u);
    tripi_format_error(&ejb, etype, ecode, param, m);
    int rc = send_http_json_ex(conn, status, st_txt, extra, ejb.buf, ejb.len);
    tripi_jb_free(&ejb);
    return rc;
}

/* ============================================================================
 * Server Shared State (Global Services + S5 Model-Scoped Runtime Manager)
 * ============================================================================ */
typedef struct {
    TriPiEngineConfig       legacy_eng_cfg;
    TriPiGenParams          legacy_gp;
    TriPiSchedulerConfig    legacy_scfg;
    TriPiAnimaGenConfig     anima_cfg;
    TriPiIdeogram4GenConfig i4_cfg;
    char                    image_backend[32];
    char                    legacy_detect_heads[1024];
    char                    legacy_detect_meta[1024];
    char                    legacy_lora_paths[TRIPI_MAX_LORAS][1024];
    int                     use_vpu;
    char                    vpu_dev[256];
    int                     vis_size;
    float                   vis_gfrac;
    int                     vis_gmode;
    bool                    is_legacy_single;
} ServerFactoryCfg;

typedef struct {
    /* S5 Model-scoped runtime manager (owns ALL engines, schedulers, tokenizers,
     * prefix caches, MKKV caches, mm/detect/image/embed_static states!) */
    TriPiServerModels      *models;
    ServerFactoryCfg        factory_cfg;
    uint32_t                model_drain_timeout_ms;

    /* Global server-level services (NEVER hold pointers into unloaded models!) */
    TriPiRecallStore       *recall;
    TriPiToolArchive       *archive;
    char                    api_key[256];
    int                     recall_top_k;
    bool                    recall_auto;
    double                  recall_min_score;
    bool                    recall_min_score_explicit;
    char                    recall_index_dir[1024];
    bool                    default_include_stats;
    size_t                  max_body_bytes;
    double                  start_time;

    /* H2 Auth/CORS/Quotas, H3 Metrics/OTLP, P1 ToolParser, R1 Recall Arbiter,
     * R3 Episodic Archive, R6 MKKV Auto-Route, S6 Admin Context */
    TriPiAuth               auth;
    bool                    auth_initialized;
    bool                    cors_configured;
    TriPiMetrics           *metrics;
    TriPiOtelExporter      *otel;
    TriPiRecallArbiter     *arbiter;
    TriPiRecallArbiterMode  recall_arbiter_mode;
    TriPiToolParserMode     tool_parser;
    TriPiEpisodicArchive   *episodic;
    TriPiEpisodicConfig     episodic_cfg;
    TriPiMkkvRouter        *mkkv_router;
    TriPiMkkvRouteMode      mkkv_route_mode;

    TriPiHttpRouter         router;
    TriPiOllamaContext      ollama_ctx;
    TriPiServerAdminContext admin_ctx;
    TriPiServerLifecycle    lifecycle;

    pthread_mutex_t         stat_mu;
    uint64_t                req_total;
    uint64_t                req_ok;
    uint64_t                req_err;
    uint64_t                prompt_toks_total;
    uint64_t                gen_toks_total;
    uint64_t                recall_ingests;
    uint64_t                recall_auto_injects;
    uint64_t                recall_auto_skips;
    uint64_t                recall_queries;
    uint64_t                recall_compresses;
    double                  sum_pp_tps;
    double                  sum_dec_tps;
    uint64_t                infer_runs;
    uint64_t                req_seq;
} ServerState;

/* HTTP request type now lives in csrc/tripi_server_http.h (TriPiHttpReq) */
typedef TriPiHttpReq HttpReq;

/* ============================================================================
 * Per-Request Auth Principal, Shared Quota Lease & Single-Observation Metrics
 * ============================================================================ */

typedef struct {
    ServerState        *srv;
    TriPiHttpConn      *conn;
    TriPiAuthPrincipal  principal;
    TriPiAuthQuotaLease quota_lease;
    TriPiMetricsGuard   mguard;
    bool                has_principal;
} ServerReqCtx;

static _Thread_local ServerReqCtx *g_tls_req_ctx = NULL;
static _Thread_local bool          g_tls_req_observed_by_rctx = false;

static ServerReqCtx *server_current_req_ctx(const TriPiHttpConn *conn) {
    if (g_tls_req_ctx && (!conn || g_tls_req_ctx->conn == conn)) {
        return g_tls_req_ctx;
    }
    return NULL;
}

static TriPiMetricsApi server_api_for_path(const char *path) {
    if (!path || !path[0]) return TRIPI_METRICS_API_UNKNOWN;
    if (strncmp(path, "/api/", 5) == 0) return TRIPI_METRICS_API_OLLAMA;
    if (strncmp(path, "/v1/admin/", 10) == 0) return TRIPI_METRICS_API_ADMIN;
    if (strncmp(path, "/v1/", 4) == 0) return TRIPI_METRICS_API_OPENAI;
    if (strcmp(path, "/health") == 0 || strcmp(path, "/ready") == 0 ||
        strcmp(path, "/metrics") == 0 || strcmp(path, "/metrics/prometheus") == 0) {
        return TRIPI_METRICS_API_SYSTEM;
    }
    return TRIPI_METRICS_API_UNKNOWN;
}

static TriPiMetricsTransportOutcome server_transport_outcome_for_status(int status) {
    if (status >= 200 && status < 400) return TRIPI_METRICS_TRANSPORT_OK;
    if (status >= 400 && status < 500) return TRIPI_METRICS_TRANSPORT_CLIENT_ERROR;
    if (status >= 500)                 return TRIPI_METRICS_TRANSPORT_SERVER_ERROR;
    return TRIPI_METRICS_TRANSPORT_CLIENT_DISCONNECT;
}

static TriPiMetricsTransportOutcome server_transport_outcome_from_close(
    int status, bool write_error, TriPiHttpCloseReason cr
) {
    if (cr == TRIPI_HTTP_CLOSE_IDLE_TIMEOUT || cr == TRIPI_HTTP_CLOSE_HEADER_TIMEOUT ||
        cr == TRIPI_HTTP_CLOSE_BODY_TIMEOUT || cr == TRIPI_HTTP_CLOSE_WRITE_TIMEOUT) {
        return TRIPI_METRICS_TRANSPORT_TIMEOUT;
    }
    if (cr == TRIPI_HTTP_CLOSE_PROTOCOL_ERROR) {
        return TRIPI_METRICS_TRANSPORT_PROTOCOL_ERROR;
    }
    if (cr == TRIPI_HTTP_CLOSE_EOF_IDLE || cr == TRIPI_HTTP_CLOSE_EOF_INCOMPLETE ||
        cr == TRIPI_HTTP_CLOSE_CANCELLED) {
        return TRIPI_METRICS_TRANSPORT_CLIENT_DISCONNECT;
    }
    if (write_error || cr == TRIPI_HTTP_CLOSE_WRITE_ERROR) {
        return TRIPI_METRICS_TRANSPORT_WRITE_ERROR;
    }
    return server_transport_outcome_for_status(status);
}

static void server_req_ctx_cleanup_cb(void *ctx) {
    ServerReqCtx *rctx = (ServerReqCtx *)ctx;
    if (!rctx) return;

    if (tripi_auth_quota_lease_is_active(&rctx->quota_lease)) {
        (void)tripi_auth_quota_release(&rctx->quota_lease);
    }

    int st = rctx->conn ? rctx->conn->final_status : rctx->mguard.default_status;
    TriPiMetricsTransportOutcome to = rctx->conn
        ? server_transport_outcome_from_close(st, rctx->conn->write_error, rctx->conn->close_reason)
        : rctx->mguard.default_transport_outcome;
    (void)tripi_metrics_guard_finish(&rctx->mguard, st, to);
    g_tls_req_observed_by_rctx = true;

    if (g_tls_req_ctx == rctx) {
        g_tls_req_ctx = NULL;
    }
    memset(&rctx->principal, 0, sizeof(rctx->principal));
    free(rctx);
}

static void server_http_authz_cb(TriPiHttpConn *conn,
                                 const TriPiHttpReq *req,
                                 const TriPiHttpRoute *matched_route,
                                 TriPiHttpAuthzDecision *decision,
                                 void *ctx) {
    ServerState *srv = (ServerState *)ctx;
    if (!srv || !conn || !req || !decision) return;

    ServerReqCtx *rctx = (ServerReqCtx *)calloc(1u, sizeof(ServerReqCtx));
    if (!rctx) {
        memset(decision, 0, sizeof(*decision));
        decision->action      = TRIPI_HTTP_AUTHZ_DENY;
        decision->status      = 500;
        decision->status_text = "Internal Server Error";
        decision->message     = "out of memory";
        return;
    }
    rctx->srv  = srv;
    rctx->conn = conn;
    tripi_auth_quota_lease_init(&rctx->quota_lease);

    if (tripi_http_conn_add_cleanup(conn, server_req_ctx_cleanup_cb, rctx) != 0) {
        free(rctx);
        memset(decision, 0, sizeof(*decision));
        decision->action      = TRIPI_HTTP_AUTHZ_DENY;
        decision->status      = 500;
        decision->status_text = "Internal Server Error";
        decision->message     = "cleanup registration failed";
        return;
    }

    const char *route_lbl = conn->sanitized_route[0] ? conn->sanitized_route : req->path;
    tripi_metrics_guard_begin(&rctx->mguard, srv->metrics, route_lbl,
                              server_api_for_path(req->path), req->request_id);
    tripi_metrics_guard_on_headers_done(&rctx->mguard);

    g_tls_req_ctx              = rctx;
    g_tls_req_observed_by_rctx = false;

    (void)tripi_auth_authorize_http(&srv->auth, req, matched_route, &rctx->principal, decision);
    rctx->has_principal = true;

    if (decision->action == TRIPI_HTTP_AUTHZ_ALLOW &&
        (srv->cors_configured || tripi_auth_mode(&srv->auth) == TRIPI_AUTH_MODE_SCOPED) &&
        req->origin[0] != '\0') {
        char allow_origin[TRIPI_AUTH_CORS_ITEM_MAX_LEN + 1u];
        bool vary = false, creds = false;
        if (!tripi_auth_eval_cors_origin(&srv->auth, req->origin,
                                         allow_origin, sizeof(allow_origin), &vary, &creds)) {
            decision->action      = TRIPI_HTTP_AUTHZ_DENY;
            decision->status      = 403;
            decision->status_text = "Forbidden";
            decision->message     = "CORS origin not allowed";
        }
    }

    if (decision->action != TRIPI_HTTP_AUTHZ_ALLOW) {
        int st = (decision->status >= 400 && decision->status <= 599) ? decision->status : 403;
        tripi_metrics_guard_set_default_outcome(&rctx->mguard, st,
                                                server_transport_outcome_for_status(st));
    }
}

static void server_http_log_cb(const TriPiHttpLogEntry *entry, void *ctx) {
    ServerState *srv = (ServerState *)ctx;
    if (!entry) return;

    char line[512];
    if (tripi_http_format_log_line(entry, line, sizeof(line)) > 0) {
        fprintf(stderr, "%s\n", line);
    }

    /* Observe Phase-1 framing errors and OPTIONS preflights that never reached server_http_authz_cb
     * while strictly preventing double-observation for requests already finished by ServerReqCtx. */
    bool already = g_tls_req_observed_by_rctx;
    g_tls_req_observed_by_rctx = false;
    if (!already && srv && srv->metrics) {
        uint64_t end_ns = tripi_metrics_now_mono_ns();
        uint64_t dur_ns = (isfinite(entry->duration_ms) && entry->duration_ms > 0.0)
                        ? (uint64_t)(entry->duration_ms * 1e6) : 0u;
        uint64_t start_ns = (end_ns >= dur_ns) ? (end_ns - dur_ns) : 0u;
        TriPiMetricsGuard g;
        tripi_metrics_guard_begin_at_ns(&g, srv->metrics,
                                        entry->route ? entry->route : "",
                                        server_api_for_path(entry->route),
                                        entry->request_id ? entry->request_id : "",
                                        start_ns, tripi_metrics_now_unix_ns());
        TriPiMetricsTransportOutcome to = server_transport_outcome_from_close(
            entry->status, entry->write_error, entry->close_reason);
        (void)tripi_metrics_guard_finish_at_ns(&g, entry->status, to, end_ns);
    }
}

static void server_fill_prompt_model_ctx(const TriPiModelRuntime *rt, TriPiPromptModelCtx *out) {
    tripi_server_models_fill_prompt_ctx(rt, out);
    if (rt && rt->eng && out) {
        out->gguf = tripi_engine_gguf(rt->eng);
    }
}

static TriPiMetricsInferOutcome server_infer_outcome_from_stats(bool ok, bool cancelled,
                                                                bool timed_out,
                                                                const TriPiGenStats *st) {
    if (timed_out) return TRIPI_METRICS_INFER_TIMEOUT;
    if (cancelled) return TRIPI_METRICS_INFER_CANCELLED;
    if (!ok)       return TRIPI_METRICS_INFER_ERROR;
    if (st && strcmp(st->finish_reason, "length") == 0) return TRIPI_METRICS_INFER_LENGTH;
    return TRIPI_METRICS_INFER_OK;
}

static void server_record_infer_complete_sync(TriPiMetricsGuard *g,
                                              uint64_t t_enq_ns,
                                              bool ok, bool cancelled, bool timed_out,
                                              int cached_tokens,
                                              const TriPiGenStats *st) {
    if (!g) return;
    uint64_t t_done = tripi_metrics_now_mono_ns();
    if (st && ok && !g->timing.has_first_token) {
        double pf_s  = (isfinite(st->prefill_s) && st->prefill_s > 0.0) ? st->prefill_s : 0.0;
        double dec_s = (isfinite(st->decode_s)  && st->decode_s  > 0.0) ? st->decode_s  : 0.0;
        uint64_t pf_ns   = (uint64_t)(pf_s  * 1e9);
        uint64_t dec_ns  = (uint64_t)(dec_s * 1e9);
        uint64_t exec_ns = pf_ns + dec_ns;
        uint64_t wall_ns = (t_done > t_enq_ns) ? (t_done - t_enq_ns) : 0u;
        uint64_t q_ns    = (wall_ns > exec_ns) ? (wall_ns - exec_ns) : 0u;
        uint64_t t_admit = t_enq_ns + q_ns;
        if (t_admit > t_done) t_admit = t_done;
        uint64_t t_ft = t_admit + pf_ns;
        if (t_ft > t_done) t_ft = t_done;
        tripi_metrics_guard_on_admit_at_ns(g, t_admit);
        tripi_metrics_guard_on_prefill_start_at_ns(g, t_admit);
        if (st->generated_tokens > 0) {
            tripi_metrics_guard_on_first_token_at_ns(g, t_ft);
        }
    }

    TriPiMetricsInferResult ir;
    memset(&ir, 0, sizeof(ir));
    ir.outcome = server_infer_outcome_from_stats(ok, cancelled, timed_out, st);
    if (st) {
        ir.prompt_tokens    = st->prompt_tokens > 0 ? (uint64_t)st->prompt_tokens : 0u;
        ir.generated_tokens = st->generated_tokens > 0 ? (uint64_t)st->generated_tokens : 0u;
        ir.cached_tokens    = cached_tokens > 0 ? (uint64_t)cached_tokens : 0u;
        ir.spec_drafted_tokens = st->drafted > 0 ? (uint64_t)st->drafted : 0u;
        ir.spec_accepted_tokens = st->accepted > 0 ? (uint64_t)st->accepted : 0u;
        ir.pp_tps           = st->pp_tps;
        ir.dec_tps          = st->decode_tps;
        ir.count_in_tps_avg = ok;
    }
    (void)tripi_metrics_guard_on_infer_complete_at_ns(g, &ir, t_done);
}

/* ============================================================================
 * Non-Blocking Backpressured SSE Stream Pump (delegates to tripi_server_pump_sse)
 * ============================================================================ */
static int sse_src_wake_fd(void *h) {
    return tripi_sched_req_wake_fd((const TriPiSchedReq *)h);
}
static int sse_src_drain_chunks(void *h, TriPiSseChunkCb cb, void *cb_user) {
    return tripi_sched_req_drain_chunks((TriPiSchedReq *)h, cb, cb_user);
}
static bool sse_src_is_done(void *h) {
    return tripi_sched_req_is_done((const TriPiSchedReq *)h);
}
static bool sse_src_was_cancelled(void *h) {
    return tripi_sched_req_was_cancelled((const TriPiSchedReq *)h);
}
static void sse_src_cancel(void *h, const char *reason) {
    tripi_sched_req_cancel((TriPiSchedReq *)h, reason);
}
static int sse_src_wait_done(void *h, TriPiGenStats *out_stats) {
    return tripi_sched_req_wait_done((TriPiSchedReq *)h, NULL, NULL, out_stats);
}
static bool sse_src_was_prefix_hit(void *h) {
    return tripi_sched_req_was_prefix_hit((const TriPiSchedReq *)h);
}
static int sse_src_cached_tokens(void *h) {
    return tripi_sched_req_cached_tokens((const TriPiSchedReq *)h);
}
static bool sse_src_was_mkkv_injected(void *h) {
    return tripi_sched_req_was_mkkv_injected((const TriPiSchedReq *)h);
}
static int sse_src_mkkv_tokens(void *h) {
    return tripi_sched_req_mkkv_tokens((const TriPiSchedReq *)h);
}
static double sse_src_mkkv_dequant_ms(void *h) {
    return tripi_sched_req_mkkv_dequant_ms((const TriPiSchedReq *)h);
}
static double sse_src_mkkv_inject_ms(void *h) {
    return tripi_sched_req_mkkv_inject_ms((const TriPiSchedReq *)h);
}

static const TriPiJson *rf_extract_schema(const TriPiJson *jrf, int *out_mode) {
    if (out_mode) *out_mode = 0;
    if (!jrf || jrf->type != TRIPI_JSON_OBJECT) return NULL;
    const char *rft = tripi_json_get_str(jrf, "type", NULL);
    if (!rft) return NULL;
    if (strcmp(rft, "json_object") == 0) {
        if (out_mode) *out_mode = 1;
        return NULL;
    }
    if (strcmp(rft, "json_schema") == 0) {
        if (out_mode) *out_mode = 2;
        const TriPiJson *js = tripi_json_get(jrf, "json_schema");
        if (js && js->type == TRIPI_JSON_OBJECT) {
            const TriPiJson *inner = tripi_json_get(js, "schema");
            if (inner && inner->type == TRIPI_JSON_OBJECT) return inner;
            if (tripi_json_get(js, "type") || tripi_json_get(js, "properties")) return js;
        }
    }
    return NULL;
}

static bool rf_validate_content(const char *content, size_t len, int rf_mode, const TriPiJson *rf_schema) {
    if (rf_mode == 0 || !content || len == 0) return true;
    TriPiJson *parsed = tripi_json_parse(content, len);
    if (!parsed) return false;
    bool ok = true;
    if (rf_mode == 2 && rf_schema) {
        ok = (tripi_schema_validate(parsed, rf_schema, NULL, 0) == 0);
    }
    tripi_json_free(parsed);
    return ok;
}

static void server_validate_strict_tools(TriPiToolParseResult *tpres, const TriPiJson *jtools) {
    if (!tpres || tpres->n_calls <= 0 || !jtools || jtools->type != TRIPI_JSON_ARRAY) return;
    int w = 0;
    for (int i = 0; i < tpres->n_calls; i++) {
        const char *cname = tpres->calls[i].name ? tpres->calls[i].name : "";
        const char *cargs = tpres->calls[i].arguments ? tpres->calls[i].arguments : "";
        const TriPiJson *strict_params = NULL;
        bool is_strict = false;
        for (size_t t = 0; t < jtools->v.arr.len; t++) {
            const TriPiJson *tool = jtools->v.arr.items[t];
            if (!tool || tool->type != TRIPI_JSON_OBJECT) continue;
            const TriPiJson *fn = tripi_json_get(tool, "function");
            if (!fn || fn->type != TRIPI_JSON_OBJECT) fn = tool;
            const char *tname = tripi_json_get_str(fn, "name", NULL);
            if (tname && strcmp(tname, cname) == 0) {
                is_strict = tripi_json_get_bool(fn, "strict", false);
                if (is_strict) strict_params = tripi_json_get(fn, "parameters");
                break;
            }
        }
        bool keep = true;
        if (is_strict) {
            TriPiJson *parsed = tripi_json_parse(cargs, strlen(cargs));
            if (!parsed) {
                keep = false;
            } else if (strict_params && strict_params->type == TRIPI_JSON_OBJECT) {
                if (tripi_schema_validate(parsed, strict_params, NULL, 0) != 0) keep = false;
            }
            tripi_json_free(parsed);
        }
        if (keep) {
            if (w != i) tpres->calls[w] = tpres->calls[i];
            w++;
        } else {
            TriPiJsonBuf eb;
            tripi_jb_init(&eb, (tpres->content ? strlen(tpres->content) : 0u) + strlen(cargs) + 64u);
            if (eb.buf) {
                if (tpres->content && tpres->content[0]) {
                    tripi_jb_puts(&eb, tpres->content);
                    tripi_jb_putc(&eb, '\n');
                }
                tripi_jb_puts(&eb, "<schema_error name=\"");
                tripi_jb_puts(&eb, cname);
                tripi_jb_puts(&eb, "\">");
                tripi_jb_puts(&eb, cargs);
                tripi_jb_puts(&eb, "</schema_error>");
                free(tpres->content);
                tpres->content = eb.buf;
            }
            free(tpres->calls[i].id);
            free(tpres->calls[i].name);
            free(tpres->calls[i].arguments);
        }
    }
    tpres->n_calls = w;
}

typedef struct {
    bool                       attempted;
    bool                       injected;
    double                     top_score;
    double                     query_ms;
    char                       sources_csv[512];
    TriPiRecallArbiterDecision decision;
} ServerRecallInjectResult;

static void jb_append_recall_stats(TriPiJsonBuf *jb, const ServerRecallInjectResult *rres) {
    if (!jb || !rres || !rres->attempted) return;
    const TriPiRecallArbiterDecision *d = &rres->decision;
    tripi_jb_printf(jb, ",\"recall\":{\"injected\":%s,\"top_score\":%.3f,\"query_ms\":%.3f,\"sources\":[",
                    rres->injected ? "true" : "false", rres->top_score, rres->query_ms);
    if (rres->sources_csv[0]) {
        const char *p = rres->sources_csv;
        int idx = 0;
        while (*p) {
            const char *c = strchr(p, ',');
            size_t len = c ? (size_t)(c - p) : strlen(p);
            if (len > 0u) {
                if (idx++ > 0) tripi_jb_putc(jb, ',');
                tripi_jb_str(jb, p, len);
            }
            if (!c) break;
            p = c + 1;
        }
    }
    tripi_jb_puts(jb, "],\"arbiter_mode\":");
    tripi_jb_cstr(jb, tripi_recall_arbiter_mode_name(d->mode));
    tripi_jb_puts(jb, ",\"reason\":");
    tripi_jb_cstr(jb, tripi_recall_arbiter_reason_str(d->reason));
    tripi_jb_puts(jb, ",\"budget_tier\":");
    tripi_jb_cstr(jb, tripi_recall_budget_tier_name(d->chosen_tier));
    tripi_jb_printf(jb,
        ",\"visible_overlap\":%.4f,\"score_margin\":%.3f,\"injected_tokens\":%d"
        ",\"search_executed\":%s,\"false_skip_tracked\":%s}",
        d->visible_overlap, d->score_margin, d->actual_injected_tokens,
        d->search_executed ? "true" : "false",
        d->false_skip_tracked ? "true" : "false");
}

typedef struct {
    TriPiJsonBuf            *tx;
    const char              *hdr;
    size_t                   hdr_len;
    const char              *pfx;
    size_t                   pfx_len;
    const char              *sfx;
    size_t                   sfx_len;
    bool                     is_chat;
    TriPiPromptStreamParser *pparser;
    TriPiJsonBuf            *rf_content;
    TriPiMetricsGuard       *mguard;
} ServerSseAppendCtx;

static void server_sse_emit_delta_cb(const TriPiPromptDelta *d, void *user) {
    ServerSseAppendCtx *c = (ServerSseAppendCtx *)user;
    if (d->kind == TRIPI_PROMPT_DELTA_TEXT) {
        if (c->rf_content && d->data && d->len > 0u) {
            tripi_jb_raw(c->rf_content, d->data, d->len);
        }
        tripi_jb_raw(c->tx, c->pfx, c->pfx_len);
        tripi_jb_str(c->tx, d->data, d->len);
        tripi_jb_raw(c->tx, c->sfx, c->sfx_len);
    } else if (d->kind == TRIPI_PROMPT_DELTA_THINKING) {
        tripi_jb_raw(c->tx, c->hdr, c->hdr_len);
        tripi_jb_puts(c->tx, ",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":");
        tripi_jb_str(c->tx, d->data, d->len);
        tripi_jb_puts(c->tx, "},\"finish_reason\":null}]}\n\n");
    } else if (d->kind == TRIPI_PROMPT_DELTA_TOOL_HEAD) {
        tripi_jb_raw(c->tx, c->hdr, c->hdr_len);
        tripi_jb_printf(c->tx, ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":%d,\"id\":",
                        d->tool_index);
        tripi_jb_cstr(c->tx, d->id ? d->id : "");
        tripi_jb_puts(c->tx, ",\"type\":\"function\",\"function\":{\"name\":");
        tripi_jb_cstr(c->tx, d->name ? d->name : "");
        tripi_jb_puts(c->tx, ",\"arguments\":\"\"}}]},\"finish_reason\":null}]}\n\n");
    } else if (d->kind == TRIPI_PROMPT_DELTA_TOOL_ARGS) {
        tripi_jb_raw(c->tx, c->hdr, c->hdr_len);
        tripi_jb_printf(c->tx, ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":%d,\"function\":{\"arguments\":",
                        d->tool_index);
        tripi_jb_str(c->tx, d->data ? d->data : "", d->len);
        tripi_jb_puts(c->tx, "}}]},\"finish_reason\":null}]}\n\n");
    }
}

static void server_sse_append_chunk_cb(int32_t tok_id, const char *piece, size_t plen, void *user) {
    (void)tok_id;
    ServerSseAppendCtx *c = (ServerSseAppendCtx *)user;
    if (c->mguard) {
        tripi_metrics_guard_on_committed_tokens(c->mguard, 1u);
    }
    if (c->is_chat && c->pparser) {
        tripi_prompt_stream_feed(c->pparser, piece, plen);
        return;
    }
    tripi_jb_raw(c->tx, c->pfx, c->pfx_len);
    tripi_jb_str(c->tx, piece, plen);
    tripi_jb_raw(c->tx, c->sfx, c->sfx_len);
}

static int pump_sse_nonblocking(TriPiHttpConn *conn, TriPiSchedReq *sreq, const char *req_id,
                                const char *model_name, long created, bool is_chat,
                                bool include_stats, bool include_usage,
                                const TriPiPromptPrepared *prep,
                                const TriPiJson *jresponse_format,
                                uint64_t req_seq,
                                const TriPiMmPrepared *mprep,
                                const ServerRecallInjectResult *rres,
                                TriPiMetricsGuard *mguard,
                                TriPiGenStats *out_stats,
                                bool *out_disconnected) {
    if (out_disconnected) *out_disconnected = false;
    if (!conn || !sreq || !prep) return -1;

    TriPiGenStats local_stats;
    memset(&local_stats, 0, sizeof(local_stats));
    TriPiGenStats *st_out = out_stats ? out_stats : &local_stats;

    (void)tripi_http_conn_set_nonblock(conn, true);

    char extra_hdr[600];
    extra_hdr[0] = '\0';
    if (rres && rres->injected && rres->sources_csv[0]) {
        snprintf(extra_hdr, sizeof(extra_hdr), "X-TriPi-Recall-Sources: %s\r\n", rres->sources_csv);
    }
    char hdr_buf[2048];
    size_t hdr_len = 0u;
    if (tripi_http_conn_begin_stream(conn, 200, "OK", "text/event-stream",
                                     extra_hdr[0] ? extra_hdr : NULL,
                                     hdr_buf, sizeof(hdr_buf), &hdr_len) != TRIPI_HTTP_SEND_OK) {
        tripi_sched_req_cancel(sreq, "stream_header_error");
        (void)tripi_sched_req_wait_done(sreq, NULL, NULL, st_out);
        return -1;
    }

    TriPiJsonBuf env_hdr;
    tripi_jb_init(&env_hdr, 256u);
    tripi_jb_puts(&env_hdr, "data: {\"id\":");
    tripi_jb_cstr(&env_hdr, req_id ? req_id : "chatcmpl-0");
    tripi_jb_printf(&env_hdr, ",\"object\":\"%s\",\"created\":%ld,\"model\":",
                    is_chat ? "chat.completion.chunk" : "text_completion", created);
    tripi_jb_cstr(&env_hdr, model_name ? model_name : "tripi");

    TriPiJsonBuf env_pfx;
    tripi_jb_init(&env_pfx, env_hdr.len + 64u);
    tripi_jb_raw(&env_pfx, env_hdr.buf, env_hdr.len);
    tripi_jb_puts(&env_pfx, is_chat
                  ? ",\"choices\":[{\"index\":0,\"delta\":{\"content\":"
                  : ",\"choices\":[{\"index\":0,\"text\":");
    const char *env_sfx = is_chat ? "},\"finish_reason\":null}]}\n\n"
                                  : ",\"finish_reason\":null}]}\n\n";
    const size_t env_sfx_len = strlen(env_sfx);

    TriPiJsonBuf tx;
    tripi_jb_init(&tx, 4096u);
    size_t tx_sent = 0u;

    tripi_jb_raw(&tx, hdr_buf, hdr_len);
    if (is_chat) {
        tripi_jb_raw(&tx, env_hdr.buf, env_hdr.len);
        tripi_jb_puts(&tx, ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n");
    }

    TriPiPromptStreamParser pparser;
    int rf_mode = 0;
    const TriPiJson *rf_schema = is_chat ? rf_extract_schema(jresponse_format, &rf_mode) : NULL;
    TriPiJsonBuf rf_content;
    memset(&rf_content, 0, sizeof(rf_content));
    if (is_chat && rf_mode != 0) tripi_jb_init(&rf_content, 256u);

    ServerSseAppendCtx sctx = {
        .tx         = &tx,
        .hdr        = env_hdr.buf,
        .hdr_len    = env_hdr.len,
        .pfx        = env_pfx.buf,
        .pfx_len    = env_pfx.len,
        .sfx        = env_sfx,
        .sfx_len    = env_sfx_len,
        .is_chat    = is_chat,
        .pparser    = NULL,
        .rf_content = (is_chat && rf_mode != 0) ? &rf_content : NULL,
        .mguard     = mguard,
    };
    if (is_chat) {
        tripi_prompt_stream_init(&pparser, prep, req_seq, server_sse_emit_delta_cb, &sctx);
        sctx.pparser = &pparser;
    }

    int wake_fd = sse_src_wake_fd(sreq);
    bool stream_done = false;
    bool stream_err  = false;
    bool sent_final  = false;
    bool sock_err    = false;
    double write_stall_since = 0.0;
    double write_timeout_s = (conn->limits.write_timeout_ms > 0)
                           ? ((double)conn->limits.write_timeout_ms * 1e-3) : 15.0;

    while (!sock_err && !tripi_http_is_shutting_down(&conn->tp)) {
        while (tx.buf && tx_sent < tx.len) {
            size_t wrote = 0u;
            int wrc = tripi_http_conn_write_nonblock(conn, tx.buf + tx_sent, tx.len - tx_sent, &wrote);
            if (wrc > 0) {
                tx_sent += wrote;
                write_stall_since = 0.0;
                if (mguard) tripi_metrics_guard_on_wire_chunk(mguard, wrote);
            } else if (wrc == 0) {
                if (write_stall_since == 0.0) write_stall_since = tripi_mono_sec();
                else if (tripi_mono_sec() - write_stall_since >= write_timeout_s) {
                    conn->write_error  = true;
                    conn->close_reason = TRIPI_HTTP_CLOSE_WRITE_TIMEOUT;
                    sock_err = true;
                }
                break;
            } else {
                sock_err = true;
                break;
            }
        }
        if (sock_err) break;
        if (tx_sent >= tx.len) {
            tx.len  = 0u;
            tx_sent = 0u;
            write_stall_since = 0.0;
            if (sent_final) break;
        }

        if (tx.len == 0u && !stream_done) {
            int n_drained = sse_src_drain_chunks(sreq, server_sse_append_chunk_cb, &sctx);
            if (n_drained > 0) {
                continue;
            } else if (n_drained < 0) {
                stream_done = true;
                int wrc = sse_src_wait_done(sreq, st_out);
                if (tripi_sched_req_was_timed_out(sreq)) {
                    tripi_jb_puts(&tx,
                        "event: error\n"
                        "data: {\"error\":{\"message\":\"request timed out in queue\","
                        "\"type\":\"timeout_error\",\"code\":\"queue_timeout\"}}\n\n"
                        "data: [DONE]\n\n");
                    stream_err = true;
                    sent_final = true;
                    continue;
                }
                if (sse_src_was_cancelled(sreq)) {
                    conn->close_reason = TRIPI_HTTP_CLOSE_CANCELLED;
                    sock_err = true;
                    break;
                }
                if (wrc != 0) {
                    tripi_jb_puts(&tx,
                        "event: error\n"
                        "data: {\"error\":{\"message\":\"inference generation failed\","
                        "\"type\":\"server_error\",\"code\":null}}\n\n"
                        "data: [DONE]\n\n");
                    stream_err = true;
                    sent_final = true;
                    continue;
                }
                if (is_chat) {
                    tripi_prompt_stream_finish(&pparser);
                    const char *raw_reason = st_out->finish_reason[0] ? st_out->finish_reason : "stop";
                    const char *fin_reason = (pparser.emitted_tool_calls > 0 && strcmp(raw_reason, "length") != 0)
                                           ? "tool_calls" : raw_reason;
                    if (rf_mode != 0 && strcmp(raw_reason, "length") != 0 &&
                        rf_content.buf && rf_content.len > 0u &&
                        !rf_validate_content(rf_content.buf, rf_content.len, rf_mode, rf_schema)) {
                        fin_reason = "content_filter";
                    }
                    tripi_jb_raw(&tx, env_hdr.buf, env_hdr.len);
                    tripi_jb_puts(&tx, ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":");
                    tripi_jb_cstr(&tx, fin_reason);
                    tripi_jb_puts(&tx, "}]");
                    if (include_usage) {
                        tripi_jb_puts(&tx, ",\"usage\":null");
                    }
                    bool pfx_hit  = sse_src_was_prefix_hit(sreq);
                    int  cached   = sse_src_cached_tokens(sreq);
                    bool mkkv_inj = sse_src_was_mkkv_injected(sreq);
                    if (include_stats) {
                        tripi_jb_printf(&tx,
                            ",\"tripi_stats\":{\"pp_tps\":%.2f,\"decode_tps\":%.2f,\"ttft_ms\":%.2f"
                            ",\"toks_per_pass\":%.3f,\"prefix_hit\":%s",
                            st_out->pp_tps, st_out->decode_tps, st_out->ttft_ms,
                            st_out->toks_per_pass, pfx_hit ? "true" : "false");
                        if (mprep && mprep->has_media) {
                            tripi_jb_printf(&tx, ",\"media_digest\":\"%s\",\"n_vis_tokens\":%d",
                                            mprep->media_digest, mprep->n_vis_tokens);
                        }
                        if (mkkv_inj) {
                            tripi_jb_printf(&tx,
                                ",\"mongrel_kv_injected\":true,\"mkkv_tokens\":%d"
                                ",\"mkkv_dequant_ms\":%.2f,\"mkkv_inject_ms\":%.2f",
                                sse_src_mkkv_tokens(sreq),
                                sse_src_mkkv_dequant_ms(sreq),
                                sse_src_mkkv_inject_ms(sreq));
                        }
                        if (st_out->pld_l2_accepted > 0) {
                            tripi_jb_printf(&tx, ",\"pld_l2_accepted\":%d", st_out->pld_l2_accepted);
                        }
                        jb_append_recall_stats(&tx, rres);
                        tripi_jb_putc(&tx, '}');
                    }
                    if (mkkv_inj) {
                        tripi_jb_puts(&tx, ",\"mongrel_kv_injected\":true");
                    }
                    if (include_usage) {
                        tripi_jb_puts(&tx, "}\n\ndata: {\"id\":");
                        tripi_jb_cstr(&tx, req_id ? req_id : "chatcmpl-0");
                        tripi_jb_printf(&tx, ",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":",
                                        created);
                        tripi_jb_cstr(&tx, model_name ? model_name : "tripi");
                        tripi_jb_puts(&tx, ",\"choices\":[],");
                        tripi_format_usage(&tx, st_out->prompt_tokens, st_out->generated_tokens, cached);
                        tripi_jb_puts(&tx, "}\n\ndata: [DONE]\n\n");
                    } else {
                        tripi_jb_puts(&tx, "}\n\ndata: [DONE]\n\n");
                    }
                } else {
                    tripi_jb_raw(&tx, env_hdr.buf, env_hdr.len);
                    tripi_jb_puts(&tx, ",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":");
                    tripi_jb_cstr(&tx, st_out->finish_reason[0] ? st_out->finish_reason : "stop");
                    tripi_jb_puts(&tx, "}]}\n\ndata: [DONE]\n\n");
                }
                sent_final = true;
                continue;
            }
        }

        struct pollfd pfds[3];
        int nfds = 0;
        int sock_i = nfds;
        bool has_pending = (tx_sent < tx.len);
        pfds[nfds].fd      = conn->fd;
        pfds[nfds].events  = (has_pending ? POLLOUT : 0) | POLLRDHUP | POLLERR | POLLHUP;
        pfds[nfds].revents = 0;
        nfds++;

        int wake_i = -1;
        if (!has_pending && wake_fd >= 0) {
            wake_i = nfds;
            pfds[nfds].fd      = wake_fd;
            pfds[nfds].events  = POLLIN;
            pfds[nfds].revents = 0;
            nfds++;
        }
        int stop_i = -1;
        if (conn->tp.stop_efd >= 0) {
            stop_i = nfds;
            pfds[nfds].fd      = conn->tp.stop_efd;
            pfds[nfds].events  = POLLIN;
            pfds[nfds].revents = 0;
            nfds++;
        }

        int pr = poll(pfds, (nfds_t)nfds, 100);
        if (pr < 0) {
            if (errno == EINTR) continue;
            conn->write_error  = true;
            conn->close_reason = TRIPI_HTTP_CLOSE_WRITE_ERROR;
            sock_err = true;
            break;
        }
        if (stop_i >= 0 && (pfds[stop_i].revents & POLLIN)) {
            conn->close_reason = TRIPI_HTTP_CLOSE_SHUTDOWN;
            break;
        }
        if (pfds[sock_i].revents & (POLLERR | POLLHUP | POLLRDHUP | POLLNVAL)) {
            conn->write_error = true;
            if (conn->close_reason == TRIPI_HTTP_CLOSE_NONE) {
                conn->close_reason = TRIPI_HTTP_CLOSE_WRITE_ERROR;
            }
            sock_err = true;
            break;
        }
        if (wake_i >= 0 && (pfds[wake_i].revents & POLLIN)) {
            uint64_t tmp = 0u;
            ssize_t rr = read(wake_fd, &tmp, sizeof(tmp));
            (void)rr;
        }
        if (sse_src_was_cancelled(sreq) && !tripi_sched_req_was_timed_out(sreq) && sse_src_is_done(sreq)) {
            conn->close_reason = TRIPI_HTTP_CLOSE_CANCELLED;
            sock_err = true;
            break;
        }
    }

    if (is_chat) tripi_prompt_stream_free(&pparser);
    tripi_jb_free(&rf_content);
    tripi_jb_free(&tx);
    tripi_jb_free(&env_pfx);
    tripi_jb_free(&env_hdr);

    if (sock_err || tripi_http_is_shutting_down(&conn->tp)) {
        if (tripi_http_is_shutting_down(&conn->tp) && conn->close_reason == TRIPI_HTTP_CLOSE_NONE) {
            conn->close_reason = TRIPI_HTTP_CLOSE_SHUTDOWN;
        }
        sse_src_cancel(sreq, tripi_http_is_shutting_down(&conn->tp)
                       ? "shutdown" : "client_disconnect");
        if (out_disconnected) {
            *out_disconnected = true;
            if (sse_src_is_done(sreq)) {
                (void)sse_src_wait_done(sreq, st_out);
            }
        } else {
            (void)sse_src_wait_done(sreq, st_out);
        }
        return -1;
    }
    return stream_err ? -1 : 0;
}

/* Split optional <think>...</think> block into reasoning_content and final content */
static void split_thinking(const char *text, size_t len,
                           const char **out_reason, size_t *out_rlen,
                           const char **out_ans, size_t *out_alen) {
    *out_reason = NULL; *out_rlen = 0;
    *out_ans = text; *out_alen = len;
    if (!text || len < 15) return;
    const char *t0 = strstr(text, "<think>");
    if (!t0) return;
    const char *t1 = strstr(t0 + 7, "</think>");
    if (!t1) return;
    const char *rs = t0 + 7;
    while (rs < t1 && (*rs == '\n' || *rs == '\r')) rs++;
    const char *re = t1;
    while (re > rs && (re[-1] == '\n' || re[-1] == '\r')) re--;
    *out_reason = rs;
    *out_rlen   = (size_t)(re - rs);

    const char *as = t1 + 8;
    const char *ae = text + len;
    while (as < ae && (*as == '\n' || *as == '\r')) as++;
    *out_ans  = as;
    *out_alen = (size_t)(ae - as);
}

/* ============================================================================
 * Endpoint Handlers
 * ============================================================================ */
static bool json_str_clean(const TriPiJson *node, const char **out_s, size_t *out_len) {
    if (!node) {
        if (out_s) *out_s = "";
        if (out_len) *out_len = 0;
        return true;
    }
    if (node->type != TRIPI_JSON_STRING || !node->v.str.s) return false;
    if (node->v.str.len > 0 && memchr(node->v.str.s, '\0', node->v.str.len) != NULL) {
        return false;
    }
    if (out_s) *out_s = node->v.str.s;
    if (out_len) *out_len = node->v.str.len;
    return true;
}

static int server_resolve_tenant_http(ServerState *srv,
                                      const TriPiHttpConn *conn,
                                      const TriPiHttpReq *req,
                                      const char *tenant_js,
                                      size_t tenant_js_len,
                                      char *out,
                                      size_t out_cap,
                                      int *out_http_status,
                                      char *err_buf,
                                      size_t err_cap) {
    ServerReqCtx *rctx = server_current_req_ctx(conn);
    const TriPiAuthPrincipal *princ = (rctx && rctx->has_principal) ? &rctx->principal : NULL;
    return tripi_auth_resolve_tenant(&srv->auth, princ, req,
                                     tenant_js, tenant_js_len,
                                     out, out_cap,
                                     out_http_status, err_buf, err_cap);
}

static int server_resolve_tenant_ollama(ServerState *srv,
                                        const TriPiOllamaGenReq *oreq,
                                        char *out,
                                        size_t out_cap,
                                        int *out_http_status,
                                        char *err_buf,
                                        size_t err_cap) {
    ServerReqCtx *rctx = server_current_req_ctx(NULL);
    const TriPiAuthPrincipal *princ = (rctx && rctx->has_principal) ? &rctx->principal : NULL;
    char legacy_bearer_hex[TRIPI_SHA256_HEX];
    legacy_bearer_hex[0] = '\0';
    if (tripi_auth_mode(&srv->auth) == TRIPI_AUTH_MODE_NONE) {
        char canon_auth[320];
        const char *eff_auth = (oreq->auth[0]) ? oreq->auth : NULL;
        if (!eff_auth && oreq->api_key_hdr[0]) {
            int al = snprintf(canon_auth, sizeof(canon_auth), "Bearer %s", oreq->api_key_hdr);
            if (al > 0 && (size_t)al < sizeof(canon_auth)) eff_auth = canon_auth;
        }
        if (eff_auth && eff_auth[0]) {
            tripi_sha256_bytes_hex(eff_auth, strlen(eff_auth), legacy_bearer_hex);
        }
    }
    return tripi_auth_resolve_tenant_parts(
        &srv->auth, princ,
        oreq->tenant_hdr, strlen(oreq->tenant_hdr), oreq->tenant_hdr_truncated,
        oreq->body_tenant, oreq->body_tenant_len,
        legacy_bearer_hex[0] ? legacy_bearer_hex : NULL,
        out, out_cap, out_http_status, err_buf, err_cap);
}

static void mkkv_cache_release_cb(void *ctx, void *ref) {
    tripi_mkkv_cache_release((TriPiMkkvCache *)ctx, (TriPiMkkvCacheEntry *)ref);
}

static void handle_health(ServerState *srv, TriPiHttpConn *conn) {
    double rss = 0, hwm = 0;
    tripi_proc_mem_mib(&rss, &hwm);
    TriPiLifecycleStats lst;
    tripi_lifecycle_get_stats(&srv->lifecycle, &lst);
    TriPiServerHealthSummary hs;
    tripi_server_models_health_summary(srv->models, &hs);

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 1024);
    tripi_jb_puts(&jb, "{\"status\":\"ok\",\"lifecycle_state\":");
    tripi_jb_cstr(&jb, tripi_lifecycle_state_str(lst.state));
    tripi_jb_printf(&jb, ",\"ready\":%s,\"engine\":\"tripi-pure-c\",\"version\":\"" TRIPI_VERSION "\",\"model\":",
                    lst.ready ? "true" : "false");
    tripi_jb_cstr(&jb, hs.has_primary ? hs.primary_model_id : "");
    tripi_jb_puts(&jb, ",\"arch\":");
    tripi_jb_cstr(&jb, hs.primary_info.arch);
    tripi_jb_printf(&jb,
        ",\"tmax\":%d,\"global_kv_window\":%d,\"global_kv_sinks\":%d,\"global_kv_ring\":%d"
        ",\"effective_context_window\":%d,\"has_fused_topk\":%s,\"supports_assistant_prefill\":true"
        ",\"supports_mongrel_kv_v2\":%s"
        ",\"supports_mongrel_kv_page_cache\":%s"
        ",\"supports_mkkv_binary_put\":%s"
        ",\"supports_mkkv_kv_min_pos\":%s"
        ",\"supports_mkkv_partial_inject\":%s"
        ",\"supports_mkkv_nonzero_offset\":%s"
        ",\"supports_literal_hints\":%s"
        ",\"vocab\":%d,\"has_npu\":%s,\"has_gpu_head\":%s"
        ",\"has_mtp\":%s,\"has_loopres\":%s,\"effective_nl\":%d,\"has_recall\":%s,\"recall_auto\":%s,\"recall_min_score\":%.2f"
        ",\"recall_arbiter\":\"%s\",\"tool_parser\":\"%s\",\"multimodal_ready\":%s,\"vision_gpu_active\":%s"
        ",\"vpu_enabled\":%s,\"image_gen_ready\":%s,\"can_batch\":%s,\"effective_batch_cap\":%d"
        ",\"kv_mib\":%.2f,\"rss_mib\":%.2f,\"uptime_s\":%.1f"
        ",\"catalog_mode\":\"%s\",\"models_configured\":%zu,\"models_loaded\":%u"
        ",\"models_loading\":%u,\"models_faulted\":%u,\"active_leases\":%u"
        ",\"ram_budget_bytes\":%llu,\"ram_reserved_bytes\":%llu,\"device_reservations\":%u"
        ",\"admin_enabled\":%s,\"episodic_archive\":%s,\"mkkv_auto_route\":\"%s\""
        ",\"resolved_config\":%s}",
        hs.primary_info.tmax,
        hs.primary_info.global_kv_window,
        hs.primary_info.global_kv_sinks,
        hs.primary_info.global_kv_ring,
        hs.primary_info.effective_context_window > 0 ? hs.primary_info.effective_context_window : hs.primary_info.tmax,
        hs.primary_info.has_fused_topk ? "true" : "false",
        (hs.primary_info.family == TRIPI_FAMILY_GEMMA4 && hs.primary_info.global_kv_ring > 0) ? "true" : "false",
        hs.primary_supports_mkkv ? "true" : "false",
        hs.primary_supports_mkkv ? "true" : "false",
        hs.primary_supports_mkkv_kv_min_pos ? "true" : "false",
        hs.primary_supports_mkkv_kv_min_pos ? "true" : "false",
        hs.primary_supports_mkkv_kv_min_pos ? "true" : "false",
        (hs.primary_info.family == TRIPI_FAMILY_GEMMA4 && (hs.primary_info.has_drafter || hs.primary_info.has_fused_topk)) ? "true" : "false",
        hs.primary_info.vocab,
        hs.primary_info.has_npu ? "true" : "false",
        hs.primary_info.has_gpu_head ? "true" : "false",
        hs.primary_info.has_mtp ? "true" : "false",
        hs.primary_info.has_loopres ? "true" : "false",
        hs.primary_info.has_loopres ? hs.primary_info.loopres_effective_nl : hs.primary_info.nl,
        srv->recall ? "true" : "false",
        (srv->recall && srv->recall_auto) ? "true" : "false",
        srv->recall_min_score_explicit ? srv->recall_min_score : (srv->recall_auto ? TRIPI_RECALL_DEFAULT_MIN_SCORE : 0.0),
        tripi_recall_arbiter_mode_name(srv->recall_arbiter_mode),
        tripi_tool_parser_mode_name(srv->tool_parser),
        hs.primary_has_mm ? "true" : "false",
        (hs.primary_has_mm && hs.primary_mm_info.gpu_active) ? "true" : "false",
        (hs.primary_has_mm && hs.primary_mm_info.vpu_enabled) ? "true" : "false",
        hs.primary_is_image_gen ? "true" : "false",
        hs.primary_info.can_batch ? "true" : "false",
        hs.primary_effective_batch_cap,
        (double)hs.primary_info.kv_bytes / (1024.0 * 1024.0),
        rss, tripi_mono_sec() - srv->start_time,
        hs.is_legacy_single ? "legacy" : "catalog",
        hs.models_configured,
        (unsigned)hs.models_loaded,
        (unsigned)hs.models_loading,
        (unsigned)hs.models_faulted,
        (unsigned)hs.total_active_leases,
        (unsigned long long)hs.ram_budget_bytes,
        (unsigned long long)hs.ram_reserved_bytes,
        (unsigned)hs.device_reservations,
        tripi_auth_admin_enabled(&srv->auth) ? "true" : "false",
        srv->episodic ? "true" : "false",
        tripi_mkkv_route_mode_name(srv->mkkv_route_mode),
        hs.primary_resolved_cfg_json);
    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void handle_models(ServerState *srv, TriPiHttpConn *conn) {
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 1024);
    if (tripi_server_models_format_openai_list(srv->models, &jb) == 0) {
        (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    } else {
        (void)send_http_error(conn, 500, "Internal Server Error", "failed to format model list");
    }
    tripi_jb_free(&jb);
}

static void server_sync_metrics_gauges(ServerState *srv,
                                       TriPiLifecycleStats *out_lst,
                                       TriPiRecallArbiterStats *out_arb) {
    double rss = 0.0, hwm = 0.0;
    tripi_proc_mem_mib(&rss, &hwm);

    uint64_t rchunks = srv->recall ? tripi_recall_store_chunk_count(srv->recall) : 0u;
    int      edim    = srv->recall ? tripi_recall_store_embed_dim(srv->recall) : 0;

    TriPiLifecycleStats lst;
    tripi_lifecycle_get_stats(&srv->lifecycle, &lst);

    TriPiRecallArbiterStats arb;
    tripi_recall_arbiter_snapshot(srv->arbiter, &arb);

    if (srv->metrics) {
        TriPiMetricsRuntimeGauges g;
        memset(&g, 0, sizeof(g));
        g.rss_mib          = rss;
        g.hwm_mib          = hwm;
        g.recall_chunks    = rchunks;
        g.recall_embed_dim = edim;
        g.recall_auto      = (srv->recall != NULL && srv->recall_auto);
        g.server_state     = (TriPiMetricsServerState)lst.state;
        tripi_server_models_sync_metrics(srv->models, srv->metrics, &lst, &g);
    }

    if (out_lst) *out_lst = lst;
    if (out_arb) *out_arb = arb;
}

static void handle_metrics(ServerState *srv, TriPiHttpConn *conn) {
    TriPiLifecycleStats lst;
    TriPiRecallArbiterStats arb;
    server_sync_metrics_gauges(srv, &lst, &arb);

    TriPiMetricsSnapshot snap;
    tripi_metrics_snapshot(srv->metrics, &snap);

    TriPiServerHealthSummary hs;
    tripi_server_models_health_summary(srv->models, &hs);

    size_t req_len = tripi_metrics_format_json(&snap, hs.primary_resolved_cfg_json, NULL, 0u);
    char *base_json = (char *)malloc(req_len + 1u);
    if (!base_json) {
        (void)send_http_error(conn, 500, "Internal Server Error", "out of memory formatting metrics");
        return;
    }
    (void)tripi_metrics_format_json(&snap, hs.primary_resolved_cfg_json, base_json, req_len + 1u);

    char *mod_ext = NULL;
    size_t mod_ext_len = 0u;
    {
        size_t est = tripi_server_models_format_metrics_json_ext(srv->models, NULL, 0u);
        size_t cap = est + 1024u;
        for (int attempt = 0; attempt < 4; attempt++) {
            char *tmp = (char *)realloc(mod_ext, cap);
            if (!tmp) { free(mod_ext); mod_ext = NULL; mod_ext_len = 0u; break; }
            mod_ext = tmp;
            size_t actual = tripi_server_models_format_metrics_json_ext(srv->models, mod_ext, cap);
            if (actual < cap) {
                mod_ext_len = actual;
                break;
            }
            cap = actual + 1024u;
        }
    }

    /* Preserve H4 lifecycle fields + additive R1 arbiter + S5 per-model bounded summary */
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, req_len + mod_ext_len + 512u);
    if (req_len > 1u && base_json[req_len - 1u] == '}') {
        tripi_jb_raw(&jb, base_json, req_len - 1u);
        tripi_jb_printf(&jb,
            ",\"lifecycle_state\":\"%s\",\"ready\":%s"
            ",\"in_flight_requests\":%d,\"active_connections\":%d,\"shutdown_grace_ms\":%u,\"rejected_draining\":%llu"
            ",\"recall_arbiter_mode\":\"%s\",\"recall_arbiter_decisions\":%llu"
            ",\"recall_arbiter_pre_skips\":%llu,\"recall_arbiter_post_skips\":%llu"
            ",\"recall_arbiter_overlap_skips\":%llu,\"recall_arbiter_false_skips\":%llu"
            ",\"recall_arbiter_tier_counts\":{\"skip\":%llu,\"compact\":%llu,\"medium\":%llu,\"full\":%llu}",
            tripi_lifecycle_state_str(lst.state), lst.ready ? "true" : "false",
            lst.in_flight_requests, lst.active_conns, (unsigned)lst.shutdown_grace_ms,
            (unsigned long long)lst.total_rejected_drain,
            tripi_recall_arbiter_mode_name(arb.mode),
            (unsigned long long)arb.decisions_total,
            (unsigned long long)arb.pre_skips_total,
            (unsigned long long)arb.post_skips_total,
            (unsigned long long)arb.overlap_skips_total,
            (unsigned long long)arb.false_skips_total,
            (unsigned long long)arb.by_tier[TRIPI_RECALL_TIER_SKIP],
            (unsigned long long)arb.by_tier[TRIPI_RECALL_TIER_COMPACT],
            (unsigned long long)arb.by_tier[TRIPI_RECALL_TIER_MEDIUM],
            (unsigned long long)arb.by_tier[TRIPI_RECALL_TIER_FULL]);
        if (mod_ext && mod_ext_len > 0u) {
            tripi_jb_raw(&jb, mod_ext, mod_ext_len);
        }
        tripi_jb_putc(&jb, '}');
    } else {
        tripi_jb_raw(&jb, base_json, req_len);
    }
    free(mod_ext);
    free(base_json);
    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void handle_metrics_prometheus(ServerState *srv, TriPiHttpConn *conn) {
    TriPiRecallArbiterStats arb;
    server_sync_metrics_gauges(srv, NULL, &arb);

    TriPiMetricsSnapshot snap;
    tripi_metrics_snapshot(srv->metrics, &snap);

    size_t prom_len = tripi_metrics_format_prometheus(&snap, NULL, 0u);
    size_t arb_len  = tripi_recall_arbiter_format_prometheus(&arb, NULL, 0u);
    TriPiMkkvRouteStats mrsnap;
    memset(&mrsnap, 0, sizeof(mrsnap));
    size_t mr_len = 0u;
    if (srv->mkkv_router) {
        tripi_mkkv_router_snapshot(srv->mkkv_router, &mrsnap);
        mr_len = tripi_mkkv_route_format_prometheus(&mrsnap, NULL, 0u);
    }
    char *ext_buf = NULL;
    size_t ext_len = 0u;
    {
        size_t est = tripi_server_models_format_metrics_prom_ext(srv->models, NULL, 0u);
        size_t cap = est + 1024u;
        for (int attempt = 0; attempt < 4; attempt++) {
            char *tmp = (char *)realloc(ext_buf, cap);
            if (!tmp) { free(ext_buf); ext_buf = NULL; ext_len = 0u; break; }
            ext_buf = tmp;
            size_t actual = tripi_server_models_format_metrics_prom_ext(srv->models, ext_buf, cap);
            if (actual < cap) {
                ext_len = actual;
                break;
            }
            cap = actual + 1024u;
        }
    }
    char *buf = (char *)malloc(prom_len + arb_len + mr_len + ext_len + 2u);
    if (!buf) {
        free(ext_buf);
        (void)send_http_error(conn, 500, "Internal Server Error", "out of memory formatting prometheus metrics");
        return;
    }
    (void)tripi_metrics_format_prometheus(&snap, buf, prom_len + 1u);
    (void)tripi_recall_arbiter_format_prometheus(&arb, buf + prom_len, arb_len + 1u);
    if (srv->mkkv_router && mr_len > 0u) {
        (void)tripi_mkkv_route_format_prometheus(&mrsnap, buf + prom_len + arb_len, mr_len + 1u);
    }
    if (ext_buf && ext_len > 0u) {
        memcpy(buf + prom_len + arb_len + mr_len, ext_buf, ext_len);
    }
    size_t total_len = prom_len + arb_len + mr_len + ext_len;
    buf[total_len] = '\0';
    free(ext_buf);
    (void)tripi_http_conn_send_text(conn, 200, "OK", TRIPI_METRICS_PROMETHEUS_CONTENT_TYPE,
                                    buf, total_len);
    free(buf);
}

/* Optional model lease helper for global recall operations (never leaves dangling pointers). */
static int server_acquire_optional_recall_lease(ServerState *srv, const char *req_model,
                                                TriPiModelLease *out_lease,
                                                int *out_http, char *err_buf, size_t err_cap) {
    memset(out_lease, 0, sizeof(*out_lease));
    if (out_http) *out_http = 200;
    if (req_model && req_model[0]) {
        TriPiServerModelsStatus st = tripi_server_models_resolve_and_acquire(
            srv->models, req_model, TRIPI_SRV_OP_RECALL, false,
            out_lease, out_http, err_buf, err_cap);
        return (st == TRIPI_SRV_MODELS_OK) ? 0 : -1;
    }
    /* When omitted: use sole compatible model if already loaded (never force lazy load on recall) */
    size_t idx = 0u;
    int ign_http = 200;
    if (tripi_server_models_resolve_index(srv->models, NULL, TRIPI_SRV_OP_RECALL, false,
                                          &idx, &ign_http, NULL, 0u) == TRIPI_SRV_MODELS_OK) {
        TriPiModelSnapshot snap;
        if (tripi_model_manager_snapshot_by_index(tripi_server_models_manager(srv->models), idx, &snap) == TRIPI_MM_OK &&
            snap.state == TRIPI_MODEL_STATE_READY) {
            (void)tripi_model_manager_acquire_index(tripi_server_models_manager(srv->models),
                                                    idx, 0u, out_lease, NULL, 0u);
        }
    }
    return 0;
}

static bool server_require_recall_allowed(ServerState *srv, TriPiHttpConn *conn) {
    int st = 200;
    char err[256] = {0};
    if (!tripi_auth_recall_allowed(&srv->auth, &st, err, sizeof(err))) {
        (void)send_http_error(conn, st, (st == 403) ? "Forbidden" : "Internal Server Error",
                              err[0] ? err : "recall disabled in scoped mode");
        return false;
    }
    return true;
}

static void handle_recall_ingest(ServerState *srv, TriPiHttpConn *conn, const HttpReq *req) {
    if (!server_require_recall_allowed(srv, conn)) return;
    if (!srv->recall) {
        (void)send_http_error(conn, 503, "Service Unavailable", "recall store not enabled (pass --recall-dir)");
        return;
    }
    TriPiJson *j = tripi_json_parse(req->body, req->body_len);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "invalid JSON body");
        return;
    }
    const TriPiJson *jt = tripi_json_get(j, "text");
    if (!jt || jt->type != TRIPI_JSON_STRING || jt->v.str.len == 0) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "missing non-empty 'text' field");
        return;
    }
    const char *req_model = tripi_json_get_str(j, "model", NULL);
    const char *doc_id    = tripi_json_get_str(j, "doc_id", "doc");
    int chunk_chars       = (int)tripi_json_get_i64(j, "chunk_chars", 1200);
    int overlap_chars     = (int)tripi_json_get_i64(j, "overlap_chars", 200);

    TriPiModelLease mlease;
    int mhttp = 200;
    char merr[256] = {0};
    if (server_acquire_optional_recall_lease(srv, req_model, &mlease, &mhttp, merr, sizeof(merr)) != 0) {
        tripi_json_free(j);
        (void)send_http_error_ex(conn, mhttp, NULL, (mhttp == 503) ? 1 : 0, "model",
                                 merr[0] ? merr : "model resolution failed");
        return;
    }
    TriPiModelRuntime *rt = tripi_server_models_lease_runtime(&mlease);

    double t0 = tripi_mono_sec();
    int n_chunks = tripi_recall_store_ingest(
        srv->recall, doc_id, jt->v.str.s, jt->v.str.len,
        rt ? rt->tok : NULL,
        (rt && rt->eng) ? tripi_engine_pld(rt->eng) : NULL,
        chunk_chars, overlap_chars);
    double dt_ms = (tripi_mono_sec() - t0) * 1e3;
    if (mlease.active) (void)tripi_server_models_release_lease(srv->models, &mlease);
    tripi_json_free(j);

    if (n_chunks < 0) {
        (void)send_http_error(conn, 500, "Internal Server Error", "recall ingest failed");
        return;
    }
    (void)tripi_recall_store_sync(srv->recall);
    pthread_mutex_lock(&srv->stat_mu);
    srv->recall_ingests++;
    pthread_mutex_unlock(&srv->stat_mu);
    tripi_metrics_inc_recall_ingest(srv->metrics, 1u);

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256);
    tripi_jb_printf(&jb, "{\"status\":\"ok\",\"chunks_ingested\":%d,\"total_chunks\":%llu,\"ingest_ms\":%.2f}",
                    n_chunks, (unsigned long long)tripi_recall_store_chunk_count(srv->recall), dt_ms);
    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void handle_recall_query(ServerState *srv, TriPiHttpConn *conn, const HttpReq *req) {
    if (!server_require_recall_allowed(srv, conn)) return;
    if (!srv->recall) {
        (void)send_http_error(conn, 503, "Service Unavailable", "recall store not enabled (pass --recall-dir)");
        return;
    }
    TriPiJson *j = tripi_json_parse(req->body, req->body_len);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "invalid JSON body");
        return;
    }
    const TriPiJson *jq = tripi_json_get(j, "query");
    if (!jq || jq->type != TRIPI_JSON_STRING || jq->v.str.len == 0) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "missing non-empty 'query' field");
        return;
    }
    int top_k       = (int)tripi_json_get_i64(j, "top_k", srv->recall_top_k);
    bool allow_fm   = tripi_json_get_bool(j, "allow_fm", true);
    bool distill    = tripi_json_get_bool(j, "distill", false);
    size_t max_ch   = (size_t)tripi_json_get_i64(j, "max_chars", 6000);

    TriPiRecallHit *hits = NULL;
    int n_hits = 0;
    double t0 = tripi_mono_sec();
    int rc = tripi_recall_store_query(srv->recall, jq->v.str.s, jq->v.str.len, top_k, allow_fm, &hits, &n_hits);
    double dt_ms = (tripi_mono_sec() - t0) * 1e3;

    if (rc != 0) {
        tripi_json_free(j);
        (void)send_http_error(conn, 500, "Internal Server Error", "recall query failed");
        return;
    }
    pthread_mutex_lock(&srv->stat_mu);
    srv->recall_queries++;
    pthread_mutex_unlock(&srv->stat_mu);
    tripi_metrics_observe_recall_query_duration(srv->metrics, dt_ms * 1e-3);
    tripi_metrics_inc_recall_query(srv->metrics, n_hits > 0, 0u);

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 1536);
    tripi_jb_printf(&jb, "{\"query_ms\":%.3f,\"count\":%d,\"hits\":[", dt_ms, n_hits);
    for (int i = 0; i < n_hits; i++) {
        if (i > 0) tripi_jb_putc(&jb, ',');
        tripi_jb_printf(&jb, "{\"chunk_id\":%lld,\"pos_start\":%lld,\"pos_end\":%lld,\"doc_id\":",
                        (long long)hits[i].chunk_id,
                        (long long)hits[i].pos_start,
                        (long long)hits[i].pos_end);
        tripi_jb_cstr(&jb, hits[i].doc_id);
        tripi_jb_printf(&jb,
            ",\"src_byte_start\":%lld,\"src_byte_end\":%lld"
            ",\"src_char_start\":%lld,\"src_char_end\":%lld"
            ",\"src_line_start\":%d,\"src_line_end\":%d,\"text\":",
            (long long)hits[i].src_byte_start, (long long)hits[i].src_byte_end,
            (long long)hits[i].src_char_start, (long long)hits[i].src_char_end,
            hits[i].src_line_start, hits[i].src_line_end);
        tripi_jb_str(&jb, hits[i].text ? hits[i].text : "", hits[i].text_len);
        tripi_jb_putc(&jb, '}');
    }
    tripi_jb_putc(&jb, ']');

    if (distill && n_hits > 0) {
        TriPiRecallSpan *spans = NULL;
        int n_spans = 0;
        if (tripi_recall_stitch_and_distill(srv->recall, jq->v.str.s, jq->v.str.len,
                                            hits, n_hits, max_ch, &spans, &n_spans) == 0) {
            tripi_jb_puts(&jb, ",\"spans\":[");
            for (int i = 0; i < n_spans; i++) {
                if (i > 0) tripi_jb_putc(&jb, ',');
                tripi_jb_puts(&jb, "{\"doc_id\":");
                tripi_jb_cstr(&jb, spans[i].doc_id);
                tripi_jb_printf(&jb,
                    ",\"src_byte_start\":%lld,\"src_byte_end\":%lld"
                    ",\"src_char_start\":%lld,\"src_char_end\":%lld"
                    ",\"src_line_start\":%d,\"src_line_end\":%d,\"idf_score\":%.3f"
                    ",\"best_rank\":%d,\"hit_count\":%d,\"text\":",
                    (long long)spans[i].src_byte_start, (long long)spans[i].src_byte_end,
                    (long long)spans[i].src_char_start, (long long)spans[i].src_char_end,
                    spans[i].src_line_start, spans[i].src_line_end, spans[i].idf_score,
                    spans[i].best_rank, spans[i].hit_count);
                tripi_jb_str(&jb, spans[i].text ? spans[i].text : "", spans[i].text_len);
                tripi_jb_putc(&jb, '}');
            }
            tripi_jb_putc(&jb, ']');
            tripi_recall_spans_free(spans, n_spans);
        }
    }

    tripi_jb_putc(&jb, '}');
    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
    tripi_recall_hits_free(hits, n_hits);
    tripi_json_free(j);
}

static void handle_recall_compress(ServerState *srv, TriPiHttpConn *conn, const HttpReq *req) {
    if (!server_require_recall_allowed(srv, conn)) return;
    if (!srv->archive) {
        (void)send_http_error(conn, 503, "Service Unavailable", "tool output archive not initialized");
        return;
    }
    TriPiJson *j = tripi_json_parse(req->body, req->body_len);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "invalid JSON body");
        return;
    }
    const TriPiJson *jt = tripi_json_get(j, "text");
    if (!jt || jt->type != TRIPI_JSON_STRING) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "missing 'text' string field");
        return;
    }
    const char *req_model = tripi_json_get_str(j, "model", NULL);
    const char *tool_name = tripi_json_get_str(j, "tool_name", "tool");
    const char *query     = tripi_json_get_str(j, "query", NULL);
    bool ingest_recall    = tripi_json_get_bool(j, "ingest", true);

    TriPiModelLease mlease;
    int mhttp = 200;
    char merr[256] = {0};
    if (server_acquire_optional_recall_lease(srv, req_model, &mlease, &mhttp, merr, sizeof(merr)) != 0) {
        tripi_json_free(j);
        (void)send_http_error_ex(conn, mhttp, NULL, (mhttp == 503) ? 1 : 0, "model",
                                 merr[0] ? merr : "model resolution failed");
        return;
    }
    TriPiModelRuntime *rt = tripi_server_models_lease_runtime(&mlease);

    TriPiToolCompressResult res;
    int rc = tripi_tool_archive_compress(
        srv->archive,
        ingest_recall ? srv->recall : NULL,
        rt ? rt->tok : NULL,
        (rt && rt->eng) ? tripi_engine_pld(rt->eng) : NULL,
        tool_name, query, jt->v.str.s, jt->v.str.len, &res);
    if (mlease.active) (void)tripi_server_models_release_lease(srv->models, &mlease);
    tripi_json_free(j);

    if (rc != 0) {
        (void)send_http_error(conn, 500, "Internal Server Error", "tool output compression failed");
        return;
    }
    if (ingest_recall && srv->recall && res.ingested_chunks > 0) {
        (void)tripi_recall_store_sync(srv->recall);
    }
    pthread_mutex_lock(&srv->stat_mu);
    srv->recall_compresses++;
    pthread_mutex_unlock(&srv->stat_mu);
    tripi_metrics_inc_recall_compress(srv->metrics, 1u);

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, res.compressed_bytes + 512u);
    tripi_jb_puts(&jb, "{\"archive_id\":");
    tripi_jb_cstr(&jb, res.archive_id);
    tripi_jb_puts(&jb, ",\"tool_name\":");
    tripi_jb_cstr(&jb, res.tool_name);
    tripi_jb_printf(&jb,
        ",\"original_lines\":%d,\"original_bytes\":%zu,\"original_chars\":%zu"
        ",\"compressed_bytes\":%zu,\"was_compressed\":%s,\"ingested_chunks\":%d,\"compressed_text\":",
        res.original_lines, res.original_bytes, res.original_chars,
        res.compressed_bytes, res.was_compressed ? "true" : "false", res.ingested_chunks);
    tripi_jb_str(&jb, res.compressed_text ? res.compressed_text : "", res.compressed_bytes);
    tripi_jb_putc(&jb, '}');
    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
    tripi_tool_compress_free(&res);
}

static void handle_recall_range(ServerState *srv, TriPiHttpConn *conn, const HttpReq *req) {
    if (!server_require_recall_allowed(srv, conn)) return;
    if (!srv->archive) {
        (void)send_http_error(conn, 503, "Service Unavailable", "tool output archive not initialized");
        return;
    }
    TriPiJson *j = tripi_json_parse(req->body, req->body_len);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "invalid JSON body");
        return;
    }
    const char *archive_id = tripi_json_get_str(j, "archive_id", NULL);
    int32_t start_line     = (int32_t)tripi_json_get_i64(j, "start_line", 1);
    int32_t end_line       = (int32_t)tripi_json_get_i64(j, "end_line", 0);
    if (!archive_id || !archive_id[0]) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "missing 'archive_id' string field");
        return;
    }

    TriPiToolRangeResult res;
    int rc = tripi_tool_archive_range(srv->archive, archive_id, start_line, end_line, &res);
    tripi_json_free(j);

    if (rc == -ENOENT) {
        (void)send_http_error(conn, 404, "Not Found", "archive_id not found or evicted");
        return;
    }
    if (rc != 0) {
        (void)send_http_error(conn, 500, "Internal Server Error", "archive range lookup failed");
        return;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, res.text_len + 512u);
    tripi_jb_puts(&jb, "{\"archive_id\":");
    tripi_jb_cstr(&jb, res.archive_id);
    tripi_jb_printf(&jb,
        ",\"start_line\":%d,\"end_line\":%d,\"total_lines\":%d"
        ",\"src_byte_start\":%zu,\"src_byte_end\":%zu"
        ",\"src_char_start\":%zu,\"src_char_end\":%zu,\"text\":",
        res.start_line, res.end_line, res.total_lines,
        res.src_byte_start, res.src_byte_end,
        res.src_char_start, res.src_char_end);
    tripi_jb_str(&jb, res.text ? res.text : "", res.text_len);
    tripi_jb_putc(&jb, '}');
    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
    tripi_tool_range_free(&res);
}

static void handle_recall_reindex(ServerState *srv, TriPiHttpConn *conn, const HttpReq *req) {
    if (!server_require_recall_allowed(srv, conn)) return;
    if (!srv->recall) {
        (void)send_http_error(conn, 503, "Service Unavailable", "recall store not enabled (pass --recall-dir or --index-dir)");
        return;
    }
    TriPiJson *j = NULL;
    if (req->body && req->body_len > 0u) {
        j = tripi_json_parse(req->body, req->body_len);
        if (!j || j->type != TRIPI_JSON_OBJECT) {
            tripi_json_free(j);
            (void)send_http_error(conn, 400, "Bad Request", "invalid JSON body");
            return;
        }
    }
    const char *req_model = j ? tripi_json_get_str(j, "model", NULL) : NULL;
    const char *req_path  = j ? tripi_json_get_str(j, "path", NULL) : NULL;
    const char *path = (req_path && req_path[0]) ? req_path : srv->recall_index_dir;
    bool prune     = j ? tripi_json_get_bool(j, "prune", true) : true;
    bool overwrite = j ? tripi_json_get_bool(j, "overwrite", false) : false;
    if (!path || !path[0]) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "missing 'path' field and no --index-dir configured");
        return;
    }

    char path_copy[1024];
    snprintf(path_copy, sizeof(path_copy), "%s", path);
    char model_copy[TRIPI_CATALOG_ID_MAX_LEN + 1u];
    model_copy[0] = '\0';
    if (req_model && req_model[0]) {
        snprintf(model_copy, sizeof(model_copy), "%s", req_model);
    }
    tripi_json_free(j);

    TriPiModelLease mlease;
    int mhttp = 200;
    char merr[256] = {0};
    if (server_acquire_optional_recall_lease(srv, model_copy[0] ? model_copy : NULL,
                                             &mlease, &mhttp, merr, sizeof(merr)) != 0) {
        (void)send_http_error_ex(conn, mhttp, NULL, (mhttp == 503) ? 1 : 0, "model",
                                 merr[0] ? merr : "model resolution failed");
        return;
    }
    TriPiModelRuntime *rt = tripi_server_models_lease_runtime(&mlease);

    TriPiRecallIndexStats ist;
    memset(&ist, 0, sizeof(ist));
    int rc = tripi_recall_store_index_path(
        srv->recall, path_copy,
        rt ? rt->tok : NULL,
        (rt && rt->eng) ? tripi_engine_pld(rt->eng) : NULL,
        1200, 200, 1024u * 1024u,
        !overwrite, prune, false, &ist);
    if (mlease.active) (void)tripi_server_models_release_lease(srv->models, &mlease);
    if (rc != 0) {
        (void)send_http_error(conn, 400, "Bad Request", "failed to index path (check path exists)");
        return;
    }

    pthread_mutex_lock(&srv->stat_mu);
    srv->recall_ingests += ist.files_indexed;
    pthread_mutex_unlock(&srv->stat_mu);
    if (ist.files_indexed > 0u) tripi_metrics_inc_recall_ingest(srv->metrics, ist.files_indexed);

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512);
    tripi_jb_puts(&jb, "{\"status\":\"ok\",\"path\":");
    tripi_jb_cstr(&jb, path_copy);
    tripi_jb_printf(&jb,
        ",\"files_scanned\":%llu,\"files_indexed\":%llu,\"files_unchanged\":%llu"
        ",\"files_deleted\":%llu,\"files_skipped\":%llu"
        ",\"chunks_indexed\":%llu,\"bytes_indexed\":%llu"
        ",\"total_chunks\":%llu,\"elapsed_ms\":%.2f}",
        (unsigned long long)ist.files_scanned,
        (unsigned long long)ist.files_indexed,
        (unsigned long long)ist.files_unchanged,
        (unsigned long long)ist.files_deleted,
        (unsigned long long)ist.files_skipped,
        (unsigned long long)ist.chunks_indexed,
        (unsigned long long)ist.bytes_indexed,
        (unsigned long long)tripi_recall_store_chunk_count(srv->recall),
        ist.elapsed_ms);
    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

typedef struct {
    TriPiMmContext   *mm;
    const TriPiJson  *jmsgs;
    int               H;
    TriPiMmPrepared  *mprep;
    char             *err;
    size_t            err_cap;
} MmPrepExclCtx;

static int mm_prepare_excl_fn(void *p) {
    MmPrepExclCtx *c = (MmPrepExclCtx *)p;
    return tripi_mm_prepare_messages(c->mm, c->jmsgs, c->H, c->mprep, c->err, c->err_cap);
}

static void send_quota_denied_openai(TriPiHttpConn *conn, const TriPiAuthQuotaResult *qres) {
    int st = (qres && qres->http_status >= 400) ? qres->http_status : 429;
    const char *st_text = (st == 429) ? "Too Many Requests"
                        : (st == 401) ? "Unauthorized"
                        : (st == 403) ? "Forbidden" : "Bad Request";
    const char *msg = (qres && qres->message[0]) ? qres->message : "tenant quota exceeded";
    char extra[64];
    extra[0] = '\0';
    if (qres && qres->retry_after_s > 0) {
        snprintf(extra, sizeof(extra), "Retry-After: %d\r\n", qres->retry_after_s);
    }
    TriPiJsonBuf ejb;
    tripi_jb_init(&ejb, strlen(msg) + 128u);
    tripi_format_error(&ejb, (st == 429) ? "rate_limit_error" : "invalid_request_error",
                       (st == 429) ? "rate_limit_exceeded" : NULL, NULL, msg);
    (void)send_http_json_ex(conn, st, st_text, extra[0] ? extra : NULL, ejb.buf, ejb.len);
    tripi_jb_free(&ejb);
}

static void handle_images_generations(ServerState *srv, TriPiHttpConn *conn, const HttpReq *req) {
    ServerReqCtx *rctx = server_current_req_ctx(conn);
    TriPiMetricsGuard *mguard = rctx ? &rctx->mguard : NULL;
    if (mguard) {
        tripi_metrics_guard_set_adapter(mguard, TRIPI_METRICS_API_OPENAI, "/v1/images/generations");
    }

    TriPiJson *body = tripi_json_parse(req->body, req->body_len);
    if (!body || body->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(body);
        (void)send_http_error(conn, 400, "Bad Request", "invalid JSON request body");
        return;
    }

    const char *req_model = NULL;
    size_t req_model_len = 0u;
    const TriPiJson *jmod_req = tripi_json_get(body, "model");
    if (jmod_req && jmod_req->type != TRIPI_JSON_NULL) {
        if (!json_str_clean(jmod_req, &req_model, &req_model_len)) {
            tripi_json_free(body);
            (void)send_http_error_param(conn, 400, "Bad Request", "model", "model must be a clean string");
            return;
        }
    }

    const char *prompt = tripi_json_get_str(body, "prompt", NULL);
    if (!prompt || !prompt[0]) {
        tripi_json_free(body);
        (void)send_http_error_param(conn, 400, "Bad Request", "prompt", "missing or empty 'prompt' string");
        return;
    }

    const char *resp_fmt = tripi_json_get_str(body, "response_format", "b64_json");
    if (resp_fmt && strcmp(resp_fmt, "b64_json") != 0) {
        tripi_json_free(body);
        (void)send_http_error_param(conn, 400, "Bad Request", "response_format", "only response_format='b64_json' is supported");
        return;
    }

    /* S5: Resolve & acquire generation-checked model lease BEFORE reading model defaults */
    TriPiModelLease mlease;
    memset(&mlease, 0, sizeof(mlease));
    int mhttp = 500;
    char merr[256] = {0};
    if (tripi_server_models_resolve_and_acquire(
            srv->models, (req_model && req_model[0]) ? req_model : NULL,
            TRIPI_SRV_OP_IMAGE, false, &mlease, &mhttp, merr, sizeof(merr)) != TRIPI_SRV_MODELS_OK) {
        tripi_json_free(body);
        (void)send_http_error_ex(conn, mhttp, NULL, (mhttp == 503) ? 1 : 0, "model",
                                 merr[0] ? merr : "image model unavailable");
        return;
    }
    TriPiModelRuntime *rt = tripi_server_models_lease_runtime(&mlease);
    if (!rt || (!rt->is_anima && !rt->is_ideogram4)) {
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_json_free(body);
        (void)send_http_error(conn, 400, "Bad Request", "selected model does not support /v1/images/generations");
        return;
    }
    if (mguard) tripi_metrics_guard_set_model(mguard, rt->model_id);

    TriPiAnimaGenConfig gcfg = rt->anima_default_cfg;
    gcfg.prompt = prompt;
    const char *neg = tripi_json_get_str(body, "negative_prompt", NULL);
    if (neg) gcfg.negative_prompt = neg;

    const char *size_s = tripi_json_get_str(body, "size", NULL);
    if (size_s && size_s[0]) {
        int sw = 0, sh = 0;
        if (sscanf(size_s, "%dx%d", &sw, &sh) == 2) {
            gcfg.width = sw;
            gcfg.height = sh;
        } else {
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_json_free(body);
            (void)send_http_error_param(conn, 400, "Bad Request", "size", "invalid 'size' format (expected WxH)");
            return;
        }
    }
    int64_t jw = tripi_json_get_i64(body, "width", 0);
    int64_t jh = tripi_json_get_i64(body, "height", 0);
    if (jw > 0) gcfg.width = (int)jw;
    if (jh > 0) gcfg.height = (int)jh;

    if (gcfg.width < 16 || gcfg.height < 16 || gcfg.width > 2048 || gcfg.height > 2048 ||
        (gcfg.width % 16) != 0 || (gcfg.height % 16) != 0) {
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_json_free(body);
        (void)send_http_error_param(conn, 400, "Bad Request", "size", "width and height must be in [16, 2048] and divisible by 16");
        return;
    }

    int64_t jsteps = tripi_json_get_i64(body, "steps", 0);
    if (jsteps <= 0) jsteps = tripi_json_get_i64(body, "num_inference_steps", 0);
    if (jsteps > 0) gcfg.steps = (int)jsteps;
    if (gcfg.steps < 1 || gcfg.steps > 100) {
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_json_free(body);
        (void)send_http_error_param(conn, 400, "Bad Request", "steps", "steps must be in [1, 100]");
        return;
    }

    if (tripi_json_get(body, "cfg_scale")) gcfg.cfg_scale = (float)tripi_json_get_num(body, "cfg_scale", gcfg.cfg_scale);
    else if (tripi_json_get(body, "cfg")) gcfg.cfg_scale = (float)tripi_json_get_num(body, "cfg", gcfg.cfg_scale);
    else if (tripi_json_get(body, "guidance_scale")) gcfg.cfg_scale = (float)tripi_json_get_num(body, "guidance_scale", gcfg.cfg_scale);

    if (tripi_json_get(body, "shift")) gcfg.shift = (float)tripi_json_get_num(body, "shift", gcfg.shift);
    if (tripi_json_get(body, "seed")) gcfg.seed = (uint64_t)tripi_json_get_i64(body, "seed", (int64_t)gcfg.seed);
    if (tripi_json_get(body, "teacache")) gcfg.teacache_thresh = (float)tripi_json_get_num(body, "teacache", gcfg.teacache_thresh);
    if (tripi_json_get(body, "vae_tiling")) gcfg.vae_tiling = tripi_json_get_bool(body, "vae_tiling", gcfg.vae_tiling);

    const char *sm = tripi_json_get_str(body, "sampler", NULL);
    if (sm) {
        if (strcmp(sm, "dpmpp2m") == 0 || strcmp(sm, "dpmpp_2m") == 0) gcfg.sampler = TRIPI_ANIMA_SAMPLER_DPMPP2M;
        else if (strcmp(sm, "euler") == 0) gcfg.sampler = TRIPI_ANIMA_SAMPLER_EULER;
    }
    bool inc_stats = tripi_json_get_bool(body, "include_tripi_stats", srv->default_include_stats);

    if (rctx && rctx->has_principal) {
        TriPiAuthQuotaResult qres;
        uint64_t reserve = (uint64_t)(strlen(prompt) / 4u + 1u);
        if (tripi_auth_quota_acquire_for_route(&srv->auth, TRIPI_AUTH_ROUTE_INFERENCE,
                                               &rctx->principal, reserve,
                                               &rctx->quota_lease, &qres) != TRIPI_AUTH_QUOTA_OK) {
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_json_free(body);
            tripi_metrics_inc_queue_rejection(srv->metrics, TRIPI_METRICS_QREJECT_TENANT_LIMIT);
            tripi_server_models_note_queue_rejection(srv->models, mlease.entry_index, false);
            if (mguard) {
                TriPiMetricsInferResult rej = { .outcome = TRIPI_METRICS_INFER_REJECTED };
                (void)tripi_metrics_guard_on_infer_complete(mguard, &rej);
            }
            send_quota_denied_openai(conn, &qres);
            return;
        }
    }

    uint8_t *png_buf = NULL;
    size_t png_len = 0;
    TriPiAnimaStats ast;
    TriPiIdeogram4Stats i4st;
    memset(&ast, 0, sizeof(ast));
    memset(&i4st, 0, sizeof(i4st));
    char err[256] = {0};
    int rc = -1;
    bool is_i4 = rt->is_ideogram4;

    if (is_i4) {
        TriPiIdeogram4GenConfig i4g = rt->i4_default_cfg;
        i4g.width  = gcfg.width;
        i4g.height = gcfg.height;
        if (jsteps > 0) i4g.num_steps = (int)jsteps;
        if (tripi_json_get(body, "cfg_scale") || tripi_json_get(body, "cfg") ||
            tripi_json_get(body, "guidance_scale")) {
            i4g.guidance_scale = gcfg.cfg_scale;
        }
        if (tripi_json_get(body, "seed")) i4g.seed = gcfg.seed;
        if (tripi_json_get(body, "teacache")) i4g.teacache_thresh = gcfg.teacache_thresh;

        pthread_mutex_lock(&rt->image_mu);
        rc = tripi_i4_generate_png(rt->image_dir, prompt, &i4g, &png_buf, &png_len, &i4st, err, sizeof(err));
        pthread_mutex_unlock(&rt->image_mu);
    } else {
        pthread_mutex_lock(&rt->image_mu);
        rc = tripi_anima_generate_png(rt->image_dir, &gcfg, &png_buf, &png_len, &ast, err, sizeof(err));
        pthread_mutex_unlock(&rt->image_mu);
    }

    (void)tripi_server_models_release_lease(srv->models, &mlease);
    tripi_json_free(body);

    if (rctx && tripi_auth_quota_lease_is_active(&rctx->quota_lease)) {
        (void)tripi_auth_quota_reconcile(&rctx->quota_lease, 1u, rc == 0 ? 1u : 0u);
        (void)tripi_auth_quota_release(&rctx->quota_lease);
    }
    if (mguard) {
        TriPiMetricsInferResult ir;
        memset(&ir, 0, sizeof(ir));
        ir.outcome = (rc == 0) ? TRIPI_METRICS_INFER_OK : TRIPI_METRICS_INFER_ERROR;
        (void)tripi_metrics_guard_on_infer_complete(mguard, &ir);
    }

    if (rc != 0 || !png_buf || png_len == 0) {
        free(png_buf);
        pthread_mutex_lock(&srv->stat_mu);
        srv->req_err++;
        pthread_mutex_unlock(&srv->stat_mu);
        if (rc == TRIPI_I4_ERR_UNSUPPORTED) {
            (void)send_http_error(conn, 501, "Not Implemented", err[0] ? err : "required image conditioning assets unavailable");
        } else {
            (void)send_http_error(conn, 500, "Internal Server Error", err[0] ? err : "image generation failed");
        }
        return;
    }

    size_t b64_len = 0;
    char *b64 = tripi_base64_encode(png_buf, png_len, &b64_len);
    free(png_buf);
    if (!b64) {
        (void)send_http_error(conn, 500, "Internal Server Error", "OOM encoding base64 PNG");
        return;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, b64_len + 512u);
    tripi_jb_printf(&jb, "{\"created\":%ld,\"data\":[{\"b64_json\":\"", (long)time(NULL));
    tripi_jb_raw(&jb, b64, b64_len);
    tripi_jb_puts(&jb, "\"}]");
    if (inc_stats) {
        if (is_i4) {
            tripi_jb_printf(&jb,
                ",\"tripi_stats\":{\"backend\":\"ideogram4\",\"width\":%d,\"height\":%d,\"steps_executed\":%d"
                ",\"teacache_skipped\":%d,\"dit_total_ms\":%.2f,\"dit_step_avg_ms\":%.2f"
                ",\"vae_decode_ms\":%.2f,\"png_encode_ms\":%.2f,\"total_ms\":%.2f}",
                gcfg.width, gcfg.height, i4st.steps_executed, i4st.teacache_skipped_steps,
                i4st.dit_total_ms, i4st.dit_step_avg_ms, i4st.vae_decode_ms,
                i4st.png_encode_ms, i4st.total_ms);
        } else {
            tripi_jb_printf(&jb,
                ",\"tripi_stats\":{\"backend\":\"anima\",\"width\":%d,\"height\":%d,\"steps_executed\":%d"
                ",\"teacache_skipped\":%d,\"text_encode_ms\":%.2f,\"dit_total_ms\":%.2f"
                ",\"dit_step_avg_ms\":%.2f,\"vae_decode_ms\":%.2f,\"total_ms\":%.2f"
                ",\"npu_jobs\":%llu,\"npu_fallbacks\":%llu,\"gpu_dispatches\":%llu}",
                gcfg.width, gcfg.height, ast.steps_executed, ast.teacache_skipped_steps,
                ast.text_encode_ms, ast.dit_total_ms, ast.dit_step_avg_ms,
                ast.vae_decode_ms, ast.total_ms,
                (unsigned long long)ast.npu_jobs, (unsigned long long)ast.npu_fallbacks,
                (unsigned long long)ast.gpu_dispatches);
        }
    }
    tripi_jb_puts(&jb, "}");
    free(b64);

    pthread_mutex_lock(&srv->stat_mu);
    srv->req_ok++;
    pthread_mutex_unlock(&srv->stat_mu);

    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

/* Re-serialize a parsed TriPiJson object with top-level "model" canonicalized (used ONLY
 * when a client passes a catalog alias or omits model on Ollama /api/embed[dings]). */
static void server_json_write_node(const TriPiJson *n, TriPiJsonBuf *jb, int depth) {
    if (!n || depth > 32) { tripi_jb_puts(jb, "null"); return; }
    switch (n->type) {
        case TRIPI_JSON_NULL:
            tripi_jb_puts(jb, "null");
            break;
        case TRIPI_JSON_BOOL:
            tripi_jb_puts(jb, n->v.b ? "true" : "false");
            break;
        case TRIPI_JSON_NUMBER:
            if (isfinite(n->v.num) && floor(n->v.num) == n->v.num &&
                n->v.num >= -9007199254740992.0 && n->v.num <= 9007199254740992.0) {
                tripi_jb_printf(jb, "%lld", (long long)n->v.num);
            } else {
                tripi_jb_printf(jb, "%.17g", n->v.num);
            }
            break;
        case TRIPI_JSON_STRING:
            tripi_jb_str(jb, n->v.str.s ? n->v.str.s : "", n->v.str.len);
            break;
        case TRIPI_JSON_ARRAY:
            tripi_jb_putc(jb, '[');
            for (size_t i = 0; i < n->v.arr.len; i++) {
                if (i > 0u) tripi_jb_putc(jb, ',');
                server_json_write_node(n->v.arr.items[i], jb, depth + 1);
            }
            tripi_jb_putc(jb, ']');
            break;
        case TRIPI_JSON_OBJECT:
            tripi_jb_putc(jb, '{');
            for (size_t i = 0; i < n->v.obj.len; i++) {
                if (i > 0u) tripi_jb_putc(jb, ',');
                tripi_jb_cstr(jb, n->v.obj.keys[i] ? n->v.obj.keys[i] : "");
                tripi_jb_putc(jb, ':');
                server_json_write_node(n->v.obj.vals[i], jb, depth + 1);
            }
            tripi_jb_putc(jb, '}');
            break;
    }
}

static void server_json_rewrite_model(const TriPiJson *jobj, const char *canon_model, TriPiJsonBuf *out) {
    tripi_jb_putc(out, '{');
    tripi_jb_puts(out, "\"model\":");
    tripi_jb_cstr(out, canon_model ? canon_model : "");
    if (jobj && jobj->type == TRIPI_JSON_OBJECT) {
        for (size_t i = 0; i < jobj->v.obj.len; i++) {
            const char *k = jobj->v.obj.keys[i];
            if (!k || strcmp(k, "model") == 0) continue;
            tripi_jb_putc(out, ',');
            tripi_jb_cstr(out, k);
            tripi_jb_putc(out, ':');
            server_json_write_node(jobj->v.obj.vals[i], out, 1);
        }
    }
    tripi_jb_putc(out, '}');
}

/* V1 + S5: OpenAI /v1/embeddings and llama-server /embedding routed through model-scoped state.
 * Preserves HTTP 400 on generative models without triggering lazy loads! */
static void handle_embeddings(ServerState *srv, TriPiHttpConn *conn, const HttpReq *req, bool is_v1) {
    ServerReqCtx *rctx = server_current_req_ctx(conn);
    TriPiMetricsGuard *mguard = rctx ? &rctx->mguard : NULL;
    if (mguard) {
        tripi_metrics_guard_set_adapter(mguard, TRIPI_METRICS_API_OPENAI,
                                        is_v1 ? "/v1/embeddings" : "/embedding");
    }
    if (!req->body || req->body_len == 0u || memchr(req->body, '\0', req->body_len) != NULL) {
        (void)send_http_error(conn, 400, "Bad Request", "invalid or empty JSON request body");
        return;
    }

    TriPiJson *j = tripi_json_parse(req->body, req->body_len);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "invalid JSON request body");
        return;
    }

    const char *req_model = NULL;
    size_t req_model_len = 0u;
    const TriPiJson *jm = tripi_json_get(j, "model");
    if (jm && jm->type != TRIPI_JSON_NULL) {
        if (!json_str_clean(jm, &req_model, &req_model_len) || req_model_len == 0u) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "model",
                                        "'model' must be a non-empty string");
            return;
        }
    }

    /* S5: Resolve & check role compatibility BEFORE lazy load or provider access! */
    TriPiModelLease mlease;
    memset(&mlease, 0, sizeof(mlease));
    int mhttp = 500;
    char merr[256] = {0};
    if (tripi_server_models_resolve_and_acquire(
            srv->models, req_model, TRIPI_SRV_OP_EMBED, false,
            &mlease, &mhttp, merr, sizeof(merr)) != TRIPI_SRV_MODELS_OK) {
        tripi_json_free(j);
        (void)send_http_error_ex(conn, mhttp, NULL, (mhttp == 503) ? 1 : 0, "model",
                                 merr[0] ? merr : "model does not support embeddings");
        return;
    }
    TriPiModelRuntime *rt = tripi_server_models_lease_runtime(&mlease);
    if (!rt) {
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_json_free(j);
        (void)send_http_error(conn, 500, "Internal Server Error", "acquired runtime missing");
        return;
    }
    if (mguard) tripi_metrics_guard_set_model(mguard, rt->model_id);

    /* H2: Per-tenant quota check */
    if (rctx && rctx->has_principal) {
        TriPiAuthQuotaResult qres;
        uint64_t reserve = (uint64_t)(req->body_len / 4u + 1u);
        if (tripi_auth_quota_acquire_for_route(&srv->auth, TRIPI_AUTH_ROUTE_INFERENCE,
                                               &rctx->principal, reserve,
                                               &rctx->quota_lease, &qres) != TRIPI_AUTH_QUOTA_OK) {
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_json_free(j);
            tripi_metrics_inc_queue_rejection(srv->metrics, TRIPI_METRICS_QREJECT_TENANT_LIMIT);
            tripi_server_models_note_queue_rejection(srv->models, mlease.entry_index, false);
            if (mguard) {
                TriPiMetricsInferResult rej = { .outcome = TRIPI_METRICS_INFER_REJECTED };
                (void)tripi_metrics_guard_on_infer_complete(mguard, &rej);
            }
            send_quota_denied_openai(conn, &qres);
            return;
        }
    }

    const char *eff_body = req->body;
    size_t eff_len       = req->body_len;
    TriPiJsonBuf canon_jb;
    memset(&canon_jb, 0, sizeof(canon_jb));
    if (req_model && req_model[0] && strcmp(req_model, rt->model_id) != 0) {
        tripi_jb_init(&canon_jb, req->body_len + 128u);
        server_json_rewrite_model(j, rt->model_id, &canon_jb);
        eff_body = canon_jb.buf;
        eff_len  = canon_jb.len;
    }
    tripi_json_free(j);

    TriPiEmbedRole erole = (rt->role == TRIPI_MODEL_ROLE_EMBED_STATIC && rt->embed_static != NULL)
                         ? TRIPI_EMBED_ROLE_STATIC : TRIPI_EMBED_ROLE_NONE;
    int http_st = 500;
    TriPiJsonBuf out_jb;
    tripi_jb_init(&out_jb, 1024u);
    TriPiEmbedStatus est = tripi_embed_handle_openai_json(
        rt->embed_static, rt->model_id, erole, false,
        eff_body, eff_len, &http_st, &out_jb);
    tripi_jb_free(&canon_jb);

    tripi_server_models_note_runtime_stats(srv->models, mlease.entry_index, rt, srv->metrics);
    (void)tripi_server_models_release_lease(srv->models, &mlease);

    if (rctx && tripi_auth_quota_lease_is_active(&rctx->quota_lease)) {
        (void)tripi_auth_quota_reconcile(&rctx->quota_lease, est == TRIPI_EMBED_OK ? 1u : 0u, 0u);
        (void)tripi_auth_quota_release(&rctx->quota_lease);
    }
    if (mguard) {
        TriPiMetricsInferResult ir;
        memset(&ir, 0, sizeof(ir));
        ir.outcome = (est == TRIPI_EMBED_OK) ? TRIPI_METRICS_INFER_OK : TRIPI_METRICS_INFER_ERROR;
        (void)tripi_metrics_guard_on_infer_complete(mguard, &ir);
    }
    pthread_mutex_lock(&srv->stat_mu);
    if (est == TRIPI_EMBED_OK) srv->req_ok++;
    else                       srv->req_err++;
    pthread_mutex_unlock(&srv->stat_mu);

    if (mguard && out_jb.buf) tripi_metrics_guard_on_wire_chunk(mguard, out_jb.len);
    (void)send_http_json(conn, http_st, server_http_status_text(http_st),
                         out_jb.buf ? out_jb.buf : "{}", out_jb.buf ? out_jb.len : 2u);
    tripi_jb_free(&out_jb);
}

/* ============================================================================
 * Shared R1 Cost-Aware Recall Arbiter Hook (OpenAI + Ollama via P1 tripi_prompt)
 * ============================================================================ */

typedef struct {
    ServerState              *srv;
    const TriPiModelRuntime  *rt;
    ServerRecallInjectResult *rres;
    TriPiMetricsGuard        *mguard;
    char                     *visible_window;
    size_t                    visible_window_len;
    int32_t                   max_new;
    int32_t                   stable_prefix_est;
    bool                      use_recall_explicit;
    bool                      use_recall;
    bool                      auto_triggered;
    TriPiRecallBudgetMode     budget_mode;
    bool                      budget_mode_explicit;
} ServerRecallPromptCtx;

static void server_recall_prompt_ctx_free(ServerRecallPromptCtx *c) {
    if (!c) return;
    free(c->visible_window);
    c->visible_window     = NULL;
    c->visible_window_len = 0u;
}

static const TriPiJson *find_last_user_string_content_const(const TriPiJson *jmsgs, ssize_t *out_idx) {
    if (out_idx) *out_idx = -1;
    if (!jmsgs || jmsgs->type != TRIPI_JSON_ARRAY) return NULL;
    const TriPiJson *found = NULL;
    for (size_t i = 0; i < jmsgs->v.arr.len; i++) {
        const TriPiJson *m = jmsgs->v.arr.items[i];
        if (!m || m->type != TRIPI_JSON_OBJECT) continue;
        const char *role = tripi_json_get_str(m, "role", "");
        if (strcmp(role, "user") != 0) continue;
        const TriPiJson *jc = tripi_json_get(m, "content");
        if (jc && jc->type == TRIPI_JSON_STRING && jc->v.str.len > 0u) {
            found = jc;
            if (out_idx) *out_idx = (ssize_t)i;
        }
    }
    return found;
}

/* Build bounded active visible window text from messages preceding the final user turn. */
static char *server_build_visible_window(const TriPiJson *jmsgs, ssize_t last_user_idx,
                                         size_t *out_len) {
    if (out_len) *out_len = 0u;
    if (!jmsgs || jmsgs->type != TRIPI_JSON_ARRAY || last_user_idx <= 0) return NULL;
    TriPiJsonBuf vb;
    tripi_jb_init(&vb, 2048u);
    if (!vb.buf) return NULL;
    for (size_t i = 0; i < (size_t)last_user_idx; i++) {
        const TriPiJson *m = jmsgs->v.arr.items[i];
        if (!m || m->type != TRIPI_JSON_OBJECT) continue;
        const TriPiJson *jc = tripi_json_get(m, "content");
        if (jc && jc->type == TRIPI_JSON_STRING && jc->v.str.len > 0u) {
            if (vb.len > 0u) tripi_jb_putc(&vb, '\n');
            tripi_jb_raw(&vb, jc->v.str.s, jc->v.str.len);
        }
        if (vb.len >= TRIPI_RECALL_ARBITER_MAX_VISIBLE_BYTES * 2u) {
            size_t drop = vb.len - TRIPI_RECALL_ARBITER_MAX_VISIBLE_BYTES;
            memmove(vb.buf, vb.buf + drop, vb.len - drop);
            vb.len -= drop;
            vb.buf[vb.len] = '\0';
        }
    }
    if (vb.len == 0u) {
        tripi_jb_free(&vb);
        return NULL;
    }
    if (out_len) *out_len = vb.len;
    return vb.buf;
}

static void server_attach_recall_trace_attrs(TriPiMetricsGuard *g,
                                             const TriPiRecallArbiterDecision *d) {
    if (!g || !d) return;
    tripi_metrics_guard_add_trace_attr(g, "recall.reason", tripi_recall_arbiter_reason_str(d->reason));
    tripi_metrics_guard_add_trace_attr(g, "recall.tier", tripi_recall_budget_tier_name(d->chosen_tier));
    tripi_metrics_guard_add_trace_attr(g, "recall.injected", d->injected ? "true" : "false");
    char num_buf[32];
    snprintf(num_buf, sizeof(num_buf), "%d", (int)d->actual_injected_tokens);
    tripi_metrics_guard_add_trace_attr(g, "recall.injected_tokens", num_buf);
}

static int server_recall_prompt_query_cb(
    const char *query_text,
    size_t query_len,
    int32_t max_prompt_toks,
    size_t dyn_max_chars,
    TriPiRecallCountToksFn count_toks_fn,
    void *count_ctx,
    bool count_only,
    void *user,
    bool *out_injected,
    char **out_merged_turn,
    size_t *out_merged_len,
    double *out_top_score,
    char *out_sources_csv,
    size_t sources_cap
) {
    (void)max_prompt_toks;
    (void)dyn_max_chars;
    (void)count_only;
    if (out_injected) *out_injected = false;
    if (out_merged_turn) *out_merged_turn = NULL;
    if (out_merged_len) *out_merged_len = 0u;
    if (out_top_score) *out_top_score = 0.0;
    if (out_sources_csv && sources_cap > 0u) out_sources_csv[0] = '\0';

    ServerRecallPromptCtx *c = (ServerRecallPromptCtx *)user;
    if (!c || !c->srv || !c->srv->recall || !c->rres || !query_text || query_len == 0u) {
        return 0;
    }
    ServerState *srv = c->srv;
    c->rres->attempted = true;

    TriPiRecallHit *hits = NULL;
    int nh = 0;
    double qt0 = tripi_mono_sec();
    int qrc = tripi_recall_store_query(srv->recall, query_text, query_len,
                                       srv->recall_top_k, true, &hits, &nh);
    double query_ms = (tripi_mono_sec() - qt0) * 1e3;

    pthread_mutex_lock(&srv->stat_mu);
    srv->recall_queries++;
    pthread_mutex_unlock(&srv->stat_mu);

    int32_t base_toks = (count_toks_fn && qrc == 0 && nh > 0)
                      ? count_toks_fn(query_text, query_len, count_ctx) : 1;
    if (base_toks < 1) base_toks = 1;

    TriPiRecallArbiterPostInput pin;
    memset(&pin, 0, sizeof(pin));
    pin.model_id             = c->rt ? c->rt->model_id : "";
    pin.query                = query_text;
    pin.query_len            = query_len;
    pin.visible_window       = c->visible_window;
    pin.visible_window_len   = c->visible_window_len;
    pin.hits                 = (qrc == 0) ? hits : NULL;
    pin.n_hits               = (qrc == 0) ? nh : 0;
    pin.tmax                 = c->rt ? c->rt->info.tmax : 4096;
    pin.effective_ctx        = c->rt ? c->rt->info.effective_context_window : 4096;
    pin.base_tokens          = base_toks;
    pin.max_new              = (c->max_new > 0) ? c->max_new : 128;
    pin.stable_prefix_tokens = c->stable_prefix_est;
    pin.prefix_reuse_prob    = -1.0;
    pin.measured_query_ms    = query_ms;
    pin.use_recall_explicit  = c->use_recall_explicit;
    pin.use_recall           = c->use_recall;
    pin.auto_triggered       = c->auto_triggered;
    pin.budget_mode          = c->budget_mode;
    pin.budget_mode_explicit = c->budget_mode_explicit;
    pin.store_opt            = srv->recall;
    pin.count_toks_fn        = count_toks_fn;
    pin.count_ctx            = count_ctx;

    char *merged = NULL;
    size_t merged_len = 0u;
    (void)tripi_recall_arbiter_evaluate_and_pack(
        srv->arbiter, &pin, &c->rres->decision, &merged, &merged_len);
    tripi_recall_hits_free(hits, nh);

    const TriPiRecallArbiterDecision *d = &c->rres->decision;
    c->rres->injected  = d->injected;
    c->rres->top_score = d->top_score;
    c->rres->query_ms  = d->measured_query_ms;
    snprintf(c->rres->sources_csv, sizeof(c->rres->sources_csv), "%s", d->sources_csv);

    tripi_recall_arbiter_record_metrics(srv->metrics, d);
    server_attach_recall_trace_attrs(c->mguard, d);

    if (c->auto_triggered) {
        pthread_mutex_lock(&srv->stat_mu);
        if (d->injected) srv->recall_auto_injects++;
        else             srv->recall_auto_skips++;
        pthread_mutex_unlock(&srv->stat_mu);
    }

    if (out_top_score) *out_top_score = d->top_score;
    if (d->injected && merged) {
        if (out_injected) *out_injected = true;
        if (out_merged_turn) *out_merged_turn = merged;
        else free(merged);
        if (out_merged_len) *out_merged_len = merged_len;
        if (out_sources_csv && sources_cap > 0u) {
            snprintf(out_sources_csv, sources_cap, "%s", d->sources_csv);
        }
    } else {
        free(merged);
    }
    return 0;
}

/* Unified cost-aware recall entry point for BOTH OpenAI and Ollama chat requests.
 * Runs R1 pre-search fast skip BEFORE extra recall token counting or store lookup;
 * when search is needed, wires the read-only arbiter callback onto `preq` so
 * `tripi_prompt_prepare()` executes counting, packing, and exact token verification
 * using the single shared renderer/tokenizer without mutating `jmsgs` or altering
 * the stable split-prefix boundary. */
static void server_prepare_recall_for_json_msgs(
    ServerState *srv,
    const TriPiModelRuntime *rt,
    TriPiPromptRequest *preq,
    const TriPiJson *jmsgs,
    int32_t max_new,
    bool use_recall_explicit,
    bool use_recall,
    bool auto_triggered,
    TriPiRecallBudgetMode budget_mode,
    bool budget_mode_explicit,
    TriPiMetricsGuard *mguard,
    ServerRecallPromptCtx *cb_ctx,
    ServerRecallInjectResult *out
) {
    memset(out, 0, sizeof(*out));
    memset(cb_ctx, 0, sizeof(*cb_ctx));
    preq->use_recall_explicit = true;
    preq->use_recall          = false;
    preq->recall_query_fn     = NULL;
    preq->recall_query_user   = NULL;

    if (!srv || !rt || !srv->recall || !jmsgs) return;

    ssize_t last_idx = -1;
    const TriPiJson *last_jc = find_last_user_string_content_const(jmsgs, &last_idx);
    if (!last_jc || !last_jc->v.str.s || last_jc->v.str.len == 0u) return;

    TriPiRecallArbiterPreInput pre_in;
    memset(&pre_in, 0, sizeof(pre_in));
    pre_in.model_id             = rt->model_id;
    pre_in.query                = last_jc->v.str.s;
    pre_in.query_len            = last_jc->v.str.len;
    pre_in.use_recall_explicit  = use_recall_explicit;
    pre_in.use_recall           = use_recall;
    pre_in.auto_triggered       = auto_triggered;
    pre_in.budget_mode          = budget_mode;
    pre_in.budget_mode_explicit = budget_mode_explicit;

    /* Pre-search fast skip runs BEFORE extra recall token count or store lookup! */
    if (!tripi_recall_arbiter_pre_check(srv->arbiter, &pre_in, &out->decision)) {
        out->attempted = (out->decision.reason != TRIPI_RECALL_REASON_EXPLICIT_DISABLED);
        out->injected  = false;
        out->top_score = 0.0;
        out->query_ms  = 0.0;
        tripi_recall_arbiter_record_metrics(srv->metrics, &out->decision);
        server_attach_recall_trace_attrs(mguard, &out->decision);
        if (auto_triggered && out->attempted) {
            pthread_mutex_lock(&srv->stat_mu);
            srv->recall_auto_skips++;
            pthread_mutex_unlock(&srv->stat_mu);
        }
        return;
    }

    cb_ctx->srv                  = srv;
    cb_ctx->rt                   = rt;
    cb_ctx->rres                 = out;
    cb_ctx->mguard               = mguard;
    cb_ctx->visible_window       = server_build_visible_window(jmsgs, last_idx, &cb_ctx->visible_window_len);
    cb_ctx->max_new              = max_new;
    cb_ctx->stable_prefix_est    = (tripi_tools_prefix_msg_count(jmsgs) > 0u) ? 64 : 0;
    cb_ctx->use_recall_explicit  = use_recall_explicit;
    cb_ctx->use_recall           = use_recall;
    cb_ctx->auto_triggered       = auto_triggered;
    cb_ctx->budget_mode          = budget_mode;
    cb_ctx->budget_mode_explicit = budget_mode_explicit;

    preq->use_recall_explicit   = true;
    preq->use_recall            = true;
    preq->recall_auto_triggered = auto_triggered;
    preq->recall_query_fn       = server_recall_prompt_query_cb;
    preq->recall_query_user     = cb_ctx;
}

/* ============================================================================
 * R3 Post-Commit Episodic Turn & Large Tool Output Capture (Off-Path, Opt-In)
 * ============================================================================ */

static void server_episodic_capture_chat_commit(
    ServerState *srv,
    const char *eff_tenant,
    const char *conv_id,
    bool archive_opt_out,
    const TriPiJson *jmsgs,
    const char *assistant_text,
    size_t assistant_len,
    int32_t prompt_tokens,
    int32_t effective_ctx_limit
) {
    if (!srv || !srv->episodic || archive_opt_out || !conv_id || !conv_id[0]) return;
    if (!eff_tenant || !eff_tenant[0]) return;

    TriPiRecallScope scope;
    if (tripi_recall_scope_init_conversation(&scope, eff_tenant, conv_id, false) != 0) return;

    TriPiEpisodicTriggerCtx trig;
    memset(&trig, 0, sizeof(trig));
    trig.logical_history_tokens = prompt_tokens;
    trig.effective_ctx_limit    = effective_ctx_limit;
    trig.force_archive          = false;

    if (jmsgs && jmsgs->type == TRIPI_JSON_ARRAY) {
        for (size_t i = 0u; i < jmsgs->v.arr.len; i++) {
            const TriPiJson *m = jmsgs->v.arr.items[i];
            if (!m || m->type != TRIPI_JSON_OBJECT) continue;
            const char *role_s = tripi_json_get_str(m, "role", "");
            TriPiEpisodicRole erole = TRIPI_EP_ROLE_SYSTEM;
            if (strcmp(role_s, "user") == 0)           erole = TRIPI_EP_ROLE_USER;
            else if (strcmp(role_s, "tool") == 0)      erole = TRIPI_EP_ROLE_TOOL;
            else if (strcmp(role_s, "assistant") == 0) erole = TRIPI_EP_ROLE_ASSISTANT;
            else continue;

            const TriPiJson *jc = tripi_json_get(m, "content");
            if (!jc || jc->type != TRIPI_JSON_STRING || !jc->v.str.s || jc->v.str.len == 0u) continue;

            char tid_buf[48];
            const char *t_id = tripi_json_get_str(m, "tool_call_id", NULL);
            if (!t_id || !t_id[0]) {
                snprintf(tid_buf, sizeof(tid_buf), "msg_%zu", i);
                t_id = tid_buf;
            }
            const char *tname = tripi_json_get_str(m, "name", NULL);
            if (!tname) tname = tripi_json_get_str(m, "tool_name", NULL);

            TriPiEpisodicTurnInput tin;
            memset(&tin, 0, sizeof(tin));
            tin.role            = erole;
            tin.status          = TRIPI_EP_TURN_COMMITTED;
            tin.turn_or_tool_id = t_id;
            tin.tool_name       = tname;
            tin.text            = jc->v.str.s;
            tin.text_len        = jc->v.str.len;
            (void)tripi_episodic_enqueue_committed(srv->episodic, &scope, &tin, &trig, NULL);
        }
    }

    if (assistant_text && assistant_len > 0u) {
        TriPiEpisodicTurnInput atin;
        memset(&atin, 0, sizeof(atin));
        atin.role            = TRIPI_EP_ROLE_ASSISTANT;
        atin.status          = TRIPI_EP_TURN_COMMITTED;
        atin.text            = assistant_text;
        atin.text_len        = assistant_len;
        (void)tripi_episodic_enqueue_committed(srv->episodic, &scope, &atin, &trig, NULL);
    }
}

/* ============================================================================
 * R6 Pre-Merge Automatic Resident MKKV Page Routing (Strictly Opt-In)
 * ============================================================================ */

static void server_try_mkkv_auto_route(
    ServerState *srv,
    const TriPiModelRuntime *rt,
    const TriPiPromptModelCtx *pmctx,
    const TriPiPromptRequest *base_preq,
    const TriPiJson *jmsgs,
    const char *eff_tenant,
    int32_t max_new,
    bool has_manual_mkkv,
    bool has_media,
    bool recall_explicit_off,
    bool eff_should_recall,
    TriPiMkkvRouteDecision *out_dec,
    TriPiMkkvRouteBinding *out_bind
) {
    memset(out_dec, 0, sizeof(*out_dec));
    out_dec->fallback_to_text = true;
    memset(out_bind, 0, sizeof(*out_bind));

    if (!srv || !srv->mkkv_router || !rt || !pmctx || !base_preq || !jmsgs) return;
    if (!rt->supports_mkkv || !rt->mkkv_cache || rt->info.family != TRIPI_FAMILY_GEMMA4) return;
    if (has_manual_mkkv || has_media || recall_explicit_off || !eff_should_recall || !srv->recall) return;

    ssize_t last_idx = -1;
    const TriPiJson *last_jc = find_last_user_string_content_const(jmsgs, &last_idx);
    if (!last_jc || !last_jc->v.str.s || last_jc->v.str.len == 0u) return;

    TriPiRecallHit *hits = NULL;
    int nh = 0;
    if (tripi_recall_store_query(srv->recall, last_jc->v.str.s, last_jc->v.str.len,
                                   srv->recall_top_k, true, &hits, &nh) != 0 || nh <= 0) {
        tripi_recall_hits_free(hits, nh);
        return;
    }

    TriPiMkkvRouteDocCandidate cands[16];
    size_t n_cands = 0u;
    for (int i = 0; i < nh && n_cands < 16u; i++) {
        if (!hits[i].doc_id[0]) continue;
        cands[n_cands].doc_id     = hits[i].doc_id;
        cands[n_cands].doc_rev    = NULL;
        cands[n_cands].score      = hits[i].relevance_score;
        cands[n_cands].authorized = true;
        n_cands++;
    }

    /* Render unaugmented base prompt ONCE to verify exact prefix/tail token boundaries */
    TriPiPromptRequest probe_req = *base_preq;
    probe_req.use_recall_explicit = true;
    probe_req.use_recall          = false;
    probe_req.recall_query_fn     = NULL;
    probe_req.recall_query_user   = NULL;

    TriPiPromptPrepared probe_prep;
    memset(&probe_prep, 0, sizeof(probe_prep));
    char perr[128] = {0};
    if (tripi_prompt_prepare(pmctx, &probe_req, &probe_prep, perr, sizeof(perr)) != 0 ||
        probe_prep.prefix_len <= 0 || probe_prep.n_prompt <= probe_prep.prefix_len) {
        tripi_prompt_prepared_free(&probe_prep);
        tripi_recall_hits_free(hits, nh);
        return;
    }

    TriPiSchedStats sst;
    memset(&sst, 0, sizeof(sst));
    if (rt->sched) tripi_scheduler_stats(rt->sched, &sst);
    const TriPiGemma4Runner *g4r = rt->eng ? tripi_engine_gemma4_runner(rt->eng) : NULL;

    TriPiMkkvRouteBackendCtx bctx;
    memset(&bctx, 0, sizeof(bctx));
    bctx.family                = rt->info.family;
    bctx.model_fp              = rt->info.model_fp[0] ? rt->info.model_fp : rt->model_id;
    bctx.tokenizer_fp          = rt->info.tok_fp;
    bctx.adapter_digest        = rt->adapter_digest[0] ? rt->adapter_digest : NULL;
    bctx.own_lim               = (rt->info.nl >= 42) ? 24 : ((rt->info.nl >= 35) ? 15 : rt->info.nl);
    bctx.n_kv_heads            = rt->info.NKV;
    bctx.hd_swa                = (rt->info.HD > 0) ? rt->info.HD : 256;
    bctx.hd_glob               = (rt->info.HD > 0) ? (rt->info.HD * 2) : 512;
    bctx.local_kv_ring         = (rt->info.kv_window > 0) ? rt->info.kv_window : 576;
    bctx.global_kv_ring        = rt->info.global_kv_ring;
    bctx.kv_window             = rt->info.global_kv_window;
    bctx.tmax                  = rt->info.tmax;
    bctx.rope_dim              = g4r ? tripi_gemma4_global_rope_dim(g4r) : 0;
    bctx.rope_base             = g4r ? tripi_gemma4_rope_theta_global(g4r) : 0.0;
    bctx.can_batch             = rt->info.can_batch;
    bctx.active_batch_requests = sst.active_requests;
    bctx.queued_requests       = sst.queued_requests;

    TriPiMkkvRouteInput rin;
    memset(&rin, 0, sizeof(rin));
    rin.cache                  = rt->mkkv_cache;
    rin.backend                = &bctx;
    rin.tenant_id              = eff_tenant;
    rin.template_id            = rt->active_template;
    rin.renderer_digest        = probe_prep.renderer_digest;
    rin.enable_thinking        = probe_prep.enable_thinking;
    rin.has_manual_mkkv        = has_manual_mkkv;
    rin.has_media              = has_media;
    rin.recall_explicit_off    = recall_explicit_off;
    rin.has_incompatible_lora  = (rt->adapter_digest[0] != '\0');
    rin.has_literal_hints      = (probe_prep.literal_hint_len > 0);
    rin.n_choices              = 1;
    rin.candidates             = cands;
    rin.n_candidates           = n_cands;
    rin.requested_pos_policy   = TRIPI_MKKV_POS_ZERO_OFFSET_EXACT;
    rin.requested_pos_offset   = 0;
    rin.rendered_prefix_tokens = probe_prep.prompt_ids;
    rin.n_prefix_tokens        = (size_t)probe_prep.prefix_len;
    rin.full_prompt_tokens     = probe_prep.prompt_ids;
    rin.n_full_prompt_tokens   = (size_t)probe_prep.n_prompt;
    rin.tail_tokens            = (uint64_t)(probe_prep.n_prompt - probe_prep.prefix_len);
    rin.max_new                = max_new;
    rin.would_save_turn_checkpoint = (probe_prep.prefix_len >= 16);

    (void)tripi_mkkv_route_decide(srv->mkkv_router, &rin, out_dec);
    if (out_dec->use_mkkv && out_dec->page_ref) {
        tripi_mkkv_route_binding_init(out_bind, rt->mkkv_cache, out_dec);
    }

    tripi_prompt_prepared_free(&probe_prep);
    tripi_recall_hits_free(hits, nh);
}

static void handle_completions(ServerState *srv, TriPiHttpConn *conn, const HttpReq *req, bool is_chat) {
    ServerReqCtx *rctx = server_current_req_ctx(conn);
    TriPiMetricsGuard *mguard = rctx ? &rctx->mguard : NULL;
    if (mguard) {
        tripi_metrics_guard_set_adapter(mguard, TRIPI_METRICS_API_OPENAI,
                                        is_chat ? "/v1/chat/completions" : "/v1/completions");
    }

    TriPiJson *j = tripi_json_parse(req->body, req->body_len);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "invalid JSON request body");
        return;
    }

    const char *req_model = NULL;
    size_t req_model_len = 0u;
    const TriPiJson *jmod_req = tripi_json_get(j, "model");
    if (jmod_req && jmod_req->type != TRIPI_JSON_NULL) {
        if (!json_str_clean(jmod_req, &req_model, &req_model_len)) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "model",
                                        "model must be a string without embedded NUL bytes");
            return;
        }
    }
    const TriPiJson *jn = tripi_json_get(j, "n");
    if (jn && jn->type != TRIPI_JSON_NULL && (jn->type != TRIPI_JSON_NUMBER || jn->v.num != 1.0)) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "n", "only n=1 is supported");
        return;
    }
    const TriPiJson *jlp = tripi_json_get(j, "logprobs");
    if (jlp && ((jlp->type == TRIPI_JSON_BOOL && jlp->v.b) ||
                (jlp->type == TRIPI_JSON_NUMBER && jlp->v.num != 0.0))) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "logprobs", "logprobs is not supported");
        return;
    }
    const TriPiJson *jlb = tripi_json_get(j, "logit_bias");
    if (jlb && jlb->type == TRIPI_JSON_OBJECT && jlb->v.obj.len > 0) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "logit_bias", "logit_bias is not supported");
        return;
    }
    const TriPiJson *jpp = tripi_json_get(j, "presence_penalty");
    if (jpp && jpp->type != TRIPI_JSON_NULL && (jpp->type != TRIPI_JSON_NUMBER || jpp->v.num != 0.0)) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "presence_penalty", "non-zero presence_penalty is not supported");
        return;
    }
    const TriPiJson *jfp = tripi_json_get(j, "frequency_penalty");
    if (jfp && jfp->type != TRIPI_JSON_NULL && (jfp->type != TRIPI_JSON_NUMBER || jfp->v.num != 0.0)) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "frequency_penalty", "non-zero frequency_penalty is not supported");
        return;
    }
    const TriPiJson *jmod = tripi_json_get(j, "modalities");
    if (jmod && jmod->type != TRIPI_JSON_NULL) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "modalities", "modalities is not supported");
        return;
    }
    const TriPiJson *jaud = tripi_json_get(j, "audio");
    if (jaud && jaud->type != TRIPI_JSON_NULL) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "audio", "audio is not supported");
        return;
    }
    const TriPiJson *jpred = tripi_json_get(j, "prediction");
    if (jpred && jpred->type != TRIPI_JSON_NULL) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "prediction", "prediction is not supported");
        return;
    }
    const TriPiJson *jbo = tripi_json_get(j, "best_of");
    if (jbo && jbo->type != TRIPI_JSON_NULL) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "best_of", "best_of is not supported");
        return;
    }
    const TriPiJson *jecho = tripi_json_get(j, "echo");
    if (jecho && jecho->type == TRIPI_JSON_BOOL && jecho->v.b) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "echo", "echo is not supported");
        return;
    }
    const TriPiJson *jsfx = tripi_json_get(j, "suffix");
    if (jsfx && jsfx->type == TRIPI_JSON_STRING && jsfx->v.str.len > 0) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "suffix", "suffix is not supported");
        return;
    }

    /* S1: Parse optional tripi_priority & tripi_queue_timeout_ms before acquiring model */
    TriPiSchedPriority sched_prio = TRIPI_PRIO_NORMAL;
    uint32_t sched_timeout_ms = 0u;
    {
        char sc_err[192] = {0};
        if (tripi_server_models_parse_sched_controls(j, &sched_prio, &sched_timeout_ms,
                                                     sc_err, sizeof(sc_err)) != 0) {
            tripi_json_free(j);
            (void)send_http_error(conn, 400, "Bad Request",
                                  sc_err[0] ? sc_err : "invalid queue control parameters");
            return;
        }
    }

    bool stream        = tripi_json_get_bool(j, "stream", false);
    bool include_usage = true;
    const TriPiJson *jso = tripi_json_get(j, "stream_options");
    if (jso && jso->type == TRIPI_JSON_OBJECT && tripi_json_get(jso, "include_usage")) {
        include_usage = tripi_json_get_bool(jso, "include_usage", true);
    }
    const TriPiJson *jtools           = tripi_json_get(j, "tools");
    const TriPiJson *jresponse_format = tripi_json_get(j, "response_format");

    const TriPiJson *juse_rec = tripi_json_get(j, "use_recall");
    bool use_recall_explicit  = (juse_rec && juse_rec->type == TRIPI_JSON_BOOL);
    bool use_recall_req       = use_recall_explicit ? juse_rec->v.b : false;

    TriPiRecallBudgetMode budget_mode = TRIPI_RECALL_BUDGET_AUTO;
    bool budget_mode_explicit = false;
    const TriPiJson *jrbm = tripi_json_get(j, "recall_budget_mode");
    if (jrbm && jrbm->type != TRIPI_JSON_NULL) {
        const char *rbm_s = NULL;
        size_t rbm_len = 0u;
        if (!json_str_clean(jrbm, &rbm_s, &rbm_len) || rbm_len == 0u ||
            tripi_recall_budget_mode_parse(rbm_s, &budget_mode) != 0) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "recall_budget_mode",
                                        "recall_budget_mode must be auto, skip, compact, medium, or full");
            return;
        }
        budget_mode_explicit = true;
    }

    bool include_stats = tripi_json_get_bool(j, "include_tripi_stats", srv->default_include_stats);
    bool pin_ckpt      = tripi_json_get_bool(j, "pin_prefix", false);
    const char *conv_id = "";
    size_t conv_id_len = 0;
    const TriPiJson *jconv = tripi_json_get(j, "conversation_id");
    if (jconv && jconv->type != TRIPI_JSON_NULL && !json_str_clean(jconv, &conv_id, &conv_id_len)) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "conversation_id",
                                    "conversation_id must be a string without embedded NUL bytes");
        return;
    }
    bool archive_opt_out = false;
    {
        const TriPiJson *jaoo = tripi_json_get(j, "archive_opt_out");
        if (jaoo && jaoo->type != TRIPI_JSON_NULL) {
            if (jaoo->type != TRIPI_JSON_BOOL) {
                tripi_json_free(j);
                (void)send_http_error_param(conn, 400, "Bad Request", "archive_opt_out",
                                            "archive_opt_out must be a boolean");
                return;
            }
            archive_opt_out = jaoo->v.b;
        }
    }
    const char *tenant_js = "";
    size_t tenant_js_len = 0;
    const TriPiJson *jten = tripi_json_get(j, "tenant_id");
    if (jten && jten->type != TRIPI_JSON_NULL && !json_str_clean(jten, &tenant_js, &tenant_js_len)) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "tenant_id",
                                    "tenant_id must be a string without embedded NUL bytes");
        return;
    }

    /* H2: Resolve authenticated tenant & enforce scoped conflict checks (403/400) BEFORE model load */
    char eff_tenant[64];
    int ten_status = 400;
    char ten_err[192] = {0};
    if (server_resolve_tenant_http(srv, conn, req, tenant_js, tenant_js_len,
                                   eff_tenant, sizeof(eff_tenant),
                                   &ten_status, ten_err, sizeof(ten_err)) != 0) {
        tripi_json_free(j);
        const char *st_txt = (ten_status == 403) ? "Forbidden"
                           : (ten_status == 401) ? "Unauthorized" : "Bad Request";
        (void)send_http_error_param(conn, ten_status, st_txt, "tenant_id",
                                    ten_err[0] ? ten_err : "invalid tenant_id");
        return;
    }
    if (conv_id_len >= sizeof(((TriPiPrefixIdentity *)0)->conversation_id)) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "conversation_id",
                                    "conversation_id exceeds maximum length of 127 bytes");
        return;
    }

    /* H2: Per-request scoped-mode recall isolation guard (403 on explicit; suppress auto) */
    bool explicit_recall_pos = (use_recall_explicit && use_recall_req) ||
                               (budget_mode_explicit && budget_mode != TRIPI_RECALL_BUDGET_AUTO &&
                                budget_mode != TRIPI_RECALL_BUDGET_SKIP);
    bool auto_recall_elig    = (!use_recall_explicit && !(budget_mode_explicit && budget_mode == TRIPI_RECALL_BUDGET_SKIP) &&
                                srv->recall_auto && srv->recall != NULL);
    bool eff_should_recall   = false;
    int  rec_http_status     = 200;
    char rec_err[192]        = {0};
    if (tripi_auth_check_recall_request(
            &srv->auth,
            (rctx && rctx->has_principal) ? &rctx->principal : NULL,
            explicit_recall_pos, auto_recall_elig,
            &eff_should_recall, &rec_http_status, rec_err, sizeof(rec_err)) != 0) {
        tripi_json_free(j);
        (void)send_http_error(conn, rec_http_status,
                              (rec_http_status == 403) ? "Forbidden" : "Internal Server Error",
                              rec_err[0] ? rec_err : "recall forbidden in scoped mode");
        return;
    }
    bool recall_auto_trig = (!explicit_recall_pos && eff_should_recall);

    /* S5: Resolve requested model + role compatibility & acquire generation-checked lease
     * BEFORE reading any model-specific defaults, caches, tokenizer, or scheduler! */
    TriPiModelLease mlease;
    memset(&mlease, 0, sizeof(mlease));
    int mhttp = 500;
    char merr_res[256] = {0};
    if (tripi_server_models_resolve_and_acquire(
            srv->models, (req_model && req_model[0]) ? req_model : NULL,
            is_chat ? TRIPI_SRV_OP_CHAT : TRIPI_SRV_OP_COMPLETION,
            false, &mlease, &mhttp, merr_res, sizeof(merr_res)) != TRIPI_SRV_MODELS_OK) {
        tripi_json_free(j);
        (void)send_http_error_ex(conn, mhttp, NULL, (mhttp == 503) ? 1 : 0, "model",
                                 merr_res[0] ? merr_res : "model unavailable");
        return;
    }
    TriPiModelRuntime *rt = tripi_server_models_lease_runtime(&mlease);
    if (!rt || !rt->eng || !rt->sched || !rt->tok) {
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_json_free(j);
        (void)send_http_error(conn, 503, "Service Unavailable", "model runtime not ready");
        return;
    }
    if (mguard) tripi_metrics_guard_set_model(mguard, rt->model_id);

    TriPiGenParams gp = rt->default_gp;
    {
        int64_t ctx_cap = (rt->info.tmax > 0) ? (int64_t)rt->info.tmax : (int64_t)1048576;
        int64_t hard_cap = (int64_t)INT_MAX - 64;
        if (ctx_cap > hard_cap) ctx_cap = hard_cap;
        const TriPiJson *jmt = tripi_json_get(j, "max_tokens");
        const TriPiJson *jmct = tripi_json_get(j, "max_completion_tokens");
        const TriPiJson *jlim = (jmt && jmt->type != TRIPI_JSON_NULL) ? jmt
                              : ((jmct && jmct->type != TRIPI_JSON_NULL) ? jmct : NULL);
        const char *lim_param = (jmt && jmt->type != TRIPI_JSON_NULL) ? "max_tokens" : "max_completion_tokens";
        if (jlim) {
            if (jlim->type != TRIPI_JSON_NUMBER || !isfinite(jlim->v.num) ||
                jlim->v.num < 1.0 || jlim->v.num > (double)ctx_cap ||
                floor(jlim->v.num) != jlim->v.num) {
                (void)tripi_server_models_release_lease(srv->models, &mlease);
                tripi_json_free(j);
                (void)send_http_error_param(conn, 400, "Bad Request", lim_param,
                                            "token limit must be an integer between 1 and model max context");
                return;
            }
            gp.max_new = (int)(int64_t)jlim->v.num;
        }
    }
    gp.temperature    = (float)tripi_json_get_num(j, "temperature", gp.temperature);
    gp.top_k          = (int)tripi_json_get_i64(j, "top_k", gp.top_k);
    gp.top_p          = (float)tripi_json_get_num(j, "top_p", gp.top_p);
    gp.repeat_penalty = (float)tripi_json_get_num(j, "repeat_penalty", gp.repeat_penalty);
    if (tripi_json_get(j, "seed")) gp.seed = (uint64_t)tripi_json_get_i64(j, "seed", (int64_t)gp.seed);

    /* Optional Tier 2 #8 MKKV v1/v2 page payload (model-scoped cache!) */
    uint8_t *mkkv_blob = NULL;
    TriPiMkkvCacheEntry *mkkv_ref = NULL;
    size_t   mkkv_len  = 0;
    int32_t  mkkv_pos_offset = 0;
    uint32_t mkkv_n_tokens   = 0;
    const char *mkkv_handle_str = NULL;
    const TriPiJson *jmkkv   = tripi_json_get(j, "mongrel_kv_v2_b64");
    const TriPiJson *jhandle = tripi_json_get(j, "mongrel_kv_page_handle");
    bool has_jmkkv   = (jmkkv && jmkkv->type != TRIPI_JSON_NULL);
    bool has_jhandle = (jhandle && jhandle->type != TRIPI_JSON_NULL);
    if (has_jmkkv && has_jhandle) {
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_page_handle",
                                    "cannot specify both mongrel_kv_v2_b64 and mongrel_kv_page_handle");
        return;
    }
    if (has_jmkkv || has_jhandle) {
        if (!rt->supports_mkkv || rt->info.family != TRIPI_FAMILY_GEMMA4 || rt->info.global_kv_ring <= 0) {
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request",
                                        has_jhandle ? "mongrel_kv_page_handle" : "mongrel_kv_v2_b64",
                                        "server does not support mongrel_kv_v2 injection on this model");
            return;
        }
        const TriPiJson *jpoff = tripi_json_get(j, "mongrel_kv_pos_offset");
        if (jpoff && jpoff->type != TRIPI_JSON_NULL) {
            if (jpoff->type != TRIPI_JSON_NUMBER || !isfinite(jpoff->v.num) ||
                jpoff->v.num < 0.0 || jpoff->v.num > 1e9 ||
                (double)(int32_t)jpoff->v.num != jpoff->v.num) {
                (void)tripi_server_models_release_lease(srv->models, &mlease);
                tripi_json_free(j);
                (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_pos_offset",
                                            "mongrel_kv_pos_offset must be a non-negative integer");
                return;
            }
            mkkv_pos_offset = (int32_t)jpoff->v.num;
        }
    }
    if (has_jhandle) {
        size_t hlen = 0;
        if (!rt->mkkv_cache || !json_str_clean(jhandle, &mkkv_handle_str, &hlen) ||
            !tripi_mkkv_cache_handle_valid(mkkv_handle_str)) {
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_page_handle",
                                        "invalid mongrel_kv_page_handle");
            return;
        }
    } else if (has_jmkkv) {
        if (jmkkv->type != TRIPI_JSON_STRING || !jmkkv->v.str.s || jmkkv->v.str.len == 0) {
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_v2_b64",
                                        "mongrel_kv_v2_b64 must be a non-empty base64 string");
            return;
        }
        if (tripi_base64_decode(jmkkv->v.str.s, jmkkv->v.str.len, &mkkv_blob, &mkkv_len) != 0) {
            free(mkkv_blob);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_v2_b64",
                                        "invalid base64 payload in mongrel_kv_v2_b64");
            return;
        }
        TriPiMkkvParsed mp;
        char merr[256] = {0};
        const TriPiGemma4Runner *g4r = tripi_engine_gemma4_runner(rt->eng);
        if (tripi_mkkv_parse(mkkv_blob, mkkv_len, &mp, merr, sizeof(merr)) != 0 ||
            tripi_mkkv_validate_numeric_at_offset(
                &mp, mkkv_pos_offset,
                tripi_gemma4_global_rope_dim(g4r),
                tripi_gemma4_rope_theta_global(g4r),
                merr, sizeof(merr)) != 0) {
            free(mkkv_blob);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_v2_b64",
                                        merr[0] ? merr : "invalid MKKV v1/v2 payload");
            return;
        }
        mkkv_n_tokens = mp.n_tokens;
    }
    const bool has_mkkv = (has_jhandle || mkkv_blob != NULL);

    /* P1: Lower OpenAI JSON into protocol-neutral immutable TriPiPromptRequest */
    TriPiPromptRequest preq;
    char perr[256] = {0};
    if (tripi_prompt_from_openai_json(j, is_chat, &preq, perr, sizeof(perr)) != 0) {
        free(mkkv_blob);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", perr[0] ? perr : "invalid prompt request");
        return;
    }

    TriPiMmPrepared mprep;
    memset(&mprep, 0, sizeof(mprep));
    char mm_err[256] = {0};
    if (is_chat && preq.jmsgs && tripi_mm_messages_have_media(preq.jmsgs)) {
        if (has_mkkv) {
            tripi_prompt_req_free_owned(&preq);
            free(mkkv_blob);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request",
                                        has_jhandle ? "mongrel_kv_page_handle" : "mongrel_kv_v2_b64",
                                        "mongrel_kv_v2 cannot be combined with multimodal media");
            return;
        }
        if (!rt->mm) {
            tripi_prompt_req_free_owned(&preq);
            free(mkkv_blob);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_json_free(j);
            (void)send_http_error(conn, 400, "Bad Request",
                                  "multimodal input received, but selected model has no --mmproj vision projector");
            return;
        }
        MmPrepExclCtx mctx_mm = { rt->mm, preq.jmsgs, rt->info.H, &mprep, mm_err, sizeof(mm_err) };
        const char *mm_conc_env = getenv("TRIPI_MM_CONCURRENT");
        bool allow_mm_conc = (!rt->info.has_gpu_head) &&
                             (!mm_conc_env || !mm_conc_env[0] || atoi(mm_conc_env) != 0);
        int mrc;
        if (allow_mm_conc) {
            pthread_mutex_lock(&rt->mm_mu);
            mrc = mm_prepare_excl_fn(&mctx_mm);
            pthread_mutex_unlock(&rt->mm_mu);
        } else {
            mrc = tripi_scheduler_run_exclusive(rt->sched, mm_prepare_excl_fn, &mctx_mm);
        }
        if (mrc != 0) {
            tripi_prompt_req_free_owned(&preq);
            tripi_mm_prepared_free(&mprep);
            free(mkkv_blob);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_json_free(j);
            (void)send_http_error(conn, 400, "Bad Request", mm_err[0] ? mm_err : "multimodal preprocessing failed");
            return;
        }
        preq.precomputed_mm = &mprep;
    }

    preq.max_new         = gp.max_new;
    preq.has_mkkv        = has_mkkv;
    preq.tenant_id       = eff_tenant;
    preq.conversation_id = conv_id;
    preq.prefix_cache    = &rt->prefix_cache;
    if (!preq.tool_parser_explicit) {
        preq.tool_parser = rt->tool_parser;
    }

    TriPiPromptModelCtx pmctx;
    server_fill_prompt_model_ctx(rt, &pmctx);

    /* R6: Opt-in pre-merge automatic MKKV page routing (runs BEFORE merging recall text;
     * strictly OFF by default, zero behavior change unless --mkkv-auto-route[-shadow]). */
    TriPiMkkvRouteDecision mkkv_auto_dec;
    TriPiMkkvRouteBinding  mkkv_auto_bind;
    memset(&mkkv_auto_dec, 0, sizeof(mkkv_auto_dec));
    mkkv_auto_dec.fallback_to_text = true;
    memset(&mkkv_auto_bind, 0, sizeof(mkkv_auto_bind));
    if (is_chat && srv->mkkv_router && !has_mkkv && !mprep.has_media) {
        server_try_mkkv_auto_route(
            srv, rt, &pmctx, &preq, preq.jmsgs, eff_tenant, gp.max_new,
            has_mkkv, mprep.has_media,
            (use_recall_explicit && !use_recall_req), eff_should_recall,
            &mkkv_auto_dec, &mkkv_auto_bind);
    }
    const bool has_auto_mkkv = (mkkv_auto_dec.use_mkkv && mkkv_auto_bind.page_ref != NULL);
    const bool eff_has_mkkv  = (has_mkkv || has_auto_mkkv);
    if (has_auto_mkkv) {
        preq.has_mkkv = true;
    }

    ServerRecallInjectResult rres;
    ServerRecallPromptCtx    rcb_ctx;
    memset(&rres, 0, sizeof(rres));
    memset(&rcb_ctx, 0, sizeof(rcb_ctx));
    if (is_chat && srv->recall && !mprep.has_media && eff_should_recall && !mkkv_auto_dec.skip_recall_text_merge) {
        server_prepare_recall_for_json_msgs(
            srv, rt, &preq, preq.jmsgs, gp.max_new,
            use_recall_explicit, use_recall_req, recall_auto_trig,
            budget_mode, budget_mode_explicit,
            mguard, &rcb_ctx, &rres);
    } else {
        preq.use_recall_explicit = true;
        preq.use_recall          = false;
    }

    TriPiPromptPrepared prep;
    memset(&prep, 0, sizeof(prep));
    int prc_prep = tripi_prompt_prepare(&pmctx, &preq, &prep, perr, sizeof(perr));
    server_recall_prompt_ctx_free(&rcb_ctx);
    tripi_prompt_req_free_owned(&preq);

    if (prc_prep != 0) {
        tripi_mkkv_route_binding_release(&mkkv_auto_bind);
        tripi_prompt_prepared_free(&prep);
        tripi_mm_prepared_free(&mprep);
        free(mkkv_blob);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", perr[0] ? perr : "failed to prepare prompt");
        return;
    }

    gp.max_new = prep.clamped_max_new;
    tripi_prompt_apply_to_gen_params(&prep, &gp);

    TriPiReqOptions req_opts;
    tripi_req_opts_init_default(&req_opts);
    if (tripi_prompt_apply_to_req_opts(&prep, &req_opts) != 0 ||
        (rt->adapter_digest[0] && tripi_req_opts_add_adapter(&req_opts, rt->adapter_digest, 1.0f) != 0)) {
        tripi_mkkv_route_binding_release(&mkkv_auto_bind);
        tripi_req_opts_destroy(&req_opts);
        tripi_prompt_prepared_free(&prep);
        tripi_mm_prepared_free(&mprep);
        free(mkkv_blob);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_json_free(j);
        (void)send_http_error(conn, 500, "Internal Server Error", "out of memory building request options");
        return;
    }

    pthread_mutex_lock(&srv->stat_mu);
    uint64_t seq = ++srv->req_seq;
    pthread_mutex_unlock(&srv->stat_mu);

    char req_id[64];
    snprintf(req_id, sizeof(req_id), "%s-%llu", is_chat ? "chatcmpl" : "cmpl", (unsigned long long)seq);
    long created = (long)time(NULL);

    if (has_mkkv) {
        if (mprep.has_media) {
            tripi_req_opts_destroy(&req_opts);
            tripi_prompt_prepared_free(&prep);
            free(mkkv_blob);
            tripi_mm_prepared_free(&mprep);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_v2_b64",
                                        "mongrel_kv_v2_b64 cannot be combined with multimodal media");
            return;
        }
        if (has_jhandle) {
            mkkv_ref = tripi_mkkv_cache_get_ref(rt->mkkv_cache, eff_tenant, mkkv_handle_str);
            if (!mkkv_ref) {
                tripi_req_opts_destroy(&req_opts);
                tripi_prompt_prepared_free(&prep);
                free(mkkv_blob);
                tripi_mm_prepared_free(&mprep);
                (void)tripi_server_models_release_lease(srv->models, &mlease);
                tripi_json_free(j);
                (void)send_http_error_param(conn, 404, "Not Found", "mongrel_kv_page_handle",
                                            "resident MKKV page handle not found for tenant and model");
                return;
            }
            if (mkkv_pos_offset > 0) {
                TriPiMkkvParsed rmp;
                char rmerr[256] = {0};
                const TriPiGemma4Runner *g4r = tripi_engine_gemma4_runner(rt->eng);
                if (mkkv_ref->has_local ||
                    tripi_mkkv_parse(mkkv_ref->blob, mkkv_ref->len, &rmp, rmerr, sizeof(rmerr)) != 0 ||
                    tripi_mkkv_validate_numeric_at_offset(
                        &rmp, mkkv_pos_offset,
                        tripi_gemma4_global_rope_dim(g4r),
                        tripi_gemma4_rope_theta_global(g4r),
                        rmerr, sizeof(rmerr)) != 0) {
                    tripi_mkkv_cache_release(rt->mkkv_cache, mkkv_ref);
                    tripi_req_opts_destroy(&req_opts);
                    tripi_prompt_prepared_free(&prep);
                    free(mkkv_blob);
                    tripi_mm_prepared_free(&mprep);
                    (void)tripi_server_models_release_lease(srv->models, &mlease);
                    tripi_json_free(j);
                    (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_pos_offset",
                                                rmerr[0] ? rmerr : "nonzero mongrel_kv_pos_offset unsupported on scope with local SWA layers");
                    return;
                }
            }
            mkkv_len      = mkkv_ref->len;
            mkkv_n_tokens = mkkv_ref->n_tokens;
        }
        int32_t win_lim = (rt->info.global_kv_window > 0) ? rt->info.global_kv_window : rt->info.global_kv_ring;
        if ((uint64_t)mkkv_pos_offset + (uint64_t)mkkv_n_tokens + (uint64_t)prep.n_prompt > (uint64_t)win_lim ||
            (uint64_t)mkkv_pos_offset + (uint64_t)mkkv_n_tokens + (uint64_t)prep.n_prompt >= (uint64_t)rt->info.global_kv_ring) {
            tripi_mkkv_cache_release(rt->mkkv_cache, mkkv_ref);
            tripi_req_opts_destroy(&req_opts);
            tripi_prompt_prepared_free(&prep);
            free(mkkv_blob);
            tripi_mm_prepared_free(&mprep);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_v2_b64",
                                        "injected KV tokens + prompt tokens exceed global KV ring/window");
            return;
        }
    }

    /* H2: Acquire shared per-tenant quota BEFORE scheduler submission (429 + Retry-After) */
    if (rctx && rctx->has_principal) {
        TriPiAuthQuotaResult qres;
        uint64_t reserve = (uint64_t)(prep.n_prompt > 0 ? prep.n_prompt : 0) +
                           (uint64_t)(gp.max_new > 0 ? gp.max_new : 0);
        if (tripi_auth_quota_acquire_for_route(&srv->auth, TRIPI_AUTH_ROUTE_INFERENCE,
                                               &rctx->principal, reserve,
                                               &rctx->quota_lease, &qres) != TRIPI_AUTH_QUOTA_OK) {
            tripi_mkkv_route_binding_release(&mkkv_auto_bind);
            tripi_mkkv_cache_release(rt->mkkv_cache, mkkv_ref);
            tripi_req_opts_destroy(&req_opts);
            tripi_prompt_prepared_free(&prep);
            free(mkkv_blob);
            tripi_mm_prepared_free(&mprep);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_json_free(j);
            tripi_metrics_inc_queue_rejection(srv->metrics, TRIPI_METRICS_QREJECT_TENANT_LIMIT);
            tripi_server_models_note_queue_rejection(srv->models, mlease.entry_index, false);
            if (mguard) {
                TriPiMetricsInferResult rej = { .outcome = TRIPI_METRICS_INFER_REJECTED };
                (void)tripi_metrics_guard_on_infer_complete(mguard, &rej);
            }
            send_quota_denied_openai(conn, &qres);
            return;
        }
    }

    const uint8_t *mkkv_src = mkkv_blob ? mkkv_blob : (mkkv_ref ? mkkv_ref->blob : NULL);

    /* Build full split-prefix checkpoint identity via P1 + S1 fairness/deadline fields */
    TriPiSchedSubmit sub;
    memset(&sub, 0, sizeof(sub));
    sub.prompt_ids           = prep.prompt_ids;
    sub.prompt_embeds        = prep.prompt_embeds;
    sub.n_prompt             = prep.n_prompt;
    sub.prefix_len           = eff_has_mkkv ? 0 : prep.prefix_len;
    sub.pin_checkpoint       = eff_has_mkkv ? false : pin_ckpt;
    sub.save_turn_checkpoint = (!eff_has_mkkv && is_chat && !mprep.has_media && prep.prefix_len >= 16);
    sub.stream               = stream;
    sub.gp                   = gp;
    sub.opts                 = &req_opts;
    sub.mkkv_v2_blob         = mkkv_src;
    sub.mkkv_v2_len          = mkkv_len;
    sub.mkkv_pos_offset      = mkkv_pos_offset;
    sub.literal_hint_ids     = prep.literal_hint_ids;
    sub.literal_hint_len     = prep.literal_hint_len;
    sub.priority             = sched_prio;
    sub.queue_timeout_ms     = sched_timeout_ms;
    sub.tenant_id            = eff_tenant;
    if (mkkv_ref) {
        sub.mkkv_v2_ref         = mkkv_ref;
        sub.mkkv_v2_ref_ctx     = rt->mkkv_cache;
        sub.mkkv_v2_ref_release = mkkv_cache_release_cb;
    } else if (has_auto_mkkv) {
        /* R6: Replace only the proven zero-offset prefix, feeding remaining tail tokens */
        if (mkkv_auto_dec.replaced_prefix_tokens > 0u &&
            (uint64_t)mkkv_auto_dec.replaced_prefix_tokens < (uint64_t)prep.n_prompt) {
            sub.prompt_ids = prep.prompt_ids + mkkv_auto_dec.replaced_prefix_tokens;
            sub.n_prompt   = prep.n_prompt - (int32_t)mkkv_auto_dec.replaced_prefix_tokens;
        }
        (void)tripi_mkkv_route_binding_apply_submit(&mkkv_auto_bind, &sub, &req_opts);
    }
    tripi_prompt_fill_prefix_identity(&prep, &sub.prefix_id);
    if (mprep.has_media) {
        snprintf(sub.prefix_id.media_digest, sizeof(sub.prefix_id.media_digest), "%s", mprep.media_digest);
    }

    uint64_t t_enq_ns = tripi_metrics_now_mono_ns();
    if (mguard) tripi_metrics_guard_on_enqueue_at_ns(mguard, t_enq_ns);

    TriPiSchedSubmitStatus sub_st = TRIPI_SCHED_OK;
    TriPiSchedReq *sreq = tripi_scheduler_submit_ex(rt->sched, &sub, &sub_st);
    if (has_auto_mkkv) {
        tripi_mkkv_route_binding_on_submit_result(&mkkv_auto_bind, sreq != NULL);
    } else if (!sreq && mkkv_ref) {
        tripi_mkkv_cache_release(rt->mkkv_cache, mkkv_ref);
    }
    tripi_req_opts_destroy(&req_opts);
    free(mkkv_blob);

    if (!sreq) {
        int retry_after = 0;
        TriPiMetricsQueueRejectReason qrej = TRIPI_METRICS_QREJECT_SHUTDOWN;
        bool is_to = false;
        const char *st_txt = NULL;
        const char *emsg = NULL;
        int http_code = tripi_server_models_sched_submit_http_error(
            sub_st, &retry_after, &qrej, &is_to, &st_txt, &emsg);
        if (rctx && tripi_auth_quota_lease_is_active(&rctx->quota_lease)) {
            (void)tripi_auth_quota_reconcile(&rctx->quota_lease, 0u, 0u);
            (void)tripi_auth_quota_release(&rctx->quota_lease);
        }
        if (is_to) tripi_metrics_inc_queue_timeout(srv->metrics);
        else       tripi_metrics_inc_queue_rejection(srv->metrics, qrej);
        tripi_server_models_note_queue_rejection(srv->models, mlease.entry_index, is_to);
        tripi_server_models_note_runtime_stats(srv->models, mlease.entry_index, rt, srv->metrics);
        if (mguard) {
            TriPiMetricsInferResult rej = {
                .outcome = is_to ? TRIPI_METRICS_INFER_TIMEOUT : TRIPI_METRICS_INFER_REJECTED
            };
            (void)tripi_metrics_guard_on_infer_complete(mguard, &rej);
        }
        tripi_prompt_prepared_free(&prep);
        tripi_mm_prepared_free(&mprep);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_json_free(j);
        pthread_mutex_lock(&srv->stat_mu);
        srv->req_err++;
        pthread_mutex_unlock(&srv->stat_mu);
        (void)send_http_error_ex(conn, http_code, st_txt, retry_after, NULL, emsg);
        return;
    }

    uint64_t active_reg_id = tripi_server_models_register_active_req(srv->models, sreq);
    TriPiGenStats st;
    memset(&st, 0, sizeof(st));

    if (stream) {
        if (mguard) {
            uint64_t t_adm = tripi_metrics_now_mono_ns();
            tripi_metrics_guard_on_admit_at_ns(mguard, t_adm);
            tripi_metrics_guard_on_prefill_start_at_ns(mguard, t_adm);
        }
        bool disconnected = false;
        int prc = pump_sse_nonblocking(conn, sreq, req_id, rt->model_id, created, is_chat,
                                       include_stats, include_usage, &prep, jresponse_format, seq,
                                       &mprep, &rres, mguard, &st, &disconnected);
        if (disconnected && !tripi_sched_req_is_done(sreq)) {
            if (rctx && tripi_auth_quota_lease_is_active(&rctx->quota_lease)) {
                (void)tripi_auth_quota_reconcile(&rctx->quota_lease, 0u, 0u);
                (void)tripi_auth_quota_release(&rctx->quota_lease);
            }
            server_record_infer_complete_sync(mguard, t_enq_ns, false, true, false, 0, &st);
            tripi_prompt_prepared_free(&prep);
            tripi_mm_prepared_free(&mprep);
            tripi_json_free(j);
            pthread_mutex_lock(&srv->stat_mu);
            srv->req_err++;
            pthread_mutex_unlock(&srv->stat_mu);
            /* S5: Retain operation & lease ownership until scheduler completion! */
            if (tripi_server_models_detach_cancelled_op(
                    srv->models, &mlease, sreq, active_reg_id,
                    "client_disconnect", NULL, NULL) == 0) {
                return;
            }
            (void)tripi_sched_req_wait_done(sreq, NULL, NULL, &st);
            tripi_server_models_unregister_active_req(srv->models, active_reg_id);
            tripi_sched_req_release(sreq);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            return;
        }
        bool was_canc = tripi_sched_req_was_cancelled(sreq);
        bool was_to   = tripi_sched_req_was_timed_out(sreq);
        int cached_s  = tripi_sched_req_cached_tokens(sreq);
        if (was_to) {
            tripi_metrics_inc_queue_timeout(srv->metrics);
            tripi_server_models_note_queue_rejection(srv->models, mlease.entry_index, true);
        }
        tripi_server_models_unregister_active_req(srv->models, active_reg_id);
        tripi_sched_req_release(sreq);
        tripi_server_models_note_runtime_stats(srv->models, mlease.entry_index, rt, srv->metrics);

        if (rctx && tripi_auth_quota_lease_is_active(&rctx->quota_lease)) {
            (void)tripi_auth_quota_reconcile(&rctx->quota_lease,
                                             st.prompt_tokens > 0 ? (uint64_t)st.prompt_tokens : 0u,
                                             st.generated_tokens > 0 ? (uint64_t)st.generated_tokens : 0u);
            (void)tripi_auth_quota_release(&rctx->quota_lease);
        }
        server_record_infer_complete_sync(mguard, t_enq_ns, prc == 0, was_canc, was_to, cached_s, &st);
        if (prc == 0 && st.prefill_s > 0.0) {
            int32_t uncached = (st.prompt_tokens > cached_s) ? (st.prompt_tokens - cached_s) : st.prompt_tokens;
            if (uncached > 0) {
                tripi_recall_arbiter_observe_prefill(srv->arbiter, rt->model_id, uncached, st.prefill_s * 1e3);
            }
        }
        if (prc == 0 && !was_canc && !was_to && is_chat && srv->episodic) {
            int32_t eff_ctx = (rt->info.effective_context_window > 0)
                            ? rt->info.effective_context_window : rt->info.tmax;
            server_episodic_capture_chat_commit(
                srv, eff_tenant, conv_id, archive_opt_out,
                tripi_json_get(j, "messages"), NULL, 0u, st.prompt_tokens, eff_ctx);
        }
        tripi_prompt_prepared_free(&prep);
        tripi_mm_prepared_free(&mprep);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_json_free(j);
        pthread_mutex_lock(&srv->stat_mu);
        if (prc == 0) {
            srv->req_ok++;
            srv->prompt_toks_total += (uint64_t)st.prompt_tokens;
            srv->gen_toks_total    += (uint64_t)st.generated_tokens;
            srv->sum_pp_tps        += st.pp_tps;
            srv->sum_dec_tps       += st.decode_tps;
            srv->infer_runs++;
        } else {
            srv->req_err++;
        }
        pthread_mutex_unlock(&srv->stat_mu);
        return;
    }

    int32_t *gen_ids = NULL;
    int n_gen = 0;
    int rc = tripi_sched_req_wait_done(sreq, &gen_ids, &n_gen, &st);
    bool was_canc   = tripi_sched_req_was_cancelled(sreq);
    bool was_to     = tripi_sched_req_was_timed_out(sreq);
    bool prefix_hit = tripi_sched_req_was_prefix_hit(sreq);
    int cached      = tripi_sched_req_cached_tokens(sreq);
    bool mkkv_injected = tripi_sched_req_was_mkkv_injected(sreq);
    int mkkv_toks      = tripi_sched_req_mkkv_tokens(sreq);
    double mkkv_dq_ms  = tripi_sched_req_mkkv_dequant_ms(sreq);
    double mkkv_inj_ms = tripi_sched_req_mkkv_inject_ms(sreq);
    if (was_to) {
        tripi_metrics_inc_queue_timeout(srv->metrics);
        tripi_server_models_note_queue_rejection(srv->models, mlease.entry_index, true);
    }
    tripi_server_models_unregister_active_req(srv->models, active_reg_id);
    tripi_sched_req_release(sreq);
    tripi_server_models_note_runtime_stats(srv->models, mlease.entry_index, rt, srv->metrics);

    if (rctx && tripi_auth_quota_lease_is_active(&rctx->quota_lease)) {
        (void)tripi_auth_quota_reconcile(&rctx->quota_lease,
                                         st.prompt_tokens > 0 ? (uint64_t)st.prompt_tokens : 0u,
                                         st.generated_tokens > 0 ? (uint64_t)st.generated_tokens : 0u);
        (void)tripi_auth_quota_release(&rctx->quota_lease);
    }
    server_record_infer_complete_sync(mguard, t_enq_ns, rc == 0,
                                      was_canc || rc == -ECANCELED, was_to, cached, &st);

    if (rc != 0) {
        tripi_prompt_prepared_free(&prep);
        tripi_mm_prepared_free(&mprep);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_json_free(j);
        free(gen_ids);
        pthread_mutex_lock(&srv->stat_mu);
        srv->req_err++;
        pthread_mutex_unlock(&srv->stat_mu);
        if (was_to) {
            (void)send_http_error_ex(conn, 408, "Request Timeout", 0, NULL,
                                     "request timed out waiting in scheduler queue");
        } else if (was_canc || rc == -ECANCELED) {
            (void)send_http_error(conn, 503, "Service Unavailable", "inference request cancelled");
        } else {
            (void)send_http_error(conn, 500, "Internal Server Error", "inference generation failed");
        }
        return;
    }

    if (st.prefill_s > 0.0) {
        int32_t uncached = (st.prompt_tokens > cached) ? (st.prompt_tokens - cached) : st.prompt_tokens;
        if (uncached > 0) {
            tripi_recall_arbiter_observe_prefill(srv->arbiter, rt->model_id, uncached, st.prefill_s * 1e3);
        }
    }

    pthread_mutex_lock(&srv->stat_mu);
    srv->req_ok++;
    srv->prompt_toks_total += (uint64_t)st.prompt_tokens;
    srv->gen_toks_total    += (uint64_t)st.generated_tokens;
    srv->sum_pp_tps        += st.pp_tps;
    srv->sum_dec_tps       += st.decode_tps;
    srv->infer_runs++;
    pthread_mutex_unlock(&srv->stat_mu);

    /* Hold mlease through final text decode + model_id copy + media cleanup! */
    size_t text_len = 0;
    char *text = tripi_tok_decode(rt->tok, gen_ids, n_gen, true, &text_len);
    if (!text) { text = strdup(""); text_len = 0; }
    if (is_chat && srv->episodic) {
        int32_t eff_ctx = (rt->info.effective_context_window > 0)
                        ? rt->info.effective_context_window : rt->info.tmax;
        server_episodic_capture_chat_commit(
            srv, eff_tenant, conv_id, archive_opt_out,
            tripi_json_get(j, "messages"), text, text_len, st.prompt_tokens, eff_ctx);
    }
    char resp_model[TRIPI_CATALOG_ID_MAX_LEN + 1u];
    snprintf(resp_model, sizeof(resp_model), "%s", rt->model_id);

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, text_len + 512u);
    tripi_jb_puts(&jb, "{\"id\":");
    tripi_jb_cstr(&jb, req_id);
    tripi_jb_printf(&jb, ",\"object\":\"%s\",\"created\":%ld,\"model\":",
                    is_chat ? "chat.completion" : "text_completion", created);
    tripi_jb_cstr(&jb, resp_model);
    if (is_chat) {
        const char *raw_reason = st.finish_reason[0] ? st.finish_reason : "stop";
        int rf_mode = 0;
        const TriPiJson *rf_schema = rf_extract_schema(jresponse_format, &rf_mode);
        bool do_tool_parse = (prep.resolved_tool_parser != TRIPI_TOOL_PARSER_NONE) &&
                             (prep.parse_tools || prep.glimmer_mode);
        if (do_tool_parse) {
            TriPiToolParseResult tpres;
            memset(&tpres, 0, sizeof(tpres));
            (void)tripi_tools_parse_output_mode(text, text_len, jtools, seq,
                                                prep.max_tool_calls, prep.resolved_tool_parser, &tpres);
            if (prep.forced_tool_name[0]) {
                tripi_tools_keep_named_calls(&tpres, prep.forced_tool_name);
            }
            server_validate_strict_tools(&tpres, jtools);
            tripi_jb_puts(&jb, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
            if (tpres.content && tpres.content[0]) {
                tripi_jb_cstr(&jb, tpres.content);
            } else if (tpres.n_calls > 0) {
                tripi_jb_puts(&jb, "null");
            } else {
                tripi_jb_puts(&jb, "\"\"");
            }
            if (tpres.reasoning_content && tpres.reasoning_content[0]) {
                tripi_jb_puts(&jb, ",\"reasoning_content\":");
                tripi_jb_cstr(&jb, tpres.reasoning_content);
            }
            if (tpres.n_calls > 0) {
                tripi_jb_puts(&jb, ",\"tool_calls\":[");
                for (int ti = 0; ti < tpres.n_calls; ti++) {
                    if (ti > 0) tripi_jb_putc(&jb, ',');
                    tripi_jb_puts(&jb, "{\"id\":");
                    tripi_jb_cstr(&jb, tpres.calls[ti].id ? tpres.calls[ti].id : "");
                    tripi_jb_puts(&jb, ",\"type\":\"function\",\"function\":{\"name\":");
                    tripi_jb_cstr(&jb, tpres.calls[ti].name ? tpres.calls[ti].name : "");
                    tripi_jb_puts(&jb, ",\"arguments\":");
                    tripi_jb_cstr(&jb, tpres.calls[ti].arguments ? tpres.calls[ti].arguments : "{}");
                    tripi_jb_puts(&jb, "}}");
                }
                tripi_jb_putc(&jb, ']');
            }
            const char *fin_reason = (tpres.n_calls > 0 && strcmp(raw_reason, "length") != 0)
                                   ? "tool_calls" : raw_reason;
            if (rf_mode != 0 && strcmp(raw_reason, "length") != 0 &&
                tpres.content && tpres.content[0] &&
                !rf_validate_content(tpres.content, strlen(tpres.content), rf_mode, rf_schema)) {
                fin_reason = "content_filter";
            }
            tripi_jb_puts(&jb, "},\"finish_reason\":");
            tripi_jb_cstr(&jb, fin_reason);
            tripi_jb_puts(&jb, "}]");
            tripi_tool_parse_result_free(&tpres);
        } else {
            const char *rs = NULL, *as = NULL;
            size_t rl = 0, al = 0;
            split_thinking(text, text_len, &rs, &rl, &as, &al);
            tripi_jb_puts(&jb, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
            tripi_jb_str(&jb, as ? as : "", al);
            if (rs && rl > 0) {
                tripi_jb_puts(&jb, ",\"reasoning_content\":");
                tripi_jb_str(&jb, rs, rl);
            }
            const char *fin_reason = raw_reason;
            if (rf_mode != 0 && strcmp(raw_reason, "length") != 0 &&
                as && al > 0 && !rf_validate_content(as, al, rf_mode, rf_schema)) {
                fin_reason = "content_filter";
            }
            tripi_jb_puts(&jb, "},\"finish_reason\":");
            tripi_jb_cstr(&jb, fin_reason);
            tripi_jb_puts(&jb, "}]");
        }
    } else {
        tripi_jb_puts(&jb, ",\"choices\":[{\"index\":0,\"text\":");
        tripi_jb_str(&jb, text, text_len);
        tripi_jb_puts(&jb, ",\"finish_reason\":");
        tripi_jb_cstr(&jb, st.finish_reason[0] ? st.finish_reason : "stop");
        tripi_jb_puts(&jb, "}]");
    }
    tripi_prompt_prepared_free(&prep);
    tripi_json_free(j);
    tripi_jb_putc(&jb, ',');
    tripi_format_usage(&jb, st.prompt_tokens, st.generated_tokens, cached);
    if (mkkv_injected) {
        tripi_jb_puts(&jb, ",\"mongrel_kv_injected\":true");
    }
    if (include_stats) {
        tripi_jb_printf(&jb,
            ",\"tripi_stats\":{\"pp_tps\":%.2f,\"decode_tps\":%.2f,\"ttft_ms\":%.2f"
            ",\"toks_per_pass\":%.3f,\"prefix_hit\":%s",
            st.pp_tps, st.decode_tps, st.ttft_ms, st.toks_per_pass, prefix_hit ? "true" : "false");
        if (mkkv_injected) {
            tripi_jb_printf(&jb,
                ",\"mongrel_kv_injected\":true,\"mkkv_tokens\":%d"
                ",\"mkkv_dequant_ms\":%.2f,\"mkkv_inject_ms\":%.2f",
                mkkv_toks, mkkv_dq_ms, mkkv_inj_ms);
        }
        if (st.pld_l2_accepted > 0) {
            tripi_jb_printf(&jb, ",\"pld_l2_accepted\":%d", st.pld_l2_accepted);
        }
        if (mprep.has_media) {
            tripi_jb_printf(&jb,
                ",\"media_digest\":\"%s\",\"n_vis_tokens\":%d,\"n_images\":%d,\"n_video_frames\":%d"
                ",\"vpu_ms\":%.2f,\"vision_prep_ms\":%.2f,\"vision_encode_ms\":%.2f,\"used_vpu\":%s,\"vision_cache_hit\":%s",
                mprep.media_digest, mprep.n_vis_tokens, mprep.n_images, mprep.n_video_frames,
                mprep.vpu_ms, mprep.prep_ms, mprep.encode_ms,
                mprep.used_vpu ? "true" : "false", mprep.any_cache_hit ? "true" : "false");
        }
        jb_append_recall_stats(&jb, &rres);
        tripi_jb_putc(&jb, '}');
    }
    tripi_jb_putc(&jb, '}');
    char extra_hdr[600];
    extra_hdr[0] = '\0';
    if (rres.injected && rres.sources_csv[0]) {
        snprintf(extra_hdr, sizeof(extra_hdr), "X-TriPi-Recall-Sources: %s\r\n", rres.sources_csv);
    }
    tripi_mm_prepared_free(&mprep);
    (void)tripi_server_models_release_lease(srv->models, &mlease);
    if (mguard) tripi_metrics_guard_on_wire_chunk(mguard, jb.len);
    (void)send_http_json_ex(conn, 200, "OK", extra_hdr[0] ? extra_hdr : NULL, jb.buf, jb.len);
    tripi_jb_free(&jb);
    free(text);
    free(gen_ids);
}

typedef struct {
    TriPiModelRuntime  *rt;
    const char        **texts;
    size_t             *lens;
    int                 n_texts;
    TriPiDetectResult  *results;
    char                err[256];
} DetectExclCtx;

static int detect_exclusive_cb(void *ctx) {
    DetectExclCtx *d = (DetectExclCtx *)ctx;
    const char *prec_tag = d->rt->info.has_npu ? "npu-q4t"
                         : (d->rt->info.has_lora ? "lora-cpu" : "cpu");
    for (int i = 0; i < d->n_texts; i++) {
        if (tripi_detect_score_text(d->rt->eng, d->rt->det,
                                    d->texts[i], d->lens[i],
                                    prec_tag, &d->results[i],
                                    d->err, sizeof(d->err)) != 0) {
            return -1;
        }
    }
    return 0;
}

static void handle_detect(ServerState *srv, TriPiHttpConn *conn, const HttpReq *req) {
    if (req->body_len == 0 || !req->body) {
        (void)send_http_error(conn, 400, "Bad Request", "empty request body");
        return;
    }
    if (req->body_len > 160000u) {
        (void)send_http_error(conn, 413, "Payload Too Large", "request body exceeds 160000 bytes");
        return;
    }

    TriPiJson *j = tripi_json_parse(req->body, req->body_len);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "invalid JSON object");
        return;
    }

    const char *req_model = NULL;
    size_t req_model_len = 0u;
    const TriPiJson *jm = tripi_json_get(j, "model");
    if (jm && jm->type != TRIPI_JSON_NULL) {
        if (!json_str_clean(jm, &req_model, &req_model_len)) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "model", "model must be a clean string");
            return;
        }
    }

    const TriPiJson *jtext  = tripi_json_get(j, "text");
    const TriPiJson *jtexts = tripi_json_get(j, "texts");
    bool is_batch = false;
    int n_texts = 0;
    const char *texts[16];
    size_t lens[16];

    if (jtexts) {
        if (jtexts->type != TRIPI_JSON_ARRAY) {
            tripi_json_free(j);
            (void)send_http_error(conn, 400, "Bad Request", "'texts' must be an array of strings");
            return;
        }
        size_t alen = tripi_json_len(jtexts);
        if (alen == 0 || alen > 16) {
            tripi_json_free(j);
            (void)send_http_error(conn, 400, "Bad Request", "'texts' must contain 1..16 items");
            return;
        }
        is_batch = true;
        n_texts = (int)alen;
        for (int i = 0; i < n_texts; i++) {
            const TriPiJson *it = tripi_json_at(jtexts, (size_t)i);
            if (!it || it->type != TRIPI_JSON_STRING) {
                tripi_json_free(j);
                (void)send_http_error(conn, 400, "Bad Request", "all items in 'texts' must be strings");
                return;
            }
            texts[i] = it->v.str.s;
            lens[i]  = it->v.str.len;
        }
    } else if (jtext && jtext->type == TRIPI_JSON_STRING) {
        n_texts = 1;
        texts[0] = jtext->v.str.s;
        lens[0]  = jtext->v.str.len;
    } else {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "request must provide 'text' or 'texts'");
        return;
    }

    char verr[256] = {0};
    size_t total_chars = 0u;
    for (int i = 0; i < n_texts; i++) {
        if (tripi_detect_validate_text(texts[i], lens[i], verr, sizeof(verr)) != 0) {
            tripi_json_free(j);
            (void)send_http_error(conn, 400, "Bad Request", verr[0] ? verr : "invalid input text");
            return;
        }
        total_chars += lens[i];
    }

    ServerReqCtx *rctx = server_current_req_ctx(conn);
    TriPiMetricsGuard *mguard = rctx ? &rctx->mguard : NULL;
    if (mguard) {
        tripi_metrics_guard_set_adapter(mguard, TRIPI_METRICS_API_OPENAI, "/v1/detect");
    }

    TriPiModelLease mlease;
    memset(&mlease, 0, sizeof(mlease));
    int mhttp = 500;
    char merr_res[256] = {0};
    if (tripi_server_models_resolve_and_acquire(
            srv->models, (req_model && req_model[0]) ? req_model : NULL,
            TRIPI_SRV_OP_DETECT, false, &mlease, &mhttp, merr_res, sizeof(merr_res)) != TRIPI_SRV_MODELS_OK) {
        tripi_json_free(j);
        (void)send_http_error_ex(conn, mhttp, NULL, (mhttp == 503) ? 1 : 0, "model",
                                 merr_res[0] ? merr_res : "detector model unavailable");
        return;
    }
    TriPiModelRuntime *rt = tripi_server_models_lease_runtime(&mlease);
    if (!rt || !rt->det || !rt->sched || !rt->eng) {
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_json_free(j);
        (void)send_http_error(conn, 503, "Service Unavailable",
                              "detector heads not loaded for selected model; start tripi-server with --detect-heads <path>");
        return;
    }
    if (mguard) tripi_metrics_guard_set_model(mguard, rt->model_id);

    if (rctx && rctx->has_principal) {
        TriPiAuthQuotaResult qres;
        uint64_t reserve = (uint64_t)(total_chars / 4u) + 1u;
        if (tripi_auth_quota_acquire_for_route(&srv->auth, TRIPI_AUTH_ROUTE_INFERENCE,
                                               &rctx->principal, reserve,
                                               &rctx->quota_lease, &qres) != TRIPI_AUTH_QUOTA_OK) {
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_json_free(j);
            tripi_metrics_inc_queue_rejection(srv->metrics, TRIPI_METRICS_QREJECT_TENANT_LIMIT);
            tripi_server_models_note_queue_rejection(srv->models, mlease.entry_index, false);
            if (mguard) {
                TriPiMetricsInferResult rej = { .outcome = TRIPI_METRICS_INFER_REJECTED };
                (void)tripi_metrics_guard_on_infer_complete(mguard, &rej);
            }
            send_quota_denied_openai(conn, &qres);
            return;
        }
    }

    TriPiDetectResult results[16];
    memset(results, 0, sizeof(results));
    DetectExclCtx dctx;
    memset(&dctx, 0, sizeof(dctx));
    dctx.rt      = rt;
    dctx.texts   = texts;
    dctx.lens    = lens;
    dctx.n_texts = n_texts;
    dctx.results = results;

    uint64_t t_enq_ns = tripi_metrics_now_mono_ns();
    if (mguard) {
        tripi_metrics_guard_on_enqueue_at_ns(mguard, t_enq_ns);
        tripi_metrics_guard_on_admit_at_ns(mguard, t_enq_ns);
        tripi_metrics_guard_on_prefill_start_at_ns(mguard, t_enq_ns);
    }
    int rc = tripi_scheduler_run_exclusive(rt->sched, detect_exclusive_cb, &dctx);
    (void)tripi_server_models_release_lease(srv->models, &mlease);
    tripi_json_free(j);

    uint64_t det_toks = 0u;
    if (rc == 0) {
        for (int i = 0; i < n_texts; i++) {
            if (results[i].n_tokens > 0) det_toks += (uint64_t)results[i].n_tokens;
        }
    }
    if (rctx && tripi_auth_quota_lease_is_active(&rctx->quota_lease)) {
        (void)tripi_auth_quota_reconcile(&rctx->quota_lease, det_toks, 0u);
        (void)tripi_auth_quota_release(&rctx->quota_lease);
    }
    if (mguard) {
        TriPiMetricsInferResult ir;
        memset(&ir, 0, sizeof(ir));
        ir.outcome       = (rc == 0) ? TRIPI_METRICS_INFER_OK : TRIPI_METRICS_INFER_ERROR;
        ir.prompt_tokens = det_toks;
        (void)tripi_metrics_guard_on_infer_complete(mguard, &ir);
    }

    if (rc != 0) {
        pthread_mutex_lock(&srv->stat_mu);
        srv->req_err++;
        pthread_mutex_unlock(&srv->stat_mu);
        (void)send_http_error(conn, 500, "Internal Server Error",
                              dctx.err[0] ? dctx.err : "detection inference failed");
        return;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, (size_t)n_texts * 512u);
    if (is_batch) {
        tripi_jb_puts(&jb, "{\"results\":[");
        for (int i = 0; i < n_texts; i++) {
            if (i > 0) tripi_jb_putc(&jb, ',');
            tripi_detect_format_json(&jb, &results[i], srv->default_include_stats);
        }
        tripi_jb_puts(&jb, "]}");
    } else {
        tripi_detect_format_json(&jb, &results[0], srv->default_include_stats);
    }
    if (mguard) tripi_metrics_guard_on_wire_chunk(mguard, jb.len);
    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);

    pthread_mutex_lock(&srv->stat_mu);
    srv->req_ok++;
    pthread_mutex_unlock(&srv->stat_mu);
}

/* ============================================================================
 * Ollama Backend Adapter (TriPiOllamaBackend -> ServerState / TriPiScheduler)
 * ============================================================================ */
typedef struct {
    TriPiEpisodicRole role;
    char              turn_or_tool_id[64];
    char              tool_name[64];
    char             *text;
    size_t            text_len;
} OllamaEpisodicSpan;

typedef struct {
    TriPiModelLease         lease;
    TriPiModelRuntime      *rt;
    size_t                  entry_index;
    uint64_t                active_reg_id;
    char                    model_id[TRIPI_CATALOG_ID_MAX_LEN + 1u];
    TriPiSchedReq          *sreq;
    TriPiMmPrepared         mprep;
    ServerReqCtx           *rctx;
    uint64_t                t_enq_ns;
    bool                    is_stream;
    bool                    done_recorded;
    /* S6 real residency policy carried to release */
    bool                    keep_alive_present;
    int64_t                 keep_alive_ms;
    TriPiKeepAlivePolicyCtx keep_alive_pol;
    /* R3 episodic post-commit capture metadata (owned copies; never borrow request JSON) */
    bool                    is_chat;
    bool                    archive_opt_out;
    char                    eff_tenant[64];
    char                    conv_id[TRIPI_RECALL_CONV_MAX_LEN + 1u];
    OllamaEpisodicSpan     *ep_spans;
    size_t                  n_ep_spans;
    int32_t                 effective_ctx_limit;
} OllamaReqHandle;

typedef struct {
    TriPiSseChunkCb    inner_cb;
    void              *inner_user;
    TriPiMetricsGuard *mguard;
} OllamaDrainWrap;

static void ollama_drain_chunk_wrap_cb(int tok, const char *piece, size_t len, void *user) {
    OllamaDrainWrap *w = (OllamaDrainWrap *)user;
    if (w && w->mguard) {
        tripi_metrics_guard_on_committed_tokens(w->mguard, 1u);
    }
    if (w && w->inner_cb) {
        w->inner_cb(tok, piece, len, w->inner_user);
    }
}

static void ollama_be_get_model_info(void *user, TriPiOllamaModelInfo *out) {
    ServerState *srv = (ServerState *)user;
    memset(out, 0, sizeof(*out));
    TriPiServerHealthSummary hs;
    tripi_server_models_health_summary(srv->models, &hs);
    snprintf(out->model_name, sizeof(out->model_name), "%s",
             hs.has_primary ? hs.primary_model_id : "");
    snprintf(out->arch, sizeof(out->arch), "%s", hs.primary_info.arch);
    snprintf(out->active_template, sizeof(out->active_template), "%s",
             hs.primary_info.default_template[0] ? hs.primary_info.default_template : hs.primary_info.arch);
    snprintf(out->digest, sizeof(out->digest), "%s",
             hs.primary_info.model_fp[0] ? hs.primary_info.model_fp : "000000000000");
    out->size_bytes          = hs.primary_info.kv_bytes;
    out->size_vram           = hs.primary_info.kv_bytes;
    out->tmax                = hs.primary_info.tmax;
    out->H                   = hs.primary_info.H;
    out->nl                  = hs.primary_info.has_loopres ? hs.primary_info.loopres_effective_nl : hs.primary_info.nl;
    out->NH                  = hs.primary_info.NH;
    out->NKV                 = hs.primary_info.NKV;
    out->vocab               = hs.primary_info.vocab;
    out->load_duration_ns    = (int64_t)(hs.primary_info.load_s * 1e9);
    out->has_vision          = hs.primary_has_mm;
    out->has_tools           = (!hs.primary_is_image_gen && hs.primary_info.family != TRIPI_FAMILY_PIXELLM);
    out->is_image_gen        = hs.primary_is_image_gen;
    out->supports_embeddings = false;
    tripi_gen_params_default(&out->default_gp);
    out->default_gp.max_new = 512;
}

static int ollama_be_format_tags(void *user, TriPiJsonBuf *jb) {
    ServerState *srv = (ServerState *)user;
    return tripi_server_models_format_ollama_tags(srv->models, jb);
}

static int ollama_be_format_ps(void *user, TriPiJsonBuf *jb) {
    ServerState *srv = (ServerState *)user;
    return tripi_server_models_format_ollama_ps(srv->models, jb);
}

static int ollama_be_format_show(void *user, const char *req_model_opt, TriPiJsonBuf *jb,
                                 int *err_status, char *err_msg, size_t err_cap) {
    ServerState *srv = (ServerState *)user;
    return tripi_server_models_format_ollama_show(srv->models, req_model_opt, jb,
                                                  err_status, err_msg, err_cap);
}

static void ollama_format_err_jb(TriPiJsonBuf *jb, const char *msg) {
    tripi_jb_puts(jb, "{\"error\":");
    tripi_jb_cstr(jb, (msg && msg[0]) ? msg : "request failed");
    tripi_jb_putc(jb, '}');
}

/* V1 + S5: Ollama /api/embed & /api/embeddings routed through model-scoped state.
 * Preserves HTTP 400 on generative models without forcing lazy loads! */
static int ollama_be_handle_embed(void *user, bool legacy_single,
                                  const char *body, size_t body_len,
                                  int *out_http_status, TriPiJsonBuf *out_jb) {
    ServerState *srv = (ServerState *)user;
    if (!srv || !out_http_status || !out_jb) return -1;
    *out_http_status = 500;

    ServerReqCtx *rctx = server_current_req_ctx(NULL);
    TriPiMetricsGuard *mguard = rctx ? &rctx->mguard : NULL;
    if (mguard) {
        tripi_metrics_guard_set_adapter(mguard, TRIPI_METRICS_API_OLLAMA,
                                        legacy_single ? "/api/embeddings" : "/api/embed");
    }

    if (!body || body_len == 0u || memchr(body, '\0', body_len) != NULL) {
        *out_http_status = 400;
        ollama_format_err_jb(out_jb, "invalid or empty JSON request body");
        return 0;
    }

    TriPiJson *j = tripi_json_parse(body, body_len);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        *out_http_status = 400;
        ollama_format_err_jb(out_jb, "invalid JSON request body");
        return 0;
    }

    const char *req_model = NULL;
    size_t req_model_len = 0u;
    const TriPiJson *jm = tripi_json_get(j, "model");
    if (jm && jm->type != TRIPI_JSON_NULL) {
        if (!json_str_clean(jm, &req_model, &req_model_len) || req_model_len == 0u) {
            tripi_json_free(j);
            *out_http_status = 400;
            ollama_format_err_jb(out_jb, "'model' must be a non-empty string");
            return 0;
        }
    }

    /* S5: Resolve & check role compatibility BEFORE lazy load or provider access! */
    TriPiModelLease mlease;
    memset(&mlease, 0, sizeof(mlease));
    int mhttp = 500;
    char merr[256] = {0};
    if (tripi_server_models_resolve_and_acquire(
            srv->models, req_model, TRIPI_SRV_OP_EMBED, true,
            &mlease, &mhttp, merr, sizeof(merr)) != TRIPI_SRV_MODELS_OK) {
        tripi_json_free(j);
        *out_http_status = mhttp;
        ollama_format_err_jb(out_jb, merr[0] ? merr : "this model does not support embeddings");
        return 0;
    }
    TriPiModelRuntime *rt = tripi_server_models_lease_runtime(&mlease);
    if (!rt) {
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_json_free(j);
        *out_http_status = 500;
        ollama_format_err_jb(out_jb, "acquired runtime missing");
        return 0;
    }
    if (mguard) tripi_metrics_guard_set_model(mguard, rt->model_id);

    if (rctx && rctx->has_principal) {
        TriPiAuthQuotaResult qres;
        uint64_t reserve = (uint64_t)(body_len / 4u + 1u);
        if (tripi_auth_quota_acquire_for_route(&srv->auth, TRIPI_AUTH_ROUTE_INFERENCE,
                                               &rctx->principal, reserve,
                                               &rctx->quota_lease, &qres) != TRIPI_AUTH_QUOTA_OK) {
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_json_free(j);
            tripi_metrics_inc_queue_rejection(srv->metrics, TRIPI_METRICS_QREJECT_TENANT_LIMIT);
            tripi_server_models_note_queue_rejection(srv->models, mlease.entry_index, false);
            if (mguard) {
                TriPiMetricsInferResult rej = { .outcome = TRIPI_METRICS_INFER_REJECTED };
                (void)tripi_metrics_guard_on_infer_complete(mguard, &rej);
            }
            *out_http_status = (qres.http_status >= 400) ? qres.http_status : 429;
            ollama_format_err_jb(out_jb, qres.message[0] ? qres.message : "tenant quota exceeded");
            return 0;
        }
    }

    const char *eff_body = body;
    size_t eff_len       = body_len;
    TriPiJsonBuf canon_jb;
    memset(&canon_jb, 0, sizeof(canon_jb));
    if (!req_model || !req_model[0] || !tripi_ollama_model_matches(req_model, rt->model_id)) {
        tripi_jb_init(&canon_jb, body_len + 128u);
        server_json_rewrite_model(j, rt->model_id, &canon_jb);
        eff_body = canon_jb.buf;
        eff_len  = canon_jb.len;
    }
    tripi_json_free(j);

    TriPiEmbedRole erole = (rt->role == TRIPI_MODEL_ROLE_EMBED_STATIC && rt->embed_static != NULL)
                         ? TRIPI_EMBED_ROLE_STATIC : TRIPI_EMBED_ROLE_NONE;
    TriPiEmbedStatus est = tripi_embed_handle_ollama_json(
        rt->embed_static, rt->model_id, erole, legacy_single, rt->load_duration_ns,
        eff_body, eff_len, out_http_status, out_jb);
    tripi_jb_free(&canon_jb);

    tripi_server_models_note_runtime_stats(srv->models, mlease.entry_index, rt, srv->metrics);
    (void)tripi_server_models_release_lease(srv->models, &mlease);

    if (rctx && tripi_auth_quota_lease_is_active(&rctx->quota_lease)) {
        (void)tripi_auth_quota_reconcile(&rctx->quota_lease, est == TRIPI_EMBED_OK ? 1u : 0u, 0u);
        (void)tripi_auth_quota_release(&rctx->quota_lease);
    }
    if (mguard) {
        TriPiMetricsInferResult ir;
        memset(&ir, 0, sizeof(ir));
        ir.outcome = (est == TRIPI_EMBED_OK) ? TRIPI_METRICS_INFER_OK : TRIPI_METRICS_INFER_ERROR;
        (void)tripi_metrics_guard_on_infer_complete(mguard, &ir);
    }
    pthread_mutex_lock(&srv->stat_mu);
    if (est == TRIPI_EMBED_OK) srv->req_ok++;
    else                       srv->req_err++;
    pthread_mutex_unlock(&srv->stat_mu);
    return 0;
}

static int64_t ollama_effective_keep_alive_ms(const TriPiOllamaGenReq *oreq) {
    if (!oreq || !oreq->keep_alive_present) return 0LL;
    if (oreq->keep_alive_ms != 0LL || oreq->keep_alive_s == 0LL) {
        return oreq->keep_alive_ms;
    }
    return (oreq->keep_alive_s < 0LL) ? -1LL : (oreq->keep_alive_s * 1000LL);
}

static int ollama_apply_keep_alive_ping_impl(ServerState *srv,
                                             const TriPiHttpConn *conn,
                                             const char *req_model_opt,
                                             bool is_chat,
                                             bool keep_alive_present,
                                             int64_t ttl_ms,
                                             char *out_model, size_t out_model_cap,
                                             int64_t *out_load_ns,
                                             int *err_status, char *err_msg, size_t err_cap) {
    if (out_model && out_model_cap > 0u) out_model[0] = '\0';
    if (out_load_ns) *out_load_ns = 0;

    TriPiModelManager *mgr = tripi_server_models_manager(srv->models);
    ServerReqCtx *rctx = server_current_req_ctx(conn);
    const TriPiAuthPrincipal *princ = (rctx && rctx->has_principal) ? &rctx->principal : NULL;

    /* Resolve target index FIRST (without forcing a lazy load) so unknown/incompatible
     * models and forbidden residency mutations fail fast before touching any runtime! */
    size_t idx = 0u;
    int mhttp = 500;
    if (tripi_server_models_resolve_index(
            srv->models, req_model_opt,
            is_chat ? TRIPI_SRV_OP_CHAT : TRIPI_SRV_OP_COMPLETION,
            true, &idx, &mhttp, err_msg, err_cap) != TRIPI_SRV_MODELS_OK) {
        if (err_status) *err_status = mhttp;
        return -1;
    }
    const TriPiCatalogModelSpec *sp = tripi_model_manager_spec_by_index(mgr, idx);
    if (!sp || !sp->id) {
        if (err_status) *err_status = 404;
        snprintf(err_msg, err_cap, "model not found");
        return -1;
    }

    TriPiKeepAlivePolicyCtx pol;
    tripi_admin_build_keep_alive_policy_ctx(&srv->auth, princ, &pol);

    if (keep_alive_present) {
        int perm_st = 403;
        if (tripi_admin_check_keep_alive_permission(&srv->auth, princ, mgr, sp->id, ttl_ms,
                                                    &perm_st, err_msg, err_cap) != 0) {
            if (err_status) *err_status = perm_st;
            return -1;
        }
    }

    /* Unload ping (keep_alive == 0): NEVER lazy-load; request real manager eviction! */
    if (keep_alive_present && ttl_ms == 0LL) {
        TriPiKeepAliveResult kres;
        TriPiModelMgrStatus mst = tripi_model_manager_apply_keep_alive_ms(
            mgr, sp->id, /*target_generation=*/0u, 0LL, &pol, &kres, err_msg, err_cap);
        if (mst != TRIPI_MM_OK) {
            if (err_status) {
                *err_status = (mst == TRIPI_MM_ERR_FORBIDDEN) ? 403
                            : (mst == TRIPI_MM_ERR_NOT_FOUND) ? 404
                            : (mst == TRIPI_MM_ERR_INVAL) ? 400 : 503;
            }
            return -1;
        }
        if (out_model && out_model_cap > 0u) snprintf(out_model, out_model_cap, "%s", sp->id);
        return 0;
    }

    /* Load ping (keep_alive != 0 or omitted): actually load/acquire model without running inference! */
    TriPiModelLease mlease;
    memset(&mlease, 0, sizeof(mlease));
    if (tripi_server_models_resolve_and_acquire(
            srv->models, sp->id,
            is_chat ? TRIPI_SRV_OP_CHAT : TRIPI_SRV_OP_COMPLETION,
            true, &mlease, &mhttp, err_msg, err_cap) != TRIPI_SRV_MODELS_OK) {
        if (err_status) *err_status = mhttp;
        return -1;
    }
    TriPiModelRuntime *rt = tripi_server_models_lease_runtime(&mlease);
    if (rt) {
        if (out_model && out_model_cap > 0u) snprintf(out_model, out_model_cap, "%s", rt->model_id);
        if (out_load_ns) *out_load_ns = rt->load_duration_ns;
        tripi_server_models_note_runtime_stats(srv->models, mlease.entry_index, rt, srv->metrics);
    }
    if (keep_alive_present) {
        TriPiKeepAliveResult kres;
        TriPiModelMgrStatus mst = tripi_model_manager_apply_keep_alive_and_release_ms(
            &mlease, ttl_ms, &pol, &kres, err_msg, err_cap);
        if (mst != TRIPI_MM_OK) {
            if (err_status) {
                *err_status = (mst == TRIPI_MM_ERR_FORBIDDEN) ? 403
                            : (mst == TRIPI_MM_ERR_INVAL) ? 400 : 503;
            }
            return -1;
        }
    } else {
        (void)tripi_server_models_release_lease(srv->models, &mlease);
    }
    return 0;
}

static int ollama_be_handle_keep_alive_ping(void *user, const char *req_model_opt, bool is_chat,
                                            bool keep_alive_present, int64_t keep_alive_s,
                                            char *out_model, size_t out_model_cap,
                                            int64_t *out_load_ns,
                                            int *err_status, char *err_msg, size_t err_cap) {
    int64_t ttl_ms = (keep_alive_s < 0LL) ? -1LL : (keep_alive_s * 1000LL);
    return ollama_apply_keep_alive_ping_impl((ServerState *)user, NULL, req_model_opt, is_chat,
                                             keep_alive_present, ttl_ms,
                                             out_model, out_model_cap, out_load_ns,
                                             err_status, err_msg, err_cap);
}

static int ollama_be_handle_keep_alive_ping_ex(void *user, TriPiHttpConn *conn,
                                               const TriPiHttpReq *http_req,
                                               const TriPiOllamaGenReq *oreq,
                                               char *out_model, size_t out_model_cap,
                                               int64_t *out_load_ns,
                                               int *err_status, char *err_msg, size_t err_cap) {
    (void)http_req;
    if (!oreq) {
        if (err_status) *err_status = 400;
        snprintf(err_msg, err_cap, "invalid keep_alive ping request");
        return -1;
    }
    int64_t ttl_ms = ollama_effective_keep_alive_ms(oreq);
    return ollama_apply_keep_alive_ping_impl((ServerState *)user, conn,
                                             oreq->requested_model, oreq->is_chat,
                                             oreq->keep_alive_present, ttl_ms,
                                             out_model, out_model_cap, out_load_ns,
                                             err_status, err_msg, err_cap);
}

static int ollama_be_submit(void *user, const TriPiOllamaGenReq *oreq, TriPiOllamaSubmitOut *out,
                            int *err_status, char *err_msg, size_t err_cap) {
    ServerState *srv = (ServerState *)user;
    memset(out, 0, sizeof(*out));

    ServerReqCtx *rctx = server_current_req_ctx(NULL);
    TriPiMetricsGuard *mguard = rctx ? &rctx->mguard : NULL;
    if (mguard) {
        tripi_metrics_guard_set_adapter(mguard, TRIPI_METRICS_API_OLLAMA,
                                        oreq->is_chat ? "/api/chat" : "/api/generate");
    }

    /* H2: Resolve tenant & enforce scoped-mode conflict checks (403/401/400) BEFORE model load */
    char eff_tenant[64];
    int ten_status = 400;
    char ten_err[192] = {0};
    if (server_resolve_tenant_ollama(srv, oreq, eff_tenant, sizeof(eff_tenant),
                                     &ten_status, ten_err, sizeof(ten_err)) != 0) {
        if (err_status) *err_status = ten_status;
        snprintf(err_msg, err_cap, "%s", ten_err[0] ? ten_err : "invalid tenant_id");
        return -1;
    }

    /* R1: Validate optional recall_budget_mode */
    TriPiRecallBudgetMode budget_mode = TRIPI_RECALL_BUDGET_AUTO;
    bool budget_mode_explicit = false;
    if (oreq->recall_budget_mode_explicit && oreq->recall_budget_mode[0]) {
        if (tripi_recall_budget_mode_parse(oreq->recall_budget_mode, &budget_mode) != 0) {
            if (err_status) *err_status = 400;
            snprintf(err_msg, err_cap,
                     "recall_budget_mode must be auto, skip, compact, medium, or full");
            return -1;
        }
        budget_mode_explicit = true;
    }

    /* H2: Per-request scoped-mode recall isolation guard (403 on explicit; suppress auto) */
    bool explicit_recall_pos = (oreq->use_recall_explicit && oreq->use_recall) ||
                               (budget_mode_explicit && budget_mode != TRIPI_RECALL_BUDGET_AUTO &&
                                budget_mode != TRIPI_RECALL_BUDGET_SKIP);
    bool auto_recall_elig    = (!oreq->use_recall_explicit &&
                                !(budget_mode_explicit && budget_mode == TRIPI_RECALL_BUDGET_SKIP) &&
                                srv->recall_auto && srv->recall != NULL);
    bool eff_should_recall   = false;
    if (oreq->is_chat) {
        int rec_status = 200;
        char rec_err[192] = {0};
        if (tripi_auth_check_recall_request(
                &srv->auth,
                (rctx && rctx->has_principal) ? &rctx->principal : NULL,
                explicit_recall_pos, auto_recall_elig,
                &eff_should_recall, &rec_status, rec_err, sizeof(rec_err)) != 0) {
            if (err_status) *err_status = rec_status;
            snprintf(err_msg, err_cap, "%s",
                     rec_err[0] ? rec_err : "recall forbidden in scoped mode");
            return -1;
        }
    }
    bool recall_auto_trig = (!explicit_recall_pos && eff_should_recall);

    /* S6: Pre-check keep_alive policy permission in scoped/shared mode BEFORE loading or running inference! */
    TriPiModelManager *mgr = tripi_server_models_manager(srv->models);
    const TriPiAuthPrincipal *princ = (rctx && rctx->has_principal) ? &rctx->principal : NULL;
    TriPiKeepAlivePolicyCtx ka_pol;
    tripi_admin_build_keep_alive_policy_ctx(&srv->auth, princ, &ka_pol);
    int64_t ka_ttl_ms = ollama_effective_keep_alive_ms(oreq);
    if (oreq->keep_alive_present) {
        size_t pre_idx = 0u;
        int pre_http = 500;
        if (tripi_server_models_resolve_index(
                srv->models,
                (oreq->requested_model && oreq->requested_model[0]) ? oreq->requested_model : NULL,
                oreq->is_chat ? TRIPI_SRV_OP_CHAT : TRIPI_SRV_OP_COMPLETION,
                true, &pre_idx, &pre_http, err_msg, err_cap) != TRIPI_SRV_MODELS_OK) {
            if (err_status) *err_status = pre_http;
            return -1;
        }
        const TriPiCatalogModelSpec *pre_sp = tripi_model_manager_spec_by_index(mgr, pre_idx);
        int perm_st = 403;
        if (tripi_admin_check_keep_alive_permission(&srv->auth, princ, mgr,
                                                    pre_sp ? pre_sp->id : NULL,
                                                    ka_ttl_ms, &perm_st,
                                                    err_msg, err_cap) != 0) {
            if (err_status) *err_status = perm_st;
            return -1;
        }
    }

    /* S5: Resolve requested model + role compatibility & acquire generation-checked lease
     * BEFORE reading model defaults or executing any model-dependent work! */
    TriPiModelLease mlease;
    memset(&mlease, 0, sizeof(mlease));
    int mhttp = 500;
    if (tripi_server_models_resolve_and_acquire(
            srv->models, (oreq->requested_model && oreq->requested_model[0]) ? oreq->requested_model : NULL,
            oreq->is_chat ? TRIPI_SRV_OP_CHAT : TRIPI_SRV_OP_COMPLETION,
            true, &mlease, &mhttp, err_msg, err_cap) != TRIPI_SRV_MODELS_OK) {
        if (err_status) *err_status = mhttp;
        if (mhttp == 503) out->retry_after_s = 1;
        return -1;
    }
    TriPiModelRuntime *rt = tripi_server_models_lease_runtime(&mlease);
    if (!rt || !rt->eng || !rt->sched || !rt->tok) {
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        if (err_status) *err_status = 503;
        snprintf(err_msg, err_cap, "inference engine unavailable");
        return -1;
    }
    if (mguard) tripi_metrics_guard_set_model(mguard, rt->model_id);

    /* Apply model-scoped default_gp + Ollama request options (NEVER clobber rt->default_gp
     * when "options" is omitted: in multi_model_mode oreq->gp is zero-initialized!) */
    TriPiGenParams gp = rt->default_gp;
    const char *custom_stops[16];
    int n_custom_stops = 0;
    if (oreq->joptions) {
        if (tripi_ollama_apply_options(oreq->joptions, rt->info.tmax, &gp,
                                       custom_stops, &n_custom_stops,
                                       err_msg, err_cap) != 0) {
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            if (err_status) *err_status = 400;
            return -1;
        }
    } else {
        for (int i = 0; i < oreq->n_custom_stops && i < 16; i++) {
            custom_stops[n_custom_stops++] = oreq->custom_stops[i];
        }
    }

    TriPiMmPrepared mprep;
    memset(&mprep, 0, sizeof(mprep));
    char mm_err[256] = {0};

    bool has_media = (!oreq->raw && oreq->jmsgs && tripi_mm_messages_have_media(oreq->jmsgs));
    if (has_media) {
        if (!rt->mm) {
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            if (err_status) *err_status = 400;
            snprintf(err_msg, err_cap, "vision input received, but selected model has no --mmproj projector");
            return -1;
        }
        MmPrepExclCtx mctx = { rt->mm, oreq->jmsgs, rt->info.H, &mprep, mm_err, sizeof(mm_err) };
        if (tripi_scheduler_run_exclusive(rt->sched, mm_prepare_excl_fn, &mctx) != 0) {
            tripi_mm_prepared_free(&mprep);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            if (err_status) *err_status = 400;
            snprintf(err_msg, err_cap, "%s", mm_err[0] ? mm_err : "multimodal preprocessing failed");
            return -1;
        }
    }

    /* P1: Build protocol-neutral TriPiPromptRequest using leased model's caches & parser */
    TriPiPromptRequest preq;
    tripi_prompt_req_init_default(&preq, TRIPI_PROMPT_CLIENT_OLLAMA);
    preq.raw                      = oreq->raw;
    preq.is_chat                  = (!oreq->raw && oreq->jmsgs != NULL);
    preq.jmsgs                    = (!oreq->raw) ? oreq->jmsgs : NULL;
    preq.ollama_messages          = false;
    preq.raw_prompt               = oreq->raw ? oreq->prompt : NULL;
    preq.raw_prompt_len           = oreq->raw ? oreq->prompt_len : 0u;
    preq.jtools                   = oreq->is_chat ? oreq->jtools : NULL;
    preq.jtool_choice             = oreq->is_chat ? oreq->jtool_choice : NULL;
    preq.parallel_tool_calls      = oreq->parallel_tool_calls_present ? oreq->parallel_tool_calls : true;
    preq.tool_parser              = rt->tool_parser;
    preq.tool_parser_explicit     = (rt->tool_parser != TRIPI_TOOL_PARSER_AUTO);
    preq.enable_thinking          = oreq->enable_thinking;
    preq.enable_thinking_explicit = oreq->enable_thinking_explicit;
    preq.jresponse_format         = oreq->jresponse_format;
    preq.precomputed_mm           = mprep.has_media ? &mprep : NULL;
    preq.custom_stops             = (n_custom_stops > 0) ? custom_stops : NULL;
    preq.n_custom_stops           = n_custom_stops;
    preq.max_new                  = gp.max_new;
    preq.tenant_id                = eff_tenant;
    preq.conversation_id          = (oreq->conversation_id && oreq->conversation_id_len > 0u)
                                  ? oreq->conversation_id : "";
    preq.prefix_cache             = &rt->prefix_cache;

    /* R1: Shared cost-aware recall arbiter for Ollama /api/chat */
    ServerRecallInjectResult orres;
    ServerRecallPromptCtx    rcb_ctx;
    memset(&orres, 0, sizeof(orres));
    memset(&rcb_ctx, 0, sizeof(rcb_ctx));
    if (oreq->is_chat && srv->recall && !mprep.has_media && eff_should_recall) {
        server_prepare_recall_for_json_msgs(
            srv, rt, &preq, oreq->jmsgs, gp.max_new,
            oreq->use_recall_explicit, oreq->use_recall, recall_auto_trig,
            budget_mode, budget_mode_explicit,
            mguard, &rcb_ctx, &orres);
    } else {
        preq.use_recall_explicit = true;
        preq.use_recall          = false;
    }

    TriPiPromptModelCtx pmctx;
    server_fill_prompt_model_ctx(rt, &pmctx);
    TriPiPromptPrepared prep;
    memset(&prep, 0, sizeof(prep));
    char perr[256] = {0};
    int prc_prep = tripi_prompt_prepare(&pmctx, &preq, &prep, perr, sizeof(perr));
    server_recall_prompt_ctx_free(&rcb_ctx);
    tripi_prompt_req_free_owned(&preq);

    if (prc_prep != 0) {
        tripi_prompt_prepared_free(&prep);
        tripi_mm_prepared_free(&mprep);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        if (err_status) *err_status = 400;
        snprintf(err_msg, err_cap, "%s", perr[0] ? perr : "failed to prepare prompt");
        return -1;
    }

    if (orres.injected && orres.sources_csv[0]) {
        snprintf(out->recall_sources, sizeof(out->recall_sources), "%s", orres.sources_csv);
    }

    gp.max_new = prep.clamped_max_new;
    tripi_prompt_apply_to_gen_params(&prep, &gp);

    TriPiReqOptions req_opts;
    tripi_req_opts_init_default(&req_opts);
    if (tripi_prompt_apply_to_req_opts(&prep, &req_opts) != 0 ||
        (rt->adapter_digest[0] && tripi_req_opts_add_adapter(&req_opts, rt->adapter_digest, 1.0f) != 0)) {
        tripi_req_opts_destroy(&req_opts);
        tripi_prompt_prepared_free(&prep);
        tripi_mm_prepared_free(&mprep);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        if (err_status) *err_status = 500;
        snprintf(err_msg, err_cap, "out of memory building request options");
        return -1;
    }

    /* H2: Acquire shared per-tenant quota BEFORE scheduler submission (429 + Retry-After) */
    if (rctx && rctx->has_principal) {
        TriPiAuthQuotaResult qres;
        uint64_t reserve = (uint64_t)(prep.n_prompt > 0 ? prep.n_prompt : 0) +
                           (uint64_t)(gp.max_new > 0 ? gp.max_new : 0);
        if (tripi_auth_quota_acquire_for_route(&srv->auth, TRIPI_AUTH_ROUTE_INFERENCE,
                                               &rctx->principal, reserve,
                                               &rctx->quota_lease, &qres) != TRIPI_AUTH_QUOTA_OK) {
            tripi_req_opts_destroy(&req_opts);
            tripi_prompt_prepared_free(&prep);
            tripi_mm_prepared_free(&mprep);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_metrics_inc_queue_rejection(srv->metrics, TRIPI_METRICS_QREJECT_TENANT_LIMIT);
            tripi_server_models_note_queue_rejection(srv->models, mlease.entry_index, false);
            if (mguard) {
                TriPiMetricsInferResult rej = { .outcome = TRIPI_METRICS_INFER_REJECTED };
                (void)tripi_metrics_guard_on_infer_complete(mguard, &rej);
            }
            if (err_status) *err_status = (qres.http_status >= 400) ? qres.http_status : 429;
            out->retry_after_s = qres.retry_after_s;
            snprintf(err_msg, err_cap, "%s",
                     qres.message[0] ? qres.message : "tenant quota exceeded");
            return -1;
        }
    }

    pthread_mutex_lock(&srv->stat_mu);
    uint64_t seq = ++srv->req_seq;
    pthread_mutex_unlock(&srv->stat_mu);

    TriPiSchedSubmit sub;
    memset(&sub, 0, sizeof(sub));
    sub.prompt_ids           = prep.prompt_ids;
    sub.prompt_embeds        = prep.prompt_embeds;
    sub.n_prompt             = prep.n_prompt;
    sub.prefix_len           = prep.prefix_len;
    sub.save_turn_checkpoint = (oreq->is_chat && !mprep.has_media && prep.prefix_len >= 16);
    sub.stream               = oreq->stream;
    sub.gp                   = gp;
    sub.opts                 = &req_opts;
    sub.literal_hint_ids     = prep.literal_hint_ids;
    sub.literal_hint_len     = prep.literal_hint_len;
    sub.priority             = oreq->priority;
    sub.queue_timeout_ms     = oreq->queue_timeout_ms;
    sub.tenant_id            = eff_tenant;
    tripi_prompt_fill_prefix_identity(&prep, &sub.prefix_id);
    if (mprep.has_media) {
        snprintf(sub.prefix_id.media_digest, sizeof(sub.prefix_id.media_digest), "%s", mprep.media_digest);
    }

    uint64_t t_enq_ns = tripi_metrics_now_mono_ns();
    if (mguard) tripi_metrics_guard_on_enqueue_at_ns(mguard, t_enq_ns);

    TriPiSchedSubmitStatus sub_st = TRIPI_SCHED_OK;
    TriPiSchedReq *sreq = tripi_scheduler_submit_ex(rt->sched, &sub, &sub_st);
    tripi_req_opts_destroy(&req_opts);

    if (!sreq) {
        int retry_after = 0;
        TriPiMetricsQueueRejectReason qrej = TRIPI_METRICS_QREJECT_SHUTDOWN;
        bool is_to = false;
        const char *st_txt = NULL;
        const char *emsg = NULL;
        int http_code = tripi_server_models_sched_submit_http_error(
            sub_st, &retry_after, &qrej, &is_to, &st_txt, &emsg);
        (void)st_txt;
        if (rctx && tripi_auth_quota_lease_is_active(&rctx->quota_lease)) {
            (void)tripi_auth_quota_reconcile(&rctx->quota_lease, 0u, 0u);
            (void)tripi_auth_quota_release(&rctx->quota_lease);
        }
        if (is_to) tripi_metrics_inc_queue_timeout(srv->metrics);
        else       tripi_metrics_inc_queue_rejection(srv->metrics, qrej);
        tripi_server_models_note_queue_rejection(srv->models, mlease.entry_index, is_to);
        tripi_server_models_note_runtime_stats(srv->models, mlease.entry_index, rt, srv->metrics);
        if (mguard) {
            TriPiMetricsInferResult rej = {
                .outcome = is_to ? TRIPI_METRICS_INFER_TIMEOUT : TRIPI_METRICS_INFER_REJECTED
            };
            (void)tripi_metrics_guard_on_infer_complete(mguard, &rej);
        }
        tripi_prompt_prepared_free(&prep);
        tripi_mm_prepared_free(&mprep);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        pthread_mutex_lock(&srv->stat_mu);
        srv->req_err++;
        pthread_mutex_unlock(&srv->stat_mu);
        if (err_status) *err_status = http_code;
        out->retry_after_s = retry_after;
        snprintf(err_msg, err_cap, "%s", emsg ? emsg : "scheduler unavailable");
        return -1;
    }

    OllamaReqHandle *h = (OllamaReqHandle *)calloc(1, sizeof(OllamaReqHandle));
    if (!h) {
        tripi_sched_req_cancel(sreq, "oom");
        (void)tripi_sched_req_wait_done(sreq, NULL, NULL, NULL);
        tripi_sched_req_release(sreq);
        if (rctx && tripi_auth_quota_lease_is_active(&rctx->quota_lease)) {
            (void)tripi_auth_quota_reconcile(&rctx->quota_lease, 0u, 0u);
            (void)tripi_auth_quota_release(&rctx->quota_lease);
        }
        tripi_prompt_prepared_free(&prep);
        tripi_mm_prepared_free(&mprep);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        if (err_status) *err_status = 500;
        snprintf(err_msg, err_cap, "out of memory");
        return -1;
    }
    h->lease               = mlease;
    h->rt                  = rt;
    h->entry_index         = mlease.entry_index;
    h->active_reg_id       = tripi_server_models_register_active_req(srv->models, sreq);
    snprintf(h->model_id, sizeof(h->model_id), "%s", rt->model_id);
    h->sreq                = sreq;
    h->mprep               = mprep;
    h->rctx                = rctx;
    h->t_enq_ns            = t_enq_ns;
    h->is_stream           = oreq->stream;
    h->keep_alive_present  = oreq->keep_alive_present;
    h->keep_alive_ms       = ka_ttl_ms;
    h->keep_alive_pol      = ka_pol;
    h->is_chat             = oreq->is_chat;
    h->archive_opt_out     = oreq->archive_opt_out;
    snprintf(h->eff_tenant, sizeof(h->eff_tenant), "%s", eff_tenant);
    if (oreq->conversation_id && oreq->conversation_id_len > 0u &&
        oreq->conversation_id_len < sizeof(h->conv_id)) {
        memcpy(h->conv_id, oreq->conversation_id, oreq->conversation_id_len);
        h->conv_id[oreq->conversation_id_len] = '\0';
    }
    h->effective_ctx_limit = (rt->info.effective_context_window > 0)
                           ? rt->info.effective_context_window : rt->info.tmax;
    if (srv->episodic && oreq->is_chat && h->conv_id[0] && !h->archive_opt_out &&
        oreq->jmsgs && oreq->jmsgs->type == TRIPI_JSON_ARRAY && oreq->jmsgs->v.arr.len > 0u) {
        size_t n_arr = oreq->jmsgs->v.arr.len;
        OllamaEpisodicSpan *spans = (OllamaEpisodicSpan *)calloc(n_arr, sizeof(OllamaEpisodicSpan));
        if (spans) {
            size_t ns = 0u;
            for (size_t mi = 0u; mi < n_arr; mi++) {
                const TriPiJson *m = oreq->jmsgs->v.arr.items[mi];
                if (!m || m->type != TRIPI_JSON_OBJECT) continue;
                const char *role_s = tripi_json_get_str(m, "role", "");
                TriPiEpisodicRole erole = TRIPI_EP_ROLE_SYSTEM;
                if (strcmp(role_s, "user") == 0)           erole = TRIPI_EP_ROLE_USER;
                else if (strcmp(role_s, "tool") == 0)      erole = TRIPI_EP_ROLE_TOOL;
                else if (strcmp(role_s, "assistant") == 0) erole = TRIPI_EP_ROLE_ASSISTANT;
                else continue;

                const TriPiJson *jc = tripi_json_get(m, "content");
                if (!jc || jc->type != TRIPI_JSON_STRING || !jc->v.str.s || jc->v.str.len == 0u) {
                    continue;
                }
                char *cp = (char *)malloc(jc->v.str.len + 1u);
                if (!cp) continue;
                memcpy(cp, jc->v.str.s, jc->v.str.len);
                cp[jc->v.str.len] = '\0';

                spans[ns].role     = erole;
                spans[ns].text     = cp;
                spans[ns].text_len = jc->v.str.len;
                const char *t_id = tripi_json_get_str(m, "tool_call_id", NULL);
                if (t_id && t_id[0]) {
                    snprintf(spans[ns].turn_or_tool_id, sizeof(spans[ns].turn_or_tool_id), "%s", t_id);
                } else {
                    snprintf(spans[ns].turn_or_tool_id, sizeof(spans[ns].turn_or_tool_id), "msg_%zu", mi);
                }
                const char *tname = tripi_json_get_str(m, "name", NULL);
                if (!tname) tname = tripi_json_get_str(m, "tool_name", NULL);
                if (tname && tname[0]) {
                    snprintf(spans[ns].tool_name, sizeof(spans[ns].tool_name), "%s", tname);
                }
                ns++;
            }
            if (ns > 0u) {
                h->ep_spans   = spans;
                h->n_ep_spans = ns;
            } else {
                free(spans);
            }
        }
    }
    /* S6: For keep_alive==0, arm sticky pending_evict_gen on THIS generation immediately
     * after scheduler admission so overlapping/new acquires are rejected with 503 while
     * in-flight matching leases finish cleanly! */
    if (h->keep_alive_present && h->keep_alive_ms == 0LL) {
        (void)tripi_model_manager_apply_keep_alive_ms(
            mgr, rt->model_id, mlease.generation, 0LL, &ka_pol, NULL, NULL, 0u);
    }
    if (oreq->stream && mguard) {
        uint64_t t_adm = tripi_metrics_now_mono_ns();
        tripi_metrics_guard_on_admit_at_ns(mguard, t_adm);
        tripi_metrics_guard_on_prefill_start_at_ns(mguard, t_adm);
    }

    out->handle           = h;
    out->parse_tools      = (oreq->is_chat && prep.parse_tools &&
                             prep.resolved_tool_parser != TRIPI_TOOL_PARSER_NONE);
    out->glimmer_mode     = (oreq->is_chat && prep.glimmer_mode);
    out->starts_in_think  = prep.starts_in_think;
    out->req_seq          = seq;
    out->tool_parser_mode = prep.resolved_tool_parser;
    snprintf(out->forced_tool_name, sizeof(out->forced_tool_name), "%s", prep.forced_tool_name);
    out->max_tool_calls   = prep.max_tool_calls;
    snprintf(out->resolved_model, sizeof(out->resolved_model), "%.*s",
             (int)(sizeof(out->resolved_model) - 1u), rt->model_id);
    snprintf(out->resolved_arch, sizeof(out->resolved_arch), "%s", rt->info.arch);
    out->load_duration_ns = rt->load_duration_ns;

    tripi_prompt_prepared_free(&prep);
    return 0;
}

static int ollama_be_wake_fd(void *user, void *handle) {
    (void)user;
    OllamaReqHandle *h = (OllamaReqHandle *)handle;
    return h && h->sreq ? tripi_sched_req_wake_fd(h->sreq) : -1;
}

static int ollama_be_drain_chunks(void *user, void *handle, TriPiSseChunkCb cb, void *cb_user) {
    (void)user;
    OllamaReqHandle *h = (OllamaReqHandle *)handle;
    if (!h || !h->sreq) return -1;
    OllamaDrainWrap wrap = {
        .inner_cb   = cb,
        .inner_user = cb_user,
        .mguard     = h->rctx ? &h->rctx->mguard : NULL,
    };
    return tripi_sched_req_drain_chunks(h->sreq, ollama_drain_chunk_wrap_cb, &wrap);
}

static bool ollama_be_is_done(void *user, void *handle) {
    (void)user;
    OllamaReqHandle *h = (OllamaReqHandle *)handle;
    return !h || !h->sreq || tripi_sched_req_is_done(h->sreq);
}

static bool ollama_be_was_cancelled(void *user, void *handle) {
    (void)user;
    OllamaReqHandle *h = (OllamaReqHandle *)handle;
    return h && h->sreq && tripi_sched_req_was_cancelled(h->sreq);
}

static bool ollama_be_was_timed_out(void *user, void *handle) {
    (void)user;
    OllamaReqHandle *h = (OllamaReqHandle *)handle;
    return h && h->sreq && tripi_sched_req_was_timed_out(h->sreq);
}

static void ollama_be_cancel(void *user, void *handle, const char *reason) {
    (void)user;
    OllamaReqHandle *h = (OllamaReqHandle *)handle;
    if (h && h->sreq) tripi_sched_req_cancel(h->sreq, reason);
}

static int ollama_be_wait_done(void *user, void *handle, char **out_text, size_t *out_text_len,
                               TriPiGenStats *out_stats) {
    (void)user;
    OllamaReqHandle *h = (OllamaReqHandle *)handle;
    if (!h || !h->sreq) return -1;
    if (!out_text) {
        return tripi_sched_req_wait_done(h->sreq, NULL, NULL, out_stats);
    }
    int32_t *gen_ids = NULL;
    int n_gen = 0;
    int rc = tripi_sched_req_wait_done(h->sreq, &gen_ids, &n_gen, out_stats);
    if (rc != 0) {
        free(gen_ids);
        return rc;
    }
    const TriPiTokenizer *tok = h->rt ? h->rt->tok : NULL;
    size_t tlen = 0;
    char *txt = tok ? tripi_tok_decode(tok, gen_ids, n_gen, true, &tlen) : NULL;
    free(gen_ids);
    *out_text = txt ? txt : strdup("");
    if (out_text_len) *out_text_len = txt ? tlen : 0u;
    return 0;
}

static void ollama_be_on_wire_chunk(void *user, void *handle, size_t bytes_written) {
    (void)user;
    OllamaReqHandle *h = (OllamaReqHandle *)handle;
    if (h && h->rctx) {
        tripi_metrics_guard_on_wire_chunk(&h->rctx->mguard, bytes_written);
    }
}

static void ollama_be_on_infer_done(void *user, void *handle, bool ok, bool cancelled,
                                    const TriPiGenStats *st) {
    ServerState *srv = (ServerState *)user;
    OllamaReqHandle *h = (OllamaReqHandle *)handle;
    if (!h || h->done_recorded) return;
    h->done_recorded = true;

    int cached   = (h->sreq) ? tripi_sched_req_cached_tokens(h->sreq) : 0;
    bool was_to  = (h->sreq) ? tripi_sched_req_was_timed_out(h->sreq) : false;
    if (was_to) {
        tripi_metrics_inc_queue_timeout(srv->metrics);
        tripi_server_models_note_queue_rejection(srv->models, h->entry_index, true);
    }
    if (h->rt) {
        tripi_server_models_note_runtime_stats(srv->models, h->entry_index, h->rt, srv->metrics);
    }
    if (h->rctx && tripi_auth_quota_lease_is_active(&h->rctx->quota_lease)) {
        (void)tripi_auth_quota_reconcile(
            &h->rctx->quota_lease,
            (st && st->prompt_tokens > 0) ? (uint64_t)st->prompt_tokens : 0u,
            (st && st->generated_tokens > 0) ? (uint64_t)st->generated_tokens : 0u);
        (void)tripi_auth_quota_release(&h->rctx->quota_lease);
    }
    server_record_infer_complete_sync(h->rctx ? &h->rctx->mguard : NULL,
                                      h->t_enq_ns, ok, cancelled, was_to, cached, st);
    if (ok && st && st->prefill_s > 0.0) {
        int32_t uncached = (st->prompt_tokens > cached) ? (st->prompt_tokens - cached) : st->prompt_tokens;
        if (uncached > 0) {
            tripi_recall_arbiter_observe_prefill(srv->arbiter, h->model_id,
                                                 uncached, st->prefill_s * 1e3);
        }
    }
    if (ok && !cancelled && !was_to && srv->episodic && h->is_chat &&
        h->conv_id[0] && !h->archive_opt_out && h->ep_spans && h->n_ep_spans > 0u) {
        TriPiRecallScope ep_scope;
        if (tripi_recall_scope_init_conversation(&ep_scope, h->eff_tenant, h->conv_id, false) == 0) {
            TriPiEpisodicTriggerCtx trig;
            memset(&trig, 0, sizeof(trig));
            trig.logical_history_tokens = st ? st->prompt_tokens : 0;
            trig.effective_ctx_limit    = h->effective_ctx_limit;
            for (size_t si = 0u; si < h->n_ep_spans; si++) {
                const OllamaEpisodicSpan *sp = &h->ep_spans[si];
                if (!sp->text || sp->text_len == 0u) continue;
                TriPiEpisodicTurnInput tin;
                memset(&tin, 0, sizeof(tin));
                tin.role            = sp->role;
                tin.status          = TRIPI_EP_TURN_COMMITTED;
                tin.turn_or_tool_id = sp->turn_or_tool_id[0] ? sp->turn_or_tool_id : NULL;
                tin.tool_name       = sp->tool_name[0] ? sp->tool_name : NULL;
                tin.text            = sp->text;
                tin.text_len        = sp->text_len;
                (void)tripi_episodic_enqueue_committed(srv->episodic, &ep_scope, &tin, &trig, NULL);
            }
        }
    }
    pthread_mutex_lock(&srv->stat_mu);
    if (ok && st) {
        srv->req_ok++;
        srv->prompt_toks_total += (uint64_t)st->prompt_tokens;
        srv->gen_toks_total    += (uint64_t)st->generated_tokens;
        srv->sum_pp_tps        += st->pp_tps;
        srv->sum_dec_tps       += st->decode_tps;
        srv->infer_runs++;
    } else {
        srv->req_err++;
    }
    pthread_mutex_unlock(&srv->stat_mu);
}

static void ollama_be_release(void *user, void *handle) {
    ServerState *srv = (ServerState *)user;
    OllamaReqHandle *h = (OllamaReqHandle *)handle;
    if (!h) return;
    if (!h->done_recorded && h->rctx && tripi_auth_quota_lease_is_active(&h->rctx->quota_lease)) {
        (void)tripi_auth_quota_reconcile(&h->rctx->quota_lease, 0u, 0u);
        (void)tripi_auth_quota_release(&h->rctx->quota_lease);
    }
    tripi_mm_prepared_free(&h->mprep);
    if (h->ep_spans) {
        for (size_t si = 0u; si < h->n_ep_spans; si++) {
            free(h->ep_spans[si].text);
        }
        free(h->ep_spans);
        h->ep_spans   = NULL;
        h->n_ep_spans = 0u;
    }
    if (h->sreq && !tripi_sched_req_is_done(h->sreq)) {
        /* Apply keep_alive policy to this generation BEFORE detaching so final detached
         * lease release still honors keep_alive without holding a separate policy struct. */
        if (h->keep_alive_present && h->lease.active) {
            (void)tripi_model_manager_apply_keep_alive_ms(
                tripi_server_models_manager(srv->models),
                h->model_id, h->lease.generation, h->keep_alive_ms,
                &h->keep_alive_pol, NULL, NULL, 0u);
        }
        /* Early client disconnect with active scheduler work: retain lease until done! */
        if (tripi_server_models_detach_cancelled_op(
                srv->models, &h->lease, h->sreq, h->active_reg_id,
                "client_disconnect", NULL, NULL) == 0) {
            free(h);
            return;
        }
        tripi_sched_req_cancel(h->sreq, "client_disconnect");
        (void)tripi_sched_req_wait_done(h->sreq, NULL, NULL, NULL);
    }
    if (h->active_reg_id) {
        tripi_server_models_unregister_active_req(srv->models, h->active_reg_id);
    }
    if (h->sreq) tripi_sched_req_release(h->sreq);
    if (h->lease.active) {
        if (h->keep_alive_present) {
            if (h->rt) {
                tripi_server_models_note_runtime_stats(srv->models, h->entry_index, h->rt, NULL);
            }
            (void)tripi_model_manager_apply_keep_alive_and_release_ms(
                &h->lease, h->keep_alive_ms, &h->keep_alive_pol, NULL, NULL, 0u);
        } else {
            (void)tripi_server_models_release_lease(srv->models, &h->lease);
        }
    }
    free(h);
}

/* ============================================================================
 * HTTP Route Registration (OpenAI /v1/... + TriPi + Ollama /api/...)
 * ============================================================================ */
static void route_on_request(const TriPiHttpReq *req, void *ctx) {
    (void)req;
    ServerState *srv = (ServerState *)ctx;
    if (g_tls_req_ctx) {
        tripi_metrics_guard_on_body_done(&g_tls_req_ctx->mguard);
    }
    pthread_mutex_lock(&srv->stat_mu);
    srv->req_total++;
    pthread_mutex_unlock(&srv->stat_mu);
}

static void route_health(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    (void)req;
    handle_health((ServerState *)ctx, conn);
}
static void route_models(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    (void)req;
    handle_models((ServerState *)ctx, conn);
}
static void route_model_by_id(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    ServerState *srv = (ServerState *)ctx;
    const char *id = req->path + 11;
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512);
    int st = 404;
    char err[256] = {0};
    if (tripi_server_models_format_openai_get(srv->models, id, &jb, &st, err, sizeof(err)) == 0) {
        (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    } else {
        (void)send_http_error_ex(conn, st, NULL, 0, "model", err[0] ? err : "model not found");
    }
    tripi_jb_free(&jb);
}
static void route_metrics(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    (void)req;
    handle_metrics((ServerState *)ctx, conn);
}
static void route_metrics_prometheus(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    (void)req;
    handle_metrics_prometheus((ServerState *)ctx, conn);
}
static void route_chat_completions(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_completions((ServerState *)ctx, conn, req, true);
}
static void route_completions(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_completions((ServerState *)ctx, conn, req, false);
}
static void route_v1_embeddings(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_embeddings((ServerState *)ctx, conn, req, true);
}
static void route_legacy_embedding(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_embeddings((ServerState *)ctx, conn, req, false);
}
static void route_images_generations(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_images_generations((ServerState *)ctx, conn, req);
}
static void route_detect(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_detect((ServerState *)ctx, conn, req);
}
static bool content_type_is_octet_stream(const char *ct) {
    static const char k_oct[] = "application/octet-stream";
    const size_t n = sizeof(k_oct) - 1u;
    if (!ct) return false;
    while (*ct == ' ' || *ct == '\t') ct++;
    if (strncasecmp(ct, k_oct, n) != 0) return false;
    char end = ct[n];
    return end == '\0' || end == ';' || end == ' ' || end == '\t';
}

static void handle_mkkv_page_put(ServerState *srv, TriPiHttpConn *conn, const TriPiHttpReq *req) {
    if (req->has_content_type && (req->content_type_dup || req->content_type_truncated)) {
        (void)send_http_error(conn, 400, "Bad Request",
                              "invalid, duplicate, or oversized Content-Type header");
        return;
    }
    bool is_binary = req->has_content_type && content_type_is_octet_stream(req->content_type);
    TriPiJson *j = NULL;
    const char *req_model = NULL;
    size_t req_model_len = 0u;
    const char *handle = "";
    size_t handle_len = 0u;
    const char *tenant_js = "";
    size_t tenant_js_len = 0u;
    TriPiMkkvPutMeta put_meta;
    tripi_mkkv_put_meta_init(&put_meta);
    uint8_t *owned_blob = NULL;
    const uint8_t *blob = NULL;
    size_t blen = 0u;

    if (is_binary) {
        if (req->model_hdr_dup || req->model_hdr_truncated) {
            (void)send_http_error_param(conn, 400, "Bad Request", "model",
                                        "invalid, duplicate, or oversized X-TriPi-Model header");
            return;
        }
        if (req->mkkv_handle_hdr_dup || req->mkkv_handle_hdr_truncated) {
            (void)send_http_error_param(conn, 400, "Bad Request", "page_handle",
                                        "invalid, duplicate, or oversized X-TriPi-Mkkv-Handle header");
            return;
        }
        if (!req->body || req->body_len == 0u) {
            (void)send_http_error(conn, 400, "Bad Request", "empty binary MKKV payload");
            return;
        }
        req_model = req->has_model_hdr ? req->model_hdr : NULL;
        handle = req->has_mkkv_handle_hdr ? req->mkkv_handle_hdr : "";
        handle_len = strlen(handle);
        if (handle_len > 0 && !tripi_mkkv_cache_handle_valid(handle)) {
            (void)send_http_error_param(conn, 400, "Bad Request", "page_handle",
                                        "page_handle must be 1..64 ASCII [A-Za-z0-9._:-]");
            return;
        }
    } else {
        j = tripi_json_parse(req->body, req->body_len);
        if (!j || j->type != TRIPI_JSON_OBJECT) {
            tripi_json_free(j);
            (void)send_http_error(conn, 400, "Bad Request", "invalid JSON body");
            return;
        }
        const TriPiJson *jm = tripi_json_get(j, "model");
        if (jm && jm->type != TRIPI_JSON_NULL) {
            if (!json_str_clean(jm, &req_model, &req_model_len)) {
                tripi_json_free(j);
                (void)send_http_error_param(conn, 400, "Bad Request", "model",
                                            "model must be a string without embedded NUL bytes");
                return;
            }
        }
        const TriPiJson *jph = tripi_json_get(j, "page_handle");
        if (jph && jph->type != TRIPI_JSON_NULL && !json_str_clean(jph, &handle, &handle_len)) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "page_handle",
                                        "page_handle must be a string without embedded NUL bytes");
            return;
        }
        const TriPiJson *jten = tripi_json_get(j, "tenant_id");
        if (jten && jten->type != TRIPI_JSON_NULL && !json_str_clean(jten, &tenant_js, &tenant_js_len)) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "tenant_id",
                                        "tenant_id must be a string without embedded NUL bytes");
            return;
        }
        const TriPiJson *jmkkv = tripi_json_get(j, "mongrel_kv_v2_b64");
        if (handle_len > 0 && !tripi_mkkv_cache_handle_valid(handle)) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "page_handle",
                                        "page_handle must be 1..64 ASCII [A-Za-z0-9._:-]");
            return;
        }
        if (!jmkkv || jmkkv->type != TRIPI_JSON_STRING || !jmkkv->v.str.s || jmkkv->v.str.len == 0) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_v2_b64",
                                        "mongrel_kv_v2_b64 must be a non-empty base64 string");
            return;
        }

        /* R4: Parse optional client metadata (doc_id, doc_rev, compatible_prefix_sha256);
         * strictly rejects client attempts to forge provenance_trust or ctx_compat_sha256. */
        char meta_err[256] = {0};
        if (tripi_mkkv_cache_parse_put_meta_jobj(j, &put_meta, meta_err, sizeof(meta_err)) != 0) {
            tripi_json_free(j);
            (void)send_http_error(conn, 400, "Bad Request",
                                  meta_err[0] ? meta_err : "invalid MKKV provenance metadata");
            return;
        }
    }

    char eff_tenant[64];
    int ten_status = 400;
    char ten_err[192] = {0};
    if (server_resolve_tenant_http(srv, conn, req, tenant_js, tenant_js_len,
                                   eff_tenant, sizeof(eff_tenant),
                                   &ten_status, ten_err, sizeof(ten_err)) != 0) {
        tripi_json_free(j);
        const char *st_txt = (ten_status == 403) ? "Forbidden"
                           : (ten_status == 401) ? "Unauthorized" : "Bad Request";
        (void)send_http_error_param(conn, ten_status, st_txt, "tenant_id",
                                    ten_err[0] ? ten_err : "invalid tenant_id");
        return;
    }

    /* S5: Resolve & acquire generation-checked model lease BEFORE accessing model MKKV cache */
    TriPiModelLease mlease;
    memset(&mlease, 0, sizeof(mlease));
    int mhttp = 500;
    char mres_err[256] = {0};
    if (tripi_server_models_resolve_and_acquire(
            srv->models, (req_model && req_model[0]) ? req_model : NULL,
            TRIPI_SRV_OP_MKKV, false, &mlease, &mhttp, mres_err, sizeof(mres_err)) != TRIPI_SRV_MODELS_OK) {
        tripi_json_free(j);
        (void)send_http_error_ex(conn, mhttp, NULL, (mhttp == 503) ? 1 : 0, "model",
                                 mres_err[0] ? mres_err : "model unavailable for MKKV page cache");
        return;
    }
    TriPiModelRuntime *rt = tripi_server_models_lease_runtime(&mlease);
    if (!rt || !rt->mkkv_cache || !rt->supports_mkkv ||
        rt->info.family != TRIPI_FAMILY_GEMMA4 || rt->info.global_kv_ring <= 0) {
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request",
                              "resident MKKV page cache unavailable on selected model");
        return;
    }

    if (is_binary) {
        blob = (const uint8_t *)req->body;
        blen = req->body_len;
    } else {
        const TriPiJson *jmkkv = tripi_json_get(j, "mongrel_kv_v2_b64");
        if (tripi_base64_decode(jmkkv->v.str.s, jmkkv->v.str.len, &owned_blob, &blen) != 0) {
            free(owned_blob);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_v2_b64",
                                        "invalid base64 payload");
            return;
        }
        blob = owned_blob;
    }
    TriPiMkkvParsed mp;
    char merr[256] = {0};
    if (tripi_mkkv_parse(blob, blen, &mp, merr, sizeof(merr)) != 0 ||
        tripi_mkkv_validate_numeric(&mp, merr, sizeof(merr)) != 0) {
        free(owned_blob);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request",
                                    is_binary ? "body" : "mongrel_kv_v2_b64",
                                    merr[0] ? merr : "invalid MKKV v1/v2 payload");
        return;
    }
    char digest[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(blob, blen, digest);
    char auto_handle[48];
    const char *eff_handle = handle;
    if (handle_len == 0) {
        snprintf(auto_handle, sizeof(auto_handle), "mkkv_%.32s", digest);
        eff_handle = auto_handle;
    }
    bool has_local = tripi_mkkv_scope_has_local(mp.scope_id);
    int prc = tripi_mkkv_cache_put_ex(rt->mkkv_cache, eff_tenant, eff_handle, blob, blen, &put_meta);
    free(owned_blob);
    if (prc == TRIPI_MKKV_CACHE_ERR_CONFLICT) {
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_json_free(j);
        (void)send_http_error_param(conn, 409, "Conflict", "page_handle",
                                    "immutable page_handle already bound to different MKKV content or metadata");
        return;
    }
    if (prc == TRIPI_MKKV_CACHE_ERR_FULL) {
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_json_free(j);
        (void)send_http_error(conn, 507, "Insufficient Storage", "MKKV page cache full or page exceeds cache cap");
        return;
    }
    if (prc == TRIPI_MKKV_CACHE_ERR_OOM) {
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_json_free(j);
        (void)send_http_error(conn, 500, "Internal Server Error", "out of memory allocating MKKV page cache entry");
        return;
    }
    if (prc != TRIPI_MKKV_CACHE_OK) {
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "invalid MKKV page cache registration parameters");
        return;
    }

    char meta_json[1024];
    size_t meta_json_len = 0u;
    meta_json[0] = '\0';
    TriPiMkkvCacheEntry *ref = tripi_mkkv_cache_get_ref(rt->mkkv_cache, eff_tenant, eff_handle);
    if (ref) {
        if (tripi_mkkv_cache_format_meta_json(ref, false, meta_json, sizeof(meta_json), &meta_json_len) != 0) {
            meta_json[0] = '\0';
            meta_json_len = 0u;
        }
        tripi_mkkv_cache_release(rt->mkkv_cache, ref);
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512u + meta_json_len);
    tripi_jb_puts(&jb, "{\"stored\":true,\"model\":");
    tripi_jb_cstr(&jb, rt->model_id);
    tripi_jb_puts(&jb, ",\"page_handle\":");
    tripi_jb_cstr(&jb, eff_handle);
    tripi_jb_puts(&jb, ",\"sha256\":");
    tripi_jb_cstr(&jb, digest);
    tripi_jb_printf(&jb, ",\"bytes\":%zu,\"n_tokens\":%u,\"has_local\":%s",
                    blen, (unsigned)mp.n_tokens, has_local ? "true" : "false");
    if (meta_json_len > 0u) {
        tripi_jb_putc(&jb, ',');
        tripi_jb_raw(&jb, meta_json, meta_json_len);
    }
    tripi_jb_putc(&jb, '}');

    (void)tripi_server_models_release_lease(srv->models, &mlease);
    tripi_json_free(j);
    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void handle_mkkv_page_delete(ServerState *srv, TriPiHttpConn *conn, const TriPiHttpReq *req) {
    char handle[TRIPI_MKKV_CACHE_HANDLE_MAX_LEN + 1u];
    char req_model[TRIPI_CATALOG_ID_MAX_LEN + 1u];
    char derr[256] = {0};
    if (tripi_server_models_extract_http_mkkv_delete(
            conn, req, handle, sizeof(handle), req_model, sizeof(req_model),
            derr, sizeof(derr)) != 0) {
        (void)send_http_error_param(conn, 400, "Bad Request", "page_handle",
                                    derr[0] ? derr : "invalid MKKV delete target");
        return;
    }

    char eff_tenant[64];
    int ten_status = 400;
    char ten_err[192] = {0};
    if (server_resolve_tenant_http(srv, conn, req, "", 0u,
                                   eff_tenant, sizeof(eff_tenant),
                                   &ten_status, ten_err, sizeof(ten_err)) != 0) {
        const char *st_txt = (ten_status == 403) ? "Forbidden"
                           : (ten_status == 401) ? "Unauthorized" : "Bad Request";
        (void)send_http_error_param(conn, ten_status, st_txt, "tenant_id",
                                    ten_err[0] ? ten_err : "invalid tenant_id");
        return;
    }

    bool deleted = false;
    char resolved_model[TRIPI_CATALOG_ID_MAX_LEN + 1u];
    int mhttp = 500;
    if (tripi_server_models_delete_mkkv_page(
            srv->models, req_model[0] ? req_model : NULL, eff_tenant, handle,
            &deleted, resolved_model, sizeof(resolved_model),
            &mhttp, derr, sizeof(derr)) != TRIPI_SRV_MODELS_OK) {
        (void)send_http_error_ex(conn, mhttp, NULL, (mhttp == 503) ? 1 : 0, "model",
                                 derr[0] ? derr : "failed to resolve model for MKKV delete");
        return;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 192);
    tripi_jb_printf(&jb, "{\"deleted\":%s,\"page_handle\":", deleted ? "true" : "false");
    tripi_jb_cstr(&jb, handle);
    tripi_jb_puts(&jb, ",\"model\":");
    tripi_jb_cstr(&jb, resolved_model);
    tripi_jb_putc(&jb, '}');
    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void handle_memory_session_delete(ServerState *srv, TriPiHttpConn *conn, const HttpReq *req) {
    if (!srv->episodic) {
        (void)send_http_error(conn, 503, "Service Unavailable",
                              "episodic archive is not enabled (start server with --episodic-archive)");
        return;
    }

    ServerReqCtx *rctx = server_current_req_ctx(conn);
    char eff_tenant[64];
    eff_tenant[0] = '\0';
    bool authenticated = false;
    bool authorized    = false;

    if (tripi_auth_mode(&srv->auth) == TRIPI_AUTH_MODE_SCOPED) {
        if (rctx && rctx->has_principal && rctx->principal.authenticated) {
            authenticated = true;
            authorized    = ((rctx->principal.scopes &
                              (TRIPI_AUTH_SCOPE_INFERENCE | TRIPI_AUTH_SCOPE_ADMIN)) != 0u);
            snprintf(eff_tenant, sizeof(eff_tenant), "%s", rctx->principal.tenant_id);
        }
    } else {
        int ten_status = 400;
        char ten_err[192] = {0};
        if (server_resolve_tenant_http(srv, conn, req, "", 0u,
                                       eff_tenant, sizeof(eff_tenant),
                                       &ten_status, ten_err, sizeof(ten_err)) != 0) {
            (void)send_http_error(conn, ten_status, server_http_status_text(ten_status),
                                  ten_err[0] ? ten_err : "invalid tenant_id");
            return;
        }
        authenticated = true;
        authorized    = true;
    }

    TriPiEpisodicDeleteHttpReq dreq;
    memset(&dreq, 0, sizeof(dreq));
    dreq.authenticated        = authenticated;
    dreq.authorized           = authorized;
    dreq.authenticated_tenant = eff_tenant;
    dreq.header_conv_id       = NULL;
    dreq.query_string         = req->query[0] ? req->query : NULL;
    dreq.body                 = req->body;
    dreq.body_len             = req->body_len;

    TriPiEpisodicDeleteHttpResp dresp;
    memset(&dresp, 0, sizeof(dresp));
    (void)tripi_episodic_handle_delete_session_http(srv->episodic, &dreq, &dresp);
    int st = (dresp.http_status >= 200 && dresp.http_status <= 599) ? dresp.http_status : 500;
    if (dresp.json_body && dresp.json_len > 0u) {
        (void)send_http_json(conn, st, server_http_status_text(st), dresp.json_body, dresp.json_len);
    } else {
        (void)send_http_error(conn, st, server_http_status_text(st), "session memory deletion failed");
    }
    tripi_episodic_delete_http_resp_free(&dresp);
}

static void route_memory_session_delete(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_memory_session_delete((ServerState *)ctx, conn, req);
}

static void route_mkkv_page_put(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_mkkv_page_put((ServerState *)ctx, conn, req);
}
static void route_mkkv_page_delete(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_mkkv_page_delete((ServerState *)ctx, conn, req);
}

static void route_recall_ingest(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_recall_ingest((ServerState *)ctx, conn, req);
}
static void route_recall_query(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_recall_query((ServerState *)ctx, conn, req);
}
static void route_recall_compress(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_recall_compress((ServerState *)ctx, conn, req);
}
static void route_recall_range(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_recall_range((ServerState *)ctx, conn, req);
}
static void route_recall_reindex(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_recall_reindex((ServerState *)ctx, conn, req);
}

static int server_init_router(ServerState *srv) {
    /* Pass api_key=NULL to transport: H2 pre-body server_http_authz_cb owns auth
     * for all three modes (none, legacy --api-key, scoped --auth-config). */
    TriPiHttpTransport tp = server_http_tp(&srv->lifecycle, srv->max_body_bytes, NULL);
    tripi_http_router_init(&srv->router, &tp);
    tripi_http_router_set_admit(&srv->router, tripi_lifecycle_http_admit_cb, &srv->lifecycle);
    tripi_http_router_set_authz(&srv->router, server_http_authz_cb, srv);
    tripi_http_router_set_logger(&srv->router, server_http_log_cb, srv, false);
    srv->router.on_request     = route_on_request;
    srv->router.on_request_ctx = srv;

    /* OpenAI + TriPi endpoints (every registration checked; reject duplicate/shadow/overflow) */
    if (tripi_http_router_add_conn(&srv->router, "GET",    "/health",                false, TRIPI_HTTP_ROUTE_PUBLIC | TRIPI_HTTP_ROUTE_CONTROL,  route_health,                 srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "GET",    "/ready",                 false, TRIPI_HTTP_ROUTE_PUBLIC | TRIPI_HTTP_ROUTE_CONTROL,  tripi_lifecycle_handle_ready, &srv->lifecycle) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "GET",    "/v1/models",             false, TRIPI_HTTP_ROUTE_NONE,                               route_models,                 srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "GET",    "/v1/models/",            true,  TRIPI_HTTP_ROUTE_NONE,                               route_model_by_id,            srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "GET",    "/metrics",               false, TRIPI_HTTP_ROUTE_METRICS | TRIPI_HTTP_ROUTE_CONTROL, route_metrics,                srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "GET",    "/metrics/prometheus",    false, TRIPI_HTTP_ROUTE_METRICS | TRIPI_HTTP_ROUTE_CONTROL, route_metrics_prometheus,     srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/v1/chat/completions",   false, TRIPI_HTTP_ROUTE_INFERENCE,                          route_chat_completions,       srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/v1/completions",        false, TRIPI_HTTP_ROUTE_INFERENCE,                          route_completions,            srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/v1/embeddings",         false, TRIPI_HTTP_ROUTE_INFERENCE,                          route_v1_embeddings,          srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/embedding",             false, TRIPI_HTTP_ROUTE_INFERENCE,                          route_legacy_embedding,       srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/v1/images/generations", false, TRIPI_HTTP_ROUTE_INFERENCE,                          route_images_generations,     srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/v1/detect",             false, TRIPI_HTTP_ROUTE_INFERENCE,                          route_detect,                 srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/v1/recall/ingest",      false, TRIPI_HTTP_ROUTE_INFERENCE,                          route_recall_ingest,          srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/v1/recall/query",       false, TRIPI_HTTP_ROUTE_INFERENCE,                          route_recall_query,           srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/v1/recall/compress",    false, TRIPI_HTTP_ROUTE_INFERENCE,                          route_recall_compress,        srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/v1/recall/range",       false, TRIPI_HTTP_ROUTE_INFERENCE,                          route_recall_range,           srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/v1/recall/reindex",     false, TRIPI_HTTP_ROUTE_INFERENCE,                          route_recall_reindex,         srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/v1/mkkv/pages",         false, TRIPI_HTTP_ROUTE_INFERENCE,                          route_mkkv_page_put,          srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "DELETE", "/v1/mkkv/pages/",      true,  TRIPI_HTTP_ROUTE_INFERENCE,                          route_mkkv_page_delete,       srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "DELETE", "/v1/memory/session",   false, TRIPI_HTTP_ROUTE_NONE,                               route_memory_session_delete,  srv) != 0) return -1;

    /* S6 Scoped Admin Operations (/v1/admin/drain, /v1/admin/resume, /v1/admin/models/{id}/{unload,reload}) */
    tripi_admin_ctx_init(&srv->admin_ctx, &srv->lifecycle,
                         tripi_server_models_manager(srv->models),
                         &srv->auth, srv->model_drain_timeout_ms);
    if (tripi_admin_register_routes(&srv->router, &srv->admin_ctx) != 0) return -1;

    /* Ollama-compatible /api/... endpoints routed through S5 model-scoped runtime state */
    TriPiOllamaBackend obe;
    memset(&obe, 0, sizeof(obe));
    obe.get_model_info         = ollama_be_get_model_info;
    obe.submit                 = ollama_be_submit;
    obe.wake_fd                = ollama_be_wake_fd;
    obe.drain_chunks           = ollama_be_drain_chunks;
    obe.is_done                = ollama_be_is_done;
    obe.was_cancelled          = ollama_be_was_cancelled;
    obe.cancel                 = ollama_be_cancel;
    obe.wait_done              = ollama_be_wait_done;
    obe.release                = ollama_be_release;
    obe.record_result          = NULL; /* on_infer_done handles single-observation metrics + legacy stats */
    obe.embed                  = NULL;
    obe.on_wire_chunk          = ollama_be_on_wire_chunk;
    obe.on_infer_done          = ollama_be_on_infer_done;
    obe.multi_model_mode       = true;
    obe.was_timed_out          = ollama_be_was_timed_out;
    obe.format_tags            = ollama_be_format_tags;
    obe.format_ps              = ollama_be_format_ps;
    obe.format_show            = ollama_be_format_show;
    obe.handle_embed              = ollama_be_handle_embed;
    obe.handle_keep_alive_ping    = ollama_be_handle_keep_alive_ping;
    obe.handle_keep_alive_ping_ex = ollama_be_handle_keep_alive_ping_ex;
    tripi_ollama_ctx_init(&srv->ollama_ctx, &srv->router.tp, &obe, srv);
    if (tripi_ollama_register_routes(&srv->router, &srv->ollama_ctx) != 0) {
        tripi_ollama_ctx_destroy(&srv->ollama_ctx);
        return -1;
    }
    return 0;
}

/* ============================================================================
 * S5 Production TriPiServerRuntimeFactory (Engine / EmbedStatic / Image / MM / Det)
 * ============================================================================ */

static const char *server_canonicalize_cli_path(const char *in, char *out, size_t out_cap) {
    if (!in || !in[0] || !out || out_cap < 2u) return NULL;
    char resolved[4096];
    if (realpath(in, resolved) != NULL && strlen(resolved) < out_cap) {
        snprintf(out, out_cap, "%s", resolved);
        return out;
    }
    if (in[0] == '/') {
        snprintf(out, out_cap, "%s", in);
        return out;
    }
    char cwd[2048];
    if (getcwd(cwd, sizeof(cwd)) != NULL) {
        int n = snprintf(out, out_cap, "%s/%s", cwd, in);
        if (n > 0 && (size_t)n < out_cap) return out;
    }
    snprintf(out, out_cap, "%s", in);
    return out;
}

static void server_compute_adapter_digest(const TriPiEngineConfig *ecfg, char out_hex[65]) {
    if (!out_hex) return;
    out_hex[0] = '\0';
    if (!ecfg || ecfg->n_loras <= 0) return;
    TriPiJsonBuf ab;
    tripi_jb_init(&ab, 256u);
    if (!ab.buf) return;
    for (int i = 0; i < ecfg->n_loras; i++) {
        if (!ecfg->lora_paths[i] || !ecfg->lora_paths[i][0]) continue;
        tripi_jb_printf(&ab, "%s:%.6f;", ecfg->lora_paths[i], (double)ecfg->lora_scales[i]);
    }
    if (ab.len > 0u) {
        tripi_sha256_bytes_hex(ab.buf, ab.len, out_hex);
    }
    tripi_jb_free(&ab);
}

static int server_factory_load_backend(const TriPiCatalogModelSpec *spec,
                                       void *dev_handle,
                                       TriPiModelRuntime *rt,
                                       uint64_t *out_actual_bytes,
                                       char *err_buf, size_t err_cap,
                                       void *user) {
    (void)dev_handle;
    ServerState *srv = (ServerState *)user;
    if (!srv || !spec || !rt) {
        snprintf(err_buf, err_cap, "invalid runtime factory arguments");
        return -1;
    }
    const ServerFactoryCfg *fcfg = &srv->factory_cfg;

    /* Role: V1 checked static embedding provider */
    if (spec->role == TRIPI_MODEL_ROLE_EMBED_STATIC) {
        rt->embed_static = tripi_embed_static_open_gguf(
            spec->id, spec->model_path, NULL, err_buf, err_cap);
        if (!rt->embed_static) {
            if (!err_buf[0]) snprintf(err_buf, err_cap, "failed to open static embedding model %s", spec->model_path);
            return -1;
        }
        snprintf(rt->info.arch, sizeof(rt->info.arch), "embed-static");
        rt->info.H     = tripi_embed_static_hidden_dim(rt->embed_static);
        rt->info.vocab = tripi_embed_static_vocab_size(rt->embed_static);
        rt->info.tmax  = TRIPI_EMBED_STATIC_DEFAULT_MAX_TOKENS;
        rt->skip_default_sched = true;
        if (out_actual_bytes) {
            *out_actual_bytes = rt->model_file_bytes > 0u ? rt->model_file_bytes : spec->resident_bytes;
        }
        return 0;
    }

    /* Role: Image generation (Anima / Ideogram4) */
    bool is_i4_dir = tripi_i4_is_model_dir(spec->model_path);
    bool use_i4    = (spec->role == TRIPI_MODEL_ROLE_IMAGE &&
                      (strcmp(fcfg->image_backend, "ideogram4") == 0 ||
                       (strcmp(fcfg->image_backend, "auto") == 0 && is_i4_dir)));
    bool use_anima = (spec->role == TRIPI_MODEL_ROLE_IMAGE && !use_i4) ||
                     (fcfg->is_legacy_single && !is_i4_dir &&
                      (strcmp(fcfg->image_backend, "anima") == 0 ||
                       (strcmp(fcfg->image_backend, "auto") == 0 && tripi_anima_is_model_dir(spec->model_path))));

    if (use_i4) {
        rt->is_ideogram4 = true;
        rt->skip_default_sched = true;
        snprintf(rt->image_dir, sizeof(rt->image_dir), "%s", spec->model_path);
        rt->i4_default_cfg = fcfg->i4_cfg;
        rt->i4_default_cfg.n_threads = spec->n_threads;
        rt->anima_default_cfg = fcfg->anima_cfg;
        rt->anima_default_cfg.width     = rt->i4_default_cfg.width;
        rt->anima_default_cfg.height    = rt->i4_default_cfg.height;
        rt->anima_default_cfg.steps     = rt->i4_default_cfg.num_steps;
        rt->anima_default_cfg.cfg_scale = rt->i4_default_cfg.guidance_scale;
        snprintf(rt->info.arch, sizeof(rt->info.arch), "ideogram4");
        rt->info.tmax    = TRIPI_I4_DEFAULT_MAX_TEXT_TOKENS;
        rt->info.has_npu = false;
        if (out_actual_bytes) *out_actual_bytes = spec->resident_bytes;
        return 0;
    }
    if (use_anima) {
        rt->is_anima = true;
        rt->skip_default_sched = true;
        snprintf(rt->image_dir, sizeof(rt->image_dir), "%s", spec->model_path);
        rt->anima_default_cfg = fcfg->anima_cfg;
        rt->anima_default_cfg.n_threads    = spec->n_threads;
        rt->anima_default_cfg.npu_pack_dir = spec->npu_cache_dir;
        if (spec->device_policy == TRIPI_DEV_POLICY_CPU || spec->npu_policy == TRIPI_POLICY_OFF) {
            rt->anima_default_cfg.use_npu = false;
        }
        if (spec->device_policy == TRIPI_DEV_POLICY_CPU || spec->gpu_head_policy == TRIPI_POLICY_OFF) {
            rt->anima_default_cfg.use_gpu = false;
        }
        snprintf(rt->info.arch, sizeof(rt->info.arch), "anima-cosmos-2.9b");
        rt->info.tmax    = TRIPI_ANIMA_TEXT_SEQ_LEN;
        rt->info.has_npu = rt->anima_default_cfg.use_npu;
        if (out_actual_bytes) *out_actual_bytes = spec->resident_bytes;
        return 0;
    }

    /* Generative / Vision / Detect model backed by TriPiEngine */
    TriPiEngineConfig ecfg;
    if (fcfg->is_legacy_single) {
        ecfg = fcfg->legacy_eng_cfg;
        rt->default_gp = fcfg->legacy_gp;
    } else {
        tripi_engine_config_default(&ecfg);
        ecfg.eager_npu = 1;
    }

    ecfg.gguf_path = spec->model_path;
    if (spec->drafter_path && spec->drafter_path[0]) {
        ecfg.drafter_path = spec->drafter_path;
        rt->default_gp.use_drafter    = true;
        rt->default_gp.drafter_policy = TRIPI_POLICY_ON;
    }
    if (spec->lora_path && spec->lora_path[0] && (!fcfg->is_legacy_single || ecfg.n_loras == 0)) {
        ecfg.lora_paths[0]  = spec->lora_path;
        ecfg.lora_scales[0] = 1.0f;
        ecfg.n_loras        = 1;
    }
    if (spec->stream_path && spec->stream_path[0]) {
        ecfg.tstream_path   = spec->stream_path;
        ecfg.stream_experts = 1;
    }
    if (spec->npu_cache_dir && spec->npu_cache_dir[0]) ecfg.npu_cache_dir = spec->npu_cache_dir;
    if (spec->spv_dir && spec->spv_dir[0])             ecfg.spv_dir       = spec->spv_dir;

    if (!fcfg->is_legacy_single || (spec->explicit_mask & TRIPI_SPEC_EXP_N_THREADS)) {
        ecfg.n_threads = spec->n_threads;
    }
    if (!fcfg->is_legacy_single || (spec->explicit_mask & TRIPI_SPEC_EXP_TMAX)) {
        ecfg.tmax = spec->tmax;
    }
    if (!fcfg->is_legacy_single || (spec->explicit_mask & TRIPI_SPEC_EXP_KV_TYPE)) {
        ecfg.kv_type = spec->kv_type;
    }
    if (!fcfg->is_legacy_single || (spec->explicit_mask & TRIPI_SPEC_EXP_KV_WINDOW)) {
        ecfg.kv_window = spec->kv_window;
    }
    if (!fcfg->is_legacy_single || (spec->explicit_mask & TRIPI_SPEC_EXP_KV_SINKS)) {
        ecfg.kv_sinks = spec->kv_sinks;
    }
    if (!fcfg->is_legacy_single || (spec->explicit_mask & TRIPI_SPEC_EXP_GPU_HEAD_FRAC)) {
        ecfg.gpu_head_frac = spec->gpu_head_frac;
    }
    if (!fcfg->is_legacy_single || (spec->explicit_mask & TRIPI_SPEC_EXP_NPU_POLICY)) {
        ecfg.npu_policy = spec->npu_policy;
    }
    if (!fcfg->is_legacy_single || (spec->explicit_mask & TRIPI_SPEC_EXP_GPU_HEAD_POLICY)) {
        ecfg.gpu_head_policy = spec->gpu_head_policy;
    }
    if (!fcfg->is_legacy_single || (spec->explicit_mask & TRIPI_SPEC_EXP_BOUNDED_KV_POLICY)) {
        ecfg.bounded_kv_policy = spec->bounded_kv_policy;
    }

    /* Enforce device_policy contract (CPU policy MUST never touch NPU or GPU!) */
    if (spec->device_policy == TRIPI_DEV_POLICY_CPU) {
        ecfg.npu_policy        = TRIPI_POLICY_OFF;
        ecfg.gpu_head_policy   = TRIPI_POLICY_OFF;
        ecfg.gpu_shared_policy = TRIPI_POLICY_OFF;
        ecfg.gpu_head_frac     = 0.0f;
        ecfg.npu_cache_dir     = NULL;
        ecfg.eager_npu         = 0;
    } else if (spec->device_policy == TRIPI_DEV_POLICY_NPU) {
        ecfg.gpu_head_policy   = TRIPI_POLICY_OFF;
        ecfg.gpu_shared_policy = TRIPI_POLICY_OFF;
        ecfg.gpu_head_frac     = 0.0f;
        if (ecfg.npu_policy == TRIPI_POLICY_AUTO) ecfg.npu_policy = TRIPI_POLICY_ON;
    } else if (spec->device_policy == TRIPI_DEV_POLICY_GPU) {
        ecfg.npu_policy        = TRIPI_POLICY_OFF;
        ecfg.npu_cache_dir     = NULL;
        ecfg.eager_npu         = 0;
        if (ecfg.gpu_head_policy == TRIPI_POLICY_AUTO) ecfg.gpu_head_policy = TRIPI_POLICY_ON;
    }

    rt->eng = tripi_engine_create(&ecfg);
    if (!rt->eng) {
        snprintf(err_buf, err_cap, "failed to initialize engine for model '%s' (%s)",
                 spec->id, spec->model_path);
        return -1;
    }
    rt->tok = tripi_engine_tokenizer(rt->eng);
    tripi_engine_info(rt->eng, &rt->info);
    server_compute_adapter_digest(&ecfg, rt->adapter_digest);
    rt->supports_mkkv = (rt->info.family == TRIPI_FAMILY_GEMMA4 && rt->info.global_kv_ring > 0);

    if (spec->mmproj_path && spec->mmproj_path[0]) {
        char merr[256] = {0};
        rt->mm = tripi_mm_open(spec->mmproj_path, NULL, ecfg.spv_dir,
                               fcfg->use_vpu, fcfg->vpu_dev,
                               ecfg.n_threads > 0 ? ecfg.n_threads : 8,
                               fcfg->vis_gfrac, fcfg->vis_gmode, fcfg->vis_size,
                               merr, sizeof(merr));
        if (!rt->mm) {
            snprintf(err_buf, err_cap, "failed to initialize mmproj %s: %s", spec->mmproj_path, merr);
            tripi_engine_destroy(rt->eng);
            rt->eng = NULL;
            rt->tok = NULL;
            return -1;
        }
        tripi_mm_info(rt->mm, &rt->mm_info);
    }

    if (fcfg->is_legacy_single && fcfg->legacy_detect_heads[0]) {
        char derr[256] = {0};
        const char *dmeta = fcfg->legacy_detect_meta[0] ? fcfg->legacy_detect_meta : NULL;
        rt->det = tripi_detect_open(fcfg->legacy_detect_heads, dmeta, rt->info.H, derr, sizeof(derr));
        if (!rt->det) {
            snprintf(err_buf, err_cap, "failed to load --detect-heads %s: %s",
                     fcfg->legacy_detect_heads, derr[0] ? derr : "unknown error");
            tripi_mm_close(rt->mm);
            rt->mm = NULL;
            tripi_engine_destroy(rt->eng);
            rt->eng = NULL;
            rt->tok = NULL;
            return -1;
        }
        rt->supports_detect = true;
    }

    if (srv->models) {
        const TriPiResolvedConfig *rc = tripi_engine_resolved_config(rt->eng);
        if (rc) {
            char rcfg_json[1024];
            if (tripi_config_format_json(rc, rcfg_json, sizeof(rcfg_json)) > 0u) {
                tripi_server_models_set_slot_resolved_cfg(srv->models, rt->entry_index, rcfg_json);
            }
        }
    }

    if (out_actual_bytes) {
        uint64_t obs = rt->model_file_bytes + (uint64_t)rt->info.kv_bytes;
        *out_actual_bytes = obs > 0u ? obs : spec->resident_bytes;
    }
    return 0;
}

static void server_factory_destroy_aux(const TriPiCatalogModelSpec *spec,
                                       TriPiModelRuntime *rt,
                                       void *user) {
    (void)spec;
    (void)user;
    if (!rt) return;
    if (rt->det) {
        tripi_detect_close(rt->det);
        rt->det = NULL;
    }
    if (rt->mm) {
        tripi_mm_close(rt->mm);
        rt->mm = NULL;
    }
    if (rt->embed_static) {
        tripi_embed_static_destroy(rt->embed_static);
        rt->embed_static = NULL;
    }
}

static void server_factory_destroy_engine(const TriPiCatalogModelSpec *spec,
                                          TriPiModelRuntime *rt,
                                          void *user) {
    (void)spec;
    (void)user;
    if (!rt) return;
    if (rt->eng) {
        tripi_engine_destroy(rt->eng);
        rt->eng = NULL;
        rt->tok = NULL;
    }
}

static void server_factory_customize_sched_cfg(const TriPiCatalogModelSpec *spec,
                                               TriPiSchedulerConfig *io_scfg,
                                               void *user) {
    (void)spec;
    ServerState *srv = (ServerState *)user;
    if (!srv || !io_scfg) return;
    const ServerFactoryCfg *fcfg = &srv->factory_cfg;
    io_scfg->max_total_slots       = fcfg->legacy_scfg.max_total_slots;
    io_scfg->max_prefix_slots      = fcfg->legacy_scfg.max_prefix_slots;
    io_scfg->sse_high_water_bytes  = fcfg->legacy_scfg.sse_high_water_bytes;
    io_scfg->sse_hard_water_bytes  = fcfg->legacy_scfg.sse_hard_water_bytes;
    io_scfg->sse_stall_deadline_ms = fcfg->legacy_scfg.sse_stall_deadline_ms;
    io_scfg->force_batch_path      = fcfg->legacy_scfg.force_batch_path;
}

static void server_factory_get_spec_gate_stats(const TriPiEngine *eng,
                                               TriPiSpecGateStats *out,
                                               void *user) {
    (void)user;
    if (eng && out) {
        tripi_engine_spec_gate_stats(eng, out);
    }
}

static void server_force_cancel_cb(void *ctx) {
    ServerState *srv = (ServerState *)ctx;
    if (srv && srv->models) {
        tripi_server_models_cancel_all_active(srv->models, "shutdown");
    }
}

static void server_cleanup_resources(ServerState *srv, bool router_inited) {
    if (!srv) return;
    if (srv->models) {
        tripi_server_models_cancel_all_active(srv->models, "shutdown");
    }
    tripi_lifecycle_uninstall_signal_handlers(&srv->lifecycle);
    if (router_inited) {
        tripi_ollama_ctx_destroy(&srv->ollama_ctx);
    }
    if (srv->models) {
        tripi_server_models_destroy(srv->models);
        srv->models = NULL;
    }
    /* R3: Drain and join episodic archive worker strictly BEFORE closing borrowed recall/archive! */
    if (srv->episodic) {
        tripi_episodic_archive_destroy(srv->episodic);
        srv->episodic = NULL;
    }
    if (srv->mkkv_router) {
        tripi_mkkv_router_destroy(srv->mkkv_router);
        srv->mkkv_router = NULL;
    }
    tripi_recall_store_close(srv->recall);
    srv->recall = NULL;
    tripi_tool_archive_destroy(srv->archive);
    srv->archive = NULL;
    if (srv->metrics) tripi_metrics_attach_otel(srv->metrics, NULL);
    if (srv->otel)    { tripi_otel_exporter_destroy(srv->otel); srv->otel = NULL; }
    if (srv->metrics) { tripi_metrics_destroy(srv->metrics);    srv->metrics = NULL; }
    if (srv->arbiter) { tripi_recall_arbiter_destroy(srv->arbiter); srv->arbiter = NULL; }
    if (srv->auth_initialized) {
        tripi_auth_destroy(&srv->auth);
        srv->auth_initialized = false;
    }
    tripi_lifecycle_destroy(&srv->lifecycle);
    pthread_mutex_destroy(&srv->stat_mu);
}

static size_t server_split_csv_arg(const char *csv, char out_bufs[][TRIPI_AUTH_CORS_ITEM_MAX_LEN + 1u],
                                   const char **out_ptrs, size_t max_items) {
    if (!csv || !csv[0] || max_items == 0u) return 0u;
    size_t n = 0u;
    const char *p = csv;
    while (*p && n < max_items) {
        while (*p == ' ' || *p == '\t' || *p == ',') p++;
        if (!*p) break;
        const char *start = p;
        while (*p && *p != ',') p++;
        const char *end = p;
        while (end > start && (end[-1] == ' ' || end[-1] == '\t')) end--;
        size_t len = (size_t)(end - start);
        if (len > 0u) {
            if (len > TRIPI_AUTH_CORS_ITEM_MAX_LEN) len = TRIPI_AUTH_CORS_ITEM_MAX_LEN;
            memcpy(out_bufs[n], start, len);
            out_bufs[n][len] = '\0';
            out_ptrs[n] = out_bufs[n];
            n++;
        }
        if (*p == ',') p++;
    }
    return n;
}

static void print_usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s (-m <model.gguf> | --models <catalog.json>) [options]\n"
        "  -m, --model <path>         Legacy single-model GGUF/image path (exclusive with --models)\n"
        "  --models <catalog.json>    Multi-model catalog JSON (exclusive with -m/--model)\n"
        "  --model-role <role>        Optional role for legacy -m (chat|completion|embed_static|vision|image|detect)\n"
        "  --host <ip>                Bind address (default: 127.0.0.1)\n"
        "  --port <n>                 TCP port (default: 8000)\n"
        "  --model-name, --alias <id> Model ID advertised on /v1/models (legacy -m mode)\n"
        "  --jinja                    Accepted for llama-server drop-in compatibility\n"
        "  --api-key <secret>         Optional legacy Bearer / X-API-Key secret (exclusive with --auth-config)\n"
        "  --auth-config <path>       Scoped principal JSON auth/quota config (exclusive with --api-key)\n"
        "  --enable-admin             Enable admin scope endpoints in scoped --auth-config mode\n"
        "  --cors-origin <origin>     Allowed CORS origin (repeatable, up to 32)\n"
        "  --cors-methods <csv>       Allowed CORS HTTP methods (comma-separated)\n"
        "  --cors-headers <csv>       Allowed CORS request headers (comma-separated)\n"
        "  --cors-allow-credentials   Set Access-Control-Allow-Credentials: true\n"
        "  --cors-max-age <sec>       CORS preflight max-age in seconds (0..86400)\n"
        "  --otel-endpoint <url>      Opt-in async OTLP/HTTP JSON trace endpoint\n"
        "  --otel-sample-rate <f>     OTLP trace sample rate [0.0..1.0] (default: 1.0)\n"
        "  --otel-service-name <name> OTLP service.name attribute (default: tripi-server)\n"
        "  --tool-parser <mode>       Output tool parser: auto|qwen35_xml|qwen4_json|qwen4_xml|chatml_json|glimmer_atem|none (default: auto)\n"
        "  --recall-arbiter <mode>    Cost-aware recall arbiter: off|balanced|strict (default: off)\n"
        "  --episodic-archive         Opt-in off-path episodic turn & large tool archive (default: off)\n"
        "  --episodic-state-dir <dir> Optional directory for persisted episodic archive FIFO/epoch metadata\n"
        "  --episodic-pressure-ratio <f> Logical context pressure trigger ratio (0.0..1.0, default: 0.70)\n"
        "  --episodic-tool-chars <n>  Oversized tool output archival threshold in UTF-8 chars (default: 2048)\n"
        "  --mkkv-auto-route          Opt-in automatic resident Gemma-4 MKKV page routing (default: off)\n"
        "  --mkkv-auto-route-shadow   Opt-in shadow evaluation for MKKV auto-routing (exclusive with --mkkv-auto-route)\n"
        "  --max-body-mb <1..4096>    Maximum HTTP request body size in MiB (default: 32)\n"
        "  --shutdown-grace-ms <ms>   Graceful drain wait before forced cancel (0..600000, default: 30000)\n"
        "  --http-keep-alive-ms <ms>  Opt-in HTTP/1.1 keep-alive idle timeout (0=off..300000, default: 0)\n"
        "  --http-max-requests <n>    Max requests per persistent HTTP connection (1..100000, default: 1000)\n"
        "  --model-drain-timeout-ms <ms> Per-model unload/shutdown drain timeout (0..600000, default: 30000)\n"
        "  --server-headroom-mb <mb>  Permanent RAM headroom reserved for server overhead (0..65536, default: 0)\n"
        "  --max-queued <1..256>      Max queued inference requests per model (default: 64)\n"
        "  --max-queued-per-tenant <1..64> Max queued requests per tenant per model (default: 16)\n"
        "  --queue-timeout-ms <ms>    Default queue deadline in ms (0..300000, 0=disabled)\n"
        "  --template <name>          Override chat template (chatml, qwen35, qwen4, gemma4, gemma, llama3, ernie4_5, lfm3, flung, zaya1, harmony, muse-glimmer, pixellm, plain)\n"
        "  --lora <path[:scale]>      Optional runtime LoRA (.safetensors, .gguf, or dir; repeatable)\n"
        "  --lora-scale <f>           Scale multiplier for previous (or default) --lora (default: 1.0)\n"
        "  --detect-heads <path|dir>  EcoSlop-9B detector heads (enables POST /v1/detect)\n"
        "  --detect-meta <path>       Optional EcoSlop-9B meta.json calibration override\n"
        "  --npu-cache <dir>          Optional Zhouyi V3 NPU pack directory\n"
        "  --recall-dir <dir>         Optional Cortex-A520 MongrelDB recall directory\n"
        "  --index-dir <path>         Incrementally index directory on startup (enables recall; default DB <path>/.tripi-recall)\n"
        "  --recall-auto              Auto-inject recall on /v1/chat/completions and /api/chat unless use_recall=false\n"
        "  --recall-min-score <f>     Minimum relevance score for recall injection (default: 2.5 with --recall-auto, 0.0 explicit)\n"
        "  --recall-overwrite         Clear recall directory on startup\n"
        "  --recall-top-k <n>         Default recall top-K (default: 4)\n"
        "  --recall-embed-dim <n>     Enable HNSW dense recall embeddings (e.g. 128)\n"
        "  --recall-embed-gguf <path> Optional local GGUF embedding model for HNSW recall\n"
        "  --max-batch <1..8>         Max continuous batch size B (default: 4 on MoE/Qwen4)\n"
        "  --max-slots <1..16>        Slot pool size across active + prefix cache (default: 16)\n"
        "  --max-prefix-slots <0..8>  Max split-prefix checkpoint slots (default: 8)\n"
        "  --checkpoint-dir <dir>     Optional persistent prefix checkpoint directory (0700/0600)\n"
        "  --sse-high-water <bytes>   Pause slow SSE client above queued bytes (default: 65536)\n"
        "  --sse-hard-water <bytes>   Cancel slow SSE client above queued bytes (default: 262144)\n"
        "  --sse-stall-ms <ms>        Cancel paused SSE client after deadline (default: 5000)\n"
        "  --include-tripi-stats      Include tripi_stats field on responses by default\n"
        "  --force-batch              Route batch-capable text requests via continuous batcher\n"
        "  --threads <n>              A720 worker threads (default: 0 = planner auto)\n"
        "  --tmax <n>                 Max context length (default: 4096)\n"
        "  --pixel-quant <auto|bf16|q8> PixelLM-10M weight mode (default: auto/q8)\n"
        "  --pixel-strict             PixelLM-10M strict PyTorch BF16 parity mode\n"
        "  --kv-type <f16|q8_0>       KV cache dtype (default: planner auto)\n"
        "  --kv-window <n>            Bounded KV ring window\n"
        "  --kv-sinks <n>             Attention sink tokens\n"
        "  --long-context-policy <exact|bounded>  Explicit long-context KV policy\n"
        "  --gpu-head-frac <f>        Mali-G720 GPU LM head fraction\n"
        "  --cpu-only / --no-npu / --no-gpu / --no-spec / --npu-force\n"
        "  --eager-npu / --lazy-npu / --log-plan / --placement-autotune\n"
        "  --mtp / --mtp-k <n>        Explicitly enable MTP (built-in MTP defaults to auto; --no-spec disables)\n"
        "  --pld / --pld-k <n>        Enable L1+L2 PLD speculative decoding (default: off)\n"
        "  --eagle3 <path>            Optional Eagle3 GGUF (for gpt-oss)\n"
        "  --drafter <path>           Optional DSpark/DFlash/DFlash2 drafter dir or GGUF\n"
        "  --solospec <dir>           Optional SoloSpec LoRA adapter directory\n"
        "  --mmproj <path>            Optional multimodal mmproj GGUF (Gemma4/Qwen3VL/SigLIP/MuseGlimmer)\n"
        "  --vpu / --no-vpu           Enable/disable Linlon VPU hardware video decoder\n"
        "  --vpu-dev <path>           Linlon VPU device path (default: /dev/video0)\n"
        "  --vision-size <n>          Default aligned vision resolution (default: projector native)\n"
        "  --vision-gpu-frac <f>      Mali-G720 GPU vision fraction (default: 0.24, 0=CPU)\n"
        "  --vision-gpu-mode <bf16|i8> Mali-G720 vision shader mode (default: bf16)\n"
        "  --anima-quant <q8|q4|bf16> Anima DiT weight quantization (default: q8)\n"
        "  --dit <path>               Optional Anima DiT .safetensors override\n"
        "  --sampler <euler|dpmpp2m>  Default Anima sampler (default: euler)\n"
        "  --steps <n>                Default Anima denoising steps (default: 28)\n"
        "  --cfg <f>                  Default Anima CFG scale (default: 4.5)\n"
        "  --teacache <f>             Default Anima TeaCache threshold (default: 0.0)\n"
        "  --vae-tiling               Enable Anima spatial VAE tiling by default\n"
        "  --stream --cache-gib <f>   Enable Tiered NVMe expert streaming\n",
        prog);
}

int main(int argc, char **argv) {
    {
        uint32_t abi_got = 0, abi_exp = 0;
        if (tripi_v2_check_abi(&abi_got, &abi_exp) != 0) {
            fprintf(stderr, "tripi-server: libtripi_v2 ABI mismatch: runtime=0x%08x expected=0x%08x\n", abi_got, abi_exp);
            return 1;
        }
    }
    signal(SIGPIPE, SIG_IGN);

    TriPiEngineConfig cfg;
    TriPiGenParams gp;
    TriPiSchedulerConfig scfg;
    TriPiAnimaGenConfig acfg;
    TriPiIdeogram4GenConfig i4cfg;
    tripi_engine_config_default(&cfg);
    tripi_gen_params_default(&gp);
    gp.mtp_policy = TRIPI_POLICY_AUTO;
    tripi_scheduler_config_default(&scfg);
    tripi_anima_config_default(&acfg);
    tripi_i4_gen_config_preset(&i4cfg, TRIPI_I4_PRESET_DEFAULT_20);
    const char *image_backend = "auto";
    cfg.eager_npu = 1;
    gp.max_new = 512;

    const char *host        = "127.0.0.1";
    int         port        = 8000;
    const char *model_name  = NULL;
    const char *api_key     = NULL;
    const char *auth_config = NULL;
    bool        enable_admin = false;
    bool        cors_flag_set = false;
    const char *cors_origins[TRIPI_AUTH_CORS_MAX_ORIGINS];
    size_t      n_cors_origins = 0u;
    const char *cors_methods_csv = NULL;
    const char *cors_headers_csv = NULL;
    bool        cors_allow_creds = false;
    uint32_t    cors_max_age = TRIPI_AUTH_CORS_MAX_AGE_DEFAULT;
    const char *otel_endpoint = NULL;
    const char *otel_service_name = NULL;
    double      otel_sample_rate = 1.0;
    bool        otel_sample_rate_set = false;
    TriPiToolParserMode    tool_parser = TRIPI_TOOL_PARSER_AUTO;
    bool                   tool_parser_cli_set = false;
    TriPiRecallArbiterMode recall_arbiter_mode = TRIPI_RECALL_ARBITER_OFF;
    bool                   recall_arbiter_cli_set = false;
    bool                   episodic_cli_on = false;
    const char            *episodic_state_dir = NULL;
    double                 episodic_pressure_ratio = 0.0;
    bool                   episodic_pressure_set = false;
    size_t                 episodic_tool_chars = 0u;
    bool                   episodic_tool_chars_set = false;
    bool                   mkkv_auto_cli_on = false;
    bool                   mkkv_auto_cli_shadow = false;
    const char *tmpl        = NULL;
    const char *recall_dir  = NULL;
    const char *index_dir   = NULL;
    bool        recall_ow   = false;
    bool        recall_auto = false;
    double      recall_min_score = TRIPI_RECALL_DEFAULT_MIN_SCORE;
    bool        recall_min_score_explicit = false;
    int         recall_k    = 4;
    int         recall_edim = 0;
    bool        recall_edim_explicit = false;
    const char *recall_egguf = NULL;
    bool        inc_stats   = false;
    const char *mmproj_path = NULL;
    const char *detect_heads = NULL;
    const char *detect_meta  = NULL;
    char        lora_path_bufs[TRIPI_MAX_LORAS][1024];
    int         use_vpu     = -1;
    const char *vpu_dev     = "/dev/video0";
    int         vis_size    = 0;
    float       vis_gfrac   = 0.24f;
    int         vis_gmode   = 1;
    size_t      max_body          = 32u * 1024u * 1024u;
    uint32_t    shutdown_grace_ms = TRIPI_LIFECYCLE_DEFAULT_GRACE_MS;
    bool        grace_cli_set     = false;
    TriPiHttpServerConfig http_cfg;
    tripi_http_server_config_default(&http_cfg);
    bool        ka_cli_set        = false;
    bool        max_req_cli_set   = false;
    const char *models_catalog_path = NULL;
    TriPiModelRole legacy_role    = TRIPI_MODEL_ROLE_CHAT;
    bool        legacy_role_set   = false;
    uint32_t    model_drain_ms    = TRIPI_MM_DEFAULT_DRAIN_TIMEOUT_MS;
    bool        model_drain_set   = false;
    uint64_t    headroom_mb       = 0u;
    bool        headroom_set      = false;
    bool        max_queued_set    = false;
    bool        max_q_tenant_set  = false;
    bool        q_timeout_set     = false;
    bool        cpu_only_cli      = false;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if ((strcmp(a, "-m") == 0 || strcmp(a, "--model") == 0) && i + 1 < argc) cfg.gguf_path = argv[++i];
        else if (strcmp(a, "--models") == 0) {
            if (i + 1 >= argc || !argv[i + 1][0]) {
                fprintf(stderr, "error: --models requires a path to a catalog JSON file\n");
                return 2;
            }
            models_catalog_path = argv[++i];
        }
        else if (strcmp(a, "--model-role") == 0) {
            if (i + 1 >= argc || tripi_model_role_parse(argv[++i], &legacy_role) != 0) {
                fprintf(stderr, "error: --model-role must be chat|completion|embed_static|embed|rerank|vision|image|detect\n");
                return 2;
            }
            legacy_role_set = true;
        }
        else if (strcmp(a, "--host") == 0 && i + 1 < argc) host = argv[++i];
        else if (strcmp(a, "--port") == 0 && i + 1 < argc) port = atoi(argv[++i]);
        else if ((strcmp(a, "--model-name") == 0 || strcmp(a, "--alias") == 0) && i + 1 < argc) model_name = argv[++i];
        else if (strcmp(a, "--jinja") == 0) { /* built-in Qwen3.5 tool template is always active */ }
        else if (strcmp(a, "--api-key") == 0 && i + 1 < argc) api_key = argv[++i];
        else if (strcmp(a, "--auth-config") == 0 && i + 1 < argc) auth_config = argv[++i];
        else if (strcmp(a, "--enable-admin") == 0) enable_admin = true;
        else if (strcmp(a, "--cors-origin") == 0 && i + 1 < argc) {
            if (n_cors_origins >= TRIPI_AUTH_CORS_MAX_ORIGINS) {
                fprintf(stderr, "error: at most %u --cors-origin flags allowed\n",
                        (unsigned)TRIPI_AUTH_CORS_MAX_ORIGINS);
                return 2;
            }
            cors_origins[n_cors_origins++] = argv[++i];
            cors_flag_set = true;
        }
        else if (strcmp(a, "--cors-methods") == 0 && i + 1 < argc) { cors_methods_csv = argv[++i]; cors_flag_set = true; }
        else if (strcmp(a, "--cors-headers") == 0 && i + 1 < argc) { cors_headers_csv = argv[++i]; cors_flag_set = true; }
        else if (strcmp(a, "--cors-allow-credentials") == 0) { cors_allow_creds = true; cors_flag_set = true; }
        else if (strcmp(a, "--cors-max-age") == 0 && i + 1 < argc) {
            char *ep = NULL;
            unsigned long v = strtoul(argv[++i], &ep, 10);
            if (!ep || *ep != '\0' || v > TRIPI_AUTH_CORS_MAX_AGE_MAX) {
                fprintf(stderr, "error: --cors-max-age must be an integer in [0, %u]\n",
                        (unsigned)TRIPI_AUTH_CORS_MAX_AGE_MAX);
                return 2;
            }
            cors_max_age = (uint32_t)v;
            cors_flag_set = true;
        }
        else if (strcmp(a, "--otel-endpoint") == 0 && i + 1 < argc) otel_endpoint = argv[++i];
        else if (strcmp(a, "--otel-service-name") == 0 && i + 1 < argc) otel_service_name = argv[++i];
        else if (strcmp(a, "--otel-sample-rate") == 0 && i + 1 < argc) {
            char *ep = NULL;
            double sr = strtod(argv[++i], &ep);
            if (!ep || *ep != '\0' || !isfinite(sr) || sr < 0.0 || sr > 1.0) {
                fprintf(stderr, "error: --otel-sample-rate must be a finite float in [0.0, 1.0]\n");
                return 2;
            }
            otel_sample_rate = sr;
            otel_sample_rate_set = true;
        }
        else if (strcmp(a, "--tool-parser") == 0) {
            if (i + 1 >= argc || tripi_tool_parser_mode_parse(argv[++i], &tool_parser) != 0) {
                fprintf(stderr, "error: --tool-parser must be auto|qwen35_xml|qwen4_json|qwen4_xml|chatml_json|glimmer_atem|none\n");
                return 2;
            }
            tool_parser_cli_set = true;
        }
        else if (strcmp(a, "--recall-arbiter") == 0) {
            if (i + 1 >= argc || tripi_recall_arbiter_mode_parse(argv[++i], &recall_arbiter_mode) != 0) {
                fprintf(stderr, "error: --recall-arbiter must be off|balanced|strict\n");
                return 2;
            }
            recall_arbiter_cli_set = true;
        }
        else if (strcmp(a, "--episodic-archive") == 0) {
            episodic_cli_on = true;
        }
        else if (strcmp(a, "--episodic-state-dir") == 0) {
            if (i + 1 >= argc || !argv[i + 1][0]) {
                fprintf(stderr, "error: --episodic-state-dir requires a directory path\n");
                return 2;
            }
            episodic_state_dir = argv[++i];
        }
        else if (strcmp(a, "--episodic-pressure-ratio") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: --episodic-pressure-ratio requires a float in (0.0, 1.0]\n");
                return 2;
            }
            const char *v = argv[++i];
            char *ep = NULL;
            double pr = strtod(v, &ep);
            if (!v[0] || ep == v || *ep != '\0' || !isfinite(pr) || pr <= 0.0 || pr > 1.0) {
                fprintf(stderr, "error: --episodic-pressure-ratio must be a finite float in (0.0, 1.0]\n");
                return 2;
            }
            episodic_pressure_ratio = pr;
            episodic_pressure_set = true;
        }
        else if (strcmp(a, "--episodic-tool-chars") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: --episodic-tool-chars requires a non-negative integer\n");
                return 2;
            }
            const char *v = argv[++i];
            char *ep = NULL;
            errno = 0;
            unsigned long long tc = strtoull(v, &ep, 10);
            if (!v[0] || v[0] == '-' || v[0] == '+' || ep == v || *ep != '\0' ||
                errno == ERANGE || tc > (1024ULL * 1024ULL)) {
                fprintf(stderr, "error: --episodic-tool-chars must be an integer in [0, 1048576]\n");
                return 2;
            }
            episodic_tool_chars = (size_t)tc;
            episodic_tool_chars_set = true;
        }
        else if (strcmp(a, "--mkkv-auto-route") == 0) {
            mkkv_auto_cli_on = true;
        }
        else if (strcmp(a, "--mkkv-auto-route-shadow") == 0) {
            mkkv_auto_cli_shadow = true;
        }
        else if (strcmp(a, "--template") == 0 && i + 1 < argc) tmpl = argv[++i];
        else if (strcmp(a, "--npu-cache") == 0 && i + 1 < argc) cfg.npu_cache_dir = argv[++i];
        else if (strcmp(a, "--spv-dir") == 0 && i + 1 < argc) cfg.spv_dir = argv[++i];
        else if (strcmp(a, "--eagle3") == 0 && i + 1 < argc) { cfg.eagle3_path = argv[++i]; gp.use_eagle3 = true; }
        else if (strcmp(a, "--mtp-gguf") == 0 && i + 1 < argc) cfg.mtp_gguf_path = argv[++i];
        else if (strcmp(a, "--drafter") == 0 && i + 1 < argc) { cfg.drafter_path = argv[++i]; gp.use_drafter = true; gp.drafter_policy = TRIPI_POLICY_ON; }
        else if (strcmp(a, "--drafter-k") == 0 && i + 1 < argc) gp.drafter_k = atoi(argv[++i]);
        else if (strcmp(a, "--drafter-vocab") == 0 && i + 1 < argc) cfg.drafter_head_vocab = atoi(argv[++i]);
        else if (strcmp(a, "--solospec") == 0 && i + 1 < argc) cfg.solospec_dir = argv[++i];
        else if (strcmp(a, "--lora") == 0 && i + 1 < argc) {
            if (cfg.n_loras >= TRIPI_MAX_LORAS) {
                fprintf(stderr, "[tripi-server] at most %d --lora adapters may be stacked\n", TRIPI_MAX_LORAS);
                return 2;
            }
            float lsc = cfg.lora_scale;
            bool has_sc = false;
            if (tripi_lora_parse_cli_arg(argv[++i], lora_path_bufs[cfg.n_loras],
                                         sizeof(lora_path_bufs[0]), &lsc, &has_sc) != 0) {
                fprintf(stderr, "[tripi-server] invalid --lora argument\n");
                return 2;
            }
            cfg.lora_paths[cfg.n_loras]  = lora_path_bufs[cfg.n_loras];
            cfg.lora_scales[cfg.n_loras] = has_sc ? lsc : cfg.lora_scale;
            cfg.n_loras++;
        }
        else if (strcmp(a, "--lora-scale") == 0 && i + 1 < argc) {
            float sc = strtof(argv[++i], NULL);
            if (cfg.n_loras > 0) cfg.lora_scales[cfg.n_loras - 1] = sc;
            else cfg.lora_scale = sc;
        }
        else if (strcmp(a, "--detect-heads") == 0 && i + 1 < argc) detect_heads = argv[++i];
        else if (strcmp(a, "--detect-meta") == 0 && i + 1 < argc) detect_meta = argv[++i];
        else if (strcmp(a, "--mmproj") == 0 && i + 1 < argc) mmproj_path = argv[++i];
        else if (strcmp(a, "--vpu") == 0) use_vpu = 1;
        else if (strcmp(a, "--no-vpu") == 0) use_vpu = 0;
        else if (strcmp(a, "--vpu-dev") == 0 && i + 1 < argc) vpu_dev = argv[++i];
        else if (strcmp(a, "--vision-size") == 0 && i + 1 < argc) vis_size = atoi(argv[++i]);
        else if (strcmp(a, "--vision-gpu-frac") == 0 && i + 1 < argc) vis_gfrac = strtof(argv[++i], NULL);
        else if (strcmp(a, "--vision-gpu-mode") == 0 && i + 1 < argc) {
            const char *vm = argv[++i];
            vis_gmode = (strcmp(vm, "i8") == 0 || strcmp(vm, "int8") == 0) ? 2 : 1;
        }
        else if (strcmp(a, "--tstream") == 0 && i + 1 < argc) { cfg.tstream_path = argv[++i]; cfg.stream_experts = 1; }
        else if (strcmp(a, "--recall-dir") == 0 && i + 1 < argc) recall_dir = argv[++i];
        else if (strcmp(a, "--index-dir") == 0 && i + 1 < argc) index_dir = argv[++i];
        else if (strcmp(a, "--recall-auto") == 0) recall_auto = true;
        else if (strcmp(a, "--recall-min-score") == 0 && i + 1 < argc) {
            recall_min_score = strtod(argv[++i], NULL);
            recall_min_score_explicit = true;
        }
        else if (strcmp(a, "--recall-overwrite") == 0) recall_ow = true;
        else if (strcmp(a, "--recall-top-k") == 0 && i + 1 < argc) recall_k = atoi(argv[++i]);
        else if (strcmp(a, "--recall-embed-dim") == 0 && i + 1 < argc) {
            recall_edim = atoi(argv[++i]);
            recall_edim_explicit = true;
        }
        else if (strcmp(a, "--recall-embed-gguf") == 0 && i + 1 < argc) recall_egguf = argv[++i];
        else if ((strcmp(a, "--max-batch") == 0 || strcmp(a, "-np") == 0) && i + 1 < argc) scfg.max_batch = atoi(argv[++i]);
        else if (strcmp(a, "--max-queued") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "error: --max-queued requires an integer in [1, %d]\n", TRIPI_CATALOG_MAX_QUEUED); return 2; }
            char *ep = NULL; long v = strtol(argv[++i], &ep, 10);
            if (!ep || *ep != '\0' || v < 1 || v > TRIPI_CATALOG_MAX_QUEUED) {
                fprintf(stderr, "error: --max-queued must be an integer in [1, %d]\n", TRIPI_CATALOG_MAX_QUEUED);
                return 2;
            }
            scfg.max_queued = (int)v;
            max_queued_set = true;
        }
        else if (strcmp(a, "--max-queued-per-tenant") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "error: --max-queued-per-tenant requires an integer in [1, %d]\n", TRIPI_CATALOG_MAX_QUEUED_TENANT); return 2; }
            char *ep = NULL; long v = strtol(argv[++i], &ep, 10);
            if (!ep || *ep != '\0' || v < 1 || v > TRIPI_CATALOG_MAX_QUEUED_TENANT) {
                fprintf(stderr, "error: --max-queued-per-tenant must be an integer in [1, %d]\n", TRIPI_CATALOG_MAX_QUEUED_TENANT);
                return 2;
            }
            scfg.max_queued_per_tenant = (int)v;
            max_q_tenant_set = true;
        }
        else if (strcmp(a, "--queue-timeout-ms") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "error: --queue-timeout-ms requires an integer in [0, %d]\n", TRIPI_CATALOG_MAX_QUEUE_TIMEOUT_MS); return 2; }
            char *ep = NULL; long v = strtol(argv[++i], &ep, 10);
            if (!ep || *ep != '\0' || v < 0 || v > TRIPI_CATALOG_MAX_QUEUE_TIMEOUT_MS) {
                fprintf(stderr, "error: --queue-timeout-ms must be an integer in [0, %d]\n", TRIPI_CATALOG_MAX_QUEUE_TIMEOUT_MS);
                return 2;
            }
            scfg.queue_timeout_ms = (int)v;
            q_timeout_set = true;
        }
        else if (strcmp(a, "--model-drain-timeout-ms") == 0) {
            if (i + 1 >= argc || tripi_lifecycle_parse_grace_ms(argv[++i], &model_drain_ms) != 0) {
                fprintf(stderr, "error: --model-drain-timeout-ms must be an integer in [0, %u]\n",
                        (unsigned)TRIPI_LIFECYCLE_MAX_GRACE_MS);
                return 2;
            }
            model_drain_set = true;
        }
        else if (strcmp(a, "--server-headroom-mb") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "error: --server-headroom-mb requires an integer in [0, 65536]\n"); return 2; }
            char *ep = NULL; unsigned long long v = strtoull(argv[++i], &ep, 10);
            if (!ep || *ep != '\0' || v > 65536ULL) {
                fprintf(stderr, "error: --server-headroom-mb must be an integer in [0, 65536]\n");
                return 2;
            }
            headroom_mb = (uint64_t)v;
            headroom_set = true;
        }
        else if (strcmp(a, "--max-slots") == 0 && i + 1 < argc) scfg.max_total_slots = atoi(argv[++i]);
        else if ((strcmp(a, "--max-prefix-slots") == 0 || strcmp(a, "--ctx-checkpoints") == 0) && i + 1 < argc) scfg.max_prefix_slots = atoi(argv[++i]);
        else if (strcmp(a, "--checkpoint-dir") == 0 && i + 1 < argc) scfg.checkpoint_dir = argv[++i];
        else if (strcmp(a, "--sse-high-water") == 0 && i + 1 < argc) scfg.sse_high_water_bytes = (size_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(a, "--sse-hard-water") == 0 && i + 1 < argc) scfg.sse_hard_water_bytes = (size_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(a, "--sse-stall-ms") == 0 && i + 1 < argc) scfg.sse_stall_deadline_ms = atoi(argv[++i]);
        else if (strcmp(a, "--include-tripi-stats") == 0) inc_stats = true;
        else if (strcmp(a, "--force-batch") == 0) scfg.force_batch_path = true;
        else if (strcmp(a, "--threads") == 0 && i + 1 < argc) cfg.n_threads = atoi(argv[++i]);
        else if (strcmp(a, "--tmax") == 0 && i + 1 < argc) cfg.tmax = atoi(argv[++i]);
        else if (strcmp(a, "--pixel-quant") == 0 && i + 1 < argc) {
            const char *pq = argv[++i];
            if (strcmp(pq, "bf16") == 0) cfg.pixel_quant_mode = 1;
            else if (strcmp(pq, "q8") == 0 || strcmp(pq, "q8_0") == 0) cfg.pixel_quant_mode = 2;
            else cfg.pixel_quant_mode = 0;
        }
        else if (strcmp(a, "--pixel-strict") == 0) {
            cfg.pixel_strict_parity = 1;
            cfg.pixel_quant_mode = 1;
        }
        else if (strcmp(a, "--kv-type") == 0 && i + 1 < argc) {
            const char *kt = argv[++i];
            cfg.kv_type = (strcmp(kt, "q8_0") == 0 || strcmp(kt, "q8") == 0 || strcmp(kt, "1") == 0) ? 1 : 0;
        }
        else if (strcmp(a, "--kv-window") == 0 && i + 1 < argc) cfg.kv_window = atoi(argv[++i]);
        else if (strcmp(a, "--kv-sinks") == 0 && i + 1 < argc) cfg.kv_sinks = atoi(argv[++i]);
        else if (strcmp(a, "--gpu-head-frac") == 0 && i + 1 < argc) {
            cfg.gpu_head_frac = strtof(argv[++i], NULL);
            cfg.gpu_head_policy = (cfg.gpu_head_frac > 0.0f) ? TRIPI_POLICY_ON : TRIPI_POLICY_OFF;
        }
        else if (strcmp(a, "--split-e") == 0 && i + 1 < argc) cfg.split_e = atoi(argv[++i]);
        else if (strcmp(a, "--cpu-only") == 0) {
            cfg.npu_policy = TRIPI_POLICY_OFF;
            cfg.gpu_head_policy = TRIPI_POLICY_OFF;
            cfg.gpu_head_frac = 0.0f;
            cfg.npu_cache_dir = NULL;
            cpu_only_cli = true;
        }
        else if (strcmp(a, "--no-npu") == 0) { cfg.npu_policy = TRIPI_POLICY_OFF; cfg.npu_cache_dir = NULL; }
        else if (strcmp(a, "--no-gpu") == 0) { cfg.gpu_head_policy = TRIPI_POLICY_OFF; cfg.gpu_head_frac = 0.0f; }
        else if (strcmp(a, "--no-spec") == 0) {
            gp.use_mtp = gp.use_pld = gp.use_eagle3 = gp.use_drafter = false;
            gp.mtp_policy = gp.pld_policy = gp.eagle3_policy = gp.drafter_policy = TRIPI_POLICY_OFF;
        }
        else if (strcmp(a, "--npu-force") == 0) cfg.npu_policy = TRIPI_POLICY_ON;
        else if (strcmp(a, "--eager-npu") == 0) cfg.eager_npu = 1;
        else if (strcmp(a, "--lazy-npu") == 0) cfg.eager_npu = 0;
        else if (strcmp(a, "--long-context-policy") == 0 && i + 1 < argc) {
            const char *lcp = argv[++i];
            cfg.bounded_kv_policy = (strcmp(lcp, "bounded") == 0) ? TRIPI_POLICY_ON : TRIPI_POLICY_OFF;
        }
        else if (strcmp(a, "--log-plan") == 0) cfg.log_plan = 1;
        else if (strcmp(a, "--placement-autotune") == 0) setenv("TRIPI_PLACEMENT_AUTOTUNE", "1", 1);
        else if (strcmp(a, "--stream") == 0) cfg.stream_experts = 1;
        else if (strcmp(a, "--cache-gib") == 0 && i + 1 < argc) cfg.cache_gib = strtod(argv[++i], NULL);
        else if (strcmp(a, "--io-backend") == 0 && i + 1 < argc) cfg.io_backend = atoi(argv[++i]);
        else if (strcmp(a, "--prefetch-mode") == 0 && i + 1 < argc) cfg.prefetch_mode = atoi(argv[++i]);
        else if (strcmp(a, "--ple-cache-mb") == 0 && i + 1 < argc) cfg.ple_cache_mib = atoi(argv[++i]);
        else if (strcmp(a, "--mtp") == 0) { gp.use_mtp = true; gp.mtp_policy = TRIPI_POLICY_ON; }
        else if (strcmp(a, "--mtp-k") == 0 && i + 1 < argc) gp.mtp_k = atoi(argv[++i]);
        else if (strcmp(a, "--pld") == 0) gp.use_pld = true;
        else if (strcmp(a, "--pld-k") == 0 && i + 1 < argc) gp.pld_k = atoi(argv[++i]);
        else if (strcmp(a, "--draft-vocab") == 0 && i + 1 < argc) gp.draft_vocab = atoi(argv[++i]);
        else if (strcmp(a, "--max-body-mb") == 0) {
            if (i + 1 >= argc || tripi_http_parse_max_body_mb(argv[++i], &max_body) != 0) {
                fprintf(stderr, "error: --max-body-mb must be an integer in [%u, %u]\n",
                        (unsigned)TRIPI_HTTP_MAX_BODY_MB_MIN, (unsigned)TRIPI_HTTP_MAX_BODY_MB_MAX);
                return 2;
            }
        }
        else if (strcmp(a, "--shutdown-grace-ms") == 0) {
            if (i + 1 >= argc || tripi_lifecycle_parse_grace_ms(argv[++i], &shutdown_grace_ms) != 0) {
                fprintf(stderr, "error: --shutdown-grace-ms must be an integer in [0, %u]\n",
                        (unsigned)TRIPI_LIFECYCLE_MAX_GRACE_MS);
                return 2;
            }
            grace_cli_set = true;
        }
        else if (strcmp(a, "--http-keep-alive-ms") == 0) {
            if (i + 1 >= argc || tripi_http_parse_keep_alive_ms(argv[++i], &http_cfg.keep_alive_ms) != 0) {
                fprintf(stderr, "error: --http-keep-alive-ms must be an integer in [0, %u]\n",
                        (unsigned)TRIPI_HTTP_MAX_KEEP_ALIVE_MS);
                return 2;
            }
            ka_cli_set = true;
        }
        else if (strcmp(a, "--http-max-requests") == 0) {
            if (i + 1 >= argc || tripi_http_parse_max_requests(argv[++i], &http_cfg.max_requests_per_conn) != 0) {
                fprintf(stderr, "error: --http-max-requests must be an integer in [%u, %u]\n",
                        (unsigned)TRIPI_HTTP_MIN_MAX_REQUESTS_PER_CONN,
                        (unsigned)TRIPI_HTTP_MAX_REQUESTS_PER_CONN);
                return 2;
            }
            max_req_cli_set = true;
        }
        else if (strcmp(a, "--image-backend") == 0 && i + 1 < argc) {
            image_backend = argv[++i];
            if (strcmp(image_backend, "auto") != 0 &&
                strcmp(image_backend, "anima") != 0 &&
                strcmp(image_backend, "ideogram4") != 0) {
                fprintf(stderr, "error: invalid --image-backend '%s' (expected auto, anima, or ideogram4)\n",
                        image_backend);
                return 2;
            }
        }
        else if (strcmp(a, "--anima-quant") == 0 && i + 1 < argc) {
            const char *aq = argv[++i];
            if (strcmp(aq, "q4") == 0 || strcmp(aq, "q4_t") == 0 || strcmp(aq, "q4t") == 0) acfg.quant = TRIPI_ANIMA_QUANT_Q4;
            else if (strcmp(aq, "bf16") == 0) acfg.quant = TRIPI_ANIMA_QUANT_BF16;
            else acfg.quant = TRIPI_ANIMA_QUANT_Q8;
        }
        else if (strcmp(a, "--dit") == 0 && i + 1 < argc) acfg.dit_path = argv[++i];
        else if (strcmp(a, "--sampler") == 0 && i + 1 < argc) {
            const char *sm = argv[++i];
            if (strcmp(sm, "dpmpp2m") == 0 || strcmp(sm, "dpmpp_2m") == 0) acfg.sampler = TRIPI_ANIMA_SAMPLER_DPMPP2M;
            else acfg.sampler = TRIPI_ANIMA_SAMPLER_EULER;
        }
        else if (strcmp(a, "--steps") == 0 && i + 1 < argc) acfg.steps = atoi(argv[++i]);
        else if (strcmp(a, "--cfg") == 0 && i + 1 < argc) acfg.cfg_scale = strtof(argv[++i], NULL);
        else if (strcmp(a, "--teacache") == 0 && i + 1 < argc) acfg.teacache_thresh = strtof(argv[++i], NULL);
        else if (strcmp(a, "--vae-tiling") == 0) acfg.vae_tiling = true;
        else if (strcmp(a, "-V") == 0 || strcmp(a, "--version") == 0) {
            printf("tripi-server %s (Pure-C11, MongrelDB %s ABI)\n", TRIPI_VERSION, TRIPI_MONGRELDB_VERSION);
            return 0;
        }
        else if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) { print_usage(argv[0]); return 0; }
        else { fprintf(stderr, "error: unknown option %s\n", a); print_usage(argv[0]); return 2; }
    }

    /* Environment fallbacks (CLI > env > default) */
    if (!models_catalog_path && !cfg.gguf_path) {
        const char *env_models = getenv("TRIPI_SERVER_MODELS");
        if (env_models && env_models[0]) models_catalog_path = env_models;
    }
    {
        char flag_err[256] = {0};
        if (tripi_model_catalog_validate_cli_flags(models_catalog_path, cfg.gguf_path,
                                                   flag_err, sizeof(flag_err)) != 0) {
            fprintf(stderr, "error: %s\n", flag_err[0] ? flag_err : "specify exactly one of -m/--model or --models");
            print_usage(argv[0]);
            return 2;
        }
    }
    if (!max_queued_set) {
        const char *e = getenv("TRIPI_SCHED_MAX_QUEUED");
        if (e && e[0]) {
            char *ep = NULL; long v = strtol(e, &ep, 10);
            if (!ep || *ep != '\0' || v < 1 || v > TRIPI_CATALOG_MAX_QUEUED) {
                fprintf(stderr, "error: TRIPI_SCHED_MAX_QUEUED must be an integer in [1, %d]\n", TRIPI_CATALOG_MAX_QUEUED);
                return 2;
            }
            scfg.max_queued = (int)v;
        }
    }
    if (!max_q_tenant_set) {
        const char *e = getenv("TRIPI_SCHED_MAX_QUEUED_PER_TENANT");
        if (e && e[0]) {
            char *ep = NULL; long v = strtol(e, &ep, 10);
            if (!ep || *ep != '\0' || v < 1 || v > TRIPI_CATALOG_MAX_QUEUED_TENANT) {
                fprintf(stderr, "error: TRIPI_SCHED_MAX_QUEUED_PER_TENANT must be an integer in [1, %d]\n", TRIPI_CATALOG_MAX_QUEUED_TENANT);
                return 2;
            }
            scfg.max_queued_per_tenant = (int)v;
        }
    }
    if (!q_timeout_set) {
        const char *e = getenv("TRIPI_SCHED_QUEUE_TIMEOUT_MS");
        if (e && e[0]) {
            char *ep = NULL; long v = strtol(e, &ep, 10);
            if (!ep || *ep != '\0' || v < 0 || v > TRIPI_CATALOG_MAX_QUEUE_TIMEOUT_MS) {
                fprintf(stderr, "error: TRIPI_SCHED_QUEUE_TIMEOUT_MS must be an integer in [0, %d]\n", TRIPI_CATALOG_MAX_QUEUE_TIMEOUT_MS);
                return 2;
            }
            scfg.queue_timeout_ms = (int)v;
        }
    }
    if (!model_drain_set) {
        const char *e = getenv("TRIPI_MODELS_DRAIN_TIMEOUT_MS");
        if (e && e[0]) {
            if (tripi_lifecycle_parse_grace_ms(e, &model_drain_ms) != 0) {
                fprintf(stderr, "error: TRIPI_MODELS_DRAIN_TIMEOUT_MS must be an integer in [0, %u]\n",
                        (unsigned)TRIPI_LIFECYCLE_MAX_GRACE_MS);
                return 2;
            }
        }
    }
    if (!headroom_set) {
        const char *e = getenv("TRIPI_MODELS_HEADROOM_MB");
        if (e && e[0]) {
            char *ep = NULL; unsigned long long v = strtoull(e, &ep, 10);
            if (!ep || *ep != '\0' || v > 65536ULL) {
                fprintf(stderr, "error: TRIPI_MODELS_HEADROOM_MB must be an integer in [0, 65536]\n");
                return 2;
            }
            headroom_mb = (uint64_t)v;
        }
    }
    if (scfg.max_queued_per_tenant > scfg.max_queued) {
        scfg.max_queued_per_tenant = scfg.max_queued;
    }

    if (!grace_cli_set) {
        const char *env_grace = getenv("TRIPI_SERVER_SHUTDOWN_GRACE_MS");
        if (env_grace && env_grace[0]) {
            if (tripi_lifecycle_parse_grace_ms(env_grace, &shutdown_grace_ms) != 0) {
                fprintf(stderr, "error: TRIPI_SERVER_SHUTDOWN_GRACE_MS must be an integer in [0, %u]\n",
                        (unsigned)TRIPI_LIFECYCLE_MAX_GRACE_MS);
                return 2;
            }
        }
    }
    if (!ka_cli_set) {
        const char *env_ka = getenv("TRIPI_HTTP_KEEP_ALIVE_MS");
        if (env_ka && env_ka[0] && tripi_http_parse_keep_alive_ms(env_ka, &http_cfg.keep_alive_ms) != 0) {
            fprintf(stderr, "error: TRIPI_HTTP_KEEP_ALIVE_MS must be an integer in [0, %u]\n",
                    (unsigned)TRIPI_HTTP_MAX_KEEP_ALIVE_MS);
            return 2;
        }
    }
    if (!max_req_cli_set) {
        const char *env_mr = getenv("TRIPI_HTTP_MAX_REQUESTS");
        if (env_mr && env_mr[0] && tripi_http_parse_max_requests(env_mr, &http_cfg.max_requests_per_conn) != 0) {
            fprintf(stderr, "error: TRIPI_HTTP_MAX_REQUESTS must be an integer in [%u, %u]\n",
                    (unsigned)TRIPI_HTTP_MIN_MAX_REQUESTS_PER_CONN,
                    (unsigned)TRIPI_HTTP_MAX_REQUESTS_PER_CONN);
            return 2;
        }
    }
    if (!tool_parser_cli_set) {
        const char *env_tp = getenv("TRIPI_SERVER_TOOL_PARSER");
        if (env_tp && env_tp[0]) {
            if (tripi_tool_parser_mode_parse(env_tp, &tool_parser) != 0) {
                fprintf(stderr, "error: invalid TRIPI_SERVER_TOOL_PARSER='%s'\n", env_tp);
                return 2;
            }
        }
    }
    if (!recall_arbiter_cli_set) {
        const char *env_ra = getenv("TRIPI_RECALL_ARBITER");
        if (env_ra && env_ra[0]) {
            if (tripi_recall_arbiter_mode_parse(env_ra, &recall_arbiter_mode) != 0) {
                fprintf(stderr, "error: invalid TRIPI_RECALL_ARBITER='%s' (expected off|balanced|strict)\n", env_ra);
                return 2;
            }
        }
    }
    if (!otel_endpoint) {
        const char *env_oe = getenv("TRIPI_OTEL_ENDPOINT");
        if (env_oe && env_oe[0]) otel_endpoint = env_oe;
    }
    if (!otel_service_name) {
        const char *env_os = getenv("TRIPI_OTEL_SERVICE_NAME");
        if (env_os && env_os[0]) otel_service_name = env_os;
    }
    if (!otel_sample_rate_set) {
        const char *env_sr = getenv("TRIPI_OTEL_SAMPLE_RATE");
        if (env_sr && env_sr[0]) {
            char *ep = NULL;
            double sr = strtod(env_sr, &ep);
            if (!ep || *ep != '\0' || !isfinite(sr) || sr < 0.0 || sr > 1.0) {
                fprintf(stderr, "error: TRIPI_OTEL_SAMPLE_RATE must be a finite float in [0.0, 1.0]\n");
                return 2;
            }
            otel_sample_rate = sr;
        }
    }
    if (!enable_admin) {
        const char *env_adm = getenv("TRIPI_AUTH_ENABLE_ADMIN");
        if (env_adm && (strcmp(env_adm, "1") == 0 || strcmp(env_adm, "true") == 0)) {
            enable_admin = true;
        }
    }

    /* R3: Resolve episodic archive config (CLI > TRIPI_EPISODIC_* env > default OFF) */
    TriPiEpisodicConfig ep_cfg;
    tripi_episodic_config_default(&ep_cfg);
    tripi_episodic_config_from_env(&ep_cfg);
    if (episodic_cli_on) ep_cfg.enabled = true;
    if (episodic_state_dir) {
        snprintf(ep_cfg.state_dir, sizeof(ep_cfg.state_dir), "%s", episodic_state_dir);
    }
    if (episodic_pressure_set)   ep_cfg.pressure_ratio            = episodic_pressure_ratio;
    if (episodic_tool_chars_set) ep_cfg.tool_output_trigger_chars = episodic_tool_chars;
    {
        char ep_err[256] = {0};
        if (tripi_episodic_config_validate(&ep_cfg, ep_err, sizeof(ep_err)) != 0) {
            fprintf(stderr, "error: invalid episodic archive config: %s\n",
                    ep_err[0] ? ep_err : "validation failed");
            return 2;
        }
    }

    /* R6: Resolve MKKV auto-route mode (CLI > TRIPI_MKKV_AUTO_ROUTE env > default OFF) */
    TriPiMkkvRouteMode mkkv_route_mode = TRIPI_MKKV_ROUTE_MODE_OFF;
    if (tripi_mkkv_route_resolve_mode(mkkv_auto_cli_on, mkkv_auto_cli_shadow,
                                      getenv("TRIPI_MKKV_AUTO_ROUTE"), &mkkv_route_mode) != 0) {
        fprintf(stderr, "error: invalid or conflicting --mkkv-auto-route / --mkkv-auto-route-shadow / TRIPI_MKKV_AUTO_ROUTE\n");
        return 2;
    }

    ServerState srv;
    memset(&srv, 0, sizeof(srv));
    srv.model_drain_timeout_ms    = model_drain_ms;
    srv.episodic_cfg              = ep_cfg;
    srv.mkkv_route_mode           = mkkv_route_mode;
    srv.recall_top_k              = recall_k;
    srv.recall_auto               = recall_auto;
    srv.recall_min_score          = recall_min_score;
    srv.recall_min_score_explicit = recall_min_score_explicit;
    srv.recall_arbiter_mode       = recall_arbiter_mode;
    srv.tool_parser               = tool_parser;
    srv.default_include_stats     = inc_stats;
    srv.max_body_bytes            = max_body;
    srv.start_time                = tripi_mono_sec();
    pthread_mutex_init(&srv.stat_mu, NULL);

    srv.factory_cfg.legacy_eng_cfg = cfg;
    srv.factory_cfg.legacy_gp      = gp;
    srv.factory_cfg.legacy_scfg    = scfg;
    srv.factory_cfg.anima_cfg      = acfg;
    srv.factory_cfg.i4_cfg         = i4cfg;
    snprintf(srv.factory_cfg.image_backend, sizeof(srv.factory_cfg.image_backend), "%s", image_backend);
    if (detect_heads) snprintf(srv.factory_cfg.legacy_detect_heads, sizeof(srv.factory_cfg.legacy_detect_heads), "%s", detect_heads);
    if (detect_meta)  snprintf(srv.factory_cfg.legacy_detect_meta, sizeof(srv.factory_cfg.legacy_detect_meta), "%s", detect_meta);
    for (int li = 0; li < cfg.n_loras && li < TRIPI_MAX_LORAS; li++) {
        snprintf(srv.factory_cfg.legacy_lora_paths[li], sizeof(srv.factory_cfg.legacy_lora_paths[li]),
                 "%s", lora_path_bufs[li]);
        srv.factory_cfg.legacy_eng_cfg.lora_paths[li] = srv.factory_cfg.legacy_lora_paths[li];
    }
    srv.factory_cfg.use_vpu          = use_vpu;
    snprintf(srv.factory_cfg.vpu_dev, sizeof(srv.factory_cfg.vpu_dev), "%s", vpu_dev ? vpu_dev : "/dev/video0");
    srv.factory_cfg.vis_size         = vis_size;
    srv.factory_cfg.vis_gfrac        = vis_gfrac;
    srv.factory_cfg.vis_gmode        = vis_gmode;
    srv.factory_cfg.is_legacy_single = (models_catalog_path == NULL);

    /* H2: Initialize auth/CORS/admin fail-closed BEFORE model load */
    {
        char auth_err[256] = {0};
        if (tripi_auth_init_from_cli_or_env(&srv.auth, auth_config, api_key,
                                            auth_err, sizeof(auth_err)) != 0) {
            fprintf(stderr, "error: auth configuration invalid: %s\n",
                    auth_err[0] ? auth_err : "unknown error");
            server_cleanup_resources(&srv, false);
            return 2;
        }
        srv.auth_initialized = true;
        if (enable_admin) {
            (void)tripi_auth_set_admin_enabled(&srv.auth, true);
        }
        if (cors_flag_set) {
            char method_bufs[TRIPI_AUTH_CORS_MAX_METHODS][TRIPI_AUTH_CORS_ITEM_MAX_LEN + 1u];
            const char *method_ptrs[TRIPI_AUTH_CORS_MAX_METHODS];
            size_t n_methods = server_split_csv_arg(cors_methods_csv, method_bufs, method_ptrs,
                                                    TRIPI_AUTH_CORS_MAX_METHODS);
            char header_bufs[TRIPI_AUTH_CORS_MAX_HEADERS][TRIPI_AUTH_CORS_ITEM_MAX_LEN + 1u];
            const char *header_ptrs[TRIPI_AUTH_CORS_MAX_HEADERS];
            size_t n_headers = server_split_csv_arg(cors_headers_csv, header_bufs, header_ptrs,
                                                    TRIPI_AUTH_CORS_MAX_HEADERS);
            TriPiAuthCorsConfig ccfg;
            memset(&ccfg, 0, sizeof(ccfg));
            ccfg.allowed_origins   = (n_cors_origins > 0u) ? cors_origins : NULL;
            ccfg.n_allowed_origins = n_cors_origins;
            ccfg.allowed_methods   = (n_methods > 0u) ? method_ptrs : NULL;
            ccfg.n_allowed_methods = n_methods;
            ccfg.allowed_headers   = (n_headers > 0u) ? header_ptrs : NULL;
            ccfg.n_allowed_headers = n_headers;
            ccfg.allow_credentials = cors_allow_creds;
            ccfg.max_age_seconds   = cors_max_age;
            if (tripi_auth_set_cors(&srv.auth, &ccfg, auth_err, sizeof(auth_err)) != 0) {
                fprintf(stderr, "error: CORS configuration invalid: %s\n",
                        auth_err[0] ? auth_err : "unknown error");
                server_cleanup_resources(&srv, false);
                return 2;
            }
            srv.cors_configured = true;
        }
        bool eff_recall_auto = srv.recall_auto;
        char recall_diag[384] = {0};
        int rchk = tripi_auth_validate_startup_recall_config(
            &srv.auth, recall_dir != NULL, index_dir != NULL, srv.recall_auto, false,
            &eff_recall_auto, recall_diag, sizeof(recall_diag));
        if (rchk < 0) {
            fprintf(stderr, "error: %s\n",
                    recall_diag[0] ? recall_diag : "incompatible recall configuration in scoped mode");
            server_cleanup_resources(&srv, false);
            return 2;
        }
        if (rchk > 0 && recall_diag[0]) {
            fprintf(stderr, "[tripi-server] warning: %s\n", recall_diag);
        }
        srv.recall_auto = eff_recall_auto;
    }

    /* R1: Initialize cost-aware recall arbiter (default mode=off preserves legacy behavior) */
    {
        TriPiRecallArbiterConfig arb_cfg;
        tripi_recall_arbiter_config_default(&arb_cfg);
        arb_cfg.mode                   = srv.recall_arbiter_mode;
        arb_cfg.explicit_min_score     = srv.recall_min_score;
        arb_cfg.explicit_min_score_set = srv.recall_min_score_explicit;
        srv.arbiter = tripi_recall_arbiter_create(&arb_cfg);
        if (!srv.arbiter) {
            fprintf(stderr, "[tripi-server] failed to initialize recall arbiter\n");
            server_cleanup_resources(&srv, false);
            return 1;
        }
    }

    /* H3: Initialize metrics registry + opt-in async OTLP exporter */
    {
        TriPiMetricsConfig mcfg;
        tripi_metrics_config_default(&mcfg);
        const char *env_rev = getenv("TRIPI_BUILD_REVISION");
        if (env_rev && env_rev[0]) mcfg.build_revision = env_rev;
        srv.metrics = tripi_metrics_create(&mcfg);
        if (!srv.metrics) {
            fprintf(stderr, "[tripi-server] failed to initialize metrics registry\n");
            server_cleanup_resources(&srv, false);
            return 1;
        }
        static const char *const k_known_routes[] = {
            "/health", "/ready", "/metrics", "/metrics/prometheus",
            "/v1/models", "/v1/models/*", "/v1/chat/completions", "/v1/completions",
            "/v1/embeddings", "/embedding",
            "/v1/images/generations", "/v1/detect",
            "/v1/recall/ingest", "/v1/recall/query", "/v1/recall/compress",
            "/v1/recall/range", "/v1/recall/reindex",
            "/v1/mkkv/pages", "/v1/mkkv/pages/*",
            "/v1/memory/session",
            "/v1/admin/drain", "/v1/admin/resume", "/v1/admin/models/*",
            "/api/version", "/api/tags", "/api/ps", "/api/show",
            "/api/generate", "/api/chat", "/api/embed", "/api/embeddings"
        };
        for (size_t ri = 0; ri < sizeof(k_known_routes) / sizeof(k_known_routes[0]); ri++) {
            (void)tripi_metrics_register_route(srv.metrics, k_known_routes[ri]);
        }
        if (otel_endpoint && otel_endpoint[0]) {
            TriPiOtelConfig ocfg;
            tripi_otel_config_default(&ocfg);
            ocfg.enabled        = true;
            ocfg.endpoint       = otel_endpoint;
            ocfg.service_name   = (otel_service_name && otel_service_name[0]) ? otel_service_name : "tripi-server";
            ocfg.build_revision = mcfg.build_revision;
            ocfg.auth_header    = getenv("TRIPI_OTEL_AUTH_HEADER");
            ocfg.sample_rate    = otel_sample_rate;
            srv.otel = tripi_otel_exporter_create(&ocfg);
            if (srv.otel) {
                tripi_metrics_attach_otel(srv.metrics, srv.otel);
            } else {
                fprintf(stderr, "[tripi-server] warning: failed to initialize OTLP exporter for %s\n",
                        otel_endpoint);
            }
        }
    }

    if (tripi_lifecycle_init(&srv.lifecycle, shutdown_grace_ms) != 0 ||
        tripi_lifecycle_install_signal_handlers(&srv.lifecycle) != 0) {
        fprintf(stderr, "[tripi-server] failed to initialize server lifecycle or signal handlers\n");
        server_cleanup_resources(&srv, false);
        return 1;
    }
    if (api_key) snprintf(srv.api_key, sizeof(srv.api_key), "%s", api_key);

    /* S3 + S4 + S5: Build owned TriPiModelCatalog (from --models or synthesized legacy -m)
     * and initialize model-scoped runtime manager (TriPiServerModels). */
    TriPiModelCatalog catalog;
    tripi_model_catalog_init(&catalog);
    char cat_err[256] = {0};
    if (models_catalog_path) {
        if (tripi_model_catalog_parse_file(models_catalog_path, &catalog, cat_err, sizeof(cat_err)) != 0) {
            fprintf(stderr, "error: invalid --models catalog '%s': %s\n",
                    models_catalog_path, cat_err[0] ? cat_err : "parse error");
            server_cleanup_resources(&srv, false);
            return 2;
        }
    } else {
        char abs_model[4096], abs_drafter[4096], abs_lora[4096], abs_stream[4096];
        char abs_ckpt[4096], abs_mmproj[4096], abs_npu[4096], abs_spv[4096];
        const char *c_model = server_canonicalize_cli_path(cfg.gguf_path, abs_model, sizeof(abs_model));

        bool is_i4_dir = tripi_i4_is_model_dir(c_model);
        bool use_i4    = (strcmp(image_backend, "ideogram4") == 0) ||
                         (strcmp(image_backend, "auto") == 0 && is_i4_dir);
        bool use_anima = (strcmp(image_backend, "anima") == 0) ||
                         (strcmp(image_backend, "auto") == 0 && !is_i4_dir && tripi_anima_is_model_dir(c_model));

        TriPiLegacyModelOpts lopts;
        tripi_legacy_model_opts_default(&lopts);
        lopts.model_path    = c_model;
        lopts.template_name = tmpl;
        if (model_name && model_name[0]) {
            lopts.alias = model_name;
        } else if (use_i4) {
            lopts.alias = "ideogram-4";
        } else if (use_anima) {
            lopts.alias = "anima-gem-2.9b";
        }
        if (legacy_role_set) {
            lopts.role = legacy_role;
        } else if (use_i4 || use_anima) {
            lopts.role = TRIPI_MODEL_ROLE_IMAGE;
        } else if (mmproj_path && mmproj_path[0]) {
            lopts.role = TRIPI_MODEL_ROLE_VISION;
        } else {
            lopts.role = TRIPI_MODEL_ROLE_CHAT;
        }
        if (cpu_only_cli) {
            lopts.device_policy = TRIPI_DEV_POLICY_CPU;
        }
        if (cfg.drafter_path)  lopts.drafter_path   = server_canonicalize_cli_path(cfg.drafter_path, abs_drafter, sizeof(abs_drafter));
        if (cfg.n_loras > 0 && cfg.lora_paths[0]) lopts.lora_path = server_canonicalize_cli_path(cfg.lora_paths[0], abs_lora, sizeof(abs_lora));
        if (cfg.tstream_path)  lopts.stream_path    = server_canonicalize_cli_path(cfg.tstream_path, abs_stream, sizeof(abs_stream));
        if (scfg.checkpoint_dir) lopts.checkpoint_dir = server_canonicalize_cli_path(scfg.checkpoint_dir, abs_ckpt, sizeof(abs_ckpt));
        if (mmproj_path)       lopts.mmproj_path    = server_canonicalize_cli_path(mmproj_path, abs_mmproj, sizeof(abs_mmproj));
        if (cfg.npu_cache_dir) lopts.npu_cache_dir  = server_canonicalize_cli_path(cfg.npu_cache_dir, abs_npu, sizeof(abs_npu));
        if (cfg.spv_dir)       lopts.spv_dir        = server_canonicalize_cli_path(cfg.spv_dir, abs_spv, sizeof(abs_spv));
        lopts.n_threads             = cfg.n_threads;
        lopts.tmax                  = cfg.tmax;
        lopts.kv_type               = cfg.kv_type;
        lopts.kv_window             = cfg.kv_window;
        lopts.kv_sinks              = cfg.kv_sinks;
        lopts.gpu_head_frac         = cfg.gpu_head_frac;
        lopts.max_batch             = scfg.max_batch;
        lopts.max_queued            = scfg.max_queued;
        lopts.max_queued_per_tenant = scfg.max_queued_per_tenant;
        lopts.queue_timeout_ms      = scfg.queue_timeout_ms;
        lopts.default_max_tokens    = gp.max_new;
        lopts.default_temperature   = gp.temperature;
        lopts.default_top_k         = gp.top_k;
        lopts.default_top_p         = gp.top_p;
        lopts.default_repeat_penalty = gp.repeat_penalty;
        lopts.npu_policy            = cfg.npu_policy;
        lopts.gpu_head_policy       = cfg.gpu_head_policy;
        lopts.bounded_kv_policy     = cfg.bounded_kv_policy;

        if (tripi_model_catalog_synth_legacy(&lopts, &catalog, cat_err, sizeof(cat_err)) != 0) {
            fprintf(stderr, "error: failed to synthesize legacy model spec: %s\n",
                    cat_err[0] ? cat_err : "invalid model parameters");
            server_cleanup_resources(&srv, false);
            return 2;
        }
    }

    TriPiServerRuntimeFactory factory;
    memset(&factory, 0, sizeof(factory));
    factory.load_backend        = server_factory_load_backend;
    factory.destroy_aux         = server_factory_destroy_aux;
    factory.destroy_engine      = server_factory_destroy_engine;
    factory.customize_sched_cfg = server_factory_customize_sched_cfg;
    factory.get_spec_gate_stats = server_factory_get_spec_gate_stats;
    factory.user                = &srv;

    TriPiServerModelsConfig smcfg;
    tripi_server_models_config_default(&smcfg);
    smcfg.mgr_cfg.server_headroom_bytes     = headroom_mb * 1024ULL * 1024ULL;
    smcfg.mgr_cfg.default_drain_timeout_ms  = model_drain_ms;
    smcfg.mgr_cfg.shutdown_drain_timeout_ms = model_drain_ms;
    smcfg.default_tool_parser               = tool_parser;
    smcfg.legacy_has_detect_heads           = (detect_heads != NULL && detect_heads[0] != '\0');

    srv.models = tripi_server_models_create(&catalog, &factory, &smcfg, cat_err, sizeof(cat_err));
    tripi_model_catalog_free(&catalog);
    if (!srv.models) {
        fprintf(stderr, "[tripi-server] failed to initialize model manager: %s\n",
                cat_err[0] ? cat_err : "unknown error");
        server_cleanup_resources(&srv, false);
        return 1;
    }
    tripi_server_models_register_all_metrics(srv.models, srv.metrics);

    if (tripi_server_models_preload(srv.models, cat_err, sizeof(cat_err)) != TRIPI_MM_OK) {
        fprintf(stderr, "[tripi-server] preload failed: %s\n",
                cat_err[0] ? cat_err : "failed to load preloaded model(s)");
        server_cleanup_resources(&srv, false);
        return 1;
    }

    srv.archive = tripi_tool_archive_create(256u, 32u * 1024u * 1024u, 2400u, 1200u);

    char auto_recall_dir[1100];
    auto_recall_dir[0] = '\0';
    if (index_dir && index_dir[0]) {
        snprintf(srv.recall_index_dir, sizeof(srv.recall_index_dir), "%s", index_dir);
        size_t il = strlen(srv.recall_index_dir);
        while (il > 1u && srv.recall_index_dir[il - 1u] == '/') srv.recall_index_dir[--il] = '\0';
        if (!recall_dir || !recall_dir[0]) {
            snprintf(auto_recall_dir, sizeof(auto_recall_dir), "%s/.tripi-recall", srv.recall_index_dir);
            recall_dir = auto_recall_dir;
        }
        if (!recall_edim_explicit && recall_edim == 0) recall_edim = 128;
    }

    if (recall_dir && recall_dir[0] &&
        (tripi_auth_mode(&srv.auth) != TRIPI_AUTH_MODE_SCOPED || srv.episodic_cfg.enabled)) {
        cpu_set_t saved_mask;
        bool has_saved = (pthread_getaffinity_np(pthread_self(), sizeof(saved_mask), &saved_mask) == 0);
        tripi_pin_recall_a520();
        srv.recall = tripi_recall_store_open_ex(recall_dir, NULL, NULL, recall_ow, recall_edim, recall_egguf);
        if (has_saved) (void)pthread_setaffinity_np(pthread_self(), sizeof(saved_mask), &saved_mask);
        if (srv.recall && srv.recall_index_dir[0] &&
            tripi_auth_mode(&srv.auth) != TRIPI_AUTH_MODE_SCOPED) {
            TriPiModelLease rlease;
            int rhttp = 200;
            (void)server_acquire_optional_recall_lease(&srv, NULL, &rlease, &rhttp, NULL, 0u);
            TriPiModelRuntime *rrt = tripi_server_models_lease_runtime(&rlease);
            TriPiRecallIndexStats ist;
            memset(&ist, 0, sizeof(ist));
            if (tripi_recall_store_index_path(
                    srv.recall, srv.recall_index_dir,
                    rrt ? rrt->tok : NULL,
                    (rrt && rrt->eng) ? tripi_engine_pld(rrt->eng) : NULL,
                    1200, 200, 1024u * 1024u,
                    !recall_ow, true, false, &ist) == 0) {
                fprintf(stderr,
                    "[tripi-server] indexed %s -> %s (indexed=%llu unchanged=%llu deleted=%llu chunks=%llu edim=%d in %.1f ms)\n",
                    srv.recall_index_dir, recall_dir,
                    (unsigned long long)ist.files_indexed,
                    (unsigned long long)ist.files_unchanged,
                    (unsigned long long)ist.files_deleted,
                    (unsigned long long)tripi_recall_store_chunk_count(srv.recall),
                    tripi_recall_store_embed_dim(srv.recall),
                    ist.elapsed_ms);
            } else {
                fprintf(stderr, "[tripi-server] warning: failed to index --index-dir %s\n", srv.recall_index_dir);
            }
            if (rlease.active) (void)tripi_server_models_release_lease(srv.models, &rlease);
        }
        if (!srv.recall) {
            fprintf(stderr, "[tripi-server] warning: failed to open recall store at %s\n", recall_dir);
        }
    }

    /* R3: Initialize off-path episodic archive only when opted in (--episodic-archive / env) */
    if (srv.episodic_cfg.enabled) {
        if (!srv.episodic_cfg.state_dir[0] && recall_dir && recall_dir[0]) {
            snprintf(srv.episodic_cfg.state_dir, sizeof(srv.episodic_cfg.state_dir), "%s", recall_dir);
        }
        TriPiEpisodicBackendOps ep_ops;
        memset(&ep_ops, 0, sizeof(ep_ops));
        ep_ops.recall_store = srv.recall;
        ep_ops.tool_archive = srv.archive;
        char ep_err[256] = {0};
        srv.episodic = tripi_episodic_archive_create(&srv.episodic_cfg, &ep_ops, ep_err, sizeof(ep_err));
        if (!srv.episodic) {
            fprintf(stderr, "[tripi-server] fatal: failed to initialize episodic archive: %s\n",
                    ep_err[0] ? ep_err : "unknown error");
            server_cleanup_resources(&srv, false);
            return 1;
        }
    }

    /* R6: Initialize opt-in MKKV auto-router only when enabled or shadow */
    if (srv.mkkv_route_mode != TRIPI_MKKV_ROUTE_MODE_OFF) {
        TriPiMkkvRouteConfig mrcfg;
        tripi_mkkv_route_config_default(&mrcfg);
        mrcfg.mode = srv.mkkv_route_mode;
        srv.mkkv_router = tripi_mkkv_router_create(&mrcfg);
        if (!srv.mkkv_router) {
            fprintf(stderr, "[tripi-server] fatal: failed to initialize MKKV auto-router\n");
            server_cleanup_resources(&srv, false);
            return 1;
        }
    }

    if (server_init_router(&srv) != 0) {
        fprintf(stderr, "[tripi-server] fatal: HTTP route registration failed (duplicate, shadowed, or table overflow)\n");
        server_cleanup_resources(&srv, false);
        return 1;
    }
    tripi_http_router_set_server_config(&srv.router, &http_cfg);

    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) {
        fprintf(stderr, "[tripi-server] socket() failed: %s\n", strerror(errno));
        server_cleanup_resources(&srv, true);
        return 1;
    }
    int opt = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = INADDR_ANY;
    }
    if (bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(lfd, 64) != 0) {
        fprintf(stderr, "[tripi-server] bind/listen on %s:%d failed: %s\n", host, port, strerror(errno));
        close(lfd);
        server_cleanup_resources(&srv, true);
        return 1;
    }

    TriPiServerHealthSummary hs;
    tripi_server_models_health_summary(srv.models, &hs);
    bool models_ready  = (hs.models_configured > 0u && hs.models_faulted == 0u);
    bool workers_ready = (srv.models != NULL);
    tripi_lifecycle_set_readiness_components(&srv.lifecycle, true, models_ready, workers_ready);
    if (!tripi_lifecycle_shutdown_signaled(&srv.lifecycle)) {
        (void)tripi_lifecycle_mark_ready(&srv.lifecycle);
    }

    double rss = 0, hwm = 0;
    tripi_proc_mem_mib(&rss, &hwm);
    const char *mtp_pol_s = (gp.mtp_policy == TRIPI_POLICY_ON) ? "on"
                          : ((gp.mtp_policy == TRIPI_POLICY_AUTO) ? "auto"
                             : (gp.use_mtp ? "on" : "off"));
    const char *active_tmpl = (tmpl && tmpl[0])
                            ? tmpl
                            : (hs.primary_info.default_template[0] ? hs.primary_info.default_template : hs.primary_info.arch);
    const char *auth_mode_s = (tripi_auth_mode(&srv.auth) == TRIPI_AUTH_MODE_SCOPED) ? "scoped"
                            : ((tripi_auth_mode(&srv.auth) == TRIPI_AUTH_MODE_LEGACY_KEY) ? "api-key" : "none");
    fprintf(stderr,
            "[tripi-server] Pure-C server listening on http://%s:%d (mode=%s models=%zu loaded=%u "
            "primary=%s arch=%s template=%s auth=%s tool_parser=%s recall_arbiter=%s otel=%d "
            "load=%.1fms eff_B=%d npu=%d gpu_head=%d mtp_policy=%s has_mtp=%d pld=%d recall=%d grace_ms=%u",
            host, port,
            hs.is_legacy_single ? "legacy" : "catalog",
            hs.models_configured, (unsigned)hs.models_loaded,
            hs.has_primary ? hs.primary_model_id : "(none)",
            hs.primary_info.arch, active_tmpl,
            auth_mode_s, tripi_tool_parser_mode_name(srv.tool_parser),
            tripi_recall_arbiter_mode_name(srv.recall_arbiter_mode),
            srv.otel ? 1 : 0,
            hs.primary_info.load_s * 1e3,
            hs.primary_effective_batch_cap,
            hs.primary_info.has_npu ? 1 : 0, hs.primary_info.has_gpu_head ? 1 : 0,
            mtp_pol_s, hs.primary_info.has_mtp ? 1 : 0, gp.use_pld ? 1 : 0,
            srv.recall ? 1 : 0, (unsigned)shutdown_grace_ms);
    if (hs.primary_info.has_loopres) {
        fprintf(stderr, " loopres=R%d(L%d..%d->%dL)",
                hs.primary_info.loopres_num_loops, hs.primary_info.loopres_loop_start,
                hs.primary_info.loopres_loop_end, hs.primary_info.loopres_effective_nl);
    }
    fprintf(stderr, " rss=%.1f MiB)\n", rss);

    TriPiLifecycleServeOpts sopts;
    memset(&sopts, 0, sizeof(sopts));
    sopts.worker_pin_fn           = tripi_pin_recall_a520;
    sopts.allow_keep_alive        = (http_cfg.keep_alive_ms > 0u);
    sopts.max_keep_alive_requests = (int)http_cfg.max_requests_per_conn;
    sopts.poll_interval_ms        = 200;
    tripi_lifecycle_serve_loop(&srv.lifecycle, lfd, &srv.router, &sopts);

    fprintf(stderr, "[tripi-server] draining (grace=%u ms) and shutting down cleanly...\n",
            (unsigned)shutdown_grace_ms);
    double t_drain0 = tripi_mono_sec();
    TriPiDrainOutcome dout = tripi_lifecycle_run_shutdown(&srv.lifecycle, &lfd,
                                                          server_force_cancel_cb, &srv);
    if (dout == TRIPI_DRAIN_TIMED_OUT) {
        fprintf(stderr, "[tripi-server] shutdown grace expired; forced cancellation completed and all workers joined\n");
    }
    (void)tripi_server_models_shutdown(srv.models, (int32_t)srv.model_drain_timeout_ms);
    tripi_server_models_set_shutdown_drain_seconds(srv.models, tripi_mono_sec() - t_drain0);
    server_cleanup_resources(&srv, true);
    return 0;
}
