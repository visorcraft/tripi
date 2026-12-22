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
#include "tripi_ideogram4.h"
#include "tripi_detect.h"
#include "tripi_engine_c.h"
#include "tripi_gemma4.h"
#include "tripi_lora.h"
#include "tripi_metrics.h"
#include "tripi_v2.h"
#include "tripi_hash.h"
#include "tripi_json.h"
#include "tripi_mkkv.h"
#include "tripi_mkkv_cache.h"
#include "tripi_mm.h"
#include "tripi_ollama.h"
#include "tripi_pld.h"
#include "tripi_png.h"
#include "tripi_prompt.h"
#include "tripi_recall_arbiter.h"
#include "tripi_recall_plan.h"
#include "tripi_req_opts.h"
#include "tripi_scheduler.h"
#include "tripi_server_http.h"
#include "tripi_server_lifecycle.h"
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

/* ============================================================================
 * Server Shared State
 * ============================================================================ */
typedef struct {
    TriPiEngine       *eng;
    TriPiScheduler    *sched;
    TriPiEngineInfo    info;
    TriPiGenParams     default_gp;
    TriPiRecallStore  *recall;
    TriPiToolArchive  *archive;
    TriPiMmContext    *mm;
    TriPiMmInfo        mm_info;
    TriPiDetector     *det;
    bool                    is_anima;
    bool                    is_ideogram4;
    char                    anima_dir[1024];
    TriPiAnimaGenConfig     anima_default_cfg;
    TriPiIdeogram4GenConfig i4_default_cfg;
    pthread_mutex_t         anima_mu;
    char               model_name[128];
    uint64_t           model_file_bytes;
    char               tmpl_override[64];
    char               api_key[256];
    int                recall_top_k;
    bool               recall_auto;
    double             recall_min_score;
    bool               recall_min_score_explicit;
    char               recall_index_dir[1024];
    bool               default_include_stats;
    size_t             max_body_bytes;
    double             start_time;

    /* H2 Auth/CORS/Quotas, H3 Metrics/OTLP, P1 Prompt/ToolParser, R1 Recall Arbiter */
    TriPiAuth              auth;
    bool                   auth_initialized;
    bool                   cors_configured;
    TriPiMetrics          *metrics;
    TriPiOtelExporter     *otel;
    TriPiRecallArbiter    *arbiter;
    TriPiRecallArbiterMode recall_arbiter_mode;
    TriPiToolParserMode    tool_parser;

    TriPiHttpRouter        router;
    TriPiOllamaContext     ollama_ctx;
    TriPiMkkvCache        *mkkv_cache;
    TriPiServerLifecycle   lifecycle;
    TriPiPromptPrefixCache prefix_cache;

    pthread_mutex_t    stat_mu;
    pthread_mutex_t    mm_mu;
    uint64_t           req_total;
    uint64_t           req_ok;
    uint64_t           req_err;
    uint64_t           prompt_toks_total;
    uint64_t           gen_toks_total;
    uint64_t           recall_ingests;
    uint64_t           recall_auto_injects;
    uint64_t           recall_auto_skips;
    uint64_t           recall_queries;
    uint64_t           recall_compresses;
    double             sum_pp_tps;
    double             sum_dec_tps;
    uint64_t           infer_runs;
    uint64_t           req_seq;

    /* Monotonic sync cursors for mirroring scheduler/spec-gate counters into H3 TriPiMetrics */
    uint64_t           sync_prefix_hits;
    uint64_t           sync_prefix_misses;
    uint64_t           sync_prefix_saves;
    uint64_t           sync_prefix_evictions;
    uint64_t           sync_prefix_evict_blocked;
    uint64_t           sync_ptok_hits;
    uint64_t           sync_ptok_misses;
    uint64_t           sync_disk_hits;
    uint64_t           sync_disk_saves;
    uint64_t           sync_disk_rejects;
    uint64_t           sync_sse_pauses;
    uint64_t           sync_sse_cancels;
    uint64_t           sync_spec_passes;
    uint64_t           sync_spec_committed;
    uint64_t           sync_spec_skipped;
    uint64_t           sync_spec_reprobes;
    uint64_t           sync_spec_off;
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

static void server_fill_prompt_model_ctx(ServerState *srv, TriPiPromptModelCtx *out) {
    const TriPiTokenizer *tok  = srv->eng ? tripi_engine_tokenizer(srv->eng) : NULL;
    const TriPiGguf      *gguf = srv->eng ? tripi_engine_gguf(srv->eng) : NULL;
    tripi_prompt_model_ctx_from_info(
        &srv->info, tok, gguf, NULL,
        srv->model_name,
        srv->tmpl_override[0] ? srv->tmpl_override : NULL,
        srv->tool_parser,
        out);
}

static TriPiMetricsInferOutcome server_infer_outcome_from_stats(bool ok, bool cancelled,
                                                                const TriPiGenStats *st) {
    if (cancelled) return TRIPI_METRICS_INFER_CANCELLED;
    if (!ok)       return TRIPI_METRICS_INFER_ERROR;
    if (st && strcmp(st->finish_reason, "length") == 0) return TRIPI_METRICS_INFER_LENGTH;
    return TRIPI_METRICS_INFER_OK;
}

static void server_record_infer_complete_sync(TriPiMetricsGuard *g,
                                              uint64_t t_enq_ns,
                                              bool ok, bool cancelled,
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
    ir.outcome = server_infer_outcome_from_stats(ok, cancelled, st);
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
                                TriPiGenStats *out_stats) {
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
                (void)sse_src_wait_done(sreq, st_out);
                if (sse_src_was_cancelled(sreq)) {
                    conn->close_reason = TRIPI_HTTP_CLOSE_CANCELLED;
                    sock_err = true;
                    break;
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
        if (sse_src_was_cancelled(sreq) && sse_src_is_done(sreq)) {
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
        (void)sse_src_wait_done(sreq, st_out);
        return -1;
    }
    return 0;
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
    TriPiSchedStats sst;
    memset(&sst, 0, sizeof(sst));
    if (srv->sched) tripi_scheduler_stats(srv->sched, &sst);
    TriPiLifecycleStats lst;
    tripi_lifecycle_get_stats(&srv->lifecycle, &lst);

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 768);
    tripi_jb_puts(&jb, "{\"status\":\"ok\",\"lifecycle_state\":");
    tripi_jb_cstr(&jb, tripi_lifecycle_state_str(lst.state));
    tripi_jb_printf(&jb, ",\"ready\":%s,\"engine\":\"tripi-pure-c\",\"version\":\"" TRIPI_VERSION "\",\"model\":",
                    lst.ready ? "true" : "false");
    tripi_jb_cstr(&jb, srv->model_name);
    tripi_jb_puts(&jb, ",\"arch\":");
    tripi_jb_cstr(&jb, srv->info.arch);
    char cfg_json[1024];
    tripi_config_format_json(srv->eng ? tripi_engine_resolved_config(srv->eng) : NULL,
                             cfg_json, sizeof(cfg_json));
    tripi_jb_printf(&jb,
        ",\"tmax\":%d,\"global_kv_window\":%d,\"global_kv_sinks\":%d,\"global_kv_ring\":%d"
        ",\"effective_context_window\":%d,\"has_fused_topk\":%s,\"supports_assistant_prefill\":true"
        ",\"supports_mongrel_kv_v2\":%s"
        ",\"supports_mongrel_kv_page_cache\":%s"
        ",\"supports_literal_hints\":%s"
        ",\"vocab\":%d,\"has_npu\":%s,\"has_gpu_head\":%s"
        ",\"has_mtp\":%s,\"has_loopres\":%s,\"effective_nl\":%d,\"has_recall\":%s,\"recall_auto\":%s,\"recall_min_score\":%.2f"
        ",\"recall_arbiter\":\"%s\",\"tool_parser\":\"%s\",\"multimodal_ready\":%s,\"vision_gpu_active\":%s"
        ",\"vpu_enabled\":%s,\"image_gen_ready\":%s,\"can_batch\":%s,\"effective_batch_cap\":%d"
        ",\"kv_mib\":%.2f,\"rss_mib\":%.2f,\"uptime_s\":%.1f,\"resolved_config\":%s}",
        srv->info.tmax,
        srv->info.global_kv_window,
        srv->info.global_kv_sinks,
        srv->info.global_kv_ring,
        srv->info.effective_context_window > 0 ? srv->info.effective_context_window : srv->info.tmax,
        srv->info.has_fused_topk ? "true" : "false",
        (srv->info.family == TRIPI_FAMILY_GEMMA4 && srv->info.global_kv_ring > 0) ? "true" : "false",
        (srv->info.family == TRIPI_FAMILY_GEMMA4 && srv->info.global_kv_ring > 0 && srv->mkkv_cache != NULL) ? "true" : "false",
        (srv->info.family == TRIPI_FAMILY_GEMMA4 && srv->info.has_drafter) ? "true" : "false",
        srv->info.vocab,
        srv->info.has_npu ? "true" : "false",
        srv->info.has_gpu_head ? "true" : "false",
        srv->info.has_mtp ? "true" : "false",
        srv->info.has_loopres ? "true" : "false",
        srv->info.has_loopres ? srv->info.loopres_effective_nl : srv->info.nl,
        srv->recall ? "true" : "false",
        (srv->recall && srv->recall_auto) ? "true" : "false",
        srv->recall_min_score_explicit ? srv->recall_min_score : (srv->recall_auto ? TRIPI_RECALL_DEFAULT_MIN_SCORE : 0.0),
        tripi_recall_arbiter_mode_name(srv->recall_arbiter_mode),
        tripi_tool_parser_mode_name(srv->tool_parser),
        srv->mm ? "true" : "false",
        (srv->mm && srv->mm_info.gpu_active) ? "true" : "false",
        (srv->mm && srv->mm_info.vpu_enabled) ? "true" : "false",
        (srv->is_anima || srv->is_ideogram4) ? "true" : "false",
        srv->info.can_batch ? "true" : "false",
        sst.effective_batch_cap,
        (double)srv->info.kv_bytes / (1024.0 * 1024.0),
        rss, tripi_mono_sec() - srv->start_time, cfg_json);
    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void jb_model_object(TriPiJsonBuf *jb, ServerState *srv) {
    tripi_jb_puts(jb, "{\"id\":");
    tripi_jb_cstr(jb, srv->model_name);
    tripi_jb_printf(jb, ",\"object\":\"model\",\"created\":%ld,\"owned_by\":\"tripi\",\"max_model_len\":%d}",
                    (long)time(NULL), srv->info.tmax);
}

static void handle_models(ServerState *srv, TriPiHttpConn *conn) {
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512);
    tripi_jb_puts(&jb, "{\"object\":\"list\",\"data\":[");
    jb_model_object(&jb, srv);
    tripi_jb_puts(&jb, "]}");
    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void server_sync_metrics_gauges(ServerState *srv,
                                       TriPiSchedStats *out_sst,
                                       TriPiLifecycleStats *out_lst,
                                       TriPiSpecGateStats *out_sg,
                                       TriPiRecallArbiterStats *out_arb) {
    double rss = 0.0, hwm = 0.0;
    tripi_proc_mem_mib(&rss, &hwm);

    TriPiSchedStats sst;
    memset(&sst, 0, sizeof(sst));
    if (srv->sched) tripi_scheduler_stats(srv->sched, &sst);

    uint64_t ptok_hits = 0u, ptok_misses = 0u;
    tripi_prompt_prefix_cache_stats(&srv->prefix_cache, &ptok_hits, &ptok_misses);

    uint64_t rchunks = srv->recall ? tripi_recall_store_chunk_count(srv->recall) : 0u;
    int      edim    = srv->recall ? tripi_recall_store_embed_dim(srv->recall) : 0;

    TriPiSpecGateStats sg;
    memset(&sg, 0, sizeof(sg));
    if (srv->eng) tripi_engine_spec_gate_stats(srv->eng, &sg);

    TriPiLifecycleStats lst;
    tripi_lifecycle_get_stats(&srv->lifecycle, &lst);

    TriPiRecallArbiterStats arb;
    tripi_recall_arbiter_snapshot(srv->arbiter, &arb);

    if (srv->metrics) {
        pthread_mutex_lock(&srv->stat_mu);
        uint64_t d_ph  = (sst.prefix_hits > srv->sync_prefix_hits) ? (sst.prefix_hits - srv->sync_prefix_hits) : 0u;
        uint64_t d_pm  = (sst.prefix_misses > srv->sync_prefix_misses) ? (sst.prefix_misses - srv->sync_prefix_misses) : 0u;
        uint64_t d_ps  = (sst.prefix_saves > srv->sync_prefix_saves) ? (sst.prefix_saves - srv->sync_prefix_saves) : 0u;
        uint64_t d_pe  = (sst.prefix_evictions > srv->sync_prefix_evictions) ? (sst.prefix_evictions - srv->sync_prefix_evictions) : 0u;
        uint64_t d_peb = (sst.prefix_evict_blocked > srv->sync_prefix_evict_blocked) ? (sst.prefix_evict_blocked - srv->sync_prefix_evict_blocked) : 0u;
        uint64_t d_pth = (ptok_hits > srv->sync_ptok_hits) ? (ptok_hits - srv->sync_ptok_hits) : 0u;
        uint64_t d_ptm = (ptok_misses > srv->sync_ptok_misses) ? (ptok_misses - srv->sync_ptok_misses) : 0u;
        uint64_t d_dh  = (sst.disk_ckpt_hits > srv->sync_disk_hits) ? (sst.disk_ckpt_hits - srv->sync_disk_hits) : 0u;
        uint64_t d_ds  = (sst.disk_ckpt_saves > srv->sync_disk_saves) ? (sst.disk_ckpt_saves - srv->sync_disk_saves) : 0u;
        uint64_t d_dr  = (sst.disk_ckpt_rejects > srv->sync_disk_rejects) ? (sst.disk_ckpt_rejects - srv->sync_disk_rejects) : 0u;
        uint64_t d_sp  = (sst.sse_pauses > srv->sync_sse_pauses) ? (sst.sse_pauses - srv->sync_sse_pauses) : 0u;
        uint64_t d_sc  = (sst.sse_cancels > srv->sync_sse_cancels) ? (sst.sse_cancels - srv->sync_sse_cancels) : 0u;
        uint64_t d_sgp = (sg.passes > srv->sync_spec_passes) ? (sg.passes - srv->sync_spec_passes) : 0u;
        uint64_t d_sgc = (sg.committed > srv->sync_spec_committed) ? (sg.committed - srv->sync_spec_committed) : 0u;
        uint64_t d_sgs = (sg.skipped_steps > srv->sync_spec_skipped) ? (sg.skipped_steps - srv->sync_spec_skipped) : 0u;
        uint64_t d_sgr = (sg.reprobes > srv->sync_spec_reprobes) ? (sg.reprobes - srv->sync_spec_reprobes) : 0u;
        uint64_t d_sgo = (sg.off_events > srv->sync_spec_off) ? (sg.off_events - srv->sync_spec_off) : 0u;

        srv->sync_prefix_hits          += d_ph;
        srv->sync_prefix_misses        += d_pm;
        srv->sync_prefix_saves         += d_ps;
        srv->sync_prefix_evictions     += d_pe;
        srv->sync_prefix_evict_blocked += d_peb;
        srv->sync_ptok_hits            += d_pth;
        srv->sync_ptok_misses          += d_ptm;
        srv->sync_disk_hits            += d_dh;
        srv->sync_disk_saves           += d_ds;
        srv->sync_disk_rejects         += d_dr;
        srv->sync_sse_pauses           += d_sp;
        srv->sync_sse_cancels          += d_sc;
        srv->sync_spec_passes          += d_sgp;
        srv->sync_spec_committed       += d_sgc;
        srv->sync_spec_skipped         += d_sgs;
        srv->sync_spec_reprobes        += d_sgr;
        srv->sync_spec_off             += d_sgo;
        pthread_mutex_unlock(&srv->stat_mu);

        if (d_ph)  tripi_metrics_inc_prefix_hit(srv->metrics, d_ph);
        if (d_pm)  tripi_metrics_inc_prefix_miss(srv->metrics, d_pm);
        if (d_ps)  tripi_metrics_inc_prefix_save(srv->metrics, d_ps);
        if (d_pe)  tripi_metrics_inc_prefix_eviction(srv->metrics, d_pe);
        if (d_peb) tripi_metrics_inc_prefix_evict_blocked(srv->metrics, d_peb);
        if (d_pth) tripi_metrics_inc_prefix_tok_hit(srv->metrics, d_pth);
        if (d_ptm) tripi_metrics_inc_prefix_tok_miss(srv->metrics, d_ptm);
        if (d_dh)  tripi_metrics_inc_disk_ckpt_hit(srv->metrics, d_dh);
        if (d_ds)  tripi_metrics_inc_disk_ckpt_save(srv->metrics, d_ds);
        if (d_dr)  tripi_metrics_inc_disk_ckpt_reject(srv->metrics, d_dr);
        if (d_sp)  tripi_metrics_inc_stream_stall(srv->metrics, d_sp);
        if (d_sc)  tripi_metrics_inc_stream_cancel(srv->metrics, d_sc);
        if (d_sgp || d_sgc || d_sgs || d_sgr || d_sgo) {
            tripi_metrics_add_spec_stats(srv->metrics, 0u, 0u, d_sgc, d_sgp, d_sgs, d_sgr, d_sgo);
        }

        TriPiMetricsRuntimeGauges g;
        memset(&g, 0, sizeof(g));
        g.load_ms                    = srv->info.load_s * 1e3;
        g.rss_mib                    = rss;
        g.hwm_mib                    = hwm;
        g.kv_used_bytes              = srv->info.kv_bytes;
        g.kv_capacity_bytes          = srv->info.kv_bytes;
        g.effective_batch_cap        = sst.effective_batch_cap;
        g.compat_batch_cap           = sst.compat_batch_cap;
        g.active_requests            = sst.active_requests;
        g.queued_requests            = sst.queued_requests;
        g.max_observed_batch         = sst.max_observed_batch;
        g.spec_k_current             = sst.spec_k_current;
        g.batched_steps              = sst.batched_steps;
        g.batched_tokens             = sst.batched_tokens;
        g.single_to_batch_migrations = sst.single_to_batch_migrations;
        g.mixed_prefill_decode_steps = sst.mixed_prefill_decode_steps;
        g.meminfo_reads              = sst.meminfo_reads;
        g.meminfo_cache_hits         = sst.meminfo_cache_hits;
        g.prefix_entries             = sst.prefix_entries;
        g.prefix_pinned              = sst.prefix_pinned;
        g.disk_ckpt_last_bytes       = sst.disk_ckpt_last_bytes;
        g.recall_chunks              = rchunks;
        g.recall_embed_dim           = edim;
        g.recall_auto                = (srv->recall != NULL && srv->recall_auto);
        g.adaptive_b_enabled         = sst.adaptive_b_enabled;
        g.adaptive_b_class           = sst.adaptive_b_class;
        g.adaptive_b_switches        = sst.adaptive_b_switches;
        for (int i = 0; i < 4; i++) {
            g.adaptive_b_mean_b[i]  = sst.mean_b_class[i];
            g.adaptive_b_samples[i] = sst.samples_class[i];
        }
        g.spec_gate_ratio_x1000 = sg.last_ratio_x1000;
        g.server_state          = (TriPiMetricsServerState)lst.state;
        tripi_metrics_set_runtime_gauges(srv->metrics, &g);
    }

    if (out_sst) *out_sst = sst;
    if (out_lst) *out_lst = lst;
    if (out_sg)  *out_sg  = sg;
    if (out_arb) *out_arb = arb;
}

static void handle_metrics(ServerState *srv, TriPiHttpConn *conn) {
    TriPiLifecycleStats lst;
    TriPiRecallArbiterStats arb;
    server_sync_metrics_gauges(srv, NULL, &lst, NULL, &arb);

    TriPiMetricsSnapshot snap;
    tripi_metrics_snapshot(srv->metrics, &snap);

    char cfg_json[1024];
    tripi_config_format_json(srv->eng ? tripi_engine_resolved_config(srv->eng) : NULL,
                             cfg_json, sizeof(cfg_json));

    size_t req_len = tripi_metrics_format_json(&snap, cfg_json, NULL, 0u);
    char *base_json = (char *)malloc(req_len + 1u);
    if (!base_json) {
        (void)send_http_error(conn, 500, "Internal Server Error", "out of memory formatting metrics");
        return;
    }
    (void)tripi_metrics_format_json(&snap, cfg_json, base_json, req_len + 1u);

    /* Preserve H4 lifecycle fields + additive R1 arbiter summary alongside full H3 JSON /metrics */
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, req_len + 512u);
    if (req_len > 1u && base_json[req_len - 1u] == '}') {
        tripi_jb_raw(&jb, base_json, req_len - 1u);
        tripi_jb_printf(&jb,
            ",\"lifecycle_state\":\"%s\",\"ready\":%s"
            ",\"in_flight_requests\":%d,\"active_connections\":%d,\"shutdown_grace_ms\":%u,\"rejected_draining\":%llu"
            ",\"recall_arbiter_mode\":\"%s\",\"recall_arbiter_decisions\":%llu"
            ",\"recall_arbiter_pre_skips\":%llu,\"recall_arbiter_post_skips\":%llu"
            ",\"recall_arbiter_overlap_skips\":%llu,\"recall_arbiter_false_skips\":%llu"
            ",\"recall_arbiter_tier_counts\":{\"skip\":%llu,\"compact\":%llu,\"medium\":%llu,\"full\":%llu}}",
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
    } else {
        tripi_jb_raw(&jb, base_json, req_len);
    }
    free(base_json);
    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void handle_metrics_prometheus(ServerState *srv, TriPiHttpConn *conn) {
    TriPiRecallArbiterStats arb;
    server_sync_metrics_gauges(srv, NULL, NULL, NULL, &arb);

    TriPiMetricsSnapshot snap;
    tripi_metrics_snapshot(srv->metrics, &snap);

    size_t prom_len = tripi_metrics_format_prometheus(&snap, NULL, 0u);
    size_t arb_len  = tripi_recall_arbiter_format_prometheus(&arb, NULL, 0u);
    char *buf = (char *)malloc(prom_len + arb_len + 2u);
    if (!buf) {
        (void)send_http_error(conn, 500, "Internal Server Error", "out of memory formatting prometheus metrics");
        return;
    }
    (void)tripi_metrics_format_prometheus(&snap, buf, prom_len + 1u);
    (void)tripi_recall_arbiter_format_prometheus(&arb, buf + prom_len, arb_len + 1u);
    (void)tripi_http_conn_send_text(conn, 200, "OK", TRIPI_METRICS_PROMETHEUS_CONTENT_TYPE,
                                    buf, prom_len + arb_len);
    free(buf);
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
    const char *doc_id = tripi_json_get_str(j, "doc_id", "doc");
    int chunk_chars    = (int)tripi_json_get_i64(j, "chunk_chars", 1200);
    int overlap_chars  = (int)tripi_json_get_i64(j, "overlap_chars", 200);

    double t0 = tripi_mono_sec();
    int n_chunks = tripi_recall_store_ingest(
        srv->recall, doc_id, jt->v.str.s, jt->v.str.len,
        tripi_engine_tokenizer(srv->eng),
        tripi_engine_pld(srv->eng),
        chunk_chars, overlap_chars);
    double dt_ms = (tripi_mono_sec() - t0) * 1e3;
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
    const char *tool_name = tripi_json_get_str(j, "tool_name", "tool");
    const char *query     = tripi_json_get_str(j, "query", NULL);
    bool ingest_recall    = tripi_json_get_bool(j, "ingest", true);

    TriPiToolCompressResult res;
    int rc = tripi_tool_archive_compress(
        srv->archive,
        ingest_recall ? srv->recall : NULL,
        tripi_engine_tokenizer(srv->eng),
        tripi_engine_pld(srv->eng),
        tool_name, query, jt->v.str.s, jt->v.str.len, &res);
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
    const char *req_path = j ? tripi_json_get_str(j, "path", NULL) : NULL;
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
    tripi_json_free(j);

    TriPiRecallIndexStats ist;
    memset(&ist, 0, sizeof(ist));
    int rc = tripi_recall_store_index_path(
        srv->recall, path_copy,
        srv->eng ? tripi_engine_tokenizer(srv->eng) : NULL,
        srv->eng ? tripi_engine_pld(srv->eng) : NULL,
        1200, 200, 1024u * 1024u,
        !overwrite, prune, false, &ist);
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
    if (!srv->is_anima && !srv->is_ideogram4) {
        (void)send_http_error(conn, 400, "Bad Request", "loaded model does not support /v1/images/generations");
        return;
    }
    TriPiJson *body = tripi_json_parse(req->body, req->body_len);
    if (!body || body->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(body);
        (void)send_http_error(conn, 400, "Bad Request", "invalid JSON request body");
        return;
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

    TriPiAnimaGenConfig gcfg = srv->anima_default_cfg;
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
        tripi_json_free(body);
        (void)send_http_error_param(conn, 400, "Bad Request", "size", "width and height must be in [16, 2048] and divisible by 16");
        return;
    }

    int64_t jsteps = tripi_json_get_i64(body, "steps", 0);
    if (jsteps <= 0) jsteps = tripi_json_get_i64(body, "num_inference_steps", 0);
    if (jsteps > 0) gcfg.steps = (int)jsteps;
    if (gcfg.steps < 1 || gcfg.steps > 100) {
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

    ServerReqCtx *rctx = server_current_req_ctx(conn);
    if (rctx && rctx->has_principal) {
        TriPiAuthQuotaResult qres;
        uint64_t reserve = (uint64_t)(strlen(prompt) / 4u + 1u);
        if (tripi_auth_quota_acquire_for_route(&srv->auth, TRIPI_AUTH_ROUTE_INFERENCE,
                                               &rctx->principal, reserve,
                                               &rctx->quota_lease, &qres) != TRIPI_AUTH_QUOTA_OK) {
            tripi_json_free(body);
            tripi_metrics_inc_queue_rejection(srv->metrics, TRIPI_METRICS_QREJECT_TENANT_LIMIT);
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

    if (srv->is_ideogram4) {
        TriPiIdeogram4GenConfig i4g = srv->i4_default_cfg;
        i4g.width  = gcfg.width;
        i4g.height = gcfg.height;
        if (jsteps > 0) i4g.num_steps = (int)jsteps;
        if (tripi_json_get(body, "cfg_scale") || tripi_json_get(body, "cfg") ||
            tripi_json_get(body, "guidance_scale")) {
            i4g.guidance_scale = gcfg.cfg_scale;
        }
        if (tripi_json_get(body, "seed")) i4g.seed = gcfg.seed;
        if (tripi_json_get(body, "teacache")) i4g.teacache_thresh = gcfg.teacache_thresh;

        pthread_mutex_lock(&srv->anima_mu);
        rc = tripi_i4_generate_png(srv->anima_dir, prompt, &i4g, &png_buf, &png_len, &i4st, err, sizeof(err));
        pthread_mutex_unlock(&srv->anima_mu);
    } else {
        pthread_mutex_lock(&srv->anima_mu);
        rc = tripi_anima_generate_png(srv->anima_dir, &gcfg, &png_buf, &png_len, &ast, err, sizeof(err));
        pthread_mutex_unlock(&srv->anima_mu);
    }

    tripi_json_free(body);

    if (rctx && tripi_auth_quota_lease_is_active(&rctx->quota_lease)) {
        (void)tripi_auth_quota_reconcile(&rctx->quota_lease, 1u, rc == 0 ? 1u : 0u);
        (void)tripi_auth_quota_release(&rctx->quota_lease);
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
        if (srv->is_ideogram4) {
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

/* ============================================================================
 * Shared R1 Cost-Aware Recall Arbiter Hook (OpenAI + Ollama via P1 tripi_prompt)
 * ============================================================================ */

typedef struct {
    ServerState              *srv;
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
    pin.model_id             = srv->model_name;
    pin.query                = query_text;
    pin.query_len            = query_len;
    pin.visible_window       = c->visible_window;
    pin.visible_window_len   = c->visible_window_len;
    pin.hits                 = (qrc == 0) ? hits : NULL;
    pin.n_hits               = (qrc == 0) ? nh : 0;
    pin.tmax                 = srv->info.tmax;
    pin.effective_ctx        = srv->info.effective_context_window;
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

    if (!srv || !srv->recall || !jmsgs) return;

    ssize_t last_idx = -1;
    const TriPiJson *last_jc = find_last_user_string_content_const(jmsgs, &last_idx);
    if (!last_jc || !last_jc->v.str.s || last_jc->v.str.len == 0u) return;

    TriPiRecallArbiterPreInput pre_in;
    memset(&pre_in, 0, sizeof(pre_in));
    pre_in.model_id             = srv->model_name;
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

static void handle_completions(ServerState *srv, TriPiHttpConn *conn, const HttpReq *req, bool is_chat) {
    if (srv->is_anima || srv->is_ideogram4) {
        (void)send_http_error(conn, 400, "Bad Request", "loaded model is text-to-image; use POST /v1/images/generations");
        return;
    }
    ServerReqCtx *rctx = server_current_req_ctx(conn);
    TriPiMetricsGuard *mguard = rctx ? &rctx->mguard : NULL;
    if (mguard) {
        tripi_metrics_guard_set_adapter(mguard, TRIPI_METRICS_API_OPENAI,
                                        is_chat ? "/v1/chat/completions" : "/v1/completions");
        tripi_metrics_guard_set_model(mguard, srv->model_name);
    }

    TriPiJson *j = tripi_json_parse(req->body, req->body_len);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "invalid JSON request body");
        return;
    }

    const char *req_model = tripi_json_get_str(j, "model", NULL);
    if (req_model && req_model[0] && strcmp(req_model, srv->model_name) != 0) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "model", "requested model does not match served model");
        return;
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

    TriPiGenParams gp = srv->default_gp;
    {
        int64_t ctx_cap = (srv->info.tmax > 0) ? (int64_t)srv->info.tmax : (int64_t)1048576;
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
    const char *tenant_js = "";
    size_t tenant_js_len = 0;
    const TriPiJson *jten = tripi_json_get(j, "tenant_id");
    if (jten && jten->type != TRIPI_JSON_NULL && !json_str_clean(jten, &tenant_js, &tenant_js_len)) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "tenant_id",
                                    "tenant_id must be a string without embedded NUL bytes");
        return;
    }

    /* H2: Resolve authenticated tenant & enforce scoped conflict checks (403/400) */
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

    /* Optional Tier 2 #8 MKKV v1/v2 page payload (inline base64 or resident page handle).
     * Resident cache ref acquisition is intentionally deferred until after prompt preparation
     * and validation so no early error exit can leak a pinned cache reference. */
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
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_page_handle",
                                    "cannot specify both mongrel_kv_v2_b64 and mongrel_kv_page_handle");
        return;
    }
    if (has_jmkkv || has_jhandle) {
        if (srv->info.family != TRIPI_FAMILY_GEMMA4 || srv->info.global_kv_ring <= 0) {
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
        if (!srv->mkkv_cache || !json_str_clean(jhandle, &mkkv_handle_str, &hlen) ||
            !tripi_mkkv_cache_handle_valid(mkkv_handle_str)) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_page_handle",
                                        "invalid mongrel_kv_page_handle");
            return;
        }
    } else if (has_jmkkv) {
        if (jmkkv->type != TRIPI_JSON_STRING || !jmkkv->v.str.s || jmkkv->v.str.len == 0) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_v2_b64",
                                        "mongrel_kv_v2_b64 must be a non-empty base64 string");
            return;
        }
        if (tripi_base64_decode(jmkkv->v.str.s, jmkkv->v.str.len, &mkkv_blob, &mkkv_len) != 0) {
            free(mkkv_blob);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_v2_b64",
                                        "invalid base64 payload in mongrel_kv_v2_b64");
            return;
        }
        TriPiMkkvParsed mp;
        char merr[256] = {0};
        const TriPiGemma4Runner *g4r = tripi_engine_gemma4_runner(srv->eng);
        if (tripi_mkkv_parse(mkkv_blob, mkkv_len, &mp, merr, sizeof(merr)) != 0 ||
            tripi_mkkv_validate_numeric_at_offset(
                &mp, mkkv_pos_offset,
                tripi_gemma4_global_rope_dim(g4r),
                tripi_gemma4_rope_theta_global(g4r),
                merr, sizeof(merr)) != 0) {
            free(mkkv_blob);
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
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request",
                                        has_jhandle ? "mongrel_kv_page_handle" : "mongrel_kv_v2_b64",
                                        "mongrel_kv_v2 cannot be combined with multimodal media");
            return;
        }
        if (!srv->mm) {
            tripi_prompt_req_free_owned(&preq);
            free(mkkv_blob);
            tripi_json_free(j);
            (void)send_http_error(conn, 400, "Bad Request",
                                  "multimodal input received, but loaded model has no --mmproj vision projector");
            return;
        }
        MmPrepExclCtx mctx_mm = { srv->mm, preq.jmsgs, srv->info.H, &mprep, mm_err, sizeof(mm_err) };
        const char *mm_conc_env = getenv("TRIPI_MM_CONCURRENT");
        bool allow_mm_conc = (!srv->info.has_gpu_head) &&
                             (!mm_conc_env || !mm_conc_env[0] || atoi(mm_conc_env) != 0);
        int mrc;
        if (allow_mm_conc) {
            pthread_mutex_lock(&srv->mm_mu);
            mrc = mm_prepare_excl_fn(&mctx_mm);
            pthread_mutex_unlock(&srv->mm_mu);
        } else {
            mrc = tripi_scheduler_run_exclusive(srv->sched, mm_prepare_excl_fn, &mctx_mm);
        }
        if (mrc != 0) {
            tripi_prompt_req_free_owned(&preq);
            tripi_mm_prepared_free(&mprep);
            free(mkkv_blob);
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
    preq.prefix_cache    = &srv->prefix_cache;
    if (!preq.tool_parser_explicit) {
        preq.tool_parser = srv->tool_parser;
    }

    ServerRecallInjectResult rres;
    ServerRecallPromptCtx    rcb_ctx;
    memset(&rres, 0, sizeof(rres));
    memset(&rcb_ctx, 0, sizeof(rcb_ctx));
    if (is_chat && srv->recall && !mprep.has_media && eff_should_recall) {
        server_prepare_recall_for_json_msgs(
            srv, &preq, preq.jmsgs, gp.max_new,
            use_recall_explicit, use_recall_req, recall_auto_trig,
            budget_mode, budget_mode_explicit,
            mguard, &rcb_ctx, &rres);
    } else {
        preq.use_recall_explicit = true;
        preq.use_recall          = false;
    }

    TriPiPromptModelCtx pmctx;
    server_fill_prompt_model_ctx(srv, &pmctx);
    TriPiPromptPrepared prep;
    memset(&prep, 0, sizeof(prep));
    int prc_prep = tripi_prompt_prepare(&pmctx, &preq, &prep, perr, sizeof(perr));
    server_recall_prompt_ctx_free(&rcb_ctx);
    tripi_prompt_req_free_owned(&preq);

    if (prc_prep != 0) {
        tripi_prompt_prepared_free(&prep);
        tripi_mm_prepared_free(&mprep);
        free(mkkv_blob);
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", perr[0] ? perr : "failed to prepare prompt");
        return;
    }

    gp.max_new = prep.clamped_max_new;
    tripi_prompt_apply_to_gen_params(&prep, &gp);

    TriPiReqOptions req_opts;
    tripi_req_opts_init_default(&req_opts);
    if (tripi_prompt_apply_to_req_opts(&prep, &req_opts) != 0) {
        tripi_req_opts_destroy(&req_opts);
        tripi_prompt_prepared_free(&prep);
        tripi_mm_prepared_free(&mprep);
        free(mkkv_blob);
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
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_v2_b64",
                                        "mongrel_kv_v2_b64 cannot be combined with multimodal media");
            return;
        }
        if (has_jhandle) {
            mkkv_ref = tripi_mkkv_cache_get_ref(srv->mkkv_cache, eff_tenant, mkkv_handle_str);
            if (!mkkv_ref) {
                tripi_req_opts_destroy(&req_opts);
                tripi_prompt_prepared_free(&prep);
                free(mkkv_blob);
                tripi_mm_prepared_free(&mprep);
                tripi_json_free(j);
                (void)send_http_error_param(conn, 404, "Not Found", "mongrel_kv_page_handle",
                                            "resident MKKV page handle not found for tenant");
                return;
            }
            if (mkkv_pos_offset > 0) {
                TriPiMkkvParsed rmp;
                char rmerr[256] = {0};
                const TriPiGemma4Runner *g4r = tripi_engine_gemma4_runner(srv->eng);
                if (mkkv_ref->has_local ||
                    tripi_mkkv_parse(mkkv_ref->blob, mkkv_ref->len, &rmp, rmerr, sizeof(rmerr)) != 0 ||
                    tripi_mkkv_validate_numeric_at_offset(
                        &rmp, mkkv_pos_offset,
                        tripi_gemma4_global_rope_dim(g4r),
                        tripi_gemma4_rope_theta_global(g4r),
                        rmerr, sizeof(rmerr)) != 0) {
                    tripi_mkkv_cache_release(srv->mkkv_cache, mkkv_ref);
                    tripi_req_opts_destroy(&req_opts);
                    tripi_prompt_prepared_free(&prep);
                    free(mkkv_blob);
                    tripi_mm_prepared_free(&mprep);
                    tripi_json_free(j);
                    (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_pos_offset",
                                                rmerr[0] ? rmerr : "nonzero mongrel_kv_pos_offset unsupported on scope with local SWA layers");
                    return;
                }
            }
            mkkv_len      = mkkv_ref->len;
            mkkv_n_tokens = mkkv_ref->n_tokens;
        }
        int32_t win_lim = (srv->info.global_kv_window > 0) ? srv->info.global_kv_window : srv->info.global_kv_ring;
        if ((uint64_t)mkkv_pos_offset + (uint64_t)mkkv_n_tokens + (uint64_t)prep.n_prompt > (uint64_t)win_lim ||
            (uint64_t)mkkv_pos_offset + (uint64_t)mkkv_n_tokens + (uint64_t)prep.n_prompt >= (uint64_t)srv->info.global_kv_ring) {
            tripi_mkkv_cache_release(srv->mkkv_cache, mkkv_ref);
            tripi_req_opts_destroy(&req_opts);
            tripi_prompt_prepared_free(&prep);
            free(mkkv_blob);
            tripi_mm_prepared_free(&mprep);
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
            tripi_mkkv_cache_release(srv->mkkv_cache, mkkv_ref);
            tripi_req_opts_destroy(&req_opts);
            tripi_prompt_prepared_free(&prep);
            free(mkkv_blob);
            tripi_mm_prepared_free(&mprep);
            tripi_json_free(j);
            tripi_metrics_inc_queue_rejection(srv->metrics, TRIPI_METRICS_QREJECT_TENANT_LIMIT);
            if (mguard) {
                TriPiMetricsInferResult rej = { .outcome = TRIPI_METRICS_INFER_REJECTED };
                (void)tripi_metrics_guard_on_infer_complete(mguard, &rej);
            }
            send_quota_denied_openai(conn, &qres);
            return;
        }
    }

    const uint8_t *mkkv_src = mkkv_blob ? mkkv_blob : (mkkv_ref ? mkkv_ref->blob : NULL);

    /* Build full split-prefix checkpoint identity via P1 (always recall_digest="" at checkpoint) */
    TriPiSchedSubmit sub;
    memset(&sub, 0, sizeof(sub));
    sub.prompt_ids           = prep.prompt_ids;
    sub.prompt_embeds        = prep.prompt_embeds;
    sub.n_prompt             = prep.n_prompt;
    sub.prefix_len           = has_mkkv ? 0 : prep.prefix_len;
    sub.pin_checkpoint       = has_mkkv ? false : pin_ckpt;
    sub.save_turn_checkpoint = (!has_mkkv && is_chat && !mprep.has_media && prep.prefix_len >= 16);
    sub.stream               = stream;
    sub.gp                   = gp;
    sub.opts                 = &req_opts;
    sub.mkkv_v2_blob         = mkkv_src;
    sub.mkkv_v2_len          = mkkv_len;
    sub.mkkv_pos_offset      = mkkv_pos_offset;
    sub.literal_hint_ids     = prep.literal_hint_ids;
    sub.literal_hint_len     = prep.literal_hint_len;
    if (mkkv_ref) {
        sub.mkkv_v2_ref         = mkkv_ref;
        sub.mkkv_v2_ref_ctx     = srv->mkkv_cache;
        sub.mkkv_v2_ref_release = mkkv_cache_release_cb;
    }
    tripi_prompt_fill_prefix_identity(&prep, &sub.prefix_id);
    if (mprep.has_media) {
        snprintf(sub.prefix_id.media_digest, sizeof(sub.prefix_id.media_digest), "%s", mprep.media_digest);
    }

    uint64_t t_enq_ns = tripi_metrics_now_mono_ns();
    if (mguard) tripi_metrics_guard_on_enqueue_at_ns(mguard, t_enq_ns);

    TriPiSchedReq *sreq = tripi_scheduler_submit(srv->sched, &sub);
    if (!sreq && mkkv_ref) {
        tripi_mkkv_cache_release(srv->mkkv_cache, mkkv_ref);
    }
    tripi_req_opts_destroy(&req_opts);
    free(mkkv_blob);

    if (!sreq) {
        if (rctx && tripi_auth_quota_lease_is_active(&rctx->quota_lease)) {
            (void)tripi_auth_quota_reconcile(&rctx->quota_lease, 0u, 0u);
            (void)tripi_auth_quota_release(&rctx->quota_lease);
        }
        tripi_metrics_inc_queue_rejection(srv->metrics, TRIPI_METRICS_QREJECT_SHUTDOWN);
        if (mguard) {
            TriPiMetricsInferResult rej = { .outcome = TRIPI_METRICS_INFER_REJECTED };
            (void)tripi_metrics_guard_on_infer_complete(mguard, &rej);
        }
        tripi_prompt_prepared_free(&prep);
        tripi_json_free(j);
        tripi_mm_prepared_free(&mprep);
        pthread_mutex_lock(&srv->stat_mu);
        srv->req_err++;
        pthread_mutex_unlock(&srv->stat_mu);
        (void)send_http_error(conn, 503, "Service Unavailable", "scheduler unavailable or shutting down");
        return;
    }

    TriPiGenStats st;
    memset(&st, 0, sizeof(st));

    if (stream) {
        if (mguard) {
            uint64_t t_adm = tripi_metrics_now_mono_ns();
            tripi_metrics_guard_on_admit_at_ns(mguard, t_adm);
            tripi_metrics_guard_on_prefill_start_at_ns(mguard, t_adm);
        }
        int prc = pump_sse_nonblocking(conn, sreq, req_id, srv->model_name, created, is_chat,
                                       include_stats, include_usage, &prep, jresponse_format, seq,
                                       &mprep, &rres, mguard, &st);
        bool was_canc = tripi_sched_req_was_cancelled(sreq);
        int cached_s  = tripi_sched_req_cached_tokens(sreq);
        tripi_sched_req_release(sreq);

        if (rctx && tripi_auth_quota_lease_is_active(&rctx->quota_lease)) {
            (void)tripi_auth_quota_reconcile(&rctx->quota_lease,
                                             st.prompt_tokens > 0 ? (uint64_t)st.prompt_tokens : 0u,
                                             st.generated_tokens > 0 ? (uint64_t)st.generated_tokens : 0u);
            (void)tripi_auth_quota_release(&rctx->quota_lease);
        }
        server_record_infer_complete_sync(mguard, t_enq_ns, prc == 0, was_canc, cached_s, &st);
        if (prc == 0 && st.prefill_s > 0.0) {
            int32_t uncached = (st.prompt_tokens > cached_s) ? (st.prompt_tokens - cached_s) : st.prompt_tokens;
            if (uncached > 0) {
                tripi_recall_arbiter_observe_prefill(srv->arbiter, srv->model_name, uncached, st.prefill_s * 1e3);
            }
        }
        tripi_prompt_prepared_free(&prep);
        tripi_json_free(j);
        tripi_mm_prepared_free(&mprep);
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
    bool prefix_hit = tripi_sched_req_was_prefix_hit(sreq);
    int cached      = tripi_sched_req_cached_tokens(sreq);
    bool mkkv_injected = tripi_sched_req_was_mkkv_injected(sreq);
    int mkkv_toks      = tripi_sched_req_mkkv_tokens(sreq);
    double mkkv_dq_ms  = tripi_sched_req_mkkv_dequant_ms(sreq);
    double mkkv_inj_ms = tripi_sched_req_mkkv_inject_ms(sreq);
    tripi_sched_req_release(sreq);

    if (rctx && tripi_auth_quota_lease_is_active(&rctx->quota_lease)) {
        (void)tripi_auth_quota_reconcile(&rctx->quota_lease,
                                         st.prompt_tokens > 0 ? (uint64_t)st.prompt_tokens : 0u,
                                         st.generated_tokens > 0 ? (uint64_t)st.generated_tokens : 0u);
        (void)tripi_auth_quota_release(&rctx->quota_lease);
    }
    server_record_infer_complete_sync(mguard, t_enq_ns, rc == 0, was_canc || rc == -ECANCELED, cached, &st);

    if (rc != 0) {
        tripi_prompt_prepared_free(&prep);
        tripi_json_free(j);
        tripi_mm_prepared_free(&mprep);
        pthread_mutex_lock(&srv->stat_mu);
        srv->req_err++;
        pthread_mutex_unlock(&srv->stat_mu);
        if (rc == -ECANCELED) {
            (void)send_http_error(conn, 503, "Service Unavailable", "inference request cancelled");
        } else {
            (void)send_http_error(conn, 500, "Internal Server Error", "inference generation failed");
        }
        free(gen_ids);
        return;
    }

    if (st.prefill_s > 0.0) {
        int32_t uncached = (st.prompt_tokens > cached) ? (st.prompt_tokens - cached) : st.prompt_tokens;
        if (uncached > 0) {
            tripi_recall_arbiter_observe_prefill(srv->arbiter, srv->model_name, uncached, st.prefill_s * 1e3);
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

    const TriPiTokenizer *tok = tripi_engine_tokenizer(srv->eng);
    size_t text_len = 0;
    char *text = tripi_tok_decode(tok, gen_ids, n_gen, true, &text_len);
    if (!text) { text = strdup(""); text_len = 0; }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, text_len + 512u);
    tripi_jb_puts(&jb, "{\"id\":");
    tripi_jb_cstr(&jb, req_id);
    tripi_jb_printf(&jb, ",\"object\":\"%s\",\"created\":%ld,\"model\":",
                    is_chat ? "chat.completion" : "text_completion", created);
    tripi_jb_cstr(&jb, srv->model_name);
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
    if (mguard) tripi_metrics_guard_on_wire_chunk(mguard, jb.len);
    (void)send_http_json_ex(conn, 200, "OK", extra_hdr[0] ? extra_hdr : NULL, jb.buf, jb.len);
    tripi_jb_free(&jb);
    free(text);
    tripi_mm_prepared_free(&mprep);
    free(gen_ids);
}

typedef struct {
    ServerState        *srv;
    const char        **texts;
    size_t             *lens;
    int                 n_texts;
    TriPiDetectResult  *results;
    char                err[256];
} DetectExclCtx;

static int detect_exclusive_cb(void *ctx) {
    DetectExclCtx *d = (DetectExclCtx *)ctx;
    const char *prec_tag = d->srv->info.has_npu ? "npu-q4t"
                         : (d->srv->info.has_lora ? "lora-cpu" : "cpu");
    for (int i = 0; i < d->n_texts; i++) {
        if (tripi_detect_score_text(d->srv->eng, d->srv->det,
                                    d->texts[i], d->lens[i],
                                    prec_tag, &d->results[i],
                                    d->err, sizeof(d->err)) != 0) {
            return -1;
        }
    }
    return 0;
}

static void handle_detect(ServerState *srv, TriPiHttpConn *conn, const HttpReq *req) {
    if (!srv->det || !srv->sched) {
        (void)send_http_error(conn, 503, "Service Unavailable",
                              "detector heads not loaded; start tripi-server with --detect-heads <path>");
        return;
    }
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
        tripi_metrics_guard_set_model(mguard, srv->model_name);
    }
    if (rctx && rctx->has_principal) {
        TriPiAuthQuotaResult qres;
        uint64_t reserve = (uint64_t)(total_chars / 4u) + 1u;
        if (tripi_auth_quota_acquire_for_route(&srv->auth, TRIPI_AUTH_ROUTE_INFERENCE,
                                               &rctx->principal, reserve,
                                               &rctx->quota_lease, &qres) != TRIPI_AUTH_QUOTA_OK) {
            tripi_json_free(j);
            tripi_metrics_inc_queue_rejection(srv->metrics, TRIPI_METRICS_QREJECT_TENANT_LIMIT);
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
    dctx.srv     = srv;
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
    int rc = tripi_scheduler_run_exclusive(srv->sched, detect_exclusive_cb, &dctx);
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
    TriPiSchedReq   *sreq;
    TriPiMmPrepared  mprep;
    ServerReqCtx    *rctx;
    uint64_t         t_enq_ns;
    bool             is_stream;
    bool             done_recorded;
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
    snprintf(out->model_name, sizeof(out->model_name), "%s", srv->model_name);
    snprintf(out->arch, sizeof(out->arch), "%s", srv->info.arch);
    const char *active_tmpl = srv->tmpl_override[0]
                            ? srv->tmpl_override
                            : (srv->info.default_template[0] ? srv->info.default_template : srv->info.arch);
    snprintf(out->active_template, sizeof(out->active_template), "%s", active_tmpl);
    snprintf(out->digest, sizeof(out->digest), "%s",
             srv->info.model_fp[0] ? srv->info.model_fp : "000000000000");
    out->size_bytes          = srv->model_file_bytes > 0 ? srv->model_file_bytes : srv->info.kv_bytes;
    out->size_vram           = srv->info.kv_bytes;
    out->tmax                = srv->info.tmax;
    out->H                   = srv->info.H;
    out->nl                  = srv->info.has_loopres ? srv->info.loopres_effective_nl : srv->info.nl;
    out->NH                  = srv->info.NH;
    out->NKV                 = srv->info.NKV;
    out->vocab               = srv->info.vocab;
    out->load_duration_ns    = (int64_t)(srv->info.load_s * 1e9);
    out->has_vision          = (srv->mm != NULL);
    out->has_tools           = (!srv->is_anima && !srv->is_ideogram4 && srv->info.family != TRIPI_FAMILY_PIXELLM);
    out->is_image_gen        = (srv->is_anima || srv->is_ideogram4);
    out->supports_embeddings = false;
    out->default_gp          = srv->default_gp;
}

static int ollama_be_submit(void *user, const TriPiOllamaGenReq *oreq, TriPiOllamaSubmitOut *out,
                            int *err_status, char *err_msg, size_t err_cap) {
    ServerState *srv = (ServerState *)user;
    memset(out, 0, sizeof(*out));
    if (!srv->eng || !srv->sched) {
        if (err_status) *err_status = 503;
        snprintf(err_msg, err_cap, "inference engine unavailable");
        return -1;
    }

    ServerReqCtx *rctx = server_current_req_ctx(NULL);
    TriPiMetricsGuard *mguard = rctx ? &rctx->mguard : NULL;
    if (mguard) {
        tripi_metrics_guard_set_adapter(mguard, TRIPI_METRICS_API_OLLAMA,
                                        oreq->is_chat ? "/api/chat" : "/api/generate");
        tripi_metrics_guard_set_model(mguard, srv->model_name);
    }

    /* H2: Resolve tenant & enforce scoped-mode conflict checks (403/401/400) */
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

    TriPiMmPrepared mprep;
    memset(&mprep, 0, sizeof(mprep));
    char mm_err[256] = {0};

    bool has_media = (!oreq->raw && oreq->jmsgs && tripi_mm_messages_have_media(oreq->jmsgs));
    if (has_media) {
        if (!srv->mm) {
            if (err_status) *err_status = 400;
            snprintf(err_msg, err_cap, "vision input received, but loaded model has no --mmproj projector");
            return -1;
        }
        MmPrepExclCtx mctx = { srv->mm, oreq->jmsgs, srv->info.H, &mprep, mm_err, sizeof(mm_err) };
        if (tripi_scheduler_run_exclusive(srv->sched, mm_prepare_excl_fn, &mctx) != 0) {
            tripi_mm_prepared_free(&mprep);
            if (err_status) *err_status = 400;
            snprintf(err_msg, err_cap, "%s", mm_err[0] ? mm_err : "multimodal preprocessing failed");
            return -1;
        }
    }

    /* P1: Build protocol-neutral TriPiPromptRequest (oreq->jmsgs is already OpenAI-normalized).
     * Note: tripi_prompt treats `!is_chat` as raw_mode, so non-raw /api/generate with normalized
     * messages sets preq.is_chat = true for chat template rendering while gating recall/tools on oreq->is_chat. */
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
    preq.tool_parser              = srv->tool_parser;
    preq.tool_parser_explicit     = (srv->tool_parser != TRIPI_TOOL_PARSER_AUTO);
    preq.enable_thinking          = oreq->enable_thinking;
    preq.enable_thinking_explicit = oreq->enable_thinking_explicit;
    preq.jresponse_format         = oreq->jresponse_format;
    preq.precomputed_mm           = mprep.has_media ? &mprep : NULL;
    preq.custom_stops             = (oreq->n_custom_stops > 0) ? oreq->custom_stops : NULL;
    preq.n_custom_stops           = oreq->n_custom_stops;
    preq.max_new                  = oreq->gp.max_new;
    preq.tenant_id                = eff_tenant;
    preq.conversation_id          = "";
    preq.prefix_cache             = &srv->prefix_cache;

    /* R1: Shared cost-aware recall arbiter for Ollama /api/chat */
    ServerRecallInjectResult orres;
    ServerRecallPromptCtx    rcb_ctx;
    memset(&orres, 0, sizeof(orres));
    memset(&rcb_ctx, 0, sizeof(rcb_ctx));
    if (oreq->is_chat && srv->recall && !mprep.has_media && eff_should_recall) {
        server_prepare_recall_for_json_msgs(
            srv, &preq, oreq->jmsgs, oreq->gp.max_new,
            oreq->use_recall_explicit, oreq->use_recall, recall_auto_trig,
            budget_mode, budget_mode_explicit,
            mguard, &rcb_ctx, &orres);
    } else {
        preq.use_recall_explicit = true;
        preq.use_recall          = false;
    }

    TriPiPromptModelCtx pmctx;
    server_fill_prompt_model_ctx(srv, &pmctx);
    TriPiPromptPrepared prep;
    memset(&prep, 0, sizeof(prep));
    char perr[256] = {0};
    int prc_prep = tripi_prompt_prepare(&pmctx, &preq, &prep, perr, sizeof(perr));
    server_recall_prompt_ctx_free(&rcb_ctx);
    tripi_prompt_req_free_owned(&preq);

    if (prc_prep != 0) {
        tripi_prompt_prepared_free(&prep);
        tripi_mm_prepared_free(&mprep);
        if (err_status) *err_status = 400;
        snprintf(err_msg, err_cap, "%s", perr[0] ? perr : "failed to prepare prompt");
        return -1;
    }

    if (orres.injected && orres.sources_csv[0]) {
        snprintf(out->recall_sources, sizeof(out->recall_sources), "%s", orres.sources_csv);
    }

    TriPiGenParams gp = oreq->gp;
    gp.max_new = prep.clamped_max_new;
    tripi_prompt_apply_to_gen_params(&prep, &gp);

    TriPiReqOptions req_opts;
    tripi_req_opts_init_default(&req_opts);
    if (tripi_prompt_apply_to_req_opts(&prep, &req_opts) != 0) {
        tripi_req_opts_destroy(&req_opts);
        tripi_prompt_prepared_free(&prep);
        tripi_mm_prepared_free(&mprep);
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
            tripi_metrics_inc_queue_rejection(srv->metrics, TRIPI_METRICS_QREJECT_TENANT_LIMIT);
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
    tripi_prompt_fill_prefix_identity(&prep, &sub.prefix_id);
    if (mprep.has_media) {
        snprintf(sub.prefix_id.media_digest, sizeof(sub.prefix_id.media_digest), "%s", mprep.media_digest);
    }

    uint64_t t_enq_ns = tripi_metrics_now_mono_ns();
    if (mguard) tripi_metrics_guard_on_enqueue_at_ns(mguard, t_enq_ns);

    TriPiSchedReq *sreq = tripi_scheduler_submit(srv->sched, &sub);
    tripi_req_opts_destroy(&req_opts);

    if (!sreq) {
        if (rctx && tripi_auth_quota_lease_is_active(&rctx->quota_lease)) {
            (void)tripi_auth_quota_reconcile(&rctx->quota_lease, 0u, 0u);
            (void)tripi_auth_quota_release(&rctx->quota_lease);
        }
        tripi_metrics_inc_queue_rejection(srv->metrics, TRIPI_METRICS_QREJECT_SHUTDOWN);
        if (mguard) {
            TriPiMetricsInferResult rej = { .outcome = TRIPI_METRICS_INFER_REJECTED };
            (void)tripi_metrics_guard_on_infer_complete(mguard, &rej);
        }
        tripi_prompt_prepared_free(&prep);
        tripi_mm_prepared_free(&mprep);
        pthread_mutex_lock(&srv->stat_mu);
        srv->req_err++;
        pthread_mutex_unlock(&srv->stat_mu);
        if (err_status) *err_status = 503;
        snprintf(err_msg, err_cap, "scheduler unavailable or shutting down");
        return -1;
    }

    OllamaReqHandle *h = (OllamaReqHandle *)calloc(1, sizeof(OllamaReqHandle));
    if (!h) {
        tripi_sched_req_cancel(sreq, "oom");
        tripi_sched_req_release(sreq);
        if (rctx && tripi_auth_quota_lease_is_active(&rctx->quota_lease)) {
            (void)tripi_auth_quota_reconcile(&rctx->quota_lease, 0u, 0u);
            (void)tripi_auth_quota_release(&rctx->quota_lease);
        }
        tripi_prompt_prepared_free(&prep);
        tripi_mm_prepared_free(&mprep);
        if (err_status) *err_status = 500;
        snprintf(err_msg, err_cap, "out of memory");
        return -1;
    }
    h->sreq      = sreq;
    h->mprep     = mprep;
    h->rctx      = rctx;
    h->t_enq_ns  = t_enq_ns;
    h->is_stream = oreq->stream;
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

static void ollama_be_cancel(void *user, void *handle, const char *reason) {
    (void)user;
    OllamaReqHandle *h = (OllamaReqHandle *)handle;
    if (h && h->sreq) tripi_sched_req_cancel(h->sreq, reason);
}

static int ollama_be_wait_done(void *user, void *handle, char **out_text, size_t *out_text_len,
                               TriPiGenStats *out_stats) {
    ServerState *srv = (ServerState *)user;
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
    const TriPiTokenizer *tok = tripi_engine_tokenizer(srv->eng);
    size_t tlen = 0;
    char *txt = tripi_tok_decode(tok, gen_ids, n_gen, true, &tlen);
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

    int cached = (h->sreq) ? tripi_sched_req_cached_tokens(h->sreq) : 0;
    if (h->rctx && tripi_auth_quota_lease_is_active(&h->rctx->quota_lease)) {
        (void)tripi_auth_quota_reconcile(
            &h->rctx->quota_lease,
            (st && st->prompt_tokens > 0) ? (uint64_t)st->prompt_tokens : 0u,
            (st && st->generated_tokens > 0) ? (uint64_t)st->generated_tokens : 0u);
        (void)tripi_auth_quota_release(&h->rctx->quota_lease);
    }
    server_record_infer_complete_sync(h->rctx ? &h->rctx->mguard : NULL,
                                      h->t_enq_ns, ok, cancelled, cached, st);
    if (ok && st && st->prefill_s > 0.0) {
        int32_t uncached = (st->prompt_tokens > cached) ? (st->prompt_tokens - cached) : st->prompt_tokens;
        if (uncached > 0) {
            tripi_recall_arbiter_observe_prefill(srv->arbiter, srv->model_name,
                                                 uncached, st->prefill_s * 1e3);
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
    (void)user;
    OllamaReqHandle *h = (OllamaReqHandle *)handle;
    if (!h) return;
    if (!h->done_recorded && h->rctx && tripi_auth_quota_lease_is_active(&h->rctx->quota_lease)) {
        (void)tripi_auth_quota_reconcile(&h->rctx->quota_lease, 0u, 0u);
        (void)tripi_auth_quota_release(&h->rctx->quota_lease);
    }
    if (h->sreq) tripi_sched_req_release(h->sreq);
    tripi_mm_prepared_free(&h->mprep);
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
    if (id[0] && strcmp(id, srv->model_name) == 0) {
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 512);
        jb_model_object(&jb, srv);
        (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
        tripi_jb_free(&jb);
    } else {
        (void)send_http_error(conn, 404, "Not Found", "model not found");
    }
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
static void route_images_generations(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_images_generations((ServerState *)ctx, conn, req);
}
static void route_detect(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_detect((ServerState *)ctx, conn, req);
}
static void handle_mkkv_page_put(ServerState *srv, TriPiHttpConn *conn, const TriPiHttpReq *req) {
    if (!srv->mkkv_cache || srv->info.family != TRIPI_FAMILY_GEMMA4 || srv->info.global_kv_ring <= 0) {
        (void)send_http_error(conn, 400, "Bad Request", "resident MKKV page cache unavailable on this model");
        return;
    }
    TriPiJson *j = tripi_json_parse(req->body, req->body_len);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "invalid JSON body");
        return;
    }
    const char *handle = "";
    size_t handle_len = 0;
    const TriPiJson *jph = tripi_json_get(j, "page_handle");
    if (jph && jph->type != TRIPI_JSON_NULL && !json_str_clean(jph, &handle, &handle_len)) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "page_handle",
                                    "page_handle must be a string without embedded NUL bytes");
        return;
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
    uint8_t *blob = NULL;
    size_t blen = 0;
    if (tripi_base64_decode(jmkkv->v.str.s, jmkkv->v.str.len, &blob, &blen) != 0) {
        free(blob);
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_v2_b64",
                                    "invalid base64 payload");
        return;
    }
    TriPiMkkvParsed mp;
    char merr[256] = {0};
    if (tripi_mkkv_parse(blob, blen, &mp, merr, sizeof(merr)) != 0 ||
        tripi_mkkv_validate_numeric(&mp, merr, sizeof(merr)) != 0) {
        free(blob);
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_v2_b64",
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
    int prc = tripi_mkkv_cache_put(srv->mkkv_cache, eff_tenant, eff_handle, blob, blen, mp.n_tokens, has_local);
    free(blob);
    if (prc == TRIPI_MKKV_CACHE_ERR_CONFLICT) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 409, "Conflict", "page_handle",
                                    "immutable page_handle already bound to different MKKV content");
        return;
    }
    if (prc == TRIPI_MKKV_CACHE_ERR_FULL) {
        tripi_json_free(j);
        (void)send_http_error(conn, 507, "Insufficient Storage", "MKKV page cache full or page exceeds cache cap");
        return;
    }
    if (prc == TRIPI_MKKV_CACHE_ERR_OOM) {
        tripi_json_free(j);
        (void)send_http_error(conn, 500, "Internal Server Error", "out of memory allocating MKKV page cache entry");
        return;
    }
    if (prc != TRIPI_MKKV_CACHE_OK) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "invalid MKKV page cache registration parameters");
        return;
    }
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 320);
    tripi_jb_puts(&jb, "{\"stored\":true,\"page_handle\":");
    tripi_jb_cstr(&jb, eff_handle);
    tripi_jb_puts(&jb, ",\"sha256\":");
    tripi_jb_cstr(&jb, digest);
    tripi_jb_printf(&jb, ",\"bytes\":%zu,\"n_tokens\":%u,\"has_local\":%s}",
                    blen, (unsigned)mp.n_tokens, has_local ? "true" : "false");
    tripi_json_free(j);
    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void handle_mkkv_page_delete(ServerState *srv, TriPiHttpConn *conn, const TriPiHttpReq *req) {
    static const char prefix[] = "/v1/mkkv/pages/";
    const char *handle = req->path + (sizeof(prefix) - 1u);
    if (!srv->mkkv_cache || !tripi_mkkv_cache_handle_valid(handle)) {
        (void)send_http_error_param(conn, 400, "Bad Request", "page_handle",
                                    "invalid mongrel_kv_page_handle");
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
    bool deleted = tripi_mkkv_cache_del(srv->mkkv_cache, eff_tenant, handle);
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 128);
    tripi_jb_printf(&jb, "{\"deleted\":%s,\"page_handle\":", deleted ? "true" : "false");
    tripi_jb_cstr(&jb, handle);
    tripi_jb_putc(&jb, '}');
    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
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
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/v1/images/generations", false, TRIPI_HTTP_ROUTE_INFERENCE,                          route_images_generations,     srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/v1/detect",             false, TRIPI_HTTP_ROUTE_INFERENCE,                          route_detect,                 srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/v1/recall/ingest",      false, TRIPI_HTTP_ROUTE_INFERENCE,                          route_recall_ingest,          srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/v1/recall/query",       false, TRIPI_HTTP_ROUTE_INFERENCE,                          route_recall_query,           srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/v1/recall/compress",    false, TRIPI_HTTP_ROUTE_INFERENCE,                          route_recall_compress,        srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/v1/recall/range",       false, TRIPI_HTTP_ROUTE_INFERENCE,                          route_recall_range,           srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/v1/recall/reindex",     false, TRIPI_HTTP_ROUTE_INFERENCE,                          route_recall_reindex,         srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/v1/mkkv/pages",         false, TRIPI_HTTP_ROUTE_INFERENCE,                          route_mkkv_page_put,          srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "DELETE", "/v1/mkkv/pages/",      true,  TRIPI_HTTP_ROUTE_INFERENCE,                          route_mkkv_page_delete,       srv) != 0) return -1;

    /* Ollama-compatible /api/... endpoints sharing the same port and scheduler */
    TriPiOllamaBackend obe;
    memset(&obe, 0, sizeof(obe));
    obe.get_model_info = ollama_be_get_model_info;
    obe.submit         = ollama_be_submit;
    obe.wake_fd        = ollama_be_wake_fd;
    obe.drain_chunks   = ollama_be_drain_chunks;
    obe.is_done        = ollama_be_is_done;
    obe.was_cancelled  = ollama_be_was_cancelled;
    obe.cancel         = ollama_be_cancel;
    obe.wait_done      = ollama_be_wait_done;
    obe.release        = ollama_be_release;
    obe.record_result  = NULL; /* on_infer_done handles single-observation metrics + legacy stats */
    obe.embed          = NULL;
    obe.on_wire_chunk  = ollama_be_on_wire_chunk;
    obe.on_infer_done  = ollama_be_on_infer_done;
    tripi_ollama_ctx_init(&srv->ollama_ctx, &srv->router.tp, &obe, srv);
    if (tripi_ollama_register_routes(&srv->router, &srv->ollama_ctx) != 0) {
        tripi_ollama_ctx_destroy(&srv->ollama_ctx);
        return -1;
    }
    return 0;
}

static void server_force_cancel_cb(void *ctx) {
    ServerState *srv = (ServerState *)ctx;
    if (srv && srv->sched) {
        tripi_scheduler_stop(srv->sched);
    }
}

static void server_cleanup_resources(ServerState *srv, bool router_inited) {
    if (!srv) return;
    if (srv->sched) tripi_scheduler_stop(srv->sched);
    tripi_lifecycle_uninstall_signal_handlers(&srv->lifecycle);
    if (router_inited) {
        tripi_ollama_ctx_destroy(&srv->ollama_ctx);
    }
    tripi_detect_close(srv->det);
    tripi_mm_close(srv->mm);
    tripi_recall_store_close(srv->recall);
    tripi_tool_archive_destroy(srv->archive);
    tripi_mkkv_cache_destroy(srv->mkkv_cache);
    srv->mkkv_cache = NULL;
    if (srv->sched) { tripi_scheduler_destroy(srv->sched); srv->sched = NULL; }
    if (srv->eng)   { tripi_engine_destroy(srv->eng);      srv->eng   = NULL; }
    tripi_prompt_prefix_cache_destroy(&srv->prefix_cache);
    if (srv->metrics) tripi_metrics_attach_otel(srv->metrics, NULL);
    if (srv->otel)    { tripi_otel_exporter_destroy(srv->otel); srv->otel = NULL; }
    if (srv->metrics) { tripi_metrics_destroy(srv->metrics);    srv->metrics = NULL; }
    if (srv->arbiter) { tripi_recall_arbiter_destroy(srv->arbiter); srv->arbiter = NULL; }
    if (srv->auth_initialized) {
        tripi_auth_destroy(&srv->auth);
        srv->auth_initialized = false;
    }
    tripi_lifecycle_destroy(&srv->lifecycle);
    pthread_mutex_destroy(&srv->anima_mu);
    pthread_mutex_destroy(&srv->mm_mu);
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
        "Usage: %s -m <model.gguf> [options]\n"
        "  -m, --model <path>         GGUF model path\n"
        "  --host <ip>                Bind address (default: 127.0.0.1)\n"
        "  --port <n>                 TCP port (default: 8000)\n"
        "  --model-name, --alias <id> Model ID advertised on /v1/models\n"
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
        "  --max-body-mb <1..4096>    Maximum HTTP request body size in MiB (default: 32)\n"
        "  --shutdown-grace-ms <ms>   Graceful drain wait before forced cancel (0..600000, default: 30000)\n"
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

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if ((strcmp(a, "-m") == 0 || strcmp(a, "--model") == 0) && i + 1 < argc) cfg.gguf_path = argv[++i];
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

    if (!cfg.gguf_path) {
        fprintf(stderr, "error: -m/--model is required\n");
        print_usage(argv[0]);
        return 2;
    }

    /* Environment fallbacks (CLI > env > default) */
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

    ServerState srv;
    memset(&srv, 0, sizeof(srv));
    srv.default_gp                = gp;
    srv.recall_top_k              = recall_k;
    srv.recall_auto               = recall_auto;
    srv.recall_min_score          = recall_min_score;
    srv.recall_min_score_explicit = recall_min_score_explicit;
    srv.recall_arbiter_mode       = recall_arbiter_mode;
    srv.tool_parser               = tool_parser;
    srv.default_include_stats     = inc_stats;
    srv.max_body_bytes            = max_body;
    srv.start_time                = tripi_mono_sec();
    srv.mkkv_cache                = tripi_mkkv_cache_create(TRIPI_MKKV_CACHE_DEFAULT_MAX_BYTES,
                                                            TRIPI_MKKV_CACHE_DEFAULT_MAX_ENTRIES);
    pthread_mutex_init(&srv.stat_mu, NULL);
    pthread_mutex_init(&srv.mm_mu, NULL);
    pthread_mutex_init(&srv.anima_mu, NULL);
    tripi_prompt_prefix_cache_init(&srv.prefix_cache);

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
            "/v1/images/generations", "/v1/detect",
            "/v1/recall/ingest", "/v1/recall/query", "/v1/recall/compress",
            "/v1/recall/range", "/v1/recall/reindex",
            "/v1/mkkv/pages", "/v1/mkkv/pages/*",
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
    if (tmpl)    snprintf(srv.tmpl_override, sizeof(srv.tmpl_override), "%s", tmpl);

    bool is_i4_dir = tripi_i4_is_model_dir(cfg.gguf_path);
    bool use_i4    = (strcmp(image_backend, "ideogram4") == 0) ||
                     (strcmp(image_backend, "auto") == 0 && is_i4_dir);
    bool use_anima = (strcmp(image_backend, "anima") == 0) ||
                     (strcmp(image_backend, "auto") == 0 && !is_i4_dir && tripi_anima_is_model_dir(cfg.gguf_path));

    if (use_i4) {
        srv.is_ideogram4 = true;
        snprintf(srv.anima_dir, sizeof(srv.anima_dir), "%s", cfg.gguf_path);
        i4cfg.n_threads = cfg.n_threads;
        srv.i4_default_cfg = i4cfg;
        srv.anima_default_cfg = acfg;
        srv.anima_default_cfg.width  = i4cfg.width;
        srv.anima_default_cfg.height = i4cfg.height;
        srv.anima_default_cfg.steps  = i4cfg.num_steps;
        srv.anima_default_cfg.cfg_scale = i4cfg.guidance_scale;
        snprintf(srv.info.arch, sizeof(srv.info.arch), "ideogram4");
        srv.info.tmax    = TRIPI_I4_DEFAULT_MAX_TEXT_TOKENS;
        srv.info.has_npu = false;
        if (model_name && model_name[0]) {
            snprintf(srv.model_name, sizeof(srv.model_name), "%s", model_name);
        } else {
            snprintf(srv.model_name, sizeof(srv.model_name), "ideogram-4");
        }
    } else if (use_anima) {
        srv.is_anima = true;
        snprintf(srv.anima_dir, sizeof(srv.anima_dir), "%s", cfg.gguf_path);
        acfg.n_threads    = cfg.n_threads;
        acfg.npu_pack_dir = cfg.npu_cache_dir;
        if (cfg.npu_policy == TRIPI_POLICY_OFF) acfg.use_npu = false;
        if (cfg.gpu_head_policy == TRIPI_POLICY_OFF) acfg.use_gpu = false;
        srv.anima_default_cfg = acfg;
        snprintf(srv.info.arch, sizeof(srv.info.arch), "anima-cosmos-2.9b");
        srv.info.tmax    = TRIPI_ANIMA_TEXT_SEQ_LEN;
        srv.info.has_npu = acfg.use_npu;
        if (model_name && model_name[0]) {
            snprintf(srv.model_name, sizeof(srv.model_name), "%s", model_name);
        } else {
            snprintf(srv.model_name, sizeof(srv.model_name), "anima-gem-2.9b");
        }
    } else {
        srv.eng = tripi_engine_create(&cfg);
        if (!srv.eng) {
            fprintf(stderr, "[tripi-server] failed to initialize model %s\n", cfg.gguf_path);
            server_cleanup_resources(&srv, false);
            return 1;
        }
        tripi_engine_info(srv.eng, &srv.info);
        if (model_name && model_name[0]) {
            snprintf(srv.model_name, sizeof(srv.model_name), "%s", model_name);
        } else {
            const char *slash = strrchr(cfg.gguf_path, '/');
            snprintf(srv.model_name, sizeof(srv.model_name), "%s", slash ? slash + 1 : cfg.gguf_path);
        }

        srv.sched = tripi_scheduler_create(srv.eng, &scfg);
        if (!srv.sched) {
            fprintf(stderr, "[tripi-server] failed to start scheduler\n");
            server_cleanup_resources(&srv, false);
            return 1;
        }
    }
    if (srv.metrics && srv.model_name[0]) {
        (void)tripi_metrics_register_model(srv.metrics, srv.model_name);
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

    if (recall_dir && recall_dir[0] && tripi_auth_mode(&srv.auth) != TRIPI_AUTH_MODE_SCOPED) {
        cpu_set_t saved_mask;
        bool has_saved = (pthread_getaffinity_np(pthread_self(), sizeof(saved_mask), &saved_mask) == 0);
        tripi_pin_recall_a520();
        srv.recall = tripi_recall_store_open_ex(recall_dir, NULL, NULL, recall_ow, recall_edim, recall_egguf);
        if (has_saved) (void)pthread_setaffinity_np(pthread_self(), sizeof(saved_mask), &saved_mask);
        if (srv.recall && srv.recall_index_dir[0]) {
            TriPiRecallIndexStats ist;
            memset(&ist, 0, sizeof(ist));
            if (tripi_recall_store_index_path(
                    srv.recall, srv.recall_index_dir,
                    srv.eng ? tripi_engine_tokenizer(srv.eng) : NULL,
                    srv.eng ? tripi_engine_pld(srv.eng) : NULL,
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
        }
        if (!srv.recall) {
            fprintf(stderr, "[tripi-server] warning: failed to open recall store at %s\n", recall_dir);
        }
    }
    if (mmproj_path && mmproj_path[0]) {
        char merr[256] = {0};
        srv.mm = tripi_mm_open(mmproj_path, NULL, cfg.spv_dir,
                               use_vpu, vpu_dev, cfg.n_threads > 0 ? cfg.n_threads : 8,
                               vis_gfrac, vis_gmode, vis_size, merr, sizeof(merr));
        if (!srv.mm) {
            fprintf(stderr, "[tripi-server] failed to initialize --mmproj %s: %s\n", mmproj_path, merr);
            server_cleanup_resources(&srv, false);
            return 1;
        }
        tripi_mm_info(srv.mm, &srv.mm_info);
    }
    if (detect_heads && detect_heads[0]) {
        char derr[256] = {0};
        srv.det = tripi_detect_open(detect_heads, detect_meta, srv.info.H, derr, sizeof(derr));
        if (!srv.det) {
            fprintf(stderr, "[tripi-server] failed to load --detect-heads %s: %s\n",
                    detect_heads, derr[0] ? derr : "unknown error");
            server_cleanup_resources(&srv, false);
            return 1;
        }
    }

    if (cfg.gguf_path) {
        struct stat st_model;
        if (stat(cfg.gguf_path, &st_model) == 0 && st_model.st_size > 0) {
            srv.model_file_bytes = (uint64_t)st_model.st_size;
        }
    }
    if (server_init_router(&srv) != 0) {
        fprintf(stderr, "[tripi-server] fatal: HTTP route registration failed (duplicate, shadowed, or table overflow)\n");
        server_cleanup_resources(&srv, false);
        return 1;
    }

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

    bool models_ready  = (srv.is_anima || srv.is_ideogram4 || srv.eng != NULL);
    bool workers_ready = (srv.is_anima || srv.is_ideogram4 || srv.sched != NULL);
    tripi_lifecycle_set_readiness_components(&srv.lifecycle, true, models_ready, workers_ready);
    if (!tripi_lifecycle_shutdown_signaled(&srv.lifecycle)) {
        (void)tripi_lifecycle_mark_ready(&srv.lifecycle);
    }

    TriPiSchedStats sst;
    memset(&sst, 0, sizeof(sst));
    if (srv.sched) tripi_scheduler_stats(srv.sched, &sst);
    double rss = 0, hwm = 0;
    tripi_proc_mem_mib(&rss, &hwm);
    const char *mtp_pol_s = (gp.mtp_policy == TRIPI_POLICY_ON) ? "on"
                          : ((gp.mtp_policy == TRIPI_POLICY_AUTO) ? "auto"
                             : (gp.use_mtp ? "on" : "off"));
    const char *active_tmpl = srv.tmpl_override[0]
                            ? srv.tmpl_override
                            : (srv.info.default_template[0] ? srv.info.default_template : srv.info.arch);
    const char *auth_mode_s = (tripi_auth_mode(&srv.auth) == TRIPI_AUTH_MODE_SCOPED) ? "scoped"
                            : ((tripi_auth_mode(&srv.auth) == TRIPI_AUTH_MODE_LEGACY_KEY) ? "api-key" : "none");
    fprintf(stderr,
            "[tripi-server] Pure-C server listening on http://%s:%d (model=%s arch=%s template=%s "
            "auth=%s tool_parser=%s recall_arbiter=%s otel=%d "
            "load=%.1fms eff_B=%d npu=%d gpu_head=%d mtp_policy=%s has_mtp=%d pld=%d recall=%d grace_ms=%u",
            host, port, srv.model_name, srv.info.arch, active_tmpl,
            auth_mode_s, tripi_tool_parser_mode_name(srv.tool_parser),
            tripi_recall_arbiter_mode_name(srv.recall_arbiter_mode),
            srv.otel ? 1 : 0,
            srv.info.load_s * 1e3,
            sst.effective_batch_cap,
            srv.info.has_npu ? 1 : 0, srv.info.has_gpu_head ? 1 : 0,
            mtp_pol_s, srv.info.has_mtp ? 1 : 0, gp.use_pld ? 1 : 0,
            srv.recall ? 1 : 0, (unsigned)shutdown_grace_ms);
    if (srv.info.has_loopres) {
        fprintf(stderr, " loopres=R%d(L%d..%d->%dL)",
                srv.info.loopres_num_loops, srv.info.loopres_loop_start,
                srv.info.loopres_loop_end, srv.info.loopres_effective_nl);
    }
    fprintf(stderr, " rss=%.1f MiB)\n", rss);

    TriPiLifecycleServeOpts sopts;
    memset(&sopts, 0, sizeof(sopts));
    sopts.worker_pin_fn    = tripi_pin_recall_a520;
    sopts.poll_interval_ms = 200;
    tripi_lifecycle_serve_loop(&srv.lifecycle, lfd, &srv.router, &sopts);

    fprintf(stderr, "[tripi-server] draining (grace=%u ms) and shutting down cleanly...\n",
            (unsigned)shutdown_grace_ms);
    TriPiDrainOutcome dout = tripi_lifecycle_run_shutdown(&srv.lifecycle, &lfd,
                                                          server_force_cancel_cb, &srv);
    if (dout == TRIPI_DRAIN_TIMED_OUT) {
        fprintf(stderr, "[tripi-server] shutdown grace expired; forced cancellation completed and all workers joined\n");
    }
    server_cleanup_resources(&srv, true);
    return 0;
}
