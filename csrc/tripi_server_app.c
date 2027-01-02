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
 *   POST /v1/recall/ingest     - Ingest document into Cortex-A520 MongrelDB v0.71.0 + L2 Repo-PLD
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
#include <netdb.h>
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
#include "tripi_cpu_topo.h"
#include "tripi_anima.h"
#include "tripi_anima_dit.h"
#include "tripi_anima_vae.h"
#include "tripi_anthropic.h"
#include "tripi_audio.h"
#include "tripi_auth.h"
#include "tripi_ckpt_transfer.h"
#include "tripi_embed_static.h"
#include "tripi_episodic_archive.h"
#include "tripi_fanout.h"
#include "tripi_fim_ctx.h"
#include "tripi_gemini.h"
#include "tripi_gen_compat.h"
#include "tripi_ideogram4.h"
#include "tripi_image_edit.h"
#include "tripi_kokoro.h"
#include "tripi_detect.h"
#include "tripi_engine_c.h"
#include "tripi_engine_priv.h"
#include "tripi_gemma4.h"
#include "tripi_lora.h"
#include "tripi_lora_registry.h"
#include "tripi_metrics.h"
#include "tripi_model_manager.h"
#include "tripi_v4.h"
#include "tripi_hash.h"
#include "tripi_json.h"
#include "tripi_mkkv.h"
#include "tripi_mkkv_cache.h"
#include "tripi_mkkv_route.h"
#include "tripi_hybrid_cache.h"
#include "tripi_qwen4_mhsp.h"
#include "tripi_mm.h"
#include "tripi_ollama.h"
#include "tripi_pld.h"
#include "tripi_png.h"
#include "tripi_prefix_index.h"
#include "tripi_prompt.h"
#include "tripi_recall_arbiter.h"
#include "tripi_recall_plan.h"
#include "tripi_req_opts.h"
#include "tripi_response_store.h"
#include "tripi_responses.h"
#include "tripi_scheduler.h"
#include "tripi_server_admin.h"
#include "tripi_server_app.h"
#include "tripi_server_http.h"
#include "tripi_server_lifecycle.h"
#include "tripi_server_models.h"
#include "tripi_server_routes_audio.h"
#include "tripi_server_routes_ckpt.h"
#include "tripi_server_routes_imgedit.h"
#include "tripi_server_routes_int.h"
#include "tripi_server_routes_video.h"
#include "tripi_strict_cfg.h"
#include "tripi_time.h"
#include "tripi_tls.h"
#include "tripi_tokenizer.h"
#include "tripi_tools.h"
#include "tripi_version.h"
#include "tripi_video_gen.h"
#include "tripi_wan21.h"
#include "tripi_whisper.h"

#include <limits.h>
#include <math.h>

extern const TriPiJson *tripi_ollama_current_request_json(void);

#if defined(__GNUC__) || defined(__clang__)
extern __typeof__(tripi_gemma4_own_lim)                   tripi_gemma4_own_lim                   __attribute__((weak));
extern __typeof__(tripi_gemma4_global_layer_mask)         tripi_gemma4_global_layer_mask         __attribute__((weak));
extern __typeof__(tripi_mm_set_vision_cache_enabled)      tripi_mm_set_vision_cache_enabled      __attribute__((weak));
extern __typeof__(tripi_mm_prepare_messages_ex)           tripi_mm_prepare_messages_ex           __attribute__((weak));
extern __typeof__(tripi_mm_prepare_messages_tail)         tripi_mm_prepare_messages_tail         __attribute__((weak));
extern __typeof__(tripi_mm_compute_messages_media_digest) tripi_mm_compute_messages_media_digest __attribute__((weak));
extern __typeof__(tripi_mm_splice_prompt_ex)              tripi_mm_splice_prompt_ex              __attribute__((weak));
extern __typeof__(tripi_mm_splice_prompt_from_idx)        tripi_mm_splice_prompt_from_idx        __attribute__((weak));
extern __typeof__(tripi_mm_compute_canvas_mrope_ex)       tripi_mm_compute_canvas_mrope_ex       __attribute__((weak));
extern __typeof__(tripi_mm_is_minicpm_gap_marker)         tripi_mm_is_minicpm_gap_marker         __attribute__((weak));
extern __typeof__(tripi_mm_boundary_bpe_clean)            tripi_mm_boundary_bpe_clean            __attribute__((weak));
extern __typeof__(tripi_q4_mhsp_read_tok_hist)            tripi_q4_mhsp_read_tok_hist            __attribute__((weak));
extern __typeof__(tripi_engine_q4_mhsp_size_v3)           tripi_engine_q4_mhsp_size_v3           __attribute__((weak));
extern __typeof__(tripi_engine_q4_mhsp_serialize_v3)      tripi_engine_q4_mhsp_serialize_v3      __attribute__((weak));
extern __typeof__(tripi_engine_set_mrope)                 tripi_engine_set_mrope                 __attribute__((weak));
extern __typeof__(tripi_engine_clear_mrope)               tripi_engine_clear_mrope               __attribute__((weak));
#endif

static TriPiJson *server_json_parse_strict(const char *src, size_t len) {
    return tripi_json_parse_ex(src, len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
}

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
    bool                    no_vision_cache;
    bool                    is_legacy_single;
} ServerFactoryCfg;

#define SERVER_CKPT_V4_STORE_MAX_ENTRIES 16u
#define SERVER_CKPT_V4_STORE_MAX_BYTES   (128u * 1024u * 1024u)

typedef struct {
    bool                   used;
    uint64_t               seq;
    char                   tenant_id[TRIPI_CKPT_XFER_TENANT_MAX];
    char                   handle[68];
    char                   prefix_digest[TRIPI_SHA256_HEX];
    char                   model_sha256[TRIPI_SHA256_HEX];
    char                   tokenizer_sha256[TRIPI_SHA256_HEX];
    char                   adapter_sha256[TRIPI_SHA256_HEX];
    TriPiKvProfileIdentity kv_layout;
    uint32_t               n_tokens;
    uint64_t               page_id;
    uint8_t               *blob;
    size_t                 len;
} ServerCkptV4Entry;

typedef struct {
    pthread_mutex_t   mu;
    bool              mu_inited;
    uint64_t          seq_counter;
    size_t            total_bytes;
    ServerCkptV4Entry entries[SERVER_CKPT_V4_STORE_MAX_ENTRIES];
} ServerCkptV4Store;

typedef struct {
    /* S5 Model-scoped runtime manager (owns ALL engines, schedulers, tokenizers,
     * prefix caches, MKKV caches, mm/detect/image/embed_static states!) */
    TriPiServerModels      *models;
    ServerFactoryCfg        factory_cfg;
    uint32_t                model_drain_timeout_ms;

    /* Global server-level services (NEVER hold pointers into unloaded models!) */
    TriPiRecallStore       *recall;
    TriPiToolArchive       *archive;
    int                     recall_top_k;
    bool                    recall_auto;
    double                  recall_min_score;
    bool                    recall_min_score_explicit;
    bool                    recall_corpus_stats;
    bool                    recall_bm25;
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
    TriPiHttpConnPool      *conn_pool;
    TriPiOllamaContext      ollama_ctx;
    TriPiServerAdminContext admin_ctx;
    TriPiServerLifecycle    lifecycle;

    /* Wave 6 + R7 + X1 Production Wiring (all opt-in defaults OFF / preserved) */
    TriPiContextOverflowMode ctx_overflow_mode;   /* P4: default TRIPI_CTX_OVERFLOW_REJECT */
    TriPiFanoutPolicy        fanout_policy;       /* X1: bounded n / best_of policy */
    TriPiResponseStore      *response_store;      /* P6: NULL = stateless P5 mode */
    TriPiResponsesContext    responses_ctx;       /* P5/P6: /v1/responses */
    bool                     responses_inited;
    TriPiAnthropicContext    anthropic_ctx;       /* P7: /v1/messages & count_tokens */
    bool                     anthropic_inited;
    TriPiGeminiContext       gemini_ctx;          /* P8: /v1beta/models/... */
    bool                     gemini_inited;
    TriPiTlsCtx             *tls_ctx;             /* H6: NULL = plaintext default */
    TriPiLoraRegistry       *lora_registry;       /* S7: NULL = disabled */
    float                    lora_memory_scale;   /* opt-in memory-injected LoRA scale (default 1.0f) */
    float                    lora_plain_scale;    /* opt-in plain-chat LoRA scale (default 1.0f) */
    bool                     lora_routing_configured;
    char                     prefix_index_dir[512]; /* R7: "" = disabled */

    /* T1 hybrid-state control plane: fingerprint policy + bounded page cache.
     * Validation and byte storage only; no live decode slot is ever touched. */
    char                    model_fingerprint[65];
    char                    tokenizer_fingerprint[65];
    bool                    has_model_fingerprint;
    bool                    has_tokenizer_fingerprint;
    TriPiHybridCache       *hybrid_cache;

    /* Phase 4B modular server subsystems (files/batches/WebUI, embed/rerank/migrate,
     * remote media fetch, bounded PDF, Ollama hub, KV profile & batch eligibility). */
    TriPiServerP4State      p4;

    /* Phase 5 modular server subsystems (X5 Checkpoint Transfer, D5 Image Edits/Variations,
     * X7 Whisper ASR + Kokoro-82M TTS, X8 Wan 2.1 1.3B Video Generation). */
    TriPiCkptRoutesState      ckpt_routes;
    bool                      ckpt_routes_inited;
    ServerCkptV4Store         ckpt_v4_store;
    TriPiCkptExportStateFn    ckpt_export_override;
    TriPiCkptImportStateFn    ckpt_import_override;
    void                     *ckpt_override_user;

    TriPiServerImgEditState  *imgedit_routes;
    const TriPiImageEditRegistry *imgedit_registry;
    TriPiImgEditResolveBackendFn  imgedit_resolve_override;
    TriPiImgEditReleaseBackendFn  imgedit_release_override;
    void                         *imgedit_override_user;

    TriPiWhisper             *whisper;
    TriPiKokoro              *kokoro;
    TriPiAudioRoutesState    *audio_routes;

    TriPiVideoRouteState     *video_routes;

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
    if (strncmp(path, "/v1/internal/", 13) == 0) return TRIPI_METRICS_API_SYSTEM;
    if (strcmp(path, "/v1/messages") == 0 || strcmp(path, "/v1/messages/count_tokens") == 0) {
        return TRIPI_METRICS_API_ANTHROPIC;
    }
    if (strncmp(path, "/v1beta/models/", 15) == 0) return TRIPI_METRICS_API_GEMINI;
    if (strncmp(path, "/v1/", 4) == 0 ||
        strcmp(path, "/tokenize") == 0 || strcmp(path, "/detokenize") == 0 ||
        strcmp(path, "/infill") == 0 || strcmp(path, "/embedding") == 0) {
        return TRIPI_METRICS_API_OPENAI;
    }
    if (strcmp(path, "/health") == 0 || strcmp(path, "/ready") == 0 ||
        strcmp(path, "/metrics") == 0 || strcmp(path, "/metrics/prometheus") == 0 ||
        strcmp(path, "/props") == 0 || strcmp(path, "/slots") == 0) {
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
        strcmp(req->method, "OPTIONS") != 0 &&
        req->origin[0] != '\0' &&
        decision->cors_allow_origin[0] == '\0') {
        decision->action                    = TRIPI_HTTP_AUTHZ_DENY;
        decision->status                    = 403;
        decision->status_text               = "Forbidden";
        decision->message                   = "CORS origin not allowed";
        decision->cors_vary_origin          = false;
        decision->cors_allow_credentials    = false;
        decision->cors_preflight_headers[0] = '\0';
    }

    if (decision->action == TRIPI_HTTP_AUTHZ_ALLOW &&
        matched_route != NULL &&
        strcmp(req->method, "POST") == 0 &&
        (strcmp(req->path, "/v1/videos/generations") == 0 ||
         strncmp(req->path, "/v1/audio/", 10u) == 0 ||
         strcmp(req->path, "/v1/images/edits") == 0 ||
         strcmp(req->path, "/v1/images/variations") == 0)) {
        TriPiAuthQuotaResult qres;
        memset(&qres, 0, sizeof(qres));
        TriPiAuthQuotaStatus qst = tripi_auth_quota_acquire_for_route(
            &srv->auth, TRIPI_AUTH_ROUTE_INFERENCE, &rctx->principal,
            1ULL, &rctx->quota_lease, &qres);
        if (qst != TRIPI_AUTH_QUOTA_OK) {
            decision->action                    = TRIPI_HTTP_AUTHZ_DENY;
            decision->status                    = (qres.http_status >= 400 && qres.http_status <= 599)
                                                ? qres.http_status : 429;
            decision->status_text               = (decision->status == 429) ? "Too Many Requests"
                                                : (decision->status == 401) ? "Unauthorized"
                                                : (decision->status == 403) ? "Forbidden" : "Bad Request";
            decision->message                   = (qst == TRIPI_AUTH_QUOTA_DENY_CONCURRENT)
                                                ? "tenant concurrency limit exceeded"
                                                : (qst == TRIPI_AUTH_QUOTA_DENY_RPM)
                                                ? "tenant requests-per-minute (RPM) limit exceeded"
                                                : (qst == TRIPI_AUTH_QUOTA_DENY_TPM)
                                                ? "tenant token-per-minute (TPM) budget exceeded"
                                                : "tenant quota exceeded";
            decision->retry_after_s             = (qres.retry_after_s > 0) ? qres.retry_after_s : 1;
            decision->cors_allow_origin[0]      = '\0';
            decision->cors_vary_origin          = false;
            decision->cors_allow_credentials    = false;
            decision->cors_preflight_headers[0] = '\0';
        }
    }

    if (decision->action != TRIPI_HTTP_AUTHZ_ALLOW) {
        decision->cors_allow_origin[0]      = '\0';
        decision->cors_vary_origin          = false;
        decision->cors_allow_credentials    = false;
        decision->cors_preflight_headers[0] = '\0';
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

static bool server_parse_cli_lora_scale(const char *arg, float *out_scale) {
    if (!arg || !arg[0] || !out_scale) return false;
    errno = 0;
    char *endp = NULL;
    float v = strtof(arg, &endp);
    if (errno != 0 || endp == arg || *endp != '\0' || !isfinite(v) || v < 0.0f || v > 16.0f) {
        return false;
    }
    *out_scale = v;
    return true;
}

static bool server_parse_cli_vis_gpu_frac(const char *arg, float *out_frac) {
    if (!arg || !arg[0] || !out_frac) return false;
    if (strcmp(arg, "auto") == 0) {
        *out_frac = TRIPI_MM_VIS_GPU_FRAC_AUTO;
        return true;
    }
    if (isspace((unsigned char)arg[0]) || arg[0] == '-') return false;
    errno = 0;
    char *endp = NULL;
    float v = strtof(arg, &endp);
    if (errno != 0 || endp == arg || *endp != '\0' || !isfinite(v) || v < 0.0f || v > 1.0f) {
        return false;
    }
    *out_frac = (v == 0.0f) ? 0.0f : v;
    return true;
}

/* Returns 0 if absent/null, 1 if present and valid, -1 if invalid. */
static int server_parse_json_lora_scale(const TriPiJson *j, float *out_scale,
                                        char *err_buf, size_t err_cap) {
    if (!j) return 0;
    const TriPiJson *jl = tripi_json_get(j, "lora_scale");
    if (!jl || jl->type == TRIPI_JSON_NULL) return 0;
    if (jl->type != TRIPI_JSON_NUMBER || !isfinite(jl->v.num) || jl->v.num < 0.0 || jl->v.num > 16.0) {
        if (err_buf && err_cap > 0) {
            snprintf(err_buf, err_cap, "lora_scale must be a finite number in [0.0, 16.0]");
        }
        return -1;
    }
    if (out_scale) *out_scale = (float)jl->v.num;
    return 1;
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
static bool sse_src_mkkv_attn_sculpt_active(void *h) {
    return tripi_sched_req_mkkv_attn_sculpt_active((const TriPiSchedReq *)h);
}
static int32_t sse_src_mkkv_decode_pos_shift(void *h) {
    return tripi_sched_req_mkkv_decode_pos_shift((const TriPiSchedReq *)h);
}
static bool sse_src_mkkv_cite_lock_triggered(void *h) {
    return tripi_sched_req_mkkv_cite_lock_triggered((const TriPiSchedReq *)h);
}
static const char *sse_src_mkkv_cited_chunk_id(void *h) {
    return tripi_sched_req_mkkv_cited_chunk_id((const TriPiSchedReq *)h);
}
static bool sse_src_was_hybrid_restored(void *h) {
    return tripi_sched_req_was_hybrid_restored((const TriPiSchedReq *)h);
}
static double sse_src_hybrid_inject_ms(void *h) {
    return tripi_sched_req_hybrid_inject_ms((const TriPiSchedReq *)h);
}

static int parse_mkkv_attn_sculpt_json(const TriPiJson *jobj, TriPiMkkvAttnSculpt *out,
                                       char *err, size_t err_cap) {
    if (err && err_cap > 0u) err[0] = '\0';
    if (!out) return -1;
    tripi_mkkv_attn_sculpt_default(out);
    if (!jobj || jobj->type != TRIPI_JSON_OBJECT) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "mongrel_kv_attn_sculpt must be a JSON object");
        return -1;
    }

    uint32_t seen = 0u;
    for (size_t i = 0u; i < jobj->v.obj.len; i++) {
        const char *k = jobj->v.obj.keys[i];
        const TriPiJson *v = jobj->v.obj.vals[i];
        if (!k || !v) {
            if (err && err_cap > 0u) snprintf(err, err_cap, "malformed entry in mongrel_kv_attn_sculpt");
            return -1;
        }
        uint32_t bit = 0u;
        if (strcmp(k, "rank0_id") == 0) {
            bit = 1u << 0;
            if (seen & bit) {
                if (err && err_cap > 0u) snprintf(err, err_cap, "duplicate field 'rank0_id' in mongrel_kv_attn_sculpt");
                return -1;
            }
            if (v->type == TRIPI_JSON_NULL) {
                out->has_rank0_id = false;
                out->rank0_id[0] = '\0';
            } else if (v->type == TRIPI_JSON_STRING && v->v.str.s && !tripi_json_str_has_nul(v) &&
                       tripi_mkkv_chunk_id_valid(v->v.str.s, v->v.str.len)) {
                memcpy(out->rank0_id, v->v.str.s, v->v.str.len);
                out->rank0_id[v->v.str.len] = '\0';
                out->has_rank0_id = true;
            } else {
                if (err && err_cap > 0u) snprintf(err, err_cap, "rank0_id must be null or 1..32 ASCII digits");
                return -1;
            }
        } else if (strcmp(k, "rank0_attn_bias") == 0 ||
                   strcmp(k, "rank0_head_ramp") == 0 ||
                   strcmp(k, "slot0_damp") == 0 ||
                   strcmp(k, "other_damp") == 0 ||
                   strcmp(k, "cite_lock_head_ramp") == 0 ||
                   strcmp(k, "cite_lock_noncite_damp") == 0) {
            if      (strcmp(k, "rank0_attn_bias") == 0)        bit = 1u << 1;
            else if (strcmp(k, "rank0_head_ramp") == 0)        bit = 1u << 2;
            else if (strcmp(k, "slot0_damp") == 0)             bit = 1u << 3;
            else if (strcmp(k, "other_damp") == 0)             bit = 1u << 4;
            else if (strcmp(k, "cite_lock_head_ramp") == 0)    bit = 1u << 5;
            else                                               bit = 1u << 6;
            if (seen & bit) {
                if (err && err_cap > 0u) snprintf(err, err_cap, "duplicate field '%s' in mongrel_kv_attn_sculpt", k);
                return -1;
            }
            double dv = 0.0;
            if (!tripi_json_as_f64_finite(v, &dv) || !isfinite(dv) ||
                fabs(dv) > (double)TRIPI_MKKV_MAX_ABS_BIAS) {
                if (err && err_cap > 0u) {
                    snprintf(err, err_cap, "%s must be a finite number with |v| <= %.1f",
                             k, (double)TRIPI_MKKV_MAX_ABS_BIAS);
                }
                return -1;
            }
            float fv = (float)dv;
            if      (bit == (1u << 1)) out->rank0_attn_bias        = fv;
            else if (bit == (1u << 2)) out->rank0_head_ramp        = fv;
            else if (bit == (1u << 3)) out->slot0_damp             = fv;
            else if (bit == (1u << 4)) out->other_damp             = fv;
            else if (bit == (1u << 5)) out->cite_lock_head_ramp    = fv;
            else                       out->cite_lock_noncite_damp = fv;
        } else if (strcmp(k, "head_ramp_tokens") == 0) {
            bit = 1u << 7;
            if (seen & bit) {
                if (err && err_cap > 0u) snprintf(err, err_cap, "duplicate field 'head_ramp_tokens' in mongrel_kv_attn_sculpt");
                return -1;
            }
            int64_t iv = 0;
            if (!tripi_json_as_i64_exact(v, &iv) || iv < 1 || iv > TRIPI_MKKV_HEAD_RAMP_MAX_TOKENS) {
                if (err && err_cap > 0u) {
                    snprintf(err, err_cap, "head_ramp_tokens must be an exact integer in [1, %d]",
                             TRIPI_MKKV_HEAD_RAMP_MAX_TOKENS);
                }
                return -1;
            }
            out->head_ramp_tokens = (int32_t)iv;
        } else if (strcmp(k, "cite_lock_max_tokens") == 0) {
            bit = 1u << 8;
            if (seen & bit) {
                if (err && err_cap > 0u) snprintf(err, err_cap, "duplicate field 'cite_lock_max_tokens' in mongrel_kv_attn_sculpt");
                return -1;
            }
            int64_t iv = 0;
            if (!tripi_json_as_i64_exact(v, &iv) || iv < 1 || iv > TRIPI_MKKV_CITE_LOCK_MAX_TOK_CAP) {
                if (err && err_cap > 0u) {
                    snprintf(err, err_cap, "cite_lock_max_tokens must be an exact integer in [1, %d]",
                             TRIPI_MKKV_CITE_LOCK_MAX_TOK_CAP);
                }
                return -1;
            }
            out->cite_lock_max_tokens = (int32_t)iv;
        } else if (strcmp(k, "decode_pos_shift") == 0) {
            bit = 1u << 9;
            if (seen & bit) {
                if (err && err_cap > 0u) snprintf(err, err_cap, "duplicate field 'decode_pos_shift' in mongrel_kv_attn_sculpt");
                return -1;
            }
            int64_t iv = 0;
            if (!tripi_json_as_i64_exact(v, &iv) || iv < 0 || iv > INT32_MAX) {
                if (err && err_cap > 0u) snprintf(err, err_cap, "decode_pos_shift must be a non-negative exact integer");
                return -1;
            }
            out->decode_pos_shift = (int32_t)iv;
        } else if (strcmp(k, "chunk_spans") == 0) {
            bit = 1u << 10;
            if (seen & bit) {
                if (err && err_cap > 0u) snprintf(err, err_cap, "duplicate field 'chunk_spans' in mongrel_kv_attn_sculpt");
                return -1;
            }
            if (v->type != TRIPI_JSON_ARRAY) {
                if (err && err_cap > 0u) snprintf(err, err_cap, "chunk_spans must be a JSON array");
                return -1;
            }
            if (v->v.arr.len > TRIPI_MKKV_MAX_CHUNK_SPANS) {
                if (err && err_cap > 0u) {
                    snprintf(err, err_cap, "chunk_spans exceeds maximum count %u",
                             (unsigned)TRIPI_MKKV_MAX_CHUNK_SPANS);
                }
                return -1;
            }
            out->n_chunks = (uint32_t)v->v.arr.len;
            for (size_t c = 0u; c < v->v.arr.len; c++) {
                const TriPiJson *el = v->v.arr.items[c];
                if (!el || el->type != TRIPI_JSON_OBJECT) {
                    if (err && err_cap > 0u) snprintf(err, err_cap, "chunk_spans[%zu] must be a JSON object", c);
                    return -1;
                }
                uint32_t eseen = 0u;
                TriPiMkkvChunkSpan *sp = &out->chunks[c];
                memset(sp, 0, sizeof(*sp));
                for (size_t ej = 0u; ej < el->v.obj.len; ej++) {
                    const char *ek = el->v.obj.keys[ej];
                    const TriPiJson *ev = el->v.obj.vals[ej];
                    if (!ek || !ev) {
                        if (err && err_cap > 0u) snprintf(err, err_cap, "malformed entry in chunk_spans[%zu]", c);
                        return -1;
                    }
                    if (strcmp(ek, "id") == 0) {
                        if (eseen & 1u) {
                            if (err && err_cap > 0u) snprintf(err, err_cap, "duplicate 'id' in chunk_spans[%zu]", c);
                            return -1;
                        }
                        if (ev->type != TRIPI_JSON_STRING || !ev->v.str.s ||
                            tripi_json_str_has_nul(ev) ||
                            !tripi_mkkv_chunk_id_valid(ev->v.str.s, ev->v.str.len)) {
                            if (err && err_cap > 0u) snprintf(err, err_cap, "chunk_spans[%zu].id must be 1..32 ASCII digits", c);
                            return -1;
                        }
                        memcpy(sp->id, ev->v.str.s, ev->v.str.len);
                        sp->id[ev->v.str.len] = '\0';
                        eseen |= 1u;
                    } else if (strcmp(ek, "start") == 0) {
                        if (eseen & 2u) {
                            if (err && err_cap > 0u) snprintf(err, err_cap, "duplicate 'start' in chunk_spans[%zu]", c);
                            return -1;
                        }
                        int64_t siv = 0;
                        if (!tripi_json_as_i64_exact(ev, &siv) || siv < 0 || siv > INT32_MAX) {
                            if (err && err_cap > 0u) snprintf(err, err_cap, "chunk_spans[%zu].start must be a non-negative exact integer", c);
                            return -1;
                        }
                        sp->start = (int32_t)siv;
                        eseen |= 2u;
                    } else if (strcmp(ek, "end") == 0) {
                        if (eseen & 4u) {
                            if (err && err_cap > 0u) snprintf(err, err_cap, "duplicate 'end' in chunk_spans[%zu]", c);
                            return -1;
                        }
                        int64_t eiv = 0;
                        if (!tripi_json_as_i64_exact(ev, &eiv) || eiv < 0 || eiv > INT32_MAX) {
                            if (err && err_cap > 0u) snprintf(err, err_cap, "chunk_spans[%zu].end must be a non-negative exact integer", c);
                            return -1;
                        }
                        sp->end = (int32_t)eiv;
                        eseen |= 4u;
                    } else {
                        if (err && err_cap > 0u) snprintf(err, err_cap, "unknown field '%s' in chunk_spans[%zu]", ek, c);
                        return -1;
                    }
                }
                if (eseen != 7u) {
                    if (err && err_cap > 0u) snprintf(err, err_cap, "chunk_spans[%zu] must contain id, start, and end", c);
                    return -1;
                }
            }
        } else {
            if (err && err_cap > 0u) snprintf(err, err_cap, "unknown field '%s' in mongrel_kv_attn_sculpt", k);
            return -1;
        }
        seen |= bit;
    }

    out->enabled = true;
    return 0;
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
    TriPiJson *parsed = server_json_parse_strict(content, len);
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
            TriPiJson *parsed = server_json_parse_strict(cargs, strlen(cargs));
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
    bool                       corpus_stats_used;
    uint64_t                   corpus_total_terms;
    uint64_t                   corpus_distinct_terms;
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
        ",\"search_executed\":%s,\"false_skip_tracked\":%s",
        d->visible_overlap, d->score_margin, d->actual_injected_tokens,
        d->search_executed ? "true" : "false",
        d->false_skip_tracked ? "true" : "false");
    if (rres->corpus_stats_used) {
        tripi_jb_printf(jb,
            ",\"corpus_stats_used\":true,\"corpus_stats_mode\":\"%s\""
            ",\"corpus_stats_distinct_from_llm_aggregation\":true"
            ",\"corpus_total_terms\":%llu,\"corpus_distinct_terms\":%llu",
            TRIPI_RECALL_CORPUS_STATS_MODE,
            (unsigned long long)rres->corpus_total_terms,
            (unsigned long long)rres->corpus_distinct_terms);
    }
    tripi_jb_putc(jb, '}');
}

typedef struct {
    TriPiJsonBuf            *tx;
    const char              *hdr;
    size_t                   hdr_len;
    const char              *pfx;
    size_t                   pfx_len;
    const char              *sfx;
    size_t                   sfx_len;
    bool                          is_chat;
    TriPiPromptStreamParser      *pparser;
    TriPiJsonBuf                 *rf_content;
    TriPiMetricsGuard            *mguard;
    TriPiFanoutLogprobCollector  *lp_col;
} ServerSseAppendCtx;

static void server_sse_append_pending_logprobs(ServerSseAppendCtx *c) {
    if (!c || !c->lp_col || !c->lp_col->mu_init) return;
    pthread_mutex_lock(&c->lp_col->mu);
    size_t start = c->lp_col->stream_cursor;
    size_t cnt   = (c->lp_col->buf.count > start) ? (c->lp_col->buf.count - start) : 0u;
    if (cnt > 0u) {
        tripi_jb_puts(c->tx, ",\"logprobs\":");
        tripi_openai_logprobs_format_stream_slice(c->tx, &c->lp_col->buf, start, cnt);
        c->lp_col->stream_cursor = c->lp_col->buf.count;
    }
    pthread_mutex_unlock(&c->lp_col->mu);
}

static void server_sse_emit_delta_cb(const TriPiPromptDelta *d, void *user) {
    ServerSseAppendCtx *c = (ServerSseAppendCtx *)user;
    if (d->kind == TRIPI_PROMPT_DELTA_TEXT) {
        if (c->rf_content && d->data && d->len > 0u) {
            tripi_jb_raw(c->rf_content, d->data, d->len);
        }
        if (c->lp_col) {
            tripi_jb_raw(c->tx, c->hdr, c->hdr_len);
            tripi_jb_puts(c->tx, ",\"choices\":[{\"index\":0,\"delta\":{\"content\":");
            tripi_jb_str(c->tx, d->data, d->len);
            tripi_jb_putc(c->tx, '}');
            server_sse_append_pending_logprobs(c);
            tripi_jb_puts(c->tx, ",\"finish_reason\":null}]}\n\n");
        } else {
            tripi_jb_raw(c->tx, c->pfx, c->pfx_len);
            tripi_jb_str(c->tx, d->data, d->len);
            tripi_jb_raw(c->tx, c->sfx, c->sfx_len);
        }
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
    if (c->lp_col) {
        tripi_jb_raw(c->tx, c->hdr, c->hdr_len);
        tripi_jb_puts(c->tx, ",\"choices\":[{\"index\":0,\"text\":");
        tripi_jb_str(c->tx, piece, plen);
        server_sse_append_pending_logprobs(c);
        tripi_jb_puts(c->tx, ",\"finish_reason\":null}]}\n\n");
        return;
    }
    tripi_jb_raw(c->tx, c->pfx, c->pfx_len);
    tripi_jb_str(c->tx, piece, plen);
    tripi_jb_raw(c->tx, c->sfx, c->sfx_len);
}

static int pump_sse_nonblocking(TriPiHttpConn *conn, TriPiSchedReq *sreq, const char *req_id,
                                const char *model_name, long created, bool is_chat,
                                bool include_stats, bool include_usage,
                                int prefill_threads, int decode_threads,
                                const TriPiPromptPrepared *prep,
                                const TriPiJson *jresponse_format,
                                uint64_t req_seq,
                                const TriPiMmPrepared *mprep,
                                const ServerRecallInjectResult *rres,
                                TriPiFanoutLogprobCollector *lp_col_opt,
                                const char *echo_prefix_opt,
                                size_t echo_prefix_len,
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
    } else if (echo_prefix_opt && echo_prefix_len > 0u) {
        tripi_jb_raw(&tx, env_pfx.buf, env_pfx.len);
        tripi_jb_str(&tx, echo_prefix_opt, echo_prefix_len);
        tripi_jb_raw(&tx, env_sfx, env_sfx_len);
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
        .lp_col     = lp_col_opt,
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
                    const char *fin_reason = tripi_gen_compat_finish_reason_str(
                        raw_reason, pparser.emitted_tool_calls > 0 && strcmp(raw_reason, "length") != 0);
                    if (rf_mode != 0 && strcmp(raw_reason, "length") != 0 &&
                        strcmp(raw_reason, TRIPI_FINISH_GRAMMAR_INCOMPLETE) != 0 &&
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
                    bool hyb_rest = sse_src_was_hybrid_restored(sreq);
                    if (include_stats) {
                        tripi_jb_printf(&tx,
                            ",\"tripi_stats\":{\"pp_tps\":%.2f,\"decode_tps\":%.2f,\"ttft_ms\":%.2f"
                            ",\"toks_per_pass\":%.3f,\"prefix_hit\":%s",
                            st_out->pp_tps, st_out->decode_tps, st_out->ttft_ms,
                            st_out->toks_per_pass, pfx_hit ? "true" : "false");
                        if (prefill_threads > 0 && decode_threads > 0) {
                            tripi_jb_printf(&tx, ",\"prefill_threads\":%d,\"decode_threads\":%d",
                                            prefill_threads, decode_threads);
                        }
                        tripi_jb_puts(&tx, ",\"renderer_digest\":");
                        tripi_jb_cstr(&tx, prep->renderer_digest);
                        tripi_jb_puts(&tx, ",\"prompt_sha256\":");
                        tripi_jb_cstr(&tx, prep->prompt_sha256);
                        if (mprep && mprep->has_media) {
                            tripi_jb_printf(&tx,
                                ",\"media_digest\":\"%s\",\"n_vis_tokens\":%d"
                                ",\"vision_cache_hit\":%s,\"vision_cache_hits\":%d,\"vision_cache_misses\":%d",
                                mprep->media_digest, mprep->n_vis_tokens,
                                mprep->any_cache_hit ? "true" : "false",
                                mprep->vision_cache_hits, mprep->vision_cache_misses);
                            if (mprep->has_media_digest_v3) {
                                tripi_jb_printf(&tx, ",\"media_digest_sha256\":\"%s\"",
                                                mprep->media_digest_v3_hex);
                            }
                        }
                        if (mkkv_inj) {
                            tripi_jb_printf(&tx,
                                ",\"mongrel_kv_injected\":true,\"mkkv_tokens\":%d"
                                ",\"mkkv_dequant_ms\":%.2f,\"mkkv_inject_ms\":%.2f",
                                sse_src_mkkv_tokens(sreq),
                                sse_src_mkkv_dequant_ms(sreq),
                                sse_src_mkkv_inject_ms(sreq));
                            if (sse_src_mkkv_attn_sculpt_active(sreq)) {
                                bool cl_trig = sse_src_mkkv_cite_lock_triggered(sreq);
                                const char *cl_id = sse_src_mkkv_cited_chunk_id(sreq);
                                tripi_jb_printf(&tx,
                                    ",\"mkkv_attn_sculpt\":true,\"mkkv_decode_pos_shift\":%d"
                                    ",\"mkkv_cite_lock_triggered\":%s",
                                    (int)sse_src_mkkv_decode_pos_shift(sreq),
                                    cl_trig ? "true" : "false");
                                if (cl_trig && cl_id && cl_id[0]) {
                                    tripi_jb_puts(&tx, ",\"mkkv_cited_chunk_id\":");
                                    tripi_jb_cstr(&tx, cl_id);
                                }
                            }
                        }
                        if (hyb_rest) {
                            tripi_jb_printf(&tx,
                                ",\"hybrid_state_restored\":true,\"hybrid_state_inject_ms\":%.2f",
                                sse_src_hybrid_inject_ms(sreq));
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
                    const char *fin_reason = tripi_gen_compat_finish_reason_str(
                        st_out->finish_reason[0] ? st_out->finish_reason : "stop", false);
                    tripi_jb_raw(&tx, env_hdr.buf, env_hdr.len);
                    tripi_jb_puts(&tx, ",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":");
                    tripi_jb_cstr(&tx, fin_reason);
                    tripi_jb_puts(&tx, "}]");
                    if (include_usage) {
                        tripi_jb_puts(&tx, ",\"usage\":null");
                    }
                    bool pfx_hit  = sse_src_was_prefix_hit(sreq);
                    int  cached   = sse_src_cached_tokens(sreq);
                    bool mkkv_inj = sse_src_was_mkkv_injected(sreq);
                    bool hyb_rest = sse_src_was_hybrid_restored(sreq);
                    if (include_stats) {
                        tripi_jb_printf(&tx,
                            ",\"tripi_stats\":{\"pp_tps\":%.2f,\"decode_tps\":%.2f,\"ttft_ms\":%.2f"
                            ",\"toks_per_pass\":%.3f,\"prefix_hit\":%s",
                            st_out->pp_tps, st_out->decode_tps, st_out->ttft_ms,
                            st_out->toks_per_pass, pfx_hit ? "true" : "false");
                        if (prefill_threads > 0 && decode_threads > 0) {
                            tripi_jb_printf(&tx, ",\"prefill_threads\":%d,\"decode_threads\":%d",
                                            prefill_threads, decode_threads);
                        }
                        tripi_jb_puts(&tx, ",\"renderer_digest\":");
                        tripi_jb_cstr(&tx, prep->renderer_digest);
                        tripi_jb_puts(&tx, ",\"prompt_sha256\":");
                        tripi_jb_cstr(&tx, prep->prompt_sha256);
                        if (mkkv_inj) {
                            tripi_jb_printf(&tx,
                                ",\"mongrel_kv_injected\":true,\"mkkv_tokens\":%d"
                                ",\"mkkv_dequant_ms\":%.2f,\"mkkv_inject_ms\":%.2f",
                                sse_src_mkkv_tokens(sreq),
                                sse_src_mkkv_dequant_ms(sreq),
                                sse_src_mkkv_inject_ms(sreq));
                            if (sse_src_mkkv_attn_sculpt_active(sreq)) {
                                bool cl_trig = sse_src_mkkv_cite_lock_triggered(sreq);
                                const char *cl_id = sse_src_mkkv_cited_chunk_id(sreq);
                                tripi_jb_printf(&tx,
                                    ",\"mkkv_attn_sculpt\":true,\"mkkv_decode_pos_shift\":%d"
                                    ",\"mkkv_cite_lock_triggered\":%s",
                                    (int)sse_src_mkkv_decode_pos_shift(sreq),
                                    cl_trig ? "true" : "false");
                                if (cl_trig && cl_id && cl_id[0]) {
                                    tripi_jb_puts(&tx, ",\"mkkv_cited_chunk_id\":");
                                    tripi_jb_cstr(&tx, cl_id);
                                }
                            }
                        }
                        if (hyb_rest) {
                            tripi_jb_puts(&tx, ",\"hybrid_state_restored\":true");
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
                        tripi_jb_cstr(&tx, req_id ? req_id : "cmpl-0");
                        tripi_jb_printf(&tx, ",\"object\":\"text_completion\",\"created\":%ld,\"model\":",
                                        created);
                        tripi_jb_cstr(&tx, model_name ? model_name : "tripi");
                        tripi_jb_puts(&tx, ",\"choices\":[],");
                        tripi_format_usage(&tx, st_out->prompt_tokens, st_out->generated_tokens, cached);
                        tripi_jb_puts(&tx, "}\n\ndata: [DONE]\n\n");
                    } else {
                        tripi_jb_puts(&tx, "}\n\ndata: [DONE]\n\n");
                    }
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

static void mkkv_hydrated_release_cb(void *ctx, void *page) {
    tripi_mkkv_cache_hydrated_release((TriPiMkkvCache *)ctx, (TriPiMkkvHydratedPage *)page);
}

static void mkkv_free_local_state(TriPiMkkvCache *cache, uint8_t **blob,
                                  TriPiMkkvHydratedPage **hyd) {
    if (hyd && *hyd) {
        tripi_mkkv_cache_hydrated_release(cache, *hyd);
        *hyd = NULL;
    }
    if (blob && *blob) {
        free(*blob);
        *blob = NULL;
    }
}

static int parse_mkkv_crc32_jval(const TriPiJson *v, uint32_t *out) {
    if (!v || !out) return -1;
    if (v->type == TRIPI_JSON_STRING) {
        if (!v->v.str.s || tripi_json_str_has_nul(v)) return -1;
        return tripi_mkkv_parse_crc32_hex(v->v.str.s, out);
    }
    if (v->type == TRIPI_JSON_NUMBER) {
        if (!isfinite(v->v.num) || v->v.num < 0.0 || v->v.num > 4294967295.0 ||
            floor(v->v.num) != v->v.num) {
            return -1;
        }
        *out = (uint32_t)v->v.num;
        return 0;
    }
    return -1;
}

static int parse_mkkv_sha256_jval(const TriPiJson *v, char out[65]) {
    if (!v || !out || v->type != TRIPI_JSON_STRING ||
        !v->v.str.s || tripi_json_str_has_nul(v)) {
        return -1;
    }
    return tripi_mkkv_parse_sha256_hex(v->v.str.s, out);
}

static int parse_mkkv_origin_jval(const TriPiJson *v, int64_t *out) {
    if (!v || !out || v->type != TRIPI_JSON_NUMBER ||
        !isfinite(v->v.num) || v->v.num < 0.0 || v->v.num > 9007199254740991.0 ||
        floor(v->v.num) != v->v.num) {
        return -1;
    }
    *out = (int64_t)v->v.num;
    return 0;
}

static int parse_mkkv_pins_and_origin_json(const TriPiJson *j,
                                           TriPiMkkvDigestPins *out_pins,
                                           bool *out_has_origin,
                                           int64_t *out_origin,
                                           const char **out_bad_param,
                                           char *err,
                                           size_t err_cap) {
    if (out_pins) memset(out_pins, 0, sizeof(*out_pins));
    if (out_has_origin) *out_has_origin = false;
    if (out_origin) *out_origin = 0;
    if (out_bad_param) *out_bad_param = NULL;
    if (!j || j->type != TRIPI_JSON_OBJECT || !out_pins) return 0;

    const TriPiJson *jcrc1 = tripi_json_get(j, "expected_crc32");
    const TriPiJson *jcrc2 = tripi_json_get(j, "mongrel_kv_expected_crc32");
    bool has_crc1 = (jcrc1 && jcrc1->type != TRIPI_JSON_NULL);
    bool has_crc2 = (jcrc2 && jcrc2->type != TRIPI_JSON_NULL);
    if (has_crc1 || has_crc2) {
        uint32_t c1 = 0u, c2 = 0u;
        if (has_crc1 && parse_mkkv_crc32_jval(jcrc1, &c1) != 0) {
            if (out_bad_param) *out_bad_param = "expected_crc32";
            snprintf(err, err_cap, "expected_crc32 must be an 8-hex string or uint32");
            return -1;
        }
        if (has_crc2 && parse_mkkv_crc32_jval(jcrc2, &c2) != 0) {
            if (out_bad_param) *out_bad_param = "mongrel_kv_expected_crc32";
            snprintf(err, err_cap, "mongrel_kv_expected_crc32 must be an 8-hex string or uint32");
            return -1;
        }
        if (has_crc1 && has_crc2 && c1 != c2) {
            if (out_bad_param) *out_bad_param = "expected_crc32";
            snprintf(err, err_cap, "conflicting expected_crc32 and mongrel_kv_expected_crc32 values");
            return -1;
        }
        out_pins->has_expected_crc32 = true;
        out_pins->expected_crc32 = has_crc1 ? c1 : c2;
    }

    const TriPiJson *jsha1 = tripi_json_get(j, "expected_sha256");
    const TriPiJson *jsha2 = tripi_json_get(j, "mongrel_kv_expected_sha256");
    bool has_sha1 = (jsha1 && jsha1->type != TRIPI_JSON_NULL);
    bool has_sha2 = (jsha2 && jsha2->type != TRIPI_JSON_NULL);
    if (has_sha1 || has_sha2) {
        char s1[65], s2[65];
        if (has_sha1 && parse_mkkv_sha256_jval(jsha1, s1) != 0) {
            if (out_bad_param) *out_bad_param = "expected_sha256";
            snprintf(err, err_cap, "expected_sha256 must be a 64-hex SHA-256 string");
            return -1;
        }
        if (has_sha2 && parse_mkkv_sha256_jval(jsha2, s2) != 0) {
            if (out_bad_param) *out_bad_param = "mongrel_kv_expected_sha256";
            snprintf(err, err_cap, "mongrel_kv_expected_sha256 must be a 64-hex SHA-256 string");
            return -1;
        }
        if (has_sha1 && has_sha2 && strcmp(s1, s2) != 0) {
            if (out_bad_param) *out_bad_param = "expected_sha256";
            snprintf(err, err_cap, "conflicting expected_sha256 and mongrel_kv_expected_sha256 values");
            return -1;
        }
        out_pins->has_expected_sha256 = true;
        memcpy(out_pins->expected_sha256, has_sha1 ? s1 : s2, 65u);
    }

    if (out_origin) {
        const TriPiJson *jorg1 = tripi_json_get(j, "captured_token_origin");
        const TriPiJson *jorg2 = tripi_json_get(j, "mongrel_kv_captured_token_origin");
        bool has_org1 = (jorg1 && jorg1->type != TRIPI_JSON_NULL);
        bool has_org2 = (jorg2 && jorg2->type != TRIPI_JSON_NULL);
        if (has_org1 || has_org2) {
            int64_t o1 = 0, o2 = 0;
            if (has_org1 && parse_mkkv_origin_jval(jorg1, &o1) != 0) {
                if (out_bad_param) *out_bad_param = "captured_token_origin";
                snprintf(err, err_cap, "captured_token_origin must be a non-negative integer <= 2^53-1");
                return -1;
            }
            if (has_org2 && parse_mkkv_origin_jval(jorg2, &o2) != 0) {
                if (out_bad_param) *out_bad_param = "mongrel_kv_captured_token_origin";
                snprintf(err, err_cap, "mongrel_kv_captured_token_origin must be a non-negative integer <= 2^53-1");
                return -1;
            }
            if (has_org1 && has_org2 && o1 != o2) {
                if (out_bad_param) *out_bad_param = "captured_token_origin";
                snprintf(err, err_cap, "conflicting captured_token_origin values");
                return -1;
            }
            if (out_has_origin) *out_has_origin = true;
            *out_origin = has_org1 ? o1 : o2;
        }
    }
    return 0;
}

static void handle_health(ServerState *srv, TriPiHttpConn *conn) {
    TriPiLifecycleStats lst;
    tripi_lifecycle_get_stats(&srv->lifecycle, &lst);

    /* Phase 1 Security Default: minimize unauthenticated /health to liveness-only
     * JSON when authentication is enabled (LEGACY_KEY / SCOPED), while preserving
     * full capability auto-discovery in auth=none mode and for authenticated callers. */
    TriPiAuthMode auth_mode = tripi_auth_mode(&srv->auth);
    ServerReqCtx *rctx = server_current_req_ctx(conn);
    bool caller_authed = (rctx && rctx->has_principal && rctx->principal.authenticated);
    if (auth_mode != TRIPI_AUTH_MODE_NONE && !caller_authed) {
        char min_buf[96];
        int n = snprintf(min_buf, sizeof(min_buf), "{\"status\":\"ok\",\"ready\":%s}",
                         lst.ready ? "true" : "false");
        if (n > 0 && (size_t)n < sizeof(min_buf)) {
            (void)send_http_json(conn, 200, "OK", min_buf, (size_t)n);
        } else {
            (void)send_http_json(conn, 200, "OK", "{\"status\":\"ok\",\"ready\":false}", 30u);
        }
        return;
    }

    double rss = 0, hwm = 0;
    tripi_proc_mem_mib(&rss, &hwm);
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
        ",\"supports_mongrelkv_attn_sculpt\":%s"
        ",\"supports_literal_hints\":%s"
        ",\"supports_per_request_lora_scale\":%s,\"lora_memory_scale\":%.4f,\"lora_plain_scale\":%.4f"
        ",\"vocab\":%d,\"has_npu\":%s,\"has_gpu_head\":%s"
        ",\"has_mtp\":%s,\"has_loopres\":%s,\"effective_nl\":%d,\"has_recall\":%s,\"recall_auto\":%s,\"recall_min_score\":%.2f,\"recall_corpus_stats\":%s,\"recall_bm25\":%s"
        ",\"recall_arbiter\":\"%s\",\"tool_parser\":\"%s\",\"multimodal_ready\":%s,\"vision_gpu_active\":%s"
        ",\"vpu_enabled\":%s,\"image_gen_ready\":%s,\"can_batch\":%s,\"effective_batch_cap\":%d"
        ",\"kv_mib\":%.2f,\"rss_mib\":%.2f,\"uptime_s\":%.1f"
        ",\"catalog_mode\":\"%s\",\"models_configured\":%zu,\"models_loaded\":%u"
        ",\"models_loading\":%u,\"models_faulted\":%u,\"active_leases\":%u"
        ",\"ram_budget_bytes\":%llu,\"ram_reserved_bytes\":%llu,\"device_reservations\":%u"
        ",\"admin_enabled\":%s,\"episodic_archive\":%s,\"mkkv_auto_route\":\"%s\""
        ",\"resolved_config\":%s",
        hs.primary_info.tmax,
        hs.primary_info.global_kv_window,
        hs.primary_info.global_kv_sinks,
        hs.primary_info.global_kv_ring,
        hs.primary_info.effective_context_window > 0 ? hs.primary_info.effective_context_window : hs.primary_info.tmax,
        hs.primary_info.has_fused_topk ? "true" : "false",
        (hs.primary_supports_mkkv ||
         (hs.primary_info.family == TRIPI_FAMILY_GEMMA4 && hs.primary_info.global_kv_ring > 0)) ? "true" : "false",
        hs.primary_supports_mkkv ? "true" : "false",
        hs.primary_supports_mkkv ? "true" : "false",
        hs.primary_supports_mkkv_kv_min_pos ? "true" : "false",
        hs.primary_supports_mkkv_kv_min_pos ? "true" : "false",
        (hs.primary_supports_mkkv_kv_min_pos &&
         !tripi_engine_info_is_muse_mkkv(&hs.primary_info)) ? "true" : "false",
        hs.primary_supports_mkkv_attn_sculpt ? "true" : "false",
        (hs.primary_info.family == TRIPI_FAMILY_GEMMA4 && (hs.primary_info.has_drafter || hs.primary_info.has_fused_topk)) ? "true" : "false",
        hs.primary_info.has_lora ? "true" : "false",
        (double)srv->lora_memory_scale,
        (double)srv->lora_plain_scale,
        hs.primary_info.vocab,
        hs.primary_info.has_npu ? "true" : "false",
        hs.primary_info.has_gpu_head ? "true" : "false",
        hs.primary_info.has_mtp ? "true" : "false",
        hs.primary_info.has_loopres ? "true" : "false",
        hs.primary_info.has_loopres ? hs.primary_info.loopres_effective_nl : hs.primary_info.nl,
        srv->recall ? "true" : "false",
        (srv->recall && srv->recall_auto) ? "true" : "false",
        srv->recall_min_score_explicit ? srv->recall_min_score : (srv->recall_auto ? TRIPI_RECALL_DEFAULT_MIN_SCORE : 0.0),
        (srv->recall && srv->recall_corpus_stats) ? "true" : "false",
        (srv->recall && tripi_recall_store_bm25_enabled(srv->recall)) ? "true" : "false",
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
    /* T2B-2 hybrid-state capability flags: true only for the matching loaded primary family
     * with both fingerprints configured. */
    {
        bool fp_ready = srv->has_model_fingerprint && srv->has_tokenizer_fingerprint;
        bool cascade_ok = fp_ready && hs.has_primary &&
                          hs.primary_info.family == TRIPI_FAMILY_NEMOTRON_H;
        bool qwen4_ok   = fp_ready && hs.has_primary &&
                          tripi_info_supports_q4_mhsp(&hs.primary_info);
        bool mhsp_v3_ok = qwen4_ok && hs.primary_info.family == TRIPI_FAMILY_MOE;
        tripi_jb_printf(&jb,
                        ",\"supports_cascade_hybrid_state\":%s,\"supports_qwen4_hybrid_state\":%s"
                        ",\"reports_hybrid_state_restored\":true,\"supports_hybrid_state_leases\":true"
                        ",\"supports_hybrid_state_mhsp_v3\":%s,\"supports_hybrid_state_renew\":true",
                        cascade_ok ? "true" : "false", qwen4_ok ? "true" : "false",
                        mhsp_v3_ok ? "true" : "false");
    }
    if (srv->has_model_fingerprint) {
        tripi_jb_puts(&jb, ",\"model_fingerprint\":");
        tripi_jb_cstr(&jb, srv->model_fingerprint);
    }
    if (srv->has_tokenizer_fingerprint) {
        tripi_jb_puts(&jb, ",\"tokenizer_fingerprint\":");
        tripi_jb_cstr(&jb, srv->tokenizer_fingerprint);
    }
    tripi_jb_putc(&jb, '}');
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

/* Phase 4.5 (R2): Convert TriPiAuthRecallScopePolicy -> TriPiRecallScope safely. */
static int server_recall_scope_from_policy(const TriPiAuthRecallScopePolicy *pol,
                                           TriPiRecallScope *out_scope) {
    if (!pol || !out_scope) return -1;
    if (pol->partition == TRIPI_AUTH_RECALL_PART_REPO) {
        *out_scope = tripi_recall_scope_repo();
        return 0;
    }
    if (pol->partition == TRIPI_AUTH_RECALL_PART_TENANT) {
        return tripi_recall_scope_init_tenant(out_scope, pol->tenant_id, pol->allow_repo_read);
    }
    return tripi_recall_scope_init_conversation(out_scope, pol->tenant_id, pol->conv_id, pol->allow_repo_read);
}

/* Phase 4.5 (R2): Parse optional scope fields from JSON body (supports both MCP nested
 * `scope: {mode, tenant_id, conv_id, allow_repo}` and top-level aliases) and resolve the
 * authoritative partition via tripi_auth_resolve_recall_scope() across ALL auth modes. */
static bool server_resolve_recall_scope_json(ServerState *srv,
                                             TriPiHttpConn *conn,
                                             const HttpReq *req,
                                             const TriPiJson *j_opt,
                                             TriPiAuthRecallOp op,
                                             bool default_allow_repo,
                                             TriPiRecallScope *out_scope,
                                             TriPiAuthPrincipal *out_princ_opt) {
    memset(out_scope, 0, sizeof(*out_scope));
    ServerReqCtx *rctx = server_current_req_ctx(conn);
    TriPiAuthPrincipal princ;
    memset(&princ, 0, sizeof(princ));
    princ.key_index    = UINT32_MAX;
    princ.tenant_index = UINT32_MAX;
    if (rctx && rctx->has_principal) {
        princ = rctx->principal;
    } else {
        princ.mode = tripi_auth_mode(&srv->auth);
    }
    if (out_princ_opt) *out_princ_opt = princ;

    const char *body_tenant = NULL;
    size_t      body_tenant_len = 0u;
    const char *conv_id = NULL;
    size_t      conv_id_len = 0u;
    const char *req_scope_mode = NULL;
    bool        allow_repo = default_allow_repo;

    if (j_opt && j_opt->type == TRIPI_JSON_OBJECT) {
        const TriPiJson *jscp = tripi_json_get(j_opt, "scope");
        if (jscp && jscp->type != TRIPI_JSON_NULL) {
            if (jscp->type != TRIPI_JSON_OBJECT) {
                (void)send_http_error_param(conn, 400, "Bad Request", "scope", "'scope' must be an object");
                return false;
            }
            const TriPiJson *jm = tripi_json_get(jscp, "mode");
            if (jm && jm->type == TRIPI_JSON_STRING && jm->v.str.s && jm->v.str.len > 0u) {
                req_scope_mode = jm->v.str.s;
            }
            const TriPiJson *jt = tripi_json_get(jscp, "tenant_id");
            if (jt && jt->type == TRIPI_JSON_STRING && jt->v.str.s && jt->v.str.len > 0u) {
                body_tenant     = jt->v.str.s;
                body_tenant_len = jt->v.str.len;
            }
            const TriPiJson *jc = tripi_json_get(jscp, "conv_id");
            if (!jc) jc = tripi_json_get(jscp, "conversation_id");
            if (jc && jc->type == TRIPI_JSON_STRING && jc->v.str.s && jc->v.str.len > 0u) {
                conv_id     = jc->v.str.s;
                conv_id_len = jc->v.str.len;
            }
            const TriPiJson *jar = tripi_json_get(jscp, "allow_repo");
            if (jar && jar->type == TRIPI_JSON_BOOL) {
                allow_repo = jar->v.b;
            }
        }
        /* Top-level convenience fields (checked for conflict against nested scope) */
        const TriPiJson *jt2 = tripi_json_get(j_opt, "tenant_id");
        if (jt2 && jt2->type == TRIPI_JSON_STRING && jt2->v.str.s && jt2->v.str.len > 0u) {
            if (body_tenant && (body_tenant_len != jt2->v.str.len || memcmp(body_tenant, jt2->v.str.s, body_tenant_len) != 0)) {
                (void)send_http_error_param(conn, 400, "Bad Request", "tenant_id", "conflicting tenant_id in body and scope");
                return false;
            }
            body_tenant     = jt2->v.str.s;
            body_tenant_len = jt2->v.str.len;
        }
        const TriPiJson *jc2 = tripi_json_get(j_opt, "conversation_id");
        if (!jc2) jc2 = tripi_json_get(j_opt, "conv_id");
        if (jc2 && jc2->type == TRIPI_JSON_STRING && jc2->v.str.s && jc2->v.str.len > 0u) {
            if (conv_id && (conv_id_len != jc2->v.str.len || memcmp(conv_id, jc2->v.str.s, conv_id_len) != 0)) {
                (void)send_http_error_param(conn, 400, "Bad Request", "conversation_id", "conflicting conversation_id in body and scope");
                return false;
            }
            conv_id     = jc2->v.str.s;
            conv_id_len = jc2->v.str.len;
        }
        if (!req_scope_mode) {
            const TriPiJson *jm2 = tripi_json_get(j_opt, "scope_mode");
            if (jm2 && jm2->type == TRIPI_JSON_STRING && jm2->v.str.s && jm2->v.str.len > 0u) {
                req_scope_mode = jm2->v.str.s;
            }
        }
        const TriPiJson *jar2 = tripi_json_get(j_opt, "allow_repo");
        if (jar2 && jar2->type == TRIPI_JSON_BOOL) {
            allow_repo = jar2->v.b;
        }
    }

    TriPiAuthRecallScopePolicy pol;
    int http_st = 403;
    char err[256] = {0};
    if (tripi_auth_resolve_recall_scope(&srv->auth, &princ, req, op,
                                        body_tenant, body_tenant_len,
                                        conv_id, conv_id_len,
                                        req_scope_mode, allow_repo,
                                        &pol, &http_st, err, sizeof(err)) != 0) {
        (void)send_http_error(conn, http_st, server_http_status_text(http_st),
                              err[0] ? err : "recall scope authorization denied");
        return false;
    }
    if (server_recall_scope_from_policy(&pol, out_scope) != 0) {
        (void)send_http_error(conn, 400, "Bad Request", "failed to construct validated recall scope");
        return false;
    }
    return true;
}

static void send_quota_denied_openai(TriPiHttpConn *conn, const TriPiAuthQuotaResult *qres);

static bool server_acquire_route_quota(ServerState *srv, TriPiHttpConn *conn,
                                       TriPiAuthRouteClass rclass, uint64_t reserved_tokens) {
    if (!srv || !conn) return true;
    ServerReqCtx *rctx = server_current_req_ctx(conn);
    if (!rctx || !rctx->has_principal) return true;
    TriPiAuthQuotaResult qres;
    memset(&qres, 0, sizeof(qres));
    if (tripi_auth_quota_acquire_for_route(&srv->auth, rclass, &rctx->principal,
                                           reserved_tokens, &rctx->quota_lease,
                                           &qres) != TRIPI_AUTH_QUOTA_OK) {
        send_quota_denied_openai(conn, &qres);
        return false;
    }
    return true;
}

static bool server_path_has_dotdot(const char *p) {
    if (!p) return false;
    const char *cur = p;
    while (*cur) {
        while (*cur == '/') cur++;
        if (!*cur) break;
        const char *seg = cur;
        while (*cur && *cur != '/') cur++;
        size_t slen = (size_t)(cur - seg);
        if (slen == 2u && seg[0] == '.' && seg[1] == '.') return true;
    }
    return false;
}

static void handle_recall_ingest(ServerState *srv, TriPiHttpConn *conn, const HttpReq *req) {
    if (!srv->recall) {
        (void)send_http_error(conn, 503, "Service Unavailable", "recall store not enabled (pass --recall-dir)");
        return;
    }
    if (!server_acquire_route_quota(srv, conn, TRIPI_AUTH_ROUTE_RECALL, 0ULL)) return;
    TriPiJson *j = server_json_parse_strict(req->body, req->body_len);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "invalid JSON body");
        return;
    }

    TriPiRecallScope scope;
    TriPiAuthPrincipal princ;
    if (!server_resolve_recall_scope_json(srv, conn, req, j, TRIPI_AUTH_RECALL_OP_INGEST,
                                          false, &scope, &princ)) {
        tripi_json_free(j);
        return;
    }

    const char *req_model = tripi_json_get_str(j, "model", NULL);
    const char *doc_id    = tripi_json_get_str(j, "doc_id", "doc");
    int chunk_chars       = (int)tripi_json_get_i64(j, "chunk_chars", 1200);
    int overlap_chars     = (int)tripi_json_get_i64(j, "overlap_chars", 200);

    /* Phase 4.3 (D7): Opt-in bounded PDF private conversation recall ingest */
    const TriPiJson *jpdf_b64 = tripi_json_get(j, "pdf_base64");
    if (!jpdf_b64) jpdf_b64 = tripi_json_get(j, "pdf_b64");
    const char *pdf_file_id   = tripi_json_get_str(j, "pdf_file_id", NULL);
    bool has_pdf = (jpdf_b64 && jpdf_b64->type == TRIPI_JSON_STRING && jpdf_b64->v.str.len > 0u) ||
                   (pdf_file_id && pdf_file_id[0]);

    if (has_pdf) {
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
        int n_chunks = 0;
        size_t n_pages = 0u;
        int phttp = 403;
        char perr[256] = {0};
        int prc = tripi_server_p4_ingest_pdf_recall(
            &srv->p4, &scope, &princ,
            (jpdf_b64 && jpdf_b64->type == TRIPI_JSON_STRING) ? jpdf_b64->v.str.s : NULL,
            (jpdf_b64 && jpdf_b64->type == TRIPI_JSON_STRING) ? jpdf_b64->v.str.len : 0u,
            pdf_file_id, doc_id, chunk_chars, overlap_chars,
            rt ? rt->tok : NULL, &n_chunks, &n_pages, &phttp, perr, sizeof(perr));
        double dt_ms = (tripi_mono_sec() - t0) * 1e3;
        if (mlease.active) (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_json_free(j);
        if (prc != 0) {
            (void)send_http_error(conn, phttp, server_http_status_text(phttp),
                                  perr[0] ? perr : "PDF recall ingest failed");
            return;
        }
        pthread_mutex_lock(&srv->stat_mu);
        srv->recall_ingests++;
        pthread_mutex_unlock(&srv->stat_mu);
        tripi_metrics_inc_recall_ingest(srv->metrics, 1u);

        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 256u);
        tripi_jb_printf(&jb,
            "{\"status\":\"ok\",\"chunks_ingested\":%d,\"pages_extracted\":%zu"
            ",\"total_chunks\":%llu,\"is_private\":true,\"ingest_ms\":%.2f}",
            n_chunks, n_pages,
            (unsigned long long)tripi_recall_plan_scope_chunk_count(srv->recall, &scope),
            dt_ms);
        (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
        tripi_jb_free(&jb);
        return;
    }

    const TriPiJson *jt = tripi_json_get(j, "text");
    if (!jt || jt->type != TRIPI_JSON_STRING || jt->v.str.len == 0) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "missing non-empty 'text' field");
        return;
    }
    if (tripi_recall_doc_id_has_reserved_ep(doc_id)) {
        tripi_json_free(j);
        (void)send_http_error(conn, 403, "Forbidden", "forged reserved 'ep::' doc_id prefix is forbidden");
        return;
    }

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

    bool is_priv = tripi_recall_scope_is_private(&scope);
    double t0 = tripi_mono_sec();
    /* R2 invariant: private scopes NEVER insert tokens into shared L2 Repo-PLD */
    int n_chunks = tripi_recall_plan_ingest_scoped(
        srv->recall, &scope, doc_id, jt->v.str.s, jt->v.str.len,
        rt ? rt->tok : NULL,
        (!is_priv && rt && rt->eng) ? tripi_engine_pld(rt->eng) : NULL,
        chunk_chars, overlap_chars);
    double dt_ms = (tripi_mono_sec() - t0) * 1e3;
    if (mlease.active) (void)tripi_server_models_release_lease(srv->models, &mlease);
    tripi_json_free(j);

    if (n_chunks == -EPERM) {
        (void)send_http_error(conn, 403, "Forbidden", "forged or forbidden recall doc_id");
        return;
    }
    if (n_chunks == -ENOSPC) {
        (void)send_http_error(conn, 507, "Insufficient Storage", "recall scope partition table full");
        return;
    }
    if (n_chunks < 0) {
        (void)send_http_error(conn, 500, "Internal Server Error", "recall ingest failed");
        return;
    }
    (void)tripi_recall_plan_sync_all(srv->recall);
    pthread_mutex_lock(&srv->stat_mu);
    srv->recall_ingests++;
    pthread_mutex_unlock(&srv->stat_mu);
    tripi_metrics_inc_recall_ingest(srv->metrics, 1u);

    char skey[TRIPI_RECALL_SCOPE_KEY_LEN] = {0};
    if (is_priv) (void)tripi_recall_scope_derive_key(&scope, skey);

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    tripi_jb_printf(&jb,
        "{\"status\":\"ok\",\"chunks_ingested\":%d,\"total_chunks\":%llu,\"is_private\":%s",
        n_chunks,
        (unsigned long long)tripi_recall_plan_scope_chunk_count(srv->recall, &scope),
        is_priv ? "true" : "false");
    if (skey[0]) {
        tripi_jb_puts(&jb, ",\"scope_key\":");
        tripi_jb_cstr(&jb, skey);
    }
    tripi_jb_printf(&jb, ",\"ingest_ms\":%.2f}", dt_ms);
    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void server_jb_append_recall_hit(TriPiJsonBuf *jb, const TriPiRecallHit *h) {
    tripi_jb_printf(jb, "{\"chunk_id\":%lld,\"pos_start\":%lld,\"pos_end\":%lld,\"doc_id\":",
                    (long long)h->chunk_id,
                    (long long)h->pos_start,
                    (long long)h->pos_end);
    tripi_jb_cstr(jb, h->doc_id);
    tripi_jb_printf(jb,
        ",\"src_byte_start\":%lld,\"src_byte_end\":%lld"
        ",\"src_char_start\":%lld,\"src_char_end\":%lld"
        ",\"src_line_start\":%d,\"src_line_end\":%d"
        ",\"is_private\":%s",
        (long long)h->src_byte_start, (long long)h->src_byte_end,
        (long long)h->src_char_start, (long long)h->src_char_end,
        h->src_line_start, h->src_line_end,
        h->is_private ? "true" : "false");
    if (h->scope_key[0]) {
        tripi_jb_puts(jb, ",\"scope_key\":");
        tripi_jb_cstr(jb, h->scope_key);
    }
    tripi_jb_puts(jb, ",\"text\":");
    tripi_jb_str(jb, h->text ? h->text : "", h->text_len);
    tripi_jb_putc(jb, '}');
}

static void server_jb_append_recall_span(TriPiJsonBuf *jb, const TriPiRecallSpan *sp) {
    tripi_jb_puts(jb, "{\"doc_id\":");
    tripi_jb_cstr(jb, sp->doc_id);
    tripi_jb_printf(jb,
        ",\"src_byte_start\":%lld,\"src_byte_end\":%lld"
        ",\"src_char_start\":%lld,\"src_char_end\":%lld"
        ",\"src_line_start\":%d,\"src_line_end\":%d,\"idf_score\":%.3f"
        ",\"best_rank\":%d,\"hit_count\":%d,\"is_private\":%s",
        (long long)sp->src_byte_start, (long long)sp->src_byte_end,
        (long long)sp->src_char_start, (long long)sp->src_char_end,
        sp->src_line_start, sp->src_line_end, sp->idf_score,
        sp->best_rank, sp->hit_count, sp->is_private ? "true" : "false");
    if (sp->scope_key[0]) {
        tripi_jb_puts(jb, ",\"scope_key\":");
        tripi_jb_cstr(jb, sp->scope_key);
    }
    tripi_jb_puts(jb, ",\"text\":");
    tripi_jb_str(jb, sp->text ? sp->text : "", sp->text_len);
    tripi_jb_putc(jb, '}');
}

static int32_t server_estimate_hits_tokens(const TriPiRecallHit *hits, int n_hits) {
    if (!hits || n_hits <= 0) return 0;
    size_t chars = 0u;
    for (int i = 0; i < n_hits; i++) {
        chars += hits[i].text_len + 32u;
    }
    int32_t toks = (int32_t)((chars + 2u) / 3u);
    return (toks > 0) ? toks : 1;
}

static void handle_recall_query(ServerState *srv, TriPiHttpConn *conn, const HttpReq *req) {
    if (!srv->recall) {
        (void)send_http_error(conn, 503, "Service Unavailable", "recall store not enabled (pass --recall-dir)");
        return;
    }
    if (!server_acquire_route_quota(srv, conn, TRIPI_AUTH_ROUTE_RECALL, 0ULL)) return;
    TriPiJson *j = server_json_parse_strict(req->body, req->body_len);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "invalid JSON body");
        return;
    }

    TriPiRecallScope scope;
    if (!server_resolve_recall_scope_json(srv, conn, req, j, TRIPI_AUTH_RECALL_OP_QUERY,
                                          false, &scope, NULL)) {
        tripi_json_free(j);
        return;
    }

    const TriPiJson *jq = tripi_json_get(j, "query");
    if (!jq || jq->type != TRIPI_JSON_STRING || jq->v.str.len == 0) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "missing non-empty 'query' field");
        return;
    }
    int top_k       = (int)tripi_json_get_i64(j, "top_k", srv->recall_top_k);
    if (top_k < 1) top_k = 1;
    if (top_k > 64) top_k = 64;
    bool allow_fm   = tripi_json_get_bool(j, "allow_fm", true);
    bool distill    = tripi_json_get_bool(j, "distill", false);
    bool want_corpus_stats = tripi_json_get_bool(j, "corpus_stats", false);
    if (want_corpus_stats && (!srv->recall_corpus_stats || !tripi_recall_store_corpus_stats_enabled(srv->recall))) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request",
                              "corpus_stats requires server opt-in (--recall-corpus-stats)");
        return;
    }
    int64_t raw_mc  = tripi_json_get_i64(j, "max_chars", 6000);
    size_t max_ch   = (raw_mc > 0 && raw_mc <= 65536) ? (size_t)raw_mc : 6000u;

    bool is_priv = tripi_recall_scope_is_private(&scope);
    TriPiRecallHit *ep_hits = NULL, *repo_hits = NULL;
    int n_ep = 0, n_repo = 0;
    double t0 = tripi_mono_sec();
    int rc = 0;

    if (is_priv) {
        if (srv->episodic) {
            rc = tripi_episodic_query_dual_scoped(
                srv->episodic, &scope, jq->v.str.s, jq->v.str.len,
                top_k, scope.allow_repo ? top_k : 0, allow_fm,
                &ep_hits, &n_ep, &repo_hits, &n_repo);
        } else {
            TriPiRecallScope priv_only = scope;
            priv_only.allow_repo = false;
            rc = tripi_recall_plan_query_scoped(
                srv->recall, &priv_only, jq->v.str.s, jq->v.str.len,
                top_k, allow_fm, &ep_hits, &n_ep);
            if (rc == 0 && scope.allow_repo) {
                (void)tripi_recall_store_query(
                    srv->recall, jq->v.str.s, jq->v.str.len,
                    top_k, allow_fm, &repo_hits, &n_repo);
            }
        }
    } else {
        rc = tripi_recall_store_query(srv->recall, jq->v.str.s, jq->v.str.len,
                                      top_k, allow_fm, &repo_hits, &n_repo);
    }
    double dt_ms = (tripi_mono_sec() - t0) * 1e3;

    if (rc != 0) {
        tripi_recall_hits_free(ep_hits, n_ep);
        tripi_recall_hits_free(repo_hits, n_repo);
        tripi_json_free(j);
        (void)send_http_error(conn, 500, "Internal Server Error", "recall query failed");
        return;
    }

    int total_hits = n_ep + n_repo;
    pthread_mutex_lock(&srv->stat_mu);
    srv->recall_queries++;
    pthread_mutex_unlock(&srv->stat_mu);
    tripi_metrics_observe_recall_query_duration(srv->metrics, dt_ms * 1e-3);
    tripi_metrics_inc_recall_query(srv->metrics, total_hits > 0, 0u);

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 1536u);
    tripi_jb_printf(&jb, "{\"query_ms\":%.3f,\"count\":%d,\"hits\":[", dt_ms, total_hits);
    int emitted = 0;
    for (int i = 0; i < n_ep; i++) {
        if (emitted++ > 0) tripi_jb_putc(&jb, ',');
        server_jb_append_recall_hit(&jb, &ep_hits[i]);
    }
    for (int i = 0; i < n_repo; i++) {
        if (emitted++ > 0) tripi_jb_putc(&jb, ',');
        server_jb_append_recall_hit(&jb, &repo_hits[i]);
    }
    tripi_jb_putc(&jb, ']');

    /* Adaptive 40/60 episodic/repo dual budget + rollover when distilling */
    if (is_priv) {
        int32_t total_toks = (int32_t)((max_ch + 2u) / 3u);
        if (total_toks < 1) total_toks = 1;
        TriPiRecallDualBudget db;
        (void)tripi_recall_split_dual_budget(
            total_toks, TRIPI_RECALL_DEFAULT_EPISODIC_PCT,
            server_estimate_hits_tokens(ep_hits, n_ep),
            server_estimate_hits_tokens(repo_hits, n_repo), &db);
        tripi_jb_printf(&jb,
            ",\"dual_budget\":{\"episodic_pct\":%d,\"total_budget_toks\":%d"
            ",\"episodic_budget_toks\":%d,\"repo_budget_toks\":%d"
            ",\"rollover_ep_to_repo\":%d,\"rollover_repo_to_ep\":%d}",
            (int)db.episodic_pct, (int)db.total_budget_toks,
            (int)db.episodic_budget_toks, (int)db.repo_budget_toks,
            (int)db.rollover_ep_to_repo, (int)db.rollover_repo_to_ep);

        if (distill && total_hits > 0) {
            TriPiRecallSpan *ep_sp = NULL, *rp_sp = NULL;
            int n_ep_sp = 0, n_rp_sp = 0;
            size_t ep_used_chars = 0u;
            if (n_ep > 0 && db.episodic_max_chars > 0u) {
                TriPiRecallScope priv_only = scope;
                priv_only.allow_repo = false;
                if (tripi_recall_plan_stitch_and_distill_scoped(
                        srv->recall, &priv_only, jq->v.str.s, jq->v.str.len,
                        ep_hits, n_ep, db.episodic_max_chars, &ep_sp, &n_ep_sp) == 0) {
                    for (int i = 0; i < n_ep_sp; i++) ep_used_chars += ep_sp[i].text_len;
                }
            }
            if (n_repo > 0 && db.repo_budget_toks > 0) {
                int32_t ep_used_toks = (int32_t)((ep_used_chars + 2u) / 3u);
                int32_t rp_toks = tripi_recall_budget_rollover_after_pack(
                    db.total_budget_toks, db.episodic_budget_toks, ep_used_toks, db.repo_base_toks);
                size_t rp_max_ch = (rp_toks > 0) ? (size_t)rp_toks * 3u : db.repo_max_chars;
                if (rp_max_ch > max_ch) rp_max_ch = max_ch;
                (void)tripi_recall_stitch_and_distill(
                    srv->recall, jq->v.str.s, jq->v.str.len,
                    repo_hits, n_repo, rp_max_ch, &rp_sp, &n_rp_sp);
            }
            tripi_jb_puts(&jb, ",\"spans\":[");
            int semit = 0;
            for (int i = 0; i < n_ep_sp; i++) {
                if (semit++ > 0) tripi_jb_putc(&jb, ',');
                server_jb_append_recall_span(&jb, &ep_sp[i]);
            }
            for (int i = 0; i < n_rp_sp; i++) {
                if (semit++ > 0) tripi_jb_putc(&jb, ',');
                server_jb_append_recall_span(&jb, &rp_sp[i]);
            }
            tripi_jb_putc(&jb, ']');
            tripi_recall_spans_free(ep_sp, n_ep_sp);
            tripi_recall_spans_free(rp_sp, n_rp_sp);
        }
    } else if (distill && n_repo > 0) {
        TriPiRecallSpan *spans = NULL;
        int n_spans = 0;
        if (tripi_recall_stitch_and_distill(srv->recall, jq->v.str.s, jq->v.str.len,
                                            repo_hits, n_repo, max_ch, &spans, &n_spans) == 0) {
            tripi_jb_puts(&jb, ",\"spans\":[");
            for (int i = 0; i < n_spans; i++) {
                if (i > 0) tripi_jb_putc(&jb, ',');
                server_jb_append_recall_span(&jb, &spans[i]);
            }
            tripi_jb_putc(&jb, ']');
            tripi_recall_spans_free(spans, n_spans);
        }
    }

    if (want_corpus_stats) {
        int64_t raw_sk = tripi_json_get_i64(j, "corpus_stats_top_k", 10);
        if (raw_sk < 1) raw_sk = 1;
        if (raw_sk > 64) raw_sk = 64;
        bool cs_inc_num   = tripi_json_get_bool(j, "corpus_stats_include_numeric", false);
        bool cs_exc_stop  = tripi_json_get_bool(j, "corpus_stats_exclude_stopwords", true);
        int64_t cs_minlen = tripi_json_get_i64(j, "corpus_stats_min_len", 2);
        if (cs_minlen < 1) cs_minlen = 1;
        if (cs_minlen > 32) cs_minlen = 32;
        TriPiRecallCorpusStatsResult cstats;
        memset(&cstats, 0, sizeof(cstats));
        if (tripi_recall_store_query_corpus_stats(
                srv->recall, is_priv ? &scope : NULL, (size_t)raw_sk,
                cs_inc_num, cs_exc_stop, (size_t)cs_minlen, &cstats) == 0) {
            tripi_jb_printf(&jb,
                ",\"corpus_stats\":{\"mode\":\"%s\",\"distinct_from_llm_aggregation\":true"
                ",\"source\":\"tripi_stats_top_terms\",\"total_terms\":%llu,\"distinct_terms\":%llu"
                ",\"exclude_stopwords\":%s,\"include_numeric\":%s,\"min_len\":%zu,\"top_terms\":[",
                cstats.mode[0] ? cstats.mode : TRIPI_RECALL_CORPUS_STATS_MODE,
                (unsigned long long)cstats.total_terms,
                (unsigned long long)cstats.distinct_terms,
                cstats.exclude_stopwords ? "true" : "false",
                cstats.include_numeric ? "true" : "false",
                cstats.min_len);
            for (size_t ci = 0u; ci < cstats.count; ci++) {
                if (ci > 0u) tripi_jb_putc(&jb, ',');
                tripi_jb_puts(&jb, "{\"term\":");
                tripi_jb_cstr(&jb, cstats.terms[ci].term ? cstats.terms[ci].term : "");
                tripi_jb_printf(&jb, ",\"freq\":%llu}", (unsigned long long)cstats.terms[ci].freq);
            }
            tripi_jb_puts(&jb, "]}");
        }
        tripi_recall_corpus_stats_result_free(&cstats);
    }

    tripi_jb_putc(&jb, '}');
    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
    tripi_recall_hits_free(ep_hits, n_ep);
    tripi_recall_hits_free(repo_hits, n_repo);
    tripi_json_free(j);
}

static void handle_recall_compress(ServerState *srv, TriPiHttpConn *conn, const HttpReq *req) {
    if (!srv->archive) {
        (void)send_http_error(conn, 503, "Service Unavailable", "tool output archive not initialized");
        return;
    }
    if (!server_acquire_route_quota(srv, conn, TRIPI_AUTH_ROUTE_RECALL, 0ULL)) return;
    TriPiJson *j = server_json_parse_strict(req->body, req->body_len);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "invalid JSON body");
        return;
    }
    TriPiRecallScope scope;
    if (!server_resolve_recall_scope_json(srv, conn, req, j, TRIPI_AUTH_RECALL_OP_COMPRESS,
                                          false, &scope, NULL)) {
        tripi_json_free(j);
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
    if (tripi_recall_doc_id_has_reserved_ep(tool_name)) {
        tripi_json_free(j);
        (void)send_http_error(conn, 403, "Forbidden", "forged reserved 'ep::' tool_name prefix is forbidden");
        return;
    }

    TriPiToolCompressOptions copts;
    memset(&copts, 0, sizeof(copts));
    const TriPiJson *jmode = tripi_json_get(j, "mode");
    if (jmode && jmode->type != TRIPI_JSON_NULL) {
        const char *ms = NULL;
        if (!json_str_clean(jmode, &ms, NULL) ||
            tripi_tool_compress_mode_parse(ms, &copts.mode) != 0) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "mode",
                                        "mode must be 'summary' or 'stage0_stub'");
            return;
        }
    }
    const TriPiJson *jobs = tripi_json_get(j, "obs_type");
    if (jobs && jobs->type != TRIPI_JSON_NULL) {
        const char *os = NULL;
        if (!json_str_clean(jobs, &os, NULL) ||
            tripi_tool_obs_type_parse(os, &copts.obs_type) != 0) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "obs_type",
                                        "obs_type must be 'auto', 's'/'search', 'r'/'read', 't'/'test', 'e'/'edit', or 'x'/'exec'");
            return;
        }
    }
    const TriPiJson *jinval = tripi_json_get(j, "invalidation_class");
    if (jinval && jinval->type != TRIPI_JSON_NULL) {
        const char *is = NULL;
        if (!json_str_clean(jinval, &is, NULL) ||
            tripi_tool_inval_class_parse(is, &copts.invalidation_class) != 0) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "invalidation_class",
                                        "invalidation_class must be 'auto', 'ephemeral_snapshot', or 'persistent_workspace'");
            return;
        }
    }
    const TriPiJson *jfstub = tripi_json_get(j, "force_stub");
    if (jfstub && jfstub->type != TRIPI_JSON_NULL) {
        if (jfstub->type != TRIPI_JSON_BOOL) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "force_stub",
                                        "force_stub must be a boolean");
            return;
        }
        copts.force_stub_below_threshold = jfstub->v.b;
    }
    const TriPiJson *jspath = tripi_json_get(j, "source_path");
    if (jspath && jspath->type != TRIPI_JSON_NULL) {
        const char *sp = NULL;
        size_t sp_len = 0u;
        bool sp_ok = (json_str_clean(jspath, &sp, &sp_len) &&
                      sp_len <= TRIPI_TOOL_SOURCE_PATH_MAX_LEN);
        for (size_t k = 0u; sp_ok && k < sp_len; k++) {
            unsigned char c = (unsigned char)sp[k];
            if (c <= 0x20u || c >= 0x7Fu || c == ']') sp_ok = false;
        }
        if (!sp_ok) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "source_path",
                                        "source_path must be a clean ASCII path <= 127 bytes without whitespace or ']'");
            return;
        }
        copts.source_path_opt = sp;
    }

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

    bool is_priv = tripi_recall_scope_is_private(&scope);
    TriPiToolCompressResult res;
    int rc = tripi_tool_archive_compress_scoped_ex(
        srv->archive, &scope,
        ingest_recall ? srv->recall : NULL,
        rt ? rt->tok : NULL,
        (!is_priv && rt && rt->eng) ? tripi_engine_pld(rt->eng) : NULL,
        tool_name, query, jt->v.str.s, jt->v.str.len, &copts, &res);
    if (mlease.active) (void)tripi_server_models_release_lease(srv->models, &mlease);
    tripi_json_free(j);

    if (rc == -EPERM) {
        (void)send_http_error(conn, 403, "Forbidden", "forbidden tool archive scope or name");
        return;
    }
    if (rc == -EINVAL) {
        (void)send_http_error(conn, 400, "Bad Request", "invalid tool archive compression parameter");
        return;
    }
    if (rc == -E2BIG) {
        (void)send_http_error(conn, 413, "Payload Too Large", "tool output exceeds archive byte capacity");
        return;
    }
    if (rc != 0) {
        (void)send_http_error(conn, 500, "Internal Server Error", "tool output compression failed");
        return;
    }
    if (ingest_recall && srv->recall && res.ingested_chunks > 0) {
        (void)tripi_recall_plan_sync_all(srv->recall);
    }
    pthread_mutex_lock(&srv->stat_mu);
    srv->recall_compresses++;
    pthread_mutex_unlock(&srv->stat_mu);
    tripi_metrics_inc_recall_compress(srv->metrics, 1u);

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, res.compressed_bytes + 640u);
    tripi_jb_puts(&jb, "{\"archive_id\":");
    tripi_jb_cstr(&jb, res.archive_id);
    tripi_jb_puts(&jb, ",\"tool_name\":");
    tripi_jb_cstr(&jb, res.tool_name);
    tripi_jb_printf(&jb,
        ",\"mode\":\"%s\",\"obs_type\":\"%c\",\"obs_type_name\":\"%s\""
        ",\"invalidation_class\":\"%s\",\"repo_gen\":%llu",
        tripi_tool_compress_mode_name(res.mode),
        res.obs_type_tag,
        tripi_tool_obs_type_name(res.obs_type),
        tripi_tool_inval_class_name(res.invalidation_class),
        (unsigned long long)res.repo_gen);
    if (res.source_path[0]) {
        tripi_jb_puts(&jb, ",\"source_path\":");
        tripi_jb_cstr(&jb, res.source_path);
    }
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
    if (!srv->archive) {
        (void)send_http_error(conn, 503, "Service Unavailable", "tool output archive not initialized");
        return;
    }
    if (!server_acquire_route_quota(srv, conn, TRIPI_AUTH_ROUTE_RECALL, 0ULL)) return;
    TriPiJson *j = server_json_parse_strict(req->body, req->body_len);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "invalid JSON body");
        return;
    }
    TriPiRecallScope scope;
    if (!server_resolve_recall_scope_json(srv, conn, req, j, TRIPI_AUTH_RECALL_OP_RANGE,
                                          false, &scope, NULL)) {
        tripi_json_free(j);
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
    int rc = tripi_tool_archive_range_scoped(srv->archive, &scope, archive_id, start_line, end_line, &res);
    tripi_json_free(j);

    if (rc == -ENOENT) {
        (void)send_http_error(conn, 404, "Not Found", "archive_id not found or evicted");
        return;
    }
    if (rc == -EPERM) {
        (void)send_http_error(conn, 403, "Forbidden", "archive_id belongs to a different scope");
        return;
    }
    if (rc != 0) {
        (void)send_http_error(conn, 500, "Internal Server Error", "archive range lookup failed");
        return;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, res.text_len + 640u);
    tripi_jb_puts(&jb, "{\"archive_id\":");
    tripi_jb_cstr(&jb, res.archive_id);
    tripi_jb_printf(&jb,
        ",\"obs_type\":\"%c\",\"obs_type_name\":\"%s\""
        ",\"invalidation_class\":\"%s\",\"repo_gen\":%llu",
        res.obs_type_tag,
        tripi_tool_obs_type_name(res.obs_type),
        tripi_tool_inval_class_name(res.invalidation_class),
        (unsigned long long)res.repo_gen);
    if (res.source_path[0]) {
        tripi_jb_puts(&jb, ",\"source_path\":");
        tripi_jb_cstr(&jb, res.source_path);
    }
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
    if (!srv->recall) {
        (void)send_http_error(conn, 503, "Service Unavailable", "recall store not enabled (pass --recall-dir or --index-dir)");
        return;
    }
    TriPiJson *j = NULL;
    if (req->body && req->body_len > 0u) {
        j = server_json_parse_strict(req->body, req->body_len);
        if (!j || j->type != TRIPI_JSON_OBJECT) {
            tripi_json_free(j);
            (void)send_http_error(conn, 400, "Bad Request", "invalid JSON body");
            return;
        }
    }
    TriPiRecallScope scope;
    if (!server_resolve_recall_scope_json(srv, conn, req, j, TRIPI_AUTH_RECALL_OP_REINDEX,
                                          true, &scope, NULL)) {
        tripi_json_free(j);
        return;
    }

    const char *req_model = j ? tripi_json_get_str(j, "model", NULL) : NULL;
    const TriPiJson *jpath = j ? tripi_json_get(j, "path") : NULL;
    const char *req_path = NULL;
    size_t req_path_len = 0u;
    if (jpath && jpath->type != TRIPI_JSON_NULL) {
        if (!json_str_clean(jpath, &req_path, &req_path_len)) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "path",
                                        "reindex 'path' must be a clean string without embedded NUL bytes");
            return;
        }
    }
    bool overwrite = j ? tripi_json_get_bool(j, "overwrite", false) : false;

    /* S1: Fail closed unless --index-dir is configured and target canonicalizes inside it. */
    if (srv->recall_index_dir[0] == '\0') {
        tripi_json_free(j);
        (void)send_http_error(conn, 403, "Forbidden",
                              "recall reindex is disabled until --index-dir is configured");
        return;
    }
    char real_root[PATH_MAX];
    if (tripi_recall_path_within_root(srv->recall_index_dir, NULL,
                                      real_root, sizeof(real_root)) != 0) {
        tripi_json_free(j);
        (void)send_http_error(conn, 403, "Forbidden",
                              "configured --index-dir could not be canonicalized");
        return;
    }
    size_t root_len = strlen(real_root);

    char real_target[PATH_MAX];
    if (req_path && req_path_len > 0u) {
        if (strchr(req_path, '\\') != NULL || server_path_has_dotdot(req_path)) {
            tripi_json_free(j);
            (void)send_http_error(conn, 403, "Forbidden",
                                  "reindex 'path' traversal outside --index-dir is forbidden");
            return;
        }
        int prc = tripi_recall_path_within_root(real_root, req_path,
                                                real_target, sizeof(real_target));
        if (prc != 0) {
            bool outside_abs = (req_path[0] == '/' &&
                                !(strcmp(req_path, real_root) == 0 ||
                                  (strncmp(req_path, real_root, root_len) == 0 &&
                                   (root_len == 1u ? req_path[0] == '/' : req_path[root_len] == '/'))));
            tripi_json_free(j);
            if (prc == -ENAMETOOLONG) {
                (void)send_http_error(conn, 400, "Bad Request", "reindex 'path' exceeds PATH_MAX");
            } else if (prc == -EACCES || outside_abs) {
                (void)send_http_error(conn, 403, "Forbidden",
                                      "reindex 'path' escapes configured --index-dir");
            } else {
                (void)send_http_error(conn, 400, "Bad Request",
                                      "failed to resolve reindex 'path' inside --index-dir");
            }
            return;
        }
    } else {
        snprintf(real_target, sizeof(real_target), "%s", real_root);
    }

    /* S1 (#300): tripi_recall_store_index_path() prunes all manifest entries not seen during the walk,
     * so pruning on a subdirectory would wipe the rest of the repo index. Default prune=true only on
     * full --index-dir root, default prune=false on subpaths, and reject explicit prune=true on subpaths. */
    const bool is_full_root = (strcmp(real_target, real_root) == 0);
    const TriPiJson *jprune = j ? tripi_json_get(j, "prune") : NULL;
    if (!is_full_root && jprune && jprune->type == TRIPI_JSON_BOOL && tripi_json_get_bool(j, "prune", false)) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "prune",
                                    "prune=true requires reindexing the full --index-dir root");
        return;
    }
    bool prune = is_full_root ? (j ? tripi_json_get_bool(j, "prune", true) : true) : false;

    char inval_prefix[TRIPI_TOOL_SOURCE_PATH_MAX_LEN + 1u];
    inval_prefix[0] = '\0';
    const TriPiJson *jip = j ? tripi_json_get(j, "invalidate_path_prefix") : NULL;
    if (jip && jip->type != TRIPI_JSON_NULL) {
        const char *ip = NULL;
        size_t ip_len = 0u;
        bool ip_ok = (json_str_clean(jip, &ip, &ip_len) &&
                      ip_len <= TRIPI_TOOL_SOURCE_PATH_MAX_LEN);
        for (size_t k = 0u; ip_ok && k < ip_len; k++) {
            unsigned char c = (unsigned char)ip[k];
            if (c <= 0x20u || c >= 0x7Fu || c == ']') ip_ok = false;
        }
        if (!ip_ok) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "invalidate_path_prefix",
                                        "invalidate_path_prefix must be a clean ASCII path <= 127 bytes without whitespace or ']'");
            return;
        }
        if (ip_len > 0u) memcpy(inval_prefix, ip, ip_len + 1u);
    }

    char path_copy[PATH_MAX];
    snprintf(path_copy, sizeof(path_copy), "%s", real_target);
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
    /* V2 + C-E4: Root-anchored reindex preserves exact root-relative doc_ids on subpaths
     * and decouples prune_missing from incremental (!overwrite) on full-root walks. */
    int rc = tripi_recall_plan_reindex_scoped_under_root(
        srv->recall, &scope, real_root, path_copy,
        rt ? rt->tok : NULL,
        (rt && rt->eng) ? tripi_engine_pld(rt->eng) : NULL,
        1200, 200, 1024u * 1024u,
        !overwrite, prune, false, &ist);
    if (mlease.active) (void)tripi_server_models_release_lease(srv->models, &mlease);
    if (rc == -EPERM) {
        (void)send_http_error(conn, 403, "Forbidden", "reindex is permitted only on trusted repo scope");
        return;
    }
    if (rc != 0) {
        /* C-E2: Surface storage/sync errors as 507/500 instead of collapsing to 400/200. */
        if (rc == -ENOSPC) {
            (void)send_http_error(conn, 507, "Insufficient Storage",
                                  "failed to persist recall index (no space left on device)");
        } else if (rc == -ENOENT || rc == -ENOTDIR || rc == -EINVAL || rc == -ENAMETOOLONG) {
            (void)send_http_error(conn, 400, "Bad Request",
                                  "failed to index path (check path exists)");
        } else {
            (void)send_http_error(conn, 500, "Internal Server Error",
                                  "failed to index or sync recall store");
        }
        return;
    }

    int invalidated_persistent = 0;
    uint64_t archive_repo_gen = 0u;
    const char *ipref = inval_prefix[0] ? inval_prefix : NULL;
    int inv_rc = 0;
    if (srv->episodic) {
        inv_rc = tripi_episodic_on_repo_reindex(srv->episodic, ipref, &archive_repo_gen);
        if (inv_rc >= 0) invalidated_persistent = inv_rc;
    } else if (srv->archive) {
        inv_rc = tripi_tool_archive_invalidate_persistent_ex(
            srv->archive, ipref, srv->recall, &archive_repo_gen);
        if (inv_rc >= 0) invalidated_persistent = inv_rc;
    }
    if (inv_rc < 0) {
        if (inv_rc == -ENOSPC) {
            (void)send_http_error(conn, 507, "Insufficient Storage",
                                  "failed to invalidate persistent tool archive (no space left)");
        } else {
            (void)send_http_error(conn, 500, "Internal Server Error",
                                  "failed to invalidate persistent tool archive after reindex");
        }
        return;
    }
    if (srv->recall && (invalidated_persistent > 0 || srv->archive != NULL)) {
        int sync_rc = tripi_recall_plan_sync_all(srv->recall);
        if (sync_rc != 0) {
            if (sync_rc == -ENOSPC) {
                (void)send_http_error(conn, 507, "Insufficient Storage",
                                      "failed to sync recall store after archive invalidation (no space left)");
            } else {
                (void)send_http_error(conn, 500, "Internal Server Error",
                                      "failed to sync recall store after archive invalidation");
            }
            return;
        }
    }

    pthread_mutex_lock(&srv->stat_mu);
    srv->recall_ingests += ist.files_indexed;
    pthread_mutex_unlock(&srv->stat_mu);
    if (ist.files_indexed > 0u) tripi_metrics_inc_recall_ingest(srv->metrics, ist.files_indexed);

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512u);
    tripi_jb_puts(&jb, "{\"status\":\"ok\",\"path\":");
    tripi_jb_cstr(&jb, path_copy);
    tripi_jb_printf(&jb,
        ",\"files_scanned\":%llu,\"files_indexed\":%llu,\"files_unchanged\":%llu"
        ",\"files_deleted\":%llu,\"files_skipped\":%llu"
        ",\"chunks_indexed\":%llu,\"bytes_indexed\":%llu"
        ",\"total_chunks\":%llu,\"elapsed_ms\":%.2f"
        ",\"invalidated_persistent_tool_entries\":%d,\"archive_repo_gen\":%llu}",
        (unsigned long long)ist.files_scanned,
        (unsigned long long)ist.files_indexed,
        (unsigned long long)ist.files_unchanged,
        (unsigned long long)ist.files_deleted,
        (unsigned long long)ist.files_skipped,
        (unsigned long long)ist.chunks_indexed,
        (unsigned long long)ist.bytes_indexed,
        (unsigned long long)tripi_recall_store_chunk_count(srv->recall),
        ist.elapsed_ms,
        invalidated_persistent,
        (unsigned long long)archive_repo_gen);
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
    bool              disable_vision_cache;
    int               skip_media_items;
} MmPrepExclCtx;

static int mm_prepare_excl_fn(void *p) {
    MmPrepExclCtx *c = (MmPrepExclCtx *)p;
    if (c->skip_media_items > 0) {
        if (!tripi_mm_prepare_messages_tail) {
            if (c->err && c->err_cap > 0u) snprintf(c->err, c->err_cap, "multimodal suffix helper unavailable");
            return -ENOTSUP;
        }
        return tripi_mm_prepare_messages_tail(c->mm, c->jmsgs, c->H,
                                              c->disable_vision_cache, c->skip_media_items,
                                              c->mprep, c->err, c->err_cap);
    }
    if (tripi_mm_prepare_messages_ex) {
        return tripi_mm_prepare_messages_ex(c->mm, c->jmsgs, c->H,
                                            c->disable_vision_cache,
                                            c->mprep, c->err, c->err_cap);
    }
    return tripi_mm_prepare_messages(c->mm, c->jmsgs, c->H, c->mprep, c->err, c->err_cap);
}

static int server_run_mm_prepare(TriPiModelRuntime *rt, const TriPiJson *jmsgs,
                                 bool disable_vision_cache, int skip_media_items,
                                 TriPiMmPrepared *mprep, char *mm_err, size_t mm_err_cap) {
    MmPrepExclCtx mctx_mm;
    memset(&mctx_mm, 0, sizeof(mctx_mm));
    mctx_mm.mm                   = rt->mm;
    mctx_mm.jmsgs                = jmsgs;
    mctx_mm.H                    = rt->info.H;
    mctx_mm.mprep                = mprep;
    mctx_mm.err                  = mm_err;
    mctx_mm.err_cap              = mm_err_cap;
    mctx_mm.disable_vision_cache = disable_vision_cache;
    mctx_mm.skip_media_items     = skip_media_items;

    const char *mm_conc_env = getenv("TRIPI_MM_CONCURRENT");
    bool allow_mm_conc = (!rt->info.has_gpu_head) &&
                         (!mm_conc_env || !mm_conc_env[0] || atoi(mm_conc_env) != 0);
    if (allow_mm_conc) {
#ifdef __linux__
        cpu_set_t saved_mm_aff;
        bool repinned_mm = false;
        const TriPiCpuTopo *topo = tripi_cpu_topo();
        if (topo->valid &&
            pthread_getaffinity_np(pthread_self(), sizeof(saved_mm_aff), &saved_mm_aff) == 0) {
            cpu_set_t big_aff;
            CPU_ZERO(&big_aff);
            if (topo->host >= 0 && topo->host < CPU_SETSIZE) CPU_SET(topo->host, &big_aff);
            for (int bi = 0; bi < 7; bi++) {
                if (topo->workers[bi] >= 0 && topo->workers[bi] < CPU_SETSIZE) {
                    CPU_SET(topo->workers[bi], &big_aff);
                }
            }
            if (CPU_COUNT(&big_aff) > 0 &&
                pthread_setaffinity_np(pthread_self(), sizeof(big_aff), &big_aff) == 0) {
                repinned_mm = true;
            }
        }
#endif
        pthread_mutex_lock(&rt->mm_mu);
        int mrc = mm_prepare_excl_fn(&mctx_mm);
        pthread_mutex_unlock(&rt->mm_mu);
#ifdef __linux__
        if (repinned_mm) {
            (void)pthread_setaffinity_np(pthread_self(), sizeof(saved_mm_aff), &saved_mm_aff);
        }
#endif
        return mrc;
    }
    return tripi_scheduler_run_exclusive(rt->sched, mm_prepare_excl_fn, &mctx_mm);
}

static bool server_resolve_minicpm_mrope_sec(const TriPiGguf *gguf, int32_t out_sec[3]) {
    if (!out_sec) return false;
    out_sec[0] = 11; out_sec[1] = 11; out_sec[2] = 10;
    if (!gguf) return true;
    int64_t rot_dim = tripi_gguf_arch_i64(gguf, "rope.dimension_count", 0);
    if (rot_dim <= 0) rot_dim = tripi_gguf_arch_i64(gguf, "attention.key_length", 0);
    int64_t half_lim = (rot_dim > 0) ? (rot_dim / 2) : 256;
    if (half_lim > 256) half_lim = 256;
    if (half_lim <= 0) return false;
    const TriPiGgufKv *ks = tripi_gguf_arch_kv(gguf, "rope.dimension_sections");
    if (ks) {
        if (ks->vtype != TRIPI_GGUF_TYPE_ARRAY || ks->v.arr.count < 3u) return false;
        int64_t s0 = tripi_gguf_arr_i64(&ks->v.arr, 0);
        int64_t s1 = tripi_gguf_arr_i64(&ks->v.arr, 1);
        int64_t s2 = tripi_gguf_arr_i64(&ks->v.arr, 2);
        if (s0 <= 0 || s1 <= 0 || s2 <= 0 ||
            s0 > half_lim || s1 > half_lim || s2 > half_lim ||
            s0 + s1 + s2 > half_lim) {
            return false;
        }
        out_sec[0] = (int32_t)s0;
        out_sec[1] = (int32_t)s1;
        out_sec[2] = (int32_t)s2;
        return true;
    }
    return ((int64_t)out_sec[0] + (int64_t)out_sec[1] + (int64_t)out_sec[2] <= half_lim);
}

/* Verify that concatenating tok_hist[n_pos - 1] with suffix_text does NOT cause BPE
 * token merging across the prefix/suffix seam (Suite 3 Audit §1.3 / §2.4 Guard B). */
static bool server_hybrid_boundary_bpe_clean(
    const TriPiTokenizer *tok, int32_t last_prefix_tok,
    const char *suffix_text, size_t suffix_len,
    const int32_t *suffix_ids, int32_t n_suffix
) {
    if (tripi_mm_boundary_bpe_clean) {
        return tripi_mm_boundary_bpe_clean(tok, last_prefix_tok, suffix_text, suffix_len, suffix_ids, n_suffix);
    }
    if (!tok || last_prefix_tok < 0 || !suffix_text || suffix_len == 0u || !suffix_ids || n_suffix <= 0) {
        return false;
    }
    size_t last_len = 0u;
    char *last_dec = tripi_tok_decode(tok, &last_prefix_tok, 1, false, &last_len);
    if (!last_dec || last_len == 0u) {
        free(last_dec);
        return false;
    }
    char *comb = (char *)malloc(last_len + suffix_len + 1u);
    if (!comb) {
        free(last_dec);
        return false;
    }
    memcpy(comb, last_dec, last_len);
    memcpy(comb + last_len, suffix_text, suffix_len);
    comb[last_len + suffix_len] = '\0';
    free(last_dec);

    int32_t *comb_ids = NULL;
    int32_t n_comb = tripi_tok_encode(tok, comb, last_len + suffix_len, 0, true, &comb_ids);
    free(comb);
    bool ok = (n_comb == 1 + n_suffix && comb_ids != NULL &&
               comb_ids[0] == last_prefix_tok &&
               memcmp(comb_ids + 1, suffix_ids, (size_t)n_suffix * sizeof(int32_t)) == 0);
    free(comb_ids);
    return ok;
}

/* Build a pure-string JSON messages array cloning leading system/developer messages and
 * setting the final user message content to `final_user_content`. */
static TriPiJson *server_hybrid_build_sentinel_msgs(
    const TriPiChatMessage *msgs, int n_msgs,
    const char *final_user_content, size_t final_user_len
) {
    if (!msgs || n_msgs <= 0 || !final_user_content) return NULL;
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, final_user_len + 256u);
    tripi_jb_putc(&jb, '[');
    for (int i = 0; i < n_msgs; i++) {
        if (i > 0) tripi_jb_putc(&jb, ',');
        const char *role = (msgs[i].role && msgs[i].role[0]) ? msgs[i].role : "user";
        tripi_jb_puts(&jb, "{\"role\":");
        tripi_jb_cstr(&jb, role);
        tripi_jb_puts(&jb, ",\"content\":");
        if (i == n_msgs - 1) {
            tripi_jb_str(&jb, final_user_content, final_user_len);
        } else {
            tripi_jb_cstr(&jb, msgs[i].content ? msgs[i].content : "");
        }
        tripi_jb_putc(&jb, '}');
    }
    tripi_jb_putc(&jb, ']');
    TriPiJson *out = jb.buf ? tripi_json_parse(jb.buf, jb.len) : NULL;
    tripi_jb_free(&jb);
    return out;
}

/* Extract plain text from a single user message (string or array of text parts joined by '\n'). */
static char *server_hybrid_extract_user_text(const TriPiJson *msg, size_t *out_len) {
    if (out_len) *out_len = 0u;
    if (!msg || msg->type != TRIPI_JSON_OBJECT) return NULL;
    const TriPiJson *jc = tripi_json_get(msg, "content");
    if (!jc) return NULL;
    if (jc->type == TRIPI_JSON_STRING && jc->v.str.s) {
        char *cp = (char *)malloc(jc->v.str.len + 1u);
        if (!cp) return NULL;
        memcpy(cp, jc->v.str.s, jc->v.str.len);
        cp[jc->v.str.len] = '\0';
        if (out_len) *out_len = jc->v.str.len;
        return cp;
    }
    if (jc->type == TRIPI_JSON_ARRAY) {
        TriPiJsonBuf sb;
        tripi_jb_init(&sb, 128u);
        int parts = 0;
        for (size_t k = 0u; k < jc->v.arr.len; k++) {
            const TriPiJson *it = jc->v.arr.items[k];
            if (!it || it->type != TRIPI_JSON_OBJECT) continue;
            const char *ty = tripi_json_get_str(it, "type", "");
            if (strcmp(ty, "text") != 0 && strcmp(ty, "input_text") != 0) {
                tripi_jb_free(&sb);
                return NULL;
            }
            const TriPiJson *jt = tripi_json_get(it, "text");
            if (jt && jt->type == TRIPI_JSON_STRING && jt->v.str.len > 0u) {
                if (parts > 0) tripi_jb_putc(&sb, '\n');
                tripi_jb_raw(&sb, jt->v.str.s, jt->v.str.len);
                parts++;
            }
        }
        if (out_len) *out_len = sb.len;
        return sb.buf;
    }
    return NULL;
}

/* Prepare multimodal MHSP v3 suffix-only / full-media-match / sequential-extension prompt.
 * Replaces prep->prompt_ids (and optionally prep->prompt_embeds / prompt_mrope_pos) in-place
 * so existing cleanup paths free all resources cleanly. Returns 0 on success, -1 on error. */
static int server_hybrid_prepare_mm_v3_restore(
    ServerState *srv,
    TriPiModelRuntime *rt,
    const TriPiPromptModelCtx *pmctx,
    const TriPiPromptRequest *base_preq,
    const char *eff_tenant,
    const char *hs_hdl,
    const TriPiHybridPageInfo *hs_page_info,
    const TriPiHybridEnvelope *hs_env,
    bool hs_suffix_mode,
    bool hs_extend_media,
    bool disable_vision_cache,
    TriPiMmPrepared *mprep,
    TriPiPromptPrepared *prep,
    char *err,
    size_t err_cap
) {
    static const char k_suf_sent[] = "__TRIPI_MM_SUF_SENTINEL_V3__";
    const size_t k_suf_sent_len = sizeof(k_suf_sent) - 1u;

    if (!srv || !srv->hybrid_cache || !rt || !rt->tok || !rt->eng || !pmctx || !base_preq ||
        !base_preq->jmsgs || base_preq->jmsgs->type != TRIPI_JSON_ARRAY ||
        !hs_page_info || !hs_env || !mprep || !prep) {
        snprintf(err, err_cap, "invalid arguments preparing MHSP v3 multimodal restore");
        return -1;
    }
    if (!tripi_info_supports_q4_mhsp(&rt->info) || rt->info.family != TRIPI_FAMILY_MOE) {
        snprintf(err, err_cap, "multimodal MHSP v3 restore requires a TriPiV4Moe GDN/Full-Attn model");
        return -1;
    }
    if (!tripi_q4_mhsp_read_tok_hist) {
        snprintf(err, err_cap, "MHSP v3 tok_hist reader unavailable");
        return -1;
    }

    /* 1. Acquire immutable page ref, verify generation, and extract verified tok_hist[0..n_pos). */
    TriPiHybridPageInfo now_info;
    TriPiHybridEnvelope now_env;
    memset(&now_info, 0, sizeof(now_info));
    memset(&now_env, 0, sizeof(now_env));
    TriPiHybridPageRef *href = tripi_hybrid_cache_acquire(srv->hybrid_cache, eff_tenant, hs_hdl,
                                                          &now_info, &now_env);
    if (!href || tripi_hybrid_ref_len(href) == 0u || now_info.generation != hs_page_info->generation) {
        if (href) tripi_hybrid_cache_release(srv->hybrid_cache, href);
        snprintf(err, err_cap, "hybrid-state page handle was revoked or replaced for tenant");
        return -1;
    }
    const uint32_t n_pos = now_env.n_pos;
    if (n_pos == 0u || n_pos >= (uint32_t)rt->info.tmax) {
        tripi_hybrid_cache_release(srv->hybrid_cache, href);
        snprintf(err, err_cap, "MHSP v3 page n_pos out of bounds for served tmax");
        return -1;
    }
    int32_t *tok_hist = (int32_t *)malloc((size_t)n_pos * sizeof(int32_t));
    if (!tok_hist) {
        tripi_hybrid_cache_release(srv->hybrid_cache, href);
        snprintf(err, err_cap, "out of memory reading MHSP v3 prefix token history");
        return -1;
    }
    char th_err[192] = {0};
    uint32_t got_n_pos = 0u;
    int th_rc = tripi_q4_mhsp_read_tok_hist(tripi_hybrid_ref_blob(href), tripi_hybrid_ref_len(href),
                                            tok_hist, n_pos, &got_n_pos, th_err, sizeof(th_err));
    tripi_hybrid_cache_release(srv->hybrid_cache, href);
    if (th_rc != 0 || got_n_pos != n_pos) {
        free(tok_hist);
        snprintf(err, err_cap, "%s", th_err[0] ? th_err : "failed to extract MHSP v3 tok_hist");
        return -1;
    }

    /* 2. Inspect messages: optional leading system/developer + final user message. */
    const TriPiJson *jmsgs = base_preq->jmsgs;
    const size_t nm = jmsgs->v.arr.len;
    if (nm == 0u) {
        free(tok_hist);
        snprintf(err, err_cap, "messages array must not be empty");
        return -1;
    }
    for (size_t i = 0u; i + 1u < nm; i++) {
        const TriPiJson *m = jmsgs->v.arr.items[i];
        const char *role = (m && m->type == TRIPI_JSON_OBJECT) ? tripi_json_get_str(m, "role", "") : "";
        if (strcmp(role, "system") != 0 && strcmp(role, "developer") != 0) {
            free(tok_hist);
            snprintf(err, err_cap, "MHSP v3 multimodal restore only allows leading system/developer messages before final user message");
            return -1;
        }
    }
    const TriPiJson *last_msg = jmsgs->v.arr.items[nm - 1u];
    const char *last_role = (last_msg && last_msg->type == TRIPI_JSON_OBJECT)
                          ? tripi_json_get_str(last_msg, "role", "") : "";
    if (strcmp(last_role, "user") != 0) {
        free(tok_hist);
        snprintf(err, err_cap, "MHSP v3 multimodal restore requires final message role to be 'user'");
        return -1;
    }

    const bool req_has_media = tripi_mm_messages_have_media(jmsgs);
    bool do_extend_media = false;
    TriPiJson *sent_jmsgs = NULL;

    if (hs_suffix_mode) {
        if (req_has_media) {
            free(tok_hist);
            snprintf(err, err_cap, "hybrid_state_suffix_mode expects text-only messages without media");
            return -1;
        }
        size_t q_len = 0u;
        char *q_text = server_hybrid_extract_user_text(last_msg, &q_len);
        if (!q_text || q_len == 0u) {
            free(q_text);
            free(tok_hist);
            snprintf(err, err_cap, "hybrid_state_suffix_mode requires non-empty user question text");
            return -1;
        }
        char *sent_user = (char *)malloc(k_suf_sent_len + q_len + 1u);
        if (!sent_user) {
            free(q_text);
            free(tok_hist);
            snprintf(err, err_cap, "out of memory building suffix prompt");
            return -1;
        }
        memcpy(sent_user, k_suf_sent, k_suf_sent_len);
        memcpy(sent_user + k_suf_sent_len, q_text, q_len);
        sent_user[k_suf_sent_len + q_len] = '\0';
        free(q_text);

        TriPiChatMessage *cmsgs = (TriPiChatMessage *)calloc(nm, sizeof(TriPiChatMessage));
        if (!cmsgs) {
            free(sent_user);
            free(tok_hist);
            snprintf(err, err_cap, "out of memory building suffix messages");
            return -1;
        }
        for (size_t i = 0u; i + 1u < nm; i++) {
            const TriPiJson *m = jmsgs->v.arr.items[i];
            cmsgs[i].role    = tripi_json_get_str(m, "role", "system");
            cmsgs[i].content = tripi_json_get_str(m, "content", "");
        }
        cmsgs[nm - 1u].role    = "user";
        cmsgs[nm - 1u].content = sent_user;
        sent_jmsgs = server_hybrid_build_sentinel_msgs(cmsgs, (int)nm, sent_user, k_suf_sent_len + q_len);
        free(cmsgs);
        free(sent_user);
    } else {
        if (!req_has_media) {
            free(tok_hist);
            snprintf(err, err_cap, "multimodal MHSP v3 page requires hybrid_state_suffix_mode: true or matching media items");
            return -1;
        }
        if (!rt->mm || !tripi_mm_compute_messages_media_digest) {
            free(tok_hist);
            snprintf(err, err_cap, "selected model has no --mmproj vision projector for media_digest verification");
            return -1;
        }
        const int prefix_imgs = (int)now_env.mm_meta.next_image_idx;
        uint8_t req_dig[TRIPI_SHA256_BYTES];
        int n_checked = 0, total_media = 0;
        char derr[256] = {0};
        if (tripi_mm_compute_messages_media_digest(rt->mm, jmsgs, prefix_imgs, req_dig,
                                                   &n_checked, &total_media, derr, sizeof(derr)) != 0) {
            free(tok_hist);
            snprintf(err, err_cap, "%s", derr[0] ? derr : "failed to verify request media_digest");
            return -1;
        }
        if (n_checked != prefix_imgs || !tripi_hybrid_ct_eq32(req_dig, now_env.mm_meta.media_digest)) {
            free(tok_hist);
            snprintf(err, err_cap, "request media_digest does not match hybrid-state page envelope");
            return -1;
        }
        if (total_media < prefix_imgs) {
            free(tok_hist);
            snprintf(err, err_cap, "request has fewer media items than hybrid-state page prefix");
            return -1;
        }
        if (total_media > prefix_imgs) {
            if (!hs_extend_media) {
                free(tok_hist);
                snprintf(err, err_cap, "request has extra media items beyond hybrid-state page; set hybrid_state_extend_media: true");
                return -1;
            }
            if (total_media > (int)TRIPI_HYBRID_MM_MAX_IMAGES) {
                free(tok_hist);
                snprintf(err, err_cap, "total media items exceed maximum (%u)", TRIPI_HYBRID_MM_MAX_IMAGES);
                return -1;
            }
            do_extend_media = true;
        }

        /* Prepare ONLY the tail after the `prefix_imgs` prefix images (zero ViT on full-media match;
         * encodes ONLY the new trailing image(s) when `do_extend_media == true`). */
        char mm_err[256] = {0};
        if (server_run_mm_prepare(rt, jmsgs, disable_vision_cache, prefix_imgs,
                                  mprep, mm_err, sizeof(mm_err)) != 0) {
            tripi_mm_prepared_free(mprep);
            free(tok_hist);
            snprintf(err, err_cap, "%s", mm_err[0] ? mm_err : "multimodal tail preparation failed");
            return -1;
        }
        if (mprep->n_messages <= 0) {
            tripi_mm_prepared_free(mprep);
            free(tok_hist);
            snprintf(err, err_cap, "empty prepared tail messages");
            return -1;
        }
        const char *tail_u = mprep->text_msgs[mprep->n_messages - 1].content;
        size_t tail_u_len = tail_u ? strlen(tail_u) : 0u;
        if (tail_u_len == 0u) {
            tripi_mm_prepared_free(mprep);
            free(tok_hist);
            snprintf(err, err_cap, "multimodal hybrid restore requires non-empty trailing question or extension media");
            return -1;
        }
        char *sent_user = (char *)malloc(k_suf_sent_len + tail_u_len + 1u);
        if (!sent_user) {
            tripi_mm_prepared_free(mprep);
            free(tok_hist);
            snprintf(err, err_cap, "out of memory building multimodal suffix");
            return -1;
        }
        memcpy(sent_user, k_suf_sent, k_suf_sent_len);
        memcpy(sent_user + k_suf_sent_len, tail_u, tail_u_len);
        sent_user[k_suf_sent_len + tail_u_len] = '\0';
        sent_jmsgs = server_hybrid_build_sentinel_msgs(mprep->text_msgs, mprep->n_messages,
                                                       sent_user, k_suf_sent_len + tail_u_len);
        free(sent_user);
    }

    if (!sent_jmsgs) {
        free(tok_hist);
        snprintf(err, err_cap, "failed to construct sentinel messages for MHSP v3 restore");
        return -1;
    }

    /* 3. Render sentinel prompt via the exact model chat template (enable_thinking = false). */
    TriPiPromptRequest spreq = *base_preq;
    spreq.jmsgs                    = sent_jmsgs;
    spreq.precomputed_mm           = NULL;
    spreq.enable_thinking          = false;
    spreq.enable_thinking_explicit = true;
    spreq.has_hybrid_state         = true;
    spreq.disable_prefix_reuse     = true;
    spreq.use_recall_explicit      = true;
    spreq.use_recall               = false;
    spreq.prefix_cache             = NULL;
    spreq.enforce_context_limit    = false;

    char perr[256] = {0};
    int prc = tripi_prompt_prepare(pmctx, &spreq, prep, perr, sizeof(perr));
    tripi_json_free(sent_jmsgs);
    if (prc != 0 || !prep->rendered_prompt || prep->rendered_len == 0u) {
        tripi_prompt_prepared_free(prep);
        free(tok_hist);
        snprintf(err, err_cap, "%s", perr[0] ? perr : "failed to render MHSP v3 suffix template");
        return -1;
    }

    size_t sent_end = 0u;
    if (tripi_hybrid_locate_unique(prep->rendered_prompt, prep->rendered_len,
                                   k_suf_sent, k_suf_sent_len, &sent_end) != 0 ||
        sent_end < k_suf_sent_len || sent_end >= prep->rendered_len) {
        tripi_prompt_prepared_free(prep);
        free(tok_hist);
        snprintf(err, err_cap, "could not isolate unique user-turn boundary in rendered chat template");
        return -1;
    }
    const size_t sent_pos = sent_end - k_suf_sent_len;
    const char  *suf_str  = prep->rendered_prompt + sent_end;
    const size_t suf_len  = prep->rendered_len - sent_end;

    /* 4. System-prompt / chat-template prefix check against tok_hist[0..n_pre). */
    int eff_add_bos = (base_preq->add_bos >= -1) ? base_preq->add_bos : pmctx->default_add_bos;
    if (sent_pos > 0u) {
        int32_t *pre_ids = NULL;
        int32_t n_pre = tripi_tok_encode(rt->tok, prep->rendered_prompt, sent_pos, eff_add_bos, true, &pre_ids);
        bool pre_ok = (n_pre > 0 && (uint32_t)n_pre < n_pos && pre_ids != NULL &&
                       memcmp(pre_ids, tok_hist, (size_t)n_pre * sizeof(int32_t)) == 0);
        free(pre_ids);
        if (!pre_ok) {
            tripi_prompt_prepared_free(prep);
            free(tok_hist);
            snprintf(err, err_cap, "system prompt or chat template prefix does not match captured MHSP v3 page");
            return -1;
        }
    }

    /* 5. Tokenize (or splice + Canvas M-RoPE) suffix, enforce Boundary Guards A & B, assemble full buffers. */
    int32_t *suf_ids    = NULL;
    float   *suf_embeds = NULL;
    int32_t  n_suf      = 0;
    int32_t *suf_mpos   = NULL;
    int32_t  final_mdelta = now_env.mm_meta.mrope_delta;

    if (do_extend_media && mprep->has_media) {
        if (!tripi_mm_splice_prompt_from_idx || !tripi_mm_compute_canvas_mrope_ex) {
            tripi_prompt_prepared_free(prep);
            free(tok_hist);
            snprintf(err, err_cap, "multimodal extension splice/M-RoPE helpers unavailable");
            return -1;
        }
        char serr[256] = {0};
        if (tripi_mm_splice_prompt_from_idx(
                rt->info.arch, tripi_engine_gguf(rt->eng), rt->tok,
                suf_str, suf_len, mprep, 0 /* add_bos=0 */,
                (int)now_env.mm_meta.next_image_idx,
                rt->info.H, rt->info.tmax - (int)n_pos,
                &suf_ids, &suf_embeds, &n_suf, serr, sizeof(serr)) != 0 ||
            !suf_ids || !suf_embeds || n_suf <= 0) {
            free(suf_ids);
            free(suf_embeds);
            tripi_prompt_prepared_free(prep);
            free(tok_hist);
            snprintf(err, err_cap, "%s", serr[0] ? serr : "failed to splice extended media suffix");
            return -1;
        }
        /* Guard A: first suffix token MUST NOT be a Canvas M-RoPE gap marker. */
        if (tripi_mm_is_minicpm_gap_marker && tripi_mm_is_minicpm_gap_marker(rt->tok, suf_ids[0])) {
            free(suf_ids);
            free(suf_embeds);
            tripi_prompt_prepared_free(prep);
            free(tok_hist);
            snprintf(err, err_cap, "extended media suffix starts with a Canvas M-RoPE gap marker token");
            return -1;
        }
        /* Guard B: if non-marker text precedes the first new media marker, verify zero BPE merge. */
        const char *first_mk = strstr(suf_str, mprep->markers[0]);
        if (first_mk && first_mk > suf_str) {
            size_t lead_len = (size_t)(first_mk - suf_str);
            int32_t *lead_ids = NULL;
            int32_t n_lead = tripi_tok_encode(rt->tok, suf_str, lead_len, 0, true, &lead_ids);
            bool bpe_ok = (n_lead > 0 && lead_ids != NULL &&
                           server_hybrid_boundary_bpe_clean(rt->tok, tok_hist[n_pos - 1u],
                                                            suf_str, lead_len, lead_ids, n_lead));
            free(lead_ids);
            if (!bpe_ok) {
                free(suf_ids);
                free(suf_embeds);
                tripi_prompt_prepared_free(prep);
                free(tok_hist);
                snprintf(err, err_cap, "extended suffix causes BPE merge with captured prefix boundary token");
                return -1;
            }
        }
        int32_t start_logical = (int32_t)n_pos + now_env.mm_meta.mrope_delta;
        if (start_logical < 0 ||
            tripi_mm_compute_canvas_mrope_ex(rt->tok, mprep, suf_ids, n_suf,
                                             start_logical, (int32_t)n_pos,
                                             &suf_mpos, &final_mdelta, NULL) != 0 ||
            !suf_mpos) {
            free(suf_mpos);
            free(suf_ids);
            free(suf_embeds);
            tripi_prompt_prepared_free(prep);
            free(tok_hist);
            snprintf(err, err_cap, "failed to compute extended Canvas M-RoPE positions");
            return -1;
        }
    } else {
        n_suf = tripi_tok_encode(rt->tok, suf_str, suf_len, 0, true, &suf_ids);
        if (n_suf <= 0 || !suf_ids) {
            free(suf_ids);
            tripi_prompt_prepared_free(prep);
            free(tok_hist);
            snprintf(err, err_cap, "failed to tokenize question suffix");
            return -1;
        }
        /* Guard A: first suffix token MUST NOT be a Canvas M-RoPE gap marker. */
        if (tripi_mm_is_minicpm_gap_marker && tripi_mm_is_minicpm_gap_marker(rt->tok, suf_ids[0])) {
            free(suf_ids);
            tripi_prompt_prepared_free(prep);
            free(tok_hist);
            snprintf(err, err_cap, "suffix starts with a Canvas M-RoPE gap marker token");
            return -1;
        }
        /* Guard B: no leading-newline BPE merge with tok_hist[n_pos - 1]. */
        if (!server_hybrid_boundary_bpe_clean(rt->tok, tok_hist[n_pos - 1u],
                                              suf_str, suf_len, suf_ids, n_suf)) {
            free(suf_ids);
            tripi_prompt_prepared_free(prep);
            free(tok_hist);
            snprintf(err, err_cap, "suffix boundary causes BPE token merge with captured prefix");
            return -1;
        }
    }

    const int64_t n_total64 = (int64_t)n_pos + (int64_t)n_suf;
    if (n_total64 <= (int64_t)n_pos || n_total64 >= (int64_t)rt->info.tmax) {
        free(suf_mpos);
        free(suf_ids);
        free(suf_embeds);
        tripi_prompt_prepared_free(prep);
        free(tok_hist);
        snprintf(err, err_cap, "combined prefix + suffix length (%lld) exceeds model tmax (%d)",
                 (long long)n_total64, rt->info.tmax);
        return -1;
    }
    const int32_t n_total = (int32_t)n_total64;

    int32_t *full_ids = (int32_t *)malloc((size_t)n_total * sizeof(int32_t));
    float   *full_emb = NULL;
    int32_t *full_mpos = NULL;
    if (!full_ids) {
        free(suf_mpos); free(suf_ids); free(suf_embeds);
        tripi_prompt_prepared_free(prep);
        free(tok_hist);
        snprintf(err, err_cap, "out of memory assembling MHSP v3 prompt_ids");
        return -1;
    }
    memcpy(full_ids, tok_hist, (size_t)n_pos * sizeof(int32_t));
    memcpy(full_ids + n_pos, suf_ids, (size_t)n_suf * sizeof(int32_t));

    if (suf_embeds && suf_mpos) {
        full_emb  = (float   *)calloc((size_t)n_total * (size_t)rt->info.H, sizeof(float));
        full_mpos = (int32_t *)calloc(3u * (size_t)n_total, sizeof(int32_t));
        if (!full_emb || !full_mpos) {
            free(full_emb); free(full_mpos); free(full_ids);
            free(suf_mpos); free(suf_ids); free(suf_embeds);
            tripi_prompt_prepared_free(prep);
            free(tok_hist);
            snprintf(err, err_cap, "out of memory assembling extended multimodal embeddings/M-RoPE");
            return -1;
        }
        memcpy(full_emb + (size_t)n_pos * (size_t)rt->info.H, suf_embeds,
               (size_t)n_suf * (size_t)rt->info.H * sizeof(float));
        for (size_t d = 0u; d < 3u; d++) {
            memcpy(full_mpos + d * (size_t)n_total + (size_t)n_pos,
                   suf_mpos  + d * (size_t)n_suf,
                   (size_t)n_suf * sizeof(int32_t));
        }
    }

    free(tok_hist);
    free(suf_ids);
    free(suf_embeds);
    free(suf_mpos);

    free(prep->prompt_ids);
    free(prep->prompt_embeds);
    free(prep->prompt_mrope_pos);
    prep->prompt_ids       = full_ids;
    prep->prompt_embeds    = full_emb;
    prep->prompt_mrope_pos = full_mpos;
    prep->n_prompt         = n_total;
    prep->base_prompt_tokens = n_total;
    prep->prefix_len       = 0;
    prep->tail_len         = n_total;
    if (full_mpos) {
        prep->has_mrope           = true;
        prep->prompt_mrope_delta  = final_mdelta;
        prep->prompt_mrope_sec[0] = (int32_t)now_env.mm_meta.mrope_sec[0];
        prep->prompt_mrope_sec[1] = (int32_t)now_env.mm_meta.mrope_sec[1];
        prep->prompt_mrope_sec[2] = (int32_t)now_env.mm_meta.mrope_sec[2];
    } else {
        prep->has_mrope = false;
    }
    if (rt->info.tmax > 0 && prep->clamped_max_new > 0 && n_total + prep->clamped_max_new > rt->info.tmax) {
        prep->clamped_max_new = rt->info.tmax - n_total;
        if (prep->clamped_max_new < 1) prep->clamped_max_new = 1;
    }
    return 0;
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

    TriPiJson *body = server_json_parse_strict(req->body, req->body_len);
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
    bool want_url = (resp_fmt && strcmp(resp_fmt, "url") == 0);
    if (resp_fmt && strcmp(resp_fmt, "b64_json") != 0 && !want_url) {
        tripi_json_free(body);
        (void)send_http_error_param(conn, 400, "Bad Request", "response_format",
                                    "response_format must be 'b64_json' or 'url'");
        return;
    }
    if (want_url && !srv->p4.artifacts) {
        tripi_json_free(body);
        (void)send_http_error_param(conn, 400, "Bad Request", "response_format",
                                    "response_format='url' requires --artifacts-dir");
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

    if (want_url) {
        TriPiArtifactInfo img_info;
        memset(&img_info, 0, sizeof(img_info));
        int pub_http = 500;
        char pub_err[256] = {0};
        const TriPiAuthPrincipal *princ = (rctx && rctx->has_principal) ? &rctx->principal : NULL;
        if (tripi_server_p4_publish_image_url(&srv->p4, princ, png_buf, png_len,
                                              gcfg.width, gcfg.height, &img_info,
                                              &pub_http, pub_err, sizeof(pub_err)) != 0) {
            free(png_buf);
            pthread_mutex_lock(&srv->stat_mu);
            srv->req_err++;
            pthread_mutex_unlock(&srv->stat_mu);
            (void)send_http_error(conn, pub_http >= 400 ? pub_http : 500,
                                  server_http_status_text(pub_http),
                                  pub_err[0] ? pub_err : "failed to publish image artifact");
            return;
        }
        free(png_buf);
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 512u);
        if (tripi_artifact_format_image_url_response(&img_info, &jb) != 0) {
            tripi_jb_free(&jb);
            (void)send_http_error(conn, 500, "Internal Server Error", "failed to format image URL response");
            return;
        }
        pthread_mutex_lock(&srv->stat_mu);
        srv->req_ok++;
        pthread_mutex_unlock(&srv->stat_mu);
        (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
        tripi_jb_free(&jb);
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

    TriPiJson *j = server_json_parse_strict(req->body, req->body_len);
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

    int http_st = 500;
    TriPiJsonBuf out_jb;
    tripi_jb_init(&out_jb, 1024u);
    TriPiEmbedStatus est = TRIPI_EMBED_ERR_UNSUPPORTED_MODEL;
    if (rt->role == TRIPI_MODEL_ROLE_EMBED) {
        const char *ten = (rctx && rctx->has_principal && rctx->principal.tenant_id[0])
                        ? rctx->principal.tenant_id : "default";
        est = tripi_server_p4_handle_contextual_embed_openai(
            rt, ten, eff_body, eff_len, &http_st, &out_jb);
    } else {
        TriPiEmbedRole erole = (rt->role == TRIPI_MODEL_ROLE_EMBED_STATIC && rt->embed_static != NULL)
                             ? TRIPI_EMBED_ROLE_STATIC : TRIPI_EMBED_ROLE_NONE;
        est = tripi_embed_handle_openai_json(
            rt->embed_static, rt->model_id, erole, false,
            eff_body, eff_len, &http_st, &out_jb);
    }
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
    TriPiRecallScope          scope;
    bool                      has_private_scope;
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

    /* Opt-in programmatic lexical corpus statistics (--recall-corpus-stats, default OFF).
     * Distinct from LLM-only aggregation: queries tripi_stats_top_terms() in libtripi_recall. */
    if (srv->recall_corpus_stats && tripi_recall_store_corpus_stats_enabled(srv->recall)) {
        size_t stats_k = 10u;
        if (tripi_recall_query_wants_corpus_stats(query_text, query_len, &stats_k)) {
            double qt0 = tripi_mono_sec();
            TriPiRecallCorpusStatsResult cstats;
            memset(&cstats, 0, sizeof(cstats));
            int crc = tripi_recall_store_query_corpus_stats(
                srv->recall, c->has_private_scope ? &c->scope : NULL,
                stats_k, false, true, 2u, &cstats);
            double query_ms = (tripi_mono_sec() - qt0) * 1e3;
            if (crc == 0 && cstats.count > 0u) {
                char *merged = NULL;
                size_t merged_len = 0u;
                char src_csv[256] = {0};
                size_t eff_mc = (dyn_max_chars > 0u) ? dyn_max_chars : 2048u;
                if (tripi_recall_pack_corpus_stats_turn(
                        &cstats, query_text, query_len, eff_mc, max_prompt_toks,
                        count_toks_fn, count_ctx, &merged, &merged_len,
                        src_csv, sizeof(src_csv)) == 0 && merged && merged_len > 0u) {
                    pthread_mutex_lock(&srv->stat_mu);
                    srv->recall_queries++;
                    if (c->auto_triggered) srv->recall_auto_injects++;
                    pthread_mutex_unlock(&srv->stat_mu);

                    c->rres->injected              = true;
                    c->rres->top_score             = 100.0;
                    c->rres->query_ms              = query_ms;
                    c->rres->corpus_stats_used     = true;
                    c->rres->corpus_total_terms    = cstats.total_terms;
                    c->rres->corpus_distinct_terms = cstats.distinct_terms;
                    snprintf(c->rres->sources_csv, sizeof(c->rres->sources_csv), "%s", src_csv);
                    c->rres->decision.injected          = true;
                    c->rres->decision.top_score         = 100.0;
                    c->rres->decision.measured_query_ms = query_ms;
                    snprintf(c->rres->decision.sources_csv,
                             sizeof(c->rres->decision.sources_csv), "%s", src_csv);

                    tripi_metrics_observe_recall_query_duration(srv->metrics, query_ms * 1e-3);
                    tripi_metrics_inc_recall_query(srv->metrics, true, 0u);
                    if (out_top_score) *out_top_score = 100.0;
                    if (out_injected) *out_injected = true;
                    if (out_merged_turn) *out_merged_turn = merged;
                    else free(merged);
                    if (out_merged_len) *out_merged_len = merged_len;
                    if (out_sources_csv && sources_cap > 0u) {
                        snprintf(out_sources_csv, sources_cap, "%s", src_csv);
                    }
                    tripi_recall_corpus_stats_result_free(&cstats);
                    return 0;
                }
                free(merged);
            }
            tripi_recall_corpus_stats_result_free(&cstats);
        }
    }

    /* Phase 4.5 (R2+R3): Scoped dual episodic/repo readback with adaptive 40/60 budget + rollover */
    if (c->has_private_scope) {
        TriPiRecallHit *ep_hits = NULL, *repo_hits = NULL;
        int n_ep = 0, n_repo = 0;
        double qt0 = tripi_mono_sec();
        int qrc = 0;
        if (srv->episodic) {
            qrc = tripi_episodic_query_dual_scoped(
                srv->episodic, &c->scope, query_text, query_len,
                srv->recall_top_k, c->scope.allow_repo ? srv->recall_top_k : 0, true,
                &ep_hits, &n_ep, &repo_hits, &n_repo);
        } else {
            TriPiRecallScope priv_only = c->scope;
            priv_only.allow_repo = false;
            qrc = tripi_recall_plan_query_scoped(
                srv->recall, &priv_only, query_text, query_len,
                srv->recall_top_k, true, &ep_hits, &n_ep);
            if (qrc == 0 && c->scope.allow_repo) {
                (void)tripi_recall_store_query(
                    srv->recall, query_text, query_len,
                    srv->recall_top_k, true, &repo_hits, &n_repo);
            }
        }
        double query_ms = (tripi_mono_sec() - qt0) * 1e3;

        pthread_mutex_lock(&srv->stat_mu);
        srv->recall_queries++;
        pthread_mutex_unlock(&srv->stat_mu);

        double top_sc = 0.0;
        for (int i = 0; i < n_ep; i++) {
            if (ep_hits[i].relevance_score > top_sc) top_sc = ep_hits[i].relevance_score;
        }
        for (int i = 0; i < n_repo; i++) {
            if (repo_hits[i].relevance_score > top_sc) top_sc = repo_hits[i].relevance_score;
        }

        double min_sc = (c->auto_triggered && !c->use_recall_explicit)
                      ? srv->recall_min_score : 0.0;
        bool pass_score = (qrc == 0 && (n_ep + n_repo) > 0 &&
                           (!c->auto_triggered || top_sc >= min_sc || n_ep > 0));
        char *merged = NULL;
        size_t merged_len = 0u;
        char src_csv[256] = {0};

        if (pass_score) {
            int32_t base_toks = count_toks_fn ? count_toks_fn(query_text, query_len, count_ctx) : 1;
            if (base_toks < 1) base_toks = 1;
            int32_t tmax    = c->rt ? c->rt->info.tmax : 4096;
            int32_t eff_ctx = c->rt ? c->rt->info.effective_context_window : 4096;
            int32_t max_new = (c->max_new > 0) ? c->max_new : 128;

            TriPiRecallDualBudget db;
            int32_t tot = tripi_recall_compute_dual_budget(
                tmax, eff_ctx, base_toks, max_new, TRIPI_RECALL_DEFAULT_EPISODIC_PCT,
                server_estimate_hits_tokens(ep_hits, n_ep),
                server_estimate_hits_tokens(repo_hits, n_repo), &db);
            if (tot > 0) {
                (void)tripi_recall_pack_dual_user_turn_scoped(
                    srv->recall, &c->scope, query_text, query_len,
                    ep_hits, n_ep, repo_hits, n_repo, &db,
                    count_toks_fn, count_ctx, &merged, &merged_len,
                    src_csv, sizeof(src_csv), NULL, NULL);
            }
        }
        tripi_recall_hits_free(ep_hits, n_ep);
        tripi_recall_hits_free(repo_hits, n_repo);

        bool did_inj = (merged != NULL && merged_len > 0u);
        c->rres->injected  = did_inj;
        c->rres->top_score = top_sc;
        c->rres->query_ms  = query_ms;
        snprintf(c->rres->sources_csv, sizeof(c->rres->sources_csv), "%s", src_csv);
        c->rres->decision.injected          = did_inj;
        c->rres->decision.top_score         = top_sc;
        c->rres->decision.measured_query_ms = query_ms;
        snprintf(c->rres->decision.sources_csv, sizeof(c->rres->decision.sources_csv), "%s", src_csv);

        tripi_metrics_observe_recall_query_duration(srv->metrics, query_ms * 1e-3);
        tripi_metrics_inc_recall_query(srv->metrics, did_inj, 0u);
        if (c->auto_triggered) {
            pthread_mutex_lock(&srv->stat_mu);
            if (did_inj) srv->recall_auto_injects++;
            else         srv->recall_auto_skips++;
            pthread_mutex_unlock(&srv->stat_mu);
        }

        if (out_top_score) *out_top_score = top_sc;
        if (did_inj) {
            if (out_injected) *out_injected = true;
            if (out_merged_turn) *out_merged_turn = merged;
            else free(merged);
            if (out_merged_len) *out_merged_len = merged_len;
            if (out_sources_csv && sources_cap > 0u) {
                snprintf(out_sources_csv, sources_cap, "%s", src_csv);
            }
        } else {
            free(merged);
        }
        return 0;
    }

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
    const TriPiAuthPrincipal *principal_opt,
    const char *eff_tenant_opt,
    const char *conv_id_opt,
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

    /* Resolve R2 recall scope (strict tenant/conv isolation in SCOPED/LEGACY_KEY/explicit conv) */
    TriPiAuthRecallScopePolicy rpol;
    int rhttp = 200;
    const char *t_str = (eff_tenant_opt && eff_tenant_opt[0]) ? eff_tenant_opt : NULL;
    const char *c_str = (conv_id_opt && conv_id_opt[0]) ? conv_id_opt : NULL;
    if (tripi_auth_resolve_recall_scope(
            &srv->auth, principal_opt, NULL, TRIPI_AUTH_RECALL_OP_QUERY,
            t_str, t_str ? strlen(t_str) : 0u,
            c_str, c_str ? strlen(c_str) : 0u,
            NULL, true, &rpol, &rhttp, NULL, 0u) == 0 &&
        server_recall_scope_from_policy(&rpol, &cb_ctx->scope) == 0) {
        cb_ctx->has_private_scope = tripi_recall_scope_is_private(&cb_ctx->scope);
    } else {
        if (tripi_auth_mode(&srv->auth) == TRIPI_AUTH_MODE_SCOPED) {
            return; /* Fail closed in scoped mode if scope cannot be bound */
        }
        cb_ctx->scope             = tripi_recall_scope_repo();
        cb_ctx->has_private_scope = false;
    }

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

    /* Pre-search fast skip runs BEFORE extra recall token count or store lookup!
     * Bypass pre-check when opt-in --recall-corpus-stats is enabled and the query explicitly
     * asks for corpus lexical term statistics (unless caller explicitly disabled recall). */
    bool bypass_for_corpus_stats =
        (srv->recall_corpus_stats &&
         tripi_recall_store_corpus_stats_enabled(srv->recall) &&
         (!use_recall_explicit || use_recall) &&
         tripi_recall_query_wants_corpus_stats(last_jc->v.str.s, last_jc->v.str.len, NULL));
    if (!bypass_for_corpus_stats &&
        !tripi_recall_arbiter_pre_check(srv->arbiter, &pre_in, &out->decision)) {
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

static bool server_rt_supports_mkkv(const TriPiModelRuntime *rt) {
    return rt && rt->supports_mkkv && tripi_engine_info_supports_mkkv(&rt->info) &&
           tripi_engine_info_mkkv_ring(&rt->info) > 0;
}

static bool server_rt_is_muse_mkkv(const TriPiModelRuntime *rt) {
    return rt && tripi_engine_info_is_muse_mkkv(&rt->info);
}

static void server_mkkv_rope_params(const TriPiModelRuntime *rt, int *rope_dim, double *rope_base) {
    const TriPiGemma4Runner *g4r = (rt && rt->eng) ? tripi_engine_gemma4_runner(rt->eng) : NULL;
    if (g4r) {
        if (rope_dim) *rope_dim = tripi_gemma4_global_rope_dim(g4r);
        if (rope_base) *rope_base = tripi_gemma4_rope_theta_global(g4r);
        return;
    }
    /* Muse Glimmer global layers are NoPE (rope_dim=0). MongrelKV v1.2.0
     * requires a finite rope_base > 1.0 even when rope_dim == 0 / delta_pos == 0. */
    if (rope_dim) *rope_dim = 0;
    if (rope_base) *rope_base = 10000.0;
}

static uint64_t server_muse_global_layer_mask(int nl) {
    uint64_t mask = 0ULL;
    if (nl <= 0) return 0ULL;
    if (nl > 64) nl = 64;
    for (int l = 3; l < nl; l += 4) mask |= (1ULL << l);
    return mask;
}

static bool server_muse_validate_mkkv_parsed(
    const TriPiModelRuntime *rt,
    const TriPiMkkvParsed *mp,
    char *err,
    size_t err_cap
) {
    if (!rt || !mp) return false;
    if (mp->scope_id != (uint8_t)TRIPI_MKKV_SCOPE_GENERIC_GLOBAL ||
        tripi_mkkv_scope_has_local(mp->scope_id)) {
        snprintf(err, err_cap, "Muse Glimmer requires scope_id=8 generic_global MKKV pages");
        return false;
    }
    if (rt->info.NKV > 0 && (int)mp->n_kv_heads != rt->info.NKV) {
        snprintf(err, err_cap, "Muse Glimmer MKKV n_kv_heads=%u mismatches model NKV=%d",
                 (unsigned)mp->n_kv_heads, rt->info.NKV);
        return false;
    }
    uint64_t exp_mask = (rt->info.nl > 0 && rt->info.nl <= 64)
                        ? server_muse_global_layer_mask(rt->info.nl)
                        : 0ULL;
    uint64_t got_mask = 0ULL;
    for (uint16_t i = 0; i < mp->n_layers; i++) {
        const TriPiMkkvLayerView *lv = &mp->layers[i];
        if (!lv->is_global) {
            snprintf(err, err_cap, "Muse Glimmer MKKV layer %u is not global", (unsigned)lv->layer_id);
            return false;
        }
        if (rt->info.HD > 0 && (int)lv->head_dim != rt->info.HD) {
            snprintf(err, err_cap, "Muse Glimmer MKKV layer %u head_dim=%u mismatches model HD=%d",
                     (unsigned)lv->layer_id, (unsigned)lv->head_dim, rt->info.HD);
            return false;
        }
        if (rt->info.nl > 0 && (int)lv->layer_id >= rt->info.nl) {
            snprintf(err, err_cap, "Muse Glimmer MKKV layer %u out of range for nl=%d",
                     (unsigned)lv->layer_id, rt->info.nl);
            return false;
        }
        if (lv->layer_id < 64u) got_mask |= (1ULL << lv->layer_id);
    }
    if (exp_mask != 0ULL && got_mask != exp_mask) {
        snprintf(err, err_cap, "Muse Glimmer MKKV global layer set mismatches model schedule");
        return false;
    }
    return true;
}

static bool server_muse_validate_mkkv_hydrated(
    const TriPiModelRuntime *rt,
    const TriPiMkkvHydratedPage *hp,
    char *err,
    size_t err_cap
) {
    if (!rt || !hp) return false;
    if (hp->scope_id != (uint8_t)TRIPI_MKKV_SCOPE_GENERIC_GLOBAL || hp->has_local) {
        snprintf(err, err_cap, "Muse Glimmer requires scope_id=8 generic_global MKKV pages");
        return false;
    }
    if (rt->info.NKV > 0 && (int)hp->n_kv_heads != rt->info.NKV) {
        snprintf(err, err_cap, "Muse Glimmer MKKV n_kv_heads=%u mismatches model NKV=%d",
                 (unsigned)hp->n_kv_heads, rt->info.NKV);
        return false;
    }
    uint64_t exp_mask = (rt->info.nl > 0 && rt->info.nl <= 64)
                        ? server_muse_global_layer_mask(rt->info.nl)
                        : 0ULL;
    uint64_t got_mask = 0ULL;
    for (uint16_t i = 0; i < hp->n_layers; i++) {
        const TriPiMkkvHydratedLayer *hl = &hp->layers[i];
        if (!hl->is_global) {
            snprintf(err, err_cap, "Muse Glimmer MKKV layer %u is not global", (unsigned)hl->layer_id);
            return false;
        }
        if (rt->info.HD > 0 && (int)hl->head_dim != rt->info.HD) {
            snprintf(err, err_cap, "Muse Glimmer MKKV layer %u head_dim=%u mismatches model HD=%d",
                     (unsigned)hl->layer_id, (unsigned)hl->head_dim, rt->info.HD);
            return false;
        }
        if (rt->info.nl > 0 && (int)hl->layer_id >= rt->info.nl) {
            snprintf(err, err_cap, "Muse Glimmer MKKV layer %u out of range for nl=%d",
                     (unsigned)hl->layer_id, rt->info.nl);
            return false;
        }
        if (hl->layer_id < 64u) got_mask |= (1ULL << hl->layer_id);
    }
    if (exp_mask != 0ULL && got_mask != exp_mask) {
        snprintf(err, err_cap, "Muse Glimmer MKKV global layer set mismatches model schedule");
        return false;
    }
    return true;
}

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
    if (!server_rt_supports_mkkv(rt) || !rt->mkkv_cache) return;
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
    if (server_rt_is_muse_mkkv(rt)) {
        bctx.own_lim               = rt->info.nl;
        bctx.expected_global_layer_mask = server_muse_global_layer_mask(rt->info.nl);
        bctx.hd_swa                = (rt->info.HD > 0) ? rt->info.HD : 128;
        bctx.hd_glob               = bctx.hd_swa;
        bctx.local_kv_ring         = (rt->info.kv_window > 0) ? rt->info.kv_window : 2048;
        bctx.global_kv_ring        = tripi_engine_info_mkkv_ring(&rt->info);
        bctx.kv_window             = rt->info.global_kv_window;
        bctx.rope_dim              = 0;
        bctx.rope_base             = 0.0;
    } else {
        bctx.own_lim               = (g4r && tripi_gemma4_own_lim && tripi_gemma4_own_lim(g4r) > 0)
                                   ? tripi_gemma4_own_lim(g4r)
                                   : ((rt->info.nl >= 42) ? 24 : ((rt->info.nl >= 35) ? 15 : rt->info.nl));
        bctx.expected_global_layer_mask = (g4r && tripi_gemma4_global_layer_mask)
                                        ? tripi_gemma4_global_layer_mask(g4r) : 0ULL;
        bctx.hd_swa                = (rt->info.HD > 0) ? rt->info.HD : 256;
        bctx.hd_glob               = (rt->info.HD > 0) ? (rt->info.HD * 2) : 512;
        bctx.local_kv_ring         = (rt->info.kv_window > 0) ? rt->info.kv_window : 576;
        bctx.global_kv_ring        = rt->info.global_kv_ring;
        bctx.kv_window             = rt->info.global_kv_window;
        bctx.rope_dim              = g4r ? tripi_gemma4_global_rope_dim(g4r) : 0;
        bctx.rope_base             = g4r ? tripi_gemma4_rope_theta_global(g4r) : 0.0;
    }
    bctx.n_kv_heads            = rt->info.NKV;
    bctx.tmax                  = rt->info.tmax;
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

/* ============================================================================
 * S7 Authorized Request-Selected LoRA Registry Loader & Post-Auth Resolution
 * ============================================================================ */

static bool server_lora_known_model_cb(const char *model_name, void *user) {
    ServerState *srv = (ServerState *)user;
    if (!srv || !srv->models || !model_name || !model_name[0]) return false;
    size_t idx = 0u;
    int st = 404;
    return tripi_server_models_resolve_index(srv->models, model_name, TRIPI_SRV_OP_ANY,
                                             false, &idx, &st, NULL, 0u) == TRIPI_SRV_MODELS_OK;
}

static int server_lora_json_copy_str(const TriPiJson *obj,
                                     const char *key,
                                     bool required,
                                     char *dst,
                                     size_t dst_cap,
                                     size_t *out_len,
                                     char *err_buf,
                                     size_t err_cap,
                                     const char *ctx_label) {
    if (out_len) *out_len = 0u;
    if (dst && dst_cap > 0u) dst[0] = '\0';
    const TriPiJson *v = tripi_json_get(obj, key);
    if (!v) {
        if (required) {
            snprintf(err_buf, err_cap, "%s missing required string field '%s'", ctx_label, key);
            return -1;
        }
        return 0;
    }
    if (v->type != TRIPI_JSON_STRING || !v->v.str.s) {
        snprintf(err_buf, err_cap, "%s field '%s' must be a string", ctx_label, key);
        return -1;
    }
    if (memchr(v->v.str.s, '\0', v->v.str.len) != NULL) {
        snprintf(err_buf, err_cap, "%s field '%s' contains embedded NUL byte", ctx_label, key);
        return -1;
    }
    if (required && v->v.str.len == 0u) {
        snprintf(err_buf, err_cap, "%s field '%s' must be non-empty", ctx_label, key);
        return -1;
    }
    if (v->v.str.len >= dst_cap) {
        snprintf(err_buf, err_cap, "%s field '%s' exceeds maximum length (%zu >= %zu)",
                 ctx_label, key, v->v.str.len, dst_cap);
        return -1;
    }
    memcpy(dst, v->v.str.s, v->v.str.len);
    dst[v->v.str.len] = '\0';
    if (out_len) *out_len = v->v.str.len;
    return 0;
}

static TriPiLoraRegistry *server_load_lora_registry_file(const char *path,
                                                         char *err_buf,
                                                         size_t err_cap) {
    if (!path || !path[0]) {
        snprintf(err_buf, err_cap, "empty --lora-registry path");
        return NULL;
    }
    struct stat sb;
    if (stat(path, &sb) != 0 || !S_ISREG(sb.st_mode) || sb.st_size <= 0 ||
        (uint64_t)sb.st_size > (1024ULL * 1024ULL)) {
        snprintf(err_buf, err_cap, "cannot read regular --lora-registry file '%s' (<= 1 MiB)", path);
        return NULL;
    }
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        snprintf(err_buf, err_cap, "failed to open --lora-registry '%s': %s", path, strerror(errno));
        return NULL;
    }
    size_t flen = (size_t)sb.st_size;
    char *buf = (char *)malloc(flen + 1u);
    if (!buf) {
        fclose(fp);
        snprintf(err_buf, err_cap, "out of memory reading --lora-registry");
        return NULL;
    }
    size_t got = fread(buf, 1u, flen, fp);
    fclose(fp);
    if (got != flen) {
        free(buf);
        snprintf(err_buf, err_cap, "short read on --lora-registry '%s'", path);
        return NULL;
    }
    buf[flen] = '\0';

    TriPiJson *root = server_json_parse_strict(buf, flen);
    free(buf);
    if (!root || root->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(root);
        snprintf(err_buf, err_cap, "--lora-registry must contain a valid JSON object");
        return NULL;
    }

    TriPiLoraRegistryConfig rcfg;
    tripi_lora_registry_config_default(&rcfg);

    const TriPiJson *jrb = tripi_json_get(root, "ram_budget_bytes");
    if (jrb) {
        if (jrb->type != TRIPI_JSON_NUMBER || !isfinite(jrb->v.num) ||
            jrb->v.num < 1.0 || jrb->v.num > 1.0e18 || floor(jrb->v.num) != jrb->v.num) {
            tripi_json_free(root);
            snprintf(err_buf, err_cap,
                     "--lora-registry 'ram_budget_bytes' must be a positive integer in [1, 1e18]");
            return NULL;
        }
        rcfg.ram_budget_bytes = (uint64_t)jrb->v.num;
    }
    const TriPiJson *jms = tripi_json_get(root, "max_scale");
    if (jms) {
        if (jms->type != TRIPI_JSON_NUMBER || !isfinite(jms->v.num) ||
            jms->v.num <= 0.0 || jms->v.num > 1024.0 ||
            !isfinite((float)jms->v.num) || (float)jms->v.num <= 0.0f) {
            tripi_json_free(root);
            snprintf(err_buf, err_cap,
                     "--lora-registry 'max_scale' must be a finite number in (0, 1024]");
            return NULL;
        }
        rcfg.max_scale = (float)jms->v.num;
    }
    const TriPiJson *jvf = tripi_json_get(root, "verify_file_on_register");
    if (jvf) {
        if (jvf->type != TRIPI_JSON_BOOL) {
            tripi_json_free(root);
            snprintf(err_buf, err_cap, "--lora-registry 'verify_file_on_register' must be a boolean");
            return NULL;
        }
        rcfg.verify_file_on_register = jvf->v.b;
    }
    const TriPiJson *jvd = tripi_json_get(root, "verify_digest_on_load");
    if (jvd) {
        if (jvd->type != TRIPI_JSON_BOOL) {
            tripi_json_free(root);
            snprintf(err_buf, err_cap, "--lora-registry 'verify_digest_on_load' must be a boolean");
            return NULL;
        }
        rcfg.verify_digest_on_load = jvd->v.b;
    }

    const TriPiJson *jads = tripi_json_get(root, "adapters");
    if (!jads || jads->type != TRIPI_JSON_ARRAY) {
        tripi_json_free(root);
        snprintf(err_buf, err_cap, "--lora-registry must include an 'adapters' array");
        return NULL;
    }

    TriPiLoraRegistry *reg = tripi_lora_registry_create(&rcfg);
    if (!reg) {
        tripi_json_free(root);
        snprintf(err_buf, err_cap, "failed to create LoRA registry (check ram_budget_bytes/max_scale)");
        return NULL;
    }

    for (size_t i = 0u; i < jads->v.arr.len; i++) {
        char alabel[48];
        snprintf(alabel, sizeof(alabel), "adapters[%zu]", i);
        const TriPiJson *it = jads->v.arr.items[i];
        if (!it || it->type != TRIPI_JSON_OBJECT) {
            tripi_lora_registry_destroy(reg);
            tripi_json_free(root);
            snprintf(err_buf, err_cap, "%s must be a JSON object", alabel);
            return NULL;
        }
        TriPiLoraRegSpec sp;
        memset(&sp, 0, sizeof(sp));
        sp.default_scale   = 1.0f;
        sp.required_scopes = TRIPI_AUTH_SCOPE_INFERENCE;

        if (server_lora_json_copy_str(it, "id", true, sp.id, sizeof(sp.id),
                                      NULL, err_buf, err_cap, alabel) != 0 ||
            server_lora_json_copy_str(it, "base_model_id", false, sp.base_model_id, sizeof(sp.base_model_id),
                                      NULL, err_buf, err_cap, alabel) != 0 ||
            server_lora_json_copy_str(it, "path", true, sp.path, sizeof(sp.path),
                                      NULL, err_buf, err_cap, alabel) != 0) {
            tripi_lora_registry_destroy(reg);
            tripi_json_free(root);
            return NULL;
        }

        const TriPiJson *jsh_hex = tripi_json_get(it, "sha256_hex");
        const TriPiJson *jsh_alt = tripi_json_get(it, "sha256");
        if (jsh_hex && jsh_alt) {
            tripi_lora_registry_destroy(reg);
            tripi_json_free(root);
            snprintf(err_buf, err_cap, "%s must not specify both 'sha256_hex' and 'sha256'", alabel);
            return NULL;
        }
        const char *sh_key = jsh_hex ? "sha256_hex" : "sha256";
        size_t sh_len = 0u;
        if (server_lora_json_copy_str(it, sh_key, true, sp.sha256_hex, sizeof(sp.sha256_hex),
                                      &sh_len, err_buf, err_cap, alabel) != 0) {
            tripi_lora_registry_destroy(reg);
            tripi_json_free(root);
            return NULL;
        }
        if (sh_len != TRIPI_SHA256_HEX - 1u) {
            tripi_lora_registry_destroy(reg);
            tripi_json_free(root);
            snprintf(err_buf, err_cap, "%s field '%s' must be exactly 64 hex chars (got %zu)",
                     alabel, sh_key, sh_len);
            return NULL;
        }

        const TriPiJson *jds = tripi_json_get(it, "default_scale");
        if (jds) {
            if (jds->type != TRIPI_JSON_NUMBER || !isfinite(jds->v.num) ||
                jds->v.num <= 0.0 || jds->v.num > (double)rcfg.max_scale ||
                !isfinite((float)jds->v.num) || (float)jds->v.num <= 0.0f) {
                tripi_lora_registry_destroy(reg);
                tripi_json_free(root);
                snprintf(err_buf, err_cap,
                         "%s field 'default_scale' must be a finite number in (0, %.4g]",
                         alabel, (double)rcfg.max_scale);
                return NULL;
            }
            sp.default_scale = (float)jds->v.num;
        }

        const TriPiJson *jram = tripi_json_get(it, "ram_bytes");
        if (jram) {
            if (jram->type != TRIPI_JSON_NUMBER || !isfinite(jram->v.num) ||
                jram->v.num < 1.0 || jram->v.num > 1.0e18 || floor(jram->v.num) != jram->v.num) {
                tripi_lora_registry_destroy(reg);
                tripi_json_free(root);
                snprintf(err_buf, err_cap,
                         "%s field 'ram_bytes' must be a positive integer in [1, 1e18]", alabel);
                return NULL;
            }
            sp.ram_bytes = (uint64_t)jram->v.num;
        } else {
            sp.ram_bytes = 16ULL * 1024ULL * 1024ULL;
        }

        const TriPiJson *jaat = tripi_json_get(it, "allow_all_tenants");
        if (jaat) {
            if (jaat->type != TRIPI_JSON_BOOL) {
                tripi_lora_registry_destroy(reg);
                tripi_json_free(root);
                snprintf(err_buf, err_cap, "%s field 'allow_all_tenants' must be a boolean", alabel);
                return NULL;
            }
            sp.allow_all_tenants = jaat->v.b;
        }

        const TriPiJson *jts = tripi_json_get(it, "authorized_tenants");
        if (jts) {
            if (jts->type != TRIPI_JSON_ARRAY) {
                tripi_lora_registry_destroy(reg);
                tripi_json_free(root);
                snprintf(err_buf, err_cap, "%s field 'authorized_tenants' must be an array", alabel);
                return NULL;
            }
            if (jts->v.arr.len > TRIPI_LORA_REG_MAX_TENANTS) {
                tripi_lora_registry_destroy(reg);
                tripi_json_free(root);
                snprintf(err_buf, err_cap,
                         "%s field 'authorized_tenants' exceeds max %u entries (got %zu)",
                         alabel, (unsigned)TRIPI_LORA_REG_MAX_TENANTS, jts->v.arr.len);
                return NULL;
            }
            for (size_t ti = 0u; ti < jts->v.arr.len; ti++) {
                const TriPiJson *tn = jts->v.arr.items[ti];
                if (!tn || tn->type != TRIPI_JSON_STRING || !tn->v.str.s ||
                    tn->v.str.len == 0u || memchr(tn->v.str.s, '\0', tn->v.str.len) != NULL ||
                    tn->v.str.len >= sizeof(sp.authorized_tenants[0])) {
                    tripi_lora_registry_destroy(reg);
                    tripi_json_free(root);
                    snprintf(err_buf, err_cap,
                             "%s field 'authorized_tenants[%zu]' must be a non-empty string (< %zu bytes)",
                             alabel, ti, sizeof(sp.authorized_tenants[0]));
                    return NULL;
                }
                memcpy(sp.authorized_tenants[sp.n_authorized_tenants], tn->v.str.s, tn->v.str.len);
                sp.authorized_tenants[sp.n_authorized_tenants][tn->v.str.len] = '\0';
                sp.n_authorized_tenants++;
            }
        }

        const TriPiJson *jsc = tripi_json_get(it, "required_scopes");
        if (jsc) {
            if (jsc->type != TRIPI_JSON_ARRAY || jsc->v.arr.len == 0u) {
                tripi_lora_registry_destroy(reg);
                tripi_json_free(root);
                snprintf(err_buf, err_cap,
                         "%s field 'required_scopes' must be a non-empty array of scope names", alabel);
                return NULL;
            }
            TriPiAuthScopes mask = TRIPI_AUTH_SCOPE_NONE;
            for (size_t si = 0u; si < jsc->v.arr.len; si++) {
                const TriPiJson *sn = jsc->v.arr.items[si];
                if (!sn || sn->type != TRIPI_JSON_STRING || !sn->v.str.s ||
                    sn->v.str.len == 0u || memchr(sn->v.str.s, '\0', sn->v.str.len) != NULL) {
                    tripi_lora_registry_destroy(reg);
                    tripi_json_free(root);
                    snprintf(err_buf, err_cap,
                             "%s field 'required_scopes[%zu]' must be a non-empty string", alabel, si);
                    return NULL;
                }
                if (strcmp(sn->v.str.s, "inference") == 0) {
                    mask |= TRIPI_AUTH_SCOPE_INFERENCE;
                } else if (strcmp(sn->v.str.s, "metrics") == 0) {
                    mask |= TRIPI_AUTH_SCOPE_METRICS;
                } else if (strcmp(sn->v.str.s, "admin") == 0) {
                    mask |= TRIPI_AUTH_SCOPE_ADMIN;
                } else {
                    tripi_lora_registry_destroy(reg);
                    tripi_json_free(root);
                    snprintf(err_buf, err_cap,
                             "%s field 'required_scopes[%zu]' unknown scope '%s' "
                             "(expected inference|metrics|admin)",
                             alabel, si, sn->v.str.s);
                    return NULL;
                }
            }
            sp.required_scopes = mask;
        }

        char rerr[256] = {0};
        if (tripi_lora_registry_register(reg, &sp, rerr, sizeof(rerr)) != TRIPI_LORA_REG_OK) {
            snprintf(err_buf, err_cap, "%s ('%s'): %s",
                     alabel, sp.id, rerr[0] ? rerr : "registration failed");
            tripi_lora_registry_destroy(reg);
            tripi_json_free(root);
            return NULL;
        }
    }

    tripi_json_free(root);
    return reg;
}

/* Extract the base model prefix before '+' when S7 LoRA registry is active and
 * the full string is not itself a known catalog model ID. */
static const char *server_lora_extract_base_model(ServerState *srv,
                                                  const char *req_model,
                                                  char base_buf[128]) {
    base_buf[0] = '\0';
    if (!req_model || !req_model[0]) return NULL;
    if (!srv || !srv->lora_registry) return req_model;
    const char *plus = strchr(req_model, '+');
    if (!plus) return req_model;
    if (server_lora_known_model_cb(req_model, srv)) return req_model;
    size_t blen = (size_t)(plus - req_model);
    if (blen == 0u || blen >= 128u) return req_model;
    memcpy(base_buf, req_model, blen);
    base_buf[blen] = '\0';
    return base_buf;
}

/* ============================================================================
 * P2 OpenAI Compat JSON Filter & P4 Context Overflow Helper
 * ============================================================================ */

static const TriPiJson *server_compat_view_openai_json(const TriPiJson *j,
                                                       TriPiJson **out_owned) {
    *out_owned = NULL;
    if (!j || j->type != TRIPI_JSON_OBJECT) return j;
    bool need_filter = false;
    for (size_t i = 0u; i < j->v.obj.len; i++) {
        const char *k = j->v.obj.keys[i];
        if (!k) continue;
        if (strcmp(k, "n") == 0 || strcmp(k, "best_of") == 0 ||
            strcmp(k, "echo") == 0 || strcmp(k, "suffix") == 0 ||
            strcmp(k, "adapters") == 0 || strcmp(k, "best_of_length_penalty") == 0 ||
            strcmp(k, "length_norm_alpha") == 0) {
            need_filter = true;
            break;
        }
    }
    if (!need_filter) return j;

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512u);
    tripi_jb_putc(&jb, '{');
    bool first = true;
    for (size_t i = 0u; i < j->v.obj.len; i++) {
        const char *k = j->v.obj.keys[i];
        if (!k) continue;
        if (strcmp(k, "n") == 0 || strcmp(k, "best_of") == 0 ||
            strcmp(k, "echo") == 0 || strcmp(k, "suffix") == 0 ||
            strcmp(k, "adapters") == 0 || strcmp(k, "best_of_length_penalty") == 0 ||
            strcmp(k, "length_norm_alpha") == 0) {
            continue;
        }
        if (!first) tripi_jb_putc(&jb, ',');
        first = false;
        tripi_jb_cstr(&jb, k);
        tripi_jb_putc(&jb, ':');
        tripi_jb_json(&jb, j->v.obj.vals[i]);
    }
    tripi_jb_putc(&jb, '}');
    TriPiJson *filtered = server_json_parse_strict(jb.buf, jb.len);
    tripi_jb_free(&jb);
    *out_owned = filtered;
    return filtered ? filtered : j;
}

typedef struct {
    TriPiModelRuntime *rt;
    const char        *tenant_id;
} ServerCtxSummarizeUser;

static int server_ctx_summarize_cb(const TriPiCtxMessage *omitted_msgs,
                                   size_t n_omitted,
                                   int32_t max_summary_tokens,
                                   uint32_t depth,
                                   char *out_summary,
                                   size_t out_cap,
                                   int32_t *out_summary_input_tokens,
                                   int32_t *out_summary_output_tokens,
                                   void *user) {
    ServerCtxSummarizeUser *su = (ServerCtxSummarizeUser *)user;
    if (!su || !su->rt || !su->rt->sched || !su->rt->tok || !omitted_msgs || n_omitted == 0u ||
        depth != 1u || !out_summary || out_cap < 32u) {
        return -1;
    }

    TriPiJsonBuf pb;
    tripi_jb_init(&pb, 1024u);
    tripi_jb_puts(&pb, "Summarize the following earlier conversation turns concisely, preserving key facts and tool outputs:\n");
    for (size_t i = 0u; i < n_omitted; i++) {
        const char *role = omitted_msgs[i].role ? omitted_msgs[i].role : "user";
        const char *cont = omitted_msgs[i].content ? omitted_msgs[i].content : "";
        tripi_jb_printf(&pb, "[%s]: %s\n", role, cont);
    }
    tripi_jb_puts(&pb, "\nSummary:");

    int32_t *pids = NULL;
    int32_t n_pids = tripi_tok_encode(su->rt->tok, pb.buf, pb.len, true, false, &pids);
    tripi_jb_free(&pb);
    if (n_pids <= 0 || !pids) {
        free(pids);
        return -1;
    }
    int32_t max_in = (su->rt->info.tmax > 64) ? (su->rt->info.tmax - max_summary_tokens - 16) : 512;
    if (max_in < 32) max_in = 32;
    if (n_pids > max_in) n_pids = max_in;

    TriPiSchedSubmit sub;
    memset(&sub, 0, sizeof(sub));
    sub.prompt_ids = pids;
    sub.n_prompt   = n_pids;
    sub.stream     = false;
    sub.gp         = su->rt->default_gp;
    sub.gp.max_new = (max_summary_tokens > 0) ? max_summary_tokens : TRIPI_CTX_DEFAULT_SUMMARY_MAX_TOKS;
    sub.gp.temperature = 0.0f;
    sub.tenant_id  = su->tenant_id;

    TriPiSchedReq *sreq = tripi_scheduler_submit(su->rt->sched, &sub);
    free(pids);
    if (!sreq) return -1;

    int32_t *gids = NULL;
    int n_gids = 0;
    TriPiGenStats gst;
    memset(&gst, 0, sizeof(gst));
    int rc = tripi_sched_req_wait_done(sreq, &gids, &n_gids, &gst);
    tripi_sched_req_release(sreq);
    if (rc != 0) {
        free(gids);
        return -1;
    }
    size_t dlen = 0u;
    char *txt = tripi_tok_decode(su->rt->tok, gids, n_gids, true, &dlen);
    free(gids);
    if (!txt) return -1;
    size_t cp = (dlen < out_cap - 1u) ? dlen : (out_cap - 1u);
    memcpy(out_summary, txt, cp);
    out_summary[cp] = '\0';
    free(txt);
    if (out_summary_input_tokens)  *out_summary_input_tokens  = n_pids;
    if (out_summary_output_tokens) *out_summary_output_tokens = n_gids;
    return 0;
}

static int server_apply_ctx_overflow_for_chat(ServerState *srv,
                                              TriPiModelRuntime *rt,
                                              const char *eff_tenant,
                                              const TriPiJson *jmsgs_in,
                                              int32_t max_new,
                                              TriPiJson **out_modified_jmsgs,
                                              bool *out_invalidate_ckpts,
                                              int *out_http_status,
                                              char *err_buf, size_t err_cap) {
    *out_modified_jmsgs   = NULL;
    *out_invalidate_ckpts = false;
    if (out_http_status) *out_http_status = 200;
    if (!srv || srv->ctx_overflow_mode == TRIPI_CTX_OVERFLOW_REJECT ||
        !rt || !rt->tok || !jmsgs_in) {
        return 0; /* Default REJECT preserves existing prompt prepare behavior untouched */
    }
    if (srv->ctx_overflow_mode == TRIPI_CTX_OVERFLOW_SHIFT) {
        return 0; /* Token-level shift handled post-tokenization if opted in */
    }

    TriPiCtxMessage *msgs = NULL;
    size_t n_msgs = 0u;
    if (tripi_ctx_messages_from_json(jmsgs_in, &msgs, &n_msgs, err_buf, err_cap) != 0) {
        if (out_http_status) *out_http_status = 400;
        return -1;
    }
    TriPiContextPolicy cpol;
    tripi_ctx_policy_default(&cpol, rt->info.tmax);
    cpol.mode                  = srv->ctx_overflow_mode;
    cpol.effective_window      = (rt->info.effective_context_window > 0)
                               ? rt->info.effective_context_window : rt->info.tmax;
    cpol.output_reserve_tokens = (max_new > 0) ? max_new : 1;

    ServerCtxSummarizeUser suser = { rt, eff_tenant };
    TriPiCtxPolicyResult cres;
    memset(&cres, 0, sizeof(cres));
    TriPiCtxPolicyStatus cst = tripi_ctx_apply_message_policy(
        &cpol, msgs, n_msgs,
        tripi_ctx_default_count_tokens, (void *)rt->tok,
        (cpol.mode == TRIPI_CTX_OVERFLOW_SUMMARIZE) ? server_ctx_summarize_cb : NULL,
        &suser, &cres);
    tripi_ctx_messages_free(msgs, n_msgs);

    if (cst != TRIPI_CTX_OK) {
        if (out_http_status) *out_http_status = (cres.http_status >= 400) ? cres.http_status : 400;
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "%s",
                     cres.detail[0] ? cres.detail : "context overflow policy rejected request");
        }
        tripi_ctx_policy_result_free(&cres);
        return -1;
    }

    if (cres.modified && cres.out_msgs && cres.n_out_msgs > 0u) {
        TriPiJsonBuf mjb;
        tripi_jb_init(&mjb, 512u);
        if (tripi_ctx_messages_to_json(cres.out_msgs, cres.n_out_msgs, &mjb) == 0) {
            *out_modified_jmsgs = server_json_parse_strict(mjb.buf, mjb.len);
        }
        tripi_jb_free(&mjb);
        *out_invalidate_ckpts = cres.invalidate_checkpoints;
    }
    tripi_ctx_policy_result_free(&cres);
    return 0;
}

/* ============================================================================
 * X1 Multi-Choice (`n > 1`) & `best_of` Fan-Out Handler for OpenAI Endpoints
 * ============================================================================ */

typedef struct {
    ServerState               *srv;
    TriPiModelRuntime         *rt;
    const TriPiPromptPrepared *prep;
    const int32_t             *prompt_ids;
    int32_t                    n_prompt;
    int32_t                    prefix_len;
    const char                *eff_tenant;
    const char                *media_digest;
    bool                       has_media;
    TriPiSchedPriority         prio;
    uint32_t                   queue_timeout_ms;
    bool                       sched_submit_failed;
} ServerFanoutSchedCtx;

typedef struct {
    TriPiSchedReq *sreq;
    uint64_t       active_reg_id;
} ServerFanoutSlotHandle;

static int server_fanout_submit_choice(void *user,
                                       uint32_t choice_index,
                                       const TriPiGenParams *child_gp,
                                       const TriPiReqOptions *child_opts,
                                       bool stream,
                                       bool pin_shared_prefix,
                                       void **out_handle,
                                       TriPiFanoutError *err) {
    (void)choice_index;
    ServerFanoutSchedCtx *fc = (ServerFanoutSchedCtx *)user;
    if (!fc || !fc->rt || !fc->rt->sched || !out_handle) return -1;
    *out_handle = NULL;

    TriPiSchedSubmit sub;
    memset(&sub, 0, sizeof(sub));
    sub.prompt_ids           = fc->prompt_ids;
    sub.prompt_embeds        = fc->prep ? fc->prep->prompt_embeds : NULL;
    if (fc->prep && fc->prep->has_mrope && fc->n_prompt == fc->prep->n_prompt) {
        sub.prompt_mrope_pos    = fc->prep->prompt_mrope_pos;
        sub.prompt_mrope_delta  = fc->prep->prompt_mrope_delta;
        sub.prompt_mrope_sec[0] = fc->prep->prompt_mrope_sec[0];
        sub.prompt_mrope_sec[1] = fc->prep->prompt_mrope_sec[1];
        sub.prompt_mrope_sec[2] = fc->prep->prompt_mrope_sec[2];
    }
    sub.n_prompt             = fc->n_prompt;
    sub.prefix_len           = fc->prefix_len;
    sub.pin_checkpoint       = pin_shared_prefix && (fc->prefix_len >= 16);
    sub.save_turn_checkpoint = false; /* Do not overwrite turn checkpoint across divergent choices */
    sub.stream               = stream;
    sub.gp                   = *child_gp;
    sub.opts                 = child_opts;
    sub.literal_hint_ids     = fc->prep ? fc->prep->literal_hint_ids : NULL;
    sub.literal_hint_len     = fc->prep ? fc->prep->literal_hint_len : 0;
    sub.priority             = fc->prio;
    sub.queue_timeout_ms     = fc->queue_timeout_ms;
    sub.tenant_id            = fc->eff_tenant;
    if (fc->prep) tripi_prompt_fill_prefix_identity(fc->prep, &sub.prefix_id);
    if (fc->has_media && fc->media_digest && fc->media_digest[0]) {
        snprintf(sub.prefix_id.media_digest, sizeof(sub.prefix_id.media_digest), "%s", fc->media_digest);
    }

    TriPiSchedSubmitStatus sub_st = TRIPI_SCHED_OK;
    TriPiSchedReq *sreq = tripi_scheduler_submit_ex(fc->rt->sched, &sub, &sub_st);
    if (!sreq) {
        fc->sched_submit_failed = true;
        int retry_after = 0;
        TriPiMetricsQueueRejectReason qrej = TRIPI_METRICS_QREJECT_SHUTDOWN;
        bool is_to = false;
        const char *st_txt = NULL, *emsg = NULL;
        int http_code = tripi_server_models_sched_submit_http_error(
            sub_st, &retry_after, &qrej, &is_to, &st_txt, &emsg);
        (void)st_txt;
        if (err) {
            err->http_status   = http_code;
            err->retry_after_s = retry_after;
            snprintf(err->message, sizeof(err->message), "%s", emsg ? emsg : "scheduler unavailable");
        }
        return -1;
    }
    ServerFanoutSlotHandle *sh = (ServerFanoutSlotHandle *)calloc(1u, sizeof(ServerFanoutSlotHandle));
    if (!sh) {
        tripi_sched_req_cancel(sreq, "oom");
        (void)tripi_sched_req_wait_done(sreq, NULL, NULL, NULL);
        tripi_sched_req_release(sreq);
        if (err) {
            err->http_status = 500;
            snprintf(err->message, sizeof(err->message), "out of memory");
        }
        return -1;
    }
    sh->sreq          = sreq;
    sh->active_reg_id = tripi_server_models_register_active_req(fc->srv->models, sreq);
    *out_handle       = sh;
    return 0;
}

static int server_fanout_wake_fd(void *user, void *handle) {
    (void)user;
    ServerFanoutSlotHandle *sh = (ServerFanoutSlotHandle *)handle;
    return (sh && sh->sreq) ? tripi_sched_req_wake_fd(sh->sreq) : -1;
}
static int server_fanout_drain_chunks(void *user, void *handle, TriPiSseChunkCb cb, void *cb_user) {
    (void)user;
    ServerFanoutSlotHandle *sh = (ServerFanoutSlotHandle *)handle;
    return (sh && sh->sreq) ? tripi_sched_req_drain_chunks(sh->sreq, cb, cb_user) : -1;
}
static bool server_fanout_is_done(void *user, void *handle) {
    (void)user;
    ServerFanoutSlotHandle *sh = (ServerFanoutSlotHandle *)handle;
    return !sh || !sh->sreq || tripi_sched_req_is_done(sh->sreq);
}
static bool server_fanout_was_cancelled(void *user, void *handle) {
    (void)user;
    ServerFanoutSlotHandle *sh = (ServerFanoutSlotHandle *)handle;
    return sh && sh->sreq && tripi_sched_req_was_cancelled(sh->sreq);
}
static bool server_fanout_was_timed_out(void *user, void *handle) {
    (void)user;
    ServerFanoutSlotHandle *sh = (ServerFanoutSlotHandle *)handle;
    return sh && sh->sreq && tripi_sched_req_was_timed_out(sh->sreq);
}
static void server_fanout_cancel(void *user, void *handle, const char *reason) {
    (void)user;
    ServerFanoutSlotHandle *sh = (ServerFanoutSlotHandle *)handle;
    if (sh && sh->sreq) tripi_sched_req_cancel(sh->sreq, reason);
}
static int server_fanout_wait_done(void *user, void *handle,
                                   int32_t **out_ids_opt, int *out_n_ids_opt,
                                   char **out_text_opt, size_t *out_text_len_opt,
                                   TriPiGenStats *out_stats_opt) {
    ServerFanoutSchedCtx *fc = (ServerFanoutSchedCtx *)user;
    ServerFanoutSlotHandle *sh = (ServerFanoutSlotHandle *)handle;
    if (!sh || !sh->sreq) return -1;
    int32_t *gids = NULL;
    int n_gids = 0;
    int rc = tripi_sched_req_wait_done(sh->sreq,
                                       (out_ids_opt || out_text_opt) ? &gids : NULL,
                                       (out_ids_opt || out_text_opt) ? &n_gids : NULL,
                                       out_stats_opt);
    if (rc != 0) {
        free(gids);
        return rc;
    }
    if (out_text_opt) {
        size_t tlen = 0u;
        char *txt = (fc && fc->rt && fc->rt->tok)
                  ? tripi_tok_decode(fc->rt->tok, gids, n_gids, true, &tlen)
                  : NULL;
        *out_text_opt = txt ? txt : strdup("");
        if (out_text_len_opt) *out_text_len_opt = txt ? tlen : 0u;
    }
    if (out_ids_opt) {
        *out_ids_opt = gids;
        if (out_n_ids_opt) *out_n_ids_opt = n_gids;
    } else {
        free(gids);
    }
    return 0;
}
static void server_fanout_release(void *user, void *handle) {
    ServerFanoutSchedCtx *fc = (ServerFanoutSchedCtx *)user;
    ServerFanoutSlotHandle *sh = (ServerFanoutSlotHandle *)handle;
    if (!sh) return;
    if (sh->active_reg_id && fc && fc->srv && fc->srv->models) {
        tripi_server_models_unregister_active_req(fc->srv->models, sh->active_reg_id);
    }
    if (sh->sreq) tripi_sched_req_release(sh->sreq);
    free(sh);
}
static int server_fanout_cached_tokens(void *user, void *handle) {
    (void)user;
    ServerFanoutSlotHandle *sh = (ServerFanoutSlotHandle *)handle;
    return (sh && sh->sreq) ? tripi_sched_req_cached_tokens(sh->sreq) : 0;
}
static bool server_fanout_was_prefix_hit(void *user, void *handle) {
    (void)user;
    ServerFanoutSlotHandle *sh = (ServerFanoutSlotHandle *)handle;
    return sh && sh->sreq && tripi_sched_req_was_prefix_hit(sh->sreq);
}

typedef struct {
    TriPiHttpConn *conn;
    const char    *env_hdr;
    size_t         env_hdr_len;
    bool           is_chat;
    bool           want_logprobs;
    TriPiMetricsGuard *mguard;
} ServerFanoutSseCtx;

static int server_fanout_sse_ev_cb(const TriPiFanoutStreamEvent *ev, void *user) {
    ServerFanoutSseCtx *sc = (ServerFanoutSseCtx *)user;
    if (!sc || !sc->conn || !ev) return -1;

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512u);
    tripi_jb_raw(&jb, sc->env_hdr, sc->env_hdr_len);

    if (ev->kind == TRIPI_FANOUT_EV_CHUNK) {
        if (sc->mguard) tripi_metrics_guard_on_committed_tokens(sc->mguard, 1u);
        if (sc->is_chat) {
            tripi_jb_printf(&jb, ",\"choices\":[{\"index\":%u,\"delta\":{\"content\":", ev->choice_index);
            tripi_jb_str(&jb, ev->piece ? ev->piece : "", ev->piece_len);
            tripi_jb_putc(&jb, '}');
        } else {
            tripi_jb_printf(&jb, ",\"choices\":[{\"index\":%u,\"text\":", ev->choice_index);
            tripi_jb_str(&jb, ev->piece ? ev->piece : "", ev->piece_len);
        }
        if (sc->want_logprobs && ev->lp_collector && ev->lp_collector->mu_init) {
            pthread_mutex_lock(&ev->lp_collector->mu);
            size_t st  = ev->lp_collector->stream_cursor;
            size_t cnt = (ev->lp_collector->buf.count > st) ? (ev->lp_collector->buf.count - st) : 0u;
            if (cnt > 0u) {
                tripi_jb_puts(&jb, ",\"logprobs\":");
                tripi_openai_logprobs_format_stream_slice(&jb, &ev->lp_collector->buf, st, cnt);
                ev->lp_collector->stream_cursor = ev->lp_collector->buf.count;
            }
            pthread_mutex_unlock(&ev->lp_collector->mu);
        }
        tripi_jb_puts(&jb, ",\"finish_reason\":null}]}\n\n");
    } else if (ev->kind == TRIPI_FANOUT_EV_CHOICE_DONE) {
        const char *fin = tripi_gen_compat_finish_reason_str(
            ev->finish_reason ? ev->finish_reason : "stop", false);
        if (sc->is_chat) {
            tripi_jb_printf(&jb, ",\"choices\":[{\"index\":%u,\"delta\":{},\"finish_reason\":", ev->choice_index);
        } else {
            tripi_jb_printf(&jb, ",\"choices\":[{\"index\":%u,\"text\":\"\",\"finish_reason\":", ev->choice_index);
        }
        tripi_jb_cstr(&jb, fin);
        tripi_jb_puts(&jb, "}]}\n\n");
    }

    int wrc = tripi_http_conn_write_all(sc->conn, jb.buf, jb.len);
    if (wrc == TRIPI_HTTP_SEND_OK && sc->mguard) {
        tripi_metrics_guard_on_wire_chunk(sc->mguard, jb.len);
    }
    tripi_jb_free(&jb);
    return (wrc == TRIPI_HTTP_SEND_OK) ? 0 : -1;
}

static void server_handle_completions_fanout(
    ServerState *srv,
    TriPiHttpConn *conn,
    ServerReqCtx *rctx,
    TriPiModelRuntime *rt,
    size_t model_entry_index,
    const TriPiFanoutSpec *fspec,
    const char *req_id,
    long created,
    uint64_t seq,
    bool is_chat,
    bool include_usage,
    bool echo_enabled,
    const char *echo_prefix,
    size_t echo_prefix_len,
    const TriPiPromptPrepared *prep,
    const int32_t *prompt_ids,
    int32_t n_prompt,
    int32_t prefix_len,
    const TriPiJson *jtools,
    const TriPiJson *jresponse_format,
    const TriPiGenParams *gp,
    const TriPiReqOptions *req_opts,
    const char *eff_tenant,
    const TriPiMmPrepared *mprep,
    TriPiSchedPriority sched_prio,
    uint32_t sched_timeout_ms
) {
    TriPiMetricsGuard *mguard = rctx ? &rctx->mguard : NULL;

    ServerFanoutSchedCtx fctx;
    memset(&fctx, 0, sizeof(fctx));
    fctx.srv              = srv;
    fctx.rt               = rt;
    fctx.prep             = prep;
    fctx.prompt_ids       = prompt_ids;
    fctx.n_prompt         = n_prompt;
    fctx.prefix_len       = prefix_len;
    fctx.eff_tenant       = eff_tenant;
    fctx.has_media        = (mprep && mprep->has_media);
    fctx.media_digest     = (mprep && mprep->has_media)
                          ? (mprep->has_media_digest_v3 ? mprep->media_digest_v3_hex : mprep->media_digest)
                          : NULL;
    fctx.prio             = sched_prio;
    fctx.queue_timeout_ms = sched_timeout_ms;

    TriPiFanoutExecOps fops;
    memset(&fops, 0, sizeof(fops));
    fops.submit_choice  = server_fanout_submit_choice;
    fops.wake_fd        = server_fanout_wake_fd;
    fops.drain_chunks   = server_fanout_drain_chunks;
    fops.is_done        = server_fanout_is_done;
    fops.was_cancelled  = server_fanout_was_cancelled;
    fops.was_timed_out  = server_fanout_was_timed_out;
    fops.cancel         = server_fanout_cancel;
    fops.wait_done      = server_fanout_wait_done;
    fops.release        = server_fanout_release;
    fops.cached_tokens  = server_fanout_cached_tokens;
    fops.was_prefix_hit = server_fanout_was_prefix_hit;

    TriPiFanoutAuthQuotaCtx aqctx;
    memset(&aqctx, 0, sizeof(aqctx));
    aqctx.auth        = &srv->auth;
    aqctx.principal   = (rctx && rctx->has_principal) ? &rctx->principal : NULL;
    aqctx.route_class = TRIPI_AUTH_ROUTE_INFERENCE;

    uint64_t t_enq_ns = tripi_metrics_now_mono_ns();
    if (mguard) tripi_metrics_guard_on_enqueue_at_ns(mguard, t_enq_ns);

    TriPiFanoutError ferr;
    memset(&ferr, 0, sizeof(ferr));
    TriPiFanoutManager *fmgr = tripi_fanout_create(
        fspec, &srv->fanout_policy, n_prompt, gp, req_opts,
        (rctx && rctx->has_principal) ? &k_tripi_fanout_auth_quota_ops : NULL,
        (rctx && rctx->has_principal) ? &aqctx : NULL,
        &fops, &fctx, &ferr);
    if (!fmgr) {
        int st = (ferr.http_status >= 400) ? ferr.http_status : 503;
        if (fctx.sched_submit_failed) {
            tripi_server_models_note_runtime_stats(srv->models, model_entry_index, rt, srv->metrics);
        } else {
            tripi_server_models_note_queue_rejection(srv->models, model_entry_index, st == 408);
        }
        if (mguard) {
            TriPiMetricsInferResult rej = {
                .outcome = (st == 408) ? TRIPI_METRICS_INFER_TIMEOUT : TRIPI_METRICS_INFER_REJECTED
            };
            (void)tripi_metrics_guard_on_infer_complete(mguard, &rej);
        }
        pthread_mutex_lock(&srv->stat_mu);
        srv->req_err++;
        pthread_mutex_unlock(&srv->stat_mu);
        (void)send_http_error_ex(conn, st, NULL, ferr.retry_after_s,
                                 ferr.param[0] ? ferr.param : NULL,
                                 ferr.message[0] ? ferr.message : "fan-out admission failed");
        return;
    }

    if (fspec->stream) {
        if (tripi_http_conn_begin_stream(conn, 200, "OK", "text/event-stream",
                                         NULL, NULL, 0u, NULL) != TRIPI_HTTP_SEND_OK) {
            tripi_fanout_cancel_all(fmgr, "stream_header_error");
            tripi_fanout_destroy(fmgr);
            return;
        }
        TriPiJsonBuf env_hdr;
        tripi_jb_init(&env_hdr, 256u);
        tripi_jb_puts(&env_hdr, "data: {\"id\":");
        tripi_jb_cstr(&env_hdr, req_id);
        tripi_jb_printf(&env_hdr, ",\"object\":\"%s\",\"created\":%ld,\"model\":",
                        is_chat ? "chat.completion.chunk" : "text_completion", created);
        tripi_jb_cstr(&env_hdr, rt->model_id);

        if (is_chat) {
            TriPiJsonBuf role_jb;
            tripi_jb_init(&role_jb, 256u * (size_t)fspec->n);
            for (int ci = 0; ci < fspec->n; ci++) {
                tripi_jb_raw(&role_jb, env_hdr.buf, env_hdr.len);
                tripi_jb_printf(&role_jb, ",\"choices\":[{\"index\":%d,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n", ci);
            }
            (void)tripi_http_conn_write_all(conn, role_jb.buf, role_jb.len);
            tripi_jb_free(&role_jb);
        } else if (echo_enabled && echo_prefix && echo_prefix_len > 0u) {
            TriPiJsonBuf echo_jb;
            tripi_jb_init(&echo_jb, (256u + echo_prefix_len) * (size_t)fspec->n);
            for (int ci = 0; ci < fspec->n; ci++) {
                tripi_jb_raw(&echo_jb, env_hdr.buf, env_hdr.len);
                tripi_jb_printf(&echo_jb, ",\"choices\":[{\"index\":%d,\"text\":", ci);
                tripi_jb_str(&echo_jb, echo_prefix, echo_prefix_len);
                tripi_jb_puts(&echo_jb, ",\"finish_reason\":null}]}\n\n");
            }
            (void)tripi_http_conn_write_all(conn, echo_jb.buf, echo_jb.len);
            tripi_jb_free(&echo_jb);
        }

        ServerFanoutSseCtx sctx = {
            .conn          = conn,
            .env_hdr       = env_hdr.buf,
            .env_hdr_len   = env_hdr.len,
            .is_chat       = is_chat,
            .want_logprobs = (req_opts && req_opts->logprobs),
            .mguard        = mguard,
        };
        TriPiFanoutUsage fusage;
        int src = tripi_fanout_run_stream(fmgr, conn->fd, conn->tp.stop_efd,
                                          server_fanout_sse_ev_cb, &sctx, &fusage);
        if (src == 0) {
            TriPiJsonBuf tail;
            tripi_jb_init(&tail, 256u);
            if (include_usage) {
                tripi_jb_raw(&tail, env_hdr.buf, env_hdr.len);
                tripi_jb_puts(&tail, ",\"choices\":[],");
                tripi_format_usage(&tail, fusage.prompt_tokens, fusage.completion_tokens, fusage.cached_tokens);
                tripi_jb_puts(&tail, "}\n\n");
            }
            tripi_jb_puts(&tail, "data: [DONE]\n\n");
            (void)tripi_http_conn_write_all(conn, tail.buf, tail.len);
            tripi_jb_free(&tail);
        }
        tripi_jb_free(&env_hdr);
        tripi_fanout_destroy(fmgr);
        tripi_server_models_note_runtime_stats(srv->models, model_entry_index, rt, srv->metrics);
        if (mguard) {
            TriPiMetricsInferResult ir;
            memset(&ir, 0, sizeof(ir));
            ir.outcome          = (src == 0) ? TRIPI_METRICS_INFER_OK : TRIPI_METRICS_INFER_CANCELLED;
            ir.prompt_tokens    = (fusage.prompt_tokens > 0) ? (uint64_t)fusage.prompt_tokens : 0u;
            ir.generated_tokens = (fusage.completion_tokens > 0) ? (uint64_t)fusage.completion_tokens : 0u;
            ir.cached_tokens    = (fusage.cached_tokens > 0) ? (uint64_t)fusage.cached_tokens : 0u;
            (void)tripi_metrics_guard_on_infer_complete(mguard, &ir);
        }
        pthread_mutex_lock(&srv->stat_mu);
        if (src == 0) {
            srv->req_ok++;
            srv->prompt_toks_total += (uint64_t)fusage.prompt_tokens;
            srv->gen_toks_total    += (uint64_t)fusage.completion_tokens;
        } else {
            srv->req_err++;
        }
        pthread_mutex_unlock(&srv->stat_mu);
        return;
    }

    /* Buffered non-streaming execution + offline best_of ranking */
    TriPiFanoutResult fres;
    memset(&fres, 0, sizeof(fres));
    int brc = tripi_fanout_run_buffered(fmgr, conn->fd, conn->tp.stop_efd, &fres);
    tripi_fanout_destroy(fmgr);
    tripi_server_models_note_runtime_stats(srv->models, model_entry_index, rt, srv->metrics);

    if (brc != 0 || !fres.winners || fres.n_winners <= 0) {
        bool was_to   = fres.any_timed_out;
        bool was_canc = fres.any_cancelled;
        tripi_fanout_result_free(&fres);
        if (mguard) {
            TriPiMetricsInferResult ir;
            memset(&ir, 0, sizeof(ir));
            ir.outcome = was_to ? TRIPI_METRICS_INFER_TIMEOUT
                       : (was_canc ? TRIPI_METRICS_INFER_CANCELLED : TRIPI_METRICS_INFER_ERROR);
            (void)tripi_metrics_guard_on_infer_complete(mguard, &ir);
        }
        pthread_mutex_lock(&srv->stat_mu);
        srv->req_err++;
        pthread_mutex_unlock(&srv->stat_mu);
        if (was_to) {
            (void)send_http_error_ex(conn, 408, "Request Timeout", 0, NULL,
                                     "fan-out candidate timed out waiting in scheduler queue");
        } else if (was_canc) {
            (void)send_http_error(conn, 503, "Service Unavailable", "fan-out request cancelled");
        } else {
            (void)send_http_error(conn, 500, "Internal Server Error", "fan-out generation failed");
        }
        return;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 1024u * (size_t)fres.n_winners);
    tripi_jb_puts(&jb, "{\"id\":");
    tripi_jb_cstr(&jb, req_id);
    tripi_jb_printf(&jb, ",\"object\":\"%s\",\"created\":%ld,\"model\":",
                    is_chat ? "chat.completion" : "text_completion", created);
    tripi_jb_cstr(&jb, rt->model_id);
    tripi_jb_puts(&jb, ",\"choices\":[");

    int rf_mode = 0;
    const TriPiJson *rf_schema = is_chat ? rf_extract_schema(jresponse_format, &rf_mode) : NULL;

    for (int w = 0; w < fres.n_winners; w++) {
        const TriPiFanoutChoiceResult *cr = &fres.winners[w];
        const char *text = cr->text ? cr->text : "";
        size_t text_len  = cr->text ? cr->text_len : 0u;
        const char *raw_reason = cr->stats.finish_reason[0] ? cr->stats.finish_reason : "stop";

        if (w > 0) tripi_jb_putc(&jb, ',');
        if (is_chat) {
            bool do_tool_parse = prep && (prep->resolved_tool_parser != TRIPI_TOOL_PARSER_NONE) &&
                                 (prep->parse_tools || prep->glimmer_mode);
            if (do_tool_parse) {
                TriPiToolParseResult tpres;
                memset(&tpres, 0, sizeof(tpres));
                (void)tripi_tools_parse_output_mode(text, text_len, jtools, seq + (uint64_t)w,
                                                    prep->max_tool_calls, prep->resolved_tool_parser, &tpres);
                if (prep->forced_tool_name[0]) {
                    tripi_tools_keep_named_calls(&tpres, prep->forced_tool_name);
                }
                server_validate_strict_tools(&tpres, jtools);
                tripi_jb_printf(&jb, "{\"index\":%u,\"message\":{\"role\":\"assistant\",\"content\":",
                                cr->output_index);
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
                const char *fin_reason = tripi_gen_compat_finish_reason_str(
                    raw_reason, tpres.n_calls > 0 && strcmp(raw_reason, "length") != 0);
                if (rf_mode != 0 && strcmp(raw_reason, "length") != 0 &&
                    strcmp(raw_reason, TRIPI_FINISH_GRAMMAR_INCOMPLETE) != 0 &&
                    tpres.content && tpres.content[0] &&
                    !rf_validate_content(tpres.content, strlen(tpres.content), rf_mode, rf_schema)) {
                    fin_reason = "content_filter";
                }
                tripi_jb_putc(&jb, '}');
                if (req_opts && req_opts->logprobs) {
                    tripi_jb_puts(&jb, ",\"logprobs\":");
                    tripi_openai_logprobs_format_nonstream(&jb, &cr->logprobs);
                }
                tripi_jb_puts(&jb, ",\"finish_reason\":");
                tripi_jb_cstr(&jb, fin_reason);
                tripi_jb_putc(&jb, '}');
                tripi_tool_parse_result_free(&tpres);
            } else {
                const char *rs = NULL, *as = NULL;
                size_t rl = 0u, al = 0u;
                split_thinking(text, text_len, &rs, &rl, &as, &al);
                tripi_jb_printf(&jb, "{\"index\":%u,\"message\":{\"role\":\"assistant\",\"content\":",
                                cr->output_index);
                tripi_jb_str(&jb, as ? as : "", al);
                if (rs && rl > 0u) {
                    tripi_jb_puts(&jb, ",\"reasoning_content\":");
                    tripi_jb_str(&jb, rs, rl);
                }
                const char *fin_reason = tripi_gen_compat_finish_reason_str(raw_reason, false);
                if (rf_mode != 0 && strcmp(raw_reason, "length") != 0 &&
                    strcmp(raw_reason, TRIPI_FINISH_GRAMMAR_INCOMPLETE) != 0 &&
                    as && al > 0u && !rf_validate_content(as, al, rf_mode, rf_schema)) {
                    fin_reason = "content_filter";
                }
                tripi_jb_putc(&jb, '}');
                if (req_opts && req_opts->logprobs) {
                    tripi_jb_puts(&jb, ",\"logprobs\":");
                    tripi_openai_logprobs_format_nonstream(&jb, &cr->logprobs);
                }
                tripi_jb_puts(&jb, ",\"finish_reason\":");
                tripi_jb_cstr(&jb, fin_reason);
                tripi_jb_putc(&jb, '}');
            }
        } else {
            TriPiEchoResult eres;
            memset(&eres, 0, sizeof(eres));
            const char *out_s = text;
            size_t out_l      = text_len;
            if (echo_enabled &&
                tripi_fim_ctx_apply_echo(true, echo_prefix, echo_prefix_len,
                                         text, text_len, n_prompt, cr->n_gen,
                                         &eres, NULL, 0u) == 0 &&
                eres.output_text) {
                out_s = eres.output_text;
                out_l = eres.output_len;
            }
            tripi_jb_printf(&jb, "{\"index\":%u,\"text\":", cr->output_index);
            tripi_jb_str(&jb, out_s, out_l);
            if (req_opts && req_opts->logprobs) {
                tripi_jb_puts(&jb, ",\"logprobs\":");
                tripi_openai_logprobs_format_nonstream(&jb, &cr->logprobs);
            }
            const char *fin_reason = tripi_gen_compat_finish_reason_str(raw_reason, false);
            tripi_jb_puts(&jb, ",\"finish_reason\":");
            tripi_jb_cstr(&jb, fin_reason);
            tripi_jb_putc(&jb, '}');
            tripi_echo_result_free(&eres);
        }
    }
    tripi_jb_puts(&jb, "],");
    /* Billed usage ALWAYS sums ALL generated candidate tokens (not only winners)! */
    tripi_format_usage(&jb, fres.usage.prompt_tokens, fres.usage.completion_tokens, fres.usage.cached_tokens);
    tripi_jb_putc(&jb, '}');

    pthread_mutex_lock(&srv->stat_mu);
    srv->req_ok++;
    srv->prompt_toks_total += (uint64_t)fres.usage.prompt_tokens;
    srv->gen_toks_total    += (uint64_t)fres.usage.completion_tokens;
    pthread_mutex_unlock(&srv->stat_mu);

    if (mguard) {
        TriPiMetricsInferResult ir;
        memset(&ir, 0, sizeof(ir));
        ir.outcome          = TRIPI_METRICS_INFER_OK;
        ir.prompt_tokens    = (fres.usage.prompt_tokens > 0) ? (uint64_t)fres.usage.prompt_tokens : 0u;
        ir.generated_tokens = (fres.usage.completion_tokens > 0) ? (uint64_t)fres.usage.completion_tokens : 0u;
        ir.cached_tokens    = (fres.usage.cached_tokens > 0) ? (uint64_t)fres.usage.cached_tokens : 0u;
        (void)tripi_metrics_guard_on_infer_complete(mguard, &ir);
        tripi_metrics_guard_on_wire_chunk(mguard, jb.len);
    }
    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
    tripi_fanout_result_free(&fres);
}

static void handle_completions(ServerState *srv, TriPiHttpConn *conn, const HttpReq *req, bool is_chat) {
    ServerReqCtx *rctx = server_current_req_ctx(conn);
    TriPiMetricsGuard *mguard = rctx ? &rctx->mguard : NULL;
    if (mguard) {
        tripi_metrics_guard_set_adapter(mguard, TRIPI_METRICS_API_OPENAI,
                                        is_chat ? "/v1/chat/completions" : "/v1/completions");
    }

    /* 4.3 (D6 + D7): Guarded remote media fetch & bounded PDF extraction on chat completions. */
    char  *pre_body = NULL;
    size_t pre_len  = 0u;
    if (is_chat && req->body && req->body_len > 0u) {
        int pre_http = 400;
        char pre_err[256] = {0};
        const TriPiAuthPrincipal *pre_princ = (rctx && rctx->has_principal) ? &rctx->principal : NULL;
        if (tripi_server_p4_preprocess_openai_chat(&srv->p4, pre_princ,
                                                   req->body, req->body_len,
                                                   &pre_body, &pre_len,
                                                   &pre_http, pre_err, sizeof(pre_err)) != 0) {
            free(pre_body);
            (void)send_http_error(conn, pre_http >= 400 ? pre_http : 400,
                                  server_http_status_text(pre_http),
                                  pre_err[0] ? pre_err : "media/PDF preprocessing failed");
            return;
        }
    }

    TriPiJson *j = server_json_parse_strict(pre_body ? pre_body : req->body,
                                            pre_body ? pre_len  : req->body_len);
    free(pre_body);
    pre_body = NULL;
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

    /* Still explicitly reject unsupported multimodal-output / speculative-prediction fields */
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

    /* X1: Parse & validate bounded `n` and `best_of` BEFORE model acquisition (rejects
     * stream=true + best_of > n pre-header with HTTP 400, param="best_of"). */
    TriPiFanoutSpec fspec;
    TriPiFanoutError ferr;
    memset(&fspec, 0, sizeof(fspec));
    memset(&ferr, 0, sizeof(ferr));
    if (tripi_fanout_parse_json(j, is_chat, &srv->fanout_policy, &fspec, &ferr) != 0) {
        tripi_json_free(j);
        (void)send_http_error_ex(conn, ferr.http_status >= 400 ? ferr.http_status : 400,
                                 NULL, 0, ferr.param[0] ? ferr.param : "n",
                                 ferr.message[0] ? ferr.message : "invalid n/best_of parameters");
        return;
    }

    /* P4: Parse `echo` & `suffix` (allowed on /v1/completions; rejected on /v1/chat/completions) */
    bool echo_req = false;
    bool has_fim  = false;
    TriPiFimRequest fim_req;
    tripi_fim_request_init(&fim_req);
    {
        const TriPiJson *jecho = tripi_json_get(j, "echo");
        if (jecho && jecho->type != TRIPI_JSON_NULL) {
            if (jecho->type != TRIPI_JSON_BOOL) {
                tripi_json_free(j);
                (void)send_http_error_param(conn, 400, "Bad Request", "echo", "echo must be a boolean");
                return;
            }
            if (is_chat && jecho->v.b) {
                tripi_json_free(j);
                (void)send_http_error_param(conn, 400, "Bad Request", "echo",
                                            "echo is only supported on /v1/completions");
                return;
            }
            echo_req = jecho->v.b;
        }
        const TriPiJson *jsfx = tripi_json_get(j, "suffix");
        if (is_chat) {
            if (jsfx && jsfx->type != TRIPI_JSON_NULL &&
                (jsfx->type != TRIPI_JSON_STRING || jsfx->v.str.len > 0u)) {
                tripi_json_free(j);
                (void)send_http_error_param(conn, 400, "Bad Request", "suffix",
                                            "suffix is only supported on /v1/completions");
                return;
            }
        } else if (jsfx && jsfx->type != TRIPI_JSON_NULL) {
            int fim_http = 400;
            char fim_err[256] = {0};
            if (tripi_fim_from_openai_completion_json(j, &fim_req, &has_fim, &fim_http,
                                                      fim_err, sizeof(fim_err)) != 0) {
                tripi_fim_request_free(&fim_req);
                tripi_json_free(j);
                (void)send_http_error_param(conn, fim_http >= 400 ? fim_http : 400,
                                            NULL, "suffix",
                                            fim_err[0] ? fim_err : "invalid FIM suffix request");
                return;
            }
        }
    }

    /* S1: Parse optional tripi_priority & tripi_queue_timeout_ms before acquiring model */
    TriPiSchedPriority sched_prio = TRIPI_PRIO_NORMAL;
    uint32_t sched_timeout_ms = 0u;
    {
        char sc_err[192] = {0};
        if (tripi_server_models_parse_sched_controls(j, &sched_prio, &sched_timeout_ms,
                                                     sc_err, sizeof(sc_err)) != 0) {
            tripi_fim_request_free(&fim_req);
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
            tripi_fim_request_free(&fim_req);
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
        tripi_fim_request_free(&fim_req);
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
                tripi_fim_request_free(&fim_req);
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
        tripi_fim_request_free(&fim_req);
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
        tripi_fim_request_free(&fim_req);
        tripi_json_free(j);
        const char *st_txt = (ten_status == 403) ? "Forbidden"
                           : (ten_status == 401) ? "Unauthorized" : "Bad Request";
        (void)send_http_error_param(conn, ten_status, st_txt, "tenant_id",
                                    ten_err[0] ? ten_err : "invalid tenant_id");
        return;
    }
    if (conv_id_len >= sizeof(((TriPiPrefixIdentity *)0)->conversation_id)) {
        tripi_fim_request_free(&fim_req);
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "conversation_id",
                                    "conversation_id exceeds maximum length of 127 bytes");
        return;
    }

    /* T1 hybrid-state restore request: validate tenant + handle + family + thinking/FIM
     * compatibility fail-closed before any decode work. */
    bool hybrid_state_req = false;
    bool hs_suffix_mode   = tripi_json_get_bool(j, "hybrid_state_suffix_mode", false);
    bool hs_extend_media  = tripi_json_get_bool(j, "hybrid_state_extend_media", false);
    bool disable_vis_cache_req = tripi_json_get_bool(j, "disable_vision_cache", false);
    bool hs_has_pin_media_digest = false;
    uint8_t hs_pin_media_digest[TRIPI_SHA256_BYTES];
    memset(hs_pin_media_digest, 0, sizeof(hs_pin_media_digest));
    char hs_hdl[TRIPI_HYBRID_HANDLE_MAX_LEN + 1u];
    TriPiHybridPageInfo hs_page_info;
    TriPiHybridEnvelope hs_env;
    memset(hs_hdl, 0, sizeof(hs_hdl));
    memset(&hs_page_info, 0, sizeof(hs_page_info));
    memset(&hs_env, 0, sizeof(hs_env));
    {
        const TriPiJson *jhmd = tripi_json_get(j, "hybrid_state_media_digest");
        if (jhmd && jhmd->type != TRIPI_JSON_NULL) {
            const char *mds = NULL;
            size_t mdl = 0u;
            if (jhmd->type != TRIPI_JSON_STRING || !json_str_clean(jhmd, &mds, &mdl) ||
                mdl != 64u || !tripi_hybrid_fp_from_hex(mds, hs_pin_media_digest)) {
                tripi_fim_request_free(&fim_req);
                tripi_json_free(j);
                (void)send_http_error_param(conn, 400, "Bad Request", "hybrid_state_media_digest",
                                            "hybrid_state_media_digest must be a 64-hex SHA-256 string");
                return;
            }
            hs_has_pin_media_digest = true;
        }
        const TriPiJson *jhsp = tripi_json_get(j, "hybrid_state_page_handle");
        if ((!jhsp || jhsp->type == TRIPI_JSON_NULL) &&
            (hs_suffix_mode || hs_extend_media || hs_has_pin_media_digest)) {
            tripi_fim_request_free(&fim_req);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "hybrid_state_page_handle",
                                        "hybrid_state_suffix_mode/extend_media/media_digest require hybrid_state_page_handle");
            return;
        }
        if (jhsp && jhsp->type != TRIPI_JSON_NULL) {
            const char *hs_handle = NULL;
            size_t hs_hlen = 0u;
            if (jhsp->type != TRIPI_JSON_STRING || !json_str_clean(jhsp, &hs_handle, &hs_hlen) ||
                !tripi_hybrid_handle_valid(hs_handle)) {
                tripi_fim_request_free(&fim_req);
                tripi_json_free(j);
                (void)send_http_error_param(conn, 400, "Bad Request", "hybrid_state_page_handle",
                                            "hybrid_state_page_handle must be a valid page handle string");
                return;
            }
            if (has_fim) {
                tripi_fim_request_free(&fim_req);
                tripi_json_free(j);
                (void)send_http_error_param(conn, 400, "Bad Request", "hybrid_state_page_handle",
                                            "hybrid_state_page_handle cannot be combined with FIM suffix");
                return;
            }
            if (!eff_tenant[0] || !srv->hybrid_cache) {
                tripi_fim_request_free(&fim_req);
                tripi_json_free(j);
                (void)send_http_error_param(conn, 400, "Bad Request", "tenant_id",
                                            "hybrid-state restore requires a tenant and an initialized page cache");
                return;
            }
            const TriPiJson *jn  = tripi_json_get(j, "n");
            const TriPiJson *jbo = tripi_json_get(j, "best_of");
            if ((jn && jn->type == TRIPI_JSON_NUMBER && jn->v.num > 1.0) ||
                (jbo && jbo->type == TRIPI_JSON_NUMBER && jbo->v.num > 1.0)) {
                tripi_fim_request_free(&fim_req);
                tripi_json_free(j);
                (void)send_http_error_param(conn, 400, "Bad Request", "hybrid_state_page_handle",
                                            "hybrid-state restore is single-stream only (n and best_of must be 1)");
                return;
            }
            /* Reject enable_thinking / reasoning_effort on hybrid-state continuations (SECURITY.md §2.3). */
            bool hs_think_req = tripi_json_get_bool(j, "enable_thinking", false);
            const TriPiJson *jctk = tripi_json_get(j, "chat_template_kwargs");
            if (!hs_think_req && jctk && jctk->type == TRIPI_JSON_OBJECT) {
                hs_think_req = tripi_json_get_bool(jctk, "enable_thinking", false);
            }
            const TriPiJson *jre = tripi_json_get(j, "reasoning_effort");
            if ((!jre || jre->type == TRIPI_JSON_NULL) && jctk && jctk->type == TRIPI_JSON_OBJECT) {
                jre = tripi_json_get(jctk, "reasoning_effort");
            }
            if (!hs_think_req && jre && jre->type != TRIPI_JSON_NULL) {
                const char *res = NULL;
                size_t rel = 0u;
                if (!json_str_clean(jre, &res, &rel) ||
                    (strcasecmp(res, "off") != 0 && strcasecmp(res, "none") != 0)) {
                    hs_think_req = true;
                }
            }
            if (hs_think_req) {
                tripi_fim_request_free(&fim_req);
                tripi_json_free(j);
                (void)send_http_error_param(conn, 400, "Bad Request", "enable_thinking",
                                            "enable_thinking and reasoning_effort must be false/off when hybrid_state_page_handle is set");
                return;
            }
            TriPiHybridPageInfo hs_info;
            memset(&hs_info, 0, sizeof(hs_info));
            if (!tripi_hybrid_cache_get_envelope(srv->hybrid_cache, eff_tenant, hs_handle,
                                                 &hs_info, &hs_env)) {
                tripi_fim_request_free(&fim_req);
                tripi_json_free(j);
                (void)send_http_error_param(conn, 400, "Bad Request", "hybrid_state_page_handle",
                                            "hybrid-state page handle not found for tenant");
                return;
            }
            const TriPiJson *jfam = tripi_json_get(j, "hybrid_state_family");
            if (jfam && jfam->type != TRIPI_JSON_NULL) {
                const char *fams = NULL;
                size_t faml = 0u;
                if (!json_str_clean(jfam, &fams, &faml) ||
                    strcmp(fams, tripi_hybrid_family_name(hs_info.family)) != 0) {
                    tripi_fim_request_free(&fim_req);
                    tripi_json_free(j);
                    (void)send_http_error_param(conn, 400, "Bad Request", "hybrid_state_family",
                                                "hybrid-state page family does not match the requested family");
                    return;
                }
            }
            hybrid_state_req = true;
            snprintf(hs_hdl, sizeof(hs_hdl), "%s", hs_handle);
            hs_page_info = hs_info;
            if (hs_has_pin_media_digest) {
                if (!hs_env.mm_meta.present ||
                    (hs_env.mm_meta.mm_flags & (uint8_t)TRIPI_HYBRID_MM_FLAG_HAS_MEDIA) == 0u ||
                    !tripi_hybrid_ct_eq32(hs_pin_media_digest, hs_env.mm_meta.media_digest)) {
                    tripi_fim_request_free(&fim_req);
                    tripi_json_free(j);
                    (void)send_http_error_param(conn, 400, "Bad Request", "hybrid_state_media_digest",
                                                "hybrid_state_media_digest does not match page envelope");
                    return;
                }
            }
        }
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
        tripi_fim_request_free(&fim_req);
        tripi_json_free(j);
        (void)send_http_error(conn, rec_http_status,
                              (rec_http_status == 403) ? "Forbidden" : "Internal Server Error",
                              rec_err[0] ? rec_err : "recall forbidden in scoped mode");
        return;
    }
    bool recall_auto_trig = (!explicit_recall_pos && eff_should_recall);

    /* S7: Extract base model ID when `base+adapter` syntax is used under --lora-registry */
    char base_model_buf[128];
    const char *base_model_sel = server_lora_extract_base_model(srv, req_model, base_model_buf);
    const TriPiJson *jadapters = tripi_json_get(j, "adapters");
    bool has_lora_req = (jadapters && jadapters->type != TRIPI_JSON_NULL) ||
                        (req_model && strchr(req_model, '+') != NULL && srv->lora_registry != NULL);
    float req_lora_scale = 1.0f;
    char ls_err[128] = {0};
    int ls_rc = server_parse_json_lora_scale(j, &req_lora_scale, ls_err, sizeof(ls_err));
    if (ls_rc < 0) {
        tripi_fim_request_free(&fim_req);
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "lora_scale", ls_err);
        return;
    }
    bool has_req_lora_scale = (ls_rc > 0);
    if (has_req_lora_scale && has_lora_req) {
        tripi_fim_request_free(&fim_req);
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "lora_scale",
                                    "lora_scale cannot be combined with per-request adapters");
        return;
    }
    if ((jadapters && jadapters->type != TRIPI_JSON_NULL) && !srv->lora_registry) {
        tripi_fim_request_free(&fim_req);
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "adapters",
                                    "request-selected LoRA adapters require --lora-registry");
        return;
    }

    /* S5: Resolve requested model + role compatibility & acquire generation-checked lease
     * BEFORE reading any model-specific defaults, caches, tokenizer, or scheduler! */
    TriPiModelLease mlease;
    memset(&mlease, 0, sizeof(mlease));
    int mhttp = 500;
    char merr_res[256] = {0};
    if (tripi_server_models_resolve_and_acquire(
            srv->models, (base_model_sel && base_model_sel[0]) ? base_model_sel : NULL,
            is_chat ? TRIPI_SRV_OP_CHAT : TRIPI_SRV_OP_COMPLETION,
            false, &mlease, &mhttp, merr_res, sizeof(merr_res)) != TRIPI_SRV_MODELS_OK) {
        tripi_fim_request_free(&fim_req);
        tripi_json_free(j);
        (void)send_http_error_ex(conn, mhttp, NULL, (mhttp == 503) ? 1 : 0, "model",
                                 merr_res[0] ? merr_res : "model unavailable");
        return;
    }
    TriPiModelRuntime *rt = tripi_server_models_lease_runtime(&mlease);
    if (!rt || !rt->eng || !rt->sched || !rt->tok) {
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_fim_request_free(&fim_req);
        tripi_json_free(j);
        (void)send_http_error(conn, 503, "Service Unavailable", "model runtime not ready");
        return;
    }
    if (mguard) tripi_metrics_guard_set_model(mguard, rt->model_id);
    if (has_req_lora_scale && !rt->info.has_lora) {
        bool is_g4 = (rt->info.family == TRIPI_FAMILY_GEMMA4);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_fim_request_free(&fim_req);
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "lora_scale",
                                    is_g4
                                    ? "per-request lora_scale requires a runtime --lora adapter; Gemma-4 runs fused TNPU0003/TNPU0004 binary graphs (use an offline-merged GGUF)"
                                    : "per-request lora_scale requires a runtime --lora adapter");
        return;
    }

    /* S7: Post-auth authorized LoRA resolution & refcounted lease acquisition */
    TriPiLoraSelection lora_sel;
    TriPiLoraLease lora_lease;
    memset(&lora_sel, 0, sizeof(lora_sel));
    memset(&lora_lease, 0, sizeof(lora_lease));
    if (has_lora_req && srv->lora_registry) {
        TriPiLoraBackendTarget ltarget;
        tripi_lora_backend_target_from_info(&rt->info, rt->model_id, false, &ltarget);
        int lhttp = 400;
        char lerr[256] = {0};
        if (tripi_lora_registry_resolve(
                srv->lora_registry, tripi_auth_mode(&srv->auth),
                (rctx && rctx->has_principal) ? &rctx->principal : NULL,
                req_model, jadapters, &ltarget,
                server_lora_known_model_cb, srv,
                &lora_sel, &lhttp, lerr, sizeof(lerr)) != TRIPI_LORA_REG_OK ||
            tripi_lora_registry_acquire(
                srv->lora_registry, &lora_sel, &lora_lease,
                &lhttp, lerr, sizeof(lerr)) != TRIPI_LORA_REG_OK) {
            tripi_lora_registry_release(&lora_lease);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_fim_request_free(&fim_req);
            tripi_json_free(j);
            (void)send_http_error_ex(conn, lhttp >= 400 ? lhttp : 400, NULL, 0, "adapters",
                                     lerr[0] ? lerr : "LoRA adapter resolution failed");
            return;
        }
    }

    /* P2: Shared OpenAI generation parameter, extended sampler, logprobs, strict-grammar,
     * and capability-first speculation validation (preserves defaults byte-compatibly). */
    TriPiGenCompatResult compat_res;
    TriPiGenCompatError  compat_err;
    tripi_gen_compat_result_init(&compat_res);
    memset(&compat_err, 0, sizeof(compat_err));
    {
        TriPiJson *j_compat_owned = NULL;
        const TriPiJson *j_compat = server_compat_view_openai_json(j, &j_compat_owned);
        int crc = tripi_gen_compat_parse_openai(
            j_compat, is_chat, &rt->info, &rt->default_gp, NULL, 0, &compat_res, &compat_err);
        tripi_json_free(j_compat_owned);
        if (crc != 0) {
            tripi_gen_compat_result_free(&compat_res);
            tripi_lora_registry_release(&lora_lease);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_fim_request_free(&fim_req);
            tripi_json_free(j);
            (void)send_http_error_ex(conn, compat_err.http_status >= 400 ? compat_err.http_status : 400,
                                     NULL, 0, compat_err.param[0] ? compat_err.param : NULL,
                                     compat_err.message[0] ? compat_err.message : "invalid generation parameters");
            return;
        }
        if (compat_res.spec_bypassed ||
            (compat_res.opts.constraint_strict && compat_res.opts.constraint_kind != TRIPI_CONSTRAINT_NONE)) {
            TriPiGenCompatMetricObs cobs;
            memset(&cobs, 0, sizeof(cobs));
            cobs.spec_bypassed      = compat_res.spec_bypassed;
            cobs.spec_bypass_reason = compat_res.spec_bypass_reason;
            cobs.grammar_active     = (compat_res.opts.constraint_strict &&
                                       compat_res.opts.constraint_kind != TRIPI_CONSTRAINT_NONE);
            cobs.grammar_compile_ms = compat_res.grammar_compile_ms;
            tripi_gen_compat_record_h3_metrics(srv->metrics, mguard, &cobs);
        }
    }

    TriPiGenParams gp = compat_res.gp;

    /* Optional Tier 2 #8 MKKV v1/v2 page payload (model-scoped cache!) */
    uint8_t *mkkv_blob = NULL;
    TriPiMkkvCacheEntry   *mkkv_ref      = NULL;
    TriPiMkkvHydratedPage *mkkv_hydrated = NULL;
    size_t   mkkv_len  = 0;
    int32_t  mkkv_pos_offset = 0;
    int64_t  mkkv_captured_token_origin = 0;
    bool     has_mkkv_origin = false;
    uint32_t mkkv_n_tokens   = 0;
    TriPiMkkvDigestPins mkkv_pins;
    memset(&mkkv_pins, 0, sizeof(mkkv_pins));
    const char *mkkv_handle_str = NULL;
    const TriPiJson *jmkkv   = tripi_json_get(j, "mongrel_kv_v2_b64");
    const TriPiJson *jhandle = tripi_json_get(j, "mongrel_kv_page_handle");
    const TriPiJson *jsculpt = tripi_json_get(j, "mongrel_kv_attn_sculpt");
    bool has_jmkkv   = (jmkkv && jmkkv->type != TRIPI_JSON_NULL);
    bool has_jhandle = (jhandle && jhandle->type != TRIPI_JSON_NULL);
    bool has_jsculpt = (jsculpt && jsculpt->type != TRIPI_JSON_NULL);
    {
        const char *bad_pin_param = NULL;
        char pin_err[256] = {0};
        if (parse_mkkv_pins_and_origin_json(j, &mkkv_pins, &has_mkkv_origin,
                                            &mkkv_captured_token_origin,
                                            &bad_pin_param, pin_err, sizeof(pin_err)) != 0) {
            tripi_gen_compat_result_free(&compat_res);
            tripi_lora_registry_release(&lora_lease);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_fim_request_free(&fim_req);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request",
                                        bad_pin_param ? bad_pin_param : "expected_sha256",
                                        pin_err[0] ? pin_err : "invalid MKKV integrity pin or origin");
            return;
        }
        if ((mkkv_pins.has_expected_crc32 || mkkv_pins.has_expected_sha256 || has_mkkv_origin) &&
            !(has_jmkkv || has_jhandle)) {
            tripi_gen_compat_result_free(&compat_res);
            tripi_lora_registry_release(&lora_lease);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_fim_request_free(&fim_req);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request",
                                        mkkv_pins.has_expected_crc32 ? "expected_crc32"
                                        : (mkkv_pins.has_expected_sha256 ? "expected_sha256"
                                                                         : "captured_token_origin"),
                                        "MKKV integrity pins / captured_token_origin require mongrel_kv_v2_b64 or mongrel_kv_page_handle");
            return;
        }
    }
    TriPiMkkvAttnSculpt mkkv_sculpt;
    tripi_mkkv_attn_sculpt_default(&mkkv_sculpt);
    if (has_jsculpt && !(has_jmkkv || has_jhandle)) {
        tripi_gen_compat_result_free(&compat_res);
        tripi_lora_registry_release(&lora_lease);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_fim_request_free(&fim_req);
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_attn_sculpt",
                                    "mongrel_kv_attn_sculpt requires mongrel_kv_v2_b64 or mongrel_kv_page_handle");
        return;
    }
    if (hybrid_state_req && (has_jmkkv || has_jhandle)) {
        tripi_gen_compat_result_free(&compat_res);
        tripi_lora_registry_release(&lora_lease);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_fim_request_free(&fim_req);
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "hybrid_state_page_handle",
                                    "cannot combine hybrid_state_page_handle with mongrel_kv_v2_b64 or mongrel_kv_page_handle");
        return;
    }
    if (has_jmkkv && has_jhandle) {
        tripi_gen_compat_result_free(&compat_res);
        tripi_lora_registry_release(&lora_lease);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_fim_request_free(&fim_req);
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_page_handle",
                                    "cannot specify both mongrel_kv_v2_b64 and mongrel_kv_page_handle");
        return;
    }
    if ((has_jmkkv || has_jhandle) &&
        lora_sel.n_items > 0u && !tripi_lora_selection_compatible_with_mkkv(&lora_sel, NULL)) {
        tripi_gen_compat_result_free(&compat_res);
        tripi_lora_registry_release(&lora_lease);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_fim_request_free(&fim_req);
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request",
                                    has_jhandle ? "mongrel_kv_page_handle" : "mongrel_kv_v2_b64",
                                    "mongrel_kv_v2 page reuse is disabled while request-selected LoRA adapters are active");
        return;
    }
    if (has_jmkkv || has_jhandle) {
        if (has_fim || tripi_fanout_is_multi(&fspec)) {
            tripi_gen_compat_result_free(&compat_res);
            tripi_lora_registry_release(&lora_lease);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_fim_request_free(&fim_req);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request",
                                        has_jhandle ? "mongrel_kv_page_handle" : "mongrel_kv_v2_b64",
                                        "mongrel_kv_v2 cannot be combined with FIM suffix or multi-choice fan-out");
            return;
        }
        if (!server_rt_supports_mkkv(rt)) {
            tripi_gen_compat_result_free(&compat_res);
            tripi_lora_registry_release(&lora_lease);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_fim_request_free(&fim_req);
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
                tripi_gen_compat_result_free(&compat_res);
                tripi_lora_registry_release(&lora_lease);
                (void)tripi_server_models_release_lease(srv->models, &mlease);
                tripi_fim_request_free(&fim_req);
                tripi_json_free(j);
                (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_pos_offset",
                                            "mongrel_kv_pos_offset must be a non-negative integer");
                return;
            }
            mkkv_pos_offset = (int32_t)jpoff->v.num;
        }
        if (server_rt_is_muse_mkkv(rt) && mkkv_pos_offset != 0) {
            tripi_gen_compat_result_free(&compat_res);
            tripi_lora_registry_release(&lora_lease);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_fim_request_free(&fim_req);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_pos_offset",
                                        "Muse Glimmer mongrel_kv_v2 requires pos_offset=0");
            return;
        }
        if (has_jsculpt) {
            if (!rt->eng || !tripi_engine_has_mkkv_attn_sculpt(rt->eng)) {
                tripi_gen_compat_result_free(&compat_res);
                tripi_lora_registry_release(&lora_lease);
                (void)tripi_server_models_release_lease(srv->models, &mlease);
                tripi_fim_request_free(&fim_req);
                tripi_json_free(j);
                (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_attn_sculpt",
                                            "server model/bundle does not support mongrel_kv_attn_sculpt");
                return;
            }
            char serr[256] = {0};
            if (parse_mkkv_attn_sculpt_json(jsculpt, &mkkv_sculpt, serr, sizeof(serr)) != 0) {
                tripi_gen_compat_result_free(&compat_res);
                tripi_lora_registry_release(&lora_lease);
                (void)tripi_server_models_release_lease(srv->models, &mlease);
                tripi_fim_request_free(&fim_req);
                tripi_json_free(j);
                (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_attn_sculpt",
                                            serr[0] ? serr : "invalid mongrel_kv_attn_sculpt");
                return;
            }
        }
    }
    if (has_jhandle) {
        size_t hlen = 0;
        if (!rt->mkkv_cache || !json_str_clean(jhandle, &mkkv_handle_str, &hlen) ||
            !tripi_mkkv_cache_handle_valid(mkkv_handle_str)) {
            tripi_gen_compat_result_free(&compat_res);
            tripi_lora_registry_release(&lora_lease);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_fim_request_free(&fim_req);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_page_handle",
                                        "invalid mongrel_kv_page_handle");
            return;
        }
    } else if (has_jmkkv) {
        if (jmkkv->type != TRIPI_JSON_STRING || !jmkkv->v.str.s || jmkkv->v.str.len == 0) {
            tripi_gen_compat_result_free(&compat_res);
            tripi_lora_registry_release(&lora_lease);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_fim_request_free(&fim_req);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_v2_b64",
                                        "mongrel_kv_v2_b64 must be a non-empty base64 string");
            return;
        }
        if (tripi_base64_decode(jmkkv->v.str.s, jmkkv->v.str.len, &mkkv_blob, &mkkv_len) != 0) {
            free(mkkv_blob);
            tripi_gen_compat_result_free(&compat_res);
            tripi_lora_registry_release(&lora_lease);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_fim_request_free(&fim_req);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_v2_b64",
                                        "invalid base64 payload in mongrel_kv_v2_b64");
            return;
        }
        char merr[256] = {0};
        if (rt->info.family == TRIPI_FAMILY_GEMMA4 || server_rt_is_muse_mkkv(rt)) {
            TriPiMkkvParsed mp_pre;
            if (tripi_mkkv_parse(mkkv_blob, mkkv_len, &mp_pre, merr, sizeof(merr)) == 0 &&
                mp_pre.scope_id == TRIPI_MKKV_SCOPE_GENERIC_MLA) {
                mkkv_free_local_state(rt->mkkv_cache, &mkkv_blob, &mkkv_hydrated);
                tripi_gen_compat_result_free(&compat_res);
                tripi_lora_registry_release(&lora_lease);
                (void)tripi_server_models_release_lease(srv->models, &mlease);
                tripi_fim_request_free(&fim_req);
                tripi_json_free(j);
                (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_v2_b64",
                                            (rt->info.family == TRIPI_FAMILY_GEMMA4)
                                                ? "MKKV scope_id=9 (generic_mla) is K-only and unsupported on 2-plane Gemma-4 runner"
                                                : "Muse Glimmer requires scope_id=8 generic_global MKKV pages");
                return;
            }
            merr[0] = '\0';
        }
        int hyd_rope_dim = 0;
        double hyd_rope_base = 0.0;
        server_mkkv_rope_params(rt, &hyd_rope_dim, &hyd_rope_base);
        bool hyd_hit = false;
        /* Single-pass pin verification + parse + numeric validation + dequant + RoPE
         * (delta_pos = pos_offset - captured_token_origin), backed by the bounded
         * tenant-isolated hydrated FP16 cache so inline base64 validates & RoPEs ONCE. */
        if (tripi_mkkv_cache_get_or_hydrate_blob(
                rt->mkkv_cache, eff_tenant,
                mkkv_blob, mkkv_len,
                mkkv_pos_offset, mkkv_captured_token_origin,
                hyd_rope_dim, hyd_rope_base,
                &mkkv_pins,
                &mkkv_hydrated, &hyd_hit,
                merr, sizeof(merr)) != 0) {
            mkkv_free_local_state(rt->mkkv_cache, &mkkv_blob, &mkkv_hydrated);
            tripi_gen_compat_result_free(&compat_res);
            tripi_lora_registry_release(&lora_lease);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_fim_request_free(&fim_req);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_v2_b64",
                                        merr[0] ? merr : "invalid MKKV v1/v2 payload");
            return;
        }
        if (rt->info.family == TRIPI_FAMILY_GEMMA4 &&
            mkkv_hydrated->scope_id == TRIPI_MKKV_SCOPE_GENERIC_MLA) {
            mkkv_free_local_state(rt->mkkv_cache, &mkkv_blob, &mkkv_hydrated);
            tripi_gen_compat_result_free(&compat_res);
            tripi_lora_registry_release(&lora_lease);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_fim_request_free(&fim_req);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_v2_b64",
                                        "MKKV scope_id=9 (generic_mla) is K-only and unsupported on 2-plane Gemma-4 runner");
            return;
        }
        (void)hyd_hit;
        mkkv_n_tokens = mkkv_hydrated->n_tokens;
        if (server_rt_is_muse_mkkv(rt)) {
            char mgerr[256] = {0};
            if (!server_muse_validate_mkkv_hydrated(rt, mkkv_hydrated, mgerr, sizeof(mgerr))) {
                mkkv_free_local_state(rt->mkkv_cache, &mkkv_blob, &mkkv_hydrated);
                tripi_gen_compat_result_free(&compat_res);
                tripi_lora_registry_release(&lora_lease);
                (void)tripi_server_models_release_lease(srv->models, &mlease);
                tripi_fim_request_free(&fim_req);
                tripi_json_free(j);
                (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_v2_b64",
                                            mgerr[0] ? mgerr : "invalid Muse Glimmer MKKV page geometry");
                return;
            }
        }
    }
    const bool has_mkkv = (has_jhandle || mkkv_blob != NULL);

    /* Prompt preparation: either P4 built-in FIM (non-chat with `suffix`) OR P1 shared prep */
    TriPiMmPrepared          mprep;
    TriPiMkkvRouteDecision   mkkv_auto_dec;
    TriPiMkkvRouteBinding    mkkv_auto_bind;
    ServerRecallInjectResult rres;
    TriPiPromptPrepared      prep;
    TriPiFimPrepared         fim_prep;
    TriPiJson               *ctx_mod_jmsgs = NULL;
    bool                     ctx_inval_ckpts = false;
    TriPiCtxPolicyResult     shift_res;
    bool                     used_shift = false;
    memset(&mprep, 0, sizeof(mprep));
    memset(&mkkv_auto_dec, 0, sizeof(mkkv_auto_dec));
    mkkv_auto_dec.fallback_to_text = true;
    memset(&mkkv_auto_bind, 0, sizeof(mkkv_auto_bind));
    memset(&rres, 0, sizeof(rres));
    memset(&prep, 0, sizeof(prep));
    memset(&fim_prep, 0, sizeof(fim_prep));
    memset(&shift_res, 0, sizeof(shift_res));

    const int32_t *eff_prompt_ids = NULL;
    int32_t        eff_n_prompt   = 0;
    int32_t        eff_prefix_len = 0;
    const char    *echo_prefix    = NULL;
    size_t         echo_prefix_len = 0u;

    if (!is_chat && has_fim) {
        TriPiFimPolicy fpol;
        int fim_http = 400;
        char fim_err[256] = {0};
        if (tripi_fim_resolve_policy(rt->tok, rt->info.arch, tripi_engine_gguf(rt->eng),
                                     &fpol, &fim_http, fim_err, sizeof(fim_err)) != 0) {
            mkkv_free_local_state(rt->mkkv_cache, &mkkv_blob, &mkkv_hydrated);
            tripi_gen_compat_result_free(&compat_res);
            tripi_lora_registry_release(&lora_lease);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_fim_request_free(&fim_req);
            tripi_json_free(j);
            (void)send_http_error_param(conn, fim_http >= 400 ? fim_http : 400,
                                        NULL, "suffix",
                                        fim_err[0] ? fim_err : "model does not support FIM");
            return;
        }
        fim_req.max_prompt_toks = (rt->info.tmax > 1) ? (rt->info.tmax - 1) : 0;
        if (tripi_fim_build(rt->tok, &fpol, &fim_req, &fim_prep,
                            &fim_http, fim_err, sizeof(fim_err)) != 0) {
            tripi_fim_prepared_free(&fim_prep);
            mkkv_free_local_state(rt->mkkv_cache, &mkkv_blob, &mkkv_hydrated);
            tripi_gen_compat_result_free(&compat_res);
            tripi_lora_registry_release(&lora_lease);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_fim_request_free(&fim_req);
            tripi_json_free(j);
            (void)send_http_error_param(conn, fim_http >= 400 ? fim_http : 400,
                                        NULL, "suffix",
                                        fim_err[0] ? fim_err : "failed to build FIM prompt");
            return;
        }
        eff_prompt_ids  = fim_prep.prompt_ids;
        eff_n_prompt    = fim_prep.n_prompt;
        eff_prefix_len  = 0;
        echo_prefix     = fim_req.prefix;
        echo_prefix_len = fim_req.prefix_len;
        if (rt->info.tmax > 0 && eff_n_prompt + gp.max_new > rt->info.tmax) {
            int32_t avail = rt->info.tmax - eff_n_prompt;
            if (avail < 1) avail = 1;
            gp.max_new = avail;
        }
    } else {
        /* P1: Lower OpenAI JSON into protocol-neutral immutable TriPiPromptRequest */
        TriPiPromptRequest preq;
        char perr[256] = {0};
        if (tripi_prompt_from_openai_json(j, is_chat, &preq, perr, sizeof(perr)) != 0) {
            mkkv_free_local_state(rt->mkkv_cache, &mkkv_blob, &mkkv_hydrated);
            tripi_gen_compat_result_free(&compat_res);
            tripi_lora_registry_release(&lora_lease);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_fim_request_free(&fim_req);
            tripi_json_free(j);
            (void)send_http_error(conn, 400, "Bad Request", perr[0] ? perr : "invalid prompt request");
            return;
        }

        if (!is_chat && echo_req) {
            echo_prefix     = preq.raw_prompt;
            echo_prefix_len = preq.raw_prompt_len;
        }

        const bool hs_is_mm_v3 = (hybrid_state_req && is_chat &&
                                  hs_page_info.family == TRIPI_HYBRID_FAMILY_QWEN4 &&
                                  hs_env.version == TRIPI_HYBRID_VERSION_V3 &&
                                  hs_env.mm_meta.present &&
                                  (hs_env.mm_meta.mm_flags & (uint8_t)TRIPI_HYBRID_MM_FLAG_HAS_MEDIA) != 0u);
        bool hs_handled_mm_v3 = false;

        if (hybrid_state_req && (hs_suffix_mode || hs_extend_media) && !hs_is_mm_v3) {
            tripi_prompt_req_free_owned(&preq);
            mkkv_free_local_state(rt->mkkv_cache, &mkkv_blob, &mkkv_hydrated);
            tripi_gen_compat_result_free(&compat_res);
            tripi_lora_registry_release(&lora_lease);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_fim_request_free(&fim_req);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "hybrid_state_page_handle",
                                        "hybrid_state_suffix_mode/extend_media require a multimodal MHSP v3 page");
            return;
        }

        char mm_err[256] = {0};
        if (hs_is_mm_v3) {
            if (has_mkkv) {
                tripi_prompt_req_free_owned(&preq);
                mkkv_free_local_state(rt->mkkv_cache, &mkkv_blob, &mkkv_hydrated);
                tripi_gen_compat_result_free(&compat_res);
                tripi_lora_registry_release(&lora_lease);
                (void)tripi_server_models_release_lease(srv->models, &mlease);
                tripi_fim_request_free(&fim_req);
                tripi_json_free(j);
                (void)send_http_error_param(conn, 400, "Bad Request", "hybrid_state_page_handle",
                                            "hybrid_state_page_handle cannot be combined with mongrel_kv_v2");
                return;
            }
            preq.max_new                  = gp.max_new;
            preq.has_mkkv                 = false;
            preq.has_hybrid_state         = true;
            preq.tenant_id                = eff_tenant;
            preq.conversation_id          = conv_id;
            preq.prefix_cache             = NULL;
            preq.disable_prefix_reuse     = true;
            preq.enable_thinking          = false;
            preq.enable_thinking_explicit = true;
            if (!preq.tool_parser_explicit) preq.tool_parser = rt->tool_parser;

            TriPiPromptModelCtx pmctx;
            server_fill_prompt_model_ctx(rt, &pmctx);
            char hme[256] = {0};
            if (server_hybrid_prepare_mm_v3_restore(
                    srv, rt, &pmctx, &preq, eff_tenant, hs_hdl, &hs_page_info, &hs_env,
                    hs_suffix_mode, hs_extend_media, disable_vis_cache_req,
                    &mprep, &prep, hme, sizeof(hme)) != 0) {
                tripi_prompt_req_free_owned(&preq);
                tripi_prompt_prepared_free(&prep);
                tripi_mm_prepared_free(&mprep);
                mkkv_free_local_state(rt->mkkv_cache, &mkkv_blob, &mkkv_hydrated);
                tripi_gen_compat_result_free(&compat_res);
                tripi_lora_registry_release(&lora_lease);
                (void)tripi_server_models_release_lease(srv->models, &mlease);
                tripi_fim_request_free(&fim_req);
                tripi_json_free(j);
                (void)send_http_error_param(conn, 400, "Bad Request", "hybrid_state_page_handle",
                                            hme[0] ? hme : "MHSP v3 multimodal restore rejected");
                return;
            }
            tripi_prompt_req_free_owned(&preq);
            hs_handled_mm_v3 = true;
        }

        if (!hs_handled_mm_v3 && is_chat && preq.jmsgs && tripi_mm_messages_have_media(preq.jmsgs)) {
            if (has_mkkv || hybrid_state_req) {
                tripi_prompt_req_free_owned(&preq);
                mkkv_free_local_state(rt->mkkv_cache, &mkkv_blob, &mkkv_hydrated);
                tripi_gen_compat_result_free(&compat_res);
                tripi_lora_registry_release(&lora_lease);
                (void)tripi_server_models_release_lease(srv->models, &mlease);
                tripi_fim_request_free(&fim_req);
                tripi_json_free(j);
                (void)send_http_error_param(conn, 400, "Bad Request",
                                            hybrid_state_req ? "hybrid_state_page_handle"
                                                             : (has_jhandle ? "mongrel_kv_page_handle" : "mongrel_kv_v2_b64"),
                                            hybrid_state_req
                                            ? "hybrid_state_page_handle cannot be combined with multimodal media"
                                            : "mongrel_kv_v2 cannot be combined with multimodal media");
                return;
            }
            if (!rt->mm) {
                tripi_prompt_req_free_owned(&preq);
                mkkv_free_local_state(rt->mkkv_cache, &mkkv_blob, &mkkv_hydrated);
                tripi_gen_compat_result_free(&compat_res);
                tripi_lora_registry_release(&lora_lease);
                (void)tripi_server_models_release_lease(srv->models, &mlease);
                tripi_fim_request_free(&fim_req);
                tripi_json_free(j);
                (void)send_http_error(conn, 400, "Bad Request",
                                      "multimodal input received, but selected model has no --mmproj vision projector");
                return;
            }
            int mrc = server_run_mm_prepare(rt, preq.jmsgs, disable_vis_cache_req, 0,
                                            &mprep, mm_err, sizeof(mm_err));
            if (mrc != 0) {
                tripi_prompt_req_free_owned(&preq);
                tripi_mm_prepared_free(&mprep);
                mkkv_free_local_state(rt->mkkv_cache, &mkkv_blob, &mkkv_hydrated);
                tripi_gen_compat_result_free(&compat_res);
                tripi_lora_registry_release(&lora_lease);
                (void)tripi_server_models_release_lease(srv->models, &mlease);
                tripi_fim_request_free(&fim_req);
                tripi_json_free(j);
                (void)send_http_error(conn, 400, "Bad Request", mm_err[0] ? mm_err : "multimodal preprocessing failed");
                return;
            }
            preq.precomputed_mm = &mprep;
        }

        if (!hs_handled_mm_v3) {
        /* P4: Opt-in context overflow policy (TRUNCATE / SUMMARIZE; default REJECT is a no-op) */
        if (is_chat && preq.jmsgs && !mprep.has_media && !has_mkkv && !hybrid_state_req &&
            srv->ctx_overflow_mode != TRIPI_CTX_OVERFLOW_REJECT) {
            int ctx_http = 400;
            char ctx_err[256] = {0};
            if (server_apply_ctx_overflow_for_chat(
                    srv, rt, eff_tenant, preq.jmsgs, gp.max_new,
                    &ctx_mod_jmsgs, &ctx_inval_ckpts,
                    &ctx_http, ctx_err, sizeof(ctx_err)) != 0) {
                tripi_prompt_req_free_owned(&preq);
                tripi_mm_prepared_free(&mprep);
                mkkv_free_local_state(rt->mkkv_cache, &mkkv_blob, &mkkv_hydrated);
                tripi_gen_compat_result_free(&compat_res);
                tripi_lora_registry_release(&lora_lease);
                (void)tripi_server_models_release_lease(srv->models, &mlease);
                tripi_fim_request_free(&fim_req);
                tripi_json_free(j);
                (void)send_http_error(conn, ctx_http >= 400 ? ctx_http : 400,
                                      server_http_status_text(ctx_http),
                                      ctx_err[0] ? ctx_err : "context overflow policy failed");
                return;
            }
            if (ctx_mod_jmsgs) {
                preq.jmsgs = ctx_mod_jmsgs;
                if (ctx_inval_ckpts) preq.disable_prefix_reuse = true;
            }
        }
        if (srv->ctx_overflow_mode == TRIPI_CTX_OVERFLOW_SHIFT && !hybrid_state_req) {
            preq.enforce_context_limit = false;
        }

        preq.max_new         = gp.max_new;
        preq.has_mkkv        = has_mkkv;
        preq.tenant_id       = eff_tenant;
        preq.conversation_id = conv_id;
        preq.prefix_cache    = (has_mkkv || hybrid_state_req) ? NULL : &rt->prefix_cache;
        if (!preq.tool_parser_explicit) {
            preq.tool_parser = rt->tool_parser;
        }

        TriPiPromptModelCtx pmctx;
        server_fill_prompt_model_ctx(rt, &pmctx);

        /* R6: Opt-in pre-merge automatic MKKV page routing (disabled under S7 LoRA or X1 fan-out) */
        bool lora_blocks_mkkv = (lora_sel.n_items > 0u &&
                                 !tripi_lora_selection_compatible_with_mkkv(&lora_sel, NULL));
        if (is_chat && srv->mkkv_router && !has_mkkv && !mprep.has_media && !hybrid_state_req &&
            !lora_blocks_mkkv && !tripi_fanout_is_multi(&fspec)) {
            server_try_mkkv_auto_route(
                srv, rt, &pmctx, &preq, preq.jmsgs, eff_tenant, gp.max_new,
                has_mkkv, mprep.has_media,
                (use_recall_explicit && !use_recall_req), eff_should_recall,
                &mkkv_auto_dec, &mkkv_auto_bind);
        }
        if (mkkv_auto_dec.use_mkkv && mkkv_auto_bind.page_ref != NULL) {
            preq.has_mkkv = true;
        }

        ServerRecallPromptCtx rcb_ctx;
        memset(&rcb_ctx, 0, sizeof(rcb_ctx));
        if (is_chat && srv->recall && !mprep.has_media && eff_should_recall && !hybrid_state_req &&
            !mkkv_auto_dec.skip_recall_text_merge) {
            server_prepare_recall_for_json_msgs(
                srv, rt, &preq, preq.jmsgs, gp.max_new,
                use_recall_explicit, use_recall_req, recall_auto_trig,
                budget_mode, budget_mode_explicit,
                (rctx && rctx->has_principal) ? &rctx->principal : NULL,
                eff_tenant, conv_id,
                mguard, &rcb_ctx, &rres);
        } else {
            preq.use_recall_explicit = true;
            preq.use_recall          = false;
        }

        preq.has_hybrid_state = hybrid_state_req;
        if (hybrid_state_req) {
            preq.enable_thinking          = false;
            preq.enable_thinking_explicit = true;
            preq.disable_prefix_reuse     = true;
        }
        int prc_prep = tripi_prompt_prepare(&pmctx, &preq, &prep, perr, sizeof(perr));
        server_recall_prompt_ctx_free(&rcb_ctx);
        tripi_prompt_req_free_owned(&preq);

        if (prc_prep != 0) {
            tripi_mkkv_route_binding_release(&mkkv_auto_bind);
            tripi_prompt_prepared_free(&prep);
            tripi_mm_prepared_free(&mprep);
            tripi_json_free(ctx_mod_jmsgs);
            mkkv_free_local_state(rt->mkkv_cache, &mkkv_blob, &mkkv_hydrated);
            tripi_gen_compat_result_free(&compat_res);
            tripi_lora_registry_release(&lora_lease);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_fim_request_free(&fim_req);
            tripi_json_free(j);
            (void)send_http_error(conn, 400, "Bad Request", perr[0] ? perr : "failed to prepare prompt");
            return;
        }
        } /* !hs_handled_mm_v3 */

        gp.max_new = prep.clamped_max_new;
        tripi_prompt_apply_to_gen_params(&prep, &gp);

        eff_prompt_ids = prep.prompt_ids;
        eff_n_prompt   = prep.n_prompt;
        eff_prefix_len = prep.prefix_len;

        if (hybrid_state_req) {
            const bool fam_match = (hs_page_info.family == TRIPI_HYBRID_FAMILY_CASCADE)
                                 ? (rt && rt->info.family == TRIPI_FAMILY_NEMOTRON_H)
                                 : (rt && tripi_info_supports_q4_mhsp(&rt->info));
            const char *hs_err = NULL;
            if (!fam_match) {
                hs_err = "hybrid-state page family does not match the loaded model family";
            } else if (hs_env.n_pos == 0u || (int32_t)hs_env.n_pos >= eff_n_prompt) {
                hs_err = "hybrid-state page positions must be a non-empty strict prefix of the prompt";
            } else {
                uint8_t got_sha[TRIPI_SHA256_BYTES];
                tripi_hybrid_prefix_token_sha256(eff_prompt_ids, hs_env.n_pos, got_sha);
                if (!tripi_hybrid_ct_eq32(got_sha, hs_env.prefix_token_sha256)) {
                    hs_err = "rendered prefix token digest does not match the hybrid-state page envelope";
                }
            }
            if (hs_err) {
                tripi_mkkv_route_binding_release(&mkkv_auto_bind);
                tripi_prompt_prepared_free(&prep);
                tripi_mm_prepared_free(&mprep);
                tripi_json_free(ctx_mod_jmsgs);
                mkkv_free_local_state(rt->mkkv_cache, &mkkv_blob, &mkkv_hydrated);
                tripi_gen_compat_result_free(&compat_res);
                tripi_lora_registry_release(&lora_lease);
                (void)tripi_server_models_release_lease(srv->models, &mlease);
                tripi_fim_request_free(&fim_req);
                tripi_json_free(j);
                (void)send_http_error_param(conn, 400, "Bad Request", "hybrid_state_page_handle", hs_err);
                return;
            }
        }

        /* P4: Experimental SHIFT policy (strictly layout-gated; rejects recurrent/Gemma4/Qwen4) */
        if (srv->ctx_overflow_mode == TRIPI_CTX_OVERFLOW_SHIFT &&
            !mprep.has_media && !has_mkkv && !hybrid_state_req) {
            int32_t eff_lim = (rt->info.effective_context_window > 0)
                            ? rt->info.effective_context_window : rt->info.tmax;
            if (eff_lim > 0 && eff_n_prompt + gp.max_new > eff_lim) {
                TriPiContextPolicy spol;
                tripi_ctx_policy_default(&spol, rt->info.tmax);
                spol.mode                  = TRIPI_CTX_OVERFLOW_SHIFT;
                spol.effective_window      = eff_lim;
                spol.output_reserve_tokens = (gp.max_new > 0) ? gp.max_new : 1;
                TriPiCtxKvLayoutInfo kvl;
                tripi_ctx_kv_layout_from_engine_info(&rt->info, &kvl);
                if (tripi_ctx_apply_token_shift_policy(&spol, &kvl, eff_prompt_ids, eff_n_prompt,
                                                       &shift_res) != TRIPI_CTX_OK) {
                    int s_http = (shift_res.http_status >= 400) ? shift_res.http_status : 400;
                    char s_err[256];
                    snprintf(s_err, sizeof(s_err), "%s",
                             shift_res.detail[0] ? shift_res.detail : "context shift rejected");
                    tripi_ctx_policy_result_free(&shift_res);
                    tripi_mkkv_route_binding_release(&mkkv_auto_bind);
                    tripi_prompt_prepared_free(&prep);
                    tripi_mm_prepared_free(&mprep);
                    tripi_json_free(ctx_mod_jmsgs);
                    mkkv_free_local_state(rt->mkkv_cache, &mkkv_blob, &mkkv_hydrated);
                    tripi_gen_compat_result_free(&compat_res);
                    tripi_lora_registry_release(&lora_lease);
                    (void)tripi_server_models_release_lease(srv->models, &mlease);
                    tripi_fim_request_free(&fim_req);
                    tripi_json_free(j);
                    (void)send_http_error(conn, s_http, server_http_status_text(s_http), s_err);
                    return;
                }
                if (shift_res.modified && shift_res.out_tokens && shift_res.n_out_tokens > 0) {
                    eff_prompt_ids = shift_res.out_tokens;
                    eff_n_prompt   = shift_res.n_out_tokens;
                    eff_prefix_len = 0;
                    ctx_inval_ckpts = true;
                    used_shift = true;
                }
            }
        }
    }

    const bool has_auto_mkkv = (mkkv_auto_dec.use_mkkv && mkkv_auto_bind.page_ref != NULL);
    const bool eff_has_mkkv  = (has_mkkv || has_auto_mkkv);

    /* Transfer P2 parsed TriPiReqOptions (extended sampler, logprobs, strict grammar, X2)
     * and merge P1/FIM stops + S7 LoRA identity into req_opts. */
    TriPiReqOptions req_opts = compat_res.opts;
    tripi_req_opts_init_default(&compat_res.opts);
    bool opts_ok = true;
    if (!is_chat && has_fim) {
        for (size_t si = 0u; si < fim_prep.n_stops && opts_ok; si++) {
            if (fim_prep.stop_ptrs[si] && fim_prep.stop_ptrs[si][0]) {
                if (tripi_req_opts_add_stop(&req_opts, fim_prep.stop_ptrs[si]) != 0) opts_ok = false;
            }
        }
        if (opts_ok && rt->model_namespace[0]) {
            if (tripi_req_opts_set_model_namespace(&req_opts, rt->model_namespace) != 0) opts_ok = false;
        }
        if (opts_ok && eff_tenant[0]) {
            if (tripi_req_opts_set_tenant_id(&req_opts, eff_tenant) != 0) opts_ok = false;
        }
    } else {
        if (tripi_prompt_apply_to_req_opts(&prep, &req_opts) != 0) opts_ok = false;
    }
    if (opts_ok && (ctx_inval_ckpts || eff_has_mkkv || hybrid_state_req)) {
        req_opts.state_option_flags |= TRIPI_STATE_OPT_NO_PREFIX_REUSE;
    }
    if (opts_ok) {
        if (lora_sel.n_items > 0u) {
            if (tripi_lora_selection_apply_req_opts(&lora_sel, &req_opts) != 0) opts_ok = false;
        } else if (rt->adapter_digest[0]) {
            bool has_memory_context = (eff_has_mkkv || rres.injected);
            float eff_lora_scale = has_req_lora_scale
                                 ? req_lora_scale
                                 : (has_memory_context ? srv->lora_memory_scale : srv->lora_plain_scale);
            if (tripi_req_opts_add_adapter(&req_opts, rt->adapter_digest, eff_lora_scale) != 0) opts_ok = false;
        }
    }
    if (!opts_ok) {
        tripi_ctx_policy_result_free(&shift_res);
        tripi_mkkv_route_binding_release(&mkkv_auto_bind);
        tripi_req_opts_destroy(&req_opts);
        tripi_gen_compat_result_free(&compat_res);
        tripi_fim_prepared_free(&fim_prep);
        tripi_prompt_prepared_free(&prep);
        tripi_mm_prepared_free(&mprep);
        tripi_json_free(ctx_mod_jmsgs);
        mkkv_free_local_state(rt->mkkv_cache, &mkkv_blob, &mkkv_hydrated);
        tripi_lora_registry_release(&lora_lease);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_fim_request_free(&fim_req);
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

    /* X1: Dispatch bounded multi-choice (`n > 1`) / `best_of` fan-out path! */
    if (tripi_fanout_is_multi(&fspec)) {
        server_handle_completions_fanout(
            srv, conn, rctx, rt, mlease.entry_index, &fspec,
            req_id, created, seq, is_chat, include_usage,
            (!is_chat && echo_req), echo_prefix, echo_prefix_len,
            (!is_chat && has_fim) ? NULL : &prep,
            eff_prompt_ids, eff_n_prompt,
            (ctx_inval_ckpts || used_shift) ? 0 : eff_prefix_len,
            jtools, jresponse_format, &gp, &req_opts,
            eff_tenant, &mprep, sched_prio, sched_timeout_ms);
        tripi_ctx_policy_result_free(&shift_res);
        tripi_mkkv_route_binding_release(&mkkv_auto_bind);
        tripi_req_opts_destroy(&req_opts);
        tripi_gen_compat_result_free(&compat_res);
        tripi_fim_prepared_free(&fim_prep);
        tripi_prompt_prepared_free(&prep);
        tripi_mm_prepared_free(&mprep);
        tripi_json_free(ctx_mod_jmsgs);
        mkkv_free_local_state(rt->mkkv_cache, &mkkv_blob, &mkkv_hydrated);
        tripi_lora_registry_release(&lora_lease);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_fim_request_free(&fim_req);
        tripi_json_free(j);
        return;
    }

    if (has_mkkv) {
        if (mprep.has_media) {
            tripi_ctx_policy_result_free(&shift_res);
            tripi_req_opts_destroy(&req_opts);
            tripi_gen_compat_result_free(&compat_res);
            tripi_fim_prepared_free(&fim_prep);
            tripi_prompt_prepared_free(&prep);
            mkkv_free_local_state(rt->mkkv_cache, &mkkv_blob, &mkkv_hydrated);
            tripi_mm_prepared_free(&mprep);
            tripi_json_free(ctx_mod_jmsgs);
            tripi_lora_registry_release(&lora_lease);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_fim_request_free(&fim_req);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_v2_b64",
                                        "mongrel_kv_v2_b64 cannot be combined with multimodal media");
            return;
        }
        if (has_jhandle) {
            bool pin_mismatch = false;
            char pin_err[256] = {0};
            mkkv_ref = tripi_mkkv_cache_get_ref_verified(
                rt->mkkv_cache, eff_tenant, mkkv_handle_str,
                &mkkv_pins, &pin_mismatch, pin_err, sizeof(pin_err));
            if (!mkkv_ref) {
                tripi_ctx_policy_result_free(&shift_res);
                tripi_req_opts_destroy(&req_opts);
                tripi_gen_compat_result_free(&compat_res);
                tripi_fim_prepared_free(&fim_prep);
                tripi_prompt_prepared_free(&prep);
                mkkv_free_local_state(rt->mkkv_cache, &mkkv_blob, &mkkv_hydrated);
                tripi_mm_prepared_free(&mprep);
                tripi_json_free(ctx_mod_jmsgs);
                tripi_lora_registry_release(&lora_lease);
                (void)tripi_server_models_release_lease(srv->models, &mlease);
                tripi_fim_request_free(&fim_req);
                tripi_json_free(j);
                if (pin_mismatch) {
                    (void)send_http_error_param(conn, 400, "Bad Request",
                                                mkkv_pins.has_expected_crc32 ? "expected_crc32" : "expected_sha256",
                                                pin_err[0] ? pin_err : "MKKV integrity pin mismatch on cached page handle");
                } else {
                    (void)send_http_error_param(conn, 404, "Not Found", "mongrel_kv_page_handle",
                                                "resident MKKV page handle not found for tenant and model");
                }
                return;
            }
            if ((rt->info.family == TRIPI_FAMILY_GEMMA4 || server_rt_is_muse_mkkv(rt)) &&
                mkkv_ref->scope_id == TRIPI_MKKV_SCOPE_GENERIC_MLA) {
                tripi_mkkv_cache_release(rt->mkkv_cache, mkkv_ref);
                tripi_ctx_policy_result_free(&shift_res);
                tripi_req_opts_destroy(&req_opts);
                tripi_gen_compat_result_free(&compat_res);
                tripi_fim_prepared_free(&fim_prep);
                tripi_prompt_prepared_free(&prep);
                mkkv_free_local_state(rt->mkkv_cache, &mkkv_blob, &mkkv_hydrated);
                tripi_mm_prepared_free(&mprep);
                tripi_json_free(ctx_mod_jmsgs);
                tripi_lora_registry_release(&lora_lease);
                (void)tripi_server_models_release_lease(srv->models, &mlease);
                tripi_fim_request_free(&fim_req);
                tripi_json_free(j);
                (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_page_handle",
                                            (rt->info.family == TRIPI_FAMILY_GEMMA4)
                                                ? "MKKV scope_id=9 (generic_mla) is K-only and unsupported on 2-plane Gemma-4 runner"
                                                : "Muse Glimmer requires scope_id=8 generic_global MKKV pages");
                return;
            }
            if (!has_mkkv_origin) {
                mkkv_captured_token_origin = mkkv_ref->provenance.captured_token_origin;
            } else if (mkkv_ref->provenance.captured_token_origin > 0 &&
                       mkkv_captured_token_origin != mkkv_ref->provenance.captured_token_origin) {
                tripi_mkkv_cache_release(rt->mkkv_cache, mkkv_ref);
                tripi_ctx_policy_result_free(&shift_res);
                tripi_req_opts_destroy(&req_opts);
                tripi_gen_compat_result_free(&compat_res);
                tripi_fim_prepared_free(&fim_prep);
                tripi_prompt_prepared_free(&prep);
                mkkv_free_local_state(rt->mkkv_cache, &mkkv_blob, &mkkv_hydrated);
                tripi_mm_prepared_free(&mprep);
                tripi_json_free(ctx_mod_jmsgs);
                tripi_lora_registry_release(&lora_lease);
                (void)tripi_server_models_release_lease(srv->models, &mlease);
                tripi_fim_request_free(&fim_req);
                tripi_json_free(j);
                (void)send_http_error_param(conn, 400, "Bad Request", "captured_token_origin",
                                            "captured_token_origin mismatches cached page provenance");
                return;
            }
            {
                char rmerr[256] = {0};
                int hyd_rope_dim = 0;
                double hyd_rope_base = 0.0;
                server_mkkv_rope_params(rt, &hyd_rope_dim, &hyd_rope_base);
                bool hyd_hit = false;
                if (tripi_mkkv_cache_get_or_hydrate_entry(
                        rt->mkkv_cache, mkkv_ref,
                        mkkv_pos_offset, mkkv_captured_token_origin,
                        hyd_rope_dim, hyd_rope_base,
                        &mkkv_pins,
                        &mkkv_hydrated, &hyd_hit,
                        rmerr, sizeof(rmerr)) != 0) {
                    tripi_mkkv_cache_release(rt->mkkv_cache, mkkv_ref);
                    tripi_ctx_policy_result_free(&shift_res);
                    tripi_req_opts_destroy(&req_opts);
                    tripi_gen_compat_result_free(&compat_res);
                    tripi_fim_prepared_free(&fim_prep);
                    tripi_prompt_prepared_free(&prep);
                    mkkv_free_local_state(rt->mkkv_cache, &mkkv_blob, &mkkv_hydrated);
                    tripi_mm_prepared_free(&mprep);
                    tripi_json_free(ctx_mod_jmsgs);
                    tripi_lora_registry_release(&lora_lease);
                    (void)tripi_server_models_release_lease(srv->models, &mlease);
                    tripi_fim_request_free(&fim_req);
                    tripi_json_free(j);
                    (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_pos_offset",
                                                rmerr[0] ? rmerr : "nonzero mongrel_kv_pos_offset unsupported on scope with local SWA layers");
                    return;
                }
                (void)hyd_hit;
            }
            mkkv_len      = mkkv_ref->len;
            mkkv_n_tokens = mkkv_ref->n_tokens;
            if (server_rt_is_muse_mkkv(rt) && mkkv_hydrated) {
                char mgerr[256] = {0};
                if (!server_muse_validate_mkkv_hydrated(rt, mkkv_hydrated, mgerr, sizeof(mgerr))) {
                    tripi_mkkv_cache_release(rt->mkkv_cache, mkkv_ref);
                    tripi_ctx_policy_result_free(&shift_res);
                    tripi_req_opts_destroy(&req_opts);
                    tripi_gen_compat_result_free(&compat_res);
                    tripi_fim_prepared_free(&fim_prep);
                    tripi_prompt_prepared_free(&prep);
                    mkkv_free_local_state(rt->mkkv_cache, &mkkv_blob, &mkkv_hydrated);
                    tripi_mm_prepared_free(&mprep);
                    tripi_json_free(ctx_mod_jmsgs);
                    tripi_lora_registry_release(&lora_lease);
                    (void)tripi_server_models_release_lease(srv->models, &mlease);
                    tripi_fim_request_free(&fim_req);
                    tripi_json_free(j);
                    (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_page_handle",
                                                mgerr[0] ? mgerr : "invalid Muse Glimmer MKKV page geometry");
                    return;
                }
            }
        }
        int32_t mkkv_ring = tripi_engine_info_mkkv_ring(&rt->info);
        int32_t win_lim = (rt->info.global_kv_window > 0) ? rt->info.global_kv_window : mkkv_ring;
        if ((uint64_t)mkkv_pos_offset + (uint64_t)mkkv_n_tokens + (uint64_t)eff_n_prompt > (uint64_t)win_lim ||
            (uint64_t)mkkv_pos_offset + (uint64_t)mkkv_n_tokens + (uint64_t)eff_n_prompt >= (uint64_t)mkkv_ring) {
            tripi_mkkv_cache_release(rt->mkkv_cache, mkkv_ref);
            tripi_ctx_policy_result_free(&shift_res);
            tripi_req_opts_destroy(&req_opts);
            tripi_gen_compat_result_free(&compat_res);
            tripi_fim_prepared_free(&fim_prep);
            tripi_prompt_prepared_free(&prep);
            mkkv_free_local_state(rt->mkkv_cache, &mkkv_blob, &mkkv_hydrated);
            tripi_mm_prepared_free(&mprep);
            tripi_json_free(ctx_mod_jmsgs);
            tripi_lora_registry_release(&lora_lease);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_fim_request_free(&fim_req);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_v2_b64",
                                        "injected KV tokens + prompt tokens exceed global KV ring/window");
            return;
        }
        if (has_jsculpt && mkkv_sculpt.enabled) {
            int32_t sculpt_max_new_cap = 0;
            char serr[256] = {0};
            if (tripi_mkkv_attn_sculpt_validate(
                    &mkkv_sculpt, mkkv_n_tokens, mkkv_pos_offset, eff_n_prompt,
                    tripi_engine_info_mkkv_ring(&rt->info), rt->info.global_kv_window,
                    rt->info.tmax, tripi_engine_gemma4_tmax_rope(rt->eng),
                    &sculpt_max_new_cap, serr, sizeof(serr)) != 0) {
                tripi_mkkv_cache_release(rt->mkkv_cache, mkkv_ref);
                tripi_ctx_policy_result_free(&shift_res);
                tripi_req_opts_destroy(&req_opts);
                tripi_gen_compat_result_free(&compat_res);
                tripi_fim_prepared_free(&fim_prep);
                tripi_prompt_prepared_free(&prep);
                mkkv_free_local_state(rt->mkkv_cache, &mkkv_blob, &mkkv_hydrated);
                tripi_mm_prepared_free(&mprep);
                tripi_json_free(ctx_mod_jmsgs);
                tripi_lora_registry_release(&lora_lease);
                (void)tripi_server_models_release_lease(srv->models, &mlease);
                tripi_fim_request_free(&fim_req);
                tripi_json_free(j);
                (void)send_http_error_param(conn, 400, "Bad Request", "mongrel_kv_attn_sculpt",
                                            serr[0] ? serr : "invalid mongrel_kv_attn_sculpt configuration");
                return;
            }
            if (sculpt_max_new_cap > 0 && gp.max_new > sculpt_max_new_cap) {
                gp.max_new = sculpt_max_new_cap;
            }
        }
    }

    /* H2: Acquire shared per-tenant quota BEFORE scheduler submission (429 + Retry-After) */
    if (rctx && rctx->has_principal) {
        TriPiAuthQuotaResult qres;
        uint64_t reserve = (uint64_t)(eff_n_prompt > 0 ? eff_n_prompt : 0) +
                           (uint64_t)(gp.max_new > 0 ? gp.max_new : 0);
        if (tripi_auth_quota_acquire_for_route(&srv->auth, TRIPI_AUTH_ROUTE_INFERENCE,
                                               &rctx->principal, reserve,
                                               &rctx->quota_lease, &qres) != TRIPI_AUTH_QUOTA_OK) {
            tripi_ctx_policy_result_free(&shift_res);
            tripi_mkkv_route_binding_release(&mkkv_auto_bind);
            tripi_mkkv_cache_release(rt->mkkv_cache, mkkv_ref);
            tripi_req_opts_destroy(&req_opts);
            tripi_gen_compat_result_free(&compat_res);
            tripi_fim_prepared_free(&fim_prep);
            tripi_prompt_prepared_free(&prep);
            mkkv_free_local_state(rt->mkkv_cache, &mkkv_blob, &mkkv_hydrated);
            tripi_mm_prepared_free(&mprep);
            tripi_json_free(ctx_mod_jmsgs);
            tripi_lora_registry_release(&lora_lease);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_fim_request_free(&fim_req);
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

    /* P2: Attach thread-safe logprobs collector when requested */
    TriPiFanoutLogprobCollector single_lp;
    memset(&single_lp, 0, sizeof(single_lp));
    bool has_single_lp = false;
    if (req_opts.logprobs) {
        if (tripi_fanout_lp_init(&single_lp, true, false) == 0) {
            has_single_lp           = true;
            req_opts.logprob_sink      = tripi_fanout_lp_sink_cb;
            req_opts.logprob_sink_user = &single_lp;
        }
    }

    const uint8_t *mkkv_src = mkkv_blob ? mkkv_blob : (mkkv_ref ? mkkv_ref->blob : NULL);

    /* Build full split-prefix checkpoint identity via P1 + S1 fairness/deadline fields */
    TriPiSchedSubmit sub;
    memset(&sub, 0, sizeof(sub));
    sub.prompt_ids           = eff_prompt_ids;
    sub.prompt_embeds        = (!is_chat && has_fim) ? NULL : prep.prompt_embeds;
    if (sub.prompt_embeds && prep.has_mrope && !used_shift && eff_n_prompt == prep.n_prompt) {
        sub.prompt_mrope_pos    = prep.prompt_mrope_pos;
        sub.prompt_mrope_delta  = prep.prompt_mrope_delta;
        sub.prompt_mrope_sec[0] = prep.prompt_mrope_sec[0];
        sub.prompt_mrope_sec[1] = prep.prompt_mrope_sec[1];
        sub.prompt_mrope_sec[2] = prep.prompt_mrope_sec[2];
    }
    sub.n_prompt             = eff_n_prompt;
    sub.prefix_len           = (eff_has_mkkv || ctx_inval_ckpts || used_shift) ? 0 : eff_prefix_len;
    sub.pin_checkpoint       = (eff_has_mkkv || ctx_inval_ckpts || used_shift) ? false : pin_ckpt;
    sub.save_turn_checkpoint = (!eff_has_mkkv && !ctx_inval_ckpts && !used_shift &&
                                is_chat && !mprep.has_media && eff_prefix_len >= 16);
    sub.stream               = stream;
    sub.gp                   = gp;
    sub.opts                 = &req_opts;
    sub.mkkv_v2_blob              = mkkv_src;
    sub.mkkv_v2_len               = mkkv_len;
    sub.mkkv_pos_offset           = mkkv_pos_offset;
    sub.mkkv_captured_token_origin = mkkv_captured_token_origin;
    sub.mkkv_attn_sculpt          = (has_jsculpt && mkkv_sculpt.enabled) ? &mkkv_sculpt : NULL;
    sub.literal_hint_ids     = (!is_chat && has_fim) ? NULL : prep.literal_hint_ids;
    sub.literal_hint_len     = (!is_chat && has_fim) ? 0 : prep.literal_hint_len;
    sub.priority             = sched_prio;
    sub.queue_timeout_ms     = sched_timeout_ms;
    sub.tenant_id            = eff_tenant;

    TriPiHybridPageRef *hs_ref = NULL;
    if (hybrid_state_req) {
        const char *hs_fail_msg = NULL;
        TriPiHybridPageInfo hs_now_info;
        TriPiHybridEnvelope hs_now_env;
        memset(&hs_now_info, 0, sizeof(hs_now_info));
        memset(&hs_now_env, 0, sizeof(hs_now_env));
        hs_ref = tripi_hybrid_cache_acquire(srv->hybrid_cache, eff_tenant, hs_hdl,
                                            &hs_now_info, &hs_now_env);
        if (!hs_ref || tripi_hybrid_ref_len(hs_ref) == 0u ||
            hs_now_info.generation != hs_page_info.generation) {
            hs_fail_msg = "hybrid-state page handle was revoked or replaced for tenant";
        } else {
            /* Enforce the loaded adapter fingerprint on restore too: all-zero when no adapter
             * is loaded, so a page captured against a different adapter can never be replayed. */
            uint8_t hs_want_adapter[TRIPI_SHA256_BYTES];
            memset(hs_want_adapter, 0, sizeof(hs_want_adapter));
            if (rt->adapter_digest[0] && !tripi_hybrid_fp_from_hex(rt->adapter_digest, hs_want_adapter)) {
                hs_fail_msg = "loaded adapter fingerprint is not a 64-hex SHA-256";
            } else if (!tripi_hybrid_ct_eq32(hs_want_adapter, hs_now_env.adapter_fingerprint)) {
                hs_fail_msg = "hybrid-state page adapter fingerprint does not match the loaded adapter";
            } else {
                sub.hybrid_state_blob        = tripi_hybrid_ref_blob(hs_ref);
                sub.hybrid_state_len         = tripi_hybrid_ref_len(hs_ref);
                sub.hybrid_state_n_pos       = (int32_t)hs_now_env.n_pos;
                sub.hybrid_state_family      = (hs_now_info.family == TRIPI_HYBRID_FAMILY_CASCADE) ? 1 : 2;
                sub.hybrid_state_ref         = hs_ref;
                sub.hybrid_state_ref_ctx     = srv->hybrid_cache;
                sub.hybrid_state_ref_release = tripi_hybrid_cache_release_cb;
                (void)tripi_hybrid_fp_from_hex(srv->model_fingerprint, sub.hybrid_expected_model_fp);
                (void)tripi_hybrid_fp_from_hex(srv->tokenizer_fingerprint, sub.hybrid_expected_tok_fp);
                memcpy(sub.hybrid_expected_adapter_fp, hs_want_adapter, TRIPI_SHA256_BYTES);
                sub.prefix_len           = 0;
                sub.pin_checkpoint       = false;
                sub.save_turn_checkpoint = false;
            }
        }
        if (hs_fail_msg) {
            if (hs_ref) tripi_hybrid_cache_release(srv->hybrid_cache, hs_ref);
            if (has_auto_mkkv) tripi_mkkv_route_binding_release(&mkkv_auto_bind);
            else if (mkkv_ref) tripi_mkkv_cache_release(rt->mkkv_cache, mkkv_ref);
            if (rctx && tripi_auth_quota_lease_is_active(&rctx->quota_lease)) {
                (void)tripi_auth_quota_reconcile(&rctx->quota_lease, 0u, 0u);
                (void)tripi_auth_quota_release(&rctx->quota_lease);
            }
            if (mguard) {
                TriPiMetricsInferResult rej = { .outcome = TRIPI_METRICS_INFER_REJECTED };
                (void)tripi_metrics_guard_on_infer_complete(mguard, &rej);
            }
            if (has_single_lp) tripi_fanout_lp_destroy(&single_lp);
            tripi_req_opts_destroy(&req_opts);
            tripi_gen_compat_result_free(&compat_res);
            mkkv_free_local_state(rt->mkkv_cache, &mkkv_blob, &mkkv_hydrated);
            tripi_ctx_policy_result_free(&shift_res);
            tripi_fim_prepared_free(&fim_prep);
            tripi_prompt_prepared_free(&prep);
            tripi_mm_prepared_free(&mprep);
            tripi_json_free(ctx_mod_jmsgs);
            tripi_lora_registry_release(&lora_lease);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_fim_request_free(&fim_req);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "hybrid_state_page_handle", hs_fail_msg);
            return;
        }
    }
    if (mkkv_ref) {
        sub.mkkv_v2_ref         = mkkv_ref;
        sub.mkkv_v2_ref_ctx     = rt->mkkv_cache;
        sub.mkkv_v2_ref_release = mkkv_cache_release_cb;
    } else if (has_auto_mkkv) {
        if (mkkv_auto_dec.replaced_prefix_tokens > 0u &&
            (uint64_t)mkkv_auto_dec.replaced_prefix_tokens < (uint64_t)eff_n_prompt) {
            sub.prompt_ids = eff_prompt_ids + mkkv_auto_dec.replaced_prefix_tokens;
            sub.n_prompt   = eff_n_prompt - (int32_t)mkkv_auto_dec.replaced_prefix_tokens;
        }
        (void)tripi_mkkv_route_binding_apply_submit(&mkkv_auto_bind, &sub, &req_opts);
        if (!mkkv_hydrated && mkkv_auto_bind.page_ref && rt->mkkv_cache) {
            int hyd_rope_dim = 0;
            double hyd_rope_base = 0.0;
            server_mkkv_rope_params(rt, &hyd_rope_dim, &hyd_rope_base);
            bool auto_hyd_hit = false;
            (void)tripi_mkkv_cache_get_or_hydrate_entry(
                rt->mkkv_cache, mkkv_auto_bind.page_ref,
                0, 0,
                hyd_rope_dim, hyd_rope_base,
                NULL, &mkkv_hydrated, &auto_hyd_hit, NULL, 0u);
            (void)auto_hyd_hit;
        }
    }
    if (mkkv_hydrated) {
        sub.mkkv_hydrated_page    = mkkv_hydrated;
        sub.mkkv_hydrated_ctx     = rt->mkkv_cache;
        sub.mkkv_hydrated_release = mkkv_hydrated_release_cb;
    }
    if (is_chat || !has_fim) {
        tripi_prompt_fill_prefix_identity(&prep, &sub.prefix_id);
    }
    if (mprep.has_media) {
        snprintf(sub.prefix_id.media_digest, sizeof(sub.prefix_id.media_digest), "%s",
                 mprep.has_media_digest_v3 ? mprep.media_digest_v3_hex : mprep.media_digest);
    }

    {
        int breason = 0;
        (void)tripi_server_p4_check_batch_eligibility(
            &srv->p4, rt, (mkkv_ref != NULL || has_auto_mkkv),
            (prep.literal_hint_len > 0), hybrid_state_req, rt->max_batch, &breason);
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
    if (!sreq && mkkv_hydrated) {
        tripi_mkkv_cache_hydrated_release(rt->mkkv_cache, mkkv_hydrated);
    }
    mkkv_hydrated = NULL;
    if (!sreq && hs_ref) {
        tripi_hybrid_cache_release(srv->hybrid_cache, hs_ref);
    }
    tripi_req_opts_destroy(&req_opts);
    tripi_gen_compat_result_free(&compat_res);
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
        tripi_server_models_note_runtime_stats(srv->models, mlease.entry_index, rt, srv->metrics);
        if (mguard) {
            TriPiMetricsInferResult rej = {
                .outcome = is_to ? TRIPI_METRICS_INFER_TIMEOUT : TRIPI_METRICS_INFER_REJECTED
            };
            (void)tripi_metrics_guard_on_infer_complete(mguard, &rej);
        }
        if (has_single_lp) tripi_fanout_lp_destroy(&single_lp);
        tripi_ctx_policy_result_free(&shift_res);
        tripi_fim_prepared_free(&fim_prep);
        tripi_prompt_prepared_free(&prep);
        tripi_mm_prepared_free(&mprep);
        tripi_json_free(ctx_mod_jmsgs);
        tripi_lora_registry_release(&lora_lease);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_fim_request_free(&fim_req);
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
                                       include_stats, include_usage,
                                       rt->prefill_threads, rt->decode_threads,
                                       &prep, jresponse_format, seq,
                                       &mprep, &rres,
                                       has_single_lp ? &single_lp : NULL,
                                       (!is_chat && echo_req) ? echo_prefix : NULL,
                                       (!is_chat && echo_req) ? echo_prefix_len : 0u,
                                       mguard, &st, &disconnected);
        if (disconnected && !tripi_sched_req_is_done(sreq)) {
            if (rctx && tripi_auth_quota_lease_is_active(&rctx->quota_lease)) {
                (void)tripi_auth_quota_reconcile(&rctx->quota_lease, 0u, 0u);
                (void)tripi_auth_quota_release(&rctx->quota_lease);
            }
            server_record_infer_complete_sync(mguard, t_enq_ns, false, true, false, 0, &st);
            tripi_ctx_policy_result_free(&shift_res);
            tripi_fim_prepared_free(&fim_prep);
            tripi_prompt_prepared_free(&prep);
            tripi_mm_prepared_free(&mprep);
            tripi_json_free(ctx_mod_jmsgs);
            tripi_fim_request_free(&fim_req);
            tripi_json_free(j);
            pthread_mutex_lock(&srv->stat_mu);
            srv->req_err++;
            pthread_mutex_unlock(&srv->stat_mu);
            /* S5: Retain operation & lease ownership until scheduler completion!
             * When stack-allocated single_lp or S7 lora_lease is held, wait synchronously
             * so callbacks/leases never dangle. */
            if (!has_single_lp && !lora_lease.active &&
                tripi_server_models_detach_cancelled_op(
                    srv->models, &mlease, sreq, active_reg_id,
                    "client_disconnect", NULL, NULL) == 0) {
                return;
            }
            (void)tripi_sched_req_wait_done(sreq, NULL, NULL, &st);
            tripi_server_models_unregister_active_req(srv->models, active_reg_id);
            tripi_sched_req_release(sreq);
            if (has_single_lp) tripi_fanout_lp_destroy(&single_lp);
            tripi_lora_registry_release(&lora_lease);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            return;
        }
        bool was_canc   = tripi_sched_req_was_cancelled(sreq);
        bool was_to     = tripi_sched_req_was_timed_out(sreq);
        int  cached_s   = tripi_sched_req_cached_tokens(sreq);
        bool mkkv_inj_s = tripi_sched_req_was_mkkv_injected(sreq);
        if (was_to) {
            tripi_metrics_inc_queue_timeout(srv->metrics);
        }
        tripi_server_models_unregister_active_req(srv->models, active_reg_id);
        tripi_sched_req_release(sreq);
        if (has_single_lp) tripi_fanout_lp_destroy(&single_lp);
        tripi_server_models_note_runtime_stats(srv->models, mlease.entry_index, rt, srv->metrics);

        if (rctx && tripi_auth_quota_lease_is_active(&rctx->quota_lease)) {
            (void)tripi_auth_quota_reconcile(&rctx->quota_lease,
                                             st.prompt_tokens > 0 ? (uint64_t)st.prompt_tokens : 0u,
                                             st.generated_tokens > 0 ? (uint64_t)st.generated_tokens : 0u);
            (void)tripi_auth_quota_release(&rctx->quota_lease);
        }
        server_record_infer_complete_sync(mguard, t_enq_ns, prc == 0, was_canc, was_to, cached_s, &st);
        if (prc == 0 && st.prefill_s > 0.0) {
            int32_t uncached = (!mkkv_inj_s && st.prompt_tokens > cached_s)
                             ? (st.prompt_tokens - cached_s) : st.prompt_tokens;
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
        tripi_ctx_policy_result_free(&shift_res);
        tripi_fim_prepared_free(&fim_prep);
        tripi_prompt_prepared_free(&prep);
        tripi_mm_prepared_free(&mprep);
        tripi_json_free(ctx_mod_jmsgs);
        tripi_lora_registry_release(&lora_lease);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_fim_request_free(&fim_req);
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
    bool hybrid_restored = tripi_sched_req_was_hybrid_restored(sreq);
    double hybrid_inj_ms = tripi_sched_req_hybrid_inject_ms(sreq);
    int mkkv_toks      = tripi_sched_req_mkkv_tokens(sreq);
    double mkkv_dq_ms  = tripi_sched_req_mkkv_dequant_ms(sreq);
    double mkkv_inj_ms = tripi_sched_req_mkkv_inject_ms(sreq);
    bool mkkv_sculpt_active = tripi_sched_req_mkkv_attn_sculpt_active(sreq);
    int32_t mkkv_sculpt_shift = tripi_sched_req_mkkv_decode_pos_shift(sreq);
    bool mkkv_cite_locked = tripi_sched_req_mkkv_cite_lock_triggered(sreq);
    char mkkv_cited_id[TRIPI_MKKV_CHUNK_ID_MAX_LEN + 1u];
    snprintf(mkkv_cited_id, sizeof(mkkv_cited_id), "%s", tripi_sched_req_mkkv_cited_chunk_id(sreq));
    if (was_to) {
        tripi_metrics_inc_queue_timeout(srv->metrics);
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
        if (has_single_lp) tripi_fanout_lp_destroy(&single_lp);
        tripi_ctx_policy_result_free(&shift_res);
        tripi_fim_prepared_free(&fim_prep);
        tripi_prompt_prepared_free(&prep);
        tripi_mm_prepared_free(&mprep);
        tripi_json_free(ctx_mod_jmsgs);
        tripi_lora_registry_release(&lora_lease);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_fim_request_free(&fim_req);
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
        int32_t uncached = (!mkkv_injected && st.prompt_tokens > cached)
                         ? (st.prompt_tokens - cached) : st.prompt_tokens;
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
            const char *fin_reason = tripi_gen_compat_finish_reason_str(
                raw_reason, tpres.n_calls > 0 && strcmp(raw_reason, "length") != 0);
            if (rf_mode != 0 && strcmp(raw_reason, "length") != 0 &&
                strcmp(raw_reason, TRIPI_FINISH_GRAMMAR_INCOMPLETE) != 0 &&
                tpres.content && tpres.content[0] &&
                !rf_validate_content(tpres.content, strlen(tpres.content), rf_mode, rf_schema)) {
                fin_reason = "content_filter";
            }
            tripi_jb_putc(&jb, '}');
            if (has_single_lp) {
                tripi_jb_puts(&jb, ",\"logprobs\":");
                tripi_openai_logprobs_format_nonstream(&jb, &single_lp.buf);
            }
            tripi_jb_puts(&jb, ",\"finish_reason\":");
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
            const char *fin_reason = tripi_gen_compat_finish_reason_str(raw_reason, false);
            if (rf_mode != 0 && strcmp(raw_reason, "length") != 0 &&
                strcmp(raw_reason, TRIPI_FINISH_GRAMMAR_INCOMPLETE) != 0 &&
                as && al > 0 && !rf_validate_content(as, al, rf_mode, rf_schema)) {
                fin_reason = "content_filter";
            }
            tripi_jb_putc(&jb, '}');
            if (has_single_lp) {
                tripi_jb_puts(&jb, ",\"logprobs\":");
                tripi_openai_logprobs_format_nonstream(&jb, &single_lp.buf);
            }
            tripi_jb_puts(&jb, ",\"finish_reason\":");
            tripi_jb_cstr(&jb, fin_reason);
            tripi_jb_puts(&jb, "}]");
        }
    } else {
        TriPiEchoResult eres;
        memset(&eres, 0, sizeof(eres));
        const char *out_s = text;
        size_t out_l      = text_len;
        if (echo_req &&
            tripi_fim_ctx_apply_echo(true, echo_prefix, echo_prefix_len,
                                     text, text_len, st.prompt_tokens, st.generated_tokens,
                                     &eres, NULL, 0u) == 0 &&
            eres.output_text) {
            out_s = eres.output_text;
            out_l = eres.output_len;
        }
        const char *fin_reason = tripi_gen_compat_finish_reason_str(
            st.finish_reason[0] ? st.finish_reason : "stop", false);
        tripi_jb_puts(&jb, ",\"choices\":[{\"index\":0,\"text\":");
        tripi_jb_str(&jb, out_s, out_l);
        if (has_single_lp) {
            tripi_jb_puts(&jb, ",\"logprobs\":");
            tripi_openai_logprobs_format_nonstream(&jb, &single_lp.buf);
        }
        tripi_jb_puts(&jb, ",\"finish_reason\":");
        tripi_jb_cstr(&jb, fin_reason);
        tripi_jb_puts(&jb, "}]");
        tripi_echo_result_free(&eres);
    }
    if (has_single_lp) tripi_fanout_lp_destroy(&single_lp);
    tripi_ctx_policy_result_free(&shift_res);
    tripi_fim_prepared_free(&fim_prep);
    char stats_renderer_digest[96];
    char stats_prompt_sha256[TRIPI_SHA256_HEX];
    snprintf(stats_renderer_digest, sizeof(stats_renderer_digest), "%s", prep.renderer_digest);
    snprintf(stats_prompt_sha256, sizeof(stats_prompt_sha256), "%s", prep.prompt_sha256);
    tripi_prompt_prepared_free(&prep);
    tripi_json_free(ctx_mod_jmsgs);
    tripi_fim_request_free(&fim_req);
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
        if (rt->prefill_threads > 0 && rt->decode_threads > 0) {
            tripi_jb_printf(&jb, ",\"prefill_threads\":%d,\"decode_threads\":%d",
                            rt->prefill_threads, rt->decode_threads);
        }
        tripi_jb_puts(&jb, ",\"renderer_digest\":");
        tripi_jb_cstr(&jb, stats_renderer_digest);
        tripi_jb_puts(&jb, ",\"prompt_sha256\":");
        tripi_jb_cstr(&jb, stats_prompt_sha256);
        if (mkkv_injected) {
            tripi_jb_printf(&jb,
                ",\"mongrel_kv_injected\":true,\"mkkv_tokens\":%d"
                ",\"mkkv_dequant_ms\":%.2f,\"mkkv_inject_ms\":%.2f",
                mkkv_toks, mkkv_dq_ms, mkkv_inj_ms);
            if (mkkv_sculpt_active) {
                tripi_jb_printf(&jb,
                    ",\"mkkv_attn_sculpt\":true,\"mkkv_decode_pos_shift\":%d"
                    ",\"mkkv_cite_lock_triggered\":%s",
                    (int)mkkv_sculpt_shift,
                    mkkv_cite_locked ? "true" : "false");
                if (mkkv_cite_locked && mkkv_cited_id[0]) {
                    tripi_jb_puts(&jb, ",\"mkkv_cited_chunk_id\":");
                    tripi_jb_cstr(&jb, mkkv_cited_id);
                }
            }
        }
        if (hybrid_restored) {
            tripi_jb_printf(&jb, ",\"hybrid_state_restored\":true,\"hybrid_state_inject_ms\":%.2f",
                            hybrid_inj_ms);
        }
        if (st.pld_l2_accepted > 0) {
            tripi_jb_printf(&jb, ",\"pld_l2_accepted\":%d", st.pld_l2_accepted);
        }
        if (mprep.has_media) {
            tripi_jb_printf(&jb,
                ",\"media_digest\":\"%s\",\"n_vis_tokens\":%d,\"n_images\":%d,\"n_video_frames\":%d"
                ",\"vpu_ms\":%.2f,\"vision_prep_ms\":%.2f,\"vision_encode_ms\":%.2f,\"used_vpu\":%s"
                ",\"vision_cache_hit\":%s,\"vision_cache_hits\":%d,\"vision_cache_misses\":%d",
                mprep.media_digest, mprep.n_vis_tokens, mprep.n_images, mprep.n_video_frames,
                mprep.vpu_ms, mprep.prep_ms, mprep.encode_ms,
                mprep.used_vpu ? "true" : "false", mprep.any_cache_hit ? "true" : "false",
                mprep.vision_cache_hits, mprep.vision_cache_misses);
            if (mprep.has_media_digest_v3) {
                tripi_jb_printf(&jb, ",\"media_digest_sha256\":\"%s\"", mprep.media_digest_v3_hex);
            }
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
    tripi_lora_registry_release(&lora_lease);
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

    TriPiJson *j = server_json_parse_strict(req->body, req->body_len);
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
    TriPiLoraLease          lora_lease;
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
    snprintf(out->model_name, sizeof(out->model_name), "%.*s",
             (int)(sizeof(out->model_name) - 1u),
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

    TriPiJson *j = server_json_parse_strict(body, body_len);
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

    TriPiEmbedStatus est = TRIPI_EMBED_ERR_INVALID_ARG;
    if (rt->role == TRIPI_MODEL_ROLE_EMBED) {
        const char *ten = (rctx && rctx->has_principal && rctx->principal.tenant_id[0])
                        ? rctx->principal.tenant_id : "default";
        est = tripi_server_p4_handle_contextual_embed_ollama(
            rt, ten, legacy_single, eff_body, eff_len, out_http_status, out_jb);
    } else {
        TriPiEmbedRole erole = (rt->role == TRIPI_MODEL_ROLE_EMBED_STATIC && rt->embed_static != NULL)
                             ? TRIPI_EMBED_ROLE_STATIC : TRIPI_EMBED_ROLE_NONE;
        est = tripi_embed_handle_ollama_json(
            rt->embed_static, rt->model_id, erole, legacy_single, rt->load_duration_ns,
            eff_body, eff_len, out_http_status, out_jb);
    }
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

    /* S7: Extract base model ID when `base+adapter` syntax is used under --lora-registry */
    const TriPiJson *oj = tripi_ollama_current_request_json();
    const TriPiJson *jadapters = oj ? tripi_json_get(oj, "adapters") : NULL;
    char base_model_buf[128];
    const char *req_mod_raw = (oreq->requested_model && oreq->requested_model[0])
                            ? oreq->requested_model : NULL;
    const char *base_model_sel = server_lora_extract_base_model(srv, req_mod_raw, base_model_buf);
    bool has_lora_req = (jadapters && jadapters->type != TRIPI_JSON_NULL) ||
                        (req_mod_raw && strchr(req_mod_raw, '+') != NULL && srv->lora_registry != NULL);
    float req_lora_scale = 1.0f;
    int ls_rc = server_parse_json_lora_scale(oj, &req_lora_scale, err_msg, err_cap);
    if (ls_rc < 0) {
        if (err_status) *err_status = 400;
        return -1;
    }
    bool has_req_lora_scale = (ls_rc > 0);
    if (has_req_lora_scale && has_lora_req) {
        if (err_status) *err_status = 400;
        snprintf(err_msg, err_cap, "lora_scale cannot be combined with per-request adapters");
        return -1;
    }
    if ((jadapters && jadapters->type != TRIPI_JSON_NULL) && !srv->lora_registry) {
        if (err_status) *err_status = 400;
        snprintf(err_msg, err_cap, "request-selected LoRA adapters require --lora-registry");
        return -1;
    }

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
                (base_model_sel && base_model_sel[0]) ? base_model_sel : NULL,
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
            srv->models, (base_model_sel && base_model_sel[0]) ? base_model_sel : NULL,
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
    if (has_req_lora_scale && !rt->info.has_lora) {
        bool is_g4 = (rt->info.family == TRIPI_FAMILY_GEMMA4);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        if (err_status) *err_status = 400;
        snprintf(err_msg, err_cap, "%s",
                 is_g4
                 ? "per-request lora_scale requires a runtime --lora adapter; Gemma-4 runs fused TNPU0003/TNPU0004 binary graphs (use an offline-merged GGUF)"
                 : "per-request lora_scale requires a runtime --lora adapter");
        return -1;
    }

    /* S7: Post-auth authorized LoRA resolution & refcounted lease acquisition */
    TriPiLoraSelection lora_sel;
    TriPiLoraLease lora_lease;
    memset(&lora_sel, 0, sizeof(lora_sel));
    memset(&lora_lease, 0, sizeof(lora_lease));
    if (has_lora_req && srv->lora_registry) {
        TriPiLoraBackendTarget ltarget;
        tripi_lora_backend_target_from_info(&rt->info, rt->model_id, false, &ltarget);
        int lhttp = 400;
        if (tripi_lora_registry_resolve(
                srv->lora_registry, tripi_auth_mode(&srv->auth), princ,
                req_mod_raw, jadapters, &ltarget,
                server_lora_known_model_cb, srv,
                &lora_sel, &lhttp, err_msg, err_cap) != TRIPI_LORA_REG_OK ||
            tripi_lora_registry_acquire(
                srv->lora_registry, &lora_sel, &lora_lease,
                &lhttp, err_msg, err_cap) != TRIPI_LORA_REG_OK) {
            tripi_lora_registry_release(&lora_lease);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            if (err_status) *err_status = (lhttp >= 400) ? lhttp : 400;
            return -1;
        }
    }

    /* Apply model-scoped default_gp + Ollama request options + P2 unified compat parsing */
    TriPiGenParams gp = rt->default_gp;
    const char *custom_stops[16];
    int n_custom_stops = 0;
    if (oreq->joptions) {
        if (tripi_ollama_apply_options(oreq->joptions, rt->info.tmax, &gp,
                                       custom_stops, &n_custom_stops,
                                       err_msg, err_cap) != 0) {
            tripi_lora_registry_release(&lora_lease);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            if (err_status) *err_status = 400;
            return -1;
        }
    } else {
        for (int i = 0; i < oreq->n_custom_stops && i < 16; i++) {
            custom_stops[n_custom_stops++] = oreq->custom_stops[i];
        }
    }

    TriPiGenCompatResult compat_res;
    TriPiGenCompatError  compat_err;
    tripi_gen_compat_result_init(&compat_res);
    memset(&compat_err, 0, sizeof(compat_err));
    bool has_compat = false;
    if (oj) {
        if (tripi_gen_compat_parse_ollama(
                oj, oreq->is_chat, &rt->info, &rt->default_gp,
                (n_custom_stops > 0) ? custom_stops : NULL, n_custom_stops,
                &compat_res, &compat_err) != 0) {
            tripi_gen_compat_result_free(&compat_res);
            tripi_lora_registry_release(&lora_lease);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            if (err_status) *err_status = (compat_err.http_status >= 400) ? compat_err.http_status : 400;
            snprintf(err_msg, err_cap, "%s",
                     compat_err.message[0] ? compat_err.message : "invalid Ollama generation options");
            return -1;
        }
        has_compat = true;
        gp = compat_res.gp;
        if (compat_res.spec_bypassed ||
            (compat_res.opts.constraint_strict && compat_res.opts.constraint_kind != TRIPI_CONSTRAINT_NONE)) {
            TriPiGenCompatMetricObs cobs;
            memset(&cobs, 0, sizeof(cobs));
            cobs.spec_bypassed      = compat_res.spec_bypassed;
            cobs.spec_bypass_reason = compat_res.spec_bypass_reason;
            cobs.grammar_active     = (compat_res.opts.constraint_strict &&
                                       compat_res.opts.constraint_kind != TRIPI_CONSTRAINT_NONE);
            cobs.grammar_compile_ms = compat_res.grammar_compile_ms;
            tripi_gen_compat_record_h3_metrics(srv->metrics, mguard, &cobs);
        }
    }

    TriPiMmPrepared mprep;
    memset(&mprep, 0, sizeof(mprep));
    char mm_err[256] = {0};

    bool has_media = (!oreq->raw && oreq->jmsgs && tripi_mm_messages_have_media(oreq->jmsgs));
    if (has_media) {
        if (!rt->mm) {
            tripi_gen_compat_result_free(&compat_res);
            tripi_lora_registry_release(&lora_lease);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            if (err_status) *err_status = 400;
            snprintf(err_msg, err_cap, "vision input received, but selected model has no --mmproj projector");
            return -1;
        }
        MmPrepExclCtx mctx = { rt->mm, oreq->jmsgs, rt->info.H, &mprep, mm_err, sizeof(mm_err), false, 0 };
        if (tripi_scheduler_run_exclusive(rt->sched, mm_prepare_excl_fn, &mctx) != 0) {
            tripi_mm_prepared_free(&mprep);
            tripi_gen_compat_result_free(&compat_res);
            tripi_lora_registry_release(&lora_lease);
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
            (rctx && rctx->has_principal) ? &rctx->principal : NULL,
            eff_tenant,
            (oreq->conversation_id && oreq->conversation_id_len > 0u) ? oreq->conversation_id : "",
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
        tripi_gen_compat_result_free(&compat_res);
        tripi_lora_registry_release(&lora_lease);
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
    if (has_compat) {
        req_opts = compat_res.opts;
        tripi_req_opts_init_default(&compat_res.opts);
    } else {
        tripi_req_opts_init_default(&req_opts);
    }
    tripi_gen_compat_result_free(&compat_res);

    bool opts_ok = (tripi_prompt_apply_to_req_opts(&prep, &req_opts) == 0);
    if (opts_ok) {
        if (lora_sel.n_items > 0u) {
            if (tripi_lora_selection_apply_req_opts(&lora_sel, &req_opts) != 0) opts_ok = false;
        } else if (rt->adapter_digest[0]) {
            float eff_lora_scale = has_req_lora_scale
                                 ? req_lora_scale
                                 : (orres.injected ? srv->lora_memory_scale : srv->lora_plain_scale);
            if (tripi_req_opts_add_adapter(&req_opts, rt->adapter_digest, eff_lora_scale) != 0) opts_ok = false;
        }
    }
    if (!opts_ok) {
        tripi_req_opts_destroy(&req_opts);
        tripi_prompt_prepared_free(&prep);
        tripi_mm_prepared_free(&mprep);
        tripi_lora_registry_release(&lora_lease);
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
            tripi_lora_registry_release(&lora_lease);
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
    if (prep.has_mrope) {
        sub.prompt_mrope_pos    = prep.prompt_mrope_pos;
        sub.prompt_mrope_delta  = prep.prompt_mrope_delta;
        sub.prompt_mrope_sec[0] = prep.prompt_mrope_sec[0];
        sub.prompt_mrope_sec[1] = prep.prompt_mrope_sec[1];
        sub.prompt_mrope_sec[2] = prep.prompt_mrope_sec[2];
    }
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
        snprintf(sub.prefix_id.media_digest, sizeof(sub.prefix_id.media_digest), "%s",
                 mprep.has_media_digest_v3 ? mprep.media_digest_v3_hex : mprep.media_digest);
    }

    {
        int breason = 0;
        (void)tripi_server_p4_check_batch_eligibility(
            &srv->p4, rt, false, (prep.literal_hint_len > 0), false, rt->max_batch, &breason);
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
        tripi_server_models_note_runtime_stats(srv->models, mlease.entry_index, rt, srv->metrics);
        if (mguard) {
            TriPiMetricsInferResult rej = {
                .outcome = is_to ? TRIPI_METRICS_INFER_TIMEOUT : TRIPI_METRICS_INFER_REJECTED
            };
            (void)tripi_metrics_guard_on_infer_complete(mguard, &rej);
        }
        tripi_prompt_prepared_free(&prep);
        tripi_mm_prepared_free(&mprep);
        tripi_lora_registry_release(&lora_lease);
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
        tripi_lora_registry_release(&lora_lease);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        if (err_status) *err_status = 500;
        snprintf(err_msg, err_cap, "out of memory");
        return -1;
    }
    h->lease               = mlease;
    h->lora_lease          = lora_lease;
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
        /* Early client disconnect with active scheduler work: retain lease until done!
         * If S7 LoRA lease is active, wait synchronously before releasing lora_lease. */
        if (!h->lora_lease.active &&
            tripi_server_models_detach_cancelled_op(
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
    tripi_lora_registry_release(&h->lora_lease);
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
        j = server_json_parse_strict(req->body, req->body_len);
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
    if (!rt || !rt->mkkv_cache || !server_rt_supports_mkkv(rt)) {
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
    uint32_t blob_crc32 = tripi_mkkv_crc32(blob, blen);
    if (!is_binary && j) {
        TriPiMkkvDigestPins put_pins;
        const char *bad_pin_param = NULL;
        char pin_err[256] = {0};
        if (parse_mkkv_pins_and_origin_json(j, &put_pins, NULL, NULL,
                                            &bad_pin_param, pin_err, sizeof(pin_err)) != 0 ||
            tripi_mkkv_verify_pins(digest, blob_crc32, &put_pins, pin_err, sizeof(pin_err)) != 0) {
            free(owned_blob);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request",
                                        bad_pin_param ? bad_pin_param
                                                      : (put_pins.has_expected_crc32 ? "expected_crc32" : "expected_sha256"),
                                        pin_err[0] ? pin_err : "MKKV integrity pin verification failed");
            return;
        }
    }
    char auto_handle[48];
    const char *eff_handle = handle;
    if (handle_len == 0) {
        snprintf(auto_handle, sizeof(auto_handle), "mkkv_%.32s", digest);
        eff_handle = auto_handle;
    }
    bool has_local = tripi_mkkv_scope_has_local(mp.scope_id);
    if (server_rt_is_muse_mkkv(rt)) {
        char mgerr[256] = {0};
        if (!server_muse_validate_mkkv_parsed(rt, &mp, mgerr, sizeof(mgerr))) {
            free(owned_blob);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request",
                                        is_binary ? "body" : "mongrel_kv_v2_b64",
                                        mgerr[0] ? mgerr : "invalid Muse Glimmer MKKV page geometry");
            return;
        }
    }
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
        size_t cap_b = tripi_mkkv_cache_max_bytes(rt->mkkv_cache);
        char ferr[256];
        snprintf(ferr, sizeof(ferr),
                 "MKKV page cache full or page (%zu bytes) exceeds cache cap (%zu bytes)",
                 blen, cap_b);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_json_free(j);
        (void)send_http_error(conn, 507, "Insufficient Storage", ferr);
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

/* ============================================================================
 * T1 hybrid-state control plane.
 *
 * Validates route family, tenant, handle, envelope and configured fingerprints,
 * and stores page bytes in a tenant-scoped bounded cache. Engine capture and
 * restore hooks are not wired in this milestone: capture and chat-side restore
 * always fail closed with HTTP 501.
 * ============================================================================ */

static bool server_hybrid_parse_fp_arg(const char *v, char out[65]) {
    if (!v || !tripi_hybrid_sha256_hex_valid(v)) return false;
    for (size_t i = 0u; i < 64u; i++) {
        char c = v[i];
        out[i] = (c >= 'A' && c <= 'F') ? (char)(c - 'A' + 'a') : c;
    }
    out[64] = '\0';
    return true;
}

static void server_hybrid_policy(const ServerState *srv, TriPiHybridFingerprintPolicy *pol) {
    pol->model_fingerprint_hex     = srv->has_model_fingerprint ? srv->model_fingerprint : NULL;
    pol->tokenizer_fingerprint_hex = srv->has_tokenizer_fingerprint ? srv->tokenizer_fingerprint : NULL;
    /* Default: no adapter fingerprint expectation (callers that lease a runtime override
     * this with the loaded adapter digest). */
    pol->adapter_fingerprint_hex   = NULL;
}

static const char *server_hybrid_status_text(int http) {
    switch (http) {
        case 404: return "Not Found";
        case 409: return "Conflict";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 503: return "Service Unavailable";
        case 507: return "Insufficient Storage";
        default:  return "Bad Request";
    }
}

static bool server_hybrid_parse_bool_hdr(bool has, bool dup, bool trunc,
                                         const char *val, const char *hdr_name,
                                         bool *out, char *err, size_t err_cap) {
    if (out) *out = false;
    if (!has) return true;
    if (dup || trunc || !val || !val[0]) {
        snprintf(err, err_cap, "%s header must be a single boolean value ('1'/'true' or '0'/'false')",
                 hdr_name ? hdr_name : "header");
        return false;
    }
    if (strcmp(val, "1") == 0 || strcasecmp(val, "true") == 0) {
        if (out) *out = true;
        return true;
    }
    if (strcmp(val, "0") == 0 || strcasecmp(val, "false") == 0) {
        if (out) *out = false;
        return true;
    }
    snprintf(err, err_cap, "%s header must be '1', 'true', '0', or 'false'",
             hdr_name ? hdr_name : "header");
    return false;
}

static void server_hybrid_send_status(TriPiHttpConn *conn, TriPiHybridStatus st, const char *err) {
    int http = tripi_hybrid_status_http(st);
    (void)send_http_error(conn, http, server_hybrid_status_text(http),
                          (err && err[0]) ? err : "hybrid-state request rejected");
}

static bool server_hybrid_resolve_tenant(ServerState *srv, const TriPiHttpConn *conn,
                                         const TriPiHttpReq *req, char *out, size_t cap,
                                         int *out_http, char *err, size_t err_cap) {
    if (out_http) *out_http = 400;
    if (!srv || !req || !out || cap == 0u) {
        snprintf(err, err_cap, "invalid hybrid-state tenant resolution arguments");
        return false;
    }
    int thttp = 400;
    if (server_resolve_tenant_http(srv, conn, req, "", 0u, out, cap, &thttp, err, err_cap) != 0) {
        if (out_http) *out_http = (thttp >= 400 && thttp <= 599) ? thttp : 400;
        return false;
    }
    if (!out[0] || !tripi_hybrid_tenant_valid(out)) {
        if (out_http) *out_http = 400;
        snprintf(err, err_cap, "resolved tenant identifier is invalid for hybrid-state cache");
        return false;
    }
    if (out_http) *out_http = 200;
    return true;
}

static bool server_hybrid_handle_from_hdr(const TriPiHttpReq *req, char *out, size_t cap,
                                          char *err, size_t err_cap) {
    if (!req || !req->has_hybrid_handle_hdr || req->hybrid_handle_hdr_dup ||
        req->hybrid_handle_hdr_truncated) {
        snprintf(err, err_cap, "X-TriPi-Hybrid-Handle header is required and must be unique");
        return false;
    }
    if (!tripi_hybrid_handle_valid(req->hybrid_handle_hdr)) {
        snprintf(err, err_cap, "X-TriPi-Hybrid-Handle header is not a valid page handle");
        return false;
    }
    snprintf(out, cap, "%s", req->hybrid_handle_hdr);
    return true;
}

static bool server_hybrid_fingerprints_ready(const ServerState *srv, TriPiHttpConn *conn) {
    if (srv->has_model_fingerprint && srv->has_tokenizer_fingerprint) return true;
    (void)send_http_error_param(conn, 400, "Bad Request", "fingerprint",
        "hybrid-state routes require --model-fingerprint and --tokenizer-fingerprint");
    return false;
}

typedef struct {
    TriPiEngine      *eng;
    TriPiScheduler   *sched;
    TriPiHybridFamily family;
    const uint8_t    *page;
    size_t            len;
    uint8_t           model_fp[TRIPI_SHA256_BYTES];
    uint8_t           tok_fp[TRIPI_SHA256_BYTES];
    uint8_t           adapter_fp[TRIPI_SHA256_BYTES];
    char              err[256];
} ServerHybridValidateCtx;

/* Runs on the scheduler thread so no language inference can contend with the slot.
 * Pure validation: served geometry, page tmax, model/tokenizer/adapter fingerprints, and
 * every family-codec invariant. Never mutates model state. */
static int server_hybrid_validate_cb(void *vctx) {
    ServerHybridValidateCtx *v = (ServerHybridValidateCtx *)vctx;
    if (!v || !v->eng || !v->page || v->len == 0u) return -1;
    if (v->family == TRIPI_HYBRID_FAMILY_CASCADE) {
        return tripi_engine_nh_chsp_validate(v->eng, v->page, v->len, v->model_fp, v->tok_fp,
                                             v->adapter_fp, v->err, sizeof(v->err));
    }
    return tripi_engine_q4_mhsp_validate(v->eng, v->page, v->len, v->model_fp, v->tok_fp,
                                         v->adapter_fp, v->err, sizeof(v->err));
}

/* tripi_hybrid_admit_page() validator hook: full family-codec admission of a page body.
 * P2 off-scheduler validation: runs directly on the HTTP worker under the held TriPiModelLease
 * because tripi_engine_{nh_chsp,q4_mhsp}_validate() reads ONLY immutable post-load geometry
 * and never touches live KV/GDN/slot buffers. */
static int server_hybrid_admit_validator(void *user, const uint8_t *page, size_t len,
                                         char *err, size_t err_cap) {
    ServerHybridValidateCtx *v = (ServerHybridValidateCtx *)user;
    if (!v || !v->eng || !page || len == 0u) {
        snprintf(err, err_cap, "hybrid-state page validation is unavailable");
        return -1;
    }
    v->page   = page;
    v->len    = len;
    v->err[0] = '\0';
    if (server_hybrid_validate_cb(v) != 0) {
        snprintf(err, err_cap, "%s", v->err[0] ? v->err : "page failed family codec validation");
        return -1;
    }
    return 0;
}

static void handle_hybrid_state_load(ServerState *srv, TriPiHttpConn *conn, const TriPiHttpReq *req,
                                     TriPiHybridFamily family) {
    char err[256] = {0};
    char tenant[TRIPI_HYBRID_TENANT_MAX_LEN + 1u];
    char handle[TRIPI_HYBRID_HANDLE_MAX_LEN + 1u];

    if (!srv->hybrid_cache) {
        (void)send_http_error(conn, 503, "Service Unavailable", "hybrid-state page cache is not initialized");
        return;
    }
    if (!server_acquire_route_quota(srv, conn, TRIPI_AUTH_ROUTE_INFERENCE, 1ULL)) return;
    if (!server_hybrid_fingerprints_ready(srv, conn)) return;
    int t_http = 400;
    if (!server_hybrid_resolve_tenant(srv, conn, req, tenant, sizeof(tenant), &t_http, err, sizeof(err))) {
        (void)send_http_error(conn, t_http, server_http_status_text(t_http),
                              err[0] ? err : "invalid tenant identity");
        return;
    }
    if (!server_hybrid_handle_from_hdr(req, handle, sizeof(handle), err, sizeof(err))) {
        (void)send_http_error_param(conn, 400, "Bad Request", "X-TriPi-Hybrid-Handle",
                                    err[0] ? err : "invalid hybrid-state request");
        return;
    }
    bool want_lease = false;
    if (!server_hybrid_parse_bool_hdr(req->has_hybrid_lease_hdr, req->hybrid_lease_hdr_dup,
                                      req->hybrid_lease_hdr_truncated, req->hybrid_lease_hdr,
                                      "X-TriPi-Hybrid-Lease", &want_lease, err, sizeof(err))) {
        (void)send_http_error_param(conn, 400, "Bad Request", "X-TriPi-Hybrid-Lease",
                                    err[0] ? err : "invalid X-TriPi-Hybrid-Lease header");
        return;
    }
    bool want_renew = false;
    if (!server_hybrid_parse_bool_hdr(req->has_hybrid_renew_hdr, req->hybrid_renew_hdr_dup,
                                      req->hybrid_renew_hdr_truncated, req->hybrid_renew_hdr,
                                      "X-TriPi-Hybrid-Renew", &want_renew, err, sizeof(err))) {
        (void)send_http_error_param(conn, 400, "Bad Request", "X-TriPi-Hybrid-Renew",
                                    err[0] ? err : "invalid X-TriPi-Hybrid-Renew header");
        return;
    }
    if (want_renew && req->has_hybrid_lease_hdr && !want_lease) {
        (void)send_http_error_param(conn, 400, "Bad Request", "X-TriPi-Hybrid-Renew",
                                    "X-TriPi-Hybrid-Renew: true conflicts with X-TriPi-Hybrid-Lease: false");
        return;
    }
    const bool lease_probe = ((want_lease || want_renew) && req->body_len == 0u);
    if (!lease_probe && (!req->body || req->body_len < (size_t)TRIPI_HYBRID_ENVELOPE_BYTES)) {
        (void)send_http_error_param(conn, 400, "Bad Request", "body",
                                    "page body must carry a complete hybrid-state envelope");
        return;
    }

    /* The page must be admitted against the SERVED model before it can enter or renew a lease:
     * family codec, served geometry, page tmax, and model/tokenizer/adapter fingerprints. */
    if (req->model_hdr_dup || req->model_hdr_truncated) {
        (void)send_http_error_param(conn, 400, "Bad Request", "model",
                                    "invalid, duplicate, or oversized X-TriPi-Model header");
        return;
    }
    const char *req_model = (req->has_model_hdr && req->model_hdr[0]) ? req->model_hdr : NULL;

    TriPiModelLease mlease;
    memset(&mlease, 0, sizeof(mlease));
    int mhttp = 500;
    char mres_err[256] = {0};
    if (tripi_server_models_resolve_and_acquire(
            srv->models, req_model, TRIPI_SRV_OP_CHAT, false, &mlease, &mhttp, mres_err, sizeof(mres_err)) != TRIPI_SRV_MODELS_OK) {
        (void)send_http_error(conn, mhttp >= 400 ? mhttp : 500, server_http_status_text(mhttp),
                              mres_err[0] ? mres_err : "model resolution failed");
        return;
    }
    TriPiModelRuntime *rt = tripi_server_models_lease_runtime(&mlease);
    const bool fam_match = (family == TRIPI_HYBRID_FAMILY_CASCADE)
                         ? (rt && rt->info.family == TRIPI_FAMILY_NEMOTRON_H)
                         : (rt && tripi_info_supports_q4_mhsp(&rt->info));
    if (!rt || !rt->eng || !rt->sched || !fam_match) {
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        (void)send_http_error_param(conn, 400, "Bad Request", "family",
                                    "loaded model family does not match the load route");
        return;
    }

    TriPiHybridFingerprintPolicy pol;
    server_hybrid_policy(srv, &pol);
    pol.adapter_fingerprint_hex = rt->adapter_digest[0] ? rt->adapter_digest : NULL;

    TriPiHybridPageInfo info;
    memset(&info, 0, sizeof(info));
    bool reused = false;

    if (lease_probe) {
        TriPiHybridStatus st = want_renew
            ? tripi_hybrid_cache_lease_renew(srv->hybrid_cache, tenant, handle, family, &pol, &info, err, sizeof(err))
            : tripi_hybrid_cache_lease_acquire(srv->hybrid_cache, tenant, handle, family, &pol, &info, err, sizeof(err));
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        if (st == TRIPI_HYBRID_ERR_NOT_FOUND) {
            (void)send_http_error(conn, 404, "Not Found",
                                  err[0] ? err : "hybrid-state page handle not resident for tenant");
            return;
        }
        if (st != TRIPI_HYBRID_OK) {
            server_hybrid_send_status(conn, st, err);
            return;
        }
        reused = true;
    } else {
        ServerHybridValidateCtx vctx;
        memset(&vctx, 0, sizeof(vctx));
        vctx.eng    = rt->eng;
        vctx.sched  = rt->sched;
        vctx.family = family;
        if (!tripi_hybrid_fp_from_hex(srv->model_fingerprint, vctx.model_fp) ||
            !tripi_hybrid_fp_from_hex(srv->tokenizer_fingerprint, vctx.tok_fp) ||
            (rt->adapter_digest[0] && !tripi_hybrid_fp_from_hex(rt->adapter_digest, vctx.adapter_fp))) {
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            (void)send_http_error_param(conn, 400, "Bad Request", "fingerprint",
                                        "configured fingerprints must be 64-hex SHA-256 values");
            return;
        }

        TriPiHybridPageValidator validator;
        validator.validate = server_hybrid_admit_validator;
        validator.user     = &vctx;

        TriPiHybridEnvelope env;
        memset(&env, 0, sizeof(env));
        TriPiHybridStatus st = tripi_hybrid_admit_page((const uint8_t *)req->body, req->body_len,
                                                       family, &pol, &validator, &env, err, sizeof(err));
        if (st != TRIPI_HYBRID_OK) {
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            server_hybrid_send_status(conn, st, err);
            return;
        }

        const bool renew_lease = want_renew && (!req->has_hybrid_lease_hdr || want_lease);
        st = want_renew
            ? tripi_hybrid_cache_put_renew(srv->hybrid_cache, tenant, handle,
                                           (const uint8_t *)req->body, req->body_len,
                                           family, &pol, renew_lease,
                                           (want_lease || want_renew),
                                           &info, &reused, err, sizeof(err))
            : tripi_hybrid_cache_put_ex(srv->hybrid_cache, tenant, handle,
                                        (const uint8_t *)req->body, req->body_len,
                                        family, &pol, want_lease, want_lease,
                                        &info, &reused, err, sizeof(err));
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        if (st != TRIPI_HYBRID_OK) {
            server_hybrid_send_status(conn, st, err);
            return;
        }
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 448u);
    tripi_jb_printf(&jb, "{\"stored\":true,\"reused\":%s,\"page_handle\":", reused ? "true" : "false");
    tripi_jb_cstr(&jb, info.handle);
    tripi_jb_puts(&jb, ",\"sha256\":");
    tripi_jb_cstr(&jb, info.sha256_hex);
    tripi_jb_printf(&jb,
                    ",\"n_pos\":%u,\"version\":%u,\"generation\":%llu,\"lease_count\":%u,\"revocation_gen\":%llu",
                    (unsigned)info.n_pos,
                    (unsigned)info.version,
                    (unsigned long long)info.generation,
                    (unsigned)info.lease_count,
                    (unsigned long long)info.revocation_gen);
    if (info.mm_meta.present) {
        char md_hex[TRIPI_SHA256_HEX];
        tripi_sha256_hex(info.mm_meta.media_digest, md_hex);
        tripi_jb_printf(&jb, ",\"mrope_delta\":%d,\"next_image_idx\":%u,\"media_digest\":\"%s\"",
                        (int)info.mm_meta.mrope_delta,
                        (unsigned)info.mm_meta.next_image_idx,
                        md_hex);
    }
    tripi_jb_putc(&jb, '}');
    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

/* ---- T2B-2 live capture helpers ---- */

typedef struct {
    const TriPiTokenizer *tok;
    TriPiStreamDecoder    sdec;
    char                 *buf;
    size_t                buf_cap;
} ServerHybridDecodeCtx;

static int server_hybrid_decode_one(void *user, int32_t tok_id, const char **out_ptr, size_t *out_len) {
    ServerHybridDecodeCtx *d = (ServerHybridDecodeCtx *)user;
    if (!d || !d->tok) return -1;
    if (tok_id < 0 || tok_id >= tripi_tok_vocab_size(d->tok)) return -1;
    uint32_t plen = 0u;
    (void)tripi_tok_piece(d->tok, tok_id, &plen);
    size_t need = (size_t)plen + 64u;
    if (need < 1024u) need = 1024u;
    if (need > d->buf_cap) {
        char *nb = (char *)realloc(d->buf, need);
        if (!nb) return -1;
        d->buf = nb;
        d->buf_cap = need;
    }
    size_t len = tripi_sdec_push(&d->sdec, tok_id, d->buf, d->buf_cap);
    if (len + 1u >= d->buf_cap) return -1; /* fail closed on buffer saturation */
    if (out_ptr) *out_ptr = d->buf;
    if (out_len) *out_len = len;
    return 0;
}

typedef struct {
    TriPiModelRuntime        *rt;
    TriPiHybridFamily         family;
    TriPiHybridRecurrentQuant rquant;
    const int32_t            *ids;
    const float              *embeds;
    const int32_t            *mrope_pos;
    int32_t                   n_pos;
    TriPiHybridMmMeta         mm_ext;
    uint8_t                   model_fp[TRIPI_SHA256_BYTES];
    uint8_t                   tok_fp[TRIPI_SHA256_BYTES];
    uint8_t                   adapter_fp[TRIPI_SHA256_BYTES]; /* all-zero when no adapter is loaded */
    uint8_t                   prefix_sha[TRIPI_SHA256_BYTES];
    uint8_t                  *buf;
    size_t                    len;
    char                      err[256];
} ServerHybridCaptureCtx;

static const char *server_hybrid_rquant_name(TriPiHybridRecurrentQuant rq) {
    if (rq == TRIPI_HYBRID_RECURRENT_INT8_G32) return "int8_g32";
    if (rq == TRIPI_HYBRID_RECURRENT_BF16)     return "bf16";
    return "fp32";
}

#if defined(__GNUC__)
extern size_t tripi_engine_nh_chsp_layer_pattern(const struct TriPiEngine *eng, char *out, size_t cap) __attribute__((weak));
#endif

static const char k_hybrid_position_contract[] = "pure_nope";

/* Runs on the scheduler thread so no language inference can contend with the slot. */
static int server_hybrid_capture_cb(void *vctx) {
    ServerHybridCaptureCtx *c = (ServerHybridCaptureCtx *)vctx;
    if (!c || !c->rt || !c->rt->eng) return -1;
    TriPiEngine *eng = c->rt->eng;
    int rc = -1;

    if (c->family == TRIPI_HYBRID_FAMILY_CASCADE) {
        char lp_buf[129];
        lp_buf[0] = '\0';
        const char *layer_pattern = "";
        if (tripi_engine_nh_chsp_layer_pattern &&
            tripi_engine_nh_chsp_layer_pattern(eng, lp_buf, sizeof(lp_buf)) > 0u) {
            layer_pattern = lp_buf;
        }
        tripi_engine_nh_chsp_reset(eng);
        if (tripi_engine_prefill_embeds_ex(eng, c->ids, NULL, c->n_pos, 0, false, NULL, NULL) != 0) {
            snprintf(c->err, sizeof(c->err), "cascade prefix prefill failed");
            goto done;
        }
        size_t need = (c->rquant == TRIPI_HYBRID_RECURRENT_FP32)
                    ? tripi_engine_nh_chsp_size(eng, strlen(k_hybrid_position_contract),
                                                strlen(layer_pattern))
                    : tripi_engine_nh_chsp_size_ex(eng, c->rquant,
                                                   strlen(k_hybrid_position_contract),
                                                   strlen(layer_pattern));
        if (need == 0u) {
            snprintf(c->err, sizeof(c->err), "cascade page size could not be derived");
            goto done;
        }
        c->buf = (uint8_t *)malloc(need);
        if (!c->buf) {
            snprintf(c->err, sizeof(c->err), "out of memory allocating the cascade page");
            goto done;
        }
        int ser_rc = (c->rquant == TRIPI_HYBRID_RECURRENT_FP32)
                   ? tripi_engine_nh_chsp_serialize(eng, c->model_fp, c->tok_fp, c->adapter_fp, c->prefix_sha,
                                                    k_hybrid_position_contract, layer_pattern,
                                                    c->buf, need, &c->len)
                   : tripi_engine_nh_chsp_serialize_ex(eng, c->rquant, c->model_fp, c->tok_fp,
                                                       c->adapter_fp, c->prefix_sha,
                                                       k_hybrid_position_contract, layer_pattern,
                                                       c->buf, need, &c->len, c->err, sizeof(c->err));
        if (ser_rc != 0) {
            if (!c->err[0]) snprintf(c->err, sizeof(c->err), "cascade page serialization failed");
            goto done;
        }
    } else if (c->mm_ext.present) {
        tripi_engine_q4_mhsp_reset_slot(eng);
        if (!tripi_engine_set_mrope || !tripi_engine_q4_mhsp_size_v3 || !tripi_engine_q4_mhsp_serialize_v3) {
            snprintf(c->err, sizeof(c->err), "MHSP v3 multimodal codec unavailable");
            goto done;
        }
        const int32_t m_sec[3] = {
            (int32_t)c->mm_ext.mrope_sec[0],
            (int32_t)c->mm_ext.mrope_sec[1],
            (int32_t)c->mm_ext.mrope_sec[2]
        };
        if (tripi_engine_set_mrope(eng, c->mrope_pos, c->n_pos, c->mm_ext.mrope_delta, m_sec) != 0) {
            snprintf(c->err, sizeof(c->err), "failed to install Canvas M-RoPE for multimodal capture");
            goto done;
        }
        if (tripi_engine_prefill_embeds_ex(eng, c->ids, c->embeds, c->n_pos, 0, false, NULL, NULL) != 0) {
            snprintf(c->err, sizeof(c->err), "multimodal prefix prefill failed");
            goto done;
        }
        size_t need = tripi_engine_q4_mhsp_size_v3(eng, c->n_pos, c->rquant, &c->mm_ext);
        if (need == 0u) {
            snprintf(c->err, sizeof(c->err), "MHSP v3 page size could not be derived");
            goto done;
        }
        c->buf = (uint8_t *)malloc(need);
        if (!c->buf) {
            snprintf(c->err, sizeof(c->err), "out of memory allocating MHSP v3 page");
            goto done;
        }
        int ser_rc = tripi_engine_q4_mhsp_serialize_v3(eng, c->n_pos, c->rquant, &c->mm_ext,
                                                       c->model_fp, c->tok_fp,
                                                       c->adapter_fp, c->prefix_sha,
                                                       c->buf, need, &c->len,
                                                       c->err, sizeof(c->err));
        if (ser_rc != 0) {
            if (!c->err[0]) snprintf(c->err, sizeof(c->err), "MHSP v3 page serialization failed");
            goto done;
        }
    } else {
        tripi_engine_q4_mhsp_reset_slot(eng);
        if (tripi_engine_prefill_embeds_ex(eng, c->ids, NULL, c->n_pos, 0, false, NULL, NULL) != 0) {
            snprintf(c->err, sizeof(c->err), "qwen4 prefix prefill failed");
            goto done;
        }
        size_t need = (c->rquant == TRIPI_HYBRID_RECURRENT_FP32)
                    ? tripi_engine_q4_mhsp_size(eng, c->n_pos)
                    : tripi_engine_q4_mhsp_size_ex(eng, c->n_pos, c->rquant);
        if (need == 0u) {
            snprintf(c->err, sizeof(c->err), "qwen4 page size could not be derived");
            goto done;
        }
        c->buf = (uint8_t *)malloc(need);
        if (!c->buf) {
            snprintf(c->err, sizeof(c->err), "out of memory allocating the qwen4 page");
            goto done;
        }
        int ser_rc = (c->rquant == TRIPI_HYBRID_RECURRENT_FP32)
                   ? tripi_engine_q4_mhsp_serialize(eng, c->n_pos, c->model_fp, c->tok_fp,
                                                    c->adapter_fp, c->prefix_sha,
                                                    c->buf, need, &c->len)
                   : tripi_engine_q4_mhsp_serialize_ex(eng, c->n_pos, c->rquant, c->model_fp, c->tok_fp,
                                                       c->adapter_fp, c->prefix_sha,
                                                       c->buf, need, &c->len, c->err, sizeof(c->err));
        if (ser_rc != 0) {
            if (!c->err[0]) snprintf(c->err, sizeof(c->err), "qwen4 page serialization failed");
            goto done;
        }
    }
    rc = 0;

done:
    /* Reset the model/slot AND clear Canvas M-RoPE unconditionally, even on error,
     * so no captured recurrent/KV/M-RoPE state can leak to subsequent requests. */
    if (tripi_engine_clear_mrope) tripi_engine_clear_mrope(eng);
    if (c->family == TRIPI_HYBRID_FAMILY_CASCADE) tripi_engine_nh_chsp_reset(eng);
    else                                          tripi_engine_q4_mhsp_reset_slot(eng);
    if (rc != 0) {
        free(c->buf);
        c->buf = NULL;
        c->len = 0u;
    }
    return rc;
}

static void handle_hybrid_state_capture(ServerState *srv, TriPiHttpConn *conn, const TriPiHttpReq *req,
                                        TriPiHybridFamily family) {
    char err[256] = {0};
    (void)err;
    if (!server_acquire_route_quota(srv, conn, TRIPI_AUTH_ROUTE_INFERENCE, 1ULL)) return;
    if (!server_hybrid_fingerprints_ready(srv, conn)) return;
    if (!req->body || req->body_len == 0u) {
        (void)send_http_error_param(conn, 400, "Bad Request", "body",
                                    "capture requires a JSON object body");
        return;
    }
    size_t b = 0u, e = req->body_len;
    while (b < e && (req->body[b] == ' ' || req->body[b] == '\t' ||
                     req->body[b] == '\r' || req->body[b] == '\n')) b++;
    while (e > b && (req->body[e - 1u] == ' ' || req->body[e - 1u] == '\t' ||
                     req->body[e - 1u] == '\r' || req->body[e - 1u] == '\n')) e--;
    if (b >= e || req->body[b] != '{' || req->body[e - 1u] != '}' ||
        memchr(req->body, '\0', req->body_len) != NULL) {
        (void)send_http_error_param(conn, 400, "Bad Request", "body",
                                    "capture body must be a JSON object without embedded NUL bytes");
        return;
    }
    /* ---- T2B-2 live capture: render, split at a token boundary, prefill, serialize ---- */
    TriPiJson *j = server_json_parse_strict(req->body, req->body_len);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "body",
                                    "capture body must be a JSON object");
        return;
    }
    /* Validate optional "family" field after bounded JSON parsing (never scan raw body). */
    const TriPiJson *jfam = tripi_json_get(j, "family");
    if (jfam && jfam->type != TRIPI_JSON_NULL) {
        const char *expected_fam = tripi_hybrid_family_name(family);
        size_t expected_len = strlen(expected_fam);
        if (jfam->type != TRIPI_JSON_STRING || !jfam->v.str.s ||
            jfam->v.str.len != expected_len ||
            memcmp(jfam->v.str.s, expected_fam, expected_len) != 0) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "family",
                                        "requested family does not match the capture route");
            return;
        }
    }
    {
        bool cap_think_req = tripi_json_get_bool(j, "enable_thinking", false);
        const TriPiJson *jctk = tripi_json_get(j, "chat_template_kwargs");
        if (!cap_think_req && jctk && jctk->type == TRIPI_JSON_OBJECT) {
            cap_think_req = tripi_json_get_bool(jctk, "enable_thinking", false);
        }
        const TriPiJson *jre = tripi_json_get(j, "reasoning_effort");
        if ((!jre || jre->type == TRIPI_JSON_NULL) && jctk && jctk->type == TRIPI_JSON_OBJECT) {
            jre = tripi_json_get(jctk, "reasoning_effort");
        }
        if (!cap_think_req && jre && jre->type != TRIPI_JSON_NULL) {
            const char *res = NULL;
            size_t rel = 0u;
            if (!json_str_clean(jre, &res, &rel) ||
                (strcasecmp(res, "off") != 0 && strcasecmp(res, "none") != 0)) {
                cap_think_req = true;
            }
        }
        if (cap_think_req) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "enable_thinking",
                                        "enable_thinking and reasoning_effort must be false/off on a capture request");
            return;
        }
    }
    if (tripi_json_get_bool(j, "speculation", false)) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "speculation",
                                    "speculation must be false or omitted on a capture request");
        return;
    }
    /* Optional disk-only v2 recurrent state quantization selector (default: fp32 v1). */
    TriPiHybridRecurrentQuant rquant = TRIPI_HYBRID_RECURRENT_FP32;
    const TriPiJson *jrq = tripi_json_get(j, "recurrent_quant");
    if (jrq && jrq->type != TRIPI_JSON_NULL) {
        const char *rqs = NULL;
        size_t rql = 0u;
        if (!json_str_clean(jrq, &rqs, &rql)) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "recurrent_quant",
                                        "recurrent_quant must be one of: fp32, int8_g32, bf16");
            return;
        }
        if (rql == 4u && memcmp(rqs, "fp32", 4u) == 0) {
            rquant = TRIPI_HYBRID_RECURRENT_FP32;
        } else if (rql == 8u && memcmp(rqs, "int8_g32", 8u) == 0) {
            rquant = TRIPI_HYBRID_RECURRENT_INT8_G32;
        } else if (rql == 4u && memcmp(rqs, "bf16", 4u) == 0) {
            rquant = TRIPI_HYBRID_RECURRENT_BF16;
        } else {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "recurrent_quant",
                                        "recurrent_quant must be one of: fp32, int8_g32, bf16");
            return;
        }
    }

    const TriPiJson *jtmax = tripi_json_get(j, "tmax");
    if (jtmax && jtmax->type == TRIPI_JSON_NUMBER && jtmax->v.num <= 0.0) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "tmax", "tmax must be a positive integer");
        return;
    }
    /* Optional generation budget: the capture must leave room for the planned generation
     * inside the served tmax. Checked after the prompt is prepared (n_prompt is only known
     * then) and before any prefill work is scheduled. */
    int64_t gen_budget     = 0;
    bool    has_gen_budget = false;
    const TriPiJson *jgb = tripi_json_get(j, "generation_budget");
    if (jgb && jgb->type != TRIPI_JSON_NULL) {
        if (jgb->type != TRIPI_JSON_NUMBER || !(jgb->v.num >= 0.0) || jgb->v.num > 9.0e15 ||
            jgb->v.num != (double)(int64_t)jgb->v.num) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "generation_budget",
                                        "generation_budget must be a non-negative integer");
            return;
        }
        gen_budget     = (int64_t)jgb->v.num;
        has_gen_budget = true;
    }

    const TriPiJson *jev  = tripi_json_get(j, "packed_evidence");
    const TriPiJson *jsep = tripi_json_get(j, "separator");
    const TriPiJson *jq   = tripi_json_get(j, "question");
    const TriPiJson *jmsgs = tripi_json_get(j, "messages");
    if (!jmsgs || jmsgs->type != TRIPI_JSON_ARRAY) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "messages",
                                    "messages must be a JSON array");
        return;
    }

    /* Suite 3 Arm D: optional `"capture_mode": "multimodal_prefix"` (or omitted `packed_evidence`
     * with media parts in `messages` on the Qwen4/MHSP route). */
    bool mm_capture_mode = false;
    const TriPiJson *jcm = tripi_json_get(j, "capture_mode");
    if (jcm && jcm->type != TRIPI_JSON_NULL) {
        const char *cms = NULL;
        size_t cml = 0u;
        if (!json_str_clean(jcm, &cms, &cml)) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "capture_mode",
                                        "capture_mode must be 'text_prefix' or 'multimodal_prefix'");
            return;
        }
        if (cml == 17u && memcmp(cms, "multimodal_prefix", 17u) == 0) {
            mm_capture_mode = true;
        } else if (!(cml == 11u && memcmp(cms, "text_prefix", 11u) == 0)) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "capture_mode",
                                        "capture_mode must be 'text_prefix' or 'multimodal_prefix'");
            return;
        }
    } else if ((!jev || jev->type == TRIPI_JSON_NULL) &&
               family == TRIPI_HYBRID_FAMILY_QWEN4 &&
               tripi_mm_messages_have_media(jmsgs)) {
        mm_capture_mode = true;
    }

    if (mm_capture_mode) {
        if (family != TRIPI_HYBRID_FAMILY_QWEN4) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "capture_mode",
                                        "multimodal_prefix capture is only supported on /v1/hybridstate/qwen4/capture");
            return;
        }
        const bool disable_vis_cache_cap = tripi_json_get_bool(j, "disable_vision_cache", false);
        const size_t nm = jmsgs->v.arr.len;
        if (nm == 0u) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "messages",
                                        "multimodal_prefix capture requires at least one user message");
            return;
        }
        for (size_t mi = 0u; mi + 1u < nm; mi++) {
            const TriPiJson *m = jmsgs->v.arr.items[mi];
            const char *role = (m && m->type == TRIPI_JSON_OBJECT) ? tripi_json_get_str(m, "role", "") : "";
            const TriPiJson *mc = (m && m->type == TRIPI_JSON_OBJECT) ? tripi_json_get(m, "content") : NULL;
            if ((strcmp(role, "system") != 0 && strcmp(role, "developer") != 0) ||
                (mc && mc->type != TRIPI_JSON_STRING)) {
                tripi_json_free(j);
                (void)send_http_error_param(conn, 400, "Bad Request", "messages",
                                            "multimodal_prefix capture allows only string system/developer messages before final user message");
                return;
            }
        }
        const TriPiJson *umsg = jmsgs->v.arr.items[nm - 1u];
        const char *urole = (umsg && umsg->type == TRIPI_JSON_OBJECT) ? tripi_json_get_str(umsg, "role", "") : "";
        const TriPiJson *ucnt = (umsg && umsg->type == TRIPI_JSON_OBJECT) ? tripi_json_get(umsg, "content") : NULL;
        if (strcmp(urole, "user") != 0 || !ucnt || ucnt->type != TRIPI_JSON_ARRAY || ucnt->v.arr.len == 0u) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "messages",
                                        "multimodal_prefix capture requires final user message with image_url array");
            return;
        }
        int n_img_parts = 0;
        for (size_t k = 0u; k < ucnt->v.arr.len; k++) {
            const TriPiJson *it = ucnt->v.arr.items[k];
            const char *ty = (it && it->type == TRIPI_JSON_OBJECT) ? tripi_json_get_str(it, "type", "") : "";
            if (strcmp(ty, "image_url") == 0 || strcmp(ty, "input_image") == 0) {
                n_img_parts++;
            } else if (strcmp(ty, "text") == 0 || strcmp(ty, "input_text") == 0) {
                const TriPiJson *jt = tripi_json_get(it, "text");
                if (jt && jt->type == TRIPI_JSON_STRING && jt->v.str.len > 0u) {
                    tripi_json_free(j);
                    (void)send_http_error_param(conn, 400, "Bad Request", "messages",
                                                "multimodal_prefix capture must contain zero question text");
                    return;
                }
            } else {
                tripi_json_free(j);
                (void)send_http_error_param(conn, 400, "Bad Request", "messages",
                                            "multimodal_prefix capture only supports image_url parts");
                return;
            }
        }
        if (n_img_parts <= 0 || n_img_parts > (int)TRIPI_HYBRID_MM_MAX_IMAGES) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "messages",
                                        "multimodal_prefix capture requires 1..16 image_url parts");
            return;
        }

        const char *req_model = tripi_json_get_str(j, "model", NULL);
        TriPiModelLease mlease;
        memset(&mlease, 0, sizeof(mlease));
        int mhttp = 500;
        char mres_err[256] = {0};
        if (tripi_server_models_resolve_and_acquire(
                srv->models, (req_model && req_model[0]) ? req_model : NULL,
                TRIPI_SRV_OP_CHAT, false, &mlease, &mhttp, mres_err, sizeof(mres_err)) != TRIPI_SRV_MODELS_OK) {
            tripi_json_free(j);
            (void)send_http_error(conn, mhttp >= 400 ? mhttp : 500, server_http_status_text(mhttp),
                                  mres_err[0] ? mres_err : "model resolution failed");
            return;
        }
        TriPiModelRuntime *rt = tripi_server_models_lease_runtime(&mlease);
        if (!rt || !rt->eng || !rt->sched || !rt->tok || !rt->mm ||
            rt->info.family != TRIPI_FAMILY_MOE || !tripi_info_supports_q4_mhsp(&rt->info) ||
            rt->mm_info.arch != 6 /* TRIPI_VIS_ARCH_MINICPMV47 */) {
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "capture_mode",
                                        "multimodal_prefix capture requires MiniCPM-V-4.7 / qwen35 with --mmproj loaded");
            return;
        }

        TriPiMmPrepared mprep;
        memset(&mprep, 0, sizeof(mprep));
        char mm_err[256] = {0};
        if (server_run_mm_prepare(rt, jmsgs, disable_vis_cache_cap, 0, &mprep, mm_err, sizeof(mm_err)) != 0 ||
            !mprep.has_media || mprep.n_video_frames > 0 || mprep.n_items != mprep.n_images ||
            mprep.n_images <= 0 || mprep.n_images > (int)TRIPI_HYBRID_MM_MAX_IMAGES ||
            !mprep.has_media_digest_v3 || mprep.n_messages <= 0) {
            tripi_mm_prepared_free(&mprep);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_json_free(j);
            (void)send_http_error(conn, 400, "Bad Request",
                                  mm_err[0] ? mm_err : "multimodal_prefix media encoding failed");
            return;
        }

        static const char k_cap_sent[] = "__TRIPI_MM_CAP_SENTINEL_V3__";
        const size_t k_cap_sent_len = sizeof(k_cap_sent) - 1u;
        const char *u_markers = mprep.text_msgs[mprep.n_messages - 1].content;
        const size_t u_mlen = u_markers ? strlen(u_markers) : 0u;
        char *u_with_sent = (char *)malloc(u_mlen + 1u + k_cap_sent_len + 1u);
        if (!u_with_sent) {
            tripi_mm_prepared_free(&mprep);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_json_free(j);
            (void)send_http_error(conn, 500, "Internal Server Error", "out of memory building capture sentinel");
            return;
        }
        memcpy(u_with_sent, u_markers, u_mlen);
        u_with_sent[u_mlen] = '\n'; /* Canonical trailing '\n' separator matching join_newline */
        memcpy(u_with_sent + u_mlen + 1u, k_cap_sent, k_cap_sent_len);
        u_with_sent[u_mlen + 1u + k_cap_sent_len] = '\0';

        TriPiJson *cap_jmsgs = server_hybrid_build_sentinel_msgs(
            mprep.text_msgs, mprep.n_messages, u_with_sent, u_mlen + 1u + k_cap_sent_len);
        free(u_with_sent);
        if (!cap_jmsgs) {
            tripi_mm_prepared_free(&mprep);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_json_free(j);
            (void)send_http_error(conn, 500, "Internal Server Error", "failed to construct capture messages");
            return;
        }

        TriPiPromptRequest preq;
        tripi_prompt_req_init_default(&preq, TRIPI_PROMPT_CLIENT_OPENAI);
        preq.is_chat                  = true;
        preq.jmsgs                    = cap_jmsgs;
        preq.enable_thinking          = false;
        preq.enable_thinking_explicit = true;
        preq.has_hybrid_state         = true;
        preq.use_recall_explicit      = true;
        preq.use_recall               = false;
        preq.disable_prefix_reuse     = true;
        preq.enforce_context_limit    = false;

        TriPiPromptModelCtx pmctx;
        server_fill_prompt_model_ctx(rt, &pmctx);
        TriPiPromptPrepared prep;
        memset(&prep, 0, sizeof(prep));
        char perr[256] = {0};
        if (tripi_prompt_prepare(&pmctx, &preq, &prep, perr, sizeof(perr)) != 0 ||
            !prep.rendered_prompt || prep.rendered_len == 0u) {
            tripi_prompt_prepared_free(&prep);
            tripi_json_free(cap_jmsgs);
            tripi_mm_prepared_free(&mprep);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_json_free(j);
            (void)send_http_error(conn, 400, "Bad Request",
                                  perr[0] ? perr : "failed to render multimodal_prefix template");
            return;
        }
        tripi_json_free(cap_jmsgs);

        size_t sent_end = 0u;
        if (tripi_hybrid_locate_unique(prep.rendered_prompt, prep.rendered_len,
                                       k_cap_sent, k_cap_sent_len, &sent_end) != 0 ||
            sent_end <= k_cap_sent_len) {
            tripi_prompt_prepared_free(&prep);
            tripi_mm_prepared_free(&mprep);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_json_free(j);
            (void)send_http_error(conn, 400, "Bad Request",
                                  "failed to isolate unique multimodal_prefix sentinel boundary");
            return;
        }
        const size_t pfx_str_len = sent_end - k_cap_sent_len;
        int eff_add_bos = (preq.add_bos >= -1) ? preq.add_bos : pmctx.default_add_bos;

        int32_t *cap_ids    = NULL;
        float   *cap_embeds = NULL;
        int32_t  cap_n_pos  = 0;
        char serr[256] = {0};
        if (!tripi_mm_splice_prompt_ex || !tripi_mm_compute_canvas_mrope_ex ||
            tripi_mm_splice_prompt_ex(rt->info.arch, tripi_engine_gguf(rt->eng), rt->tok,
                                      prep.rendered_prompt, pfx_str_len, &mprep,
                                      eff_add_bos, rt->info.H, rt->info.tmax,
                                      &cap_ids, &cap_embeds, &cap_n_pos, serr, sizeof(serr)) != 0 ||
            !cap_ids || !cap_embeds || cap_n_pos <= 0) {
            free(cap_ids); free(cap_embeds);
            tripi_prompt_prepared_free(&prep);
            tripi_mm_prepared_free(&mprep);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_json_free(j);
            (void)send_http_error(conn, 400, "Bad Request",
                                  serr[0] ? serr : "failed to splice multimodal_prefix embeddings");
            return;
        }
        tripi_prompt_prepared_free(&prep);

        if (has_gen_budget &&
            tripi_hybrid_budget_fits((int64_t)cap_n_pos, gen_budget, (int64_t)rt->info.tmax) != 0) {
            free(cap_ids); free(cap_embeds);
            tripi_mm_prepared_free(&mprep);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 422, "Unprocessable Entity", "generation_budget",
                                        "n_pos + generation_budget exceeds the served tmax");
            return;
        }

        int32_t m_sec[3] = { 11, 11, 10 };
        int32_t *cap_mpos = NULL;
        int32_t cap_mdelta = 0;
        int32_t cap_frame_end = 0;
        if (!server_resolve_minicpm_mrope_sec(tripi_engine_gguf(rt->eng), m_sec) ||
            tripi_mm_compute_canvas_mrope_ex(rt->tok, &mprep, cap_ids, cap_n_pos, 0, 0,
                                             &cap_mpos, &cap_mdelta, &cap_frame_end) != 0 ||
            !cap_mpos || cap_frame_end != cap_n_pos) {
            free(cap_mpos); free(cap_ids); free(cap_embeds);
            tripi_mm_prepared_free(&mprep);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_json_free(j);
            (void)send_http_error(conn, 400, "Bad Request",
                                  "multimodal_prefix failed Canvas M-RoPE frame_end == n_pos verification");
            return;
        }

        uint8_t prefix_sha[TRIPI_SHA256_BYTES];
        tripi_hybrid_prefix_token_sha256(cap_ids, (uint32_t)cap_n_pos, prefix_sha);

        ServerHybridCaptureCtx cctx;
        memset(&cctx, 0, sizeof(cctx));
        cctx.rt        = rt;
        cctx.family    = family;
        cctx.rquant    = rquant;
        cctx.ids       = cap_ids;
        cctx.embeds    = cap_embeds;
        cctx.mrope_pos = cap_mpos;
        cctx.n_pos     = cap_n_pos;
        cctx.mm_ext.present        = true;
        cctx.mm_ext.mrope_delta    = cap_mdelta;
        cctx.mm_ext.mrope_sec[0]   = (uint16_t)m_sec[0];
        cctx.mm_ext.mrope_sec[1]   = (uint16_t)m_sec[1];
        cctx.mm_ext.mrope_sec[2]   = (uint16_t)m_sec[2];
        cctx.mm_ext.mm_flags       = (uint8_t)(TRIPI_HYBRID_MM_FLAG_HAS_MEDIA |
                                               TRIPI_HYBRID_MM_FLAG_HAS_CANVAS_MROPE);
        cctx.mm_ext.next_image_idx = (uint8_t)mprep.n_images;
        memcpy(cctx.mm_ext.media_digest, mprep.media_digest_v3, TRIPI_SHA256_BYTES);
        memcpy(cctx.prefix_sha, prefix_sha, TRIPI_SHA256_BYTES);

        if (!tripi_hybrid_fp_from_hex(srv->model_fingerprint, cctx.model_fp) ||
            !tripi_hybrid_fp_from_hex(srv->tokenizer_fingerprint, cctx.tok_fp) ||
            (rt->adapter_digest[0] && !tripi_hybrid_fp_from_hex(rt->adapter_digest, cctx.adapter_fp))) {
            free(cap_mpos); free(cap_ids); free(cap_embeds);
            tripi_mm_prepared_free(&mprep);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "fingerprint",
                                        "configured fingerprints must be 64-hex SHA-256 values");
            return;
        }

        int crc = tripi_scheduler_run_exclusive(rt->sched, server_hybrid_capture_cb, &cctx);
        char media_dig_hex[TRIPI_SHA256_HEX];
        memcpy(media_dig_hex, mprep.media_digest_v3_hex, TRIPI_SHA256_HEX);
        const uint8_t next_img_idx = cctx.mm_ext.next_image_idx;

        free(cap_mpos);
        free(cap_ids);
        free(cap_embeds);
        tripi_mm_prepared_free(&mprep);
        tripi_json_free(j);

        if (crc != 0 || !cctx.buf || cctx.len == 0u) {
            free(cctx.buf);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            (void)send_http_error(conn, 500, "Internal Server Error",
                                  cctx.err[0] ? cctx.err : "multimodal MHSP v3 capture failed");
            return;
        }

        char body_sha_hex[TRIPI_SHA256_HEX];
        char prefix_hex[TRIPI_SHA256_HEX];
        tripi_sha256_bytes_hex(cctx.buf, cctx.len, body_sha_hex);
        tripi_sha256_hex(prefix_sha, prefix_hex);

        char hdrs[1024];
        snprintf(hdrs, sizeof(hdrs),
                 "X-TriPi-Hybrid-Family: %s\r\n"
                 "X-TriPi-Hybrid-Model: %s\r\n"
                 "X-TriPi-Hybrid-Sha256: %s\r\n"
                 "X-TriPi-Hybrid-N-Pos: %u\r\n"
                 "X-TriPi-Hybrid-Prefix-Sha256: %s\r\n"
                 "X-TriPi-Hybrid-Recurrent-Quant: %s\r\n"
                 "X-TriPi-Hybrid-Mrope-Delta: %d\r\n"
                 "X-TriPi-Hybrid-Media-Digest: %s\r\n"
                 "X-TriPi-Hybrid-Next-Image-Idx: %u\r\n",
                 tripi_hybrid_family_name(family), rt->model_id, body_sha_hex,
                 (unsigned)cap_n_pos, prefix_hex, server_hybrid_rquant_name(rquant),
                 (int)cap_mdelta, media_dig_hex, (unsigned)next_img_idx);

        (void)tripi_http_conn_send_text_ex(conn, 200, "OK", "application/octet-stream",
                                           hdrs, (const char *)cctx.buf, cctx.len);
        free(cctx.buf);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        return;
    }

    const char *ev = NULL, *sep = NULL, *qs = NULL;
    size_t ev_len = 0u, sep_len = 0u, q_len = 0u;
    if (!jev || jev->type != TRIPI_JSON_STRING || !json_str_clean(jev, &ev, &ev_len) || ev_len == 0u) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "packed_evidence",
                                    "packed_evidence must be a non-empty string");
        return;
    }
    if (!jsep || jsep->type != TRIPI_JSON_STRING || !json_str_clean(jsep, &sep, &sep_len) || sep_len == 0u) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "separator",
                                    "separator must be a non-empty string");
        return;
    }
    if (sep_len == 2u && memcmp(sep, "\n\n", 2u) == 0) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "separator",
                                    "separator must not be a bare blank line");
        return;
    }
    if (!jq || jq->type != TRIPI_JSON_STRING || !json_str_clean(jq, &qs, &q_len)) {
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "question",
                                    "question must be a string");
        return;
    }

    /* user_content, when supplied, must be exactly packed_evidence + separator + question. */
    const size_t user_len = ev_len + sep_len + q_len;
    char *user_content = (char *)malloc(user_len + 1u);
    char *needle       = (char *)malloc(ev_len + sep_len + 1u);
    if (!user_content || !needle) {
        free(user_content);
        free(needle);
        tripi_json_free(j);
        (void)send_http_error(conn, 500, "Internal Server Error", "out of memory building the capture prefix");
        return;
    }
    memcpy(user_content, ev, ev_len);
    memcpy(user_content + ev_len, sep, sep_len);
    memcpy(user_content + ev_len + sep_len, qs, q_len);
    user_content[user_len] = '\0';
    memcpy(needle, ev, ev_len);
    memcpy(needle + ev_len, sep, sep_len);
    needle[ev_len + sep_len] = '\0';
    const size_t needle_len = ev_len + sep_len;

    const TriPiJson *juc = tripi_json_get(j, "user_content");
    if (juc && juc->type != TRIPI_JSON_NULL) {
        const char *uc = NULL;
        size_t uc_len = 0u;
        if (!json_str_clean(juc, &uc, &uc_len) || uc_len != user_len ||
            memcmp(uc, user_content, user_len) != 0) {
            free(user_content);
            free(needle);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "user_content",
                                        "user_content must equal packed_evidence + separator + question");
            return;
        }
    }

    const char *req_model = tripi_json_get_str(j, "model", NULL);
    TriPiModelLease mlease;
    memset(&mlease, 0, sizeof(mlease));
    int mhttp = 500;
    char mres_err[256] = {0};
    if (tripi_server_models_resolve_and_acquire(
            srv->models, (req_model && req_model[0]) ? req_model : NULL,
            TRIPI_SRV_OP_CHAT, false, &mlease, &mhttp, mres_err, sizeof(mres_err)) != TRIPI_SRV_MODELS_OK) {
        free(user_content);
        free(needle);
        tripi_json_free(j);
        (void)send_http_error(conn, mhttp >= 400 ? mhttp : 500, server_http_status_text(mhttp),
                              mres_err[0] ? mres_err : "model resolution failed");
        return;
    }
    TriPiModelRuntime *rt = tripi_server_models_lease_runtime(&mlease);

    const bool fam_match = (family == TRIPI_HYBRID_FAMILY_CASCADE)
                         ? (rt && rt->info.family == TRIPI_FAMILY_NEMOTRON_H)
                         : (rt && tripi_info_supports_q4_mhsp(&rt->info));
    if (!rt || !rt->eng || !rt->sched || !rt->tok || !fam_match) {
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        free(user_content);
        free(needle);
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "family",
                                    "loaded model family does not match the capture route");
        return;
    }

    TriPiPromptRequest preq;
    tripi_prompt_req_init_default(&preq, TRIPI_PROMPT_CLIENT_OPENAI);
    preq.is_chat           = true;
    preq.jmsgs             = jmsgs;
    preq.jtools            = NULL;
    preq.enable_thinking          = false;
    preq.enable_thinking_explicit = true;
    preq.has_hybrid_state         = true;
    preq.use_recall_explicit = true;
    preq.use_recall        = false;
    preq.disable_prefix_reuse = true;

    TriPiPromptModelCtx pmctx;
    server_fill_prompt_model_ctx(rt, &pmctx);
    TriPiPromptPrepared prep;
    memset(&prep, 0, sizeof(prep));
    char perr[256] = {0};
    if (tripi_prompt_prepare(&pmctx, &preq, &prep, perr, sizeof(perr)) != 0) {
        tripi_prompt_prepared_free(&prep);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        free(user_content);
        free(needle);
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", perr[0] ? perr : "failed to prepare prompt");
        return;
    }

    /* Context-budget gate: n_prompt + generation_budget must fit inside the served tmax
     * (the same tmax the page records). Overflow and over-tmax budgets fail closed. */
    if (has_gen_budget) {
        const int64_t served_tmax = (int64_t)rt->info.tmax;
        if (tripi_hybrid_budget_fits((int64_t)prep.n_prompt, gen_budget, served_tmax) != 0) {
            tripi_prompt_prepared_free(&prep);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            free(user_content);
            free(needle);
            tripi_json_free(j);
            (void)send_http_error_param(conn, 422, "Unprocessable Entity", "generation_budget",
                                        "n_prompt + generation_budget exceeds the served tmax");
            return;
        }
    }

    int cap_http = 400;
    const char *cap_param = "separator";
    const char *cap_msg = NULL;
    size_t   occ_end = 0u;
    uint32_t n_pos   = 0u;
    uint8_t  prefix_sha[TRIPI_SHA256_BYTES];
    memset(prefix_sha, 0, sizeof(prefix_sha));

    if (!prep.rendered_prompt || prep.rendered_len == 0u || !prep.prompt_ids || prep.n_prompt <= 0) {
        cap_msg = "rendered prompt is empty";
        cap_param = "messages";
    } else if (tripi_hybrid_locate_unique(prep.rendered_prompt, prep.rendered_len,
                                          needle, needle_len, &occ_end) != 0) {
        cap_msg = "packed_evidence + separator must occur exactly once in the rendered prompt";
    } else if (tripi_hybrid_separator_unique(prep.rendered_prompt, prep.rendered_len,
                                             sep, sep_len, occ_end) != 0) {
        cap_msg = "separator must occur exactly once in the rendered prompt and end at the prefix boundary";
    } else if (tripi_hybrid_locate_unique(prep.rendered_prompt, prep.rendered_len,
                                          user_content, user_len, NULL) != 0) {
        cap_msg = "packed_evidence + separator + question must occur exactly once in the rendered prompt";
        cap_param = "question";
    } else {
        ServerHybridDecodeCtx dctx;
        memset(&dctx, 0, sizeof(dctx));
        dctx.tok = rt->tok;
        tripi_sdec_init(&dctx.sdec, rt->tok, false);
        TriPiHybridTokenDecoder dec;
        dec.decode_one = server_hybrid_decode_one;
        dec.user       = &dctx;

        int32_t skip_bos = 0;
        int eff_add_bos = (preq.add_bos >= -1) ? preq.add_bos : pmctx.default_add_bos;
        bool use_bos = (eff_add_bos < 0) ? tripi_tok_add_bos_default(rt->tok) : (eff_add_bos != 0);
        int32_t bos_id = tripi_tok_bos_id(rt->tok);
        if (use_bos && bos_id >= 0 && prep.n_prompt >= 2 && prep.prompt_ids[0] == bos_id) {
            size_t bos_dec_len = 0u;
            char *bos_dec = tripi_tok_decode(rt->tok, &bos_id, 1, false, &bos_dec_len);
            bool rendered_has_bos =
                (bos_dec && bos_dec_len > 0u && prep.rendered_len >= bos_dec_len &&
                 memcmp(prep.rendered_prompt, bos_dec, bos_dec_len) == 0);
            free(bos_dec);
            if (!rendered_has_bos) {
                skip_bos = 1;
            }
        }

        uint32_t sub_n_pos = 0u;
        if (tripi_hybrid_split_prefix_rendered(prep.prompt_ids + skip_bos,
                                               prep.n_prompt - skip_bos,
                                               &dec, needle, needle_len,
                                               prep.rendered_prompt, prep.rendered_len,
                                               occ_end, &sub_n_pos, NULL) != 0 ||
            dctx.sdec.pending_len != 0) {
            cap_msg = "rendered prefix bytes do not match the decoded prefix tokens at a token boundary";
        } else {
            n_pos = sub_n_pos + (uint32_t)skip_bos;
            if (n_pos == 0u || (int32_t)n_pos >= prep.n_prompt) {
                cap_msg = "prefix boundary must leave at least one trailing token";
            } else {
                tripi_hybrid_prefix_token_sha256(prep.prompt_ids, n_pos, prefix_sha);
            }
        }
        free(dctx.buf);
    }

    if (cap_msg) {
        tripi_prompt_prepared_free(&prep);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        free(user_content);
        free(needle);
        tripi_json_free(j);
        (void)send_http_error_param(conn, cap_http, "Bad Request", cap_param, cap_msg);
        return;
    }

    ServerHybridCaptureCtx cctx;
    memset(&cctx, 0, sizeof(cctx));
    cctx.rt     = rt;
    cctx.family = family;
    cctx.rquant = rquant;
    cctx.ids    = prep.prompt_ids;
    cctx.n_pos  = (int32_t)n_pos;
    memcpy(cctx.prefix_sha, prefix_sha, sizeof(prefix_sha));
    /* Record the LOADED adapter fingerprint; all-zero only when no adapter is loaded. */
    if (!tripi_hybrid_fp_from_hex(srv->model_fingerprint, cctx.model_fp) ||
        !tripi_hybrid_fp_from_hex(srv->tokenizer_fingerprint, cctx.tok_fp) ||
        (rt->adapter_digest[0] && !tripi_hybrid_fp_from_hex(rt->adapter_digest, cctx.adapter_fp))) {
        tripi_prompt_prepared_free(&prep);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        free(user_content);
        free(needle);
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "fingerprint",
                                    "configured fingerprints must be 64-hex SHA-256 values");
        return;
    }

    int crc = tripi_scheduler_run_exclusive(rt->sched, server_hybrid_capture_cb, &cctx);

    tripi_prompt_prepared_free(&prep);
    free(user_content);
    free(needle);
    tripi_json_free(j);

    if (crc != 0 || !cctx.buf || cctx.len == 0u) {
        free(cctx.buf);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        (void)send_http_error(conn, 500, "Internal Server Error",
                              cctx.err[0] ? cctx.err : "hybrid-state capture failed");
        return;
    }

    char body_sha_hex[TRIPI_SHA256_HEX];
    char prefix_hex[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(cctx.buf, cctx.len, body_sha_hex);
    tripi_sha256_hex(prefix_sha, prefix_hex);

    char hdrs[640];
    snprintf(hdrs, sizeof(hdrs),
             "X-TriPi-Hybrid-Family: %s\r\n"
             "X-TriPi-Hybrid-Model: %s\r\n"
             "X-TriPi-Hybrid-Sha256: %s\r\n"
             "X-TriPi-Hybrid-N-Pos: %u\r\n"
             "X-TriPi-Hybrid-Prefix-Sha256: %s\r\n"
             "X-TriPi-Hybrid-Recurrent-Quant: %s\r\n",
             tripi_hybrid_family_name(family), rt->model_id, body_sha_hex,
             (unsigned)n_pos, prefix_hex, server_hybrid_rquant_name(rquant));

    (void)tripi_http_conn_send_text_ex(conn, 200, "OK", "application/octet-stream",
                                       hdrs, (const char *)cctx.buf, cctx.len);
    free(cctx.buf);
    (void)tripi_server_models_release_lease(srv->models, &mlease);
}

static void handle_hybrid_state_delete(ServerState *srv, TriPiHttpConn *conn, const TriPiHttpReq *req,
                                       TriPiHybridFamily family, const char *prefix) {
    char err[256] = {0};
    char tenant[TRIPI_HYBRID_TENANT_MAX_LEN + 1u];
    char handle[TRIPI_HYBRID_HANDLE_MAX_LEN + 1u];

    if (!srv->hybrid_cache) {
        (void)send_http_error(conn, 503, "Service Unavailable", "hybrid-state page cache is not initialized");
        return;
    }
    if (!req || !prefix) {
        (void)send_http_error_param(conn, 400, "Bad Request", "page_handle",
                                    "delete target must be a valid page handle in the path");
        return;
    }
    int t_http = 400;
    if (!server_hybrid_resolve_tenant(srv, conn, req, tenant, sizeof(tenant), &t_http, err, sizeof(err))) {
        (void)send_http_error(conn, t_http, server_http_status_text(t_http),
                              err[0] ? err : "invalid tenant");
        return;
    }
    size_t plen = strlen(prefix);
    if (strncmp(req->path, prefix, plen) != 0 || req->path[plen] == '\0' ||
        !tripi_hybrid_handle_valid(req->path + plen)) {
        (void)send_http_error_param(conn, 400, "Bad Request", "page_handle",
                                    "delete target must be a valid page handle in the path");
        return;
    }
    bool force_revoke = false;
    if (!server_hybrid_parse_bool_hdr(req->has_hybrid_revoke_hdr, req->hybrid_revoke_hdr_dup,
                                      req->hybrid_revoke_hdr_truncated, req->hybrid_revoke_hdr,
                                      "X-TriPi-Hybrid-Revoke", &force_revoke, err, sizeof(err))) {
        (void)send_http_error_param(conn, 400, "Bad Request", "X-TriPi-Hybrid-Revoke",
                                    err[0] ? err : "invalid X-TriPi-Hybrid-Revoke header");
        return;
    }
    snprintf(handle, sizeof(handle), "%s", req->path + plen);

    TriPiHybridDeleteResult dres;
    memset(&dres, 0, sizeof(dres));
    TriPiHybridStatus st = tripi_hybrid_cache_release_or_delete_family(
        srv->hybrid_cache, tenant, handle, family, force_revoke, &dres);
    if (st == TRIPI_HYBRID_ERR_CROSS_FAMILY) {
        char msg[192];
        snprintf(msg, sizeof(msg),
                 "page handle belongs to another hybrid-state family (route expects %s)",
                 tripi_hybrid_family_name(family));
        (void)send_http_error(conn, 409, "Conflict", msg);
        return;
    }
    if (st != TRIPI_HYBRID_OK && st != TRIPI_HYBRID_ERR_NOT_FOUND) {
        int http_st = tripi_hybrid_status_http(st);
        (void)send_http_error(conn, http_st, server_http_status_text(http_st),
                              tripi_hybrid_status_str(st));
        return;
    }
    bool deleted = (st == TRIPI_HYBRID_OK && dres.deleted);

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    tripi_jb_printf(&jb, "{\"deleted\":%s,\"page_handle\":", deleted ? "true" : "false");
    tripi_jb_cstr(&jb, handle);
    tripi_jb_printf(&jb,
                    ",\"remaining_leases\":%u,\"generation\":%llu,\"revocation_gen\":%llu,\"deferred_free\":%s}",
                    (unsigned)dres.remaining_leases,
                    (unsigned long long)dres.generation,
                    (unsigned long long)dres.revocation_gen,
                    dres.deferred_free ? "true" : "false");
    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void route_hybrid_cascade_capture(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_hybrid_state_capture((ServerState *)ctx, conn, req, TRIPI_HYBRID_FAMILY_CASCADE);
}
static void route_hybrid_cascade_load(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_hybrid_state_load((ServerState *)ctx, conn, req, TRIPI_HYBRID_FAMILY_CASCADE);
}
static void route_hybrid_cascade_delete(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_hybrid_state_delete((ServerState *)ctx, conn, req,
                               TRIPI_HYBRID_FAMILY_CASCADE, "/v1/hybridstate/cascade/pages/");
}
static void route_hybrid_qwen4_capture(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_hybrid_state_capture((ServerState *)ctx, conn, req, TRIPI_HYBRID_FAMILY_QWEN4);
}
static void route_hybrid_qwen4_load(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_hybrid_state_load((ServerState *)ctx, conn, req, TRIPI_HYBRID_FAMILY_QWEN4);
}
static void route_hybrid_qwen4_delete(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_hybrid_state_delete((ServerState *)ctx, conn, req,
                               TRIPI_HYBRID_FAMILY_QWEN4, "/v1/hybridstate/qwen4/pages/");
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

/* ============================================================================
 * P4 Standalone Endpoints: GET /props, GET /slots, POST /tokenize,
 *                          POST /detokenize, POST /infill
 * ============================================================================ */

static void route_props(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    (void)req;
    ServerState *srv = (ServerState *)ctx;
    TriPiServerHealthSummary hs;
    tripi_server_models_health_summary(srv->models, &hs);

    TriPiPropsSnapshot snap;
    tripi_fim_ctx_props_from_engine_info(
        &hs.primary_info, NULL, &srv->factory_cfg.legacy_gp,
        hs.has_primary ? hs.primary_model_id : "",
        hs.has_primary ? hs.primary_model_id : "",
        srv->factory_cfg.legacy_scfg.max_total_slots,
        hs.primary_has_mm,
        !hs.primary_is_image_gen,
        false, false, &snap);

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 1024u);
    if (tripi_fim_ctx_format_props(&snap, &jb) != 0) {
        tripi_jb_free(&jb);
        (void)send_http_error(conn, 500, "Internal Server Error", "failed to format /props");
        return;
    }
    /* 4.6: Append KV precision profile & unified batch backend telemetry to /props. */
    if (jb.buf && jb.len > 1u && jb.buf[jb.len - 1u] == '}') {
        jb.len--;
        jb.buf[jb.len] = '\0';
        tripi_server_p4_append_props_telemetry(&srv->p4, &hs, &jb);
        tripi_jb_putc(&jb, '}');
    }
    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void route_slots(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    (void)req;
    ServerState *srv = (ServerState *)ctx;
    ServerReqCtx *rctx = server_current_req_ctx(conn);
    const TriPiAuthPrincipal *princ = (rctx && rctx->has_principal) ? &rctx->principal : NULL;

    /* Non-forcing redacted operational slot snapshot (never leaks prompts/tenants/user data) */
    TriPiServerHealthSummary hs;
    tripi_server_models_health_summary(srv->models, &hs);

    TriPiSlotSnapshot slots[16];
    memset(slots, 0, sizeof(slots));
    size_t n_slots = 0u;
    int total_slots = srv->factory_cfg.legacy_scfg.max_total_slots;
    if (total_slots < 1) total_slots = 1;
    if (total_slots > 16) total_slots = 16;
    if (hs.has_primary) {
        int32_t eff_ctx = (hs.primary_info.effective_context_window > 0)
                        ? hs.primary_info.effective_context_window : hs.primary_info.tmax;
        TriPiSlotState st_val = tripi_lifecycle_is_draining(&srv->lifecycle)
                              ? TRIPI_SLOT_STATE_DRAINING : TRIPI_SLOT_STATE_IDLE;
        for (int i = 0; i < total_slots; i++) {
            slots[i].slot_id = i;
            slots[i].n_ctx   = eff_ctx;
            slots[i].state   = (hs.total_active_leases > (uint32_t)i)
                             ? TRIPI_SLOT_STATE_PROCESSING : st_val;
            snprintf(slots[i].model_id, sizeof(slots[i].model_id), "%.*s",
                     (int)(sizeof(slots[i].model_id) - 1u), hs.primary_model_id);
        }
        n_slots = (size_t)total_slots;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 1024u);
    int st = 200;
    char err[256] = {0};
    if (tripi_fim_ctx_handle_slots(tripi_auth_mode(&srv->auth), princ,
                                   slots, n_slots, &jb, &st, err, sizeof(err)) != 0) {
        tripi_jb_free(&jb);
        (void)send_http_error(conn, st >= 400 ? st : 403, server_http_status_text(st),
                              err[0] ? err : "slots access denied");
        return;
    }
    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void handle_tokenize_or_detokenize(ServerState *srv, TriPiHttpConn *conn,
                                          const TriPiHttpReq *req, bool is_detokenize) {
    const char *req_model = NULL;
    char model_buf[128];
    model_buf[0] = '\0';
    if (req->body && req->body_len > 0u) {
        TriPiJson *j = server_json_parse_strict(req->body, req->body_len);
        if (!j || j->type != TRIPI_JSON_OBJECT) {
            tripi_json_free(j);
            (void)send_http_error(conn, 400, "Bad Request", "invalid JSON request body");
            return;
        }
        const TriPiJson *jm = tripi_json_get(j, "model");
        const char *ms = NULL;
        size_t mlen = 0u;
        if (jm && jm->type != TRIPI_JSON_NULL && json_str_clean(jm, &ms, &mlen) &&
            mlen > 0u && mlen < sizeof(model_buf)) {
            memcpy(model_buf, ms, mlen + 1u);
            req_model = model_buf;
        }
        tripi_json_free(j);
    }

    TriPiModelLease mlease;
    memset(&mlease, 0, sizeof(mlease));
    int mhttp = 500;
    char merr[256] = {0};
    if (tripi_server_models_resolve_and_acquire(
            srv->models, req_model, TRIPI_SRV_OP_COMPLETION, false,
            &mlease, &mhttp, merr, sizeof(merr)) != TRIPI_SRV_MODELS_OK) {
        (void)send_http_error_ex(conn, mhttp, NULL, (mhttp == 503) ? 1 : 0, "model",
                                 merr[0] ? merr : "model unavailable");
        return;
    }
    TriPiModelRuntime *rt = tripi_server_models_lease_runtime(&mlease);
    if (!rt || !rt->tok) {
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        (void)send_http_error(conn, 503, "Service Unavailable", "model tokenizer unavailable");
        return;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512u);
    int st = 200;
    char err[256] = {0};
    int rc = is_detokenize
           ? tripi_fim_ctx_handle_detokenize(rt->tok, req->body, req->body_len, &jb, &st, err, sizeof(err))
           : tripi_fim_ctx_handle_tokenize(rt->tok, req->body, req->body_len, &jb, &st, err, sizeof(err));
    (void)tripi_server_models_release_lease(srv->models, &mlease);

    if (rc != 0) {
        tripi_jb_free(&jb);
        (void)send_http_error(conn, st >= 400 ? st : 400, server_http_status_text(st),
                              err[0] ? err : (is_detokenize ? "detokenize failed" : "tokenize failed"));
        return;
    }
    (void)send_http_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void route_tokenize(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_tokenize_or_detokenize((ServerState *)ctx, conn, req, false);
}

static void route_detokenize(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_tokenize_or_detokenize((ServerState *)ctx, conn, req, true);
}

static void route_infill(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    ServerState *srv = (ServerState *)ctx;
    ServerReqCtx *rctx = server_current_req_ctx(conn);
    TriPiMetricsGuard *mguard = rctx ? &rctx->mguard : NULL;
    if (mguard) tripi_metrics_guard_set_adapter(mguard, TRIPI_METRICS_API_OPENAI, "/infill");

    TriPiJson *j = server_json_parse_strict(req->body, req->body_len);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        (void)send_http_error(conn, 400, "Bad Request", "invalid JSON request body");
        return;
    }

    /* Validate stream explicitly: /infill is currently non-streaming only */
    const TriPiJson *jstream = tripi_json_get(j, "stream");
    if (jstream && jstream->type != TRIPI_JSON_NULL) {
        if (jstream->type != TRIPI_JSON_BOOL) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "stream",
                                        "stream must be a boolean");
            return;
        }
        if (jstream->v.b) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "stream",
                                        "streaming is not supported on /infill; omit stream or set stream=false");
            return;
        }
    }

    /* Strictly validate optional generation & sampler parameters BEFORE model/quota acquisition */
    bool has_n_predict = false;
    int32_t req_max_new = 0;
    const TriPiJson *jnp = tripi_json_get(j, "n_predict");
    if (jnp && jnp->type != TRIPI_JSON_NULL) {
        if (jnp->type != TRIPI_JSON_NUMBER || !isfinite(jnp->v.num) ||
            floor(jnp->v.num) != jnp->v.num || jnp->v.num < 1.0 || jnp->v.num > 1048576.0) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "n_predict",
                                        "n_predict must be an integer in [1, 1048576]");
            return;
        }
        has_n_predict = true;
        req_max_new   = (int32_t)jnp->v.num;
    }
    const TriPiJson *jmt = tripi_json_get(j, "max_tokens");
    if (jmt && jmt->type != TRIPI_JSON_NULL) {
        if (jmt->type != TRIPI_JSON_NUMBER || !isfinite(jmt->v.num) ||
            floor(jmt->v.num) != jmt->v.num || jmt->v.num < 1.0 || jmt->v.num > 1048576.0) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "max_tokens",
                                        "max_tokens must be an integer in [1, 1048576]");
            return;
        }
        if (!has_n_predict) {
            has_n_predict = true;
            req_max_new   = (int32_t)jmt->v.num;
        }
    }

    bool has_temp = false;
    float req_temp = 0.0f;
    const TriPiJson *jtemp = tripi_json_get(j, "temperature");
    if (jtemp && jtemp->type != TRIPI_JSON_NULL) {
        if (jtemp->type != TRIPI_JSON_NUMBER || !isfinite(jtemp->v.num) || jtemp->v.num < 0.0 ||
            !isfinite((float)jtemp->v.num)) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "temperature",
                                        "temperature must be a finite number >= 0");
            return;
        }
        has_temp = true;
        req_temp = (float)jtemp->v.num;
    }

    bool has_topk = false;
    int req_topk = 0;
    const TriPiJson *jtk = tripi_json_get(j, "top_k");
    if (jtk && jtk->type != TRIPI_JSON_NULL) {
        if (jtk->type != TRIPI_JSON_NUMBER || !isfinite(jtk->v.num) ||
            floor(jtk->v.num) != jtk->v.num || jtk->v.num < 0.0 || jtk->v.num > (double)INT32_MAX) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "top_k",
                                        "top_k must be a non-negative integer");
            return;
        }
        has_topk = true;
        req_topk = (int)jtk->v.num;
    }

    bool has_topp = false;
    float req_topp = 1.0f;
    const TriPiJson *jtp = tripi_json_get(j, "top_p");
    if (jtp && jtp->type != TRIPI_JSON_NULL) {
        if (jtp->type != TRIPI_JSON_NUMBER || !isfinite(jtp->v.num) ||
            jtp->v.num <= 0.0 || jtp->v.num > 1.0) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "top_p",
                                        "top_p must be a finite number in (0.0, 1.0]");
            return;
        }
        has_topp = true;
        req_topp = (float)jtp->v.num;
    }

    bool has_rp = false;
    float req_rp = 1.0f;
    const TriPiJson *jrp = tripi_json_get(j, "repeat_penalty");
    if (jrp && jrp->type != TRIPI_JSON_NULL) {
        if (jrp->type != TRIPI_JSON_NUMBER || !isfinite(jrp->v.num) || jrp->v.num < 0.0 ||
            !isfinite((float)jrp->v.num)) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "repeat_penalty",
                                        "repeat_penalty must be a finite number >= 0");
            return;
        }
        has_rp = true;
        req_rp = (float)jrp->v.num;
    }

    bool has_seed = false;
    uint64_t req_seed = 0ULL;
    const TriPiJson *jseed = tripi_json_get(j, "seed");
    if (jseed && jseed->type != TRIPI_JSON_NULL) {
        if (jseed->type != TRIPI_JSON_NUMBER || !isfinite(jseed->v.num) ||
            floor(jseed->v.num) != jseed->v.num || jseed->v.num < 0.0 ||
            jseed->v.num > 9007199254740992.0) {
            tripi_json_free(j);
            (void)send_http_error_param(conn, 400, "Bad Request", "seed",
                                        "seed must be a non-negative integer");
            return;
        }
        has_seed = true;
        req_seed = (uint64_t)jseed->v.num;
    }

    TriPiFimRequest fim_req;
    tripi_fim_request_init(&fim_req);
    int st = 400;
    char err[256] = {0};
    if (tripi_fim_from_infill_json(j, &fim_req, &st, err, sizeof(err)) != 0) {
        tripi_fim_request_free(&fim_req);
        tripi_json_free(j);
        (void)send_http_error(conn, st >= 400 ? st : 400, server_http_status_text(st),
                              err[0] ? err : "invalid /infill request");
        return;
    }

    const char *req_model = NULL;
    size_t req_model_len = 0u;
    const TriPiJson *jm = tripi_json_get(j, "model");
    if (jm && jm->type != TRIPI_JSON_NULL && !json_str_clean(jm, &req_model, &req_model_len)) {
        tripi_fim_request_free(&fim_req);
        tripi_json_free(j);
        (void)send_http_error_param(conn, 400, "Bad Request", "model", "invalid model string");
        return;
    }

    char eff_tenant[64];
    int ten_status = 400;
    char ten_err[192] = {0};
    if (server_resolve_tenant_http(srv, conn, req, "", 0u, eff_tenant, sizeof(eff_tenant),
                                   &ten_status, ten_err, sizeof(ten_err)) != 0) {
        tripi_fim_request_free(&fim_req);
        tripi_json_free(j);
        (void)send_http_error(conn, ten_status, server_http_status_text(ten_status),
                              ten_err[0] ? ten_err : "invalid tenant_id");
        return;
    }

    TriPiModelLease mlease;
    memset(&mlease, 0, sizeof(mlease));
    int mhttp = 500;
    if (tripi_server_models_resolve_and_acquire(
            srv->models, (req_model && req_model[0]) ? req_model : NULL,
            TRIPI_SRV_OP_COMPLETION, false, &mlease, &mhttp, err, sizeof(err)) != TRIPI_SRV_MODELS_OK) {
        tripi_fim_request_free(&fim_req);
        tripi_json_free(j);
        (void)send_http_error_ex(conn, mhttp, NULL, (mhttp == 503) ? 1 : 0, "model",
                                 err[0] ? err : "model unavailable");
        return;
    }
    TriPiModelRuntime *rt = tripi_server_models_lease_runtime(&mlease);
    if (!rt || !rt->eng || !rt->sched || !rt->tok) {
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_fim_request_free(&fim_req);
        tripi_json_free(j);
        (void)send_http_error(conn, 503, "Service Unavailable", "model runtime not ready");
        return;
    }
    if (mguard) tripi_metrics_guard_set_model(mguard, rt->model_id);

    TriPiFimPolicy fpol;
    if (tripi_fim_resolve_policy(rt->tok, rt->info.arch, tripi_engine_gguf(rt->eng),
                                 &fpol, &st, err, sizeof(err)) != 0) {
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_fim_request_free(&fim_req);
        tripi_json_free(j);
        (void)send_http_error(conn, st >= 400 ? st : 400, server_http_status_text(st),
                              err[0] ? err : "model does not support FIM");
        return;
    }
    fim_req.max_prompt_toks = (rt->info.tmax > 1) ? (rt->info.tmax - 1) : 0;
    TriPiFimPrepared fim_prep;
    memset(&fim_prep, 0, sizeof(fim_prep));
    if (tripi_fim_build(rt->tok, &fpol, &fim_req, &fim_prep, &st, err, sizeof(err)) != 0) {
        tripi_fim_prepared_free(&fim_prep);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        tripi_fim_request_free(&fim_req);
        tripi_json_free(j);
        (void)send_http_error(conn, st >= 400 ? st : 400, server_http_status_text(st),
                              err[0] ? err : "failed to build FIM prompt");
        return;
    }

    TriPiGenParams gp = rt->default_gp;
    if (has_n_predict) {
        int32_t cap = (rt->info.tmax > 0) ? rt->info.tmax : 4096;
        gp.max_new = (req_max_new > cap) ? cap : req_max_new;
    }
    if (rt->info.tmax > 0 && fim_prep.n_prompt + gp.max_new > rt->info.tmax) {
        int32_t avail = rt->info.tmax - fim_prep.n_prompt;
        if (avail < 1) avail = 1;
        gp.max_new = avail;
    }
    if (has_temp) gp.temperature    = req_temp;
    if (has_topk) gp.top_k          = req_topk;
    if (has_topp) gp.top_p          = req_topp;
    if (has_rp)   gp.repeat_penalty = req_rp;
    if (has_seed) gp.seed           = req_seed;

    TriPiReqOptions req_opts;
    tripi_req_opts_init_default(&req_opts);
    for (size_t si = 0u; si < fim_prep.n_stops; si++) {
        if (fim_prep.stop_ptrs[si] && fim_prep.stop_ptrs[si][0]) {
            (void)tripi_req_opts_add_stop(&req_opts, fim_prep.stop_ptrs[si]);
        }
    }
    if (rt->model_namespace[0]) (void)tripi_req_opts_set_model_namespace(&req_opts, rt->model_namespace);
    if (rt->adapter_digest[0])  (void)tripi_req_opts_add_adapter(&req_opts, rt->adapter_digest, srv->lora_plain_scale);

    if (rctx && rctx->has_principal) {
        TriPiAuthQuotaResult qres;
        uint64_t reserve = (uint64_t)fim_prep.n_prompt + (uint64_t)(gp.max_new > 0 ? gp.max_new : 0);
        if (tripi_auth_quota_acquire_for_route(&srv->auth, TRIPI_AUTH_ROUTE_INFERENCE,
                                               &rctx->principal, reserve,
                                               &rctx->quota_lease, &qres) != TRIPI_AUTH_QUOTA_OK) {
            tripi_req_opts_destroy(&req_opts);
            tripi_fim_prepared_free(&fim_prep);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            tripi_fim_request_free(&fim_req);
            tripi_json_free(j);
            send_quota_denied_openai(conn, &qres);
            return;
        }
    }

    TriPiSchedSubmit sub;
    memset(&sub, 0, sizeof(sub));
    sub.prompt_ids = fim_prep.prompt_ids;
    sub.n_prompt   = fim_prep.n_prompt;
    sub.gp         = gp;
    sub.opts       = &req_opts;
    sub.tenant_id  = eff_tenant;

    uint64_t t_enq_ns = tripi_metrics_now_mono_ns();
    TriPiSchedSubmitStatus sub_st = TRIPI_SCHED_OK;
    TriPiSchedReq *sreq = tripi_scheduler_submit_ex(rt->sched, &sub, &sub_st);
    tripi_req_opts_destroy(&req_opts);
    tripi_fim_prepared_free(&fim_prep);
    tripi_fim_request_free(&fim_req);
    tripi_json_free(j);

    if (!sreq) {
        int retry_after = 0;
        TriPiMetricsQueueRejectReason qrej = TRIPI_METRICS_QREJECT_SHUTDOWN;
        bool is_to = false;
        const char *st_txt = NULL, *emsg = NULL;
        int http_code = tripi_server_models_sched_submit_http_error(
            sub_st, &retry_after, &qrej, &is_to, &st_txt, &emsg);
        if (rctx && tripi_auth_quota_lease_is_active(&rctx->quota_lease)) {
            (void)tripi_auth_quota_reconcile(&rctx->quota_lease, 0u, 0u);
            (void)tripi_auth_quota_release(&rctx->quota_lease);
        }
        if (is_to) tripi_metrics_inc_queue_timeout(srv->metrics);
        else       tripi_metrics_inc_queue_rejection(srv->metrics, qrej);
        tripi_server_models_note_runtime_stats(srv->models, mlease.entry_index, rt, srv->metrics);
        if (mguard) {
            TriPiMetricsInferResult ir = {
                .outcome = is_to ? TRIPI_METRICS_INFER_TIMEOUT : TRIPI_METRICS_INFER_REJECTED
            };
            (void)tripi_metrics_guard_on_infer_complete(mguard, &ir);
        }
        pthread_mutex_lock(&srv->stat_mu);
        srv->req_err++;
        pthread_mutex_unlock(&srv->stat_mu);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        (void)send_http_error_ex(conn, http_code, st_txt, retry_after, NULL,
                                 emsg ? emsg : "scheduler unavailable for /infill");
        return;
    }

    if (mguard) tripi_metrics_guard_on_enqueue_at_ns(mguard, t_enq_ns);

    uint64_t active_reg_id = tripi_server_models_register_active_req(srv->models, sreq);
    int32_t *gen_ids = NULL;
    int n_gen = 0;
    TriPiGenStats gst;
    memset(&gst, 0, sizeof(gst));
    int rc = tripi_sched_req_wait_done(sreq, &gen_ids, &n_gen, &gst);
    bool was_to      = tripi_sched_req_was_timed_out(sreq);
    bool was_canc    = tripi_sched_req_was_cancelled(sreq);
    int cached_toks  = tripi_sched_req_cached_tokens(sreq);
    tripi_server_models_unregister_active_req(srv->models, active_reg_id);
    tripi_sched_req_release(sreq);

    if (rctx && tripi_auth_quota_lease_is_active(&rctx->quota_lease)) {
        (void)tripi_auth_quota_reconcile(&rctx->quota_lease,
                                         gst.prompt_tokens > 0 ? (uint64_t)gst.prompt_tokens : 0u,
                                         gst.generated_tokens > 0 ? (uint64_t)gst.generated_tokens : 0u);
        (void)tripi_auth_quota_release(&rctx->quota_lease);
    }

    tripi_server_models_note_runtime_stats(srv->models, mlease.entry_index, rt, srv->metrics);
    server_record_infer_complete_sync(mguard, t_enq_ns, rc == 0, was_canc, was_to, cached_toks, &gst);

    if (rc != 0) {
        free(gen_ids);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        pthread_mutex_lock(&srv->stat_mu);
        srv->req_err++;
        pthread_mutex_unlock(&srv->stat_mu);
        if (was_to) {
            (void)send_http_error(conn, 408, "Request Timeout", "infill request timed out");
        } else if (was_canc) {
            (void)send_http_error(conn, 503, "Service Unavailable", "infill request cancelled");
        } else {
            (void)send_http_error(conn, 500, "Internal Server Error", "infill generation failed");
        }
        return;
    }

    size_t text_len = 0u;
    char *text = tripi_tok_decode(rt->tok, gen_ids, n_gen, true, &text_len);
    free(gen_ids);
    if (!text) { text = strdup(""); text_len = 0u; }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, text_len + 256u);
    const char *fr = gst.finish_reason[0] ? gst.finish_reason : "stop";
    (void)tripi_fim_format_infill_response(
        rt->model_id, text, text_len, gst.prompt_tokens, gst.generated_tokens,
        strcmp(fr, "stop") == 0, strcmp(fr, "length") == 0, NULL, &jb);
    free(text);
    (void)tripi_server_models_release_lease(srv->models, &mlease);

    pthread_mutex_lock(&srv->stat_mu);
    srv->req_ok++;
    if (gst.prompt_tokens > 0)    srv->prompt_toks_total += (uint64_t)gst.prompt_tokens;
    if (gst.generated_tokens > 0) srv->gen_toks_total    += (uint64_t)gst.generated_tokens;
    pthread_mutex_unlock(&srv->stat_mu);

    if (mguard && jb.buf) tripi_metrics_guard_on_wire_chunk(mguard, jb.len);
    (void)send_http_json(conn, 200, "OK", jb.buf ? jb.buf : "{}", jb.buf ? jb.len : 2u);
    tripi_jb_free(&jb);
}

/* ============================================================================
 * Shared P1 TriPiPromptExecOps Bridge + P5/P6 Responses + P7 Anthropic + P8 Gemini
 * ============================================================================ */

typedef struct {
    ServerState        *srv;
    TriPiModelLease     mlease;
    TriPiModelRuntime  *rt;
    TriPiLoraSelection  lora_sel;
    TriPiLoraLease      lora_lease;
    char                eff_tenant[64];
    bool                acquire_quota; /* true for Responses; false for Anthropic/Gemini (own H2 auth) */
} ServerProtocolLease;

typedef struct {
    ServerState        *srv;
    TriPiModelRuntime  *rt;
    size_t              entry_index;
    TriPiSchedReq      *sreq;
    uint64_t            active_reg_id;
    ServerReqCtx       *rctx;
    bool                owns_quota;
    bool                done_reconciled;
    uint64_t            t_enq_ns;
} ServerPromptExecHandle;

static int server_proto_acquire_model_lease(ServerState *srv,
                                            const char *requested_model,
                                            const char *tenant_opt,
                                            bool acquire_quota,
                                            TriPiPromptModelCtx *out_model,
                                            TriPiGenParams *out_default_gp,
                                            TriPiPromptPrefixCache **out_prefix_cache,
                                            ServerProtocolLease **out_pl,
                                            int *out_http_status,
                                            char *err, size_t err_cap) {
    if (out_pl) *out_pl = NULL;
    if (!srv || !srv->models || !out_model) {
        if (out_http_status) *out_http_status = 500;
        snprintf(err, err_cap, "server model manager not initialized");
        return -1;
    }

    ServerReqCtx *rctx = server_current_req_ctx(NULL);
    const TriPiAuthPrincipal *princ = (rctx && rctx->has_principal) ? &rctx->principal : NULL;

    char base_model_buf[128];
    const char *base_sel = server_lora_extract_base_model(srv, requested_model, base_model_buf);
    bool has_lora_req = (requested_model && strchr(requested_model, '+') != NULL &&
                         srv->lora_registry != NULL);

    ServerProtocolLease *pl = (ServerProtocolLease *)calloc(1u, sizeof(ServerProtocolLease));
    if (!pl) {
        if (out_http_status) *out_http_status = 500;
        snprintf(err, err_cap, "out of memory");
        return -1;
    }
    pl->srv           = srv;
    pl->acquire_quota = acquire_quota;
    snprintf(pl->eff_tenant, sizeof(pl->eff_tenant), "%s",
             (tenant_opt && tenant_opt[0]) ? tenant_opt
             : ((princ && princ->tenant_id[0]) ? princ->tenant_id : "default"));

    int mhttp = 500;
    if (tripi_server_models_resolve_and_acquire(
            srv->models, (base_sel && base_sel[0]) ? base_sel : NULL,
            TRIPI_SRV_OP_CHAT, false, &pl->mlease, &mhttp, err, err_cap) != TRIPI_SRV_MODELS_OK) {
        free(pl);
        if (out_http_status) *out_http_status = mhttp;
        return -1;
    }
    pl->rt = tripi_server_models_lease_runtime(&pl->mlease);
    if (!pl->rt || !pl->rt->eng || !pl->rt->sched || !pl->rt->tok) {
        (void)tripi_server_models_release_lease(srv->models, &pl->mlease);
        free(pl);
        if (out_http_status) *out_http_status = 503;
        snprintf(err, err_cap, "model runtime not ready");
        return -1;
    }

    if (has_lora_req && srv->lora_registry) {
        TriPiLoraBackendTarget ltarget;
        tripi_lora_backend_target_from_info(&pl->rt->info, pl->rt->model_id, false, &ltarget);
        int lhttp = 400;
        if (tripi_lora_registry_resolve(
                srv->lora_registry, tripi_auth_mode(&srv->auth), princ,
                requested_model, NULL, &ltarget,
                server_lora_known_model_cb, srv,
                &pl->lora_sel, &lhttp, err, err_cap) != TRIPI_LORA_REG_OK ||
            tripi_lora_registry_acquire(
                srv->lora_registry, &pl->lora_sel, &pl->lora_lease,
                &lhttp, err, err_cap) != TRIPI_LORA_REG_OK) {
            tripi_lora_registry_release(&pl->lora_lease);
            (void)tripi_server_models_release_lease(srv->models, &pl->mlease);
            free(pl);
            if (out_http_status) *out_http_status = (lhttp >= 400) ? lhttp : 400;
            return -1;
        }
    }

    server_fill_prompt_model_ctx(pl->rt, out_model);
    out_model->lease_ctx = pl;
    if (out_default_gp)   *out_default_gp   = pl->rt->default_gp;
    if (out_prefix_cache) *out_prefix_cache = &pl->rt->prefix_cache;
    if (rctx) tripi_metrics_guard_set_model(&rctx->mguard, pl->rt->model_id);
    if (out_pl) *out_pl = pl;
    return 0;
}

static void server_proto_release_model_lease(ServerProtocolLease *pl) {
    if (!pl) return;
    tripi_lora_registry_release(&pl->lora_lease);
    if (pl->srv && pl->srv->models && pl->mlease.active) {
        (void)tripi_server_models_release_lease(pl->srv->models, &pl->mlease);
    }
    free(pl);
}

static int server_pexec_submit(void *user, const TriPiPromptExecSubmitParams *params,
                               void **out_backend_handle, char *err, size_t err_cap) {
    ServerState *srv = (ServerState *)user;
    if (!srv || !params || !params->model || !params->prep || !params->gp || !out_backend_handle) {
        snprintf(err, err_cap, "invalid execution submit parameters");
        return -1;
    }
    *out_backend_handle = NULL;
    ServerProtocolLease *pl = (ServerProtocolLease *)params->model->lease_ctx;
    if (!pl || !pl->rt || !pl->rt->sched) {
        snprintf(err, err_cap, "missing active model lease for protocol execution");
        return -1;
    }

    TriPiReqOptions eff_opts;
    tripi_req_opts_init_default(&eff_opts);
    if (params->opts && tripi_req_opts_clone(params->opts, &eff_opts) != 0) {
        snprintf(err, err_cap, "out of memory cloning request options");
        return -1;
    }
    if (pl->lora_sel.n_items > 0u) {
        if (tripi_lora_selection_apply_req_opts(&pl->lora_sel, &eff_opts) != 0) {
            tripi_req_opts_destroy(&eff_opts);
            snprintf(err, err_cap, "out of memory applying LoRA options");
            return -1;
        }
    } else if (pl->rt->adapter_digest[0] && eff_opts.n_adapters == 0u) {
        float eff_lora_scale = params->prep->recall_injected ? srv->lora_memory_scale : srv->lora_plain_scale;
        (void)tripi_req_opts_add_adapter(&eff_opts, pl->rt->adapter_digest, eff_lora_scale);
    }

    ServerReqCtx *rctx = server_current_req_ctx(NULL);
    bool owns_quota = false;
    if (pl->acquire_quota && rctx && rctx->has_principal &&
        !tripi_auth_quota_lease_is_active(&rctx->quota_lease)) {
        TriPiAuthQuotaResult qres;
        uint64_t reserve = (uint64_t)(params->prep->n_prompt > 0 ? params->prep->n_prompt : 0) +
                           (uint64_t)(params->gp->max_new > 0 ? params->gp->max_new : 0);
        if (tripi_auth_quota_acquire_for_route(&srv->auth, TRIPI_AUTH_ROUTE_INFERENCE,
                                               &rctx->principal, reserve,
                                               &rctx->quota_lease, &qres) != TRIPI_AUTH_QUOTA_OK) {
            tripi_req_opts_destroy(&eff_opts);
            if (params->err_detail) {
                int qst = (qres.http_status >= 400 && qres.http_status <= 599) ? qres.http_status : 429;
                params->err_detail->http_status   = qst;
                params->err_detail->retry_after_s = (qres.retry_after_s > 0) ? qres.retry_after_s
                                                  : ((qst == 429) ? 1 : 0);
                snprintf(params->err_detail->type, sizeof(params->err_detail->type), "%s",
                         (qst == 429) ? "rate_limit_error" : "invalid_request_error");
                snprintf(params->err_detail->code, sizeof(params->err_detail->code), "%s",
                         (qst == 429) ? "rate_limit_exceeded" : "quota_denied");
            }
            snprintf(err, err_cap, "%s", qres.message[0] ? qres.message : "tenant quota exceeded");
            return -1;
        }
        owns_quota = true;
    }

    TriPiSchedSubmit sub;
    memset(&sub, 0, sizeof(sub));
    sub.prompt_ids           = params->prep->prompt_ids;
    sub.prompt_embeds        = params->prep->prompt_embeds;
    if (params->prep->has_mrope) {
        sub.prompt_mrope_pos    = params->prep->prompt_mrope_pos;
        sub.prompt_mrope_delta  = params->prep->prompt_mrope_delta;
        sub.prompt_mrope_sec[0] = params->prep->prompt_mrope_sec[0];
        sub.prompt_mrope_sec[1] = params->prep->prompt_mrope_sec[1];
        sub.prompt_mrope_sec[2] = params->prep->prompt_mrope_sec[2];
    }
    sub.n_prompt             = params->prep->n_prompt;
    sub.prefix_len           = params->prep->prefix_len;
    sub.save_turn_checkpoint = (!params->prep->has_media && params->prep->prefix_len >= 16);
    sub.stream               = params->stream;
    sub.gp                   = *params->gp;
    sub.opts                 = &eff_opts;
    sub.literal_hint_ids     = params->prep->literal_hint_ids;
    sub.literal_hint_len     = params->prep->literal_hint_len;
    sub.tenant_id            = pl->eff_tenant;
    tripi_prompt_fill_prefix_identity(params->prep, &sub.prefix_id);
    if (params->prep->has_media) {
        snprintf(sub.prefix_id.media_digest, sizeof(sub.prefix_id.media_digest), "%s",
                 params->prep->media_digest);
    }

    uint64_t t_enq_ns = tripi_metrics_now_mono_ns();
    if (rctx) tripi_metrics_guard_on_enqueue_at_ns(&rctx->mguard, t_enq_ns);

    TriPiSchedSubmitStatus sub_st = TRIPI_SCHED_OK;
    TriPiSchedReq *sreq = tripi_scheduler_submit_ex(pl->rt->sched, &sub, &sub_st);
    tripi_req_opts_destroy(&eff_opts);

    if (!sreq) {
        if (owns_quota && rctx && tripi_auth_quota_lease_is_active(&rctx->quota_lease)) {
            (void)tripi_auth_quota_reconcile(&rctx->quota_lease, 0u, 0u);
            (void)tripi_auth_quota_release(&rctx->quota_lease);
        }
        int retry_after = 0;
        TriPiMetricsQueueRejectReason qrej = TRIPI_METRICS_QREJECT_SHUTDOWN;
        bool is_to = false;
        const char *st_txt = NULL, *emsg = NULL;
        int sched_http = tripi_server_models_sched_submit_http_error(sub_st, &retry_after, &qrej,
                                                                     &is_to, &st_txt, &emsg);
        if (params->err_detail) {
            params->err_detail->http_status   = (sched_http >= 400 && sched_http <= 599) ? sched_http : 503;
            params->err_detail->retry_after_s = (retry_after > 0) ? retry_after : 0;
            snprintf(params->err_detail->type, sizeof(params->err_detail->type), "%s",
                     (sched_http == 429) ? "rate_limit_error" : "server_error");
            snprintf(params->err_detail->code, sizeof(params->err_detail->code), "%s",
                     (sched_http == 429) ? "rate_limit_exceeded" : "execution_submit_failed");
        }
        snprintf(err, err_cap, "%s", emsg ? emsg : "scheduler rejected request");
        return -1;
    }

    ServerPromptExecHandle *eh = (ServerPromptExecHandle *)calloc(1u, sizeof(ServerPromptExecHandle));
    if (!eh) {
        tripi_sched_req_cancel(sreq, "oom");
        (void)tripi_sched_req_wait_done(sreq, NULL, NULL, NULL);
        tripi_sched_req_release(sreq);
        if (owns_quota && rctx && tripi_auth_quota_lease_is_active(&rctx->quota_lease)) {
            (void)tripi_auth_quota_reconcile(&rctx->quota_lease, 0u, 0u);
            (void)tripi_auth_quota_release(&rctx->quota_lease);
        }
        snprintf(err, err_cap, "out of memory");
        return -1;
    }
    eh->srv           = srv;
    eh->rt            = pl->rt;
    eh->entry_index   = pl->mlease.entry_index;
    eh->sreq          = sreq;
    eh->active_reg_id = tripi_server_models_register_active_req(srv->models, sreq);
    eh->rctx          = rctx;
    eh->owns_quota    = owns_quota;
    eh->t_enq_ns      = t_enq_ns;
    *out_backend_handle = eh;
    return 0;
}

static int server_pexec_wake_fd(void *user, void *handle) {
    (void)user;
    ServerPromptExecHandle *eh = (ServerPromptExecHandle *)handle;
    return (eh && eh->sreq) ? tripi_sched_req_wake_fd(eh->sreq) : -1;
}

static int server_pexec_drain_raw(void *user, void *handle, TriPiSseChunkCb cb, void *cb_user) {
    (void)user;
    ServerPromptExecHandle *eh = (ServerPromptExecHandle *)handle;
    return (eh && eh->sreq) ? tripi_sched_req_drain_chunks(eh->sreq, cb, cb_user) : -1;
}

static bool server_pexec_is_done(void *user, void *handle) {
    (void)user;
    ServerPromptExecHandle *eh = (ServerPromptExecHandle *)handle;
    return !eh || !eh->sreq || tripi_sched_req_is_done(eh->sreq);
}

static bool server_pexec_was_cancelled(void *user, void *handle) {
    (void)user;
    ServerPromptExecHandle *eh = (ServerPromptExecHandle *)handle;
    return eh && eh->sreq && tripi_sched_req_was_cancelled(eh->sreq);
}

static void server_pexec_cancel(void *user, void *handle, const char *reason) {
    (void)user;
    ServerPromptExecHandle *eh = (ServerPromptExecHandle *)handle;
    if (eh && eh->sreq) tripi_sched_req_cancel(eh->sreq, reason);
}

static int server_pexec_wait_done(void *user, void *handle, TriPiPromptExecWaitOut *out) {
    (void)user;
    ServerPromptExecHandle *eh = (ServerPromptExecHandle *)handle;
    if (!eh || !eh->sreq || !out) return -1;
    memset(out, 0, sizeof(*out));

    int32_t *gids = NULL;
    int n_gids = 0;
    int rc = tripi_sched_req_wait_done(eh->sreq, &gids, &n_gids, &out->gen_stats);
    bool was_canc = tripi_sched_req_was_cancelled(eh->sreq);
    bool was_to   = tripi_sched_req_was_timed_out(eh->sreq);
    int  cached   = tripi_sched_req_cached_tokens(eh->sreq);

    out->prompt_tokens     = out->gen_stats.prompt_tokens;
    out->cached_tokens     = cached;
    out->completion_tokens = out->gen_stats.generated_tokens;
    out->prefix_hit        = tripi_sched_req_was_prefix_hit(eh->sreq);
    out->cancelled         = was_canc || rc == -ECANCELED;
    snprintf(out->finish_reason, sizeof(out->finish_reason), "%s",
             out->gen_stats.finish_reason[0] ? out->gen_stats.finish_reason
             : (out->cancelled ? "cancelled" : "stop"));

    if (rc == 0 && eh->rt && eh->rt->tok) {
        size_t tlen = 0u;
        char *txt = tripi_tok_decode(eh->rt->tok, gids, n_gids, true, &tlen);
        out->raw_text     = txt ? txt : strdup("");
        out->raw_text_len = txt ? tlen : 0u;
    }
    free(gids);

    if (!eh->done_reconciled) {
        eh->done_reconciled = true;
        if (eh->owns_quota && eh->rctx && tripi_auth_quota_lease_is_active(&eh->rctx->quota_lease)) {
            (void)tripi_auth_quota_reconcile(&eh->rctx->quota_lease,
                                             out->prompt_tokens > 0 ? (uint64_t)out->prompt_tokens : 0u,
                                             out->completion_tokens > 0 ? (uint64_t)out->completion_tokens : 0u);
            (void)tripi_auth_quota_release(&eh->rctx->quota_lease);
        }
        if (eh->srv && eh->rt) {
            tripi_server_models_note_runtime_stats(eh->srv->models, eh->entry_index, eh->rt, eh->srv->metrics);
        }
        server_record_infer_complete_sync(eh->rctx ? &eh->rctx->mguard : NULL,
                                          eh->t_enq_ns, rc == 0, out->cancelled, was_to,
                                          cached, &out->gen_stats);
        if (eh->srv) {
            pthread_mutex_lock(&eh->srv->stat_mu);
            if (rc == 0) {
                eh->srv->req_ok++;
                eh->srv->prompt_toks_total += (uint64_t)(out->prompt_tokens > 0 ? out->prompt_tokens : 0);
                eh->srv->gen_toks_total    += (uint64_t)(out->completion_tokens > 0 ? out->completion_tokens : 0);
                eh->srv->sum_pp_tps        += out->gen_stats.pp_tps;
                eh->srv->sum_dec_tps       += out->gen_stats.decode_tps;
                eh->srv->infer_runs++;
            } else {
                eh->srv->req_err++;
            }
            pthread_mutex_unlock(&eh->srv->stat_mu);
        }
    }
    return rc;
}

static void server_pexec_release(void *user, void *handle) {
    (void)user;
    ServerPromptExecHandle *eh = (ServerPromptExecHandle *)handle;
    if (!eh) return;
    if (eh->sreq && !tripi_sched_req_is_done(eh->sreq)) {
        tripi_sched_req_cancel(eh->sreq, "release");
        (void)tripi_sched_req_wait_done(eh->sreq, NULL, NULL, NULL);
    }
    if (!eh->done_reconciled && eh->owns_quota && eh->rctx &&
        tripi_auth_quota_lease_is_active(&eh->rctx->quota_lease)) {
        (void)tripi_auth_quota_reconcile(&eh->rctx->quota_lease, 0u, 0u);
        (void)tripi_auth_quota_release(&eh->rctx->quota_lease);
    }
    if (eh->active_reg_id && eh->srv && eh->srv->models) {
        tripi_server_models_unregister_active_req(eh->srv->models, eh->active_reg_id);
    }
    if (eh->sreq) tripi_sched_req_release(eh->sreq);
    free(eh);
}

static const TriPiPromptExecOps k_server_prompt_exec_ops = {
    .submit        = server_pexec_submit,
    .wake_fd       = server_pexec_wake_fd,
    .drain_raw     = server_pexec_drain_raw,
    .is_done       = server_pexec_is_done,
    .was_cancelled = server_pexec_was_cancelled,
    .cancel        = server_pexec_cancel,
    .wait_done     = server_pexec_wait_done,
    .release       = server_pexec_release,
};

/* ---- P5 + P6 Responses Backend Hooks ---- */

static int responses_be_resolve_model(void *user,
                                      const char *requested_model,
                                      const char *tenant_id,
                                      TriPiPromptModelCtx *out_model,
                                      char out_config_digest[TRIPI_SHA256_HEX],
                                      TriPiGenParams *out_default_gp,
                                      TriPiPromptPrefixCache **out_prefix_cache,
                                      void **out_lease,
                                      int *out_http_status,
                                      char *err, size_t err_cap) {
    ServerState *srv = (ServerState *)user;
    ServerProtocolLease *pl = NULL;
    if (server_proto_acquire_model_lease(srv, requested_model, tenant_id, true,
                                         out_model, out_default_gp, out_prefix_cache,
                                         &pl, out_http_status, err, err_cap) != 0) {
        return -1;
    }
    if (out_config_digest) {
        const char *extra = (pl->lora_sel.n_items > 0u)
                          ? pl->lora_sel.adapter_scale_digest
                          : (pl->rt->adapter_digest[0] ? pl->rt->adapter_digest : NULL);
        (void)tripi_responses_compute_config_digest(out_model, extra, out_config_digest);
    }
    if (out_lease) *out_lease = pl;
    return 0;
}

static void responses_be_release_model(void *user, void *lease) {
    (void)user;
    server_proto_release_model_lease((ServerProtocolLease *)lease);
}

static int responses_be_resolve_tenant(void *user,
                                       TriPiHttpConn *conn,
                                       const TriPiHttpReq *req,
                                       char out_tenant[TRIPI_RESP_STORE_TENANT_MAX_LEN + 1u],
                                       int *out_http_status,
                                       char *err, size_t err_cap) {
    ServerState *srv = (ServerState *)user;
    return server_resolve_tenant_http(srv, conn, req, "", 0u,
                                      out_tenant, TRIPI_RESP_STORE_TENANT_MAX_LEN + 1u,
                                      out_http_status, err, err_cap);
}

/* ---- P7 Anthropic Messages Backend Hooks ---- */

static int anthropic_be_resolve_model(void *user,
                                      const char *requested_model,
                                      TriPiPromptModelCtx *out_model,
                                      TriPiGenParams *out_default_gp,
                                      TriPiAnthropicError *out_err) {
    ServerState *srv = (ServerState *)user;
    int st = 404;
    char err[256] = {0};
    ServerProtocolLease *pl = NULL;
    if (server_proto_acquire_model_lease(srv, requested_model, NULL, false,
                                         out_model, out_default_gp, NULL,
                                         &pl, &st, err, sizeof(err)) != 0) {
        tripi_anthropic_set_error(out_err, st, tripi_anthropic_error_type_for_status(st),
                                  "%s", err[0] ? err : "model unavailable");
        return -1;
    }
    return 0;
}

static void anthropic_be_release_model(void *user, TriPiPromptModelCtx *model) {
    (void)user;
    if (model && model->lease_ctx) {
        server_proto_release_model_lease((ServerProtocolLease *)model->lease_ctx);
        model->lease_ctx = NULL;
    }
}

static int anthropic_be_header_hook(const TriPiHttpReq *req,
                                    TriPiAnthropicHeaders *out_hdrs,
                                    void *user) {
    (void)user;
    TriPiAnthropicError err;
    memset(&err, 0, sizeof(err));
    return tripi_anthropic_headers_from_http_req(req, NULL, NULL, out_hdrs, &err);
}

static int gemini_be_header_hook(const TriPiHttpReq *req,
                                 TriPiGeminiHeaders *out_hdrs,
                                 void *user) {
    (void)user;
    TriPiGeminiError err;
    memset(&err, 0, sizeof(err));
    return tripi_gemini_headers_from_http_req(req, NULL, out_hdrs, &err);
}

static uint64_t server_proto_next_req_seq(void *user) {
    ServerState *srv = (ServerState *)user;
    if (!srv) return 1u;
    pthread_mutex_lock(&srv->stat_mu);
    uint64_t s = ++srv->req_seq;
    pthread_mutex_unlock(&srv->stat_mu);
    return s;
}

/* ---- P8 Gemini v1beta Backend Hooks ---- */

static int gemini_be_resolve_model(void *user,
                                   const char *requested_model,
                                   TriPiPromptModelCtx *out_model,
                                   TriPiGenParams *out_default_gp,
                                   TriPiGeminiError *out_err) {
    ServerState *srv = (ServerState *)user;
    int st = 404;
    char err[256] = {0};
    ServerProtocolLease *pl = NULL;
    if (server_proto_acquire_model_lease(srv, requested_model, NULL, false,
                                         out_model, out_default_gp, NULL,
                                         &pl, &st, err, sizeof(err)) != 0) {
        tripi_gemini_set_error(out_err, st, tripi_gemini_status_for_http(st),
                               "%s", err[0] ? err : "model unavailable");
        return -1;
    }
    return 0;
}

static void gemini_be_release_model(void *user, TriPiPromptModelCtx *model) {
    (void)user;
    if (model && model->lease_ctx) {
        server_proto_release_model_lease((ServerProtocolLease *)model->lease_ctx);
        model->lease_ctx = NULL;
    }
}

/* ============================================================================
 * H6 Opt-In Native TLS Accept & Direct Single-Thread TriPiTransportOps Loop
 * (Invoked ONLY when --tls-cert + --tls-key are configured; zero socketpair,
 *  1 thread / 1 FD per connection; plaintext default uses tripi_lifecycle_serve_loop!)
 * ============================================================================ */

typedef struct {
    TriPiServerLifecycle *lc;
    TriPiConnHandle       handle;
} ServerTlsActivityCtx;

static void server_tls_conn_activity_cb(TriPiHttpConn *conn, bool active, void *ctx) {
    (void)conn;
    ServerTlsActivityCtx *a = (ServerTlsActivityCtx *)ctx;
    if (a && a->lc) {
        (void)tripi_lifecycle_conn_set_active(a->lc, a->handle, active);
    }
}

static bool server_tls_conn_is_draining_cb(void *ctx) {
    const TriPiServerLifecycle *lc = (const TriPiServerLifecycle *)ctx;
    return lc ? (tripi_lifecycle_is_draining(lc) || tripi_lifecycle_is_stopping(lc)) : false;
}

typedef struct {
    ServerState             *srv;
    int                      cfd;
    TriPiConnHandle          handle;
    TriPiHttpPoolHandle      pool_handle;
    TriPiLifecycleServeOpts  opts;
} ServerTlsWorkerArgs;

static void *server_tls_worker_thread(void *arg) {
    ServerTlsWorkerArgs *w = (ServerTlsWorkerArgs *)arg;
    ServerState *srv = w->srv;
    int cfd = w->cfd;
    TriPiConnHandle handle = w->handle;
    TriPiHttpPoolHandle pool_handle = w->pool_handle;
    TriPiLifecycleServeOpts opts = w->opts;
    free(w);

    if (opts.worker_pin_fn) opts.worker_pin_fn();

    /* Keep connection marked idle (active_req == false) during TLS handshake so
     * stalled pre-handshake sockets never block graceful shutdown drain. */
    TriPiTlsConn *tconn = NULL;
    char terr[256] = {0};
    if (tripi_tls_accept(srv->tls_ctx, cfd, /*owns_fd=*/false, 0u,
                         &srv->lifecycle.forced_cancel_flag,
                         tripi_lifecycle_cancel_wake_fd(&srv->lifecycle),
                         &tconn, terr, sizeof(terr)) != TRIPI_TLS_OK || !tconn) {
        if (opts.conn_pool && pool_handle.slot >= 0) {
            tripi_http_conn_pool_unregister(opts.conn_pool, pool_handle);
        }
        tripi_lifecycle_conn_close_and_unregister(&srv->lifecycle, handle);
        return NULL;
    }

    TriPiTransport tp;
    memset(&tp, 0, sizeof(tp));
    if (tripi_transport_init_tls(&tp, tconn, /*owns_conn=*/true) != 0) {
        tripi_tls_conn_destroy(tconn);
        if (opts.conn_pool && pool_handle.slot >= 0) {
            tripi_http_conn_pool_unregister(opts.conn_pool, pool_handle);
        }
        tripi_lifecycle_conn_close_and_unregister(&srv->lifecycle, handle);
        return NULL;
    }

    TriPiHttpConn conn;
    if (tripi_http_conn_init(&conn, &srv->router.tp, &srv->router.limits, cfd) == 0) {
        if (tripi_http_conn_set_transport(&conn, &tp, /*owns_tp=*/true) != 0) {
            (void)tripi_transport_shutdown(&tp, 500);
            tripi_transport_destroy(&tp);
            tripi_http_conn_destroy(&conn);
        } else {
            ServerTlsActivityCtx act = { &srv->lifecycle, handle };
            tripi_http_conn_set_idle_stop_fd(&conn, tripi_lifecycle_idle_wake_fd(&srv->lifecycle));
            tripi_http_conn_set_activity_hook(&conn, server_tls_conn_activity_cb, &act);
            tripi_http_conn_set_draining_check(&conn, server_tls_conn_is_draining_cb, &srv->lifecycle);
            if (srv->router.server_cfg_set) {
                tripi_http_conn_set_server_config(&conn, &srv->router.server_cfg);
            }
            if (opts.allow_keep_alive) {
                tripi_http_conn_set_allow_keep_alive(&conn, true);
                if (opts.max_keep_alive_requests > 0) {
                    conn.max_requests_per_conn = (uint32_t)opts.max_keep_alive_requests;
                }
            }
            if (opts.conn_pool && pool_handle.slot >= 0) {
                tripi_http_conn_attach_pool(&conn, opts.conn_pool, pool_handle);
            }
            (void)tripi_http_conn_serve(&srv->router, &conn);
            tripi_http_conn_destroy(&conn);
        }
    } else {
        (void)tripi_transport_shutdown(&tp, 500);
        tripi_transport_destroy(&tp);
    }

    /* Unregister from connection pool BEFORE closing fd so evict_idle can never race close(). */
    if (opts.conn_pool && pool_handle.slot >= 0) {
        tripi_http_conn_pool_unregister(opts.conn_pool, pool_handle);
    }
    tripi_lifecycle_conn_close_and_unregister(&srv->lifecycle, handle);
    return NULL;
}

static void server_tls_serve_loop(ServerState *srv, int listen_fd,
                                  const TriPiLifecycleServeOpts *opts_in) {
    if (!srv || !srv->tls_ctx || listen_fd < 0) return;
    TriPiLifecycleServeOpts opts;
    memset(&opts, 0, sizeof(opts));
    if (opts_in) opts = *opts_in;
    int poll_ms = (opts.poll_interval_ms > 0) ? opts.poll_interval_ms : 200;
    int sig_fd  = tripi_lifecycle_signal_wake_fd(&srv->lifecycle);

    while (!tripi_lifecycle_shutdown_signaled(&srv->lifecycle) &&
           !tripi_lifecycle_is_stopping(&srv->lifecycle)) {
        (void)tripi_lifecycle_reap_workers(&srv->lifecycle);

        struct pollfd pfds[2];
        int nfds = 0;
        pfds[nfds].fd      = listen_fd;
        pfds[nfds].events  = POLLIN;
        pfds[nfds].revents = 0;
        nfds++;
        if (sig_fd >= 0) {
            pfds[nfds].fd      = sig_fd;
            pfds[nfds].events  = POLLIN;
            pfds[nfds].revents = 0;
            nfds++;
        }

        int pr = poll(pfds, (nfds_t)nfds, poll_ms);
        if (pr <= 0) continue;
        if (nfds > 1 && (pfds[1].revents & POLLIN)) {
            tripi_lifecycle_drain_signal_pipe(&srv->lifecycle);
            break;
        }
        if (!(pfds[0].revents & POLLIN)) continue;

        int cfd = accept(listen_fd, NULL, NULL);
        if (cfd < 0) continue;
        int one = 1;
        (void)setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

        TriPiHttpPoolHandle phandle = { -1, 0u };
        if (opts.conn_pool) {
            if (tripi_http_conn_pool_at_high_water(opts.conn_pool)) {
                (void)tripi_http_conn_evict_idle(opts.conn_pool, 0u);
            }
            if (tripi_http_conn_pool_register(opts.conn_pool, cfd, &phandle) != 0) {
                (void)tripi_http_conn_evict_idle(opts.conn_pool, 1u);
                if (tripi_http_conn_pool_register(opts.conn_pool, cfd, &phandle) != 0) {
                    close(cfd);
                    continue;
                }
            }
        }

        TriPiConnHandle handle;
        if (tripi_lifecycle_conn_register(&srv->lifecycle, cfd, true, &handle) != 0) {
            (void)tripi_lifecycle_reap_workers(&srv->lifecycle);
            if (tripi_lifecycle_conn_register(&srv->lifecycle, cfd, true, &handle) != 0) {
                if (opts.conn_pool && phandle.slot >= 0) {
                    tripi_http_conn_pool_unregister(opts.conn_pool, phandle);
                }
                close(cfd);
                continue;
            }
        }
        ServerTlsWorkerArgs *w = (ServerTlsWorkerArgs *)calloc(1u, sizeof(ServerTlsWorkerArgs));
        if (!w) {
            if (opts.conn_pool && phandle.slot >= 0) {
                tripi_http_conn_pool_unregister(opts.conn_pool, phandle);
            }
            tripi_lifecycle_conn_abort_register(&srv->lifecycle, handle);
            continue;
        }
        w->srv         = srv;
        w->cfd         = cfd;
        w->handle      = handle;
        w->pool_handle = phandle;
        w->opts        = opts;

        pthread_t thr;
        if (pthread_create(&thr, NULL, server_tls_worker_thread, w) != 0) {
            free(w);
            if (opts.conn_pool && phandle.slot >= 0) {
                tripi_http_conn_pool_unregister(opts.conn_pool, phandle);
            }
            tripi_lifecycle_conn_abort_register(&srv->lifecycle, handle);
            continue;
        }
        tripi_lifecycle_conn_set_thread(&srv->lifecycle, handle, thr);
    }
    (void)tripi_lifecycle_reap_workers(&srv->lifecycle);
}

/* Strict fail-closed bind helper using getaddrinfo() (supports localhost, IPv4, IPv6,
 * and bracketed [IPv6]; never falls back to INADDR_ANY; returns actual bound IP + port). */
static int server_bind_listen_socket(const char *host, int port,
                                     int *out_fd, uint16_t *out_port,
                                     char *out_bound_ip, size_t out_bound_ip_cap,
                                     bool *out_is_ipv6,
                                     char *err_buf, size_t err_cap) {
    if (out_fd) *out_fd = -1;
    if (out_port) *out_port = 0u;
    if (out_bound_ip && out_bound_ip_cap > 0u) out_bound_ip[0] = '\0';
    if (out_is_ipv6) *out_is_ipv6 = false;
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';

    if (!host || !host[0]) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "bind host must be non-empty");
        return -1;
    }
    if (port < 0 || port > 65535) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "port must be in [0, 65535]");
        return -1;
    }

    char clean_host[256];
    struct addrinfo hints;
    memset(&hints, 0, sizeof(hints));
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags    = AI_PASSIVE;
    hints.ai_family   = AF_UNSPEC;

    size_t hlen = strlen(host);
    if (hlen >= sizeof(clean_host)) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "bind host name too long");
        return -1;
    }
    if (host[0] == '[') {
        if (hlen < 3u || host[hlen - 1u] != ']') {
            if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "malformed bracketed IPv6 host '%s'", host);
            return -1;
        }
        memcpy(clean_host, host + 1u, hlen - 2u);
        clean_host[hlen - 2u] = '\0';
        hints.ai_family = AF_INET6;
        hints.ai_flags |= AI_NUMERICHOST;
    } else {
        memcpy(clean_host, host, hlen + 1u);
    }

    char port_str[16];
    snprintf(port_str, sizeof(port_str), "%d", port);

    struct addrinfo *res = NULL;
    int grc = getaddrinfo(clean_host, port_str, &hints, &res);
    if (grc != 0 || !res) {
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "invalid bind host '%s': %s", host, gai_strerror(grc));
        }
        return -1;
    }

    int lfd = -1;
    int last_err = EADDRNOTAVAIL;
    /* Pass 0 prefers AF_INET (deterministic for localhost); pass 1 accepts AF_INET6 / any. */
    for (int pass = 0; pass < 2 && lfd < 0; pass++) {
        for (struct addrinfo *ai = res; ai != NULL; ai = ai->ai_next) {
            if (pass == 0 && ai->ai_family != AF_INET) continue;
            if (pass == 1 && ai->ai_family == AF_INET) continue;
            if (ai->ai_family != AF_INET && ai->ai_family != AF_INET6) continue;

            int fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
            if (fd < 0) {
                last_err = errno;
                continue;
            }
            int opt = 1;
            (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
            if (ai->ai_family == AF_INET6 && strcmp(clean_host, "::") != 0) {
                (void)setsockopt(fd, IPPROTO_IPV6, IPV6_V6ONLY, &opt, sizeof(opt));
            }
            if (bind(fd, ai->ai_addr, ai->ai_addrlen) == 0 && listen(fd, 64) == 0) {
                lfd = fd;
                break;
            }
            last_err = errno;
            close(fd);
        }
    }
    freeaddrinfo(res);

    if (lfd < 0) {
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "bind/listen on '%s:%d' failed: %s",
                     host, port, strerror(last_err));
        }
        return -1;
    }

    struct sockaddr_storage bound;
    socklen_t blen = sizeof(bound);
    memset(&bound, 0, sizeof(bound));
    if (getsockname(lfd, (struct sockaddr *)&bound, &blen) != 0) {
        int e = errno;
        close(lfd);
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "getsockname failed: %s", strerror(e));
        }
        return -1;
    }

    uint16_t actual_port = 0u;
    bool is_v6 = false;
    char ip_buf[INET6_ADDRSTRLEN];
    ip_buf[0] = '\0';
    if (bound.ss_family == AF_INET) {
        const struct sockaddr_in *sin = (const struct sockaddr_in *)&bound;
        actual_port = ntohs(sin->sin_port);
        (void)inet_ntop(AF_INET, &sin->sin_addr, ip_buf, sizeof(ip_buf));
    } else if (bound.ss_family == AF_INET6) {
        const struct sockaddr_in6 *sin6 = (const struct sockaddr_in6 *)&bound;
        actual_port = ntohs(sin6->sin6_port);
        (void)inet_ntop(AF_INET6, &sin6->sin6_addr, ip_buf, sizeof(ip_buf));
        is_v6 = true;
    }

    if (out_fd) *out_fd = lfd;
    if (out_port) *out_port = actual_port;
    if (out_bound_ip && out_bound_ip_cap > 0u) {
        snprintf(out_bound_ip, out_bound_ip_cap, "%s", ip_buf[0] ? ip_buf : clean_host);
    }
    if (out_is_ipv6) *out_is_ipv6 = is_v6;
    return 0;
}

/* ============================================================================
 * Phase 4B Host Bridge (Files/Batches/WebUI, Embed/Rerank/Hub, Media/PDF, KV)
 * ============================================================================ */

static bool server_p4_get_principal(const TriPiHttpConn *conn, TriPiAuthPrincipal *out_princ) {
    if (!out_princ) return false;
    ServerReqCtx *rctx = server_current_req_ctx(conn);
    if (!rctx || !rctx->has_principal) return false;
    *out_princ = rctx->principal;
    return true;
}

static TriPiMetricsGuard *server_p4_get_mguard(const TriPiHttpConn *conn) {
    ServerReqCtx *rctx = server_current_req_ctx(conn);
    return rctx ? &rctx->mguard : NULL;
}

static TriPiAuthQuotaLease *server_p4_get_quota_lease(const TriPiHttpConn *conn) {
    ServerReqCtx *rctx = server_current_req_ctx(conn);
    return rctx ? &rctx->quota_lease : NULL;
}

static void server_p4_note_req_result(void *host_ctx, bool ok) {
    ServerState *srv = (ServerState *)host_ctx;
    if (!srv) return;
    pthread_mutex_lock(&srv->stat_mu);
    if (ok) srv->req_ok++;
    else    srv->req_err++;
    pthread_mutex_unlock(&srv->stat_mu);
}

static void server_p4_get_health_summary(void *host_ctx, TriPiServerHealthSummary *out) {
    ServerState *srv = (ServerState *)host_ctx;
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (srv && srv->models) {
        tripi_server_models_health_summary(srv->models, out);
    }
}

static void server_p4_get_legacy_sched_cfg(void *host_ctx, TriPiSchedulerConfig *out) {
    ServerState *srv = (ServerState *)host_ctx;
    if (!out) return;
    tripi_scheduler_config_default(out);
    if (srv) *out = srv->factory_cfg.legacy_scfg;
}

static int server_p4_exec_batch_item(void *host_ctx,
                                     const void *ticket_ptr,
                                     void *out_res_ptr) {
    ServerState *srv = (ServerState *)host_ctx;
    const TriPiBatchExecTicket *ticket = (const TriPiBatchExecTicket *)ticket_ptr;
    TriPiBatchItemExecResult *out_res  = (TriPiBatchItemExecResult *)out_res_ptr;
    if (!srv || !srv->models || !ticket || !out_res) {
        return TRIPI_BATCH_EXEC_FATAL_ERR;
    }

    const bool is_embed = (strcmp(ticket->endpoint, "/v1/embeddings") == 0);
    const bool is_chat  = (strcmp(ticket->endpoint, "/v1/chat/completions") == 0);
    const bool is_comp  = (strcmp(ticket->endpoint, "/v1/completions") == 0);
    if (!is_embed && !is_chat && !is_comp) {
        out_res->http_status = 400;
        snprintf(out_res->error_code, sizeof(out_res->error_code), "invalid_endpoint");
        snprintf(out_res->error_message, sizeof(out_res->error_message),
                 "unsupported batch endpoint '%s'", ticket->endpoint);
        return TRIPI_BATCH_EXEC_FATAL_ERR;
    }

    TriPiServerOpKind op = is_embed ? TRIPI_SRV_OP_EMBED
                         : (is_chat ? TRIPI_SRV_OP_CHAT : TRIPI_SRV_OP_COMPLETION);
    TriPiModelLease mlease;
    memset(&mlease, 0, sizeof(mlease));
    int mhttp = 500;
    char merr[256] = {0};
    if (tripi_server_models_resolve_and_acquire(
            srv->models,
            ticket->model_binding.model_id[0] ? ticket->model_binding.model_id : NULL,
            op, false, &mlease, &mhttp, merr, sizeof(merr)) != TRIPI_SRV_MODELS_OK) {
        out_res->http_status = mhttp >= 400 ? mhttp : 503;
        snprintf(out_res->error_code, sizeof(out_res->error_code), "model_unavailable");
        snprintf(out_res->error_message, sizeof(out_res->error_message), "%s",
                 merr[0] ? merr : "batch model unavailable");
        return (mhttp == 503 || mhttp == 429) ? TRIPI_BATCH_EXEC_RETRYABLE_ERR
                                              : TRIPI_BATCH_EXEC_FATAL_ERR;
    }

    if (ticket->model_binding.model_generation != 0u &&
        mlease.generation != ticket->model_binding.model_generation) {
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        out_res->http_status = 409;
        snprintf(out_res->error_code, sizeof(out_res->error_code), "model_generation_mismatch");
        snprintf(out_res->error_message, sizeof(out_res->error_message),
                 "model '%s' reloaded during batch execution", ticket->model_binding.model_id);
        return TRIPI_BATCH_EXEC_MODEL_MISMATCH;
    }

    TriPiModelRuntime *rt = tripi_server_models_lease_runtime(&mlease);
    if (!rt) {
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        out_res->http_status = 500;
        snprintf(out_res->error_code, sizeof(out_res->error_code), "internal_error");
        snprintf(out_res->error_message, sizeof(out_res->error_message), "acquired runtime missing");
        return TRIPI_BATCH_EXEC_FATAL_ERR;
    }

    const char *eff_tenant = ticket->tenant_id[0] ? ticket->tenant_id : "default";

    /* Embedding batch item execution */
    if (is_embed) {
        TriPiAuthQuotaLease qlease;
        tripi_auth_quota_lease_init(&qlease);
        TriPiAuthQuotaResult qres;
        memset(&qres, 0, sizeof(qres));
        if (tripi_auth_quota_acquire_for_tenant(&srv->auth, eff_tenant, 1ULL,
                                                &qlease, &qres) != TRIPI_AUTH_QUOTA_OK) {
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            out_res->http_status = (qres.http_status >= 400) ? qres.http_status : 429;
            snprintf(out_res->error_code, sizeof(out_res->error_code), "rate_limit_exceeded");
            snprintf(out_res->error_message, sizeof(out_res->error_message), "%s",
                     qres.message[0] ? qres.message : "tenant quota exceeded for batch embed item");
            return TRIPI_BATCH_EXEC_RETRYABLE_ERR;
        }
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 1024u);
        int ehttp = 500;
        TriPiEmbedStatus est = TRIPI_EMBED_ERR_INVALID_ARG;
        if (rt->role == TRIPI_MODEL_ROLE_EMBED) {
            est = tripi_server_p4_handle_contextual_embed_openai(
                rt, eff_tenant,
                ticket->body_json ? ticket->body_json : "",
                ticket->body_json_len, &ehttp, &jb);
        } else {
            TriPiEmbedRole erole = (rt->role == TRIPI_MODEL_ROLE_EMBED_STATIC && rt->embed_static)
                                 ? TRIPI_EMBED_ROLE_STATIC : TRIPI_EMBED_ROLE_NONE;
            est = tripi_embed_handle_openai_json(
                rt->embed_static, rt->model_id, erole, true,
                ticket->body_json ? ticket->body_json : "",
                ticket->body_json_len, &ehttp, &jb);
        }
        (void)tripi_auth_quota_release(&qlease);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        out_res->http_status = ehttp;
        if (est == TRIPI_EMBED_OK && jb.buf && jb.len > 0u) {
            out_res->response_json = (char *)malloc(jb.len + 1u);
            if (!out_res->response_json) {
                tripi_jb_free(&jb);
                return TRIPI_BATCH_EXEC_RETRYABLE_ERR;
            }
            memcpy(out_res->response_json, jb.buf, jb.len + 1u);
            out_res->response_json_len = jb.len;
            tripi_jb_free(&jb);
            return TRIPI_BATCH_EXEC_OK;
        }
        snprintf(out_res->error_code, sizeof(out_res->error_code), "embed_error");
        snprintf(out_res->error_message, sizeof(out_res->error_message),
                 "embedding item failed (status=%d)", ehttp);
        tripi_jb_free(&jb);
        return (ehttp >= 500 || ehttp == 429) ? TRIPI_BATCH_EXEC_RETRYABLE_ERR
                                              : TRIPI_BATCH_EXEC_FATAL_ERR;
    }

    /* Chat / Completion batch item execution through TriPiScheduler at TRIPI_PRIO_BATCH */
    if (!rt->sched || !rt->tok) {
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        out_res->http_status = 500;
        snprintf(out_res->error_code, sizeof(out_res->error_code), "scheduler_unavailable");
        snprintf(out_res->error_message, sizeof(out_res->error_message),
                 "model '%s' has no active generation scheduler", rt->model_id);
        return TRIPI_BATCH_EXEC_FATAL_ERR;
    }

    TriPiJson *j = server_json_parse_strict(ticket->body_json ? ticket->body_json : "",
                                            ticket->body_json_len);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        out_res->http_status = 400;
        snprintf(out_res->error_code, sizeof(out_res->error_code), "invalid_json");
        snprintf(out_res->error_message, sizeof(out_res->error_message), "invalid item JSON body");
        return TRIPI_BATCH_EXEC_FATAL_ERR;
    }

    /* S9: Parse full OpenAI sampler & structured-output parameters (temperature, top_p, top_k,
     * seed, stop, response_format) using the shared P2 compat pipeline. */
    TriPiGenCompatResult compat_res;
    TriPiGenCompatError  compat_err;
    tripi_gen_compat_result_init(&compat_res);
    memset(&compat_err, 0, sizeof(compat_err));
    {
        TriPiJson *j_compat_owned = NULL;
        const TriPiJson *j_compat = server_compat_view_openai_json(j, &j_compat_owned);
        int crc = tripi_gen_compat_parse_openai(
            j_compat, is_chat, &rt->info, &rt->default_gp, NULL, 0, &compat_res, &compat_err);
        tripi_json_free(j_compat_owned);
        if (crc != 0) {
            tripi_gen_compat_result_free(&compat_res);
            tripi_json_free(j);
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            out_res->http_status = (compat_err.http_status >= 400) ? compat_err.http_status : 400;
            snprintf(out_res->error_code, sizeof(out_res->error_code), "invalid_params");
            snprintf(out_res->error_message, sizeof(out_res->error_message), "%s",
                     compat_err.message[0] ? compat_err.message : "invalid batch generation parameters");
            return TRIPI_BATCH_EXEC_FATAL_ERR;
        }
    }
    TriPiGenParams gp = compat_res.gp;

    TriPiPromptRequest preq;
    tripi_prompt_req_init_default(&preq, TRIPI_PROMPT_CLIENT_OPENAI);
    char perr[256] = {0};
    if (tripi_prompt_from_openai_json(j, is_chat, &preq, perr, sizeof(perr)) != 0) {
        tripi_prompt_req_free_owned(&preq);
        tripi_gen_compat_result_free(&compat_res);
        tripi_json_free(j);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        out_res->http_status = 400;
        snprintf(out_res->error_code, sizeof(out_res->error_code), "invalid_prompt");
        snprintf(out_res->error_message, sizeof(out_res->error_message), "%s",
                 perr[0] ? perr : "invalid batch prompt");
        return TRIPI_BATCH_EXEC_FATAL_ERR;
    }
    preq.max_new      = gp.max_new;
    preq.tenant_id    = eff_tenant;
    preq.prefix_cache = &rt->prefix_cache;
    if (!preq.tool_parser_explicit) preq.tool_parser = rt->tool_parser;

    TriPiPromptModelCtx pmctx;
    server_fill_prompt_model_ctx(rt, &pmctx);
    TriPiPromptPrepared prep;
    memset(&prep, 0, sizeof(prep));
    int prc = tripi_prompt_prepare(&pmctx, &preq, &prep, perr, sizeof(perr));
    tripi_prompt_req_free_owned(&preq);
    if (prc != 0) {
        tripi_prompt_prepared_free(&prep);
        tripi_gen_compat_result_free(&compat_res);
        tripi_json_free(j);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        out_res->http_status = 400;
        snprintf(out_res->error_code, sizeof(out_res->error_code), "prompt_prepare_failed");
        snprintf(out_res->error_message, sizeof(out_res->error_message), "%s",
                 perr[0] ? perr : "failed to prepare prompt");
        return TRIPI_BATCH_EXEC_FATAL_ERR;
    }

    TriPiReqOptions req_opts = compat_res.opts;
    tripi_req_opts_init_default(&compat_res.opts);
    tripi_gen_compat_result_free(&compat_res);
    if (tripi_prompt_apply_to_req_opts(&prep, &req_opts) != 0) {
        tripi_req_opts_destroy(&req_opts);
        tripi_prompt_prepared_free(&prep);
        tripi_json_free(j);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        out_res->http_status = 500;
        snprintf(out_res->error_code, sizeof(out_res->error_code), "internal_error");
        snprintf(out_res->error_message, sizeof(out_res->error_message), "out of memory building batch request options");
        return TRIPI_BATCH_EXEC_RETRYABLE_ERR;
    }

    /* S3: Acquire per-tenant quota lease before scheduler submission; reconcile & release after execution. */
    TriPiAuthQuotaLease qlease;
    tripi_auth_quota_lease_init(&qlease);
    TriPiAuthQuotaResult qres;
    memset(&qres, 0, sizeof(qres));
    uint64_t reserve = (uint64_t)(prep.n_prompt > 0 ? prep.n_prompt : 0) +
                       (uint64_t)(gp.max_new > 0 ? gp.max_new : 0);
    if (tripi_auth_quota_acquire_for_tenant(&srv->auth, eff_tenant, reserve,
                                            &qlease, &qres) != TRIPI_AUTH_QUOTA_OK) {
        tripi_req_opts_destroy(&req_opts);
        tripi_prompt_prepared_free(&prep);
        tripi_json_free(j);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        out_res->http_status = (qres.http_status >= 400) ? qres.http_status : 429;
        snprintf(out_res->error_code, sizeof(out_res->error_code), "rate_limit_exceeded");
        snprintf(out_res->error_message, sizeof(out_res->error_message), "%s",
                 qres.message[0] ? qres.message : "tenant quota exceeded for batch item");
        return TRIPI_BATCH_EXEC_RETRYABLE_ERR;
    }

    TriPiSchedSubmit sub;
    memset(&sub, 0, sizeof(sub));
    sub.prompt_ids         = prep.prompt_ids;
    sub.n_prompt           = prep.n_prompt;
    sub.gp                 = gp;
    sub.opts               = &req_opts;
    sub.priority           = TRIPI_PRIO_BATCH;
    sub.tenant_id          = eff_tenant;
    sub.prefix_len         = prep.prefix_len;
    tripi_prompt_fill_prefix_identity(&prep, &sub.prefix_id);

    TriPiSchedSubmitStatus sub_st = TRIPI_SCHED_OK;
    TriPiSchedReq *sreq = tripi_scheduler_submit_ex(rt->sched, &sub, &sub_st);
    int32_t n_prompt_toks = prep.n_prompt;
    if (!sreq) {
        (void)tripi_auth_quota_reconcile(&qlease, 0ULL, 0ULL);
        (void)tripi_auth_quota_release(&qlease);
        tripi_req_opts_destroy(&req_opts);
        tripi_prompt_prepared_free(&prep);
        tripi_json_free(j);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        out_res->http_status = 503;
        snprintf(out_res->error_code, sizeof(out_res->error_code), "queue_busy");
        snprintf(out_res->error_message, sizeof(out_res->error_message),
                 "scheduler rejected batch item (status=%d)", (int)sub_st);
        return (sub_st == TRIPI_SCHED_ERR_SHUTDOWN) ? TRIPI_BATCH_EXEC_CANCELLED
                                                    : TRIPI_BATCH_EXEC_RETRYABLE_ERR;
    }

    int32_t *gen_ids = NULL;
    int      n_gen   = 0;
    TriPiGenStats gst;
    memset(&gst, 0, sizeof(gst));
    int wrc = tripi_sched_req_wait_done(sreq, &gen_ids, &n_gen, &gst);
    bool cancelled = tripi_sched_req_was_cancelled(sreq);
    TriPiSchedFinishReason fr = tripi_sched_req_finish_reason(sreq);
    tripi_sched_req_release(sreq);
    (void)tripi_auth_quota_reconcile(&qlease,
                                     (uint64_t)(n_prompt_toks > 0 ? n_prompt_toks : 0),
                                     (uint64_t)(n_gen > 0 ? n_gen : 0));
    (void)tripi_auth_quota_release(&qlease);
    tripi_req_opts_destroy(&req_opts);

    if (cancelled) {
        free(gen_ids);
        tripi_prompt_prepared_free(&prep);
        tripi_json_free(j);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        out_res->http_status = 499;
        snprintf(out_res->error_code, sizeof(out_res->error_code), "cancelled");
        snprintf(out_res->error_message, sizeof(out_res->error_message), "batch item cancelled");
        return TRIPI_BATCH_EXEC_CANCELLED;
    }
    if (wrc != 0) {
        free(gen_ids);
        tripi_prompt_prepared_free(&prep);
        tripi_json_free(j);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        out_res->http_status = 500;
        snprintf(out_res->error_code, sizeof(out_res->error_code), "generation_failed");
        snprintf(out_res->error_message, sizeof(out_res->error_message), "batch generation failed");
        return TRIPI_BATCH_EXEC_RETRYABLE_ERR;
    }

    size_t text_len = 0u;
    char *text = (n_gen > 0 && gen_ids)
               ? tripi_tok_decode(rt->tok, gen_ids, n_gen, true, &text_len)
               : NULL;
    free(gen_ids);

    const char *raw_reason = gst.finish_reason[0] ? gst.finish_reason
                           : ((fr == TRIPI_FINISH_LENGTH) ? "length" : "stop");
    uint64_t rseq = server_proto_next_req_seq(srv);
    snprintf(out_res->request_id, sizeof(out_res->request_id), "batchreq-%llu",
             (unsigned long long)rseq);

    const TriPiJson *jtools = is_chat ? tripi_json_get(j, "tools") : NULL;
    const TriPiJson *jresponse_format = is_chat ? tripi_json_get(j, "response_format") : NULL;
    int rf_mode = 0;
    const TriPiJson *rf_schema = is_chat ? rf_extract_schema(jresponse_format, &rf_mode) : NULL;

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, text_len + 512u);
    if (is_chat) {
        tripi_jb_printf(&jb,
            "{\"id\":\"chatcmpl-batch-%llu\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":",
            (unsigned long long)rseq, (long)time(NULL));
        tripi_jb_str(&jb, rt->model_id, strlen(rt->model_id));

        bool do_tool_parse = (prep.resolved_tool_parser != TRIPI_TOOL_PARSER_NONE) &&
                             (prep.parse_tools || prep.glimmer_mode);
        if (do_tool_parse) {
            TriPiToolParseResult tpres;
            memset(&tpres, 0, sizeof(tpres));
            (void)tripi_tools_parse_output_mode(text ? text : "", text ? text_len : 0u,
                                                jtools, rseq,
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
            const char *fin_reason = tripi_gen_compat_finish_reason_str(
                raw_reason, tpres.n_calls > 0 && strcmp(raw_reason, "length") != 0);
            if (rf_mode != 0 && strcmp(raw_reason, "length") != 0 &&
                strcmp(raw_reason, TRIPI_FINISH_GRAMMAR_INCOMPLETE) != 0 &&
                tpres.content && tpres.content[0] &&
                !rf_validate_content(tpres.content, strlen(tpres.content), rf_mode, rf_schema)) {
                fin_reason = "content_filter";
            }
            tripi_jb_puts(&jb, "},\"finish_reason\":");
            tripi_jb_cstr(&jb, fin_reason);
            tripi_jb_printf(&jb,
                "}],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}",
                n_prompt_toks, n_gen, n_prompt_toks + n_gen);
            tripi_tool_parse_result_free(&tpres);
        } else {
            const char *rs = NULL, *as = NULL;
            size_t rl = 0u, al = 0u;
            split_thinking(text ? text : "", text ? text_len : 0u, &rs, &rl, &as, &al);
            tripi_jb_puts(&jb, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
            tripi_jb_str(&jb, as ? as : "", al);
            if (rs && rl > 0u) {
                tripi_jb_puts(&jb, ",\"reasoning_content\":");
                tripi_jb_str(&jb, rs, rl);
            }
            const char *fin_reason = tripi_gen_compat_finish_reason_str(raw_reason, false);
            if (rf_mode != 0 && strcmp(raw_reason, "length") != 0 &&
                strcmp(raw_reason, TRIPI_FINISH_GRAMMAR_INCOMPLETE) != 0 &&
                as && al > 0u && !rf_validate_content(as, al, rf_mode, rf_schema)) {
                fin_reason = "content_filter";
            }
            tripi_jb_puts(&jb, "},\"finish_reason\":");
            tripi_jb_cstr(&jb, fin_reason);
            tripi_jb_printf(&jb,
                "}],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}",
                n_prompt_toks, n_gen, n_prompt_toks + n_gen);
        }
    } else {
        const char *fin_reason = tripi_gen_compat_finish_reason_str(raw_reason, false);
        tripi_jb_printf(&jb,
            "{\"id\":\"cmpl-batch-%llu\",\"object\":\"text_completion\",\"created\":%ld,\"model\":",
            (unsigned long long)rseq, (long)time(NULL));
        tripi_jb_str(&jb, rt->model_id, strlen(rt->model_id));
        tripi_jb_puts(&jb, ",\"choices\":[{\"index\":0,\"text\":");
        tripi_jb_str(&jb, text ? text : "", text ? text_len : 0u);
        tripi_jb_puts(&jb, ",\"finish_reason\":");
        tripi_jb_cstr(&jb, fin_reason);
        tripi_jb_printf(&jb,
            "}],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}",
            n_prompt_toks, n_gen, n_prompt_toks + n_gen);
    }
    free(text);
    tripi_prompt_prepared_free(&prep);
    tripi_json_free(j);
    (void)tripi_server_models_release_lease(srv->models, &mlease);

    if (!jb.buf) {
        tripi_jb_free(&jb);
        out_res->http_status = 500;
        return TRIPI_BATCH_EXEC_RETRYABLE_ERR;
    }
    out_res->http_status = 200;
    out_res->response_json = (char *)malloc(jb.len + 1u);
    if (!out_res->response_json) {
        tripi_jb_free(&jb);
        return TRIPI_BATCH_EXEC_RETRYABLE_ERR;
    }
    memcpy(out_res->response_json, jb.buf, jb.len + 1u);
    out_res->response_json_len = jb.len;
    tripi_jb_free(&jb);
    return TRIPI_BATCH_EXEC_OK;
}

static void server_p4_bind_host(ServerState *srv) {
    if (!srv) return;
    srv->p4.host_ctx                  = srv;
    srv->p4.ops.get_principal         = server_p4_get_principal;
    srv->p4.ops.get_mguard            = server_p4_get_mguard;
    srv->p4.ops.get_quota_lease       = server_p4_get_quota_lease;
    srv->p4.ops.note_req_result       = server_p4_note_req_result;
    srv->p4.ops.fill_prompt_model_ctx = server_fill_prompt_model_ctx;
    srv->p4.ops.exec_batch_item       = server_p4_exec_batch_item;
    srv->p4.ops.get_health_summary    = server_p4_get_health_summary;
    srv->p4.ops.get_legacy_sched_cfg  = server_p4_get_legacy_sched_cfg;
    srv->p4.models                    = srv->models;
    srv->p4.auth                      = &srv->auth;
    srv->p4.metrics                   = srv->metrics;
    srv->p4.lifecycle                 = &srv->lifecycle;
    srv->p4.lora_registry             = srv->lora_registry;
    srv->p4.recall                    = srv->recall;
    srv->p4.episodic                  = srv->episodic;
    srv->p4.max_body_bytes            = srv->max_body_bytes;
}

/* 4.3 (D6 + D7): Media/PDF preprocessing wrappers for /v1/responses, /v1/messages, /v1beta/models/{m}:{a} */
static void route_responses_post_p4(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    ServerState *srv = (ServerState *)ctx;
    if (!srv || !conn || !req) return;
    ServerReqCtx *rctx = server_current_req_ctx(conn);
    const TriPiAuthPrincipal *princ = (rctx && rctx->has_principal) ? &rctx->principal : NULL;
    char  *pre_body = NULL;
    size_t pre_len  = 0u;
    int    pre_http = 400;
    char   pre_err[256] = {0};
    if (req->body && req->body_len > 0u &&
        tripi_server_p4_preprocess_responses(&srv->p4, princ, req->body, req->body_len,
                                             &pre_body, &pre_len,
                                             &pre_http, pre_err, sizeof(pre_err)) != 0) {
        free(pre_body);
        (void)send_http_error(conn, pre_http >= 400 ? pre_http : 400,
                              server_http_status_text(pre_http),
                              pre_err[0] ? pre_err : "responses media/PDF preprocessing failed");
        return;
    }
    if (pre_body) {
        TriPiHttpReq mod = *req;
        mod.body     = pre_body;
        mod.body_len = pre_len;
        tripi_responses_handle_post(conn, &mod, &srv->responses_ctx);
        free(pre_body);
    } else {
        tripi_responses_handle_post(conn, req, &srv->responses_ctx);
    }
}

static void route_anthropic_post_p4(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    ServerState *srv = (ServerState *)ctx;
    if (!srv || !conn || !req) return;
    TriPiAnthropicContext *actx = &srv->anthropic_ctx;
    TriPiAnthropicHeaders hdrs;
    memset(&hdrs, 0, sizeof(hdrs));
    TriPiAnthropicError herr;
    memset(&herr, 0, sizeof(herr));
    if (actx->backend.header_hook) {
        if (actx->backend.header_hook(req, &hdrs, actx->backend.header_hook_user) != 0) {
            (void)tripi_anthropic_send_error(conn, 400, TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
                                             "invalid Anthropic request headers", 0);
            return;
        }
    } else if (tripi_anthropic_headers_from_http_req(req, NULL, NULL, &hdrs, &herr) != 0) {
        (void)tripi_anthropic_send_error(conn, herr.http_status, herr.type, herr.message, 0);
        return;
    }
    ServerReqCtx *rctx = server_current_req_ctx(conn);
    const TriPiAuthPrincipal *princ = (rctx && rctx->has_principal) ? &rctx->principal : NULL;
    char  *pre_body = NULL;
    size_t pre_len  = 0u;
    int    pre_http = 400;
    char   pre_err[256] = {0};
    if (req->body && req->body_len > 0u &&
        tripi_server_p4_preprocess_anthropic(&srv->p4, princ, req->body, req->body_len,
                                             &pre_body, &pre_len,
                                             &pre_http, pre_err, sizeof(pre_err)) != 0) {
        free(pre_body);
        TriPiAnthropicErrorType et = (pre_http == 403) ? TRIPI_ANTHROPIC_ERR_PERMISSION
                                   : (pre_http == 413) ? TRIPI_ANTHROPIC_ERR_REQUEST_TOO_LARGE
                                   : TRIPI_ANTHROPIC_ERR_INVALID_REQUEST;
        (void)tripi_anthropic_send_error(conn, pre_http >= 400 ? pre_http : 400, et,
                                         pre_err[0] ? pre_err : "Anthropic media/PDF preprocessing failed", 0);
        return;
    }
    (void)tripi_anthropic_handle_request(actx, conn, &hdrs, req->path,
                                         pre_body ? pre_body : req->body,
                                         pre_body ? pre_len  : req->body_len);
    free(pre_body);
}

static void route_gemini_post_p4(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    ServerState *srv = (ServerState *)ctx;
    if (!srv || !conn || !req) return;
    TriPiGeminiContext *gctx = &srv->gemini_ctx;
    TriPiGeminiHeaders hdrs;
    memset(&hdrs, 0, sizeof(hdrs));
    TriPiGeminiError gerr;
    memset(&gerr, 0, sizeof(gerr));
    if (gctx->backend.header_hook) {
        if (gctx->backend.header_hook(req, &hdrs, gctx->backend.header_hook_user) != 0) {
            (void)tripi_gemini_send_error(conn, 400, TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
                                          "invalid Gemini request headers", 0);
            return;
        }
    } else if (tripi_gemini_headers_from_http_req(req, NULL, &hdrs, &gerr) != 0) {
        (void)tripi_gemini_send_error(conn, gerr.http_status, gerr.status, gerr.message, 0);
        return;
    }
    ServerReqCtx *rctx = server_current_req_ctx(conn);
    const TriPiAuthPrincipal *princ = (rctx && rctx->has_principal) ? &rctx->principal : NULL;
    char  *pre_body = NULL;
    size_t pre_len  = 0u;
    int    pre_http = 400;
    char   pre_err[256] = {0};
    if (req->body && req->body_len > 0u &&
        tripi_server_p4_preprocess_gemini(&srv->p4, princ, req->body, req->body_len,
                                          &pre_body, &pre_len,
                                          &pre_http, pre_err, sizeof(pre_err)) != 0) {
        free(pre_body);
        TriPiGeminiStatus gs = (pre_http == 403) ? TRIPI_GEMINI_STATUS_PERMISSION_DENIED
                             : TRIPI_GEMINI_STATUS_INVALID_ARGUMENT;
        (void)tripi_gemini_send_error(conn, pre_http >= 400 ? pre_http : 400, gs,
                                      pre_err[0] ? pre_err : "Gemini media/PDF preprocessing failed", 0);
        return;
    }
    (void)tripi_gemini_handle_request(gctx, conn, &hdrs, req->path, req->query,
                                      req->query_truncated,
                                      pre_body ? pre_body : req->body,
                                      pre_body ? pre_len  : req->body_len);
    free(pre_body);
}

/* ============================================================================
 * Phase 5 Modular Server Subsystems:
 *   - 5B (X5): Live Cross-Replica Checkpoint Transfer (/v1/internal/checkpoints/{export,import})
 *   - 5C (D5): Image Edits & Variations (/v1/images/{edits,variations})
 *   - 5E (X7): Whisper ASR + Kokoro-82M TTS (/v1/audio/{transcriptions,translations,speech})
 *   - 5E (X8): Wan 2.1 1.3B T2V Video Generation (/v1/videos/generations*)
 * ============================================================================ */

static void server_ckpt_v4_store_init(ServerCkptV4Store *st) {
    if (!st || st->mu_inited) return;
    memset(st, 0, sizeof(*st));
    pthread_mutex_init(&st->mu, NULL);
    st->mu_inited = true;
}

static void server_ckpt_v4_store_destroy(ServerCkptV4Store *st) {
    if (!st || !st->mu_inited) return;
    pthread_mutex_lock(&st->mu);
    for (size_t i = 0u; i < SERVER_CKPT_V4_STORE_MAX_ENTRIES; i++) {
        free(st->entries[i].blob);
        memset(&st->entries[i], 0, sizeof(st->entries[i]));
    }
    st->total_bytes = 0u;
    pthread_mutex_unlock(&st->mu);
    pthread_mutex_destroy(&st->mu);
    st->mu_inited = false;
}

static void server_ckpt_fill_default_kv_layout(TriPiCkptTransferManifest *m,
                                               const char *model_id,
                                               uint32_t n_layers,
                                               uint32_t kv_heads,
                                               uint32_t head_dim,
                                               uint32_t tmax,
                                               TriPiKvCodec codec,
                                               uint32_t n_tokens) {
    if (!m) return;
    uint32_t eff_toks = n_tokens > 0u ? n_tokens : 1u;
    uint32_t eff_tmax = tmax >= eff_toks ? tmax : eff_toks;
    TriPiKvAllocConfig alloc;
    memset(&alloc, 0, sizeof(alloc));
    alloc.n_layers             = n_layers > 0u ? n_layers : 1u;
    alloc.kv_heads             = kv_heads > 0u ? kv_heads : 1u;
    alloc.head_dim             = head_dim > 0u ? head_dim : 64u;
    alloc.max_tmax             = eff_tmax;
    alloc.supported_codec_mask = TRIPI_KV_CODEC_BIT_ALL;
    snprintf(alloc.model_id, sizeof(alloc.model_id), "%s",
             (model_id && model_id[0]) ? model_id : "tripi-model");

    TriPiKvSlotProfile prof;
    memset(&prof, 0, sizeof(prof));
    snprintf(prof.name, sizeof(prof.name), "%s", tripi_kv_codec_name(codec));
    prof.codec          = codec;
    prof.tmax           = eff_tmax;
    prof.layout_version = TRIPI_KV_PROFILE_LAYOUT_VERSION;
    (void)tripi_ckpt_transfer_bind_kv_profile(m, &alloc, &prof, eff_toks);
}

static bool server_hex64_valid_lower(const char *s) {
    if (!s) return false;
    for (size_t i = 0u; i < 64u; i++) {
        char c = s[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return s[64] == '\0';
}

static void server_fill_hex64_or_hash(char dst[TRIPI_SHA256_HEX],
                                      const char *cand1,
                                      const char *cand2,
                                      const char *fallback_tag) {
    if (server_hex64_valid_lower(cand1)) {
        memcpy(dst, cand1, TRIPI_SHA256_HEX);
        return;
    }
    if (server_hex64_valid_lower(cand2)) {
        memcpy(dst, cand2, TRIPI_SHA256_HEX);
        return;
    }
    const char *tag = (fallback_tag && fallback_tag[0]) ? fallback_tag : "tripi:default";
    tripi_sha256_bytes_hex(tag, strlen(tag), dst);
}

static int server_ckpt_v4_store_put(ServerCkptV4Store *st,
                                    const char *tenant_id,
                                    const char *handle,
                                    const char *prefix_digest,
                                    uint64_t page_id,
                                    const TriPiCkptTransferManifest *meta_opt,
                                    const uint8_t *blob,
                                    size_t len,
                                    char *err_buf, size_t err_cap) {
    if (!st || !st->mu_inited || !blob || len == 0u) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "invalid v4 checkpoint snapshot");
        return -1;
    }
    if (len > SERVER_CKPT_V4_STORE_MAX_BYTES) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "v4 snapshot exceeds store memory limit");
        return -1;
    }
    TriPiCkptV4SnapshotSummary sum;
    memset(&sum, 0, sizeof(sum));
    if (tripi_ckpt_v4_snapshot_parse(blob, len, &sum, NULL, 0u, NULL, err_buf, err_cap) != TRIPI_CKPT_XFER_OK) {
        return -1;
    }

    uint8_t *copy = (uint8_t *)malloc(len);
    if (!copy) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "OOM storing v4 snapshot");
        return -1;
    }
    memcpy(copy, blob, len);

    const char *eff_tenant = (tenant_id && tenant_id[0]) ? tenant_id : "default";
    char blob_sha[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(blob, len, blob_sha);

    char eff_handle[68];
    if (handle && handle[0]) {
        snprintf(eff_handle, sizeof(eff_handle), "%s", handle);
    } else {
        snprintf(eff_handle, sizeof(eff_handle), "v4_%.24s", blob_sha);
    }

    pthread_mutex_lock(&st->mu);
    /* Find existing slot matching (tenant, handle) or an empty/oldest slot */
    ssize_t slot = -1;
    for (size_t i = 0u; i < SERVER_CKPT_V4_STORE_MAX_ENTRIES; i++) {
        if (st->entries[i].used &&
            strcmp(st->entries[i].tenant_id, eff_tenant) == 0 &&
            strcmp(st->entries[i].handle, eff_handle) == 0) {
            slot = (ssize_t)i;
            break;
        }
    }
    if (slot < 0) {
        for (size_t i = 0u; i < SERVER_CKPT_V4_STORE_MAX_ENTRIES; i++) {
            if (!st->entries[i].used) {
                slot = (ssize_t)i;
                break;
            }
        }
    }
    if (slot < 0) {
        uint64_t best_seq = UINT64_MAX;
        for (size_t i = 0u; i < SERVER_CKPT_V4_STORE_MAX_ENTRIES; i++) {
            if (st->entries[i].seq < best_seq) {
                best_seq = st->entries[i].seq;
                slot = (ssize_t)i;
            }
        }
    }

    if (st->entries[slot].used) {
        if (st->total_bytes >= st->entries[slot].len) st->total_bytes -= st->entries[slot].len;
        free(st->entries[slot].blob);
        memset(&st->entries[slot], 0, sizeof(st->entries[slot]));
    }
    /* Evict oldest entries until total_bytes + len <= cap */
    while (st->total_bytes + len > SERVER_CKPT_V4_STORE_MAX_BYTES) {
        ssize_t victim = -1;
        uint64_t best_seq = UINT64_MAX;
        for (size_t i = 0u; i < SERVER_CKPT_V4_STORE_MAX_ENTRIES; i++) {
            if (st->entries[i].used && st->entries[i].seq < best_seq) {
                best_seq = st->entries[i].seq;
                victim = (ssize_t)i;
            }
        }
        if (victim < 0) break;
        if (st->total_bytes >= st->entries[victim].len) st->total_bytes -= st->entries[victim].len;
        free(st->entries[victim].blob);
        memset(&st->entries[victim], 0, sizeof(st->entries[victim]));
    }

    ServerCkptV4Entry *e = &st->entries[slot];
    e->used = true;
    e->seq  = ++st->seq_counter;
    snprintf(e->tenant_id, sizeof(e->tenant_id), "%s", eff_tenant);
    snprintf(e->handle, sizeof(e->handle), "%s", eff_handle);
    server_fill_hex64_or_hash(e->prefix_digest,
                              prefix_digest,
                              meta_opt ? meta_opt->prefix_tokens_sha256 : NULL,
                              blob_sha);
    server_fill_hex64_or_hash(e->model_sha256,
                              meta_opt ? meta_opt->model_sha256 : NULL,
                              NULL,
                              "tripi:v4:model");
    server_fill_hex64_or_hash(e->tokenizer_sha256,
                              meta_opt ? meta_opt->tokenizer_sha256 : NULL,
                              NULL,
                              "tripi:v4:tokenizer");
    if (meta_opt && server_hex64_valid_lower(meta_opt->adapter_sha256)) {
        memcpy(e->adapter_sha256, meta_opt->adapter_sha256, TRIPI_SHA256_HEX);
    } else {
        (void)tripi_ckpt_transfer_adapter_digest(NULL, 0u, e->adapter_sha256);
    }
    if (meta_opt && meta_opt->kv_layout.magic == TRIPI_KV_CKPT_MAGIC &&
        server_hex64_valid_lower(meta_opt->kv_layout.layout_digest)) {
        e->kv_layout = meta_opt->kv_layout;
    } else {
        TriPiCkptTransferManifest tmp_m;
        tripi_ckpt_transfer_manifest_init(&tmp_m);
        uint32_t nt = (meta_opt && meta_opt->n_tokens > 0u) ? meta_opt->n_tokens
                                                            : (sum.position > 0u ? sum.position : 1u);
        TriPiKvCodec kc = (sum.k_fmt == TRIPI_KV_Q8_0) ? TRIPI_KV_CODEC_Q8_0 : TRIPI_KV_CODEC_F16;
        server_ckpt_fill_default_kv_layout(&tmp_m, "tripi-v4", sum.n_layers, 1u,
                                           sum.hidden > 0u ? sum.hidden : 64u,
                                           nt > 4096u ? nt : 4096u, kc, nt);
        e->kv_layout = tmp_m.kv_layout;
    }
    e->n_tokens = (meta_opt && meta_opt->n_tokens > 0u) ? meta_opt->n_tokens
                                                        : (sum.position > 0u ? sum.position : 1u);
    e->page_id  = (page_id > 0ULL)
        ? page_id
        : ((meta_opt && meta_opt->page_id > 0ULL)
               ? meta_opt->page_id
               : tripi_ckpt_transfer_derive_page_id(eff_tenant, eff_handle,
                                                    e->prefix_digest, blob_sha));
    e->blob     = copy;
    e->len      = len;
    st->total_bytes += len;
    pthread_mutex_unlock(&st->mu);
    return 0;
}

static int server_ckpt_v4_store_copy(ServerCkptV4Store *st,
                                     const char *tenant_id,
                                     const char *handle,
                                     const char *prefix_digest,
                                     uint64_t page_id,
                                     TriPiCkptTransferManifest *out_meta,
                                     uint8_t **out_blob,
                                     size_t *out_len) {
    if (!st || !st->mu_inited || !out_blob || !out_len) return -1;
    *out_blob = NULL;
    *out_len  = 0u;
    const char *eff_tenant = (tenant_id && tenant_id[0]) ? tenant_id : "default";

    pthread_mutex_lock(&st->mu);
    const ServerCkptV4Entry *found = NULL;
    for (size_t i = 0u; i < SERVER_CKPT_V4_STORE_MAX_ENTRIES; i++) {
        const ServerCkptV4Entry *e = &st->entries[i];
        if (!e->used) continue;
        if (strcmp(e->tenant_id, eff_tenant) != 0) continue;
        if (handle && handle[0]) {
            if (strcmp(e->handle, handle) != 0) continue;
        } else if (prefix_digest && prefix_digest[0]) {
            if (strcmp(e->prefix_digest, prefix_digest) != 0) continue;
        } else if (page_id > 0ULL) {
            if (e->page_id != page_id) continue;
        }
        if (!found || e->seq > found->seq) found = e;
    }
    if (!found) {
        pthread_mutex_unlock(&st->mu);
        return -1;
    }
    uint8_t *copy = (uint8_t *)malloc(found->len);
    if (!copy) {
        pthread_mutex_unlock(&st->mu);
        return -1;
    }
    memcpy(copy, found->blob, found->len);
    *out_blob = copy;
    *out_len  = found->len;
    if (out_meta) {
        memcpy(out_meta->model_sha256, found->model_sha256, TRIPI_SHA256_HEX);
        memcpy(out_meta->tokenizer_sha256, found->tokenizer_sha256, TRIPI_SHA256_HEX);
        memcpy(out_meta->adapter_sha256, found->adapter_sha256, TRIPI_SHA256_HEX);
        memcpy(out_meta->prefix_tokens_sha256, found->prefix_digest, TRIPI_SHA256_HEX);
        out_meta->kv_layout = found->kv_layout;
        out_meta->n_tokens  = found->n_tokens;
        out_meta->page_id   = found->page_id;
        snprintf(out_meta->handle, sizeof(out_meta->handle), "%.64s", found->handle);
    }
    pthread_mutex_unlock(&st->mu);
    return 0;
}

static int server_ckpt_auth_check_cb(void *user_ctx,
                                     const TriPiHttpConn *conn,
                                     const TriPiHttpReq *req,
                                     bool is_import,
                                     char *out_tenant_id,
                                     size_t out_tenant_cap,
                                     char *err_buf,
                                     size_t err_cap) {
    (void)req; (void)is_import;
    if (out_tenant_id && out_tenant_cap > 0u) out_tenant_id[0] = '\0';
    ServerState *srv = (ServerState *)user_ctx;
    if (!srv) {
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "checkpoint auth context unavailable");
        }
        return 500;
    }
    TriPiAuthMode mode = tripi_auth_mode(&srv->auth);
    if (mode == TRIPI_AUTH_MODE_NONE) {
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap,
                     "internal checkpoint transfer requires scoped --auth-config with admin scope");
        }
        return 503;
    }
    if (mode == TRIPI_AUTH_MODE_LEGACY_KEY) {
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap,
                     "legacy --api-key cannot access internal checkpoint transfer; admin scope required");
        }
        return 403;
    }
    TriPiAuthPrincipal princ;
    memset(&princ, 0, sizeof(princ));
    if (!server_p4_get_principal(conn, &princ) || !princ.authenticated) {
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "authentication required for internal checkpoint transfer");
        }
        return 401;
    }
    if ((princ.scopes & TRIPI_AUTH_SCOPE_ADMIN) == 0u) {
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "missing required scope: admin");
        }
        return 403;
    }
    if (!tripi_auth_admin_enabled(&srv->auth)) {
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "administration endpoints are disabled by configuration");
        }
        return 503;
    }
    return 0;
}

static int server_ckpt_export_state_cb(void *user_ctx,
                                       const TriPiCkptExportRequest *req,
                                       TriPiCkptExportBundle *out_bundle,
                                       int *out_http_status,
                                       char *err_buf,
                                       size_t err_cap) {
    ServerState *srv = (ServerState *)user_ctx;
    if (!srv || !req || !out_bundle) {
        if (out_http_status) *out_http_status = 500;
        return -1;
    }
    if (srv->ckpt_export_override) {
        return srv->ckpt_export_override(srv->ckpt_override_user, req, out_bundle,
                                         out_http_status, err_buf, err_cap);
    }

    const char *eff_tenant = req->tenant_id[0] ? req->tenant_id : "default";
    bool want_mkkv   = !req->has_preferred_format || (req->preferred_format == TRIPI_CKPT_FMT_MKKV_V2);
    bool want_chsp   = !req->has_preferred_format || (req->preferred_format == TRIPI_CKPT_FMT_HYBRID_CHSP_V1);
    bool want_mhsp   = !req->has_preferred_format || (req->preferred_format == TRIPI_CKPT_FMT_HYBRID_MHSP_V1);
    bool want_v4     = !req->has_preferred_format || (req->preferred_format == TRIPI_CKPT_FMT_V4_SNAPSHOT);

    /* 1. Gemma-4 MKKV v2 page from model-scoped TriPiMkkvCache */
    if (want_mkkv && srv->models && req->handle[0]) {
        TriPiModelLease mlease;
        memset(&mlease, 0, sizeof(mlease));
        int mhttp = 503;
        if (tripi_server_models_resolve_and_acquire(
                srv->models, req->model[0] ? req->model : NULL,
                TRIPI_SRV_OP_MKKV, false, &mlease, &mhttp, NULL, 0u) == TRIPI_SRV_MODELS_OK) {
            TriPiModelRuntime *rt = tripi_server_models_lease_runtime(&mlease);
            if (rt && rt->mkkv_cache) {
                TriPiMkkvCacheEntry *ent = tripi_mkkv_cache_get_ref(rt->mkkv_cache, eff_tenant, req->handle);
                if (ent && ent->blob && ent->len > 0u) {
                    const size_t ent_len = ent->len;
                    uint8_t *copy = (uint8_t *)malloc(ent_len);
                    if (!copy) {
                        tripi_mkkv_cache_release(rt->mkkv_cache, ent);
                        (void)tripi_server_models_release_lease(srv->models, &mlease);
                        if (out_http_status) *out_http_status = 500;
                        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "OOM exporting MKKV page");
                        return -1;
                    }
                    memcpy(copy, ent->blob, ent_len);
                    TriPiCkptTransferManifest *m = &out_bundle->manifest;
                    server_fill_hex64_or_hash(m->model_sha256,
                                              srv->has_model_fingerprint ? srv->model_fingerprint : NULL,
                                              rt->digest[0] ? rt->digest : NULL,
                                              rt->model_id[0] ? rt->model_id : "gemma4-mkkv");
                    server_fill_hex64_or_hash(m->tokenizer_sha256,
                                              srv->has_tokenizer_fingerprint ? srv->tokenizer_fingerprint : NULL,
                                              NULL,
                                              rt->model_id[0] ? rt->model_id : "gemma4-tok");
                    if (server_hex64_valid_lower(rt->adapter_digest)) {
                        memcpy(m->adapter_sha256, rt->adapter_digest, TRIPI_SHA256_HEX);
                        m->flags |= TRIPI_CKPT_FLAG_HAS_ADAPTERS;
                    } else {
                        (void)tripi_ckpt_transfer_adapter_digest(NULL, 0u, m->adapter_sha256);
                    }
                    server_fill_hex64_or_hash(m->prefix_tokens_sha256,
                                              ent->provenance.compatible_prefix_sha256[0] ? ent->provenance.compatible_prefix_sha256 : NULL,
                                              ent->content_sha256,
                                              req->handle);
                    snprintf(m->handle, sizeof(m->handle), "%.64s", req->handle);
                    snprintf(m->tenant_id, sizeof(m->tenant_id), "%s", eff_tenant);
                    uint32_t nl = ent->n_layers > 0u ? (uint32_t)ent->n_layers : 1u;
                    uint32_t kh = ent->n_kv_heads > 0u ? (uint32_t)ent->n_kv_heads : 1u;
                    uint32_t tmax = (rt->info.tmax > 0) ? (uint32_t)rt->info.tmax : 4096u;
                    if (ent->n_tokens > tmax) tmax = ent->n_tokens;
                    int s_rc = tripi_ckpt_transfer_seal_mkkv_v2(m, copy, ent_len, NULL, err_buf, err_cap);
                    if (s_rc == TRIPI_CKPT_XFER_OK) {
                        m->page_id = (req->page_id > 0ULL)
                            ? req->page_id
                            : tripi_ckpt_transfer_derive_page_id(eff_tenant, m->handle,
                                                                 m->prefix_tokens_sha256,
                                                                 m->payload_sha256);
                        server_ckpt_fill_default_kv_layout(m, rt->model_id, nl, kh, 128u, tmax,
                                                           TRIPI_KV_CODEC_Q8_0, m->n_tokens);
                    }
                    tripi_mkkv_cache_release(rt->mkkv_cache, ent);
                    (void)tripi_mkkv_cache_hydrated_clear(rt->mkkv_cache);
                    (void)tripi_server_models_release_lease(srv->models, &mlease);
                    if (s_rc != TRIPI_CKPT_XFER_OK) {
                        free(copy);
                        if (out_http_status) *out_http_status = tripi_server_ckpt_status_to_http((TriPiCkptTransferStatus)s_rc);
                        return -1;
                    }
                    out_bundle->payload_data = copy;
                    out_bundle->payload_len  = ent_len;
                    return 0;
                }
                if (ent) tripi_mkkv_cache_release(rt->mkkv_cache, ent);
            }
            (void)tripi_server_models_release_lease(srv->models, &mlease);
        }
    }

    /* 2. Cascade 3 CHSP v1 / Qwen4 MHSP v1 hybrid-state page from srv->hybrid_cache */
    if ((want_chsp || want_mhsp) && srv->hybrid_cache && req->handle[0]) {
        TriPiHybridPageInfo hinfo;
        TriPiHybridEnvelope henv;
        uint8_t *blob = NULL;
        size_t blen = 0u;
        memset(&hinfo, 0, sizeof(hinfo));
        memset(&henv, 0, sizeof(henv));
        if (tripi_hybrid_cache_copy(srv->hybrid_cache, eff_tenant, req->handle,
                                    &hinfo, &henv, &blob, &blen) &&
            blob && blen > 0u) {
            bool fam_ok = (henv.family == TRIPI_HYBRID_FAMILY_CASCADE && want_chsp) ||
                          (henv.family == TRIPI_HYBRID_FAMILY_QWEN4   && want_mhsp);
            if (fam_ok) {
                TriPiCkptTransferManifest *m = &out_bundle->manifest;
                TriPiCkptHybridPageInfo hpi;
                memset(&hpi, 0, sizeof(hpi));
                int s_rc = tripi_ckpt_transfer_seal_hybrid_page(m, blob, blen, &hpi, err_buf, err_cap);
                if (s_rc != TRIPI_CKPT_XFER_OK) {
                    free(blob);
                    if (out_http_status) *out_http_status = tripi_server_ckpt_status_to_http((TriPiCkptTransferStatus)s_rc);
                    return -1;
                }
                snprintf(m->handle, sizeof(m->handle), "%.64s", req->handle);
                m->page_id = (req->page_id > 0ULL)
                    ? req->page_id
                    : tripi_ckpt_transfer_derive_page_id(eff_tenant, m->handle,
                                                         m->prefix_tokens_sha256,
                                                         m->payload_sha256);
                snprintf(m->tenant_id, sizeof(m->tenant_id), "%s", eff_tenant);
                uint32_t tmax = hpi.tmax >= m->n_tokens ? hpi.tmax : m->n_tokens;
                TriPiKvCodec kc = (hpi.kv_type == 1u) ? TRIPI_KV_CODEC_Q8_0 : TRIPI_KV_CODEC_F16;
                server_ckpt_fill_default_kv_layout(
                    m,
                    (henv.family == TRIPI_HYBRID_FAMILY_CASCADE) ? "cascade3-chsp" : "qwen4-mhsp",
                    1u, 1u, 64u, tmax, kc, m->n_tokens);
                out_bundle->payload_data = blob;
                out_bundle->payload_len  = blen;
                return 0;
            }
            free(blob);
        }
    }

    /* 3. Generic v4 TriPiSnapshot ("TV4S" v1) from srv->ckpt_v4_store */
    if (want_v4) {
        uint8_t *blob = NULL;
        size_t blen = 0u;
        TriPiCkptTransferManifest *m = &out_bundle->manifest;
        if (server_ckpt_v4_store_copy(&srv->ckpt_v4_store, eff_tenant,
                                      req->handle, req->prefix_digest, req->page_id,
                                      m, &blob, &blen) == 0 &&
            blob && blen > 0u) {
            snprintf(m->tenant_id, sizeof(m->tenant_id), "%s", eff_tenant);
            int s_rc = tripi_ckpt_transfer_seal_v4_snapshot(m, blob, blen, NULL, err_buf, err_cap);
            if (s_rc != TRIPI_CKPT_XFER_OK) {
                free(blob);
                if (out_http_status) *out_http_status = tripi_server_ckpt_status_to_http((TriPiCkptTransferStatus)s_rc);
                return -1;
            }
            if (req->page_id > 0ULL) {
                m->page_id = req->page_id;
            } else if (m->page_id == 0ULL) {
                m->page_id = tripi_ckpt_transfer_derive_page_id(eff_tenant, m->handle,
                                                                 m->prefix_tokens_sha256,
                                                                 m->payload_sha256);
            }
            if (m->kv_layout.magic != TRIPI_KV_CKPT_MAGIC ||
                m->kv_layout.saved_tokens != m->n_tokens ||
                m->n_tokens > m->kv_layout.tmax) {
                uint32_t tmax = m->kv_layout.tmax >= m->n_tokens ? m->kv_layout.tmax : m->n_tokens;
                server_ckpt_fill_default_kv_layout(m, req->model[0] ? req->model : "tripi-v4",
                                                   1u, 1u, 64u, tmax, TRIPI_KV_CODEC_Q8_0, m->n_tokens);
            }
            out_bundle->payload_data = blob;
            out_bundle->payload_len  = blen;
            return 0;
        }
    }

    if (out_http_status) *out_http_status = 404;
    if (err_buf && err_cap > 0u) {
        snprintf(err_buf, err_cap, "no matching checkpoint state found for export");
    }
    return -1;
}

static int server_ckpt_import_state_cb(void *user_ctx,
                                       const TriPiCkptTransferManifest *manifest,
                                       const uint8_t *payload_data,
                                       size_t payload_len,
                                       const char *handle_opt,
                                       int *out_http_status,
                                       char *err_buf,
                                       size_t err_cap) {
    ServerState *srv = (ServerState *)user_ctx;
    if (!srv || !manifest || !payload_data || payload_len == 0u) {
        if (out_http_status) *out_http_status = 400;
        return -1;
    }
    if (srv->ckpt_import_override) {
        return srv->ckpt_import_override(srv->ckpt_override_user, manifest,
                                         payload_data, payload_len, handle_opt,
                                         out_http_status, err_buf, err_cap);
    }

    const char *eff_tenant = manifest->tenant_id[0] ? manifest->tenant_id : "default";

    /* 1. Gemma-4 MKKV v2 import -> live model-scoped TriPiMkkvCache */
    if (manifest->state_format == TRIPI_CKPT_FMT_MKKV_V2) {
        if (!srv->models) {
            if (out_http_status) *out_http_status = 503;
            if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "model manager unavailable");
            return -1;
        }
        TriPiModelLease mlease;
        memset(&mlease, 0, sizeof(mlease));
        int mhttp = 503;
        int mrc = tripi_server_models_resolve_and_acquire(
            srv->models, NULL, TRIPI_SRV_OP_MKKV, false,
            &mlease, &mhttp, err_buf, err_cap);
        if (mrc == TRIPI_SRV_MODELS_ERR_AMBIGUOUS) {
            /* Multi-model server: scan loaded chat models for the MKKV-capable Gemma-4 slot. */
            TriPiServerRoleMeta metas[32];
            size_t n_meta = tripi_server_models_list_by_role(srv->models, TRIPI_MODEL_ROLE_CHAT, metas, 32u);
            for (size_t i = 0u; i < n_meta; i++) {
                if (!metas[i].loaded) continue;
                TriPiModelLease cand;
                memset(&cand, 0, sizeof(cand));
                int c_http = 503;
                if (tripi_server_models_resolve_and_acquire(
                        srv->models, metas[i].id, TRIPI_SRV_OP_MKKV, false,
                        &cand, &c_http, NULL, 0u) == TRIPI_SRV_MODELS_OK) {
                    TriPiModelRuntime *crt = tripi_server_models_lease_runtime(&cand);
                    if (crt && crt->supports_mkkv && crt->mkkv_cache) {
                        mlease = cand;
                        mrc = TRIPI_SRV_MODELS_OK;
                        break;
                    }
                    (void)tripi_server_models_release_lease(srv->models, &cand);
                }
            }
        }
        if (mrc != TRIPI_SRV_MODELS_OK) {
            if (out_http_status) *out_http_status = mhttp;
            return -1;
        }
        TriPiModelRuntime *rt = tripi_server_models_lease_runtime(&mlease);
        if (!rt || !rt->mkkv_cache) {
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            if (out_http_status) *out_http_status = 503;
            if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "target model has no MKKV cache");
            return -1;
        }
        char eff_h[TRIPI_CKPT_XFER_HANDLE_MAX];
        if (tripi_ckpt_transfer_effective_handle(manifest, handle_opt, eff_h, sizeof(eff_h)) != TRIPI_CKPT_XFER_OK ||
            !tripi_mkkv_cache_handle_valid(eff_h)) {
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            if (out_http_status) *out_http_status = 400;
            if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "invalid MKKV checkpoint handle");
            return -1;
        }
        int prc = tripi_mkkv_cache_put_ex(rt->mkkv_cache, eff_tenant, eff_h,
                                          payload_data, payload_len, NULL);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        if (prc != TRIPI_MKKV_CACHE_OK) {
            if (out_http_status) {
                *out_http_status = (prc == TRIPI_MKKV_CACHE_ERR_CONFLICT) ? 409
                                 : (prc == TRIPI_MKKV_CACHE_ERR_FULL) ? 507 : 400;
            }
            if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "failed to store imported MKKV v2 page");
            return -1;
        }
        return 0;
    }

    /* 2. Cascade 3 CHSP v1/v2 / Qwen4 MHSP v1/v2 import -> live srv->hybrid_cache */
    if (manifest->state_format == TRIPI_CKPT_FMT_HYBRID_CHSP_V1 ||
        manifest->state_format == TRIPI_CKPT_FMT_HYBRID_MHSP_V1) {
        if (!srv->hybrid_cache) {
            if (out_http_status) *out_http_status = 503;
            if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "hybrid-state cache unavailable");
            return -1;
        }
        if (!srv->models) {
            if (out_http_status) *out_http_status = 503;
            if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "model manager unavailable");
            return -1;
        }
        TriPiCkptHybridPageInfo hpi;
        memset(&hpi, 0, sizeof(hpi));
        if (tripi_ckpt_hybrid_page_inspect(payload_data, payload_len, &hpi,
                                           err_buf, err_cap) != TRIPI_CKPT_XFER_OK) {
            if (out_http_status) *out_http_status = 422;
            return -1;
        }
        char eff_h[TRIPI_CKPT_XFER_HANDLE_MAX];
        if (tripi_ckpt_transfer_effective_handle(manifest, handle_opt, eff_h, sizeof(eff_h)) != TRIPI_CKPT_XFER_OK ||
            !tripi_hybrid_handle_valid(eff_h)) {
            if (out_http_status) *out_http_status = 400;
            if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "invalid hybrid checkpoint handle");
            return -1;
        }
        const TriPiHybridFamily fam = (manifest->state_format == TRIPI_CKPT_FMT_HYBRID_CHSP_V1)
                                    ? TRIPI_HYBRID_FAMILY_CASCADE : TRIPI_HYBRID_FAMILY_QWEN4;

        /* H1(b): Acquire matching loaded model lease and run full family-codec admission via
         * tripi_hybrid_admit_page() BEFORE inserting into srv->hybrid_cache. */
        TriPiModelLease mlease;
        memset(&mlease, 0, sizeof(mlease));
        int mhttp = 503;
        int mrc = tripi_server_models_resolve_and_acquire(
            srv->models, NULL, TRIPI_SRV_OP_CHAT, false,
            &mlease, &mhttp, NULL, 0u);
        if (mrc == TRIPI_SRV_MODELS_OK) {
            TriPiModelRuntime *rt0 = tripi_server_models_lease_runtime(&mlease);
            const bool rt0_ok = (fam == TRIPI_HYBRID_FAMILY_CASCADE)
                              ? (rt0 && rt0->info.family == TRIPI_FAMILY_NEMOTRON_H)
                              : (rt0 && tripi_info_supports_q4_mhsp(&rt0->info));
            if (!rt0 || !rt0->eng || !rt0->sched || !rt0_ok) {
                (void)tripi_server_models_release_lease(srv->models, &mlease);
                memset(&mlease, 0, sizeof(mlease));
                mrc = TRIPI_SRV_MODELS_ERR_AMBIGUOUS;
            }
        }
        if (mrc != TRIPI_SRV_MODELS_OK) {
            TriPiServerRoleMeta metas[32];
            size_t n_meta = tripi_server_models_list_by_role(
                srv->models, TRIPI_MODEL_ROLE_CHAT, metas, 32u);
            for (size_t i = 0u; i < n_meta; i++) {
                if (!metas[i].loaded) continue;
                TriPiModelLease cand;
                memset(&cand, 0, sizeof(cand));
                int c_http = 503;
                if (tripi_server_models_resolve_and_acquire(
                        srv->models, metas[i].id, TRIPI_SRV_OP_CHAT, false,
                        &cand, &c_http, NULL, 0u) == TRIPI_SRV_MODELS_OK) {
                    TriPiModelRuntime *crt = tripi_server_models_lease_runtime(&cand);
                    const bool crt_ok = (fam == TRIPI_HYBRID_FAMILY_CASCADE)
                                      ? (crt && crt->info.family == TRIPI_FAMILY_NEMOTRON_H)
                                      : (crt && tripi_info_supports_q4_mhsp(&crt->info));
                    if (crt && crt->eng && crt->sched && crt_ok) {
                        mlease = cand;
                        mrc = TRIPI_SRV_MODELS_OK;
                        break;
                    }
                    (void)tripi_server_models_release_lease(srv->models, &cand);
                }
            }
        }
        if (mrc != TRIPI_SRV_MODELS_OK) {
            if (out_http_status) *out_http_status = 422;
            if (err_buf && err_cap > 0u) {
                snprintf(err_buf, err_cap,
                         "no loaded %s model available to admit imported hybrid checkpoint",
                         tripi_hybrid_family_name(fam));
            }
            return -1;
        }
        TriPiModelRuntime *rt = tripi_server_models_lease_runtime(&mlease);

        TriPiHybridFingerprintPolicy pol;
        memset(&pol, 0, sizeof(pol));
        pol.model_fingerprint_hex     = srv->has_model_fingerprint ? srv->model_fingerprint : hpi.model_sha256;
        pol.tokenizer_fingerprint_hex = srv->has_tokenizer_fingerprint ? srv->tokenizer_fingerprint : hpi.tokenizer_sha256;
        pol.adapter_fingerprint_hex   = rt->adapter_digest[0] ? rt->adapter_digest : NULL;

        ServerHybridValidateCtx vctx;
        memset(&vctx, 0, sizeof(vctx));
        vctx.eng    = rt->eng;
        vctx.sched  = rt->sched;
        vctx.family = fam;
        if (!tripi_hybrid_fp_from_hex(pol.model_fingerprint_hex, vctx.model_fp) ||
            !tripi_hybrid_fp_from_hex(pol.tokenizer_fingerprint_hex, vctx.tok_fp) ||
            (pol.adapter_fingerprint_hex && !tripi_hybrid_fp_from_hex(pol.adapter_fingerprint_hex, vctx.adapter_fp))) {
            (void)tripi_server_models_release_lease(srv->models, &mlease);
            if (out_http_status) *out_http_status = 422;
            if (err_buf && err_cap > 0u) {
                snprintf(err_buf, err_cap, "configured fingerprints must be 64-hex SHA-256 values");
            }
            return -1;
        }

        TriPiHybridPageValidator validator;
        validator.validate = server_hybrid_admit_validator;
        validator.user     = &vctx;

        TriPiHybridEnvelope env;
        memset(&env, 0, sizeof(env));
        TriPiHybridStatus ast = tripi_hybrid_admit_page(payload_data, payload_len, fam, &pol,
                                                        &validator, &env, err_buf, err_cap);
        (void)tripi_server_models_release_lease(srv->models, &mlease);
        if (ast != TRIPI_HYBRID_OK) {
            if (out_http_status) *out_http_status = 422;
            return -1;
        }

        TriPiHybridPageInfo out_info;
        memset(&out_info, 0, sizeof(out_info));
        TriPiHybridStatus hst = tripi_hybrid_cache_put(srv->hybrid_cache, eff_tenant, eff_h,
                                                       payload_data, payload_len, fam, &pol,
                                                       &out_info, err_buf, err_cap);
        if (hst != TRIPI_HYBRID_OK) {
            if (out_http_status) *out_http_status = tripi_hybrid_status_http(hst);
            return -1;
        }
        return 0;
    }

    /* 3. Generic v4 TriPiSnapshot ("TV4S" v1) import -> live srv->ckpt_v4_store */
    if (manifest->state_format == TRIPI_CKPT_FMT_V4_SNAPSHOT) {
        char eff_h[TRIPI_CKPT_XFER_HANDLE_MAX];
        if (tripi_ckpt_transfer_effective_handle(manifest, handle_opt, eff_h, sizeof(eff_h)) != TRIPI_CKPT_XFER_OK) {
            if (out_http_status) *out_http_status = 400;
            if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "invalid v4 checkpoint handle");
            return -1;
        }
        if (server_ckpt_v4_store_put(&srv->ckpt_v4_store, eff_tenant, eff_h,
                                     manifest->prefix_tokens_sha256, manifest->page_id,
                                     manifest, payload_data, payload_len,
                                     err_buf, err_cap) != 0) {
            if (out_http_status) *out_http_status = 422;
            return -1;
        }
        return 0;
    }

    if (out_http_status) *out_http_status = 422;
    if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "unsupported checkpoint state_format for import");
    return -1;
}

/* ---- 5C (D5): Real Anima & Ideogram 4 Backend Adapters for /v1/images/{edits,variations} ---- */

static bool srv_anima_vae_has_enc_cb(const void *vae) {
    return tripi_anima_vae_has_encoder((const TriPiAnimaVae *)vae);
}
static int srv_anima_vae_encode_cb(void *vae, const float *rgb_chw_f32, int height, int width,
                                   bool normalize_latents, bool use_tiling,
                                   float *out_latents_16xHxW, char *err, size_t err_cap) {
    return tripi_anima_vae_encode((TriPiAnimaVae *)vae, rgb_chw_f32, height, width,
                                  normalize_latents, use_tiling, out_latents_16xHxW, err, err_cap);
}
static int srv_anima_vae_decode_cb(void *vae, const float *latents_16xHxW, int lat_h, int lat_w,
                                   bool unscale_latents, bool use_tiling,
                                   float *out_rgb_f32, uint8_t *out_rgb_u8, char *err, size_t err_cap) {
    return tripi_anima_vae_decode((TriPiAnimaVae *)vae, latents_16xHxW, lat_h, lat_w,
                                  unscale_latents, use_tiling, out_rgb_f32, out_rgb_u8, err, err_cap);
}
static int srv_anima_dit_forward_cb(void *dit, const float *latent_in, int batch_size,
                                    int lat_h, int lat_w, float sigma,
                                    const float *ctx_embeds, int ctx_len, float *vel_out) {
    return tripi_anima_dit_forward((TriPiAnimaDit *)dit, latent_in, batch_size,
                                   lat_h, lat_w, sigma, ctx_embeds, ctx_len, vel_out);
}
static int srv_anima_text_encode_cb(void *text_enc, const char *prompt,
                                    float *out_embeds, int *out_n_tokens, char *err, size_t err_cap) {
    return tripi_anima_text_encode((TriPiAnimaTextEncoder *)text_enc, prompt,
                                   out_embeds, out_n_tokens, err, err_cap);
}

static bool srv_i4_vae_has_enc_cb(const void *vae) {
    return tripi_i4_vae_has_encoder((const TriPiIdeogram4Vae *)vae);
}
static int srv_i4_vae_encode_cb(const void *vae, const float *rgb_chw_f32, int height, int width,
                                float *out_latents_chw, char *err, size_t err_cap) {
    return tripi_i4_vae_encode((const TriPiIdeogram4Vae *)vae, rgb_chw_f32, height, width,
                               out_latents_chw, err, err_cap);
}
static int srv_i4_vae_decode_cb(const void *vae, const float *latents_chw, int lat_h, int lat_w,
                                float *out_rgb_f32, uint8_t *out_rgb_u8, char *err, size_t err_cap) {
    return tripi_i4_vae_decode((const TriPiIdeogram4Vae *)vae, latents_chw, lat_h, lat_w,
                               out_rgb_f32, out_rgb_u8, err, err_cap);
}
static int srv_i4_vae_norm_chw_cb(const void *vae, const float *lat_in_chw, int lat_h, int lat_w,
                                  float *lat_out_chw) {
    return tripi_i4_vae_norm_latents_chw((const TriPiIdeogram4Vae *)vae, lat_in_chw, lat_h, lat_w, lat_out_chw);
}
static int srv_i4_vae_denorm_chw_cb(const void *vae, const float *lat_in_chw, int lat_h, int lat_w,
                                    float *lat_out_chw) {
    return tripi_i4_vae_denorm_latents_chw((const TriPiIdeogram4Vae *)vae, lat_in_chw, lat_h, lat_w, lat_out_chw);
}
static int srv_i4_dit_forward_cb(const void *dit, const float *llm_features, const float *x,
                                 int seq_len, float t_scalar, const int32_t *position_ids,
                                 const int32_t *segment_ids, const int32_t *indicator,
                                 float *out_velocity) {
    return tripi_i4_dit_forward((const TriPiIdeogram4Dit *)dit, llm_features, x,
                                seq_len, t_scalar, position_ids, segment_ids, indicator, out_velocity);
}

typedef struct {
    ServerState               *srv;
    TriPiModelLease            mlease;
    bool                       has_mlease;
    bool                       is_anima;
    bool                       is_i4;
    TriPiAnimaVae             *anima_vae;
    TriPiAnimaDit             *anima_dit;
    TriPiAnimaTextEncoder     *anima_text;
    TriPiImageEditAnimaCtx     anima_ctx;
    TriPiIdeogram4Vae         *i4_vae;
    TriPiIdeogram4Dit         *i4_cond;
    TriPiIdeogram4Dit         *i4_uncond;
    TriPiImageEditIdeogram4Ctx i4_ctx;
} ServerImgEditLease;

static void server_imgedit_release_backend(void *lease, void *user) {
    (void)user;
    ServerImgEditLease *l = (ServerImgEditLease *)lease;
    if (!l) return;
    if (l->is_anima) {
        tripi_image_edit_anima_ctx_free_cache(&l->anima_ctx);
        if (l->anima_text) tripi_anima_text_free(l->anima_text);
        if (l->anima_dit)  tripi_anima_dit_free(l->anima_dit);
        if (l->anima_vae)  tripi_anima_vae_free(l->anima_vae);
    }
    if (l->is_i4) {
        if (l->i4_uncond) tripi_i4_dit_free(l->i4_uncond);
        if (l->i4_cond)   tripi_i4_dit_free(l->i4_cond);
        if (l->i4_vae)    tripi_i4_vae_free(l->i4_vae);
    }
    if (l->has_mlease && l->srv && l->srv->models) {
        (void)tripi_server_models_release_lease(l->srv->models, &l->mlease);
    }
    free(l);
}

static int server_imgedit_resolve_backend(const char *model_id,
                                          TriPiImageEditOp op,
                                          TriPiImageEditBackend *out_backend,
                                          void **out_lease,
                                          int *out_http_status,
                                          char *err_buf, size_t err_cap,
                                          void *user) {
    ServerState *srv = (ServerState *)user;
    if (out_lease) *out_lease = NULL;
    if (!srv || !out_backend) {
        if (out_http_status) *out_http_status = 500;
        return -1;
    }

    if (srv->imgedit_registry &&
        tripi_image_edit_registry_resolve(srv->imgedit_registry,
                                          (model_id && model_id[0]) ? model_id : NULL,
                                          out_backend)) {
        return 0;
    }

    if (!srv->models || tripi_server_models_count_by_role(srv->models, TRIPI_MODEL_ROLE_IMAGE) == 0u) {
        if (out_http_status) *out_http_status = 503;
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "no image-edit backend configured on this server");
        return -1;
    }

    ServerImgEditLease *l = (ServerImgEditLease *)calloc(1u, sizeof(*l));
    if (!l) {
        if (out_http_status) *out_http_status = 500;
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "OOM allocating image-edit lease");
        return -1;
    }
    l->srv = srv;

    int mhttp = 503;
    if (tripi_server_models_resolve_and_acquire(
            srv->models, (model_id && model_id[0]) ? model_id : NULL,
            TRIPI_SRV_OP_IMAGE, false, &l->mlease, &mhttp, err_buf, err_cap) != TRIPI_SRV_MODELS_OK) {
        free(l);
        if (out_http_status) *out_http_status = mhttp;
        return -1;
    }
    l->has_mlease = true;

    TriPiModelRuntime *rt = tripi_server_models_lease_runtime(&l->mlease);
    if (!rt || (!rt->is_anima && !rt->is_ideogram4)) {
        server_imgedit_release_backend(l, srv);
        if (out_http_status) *out_http_status = 501;
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "selected model does not support image editing");
        return -1;
    }

    if (rt->is_anima) {
        l->is_anima = true;
        l->anima_vae = tripi_anima_vae_load_ex(rt->image_dir, rt->anima_default_cfg.n_threads,
                                               false, err_buf, err_cap);
        if (!l->anima_vae) {
            server_imgedit_release_backend(l, srv);
            if (out_http_status) *out_http_status = 501;
            if (err_buf && err_cap > 0u && !err_buf[0]) {
                snprintf(err_buf, err_cap, "failed to load Anima Wan 2.1 VAE from %s", rt->image_dir);
            }
            return -1;
        }
        if (!tripi_anima_vae_has_encoder(l->anima_vae)) {
            server_imgedit_release_backend(l, srv);
            if (out_http_status) *out_http_status = 501;
            if (err_buf && err_cap > 0u) {
                snprintf(err_buf, err_cap, "Anima Wan 2.1 VAE checkpoint omits encoder weights (encoder.* / quant_conv.*)");
            }
            return -1;
        }
        l->anima_dit = tripi_anima_dit_load(rt->image_dir, &rt->anima_default_cfg, err_buf, err_cap);
        if (!l->anima_dit) {
            server_imgedit_release_backend(l, srv);
            if (out_http_status) *out_http_status = 500;
            return -1;
        }
        char text_err[256] = {0};
        l->anima_text = tripi_anima_text_load(rt->image_dir, rt->anima_default_cfg.dit_path,
                                              rt->anima_default_cfg.n_threads,
                                              text_err, sizeof(text_err));
        if (op == TRIPI_IMG_OP_EDIT && !l->anima_text) {
            server_imgedit_release_backend(l, srv);
            if (out_http_status) *out_http_status = 501;
            if (err_buf && err_cap > 0u) {
                if (text_err[0]) {
                    snprintf(err_buf, err_cap,
                             "Anima prompt-conditioned edits require text encoder: %s",
                             text_err);
                } else {
                    snprintf(err_buf, err_cap,
                             "Anima prompt-conditioned edits require text encoder (failed to load from %s)",
                             rt->image_dir);
                }
            }
            return -1;
        }
        tripi_image_edit_anima_ctx_init(&l->anima_ctx);
        l->anima_ctx.vae             = l->anima_vae;
        l->anima_ctx.dit             = l->anima_dit;
        l->anima_ctx.text_enc        = l->anima_text;
        l->anima_ctx.vae_has_encoder = srv_anima_vae_has_enc_cb;
        l->anima_ctx.vae_encode      = srv_anima_vae_encode_cb;
        l->anima_ctx.vae_decode      = srv_anima_vae_decode_cb;
        l->anima_ctx.dit_forward     = srv_anima_dit_forward_cb;
        l->anima_ctx.text_encode     = l->anima_text ? srv_anima_text_encode_cb : NULL;
        l->anima_ctx.cfg_scale       = rt->anima_default_cfg.cfg_scale;
        l->anima_ctx.vae_tiling      = rt->anima_default_cfg.vae_tiling;
        TriPiImageEditError irc = tripi_image_edit_backend_init_anima(&l->anima_ctx, out_backend, err_buf, err_cap);
        if (irc != TRIPI_IMGEDIT_OK) {
            server_imgedit_release_backend(l, srv);
            if (out_http_status) *out_http_status = tripi_image_edit_error_http_status(irc);
            return -1;
        }
        if (out_lease) *out_lease = l;
        return 0;
    }

    /* Ideogram 4 (FLUX.2 32-ch KL VAE + Single-Stream DiT) */
    l->is_i4 = true;
    if (op == TRIPI_IMG_OP_EDIT) {
        server_imgedit_release_backend(l, srv);
        if (out_http_status) *out_http_status = 501;
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap,
                     "Ideogram 4 prompt-conditioned edits require text encoder features");
        }
        return -1;
    }
    TriPiIdeogram4Config i4c;
    tripi_i4_config_default(&i4c);
    (void)tripi_i4_config_from_dir(rt->image_dir, &i4c);

    char p_vae[1152], p_cond[1152], p_uncond[1152];
    snprintf(p_vae, sizeof(p_vae), "%s/vae/diffusion_pytorch_model.safetensors", rt->image_dir);
    snprintf(p_cond, sizeof(p_cond), "%s/transformer", rt->image_dir);
    snprintf(p_uncond, sizeof(p_uncond), "%s/unconditional_transformer", rt->image_dir);

    l->i4_vae = tripi_i4_vae_load_ex(p_vae, &i4c, rt->i4_default_cfg.n_threads, false, err_buf, err_cap);
    if (!l->i4_vae) {
        server_imgedit_release_backend(l, srv);
        if (out_http_status) *out_http_status = 501;
        return -1;
    }
    if (!tripi_i4_vae_has_encoder(l->i4_vae)) {
        server_imgedit_release_backend(l, srv);
        if (out_http_status) *out_http_status = 501;
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "Ideogram 4 FLUX.2 VAE checkpoint omits encoder weights (encoder.* / quant_conv.*)");
        }
        return -1;
    }
    l->i4_cond = tripi_i4_dit_load(p_cond, &i4c, rt->i4_default_cfg.n_threads, err_buf, err_cap);
    if (!l->i4_cond) {
        server_imgedit_release_backend(l, srv);
        if (out_http_status) *out_http_status = 500;
        return -1;
    }
    struct stat ust;
    if (stat(p_uncond, &ust) == 0) {
        l->i4_uncond = tripi_i4_dit_load(p_uncond, &i4c, rt->i4_default_cfg.n_threads, NULL, 0u);
    }
    tripi_image_edit_ideogram4_ctx_init(&l->i4_ctx);
    l->i4_ctx.vae              = l->i4_vae;
    l->i4_ctx.cond_dit         = l->i4_cond;
    l->i4_ctx.uncond_dit       = l->i4_uncond;
    l->i4_ctx.vae_has_encoder  = srv_i4_vae_has_enc_cb;
    l->i4_ctx.vae_encode       = srv_i4_vae_encode_cb;
    l->i4_ctx.vae_decode       = srv_i4_vae_decode_cb;
    l->i4_ctx.vae_norm_chw     = srv_i4_vae_norm_chw_cb;
    l->i4_ctx.vae_denorm_chw   = srv_i4_vae_denorm_chw_cb;
    l->i4_ctx.dit_forward      = srv_i4_dit_forward_cb;
    l->i4_ctx.patchify         = tripi_i4_latent_patchify;
    l->i4_ctx.unpatchify       = tripi_i4_latent_unpatchify;
    l->i4_ctx.build_meta       = tripi_i4_build_sequence_meta;
    l->i4_ctx.llm_features_dim = i4c.llm_features_dim;
    l->i4_ctx.ae_channels      = i4c.ae_channels;
    l->i4_ctx.patch_size       = i4c.patch_size;
    l->i4_ctx.guidance_scale   = rt->i4_default_cfg.guidance_scale;

    TriPiImageEditError irc = tripi_image_edit_backend_init_ideogram4(&l->i4_ctx, out_backend, err_buf, err_cap);
    if (irc != TRIPI_IMGEDIT_OK) {
        server_imgedit_release_backend(l, srv);
        if (out_http_status) *out_http_status = tripi_image_edit_error_http_status(irc);
        return -1;
    }
    if (out_lease) *out_lease = l;
    return 0;
}

static bool server_imgedit_get_principal_cb(const TriPiHttpConn *conn,
                                            TriPiAuthPrincipal *out_princ,
                                            void *user) {
    (void)user;
    return server_p4_get_principal(conn, out_princ);
}

static void server_imgedit_note_req_result_cb(bool ok, void *user) {
    server_p4_note_req_result(user, ok);
}

typedef struct {
    bool                             enable_ckpt_transfer;
    const char                      *ckpt_peer_id;
    const uint8_t                   *ckpt_hmac_secret;
    size_t                           ckpt_hmac_secret_len;
    const char                      *ckpt_allowed_source_peer;
    TriPiCkptExportStateFn           ckpt_export_override;
    TriPiCkptImportStateFn           ckpt_import_override;
    void                            *ckpt_override_user;

    const TriPiImageEditRegistry    *imgedit_registry;
    TriPiImgEditResolveBackendFn     imgedit_resolve_override;
    TriPiImgEditReleaseBackendFn     imgedit_release_override;
    void                            *imgedit_override_user;

    const char                      *whisper_model_path;
    const char                      *kokoro_model_path;
    const char                      *kokoro_voices_dir;
    const char                      *kokoro_lexicon_path;
    int                              audio_threads;

    const char                      *wan21_model_dir;
    const char                      *video_output_dir;
    bool                             allow_ffmpeg_mux;
    int                              video_threads;
    TriPiVideoBackendExecFn          video_backend_override;
    void                            *video_override_ctx;
} ServerP5InitOpts;

static void server_p5_shutdown(ServerState *srv) {
    if (!srv) return;
    /* Destroy video worker first while srv->p4.artifacts is still alive */
    if (srv->video_routes) {
        tripi_server_video_destroy(srv->video_routes);
        srv->video_routes = NULL;
    }
    if (srv->audio_routes) {
        tripi_server_audio_routes_destroy(srv->audio_routes);
        srv->audio_routes = NULL;
    }
    if (srv->kokoro) {
        tripi_kokoro_free(srv->kokoro);
        srv->kokoro = NULL;
    }
    if (srv->whisper) {
        tripi_whisper_free(srv->whisper);
        srv->whisper = NULL;
    }
    if (srv->imgedit_routes) {
        tripi_server_imgedit_destroy(srv->imgedit_routes);
        srv->imgedit_routes = NULL;
    }
    if (srv->ckpt_routes_inited) {
        tripi_server_ckpt_routes_destroy(&srv->ckpt_routes);
        srv->ckpt_routes_inited = false;
    }
    server_ckpt_v4_store_destroy(&srv->ckpt_v4_store);
}

static int server_p5_init(ServerState *srv,
                          const ServerP5InitOpts *opts,
                          char *err_buf, size_t err_cap) {
    if (!srv || !opts) return -1;
    server_ckpt_v4_store_init(&srv->ckpt_v4_store);
    srv->ckpt_export_override     = opts->ckpt_export_override;
    srv->ckpt_import_override     = opts->ckpt_import_override;
    srv->ckpt_override_user       = opts->ckpt_override_user;
    srv->imgedit_registry         = opts->imgedit_registry;
    srv->imgedit_resolve_override = opts->imgedit_resolve_override;
    srv->imgedit_release_override = opts->imgedit_release_override;
    srv->imgedit_override_user    = opts->imgedit_override_user;

    /* 5B: Cross-Replica Checkpoint Transfer (strictly opt-in; default OFF) */
    {
        TriPiCkptRoutesConfig ccfg;
        tripi_server_ckpt_routes_config_default(&ccfg);
        ccfg.enabled = opts->enable_ckpt_transfer;
        char default_peer[TRIPI_CKPT_XFER_PEER_ID_MAX];
        if (opts->enable_ckpt_transfer) {
            if (opts->ckpt_peer_id && opts->ckpt_peer_id[0]) {
                ccfg.local_peer_id = opts->ckpt_peer_id;
            } else {
                snprintf(default_peer, sizeof(default_peer), "tripi-peer-%d", (int)getpid());
                ccfg.local_peer_id = default_peer;
            }
            ccfg.peer_secret         = opts->ckpt_hmac_secret;
            ccfg.peer_secret_len     = opts->ckpt_hmac_secret_len;
            ccfg.allowed_source_peer = opts->ckpt_allowed_source_peer;
            ccfg.user_ctx            = srv;
            ccfg.auth_check_fn       = server_ckpt_auth_check_cb;
            ccfg.export_state_fn     = server_ckpt_export_state_cb;
            ccfg.import_state_fn     = server_ckpt_import_state_cb;
        }
        if (tripi_server_ckpt_routes_init(&srv->ckpt_routes, &ccfg, err_buf, err_cap) != 0) {
            return -1;
        }
        srv->ckpt_routes_inited = true;
    }

    /* 5C: Image Edits & Variations (/v1/images/edits, /v1/images/variations) */
    {
        TriPiServerImgEditConfig icfg;
        tripi_server_imgedit_config_default(&icfg);
        icfg.artifacts            = srv->p4.artifacts;
        icfg.get_principal        = server_imgedit_get_principal_cb;
        icfg.note_req_result      = server_imgedit_note_req_result_cb;
        icfg.host_user            = srv;
        icfg.include_tripi_stats  = srv->default_include_stats;
        if (opts->imgedit_resolve_override) {
            icfg.resolve_backend = opts->imgedit_resolve_override;
            icfg.release_backend = opts->imgedit_release_override;
            icfg.backend_user    = opts->imgedit_override_user;
        } else if ((srv->models && tripi_server_models_count_by_role(srv->models, TRIPI_MODEL_ROLE_IMAGE) > 0u) ||
                   opts->imgedit_registry != NULL) {
            icfg.resolve_backend = server_imgedit_resolve_backend;
            icfg.release_backend = server_imgedit_release_backend;
            icfg.backend_user    = srv;
            icfg.registry        = opts->imgedit_registry;
        }
        srv->imgedit_routes = tripi_server_imgedit_create(&icfg, err_buf, err_cap);
        if (!srv->imgedit_routes) return -1;
    }

    /* 5E-Audio: Whisper ASR & Kokoro-82M TTS (/v1/audio/{transcriptions,translations,speech}) */
    {
        if (opts->whisper_model_path && opts->whisper_model_path[0]) {
            TriPiWhisperLoadOptions wopts;
            tripi_whisper_load_options_default(&wopts);
            wopts.n_threads = opts->audio_threads;
            if (tripi_whisper_load(opts->whisper_model_path, &wopts,
                                   &srv->whisper, err_buf, err_cap) != TRIPI_AUDIO_OK) {
                return -1;
            }
        }
        if (opts->kokoro_model_path && opts->kokoro_model_path[0]) {
            TriPiKokoroLoadOptions kopts;
            tripi_kokoro_load_options_default(&kopts);
            kopts.voices_dir       = opts->kokoro_voices_dir;
            kopts.lexicon_override = opts->kokoro_lexicon_path;
            kopts.n_threads        = opts->audio_threads;
            if (tripi_kokoro_load(opts->kokoro_model_path, &kopts,
                                  &srv->kokoro, err_buf, err_cap) != TRIPI_AUDIO_OK) {
                return -1;
            }
        }
        TriPiAudioRoutesConfig acfg;
        tripi_server_audio_routes_config_default(&acfg);
        acfg.whisper         = srv->whisper;
        acfg.kokoro          = srv->kokoro;
        acfg.note_req_result = server_p4_note_req_result;
        acfg.host_ctx        = srv;
        srv->audio_routes = tripi_server_audio_routes_create(&acfg, err_buf, err_cap);
        if (!srv->audio_routes) return -1;
    }

    /* 5E-Video: Wan 2.1 1.3B T2V Async-First Video Routes (/v1/videos/generations*) */
    {
        TriPiVideoRouteConfig vcfg;
        tripi_server_video_config_default(&vcfg);
        vcfg.model_dir            = opts->wan21_model_dir;
        vcfg.output_dir           = opts->video_output_dir;
        vcfg.allow_ffmpeg_mux     = opts->allow_ffmpeg_mux;
        vcfg.n_threads            = opts->video_threads;
        vcfg.artifacts            = srv->p4.artifacts;
        vcfg.get_principal        = server_p4_get_principal;
        vcfg.note_req_result      = server_p4_note_req_result;
        vcfg.host_ctx             = srv;
        vcfg.backend_override     = opts->video_backend_override;
        vcfg.backend_override_ctx = opts->video_override_ctx;
        srv->video_routes = tripi_server_video_create(&vcfg, err_buf, err_cap);
        if (!srv->video_routes) return -1;
    }

    return 0;
}

static int server_p5_register_routes(ServerState *srv) {
    if (!srv) return -1;
    if (srv->ckpt_routes_inited) {
        if (tripi_server_ckpt_routes_register(&srv->router, &srv->ckpt_routes) != 0) return -1;
    }
    if (srv->imgedit_routes) {
        if (tripi_server_imgedit_register_routes(&srv->router, srv->imgedit_routes) != 0) return -1;
    }
    if (srv->audio_routes) {
        if (tripi_server_audio_routes_register(&srv->router, srv->audio_routes) != 0) return -1;
    }
    if (srv->video_routes) {
        if (tripi_server_video_register_routes(&srv->router, srv->video_routes) != 0) return -1;
    }
    return 0;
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

    /* T1 hybrid-state page cache (header defaults: bounded bytes + entries;
     * R3(b): cap single-tenant share to 50% when auth is enabled so one tenant cannot starve others,
     * and expire abandoned explicit leases after TRIPI_HYBRID_LEASE_TTL_MS (default 300000 ms; 0 disables)). */
    if (!srv->hybrid_cache) {
        size_t hc_max = (size_t)TRIPI_HYBRID_MAX_PAGE_BYTES;
        (void)tripi_hybrid_resolve_max_blob_bytes(&hc_max, NULL, 0u);
        srv->hybrid_cache = tripi_hybrid_cache_create(hc_max, 0u);
        if (!srv->hybrid_cache) return -1;
        if (tripi_auth_mode(&srv->auth) != TRIPI_AUTH_MODE_NONE) {
            tripi_hybrid_cache_set_tenant_limits(srv->hybrid_cache, hc_max / 2u, 32u);
        }
        uint64_t lease_ttl_ms = 300000ULL;
        const char *ttl_env = getenv("TRIPI_HYBRID_LEASE_TTL_MS");
        if (ttl_env && ttl_env[0] >= '0' && ttl_env[0] <= '9') {
            char *end = NULL;
            errno = 0;
            unsigned long long parsed = strtoull(ttl_env, &end, 10);
            if (errno == 0 && end != ttl_env && *end == '\0') {
                lease_ttl_ms = (uint64_t)parsed;
            }
        }
        tripi_hybrid_cache_set_lease_ttl_ms(srv->hybrid_cache, lease_ttl_ms);
    }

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
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/v1/recall/reindex",     false, TRIPI_HTTP_ROUTE_ADMIN,                              route_recall_reindex,         srv) != 0) return -1;
    /* MKKV page upload route accepts raw binary pages up to resolved max_blob (default 512 MiB,
     * env-overridable up to hard cap) plus base64 JSON wrapper overhead. */
    size_t mkkv_blob_cap = TRIPI_MKKV_MAX_BLOB_BYTES;
    (void)tripi_mkkv_resolve_max_blob_bytes(&mkkv_blob_cap, NULL, 0u);
    size_t mkkv_b64_cap = mkkv_blob_cap;
    if (mkkv_blob_cap <= (SIZE_MAX - 65536u) / 4u * 3u) {
        mkkv_b64_cap = ((mkkv_blob_cap + 2u) / 3u) * 4u + 65536u;
    } else {
        mkkv_b64_cap = SIZE_MAX;
    }
    if (mkkv_b64_cap < srv->max_body_bytes) mkkv_b64_cap = srv->max_body_bytes;
    if (tripi_http_router_add_conn_body(&srv->router, "POST", "/v1/mongrelkv/pages", false, TRIPI_HTTP_ROUTE_INFERENCE, mkkv_b64_cap, route_mkkv_page_put, srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "DELETE", "/v1/mongrelkv/pages/",      true,  TRIPI_HTTP_ROUTE_INFERENCE,                          route_mkkv_page_delete,       srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/v1/hybridstate/cascade/capture", false, TRIPI_HTTP_ROUTE_INFERENCE,                   route_hybrid_cascade_capture, srv) != 0) return -1;
    /* Hybrid-state page loads carry pages far larger than an ordinary JSON body, so they get
     * their own per-route cap: bounded by the 256 MiB transport ceiling and by the hybrid
     * cache byte cap. Every other route keeps the default (32 MiB) cap. */
    const size_t hs_load_cap = tripi_hybrid_route_max_body(
        srv->hybrid_cache ? tripi_hybrid_cache_max_bytes(srv->hybrid_cache) : 0u);
    if (tripi_http_router_add_conn_body(&srv->router, "POST", "/v1/hybridstate/cascade/load", false, TRIPI_HTTP_ROUTE_INFERENCE, hs_load_cap,          route_hybrid_cascade_load,    srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "DELETE", "/v1/hybridstate/cascade/pages/",  true,  TRIPI_HTTP_ROUTE_INFERENCE,                   route_hybrid_cascade_delete,  srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/v1/hybridstate/qwen4/capture",   false, TRIPI_HTTP_ROUTE_INFERENCE,                   route_hybrid_qwen4_capture,   srv) != 0) return -1;
    if (tripi_http_router_add_conn_body(&srv->router, "POST", "/v1/hybridstate/qwen4/load",   false, TRIPI_HTTP_ROUTE_INFERENCE, hs_load_cap,          route_hybrid_qwen4_load,      srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "DELETE", "/v1/hybridstate/qwen4/pages/",    true,  TRIPI_HTTP_ROUTE_INFERENCE,                   route_hybrid_qwen4_delete,    srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "DELETE", "/v1/memory/session",   false, TRIPI_HTTP_ROUTE_NONE,                               route_memory_session_delete,  srv) != 0) return -1;

    /* P4 llama-server convenience & FIM endpoints (/props, /slots, /tokenize, /detokenize, /infill) */
    if (tripi_http_router_add_conn(&srv->router, "GET",    "/props",                 false, TRIPI_HTTP_ROUTE_CONTROL,                            route_props,                  srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "GET",    "/slots",                 false, TRIPI_HTTP_ROUTE_METRICS | TRIPI_HTTP_ROUTE_CONTROL, route_slots,                  srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/tokenize",              false, TRIPI_HTTP_ROUTE_INFERENCE,                          route_tokenize,               srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/detokenize",            false, TRIPI_HTTP_ROUTE_INFERENCE,                          route_detokenize,             srv) != 0) return -1;
    if (tripi_http_router_add_conn(&srv->router, "POST",   "/infill",                false, TRIPI_HTTP_ROUTE_INFERENCE,                          route_infill,                 srv) != 0) return -1;

    /* P5 + P6 OpenAI Responses API (/v1/responses, GET/DELETE /v1/responses/{id}) */
    {
        TriPiResponsesBackend rbe;
        memset(&rbe, 0, sizeof(rbe));
        rbe.resolve_model  = responses_be_resolve_model;
        rbe.release_model  = responses_be_release_model;
        rbe.resolve_tenant = responses_be_resolve_tenant;
        rbe.exec_ops       = k_server_prompt_exec_ops;
        rbe.exec_ops_user  = srv;
        tripi_responses_ctx_init(&srv->responses_ctx, &srv->router.tp, &rbe, srv, srv->response_store);
        srv->responses_inited = true;
        if (tripi_http_router_add_conn(&srv->router, "POST",   "/v1/responses",  false, TRIPI_HTTP_ROUTE_INFERENCE, route_responses_post_p4,       srv) != 0 ||
            tripi_http_router_add_conn(&srv->router, "GET",    "/v1/responses/", true,  TRIPI_HTTP_ROUTE_INFERENCE, tripi_responses_handle_get,    &srv->responses_ctx) != 0 ||
            tripi_http_router_add_conn(&srv->router, "DELETE", "/v1/responses/", true,  TRIPI_HTTP_ROUTE_INFERENCE, tripi_responses_handle_delete, &srv->responses_ctx) != 0) {
            tripi_responses_ctx_destroy(&srv->responses_ctx);
            srv->responses_inited = false;
            return -1;
        }
    }

    /* P7 Anthropic Messages API (/v1/messages, /v1/messages/count_tokens) */
    {
        TriPiAnthropicBackend abe;
        memset(&abe, 0, sizeof(abe));
        abe.resolve_model    = anthropic_be_resolve_model;
        abe.release_model    = anthropic_be_release_model;
        abe.exec_ops         = &k_server_prompt_exec_ops;
        abe.exec_ops_user    = srv;
        abe.auth             = &srv->auth;
        abe.next_req_seq     = server_proto_next_req_seq;
        abe.header_hook      = anthropic_be_header_hook;
        abe.header_hook_user = srv;
        tripi_anthropic_ctx_init(&srv->anthropic_ctx, &srv->router.tp, &srv->router.limits, &abe, srv);
        srv->anthropic_inited = true;
        if (tripi_http_router_add_conn(&srv->router, "POST", "/v1/messages",              false, TRIPI_HTTP_ROUTE_INFERENCE, route_anthropic_post_p4, srv) != 0 ||
            tripi_http_router_add_conn(&srv->router, "POST", "/v1/messages/count_tokens", false, TRIPI_HTTP_ROUTE_INFERENCE, route_anthropic_post_p4, srv) != 0) {
            tripi_anthropic_ctx_destroy(&srv->anthropic_ctx);
            srv->anthropic_inited = false;
            return -1;
        }
    }

    /* P8 Gemini v1beta REST API (/v1beta/models/{model}:{generateContent,streamGenerateContent,countTokens}) */
    {
        TriPiGeminiBackend gbe;
        memset(&gbe, 0, sizeof(gbe));
        gbe.resolve_model    = gemini_be_resolve_model;
        gbe.release_model    = gemini_be_release_model;
        gbe.exec_ops         = &k_server_prompt_exec_ops;
        gbe.exec_ops_user    = srv;
        gbe.auth             = &srv->auth;
        gbe.next_req_seq     = server_proto_next_req_seq;
        gbe.header_hook      = gemini_be_header_hook;
        gbe.header_hook_user = srv;
        tripi_gemini_ctx_init(&srv->gemini_ctx, &srv->router.tp, &srv->router.limits, &gbe, srv);
        srv->gemini_inited = true;
        if (tripi_http_router_add_conn(&srv->router, "POST", "/v1beta/models/", true, TRIPI_HTTP_ROUTE_INFERENCE, route_gemini_post_p4, srv) != 0) {
            tripi_gemini_ctx_destroy(&srv->gemini_ctx);
            srv->gemini_inited = false;
            return -1;
        }
    }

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

    /* Phase 4B Modular Routes: Files/Batches/WebUI, Rerank/Migrate/Ollama-Hub/KV-Profile */
    server_p4_bind_host(srv);
    if (tripi_server_p4_register_files_and_webui_routes(&srv->router, &srv->p4) != 0) {
        tripi_ollama_ctx_destroy(&srv->ollama_ctx);
        return -1;
    }
    if (tripi_server_p4_register_embed_rerank_hub_routes(&srv->router, &srv->p4) != 0) {
        tripi_ollama_ctx_destroy(&srv->ollama_ctx);
        return -1;
    }

    /* Phase 5 Modular Routes: Checkpoint Transfer, Image Edits/Variations, Audio, Video */
    if (server_p5_register_routes(srv) != 0) {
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

static uint32_t server_factory_resolve_domains(const TriPiCatalogModelSpec *spec, void *user) {
    ServerState *srv = (ServerState *)user;
    if (!spec) return TRIPI_LEASE_DEV_CPU;
    if (spec->role == TRIPI_MODEL_ROLE_EMBED_STATIC ||
        spec->role == TRIPI_MODEL_ROLE_EMBED ||
        spec->role == TRIPI_MODEL_ROLE_RERANK) {
        return TRIPI_LEASE_DEV_CPU;
    }
    if (spec->device_policy == TRIPI_DEV_POLICY_CPU) return TRIPI_LEASE_DEV_CPU;

    const ServerFactoryCfg *fcfg = srv ? &srv->factory_cfg : NULL;

    /* Image generation roles (Anima vs Ideogram4) */
    if (fcfg) {
        bool is_i4_dir = (spec->model_path && tripi_i4_is_model_dir(spec->model_path));
        bool use_i4    = (spec->role == TRIPI_MODEL_ROLE_IMAGE &&
                          (strcmp(fcfg->image_backend, "ideogram4") == 0 ||
                           (strcmp(fcfg->image_backend, "auto") == 0 && is_i4_dir)));
        bool use_anima = (spec->role == TRIPI_MODEL_ROLE_IMAGE && !use_i4) ||
                         (fcfg->is_legacy_single && !is_i4_dir &&
                          (strcmp(fcfg->image_backend, "anima") == 0 ||
                           (strcmp(fcfg->image_backend, "auto") == 0 &&
                            spec->model_path && tripi_anima_is_model_dir(spec->model_path))));
        if (use_i4) {
            if (spec->device_policy == TRIPI_DEV_POLICY_GPU)   return TRIPI_LEASE_DEV_CPU | TRIPI_LEASE_DEV_GPU_AUX;
            if (spec->device_policy == TRIPI_DEV_POLICY_NPU)   return TRIPI_LEASE_DEV_CPU | TRIPI_LEASE_DEV_NPU;
            if (spec->device_policy == TRIPI_DEV_POLICY_ACCEL) return TRIPI_LEASE_DEV_CPU | TRIPI_LEASE_DEV_NPU | TRIPI_LEASE_DEV_GPU_AUX;
            return TRIPI_LEASE_DEV_CPU;
        }
        if (use_anima) {
            uint32_t d = TRIPI_LEASE_DEV_CPU;
            if (spec->device_policy == TRIPI_DEV_POLICY_NPU) {
                d |= TRIPI_LEASE_DEV_NPU;
            } else if (spec->device_policy == TRIPI_DEV_POLICY_GPU) {
                d |= TRIPI_LEASE_DEV_GPU_AUX;
            } else if (spec->device_policy == TRIPI_DEV_POLICY_ACCEL) {
                d |= TRIPI_LEASE_DEV_NPU | TRIPI_LEASE_DEV_GPU_AUX;
            } else {
                if (fcfg->anima_cfg.use_npu && spec->npu_policy != TRIPI_POLICY_OFF) {
                    d |= TRIPI_LEASE_DEV_NPU;
                }
                if (fcfg->anima_cfg.use_gpu && spec->gpu_head_policy != TRIPI_POLICY_OFF) {
                    d |= TRIPI_LEASE_DEV_GPU_AUX;
                }
            }
            return d;
        }
    }

    uint32_t d = tripi_model_spec_default_domains(spec);
    if (fcfg) {
        if (fcfg->is_legacy_single) {
            if (fcfg->legacy_eng_cfg.npu_policy == TRIPI_POLICY_OFF &&
                !(spec->explicit_mask & TRIPI_SPEC_EXP_NPU_POLICY)) {
                d &= ~TRIPI_LEASE_DEV_NPU;
            } else if (fcfg->legacy_eng_cfg.npu_policy == TRIPI_POLICY_ON &&
                       spec->device_policy != TRIPI_DEV_POLICY_GPU) {
                d |= TRIPI_LEASE_DEV_NPU;
            }
            if (fcfg->legacy_eng_cfg.gpu_head_policy == TRIPI_POLICY_OFF &&
                fcfg->legacy_eng_cfg.gpu_head_frac <= 0.0f &&
                !(spec->explicit_mask & (TRIPI_SPEC_EXP_GPU_HEAD_POLICY | TRIPI_SPEC_EXP_GPU_HEAD_FRAC))) {
                d &= ~TRIPI_LEASE_DEV_GPU_HEAD;
            } else if ((fcfg->legacy_eng_cfg.gpu_head_policy == TRIPI_POLICY_ON ||
                        fcfg->legacy_eng_cfg.gpu_head_frac > 0.0f) &&
                       spec->device_policy != TRIPI_DEV_POLICY_NPU) {
                d |= TRIPI_LEASE_DEV_GPU_HEAD;
            }
            if (fcfg->legacy_eng_cfg.gpu_shared_policy == TRIPI_POLICY_ON &&
                spec->device_policy != TRIPI_DEV_POLICY_NPU) {
                d |= TRIPI_LEASE_DEV_GPU_SHARED;
            }
        }
        if ((spec->mmproj_path && spec->mmproj_path[0]) || spec->role == TRIPI_MODEL_ROLE_VISION) {
            if (fcfg->use_vpu) d |= TRIPI_LEASE_DEV_VPU;
            /* Finite auto (< 0) may still resolve to a Mali split for non-BF16 mmproj; non-finite fails closed. */
            if (isfinite(fcfg->vis_gfrac) && (fcfg->vis_gfrac > 0.0f || fcfg->vis_gfrac < 0.0f) &&
                spec->device_policy != TRIPI_DEV_POLICY_NPU) {
                d |= TRIPI_LEASE_DEV_GPU_VISION;
            }
        }
    }

    if (spec->device_policy == TRIPI_DEV_POLICY_NPU) {
        d &= ~TRIPI_LEASE_DEV_GPU_MASK;
        d |= TRIPI_LEASE_DEV_NPU;
    } else if (spec->device_policy == TRIPI_DEV_POLICY_GPU) {
        d &= ~TRIPI_LEASE_DEV_NPU;
        if ((d & TRIPI_LEASE_DEV_CLASS_GPU_MASK) == 0u) d |= TRIPI_LEASE_DEV_GPU_HEAD;
    }
    return d | TRIPI_LEASE_DEV_CPU;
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

    /* Role: 4.2 (V2+V3+V4) Contextual LLM or bidirectional BERT/XLM-R embedding provider */
    if (spec->role == TRIPI_MODEL_ROLE_EMBED) {
        return tripi_server_p4_factory_load_embed(spec, srv->models, rt, out_actual_bytes, err_buf, err_cap);
    }

    /* Role: 4.2 (V5) Cross-encoder or causal yes/no reranker */
    if (spec->role == TRIPI_MODEL_ROLE_RERANK) {
        return tripi_server_p4_factory_load_rerank(spec, rt, out_actual_bytes, err_buf, err_cap);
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
        if (spec->device_policy == TRIPI_DEV_POLICY_CPU || spec->npu_policy == TRIPI_POLICY_OFF ||
            (rt->reserved_domains != 0u && (rt->reserved_domains & TRIPI_LEASE_DEV_NPU) == 0u)) {
            rt->anima_default_cfg.use_npu = false;
        }
        if (spec->device_policy == TRIPI_DEV_POLICY_CPU || spec->gpu_head_policy == TRIPI_POLICY_OFF ||
            (rt->reserved_domains != 0u && (rt->reserved_domains & TRIPI_LEASE_DEV_GPU_MASK) == 0u)) {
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

    /* Enforce device_policy and effective leased domains (CPU / fallback MUST never touch unleased hardware!) */
    bool deny_npu = (spec->device_policy == TRIPI_DEV_POLICY_CPU ||
                     spec->device_policy == TRIPI_DEV_POLICY_GPU ||
                     (rt->reserved_domains != 0u && (rt->reserved_domains & TRIPI_LEASE_DEV_NPU) == 0u));
    bool deny_gpu = (spec->device_policy == TRIPI_DEV_POLICY_CPU ||
                     spec->device_policy == TRIPI_DEV_POLICY_NPU ||
                     (rt->reserved_domains != 0u && (rt->reserved_domains & TRIPI_LEASE_DEV_GPU_MASK) == 0u));
    if (deny_npu) {
        ecfg.npu_policy        = TRIPI_POLICY_OFF;
        ecfg.npu_cache_dir     = NULL;
        ecfg.eager_npu         = 0;
    } else if (spec->device_policy == TRIPI_DEV_POLICY_NPU && ecfg.npu_policy == TRIPI_POLICY_AUTO) {
        ecfg.npu_policy        = TRIPI_POLICY_ON;
    }
    if (deny_gpu) {
        ecfg.gpu_head_policy   = TRIPI_POLICY_OFF;
        ecfg.gpu_shared_policy = TRIPI_POLICY_OFF;
        ecfg.gpu_head_frac     = 0.0f;
    } else if (spec->device_policy == TRIPI_DEV_POLICY_GPU && ecfg.gpu_head_policy == TRIPI_POLICY_AUTO) {
        ecfg.gpu_head_policy   = TRIPI_POLICY_ON;
    }

    TriPiEnginePhaseThreads phase_thr = {
        .prefill_threads = spec->prefill_threads,
        .decode_threads  = spec->decode_threads,
    };
    rt->eng = (phase_thr.prefill_threads > 0 || phase_thr.decode_threads > 0)
            ? tripi_engine_create_ex(&ecfg, &phase_thr)
            : tripi_engine_create(&ecfg);
    if (!rt->eng) {
        snprintf(err_buf, err_cap, "failed to initialize engine for model '%s' (%s)",
                 spec->id, spec->model_path);
        return -1;
    }
    rt->tok = tripi_engine_tokenizer(rt->eng);
    tripi_engine_info(rt->eng, &rt->info);
    tripi_engine_get_phase_threads(rt->eng, &rt->prefill_threads, &rt->decode_threads);
    server_compute_adapter_digest(&ecfg, rt->adapter_digest);
    rt->supports_mkkv = tripi_engine_info_supports_mkkv(&rt->info);

    if (spec->mmproj_path && spec->mmproj_path[0]) {
        char merr[256] = {0};
        int eff_vpu = fcfg->use_vpu;
        float eff_vis_gfrac = fcfg->vis_gfrac;
        if (rt->reserved_domains != 0u) {
            if ((rt->reserved_domains & TRIPI_LEASE_DEV_VPU) == 0u) eff_vpu = 0;
            if ((rt->reserved_domains & TRIPI_LEASE_DEV_GPU_VISION) == 0u) eff_vis_gfrac = 0.0f;
        }
        rt->mm = tripi_mm_open(spec->mmproj_path, NULL, ecfg.spv_dir,
                               eff_vpu, fcfg->vpu_dev,
                               ecfg.n_threads > 0 ? ecfg.n_threads : 8,
                               eff_vis_gfrac, fcfg->vis_gmode, fcfg->vis_size,
                               merr, sizeof(merr));
        if (!rt->mm) {
            snprintf(err_buf, err_cap, "failed to initialize mmproj %s: %s", spec->mmproj_path, merr);
            tripi_engine_destroy(rt->eng);
            rt->eng = NULL;
            rt->tok = NULL;
            return -1;
        }
        if (fcfg->no_vision_cache && tripi_mm_set_vision_cache_enabled) {
            tripi_mm_set_vision_cache_enabled(rt->mm, false);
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
    tripi_server_p4_factory_destroy_embed_rerank(rt);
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
    /* Stop P4B background batch workers & Phase 5 workers BEFORE cancelling/destroying
     * models or artifacts so no worker thread can touch destroyed state. */
    server_p5_shutdown(srv);
    tripi_server_p4_files_stop_workers(&srv->p4);
    if (srv->models) {
        tripi_server_models_cancel_all_active(srv->models, "shutdown");
    }
    tripi_lifecycle_uninstall_signal_handlers(&srv->lifecycle);
    if (router_inited) {
        tripi_ollama_ctx_destroy(&srv->ollama_ctx);
    }
    if (srv->gemini_inited) {
        tripi_gemini_ctx_destroy(&srv->gemini_ctx);
        srv->gemini_inited = false;
    }
    if (srv->anthropic_inited) {
        tripi_anthropic_ctx_destroy(&srv->anthropic_ctx);
        srv->anthropic_inited = false;
    }
    if (srv->responses_inited) {
        tripi_responses_ctx_destroy(&srv->responses_ctx);
        srv->responses_inited = false;
    }
    if (srv->response_store) {
        tripi_response_store_close(srv->response_store);
        srv->response_store = NULL;
    }
    if (srv->models) {
        tripi_server_models_destroy(srv->models);
        srv->models = NULL;
    }
    tripi_server_p4_ollama_hub_shutdown(&srv->p4);
    tripi_server_p4_files_shutdown(&srv->p4);
    tripi_server_p4_media_pdf_shutdown(&srv->p4);
    tripi_server_p4_kv_shutdown(&srv->p4);
    if (srv->lora_registry) {
        tripi_lora_registry_destroy(srv->lora_registry);
        srv->lora_registry = NULL;
    }
    if (srv->tls_ctx) {
        tripi_tls_ctx_begin_shutdown(srv->tls_ctx);
        (void)tripi_tls_ctx_wait_drain(srv->tls_ctx, 5000u);
        tripi_tls_ctx_destroy(srv->tls_ctx);
        srv->tls_ctx = NULL;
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
    if (srv->hybrid_cache) {
        tripi_hybrid_cache_destroy(srv->hybrid_cache);
        srv->hybrid_cache = NULL;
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
    if (srv->conn_pool) {
        tripi_http_conn_pool_destroy(srv->conn_pool);
        srv->conn_pool = NULL;
    }
    tripi_lifecycle_destroy(&srv->lifecycle);
    pthread_mutex_destroy(&srv->stat_mu);
}

static void server_register_known_metric_routes(TriPiMetrics *metrics) {
    if (!metrics) return;
    static const char *const k_known_routes[] = {
        "/health", "/ready", "/metrics", "/metrics/prometheus",
        "/props", "/slots", "/tokenize", "/detokenize", "/infill",
        "/v1/models", "/v1/models/*", "/v1/chat/completions", "/v1/completions",
        "/v1/responses", "/v1/responses/*",
        "/v1/messages", "/v1/messages/count_tokens",
        "/v1beta/models/*",
        "/v1/embeddings", "/embedding",
        "/v1/rerank", "/rerank",
        "/v1/files", "/v1/files/*",
        "/v1/batches", "/v1/batches/*",
        "/v1/images/generations", "/v1/images/edits", "/v1/images/variations",
        "/v1/audio/transcriptions", "/v1/audio/translations", "/v1/audio/speech",
        "/v1/videos/generations", "/v1/videos/generations/*",
        "/v1/internal/checkpoints/export", "/v1/internal/checkpoints/import",
        "/v1/detect",
        "/v1/recall/ingest", "/v1/recall/query", "/v1/recall/compress",
        "/v1/recall/range", "/v1/recall/reindex",
        "/v1/mongrelkv/pages", "/v1/mongrelkv/pages/*",
        "/v1/hybridstate/cascade/capture", "/v1/hybridstate/cascade/load",
        "/v1/hybridstate/cascade/pages/*",
        "/v1/hybridstate/qwen4/capture", "/v1/hybridstate/qwen4/load",
        "/v1/hybridstate/qwen4/pages/*",
        "/v1/memory/session",
        "/v1/admin/drain", "/v1/admin/resume", "/v1/admin/models/*",
        "/v1/admin/recall/migrate", "/v1/admin/kv-profile",
        "/api/version", "/api/tags", "/api/ps", "/api/show",
        "/api/generate", "/api/chat", "/api/embed", "/api/embeddings",
        "/api/blobs/*", "/api/create", "/api/copy", "/api/delete", "/api/pull", "/api/push"
    };
    for (size_t ri = 0; ri < sizeof(k_known_routes) / sizeof(k_known_routes[0]); ri++) {
        (void)tripi_metrics_register_route(metrics, k_known_routes[ri]);
    }
}

/* ============================================================================
 * Reusable TriPiServerApp Library API (Host E2E & Embedded Server Harness)
 * ============================================================================ */

struct TriPiServerApp {
    ServerState           srv;
    TriPiHttpServerConfig http_cfg;
    char                  host[128];
    int                   port_hint;
    int                   listen_fd;
    uint16_t              bound_port;
    bool                  router_inited;
    bool                  pin_workers;
    int                   poll_interval_ms;
    pthread_t             serve_thread;
    bool                  serve_thread_started;
};

static void app_set_err(char *err_buf, size_t err_cap, const char *msg) {
    if (err_buf && err_cap > 0u) {
        snprintf(err_buf, err_cap, "%s", msg ? msg : "unknown error");
    }
}

void tripi_server_app_config_default(TriPiServerAppConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->host                   = "127.0.0.1";
    cfg->port                   = 0;
    tripi_tls_config_default(&cfg->tls_cfg);
    tripi_http_server_config_default(&cfg->http_cfg);
    cfg->max_body_bytes         = 32u * 1024u * 1024u;
    cfg->shutdown_grace_ms      = TRIPI_LIFECYCLE_DEFAULT_GRACE_MS;
    cfg->model_drain_timeout_ms = TRIPI_MM_DEFAULT_DRAIN_TIMEOUT_MS;
    cfg->tool_parser            = TRIPI_TOOL_PARSER_AUTO;
    cfg->recall_arbiter_mode    = TRIPI_RECALL_ARBITER_OFF;
    cfg->ctx_overflow_mode      = TRIPI_CTX_OVERFLOW_REJECT;
    tripi_fanout_policy_default(&cfg->fanout_policy);
    tripi_episodic_config_default(&cfg->episodic_cfg);
    cfg->mkkv_route_mode        = TRIPI_MKKV_ROUTE_MODE_OFF;
    cfg->lora_memory_scale      = 1.0f;
    cfg->lora_plain_scale       = 1.0f;
    cfg->recall_top_k           = 4;
    cfg->recall_min_score       = TRIPI_RECALL_DEFAULT_MIN_SCORE;
    cfg->preload_models         = true;
    cfg->install_signal_handlers = false;
    cfg->pin_workers            = false;
    cfg->poll_interval_ms       = 50;
    tripi_pdf_config_default(&cfg->pdf_cfg);
}

int tripi_server_app_init(TriPiServerApp **out_app,
                          const TriPiServerAppConfig *cfg,
                          char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!out_app || !cfg) {
        app_set_err(err_buf, err_cap, "invalid arguments to tripi_server_app_init");
        return -1;
    }
    *out_app = NULL;

    TriPiServerApp *app = (TriPiServerApp *)calloc(1u, sizeof(TriPiServerApp));
    if (!app) {
        app_set_err(err_buf, err_cap, "out of memory allocating TriPiServerApp");
        return -1;
    }
    app->listen_fd        = -1;
    app->http_cfg         = cfg->http_cfg;
    if (app->http_cfg.max_requests_per_conn == 0u) {
        tripi_http_server_config_default(&app->http_cfg);
    }
    snprintf(app->host, sizeof(app->host), "%s",
             (cfg->host && cfg->host[0]) ? cfg->host : "127.0.0.1");
    app->port_hint        = cfg->port;
    app->pin_workers      = cfg->pin_workers;
    app->poll_interval_ms = (cfg->poll_interval_ms > 0) ? cfg->poll_interval_ms : 50;

    ServerState *srv = &app->srv;
    srv->ctx_overflow_mode         = cfg->ctx_overflow_mode;
    srv->fanout_policy             = cfg->fanout_policy;
    if (srv->fanout_policy.max_n <= 0) {
        tripi_fanout_policy_default(&srv->fanout_policy);
    }
    srv->model_drain_timeout_ms    = cfg->model_drain_timeout_ms;
    srv->episodic_cfg              = cfg->episodic_cfg;
    srv->mkkv_route_mode           = cfg->mkkv_route_mode;
    srv->recall_top_k              = (cfg->recall_top_k > 0) ? cfg->recall_top_k : 4;
    srv->recall_auto               = cfg->recall_auto;
    srv->recall_min_score          = cfg->recall_min_score;
    srv->recall_min_score_explicit = cfg->recall_min_score_explicit;
    srv->recall_corpus_stats       = cfg->recall_corpus_stats;
    srv->recall_bm25               = cfg->recall_bm25;
    srv->recall_arbiter_mode       = cfg->recall_arbiter_mode;
    srv->tool_parser               = cfg->tool_parser;
    srv->default_include_stats     = cfg->default_include_stats;
    srv->lora_memory_scale         = cfg->lora_memory_scale;
    srv->lora_plain_scale          = cfg->lora_plain_scale;
    srv->lora_routing_configured   = cfg->lora_routing_configured;
    srv->max_body_bytes            = cfg->max_body_bytes > 0u ? cfg->max_body_bytes : (32u * 1024u * 1024u);
    srv->start_time                = tripi_mono_sec();
    pthread_mutex_init(&srv->stat_mu, NULL);
    tripi_engine_config_default(&srv->factory_cfg.legacy_eng_cfg);
    tripi_gen_params_default(&srv->factory_cfg.legacy_gp);
    tripi_scheduler_config_default(&srv->factory_cfg.legacy_scfg);
    tripi_anima_config_default(&srv->factory_cfg.anima_cfg);
    tripi_i4_gen_config_preset(&srv->factory_cfg.i4_cfg, TRIPI_I4_PRESET_DEFAULT_20);
    snprintf(srv->factory_cfg.image_backend, sizeof(srv->factory_cfg.image_backend), "auto");

    if (cfg->model_fingerprint && cfg->model_fingerprint[0]) {
        if (!server_hybrid_parse_fp_arg(cfg->model_fingerprint, srv->model_fingerprint)) {
            app_set_err(err_buf, err_cap, "model_fingerprint must be 64 hexadecimal SHA-256 characters");
            goto fail;
        }
        srv->has_model_fingerprint = true;
    }
    if (cfg->tokenizer_fingerprint && cfg->tokenizer_fingerprint[0]) {
        if (!server_hybrid_parse_fp_arg(cfg->tokenizer_fingerprint, srv->tokenizer_fingerprint)) {
            app_set_err(err_buf, err_cap, "tokenizer_fingerprint must be 64 hexadecimal SHA-256 characters");
            goto fail;
        }
        srv->has_tokenizer_fingerprint = true;
    }

    if (cfg->prefix_index_dir && cfg->prefix_index_dir[0]) {
        if (strlen(cfg->prefix_index_dir) >= sizeof(srv->prefix_index_dir)) {
            app_set_err(err_buf, err_cap, "prefix_index_dir exceeds maximum length");
            goto fail;
        }
        snprintf(srv->prefix_index_dir, sizeof(srv->prefix_index_dir), "%s", cfg->prefix_index_dir);
    }

    /* Auth / CORS / Admin */
    {
        char auth_err[256] = {0};
        int arc = 0;
        if (cfg->auth_config_path || cfg->api_key || !cfg->ignore_env_auth) {
            arc = tripi_auth_init_from_cli_or_env(&srv->auth, cfg->auth_config_path, cfg->api_key,
                                                  auth_err, sizeof(auth_err));
        } else {
            arc = tripi_auth_init_none(&srv->auth, auth_err, sizeof(auth_err));
        }
        if (arc != 0) {
            app_set_err(err_buf, err_cap, auth_err[0] ? auth_err : "auth initialization failed");
            goto fail;
        }
        srv->auth_initialized = true;
        if (cfg->enable_admin) {
            (void)tripi_auth_set_admin_enabled(&srv->auth, true);
        }
        if (cfg->cors_cfg) {
            if (tripi_auth_set_cors(&srv->auth, cfg->cors_cfg, auth_err, sizeof(auth_err)) != 0) {
                app_set_err(err_buf, err_cap, auth_err[0] ? auth_err : "CORS configuration invalid");
                goto fail;
            }
            srv->cors_configured = true;
        }
    }

    srv->conn_pool = tripi_http_conn_pool_create(&app->http_cfg);
    if (!srv->conn_pool) {
        app_set_err(err_buf, err_cap, "failed to initialize HTTP connection pool");
        goto fail;
    }

    /* Optional native TLS */
    if (tripi_tls_config_is_enabled(&cfg->tls_cfg)) {
        TriPiTlsError terr = TRIPI_TLS_OK;
        char tmsg[256] = {0};
        srv->tls_ctx = tripi_tls_ctx_create(&cfg->tls_cfg, &terr, tmsg, sizeof(tmsg));
        if (!srv->tls_ctx) {
            if (err_buf && err_cap > 0u) {
                snprintf(err_buf, err_cap, "TLS init failed (%s): %s",
                         tripi_tls_error_str(terr), tmsg[0] ? tmsg : "invalid TLS config");
            }
            goto fail;
        }
    }

    /* Optional LoRA registry */
    if (cfg->lora_registry_path && cfg->lora_registry_path[0]) {
        char lerr[256] = {0};
        srv->lora_registry = server_load_lora_registry_file(cfg->lora_registry_path, lerr, sizeof(lerr));
        if (!srv->lora_registry) {
            app_set_err(err_buf, err_cap, lerr[0] ? lerr : "failed to load LoRA registry");
            goto fail;
        }
    }

    /* Optional durable /v1/responses continuation store */
    if (cfg->response_store_dir && cfg->response_store_dir[0]) {
        TriPiResponseStoreConfig rscfg;
        tripi_response_store_config_default(&rscfg);
        rscfg.enabled = true;
        snprintf(rscfg.dir, sizeof(rscfg.dir), "%.*s",
                 (int)(sizeof(rscfg.dir) - 1u), cfg->response_store_dir);
        if (cfg->response_store_ttl_sec > 0) {
            rscfg.ttl_sec = cfg->response_store_ttl_sec;
        }
        char rerr[256] = {0};
        if (tripi_response_store_config_validate(&rscfg, rerr, sizeof(rerr)) != 0) {
            app_set_err(err_buf, err_cap, rerr[0] ? rerr : "invalid response store config");
            goto fail;
        }
        srv->response_store = tripi_response_store_open(&rscfg, rerr, sizeof(rerr));
        if (!srv->response_store) {
            app_set_err(err_buf, err_cap, rerr[0] ? rerr : "failed to open response store");
            goto fail;
        }
    }

    /* Recall arbiter */
    {
        TriPiRecallArbiterConfig arb_cfg;
        tripi_recall_arbiter_config_default(&arb_cfg);
        arb_cfg.mode                   = srv->recall_arbiter_mode;
        arb_cfg.explicit_min_score     = srv->recall_min_score;
        arb_cfg.explicit_min_score_set = srv->recall_min_score_explicit;
        srv->arbiter = tripi_recall_arbiter_create(&arb_cfg);
        if (!srv->arbiter) {
            app_set_err(err_buf, err_cap, "failed to initialize recall arbiter");
            goto fail;
        }
    }

    /* Metrics registry */
    {
        TriPiMetricsConfig mcfg;
        tripi_metrics_config_default(&mcfg);
        srv->metrics = tripi_metrics_create(&mcfg);
        if (!srv->metrics) {
            app_set_err(err_buf, err_cap, "failed to initialize metrics registry");
            goto fail;
        }
        server_register_known_metric_routes(srv->metrics);
    }

    /* Lifecycle state machine */
    if (tripi_lifecycle_init(&srv->lifecycle, cfg->shutdown_grace_ms) != 0) {
        app_set_err(err_buf, err_cap, "failed to initialize server lifecycle");
        goto fail;
    }
    if (cfg->install_signal_handlers &&
        tripi_lifecycle_install_signal_handlers(&srv->lifecycle) != 0) {
        app_set_err(err_buf, err_cap, "failed to install server signal handlers");
        goto fail;
    }

    /* Model catalog & injectable backend factory */
    TriPiModelCatalog parsed_cat;
    bool free_parsed_cat = false;
    const TriPiModelCatalog *use_cat = cfg->catalog;
    if (!use_cat) {
        if (!cfg->models_catalog_path || !cfg->models_catalog_path[0]) {
            app_set_err(err_buf, err_cap, "TriPiServerAppConfig requires catalog or models_catalog_path");
            goto fail;
        }
        tripi_model_catalog_init(&parsed_cat);
        char cat_err[256] = {0};
        if (tripi_model_catalog_parse_file(cfg->models_catalog_path, &parsed_cat,
                                           cat_err, sizeof(cat_err)) != 0) {
            app_set_err(err_buf, err_cap, cat_err[0] ? cat_err : "failed to parse model catalog");
            goto fail;
        }
        use_cat = &parsed_cat;
        free_parsed_cat = true;
    }

    TriPiServerRuntimeFactory factory;
    memset(&factory, 0, sizeof(factory));
    if (cfg->backend_factory && cfg->backend_factory->load_backend) {
        factory.load_backend        = cfg->backend_factory->load_backend;
        factory.destroy_aux         = cfg->backend_factory->destroy_aux;
        factory.destroy_engine      = cfg->backend_factory->destroy_engine;
        factory.probe_ram           = cfg->backend_factory->probe_ram;
        factory.device_reserve      = cfg->backend_factory->device_reserve;
        factory.device_release      = cfg->backend_factory->device_release;
        factory.on_teardown_event   = cfg->backend_factory->on_teardown_event;
        factory.customize_sched_cfg = cfg->backend_factory->customize_sched_cfg;
        factory.get_spec_gate_stats = cfg->backend_factory->get_spec_gate_stats;
        factory.user                = cfg->backend_factory->user;
    } else {
        factory.load_backend        = server_factory_load_backend;
        factory.destroy_aux         = server_factory_destroy_aux;
        factory.destroy_engine      = server_factory_destroy_engine;
        factory.resolve_domains     = server_factory_resolve_domains;
        factory.customize_sched_cfg = server_factory_customize_sched_cfg;
        factory.get_spec_gate_stats = server_factory_get_spec_gate_stats;
        factory.user                = srv;
    }

    TriPiServerModelsConfig smcfg;
    tripi_server_models_config_default(&smcfg);
    smcfg.mgr_cfg.server_headroom_bytes     = cfg->server_headroom_bytes;
    smcfg.mgr_cfg.default_drain_timeout_ms  = cfg->model_drain_timeout_ms;
    smcfg.mgr_cfg.shutdown_drain_timeout_ms = cfg->model_drain_timeout_ms;
    smcfg.default_tool_parser               = cfg->tool_parser;

    char mm_err[256] = {0};
    srv->models = tripi_server_models_create(use_cat, &factory, &smcfg, mm_err, sizeof(mm_err));
    if (free_parsed_cat) tripi_model_catalog_free(&parsed_cat);
    if (!srv->models) {
        app_set_err(err_buf, err_cap, mm_err[0] ? mm_err : "failed to create model manager");
        goto fail;
    }
    tripi_server_models_register_all_metrics(srv->models, srv->metrics);

    if (cfg->preload_models) {
        if (tripi_server_models_preload(srv->models, mm_err, sizeof(mm_err)) != TRIPI_MM_OK) {
            app_set_err(err_buf, err_cap, mm_err[0] ? mm_err : "model preload failed");
            goto fail;
        }
    }

    srv->archive = tripi_tool_archive_create(256u, 32u * 1024u * 1024u, 2400u, 1200u);

    if (cfg->recall_index_dir && cfg->recall_index_dir[0]) {
        snprintf(srv->recall_index_dir, sizeof(srv->recall_index_dir), "%s", cfg->recall_index_dir);
    }
    if (cfg->recall_dir && cfg->recall_dir[0]) {
        snprintf(srv->p4.recall_dir, sizeof(srv->p4.recall_dir), "%s", cfg->recall_dir);
        srv->recall = tripi_recall_store_open_ex(
            cfg->recall_dir, NULL, cfg->recall_mongrel_lib_path,
            cfg->recall_overwrite, cfg->recall_embed_dim, cfg->recall_embed_gguf);
        if (!srv->recall) {
            app_set_err(err_buf, err_cap, "failed to open recall store");
            goto fail;
        }
        if (srv->recall_corpus_stats) {
            if (tripi_recall_store_set_corpus_stats(srv->recall, true) != 0) {
                app_set_err(err_buf, err_cap, "failed to enable --recall-corpus-stats on recall store");
                goto fail;
            }
        }
        if (srv->recall_bm25) {
            if (tripi_recall_store_set_bm25(srv->recall, true) != 0) {
                app_set_err(err_buf, err_cap, "failed to enable --recall-bm25 on recall store (requires MongrelDB 0.71.0+ store with bm25_idx)");
                goto fail;
            }
        }
    }

    if (srv->episodic_cfg.enabled) {
        TriPiEpisodicBackendOps ep_ops;
        memset(&ep_ops, 0, sizeof(ep_ops));
        ep_ops.recall_store = srv->recall;
        ep_ops.tool_archive = srv->archive;
        char ep_err[256] = {0};
        srv->episodic = tripi_episodic_archive_create(&srv->episodic_cfg, &ep_ops,
                                                      ep_err, sizeof(ep_err));
        if (!srv->episodic) {
            app_set_err(err_buf, err_cap, ep_err[0] ? ep_err : "failed to initialize episodic archive");
            goto fail;
        }
    }

    if (srv->mkkv_route_mode != TRIPI_MKKV_ROUTE_MODE_OFF) {
        TriPiMkkvRouteConfig mrcfg;
        tripi_mkkv_route_config_default(&mrcfg);
        mrcfg.mode = srv->mkkv_route_mode;
        srv->mkkv_router = tripi_mkkv_router_create(&mrcfg);
        if (!srv->mkkv_router) {
            app_set_err(err_buf, err_cap, "failed to initialize MKKV router");
            goto fail;
        }
    }

    /* Phase 4B Subsystems (all default OFF; fail closed on invalid opt-in config) */
    server_p4_bind_host(srv);
    {
        char p4_err[256] = {0};
        if (tripi_server_p4_kv_init(&srv->p4) != 0) {
            app_set_err(err_buf, err_cap, "failed to initialize KV profile telemetry");
            goto fail;
        }
        if (tripi_server_p4_media_pdf_init(
                &srv->p4,
                cfg->allow_remote_media,
                cfg->remote_media_allowed_origins,
                cfg->n_remote_media_allowed_origins,
                cfg->media_fetch_cfg_override,
                cfg->enable_pdf,
                &cfg->pdf_cfg,
                p4_err, sizeof(p4_err)) != 0) {
            app_set_err(err_buf, err_cap, p4_err[0] ? p4_err : "media/PDF init failed");
            goto fail;
        }
        if (tripi_server_p4_files_init(
                &srv->p4,
                cfg->artifacts_dir,
                cfg->artifacts_max_file_bytes,
                cfg->artifacts_quota_bytes,
                cfg->artifacts_cross_tenant_404,
                cfg->enable_webui,
                cfg->webui_dir,
                p4_err, sizeof(p4_err)) != 0) {
            app_set_err(err_buf, err_cap, p4_err[0] ? p4_err : "artifacts/WebUI init failed");
            goto fail;
        }
        if (tripi_server_p4_ollama_hub_init(
                &srv->p4,
                cfg->enable_ollama_hub,
                cfg->ollama_hub_dir,
                cfg->ollama_hub_allow_remote,
                cfg->ollama_hub_allow_push,
                cfg->ollama_hub_allowed_hosts,
                cfg->n_ollama_hub_allowed_hosts,
                cfg->ollama_hub_remote_override,
                p4_err, sizeof(p4_err)) != 0) {
            app_set_err(err_buf, err_cap, p4_err[0] ? p4_err : "Ollama Hub init failed");
            goto fail;
        }
    }

    /* Phase 5 Subsystems (5B Checkpoint Transfer, 5C Image Edits, 5E Audio & Video) */
    {
        ServerP5InitOpts p5;
        memset(&p5, 0, sizeof(p5));
        p5.enable_ckpt_transfer     = cfg->enable_ckpt_transfer;
        p5.ckpt_peer_id             = cfg->ckpt_peer_id;
        p5.ckpt_hmac_secret         = cfg->ckpt_hmac_secret;
        p5.ckpt_hmac_secret_len     = cfg->ckpt_hmac_secret_len;
        p5.ckpt_allowed_source_peer = cfg->ckpt_allowed_source_peer;
        p5.ckpt_export_override     = cfg->ckpt_export_override;
        p5.ckpt_import_override     = cfg->ckpt_import_override;
        p5.ckpt_override_user       = cfg->ckpt_override_user;
        p5.imgedit_registry         = cfg->imgedit_registry;
        p5.imgedit_resolve_override = cfg->imgedit_resolve_override;
        p5.imgedit_release_override = cfg->imgedit_release_override;
        p5.imgedit_override_user    = cfg->imgedit_override_user;
        p5.whisper_model_path       = cfg->whisper_model_path;
        p5.kokoro_model_path        = cfg->kokoro_model_path;
        p5.kokoro_voices_dir        = cfg->kokoro_voices_dir;
        p5.kokoro_lexicon_path      = cfg->kokoro_lexicon_path;
        p5.audio_threads            = cfg->audio_threads;
        p5.wan21_model_dir          = cfg->wan21_model_dir;
        p5.video_output_dir         = cfg->video_output_dir;
        p5.allow_ffmpeg_mux         = cfg->allow_ffmpeg_mux;
        p5.video_threads            = cfg->video_threads;
        p5.video_backend_override   = cfg->video_backend_override;
        p5.video_override_ctx       = cfg->video_override_ctx;
        char p5_err[256] = {0};
        if (server_p5_init(srv, &p5, p5_err, sizeof(p5_err)) != 0) {
            app_set_err(err_buf, err_cap, p5_err[0] ? p5_err : "Phase 5 subsystem init failed");
            goto fail;
        }
    }

    *out_app = app;
    return 0;

fail:
    server_cleanup_resources(srv, false);
    free(app);
    return -1;
}

int tripi_server_app_register_routes(TriPiServerApp *app) {
    if (!app) return -1;
    if (app->router_inited) return 0;
    if (server_init_router(&app->srv) != 0) {
        return -1;
    }
    tripi_http_router_set_server_config(&app->srv.router, &app->http_cfg);
    app->router_inited = true;
    return 0;
}

int tripi_server_app_bind(TriPiServerApp *app,
                          const char *host,
                          int port,
                          uint16_t *out_port,
                          char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!app) {
        app_set_err(err_buf, err_cap, "NULL TriPiServerApp");
        return -1;
    }
    if (port < 0 || port > 65535) {
        app_set_err(err_buf, err_cap, "port must be in [0, 65535]");
        return -1;
    }
    if (!app->router_inited && tripi_server_app_register_routes(app) != 0) {
        app_set_err(err_buf, err_cap, "HTTP route registration failed");
        return -1;
    }
    if (app->listen_fd >= 0) {
        if (out_port) *out_port = app->bound_port;
        return 0;
    }

    const char *bind_host = (host && host[0]) ? host : "127.0.0.1";
    int lfd = -1;
    uint16_t actual_port = 0u;
    if (server_bind_listen_socket(bind_host, port, &lfd, &actual_port,
                                  NULL, 0u, NULL, err_buf, err_cap) != 0) {
        return -1;
    }

    app->listen_fd  = lfd;
    app->bound_port = actual_port;
    if (out_port) *out_port = app->bound_port;

    TriPiServerHealthSummary hs;
    tripi_server_models_health_summary(app->srv.models, &hs);
    bool models_ready  = (hs.models_configured > 0u && hs.models_faulted == 0u);
    bool workers_ready = (app->srv.models != NULL);
    tripi_lifecycle_set_readiness_components(&app->srv.lifecycle, true, models_ready, workers_ready);
    if (!tripi_lifecycle_shutdown_signaled(&app->srv.lifecycle)) {
        (void)tripi_lifecycle_mark_ready(&app->srv.lifecycle);
    }
    return 0;
}

int tripi_server_app_serve(TriPiServerApp *app) {
    if (!app || app->listen_fd < 0 || !app->router_inited) return -1;
    TriPiLifecycleServeOpts sopts;
    memset(&sopts, 0, sizeof(sopts));
    sopts.worker_pin_fn           = app->pin_workers ? tripi_pin_recall_a520 : NULL;
    sopts.allow_keep_alive        = (app->http_cfg.keep_alive_ms > 0u);
    sopts.max_keep_alive_requests = (int)app->http_cfg.max_requests_per_conn;
    sopts.poll_interval_ms        = (app->poll_interval_ms > 0) ? app->poll_interval_ms : 50;
    sopts.conn_pool               = app->srv.conn_pool;
    if (app->srv.tls_ctx) {
        server_tls_serve_loop(&app->srv, app->listen_fd, &sopts);
        tripi_tls_ctx_begin_shutdown(app->srv.tls_ctx);
    } else {
        tripi_lifecycle_serve_loop(&app->srv.lifecycle, app->listen_fd, &app->srv.router, &sopts);
    }
    return 0;
}

static void *server_app_serve_thread_fn(void *arg) {
    TriPiServerApp *app = (TriPiServerApp *)arg;
    (void)tripi_server_app_serve(app);
    return NULL;
}

int tripi_server_app_start_loopback(TriPiServerApp *app,
                                    uint16_t *out_port,
                                    char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!app) {
        app_set_err(err_buf, err_cap, "NULL TriPiServerApp");
        return -1;
    }
    if (app->serve_thread_started) {
        app_set_err(err_buf, err_cap, "server loopback thread already running");
        return -1;
    }
    if (app->listen_fd < 0) {
        const char *bind_host = app->host[0] ? app->host : "127.0.0.1";
        int bind_port = (app->port_hint > 0 && app->port_hint <= 65535) ? app->port_hint : 0;
        if (tripi_server_app_bind(app, bind_host, bind_port, out_port, err_buf, err_cap) != 0) {
            return -1;
        }
    } else if (out_port) {
        *out_port = app->bound_port;
    }

    if (pthread_create(&app->serve_thread, NULL, server_app_serve_thread_fn, app) != 0) {
        app_set_err(err_buf, err_cap, "failed to spawn loopback serve thread");
        return -1;
    }
    app->serve_thread_started = true;
    return 0;
}

int tripi_server_app_shutdown(TriPiServerApp *app) {
    if (!app) return 0;

    tripi_lifecycle_trigger_shutdown(&app->srv.lifecycle);
    if (app->serve_thread_started) {
        (void)pthread_join(app->serve_thread, NULL);
        app->serve_thread_started = false;
    }
    if (app->srv.tls_ctx) {
        tripi_tls_ctx_begin_shutdown(app->srv.tls_ctx);
    }

    double t_drain0 = tripi_mono_sec();
    TriPiDrainOutcome dout = tripi_lifecycle_run_shutdown(&app->srv.lifecycle, &app->listen_fd,
                                                          server_force_cancel_cb, &app->srv);
    if (app->srv.models) {
        (void)tripi_server_models_shutdown(app->srv.models, (int32_t)app->srv.model_drain_timeout_ms);
        tripi_server_models_set_shutdown_drain_seconds(app->srv.models, tripi_mono_sec() - t_drain0);
    }
    server_cleanup_resources(&app->srv, app->router_inited);
    free(app);

    if (dout == TRIPI_DRAIN_CLEAN) return 0;
    if (dout == TRIPI_DRAIN_TIMED_OUT) return 1;
    return -1;
}

uint16_t tripi_server_app_port(const TriPiServerApp *app) {
    return app ? app->bound_port : 0u;
}

bool tripi_server_app_is_tls(const TriPiServerApp *app) {
    return (app && app->srv.tls_ctx != NULL);
}

TriPiServerLifecycle *tripi_server_app_lifecycle(TriPiServerApp *app) {
    return app ? &app->srv.lifecycle : NULL;
}

TriPiServerModels *tripi_server_app_models(TriPiServerApp *app) {
    return app ? app->srv.models : NULL;
}

TriPiMetrics *tripi_server_app_metrics(TriPiServerApp *app) {
    return app ? app->srv.metrics : NULL;
}

int tripi_server_app_ckpt_seed_v4(TriPiServerApp *app,
                                  const char *tenant_id,
                                  const char *handle,
                                  const char *prefix_digest,
                                  uint64_t page_id,
                                  const TriPiCkptTransferManifest *meta_opt,
                                  const uint8_t *tv4s_blob,
                                  size_t tv4s_len,
                                  char *err_buf, size_t err_cap) {
    if (!app) {
        app_set_err(err_buf, err_cap, "NULL TriPiServerApp");
        return -1;
    }
    return server_ckpt_v4_store_put(&app->srv.ckpt_v4_store, tenant_id, handle,
                                    prefix_digest, page_id, meta_opt,
                                    tv4s_blob, tv4s_len, err_buf, err_cap);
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
        "  --model-role <role>        Optional role for legacy -m (chat|completion|embed_static|embed|rerank|vision|image|detect)\n"
        "  --artifacts-dir <dir>      Opt-in directory for streaming /v1/files & /v1/batches artifacts (default: off)\n"
        "  --allow-remote-media       Opt-in guarded HTTPS remote media fetch with SSRF/DNS-pinning (default: off)\n"
        "  --remote-media-origin <u>  Allowlisted HTTPS origin for --allow-remote-media (repeatable, up to 32)\n"
        "  --enable-pdf               Opt-in bounded pure-C PDF extraction for chat/responses/anthropic/gemini/recall (default: off)\n"
        "  --webui                    Opt-in static WebUI served at /, /app.js, /style.css with strict CSP (default: off)\n"
        "  --webui-dir <dir>          Directory containing WebUI static assets (default: ./webui)\n"
        "  --enable-ollama-hub        Opt-in Ollama content-addressed blobs & registry routes (default: off; scoped admin)\n"
        "  --ollama-hub-dir <dir>     Directory for Ollama Hub blobs & manifests (default: <artifacts-dir>/ollama-hub or ./ollama-hub)\n"
        "  --ollama-hub-allow-remote  Allow real HTTPS /api/pull from allowlisted registries (default: off)\n"
        "  --ollama-hub-allow-push    Allow real HTTPS /api/push to allowlisted registries (default: off)\n"
        "  --ollama-hub-allowed-host <h> Allowlisted registry host for Ollama Hub pull/push (repeatable, up to 16)\n"
        "  --enable-ckpt-transfer     Opt-in X5 cross-replica checkpoint transfer (/v1/internal/checkpoints/{export,import}, default: off)\n"
        "  --ckpt-hmac-secret <sec>   Shared >=16-byte HMAC secret for checkpoint transfer (prefer TRIPI_CKPT_HMAC_SECRET env)\n"
        "  --ckpt-peer-id <id>        Local replica peer identifier for checkpoint transfer\n"
        "  --ckpt-allowed-source-peer <id> Optional exact source peer allowlist for checkpoint imports\n"
        "  --whisper-model <path>     Optional X7 Whisper ASR model dir/.safetensors/.gguf (/v1/audio/{transcriptions,translations})\n"
        "  --kokoro-model <dir>       Optional X7 Kokoro-82M TTS model dir/.safetensors (/v1/audio/speech)\n"
        "  --kokoro-voices-dir <dir>  Optional Kokoro voices/ directory override\n"
        "  --kokoro-lexicon <path>    Optional external Kokoro G2P lexicon override file\n"
        "  --wan21-model <dir>        Optional X8 Wan 2.1 1.3B T2V model directory (/v1/videos/generations*)\n"
        "  --video-output-dir <dir>   Optional directory for Wan 2.1 PNG sequences / temporary MP4 output\n"
        "  --allow-ffmpeg-mux         Opt-in H.264/MP4 ffmpeg muxing for Wan 2.1 video (default: off; AVI MJPEG built-in)\n"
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
        "  --mongrelkv-auto-route     Opt-in automatic resident Gemma-4 or Muse Glimmer MongrelKV page routing (alias: --mkkv-auto-route; default: off)\n"
        "  --mongrelkv-auto-route-shadow Opt-in shadow evaluation for MongrelKV auto-routing (alias: --mkkv-auto-route-shadow; exclusive with on)\n"
        "  --max-body-mb <1..4096>    Maximum HTTP request body size in MiB (default: 32)\n"
        "  --model-fingerprint <hex> 64-hex SHA-256 model fingerprint for hybrid-state routes\n"
        "  --tokenizer-fingerprint <hex> 64-hex SHA-256 tokenizer fingerprint for hybrid-state routes\n"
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
        "  --lora-memory-scale <f>    Runtime LoRA scale when memory/recall context is injected (0.0..16.0, default: 1.0)\n"
        "  --lora-plain-scale <f>     Runtime LoRA scale for plain requests with no memory context (0.0..16.0, default: 1.0)\n"
        "  --detect-heads <path|dir>  EcoSlop-9B detector heads (enables POST /v1/detect)\n"
        "  --detect-meta <path>       Optional EcoSlop-9B meta.json calibration override\n"
        "  --npu-cache <dir>          Optional Zhouyi V3 NPU pack directory\n"
        "  --recall-dir <dir>         Optional Cortex-A520 MongrelDB recall directory\n"
        "  --index-dir <path>         Incrementally index directory on startup (enables recall; default DB <path>/.tripi-recall)\n"
        "  --recall-auto              Auto-inject recall on /v1/chat/completions and /api/chat unless use_recall=false\n"
        "  --recall-min-score <f>     Minimum relevance score for recall injection (default: 2.5 with --recall-auto, 0.0 explicit)\n"
        "  --recall-corpus-stats      Opt-in programmatic lexical term counter (tripi_stats_top_terms; default: off; distinct from LLM-only aggregation)\n"
        "  --recall-bm25              Opt-in MongrelDB 0.71.0 in-engine BM25 fusion alongside sparse/HNSW recall (default: off)\n"
        "  --recall-overwrite         Clear recall directory on startup\n"
        "  --recall-top-k <n>         Default recall top-K (default: 4)\n"
        "  --recall-embed-dim <n>     Enable HNSW dense recall embeddings (e.g. 128)\n"
        "  --recall-embed-gguf <path> Optional local GGUF embedding model for HNSW recall\n"
        "  --max-batch <1..8>         Max continuous batch size B (default: 4 on MoE/Qwen4)\n"
        "  --max-slots <1..16>        Slot pool size across active + prefix cache (default: 16)\n"
        "  --max-prefix-slots <0..8>  Max split-prefix checkpoint slots (default: 8)\n"
        "  --checkpoint-dir <dir>     Optional persistent prefix checkpoint directory (0700/0600)\n"
        "  --prefix-index-dir <dir>   Optional R7 cross-process persistent prefix index directory\n"
        "  --ctx-overflow <mode>      P4 context overflow policy: reject|truncate|summarize|shift (default: reject)\n"
        "  --response-store-dir <dir> Opt-in P6 durable /v1/responses continuation store directory\n"
        "  --response-store-ttl-sec <n> P6 response store TTL in seconds (default: 86400)\n"
        "  --tls-cert <path>          Opt-in H6 native TLS PEM certificate chain path\n"
        "  --tls-key <path>           Opt-in H6 native TLS PEM private key path\n"
        "  --tls-ca <path>            Optional H6 TLS CA bundle for mTLS verification\n"
        "  --tls-min-version <1.2|1.3> Minimum TLS protocol version (default: 1.2)\n"
        "  --tls-handshake-timeout-ms <ms> Bounded TLS handshake deadline (default: 5000)\n"
        "  --tls-require-client-cert  Require client certificate verification (mTLS)\n"
        "  --lora-registry <path>     Opt-in S7 authorized request-selected LoRA registry JSON\n"
        "  --max-n <1..16>            X1 maximum multi-choice fan-out n (default: 16)\n"
        "  --max-best-of <1..32>      X1 maximum best_of candidate cap (default: 16)\n"
        "  --sse-high-water <bytes>   Pause slow SSE client above queued bytes (default: 65536)\n"
        "  --sse-hard-water <bytes>   Cancel slow SSE client above queued bytes (default: 262144)\n"
        "  --sse-stall-ms <ms>        Cancel paused SSE client after deadline (default: 5000)\n"
        "  --include-tripi-stats      Include tripi_stats field on responses by default\n"
        "  --force-batch              Route batch-capable text requests via continuous batcher\n"
        "  --threads <n>              A720 worker threads (default: 0 = planner auto)\n"
        "  --prefill-threads <n>      Active worker threads during prefill (default: TRIPI_PREFILL_THREADS or --threads; clamped to spawned)\n"
        "  --decode-threads <n>       Active worker threads during decode (default: TRIPI_DECODE_THREADS or --threads; clamped to spawned)\n"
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
        "  --no-vision-cache          Disable in-RAM visual embedding cache (cold ViT per call)\n"
        "  --vpu / --no-vpu           Enable/disable Linlon VPU hardware video decoder\n"
        "  --vpu-dev <path>           Linlon VPU device path (default: /dev/video0)\n"
        "  --vision-size <n>          Default aligned vision resolution (default: projector native)\n"
        "  --vision-gpu-frac <f|auto> Mali-G720 GPU vision fraction (default: auto = CPU-only for BF16\n"
        "                             mmproj on BFMMLA CPUs, else 0.24; 0=CPU, range [0.0, 1.0])\n"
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

int tripi_server_app_main(int argc, char **argv) {
    {
        uint32_t abi_got = tripi_v4_abi_version();
        if (abi_got != TRIPI_V4_ABI_VERSION) {
            fprintf(stderr, "tripi-server: libtripi_v4 ABI mismatch: runtime=0x%08x expected=0x%08x\n",
                    abi_got, (uint32_t)TRIPI_V4_ABI_VERSION);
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
    int         cli_prefill_threads = 0;
    int         cli_decode_threads  = 0;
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
    bool        recall_corpus_stats = false;
    bool        recall_corpus_stats_cli_set = false;
    bool        recall_bm25 = false;
    bool        recall_bm25_cli_set = false;
    int         recall_k    = 4;
    int         recall_edim = 0;
    bool        recall_edim_explicit = false;
    const char *recall_egguf = NULL;
    bool        inc_stats   = false;
    const char *mmproj_path = NULL;
    const char *detect_heads = NULL;
    const char *detect_meta  = NULL;
    char        lora_path_bufs[TRIPI_MAX_LORAS][1024];
    float       lora_memory_scale = 1.0f;
    float       lora_plain_scale  = 1.0f;
    bool        lora_routing_configured = false;
    int         use_vpu     = -1;
    const char *vpu_dev     = "/dev/video0";
    int         vis_size    = 0;
    float       vis_gfrac   = TRIPI_MM_VIS_GPU_FRAC_AUTO;
    int         vis_gmode   = 1;
    bool        no_vision_cache = false;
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
    const char *artifacts_dir     = NULL;
    bool        allow_remote_media = false;
    const char *remote_media_origins[32];
    size_t      n_remote_media_origins = 0u;
    bool        enable_pdf        = false;
    bool        enable_webui      = false;
    const char *webui_dir         = NULL;
    bool        enable_ollama_hub = false;
    const char *ollama_hub_dir    = NULL;
    bool        ollama_hub_allow_remote = false;
    bool        ollama_hub_allow_push   = false;
    const char *ollama_hub_hosts[16];
    size_t      n_ollama_hub_hosts = 0u;

    /* Phase 5 opt-in CLI/env configuration state */
    bool        enable_ckpt_transfer = false;
    const char *ckpt_hmac_secret     = NULL;
    const char *ckpt_peer_id         = NULL;
    const char *ckpt_allowed_peer    = NULL;
    const char *whisper_model_path   = NULL;
    const char *kokoro_model_path    = NULL;
    const char *kokoro_voices_dir    = NULL;
    const char *kokoro_lexicon_path  = NULL;
    const char *wan21_model_dir      = NULL;
    const char *video_output_dir     = NULL;
    bool        allow_ffmpeg_mux     = false;

    /* Wave 6 / R7 / X1 opt-in CLI/env configuration state */
    char        cli_model_fp[65]  = {0};
    char        cli_tokenizer_fp[65] = {0};
    const char *ctx_overflow_cli  = NULL;
    const char *resp_store_dir    = NULL;
    int64_t     resp_store_ttl    = 0;
    const char *tls_cert_path     = NULL;
    const char *tls_key_path      = NULL;
    const char *tls_ca_path       = NULL;
    const char *tls_min_ver_cli   = NULL;
    const char *tls_hs_to_cli     = NULL;
    bool        tls_req_client    = false;
    const char *lora_registry_path = NULL;
    const char *prefix_index_dir  = NULL;
    int         max_n_cli         = 0;
    int         max_best_of_cli   = 0;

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
        else if (strcmp(a, "--api-key") == 0 && i + 1 < argc) {
            api_key = argv[++i];
            fprintf(stderr,
                    "[tripi-server] warning: --api-key on CLI exposes secrets in process listings; "
                    "prefer TRIPI_API_KEY env or --auth-config\n");
        }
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
        else if (strcmp(a, "--mongrelkv-auto-route") == 0 || strcmp(a, "--mkkv-auto-route") == 0) {
            mkkv_auto_cli_on = true;
        }
        else if (strcmp(a, "--mongrelkv-auto-route-shadow") == 0 || strcmp(a, "--mkkv-auto-route-shadow") == 0) {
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
        else if (strcmp(a, "--lora-memory-scale") == 0 && i + 1 < argc) {
            if (!server_parse_cli_lora_scale(argv[++i], &lora_memory_scale)) {
                fprintf(stderr, "[tripi-server] --lora-memory-scale must be a finite number in [0.0, 16.0]\n");
                return 2;
            }
            lora_routing_configured = true;
        }
        else if (strcmp(a, "--lora-plain-scale") == 0 && i + 1 < argc) {
            if (!server_parse_cli_lora_scale(argv[++i], &lora_plain_scale)) {
                fprintf(stderr, "[tripi-server] --lora-plain-scale must be a finite number in [0.0, 16.0]\n");
                return 2;
            }
            lora_routing_configured = true;
        }
        else if (strcmp(a, "--detect-heads") == 0 && i + 1 < argc) detect_heads = argv[++i];
        else if (strcmp(a, "--detect-meta") == 0 && i + 1 < argc) detect_meta = argv[++i];
        else if (strcmp(a, "--mmproj") == 0 && i + 1 < argc) mmproj_path = argv[++i];
        else if (strcmp(a, "--no-vision-cache") == 0) no_vision_cache = true;
        else if (strcmp(a, "--vpu") == 0) use_vpu = 1;
        else if (strcmp(a, "--no-vpu") == 0) use_vpu = 0;
        else if (strcmp(a, "--vpu-dev") == 0 && i + 1 < argc) vpu_dev = argv[++i];
        else if (strcmp(a, "--vision-size") == 0 && i + 1 < argc) vis_size = atoi(argv[++i]);
        else if (strcmp(a, "--vision-gpu-frac") == 0) {
            if (i + 1 >= argc || !server_parse_cli_vis_gpu_frac(argv[++i], &vis_gfrac)) {
                fprintf(stderr, "[tripi-server] --vision-gpu-frac must be 'auto' or a finite number in [0.0, 1.0]\n");
                return 2;
            }
        }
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
        else if (strcmp(a, "--recall-corpus-stats") == 0) {
            recall_corpus_stats = true;
            recall_corpus_stats_cli_set = true;
        }
        else if (strcmp(a, "--no-recall-corpus-stats") == 0) {
            recall_corpus_stats = false;
            recall_corpus_stats_cli_set = true;
        }
        else if (strcmp(a, "--recall-bm25") == 0) {
            recall_bm25 = true;
            recall_bm25_cli_set = true;
        }
        else if (strcmp(a, "--no-recall-bm25") == 0) {
            recall_bm25 = false;
            recall_bm25_cli_set = true;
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
        else if (strcmp(a, "--prefix-index-dir") == 0) {
            if (i + 1 >= argc || !argv[i + 1][0]) {
                fprintf(stderr, "error: --prefix-index-dir requires a directory path\n");
                return 2;
            }
            prefix_index_dir = argv[++i];
        }
        else if (strcmp(a, "--ctx-overflow") == 0) {
            if (i + 1 >= argc || !argv[i + 1][0]) {
                fprintf(stderr, "error: --ctx-overflow requires reject|truncate|summarize|shift\n");
                return 2;
            }
            ctx_overflow_cli = argv[++i];
        }
        else if (strcmp(a, "--response-store-dir") == 0 || strcmp(a, "--responses-store-dir") == 0) {
            if (i + 1 >= argc || !argv[i + 1][0]) {
                fprintf(stderr, "error: %s requires a directory path\n", a);
                return 2;
            }
            resp_store_dir = argv[++i];
        }
        else if (strcmp(a, "--response-store-ttl-sec") == 0 || strcmp(a, "--responses-store-ttl-sec") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: %s requires a positive integer\n", a);
                return 2;
            }
            char *ep = NULL; long long v = strtoll(argv[++i], &ep, 10);
            if (!ep || *ep != '\0' || v <= 0 || v > TRIPI_RESP_STORE_MAX_TTL_SEC) {
                fprintf(stderr, "error: %s must be in [1, %lld]\n", a, (long long)TRIPI_RESP_STORE_MAX_TTL_SEC);
                return 2;
            }
            resp_store_ttl = (int64_t)v;
        }
        else if (strcmp(a, "--tls-cert") == 0) {
            if (i + 1 >= argc || !argv[i + 1][0]) {
                fprintf(stderr, "error: --tls-cert requires a PEM file path\n");
                return 2;
            }
            tls_cert_path = argv[++i];
        }
        else if (strcmp(a, "--tls-key") == 0) {
            if (i + 1 >= argc || !argv[i + 1][0]) {
                fprintf(stderr, "error: --tls-key requires a PEM private key path\n");
                return 2;
            }
            tls_key_path = argv[++i];
        }
        else if (strcmp(a, "--tls-ca") == 0) {
            if (i + 1 >= argc || !argv[i + 1][0]) {
                fprintf(stderr, "error: --tls-ca requires a PEM CA bundle path\n");
                return 2;
            }
            tls_ca_path = argv[++i];
        }
        else if (strcmp(a, "--tls-min-version") == 0) {
            if (i + 1 >= argc || !argv[i + 1][0]) {
                fprintf(stderr, "error: --tls-min-version requires 1.2 or 1.3\n");
                return 2;
            }
            tls_min_ver_cli = argv[++i];
        }
        else if (strcmp(a, "--tls-handshake-timeout-ms") == 0) {
            if (i + 1 >= argc || !argv[i + 1][0]) {
                fprintf(stderr, "error: --tls-handshake-timeout-ms requires an integer in [%u, %u]\n",
                        (unsigned)TRIPI_TLS_MIN_HANDSHAKE_TIMEOUT_MS,
                        (unsigned)TRIPI_TLS_MAX_HANDSHAKE_TIMEOUT_MS);
                return 2;
            }
            tls_hs_to_cli = argv[++i];
        }
        else if (strcmp(a, "--tls-require-client-cert") == 0) {
            tls_req_client = true;
        }
        else if (strcmp(a, "--lora-registry") == 0) {
            if (i + 1 >= argc || !argv[i + 1][0]) {
                fprintf(stderr, "error: --lora-registry requires a JSON registry file path\n");
                return 2;
            }
            lora_registry_path = argv[++i];
        }
        else if (strcmp(a, "--max-n") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: --max-n requires an integer in [1, %d]\n", TRIPI_FANOUT_HARD_MAX_N);
                return 2;
            }
            char *ep = NULL; long v = strtol(argv[++i], &ep, 10);
            if (!ep || *ep != '\0' || v < 1 || v > TRIPI_FANOUT_HARD_MAX_N) {
                fprintf(stderr, "error: --max-n must be in [1, %d]\n", TRIPI_FANOUT_HARD_MAX_N);
                return 2;
            }
            max_n_cli = (int)v;
        }
        else if (strcmp(a, "--max-best-of") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: --max-best-of requires an integer in [1, %d]\n", TRIPI_FANOUT_HARD_MAX_BEST_OF);
                return 2;
            }
            char *ep = NULL; long v = strtol(argv[++i], &ep, 10);
            if (!ep || *ep != '\0' || v < 1 || v > TRIPI_FANOUT_HARD_MAX_BEST_OF) {
                fprintf(stderr, "error: --max-best-of must be in [1, %d]\n", TRIPI_FANOUT_HARD_MAX_BEST_OF);
                return 2;
            }
            max_best_of_cli = (int)v;
        }
        else if (strcmp(a, "--sse-high-water") == 0 && i + 1 < argc) scfg.sse_high_water_bytes = (size_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(a, "--sse-hard-water") == 0 && i + 1 < argc) scfg.sse_hard_water_bytes = (size_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(a, "--sse-stall-ms") == 0 && i + 1 < argc) scfg.sse_stall_deadline_ms = atoi(argv[++i]);
        else if (strcmp(a, "--include-tripi-stats") == 0) inc_stats = true;
        else if (strcmp(a, "--force-batch") == 0) scfg.force_batch_path = true;
        else if (strcmp(a, "--threads") == 0 && i + 1 < argc) cfg.n_threads = atoi(argv[++i]);
        else if (strcmp(a, "--prefill-threads") == 0) {
            if (i + 1 >= argc ||
                tripi_config_parse_thread_count_strict(argv[++i], 1, TRIPI_PHASE_THREADS_MAX,
                                                       &cli_prefill_threads) != 0) {
                fprintf(stderr, "error: --prefill-threads requires an integer in [1, %d]\n",
                        TRIPI_PHASE_THREADS_MAX);
                return 2;
            }
        }
        else if (strcmp(a, "--decode-threads") == 0) {
            if (i + 1 >= argc ||
                tripi_config_parse_thread_count_strict(argv[++i], 1, TRIPI_PHASE_THREADS_MAX,
                                                       &cli_decode_threads) != 0) {
                fprintf(stderr, "error: --decode-threads requires an integer in [1, %d]\n",
                        TRIPI_PHASE_THREADS_MAX);
                return 2;
            }
        }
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
        else if (strcmp(a, "--model-fingerprint") == 0) {
            if (i + 1 >= argc || !server_hybrid_parse_fp_arg(argv[++i], cli_model_fp)) {
                fprintf(stderr, "error: --model-fingerprint must be exactly 64 hexadecimal SHA-256 characters\n");
                return 2;
            }
        }
        else if (strcmp(a, "--tokenizer-fingerprint") == 0) {
            if (i + 1 >= argc || !server_hybrid_parse_fp_arg(argv[++i], cli_tokenizer_fp)) {
                fprintf(stderr, "error: --tokenizer-fingerprint must be exactly 64 hexadecimal SHA-256 characters\n");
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
        else if (strcmp(a, "--artifacts-dir") == 0 && i + 1 < argc) artifacts_dir = argv[++i];
        else if (strcmp(a, "--allow-remote-media") == 0) allow_remote_media = true;
        else if (strcmp(a, "--remote-media-origin") == 0 && i + 1 < argc) {
            if (n_remote_media_origins < 32u) remote_media_origins[n_remote_media_origins++] = argv[++i];
        }
        else if (strcmp(a, "--enable-pdf") == 0) enable_pdf = true;
        else if (strcmp(a, "--webui") == 0) enable_webui = true;
        else if (strcmp(a, "--webui-dir") == 0 && i + 1 < argc) webui_dir = argv[++i];
        else if (strcmp(a, "--enable-ollama-hub") == 0) enable_ollama_hub = true;
        else if (strcmp(a, "--ollama-hub-dir") == 0 && i + 1 < argc) ollama_hub_dir = argv[++i];
        else if (strcmp(a, "--ollama-hub-allow-remote") == 0) ollama_hub_allow_remote = true;
        else if (strcmp(a, "--ollama-hub-allow-push") == 0) ollama_hub_allow_push = true;
        else if (strcmp(a, "--ollama-hub-allowed-host") == 0 && i + 1 < argc) {
            if (n_ollama_hub_hosts < 16u) ollama_hub_hosts[n_ollama_hub_hosts++] = argv[++i];
        }
        else if (strcmp(a, "--enable-ckpt-transfer") == 0) enable_ckpt_transfer = true;
        else if (strcmp(a, "--ckpt-hmac-secret") == 0) {
            if (i + 1 >= argc || !argv[i + 1][0]) {
                fprintf(stderr, "error: --ckpt-hmac-secret requires a secret (>= %u bytes)\n",
                        (unsigned)TRIPI_CKPT_XFER_MIN_SECRET_BYTES);
                return 2;
            }
            ckpt_hmac_secret = argv[++i];
            fprintf(stderr,
                    "[tripi-server] warning: --ckpt-hmac-secret on CLI exposes secrets in process listings; "
                    "prefer TRIPI_CKPT_HMAC_SECRET env\n");
        }
        else if (strcmp(a, "--ckpt-peer-id") == 0 && i + 1 < argc) ckpt_peer_id = argv[++i];
        else if (strcmp(a, "--ckpt-allowed-source-peer") == 0 && i + 1 < argc) ckpt_allowed_peer = argv[++i];
        else if (strcmp(a, "--whisper-model") == 0 && i + 1 < argc) whisper_model_path = argv[++i];
        else if (strcmp(a, "--kokoro-model") == 0 && i + 1 < argc) kokoro_model_path = argv[++i];
        else if (strcmp(a, "--kokoro-voices-dir") == 0 && i + 1 < argc) kokoro_voices_dir = argv[++i];
        else if (strcmp(a, "--kokoro-lexicon") == 0 && i + 1 < argc) kokoro_lexicon_path = argv[++i];
        else if (strcmp(a, "--wan21-model") == 0 && i + 1 < argc) wan21_model_dir = argv[++i];
        else if (strcmp(a, "--video-output-dir") == 0 && i + 1 < argc) video_output_dir = argv[++i];
        else if (strcmp(a, "--allow-ffmpeg-mux") == 0) allow_ffmpeg_mux = true;
        else if (strcmp(a, "-V") == 0 || strcmp(a, "--version") == 0) {
            printf("tripi-server %s (Pure-C11, MongrelDB %s ABI)\n", TRIPI_VERSION, TRIPI_MONGRELDB_VERSION);
            return 0;
        }
        else if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) { print_usage(argv[0]); return 0; }
        else { fprintf(stderr, "error: unknown option %s\n", a); print_usage(argv[0]); return 2; }
    }

    /* Environment fallbacks (CLI > env > default) */
    if (!artifacts_dir) {
        const char *e = getenv("TRIPI_ARTIFACTS_DIR");
        if (e && e[0]) artifacts_dir = e;
    }
    if (!allow_remote_media) {
        const char *e = getenv("TRIPI_ALLOW_REMOTE_MEDIA");
        if (e && (strcmp(e, "1") == 0 || strcasecmp(e, "true") == 0)) allow_remote_media = true;
    }
    if (!enable_pdf) {
        const char *e = getenv("TRIPI_PDF_ENABLED");
        if (e && (strcmp(e, "1") == 0 || strcasecmp(e, "true") == 0)) enable_pdf = true;
    }
    if (!enable_webui) {
        const char *e = getenv("TRIPI_WEBUI");
        if (e && (strcmp(e, "1") == 0 || strcasecmp(e, "true") == 0)) enable_webui = true;
    }
    if (!webui_dir) {
        const char *e = getenv("TRIPI_WEBUI_DIR");
        if (e && e[0]) webui_dir = e;
    }
    if (!enable_ollama_hub) {
        const char *e = getenv("TRIPI_OLLAMA_HUB");
        if (e && (strcmp(e, "1") == 0 || strcasecmp(e, "true") == 0)) enable_ollama_hub = true;
    }
    if (!ollama_hub_dir) {
        const char *e = getenv("TRIPI_OLLAMA_HUB_DIR");
        if (e && e[0]) ollama_hub_dir = e;
    }
    if (!enable_ckpt_transfer) {
        const char *e = getenv("TRIPI_ENABLE_CKPT_TRANSFER");
        if (e && (strcmp(e, "1") == 0 || strcasecmp(e, "true") == 0)) enable_ckpt_transfer = true;
    }
    if (!ckpt_hmac_secret) {
        const char *e = getenv("TRIPI_CKPT_HMAC_SECRET");
        if (e && e[0]) ckpt_hmac_secret = e;
    }
    if (!ckpt_peer_id) {
        const char *e = getenv("TRIPI_CKPT_PEER_ID");
        if (e && e[0]) ckpt_peer_id = e;
    }
    if (!ckpt_allowed_peer) {
        const char *e = getenv("TRIPI_CKPT_ALLOWED_SOURCE_PEER");
        if (e && e[0]) ckpt_allowed_peer = e;
    }
    if (!whisper_model_path) {
        const char *e = getenv("TRIPI_WHISPER_MODEL");
        if (e && e[0]) whisper_model_path = e;
    }
    if (!kokoro_model_path) {
        const char *e = getenv("TRIPI_KOKORO_MODEL");
        if (e && e[0]) kokoro_model_path = e;
    }
    if (!kokoro_voices_dir) {
        const char *e = getenv("TRIPI_KOKORO_VOICES_DIR");
        if (e && e[0]) kokoro_voices_dir = e;
    }
    if (!kokoro_lexicon_path) {
        const char *e = getenv("TRIPI_KOKORO_LEXICON");
        if (e && e[0]) kokoro_lexicon_path = e;
    }
    if (!wan21_model_dir) {
        const char *e = getenv("TRIPI_WAN21_MODEL");
        if (e && e[0]) wan21_model_dir = e;
    }
    if (!video_output_dir) {
        const char *e = getenv("TRIPI_VIDEO_OUTPUT_DIR");
        if (e && e[0]) video_output_dir = e;
    }
    if (!allow_ffmpeg_mux) {
        const char *e = getenv("TRIPI_ALLOW_FFMPEG_MUX");
        if (e && (strcmp(e, "1") == 0 || strcasecmp(e, "true") == 0)) allow_ffmpeg_mux = true;
    }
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
    if (!models_catalog_path) {
        int env_pf = 0, env_dec = 0;
        char env_err[256] = {0};
        if (tripi_config_parse_phase_threads_env_ex(cli_prefill_threads > 0, cli_decode_threads > 0,
                                                    &env_pf, &env_dec, env_err, sizeof(env_err)) != 0) {
            fprintf(stderr, "error: %s\n",
                    env_err[0] ? env_err : "invalid TRIPI_PREFILL_THREADS / TRIPI_DECODE_THREADS");
            return 2;
        }
        int eff_pf  = (cli_prefill_threads > 0) ? cli_prefill_threads : env_pf;
        int eff_dec = (cli_decode_threads  > 0) ? cli_decode_threads  : env_dec;
        if (cfg.n_threads > 0) {
            if (eff_pf > cfg.n_threads) {
                fprintf(stderr, "error: prefill threads (%d) exceeds --threads (%d)\n",
                        eff_pf, cfg.n_threads);
                return 2;
            }
            if (eff_dec > cfg.n_threads) {
                fprintf(stderr, "error: decode threads (%d) exceeds --threads (%d)\n",
                        eff_dec, cfg.n_threads);
                return 2;
            }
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
    if (!recall_corpus_stats_cli_set) {
        const char *env_rcs = getenv("TRIPI_RECALL_CORPUS_STATS");
        if (env_rcs && (strcmp(env_rcs, "1") == 0 || strcasecmp(env_rcs, "true") == 0 ||
                        strcasecmp(env_rcs, "on") == 0)) {
            recall_corpus_stats = true;
        }
    }
    if (!recall_bm25_cli_set) {
        const char *env_bm25 = getenv("TRIPI_RECALL_BM25");
        if (env_bm25 && (strcmp(env_bm25, "1") == 0 || strcasecmp(env_bm25, "true") == 0 ||
                         strcasecmp(env_bm25, "on") == 0)) {
            recall_bm25 = true;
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

    /* R6: Resolve MongrelKV auto-route mode (CLI > TRIPI_MONGRELKV_AUTO_ROUTE > TRIPI_MKKV_AUTO_ROUTE > OFF) */
    TriPiMkkvRouteMode mkkv_route_mode = TRIPI_MKKV_ROUTE_MODE_OFF;
    if (tripi_mkkv_route_resolve_mode_env(mkkv_auto_cli_on, mkkv_auto_cli_shadow,
                                          getenv("TRIPI_MONGRELKV_AUTO_ROUTE"),
                                          getenv("TRIPI_MKKV_AUTO_ROUTE"),
                                          &mkkv_route_mode) != 0) {
        fprintf(stderr, "error: invalid or conflicting --mongrelkv-auto-route / --mongrelkv-auto-route-shadow (aliases: --mkkv-*) / TRIPI_MONGRELKV_AUTO_ROUTE / TRIPI_MKKV_AUTO_ROUTE\n");
        return 2;
    }

    /* P4: Resolve context overflow mode (CLI > TRIPI_CTX_OVERFLOW_POLICY env > default REJECT) */
    TriPiContextOverflowMode ctx_overflow_mode = TRIPI_CTX_OVERFLOW_REJECT;
    if (tripi_ctx_overflow_resolve_mode(ctx_overflow_cli, NULL,
                                        getenv("TRIPI_CTX_OVERFLOW_POLICY"),
                                        &ctx_overflow_mode) != 0) {
        fprintf(stderr, "error: invalid --ctx-overflow / TRIPI_CTX_OVERFLOW_POLICY (expected reject|truncate|summarize|shift)\n");
        return 2;
    }

    /* X1: Resolve bounded n / best_of fan-out policy (CLI > env > default 16/16) */
    TriPiFanoutPolicy fanout_policy;
    tripi_fanout_policy_default(&fanout_policy);
    if (max_n_cli > 0) {
        fanout_policy.max_n = max_n_cli;
    } else {
        const char *e = getenv("TRIPI_SERVER_MAX_N");
        if (e && e[0]) {
            char *ep = NULL; long v = strtol(e, &ep, 10);
            if (!ep || *ep != '\0' || v < 1 || v > TRIPI_FANOUT_HARD_MAX_N) {
                fprintf(stderr, "error: TRIPI_SERVER_MAX_N must be in [1, %d]\n", TRIPI_FANOUT_HARD_MAX_N);
                return 2;
            }
            fanout_policy.max_n = (int)v;
        }
    }
    if (max_best_of_cli > 0) {
        fanout_policy.max_best_of = max_best_of_cli;
    } else {
        const char *e = getenv("TRIPI_SERVER_MAX_BEST_OF");
        if (e && e[0]) {
            char *ep = NULL; long v = strtol(e, &ep, 10);
            if (!ep || *ep != '\0' || v < 1 || v > TRIPI_FANOUT_HARD_MAX_BEST_OF) {
                fprintf(stderr, "error: TRIPI_SERVER_MAX_BEST_OF must be in [1, %d]\n", TRIPI_FANOUT_HARD_MAX_BEST_OF);
                return 2;
            }
            fanout_policy.max_best_of = (int)v;
        }
    }
    if (fanout_policy.max_best_of < fanout_policy.max_n) {
        fanout_policy.max_best_of = fanout_policy.max_n;
    }

    /* H6: Resolve opt-in native TLS config (CLI > TRIPI_TLS_* env > OFF plaintext default) */
    TriPiTlsConfig tls_cfg;
    tripi_tls_config_default(&tls_cfg);
    if (!tls_cert_path) { const char *e = getenv("TRIPI_TLS_CERT"); if (e && e[0]) tls_cert_path = e; }
    if (!tls_key_path)  { const char *e = getenv("TRIPI_TLS_KEY");  if (e && e[0]) tls_key_path  = e; }
    if (!tls_ca_path)   { const char *e = getenv("TRIPI_TLS_CA");   if (e && e[0]) tls_ca_path   = e; }
    if (!tls_min_ver_cli) { const char *e = getenv("TRIPI_TLS_MIN_VERSION"); if (e && e[0]) tls_min_ver_cli = e; }
    if (!tls_hs_to_cli)   { const char *e = getenv("TRIPI_TLS_HANDSHAKE_TIMEOUT_MS"); if (e && e[0]) tls_hs_to_cli = e; }
    if (!tls_req_client) {
        const char *e = getenv("TRIPI_TLS_REQUIRE_CLIENT_CERT");
        if (e && (strcmp(e, "1") == 0 || strcmp(e, "true") == 0)) tls_req_client = true;
    }
    tls_cfg.cert_path           = tls_cert_path;
    tls_cfg.key_path            = tls_key_path;
    tls_cfg.ca_path             = tls_ca_path;
    tls_cfg.require_client_cert = tls_req_client;
    if (tls_min_ver_cli) {
        if (tripi_tls_parse_min_version(tls_min_ver_cli, &tls_cfg.min_version) != 0) {
            fprintf(stderr, "error: --tls-min-version / TRIPI_TLS_MIN_VERSION must be 1.2 or 1.3\n");
            return 2;
        }
    }
    if (tls_hs_to_cli) {
        if (tripi_tls_parse_handshake_timeout_ms(tls_hs_to_cli, &tls_cfg.handshake_timeout_ms) != 0) {
            fprintf(stderr, "error: --tls-handshake-timeout-ms must be in [%u, %u]\n",
                    (unsigned)TRIPI_TLS_MIN_HANDSHAKE_TIMEOUT_MS,
                    (unsigned)TRIPI_TLS_MAX_HANDSHAKE_TIMEOUT_MS);
            return 2;
        }
    }
    bool any_tls_flag = (tls_cert_path || tls_key_path || tls_ca_path ||
                         tls_min_ver_cli || tls_hs_to_cli || tls_req_client);
    if (any_tls_flag && (!tls_cert_path || !tls_key_path)) {
        fprintf(stderr, "error: TLS requires both --tls-cert and --tls-key\n");
        return 2;
    }

    /* S7: Resolve opt-in LoRA registry path (CLI > TRIPI_LORA_REGISTRY env > OFF) */
    if (!lora_registry_path) {
        const char *e = getenv("TRIPI_LORA_REGISTRY");
        if (e && e[0]) lora_registry_path = e;
    }

    /* R7: Resolve opt-in cross-process prefix index dir (CLI > TRIPI_PREFIX_INDEX_DIR env > OFF) */
    if (prefix_index_dir && prefix_index_dir[0]) {
        setenv("TRIPI_PREFIX_INDEX_DIR", prefix_index_dir, 1);
    } else {
        const char *e = getenv("TRIPI_PREFIX_INDEX_DIR");
        if (e && e[0]) prefix_index_dir = e;
    }
    if (prefix_index_dir && prefix_index_dir[0] &&
        strlen(prefix_index_dir) >= sizeof(((ServerState *)0)->prefix_index_dir)) {
        fprintf(stderr, "error: --prefix-index-dir path exceeds maximum length (%zu bytes)\n",
                sizeof(((ServerState *)0)->prefix_index_dir) - 1u);
        return 2;
    }

    /* P6: Resolve opt-in durable /v1/responses continuation store config (default OFF) */
    TriPiResponseStoreConfig rscfg;
    tripi_response_store_config_default(&rscfg);
    tripi_response_store_config_from_env(&rscfg);
    if (resp_store_dir && resp_store_dir[0]) {
        rscfg.enabled = true;
        snprintf(rscfg.dir, sizeof(rscfg.dir), "%s", resp_store_dir);
    }
    if (resp_store_ttl > 0) {
        rscfg.ttl_sec = resp_store_ttl;
    }
    if (rscfg.enabled) {
        char rs_err[256] = {0};
        if (tripi_response_store_config_validate(&rscfg, rs_err, sizeof(rs_err)) != 0) {
            fprintf(stderr, "error: invalid --response-store-dir config: %s\n",
                    rs_err[0] ? rs_err : "validation failed");
            return 2;
        }
    }

    ServerState srv;
    memset(&srv, 0, sizeof(srv));
    if (cli_model_fp[0]) {
        snprintf(srv.model_fingerprint, sizeof(srv.model_fingerprint), "%s", cli_model_fp);
        srv.has_model_fingerprint = true;
    }
    if (cli_tokenizer_fp[0]) {
        snprintf(srv.tokenizer_fingerprint, sizeof(srv.tokenizer_fingerprint), "%s", cli_tokenizer_fp);
        srv.has_tokenizer_fingerprint = true;
    }
    srv.ctx_overflow_mode         = ctx_overflow_mode;
    srv.fanout_policy             = fanout_policy;
    if (prefix_index_dir && prefix_index_dir[0]) {
        snprintf(srv.prefix_index_dir, sizeof(srv.prefix_index_dir), "%s", prefix_index_dir);
    }
    srv.model_drain_timeout_ms    = model_drain_ms;
    srv.episodic_cfg              = ep_cfg;
    srv.mkkv_route_mode           = mkkv_route_mode;
    srv.recall_top_k              = recall_k;
    srv.recall_auto               = recall_auto;
    srv.recall_min_score          = recall_min_score;
    srv.recall_min_score_explicit = recall_min_score_explicit;
    srv.recall_corpus_stats       = recall_corpus_stats;
    srv.recall_bm25               = recall_bm25;
    srv.recall_arbiter_mode       = recall_arbiter_mode;
    srv.tool_parser               = tool_parser;
    srv.default_include_stats     = inc_stats;
    srv.lora_memory_scale         = lora_memory_scale;
    srv.lora_plain_scale          = lora_plain_scale;
    srv.lora_routing_configured   = lora_routing_configured;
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
                 "%.*s", (int)(sizeof(srv.factory_cfg.legacy_lora_paths[li]) - 1u), lora_path_bufs[li]);
        srv.factory_cfg.legacy_eng_cfg.lora_paths[li] = srv.factory_cfg.legacy_lora_paths[li];
    }
    srv.factory_cfg.use_vpu          = use_vpu;
    snprintf(srv.factory_cfg.vpu_dev, sizeof(srv.factory_cfg.vpu_dev), "%s", vpu_dev ? vpu_dev : "/dev/video0");
    srv.factory_cfg.vis_size         = vis_size;
    srv.factory_cfg.vis_gfrac        = vis_gfrac;
    srv.factory_cfg.vis_gmode        = vis_gmode;
    srv.factory_cfg.no_vision_cache  = no_vision_cache;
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
        /* R2: Scoped recall isolation is active across all auth modes (SCOPED, LEGACY_KEY, NONE).
         * Keep --index-dir startup validation strict in SCOPED mode unless R2 partitioned store is used. */
        bool eff_recall_auto = srv.recall_auto;
        char recall_diag[384] = {0};
        int rchk = tripi_auth_validate_startup_recall_config(
            &srv.auth, false, index_dir != NULL, false, false,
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
    }

    /* H6: Initialize opt-in native TLS fail-closed BEFORE model load (plaintext default untouched) */
    if (tripi_tls_config_is_enabled(&tls_cfg)) {
        TriPiTlsError terr = TRIPI_TLS_OK;
        char tmsg[256] = {0};
        srv.tls_ctx = tripi_tls_ctx_create(&tls_cfg, &terr, tmsg, sizeof(tmsg));
        if (!srv.tls_ctx) {
            fprintf(stderr, "error: TLS initialization failed (%s): %s\n",
                    tripi_tls_error_str(terr), tmsg[0] ? tmsg : "invalid TLS configuration");
            server_cleanup_resources(&srv, false);
            return 2;
        }
    }

    /* S7: Load opt-in authorized request-selected LoRA registry fail-closed BEFORE model load */
    if (lora_registry_path && lora_registry_path[0]) {
        char lerr[256] = {0};
        srv.lora_registry = server_load_lora_registry_file(lora_registry_path, lerr, sizeof(lerr));
        if (!srv.lora_registry) {
            fprintf(stderr, "error: failed to load --lora-registry '%s': %s\n",
                    lora_registry_path, lerr[0] ? lerr : "invalid LoRA registry");
            server_cleanup_resources(&srv, false);
            return 2;
        }
    }

    /* P6: Open opt-in durable /v1/responses continuation store fail-closed when enabled */
    if (rscfg.enabled) {
        char rerr[256] = {0};
        srv.response_store = tripi_response_store_open(&rscfg, rerr, sizeof(rerr));
        if (!srv.response_store) {
            fprintf(stderr, "error: failed to open --response-store-dir '%s': %s\n",
                    rscfg.dir, rerr[0] ? rerr : "store open failed");
            server_cleanup_resources(&srv, false);
            return 2;
        }
    }

    /* R7: Probe-open & close opt-in cross-process prefix index dir fail-closed BEFORE model load */
    if (srv.prefix_index_dir[0]) {
        TriPiPrefixIndexConfig pxcfg;
        tripi_prefix_index_config_default(&pxcfg);
        pxcfg.dir               = srv.prefix_index_dir;
        pxcfg.min_prefix_tokens = 16;
        pxcfg.min_tail_tokens   = 1;
        TriPiPrefixIndex *px_probe = tripi_prefix_index_open(&pxcfg);
        if (!px_probe) {
            fprintf(stderr,
                    "error: failed to open --prefix-index-dir '%s' (must be a valid writable directory)\n",
                    srv.prefix_index_dir);
            server_cleanup_resources(&srv, false);
            return 2;
        }
        tripi_prefix_index_close(px_probe);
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
        server_register_known_metric_routes(srv.metrics);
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
    api_key = NULL; /* Drop plaintext CLI secret reference now that TriPiAuth holds digest */
    srv.conn_pool = tripi_http_conn_pool_create(&http_cfg);
    if (!srv.conn_pool) {
        fprintf(stderr, "[tripi-server] failed to initialize HTTP connection pool\n");
        server_cleanup_resources(&srv, false);
        return 1;
    }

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
        bool any_unset_pf = false, any_unset_dec = false;
        for (size_t mi = 0; mi < catalog.n_models; mi++) {
            TriPiCatalogModelSpec *sp = &catalog.models[mi];
            if (sp->prefill_threads == 0 && cli_prefill_threads > 0) {
                if (sp->n_threads > 0 && cli_prefill_threads > sp->n_threads) {
                    fprintf(stderr, "error: --prefill-threads (%d) exceeds model '%s' n_threads (%d)\n",
                            cli_prefill_threads, sp->id ? sp->id : "?", (int)sp->n_threads);
                    tripi_model_catalog_free(&catalog);
                    server_cleanup_resources(&srv, false);
                    return 2;
                }
                sp->prefill_threads = cli_prefill_threads;
            }
            if (sp->decode_threads == 0 && cli_decode_threads > 0) {
                if (sp->n_threads > 0 && cli_decode_threads > sp->n_threads) {
                    fprintf(stderr, "error: --decode-threads (%d) exceeds model '%s' n_threads (%d)\n",
                            cli_decode_threads, sp->id ? sp->id : "?", (int)sp->n_threads);
                    tripi_model_catalog_free(&catalog);
                    server_cleanup_resources(&srv, false);
                    return 2;
                }
                sp->decode_threads = cli_decode_threads;
            }
            if (sp->prefill_threads == 0) any_unset_pf  = true;
            if (sp->decode_threads  == 0) any_unset_dec = true;
        }
        if (any_unset_pf || any_unset_dec) {
            int env_pf = 0, env_dec = 0;
            char env_err[256] = {0};
            if (tripi_config_parse_phase_threads_env_ex(!any_unset_pf, !any_unset_dec,
                                                        &env_pf, &env_dec, env_err, sizeof(env_err)) != 0) {
                fprintf(stderr, "error: %s\n",
                        env_err[0] ? env_err : "invalid TRIPI_PREFILL_THREADS / TRIPI_DECODE_THREADS");
                tripi_model_catalog_free(&catalog);
                server_cleanup_resources(&srv, false);
                return 2;
            }
            for (size_t mi = 0; mi < catalog.n_models; mi++) {
                const TriPiCatalogModelSpec *sp = &catalog.models[mi];
                if (sp->n_threads > 0) {
                    if (sp->prefill_threads == 0 && env_pf > sp->n_threads) {
                        fprintf(stderr, "error: TRIPI_PREFILL_THREADS (%d) exceeds model '%s' n_threads (%d)\n",
                                env_pf, sp->id ? sp->id : "?", (int)sp->n_threads);
                        tripi_model_catalog_free(&catalog);
                        server_cleanup_resources(&srv, false);
                        return 2;
                    }
                    if (sp->decode_threads == 0 && env_dec > sp->n_threads) {
                        fprintf(stderr, "error: TRIPI_DECODE_THREADS (%d) exceeds model '%s' n_threads (%d)\n",
                                env_dec, sp->id ? sp->id : "?", (int)sp->n_threads);
                        tripi_model_catalog_free(&catalog);
                        server_cleanup_resources(&srv, false);
                        return 2;
                    }
                }
            }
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
        lopts.prefill_threads       = cli_prefill_threads;
        lopts.decode_threads        = cli_decode_threads;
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
    factory.resolve_domains     = server_factory_resolve_domains;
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
    if (srv.lora_routing_configured) {
        TriPiServerHealthSummary hs;
        tripi_server_models_health_summary(srv.models, &hs);
        if (!hs.has_primary || !hs.primary_info.has_lora) {
            if (hs.has_primary && hs.primary_info.family == TRIPI_FAMILY_GEMMA4) {
                fprintf(stderr,
                        "[tripi-server] error: --lora-memory-scale/--lora-plain-scale require a runtime --lora adapter; "
                        "Gemma-4 runs fused TNPU0003/TNPU0004 binary graphs (use an offline-merged GGUF)\n");
            } else {
                fprintf(stderr,
                        "[tripi-server] error: --lora-memory-scale/--lora-plain-scale require a primary model loaded with runtime --lora\n");
            }
            server_cleanup_resources(&srv, false);
            return 2;
        }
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

    if (recall_dir && recall_dir[0]) {
        snprintf(srv.p4.recall_dir, sizeof(srv.p4.recall_dir), "%.*s",
                 (int)(sizeof(srv.p4.recall_dir) - 1u), recall_dir);
        cpu_set_t saved_mask;
        bool has_saved = (pthread_getaffinity_np(pthread_self(), sizeof(saved_mask), &saved_mask) == 0);
        tripi_pin_recall_a520();
        srv.recall = tripi_recall_store_open_ex(recall_dir, NULL, NULL, recall_ow, recall_edim, recall_egguf);
        if (has_saved) (void)pthread_setaffinity_np(pthread_self(), sizeof(saved_mask), &saved_mask);
        if (srv.recall && srv.recall_corpus_stats) {
            if (tripi_recall_store_set_corpus_stats(srv.recall, true) == 0) {
                fprintf(stderr, "[tripi-server] opt-in recall corpus stats enabled (mode=%s, distinct_from_llm_aggregation=true)\n",
                        TRIPI_RECALL_CORPUS_STATS_MODE);
            } else {
                fprintf(stderr, "[tripi-server] warning: --recall-corpus-stats unavailable in loaded libtripi_recall\n");
            }
        }
        if (srv.recall && srv.recall_bm25) {
            if (tripi_recall_store_set_bm25(srv.recall, true) == 0) {
                fprintf(stderr, "[tripi-server] opt-in MongrelDB 0.71.0 in-engine BM25 fusion enabled (weight=%.2f)\n",
                        TRIPI_RECALL_DEFAULT_BM25_WEIGHT);
            } else {
                fprintf(stderr, "[tripi-server] warning: --recall-bm25 unavailable (requires MongrelDB 0.71.0+ store with bm25_idx)\n");
            }
        }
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
            snprintf(srv.episodic_cfg.state_dir, sizeof(srv.episodic_cfg.state_dir), "%.*s",
                     (int)(sizeof(srv.episodic_cfg.state_dir) - 1u), recall_dir);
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

    /* Phase 4B Subsystems (all default OFF; fail closed on invalid opt-in config) */
    server_p4_bind_host(&srv);
    {
        char p4_err[256] = {0};
        if (tripi_server_p4_kv_init(&srv.p4) != 0) {
            fprintf(stderr, "[tripi-server] fatal: failed to initialize KV profile telemetry\n");
            server_cleanup_resources(&srv, false);
            return 1;
        }
        TriPiPdfConfig pdf_cfg;
        tripi_pdf_config_default(&pdf_cfg);
        pdf_cfg.enabled = enable_pdf;
        if (tripi_server_p4_media_pdf_init(
                &srv.p4,
                allow_remote_media,
                n_remote_media_origins > 0u ? remote_media_origins : NULL,
                n_remote_media_origins,
                NULL,
                enable_pdf,
                &pdf_cfg,
                p4_err, sizeof(p4_err)) != 0) {
            fprintf(stderr, "error: media/PDF initialization failed: %s\n",
                    p4_err[0] ? p4_err : "unknown error");
            server_cleanup_resources(&srv, false);
            return 2;
        }
        if (tripi_server_p4_files_init(
                &srv.p4,
                artifacts_dir,
                0u, 0u, false,
                enable_webui,
                webui_dir,
                p4_err, sizeof(p4_err)) != 0) {
            fprintf(stderr, "error: artifacts/WebUI initialization failed: %s\n",
                    p4_err[0] ? p4_err : "unknown error");
            server_cleanup_resources(&srv, false);
            return 2;
        }
        char default_hub_dir[1100];
        const char *eff_hub_dir = ollama_hub_dir;
        if (enable_ollama_hub && (!eff_hub_dir || !eff_hub_dir[0])) {
            if (artifacts_dir && artifacts_dir[0]) {
                snprintf(default_hub_dir, sizeof(default_hub_dir), "%s/ollama-hub", artifacts_dir);
                eff_hub_dir = default_hub_dir;
            } else {
                eff_hub_dir = "ollama-hub";
            }
        }
        if (tripi_server_p4_ollama_hub_init(
                &srv.p4,
                enable_ollama_hub,
                eff_hub_dir,
                ollama_hub_allow_remote,
                ollama_hub_allow_push,
                n_ollama_hub_hosts > 0u ? ollama_hub_hosts : NULL,
                n_ollama_hub_hosts,
                NULL,
                p4_err, sizeof(p4_err)) != 0) {
            fprintf(stderr, "error: Ollama Hub initialization failed: %s\n",
                    p4_err[0] ? p4_err : "unknown error");
            server_cleanup_resources(&srv, false);
            return 2;
        }
    }

    /* Phase 5 Subsystems (5B Checkpoint Transfer, 5C Image Edits, 5E Audio & Video) */
    {
        ServerP5InitOpts p5;
        memset(&p5, 0, sizeof(p5));
        p5.enable_ckpt_transfer     = enable_ckpt_transfer;
        p5.ckpt_peer_id             = ckpt_peer_id;
        p5.ckpt_hmac_secret         = (const uint8_t *)ckpt_hmac_secret;
        p5.ckpt_hmac_secret_len     = ckpt_hmac_secret ? strlen(ckpt_hmac_secret) : 0u;
        p5.ckpt_allowed_source_peer = ckpt_allowed_peer;
        p5.whisper_model_path       = whisper_model_path;
        p5.kokoro_model_path        = kokoro_model_path;
        p5.kokoro_voices_dir        = kokoro_voices_dir;
        p5.kokoro_lexicon_path      = kokoro_lexicon_path;
        p5.audio_threads            = cfg.n_threads;
        p5.wan21_model_dir          = wan21_model_dir;
        p5.video_output_dir         = video_output_dir;
        p5.allow_ffmpeg_mux         = allow_ffmpeg_mux;
        p5.video_threads            = cfg.n_threads;
        char p5_err[256] = {0};
        if (server_p5_init(&srv, &p5, p5_err, sizeof(p5_err)) != 0) {
            fprintf(stderr, "error: Phase 5 subsystem initialization failed: %s\n",
                    p5_err[0] ? p5_err : "unknown error");
            server_cleanup_resources(&srv, false);
            return 2;
        }
        ckpt_hmac_secret = NULL;
    }

    if (server_init_router(&srv) != 0) {
        fprintf(stderr, "[tripi-server] fatal: HTTP route registration failed (duplicate, shadowed, or table overflow)\n");
        server_cleanup_resources(&srv, false);
        return 1;
    }
    tripi_http_router_set_server_config(&srv.router, &http_cfg);

    int lfd = -1;
    uint16_t bound_port = 0u;
    char bound_ip[INET6_ADDRSTRLEN] = {0};
    bool bound_is_v6 = false;
    char bind_err[256] = {0};
    if (server_bind_listen_socket(host, port, &lfd, &bound_port,
                                  bound_ip, sizeof(bound_ip), &bound_is_v6,
                                  bind_err, sizeof(bind_err)) != 0) {
        fprintf(stderr, "[tripi-server] %s\n", bind_err[0] ? bind_err : "bind/listen failed");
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
    char listen_addr_str[INET6_ADDRSTRLEN + 16];
    if (bound_is_v6) {
        snprintf(listen_addr_str, sizeof(listen_addr_str), "[%s]:%u", bound_ip, (unsigned)bound_port);
    } else {
        snprintf(listen_addr_str, sizeof(listen_addr_str), "%s:%u",
                 bound_ip[0] ? bound_ip : host, (unsigned)bound_port);
    }
    fprintf(stderr,
            "[tripi-server] Pure-C server listening on %s://%s (mode=%s models=%zu loaded=%u "
            "primary=%s arch=%s template=%s auth=%s tool_parser=%s recall_arbiter=%s otel=%d "
            "load=%.1fms eff_B=%d npu=%d gpu_head=%d mtp_policy=%s has_mtp=%d pld=%d recall=%d grace_ms=%u",
            srv.tls_ctx ? "https" : "http",
            listen_addr_str,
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
    sopts.conn_pool               = srv.conn_pool;
    if (srv.tls_ctx) {
        server_tls_serve_loop(&srv, lfd, &sopts);
        tripi_tls_ctx_begin_shutdown(srv.tls_ctx);
    } else {
        tripi_lifecycle_serve_loop(&srv.lifecycle, lfd, &srv.router, &sopts);
    }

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
