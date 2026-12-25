/*
 * tripi_server_routes_imgedit.c - Self-Contained HTTP Route Handlers for
 *                                 POST /v1/images/edits & POST /v1/images/variations.
 *
 * Strictly server-side: NEVER exported through libtripi_engine.map.
 * Zero abort() or exit() calls, zero mutable globals, full TSan & ASan/LSan safety.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "tripi_server_routes_imgedit.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

struct TriPiServerImgEditState {
    pthread_mutex_t          mu;
    TriPiServerImgEditConfig cfg;
};

static const char *imgedit_http_status_text(int status) {
    switch (status) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 408: return "Request Timeout";
        case 413: return "Payload Too Large";
        case 415: return "Unsupported Media Type";
        case 429: return "Too Many Requests";
        case 499: return "Client Closed Request";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 503: return "Service Unavailable";
        case 507: return "Insufficient Storage";
        default:  return "Error";
    }
}

void tripi_server_imgedit_config_default(TriPiServerImgEditConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    tripi_multipart_limits_default(&cfg->multipart_limits);
    tripi_image_edit_exec_opts_default(&cfg->exec_opts);
    cfg->max_body_bytes = (size_t)cfg->multipart_limits.max_total_bytes;
}

TriPiServerImgEditState *tripi_server_imgedit_create(const TriPiServerImgEditConfig *cfg,
                                                     char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    TriPiServerImgEditState *st = (TriPiServerImgEditState *)calloc(1u, sizeof(*st));
    if (!st) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "OOM allocating image edit route state");
        return NULL;
    }
    if (pthread_mutex_init(&st->mu, NULL) != 0) {
        free(st);
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "failed to initialize route mutex");
        return NULL;
    }

    tripi_server_imgedit_config_default(&st->cfg);
    if (cfg) {
        st->cfg.resolve_backend      = cfg->resolve_backend;
        st->cfg.release_backend      = cfg->release_backend;
        st->cfg.backend_user         = cfg->backend_user;
        st->cfg.registry             = cfg->registry;
        st->cfg.artifacts            = cfg->artifacts;
        st->cfg.url_ttl_sec_override = cfg->url_ttl_sec_override;
        st->cfg.get_principal        = cfg->get_principal;
        st->cfg.note_req_result      = cfg->note_req_result;
        st->cfg.host_user            = cfg->host_user;
        st->cfg.cancel_token         = cfg->cancel_token;
        st->cfg.should_cancel        = cfg->should_cancel;
        st->cfg.cancel_user          = cfg->cancel_user;
        st->cfg.include_tripi_stats  = cfg->include_tripi_stats;

        if (cfg->multipart_limits.max_parts > 0u ||
            cfg->multipart_limits.max_total_bytes > 0u ||
            cfg->multipart_limits.max_part_bytes > 0u) {
            st->cfg.multipart_limits = cfg->multipart_limits;
        }
        if (cfg->exec_opts.steps > 0 || cfg->exec_opts.shift > 0.0f ||
            cfg->exec_opts.limits.max_dim > 0 || cfg->exec_opts.limits.max_pixels > 0u ||
            cfg->exec_opts.limits.max_working_mem_bytes > 0u ||
            cfg->exec_opts.requested_mode != TRIPI_IMG_EDIT_MODE_UNSUPPORTED ||
            cfg->exec_opts.fit_mode != TRIPI_IMG_FIT_CONTAIN_PAD ||
            cfg->exec_opts.mask_source != TRIPI_IMG_MASK_AUTO ||
            cfg->exec_opts.mask_binarize_thresh > 0.0f ||
            cfg->exec_opts.capture_final_latents) {
            st->cfg.exec_opts = cfg->exec_opts;
        }
        if (cfg->max_body_bytes > 0u) {
            st->cfg.max_body_bytes = cfg->max_body_bytes;
        } else if (st->cfg.multipart_limits.max_total_bytes > 0u) {
            st->cfg.max_body_bytes = (size_t)st->cfg.multipart_limits.max_total_bytes;
        }
    }
    return st;
}

void tripi_server_imgedit_destroy(TriPiServerImgEditState *st) {
    if (!st) return;
    pthread_mutex_destroy(&st->mu);
    free(st);
}

void tripi_server_imgedit_set_artifacts(TriPiServerImgEditState *st,
                                        TriPiArtifactStore *artifacts) {
    if (!st) return;
    pthread_mutex_lock(&st->mu);
    st->cfg.artifacts = artifacts;
    pthread_mutex_unlock(&st->mu);
}

void tripi_server_imgedit_set_registry(TriPiServerImgEditState *st,
                                       const TriPiImageEditRegistry *registry) {
    if (!st) return;
    pthread_mutex_lock(&st->mu);
    st->cfg.registry = registry;
    pthread_mutex_unlock(&st->mu);
}

/* ============================================================================
 * Per-Request Streaming Multipart Context & Route Handlers
 * ============================================================================ */

typedef struct {
    TriPiServerImgEditState     *st;
    TriPiServerImgEditConfig     cfg_snap;
    TriPiImageEditOp             op;
    TriPiImageEditStreamParser  *sp;
    TriPiAuthPrincipal           principal;
    bool                         has_principal;
    bool                         failed;
    TriPiImageEditError          err_code;
    char                         err_msg[256];
} ImgEditStreamCtx;

static void imgedit_note_result(const TriPiServerImgEditConfig *cfg, bool ok) {
    if (cfg && cfg->note_req_result) {
        cfg->note_req_result(ok, cfg->host_user);
    }
}

static bool imgedit_is_multipart_ct(const char *ct) {
    if (!ct || !ct[0]) return false;
    while (*ct == ' ' || *ct == '\t') ct++;
    if (strncasecmp(ct, "multipart/form-data", 19u) != 0) return false;
    char next = ct[19];
    return (next == '\0' || next == ';' || next == ' ' || next == '\t');
}

static void imgedit_ctx_free(ImgEditStreamCtx *ctx) {
    if (!ctx) return;
    tripi_image_edit_stream_destroy(ctx->sp);
    ctx->sp = NULL;
    free(ctx);
}

static int imgedit_stream_on_begin_op(TriPiHttpConn *conn,
                                      const TriPiHttpReq *req,
                                      TriPiServerImgEditState *st,
                                      TriPiImageEditOp op,
                                      void **out_stream_ctx) {
    if (out_stream_ctx) *out_stream_ctx = NULL;
    if (!st || !conn || !req) {
        if (conn) {
            (void)tripi_http_conn_send_openai_error(conn, 500, "Internal Server Error",
                                                    "image edit route state is uninitialized");
        }
        return -1;
    }

    TriPiServerImgEditConfig snap;
    pthread_mutex_lock(&st->mu);
    snap = st->cfg;
    pthread_mutex_unlock(&st->mu);

    /* Fail closed cleanly with 503 BEFORE reading body when no backend is configured */
    bool has_backend_source = (snap.resolve_backend != NULL) ||
                              (snap.registry != NULL && tripi_image_edit_registry_count(snap.registry) > 0u);
    if (!has_backend_source) {
        imgedit_note_result(&snap, false);
        (void)tripi_http_conn_send_openai_error(
            conn, 503, "Service Unavailable",
            "no image-edit backend is configured on this server");
        return -1;
    }

    if (!req->has_content_type || req->content_type_dup || req->content_type_truncated) {
        imgedit_note_result(&snap, false);
        (void)tripi_http_conn_send_openai_error(
            conn, 400, "Bad Request",
            "missing or invalid Content-Type header (expected multipart/form-data)");
        return -1;
    }
    if (!imgedit_is_multipart_ct(req->content_type)) {
        imgedit_note_result(&snap, false);
        (void)tripi_http_conn_send_openai_error(
            conn, 415, "Unsupported Media Type",
            "Content-Type must be multipart/form-data");
        return -1;
    }

    ImgEditStreamCtx *ctx = (ImgEditStreamCtx *)calloc(1u, sizeof(*ctx));
    if (!ctx) {
        imgedit_note_result(&snap, false);
        (void)tripi_http_conn_send_openai_error(conn, 500, "Internal Server Error", "out of memory");
        return -1;
    }
    ctx->st       = st;
    ctx->cfg_snap = snap;
    ctx->op       = op;

    if (snap.get_principal) {
        ctx->has_principal = snap.get_principal(conn, &ctx->principal, snap.host_user);
    }

    TriPiImageEditError ierr = TRIPI_IMGEDIT_OK;
    char err[256] = {0};
    ctx->sp = tripi_image_edit_stream_init(op, req->content_type, &snap.multipart_limits,
                                           &ierr, err, sizeof(err));
    if (!ctx->sp) {
        int http_st = tripi_image_edit_error_http_status(ierr);
        imgedit_ctx_free(ctx);
        imgedit_note_result(&snap, false);
        (void)tripi_http_conn_send_openai_error(
            conn, http_st, imgedit_http_status_text(http_st),
            err[0] ? err : tripi_image_edit_error_str(ierr));
        return -1;
    }

    if (out_stream_ctx) *out_stream_ctx = ctx;
    return 0;
}

static int imgedit_edits_on_begin(TriPiHttpConn *conn, const TriPiHttpReq *req,
                                  void *route_ctx, void **out_stream_ctx) {
    return imgedit_stream_on_begin_op(conn, req, (TriPiServerImgEditState *)route_ctx,
                                      TRIPI_IMG_OP_EDIT, out_stream_ctx);
}

static int imgedit_variations_on_begin(TriPiHttpConn *conn, const TriPiHttpReq *req,
                                       void *route_ctx, void **out_stream_ctx) {
    return imgedit_stream_on_begin_op(conn, req, (TriPiServerImgEditState *)route_ctx,
                                      TRIPI_IMG_OP_VARIATION, out_stream_ctx);
}

static int imgedit_stream_on_chunk(TriPiHttpConn *conn, const TriPiHttpReq *req,
                                   const uint8_t *data, size_t len,
                                   void *route_ctx, void *stream_ctx) {
    (void)conn; (void)req; (void)route_ctx;
    ImgEditStreamCtx *ctx = (ImgEditStreamCtx *)stream_ctx;
    if (!ctx || !ctx->sp) return -1;
    if (ctx->failed) return -1;

    TriPiImageEditError rc = tripi_image_edit_stream_feed(
        ctx->sp, data, len, ctx->err_msg, sizeof(ctx->err_msg));
    if (rc != TRIPI_IMGEDIT_OK) {
        ctx->failed   = true;
        ctx->err_code = rc;
        return -1;
    }
    return 0;
}

static void imgedit_stream_on_abort(TriPiHttpConn *conn, const TriPiHttpReq *req,
                                    TriPiHttpStreamAbortReason reason,
                                    void *route_ctx, void *stream_ctx) {
    (void)req; (void)route_ctx;
    ImgEditStreamCtx *ctx = (ImgEditStreamCtx *)stream_ctx;
    if (!ctx) return;

    if (conn && !conn->headers_sent &&
        reason != TRIPI_HTTP_STREAM_ABORT_DISCONNECT &&
        reason != TRIPI_HTTP_STREAM_ABORT_WRITE_ERROR) {
        int http_st = 400;
        const char *msg = "multipart image request aborted";
        switch (reason) {
            case TRIPI_HTTP_STREAM_ABORT_SINK_ERROR:
                http_st = tripi_image_edit_error_http_status(ctx->err_code);
                msg = ctx->err_msg[0] ? ctx->err_msg : tripi_image_edit_error_str(ctx->err_code);
                break;
            case TRIPI_HTTP_STREAM_ABORT_PAYLOAD_TOO_LARGE:
                http_st = 413;
                msg = "multipart image payload exceeds configured limit";
                break;
            case TRIPI_HTTP_STREAM_ABORT_TIMEOUT:
                http_st = 408;
                msg = "timed out reading multipart image request body";
                break;
            case TRIPI_HTTP_STREAM_ABORT_SHUTDOWN:
                http_st = 503;
                msg = "server is shutting down";
                break;
            case TRIPI_HTTP_STREAM_ABORT_PROTOCOL_ERROR:
            default:
                http_st = 400;
                msg = "malformed HTTP request body framing";
                break;
        }
        (void)tripi_http_conn_send_openai_error(conn, http_st, imgedit_http_status_text(http_st), msg);
    }

    imgedit_note_result(&ctx->cfg_snap, false);
    imgedit_ctx_free(ctx);
}

static void imgedit_stream_on_finish(TriPiHttpConn *conn, const TriPiHttpReq *req,
                                     size_t total_body_bytes,
                                     void *route_ctx, void *stream_ctx) {
    (void)req; (void)total_body_bytes; (void)route_ctx;
    ImgEditStreamCtx *ctx = (ImgEditStreamCtx *)stream_ctx;
    if (!ctx) return;

    const TriPiServerImgEditConfig *cfg = &ctx->cfg_snap;
    char err[256] = {0};

    TriPiImageEditRequest edit_req;
    memset(&edit_req, 0, sizeof(edit_req));
    TriPiImageEditError rc = tripi_image_edit_stream_finish(ctx->sp, &edit_req, err, sizeof(err));
    if (rc != TRIPI_IMGEDIT_OK) {
        int http_st = tripi_image_edit_error_http_status(rc);
        (void)tripi_http_conn_send_openai_error(conn, http_st, imgedit_http_status_text(http_st),
                                                err[0] ? err : tripi_image_edit_error_str(rc));
        imgedit_note_result(cfg, false);
        imgedit_ctx_free(ctx);
        return;
    }

    /* Fail closed before VAE/DiT execution if response_format="url" without artifact store */
    if (edit_req.response_format == TRIPI_IMG_RESP_FMT_URL && !cfg->artifacts) {
        (void)tripi_http_conn_send_openai_error(
            conn, 503, "Service Unavailable",
            "response_format='url' requires --artifacts-dir");
        tripi_image_edit_request_free(&edit_req);
        imgedit_note_result(cfg, false);
        imgedit_ctx_free(ctx);
        return;
    }

    /* Resolve image-edit backend (dynamic resolver first, then registry fallback) */
    TriPiImageEditBackend backend;
    memset(&backend, 0, sizeof(backend));
    void *lease = NULL;
    bool has_lease = false;

    if (cfg->resolve_backend) {
        int res_http = 503;
        if (cfg->resolve_backend(edit_req.model, ctx->op, &backend, &lease,
                                 &res_http, err, sizeof(err), cfg->backend_user) != 0) {
            if (res_http < 400 || res_http > 599) res_http = 503;
            (void)tripi_http_conn_send_openai_error(
                conn, res_http, imgedit_http_status_text(res_http),
                err[0] ? err : "image-edit backend unavailable");
            tripi_image_edit_request_free(&edit_req);
            imgedit_note_result(cfg, false);
            imgedit_ctx_free(ctx);
            return;
        }
        has_lease = true;
    } else if (cfg->registry) {
        if (!tripi_image_edit_registry_resolve(cfg->registry, edit_req.model, &backend)) {
            int http_st = 503;
            if (edit_req.model[0]) {
                TriPiImageFamily fam = tripi_image_edit_family_from_name(edit_req.model);
                if (fam != TRIPI_IMG_FAMILY_UNKNOWN &&
                    fam != TRIPI_IMG_FAMILY_ANIMA &&
                    fam != TRIPI_IMG_FAMILY_IDEOGRAM4) {
                    http_st = 400;
                    snprintf(err, sizeof(err),
                             "model '%s' does not support /v1/images/%s",
                             edit_req.model,
                             (ctx->op == TRIPI_IMG_OP_EDIT) ? "edits" : "variations");
                } else {
                    http_st = 501;
                    snprintf(err, sizeof(err),
                             "image-edit backend for model '%s' is not loaded",
                             edit_req.model);
                }
            } else {
                http_st = 503;
                snprintf(err, sizeof(err), "no image-edit backend is configured");
            }
            (void)tripi_http_conn_send_openai_error(
                conn, http_st, imgedit_http_status_text(http_st), err);
            tripi_image_edit_request_free(&edit_req);
            imgedit_note_result(cfg, false);
            imgedit_ctx_free(ctx);
            return;
        }
    } else {
        (void)tripi_http_conn_send_openai_error(
            conn, 503, "Service Unavailable",
            "no image-edit backend is configured");
        tripi_image_edit_request_free(&edit_req);
        imgedit_note_result(cfg, false);
        imgedit_ctx_free(ctx);
        return;
    }

    TriPiImageEditExecOpts eopts = cfg->exec_opts;
    if (!eopts.cancel_token && cfg->cancel_token) eopts.cancel_token = cfg->cancel_token;
    if (!eopts.should_cancel && cfg->should_cancel) {
        eopts.should_cancel = cfg->should_cancel;
        eopts.cancel_user   = cfg->cancel_user;
    }

    TriPiImageEditResult res;
    memset(&res, 0, sizeof(res));
    rc = tripi_image_edit_execute(&edit_req, &backend, &eopts, &res, err, sizeof(err));

    if (has_lease && cfg->release_backend) {
        cfg->release_backend(lease, cfg->backend_user);
    }

    if (rc != TRIPI_IMGEDIT_OK) {
        int http_st = tripi_image_edit_error_http_status(rc);
        (void)tripi_http_conn_send_openai_error(
            conn, http_st, imgedit_http_status_text(http_st),
            err[0] ? err : tripi_image_edit_error_str(rc));
        tripi_image_edit_result_free(&res);
        tripi_image_edit_request_free(&edit_req);
        imgedit_note_result(cfg, false);
        imgedit_ctx_free(ctx);
        return;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 4096u);
    rc = tripi_image_edit_deliver_response(
        &res, edit_req.response_format, cfg->artifacts,
        ctx->has_principal ? &ctx->principal : NULL,
        cfg->url_ttl_sec_override, 0, cfg->include_tripi_stats,
        &jb, NULL, 0u, NULL, err, sizeof(err));

    tripi_image_edit_result_free(&res);
    tripi_image_edit_request_free(&edit_req);

    if (rc != TRIPI_IMGEDIT_OK) {
        tripi_jb_free(&jb);
        int http_st = (rc == TRIPI_IMGEDIT_ERR_ARTIFACT) ? 503 : tripi_image_edit_error_http_status(rc);
        (void)tripi_http_conn_send_openai_error(
            conn, http_st, imgedit_http_status_text(http_st),
            err[0] ? err : tripi_image_edit_error_str(rc));
        imgedit_note_result(cfg, false);
        imgedit_ctx_free(ctx);
        return;
    }

    int send_rc = tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
    imgedit_note_result(cfg, send_rc == TRIPI_HTTP_SEND_OK);
    imgedit_ctx_free(ctx);
}

static const TriPiHttpStreamSink k_imgedit_edits_sink = {
    .on_begin        = imgedit_edits_on_begin,
    .on_chunk        = imgedit_stream_on_chunk,
    .on_finish       = imgedit_stream_on_finish,
    .on_abort        = imgedit_stream_on_abort,
    .max_chunks      = 0u,
    .max_wire_bytes  = 0u,
    .body_timeout_ms = 0
};

static const TriPiHttpStreamSink k_imgedit_variations_sink = {
    .on_begin        = imgedit_variations_on_begin,
    .on_chunk        = imgedit_stream_on_chunk,
    .on_finish       = imgedit_stream_on_finish,
    .on_abort        = imgedit_stream_on_abort,
    .max_chunks      = 0u,
    .max_wire_bytes  = 0u,
    .body_timeout_ms = 0
};

int tripi_server_imgedit_register_routes(TriPiHttpRouter *router,
                                         TriPiServerImgEditState *st) {
    if (!router || !st) return -1;

    pthread_mutex_lock(&st->mu);
    size_t cap = st->cfg.max_body_bytes;
    if (cap == 0u) cap = (size_t)st->cfg.multipart_limits.max_total_bytes;
    if (cap == 0u) cap = (size_t)TRIPI_MP_DEFAULT_MAX_TOTAL_BYTES;
    pthread_mutex_unlock(&st->mu);

    if (tripi_http_router_add_stream(router, "POST", "/v1/images/edits",
                                     false, TRIPI_HTTP_ROUTE_INFERENCE, cap,
                                     &k_imgedit_edits_sink, st) != 0) {
        return -1;
    }
    if (tripi_http_router_add_stream(router, "POST", "/v1/images/variations",
                                     false, TRIPI_HTTP_ROUTE_INFERENCE, cap,
                                     &k_imgedit_variations_sink, st) != 0) {
        return -1;
    }
    return 0;
}
