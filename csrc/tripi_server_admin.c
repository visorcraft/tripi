/*
 * tripi_server_admin.c - Scoped Admin Operations & Shared Residency Policy Guard (Wave 6 Task S6).
 *
 * Strictly server-only (zero abort()/exit(), zero libtripi_engine.map exports).
 */
#define _GNU_SOURCE

#include "tripi_server_admin.h"

#include <inttypes.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tripi_json.h"
#include "tripi_tools.h"

static void admin_set_err(char *err_buf, size_t err_cap, const char *fmt, ...) {
    if (!err_buf || err_cap == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err_buf, err_cap, fmt, ap);
    va_end(ap);
}

static const char *admin_status_text(int st) {
    switch (st) {
        case 200: return "OK";
        case 202: return "Accepted";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 409: return "Conflict";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default:  return "Error";
    }
}

static void admin_send_error(TriPiHttpConn *conn, int status, int retry_after_s,
                             const char *code, const char *msg) {
    const char *st_txt = admin_status_text(status);
    const char *m = (msg && msg[0]) ? msg : st_txt;
    const char *etype = (status == 401) ? "authentication_error"
                      : (status == 403) ? "permission_error"
                      : (status >= 500) ? "server_error" : "invalid_request_error";
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, strlen(m) + 128u);
    tripi_format_error(&jb, etype, code, NULL, m);
    if (retry_after_s > 0) {
        char extra[64];
        snprintf(extra, sizeof(extra), "Retry-After: %d\r\n", retry_after_s);
        (void)tripi_http_conn_send_json_ex(conn, status, st_txt, extra, jb.buf, jb.len);
    } else {
        (void)tripi_http_conn_send_json(conn, status, st_txt, jb.buf, jb.len);
    }
    tripi_jb_free(&jb);
}

/* Defense-in-depth H2 authorization guard: guarantees 401/403/503 enforcement even if
 * routes are mounted on a standalone router without an external pre-body authz hook. */
static bool admin_verify_auth(const TriPiServerAdminContext *ctx,
                              TriPiHttpConn *conn,
                              const TriPiHttpReq *req) {
    if (!ctx || !ctx->auth) {
        admin_send_error(conn, 503, 0, "admin_disabled",
                         "administration endpoints require scoped --auth-config with --enable-admin");
        return false;
    }
    TriPiAuthPrincipal princ;
    TriPiHttpAuthzDecision dec;
    memset(&princ, 0, sizeof(princ));
    memset(&dec, 0, sizeof(dec));
    if (tripi_auth_authorize_http(ctx->auth, req, conn ? conn->matched_route : NULL,
                                  &princ, &dec) != 0 ||
        dec.action != TRIPI_HTTP_AUTHZ_ALLOW) {
        int st = (dec.status >= 400 && dec.status <= 599) ? dec.status : 403;
        admin_send_error(conn, st, dec.retry_after_s, NULL,
                         dec.message ? dec.message : "admin authorization denied");
        return false;
    }
    if (!tripi_auth_can_mutate_model(ctx->auth, &princ)) {
        int st = tripi_auth_admin_enabled(ctx->auth) ? 403 : 503;
        admin_send_error(conn, st, 0, NULL,
                         (st == 503) ? "administration endpoints are disabled by configuration"
                                     : "explicit admin scope required");
        return false;
    }
    return true;
}

/* Parse optional JSON body {"drain_timeout_ms": <0..600000>} (empty body or {} inherits default). */
static int admin_parse_optional_drain_timeout(const TriPiHttpReq *req,
                                              uint32_t default_ms,
                                              uint32_t *out_ms,
                                              char *err_buf, size_t err_cap) {
    if (out_ms) *out_ms = default_ms;
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!req || !req->body || req->body_len == 0u) return 0;

    /* Allow whitespace-only body */
    bool all_ws = true;
    for (size_t i = 0u; i < req->body_len; i++) {
        unsigned char c = (unsigned char)req->body[i];
        if (c == '\0') {
            admin_set_err(err_buf, err_cap, "embedded NUL byte in admin request body");
            return -1;
        }
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n') {
            all_ws = false;
            break;
        }
    }
    if (all_ws) return 0;

    char parse_err[128] = {0};
    TriPiJson *j = tripi_json_parse_ex(req->body, req->body_len, TRIPI_JSON_PARSE_STRICT,
                                       parse_err, sizeof(parse_err));
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        admin_set_err(err_buf, err_cap, "%s",
                      parse_err[0] ? parse_err : "admin request body must be a JSON object or empty");
        return -1;
    }

    for (size_t i = 0u; i < j->v.obj.len; i++) {
        const char *k = j->v.obj.keys[i];
        if (!k || strcmp(k, "drain_timeout_ms") != 0) {
            tripi_json_free(j);
            admin_set_err(err_buf, err_cap, "unknown field '%s' in admin request body",
                          k ? k : "");
            return -1;
        }
    }

    const TriPiJson *jt = tripi_json_get(j, "drain_timeout_ms");
    if (jt && jt->type != TRIPI_JSON_NULL) {
        if (jt->type != TRIPI_JSON_NUMBER || !isfinite(jt->v.num) ||
            floor(jt->v.num) != jt->v.num ||
            jt->v.num < 0.0 || jt->v.num > (double)TRIPI_LIFECYCLE_MAX_GRACE_MS) {
            tripi_json_free(j);
            admin_set_err(err_buf, err_cap,
                          "drain_timeout_ms must be an integer in [0, %u]",
                          (unsigned)TRIPI_LIFECYCLE_MAX_GRACE_MS);
            return -1;
        }
        if (out_ms) *out_ms = (uint32_t)(uint64_t)jt->v.num;
    }

    tripi_json_free(j);
    return 0;
}

/* ============================================================================
 * Public Path Parser & Policy Permission Helpers
 * ============================================================================ */

void tripi_admin_ctx_init(TriPiServerAdminContext *ctx,
                          TriPiServerLifecycle *lifecycle,
                          TriPiModelManager *manager,
                          const TriPiAuth *auth,
                          uint32_t model_drain_timeout_ms) {
    if (!ctx) return;
    memset(ctx, 0, sizeof(*ctx));
    ctx->lifecycle              = lifecycle;
    ctx->manager                = manager;
    ctx->auth                   = auth;
    ctx->model_drain_timeout_ms = model_drain_timeout_ms;
}

int tripi_admin_parse_model_action_path(const char *path,
                                        char *out_model_id, size_t id_cap,
                                        TriPiAdminModelAction *out_action,
                                        int *out_http_status,
                                        char *err_buf, size_t err_cap) {
    static const char k_prefix[] = "/v1/admin/models/";
    static const char k_unload[] = "/unload";
    static const char k_reload[] = "/reload";

    if (out_model_id && id_cap > 0u) out_model_id[0] = '\0';
    if (out_action) *out_action = TRIPI_ADMIN_ACTION_NONE;
    if (out_http_status) *out_http_status = 404;
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';

    if (!path || strncmp(path, k_prefix, sizeof(k_prefix) - 1u) != 0) {
        admin_set_err(err_buf, err_cap, "unknown admin endpoint");
        return -1;
    }

    const char *rest = path + (sizeof(k_prefix) - 1u);
    size_t rest_len  = strlen(rest);
    if (rest_len == 0u || memchr(rest, '?', rest_len) != NULL || memchr(rest, '#', rest_len) != NULL) {
        if (out_http_status) *out_http_status = 404;
        admin_set_err(err_buf, err_cap, "invalid admin model path");
        return -1;
    }

    TriPiAdminModelAction act = TRIPI_ADMIN_ACTION_NONE;
    size_t sfx_len = 0u;
    if (rest_len >= sizeof(k_unload) - 1u &&
        memcmp(rest + rest_len - (sizeof(k_unload) - 1u), k_unload, sizeof(k_unload) - 1u) == 0) {
        act     = TRIPI_ADMIN_ACTION_UNLOAD;
        sfx_len = sizeof(k_unload) - 1u;
    } else if (rest_len >= sizeof(k_reload) - 1u &&
               memcmp(rest + rest_len - (sizeof(k_reload) - 1u), k_reload, sizeof(k_reload) - 1u) == 0) {
        act     = TRIPI_ADMIN_ACTION_RELOAD;
        sfx_len = sizeof(k_reload) - 1u;
    } else {
        if (out_http_status) *out_http_status = 404;
        admin_set_err(err_buf, err_cap,
                      "unknown admin model action (expected exact /unload or /reload suffix)");
        return -1;
    }

    size_t id_len = rest_len - sfx_len;
    if (id_len == 0u) {
        if (out_http_status) *out_http_status = 400;
        admin_set_err(err_buf, err_cap, "missing model id in admin path");
        return -1;
    }
    if (tripi_model_id_validate(rest, id_len, err_buf, err_cap) != 0) {
        if (out_http_status) *out_http_status = 400;
        return -1;
    }
    if (out_model_id) {
        if (id_len >= id_cap) {
            if (out_http_status) *out_http_status = 400;
            admin_set_err(err_buf, err_cap, "model id exceeds buffer capacity");
            return -1;
        }
        memcpy(out_model_id, rest, id_len);
        out_model_id[id_len] = '\0';
    }
    if (out_action) *out_action = act;
    if (out_http_status) *out_http_status = 200;
    return 0;
}

void tripi_admin_build_keep_alive_policy_ctx(const TriPiAuth *auth,
                                             const TriPiAuthPrincipal *principal,
                                             TriPiKeepAlivePolicyCtx *out_ctx) {
    if (!out_ctx) return;
    memset(out_ctx, 0, sizeof(*out_ctx));
    if (!auth) return;
    if (tripi_auth_mode(auth) == TRIPI_AUTH_MODE_SCOPED) {
        out_ctx->shared_scoped_deployment  = true;
        out_ctx->has_policy_mutation_scope = tripi_auth_can_mutate_model(auth, principal);
    }
}

int tripi_admin_check_keep_alive_permission(const TriPiAuth *auth,
                                            const TriPiAuthPrincipal *principal,
                                            TriPiModelManager *mgr_opt,
                                            const char *model_id_opt,
                                            int64_t ttl_ms,
                                            int *out_http_status,
                                            char *err_buf, size_t err_cap) {
    if (out_http_status) *out_http_status = 200;
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';

    TriPiKeepAlivePolicyCtx pol;
    tripi_admin_build_keep_alive_policy_ctx(auth, principal, &pol);

    TriPiModelMgrStatus st = tripi_model_manager_check_keep_alive_policy(
        mgr_opt, model_id_opt, ttl_ms, &pol, err_buf, err_cap);
    if (st == TRIPI_MM_OK) {
        return 0;
    }
    if (st == TRIPI_MM_ERR_NOT_FOUND) {
        if (out_http_status) *out_http_status = 404;
        return -1;
    }
    if (st == TRIPI_MM_ERR_INVAL) {
        if (out_http_status) *out_http_status = 400;
        return -1;
    }
    /* Forbidden policy mutation in scoped mode: distinguish admin scope present but
     * --enable-admin disabled (503) from missing admin scope (403). */
    bool has_admin_scope = (principal && principal->authenticated &&
                            (principal->scopes & TRIPI_AUTH_SCOPE_ADMIN) != 0u);
    if (auth && tripi_auth_mode(auth) == TRIPI_AUTH_MODE_SCOPED &&
        has_admin_scope && !tripi_auth_admin_enabled(auth)) {
        if (out_http_status) *out_http_status = 503;
        admin_set_err(err_buf, err_cap,
                      "model residency policy mutation is disabled (start server with --enable-admin)");
        return -1;
    }
    if (out_http_status) *out_http_status = 403;
    return -1;
}

/* ============================================================================
 * Scoped POST Admin Handlers (Zero Unrelated Locks Held Across Waits)
 * ============================================================================ */

static void handle_admin_drain(TriPiHttpConn *conn, const TriPiHttpReq *req, void *user) {
    TriPiServerAdminContext *ctx = (TriPiServerAdminContext *)user;
    if (!admin_verify_auth(ctx, conn, req)) return;
    if (!ctx->lifecycle) {
        admin_send_error(conn, 503, 0, "lifecycle_unavailable", "server lifecycle not initialized");
        return;
    }

    if (tripi_lifecycle_state(ctx->lifecycle) == TRIPI_SRV_STOPPING ||
        tripi_lifecycle_begin_drain(ctx->lifecycle, /*for_shutdown=*/false) != 0) {
        admin_send_error(conn, 503, 0, "server_stopping",
                         "server is already stopping and cannot enter draining state");
        return;
    }

    TriPiLifecycleStats st;
    tripi_lifecycle_get_stats(ctx->lifecycle, &st);

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    tripi_jb_printf(&jb,
        "{\"status\":\"draining\",\"state\":\"%s\",\"ready\":false"
        ",\"in_flight_requests\":%d,\"in_flight_inference\":%d,\"in_flight_control\":%d}",
        tripi_lifecycle_state_str(st.state),
        st.in_flight_requests, st.in_flight_inference, st.in_flight_control);
    (void)tripi_http_conn_send_json(conn, 202, "Accepted", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void handle_admin_resume(TriPiHttpConn *conn, const TriPiHttpReq *req, void *user) {
    TriPiServerAdminContext *ctx = (TriPiServerAdminContext *)user;
    if (!admin_verify_auth(ctx, conn, req)) return;
    if (!ctx->lifecycle) {
        admin_send_error(conn, 503, 0, "lifecycle_unavailable", "server lifecycle not initialized");
        return;
    }

    TriPiServerState cur = tripi_lifecycle_state(ctx->lifecycle);
    if (cur == TRIPI_SRV_STOPPING || tripi_lifecycle_is_shutdown_draining(ctx->lifecycle)) {
        admin_send_error(conn, 409, 0, "server_stopping",
                         "cannot resume server after terminal STOPPING or shutdown drain");
        return;
    }

    if (tripi_lifecycle_resume(ctx->lifecycle) != 0) {
        TriPiServerState after = tripi_lifecycle_state(ctx->lifecycle);
        if (after == TRIPI_SRV_STOPPING || tripi_lifecycle_is_shutdown_draining(ctx->lifecycle)) {
            admin_send_error(conn, 409, 0, "server_stopping",
                             "cannot resume server after terminal STOPPING or shutdown drain");
        } else {
            admin_send_error(conn, 503, 1, "server_not_ready",
                             "server cannot resume while readiness components are unavailable");
        }
        return;
    }

    TriPiLifecycleStats st;
    tripi_lifecycle_get_stats(ctx->lifecycle, &st);

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 192u);
    tripi_jb_printf(&jb,
        "{\"status\":\"ready\",\"state\":\"%s\",\"ready\":%s}",
        tripi_lifecycle_state_str(st.state), st.ready ? "true" : "false");
    (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void handle_admin_model_action(TriPiHttpConn *conn, const TriPiHttpReq *req, void *user) {
    TriPiServerAdminContext *ctx = (TriPiServerAdminContext *)user;
    if (!admin_verify_auth(ctx, conn, req)) return;
    if (!ctx->manager) {
        admin_send_error(conn, 503, 0, "manager_unavailable", "model manager not initialized");
        return;
    }

    char model_id[TRIPI_CATALOG_ID_MAX_LEN + 1u];
    TriPiAdminModelAction act = TRIPI_ADMIN_ACTION_NONE;
    int parse_http = 404;
    char err[256] = {0};
    if (tripi_admin_parse_model_action_path(req->path, model_id, sizeof(model_id),
                                            &act, &parse_http, err, sizeof(err)) != 0) {
        admin_send_error(conn, parse_http, 0,
                         (parse_http == 404) ? "not_found" : "invalid_model_id",
                         err[0] ? err : "invalid admin model route");
        return;
    }

    uint32_t eff_timeout_ms = ctx->model_drain_timeout_ms;
    if (admin_parse_optional_drain_timeout(req, ctx->model_drain_timeout_ms,
                                           &eff_timeout_ms, err, sizeof(err)) != 0) {
        admin_send_error(conn, 400, 0, "invalid_request",
                         err[0] ? err : "invalid admin request body");
        return;
    }

    /* Strictly zero server/admin locks held across potentially slow drain/unload/reload waits! */
    if (act == TRIPI_ADMIN_ACTION_UNLOAD) {
        TriPiModelMgrStatus mst = tripi_model_manager_unload(
            ctx->manager, model_id, (int32_t)eff_timeout_ms, err, sizeof(err));
        if (mst == TRIPI_MM_ERR_NOT_FOUND) {
            admin_send_error(conn, 404, 0, "model_not_found",
                             err[0] ? err : "unknown model");
            return;
        }
        if (mst == TRIPI_MM_ERR_ALREADY_EMPTY) {
            admin_send_error(conn, 409, 0, "already_empty",
                             err[0] ? err : "model is already EMPTY");
            return;
        }
        if (mst == TRIPI_MM_ERR_BUSY || mst == TRIPI_MM_ERR_DRAINING ||
            mst == TRIPI_MM_ERR_TIMEOUT || mst == TRIPI_MM_ERR_SHUTDOWN) {
            admin_send_error(conn, 503, 1,
                             (mst == TRIPI_MM_ERR_TIMEOUT) ? "drain_timeout" : "model_busy",
                             err[0] ? err : "model unload busy or drain timed out");
            return;
        }
        if (mst != TRIPI_MM_OK) {
            admin_send_error(conn, 500, 0, "unload_failed",
                             err[0] ? err : "model unload failed");
            return;
        }

        TriPiModelSnapshot snap;
        memset(&snap, 0, sizeof(snap));
        (void)tripi_model_manager_snapshot(ctx->manager, model_id, &snap);

        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 256u);
        tripi_jb_puts(&jb, "{\"id\":");
        tripi_jb_cstr(&jb, snap.id[0] ? snap.id : model_id);
        tripi_jb_puts(&jb, ",\"state\":");
        tripi_jb_cstr(&jb, tripi_model_state_name(snap.state));
        tripi_jb_printf(&jb, ",\"generation\":%llu,\"action\":\"unload\"}",
                        (unsigned long long)snap.generation);
        (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
        tripi_jb_free(&jb);
        return;
    }

    /* TRIPI_ADMIN_ACTION_RELOAD */
    uint64_t new_gen = 0u;
    TriPiModelMgrStatus mst = tripi_model_manager_reload(
        ctx->manager, model_id, (int32_t)eff_timeout_ms, &new_gen, err, sizeof(err));
    if (mst == TRIPI_MM_ERR_NOT_FOUND) {
        admin_send_error(conn, 404, 0, "model_not_found",
                         err[0] ? err : "unknown model");
        return;
    }
    if (mst == TRIPI_MM_ERR_BUSY || mst == TRIPI_MM_ERR_DRAINING ||
        mst == TRIPI_MM_ERR_TIMEOUT || mst == TRIPI_MM_ERR_CAPACITY ||
        mst == TRIPI_MM_ERR_DEVICE_BUSY || mst == TRIPI_MM_ERR_SHUTDOWN) {
        admin_send_error(conn, 503, 1,
                         (mst == TRIPI_MM_ERR_TIMEOUT) ? "drain_timeout" : "model_busy",
                         err[0] ? err : "model reload busy or drain timed out");
        return;
    }
    if (mst != TRIPI_MM_OK) {
        admin_send_error(conn, 500, 0, "reload_failed",
                         err[0] ? err : "model reload failed");
        return;
    }

    TriPiModelSnapshot snap;
    memset(&snap, 0, sizeof(snap));
    (void)tripi_model_manager_snapshot(ctx->manager, model_id, &snap);

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    tripi_jb_puts(&jb, "{\"id\":");
    tripi_jb_cstr(&jb, snap.id[0] ? snap.id : model_id);
    tripi_jb_puts(&jb, ",\"state\":");
    tripi_jb_cstr(&jb, tripi_model_state_name(snap.state));
    tripi_jb_printf(&jb, ",\"generation\":%llu,\"action\":\"reload\"}",
                    (unsigned long long)(new_gen ? new_gen : snap.generation));
    (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

int tripi_admin_register_routes(TriPiHttpRouter *router, TriPiServerAdminContext *ctx) {
    if (!router || !ctx) return -1;
    const uint32_t flags = TRIPI_HTTP_ROUTE_ADMIN | TRIPI_HTTP_ROUTE_CONTROL;
    if (tripi_http_router_add_conn(router, "POST", "/v1/admin/drain",   false, flags, handle_admin_drain,        ctx) != 0) return -1;
    if (tripi_http_router_add_conn(router, "POST", "/v1/admin/resume",  false, flags, handle_admin_resume,       ctx) != 0) return -1;
    if (tripi_http_router_add_conn(router, "POST", "/v1/admin/models/", true,  flags, handle_admin_model_action, ctx) != 0) return -1;
    return 0;
}
