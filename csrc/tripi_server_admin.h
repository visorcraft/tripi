/*
 * tripi_server_admin.h - Scoped Admin Operations & Shared Residency Policy Guard (Wave 6 Task S6).
 *
 * Strictly server-only module (NEVER exported in libtripi_engine.map, zero abort()/exit()).
 *
 * Mounted POST routes (all require explicit H2 `admin` scope + `--enable-admin`;
 * NO legacy `--api-key` implicit elevation; remain usable during `DRAINING`):
 *   - POST /v1/admin/drain                  : idempotent 202 Accepted (503 if STOPPING)
 *   - POST /v1/admin/resume                 : idempotent 200 OK (409 after terminal STOPPING / shutdown drain;
 *                                             503 if still STARTING / not ready)
 *   - POST /v1/admin/models/{id}/unload     : exact `/unload` suffix validated; uses --model-drain-timeout-ms
 *                                             (default 30000); 404 unknown, 409 already EMPTY/FAULTED,
 *                                             503 busy/timeout (old READY gen restored), or 200 {id, state, generation}
 *   - POST /v1/admin/models/{id}/reload     : exact `/reload` suffix validated; 404 unknown, 503 busy/timeout,
 *                                             500 failed load (-> FAULTED allowing retry), or 200 {id, state, generation}
 *
 * Concurrency & Lock Invariants:
 *   - NEVER holds any server, router, auth, or unrelated lock across unload/reload drain waits.
 *   - Re-verifies H2 admin authorization (401/403/503) in defense-in-depth when `auth` is attached.
 */
#ifndef TRIPI_SERVER_ADMIN_H
#define TRIPI_SERVER_ADMIN_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_auth.h"
#include "tripi_model_manager.h"
#include "tripi_server_http.h"
#include "tripi_server_lifecycle.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    TRIPI_ADMIN_ACTION_NONE   = 0,
    TRIPI_ADMIN_ACTION_UNLOAD = 1,
    TRIPI_ADMIN_ACTION_RELOAD = 2,
} TriPiAdminModelAction;

typedef struct TriPiServerAdminContext {
    TriPiServerLifecycle *lifecycle;
    TriPiModelManager    *manager;
    const TriPiAuth      *auth;                   /* H2 auth instance for defense-in-depth enforcement */
    uint32_t              model_drain_timeout_ms; /* --model-drain-timeout-ms (default 30000) */
} TriPiServerAdminContext;

/* Initialize admin context with safe defaults (model_drain_timeout_ms = 30000 if 0?
 * Note: pass default_drain_timeout_ms explicitly; 0 is valid for immediate zero-wait timeout). */
void tripi_admin_ctx_init(TriPiServerAdminContext *ctx,
                          TriPiServerLifecycle *lifecycle,
                          TriPiModelManager *manager,
                          const TriPiAuth *auth,
                          uint32_t model_drain_timeout_ms);

/* Register all 4 scoped POST admin routes on `router`:
 *   - POST /v1/admin/drain
 *   - POST /v1/admin/resume
 *   - POST /v1/admin/models/ (prefix handler validating exact /{id}/unload and /{id}/reload suffixes)
 * All routes carry TRIPI_HTTP_ROUTE_ADMIN | TRIPI_HTTP_ROUTE_CONTROL so probes and admin
 * remain usable during DRAINING while requiring explicit H2 admin scope. */
int  tripi_admin_register_routes(TriPiHttpRouter *router, TriPiServerAdminContext *ctx);

/* Pure path-suffix parser for POST /v1/admin/models/{id}/unload and /v1/admin/models/{id}/reload.
 * Rejects any trailing slash, extra path segment, typo suffix, query/fragment, empty ID,
 * or invalid model ID characters (`tripi_model_id_validate`).
 * Sets *out_http_status to 404 for unknown/non-matching suffix or 400 for malformed {id}.
 * Returns 0 on exact match, -1 on rejection. */
int  tripi_admin_parse_model_action_path(const char *path,
                                         char *out_model_id, size_t id_cap,
                                         TriPiAdminModelAction *out_action,
                                         int *out_http_status,
                                         char *err_buf, size_t err_cap);

/* Build S6 TriPiKeepAlivePolicyCtx from H2 auth + resolved principal.
 * In scoped mode (--auth-config), shared_scoped_deployment=true and
 * has_policy_mutation_scope requires explicit TRIPI_AUTH_SCOPE_ADMIN + --enable-admin. */
void tripi_admin_build_keep_alive_policy_ctx(const TriPiAuth *auth,
                                             const TriPiAuthPrincipal *principal,
                                             TriPiKeepAlivePolicyCtx *out_ctx);

/* Check whether `principal` is permitted to apply `ttl_ms` to `model_id_opt` on `mgr_opt`.
 * Enforces the H2 403/503 matrix in scoped multi-tenant mode:
 *   - Missing explicit `admin` scope for evict (0), indefinite pin (-1), or unpinning -> 403 Forbidden
 *   - Has `admin` scope but `--enable-admin` disabled -> 503 Service Unavailable
 *   - Legacy modes or positive TTL on unpinned model or authorized admin -> 0 (200 OK). */
int  tripi_admin_check_keep_alive_permission(const TriPiAuth *auth,
                                             const TriPiAuthPrincipal *principal,
                                             TriPiModelManager *mgr_opt,
                                             const char *model_id_opt,
                                             int64_t ttl_ms,
                                             int *out_http_status,
                                             char *err_buf, size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_SERVER_ADMIN_H */
