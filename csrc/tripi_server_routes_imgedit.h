/*
 * tripi_server_routes_imgedit.h - Self-Contained Server Route Module for
 *                                 POST /v1/images/edits & POST /v1/images/variations.
 *
 * Designed for direct drop-in mounting by TriPiServerApp (Wave 5B) and standalone
 * host E2E testing under ASan+UBSan+LSan & TSan:
 *   - Uses H7 O(1)-wire-buffering streaming body sinks (tripi_http_router_add_stream)
 *     feeding TriPiImageEditStreamParser incrementally for both Content-Length and
 *     Transfer-Encoding: chunked multipart/form-data requests.
 *   - Supports both b64_json (default) and D4 TriPiArtifactStore url delivery.
 *   - Fails closed cleanly with HTTP 503 (no image-edit backend configured) or
 *     HTTP 501 (compatible VAE encoder weights absent / unsupported model).
 *   - Strictly server-side: NEVER exported through libtripi_engine.map.
 *   - Zero abort() or exit() calls, zero mutable globals.
 */
#ifndef TRIPI_SERVER_ROUTES_IMGEDIT_H
#define TRIPI_SERVER_ROUTES_IMGEDIT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_artifacts.h"
#include "tripi_auth.h"
#include "tripi_image_edit.h"
#include "tripi_server_http.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TriPiServerImgEditState TriPiServerImgEditState;

/* Dynamic backend resolver callback for Wave 5B TriPiServerModels leasing.
 *   model_id        : requested multipart "model" field (may be "" if omitted).
 *   op              : TRIPI_IMG_OP_EDIT or TRIPI_IMG_OP_VARIATION.
 *   out_backend     : populated with ready TriPiImageEditBackend on return 0.
 *   out_lease       : optional opaque lease handle passed to release_backend().
 *   out_http_status : HTTP status code to return on non-zero return (e.g. 501/503/404).
 *   err_buf/err_cap : safe public error message on non-zero return.
 * Returns 0 on success, non-zero on failure. */
typedef int (*TriPiImgEditResolveBackendFn)(const char *model_id,
                                            TriPiImageEditOp op,
                                            TriPiImageEditBackend *out_backend,
                                            void **out_lease,
                                            int *out_http_status,
                                            char *err_buf, size_t err_cap,
                                            void *user);

typedef void (*TriPiImgEditReleaseBackendFn)(void *lease, void *user);

typedef struct TriPiServerImgEditConfig {
    /* Backend source: supply EITHER a dynamic resolve_backend/release_backend pair
     * (for Wave 5B TriPiServerModels integration) OR a TriPiImageEditRegistry (or both,
     * with resolve_backend checked first). When neither provides a backend, routes fail
     * closed cleanly with HTTP 503 Service Unavailable before reading request bodies. */
    TriPiImgEditResolveBackendFn    resolve_backend;
    TriPiImgEditReleaseBackendFn    release_backend;
    void                           *backend_user;
    const TriPiImageEditRegistry   *registry;

    /* Optional D4 artifact store for response_format="url" (NULL -> url returns 503). */
    TriPiArtifactStore             *artifacts;
    double                          url_ttl_sec_override; /* 0.0 = artifact store default */

    /* Optional server host hooks (all NULL-safe). */
    bool (*get_principal)(const TriPiHttpConn *conn, TriPiAuthPrincipal *out_princ, void *user);
    void (*note_req_result)(bool ok, void *user);
    void                           *host_user;

    /* Optional cooperative / atomic cancellation hooks polled across denoising steps. */
    const TriPiImageEditCancelToken *cancel_token;
    TriPiImageCancelFn               should_cancel;
    void                            *cancel_user;

    /* Multipart & image-edit limits / defaults (zero-initialized -> safe defaults). */
    TriPiMultipartLimits            multipart_limits;
    TriPiImageEditExecOpts          exec_opts;
    size_t                          max_body_bytes;      /* 0 -> multipart_limits.max_total_bytes */
    bool                            include_tripi_stats; /* default false */
} TriPiServerImgEditConfig;

/* Populate TriPiServerImgEditConfig with safe production defaults. */
void tripi_server_imgedit_config_default(TriPiServerImgEditConfig *cfg);

/* Allocate & initialize route module state (zero mutable globals, mutex-protected). */
TriPiServerImgEditState *tripi_server_imgedit_create(const TriPiServerImgEditConfig *cfg,
                                                     char *err_buf, size_t err_cap);
void tripi_server_imgedit_destroy(TriPiServerImgEditState *st);

/* Thread-safe hot setters for artifact store or registry handle updates. */
void tripi_server_imgedit_set_artifacts(TriPiServerImgEditState *st,
                                        TriPiArtifactStore *artifacts);
void tripi_server_imgedit_set_registry(TriPiServerImgEditState *st,
                                       const TriPiImageEditRegistry *registry);

/* Register POST /v1/images/edits and POST /v1/images/variations on `router`
 * using H7 streaming body sinks (tripi_http_router_add_stream).
 * Returns 0 on success, -1 on registration failure. */
int tripi_server_imgedit_register_routes(TriPiHttpRouter *router,
                                         TriPiServerImgEditState *st);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_SERVER_ROUTES_IMGEDIT_H */
