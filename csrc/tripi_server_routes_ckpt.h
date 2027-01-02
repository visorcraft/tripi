/*
 * tripi_server_routes_ckpt.h - Self-Contained Opt-In HTTP Route Module for
 *                              Cross-Replica Checkpoint Transfer (Phase 5B / X5).
 *
 * Provides opt-in (--enable-ckpt-transfer, OFF by default) handlers for:
 *   - POST /v1/internal/checkpoints/export
 *   - POST /v1/internal/checkpoints/import
 *
 * Supports all three live TriPi checkpoint formats transparently:
 *   1. Generic v4 TriPiSnapshot ("TV4S" v1)
 *   2. Gemma-4 MongrelKV v2 pages ("MKKV" v2)
 *   3. Cascade 3 CHSP v1 / Qwen4 MHSP v1 hybrid-state pages
 *   (plus legacy raw_kv_v1 payloads)
 *
 * Wire encodings:
 *   - Default JSON envelope: {"manifest":{...},"payload_b64":"...","handle":"..."}
 *   - Optional zero-bloat binary TCXT0001 frame:
 *       [0..8) "TCXT0001" | [8..12) manifest_json_len (u32 LE) |
 *       [12..20) payload_len (u64 LE) | manifest_json | payload_bytes
 *
 * Wave 5B Integration (~15 lines in csrc/tripi_server_app.c):
 *   1. TriPiCkptRoutesConfig cfg;
 *      tripi_server_ckpt_routes_config_default(&cfg);
 *      cfg.enabled          = srv->enable_ckpt_transfer;
 *      cfg.local_peer_id    = srv->ckpt_peer_id;
 *      cfg.peer_secret      = srv->ckpt_peer_secret;
 *      cfg.peer_secret_len  = srv->ckpt_peer_secret_len;
 *      cfg.user_ctx         = srv;
 *      cfg.auth_check_fn    = ckpt_auth_check_cb;
 *      cfg.export_state_fn  = ckpt_export_state_cb;
 *      cfg.import_state_fn  = ckpt_import_state_cb;
 *      cfg.build_expect_fn  = ckpt_build_expect_cb;   // optional
 *      cfg.release_expect_fn = ckpt_release_expect_cb; // optional
 *   2. tripi_server_ckpt_routes_init(&srv->ckpt_routes, &cfg, err, sizeof(err));
 *   3. tripi_server_ckpt_routes_register(&srv->router, &srv->ckpt_routes);
 *   4. On shutdown: tripi_server_ckpt_routes_destroy(&srv->ckpt_routes);
 *
 * Strictly internal to tripi-server (NEVER exported via libtripi_engine.map).
 * Zero abort()/exit() calls; scrubs secret buffers with volatile zeroing.
 */
#ifndef TRIPI_SERVER_ROUTES_CKPT_H
#define TRIPI_SERVER_ROUTES_CKPT_H

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_ckpt_transfer.h"
#include "tripi_server_http.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_CKPT_ROUTE_EXPORT                "/v1/internal/checkpoints/export"
#define TRIPI_CKPT_ROUTE_IMPORT                "/v1/internal/checkpoints/import"
#define TRIPI_CKPT_BIN_FRAME_HEADER_BYTES      20u
#define TRIPI_CKPT_ROUTES_DEFAULT_MAX_BODY     (64u * 1024u * 1024u) /* 64 MiB */
#define TRIPI_CKPT_ROUTES_MAX_BODY_CAP         (256u * 1024u * 1024u)
#define TRIPI_CKPT_ROUTES_DEFAULT_MAX_AGE_MS   60000ULL
#define TRIPI_CKPT_ROUTES_DEFAULT_MAX_SKEW_MS  10000ULL

/* Optional clock hook (returns current Unix time in milliseconds; NULL -> CLOCK_REALTIME). */
typedef uint64_t (*TriPiCkptUnixMsClockFn)(void *user_ctx);

/*
 * Caller-supplied auth & tenant resolution callback invoked on every export/import.
 * Return 0 on allow (optionally writing authenticated tenant_id into out_tenant_id;
 * empty string means unscoped/legacy). Return an HTTP error status (e.g. 401 or 403)
 * on denial and populate err_buf with a safe message.
 */
typedef int (*TriPiCkptAuthCheckFn)(
    void *user_ctx,
    const TriPiHttpConn *conn,
    const TriPiHttpReq *req,
    bool is_import,
    char *out_tenant_id,
    size_t out_tenant_cap,
    char *err_buf,
    size_t err_cap
);

/* Parsed POST /v1/internal/checkpoints/export request descriptor. */
typedef struct {
    char                 model[128];
    char                 tenant_id[TRIPI_CKPT_XFER_TENANT_MAX];
    char                 prefix_digest[129];
    char                 handle[TRIPI_CKPT_XFER_HANDLE_MAX];
    char                 requester_peer_id[TRIPI_CKPT_XFER_PEER_ID_MAX];
    uint64_t             page_id;
    uint64_t             timestamp_ms;
    TriPiCkptStateFormat preferred_format;
    bool                 has_preferred_format;
    bool                 want_binary_encoding;
} TriPiCkptExportRequest;

/*
 * Live checkpoint payload returned by export_state_fn.
 * Backend populates manifest identity/kv_layout/n_tokens/prefix_tokens_sha256/state_format/page_id
 * (may already call seal_* or leave sealing to the route module) and sets payload_data/payload_len.
 * The route module ALWAYS calls payload_free_fn (or free() when NULL) on payload_data before returning.
 */
typedef struct {
    TriPiCkptTransferManifest manifest;
    uint8_t                  *payload_data;
    size_t                    payload_len;
    void                    (*payload_free_fn)(void *ptr, void *free_ctx);
    void                     *payload_free_ctx;
} TriPiCkptExportBundle;

/*
 * Export live checkpoint state matching `req`.
 * Return 0 on success; on failure return negative value and set *out_http_status
 * (e.g. 404 when no warm prefix/page exists, 409/503 when unavailable) and err_buf.
 */
typedef int (*TriPiCkptExportStateFn)(
    void *user_ctx,
    const TriPiCkptExportRequest *req,
    TriPiCkptExportBundle *out_bundle,
    int *out_http_status,
    char *err_buf,
    size_t err_cap
);

/*
 * Optional destination expectation builder invoked before tripi_ckpt_transfer_verify().
 * Allows the host server to enforce expected model_sha256, tokenizer_sha256,
 * adapter_sha256, dst_alloc, dst_profile, or expected_state_format against the loaded model.
 * Return 0 to proceed with verification, or non-zero with *out_http_status (e.g. 404/422).
 */
typedef int (*TriPiCkptBuildExpectFn)(
    void *user_ctx,
    const TriPiCkptTransferManifest *manifest,
    TriPiCkptTransferExpect *io_expect,
    void **out_expect_ctx,
    int *out_http_status,
    char *err_buf,
    size_t err_cap
);

typedef void (*TriPiCkptReleaseExpectFn)(void *user_ctx, void *expect_ctx);

/*
 * Import verified live checkpoint state.
 * Invoked ONLY AFTER TCXT0001 parse, constant-time HMAC-SHA256 verification,
 * payload SHA-256 + live format wire validation (TV4S / MKKV v2 / CHSP / MHSP),
 * destination expectation checks, and per-(source_peer_id, tenant_id, page_id)
 * replay-guard reservation succeed. The replay guard commits the new generation
 * watermark ONLY AFTER this callback returns 0 (aborted on transient failure).
 * Return 0 on success; on failure return negative and set *out_http_status and err_buf.
 */
typedef int (*TriPiCkptImportStateFn)(
    void *user_ctx,
    const TriPiCkptTransferManifest *manifest,
    const uint8_t *payload_data,
    size_t payload_len,
    const char *handle_opt,
    int *out_http_status,
    char *err_buf,
    size_t err_cap
);

/* Initialization configuration for opt-in checkpoint transfer routes. */
typedef struct {
    bool                       enabled;              /* Default false (--enable-ckpt-transfer opt-in) */
    const char                *local_peer_id;        /* Required when enabled; safe ASCII ID */
    const uint8_t             *peer_secret;          /* Required when enabled (>= 16 bytes) */
    size_t                     peer_secret_len;
    const char                *allowed_source_peer;  /* Optional exact peer allowlist for imports */
    bool                       require_export_hmac;  /* Default true: require HMAC on export requests */
    bool                       require_tenant_match; /* Default true when auth resolves a non-empty tenant */
    uint64_t                   max_age_ms;           /* Default 60000 ms (0 disables age check) */
    uint64_t                   max_future_skew_ms;   /* Default 10000 ms (0 disables skew check) */
    size_t                     max_body_bytes;       /* 0 = default 64 MiB, scaling with MKKV blob cap env */
    size_t                     replay_cache_cap;     /* Default 256 (ignored if external replay_guard set) */
    uint32_t                   route_flags;          /* Optional H1 route flags (0 -> TRIPI_HTTP_ROUTE_CONTROL) */

    TriPiCkptGenerationGuard  *external_replay_guard;/* Optional borrowed guard; NULL -> create owned */
    TriPiCkptUnixMsClockFn     clock_unix_ms_fn;     /* Optional clock hook; NULL -> CLOCK_REALTIME */

    void                      *user_ctx;
    TriPiCkptAuthCheckFn       auth_check_fn;        /* Optional host auth/tenant check */
    TriPiCkptExportStateFn     export_state_fn;
    TriPiCkptImportStateFn     import_state_fn;
    TriPiCkptBuildExpectFn     build_expect_fn;      /* Optional */
    TriPiCkptReleaseExpectFn   release_expect_fn;    /* Optional */
} TriPiCkptRoutesConfig;

typedef struct {
    bool     enabled;
    uint64_t exports_ok;
    uint64_t exports_err;
    uint64_t imports_ok;
    uint64_t imports_err;
    uint64_t auth_rejects;
    uint64_t replay_rejects;
    uint64_t format_rejects;
    uint64_t bytes_exported;
    uint64_t bytes_imported;
    uint64_t last_generation;
} TriPiCkptRoutesStats;

typedef struct TriPiCkptRoutesState {
    bool                      initialized;
    bool                      enabled;
    char                      local_peer_id[TRIPI_CKPT_XFER_PEER_ID_MAX];
    char                      allowed_source_peer[TRIPI_CKPT_XFER_PEER_ID_MAX];
    uint8_t                  *peer_secret;
    size_t                    peer_secret_len;
    bool                      require_export_hmac;
    bool                      require_tenant_match;
    uint64_t                  max_age_ms;
    uint64_t                  max_future_skew_ms;
    size_t                    max_body_bytes;
    uint32_t                  route_flags;

    TriPiCkptGenerationGuard *replay_guard;
    bool                      owns_replay_guard;
    TriPiCkptUnixMsClockFn    clock_unix_ms_fn;

    void                     *user_ctx;
    TriPiCkptAuthCheckFn      auth_check_fn;
    TriPiCkptExportStateFn    export_state_fn;
    TriPiCkptImportStateFn    import_state_fn;
    TriPiCkptBuildExpectFn    build_expect_fn;
    TriPiCkptReleaseExpectFn  release_expect_fn;

    pthread_mutex_t           stats_mu;
    bool                      stats_mu_inited;
    uint64_t                  next_generation;
    TriPiCkptRoutesStats      stats;
} TriPiCkptRoutesState;

/* Populate fail-closed defaults (enabled = false, require_export_hmac = true). */
void tripi_server_ckpt_routes_config_default(TriPiCkptRoutesConfig *cfg);

/* Initialize route state. Fails closed if cfg->enabled == true with invalid peer_id or secret. */
int  tripi_server_ckpt_routes_init(
    TriPiCkptRoutesState *st,
    const TriPiCkptRoutesConfig *cfg,
    char *err_buf,
    size_t err_cap
);

/* Register POST /v1/internal/checkpoints/export and /import onto `router` when enabled.
 * When st->enabled == false, returns 0 cleanly without mounting any internal routes. */
int  tripi_server_ckpt_routes_register(
    TriPiHttpRouter *router,
    TriPiCkptRoutesState *st
);

/* Direct handler entrypoints (exposed for unit tests or custom router wiring). */
void tripi_server_ckpt_handle_export(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx);
void tripi_server_ckpt_handle_import(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx);

/* Thread-safe telemetry snapshot. */
void tripi_server_ckpt_routes_get_stats(
    const TriPiCkptRoutesState *st,
    TriPiCkptRoutesStats *out
);

/* Destroy route state, scrubbing owned peer_secret bytes and releasing owned replay guard. */
void tripi_server_ckpt_routes_destroy(TriPiCkptRoutesState *st);

/* Map TriPiCkptTransferStatus to canonical HTTP status code (200/400/401/403/409/422/500). */
int  tripi_server_ckpt_status_to_http(TriPiCkptTransferStatus st);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_SERVER_ROUTES_CKPT_H */
