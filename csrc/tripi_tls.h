/*
 * tripi_tls.h - Optional Runtime-Loaded Native TLS & Unified Transport Ops
 *               Interface (Wave 6 Task H6).
 *
 * Server-only pure-C11 module (zero abort()/exit(), zero compile-time OpenSSL
 * headers or link dependency, zero libtripi_engine.map changes).
 *
 * Design & Safety Invariants:
 *   - Loads libssl/libcrypto pairwise at runtime via dlopen/dlsym ONLY when
 *     TLS is explicitly configured (supports OpenSSL 3.x, 4.x, and 1.1.x).
 *   - Explicit TLS configuration (--tls-cert, --tls-key, optional --tls-ca /
 *     --tls-min-version / --tls-handshake-timeout-ms) FAILS STARTUP CLOSED if
 *     libssl is unavailable or certificate/key/CA files are missing, corrupt,
 *     mismatched, expired, or not yet valid.
 *   - Enforces TLS 1.2+ minimum (1.2 or 1.3), disables compression and legacy
 *     protocols, negotiates ALPN "http/1.1", and bounds handshakes by a strict
 *     monotonic deadline (default 5000 ms).
 *   - Live certificate context rotation (tripi_tls_ctx_reload) wraps each
 *     SSL_CTX in an immutable atomically ref-counted TriPiTlsBundle so active
 *     HTTP/SSE/NDJSON streams continue undisturbed on the old SSL_CTX while
 *     new connections immediately receive the rotated certificate. Failed
 *     reloads leave the live context completely intact.
 *   - Common TriPiTransportOps / TriPiTransport interface supports plaintext
 *     sockets and TLS connections uniformly across HTTP, SSE, and NDJSON
 *     response paths (including SSL_pending()-aware polling and partial-write
 *     handling).
 */
#ifndef TRIPI_TLS_H
#define TRIPI_TLS_H

#include <signal.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#include "tripi_hash.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Constants & Defaults
 * ============================================================================ */
#define TRIPI_TLS_DEFAULT_HANDSHAKE_TIMEOUT_MS  5000u
#define TRIPI_TLS_MIN_HANDSHAKE_TIMEOUT_MS      100u
#define TRIPI_TLS_MAX_HANDSHAKE_TIMEOUT_MS      60000u
#define TRIPI_TLS_MAX_PATH_LEN                  512u
#define TRIPI_TLS_SUBJECT_MAX_LEN               256u

typedef enum {
    TRIPI_TLS_VER_1_2 = 0x0303,
    TRIPI_TLS_VER_1_3 = 0x0304,
} TriPiTlsVersion;

typedef enum {
    TRIPI_TLS_OK = 0,
    TRIPI_TLS_ERR_INVALID_CONFIG     = -1,
    TRIPI_TLS_ERR_NO_LIBRARY         = -2,
    TRIPI_TLS_ERR_BAD_CERT           = -3,
    TRIPI_TLS_ERR_BAD_KEY            = -4,
    TRIPI_TLS_ERR_KEY_MISMATCH       = -5,
    TRIPI_TLS_ERR_CERT_EXPIRED       = -6,
    TRIPI_TLS_ERR_CERT_NOT_YET_VALID = -7,
    TRIPI_TLS_ERR_BAD_CA             = -8,
    TRIPI_TLS_ERR_HANDSHAKE_TIMEOUT  = -9,
    TRIPI_TLS_ERR_HANDSHAKE_FAILED   = -10,
    TRIPI_TLS_ERR_SHUTDOWN           = -11,
    TRIPI_TLS_ERR_BUSY               = -12,
    TRIPI_TLS_ERR_IO                 = -13,
    TRIPI_TLS_ERR_OOM                = -14,
} TriPiTlsError;

typedef enum {
    TRIPI_TP_IO_OK          = 0,
    TRIPI_TP_IO_EOF         = 1,
    TRIPI_TP_IO_WOULD_BLOCK = 2,
    TRIPI_TP_IO_TIMEOUT     = 3,
    TRIPI_TP_IO_SHUTDOWN    = 4,
    TRIPI_TP_IO_WANT_WRITE  = 5,
    TRIPI_TP_IO_ERROR       = -1,
} TriPiTransportIoStatus;

/* ============================================================================
 * Configuration, Context, Bundle & Connection Handles
 * ============================================================================ */

typedef struct {
    const char      *cert_path;            /* --tls-cert (PEM cert or full chain) */
    const char      *key_path;             /* --tls-key (PEM private key) */
    const char      *ca_path;              /* optional --tls-ca (PEM CA bundle) */
    bool             require_client_cert;  /* optional mTLS when ca_path is set */
    TriPiTlsVersion  min_version;          /* TRIPI_TLS_VER_1_2 (default) or TRIPI_TLS_VER_1_3 */
    uint32_t         handshake_timeout_ms; /* --tls-handshake-timeout-ms (default 5000) */
    bool             alpn_http11;          /* default true: negotiate ALPN "http/1.1" */
    const char      *libssl_path;          /* optional explicit DSO path override (NULL = auto) */
    const char      *libcrypto_path;       /* optional explicit DSO path override (NULL = auto) */
} TriPiTlsConfig;

typedef struct {
    bool     available;
    char     libssl_loaded[64];
    char     libcrypto_loaded[64];
} TriPiTlsRuntimeInfo;

typedef struct {
    uint64_t current_generation;
    uint32_t active_conns;
    uint32_t current_bundle_refs;
    uint64_t handshakes_ok;
    uint64_t handshakes_timeout;
    uint64_t handshakes_failed;
    uint64_t reloads_ok;
    uint64_t reloads_failed;
    bool     shutting_down;
    char     cert_subject[TRIPI_TLS_SUBJECT_MAX_LEN];
    char     cert_sha256[TRIPI_SHA256_HEX];
} TriPiTlsStats;

typedef struct TriPiTlsCtx  TriPiTlsCtx;
typedef struct TriPiTlsConn TriPiTlsConn;

/* ============================================================================
 * Common Transport Interface (Plaintext Socket vs TLS)
 * Usable across every HTTP/1.1, SSE, and NDJSON response/read path.
 * ============================================================================ */

typedef struct {
    ssize_t (*read)(void *impl, void *buf, size_t len, int timeout_ms,
                    TriPiTransportIoStatus *out_status);
    ssize_t (*write)(void *impl, const void *buf, size_t len, int timeout_ms,
                     TriPiTransportIoStatus *out_status);
    int     (*write_all)(void *impl, const void *buf, size_t len, int timeout_ms,
                         TriPiTransportIoStatus *out_status);
    int     (*poll)(void *impl, short events, int timeout_ms, short *out_revents);
    size_t  (*pending)(void *impl);
    int     (*fd)(void *impl);
    bool    (*is_tls)(void *impl);
    int     (*shutdown)(void *impl, int timeout_ms);
    void    (*destroy)(void *impl);
} TriPiTransportOps;

typedef struct {
    const TriPiTransportOps *ops;
    void                    *impl;
} TriPiTransport;

/* ============================================================================
 * Configuration Helpers & Runtime Library Probe
 * ============================================================================ */

void        tripi_tls_config_default(TriPiTlsConfig *cfg);
bool        tripi_tls_config_is_enabled(const TriPiTlsConfig *cfg);
const char *tripi_tls_error_str(TriPiTlsError err);

/* Strict CLI/env parsers (rejects TLS 1.0/1.1/SSLv3 and out-of-range timeouts). */
int tripi_tls_parse_min_version(const char *s, TriPiTlsVersion *out_ver);
int tripi_tls_parse_handshake_timeout_ms(const char *s, uint32_t *out_ms);

/* Probe whether a compatible libssl/libcrypto pair is available on this host. */
bool tripi_tls_probe_runtime(TriPiTlsRuntimeInfo *out_info);

/* ============================================================================
 * Server TLS Context Lifecycle & Live Certificate Rotation
 * ============================================================================ */

/* Create server TLS context with fail-closed startup validation.
 * Fails cleanly if library unavailable or cert/key/CA invalid, mismatched,
 * expired, or not yet valid. */
TriPiTlsCtx *tripi_tls_ctx_create(const TriPiTlsConfig *cfg,
                                  TriPiTlsError *out_err,
                                  char *err_buf, size_t err_cap);

/* Live certificate context rotation using ref-counted immutable TriPiTlsBundle.
 * Pass new_cfg == NULL to reload from the existing configured paths on disk,
 * or non-NULL to switch to updated cert/key/CA paths.
 * Active TLS streams continue uninterrupted on the previous SSL_CTX; new
 * connections immediately pick up the rotated cert. Failed reloads leave the
 * existing live context completely intact. */
TriPiTlsError tripi_tls_ctx_reload(TriPiTlsCtx *ctx,
                                   const TriPiTlsConfig *new_cfg,
                                   char *err_buf, size_t err_cap);

/* Mark context as shutting down (rejects new accepts and reloads). */
void tripi_tls_ctx_begin_shutdown(TriPiTlsCtx *ctx);

/* Wait up to timeout_ms (monotonic) for all active TLS connections to close.
 * Returns TRIPI_TLS_OK when drained, TRIPI_TLS_ERR_BUSY on timeout. */
TriPiTlsError tripi_tls_ctx_wait_drain(TriPiTlsCtx *ctx, uint32_t timeout_ms);

/* Release the owner's reference to TriPiTlsCtx (safely defers freeing internal
 * mutex/bundle until any lingering TriPiTlsConn is destroyed). */
void tripi_tls_ctx_destroy(TriPiTlsCtx *ctx);

/* Thread-safe stats & active certificate metadata snapshot. */
void tripi_tls_ctx_get_stats(TriPiTlsCtx *ctx, TriPiTlsStats *out);

/* ============================================================================
 * TLS Handshake (Server Accept & Client Connect) + Connection Inspection
 * ============================================================================ */

/* Perform a bounded-deadline server TLS handshake on an accepted TCP socket fd.
 * Acquires a ref-counted immutable TriPiTlsBundle from ctx. Caller retains fd
 * ownership unless owns_fd is set true. */
TriPiTlsError tripi_tls_accept(TriPiTlsCtx *ctx, int fd, bool owns_fd,
                               uint32_t timeout_ms_override,
                               volatile sig_atomic_t *shutdown_flag,
                               int stop_efd,
                               TriPiTlsConn **out_conn,
                               char *err_buf, size_t err_cap);

/* Perform a bounded-deadline client TLS handshake on a connected TCP socket fd
 * (uses the same runtime-loaded libssl; enforces fail-closed peer verification,
 * SNI + hostname/IP identity verification, and ALPN "http/1.1" by default).
 * Callers connecting to a pre-resolved pinned IP socket pass the original URL
 * hostname in server_name so SNI and certificate hostname verification match
 * the requested authority rather than the pinned IP address. */
typedef struct {
    const char      *ca_path;             /* NULL -> system default CA trust store when verify_peer=true */
    const char      *server_name;         /* Required when verify_peer=true: DNS hostname (SNI+SSL_set1_host) or IP literal */
    const char      *client_cert_path;    /* Optional mTLS client cert */
    const char      *client_key_path;     /* Optional mTLS client key */
    TriPiTlsVersion  min_version;         /* default TRIPI_TLS_VER_1_2 */
    uint32_t         handshake_timeout_ms;/* default 5000 */
    bool             alpn_http11;         /* default true */
    bool             verify_peer;         /* default true (fail-closed) */
} TriPiTlsClientConfig;

void tripi_tls_client_config_default(TriPiTlsClientConfig *cfg);

TriPiTlsError tripi_tls_client_connect(const TriPiTlsClientConfig *cfg,
                                       int fd, bool owns_fd,
                                       volatile sig_atomic_t *shutdown_flag,
                                       int stop_efd,
                                       TriPiTlsConn **out_conn,
                                       char *err_buf, size_t err_cap);

/* Inspect negotiated connection parameters (thread-safe for the owning thread). */
uint64_t    tripi_tls_conn_bundle_generation(const TriPiTlsConn *conn);
const char *tripi_tls_conn_protocol_version(const TriPiTlsConn *conn);
void        tripi_tls_conn_alpn(const TriPiTlsConn *conn, char *out, size_t out_cap);
void        tripi_tls_conn_peer_subject(const TriPiTlsConn *conn, char *out, size_t out_cap);

/* Graceful TLS close_notify + destroy connection (unrefs TriPiTlsBundle & ctx). */
int  tripi_tls_conn_shutdown(TriPiTlsConn *conn, int timeout_ms);
void tripi_tls_conn_destroy(TriPiTlsConn *conn);

/* ============================================================================
 * Unified Transport Constructors & Dispatchers (Plaintext vs TLS)
 * ============================================================================ */

int  tripi_transport_init_plain(TriPiTransport *tp, int fd, bool owns_fd,
                                volatile sig_atomic_t *shutdown_flag, int stop_efd);
int  tripi_transport_init_tls(TriPiTransport *tp, TriPiTlsConn *conn, bool owns_conn);

ssize_t tripi_transport_read(TriPiTransport *tp, void *buf, size_t len, int timeout_ms,
                             TriPiTransportIoStatus *out_status);
ssize_t tripi_transport_write(TriPiTransport *tp, const void *buf, size_t len, int timeout_ms,
                              TriPiTransportIoStatus *out_status);
int     tripi_transport_write_all(TriPiTransport *tp, const void *buf, size_t len, int timeout_ms,
                                  TriPiTransportIoStatus *out_status);
int     tripi_transport_poll(TriPiTransport *tp, short events, int timeout_ms, short *out_revents);
size_t  tripi_transport_pending(const TriPiTransport *tp);
int     tripi_transport_fd(const TriPiTransport *tp);
bool    tripi_transport_is_tls(const TriPiTransport *tp);
int     tripi_transport_shutdown(TriPiTransport *tp, int timeout_ms);
void    tripi_transport_destroy(TriPiTransport *tp);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_TLS_H */
