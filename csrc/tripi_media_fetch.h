/*
 * tripi_media_fetch.h - Optional Server-Side Guarded Remote Media Fetch Service
 *                       (Phase 10 Task D6).
 *
 * Strictly OFF by default (`enabled = false`); `csrc/tripi_mm.c` remains 100%
 * offline by default and is never modified by this module.
 *
 * Server-only pure-C11 module (zero abort()/exit(), zero libtripi_engine.map
 * changes). Enforces defense-in-depth egress, SSRF, credential isolation,
 * local-path isolation, and decompression-bomb limits before passing validated
 * bytes to existing offline media encoders:
 *   1. Opt-in only (`enabled = false` by default -> fail-closed).
 *   2. Dedicated origin/host allowlist and credential isolation strictly
 *      separate from model hub downloads; strips/forbids client Authorization,
 *      X-API-Key, Cookie, Proxy-Authorization, and tenant headers on EVERY
 *      outbound hop and redirect; forbids URL userinfo (`user:pass@`).
 *   3. Per-hop SSRF & egress validation on initial URL AND EVERY 301/302/303/
 *      307/308 redirect (bounded redirect cap, default 5):
 *        - Scheme: `https://` ONLY (unless explicit opt-in test flag).
 *        - Port restriction (default 443 only).
 *        - Explicit origin/host allowlist match on every hop (no "*" wildcard).
 *        - DNS resolution + IPv4/IPv6 public-range validation blocking ALL
 *          loopback (127/8, ::1), RFC1918 (10/8, 172.16/12, 192.168/16),
 *          link-local & cloud metadata (169.254/16, fe80::/10), CGNAT
 *          (100.64/10), unspecified (0/8, ::), ULA (fc00::/7), multicast,
 *          reserved/test/transition ranges, and IPv4-mapped IPv6
 *          (::ffff:127.0.0.1, ::ffff:169.254.169.254, etc.).
 *        - Connects strictly to the validated resolved IP (prevents DNS rebinding).
 *   4. Separate local-path guard rejecting `file://` and filesystem paths from
 *      remote network HTTP clients unless separately authorized under explicit
 *      canonical root directories.
 *   5. Cumulative wall-clock monotonic timeout, declared + streaming max-byte
 *      cap, atomic cross-thread cancellation token, magic-byte + MIME cross-
 *      validation (PNG/JPEG/WebP/etc.), and header-only decoded-pixel cap
 *      (`width * height <= max_pixels`) checking PNG IHDR / JPEG SOF / WebP
 *      VP8/VP8L/VP8X headers BEFORE full decode to block decompression bombs.
 *   6. Injectable resolver, transport, TLS, and clock hooks for exhaustive
 *      offline sanitizer testing without external network access.
 */
#ifndef TRIPI_MEDIA_FETCH_H
#define TRIPI_MEDIA_FETCH_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Constants & Defaults
 * ============================================================================ */

#define TRIPI_MFETCH_MAX_URL_LEN           4096u
#define TRIPI_MFETCH_MAX_HOST_LEN          255u
#define TRIPI_MFETCH_MAX_ORIGINS           32u
#define TRIPI_MFETCH_MAX_PORTS             8u
#define TRIPI_MFETCH_MAX_LOCAL_ROOTS       8u
#define TRIPI_MFETCH_MAX_RESOLVED_IPS      16u
#define TRIPI_MFETCH_MAX_OUTBOUND_HEADERS  16u
#define TRIPI_MFETCH_IP_STR_MAX            64u
#define TRIPI_MFETCH_MIME_MAX              64u

#define TRIPI_MFETCH_DEFAULT_TIMEOUT_MS    10000u
#define TRIPI_MFETCH_MAX_TIMEOUT_MS        60000u
#define TRIPI_MFETCH_DEFAULT_MAX_BYTES     (16u * 1024u * 1024u)  /* 16 MiB */
#define TRIPI_MFETCH_HARD_MAX_BYTES        (32u * 1024u * 1024u)  /* 32 MiB */
#define TRIPI_MFETCH_DEFAULT_MAX_REDIRECTS 5u
#define TRIPI_MFETCH_HARD_MAX_REDIRECTS    10u
#define TRIPI_MFETCH_DEFAULT_MAX_PIXELS    (16777216ULL)          /* 16 MP (4096x4096) */
#define TRIPI_MFETCH_HARD_MAX_PIXELS       (67108864ULL)          /* 64 MP */
#define TRIPI_MFETCH_DEFAULT_MAX_DIM       16384u
#define TRIPI_MFETCH_HARD_MAX_DIM          32768u
#define TRIPI_MFETCH_MAX_ANIM_FRAMES              256u
#define TRIPI_MFETCH_MAX_PNG_COMP_META_CHUNKS     32u
#define TRIPI_MFETCH_MAX_PNG_COMP_META_CHUNK_LEN  65536u
#define TRIPI_MFETCH_MAX_PNG_COMP_META_TOTAL_LEN  262144u

/* Allowed image format bitmask */
enum {
    TRIPI_MEDIA_FMT_NONE = 0u,
    TRIPI_MEDIA_FMT_PNG  = 1u << 0,
    TRIPI_MEDIA_FMT_JPEG = 1u << 1,
    TRIPI_MEDIA_FMT_WEBP = 1u << 2,
    TRIPI_MEDIA_FMT_GIF  = 1u << 3,
    TRIPI_MEDIA_FMT_BMP  = 1u << 4,
    TRIPI_MEDIA_FMT_DEFAULT = (TRIPI_MEDIA_FMT_PNG |
                               TRIPI_MEDIA_FMT_JPEG |
                               TRIPI_MEDIA_FMT_WEBP),
};

/* ============================================================================
 * Status Codes & Enums
 * ============================================================================ */

typedef enum {
    TRIPI_MFETCH_OK                     =   0,
    TRIPI_MFETCH_ERR_DISABLED           =  -1, /* Remote media fetch is OFF (default) */
    TRIPI_MFETCH_ERR_INVALID_CONFIG     =  -2, /* Bad allowlist/limits/wildcard config */
    TRIPI_MFETCH_ERR_INVALID_URL        =  -3, /* Malformed URL, control chars, userinfo */
    TRIPI_MFETCH_ERR_SCHEME_DENIED      =  -4, /* Non-HTTPS (or non-HTTP when test flag on) */
    TRIPI_MFETCH_ERR_ORIGIN_DENIED      =  -5, /* Host/origin not in explicit allowlist */
    TRIPI_MFETCH_ERR_PORT_DENIED        =  -6, /* Destination port not allowed */
    TRIPI_MFETCH_ERR_SSRF_BLOCKED       =  -7, /* Resolved IP or hostname is non-public */
    TRIPI_MFETCH_ERR_LOCAL_PATH_DENIED  =  -8, /* file:// or filesystem path blocked for network client */
    TRIPI_MFETCH_ERR_DNS_FAILED         =  -9, /* Host resolution failed or returned no IPs */
    TRIPI_MFETCH_ERR_TOO_MANY_REDIRECTS = -10, /* Redirect chain exceeded max_redirects */
    TRIPI_MFETCH_ERR_BAD_REDIRECT       = -11, /* Missing or invalid Location header */
    TRIPI_MFETCH_ERR_TIMEOUT            = -12, /* Cumulative monotonic deadline exceeded */
    TRIPI_MFETCH_ERR_TOO_LARGE          = -13, /* Declared or streamed bytes > max_bytes */
    TRIPI_MFETCH_ERR_MIME_DENIED        = -14, /* Disallowed or mismatched Content-Type / format */
    TRIPI_MFETCH_ERR_INVALID_MEDIA      = -15, /* Corrupt/unrecognized image magic or header */
    TRIPI_MFETCH_ERR_PIXEL_LIMIT        = -16, /* Decoded width/height or width*height > cap */
    TRIPI_MFETCH_ERR_CANCELLED          = -17, /* Cancelled via atomic cancel token */
    TRIPI_MFETCH_ERR_HTTP_STATUS        = -18, /* Non-200 HTTP status from upstream */
    TRIPI_MFETCH_ERR_TLS_REQUIRED       = -19, /* Verified TLS ops unavailable for https:// */
    TRIPI_MFETCH_ERR_TRANSPORT          = -20, /* Network / framing / socket failure */
    TRIPI_MFETCH_ERR_OOM                = -21, /* Memory allocation failure */
} TriPiMediaFetchError;

typedef enum {
    TRIPI_MEDIA_CLIENT_LOCAL_CLI    = 0, /* Local CLI process (local paths allowed) */
    TRIPI_MEDIA_CLIENT_NETWORK_HTTP = 1, /* Remote HTTP caller (local paths blocked by default) */
} TriPiMediaClientSource;

typedef enum {
    TRIPI_MEDIA_REF_DATA_URI    = 0, /* data:...;base64,... (offline) */
    TRIPI_MEDIA_REF_LOCAL_PATH  = 1, /* file://... or filesystem path */
    TRIPI_MEDIA_REF_REMOTE_HTTP = 2, /* https://... (or http://...) */
    TRIPI_MEDIA_REF_UNKNOWN     = 3,
} TriPiMediaRefKind;

/* ============================================================================
 * Atomic Cancellation Token (TSan-Safe Cross-Thread Cancellation)
 * ============================================================================ */

typedef struct {
    int cancelled;
} TriPiMediaCancelToken;

static inline void tripi_media_cancel_init(TriPiMediaCancelToken *tok) {
    if (tok) __atomic_store_n(&tok->cancelled, 0, __ATOMIC_RELAXED);
}

static inline void tripi_media_cancel_signal(TriPiMediaCancelToken *tok) {
    if (tok) __atomic_store_n(&tok->cancelled, 1, __ATOMIC_RELEASE);
}

static inline bool tripi_media_cancel_is_set(const TriPiMediaCancelToken *tok) {
    if (!tok) return false;
    return __atomic_load_n(&tok->cancelled, __ATOMIC_ACQUIRE) != 0;
}

/* ============================================================================
 * Parsed URL, Resolved IP, Image Inspection & Injectable Transport Types
 * ============================================================================ */

typedef struct {
    char     scheme[16];                      /* "https" or "http" */
    char     host[TRIPI_MFETCH_MAX_HOST_LEN + 1u]; /* Lowercase host without brackets */
    uint16_t port;                            /* Effective port (443/80 or explicit) */
    bool     is_ipv6_literal;
    char     path_and_query[TRIPI_MFETCH_MAX_URL_LEN]; /* Starts with '/' */
} TriPiMediaParsedUrl;

typedef struct {
    int  family;                              /* AF_INET (4) or AF_INET6 (6) */
    char ip_str[TRIPI_MFETCH_IP_STR_MAX];     /* Canonical numeric IP string */
} TriPiMediaResolvedAddr;

typedef struct {
    uint32_t format_bit;                      /* TRIPI_MEDIA_FMT_* */
    char     mime[TRIPI_MFETCH_MIME_MAX];     /* Canonical detected MIME (e.g. "image/png") */
    char     ext[16];                         /* Canonical extension (e.g. "png", "jpg", "webp") */
    uint32_t width;
    uint32_t height;
    uint64_t pixels;                          /* (uint64_t)width * (uint64_t)height */
} TriPiMediaImageMeta;

typedef struct {
    const char *name;
    const char *value;
} TriPiMediaHeader;

/* Hop request passed to injectable transport_fn (already SSRF-validated & credential-stripped). */
typedef struct {
    uint32_t                  hop_index;
    const char               *url;
    TriPiMediaParsedUrl       parsed;
    TriPiMediaResolvedAddr    pinned_addr;    /* Validated public IP to connect to directly */
    TriPiMediaHeader          headers[TRIPI_MFETCH_MAX_OUTBOUND_HEADERS];
    size_t                    n_headers;
    uint32_t                  remaining_timeout_ms;
    size_t                    max_bytes;
    const TriPiMediaCancelToken *cancel_token;
} TriPiMediaHopRequest;

/* Streaming body sink invoked by transport_fn for each downloaded chunk.
 * Returns TRIPI_MFETCH_OK to continue, or error (TOO_LARGE / TIMEOUT / CANCELLED / OOM) to abort. */
typedef TriPiMediaFetchError (*TriPiMediaBodySinkFn)(const uint8_t *chunk, size_t len, void *sink_ctx);

/* Hop response populated by transport_fn. */
typedef struct {
    int      http_status;
    char     location[TRIPI_MFETCH_MAX_URL_LEN];
    char     content_type[TRIPI_MFETCH_MIME_MAX];
    bool     has_content_length;
    uint64_t content_length;
} TriPiMediaHopResponse;

/* Injectable DNS resolver callback (NULL -> POSIX getaddrinfo).
 * Must fill out_addrs[0..*out_count-1] with numeric IP strings. Return 0 on success. */
typedef int (*TriPiMediaResolveFn)(const char *host, uint16_t port,
                                   TriPiMediaResolvedAddr *out_addrs,
                                   size_t max_addrs, size_t *out_count,
                                   void *ctx);

/* Injectable HTTP(S) hop transport callback (NULL -> built-in pinned-IP HTTP/1.1 client).
 * For 200 responses, feeds body chunks into sink_fn(chunk, len, sink_ctx).
 * For 301/302/303/307/308 redirects, populates out_resp->http_status and out_resp->location. */
typedef TriPiMediaFetchError (*TriPiMediaTransportFn)(const TriPiMediaHopRequest *hop_req,
                                                      TriPiMediaHopResponse *out_resp,
                                                      TriPiMediaBodySinkFn sink_fn,
                                                      void *sink_ctx,
                                                      char *err_buf, size_t err_cap,
                                                      void *ctx);

/* Optional verified TLS hooks for built-in pinned-IP client on https:// hops.
 * `sni_host` is ALWAYS the original URL authority hostname (hop_req->parsed.host),
 * NEVER the pre-resolved pinned IP address, so TLS SNI and SSL_set1_host() verify
 * the requested authority over the pinned-IP TCP socket. */
typedef struct {
    int     (*connect_verified)(int fd, const char *sni_host, const char *ca_path,
                                uint32_t timeout_ms, void **out_tls_conn,
                                char *err_buf, size_t err_cap, void *ctx);
    ssize_t (*read)(void *tls_conn, void *buf, size_t len, uint32_t timeout_ms);
    ssize_t (*write)(void *tls_conn, const void *buf, size_t len, uint32_t timeout_ms);
    void    (*close)(void *tls_conn);
    void    *ctx;
} TriPiMediaTlsOps;

/* Optional pinned-IP TCP connector hook for offline built-in transport tests
 * (NULL in production -> built-in non-blocking pinned-IP socket/connect). */
typedef int (*TriPiMediaConnectPinnedFn)(const TriPiMediaResolvedAddr *pinned_addr,
                                         uint16_t port, uint32_t timeout_ms,
                                         const TriPiMediaCancelToken *cancel_token,
                                         char *err_buf, size_t err_cap, void *ctx);

typedef struct {
    double                    (*mono_clock_fn)(void *ctx); /* NULL -> tripi_mono_sec() */
    TriPiMediaResolveFn         resolve_fn;                /* NULL -> POSIX getaddrinfo() */
    TriPiMediaTransportFn       transport_fn;              /* NULL -> built-in pinned-IP HTTP/1.1 */
    TriPiMediaConnectPinnedFn   connect_pinned_fn;         /* NULL -> built-in pinned-IP TCP connect */
    TriPiMediaTlsOps            tls_ops;                   /* NULL -> built-in tripi_tls if linked */
    void                       *ctx;
} TriPiMediaFetchHooks;

/* Populate out_ops with the built-in hardened tripi_tls client adapter (SNI + SSL_set1_host +
 * fail-closed peer verification). Returns 0 if tripi_tls is linked, -1 otherwise. */
int tripi_media_fetch_default_tls_ops(TriPiMediaTlsOps *out_ops);

/* ============================================================================
 * Fetcher Configuration, Request & Result Types
 * ============================================================================ */

typedef struct {
    bool        enabled;                         /* Strictly false by default! */
    const char *allowed_origins[TRIPI_MFETCH_MAX_ORIGINS];
    size_t      n_allowed_origins;
    uint16_t    allowed_ports[TRIPI_MFETCH_MAX_PORTS];
    size_t      n_allowed_ports;                 /* 0 -> default [443] (plus 80 if test HTTP flag) */
    uint32_t    max_redirects;                   /* Default 5, max 10 */
    uint32_t    timeout_ms;                      /* Default 10000 ms, max 60000 ms */
    size_t      max_bytes;                       /* Default 16 MiB, max 32 MiB */
    uint64_t    max_pixels;                      /* Default 16 MP, max 64 MP */
    uint32_t    max_dimension;                   /* Default 16384, max 32768 */
    uint32_t    allowed_formats;                 /* Default TRIPI_MEDIA_FMT_DEFAULT (PNG|JPEG|WEBP) */
    bool        allow_insecure_http_for_test;    /* Default false (https:// ONLY!) */
    bool        allow_network_local_paths;       /* Default false (rejects file:// / paths for HTTP clients) */
    const char *allowed_local_roots[TRIPI_MFETCH_MAX_LOCAL_ROOTS];
    size_t      n_allowed_local_roots;
    const char *ca_bundle_path;                  /* Optional CA bundle for verified TLS */
    const char *user_agent;                      /* Default "TriPi-MediaFetch/1.0" */
    TriPiMediaFetchHooks hooks;                  /* Zero-initialized in production */
} TriPiMediaFetchConfig;

/* Optional per-fetch request metadata (NOTE: any sensitive auth/cookie/tenant headers
 * are ALWAYS stripped and NEVER forwarded on outbound requests or redirects!). */
typedef struct {
    const char                  *url;
    TriPiMediaClientSource       client_source;
    const TriPiMediaHeader      *caller_headers;   /* Optional; sensitive headers stripped! */
    size_t                       n_caller_headers;
    const TriPiMediaCancelToken *cancel_token;     /* Optional atomic cross-thread cancel token */
    uint32_t                     timeout_ms_override; /* 0 -> inherit config timeout (capped by config) */
    size_t                       max_bytes_override;  /* 0 -> inherit config max_bytes (capped by config) */
} TriPiMediaFetchRequest;

typedef struct {
    uint8_t             *bytes;                  /* Owned validated image bytes (free via result_free) */
    size_t               len;
    TriPiMediaImageMeta  meta;
    char                 final_url[TRIPI_MFETCH_MAX_URL_LEN];
    char                 final_ip[TRIPI_MFETCH_IP_STR_MAX];
    uint32_t             hops_followed;
    double               elapsed_ms;
} TriPiMediaFetchResult;

typedef struct TriPiMediaFetcher TriPiMediaFetcher;

/* ============================================================================
 * Config, Error Mapping & Lifecycle
 * ============================================================================ */

void tripi_media_fetch_config_default(TriPiMediaFetchConfig *cfg);
void tripi_media_fetch_config_from_env(TriPiMediaFetchConfig *cfg);
TriPiMediaFetchError tripi_media_fetch_config_validate(const TriPiMediaFetchConfig *cfg,
                                                       char *err_buf, size_t err_cap);

int         tripi_media_fetch_error_http_status(TriPiMediaFetchError err);
const char *tripi_media_fetch_error_str(TriPiMediaFetchError err);

TriPiMediaFetcher *tripi_media_fetcher_create(const TriPiMediaFetchConfig *cfg,
                                              TriPiMediaFetchError *out_err,
                                              char *err_buf, size_t err_cap);
void               tripi_media_fetcher_destroy(TriPiMediaFetcher *fetcher);
bool               tripi_media_fetcher_is_enabled(const TriPiMediaFetcher *fetcher);

/* ============================================================================
 * Pure Security Validators (URL, IPv4/IPv6 SSRF, Local-Path Guard, Image Meta)
 * ============================================================================ */

/* Classify an input media reference (data:, file:// or local path, http(s)://, unknown). */
TriPiMediaRefKind tripi_media_fetch_classify_ref(const char *ref);

/* Guard local paths / file:// references for network clients.
 * For TRIPI_MEDIA_CLIENT_LOCAL_CLI: allows local paths (rejecting NUL/empty).
 * For TRIPI_MEDIA_CLIENT_NETWORK_HTTP: rejects file:// and filesystem paths with
 * TRIPI_MFETCH_ERR_LOCAL_PATH_DENIED unless allow_network_local_paths is enabled AND
 * the canonical path falls strictly inside allowed_local_roots[]. */
TriPiMediaFetchError tripi_media_fetch_guard_local_path(const TriPiMediaFetcher *fetcher,
                                                        const char *ref,
                                                        TriPiMediaClientSource client_source,
                                                        char *out_canonical_path,
                                                        size_t out_cap,
                                                        char *err_buf, size_t err_cap);

/* TOCTOU-safe guarded local-path open:
 *   - For TRIPI_MEDIA_CLIENT_NETWORK_HTTP: requires allow_network_local_paths and
 *     walks relative path components from the allowed root directory using
 *     openat(..., O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC) and opens the leaf with
 *     O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK + fstat(S_ISREG) + Linux
 *     /proc/self/fd containment cross-check (eliminating realpath()->open() TOCTOU).
 *   - For TRIPI_MEDIA_CLIENT_LOCAL_CLI: opens with O_RDONLY | O_NOFOLLOW | O_CLOEXEC
 *     | O_NONBLOCK + fstat(S_ISREG).
 * On success sets *out_fd (>= 0, caller must close()) and optionally copies the
 * canonical path into out_canonical_path. On error sets *out_fd = -1. */
TriPiMediaFetchError tripi_media_fetch_open_local_guarded(const TriPiMediaFetcher *fetcher,
                                                          const char *ref,
                                                          TriPiMediaClientSource client_source,
                                                          int *out_fd,
                                                          char *out_canonical_path,
                                                          size_t out_cap,
                                                          char *err_buf, size_t err_cap);

/* Strict length-bounded HTTP/1.x response header parser used by the built-in
 * transport. Rejects embedded NUL bytes, bare CR/LF, obs-fold, whitespace before
 * colon, duplicate/invalid Content-Length, duplicate/non-standard Transfer-Encoding
 * (strictly only "chunked"), duplicate Location/Content-Type, and CL+TE ambiguity. */
TriPiMediaFetchError tripi_media_fetch_parse_response_headers(const uint8_t *hdr_bytes,
                                                              size_t hdr_len,
                                                              TriPiMediaHopResponse *out_resp,
                                                              bool *out_is_chunked,
                                                              char *err_buf, size_t err_cap);

/* Timeout-bounded, cancellable DNS resolution using a detached refcounted worker
 * thread + CLOCK_MONOTONIC pthread_cond_timedwait + cancel-token polling.
 * Passing resolve_fn_opt == NULL runs POSIX getaddrinfo(). */
TriPiMediaFetchError tripi_media_fetch_resolve_bounded(const char *host, uint16_t port,
                                                       uint32_t timeout_ms,
                                                       const TriPiMediaCancelToken *cancel_token,
                                                       TriPiMediaResolveFn resolve_fn_opt,
                                                       void *resolve_ctx_opt,
                                                       TriPiMediaResolvedAddr *out_addrs,
                                                       size_t max_addrs,
                                                       size_t *out_count,
                                                       char *err_buf, size_t err_cap);

/* Parse strict HTTP(S) URL (rejects control chars, userinfo, non-canonical numeric hosts). */
TriPiMediaFetchError tripi_media_fetch_parse_url(const char *url,
                                                 TriPiMediaParsedUrl *out,
                                                 char *err_buf, size_t err_cap);

/* Validate that an IPv4 or IPv6 address string is strictly globally routable public unicast.
 * Blocks ALL loopback, RFC1918, link-local, cloud metadata (169.254.169.254), CGNAT,
 * unspecified, ULA, multicast, reserved, documentation, transition, and non-public
 * IPv4-mapped IPv6 (::ffff:127.0.0.1, ::ffff:169.254.169.254, etc.) addresses. */
bool tripi_media_fetch_ip_is_public(const char *ip_str, char *reason_buf, size_t reason_cap);

/* Inspect raw media bytes BEFORE full decode: checks magic bytes, PNG IHDR / JPEG SOF /
 * WebP VP8/VP8L/VP8X / GIF / BMP header dimensions, max_dimension, width * height <= max_pixels,
 * allowed_formats bitmask, and optional declared HTTP Content-Type cross-check. */
TriPiMediaFetchError tripi_media_fetch_inspect_image(const uint8_t *data, size_t len,
                                                     const char *declared_content_type,
                                                     uint32_t allowed_formats,
                                                     uint32_t max_dimension,
                                                     uint64_t max_pixels,
                                                     TriPiMediaImageMeta *out_meta,
                                                     char *err_buf, size_t err_cap);

/* ============================================================================
 * Guarded Remote Media Fetch Execution
 * ============================================================================ */

TriPiMediaFetchError tripi_media_fetch(TriPiMediaFetcher *fetcher,
                                       const TriPiMediaFetchRequest *req,
                                       TriPiMediaFetchResult *out_res,
                                       char *err_buf, size_t err_cap);

void tripi_media_fetch_result_free(TriPiMediaFetchResult *res);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_MEDIA_FETCH_H */
