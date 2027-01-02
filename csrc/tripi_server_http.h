/*
 * tripi_server_http.h - Pure-C HTTP/1.0 & HTTP/1.1 Transport, Strict Incremental
 *                       Framing & Chunked Body Parser, Persistent Connections,
 *                       Idle Eviction Pool, Pre-Body Auth/Authz, and Checked Dispatch.
 *
 * Separates pure incremental byte parsing (TriPiHttpParser) from socket I/O and
 * connection state (TriPiHttpConn), enforcing bounded deadlines, header/body/trailer
 * byte ceilings, RFC 9110/9112 framing & chunked-transfer checks, 100-Continue gating,
 * opt-in HTTP/1.1 keep-alive reuse, thread-safe capacity-pressure idle eviction,
 * X-Request-ID echo, headers_sent guard, exactly-once per-request cleanup hooks,
 * and sanitized structured request logs.
 */
#ifndef TRIPI_SERVER_HTTP_H
#define TRIPI_SERVER_HTTP_H

#include <signal.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_tls.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_HTTP_MAX_ROUTES            128
#define TRIPI_HTTP_MAX_HEADER_BYTES      65536u  /* 64 KiB strict header ceiling */
#define TRIPI_HTTP_MAX_LINE_BYTES        8192u   /* per-line framing ceiling */
#define TRIPI_HTTP_MAX_TARGET_BYTES      2048u   /* raw request-target ceiling */
#define TRIPI_HTTP_MAX_HEADERS           128u    /* max header fields per request */
#define TRIPI_HTTP_MAX_CHUNK_LINE_BYTES  4096u   /* max chunk-size [+ chunk-ext] line */
#define TRIPI_HTTP_MAX_CHUNK_HEX_DIGITS  16u     /* bounded uint64 hex chunk size */
#define TRIPI_HTTP_MAX_CHUNKS            65536u  /* max chunks per chunked request body */
#define TRIPI_HTTP_MAX_CHUNK_OVERHEAD    (64u * 1024u) /* base framing overhead above max_body_bytes */
#define TRIPI_HTTP_MAX_TRAILER_BYTES     16384u  /* 16 KiB strict trailer section ceiling */
#define TRIPI_HTTP_MAX_TRAILERS          32u     /* max trailer fields per chunked body */
#define TRIPI_HTTP_MAX_REQ_ID_LEN        64u     /* [A-Za-z0-9._-]{1,64} */
#define TRIPI_HTTP_MAX_CLEANUP_HOOKS     16
#define TRIPI_HTTP_DEFAULT_MAX_BODY_BYTES (32u * 1024u * 1024u)
#define TRIPI_HTTP_MAX_BODY_MB_MIN       1u
#define TRIPI_HTTP_MAX_BODY_MB_MAX       4096u

/* Opt-in persistent HTTP/1.1 keep-alive & connection-pool defaults (H5). */
#define TRIPI_HTTP_DEFAULT_KEEP_ALIVE_MS          0u       /* OFF by default (Connection: close) */
#define TRIPI_HTTP_MAX_KEEP_ALIVE_MS              300000u  /* 5 min max idle keep-alive */
#define TRIPI_HTTP_DEFAULT_MAX_REQUESTS_PER_CONN  1000u
#define TRIPI_HTTP_MIN_MAX_REQUESTS_PER_CONN      1u
#define TRIPI_HTTP_MAX_REQUESTS_PER_CONN          100000u
#define TRIPI_HTTP_DEFAULT_MAX_CONNS              256u
#define TRIPI_HTTP_MAX_POOL_CONNS                 512u
#define TRIPI_HTTP_DEFAULT_KEEP_ALIVE_HIGH_WATER  192u     /* 75% of 256, strictly below cap */

/* Send return codes (0 = success, < 0 = error). */
#define TRIPI_HTTP_SEND_OK                0
#define TRIPI_HTTP_SEND_ERR_IO           -1
#define TRIPI_HTTP_SEND_ERR_ALREADY_SENT -2
#define TRIPI_HTTP_SEND_ERR_TRUNCATED    -3
#define TRIPI_HTTP_SEND_ERR_INVALID      -4

/* Route capability / authorization hint flags. */
#define TRIPI_HTTP_ROUTE_NONE            0u
#define TRIPI_HTTP_ROUTE_PUBLIC          (1u << 0) /* unauthenticated liveness/readiness */
#define TRIPI_HTTP_ROUTE_METRICS         (1u << 1)
#define TRIPI_HTTP_ROUTE_ADMIN           (1u << 2)
#define TRIPI_HTTP_ROUTE_CONTROL         (1u << 3) /* control/probe route allowed during DRAINING */
#define TRIPI_HTTP_ROUTE_INFERENCE       (1u << 4) /* inference route rejected during DRAINING */

typedef enum {
    TRIPI_HTTP_ERR_SHAPE_OPENAI    = 0,
    TRIPI_HTTP_ERR_SHAPE_OLLAMA    = 1,
    TRIPI_HTTP_ERR_SHAPE_ANTHROPIC = 2,
    TRIPI_HTTP_ERR_SHAPE_GEMINI    = 3,
} TriPiHttpErrorShape;

typedef enum {
    TRIPI_HTTP_PARSE_NEED_DATA  = 0,  /* Need more bytes from wire */
    TRIPI_HTTP_PARSE_HEADERS_OK = 1,  /* Request line + headers validated; body not yet started */
    TRIPI_HTTP_PARSE_COMPLETE   = 2,  /* Full request (headers + fixed-length body) complete */
    TRIPI_HTTP_PARSE_ERROR      = -1, /* Framing/syntax/limit error; inspect parser.err_code */
} TriPiHttpParseResult;

typedef enum {
    TRIPI_HTTP_ERR_NONE = 0,
    TRIPI_HTTP_ERR_BAD_REQUEST,       /* 400 malformed syntax / bare CR or LF / bad header */
    TRIPI_HTTP_ERR_BAD_VERSION,       /* 505 unsupported HTTP version (e.g. HTTP/2.0) */
    TRIPI_HTTP_ERR_METHOD_TOO_LONG,   /* 501 valid method token exceeding method buffer */
    TRIPI_HTTP_ERR_URI_TOO_LONG,      /* 414 request target or path exceeds limit */
    TRIPI_HTTP_ERR_HEADERS_TOO_LARGE, /* 431 header block > 64 KiB, trailer limit, or too many headers */
    TRIPI_HTTP_ERR_PAYLOAD_TOO_LARGE, /* 413 Content-Length or chunked body > max_body_bytes */
    TRIPI_HTTP_ERR_UNSUPPORTED_TE,    /* 501 unknown/unsupported Transfer-Encoding coding */
    TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING, /* 400 CL+TE, duplicate/invalid/overflow CL, bad TE order, HTTP/1.0 TE */
    TRIPI_HTTP_ERR_MISSING_HOST,      /* 400 HTTP/1.1 missing Host, duplicate Host, or bad Host */
    TRIPI_HTTP_ERR_DUP_CREDENTIALS,   /* 400 duplicate/conflicting/oversized Authorization or X-API-Key */
    TRIPI_HTTP_ERR_DUP_TENANT,        /* 400 duplicate or oversized X-Tenant-Id */
    TRIPI_HTTP_ERR_EMBEDDED_NUL,      /* 400 embedded NUL byte in request line, headers, or trailers */
    TRIPI_HTTP_ERR_INCOMPLETE,        /* 400 EOF mid-header, mid-body, or mid-chunk */
    TRIPI_HTTP_ERR_OOM,               /* 500 allocation failure */
    TRIPI_HTTP_ERR_INVALID_CHUNK,     /* 400 malformed chunk size, overflow, chunk-ext, or CRLF */
    TRIPI_HTTP_ERR_FORBIDDEN_TRAILER, /* 400 security or framing header in chunked trailer */
    TRIPI_HTTP_ERR_SINK_ABORT,        /* 500 streaming body-sink callback aborted body ingestion */
} TriPiHttpParseError;

/* Streaming body-sink abort reasons (H7: tripi_http_router_add_stream). */
typedef enum {
    TRIPI_HTTP_STREAM_ABORT_NONE = 0,
    TRIPI_HTTP_STREAM_ABORT_DISCONNECT,        /* Client EOF / socket error mid-body */
    TRIPI_HTTP_STREAM_ABORT_TIMEOUT,           /* Body read deadline exceeded */
    TRIPI_HTTP_STREAM_ABORT_SHUTDOWN,          /* Server shutdown / stop_efd signaled */
    TRIPI_HTTP_STREAM_ABORT_PAYLOAD_TOO_LARGE, /* Decoded body or chunk wire/count cap exceeded (413) */
    TRIPI_HTTP_STREAM_ABORT_PROTOCOL_ERROR,    /* Malformed chunk/trailer, invalid framing, or OOM */
    TRIPI_HTTP_STREAM_ABORT_SINK_ERROR,        /* on_chunk callback returned non-zero */
    TRIPI_HTTP_STREAM_ABORT_WRITE_ERROR,       /* Failed writing 100 Continue interim response */
} TriPiHttpStreamAbortReason;

typedef enum {
    TRIPI_HTTP_CLOSE_NONE = 0,
    TRIPI_HTTP_CLOSE_COMPLETE,          /* Normal completion (Connection: close) */
    TRIPI_HTTP_CLOSE_EOF_IDLE,          /* Peer closed cleanly before any request byte */
    TRIPI_HTTP_CLOSE_EOF_INCOMPLETE,    /* Peer closed mid-headers or mid-body */
    TRIPI_HTTP_CLOSE_IDLE_TIMEOUT,      /* Idle deadline exceeded before first byte */
    TRIPI_HTTP_CLOSE_HEADER_TIMEOUT,    /* Header completion deadline exceeded */
    TRIPI_HTTP_CLOSE_BODY_TIMEOUT,      /* Body completion deadline exceeded */
    TRIPI_HTTP_CLOSE_WRITE_TIMEOUT,     /* Write flush deadline exceeded */
    TRIPI_HTTP_CLOSE_WRITE_ERROR,       /* Socket send error or header truncation */
    TRIPI_HTTP_CLOSE_PROTOCOL_ERROR,    /* Framing/syntax/limit violation */
    TRIPI_HTTP_CLOSE_SHUTDOWN,          /* Server shutdown / drain / stop_efd signaled */
    TRIPI_HTTP_CLOSE_CANCELLED,         /* Application or backpressure cancellation */
    TRIPI_HTTP_CLOSE_EVICTED,           /* Idle keep-alive connection evicted under capacity pressure */
    TRIPI_HTTP_CLOSE_CAPACITY_PRESSURE, /* Reuse stopped because connections reached high-water mark */
    TRIPI_HTTP_CLOSE_MAX_REQUESTS,      /* Persistent connection reached max_requests_per_conn */
} TriPiHttpCloseReason;

typedef struct {
    /* Legacy fields preserved in exact order for existing callers. */
    char   method[16];
    char   path[512];
    char   auth[320];
    char   tenant_hdr[64];
    bool   tenant_hdr_truncated;
    char  *body;
    size_t body_len;

    /* Strict H1 framing & request metadata. */
    uint8_t  http_major;
    uint8_t  http_minor;
    char     host[256];
    char     api_key_hdr[256];
    char     request_id[TRIPI_HTTP_MAX_REQ_ID_LEN + 1u];
    char     origin[256];
    char     cors_req_method[32];
    char     cors_req_headers[256];
    bool     has_host;
    bool     has_auth_hdr;
    bool     has_api_key_hdr;
    bool     has_tenant_hdr;
    bool     has_content_length;
    bool     has_transfer_encoding;
    bool     has_expect;
    bool     expect_100_continue;
    bool     connection_close;
    bool     connection_keep_alive;
    bool     request_id_from_client;
    size_t   content_length;
    size_t   header_bytes;
    uint32_t header_count;

    /* H5 chunked request transfer-coding metadata. */
    bool     transfer_encoding_chunked;
    uint32_t trailer_count;

    /* S5 explicit model selector fields (internal non-ABI, cleared in tripi_http_req_free). */
    char     query[512];
    bool     query_truncated;
    char     model_hdr[129];
    bool     has_model_hdr;
    bool     model_hdr_dup;
    bool     model_hdr_truncated;

    /* Binary MKKV upload & Content-Type metadata (internal non-ABI, cleared in tripi_http_req_free). */
    char     content_type[128];
    bool     has_content_type;
    bool     content_type_dup;
    bool     content_type_truncated;
    char     mkkv_handle_hdr[65];
    bool     has_mkkv_handle_hdr;
    bool     mkkv_handle_hdr_dup;
    bool     mkkv_handle_hdr_truncated;

    /* Hybrid-state page handle / lease / revoke headers (internal non-ABI, cleared in tripi_http_req_free). */
    char     hybrid_handle_hdr[65];
    bool     has_hybrid_handle_hdr;
    bool     hybrid_handle_hdr_dup;
    bool     hybrid_handle_hdr_truncated;
    char     hybrid_lease_hdr[16];
    bool     has_hybrid_lease_hdr;
    bool     hybrid_lease_hdr_dup;
    bool     hybrid_lease_hdr_truncated;
    char     hybrid_revoke_hdr[16];
    bool     has_hybrid_revoke_hdr;
    bool     hybrid_revoke_hdr_dup;
    bool     hybrid_revoke_hdr_truncated;
    char     hybrid_renew_hdr[16];
    bool     has_hybrid_renew_hdr;
    bool     hybrid_renew_hdr_dup;
    bool     hybrid_renew_hdr_truncated;

    /* Strict Origin & CORS preflight header anomaly flags (cleared in tripi_http_req_free). */
    bool     has_origin;
    bool     origin_dup;
    bool     origin_truncated;
    bool     has_cors_req_method;
    bool     cors_req_method_dup;
    bool     has_cors_req_headers;
    bool     cors_req_headers_dup;
    bool     cors_req_headers_truncated;

    /* Protocol-specific live headers (Gemini x-goog-api-key, Anthropic version/beta;
     * cleared & securely zeroed in tripi_http_req_free). */
    char     goog_api_key_hdr[256];
    bool     has_goog_api_key_hdr;
    bool     goog_api_key_hdr_dup;
    bool     goog_api_key_hdr_truncated;
    char     anthropic_version_hdr[64];
    bool     has_anthropic_version_hdr;
    bool     anthropic_version_hdr_dup;
    bool     anthropic_version_hdr_truncated;
    char     anthropic_beta_hdr[256];
    bool     has_anthropic_beta_hdr;
    bool     anthropic_beta_hdr_dup;
    bool     anthropic_beta_hdr_truncated;
} TriPiHttpReq;

#define TRIPI_HTTP_REQ_HAS_MODEL_SELECTOR 1

/* Opt-in persistent connection & capacity-pressure configuration (H5).
 * Defaults preserve legacy Connection: close behavior (keep_alive_ms = 0). */
typedef struct {
    uint32_t keep_alive_ms;         /* 0 = OFF (default); >0 = idle timeout between reused requests */
    uint32_t max_requests_per_conn; /* default 1000; hard cap on requests per persistent socket */
    uint32_t max_conns;             /* connection cap (default 256) */
    uint32_t keep_alive_high_water; /* strictly < max_conns; disables reuse & triggers idle eviction */
} TriPiHttpServerConfig;

typedef struct {
    int      slot;
    uint64_t conn_id;
} TriPiHttpPoolHandle;

typedef struct TriPiHttpConnPool TriPiHttpConnPool;

typedef struct {
    uint32_t max_conns;
    uint32_t keep_alive_high_water;
    uint32_t active_conns;
    uint32_t idle_conns;
    uint32_t keep_alive_idle_conns;
    uint64_t total_evictions;
    uint64_t total_evict_skips_active;
    uint64_t total_evict_skips_stale;
} TriPiHttpConnPoolStats;

/* Legacy 4-field transport struct (kept exact for positional initializers). */
typedef struct {
    volatile sig_atomic_t *shutdown_flag; /* optional; NULL -> never shutting down */
    int                    stop_efd;      /* optional eventfd; < 0 if unused */
    size_t                 max_body_bytes;
    const char            *api_key;       /* optional Bearer/X-API-Key secret; NULL/"" -> auth off */
} TriPiHttpTransport;

typedef struct {
    int    idle_timeout_ms;        /* default 15000 ms */
    int    header_timeout_ms;      /* default 15000 ms */
    int    body_timeout_ms;        /* default 30000 ms */
    int    write_timeout_ms;       /* default 15000 ms */
    size_t max_header_bytes;       /* default 65536, strictly capped at TRIPI_HTTP_MAX_HEADER_BYTES */
    size_t max_conn_buffer_bytes;  /* default 65536, unread rx buffer ceiling */
    size_t max_body_bytes;         /* 0 -> inherit tp.max_body_bytes or default 32 MiB */
} TriPiHttpLimits;

typedef struct TriPiHttpConn   TriPiHttpConn;
typedef struct TriPiHttpRoute  TriPiHttpRoute;
typedef struct TriPiHttpRouter TriPiHttpRouter;

typedef void (*TriPiHttpRouteFn)(int fd, const TriPiHttpReq *req, void *ctx);
typedef void (*TriPiHttpConnRouteFn)(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx);
typedef void (*TriPiHttpHookFn)(const TriPiHttpReq *req, void *ctx);
typedef void (*TriPiHttpCleanupFn)(void *ctx);

/* Low-level incremental parser body-chunk callback (0 = continue, non-zero = abort). */
typedef int (*TriPiHttpParserBodyChunkFn)(const uint8_t *data, size_t len, void *ctx);

/* Incremental streaming body-sink callbacks (H7: O(1) memory for Content-Length & chunked).
 *   - on_begin (optional): runs AFTER headers, route match, authz, admission, Expect check,
 *     and declared Content-Length <= max_body_bytes check, BEFORE 100 Continue or body reads.
 *     Returning non-zero rejects cleanly without calling on_chunk/on_finish/on_abort or 100 Continue.
 *   - on_chunk (required): receives decoded payload slices incrementally (zero full-body buffering).
 *     Returning non-zero immediately aborts body ingestion and invokes on_abort(SINK_ERROR).
 *   - Exactly ONE of on_finish (required) or on_abort (optional) runs once on_begin succeeds. */
typedef struct {
    int  (*on_begin)(TriPiHttpConn *conn, const TriPiHttpReq *req,
                     void *route_ctx, void **out_stream_ctx);
    int  (*on_chunk)(TriPiHttpConn *conn, const TriPiHttpReq *req,
                     const uint8_t *data, size_t len,
                     void *route_ctx, void *stream_ctx);
    void (*on_finish)(TriPiHttpConn *conn, const TriPiHttpReq *req,
                      size_t total_body_bytes,
                      void *route_ctx, void *stream_ctx);
    void (*on_abort)(TriPiHttpConn *conn, const TriPiHttpReq *req,
                     TriPiHttpStreamAbortReason reason,
                     void *route_ctx, void *stream_ctx);
    uint32_t max_chunks;      /* Optional chunk cap for chunked bodies (0 -> TRIPI_HTTP_MAX_CHUNKS) */
    size_t   max_wire_bytes;  /* Optional total wire-byte cap for chunked bodies (0 -> default formula) */
    int      body_timeout_ms; /* Optional per-route body read deadline (0 -> conn->limits.body_timeout_ms) */
} TriPiHttpStreamSink;

typedef struct {
    TriPiHttpCleanupFn fn;
    void              *ctx;
} TriPiHttpCleanupHook;

typedef enum {
    TRIPI_HTTP_AUTHZ_ALLOW = 0,
    TRIPI_HTTP_AUTHZ_DENY  = 1,
} TriPiHttpAuthzAction;

typedef struct {
    TriPiHttpAuthzAction action;
    int                  status;        /* e.g. 401, 403, 429, 503 when DENY */
    const char          *status_text;   /* optional; derived from status if NULL */
    const char          *message;       /* safe public error message */
    int                  retry_after_s; /* optional >0 -> emits Retry-After header */
    bool                 authenticated; /* true if caller presented valid credentials */
    /* Dynamic CORS response fields populated by authz ONLY when origin/preflight is allowed. */
    char                 cors_allow_origin[256];
    bool                 cors_vary_origin;
    bool                 cors_allow_credentials;
    char                 cors_preflight_headers[1024]; /* complete CRLF block for 204 OPTIONS */
} TriPiHttpAuthzDecision;

/* Pre-body auth/authz hook invoked after header parsing & route lookup, BEFORE reading body. */
typedef void (*TriPiHttpAuthzFn)(TriPiHttpConn *conn,
                                 const TriPiHttpReq *req,
                                 const TriPiHttpRoute *matched_route,
                                 TriPiHttpAuthzDecision *decision,
                                 void *ctx);

/* Pre-body admission hook invoked after authz passes and route matches, BEFORE reading body.
 * Rechecked on every request including reused/keep-alive connections. */
typedef void (*TriPiHttpAdmitFn)(TriPiHttpConn *conn,
                                 const TriPiHttpReq *req,
                                 const TriPiHttpRoute *matched_route,
                                 TriPiHttpAuthzDecision *decision,
                                 void *ctx);

/* Connection activity callback invoked when a connection transitions between idle
 * (waiting for first request byte) and active (receiving/serving a request). */
typedef void (*TriPiHttpConnActivityFn)(TriPiHttpConn *conn, bool active, void *ctx);

/* Optional server-draining predicate polled before granting HTTP keep-alive reuse. */
typedef bool (*TriPiHttpDrainingFn)(void *ctx);

typedef struct {
    const char           *request_id;
    const char           *method;
    const char           *route;          /* matched route template or sanitized bounded path */
    int                   status;         /* final HTTP status (0 if closed before response) */
    int                   interim_status; /* last 1xx status (0 if none) */
    double                duration_ms;
    size_t                bytes_written;
    bool                  write_error;
    bool                  authenticated;
    TriPiHttpCloseReason  close_reason;
} TriPiHttpLogEntry;

typedef void (*TriPiHttpLogFn)(const TriPiHttpLogEntry *entry, void *ctx);

/* Pure incremental HTTP/1.0 & HTTP/1.1 byte-stream parser (zero socket I/O). */
typedef struct {
    int                 state;          /* internal state machine */
    bool                saw_cr;
    bool                seen_req_id;
    bool                dup_req_id;
    bool                seen_x_tenant_id;
    bool                seen_x_tripi_tenant;
    bool                te_saw_chunked;
    bool                te_saw_unknown;
    size_t              max_header_bytes;
    size_t              max_body_bytes;
    size_t              total_hdr_bytes;
    size_t              body_received;
    size_t              body_cap;
    size_t              chunk_rem;
    size_t              chunk_wire_bytes;
    uint32_t            chunk_count;
    size_t              trailer_bytes;
    uint32_t            trailer_count;
    char               *line_buf;
    size_t              line_len;
    size_t              line_cap;
    TriPiHttpParseError err_code;
    int                 err_status;
    char                err_msg[160];
    TriPiHttpReq        req;

    /* H7 incremental O(1)-memory streaming body-sink parser state. */
    bool                       stream_body;
    bool                       stream_sink_err;
    uint32_t                   max_chunks_override;
    size_t                     max_wire_bytes_override;
    TriPiHttpParserBodyChunkFn stream_cb;
    void                      *stream_ctx;
} TriPiHttpParser;

struct TriPiHttpConn {
    int                   fd;
    TriPiHttpTransport    tp;
    TriPiHttpLimits       limits;

    /* Unread buffered bytes (bounded by limits.max_conn_buffer_bytes). */
    uint8_t              *rx_buf;
    size_t                rx_cap;
    size_t                rx_pos;
    size_t                rx_len;

    /* Active request state. */
    TriPiHttpReq          req;
    const TriPiHttpRoute *matched_route;
    char                  sanitized_route[96];

    /* Write progress & response state (final status tracked separately from interim & write_error). */
    bool                  headers_sent;
    bool                  stream_mode;
    bool                  write_error;
    bool                  authenticated;
    int                   final_status;
    int                   last_interim_status;
    size_t                bytes_written;
    size_t                total_bytes_written;

    /* Connection lifecycle accounting. */
    TriPiHttpCloseReason  close_reason;
    uint64_t              requests_handled;
    double                req_start_mono;

    /* Per-request cleanup hooks (LIFO, guaranteed exactly-once execution). */
    TriPiHttpCleanupHook  cleanup_hooks[TRIPI_HTTP_MAX_CLEANUP_HOOKS];
    int                   n_cleanup_hooks;

    /* Optional H4/H5 lifecycle idle-wake, activity, keep-alive, principal & pool controls. */
    int                     idle_stop_efd;          /* >=0: woken immediately when draining while idle */
    bool                    allow_keep_alive;       /* default false (preserves Connection: close) */
    bool                    keep_alive_next;        /* true after dispatch if connection may be reused */
    bool                    pre_body_phase;         /* internal: true before body is completely consumed */
    TriPiHttpConnActivityFn on_activity;
    void                   *on_activity_ctx;

    /* H5 persistent connection config, per-request isolation & capacity pressure state. */
    uint32_t                keep_alive_ms;          /* 0 = off unless allow_keep_alive set */
    uint32_t                max_requests_per_conn;  /* default 1000 */
    uint32_t                keep_alive_high_water;  /* default 192 (< max_conns) */
    bool                    server_cfg_set;         /* true if explicitly configured on conn */
    bool                    body_complete;          /* true iff entire request body consumed */
    bool                    response_self_delimited;/* true iff Content-Length or 204 response sent cleanly */
    bool                    auth_failed;            /* true on auth/authz rejection (forces close) */
    void                   *principal_ctx;          /* per-request auth principal; ALWAYS reset between reqs */
    TriPiHttpDrainingFn     is_draining_cb;         /* optional server draining/stopping check */
    void                   *is_draining_ctx;
    TriPiHttpConnPool      *pool;                   /* optional thread-safe connection pool */
    TriPiHttpPoolHandle     pool_handle;            /* slot + generation ID in pool (slot=-1 if none) */

    /* Dynamic per-request CORS headers (cleared between requests; NEVER set on 403/denied). */
    char                    cors_allow_origin[256];
    bool                    cors_vary_origin;
    bool                    cors_allow_credentials;

    /* Optional direct TriPiTransportOps transport (e.g. single-thread native TLS, zero socketpair).
     * When io_tp.ops == NULL, raw socket send/recv/poll on conn->fd are used. */
    TriPiTransport          io_tp;
    bool                    owns_io_tp;
    double                  write_deadline_mono;    /* total non-streaming response write deadline */
};

struct TriPiHttpRoute {
    const char          *method;
    const char          *path;
    bool                 prefix;
    uint32_t             flags;
    size_t               max_body_bytes; /* optional per-route override (0 -> default) */
    TriPiHttpRouteFn     handler;        /* legacy fd handler (mutually exclusive with conn_handler/stream) */
    TriPiHttpConnRouteFn conn_handler;   /* H1 connection-aware buffered handler */
    bool                 is_stream;      /* H7 incremental O(1)-memory body-sink route */
    TriPiHttpStreamSink  stream_sink;    /* valid iff is_stream == true */
    void                *ctx;
};

struct TriPiHttpRouter {
    TriPiHttpTransport    tp;
    TriPiHttpLimits       limits;
    TriPiHttpServerConfig server_cfg;
    bool                  server_cfg_set;
    TriPiHttpRoute        routes[TRIPI_HTTP_MAX_ROUTES];
    int                   n_routes;
    TriPiHttpHookFn       on_request;
    void                 *on_request_ctx;
    TriPiHttpAuthzFn      authz;
    void                 *authz_ctx;
    TriPiHttpLogFn        log_fn;
    void                 *log_ctx;
    bool                  enable_stderr_log;
    TriPiHttpAdmitFn      admit;
    void                 *admit_ctx;
};

/* ============================================================================
 * Pure Utilities, Validation, Request-ID & Sanitized Logging
 * ============================================================================ */

void tripi_http_req_free(TriPiHttpReq *req);
void tripi_http_limits_default(TriPiHttpLimits *lim);
void tripi_http_server_config_default(TriPiHttpServerConfig *cfg);
void tripi_http_server_config_sanitize(TriPiHttpServerConfig *cfg);

/* Strictly validate --max-body-mb: exact unsigned base-10 integer in [1, 4096].
 * Rejects empty, negative, leading/trailing whitespace, non-digits, zero, or overflow. */
int  tripi_http_parse_max_body_mb(const char *s, size_t *out_bytes);

/* Strictly validate --http-keep-alive-ms: exact unsigned base-10 integer in [0, 300000].
 * 0 disables keep-alive (default). Rejects negative, whitespace, non-digits, or overflow. */
int  tripi_http_parse_keep_alive_ms(const char *s, uint32_t *out_ms);

/* Strictly validate --http-max-requests: exact unsigned base-10 integer in [1, 100000]. */
int  tripi_http_parse_max_requests(const char *s, uint32_t *out_max);

/* Validate X-Request-ID against [A-Za-z0-9._-]{1,64}. */
bool tripi_http_request_id_valid(const char *s, size_t len);

/* Generate a deterministic-format process-unique X-Request-ID matching [A-Za-z0-9._-]{1,64}. */
void tripi_http_generate_request_id(char out[TRIPI_HTTP_MAX_REQ_ID_LEN + 1u]);

/* Select JSON error shape by path (/api/... -> Ollama, else OpenAI). */
TriPiHttpErrorShape tripi_http_error_shape_for_path(const char *path);

const char *tripi_http_close_reason_str(TriPiHttpCloseReason reason);
const char *tripi_http_parse_error_str(TriPiHttpParseError err);
const char *tripi_http_stream_abort_reason_str(TriPiHttpStreamAbortReason reason);

/* Sanitize an unmatched path for structured logs (strip query, clamp chars/length). */
void tripi_http_sanitize_route(const char *path, char *out, size_t out_cap);

/* Format a single sanitized JSON log line (never includes auth tokens, secrets, or prompts). */
int  tripi_http_format_log_line(const TriPiHttpLogEntry *entry, char *out, size_t out_cap);

bool tripi_http_is_shutting_down(const TriPiHttpTransport *tp);

/* ============================================================================
 * Pure Incremental Parser (Zero Socket I/O — Directly Unit-Testable & Fuzzable)
 * ============================================================================ */

void tripi_http_parser_init(TriPiHttpParser *p, size_t max_header_bytes);
void tripi_http_parser_reset(TriPiHttpParser *p);
void tripi_http_parser_free(TriPiHttpParser *p);

/* Feed incremental bytes. Sets *consumed to exact bytes consumed (never consumes past
 * the end of headers in header phase, nor past Content-Length in body phase, leaving
 * pipelined bytes untouched). */
TriPiHttpParseResult tripi_http_parser_feed(TriPiHttpParser *p,
                                            const uint8_t *data, size_t len,
                                            size_t *consumed);

/* Transition from HEADERS_OK to body phase after pre-body auth/route/size checks.
 * Checks Content-Length <= max_body_bytes BEFORE allocating the body buffer.
 * Returns TRIPI_HTTP_PARSE_COMPLETE immediately if Content-Length == 0,
 * TRIPI_HTTP_PARSE_NEED_DATA if body bytes remain, or TRIPI_HTTP_PARSE_ERROR (413/500). */
TriPiHttpParseResult tripi_http_parser_begin_body(TriPiHttpParser *p, size_t max_body_bytes);

/* H7 O(1)-memory streaming variant of tripi_http_parser_begin_body():
 * Delivers decoded payload slices for BOTH fixed Content-Length and Transfer-Encoding: chunked
 * directly to on_chunk(data, len, chunk_ctx) without allocating req.body. Enforces max_body_bytes,
 * max_chunks (0 -> TRIPI_HTTP_MAX_CHUNKS), and max_wire_bytes (0 -> default formula). */
TriPiHttpParseResult tripi_http_parser_begin_body_stream(TriPiHttpParser *p,
                                                         size_t max_body_bytes,
                                                         uint32_t max_chunks,
                                                         size_t max_wire_bytes,
                                                         TriPiHttpParserBodyChunkFn on_chunk,
                                                         void *chunk_ctx);

/* Notify parser of EOF on the input stream. Returns COMPLETE if already done,
 * else ERROR (TRIPI_HTTP_ERR_INCOMPLETE). */
TriPiHttpParseResult tripi_http_parser_eof(TriPiHttpParser *p);

/* Transfer parsed request (including owned body pointer) into *dst and detach from parser. */
void tripi_http_parser_take_req(TriPiHttpParser *p, TriPiHttpReq *dst);

/* ============================================================================
 * Connection Lifecycle, Cleanup Hooks & Framed/Stream Response Writers
 * ============================================================================ */

int    tripi_http_conn_init(TriPiHttpConn *conn, const TriPiHttpTransport *tp,
                            const TriPiHttpLimits *limits, int fd);
void   tripi_http_conn_destroy(TriPiHttpConn *conn);
size_t tripi_http_conn_unread_bytes(const TriPiHttpConn *conn);
void   tripi_http_conn_set_idle_stop_fd(TriPiHttpConn *conn, int idle_stop_efd);
void   tripi_http_conn_set_activity_hook(TriPiHttpConn *conn, TriPiHttpConnActivityFn fn, void *ctx);
void   tripi_http_conn_set_allow_keep_alive(TriPiHttpConn *conn, bool allow);
void   tripi_http_conn_set_server_config(TriPiHttpConn *conn, const TriPiHttpServerConfig *cfg);
void   tripi_http_conn_set_draining_check(TriPiHttpConn *conn, TriPiHttpDrainingFn fn, void *ctx);
void   tripi_http_conn_set_principal(TriPiHttpConn *conn, void *principal);
void  *tripi_http_conn_get_principal(const TriPiHttpConn *conn);
void   tripi_http_conn_attach_pool(TriPiHttpConn *conn, TriPiHttpConnPool *pool,
                                   TriPiHttpPoolHandle handle);
int    tripi_http_conn_set_transport(TriPiHttpConn *conn, const TriPiTransport *io_tp,
                                     bool owns_tp);
bool   tripi_http_conn_is_tls(const TriPiHttpConn *conn);

/* Thread-safe Connection Pool & Capacity-Pressure Idle Eviction (H5).
 * Coordinates FD ownership, shutdown(SHUT_RDWR), and close(fd) under one mutex
 * so idle eviction can NEVER race with close() + OS FD reuse. */
TriPiHttpConnPool *tripi_http_conn_pool_create(const TriPiHttpServerConfig *cfg);
void   tripi_http_conn_pool_destroy(TriPiHttpConnPool *pool);
int    tripi_http_conn_pool_register(TriPiHttpConnPool *pool, int fd,
                                     TriPiHttpPoolHandle *out_handle);
bool   tripi_http_conn_pool_set_active(TriPiHttpConnPool *pool, TriPiHttpPoolHandle handle,
                                       bool active, bool is_keep_alive);
bool   tripi_http_conn_pool_was_evicted(TriPiHttpConnPool *pool, TriPiHttpPoolHandle handle);
bool   tripi_http_conn_pool_at_high_water(TriPiHttpConnPool *pool);
void   tripi_http_conn_pool_close_and_unregister(TriPiHttpConnPool *pool,
                                                 TriPiHttpPoolHandle handle);
void   tripi_http_conn_pool_unregister(TriPiHttpConnPool *pool, TriPiHttpPoolHandle handle);
void   tripi_http_conn_pool_get_stats(TriPiHttpConnPool *pool, TriPiHttpConnPoolStats *out);

/* Wake & evict up to max_evict oldest idle connections under capacity pressure.
 * If max_evict == 0, automatically evicts idle connections until active_conns < high_water.
 * Checks FD ownership + generation ID under pool mutex; never touches active connections
 * or already-closed/reused FDs. Returns number of idle connections evicted. */
int    tripi_http_conn_evict_idle(TriPiHttpConnPool *pool, uint32_t max_evict);

/* Targeted single-connection idle eviction with explicit FD + generation ownership verification. */
bool   tripi_http_conn_evict_one(TriPiHttpConnPool *pool, TriPiHttpPoolHandle handle,
                                 int expected_fd);

/* Register a per-request cleanup hook (LIFO, guaranteed exactly-once execution across
 * success, parse failure, early rejection, disconnect, timeout, or cancellation). */
int  tripi_http_conn_add_cleanup(TriPiHttpConn *conn, TriPiHttpCleanupFn fn, void *ctx);
void tripi_http_conn_run_cleanups(TriPiHttpConn *conn);

int  tripi_http_conn_set_nonblock(TriPiHttpConn *conn, bool nonblock);
int  tripi_http_conn_write_all(TriPiHttpConn *conn, const void *buf, size_t len);
int  tripi_http_conn_write_nonblock(TriPiHttpConn *conn, const void *buf, size_t len,
                                    size_t *out_written);

/* Send a 1xx interim response (e.g. 100 Continue). Tracks last_interim_status without
 * setting headers_sent or final_status. */
int  tripi_http_conn_send_interim(TriPiHttpConn *conn, int status, const char *status_text);

/* Commit final streaming response headers (SSE / NDJSON) with X-Request-ID and headers_sent guard.
 * If out_hdr != NULL, formats the complete header block into out_hdr (caller flushes via
 * tripi_http_conn_write_nonblock) without writing to fd yet; if out_hdr == NULL, writes directly.
 * Returns TRIPI_HTTP_SEND_OK, TRIPI_HTTP_SEND_ERR_ALREADY_SENT, TRIPI_HTTP_SEND_ERR_TRUNCATED, or IO err. */
int  tripi_http_conn_begin_stream(TriPiHttpConn *conn, int status, const char *status_text,
                                  const char *content_type, const char *extra_headers,
                                  char *out_hdr, size_t out_hdr_cap, size_t *out_hdr_len);

int  tripi_http_conn_send_text_ex(TriPiHttpConn *conn, int status, const char *status_text,
                                  const char *content_type, const char *extra_headers,
                                  const char *body, size_t body_len);
int  tripi_http_conn_send_text(TriPiHttpConn *conn, int status, const char *status_text,
                               const char *content_type, const char *body, size_t body_len);
int  tripi_http_conn_send_json_ex(TriPiHttpConn *conn, int status, const char *status_text,
                                  const char *extra_headers, const char *body, size_t body_len);
int  tripi_http_conn_send_json(TriPiHttpConn *conn, int status, const char *status_text,
                               const char *body, size_t body_len);

/* OpenAI-formatted error: {"error":{"message":...,"type":...,"param":...,"code":...}} */
int  tripi_http_conn_send_openai_error(TriPiHttpConn *conn, int status,
                                       const char *status_text, const char *msg);
int  tripi_http_conn_send_openai_error_param(TriPiHttpConn *conn, int status,
                                             const char *status_text, const char *param,
                                             const char *msg);

/* Ollama-formatted error: {"error":"<message>"} */
int  tripi_http_conn_send_ollama_error(TriPiHttpConn *conn, int status,
                                       const char *status_text, const char *msg);

/* Select OpenAI vs Ollama error JSON shape by route path and send with X-Request-ID. */
int  tripi_http_conn_send_error_for_path(TriPiHttpConn *conn, const char *path,
                                         int status, const char *status_text, const char *msg);

/* Dispatch one HTTP/1.0 or HTTP/1.1 request on an explicit TriPiHttpConn.
 * Preserves unread pipelined bytes in conn->rx_buf, validates headers & auth BEFORE body read,
 * runs cleanup hooks exactly once, and emits a sanitized structured log entry.
 * Returns 0 if a final response was sent cleanly, -1 on transport/EOF/timeout/write failure. */
int  tripi_http_conn_dispatch_one(const TriPiHttpRouter *r, TriPiHttpConn *conn);

/* Serve a connection across 1 request (keep-alive off) or up to max_requests_per_conn
 * sequential/pipelined requests (keep-alive on), closing immediately on streaming responses,
 * unread bodies, shutdown/drain, capacity pressure, idle timeout, eviction, or any error. */
int  tripi_http_conn_serve(const TriPiHttpRouter *r, TriPiHttpConn *conn);

/* ============================================================================
 * Router Registration (Duplicate/Shadow/Overflow Checked) & Legacy Wrappers
 * ============================================================================ */

void tripi_http_router_init(TriPiHttpRouter *r, const TriPiHttpTransport *tp);
void tripi_http_router_set_limits(TriPiHttpRouter *r, const TriPiHttpLimits *limits);
void tripi_http_router_set_server_config(TriPiHttpRouter *r, const TriPiHttpServerConfig *cfg);
void tripi_http_router_set_authz(TriPiHttpRouter *r, TriPiHttpAuthzFn authz, void *ctx);
void tripi_http_router_set_admit(TriPiHttpRouter *r, TriPiHttpAdmitFn admit, void *ctx);
void tripi_http_router_set_logger(TriPiHttpRouter *r, TriPiHttpLogFn log_fn, void *ctx,
                                    bool stderr_fallback);

/* Register a route. Rejects invalid args, duplicate routes, shadowed/overlapping prefix
 * routes for the same method, and table overflow (returns -1). */
int  tripi_http_router_add(TriPiHttpRouter *r, const char *method, const char *path,
                           bool prefix, TriPiHttpRouteFn handler, void *ctx);
int  tripi_http_router_add_conn(TriPiHttpRouter *r, const char *method, const char *path,
                                bool prefix, uint32_t flags,
                                TriPiHttpConnRouteFn handler, void *ctx);
/* Same as tripi_http_router_add_conn, with an explicit per-route request-body cap
 * (0 -> inherit the connection/transport default). Used by the hybrid-state page
 * load routes, whose pages are far larger than an ordinary JSON body. */
int  tripi_http_router_add_conn_body(TriPiHttpRouter *r, const char *method, const char *path,
                                     bool prefix, uint32_t flags, size_t max_body_bytes,
                                     TriPiHttpConnRouteFn handler, void *ctx);

/* H7 incremental O(1)-memory streaming body-sink route registration.
 * Streams both fixed Content-Length and chunked Transfer-Encoding request bodies directly
 * into sink->{on_begin, on_chunk, on_finish, on_abort} with zero full-body heap buffering
 * and explicit per-route max_body_bytes cap (0 -> inherit connection/transport default). */
int  tripi_http_router_add_stream(TriPiHttpRouter *r, const char *method, const char *path,
                                  bool prefix, uint32_t flags, size_t max_body_bytes,
                                  const TriPiHttpStreamSink *sink, void *ctx);
/* Effective request-body cap for (method, path): the per-route override when one is
 * registered, otherwise default_bytes. Returns default_bytes when no route matches. */
size_t tripi_http_router_body_limit(const TriPiHttpRouter *r, const char *method,
                                    const char *path, size_t default_bytes);

/* Preserved one-dispatch wrapper for existing callers (wraps TriPiHttpConn lifecycle). */
int  tripi_http_dispatch_fd(const TriPiHttpRouter *r, int fd);

/* Legacy fd-based send/read helpers (propagate partial writes, truncation, and errors).
 * When called inside a dispatched route handler for the active connection's fd, automatically
 * honors X-Request-ID, headers_sent guard, and final status tracking on the active TriPiHttpConn. */
int  tripi_http_send_all(const TriPiHttpTransport *tp, int fd, const void *buf, size_t len);
int  tripi_http_read_request(const TriPiHttpTransport *tp, int fd, TriPiHttpReq *out);

int  tripi_http_send_text(const TriPiHttpTransport *tp, int fd, int status,
                          const char *status_text, const char *content_type,
                          const char *body, size_t body_len);
int  tripi_http_send_text_ex(const TriPiHttpTransport *tp, int fd, int status,
                             const char *status_text, const char *content_type,
                             const char *extra_headers,
                             const char *body, size_t body_len);
int  tripi_http_send_json(const TriPiHttpTransport *tp, int fd, int status,
                          const char *status_text, const char *body, size_t body_len);
int  tripi_http_send_json_ex(const TriPiHttpTransport *tp, int fd, int status,
                             const char *status_text, const char *extra_headers,
                             const char *body, size_t body_len);
int  tripi_http_send_openai_error(const TriPiHttpTransport *tp, int fd, int status,
                                  const char *status_text, const char *msg);
int  tripi_http_send_openai_error_param(const TriPiHttpTransport *tp, int fd, int status,
                                        const char *status_text, const char *param,
                                        const char *msg);
int  tripi_http_send_ollama_error(const TriPiHttpTransport *tp, int fd, int status,
                                  const char *status_text, const char *msg);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_SERVER_HTTP_H */
