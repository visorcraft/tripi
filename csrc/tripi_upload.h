/*
 * tripi_upload.h - Streaming Authenticated Upload Sink with Bounded RSS,
 *                  Atomic Disk-Quota Reservation, Running SHA-256, and
 *                  Crash-Safe Publication (Wave 6 Task H7).
 *
 * Server-only pure-C11 module (zero abort()/exit(), zero libtripi_engine.map
 * changes). Shared by model blobs (S8: /api/blobs/{digest}) and private
 * files/artifacts (D4: /v1/files) while keeping ordinary JSON request routes
 * strictly capped.
 *
 * Security & Storage Invariants:
 *   - Pre-flight authorization, metadata/digest validation, declared-size
 *     enforcement, and atomic disk-quota reservation occur in
 *     tripi_upload_begin() BEFORE reading any large payload.
 *   - Supports BOTH fixed Content-Length and RFC 9112 chunked
 *     Transfer-Encoding streaming with O(1) bounded memory (fixed 64 KiB write
 *     buffer per active session; zero full-body heap buffering).
 *   - Writes strictly into opaque server-generated temp files opened with
 *     O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC (mode 0600). Client
 *     filenames are validated & stored ONLY as metadata, NEVER as filesystem
 *     paths.
 *   - Computes streaming SHA-256 (tripi_sha256), enforces monotonic deadlines
 *     and overflow-checked cumulative byte ceilings, fsyncs temp file, verifies
 *     exact byte length and expected SHA-256 digest (constant-time), and
 *     atomically publishes via rename() + parent directory fsync().
 *   - Unconditionally deletes temp files and releases reserved quota on abort,
 *     disconnect, timeout, digest/size mismatch, ENOSPC, OOM, or restart
 *     orphan sweep (tripi_upload_sweep_orphans) so NO incomplete object EVER
 *     becomes visible.
 *   - Separates MODEL_BLOB and PRIVATE_ARTIFACT namespaces for storage layout,
 *     authorization, size caps, quotas, retention/TTL, and deletion policies.
 */
#ifndef TRIPI_UPLOAD_H
#define TRIPI_UPLOAD_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_auth.h"
#include "tripi_hash.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Constants & Hard Bounds
 * ============================================================================ */
#define TRIPI_UPLOAD_WRITE_BUF_BYTES        (64u * 1024u) /* Fixed 64 KiB streaming buffer */
#define TRIPI_UPLOAD_DEFAULT_CHUNK_RESERVE  (1024u * 1024u) /* 1 MiB dynamic reservation quantum */
#define TRIPI_UPLOAD_MAX_FILENAME_LEN       255u
#define TRIPI_UPLOAD_MAX_CONTENT_TYPE_LEN   127u
#define TRIPI_UPLOAD_MAX_OBJECT_ID_LEN      95u
#define TRIPI_UPLOAD_MAX_PATH_LEN           512u
#define TRIPI_UPLOAD_MAX_TENANTS            64u
#define TRIPI_UPLOAD_MAX_CONCURRENT_DEFAULT 16u
#define TRIPI_UPLOAD_MAX_CONCURRENT_CAP     128u
#define TRIPI_UPLOAD_MAX_OBJECTS_DEFAULT    4096u
#define TRIPI_UPLOAD_DEFAULT_DEADLINE_MS    300000u       /* 5 minutes */
#define TRIPI_UPLOAD_MAX_CHUNK_LINE_BYTES   4096u
#define TRIPI_UPLOAD_MAX_CHUNK_HEX_DIGITS   16u
#define TRIPI_UPLOAD_MAX_CHUNKS             65536u
#define TRIPI_UPLOAD_MAX_CHUNK_OVERHEAD     (64u * 1024u)
#define TRIPI_UPLOAD_MAX_TRAILER_BYTES      16384u
#define TRIPI_UPLOAD_MAX_TRAILERS           32u

/* Default per-namespace ceilings */
#define TRIPI_UPLOAD_DEFAULT_BLOB_MAX_BYTES        (64ULL * 1024ULL * 1024ULL * 1024ULL) /* 64 GiB */
#define TRIPI_UPLOAD_DEFAULT_BLOB_QUOTA_BYTES      (128ULL * 1024ULL * 1024ULL * 1024ULL)
#define TRIPI_UPLOAD_DEFAULT_ARTIFACT_MAX_BYTES    (512ULL * 1024ULL * 1024ULL)          /* 512 MiB */
#define TRIPI_UPLOAD_DEFAULT_ARTIFACT_QUOTA_BYTES  (4ULL * 1024ULL * 1024ULL * 1024ULL)  /* 4 GiB */
#define TRIPI_UPLOAD_DEFAULT_TENANT_QUOTA_BYTES    (1ULL * 1024ULL * 1024ULL * 1024ULL)  /* 1 GiB */
#define TRIPI_UPLOAD_DEFAULT_GLOBAL_QUOTA_BYTES    (132ULL * 1024ULL * 1024ULL * 1024ULL)
#define TRIPI_UPLOAD_DEFAULT_ARTIFACT_TTL_SEC      86400.0                               /* 24 hours */

/* ============================================================================
 * Enums & Status Codes
 * ============================================================================ */

typedef enum {
    TRIPI_UPLOAD_NS_MODEL_BLOB       = 0, /* S8: admin-only content-addressed model blobs */
    TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT = 1, /* D4: tenant-owned private files & artifacts */
    TRIPI_UPLOAD_NS_COUNT            = 2,
} TriPiUploadNamespace;

typedef enum {
    TRIPI_UPLOAD_FRAMING_FIXED   = 0, /* Known Content-Length */
    TRIPI_UPLOAD_FRAMING_CHUNKED = 1, /* RFC 9112 Transfer-Encoding: chunked */
} TriPiUploadFraming;

typedef enum {
    TRIPI_UPLOAD_OK = 0,
    TRIPI_UPLOAD_ERR_INVALID_ARG      = -1,  /* HTTP 400: bad args/metadata/filename/digest */
    TRIPI_UPLOAD_ERR_UNAUTHENTICATED  = -2,  /* HTTP 401: missing/invalid credentials */
    TRIPI_UPLOAD_ERR_FORBIDDEN        = -3,  /* HTTP 403: insufficient scope or cross-tenant */
    TRIPI_UPLOAD_ERR_NOT_FOUND        = -4,  /* HTTP 404: object not found in namespace */
    TRIPI_UPLOAD_ERR_TIMEOUT          = -5,  /* HTTP 408: monotonic upload deadline exceeded */
    TRIPI_UPLOAD_ERR_CONFLICT         = -6,  /* HTTP 409: object pinned/in-use or state conflict */
    TRIPI_UPLOAD_ERR_TOO_LARGE        = -7,  /* HTTP 413: declared or cumulative size > limit */
    TRIPI_UPLOAD_ERR_DIGEST_MISMATCH  = -8,  /* HTTP 400: computed SHA-256 != expected SHA-256 */
    TRIPI_UPLOAD_ERR_SIZE_MISMATCH    = -9,  /* HTTP 400: actual bytes != declared/expected bytes */
    TRIPI_UPLOAD_ERR_INVALID_CHUNK    = -10, /* HTTP 400: malformed chunked wire encoding */
    TRIPI_UPLOAD_ERR_FORBIDDEN_TRAILER= -11, /* HTTP 400: forbidden security/framing trailer */
    TRIPI_UPLOAD_ERR_QUOTA_EXCEEDED   = -12, /* HTTP 507: global/namespace/tenant quota exceeded */
    TRIPI_UPLOAD_ERR_DISK_FULL        = -13, /* HTTP 507: ENOSPC/EDQUOT or free-space floor */
    TRIPI_UPLOAD_ERR_BUSY             = -14, /* HTTP 503: max concurrent uploads or admin off */
    TRIPI_UPLOAD_ERR_IO               = -15, /* HTTP 500: filesystem I/O error */
    TRIPI_UPLOAD_ERR_OOM              = -16, /* HTTP 500: allocation failure */
    TRIPI_UPLOAD_ERR_STATE            = -17, /* HTTP 409: operation invalid for session state */
} TriPiUploadError;

typedef enum {
    TRIPI_UPLOAD_CHUNK_NEED_DATA = 0,  /* Need more wire bytes */
    TRIPI_UPLOAD_CHUNK_COMPLETE  = 1,  /* Terminating 0-chunk + trailers parsed cleanly */
    TRIPI_UPLOAD_CHUNK_ERROR     = -1, /* Error recorded on session */
} TriPiUploadChunkResult;

/* ============================================================================
 * Policy, Configuration & Test Hooks
 * ============================================================================ */

typedef struct {
    uint64_t max_object_bytes;        /* Per-object byte ceiling */
    uint64_t quota_bytes;             /* Total namespace byte quota */
    uint64_t per_tenant_quota_bytes;  /* Per-tenant byte quota (0 = inherit quota_bytes) */
    double   ttl_sec;                 /* Retention TTL in seconds (0 = non-expiring) */
    uint32_t default_deadline_ms;     /* Per-upload monotonic deadline */
    bool     require_expected_sha256; /* Require caller-supplied expected SHA-256 */
    bool     allow_unscoped_local;    /* Allow TRIPI_AUTH_MODE_NONE for local dev (default false for MODEL_BLOB) */
} TriPiUploadNsPolicy;

/* Optional deterministic test hooks (leave all NULL in production). */
typedef struct {
    double (*clock_fn)(void *ctx);
    int    (*disk_free_fn)(const char *dir, uint64_t *out_avail_bytes, void *ctx);
    /* Called before writing each buffered chunk to fd.
     * Return 0: perform real write(fd, ...).
     * Return > 0: simulate POSIX errno (e.g. ENOSPC, EIO) without writing.
     * Return < 0: logical sink mode (skip physical disk write while still running
     *             SHA-256, 64 KiB buffering, quota, deadline & size accounting). */
    int    (*on_flush_fn)(uint64_t file_offset, size_t len, void *ctx);
    void  *ctx;
} TriPiUploadTestHooks;

typedef struct {
    const char          *storage_root;            /* Base storage directory (required) */
    uint64_t             global_quota_bytes;      /* Global combined quota across all namespaces */
    uint64_t             min_free_disk_bytes;     /* Reserve headroom checked via statvfs (0 = disabled) */
    uint64_t             chunk_reserve_step_bytes;/* Incremental reservation step for chunked uploads */
    uint32_t             max_concurrent_uploads;  /* Bounded active concurrent uploads */
    uint32_t             max_objects;             /* Bounded catalog entries */
    bool                 admin_enabled;           /* Must be true for MODEL_BLOB mutations */
    bool                 sync_on_commit;          /* fsync temp file + parent dir before/after rename (default true) */
    TriPiUploadNsPolicy  ns_policy[TRIPI_UPLOAD_NS_COUNT];
    TriPiUploadTestHooks hooks;                   /* Zero-initialized in production */
} TriPiUploadConfig;

/* Pre-flight request parameters passed to tripi_upload_begin(). */
typedef struct {
    TriPiUploadNamespace      ns;
    TriPiUploadFraming        framing;
    const TriPiAuthPrincipal *principal;       /* Authenticated principal (required) */
    uint64_t                  declared_size;   /* Exact byte length for FIXED; optional expected_size for CHUNKED */
    bool                      has_expected_size; /* Set true for CHUNKED if exact expected length is known */
    const char               *expected_sha256; /* Optional: 64-hex or "sha256:<64-hex>" */
    const char               *client_filename; /* Optional metadata only (NEVER used as filesystem path) */
    const char               *content_type;    /* Optional bounded MIME type metadata */
    uint32_t                  deadline_ms;     /* 0 -> inherit namespace default_deadline_ms */
} TriPiUploadRequest;

/* Immutable committed object descriptor returned on commit / lookup. */
typedef struct {
    TriPiUploadNamespace ns;
    char                 object_id[TRIPI_UPLOAD_MAX_OBJECT_ID_LEN + 1u];
    char                 tenant_id[TRIPI_AUTH_TENANT_MAX_LEN + 1u];
    char                 sha256_hex[TRIPI_SHA256_HEX];
    char                 sanitized_filename[TRIPI_UPLOAD_MAX_FILENAME_LEN + 1u];
    char                 content_type[TRIPI_UPLOAD_MAX_CONTENT_TYPE_LEN + 1u];
    char                 final_path[TRIPI_UPLOAD_MAX_PATH_LEN];
    uint64_t             size_bytes;
    double               created_mono;
    double               expires_mono;         /* 0.0 if non-expiring */
    uint32_t             refcount;
    bool                 deduplicated;         /* true if content-addressed MODEL_BLOB already existed */
} TriPiUploadObject;

/* Thread-safe store accounting snapshot. */
typedef struct {
    uint64_t global_quota_bytes;
    uint64_t global_used_bytes;
    uint64_t global_reserved_bytes;
    uint32_t active_uploads;
    uint64_t ns_used_bytes[TRIPI_UPLOAD_NS_COUNT];
    uint64_t ns_reserved_bytes[TRIPI_UPLOAD_NS_COUNT];
    uint32_t ns_object_count[TRIPI_UPLOAD_NS_COUNT];
    uint32_t ns_active_uploads[TRIPI_UPLOAD_NS_COUNT];
    uint64_t total_commits;
    uint64_t total_aborts;
    uint64_t total_preflight_rejects;
    uint64_t total_orphans_swept;
} TriPiUploadStoreStats;

typedef struct {
    uint64_t orphans_removed;
    uint64_t orphan_bytes_reclaimed;
    uint64_t active_skipped;
    uint64_t errors;
} TriPiUploadSweepStats;

typedef struct TriPiUploadStore   TriPiUploadStore;
typedef struct TriPiUploadSession TriPiUploadSession;

/* ============================================================================
 * Pure Validators, Route Classifier & Error Mapping
 * ============================================================================ */

void tripi_upload_config_default(TriPiUploadConfig *cfg, const char *storage_root);

/* Map TriPiUploadError to standard HTTP status code (400/401/403/404/408/409/413/500/503/507). */
int         tripi_upload_error_http_status(TriPiUploadError err);
const char *tripi_upload_error_str(TriPiUploadError err);
const char *tripi_upload_namespace_str(TriPiUploadNamespace ns);

/* Strict client filename validator (metadata only — NEVER used as filesystem path).
 * Rejects empty, NUL bytes, path traversal (".."), '/' or '\\', ':', leading '.',
 * control characters (< 0x20, 0x7F), or lengths > 255. Writes sanitized copy to out. */
TriPiUploadError tripi_upload_validate_filename(const char *name, size_t len,
                                                char *out, size_t out_cap);

/* Strict SHA-256 digest validator: accepts 64 hex chars or "sha256:<64 hex chars>".
 * Normalizes to canonical 64 lowercase hex chars + 32 raw bytes. */
TriPiUploadError tripi_upload_parse_digest(const char *s, size_t len,
                                           uint8_t out_bytes[TRIPI_SHA256_BYTES],
                                           char out_hex[TRIPI_SHA256_HEX]);

/* Strict Content-Type metadata validator (bounded printable ASCII, no CR/LF/NUL). */
TriPiUploadError tripi_upload_validate_content_type(const char *s, size_t len,
                                                    char *out, size_t out_cap);

/* Route classifier separating upload routes from small JSON request paths.
 * Returns the route-specific body byte ceiling (default_json_limit for non-upload paths). */
uint64_t tripi_upload_route_body_limit(const TriPiUploadStore *store,
                                       const char *method, const char *path,
                                       uint64_t default_json_limit,
                                       TriPiUploadNamespace *out_ns,
                                       bool *out_is_upload);

/* ============================================================================
 * Store Lifecycle, Orphan Recovery & Object Management
 * ============================================================================ */

TriPiUploadStore *tripi_upload_store_create(const TriPiUploadConfig *cfg,
                                            TriPiUploadError *out_err,
                                            char *err_buf, size_t err_cap);
void              tripi_upload_store_destroy(TriPiUploadStore *store);

/* Sweep stale orphaned .part temp files left behind by prior crashed processes
 * (skips active in-flight sessions owned by this live store). */
TriPiUploadError  tripi_upload_sweep_orphans(TriPiUploadStore *store,
                                             TriPiUploadSweepStats *out_stats);

/* Thread-safe store & per-tenant quota snapshots. */
void tripi_upload_store_get_stats(TriPiUploadStore *store, TriPiUploadStoreStats *out);
int  tripi_upload_store_get_tenant_usage(TriPiUploadStore *store, const char *tenant_id,
                                         uint64_t *out_used, uint64_t *out_reserved,
                                         uint32_t *out_active);

/* Authorized lookup & namespace-specific deletion / retention expiry. */
TriPiUploadError tripi_upload_lookup_object(TriPiUploadStore *store,
                                            TriPiUploadNamespace ns,
                                            const TriPiAuthPrincipal *principal,
                                            const char *object_id,
                                            TriPiUploadObject *out_obj);

TriPiUploadError tripi_upload_delete_object(TriPiUploadStore *store,
                                            TriPiUploadNamespace ns,
                                            const TriPiAuthPrincipal *principal,
                                            const char *object_id,
                                            char *err_buf, size_t err_cap);

/* Pin/unpin an object (e.g. live model lease protecting a MODEL_BLOB from deletion). */
TriPiUploadError tripi_upload_pin_object(TriPiUploadStore *store,
                                         TriPiUploadNamespace ns,
                                         const char *object_id);
TriPiUploadError tripi_upload_unpin_object(TriPiUploadStore *store,
                                           TriPiUploadNamespace ns,
                                           const char *object_id);

/* Expire PRIVATE_ARTIFACT objects past their monotonic TTL (never touches MODEL_BLOB). */
uint32_t tripi_upload_expire_artifacts(TriPiUploadStore *store);

/* ============================================================================
 * Streaming Upload Session Lifecycle (Pre-Flight -> Stream -> Commit/Abort)
 * ============================================================================ */

/* Pre-flight authorization, metadata/size checks, atomic disk-quota reservation,
 * and O_CREAT|O_EXCL|O_NOFOLLOW temp-file creation BEFORE reading payload bytes. */
TriPiUploadError tripi_upload_begin(TriPiUploadStore *store,
                                    const TriPiUploadRequest *req,
                                    TriPiUploadSession **out_session,
                                    char *err_buf, size_t err_cap);

/* Incremental streaming ingestion of raw payload bytes (O(1) bounded 64 KiB buffer,
 * running SHA-256, monotonic deadline, checked cumulative ceiling & dynamic quota). */
TriPiUploadError tripi_upload_write_chunk(TriPiUploadSession *session,
                                          const void *data, size_t len,
                                          char *err_buf, size_t err_cap);

/* Incremental RFC 9112 chunked Transfer-Encoding decoder feeding directly into
 * tripi_upload_write_chunk() with zero full-body buffering. */
TriPiUploadChunkResult tripi_upload_feed_chunked(TriPiUploadSession *session,
                                                 const uint8_t *wire, size_t len,
                                                 size_t *out_consumed,
                                                 TriPiUploadError *out_err,
                                                 char *err_buf, size_t err_cap);

/* Flush, fsync, verify exact byte length and expected SHA-256 digest, and atomically
 * publish via rename() + parent dir fsync(). On ANY failure unconditionally deletes
 * temp file and releases reserved quota so no incomplete object becomes visible. */
TriPiUploadError tripi_upload_commit(TriPiUploadSession *session,
                                     TriPiUploadObject *out_obj,
                                     char *err_buf, size_t err_cap);

/* Unconditionally delete temp file and release reserved disk quota (idempotent). */
void tripi_upload_abort(TriPiUploadSession *session);

/* Destroy session handle (automatically aborts if still active). */
void tripi_upload_session_destroy(TriPiUploadSession *session);

/* Inspection helpers for progress / diagnostics. */
uint64_t         tripi_upload_session_received_bytes(const TriPiUploadSession *session);
uint64_t         tripi_upload_session_reserved_bytes(const TriPiUploadSession *session);
TriPiUploadError tripi_upload_session_last_error(const TriPiUploadSession *session);
const char      *tripi_upload_session_tmp_path(const TriPiUploadSession *session);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_UPLOAD_H */
