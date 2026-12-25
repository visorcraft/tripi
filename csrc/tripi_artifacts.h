/*
 * tripi_artifacts.h - Authenticated Tenant-Owned Artifact Store (/v1/files),
 *                     Image URL & Progressive Preview Delivery, and Durable
 *                     Model-Bound Batch Manager (/v1/batches) (Phase 10 Task D4).
 *
 * Server-only pure-C11 module (zero abort()/exit(), zero libtripi_engine.map
 * changes). Composes cleanly atop:
 *   - csrc/tripi_upload.{h,c}     (H7 streaming upload sink, 64 KiB RSS, SHA-256)
 *   - csrc/tripi_auth.h           (H2 scoped principals & tenant validation)
 *   - csrc/tripi_json.h           (JSON parsing & RFC 8259 string escaping)
 *   - csrc/tripi_strict_cfg.h     (A5 fail-closed JSON metadata & JSONL checks)
 *   - csrc/tripi_hash.h           (SHA-256 integrity verification)
 *
 * Security, Isolation & Durability Invariants:
 *   1. Dedicated artifact storage directory strictly distinct from model blobs;
 *      internal H7 TriPiUploadStore disables MODEL_BLOB mutations & quota.
 *   2. Cryptographically random opaque IDs ("file-<hex>", "img-<hex>",
 *      "batch-<hex>") — client filenames are validated metadata ONLY and are
 *      NEVER used as filesystem paths.
 *   3. Strict tenant ownership enforcement on every read/list/delete/download/
 *      batch operation (cross-tenant access denied with 403/404; listings are
 *      strictly partitioned per tenant).
 *   4. Explicit purpose + MIME allowlist (rejecting active/script types like
 *      HTML/SVG/JS), per-file byte ceiling, per-tenant & global byte quotas,
 *      disk-full protection, and SHA-256 integrity checks.
 *   5. Monotonic expiry TTL with ref-counted active-download pinning: expiry
 *      during an active download NEVER unlinks or corrupts an in-flight reader;
 *      marks expired (refusing new readers) and reclaims on final release.
 *   6. Atomic metadata persistence (temp + fsync + rename + dir fsync) and
 *      crash recovery on restart (orphan .part/.tmp/.bin sweep, corrupt entry
 *      quarantine, quota reconstruction, and batch journal replay).
 *   7. Image delivery: response_format="url" publishes generated images as
 *      expiring tenant-owned img-<hex> artifacts with opaque download URLs,
 *      plus opt-in progressive preview hook (keeping b64_json default intact).
 *   8. Durable /v1/batches: strict JSONL validation (unique custom_id, endpoint
 *      allowlist, size caps), exact (tenant_id, model_id, model_generation,
 *      weights_digest) binding refusing silent execution against replacement
 *      weights, idempotency_key support, bounded retries, crash-recoverable
 *      per-item progress journal, deterministic input-order output/error JSONL
 *      artifacts, and low-priority S1 admission hook (TRIPI_SCHED_PRIO_BATCH)
 *      holding ONLY opaque IDs and owned value buffers (ZERO dangling request
 *      or engine pointers).
 */
#ifndef TRIPI_ARTIFACTS_H
#define TRIPI_ARTIFACTS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#include "tripi_auth.h"
#include "tripi_hash.h"
#include "tripi_json.h"
#include "tripi_upload.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Constants, Bounds & S1 Priority Alignment
 * ============================================================================ */

/* Matches TRIPI_PRIO_BATCH (-1) in csrc/tripi_scheduler.h without requiring
 * engine headers in standalone server/host builds. */
#ifndef TRIPI_SCHED_PRIO_BATCH
#define TRIPI_SCHED_PRIO_BATCH (-1)
#endif

#define TRIPI_ART_FORMAT_VERSION              1u
#define TRIPI_ART_ID_MAX_LEN                  64u   /* "file-"/"img-"/"batch-" + 32 hex */
#define TRIPI_ART_PATH_MAX                    1024u
#define TRIPI_ART_URL_MAX                     256u
#define TRIPI_ART_PURPOSE_MAX                 32u
#define TRIPI_ART_MODEL_ID_MAX                127u
#define TRIPI_ART_ENDPOINT_MAX                64u
#define TRIPI_ART_CUSTOM_ID_MAX               128u
#define TRIPI_ART_IDEMPOTENCY_KEY_MAX         128u
#define TRIPI_ART_ERR_CODE_MAX                64u
#define TRIPI_ART_ERR_MSG_MAX                 256u
#define TRIPI_ART_MAX_TENANTS                 64u

/* Default resource ceilings */
#define TRIPI_ART_DEFAULT_MAX_FILE_BYTES      (64ULL * 1024ULL * 1024ULL)   /* 64 MiB */
#define TRIPI_ART_DEFAULT_TENANT_QUOTA_BYTES  (512ULL * 1024ULL * 1024ULL)  /* 512 MiB */
#define TRIPI_ART_DEFAULT_GLOBAL_QUOTA_BYTES  (2ULL * 1024ULL * 1024ULL * 1024ULL) /* 2 GiB */
#define TRIPI_ART_DEFAULT_FILE_TTL_SEC        86400.0                       /* 24 hours */
#define TRIPI_ART_DEFAULT_IMAGE_TTL_SEC       3600.0                        /* 1 hour */
#define TRIPI_ART_DEFAULT_PREVIEW_TTL_SEC     300.0                         /* 5 minutes */
#define TRIPI_ART_DEFAULT_MAX_ARTIFACTS       4096u
#define TRIPI_ART_DEFAULT_MAX_BATCHES         1024u
#define TRIPI_ART_DEFAULT_MAX_BATCH_ITEMS     10000u
#define TRIPI_ART_DEFAULT_MAX_LINE_BYTES      (256u * 1024u)                /* 256 KiB */
#define TRIPI_ART_DEFAULT_MAX_RETRIES         2u
#define TRIPI_ART_HARD_MAX_RETRIES            5u
#define TRIPI_ART_DEFAULT_URL_PREFIX          "/v1/files"

/* ============================================================================
 * Error Codes & Enums
 * ============================================================================ */

typedef enum {
    TRIPI_ART_OK                     =   0,
    TRIPI_ART_ERR_INVALID_ARG        =  -1, /* HTTP 400 */
    TRIPI_ART_ERR_UNAUTHENTICATED    =  -2, /* HTTP 401 */
    TRIPI_ART_ERR_FORBIDDEN          =  -3, /* HTTP 403: cross-tenant or scope */
    TRIPI_ART_ERR_NOT_FOUND          =  -4, /* HTTP 404: missing (or concealed cross-tenant) */
    TRIPI_ART_ERR_CONFLICT           =  -5, /* HTTP 409: state / idempotency / pin conflict */
    TRIPI_ART_ERR_EXPIRED            =  -6, /* HTTP 410 (or 404): artifact TTL elapsed */
    TRIPI_ART_ERR_TOO_LARGE          =  -7, /* HTTP 413: file or JSONL line exceeds cap */
    TRIPI_ART_ERR_UNSUPPORTED_MEDIA  =  -8, /* HTTP 415: disallowed MIME or purpose mismatch */
    TRIPI_ART_ERR_TIMEOUT            =  -9, /* HTTP 408: upload deadline elapsed */
    TRIPI_ART_ERR_QUOTA_EXCEEDED     = -10, /* HTTP 507: per-tenant or global byte quota */
    TRIPI_ART_ERR_DISK_FULL          = -11, /* HTTP 507: ENOSPC / disk headroom floor */
    TRIPI_ART_ERR_MODEL_MISMATCH     = -12, /* HTTP 409: model_id/generation/weights changed */
    TRIPI_ART_ERR_INVALID_JSONL      = -13, /* HTTP 400: malformed JSONL / dup custom_id / bad endpoint */
    TRIPI_ART_ERR_DIGEST_MISMATCH    = -14, /* HTTP 400: SHA-256 verification failed */
    TRIPI_ART_ERR_CORRUPT            = -15, /* HTTP 500: integrity / checksum failure */
    TRIPI_ART_ERR_BUSY               = -16, /* HTTP 503: max concurrent uploads/capacity */
    TRIPI_ART_ERR_IO                 = -17, /* HTTP 500: filesystem I/O error */
    TRIPI_ART_ERR_OOM                = -18, /* HTTP 500: allocation failure */
} TriPiArtError;

typedef enum {
    TRIPI_ARTIFACT_KIND_FILE          = 0, /* prefix: "file-" */
    TRIPI_ARTIFACT_KIND_IMAGE         = 1, /* prefix: "img-"  */
    TRIPI_ARTIFACT_KIND_IMAGE_PREVIEW = 2, /* prefix: "img-"  */
} TriPiArtifactKind;

typedef enum {
    TRIPI_ARTIFACT_PURPOSE_NONE          = 0,
    TRIPI_ARTIFACT_PURPOSE_BATCH         = 1, /* "batch" */
    TRIPI_ARTIFACT_PURPOSE_BATCH_OUTPUT  = 2, /* "batch_output" */
    TRIPI_ARTIFACT_PURPOSE_BATCH_ERROR   = 3, /* "batch_error" */
    TRIPI_ARTIFACT_PURPOSE_USER_DATA     = 4, /* "user_data" */
    TRIPI_ARTIFACT_PURPOSE_VISION        = 5, /* "vision" */
    TRIPI_ARTIFACT_PURPOSE_IMAGE_GEN     = 6, /* "image_generation" */
    TRIPI_ARTIFACT_PURPOSE_IMAGE_PREVIEW = 7, /* "image_preview" */
} TriPiArtifactPurpose;

typedef enum {
    TRIPI_IMG_RESP_FMT_B64_JSON = 0, /* Preserved default */
    TRIPI_IMG_RESP_FMT_URL      = 1, /* Opt-in expiring artifact URL */
} TriPiImageResponseFormat;

typedef enum {
    TRIPI_BATCH_STATUS_VALIDATING  = 0,
    TRIPI_BATCH_STATUS_IN_PROGRESS = 1,
    TRIPI_BATCH_STATUS_FINALIZING  = 2,
    TRIPI_BATCH_STATUS_COMPLETED   = 3,
    TRIPI_BATCH_STATUS_FAILED      = 4,
    TRIPI_BATCH_STATUS_CANCELLING  = 5,
    TRIPI_BATCH_STATUS_CANCELLED   = 6,
    TRIPI_BATCH_STATUS_EXPIRED     = 7,
} TriPiBatchStatus;

typedef enum {
    TRIPI_BATCH_EXEC_OK             = 0, /* Item succeeded; response_json recorded */
    TRIPI_BATCH_EXEC_RETRYABLE_ERR  = 1, /* Transient failure; retried up to max_retries */
    TRIPI_BATCH_EXEC_FATAL_ERR      = 2, /* Non-retryable item error; recorded immediately */
    TRIPI_BATCH_EXEC_MODEL_MISMATCH = 3, /* Active model binding diverged -> fail batch */
    TRIPI_BATCH_EXEC_CANCELLED      = 4, /* Execution cancelled externally */
} TriPiBatchExecOutcome;

/* ============================================================================
 * Configuration, Hooks & Diagnostics
 * ============================================================================ */

typedef struct {
    double  (*mono_clock_fn)(void *ctx);   /* NULL -> tripi_mono_sec() */
    int64_t (*wall_clock_fn)(void *ctx);   /* NULL -> time(NULL) */
    int     (*disk_free_fn)(const char *dir, uint64_t *out_avail_bytes, void *ctx);
    int     (*on_flush_fn)(uint64_t file_offset, size_t len, void *ctx);
    void    *ctx;
    /* Optional deterministic ID generator hook for collision-retry unit tests (NULL in production). */
    void    (*id_gen_fn)(const char *prefix, uint64_t seq, char *out, size_t out_cap, void *ctx);
} TriPiArtifactTestHooks;

typedef struct {
    const char *artifact_dir;              /* Required: dedicated dir distinct from model blobs */
    const char *model_blobs_dir;           /* Optional: if set, open() rejects overlap with artifact_dir */
    const char *url_prefix;                /* Default "/v1/files" (used for image download URLs) */
    uint64_t    max_file_bytes;            /* Per-file ceiling (default 64 MiB) */
    uint64_t    per_tenant_quota_bytes;    /* Per-tenant byte quota (default 512 MiB) */
    uint64_t    global_quota_bytes;        /* Global artifact quota (default 2 GiB) */
    uint64_t    min_free_disk_bytes;       /* Free disk headroom floor (0 = disabled) */
    double      default_file_ttl_sec;      /* Default file TTL (default 86400s; 0 = non-expiring) */
    double      default_image_ttl_sec;     /* Default generated image TTL (default 3600s) */
    double      default_preview_ttl_sec;   /* Default progressive preview TTL (default 300s) */
    uint32_t    upload_deadline_ms;        /* Per-upload monotonic deadline (default 300000 ms) */
    uint32_t    max_concurrent_uploads;    /* Bounded active uploads (default 16) */
    uint32_t    max_artifacts;             /* Bounded artifact catalog size (default 4096) */
    uint32_t    max_batches;               /* Bounded batch table size (default 1024) */
    uint32_t    max_batch_items;           /* Max JSONL lines per batch (default 10000) */
    uint32_t    max_jsonl_line_bytes;      /* Max single JSONL line bytes (default 256 KiB) */
    uint32_t    default_max_retries;       /* Default per-item retry cap (default 2, max 5) */
    bool        allow_unscoped_local;      /* Allow TRIPI_AUTH_MODE_NONE for local dev (default true) */
    bool        cross_tenant_returns_404;  /* false -> 403 Forbidden; true -> 404 Not Found */
    bool        sync_on_commit;            /* fsync temp files & parent dirs (default true) */
    bool        verify_sha256_on_open;     /* Re-hash data files during crash recovery (default true) */
    TriPiArtifactTestHooks hooks;          /* Zero-initialized in production */
} TriPiArtifactStoreConfig;

/* Immutable snapshot of a stored artifact (/v1/files or img-*). */
typedef struct {
    char                 artifact_id[TRIPI_ART_ID_MAX_LEN + 1u];
    TriPiArtifactKind    kind;
    TriPiArtifactPurpose purpose;
    char                 tenant_id[TRIPI_AUTH_TENANT_MAX_LEN + 1u];
    char                 filename[TRIPI_UPLOAD_MAX_FILENAME_LEN + 1u];
    char                 content_type[TRIPI_UPLOAD_MAX_CONTENT_TYPE_LEN + 1u];
    char                 sha256_hex[TRIPI_SHA256_HEX];
    char                 download_url[TRIPI_ART_URL_MAX];
    uint64_t             size_bytes;
    int64_t              created_at;       /* Unix epoch seconds */
    int64_t              expires_at;       /* Unix epoch seconds (0 if non-expiring) */
    double               created_mono;
    double               expires_mono;     /* 0.0 if non-expiring */
    uint32_t             active_readers;
    uint32_t             active_batch_pins;
    bool                 expired;
    bool                 deleted;
    /* Optional image metadata (0 for non-image artifacts) */
    int32_t              image_width;
    int32_t              image_height;
    int32_t              preview_step;
    int32_t              preview_total_steps;
} TriPiArtifactInfo;

/* Upload request parameters for streaming or one-shot /v1/files upload. */
typedef struct {
    const TriPiAuthPrincipal *principal;        /* Required */
    TriPiArtifactPurpose      purpose;          /* Required (validated against allowlist) */
    TriPiUploadFraming        framing;          /* FIXED or CHUNKED */
    uint64_t                  declared_size;    /* Required for FIXED; optional for CHUNKED */
    bool                      has_expected_size;
    const char               *expected_sha256;  /* Optional 64-hex or "sha256:<64-hex>" */
    const char               *filename;         /* Required sanitized metadata (NEVER path!) */
    const char               *content_type;     /* Required MIME (checked against allowlist) */
    double                    ttl_sec_override; /* <= 0.0 inherits store default; > 0 overrides */
    uint32_t                  deadline_ms;      /* 0 inherits store upload_deadline_ms */
} TriPiArtifactUploadReq;

typedef struct {
    uint64_t artifacts_recovered;
    uint64_t batches_recovered;
    uint64_t orphans_swept;
    uint64_t corrupt_skipped;
    uint64_t expired_on_open;
    uint64_t journal_torn_lines_trimmed;
} TriPiArtifactRecoveryStats;

typedef struct {
    uint32_t expired_reclaimed; /* Immediately unlinked (0 active readers/pins) */
    uint32_t expired_deferred;  /* Marked expired, retained for in-flight readers/pins */
} TriPiArtifactSweepStats;

typedef struct {
    uint64_t global_quota_bytes;
    uint64_t global_used_bytes;
    uint64_t global_reserved_bytes;
    uint32_t live_artifacts;
    uint32_t pending_reclaim_artifacts;
    uint32_t active_readers_total;
    uint32_t live_batches;
    uint64_t total_uploads;
    uint64_t total_downloads;
    uint64_t total_deletes;
    uint64_t total_expired_reclaimed;
    uint64_t total_cross_tenant_denied;
    TriPiArtifactRecoveryStats recovery;
} TriPiArtifactStoreStats;

/* ============================================================================
 * Image Delivery & Opt-In Progressive Preview Types
 * ============================================================================ */

typedef struct {
    char     artifact_id[TRIPI_ART_ID_MAX_LEN + 1u];
    char     download_url[TRIPI_ART_URL_MAX];
    char     sha256_hex[TRIPI_SHA256_HEX];
    char     content_type[TRIPI_UPLOAD_MAX_CONTENT_TYPE_LEN + 1u];
    uint64_t size_bytes;
    int64_t  created_at;
    int64_t  expires_at;
    int32_t  width;
    int32_t  height;
    int32_t  step;
    int32_t  total_steps;
    double   progress;
} TriPiImagePreviewEvent;

typedef void (*TriPiImagePreviewCb)(const TriPiImagePreviewEvent *ev, void *user);

/* Strictly opt-in progressive preview controller (zero-init / enabled=false is a no-op). */
typedef struct {
    bool                 enabled;                /* Default false */
    int32_t              preview_interval_steps; /* Emit every N steps (0 = disabled) */
    uint32_t             max_previews;           /* Cap previews per generation (default 8) */
    double               preview_ttl_sec;        /* 0 -> store default_preview_ttl_sec */
    bool                 replace_previous;       /* Mark prior preview deleted on new step */
    TriPiImagePreviewCb  on_preview;             /* Optional callback for SSE emission */
    void                *user;
    /* Internal tracking (zero-initialized by caller) */
    uint32_t             emitted_count;
    char                 last_preview_id[TRIPI_ART_ID_MAX_LEN + 1u];
} TriPiImagePreviewHook;

/* ============================================================================
 * Durable /v1/batches Types (Zero Engine/Request Pointers!)
 * ============================================================================ */

/* Exact model & weights identity bound at batch creation time. */
typedef struct {
    char     model_id[TRIPI_ART_MODEL_ID_MAX + 1u];
    uint64_t model_generation;
    char     weights_digest[TRIPI_SHA256_HEX]; /* Canonical 64 lowercase hex */
} TriPiBatchModelBinding;

typedef struct {
    const TriPiAuthPrincipal *principal;         /* Required */
    const char               *input_file_id;     /* Required tenant-owned file-* (purpose="batch") */
    const char               *endpoint;          /* Required allowlisted endpoint */
    const char               *completion_window; /* Required "24h" */
    TriPiBatchModelBinding    model_binding;     /* Required exact model/gen/weights binding */
    const char               *idempotency_key;   /* Optional per-tenant idempotency key */
    uint32_t                  max_retries;       /* 0 -> store default (capped at HARD_MAX_RETRIES) */
    const char               *metadata_json;     /* Optional small JSON object string */
} TriPiBatchCreateReq;

typedef struct {
    uint32_t total;
    uint32_t completed;
    uint32_t failed;
    uint32_t cancelled;
    uint32_t in_progress;
    uint32_t pending;
} TriPiBatchRequestCounts;

/* Immutable snapshot of a durable batch job (opaque IDs & metadata ONLY). */
typedef struct {
    char                    batch_id[TRIPI_ART_ID_MAX_LEN + 1u];
    char                    tenant_id[TRIPI_AUTH_TENANT_MAX_LEN + 1u];
    char                    endpoint[TRIPI_ART_ENDPOINT_MAX + 1u];
    char                    completion_window[16];
    char                    input_file_id[TRIPI_ART_ID_MAX_LEN + 1u];
    char                    output_file_id[TRIPI_ART_ID_MAX_LEN + 1u];
    char                    error_file_id[TRIPI_ART_ID_MAX_LEN + 1u];
    char                    idempotency_key[TRIPI_ART_IDEMPOTENCY_KEY_MAX + 1u];
    TriPiBatchModelBinding  model_binding;
    TriPiBatchStatus        status;
    int                     sched_priority;      /* Always TRIPI_SCHED_PRIO_BATCH (-1) */
    uint32_t                max_retries;
    TriPiBatchRequestCounts counts;
    int64_t                 created_at;
    int64_t                 in_progress_at;
    int64_t                 finalizing_at;
    int64_t                 completed_at;
    int64_t                 failed_at;
    int64_t                 cancelling_at;
    int64_t                 cancelled_at;
    int64_t                 expires_at;
    char                    failure_code[TRIPI_ART_ERR_CODE_MAX];
    char                    failure_message[TRIPI_ART_ERR_MSG_MAX];
} TriPiBatchInfo;

/* Owned value-only S1 admission execution ticket for one batch item.
 * Holds ONLY opaque IDs and owned copied JSON bytes — NEVER request/engine pointers! */
typedef struct {
    char                   batch_id[TRIPI_ART_ID_MAX_LEN + 1u];
    char                   tenant_id[TRIPI_AUTH_TENANT_MAX_LEN + 1u];
    char                   custom_id[TRIPI_ART_CUSTOM_ID_MAX + 1u];
    char                   endpoint[TRIPI_ART_ENDPOINT_MAX + 1u];
    uint32_t               line_index;
    uint32_t               attempt;          /* 1-based attempt number */
    int                    sched_priority;   /* Always TRIPI_SCHED_PRIO_BATCH (-1) */
    TriPiBatchModelBinding model_binding;
    char                  *body_json;        /* Owned NUL-terminated JSON object string */
    size_t                 body_json_len;
} TriPiBatchExecTicket;

/* Value-only result returned by batch item executor. */
typedef struct {
    TriPiBatchExecOutcome outcome;
    int                   http_status;       /* e.g. 200 on OK, 400/429/500/503 on error */
    char                  request_id[64];    /* Optional opaque request_id */
    char                 *response_json;     /* Optional owned JSON response body (freed by result_free) */
    size_t                response_json_len;
    char                  error_code[TRIPI_ART_ERR_CODE_MAX];
    char                  error_message[TRIPI_ART_ERR_MSG_MAX];
} TriPiBatchItemExecResult;

typedef TriPiBatchExecOutcome (*TriPiBatchItemExecFn)(const TriPiBatchExecTicket *ticket,
                                                      TriPiBatchItemExecResult *out_res,
                                                      void *exec_ctx);

/* Opaque handles */
typedef struct TriPiArtifactStore  TriPiArtifactStore;
typedef struct TriPiArtifactUpload TriPiArtifactUpload;
typedef struct TriPiArtifactReader TriPiArtifactReader;

/* ============================================================================
 * Pure Validators, Status/Enum Helpers & Config Defaults
 * ============================================================================ */

void          tripi_artifact_store_config_default(TriPiArtifactStoreConfig *cfg,
                                                  const char *artifact_dir);
int           tripi_artifact_error_http_status(TriPiArtError err);
const char   *tripi_artifact_error_str(TriPiArtError err);
const char   *tripi_artifact_purpose_str(TriPiArtifactPurpose purpose);
TriPiArtifactPurpose tripi_artifact_parse_purpose(const char *s);
const char   *tripi_batch_status_str(TriPiBatchStatus st);

bool tripi_artifact_id_valid(const char *id, TriPiArtifactKind *out_kind);
bool tripi_batch_id_valid(const char *id);
bool tripi_artifact_mime_allowed(TriPiArtifactPurpose purpose, const char *content_type,
                                 char *out_norm, size_t out_cap);
bool tripi_batch_endpoint_allowed(const char *endpoint);

/* Parse OpenAI /v1/images/generations response_format (NULL/"" -> b64_json default). */
TriPiArtError tripi_artifact_parse_image_response_format(const char *fmt,
                                                         TriPiImageResponseFormat *out_fmt);

/* ============================================================================
 * Store Lifecycle, Crash Recovery & Expiry Sweep
 * ============================================================================ */

TriPiArtifactStore *tripi_artifact_store_open(const TriPiArtifactStoreConfig *cfg,
                                              TriPiArtError *out_err,
                                              char *err_buf, size_t err_cap);
void                tripi_artifact_store_close(TriPiArtifactStore *store);

/* Mark expired artifacts past monotonic TTL. Artifacts with active_readers > 0
 * or active_batch_pins > 0 are marked expired (blocking new readers) and NEVER
 * unlinked until their final reader/pin releases! */
TriPiArtError tripi_artifact_sweep_expired(TriPiArtifactStore *store,
                                           TriPiArtifactSweepStats *out_stats);

void tripi_artifact_store_get_stats(TriPiArtifactStore *store, TriPiArtifactStoreStats *out);
int  tripi_artifact_store_get_tenant_usage(TriPiArtifactStore *store, const char *tenant_id,
                                           uint64_t *out_used, uint64_t *out_reserved,
                                           uint32_t *out_artifacts);

/* ============================================================================
 * /v1/files Operations (Streaming H7 Upload, List, Get, Download, Delete)
 * ============================================================================ */

TriPiArtError tripi_artifact_upload_begin(TriPiArtifactStore *store,
                                          const TriPiArtifactUploadReq *req,
                                          TriPiArtifactUpload **out_upload,
                                          char *err_buf, size_t err_cap);

TriPiArtError tripi_artifact_upload_write(TriPiArtifactUpload *up,
                                          const void *data, size_t len,
                                          char *err_buf, size_t err_cap);

TriPiUploadChunkResult tripi_artifact_upload_feed_chunked(TriPiArtifactUpload *up,
                                                          const uint8_t *wire, size_t len,
                                                          size_t *out_consumed,
                                                          TriPiArtError *out_err,
                                                          char *err_buf, size_t err_cap);

TriPiArtError tripi_artifact_upload_commit(TriPiArtifactUpload *up,
                                           TriPiArtifactInfo *out_info,
                                           char *err_buf, size_t err_cap);

void tripi_artifact_upload_abort(TriPiArtifactUpload *up);
void tripi_artifact_upload_destroy(TriPiArtifactUpload *up);

/* One-shot bounded upload convenience (still routed through H7 TriPiUploadStore). */
TriPiArtError tripi_artifact_put_bytes(TriPiArtifactStore *store,
                                       const TriPiArtifactUploadReq *req,
                                       const void *data, size_t len,
                                       TriPiArtifactInfo *out_info,
                                       char *err_buf, size_t err_cap);

/* Tenant-authorized metadata lookup, listing, and deletion. */
TriPiArtError tripi_artifact_get(TriPiArtifactStore *store,
                                 const TriPiAuthPrincipal *principal,
                                 const char *artifact_id,
                                 TriPiArtifactInfo *out_info,
                                 char *err_buf, size_t err_cap);

/* List caller's own tenant artifacts (optional purpose filter; after_id pagination). */
TriPiArtError tripi_artifact_list(TriPiArtifactStore *store,
                                  const TriPiAuthPrincipal *principal,
                                  TriPiArtifactPurpose purpose_filter, /* NONE = all */
                                  const char *after_id,
                                  size_t limit,
                                  TriPiArtifactInfo *out_items,
                                  size_t out_cap,
                                  size_t *out_count,
                                  bool *out_has_more,
                                  char *err_buf, size_t err_cap);

/* Delete a tenant-owned artifact. If active readers exist, marks deleted (blocking
 * new reads/listings) and reclaims file + quota automatically on final reader close.
 * Refuses deletion (409) if pinned by a live non-terminal batch job. */
TriPiArtError tripi_artifact_delete(TriPiArtifactStore *store,
                                    const TriPiAuthPrincipal *principal,
                                    const char *artifact_id,
                                    char *err_buf, size_t err_cap);

/* Ref-counted streaming download reader: pins artifact against expiry/unlink
 * until tripi_artifact_reader_close(). */
TriPiArtError tripi_artifact_open_download(TriPiArtifactStore *store,
                                           const TriPiAuthPrincipal *principal,
                                           const char *artifact_id,
                                           TriPiArtifactReader **out_reader,
                                           char *err_buf, size_t err_cap);

/* Read next chunk from pinned download handle. Returns >= 0 bytes read (0 = EOF),
 * or -1 on error (with *out_err populated). Verifies SHA-256 integrity on EOF! */
ssize_t       tripi_artifact_reader_read(TriPiArtifactReader *reader,
                                         void *buf, size_t cap,
                                         TriPiArtError *out_err,
                                         char *err_buf, size_t err_cap);
void          tripi_artifact_reader_info(const TriPiArtifactReader *reader,
                                         TriPiArtifactInfo *out_info);
void          tripi_artifact_reader_close(TriPiArtifactReader *reader);

/* Bounded full-content read convenience (uses ref-counted open_download internally). */
TriPiArtError tripi_artifact_read_all(TriPiArtifactStore *store,
                                      const TriPiAuthPrincipal *principal,
                                      const char *artifact_id,
                                      size_t max_bytes,
                                      uint8_t **out_buf,
                                      size_t *out_len,
                                      TriPiArtifactInfo *out_info,
                                      char *err_buf, size_t err_cap);

/* ============================================================================
 * Image URL Delivery & Opt-In Progressive Preview Helpers
 * ============================================================================ */

/* Publish generated PNG/JPEG/WebP image bytes as a tenant-owned expiring img-<hex>
 * artifact (for OpenAI /v1/images/generations response_format="url"). */
TriPiArtError tripi_artifact_publish_image(TriPiArtifactStore *store,
                                           const TriPiAuthPrincipal *principal,
                                           const uint8_t *image_bytes,
                                           size_t image_len,
                                           const char *content_type, /* e.g. "image/png" */
                                           int32_t width,
                                           int32_t height,
                                           double ttl_sec_override,  /* <=0 uses default_image_ttl_sec */
                                           TriPiArtifactInfo *out_info,
                                           char *err_buf, size_t err_cap);

/* Opt-in progressive preview publisher: no-op when !hook || !hook->enabled or
 * step is not on preview_interval_steps. Publishes short-lived tenant-owned
 * img-<hex> preview artifact and invokes hook->on_preview(). */
TriPiArtError tripi_artifact_publish_image_preview(TriPiArtifactStore *store,
                                                   const TriPiAuthPrincipal *principal,
                                                   TriPiImagePreviewHook *hook,
                                                   int32_t step,
                                                   int32_t total_steps,
                                                   const uint8_t *preview_bytes,
                                                   size_t preview_len,
                                                   const char *content_type,
                                                   int32_t width,
                                                   int32_t height,
                                                   bool *out_emitted,
                                                   TriPiImagePreviewEvent *out_event,
                                                   char *err_buf, size_t err_cap);

/* ============================================================================
 * Durable /v1/batches Operations (Model-Bound, Crash-Recoverable, S1 Low-Prio)
 * ============================================================================ */

TriPiArtError tripi_batch_create(TriPiArtifactStore *store,
                                 const TriPiBatchCreateReq *req,
                                 TriPiBatchInfo *out_info,
                                 bool *out_idempotent_replay,
                                 char *err_buf, size_t err_cap);

TriPiArtError tripi_batch_get(TriPiArtifactStore *store,
                              const TriPiAuthPrincipal *principal,
                              const char *batch_id,
                              TriPiBatchInfo *out_info,
                              char *err_buf, size_t err_cap);

TriPiArtError tripi_batch_list(TriPiArtifactStore *store,
                               const TriPiAuthPrincipal *principal,
                               const char *after_id,
                               size_t limit,
                               TriPiBatchInfo *out_items,
                               size_t out_cap,
                               size_t *out_count,
                               bool *out_has_more,
                               char *err_buf, size_t err_cap);

TriPiArtError tripi_batch_cancel(TriPiArtifactStore *store,
                                 const TriPiAuthPrincipal *principal,
                                 const char *batch_id,
                                 TriPiBatchInfo *out_info,
                                 char *err_buf, size_t err_cap);

/* Claim the next pending item as an owned value-only S1 low-priority ticket
 * (sched_priority == TRIPI_SCHED_PRIO_BATCH). Verifies current_model_binding
 * strictly BEFORE claiming; on mismatch transitions batch to FAILED and returns
 * TRIPI_ART_ERR_MODEL_MISMATCH. Sets *out_has_ticket=false when no pending item
 * remains (call tripi_batch_finalize_if_ready or tripi_batch_step). */
TriPiArtError tripi_batch_claim_next_ticket(TriPiArtifactStore *store,
                                            const char *batch_id,
                                            const TriPiBatchModelBinding *current_model_binding,
                                            TriPiBatchExecTicket *out_ticket,
                                            bool *out_has_ticket,
                                            char *err_buf, size_t err_cap);

/* Record value-only execution outcome for a claimed ticket into the crash-safe
 * per-item progress journal, applying bounded retries or finalizing output/error
 * JSONL artifacts in deterministic input order when all items settle. */
TriPiArtError tripi_batch_complete_ticket(TriPiArtifactStore *store,
                                          const TriPiBatchExecTicket *ticket,
                                          const TriPiBatchItemExecResult *result,
                                          TriPiBatchInfo *out_info,
                                          char *err_buf, size_t err_cap);

/* Convenience runner: executes up to max_steps pending items (0 = run to terminal)
 * using current_model_binding and value-only exec_fn, persisting every item to
 * the crash-recoverable journal and emitting deterministic output/error JSONL files. */
TriPiArtError tripi_batch_step(TriPiArtifactStore *store,
                               const char *batch_id,
                               const TriPiBatchModelBinding *current_model_binding,
                               uint32_t max_steps,
                               TriPiBatchItemExecFn exec_fn,
                               void *exec_ctx,
                               TriPiBatchInfo *out_info,
                               char *err_buf, size_t err_cap);

void tripi_batch_ticket_free(TriPiBatchExecTicket *ticket);
void tripi_batch_item_result_free(TriPiBatchItemExecResult *res);

/* ============================================================================
 * OpenAI-Compatible JSON Response Formatters
 * ============================================================================ */

int tripi_artifact_format_file_json(const TriPiArtifactInfo *info, TriPiJsonBuf *jb);
int tripi_artifact_format_file_list_json(const TriPiArtifactInfo *items, size_t count,
                                         bool has_more, TriPiJsonBuf *jb);
int tripi_artifact_format_delete_json(const char *artifact_id, bool deleted, TriPiJsonBuf *jb);
int tripi_artifact_format_image_url_response(const TriPiArtifactInfo *info, TriPiJsonBuf *jb);
int tripi_batch_format_json(const TriPiBatchInfo *info, TriPiJsonBuf *jb);
int tripi_batch_format_list_json(const TriPiBatchInfo *items, size_t count,
                                 bool has_more, TriPiJsonBuf *jb);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_ARTIFACTS_H */
