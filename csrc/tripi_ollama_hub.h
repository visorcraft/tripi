/*
 * tripi_ollama_hub.h - Admin-Only Content-Addressed Ollama Model Blob Store,
 *                      Atomic Manifest & Reference-Counted GC Engine, Local
 *                      Model Management (/api/blobs, /api/create, /api/copy,
 *                      /api/delete), and Opt-In Authenticated Remote Model Hub
 *                      Client (/api/pull, /api/push) (Wave 7 Task S8).
 *
 * Strictly server-side pure-C11 module (ZERO abort()/exit(), ZERO
 * libtripi_engine.map exports, C++17 header compatible). Built on top of:
 *   - csrc/tripi_upload.{h,c}         (H7 streaming O(1)-RSS upload sink)
 *   - csrc/tripi_model_manager.{h,c}  (S3/S4 versioned catalog & live leases)
 *   - csrc/tripi_lora_registry.{h,c}  (S7 request-selected LoRA gating)
 *   - csrc/tripi_auth.{h,c}           (H2 scoped admin authorization)
 *   - csrc/tripi_strict_cfg.{h,c}     (A5 fail-closed JSON validation)
 *   - csrc/tripi_server_http.{h,c}    (H1/H5 router & connection dispatch)
 *
 * Security, Crash-Safety & Lifecycle Invariants:
 *   1. All endpoints (/api/blobs/{digest}, /api/create, /api/copy, /api/delete,
 *      /api/pull, /api/push) are strictly ADMIN-ONLY: unauthenticated -> 401,
 *      non-admin or legacy --api-key -> 403, admin disabled / unscoped -> 503.
 *   2. Content-addressed model blobs enforce strict `sha256:<64-lowercase-hex>`
 *      digests, reject client filenames and path traversal, stream through H7
 *      TriPiUploadSession with O(1) bounded 64 KiB memory, verify exact size
 *      and constant-time SHA-256, and atomically publish into
 *      `<store_dir>/blobs/sha256-<hex>` (no incomplete blob ever visible).
 *   3. Manifests under `<store_dir>/manifests/` and blob metadata are written
 *      atomically (O_CREAT|O_EXCL|O_NOFOLLOW temp + fsync + rename + dir fsync).
 *      Startup recovery sweeps orphan staging files and rebuilds blob refcounts
 *      solely from committed valid manifests.
 *   4. `/api/create` parses bounded Modelfiles and/or structured JSON, verifies
 *      every referenced blob digest exists, gates adapter manifests strictly on
 *      S7 `tripi_lora_registry` capability & family eligibility, and applies
 *      versioned `TriPiModelCatalog` updates with complete atomic rollback on
 *      catalog failure.
 *   5. `/api/copy` creates atomic manifest aliases incrementing shared blob
 *      refcounts without duplicating multi-GB weights.
 *   6. `/api/delete` refuses deletion (HTTP 409) while a model holds live
 *      `TriPiModelManager` leases (or active loading/draining/reloading state),
 *      decrements shared blob refcounts, unlinks blobs ONLY when refcount
 *      reaches 0, and preserves shared blobs referenced by any other model.
 *   7. Remote `/api/pull` and `/api/push` are strictly OFF by default (503).
 *      When explicitly enabled, they enforce a non-empty trusted host
 *      allowlist, HTTPS + verified TLS policy, SSRF blocking (initial URL,
 *      every redirect hop, and resolved IP), pinned digest verification (no
 *      floating unpinned tags), bounded redirects (default max 5) with
 *      cross-origin credential stripping, resumable staging verified end-to-end
 *      through H7 SHA-256 before publication, and explicit publish permission
 *      checks for `/api/push`.
 */
#ifndef TRIPI_OLLAMA_HUB_H
#define TRIPI_OLLAMA_HUB_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_auth.h"
#include "tripi_hash.h"
#include "tripi_json.h"
#include "tripi_lora_registry.h"
#include "tripi_model_manager.h"
#include "tripi_server_http.h"
#include "tripi_upload.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Constants & Hard Bounds
 * ============================================================================ */

#define TRIPI_HUB_DIGEST_LEN                 71u   /* "sha256:" + 64 lowercase hex */
#define TRIPI_HUB_DIGEST_BUF                 72u   /* 71 + NUL */
#define TRIPI_HUB_MAX_MODEL_NAME_LEN         TRIPI_CATALOG_ID_MAX_LEN
#define TRIPI_HUB_MAX_PATH_LEN               TRIPI_UPLOAD_MAX_PATH_LEN
#define TRIPI_HUB_MAX_BLOBS_DEFAULT          1024u
#define TRIPI_HUB_MAX_BLOBS_CAP              4096u
#define TRIPI_HUB_MAX_MANIFESTS_DEFAULT      TRIPI_CATALOG_MAX_MODELS /* 32 */
#define TRIPI_HUB_MAX_MANIFEST_FILES         16u
#define TRIPI_HUB_MAX_MANIFEST_ADAPTERS      TRIPI_LORA_REG_MAX_SELECT /* 8 */
#define TRIPI_HUB_MAX_MODELFILE_BYTES        (128u * 1024u)
#define TRIPI_HUB_MAX_MODELFILE_LINES        512u
#define TRIPI_HUB_MAX_TEMPLATE_BYTES         (64u * 1024u)
#define TRIPI_HUB_MAX_SYSTEM_BYTES           (64u * 1024u)
#define TRIPI_HUB_MAX_LICENSE_BYTES          (32u * 1024u)
#define TRIPI_HUB_MAX_STOPS                  16u
#define TRIPI_HUB_MAX_STOP_LEN               128u
#define TRIPI_HUB_MAX_ALLOWED_HOSTS          32u
#define TRIPI_HUB_MAX_PUSH_TENANTS           16u
#define TRIPI_HUB_MAX_HOST_LEN               255u
#define TRIPI_HUB_MAX_URL_LEN                1024u
#define TRIPI_HUB_DEFAULT_MAX_REDIRECTS      5u
#define TRIPI_HUB_MAX_REDIRECTS_CAP          10u
#define TRIPI_HUB_DEFAULT_REMOTE_TIMEOUT_MS  60000u
#define TRIPI_HUB_MAX_REMOTE_MANIFEST_BYTES  (256u * 1024u)
#define TRIPI_HUB_DEFAULT_CATALOG_RAM_BYTES  (16ULL * 1024ULL * 1024ULL * 1024ULL)

/* ============================================================================
 * Error & Status Codes
 * ============================================================================ */

typedef enum {
    TRIPI_HUB_OK                       =  0,
    TRIPI_HUB_ERR_INVALID_ARG          = -1,  /* HTTP 400: bad syntax/digest/name/modelfile */
    TRIPI_HUB_ERR_UNAUTHENTICATED      = -2,  /* HTTP 401: missing/invalid credentials */
    TRIPI_HUB_ERR_FORBIDDEN            = -3,  /* HTTP 403: non-admin or legacy api-key */
    TRIPI_HUB_ERR_NOT_FOUND            = -4,  /* HTTP 404: model/manifest not found */
    TRIPI_HUB_ERR_BLOB_NOT_FOUND       = -5,  /* HTTP 404: referenced blob not found */
    TRIPI_HUB_ERR_LEASED               = -6,  /* HTTP 409: active TriPiModelManager lease */
    TRIPI_HUB_ERR_CONFLICT             = -7,  /* HTTP 409: resource state conflict */
    TRIPI_HUB_ERR_TOO_LARGE            = -8,  /* HTTP 413: payload or manifest exceeds ceiling */
    TRIPI_HUB_ERR_DIGEST_MISMATCH      = -9,  /* HTTP 400: computed SHA-256 != expected digest */
    TRIPI_HUB_ERR_SIZE_MISMATCH        = -10, /* HTTP 400: byte count != declared/expected */
    TRIPI_HUB_ERR_ADAPTER_DISABLED     = -11, /* HTTP 400: adapter manifest rejected (S7 off) */
    TRIPI_HUB_ERR_ADAPTER_INVALID      = -12, /* HTTP 400: invalid adapter or excluded family */
    TRIPI_HUB_ERR_CATALOG_UPDATE       = -13, /* HTTP 500: catalog update failed (rolled back) */
    TRIPI_HUB_ERR_QUOTA_EXCEEDED       = -14, /* HTTP 507: blob quota exhausted */
    TRIPI_HUB_ERR_DISK_FULL            = -15, /* HTTP 507: ENOSPC or free-space floor */
    TRIPI_HUB_ERR_TIMEOUT              = -16, /* HTTP 408: upload/transfer deadline exceeded */
    TRIPI_HUB_ERR_DISABLED             = -17, /* HTTP 503: admin mutations disabled */
    TRIPI_HUB_ERR_REMOTE_DISABLED      = -18, /* HTTP 503: remote hub disabled (default OFF) */
    TRIPI_HUB_ERR_HOST_NOT_ALLOWED     = -19, /* HTTP 403: remote host outside allowlist */
    TRIPI_HUB_ERR_UNSAFE_URL           = -20, /* HTTP 400: non-HTTPS, SSRF IP, userinfo, etc. */
    TRIPI_HUB_ERR_UNPINNED_REF         = -21, /* HTTP 400: floating tag without pinned digest */
    TRIPI_HUB_ERR_TOO_MANY_REDIRECTS   = -22, /* HTTP 502: exceeded max_redirects cap */
    TRIPI_HUB_ERR_PUSH_FORBIDDEN       = -23, /* HTTP 403: push disabled or caller not permitted */
    TRIPI_HUB_ERR_TRANSFER_INTERRUPTED = -24, /* HTTP 502: interrupted transfer staged to resume */
    TRIPI_HUB_ERR_REMOTE_ERROR         = -25, /* HTTP 502: upstream registry / TLS error */
    TRIPI_HUB_ERR_CAPACITY             = -26, /* HTTP 507: max blobs/manifests table full */
    TRIPI_HUB_ERR_IO                   = -27, /* HTTP 500: filesystem I/O failure */
    TRIPI_HUB_ERR_OOM                  = -28, /* HTTP 500: allocation failure */
} TriPiHubError;

/* ============================================================================
 * Core Blob, Parameter, Modelfile & Manifest Data Structures
 * ============================================================================ */

/* Value-only descriptor of one committed content-addressed model blob. */
typedef struct TriPiHubBlobInfo {
    char     digest[TRIPI_HUB_DIGEST_BUF]; /* "sha256:<64-lowercase-hex>" */
    char     sha256_hex[TRIPI_SHA256_HEX]; /* 64 lowercase hex + NUL */
    char     path[TRIPI_HUB_MAX_PATH_LEN]; /* "<store_dir>/blobs/sha256-<hex>" */
    uint64_t size_bytes;
    uint32_t refcount;
    int64_t  created_epoch;
    bool     deduplicated;
} TriPiHubBlobInfo;

typedef struct TriPiHubManifestFile {
    char name[TRIPI_UPLOAD_MAX_FILENAME_LEN + 1u];
    char digest[TRIPI_HUB_DIGEST_BUF];
} TriPiHubManifestFile;

typedef struct TriPiHubManifestAdapter {
    char  id[TRIPI_LORA_REG_MAX_ID_LEN + 1u];
    char  digest[TRIPI_HUB_DIGEST_BUF];
    float scale; /* finite in (0, max_scale], default 1.0f */
} TriPiHubManifestAdapter;

typedef struct TriPiHubParameters {
    bool    has_temperature;
    float   temperature;
    bool    has_top_k;
    int32_t top_k;
    bool    has_top_p;
    float   top_p;
    bool    has_min_p;
    float   min_p;
    bool    has_repeat_penalty;
    float   repeat_penalty;
    bool    has_seed;
    int64_t seed;
    bool    has_num_ctx;
    int32_t num_ctx;
    bool    has_num_predict;
    int32_t num_predict;
    char    stops[TRIPI_HUB_MAX_STOPS][TRIPI_HUB_MAX_STOP_LEN];
    size_t  n_stops;
} TriPiHubParameters;

/* Parsed bounded Modelfile representation (free via tripi_ollama_hub_parsed_modelfile_free). */
typedef struct TriPiHubParsedModelfile {
    bool                    has_from;
    bool                    from_is_digest;
    char                    from_ref[TRIPI_HUB_MAX_MODEL_NAME_LEN + 1u];
    TriPiHubManifestAdapter adapters[TRIPI_HUB_MAX_MANIFEST_ADAPTERS];
    size_t                  n_adapters;
    TriPiHubParameters      params;
    char                   *tmpl;          /* owned heap string or NULL */
    char                   *system_prompt; /* owned heap string or NULL */
    char                   *license_text;  /* owned heap string or NULL */
    size_t                  message_count;
} TriPiHubParsedModelfile;

/* Owned committed model manifest (free via tripi_ollama_hub_manifest_free). */
typedef struct TriPiHubManifest {
    uint32_t                schema_version;
    char                    model[TRIPI_HUB_MAX_MODEL_NAME_LEN + 1u];
    char                    base_from[TRIPI_HUB_MAX_MODEL_NAME_LEN + 1u];
    char                    model_digest[TRIPI_HUB_DIGEST_BUF];
    char                    manifest_digest[TRIPI_HUB_DIGEST_BUF];
    TriPiHubManifestFile    files[TRIPI_HUB_MAX_MANIFEST_FILES];
    size_t                  n_files;
    TriPiHubManifestAdapter adapters[TRIPI_HUB_MAX_MANIFEST_ADAPTERS];
    size_t                  n_adapters;
    TriPiHubParameters      params;
    TriPiModelRole          role;
    TriPiDevicePolicy       device_policy;
    uint64_t                resident_bytes;
    int64_t                 ttl_seconds;
    int64_t                 created_epoch;
    uint64_t                catalog_version;
    char                   *tmpl;          /* owned heap string or NULL */
    char                   *system_prompt; /* owned heap string or NULL */
    char                   *license_text;  /* owned heap string or NULL */
} TriPiHubManifest;

/* ============================================================================
 * Injectable Remote Hub Transport & Catalog Integration Interfaces
 * ============================================================================ */

typedef enum {
    TRIPI_HUB_HTTP_HEAD = 0,
    TRIPI_HUB_HTTP_GET  = 1,
    TRIPI_HUB_HTTP_POST = 2,
    TRIPI_HUB_HTTP_PUT  = 3,
} TriPiHubHttpMethod;

/* Streaming response-body callback invoked by transport as bytes arrive (O(1) RSS).
 * Return 0 to continue, non-zero to abort immediately. */
typedef int (*TriPiHubWriteCb)(const uint8_t *data, size_t len, void *cb_ctx);

/* Streaming request-body reader invoked by transport during /api/push uploads.
 * Writes up to `cap` bytes into `buf` and sets `*out_n` (0 == EOF). Return 0 on OK. */
typedef int (*TriPiHubReadCb)(uint8_t *buf, size_t cap, size_t *out_n, void *cb_ctx);

/* Upload-body rewind callback invoked before replaying a PUT/POST body across HTTP
 * 307/308 redirects. Returns 0 on success, non-zero on failure. */
typedef int (*TriPiHubRewindCb)(void *cb_ctx);

typedef struct TriPiHubTransportReq {
    TriPiHubHttpMethod method;
    const char        *url;               /* Validated https://... URL */
    const char        *host;              /* Normalized allowlisted hostname */
    uint16_t           port;
    bool               verify_tls;        /* Always true under verified transport policy */
    const char        *auth_bearer_opt;   /* Stripped (NULL) on cross-origin redirects! */
    const char        *content_type_opt;
    const char        *digest_header_opt; /* Optional "sha256:<hex>" */
    uint64_t           range_start;       /* Valid when has_range == true */
    bool               has_range;
    uint64_t           content_length;
    uint32_t           timeout_ms;
    TriPiHubWriteCb    on_body_chunk;
    void              *on_body_ctx;
    TriPiHubReadCb     on_upload_chunk;
    void              *on_upload_ctx;
} TriPiHubTransportReq;

typedef struct TriPiHubTransportResp {
    int      http_status;
    char     location[TRIPI_HUB_MAX_URL_LEN]; /* Raw Location header for 3xx */
    char     content_digest[128];
    char     etag[128];
    char     resolved_ip[64];                 /* Optional peer IP for post-DNS SSRF check */
    uint64_t content_length;
    bool     has_content_length;
    uint64_t range_start;
    uint64_t total_size;
    bool     has_content_range;
    bool     interrupted;                     /* True if dropped mid-stream (staged for resume) */
    char     error_msg[256];
} TriPiHubTransportResp;

/* Single-hop transport hook: MUST NOT auto-follow redirects so the hub validates
 * scheme, allowlist, SSRF, redirect cap, and credential stripping on every hop. */
typedef struct TriPiHubTransportOps {
    int (*execute)(const TriPiHubTransportReq *req,
                   TriPiHubTransportResp *resp,
                   void *user);
    void *user;
} TriPiHubTransportOps;

/* Optional verified TLS client hooks for the built-in HTTP/1.1+TLS network client
 * (leave zero-initialized in production to use hardened tripi_tls.c automatically).
 * `sni_host` is ALWAYS the original URL authority hostname (NEVER the pinned IP). */
typedef struct TriPiHubTlsOps {
    int     (*connect_verified)(int fd, const char *sni_host, const char *ca_path,
                                bool verify_peer, uint32_t timeout_ms,
                                void **out_tls_conn,
                                char *err_buf, size_t err_cap, void *ctx);
    ssize_t (*read)(void *tls_conn, void *buf, size_t len, uint32_t timeout_ms);
    int     (*write_all)(void *tls_conn, const void *buf, size_t len, uint32_t timeout_ms);
    void    (*close)(void *tls_conn);
    void    *ctx;
} TriPiHubTlsOps;

/* Optional low-level network hooks for offline testing of the built-in HTTP/1.1+TLS client
 * (zero-initialized in production -> real POSIX getaddrinfo + pinned-IP TCP + tripi_tls.c). */
typedef struct TriPiHubNetHooks {
    int (*resolve_fn)(const char *host, uint16_t port,
                      char out_ips[][64], int out_families[],
                      size_t max_ips, size_t *out_count, void *ctx);
    int (*connect_pinned_fn)(int family, const char *pinned_ip, uint16_t port,
                             uint32_t timeout_ms,
                             char *err_buf, size_t err_cap, void *ctx);
    TriPiHubTlsOps tls_ops;
    void          *ctx;
} TriPiHubNetHooks;

/* Populate out_ops with the built-in hardened tripi_tls client adapter (SNI + SSL_set1_host +
 * fail-closed peer verification). Returns 0 if tripi_tls is linked, -1 otherwise. */
int tripi_ollama_hub_default_tls_ops(TriPiHubTlsOps *out_ops);

/* Versioned TriPiModelCatalog integration hooks (invoked outside hub->mu, serialized
 * under hub->mutation_mu). Returning non-zero from apply_catalog triggers complete
 * atomic rollback of manifest files, refcounts, S7 registrations, and catalog version. */
typedef struct TriPiHubCatalogOps {
    int  (*apply_catalog)(uint64_t catalog_version,
                          const TriPiModelCatalog *catalog,
                          char *err_buf, size_t err_cap,
                          void *user);
    bool (*check_leased)(const char *canonical_model,
                         const char *bare_model_opt,
                         void *user);
    void *user;
} TriPiHubCatalogOps;

/* Explicit publish authorization hook for /api/push (return 0 to allow, non-zero to deny 403). */
typedef int (*TriPiHubPublishAuthFn)(const TriPiAuthPrincipal *principal,
                                     const char *model_name,
                                     const char *target_host,
                                     char *err_buf, size_t err_cap,
                                     void *user);

/* Remote model hub configuration (strictly OFF by default -> fail-closed HTTP 503). */
typedef struct TriPiHubRemoteConfig {
    bool                  enabled;               /* default false (fail-closed 503) */
    bool                  allow_push;            /* default false (fail-closed 403) */
    bool                  require_https;         /* default true */
    bool                  require_tls_verify;    /* default true */
    bool                  require_pinned_digest; /* default true (rejects floating unpinned tags) */
    bool                  enable_resume;         /* default true */
    uint32_t              max_redirects;         /* default 5, hard-capped at 10 */
    uint32_t              timeout_ms;            /* default 60000 */
    char                  default_registry[TRIPI_HUB_MAX_HOST_LEN + 1u];
    char                  allowed_hosts[TRIPI_HUB_MAX_ALLOWED_HOSTS][TRIPI_HUB_MAX_HOST_LEN + 1u];
    size_t                n_allowed_hosts;
    char                  push_allowed_hosts[TRIPI_HUB_MAX_ALLOWED_HOSTS][TRIPI_HUB_MAX_HOST_LEN + 1u];
    size_t                n_push_allowed_hosts;
    char                  push_allowed_tenants[TRIPI_HUB_MAX_PUSH_TENANTS][TRIPI_AUTH_TENANT_MAX_LEN + 1u];
    size_t                n_push_allowed_tenants;
    char                  auth_bearer[256];      /* optional hub bearer token (never logged) */
    TriPiHubPublishAuthFn publish_authorize_fn;
    void                 *publish_authorize_user;
    TriPiHubTransportOps  transport;
    char                  ca_bundle_path[TRIPI_HUB_MAX_PATH_LEN]; /* Optional custom PEM CA bundle */
    TriPiHubNetHooks      net_hooks;                              /* Zero-init in prod -> real POSIX + tripi_tls */
} TriPiHubRemoteConfig;

/* Hub store configuration. Always initialize via tripi_ollama_hub_config_default(). */
typedef struct TriPiOllamaHubConfig {
    const char            *store_dir;                /* required storage directory */
    const TriPiAuth       *auth;                     /* optional H2 auth for HTTP routes */
    TriPiModelManager     *model_mgr;                /* optional live manager for lease checks */
    TriPiLoraRegistry     *lora_registry;            /* optional S7 LoRA registry */
    bool                   enable_adapter_manifests; /* default false (strictly gated on S7) */
    bool                   has_adapter_target;       /* when true, enforce family check before create */
    TriPiLoraBackendTarget adapter_target;
    bool                   admin_enabled;            /* default false (fail-closed 503) */
    bool                   sync_on_commit;           /* default true (fsync file + dir) */
    uint64_t               blob_max_bytes;           /* default 64 GiB */
    uint64_t               blob_quota_bytes;         /* default 128 GiB */
    uint64_t               min_free_disk_bytes;      /* default 0 */
    uint64_t               catalog_ram_budget_bytes; /* default 16 GiB */
    uint32_t               max_blobs;                /* default 1024 */
    uint32_t               max_manifests;            /* default 32 */
    TriPiUploadTestHooks   upload_hooks;             /* forwarded to H7 TriPiUploadStore */
    TriPiHubCatalogOps     catalog_ops;
    TriPiHubRemoteConfig   remote;
} TriPiOllamaHubConfig;

/* ============================================================================
 * Operation Request/Result & Statistics Structs
 * ============================================================================ */

typedef struct TriPiHubRecoveryStats {
    uint64_t orphan_upload_parts_swept;
    uint64_t orphan_stage_files_swept;
    uint64_t orphan_resume_files_swept;
    uint64_t blobs_recovered;
    uint64_t manifests_recovered;
    uint64_t manifests_invalid_skipped;
    uint64_t refcounts_rebuilt;
} TriPiHubRecoveryStats;

typedef struct TriPiHubCreateResult {
    char     model[TRIPI_HUB_MAX_MODEL_NAME_LEN + 1u];
    char     model_digest[TRIPI_HUB_DIGEST_BUF];
    char     manifest_digest[TRIPI_HUB_DIGEST_BUF];
    uint64_t catalog_version;
    uint32_t blobs_referenced;
    uint32_t adapters_registered;
    bool     replaced_existing;
} TriPiHubCreateResult;

typedef struct TriPiHubCopyResult {
    char     source[TRIPI_HUB_MAX_MODEL_NAME_LEN + 1u];
    char     destination[TRIPI_HUB_MAX_MODEL_NAME_LEN + 1u];
    char     manifest_digest[TRIPI_HUB_DIGEST_BUF];
    uint64_t catalog_version;
    uint32_t shared_blobs_incremented;
} TriPiHubCopyResult;

typedef struct TriPiHubDeleteResult {
    char     model[TRIPI_HUB_MAX_MODEL_NAME_LEN + 1u];
    uint64_t catalog_version;
    uint32_t blobs_reclaimed;
    uint32_t blobs_preserved;
    uint64_t bytes_reclaimed;
} TriPiHubDeleteResult;

typedef struct TriPiHubPullRequest {
    const char *model;               /* Local target name or registry/repo[:tag][@sha256:...] */
    const char *registry_host;       /* Optional explicit registry host (must be allowlisted) */
    const char *pinned_digest;       /* Required under default policy: "sha256:<64-hex>" */
    const char *manifest_url_opt;    /* Optional explicit https:// manifest URL (allowlisted) */
} TriPiHubPullRequest;

typedef struct TriPiHubPullResult {
    char     model[TRIPI_HUB_MAX_MODEL_NAME_LEN + 1u];
    char     manifest_digest[TRIPI_HUB_DIGEST_BUF];
    char     model_digest[TRIPI_HUB_DIGEST_BUF];
    uint64_t catalog_version;
    uint32_t blobs_downloaded;
    uint32_t blobs_reused;
    uint32_t blobs_resumed;
    uint32_t redirects_followed;
    uint64_t bytes_transferred;
} TriPiHubPullResult;

typedef struct TriPiHubPushRequest {
    const char *model;               /* Local committed model name to push */
    const char *registry_host;       /* Target registry host (must be allowlisted) */
    const char *remote_repo_opt;     /* Optional remote repo/tag name (defaults to local model) */
    const char *base_url_opt;        /* Optional explicit https:// base URL (allowlisted) */
} TriPiHubPushRequest;

typedef struct TriPiHubPushResult {
    char     model[TRIPI_HUB_MAX_MODEL_NAME_LEN + 1u];
    char     manifest_digest[TRIPI_HUB_DIGEST_BUF];
    uint32_t blobs_pushed;
    uint32_t blobs_skipped;
    uint32_t redirects_followed;
    uint64_t bytes_pushed;
} TriPiHubPushResult;

typedef struct TriPiOllamaHubStats {
    uint64_t catalog_version;
    uint32_t committed_blobs;
    uint32_t committed_manifests;
    uint64_t committed_blob_bytes;
    uint64_t total_blobs_uploaded;
    uint64_t total_blobs_reclaimed;
    uint64_t total_creates;
    uint64_t total_copies;
    uint64_t total_deletes;
    uint64_t total_rollbacks;
    uint64_t total_lease_rejects;
    uint64_t total_pulls;
    uint64_t total_pushes;
    TriPiUploadStoreStats upload_stats;
} TriPiOllamaHubStats;

typedef struct TriPiOllamaHub         TriPiOllamaHub;
typedef struct TriPiOllamaBlobSession TriPiOllamaBlobSession;

/* ============================================================================
 * Pure Validators, Parsers & Helpers (Zero Network / Zero Socket I/O)
 * ============================================================================ */

void        tripi_ollama_hub_config_default(TriPiOllamaHubConfig *cfg, const char *store_dir);
int         tripi_ollama_hub_error_http_status(TriPiHubError err);
const char *tripi_ollama_hub_error_str(TriPiHubError err);

/* Strict lowercase digest validator: accepts ONLY exact "sha256:<64-lowercase-hex>".
 * Rejects uppercase hex, missing prefix, path traversal, NULs, or extra characters. */
TriPiHubError tripi_ollama_hub_validate_digest(const char *s, size_t len,
                                               uint8_t out_bytes[TRIPI_SHA256_BYTES],
                                               char out_hex[TRIPI_SHA256_HEX]);

/* Strict HTTP path validator for /api/blobs/{digest}. */
TriPiHubError tripi_ollama_hub_validate_blob_path(const char *http_path,
                                                  char out_digest[TRIPI_HUB_DIGEST_BUF],
                                                  char out_hex[TRIPI_SHA256_HEX],
                                                  char *err_buf, size_t err_cap);

/* Validate and canonicalize an Ollama model name (bare "foo" -> "foo:latest").
 * Rejects traversal, NULs, whitespace, leading/trailing '/', empty tags, and '+'. */
TriPiHubError tripi_ollama_hub_validate_model_name(const char *name, size_t len,
                                                   char *out_canonical, size_t out_cap,
                                                   char *err_buf, size_t err_cap);

/* Bounded strict Modelfile parser (fuzz-safe, zero disk I/O). */
TriPiHubError tripi_ollama_hub_parse_modelfile(const char *src, size_t len,
                                               TriPiHubParsedModelfile *out,
                                               char *err_buf, size_t err_cap);
void          tripi_ollama_hub_parsed_modelfile_free(TriPiHubParsedModelfile *mf);

/* Strict persisted/remote manifest JSON parser (fuzz-safe, built on tripi_strict_cfg). */
TriPiHubError tripi_ollama_hub_parse_manifest_json(const char *src, size_t len,
                                                   TriPiHubManifest *out,
                                                   char *err_buf, size_t err_cap);
void          tripi_ollama_hub_manifest_free(TriPiHubManifest *m);

/* Remote URL & SSRF validator (enforces HTTPS, allowlist, rejects loopback/private IPs,
 * userinfo, control chars, IPv6/IPv4-mapped private addresses, and localhost domains). */
TriPiHubError tripi_ollama_hub_validate_remote_url(const TriPiHubRemoteConfig *rcfg,
                                                   const char *url,
                                                   char *out_host, size_t host_cap,
                                                   uint16_t *out_port,
                                                   char *err_buf, size_t err_cap);

/* Returns true iff `ip_str` is a private, loopback, link-local, CGNAT, multicast,
 * unspecified, malformed-numeric, or IPv4-mapped private IPv4/IPv6 address. */
bool tripi_ollama_hub_is_ssrf_ip(const char *ip_str);

/* ============================================================================
 * Hub Lifecycle, Crash Recovery & Catalog Snapshot API
 * ============================================================================ */

TriPiOllamaHub *tripi_ollama_hub_create(const TriPiOllamaHubConfig *cfg,
                                        TriPiHubRecoveryStats *out_recovery,
                                        TriPiHubError *out_err,
                                        char *err_buf, size_t err_cap);
void            tripi_ollama_hub_destroy(TriPiOllamaHub *hub);

/* Crash-safe recovery: sweeps orphan staging files and rebuilds all blob refcounts
 * purely from committed valid manifests under `<store_dir>/manifests/`. */
TriPiHubError   tripi_ollama_hub_recover(TriPiOllamaHub *hub,
                                         TriPiHubRecoveryStats *out_stats,
                                         char *err_buf, size_t err_cap);

void            tripi_ollama_hub_get_stats(TriPiOllamaHub *hub, TriPiOllamaHubStats *out);
uint64_t        tripi_ollama_hub_catalog_version(TriPiOllamaHub *hub);

/* Synthesize an owned validated TriPiModelCatalog reflecting all committed manifests. */
TriPiHubError   tripi_ollama_hub_build_catalog(TriPiOllamaHub *hub,
                                               TriPiModelCatalog *out_cat,
                                               char *err_buf, size_t err_cap);

/* Lookup a committed manifest by name (value-owning copy; caller frees via manifest_free). */
TriPiHubError   tripi_ollama_hub_get_manifest(TriPiOllamaHub *hub,
                                              const char *model,
                                              TriPiHubManifest *out_manifest);

/* ============================================================================
 * Admin-Only Content-Addressed Model Blob API (Backed by H7 TriPiUploadSession)
 * ============================================================================ */

TriPiHubError tripi_ollama_hub_blob_head(TriPiOllamaHub *hub,
                                         const TriPiAuthPrincipal *principal,
                                         const char *digest,
                                         TriPiHubBlobInfo *out_info,
                                         char *err_buf, size_t err_cap);

TriPiHubError tripi_ollama_hub_blob_begin(TriPiOllamaHub *hub,
                                          const TriPiAuthPrincipal *principal,
                                          const char *digest,
                                          TriPiUploadFraming framing,
                                          uint64_t declared_size,
                                          bool has_expected_size,
                                          uint32_t deadline_ms,
                                          TriPiOllamaBlobSession **out_sess,
                                          char *err_buf, size_t err_cap);

TriPiHubError tripi_ollama_hub_blob_write(TriPiOllamaBlobSession *sess,
                                          const void *data, size_t len,
                                          char *err_buf, size_t err_cap);

TriPiUploadChunkResult tripi_ollama_hub_blob_feed_chunked(TriPiOllamaBlobSession *sess,
                                                          const uint8_t *wire, size_t len,
                                                          size_t *out_consumed,
                                                          TriPiHubError *out_err,
                                                          char *err_buf, size_t err_cap);

TriPiHubError tripi_ollama_hub_blob_commit(TriPiOllamaBlobSession *sess,
                                           TriPiHubBlobInfo *out_info,
                                           char *err_buf, size_t err_cap);

void          tripi_ollama_hub_blob_abort(TriPiOllamaBlobSession *sess);
void          tripi_ollama_hub_blob_session_destroy(TriPiOllamaBlobSession *sess);
uint64_t      tripi_ollama_hub_blob_session_received(const TriPiOllamaBlobSession *sess);

/* ============================================================================
 * Local Model Management API (/api/create, /api/copy, /api/delete)
 * ============================================================================ */

TriPiHubError tripi_ollama_hub_create_model_json(TriPiOllamaHub *hub,
                                                 const TriPiAuthPrincipal *principal,
                                                 const char *json_body, size_t body_len,
                                                 TriPiHubCreateResult *out_res,
                                                 char *err_buf, size_t err_cap);

TriPiHubError tripi_ollama_hub_copy_model(TriPiOllamaHub *hub,
                                          const TriPiAuthPrincipal *principal,
                                          const char *source,
                                          const char *destination,
                                          TriPiHubCopyResult *out_res,
                                          char *err_buf, size_t err_cap);

TriPiHubError tripi_ollama_hub_delete_model(TriPiOllamaHub *hub,
                                            const TriPiAuthPrincipal *principal,
                                            const char *model,
                                            TriPiHubDeleteResult *out_res,
                                            char *err_buf, size_t err_cap);

/* ============================================================================
 * Optional Authenticated Remote Hub API (/api/pull, /api/push — OFF by default)
 * ============================================================================ */

TriPiHubError tripi_ollama_hub_pull(TriPiOllamaHub *hub,
                                    const TriPiAuthPrincipal *principal,
                                    const TriPiHubPullRequest *req,
                                    TriPiHubPullResult *out_res,
                                    char *err_buf, size_t err_cap);

TriPiHubError tripi_ollama_hub_push(TriPiOllamaHub *hub,
                                    const TriPiAuthPrincipal *principal,
                                    const TriPiHubPushRequest *req,
                                    TriPiHubPushResult *out_res,
                                    char *err_buf, size_t err_cap);

/* ============================================================================
 * TriPiHttpRouter Registration (All 7 Admin-Only Ollama Hub Routes)
 * ============================================================================ */

/* Registers:
 *   HEAD   /api/blobs/  (prefix; exact /api/blobs/sha256:<64-lowercase-hex>)
 *   POST   /api/blobs/  (prefix; exact /api/blobs/sha256:<64-lowercase-hex>)
 *   POST   /api/create
 *   POST   /api/copy
 *   DELETE /api/delete
 *   POST   /api/pull
 *   POST   /api/push
 * All tagged TRIPI_HTTP_ROUTE_ADMIN | TRIPI_HTTP_ROUTE_CONTROL. */
int tripi_ollama_hub_register_routes(TriPiHttpRouter *router, TriPiOllamaHub *hub);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_OLLAMA_HUB_H */
