/*
 * tripi_auth.h - Scoped Principal Authentication, Access Policy, CORS Preflight,
 *                Shared Per-Tenant Quotas, and Recall Isolation Guard (H2).
 *
 * Server-only module (zero libtripi_engine.map changes). Built on:
 *   - csrc/tripi_strict_cfg.{h,c} (A5 fail-closed JSON config validation)
 *   - csrc/tripi_hash.{h,c}       (SHA-256 already exported by libtripi_engine)
 *   - csrc/tripi_server_http.h    (H1 pre-body TriPiHttpAuthzFn integration types)
 *
 * Security & Concurrency Invariants:
 *   - Supports mutually exclusive --auth-config <path> (scoped mode), legacy
 *     --api-key <key>, and legacy no-auth mode.
 *   - Rejects plaintext credential fields, malformed/low-entropy/duplicate
 *     key_sha256 digests, inconsistent limits across keys of one tenant,
 *     unknown/duplicate/NUL/trailing fields, and >64 keys.
 *   - Constant-time SHA-256 digest matching across ALL 64 fixed key slots
 *     (no early return leaking valid key index or timing).
 *   - Never stores, logs, or forwards raw credentials to generation/scheduler.
 *   - Enforces explicit admin scope for /v1/admin/... and model mutation with NO
 *     implicit elevation from legacy --api-key (401/403/503 matrix).
 *   - Thread-safe per-tenant shared quotas (RPM, concurrency, TPM) on a
 *     monotonic 60-second window with atomic acquire, once-only token
 *     reconciliation, and exact-once lease release (no release-before-acquire
 *     or double-release).
 *   - Denies shared recall, tool archives, and auto-injection (403) in scoped
 *     mode until R2 tenant isolation lands.
 */
#ifndef TRIPI_AUTH_H
#define TRIPI_AUTH_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_hash.h"
#include "tripi_server_http.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Capacity & Validation Limits
 * ============================================================================ */
#define TRIPI_AUTH_MAX_KEYS             64u
#define TRIPI_AUTH_MAX_TENANTS          64u
#define TRIPI_AUTH_MAX_CONFIG_BYTES     (1024u * 1024u) /* 1 MiB */
#define TRIPI_AUTH_TENANT_MAX_LEN       63u             /* fits char[64] in scheduler/mkkv/http */
#define TRIPI_AUTH_CONV_MAX_LEN         127u            /* matches TRIPI_RECALL_CONV_MAX_LEN */
#define TRIPI_AUTH_KEY_ID_MAX_LEN       63u
#define TRIPI_AUTH_TOKEN_MAX_LEN        255u
#define TRIPI_AUTH_SHA256_HEX_LEN       64u
#define TRIPI_AUTH_FINGERPRINT_HEX_LEN  16u

/* Bounded positive per-tenant quota limits */
#define TRIPI_AUTH_RPM_MIN              1ULL
#define TRIPI_AUTH_RPM_MAX              1000000ULL
#define TRIPI_AUTH_CONCURRENT_MIN       1ULL
#define TRIPI_AUTH_CONCURRENT_MAX       4096ULL
#define TRIPI_AUTH_TPM_MIN              1ULL
#define TRIPI_AUTH_TPM_MAX              1000000000ULL
#define TRIPI_AUTH_WINDOW_SECONDS       60.0

/* Configurable CORS policy bounds */
#define TRIPI_AUTH_CORS_MAX_ORIGINS     32u
#define TRIPI_AUTH_CORS_MAX_METHODS     16u
#define TRIPI_AUTH_CORS_MAX_HEADERS     32u
#define TRIPI_AUTH_CORS_ITEM_MAX_LEN    255u
#define TRIPI_AUTH_CORS_MAX_AGE_DEFAULT 600u
#define TRIPI_AUTH_CORS_MAX_AGE_MAX     86400u

/* ============================================================================
 * Modes, Scopes, Route Classes & Status Enums
 * ============================================================================ */
typedef enum {
    TRIPI_AUTH_MODE_NONE       = 0, /* Legacy no-auth mode */
    TRIPI_AUTH_MODE_LEGACY_KEY = 1, /* Legacy single --api-key mode */
    TRIPI_AUTH_MODE_SCOPED     = 2, /* Scoped --auth-config mode */
} TriPiAuthMode;

typedef uint32_t TriPiAuthScopes;
enum {
    TRIPI_AUTH_SCOPE_NONE      = 0u,
    TRIPI_AUTH_SCOPE_INFERENCE = 1u << 0, /* "inference" */
    TRIPI_AUTH_SCOPE_METRICS   = 1u << 1, /* "metrics"   */
    TRIPI_AUTH_SCOPE_ADMIN     = 1u << 2, /* "admin"     */
};

typedef enum {
    TRIPI_AUTH_ROUTE_PUBLIC    = 0, /* GET/HEAD /health, /ready, OPTIONS preflight */
    TRIPI_AUTH_ROUTE_INFERENCE = 1, /* OpenAI/Ollama inference, models, MKKV, unknown routes */
    TRIPI_AUTH_ROUTE_METRICS   = 2, /* /metrics, /metrics/prometheus */
    TRIPI_AUTH_ROUTE_ADMIN     = 3, /* /v1/admin/..., model mutation (/api/create,delete,copy,pull,push,blobs) */
    TRIPI_AUTH_ROUTE_RECALL    = 4, /* /v1/recall/... (R2 partitioned tenant/conv in scoped mode; reindex=admin) */
} TriPiAuthRouteClass;

/* R2 Recall operation & resolved partition policy (zero tripi_recall_plan.c link dep). */
typedef enum {
    TRIPI_AUTH_RECALL_OP_QUERY    = 0, /* /v1/recall/query or chat auto/explicit recall */
    TRIPI_AUTH_RECALL_OP_INGEST   = 1, /* /v1/recall/ingest */
    TRIPI_AUTH_RECALL_OP_COMPRESS = 2, /* /v1/recall/compress */
    TRIPI_AUTH_RECALL_OP_RANGE    = 3, /* /v1/recall/range */
    TRIPI_AUTH_RECALL_OP_REINDEX  = 4, /* /v1/recall/reindex (trusted repo only; admin in scoped mode) */
    TRIPI_AUTH_RECALL_OP_DELETE   = 5, /* DELETE /v1/memory/session or scoped recall deletion */
} TriPiAuthRecallOp;

typedef enum {
    TRIPI_AUTH_RECALL_PART_REPO         = 0, /* Global trusted repository partition */
    TRIPI_AUTH_RECALL_PART_TENANT       = 1, /* Strictly isolated per-tenant partition */
    TRIPI_AUTH_RECALL_PART_CONVERSATION = 2, /* Strictly isolated tenant+conversation partition */
} TriPiAuthRecallPartition;

typedef struct {
    TriPiAuthRecallPartition partition;
    char                     tenant_id[TRIPI_AUTH_TENANT_MAX_LEN + 1u];
    char                     conv_id[TRIPI_AUTH_CONV_MAX_LEN + 1u];
    bool                     allow_repo_read; /* true only on read/query when permitted; ALWAYS false on writes */
    bool                     is_private;      /* true iff partition != TRIPI_AUTH_RECALL_PART_REPO */
} TriPiAuthRecallScopePolicy;

typedef enum {
    TRIPI_AUTH_CRED_NONE            = 0, /* No Authorization or X-API-Key header present */
    TRIPI_AUTH_CRED_OK              = 1, /* Valid canonical credential extracted */
    TRIPI_AUTH_CRED_ERR_EMPTY       = 2, /* Empty credential header or empty Bearer token */
    TRIPI_AUTH_CRED_ERR_MALFORMED   = 3, /* Non-Bearer scheme, bad chars, whitespace, NUL */
    TRIPI_AUTH_CRED_ERR_OVERSIZED   = 4, /* Token exceeds TRIPI_AUTH_TOKEN_MAX_LEN */
    TRIPI_AUTH_CRED_ERR_DUPLICATE   = 5, /* Duplicate Authorization or duplicate X-API-Key */
    TRIPI_AUTH_CRED_ERR_CONFLICTING = 6, /* Both Authorization and X-API-Key present with different tokens */
} TriPiAuthCredStatus;

typedef enum {
    TRIPI_AUTH_QUOTA_OK              = 0,
    TRIPI_AUTH_QUOTA_DENY_CONCURRENT = 1, /* 429 + Retry-After: 1 */
    TRIPI_AUTH_QUOTA_DENY_RPM        = 2, /* 429 + Retry-After: window remaining */
    TRIPI_AUTH_QUOTA_DENY_TPM        = 3, /* 429 + Retry-After: window remaining */
    TRIPI_AUTH_QUOTA_ERR_INVALID     = 4, /* Invalid arguments or lease already active */
} TriPiAuthQuotaStatus;

typedef enum {
    TRIPI_AUTH_LEASE_OK                 = 0,
    TRIPI_AUTH_LEASE_ERR_NOT_ACQUIRED   = -1,
    TRIPI_AUTH_LEASE_ERR_ALREADY_RELEASED   = -2,
    TRIPI_AUTH_LEASE_ERR_ALREADY_RECONCILED = -3,
    TRIPI_AUTH_LEASE_ERR_INVALID        = -4,
} TriPiAuthLeaseStatus;

/* ============================================================================
 * Public Structs
 * ============================================================================ */

/* Opaque-backed handle (small, embeddable, safe to zero-initialize). */
struct TriPiAuthImpl;
typedef struct {
    struct TriPiAuthImpl *impl;
} TriPiAuth;

/* Optional monotonic clock hook for deterministic testing (default: CLOCK_MONOTONIC). */
typedef double (*TriPiAuthClockFn)(void *ctx);

/* Resolved authenticated (or legacy) principal. NEVER contains raw credentials. */
typedef struct {
    TriPiAuthMode   mode;
    bool            authenticated;
    uint32_t        key_index;    /* 0..63 in scoped mode; UINT32_MAX otherwise */
    uint32_t        tenant_index; /* 0..63 in scoped mode; UINT32_MAX otherwise */
    TriPiAuthScopes scopes;
    char            tenant_id[TRIPI_AUTH_TENANT_MAX_LEN + 1u];
    char            key_id[TRIPI_AUTH_KEY_ID_MAX_LEN + 1u];
    char            fingerprint[TRIPI_AUTH_FINGERPRINT_HEX_LEN + 1u];
} TriPiAuthPrincipal;

/* Raw header pair for standalone/fuzz header extraction. */
typedef struct {
    const char *name;
    size_t      name_len;
    const char *value;
    size_t      value_len;
} TriPiAuthRawHeader;

/* Extracted & normalized credentials + tenant/CORS headers (holds digest, never raw secret). */
typedef struct {
    TriPiAuthCredStatus cred_status;
    bool                header_syntax_error; /* structural/framing error (NUL, bad name, bare CR/LF) */
    uint8_t             token_digest[TRIPI_SHA256_BYTES]; /* SHA-256(token) when cred_status == OK */
    char                bearer_sha256_hex[TRIPI_SHA256_HEX]; /* SHA-256("Bearer " + token) for legacy tenant parity */
    bool                has_tenant_hdr;
    bool                tenant_hdr_empty;
    bool                tenant_hdr_invalid;
    bool                tenant_hdr_conflicting;
    char                tenant_hdr[TRIPI_AUTH_TENANT_MAX_LEN + 1u];
    bool                has_origin;
    bool                origin_invalid;
    char                origin[TRIPI_AUTH_CORS_ITEM_MAX_LEN + 1u];
    bool                has_cors_req_method;
    bool                cors_req_method_invalid;
    char                cors_req_method[32];
    bool                has_cors_req_headers;
    bool                cors_req_headers_invalid;
    char                cors_req_headers[256];
} TriPiAuthExtractedHeaders;

/* Configurable CORS policy specification. */
typedef struct {
    const char *const *allowed_origins;
    size_t             n_allowed_origins;
    const char *const *allowed_methods;
    size_t             n_allowed_methods;
    const char *const *allowed_headers;
    size_t             n_allowed_headers;
    bool               allow_credentials;
    uint32_t           max_age_seconds;
} TriPiAuthCorsConfig;

/* Result of evaluating an OPTIONS CORS preflight request. */
typedef struct {
    bool     allowed;
    int      http_status; /* 204 when allowed; 400, 403, or 405 when denied */
    bool     vary_origin;
    bool     allow_credentials;
    uint32_t max_age_seconds;
    char     allow_origin[TRIPI_AUTH_CORS_ITEM_MAX_LEN + 1u];
    char     allow_methods[256];
    char     allow_headers[512];
    char     error_msg[160];
} TriPiAuthCorsDecision;

/* Shared per-tenant quota limits. */
typedef struct {
    uint64_t rpm;
    uint64_t max_concurrent;
    uint64_t tpm;
} TriPiAuthTenantLimits;

/* Thread-safe snapshot of a tenant's shared quota state. */
typedef struct {
    char                  tenant_id[TRIPI_AUTH_TENANT_MAX_LEN + 1u];
    TriPiAuthTenantLimits limits;
    uint64_t              in_flight;
    uint64_t              requests_in_window;
    uint64_t              tokens_in_window;
    uint64_t              window_epoch;
    double                window_start_sec;
    uint64_t              total_acquires;
    uint64_t              total_releases;
    uint64_t              total_reconciles;
    uint64_t              total_tokens_reconciled;
    uint64_t              denied_concurrent;
    uint64_t              denied_rpm;
    uint64_t              denied_tpm;
} TriPiAuthQuotaSnapshot;

/* Outcome of tripi_auth_quota_acquire(). */
typedef struct {
    TriPiAuthQuotaStatus status;
    bool                 allowed;
    int                  http_status;   /* 200 on allow, 429 on saturation, 400 on invalid */
    int                  retry_after_s; /* >= 1 on 429, 0 otherwise */
    char                 message[128];
} TriPiAuthQuotaResult;

/* Owned per-request quota lease handle.
 * Zero-initialize or call tripi_auth_quota_lease_init() before acquire().
 * Enforces exact-once release, zero release-before-acquire, and once-only reconcile. */
typedef struct {
    TriPiAuth *auth;
    uint32_t   tenant_index;
    uint32_t   state;              /* atomic bitfield managed internally via __atomic_* */
    uint64_t   lease_id;
    uint64_t   window_epoch;
    uint64_t   reserved_tokens;
    uint64_t   reconciled_tokens;
} TriPiAuthQuotaLease;

/* ============================================================================
 * Lifecycle & Strict Configuration Loading
 * ============================================================================ */

/* Legacy no-auth mode (inference & metrics allowed; admin disabled -> 503). */
int  tripi_auth_init_none(TriPiAuth *auth, char *err_buf, size_t err_cap);

/* Legacy single --api-key mode (inference & metrics require key; admin denied -> 403). */
int  tripi_auth_init_legacy_key(TriPiAuth *auth, const char *api_key,
                                char *err_buf, size_t err_cap);

/* Scoped mode from strict JSON buffer (A5 tripi_strict_cfg validation). */
int  tripi_auth_init_from_json(TriPiAuth *auth, const char *json, size_t len,
                               char *err_buf, size_t err_cap);

/* Scoped mode from bounded regular JSON config file (--auth-config <path>). */
int  tripi_auth_init_from_file(TriPiAuth *auth, const char *path,
                               char *err_buf, size_t err_cap);

/* Unified CLI initializer enforcing mutual exclusion between --auth-config and --api-key.
 * Pass NULL for omitted flags; passing both non-NULL fails with clear diagnostic. */
int  tripi_auth_init_from_cli(TriPiAuth *auth, const char *auth_config_path,
                              const char *api_key, char *err_buf, size_t err_cap);

/* Resolve CLI vs environment precedence (CLI > TRIPI_AUTH_CONFIG / TRIPI_AUTH_API_KEY > none),
 * enforcing mutual exclusion at the effective resolved level. */
int  tripi_auth_init_from_cli_or_env(TriPiAuth *auth, const char *cli_auth_config,
                                     const char *cli_api_key, char *err_buf, size_t err_cap);

/* Destroy TriPiAuth, securely wiping key digests and freeing all resources. Safe on zeroed handle. */
void tripi_auth_destroy(TriPiAuth *auth);

/* Optional configuration-time setters (call before serving threads start). */
void tripi_auth_set_clock(TriPiAuth *auth, TriPiAuthClockFn fn, void *ctx);
int  tripi_auth_set_cors(TriPiAuth *auth, const TriPiAuthCorsConfig *cors,
                         char *err_buf, size_t err_cap);
int  tripi_auth_set_admin_enabled(TriPiAuth *auth, bool enabled);

/* Read-only inspection helpers. */
TriPiAuthMode tripi_auth_mode(const TriPiAuth *auth);
bool          tripi_auth_admin_enabled(const TriPiAuth *auth);
size_t        tripi_auth_key_count(const TriPiAuth *auth);
size_t        tripi_auth_tenant_count(const TriPiAuth *auth);

/* ============================================================================
 * Pure Validators, Constant-Time Comparison & Safe Redaction
 * ============================================================================ */

/* Constant-time 32-byte digest comparison (volatile reads, zero early exit). */
bool tripi_auth_ct_digest_eq(const uint8_t a[TRIPI_SHA256_BYTES],
                             const uint8_t b[TRIPI_SHA256_BYTES]);

/* Validate a safe configured tenant ID: [A-Za-z0-9][A-Za-z0-9._-]{0,62}, no "..", no NUL. */
bool tripi_auth_tenant_id_valid(const char *s, size_t len);

/* Validate a safe conversation ID: [A-Za-z0-9][A-Za-z0-9._-]{0,126}, no "..", no NUL. */
bool tripi_auth_conv_id_valid(const char *s, size_t len);

/* Validate and decode a 64-hex high-entropy SHA-256 digest into 32 canonical bytes. */
int  tripi_auth_parse_key_sha256(const char *hex, size_t len,
                                 uint8_t out_digest[TRIPI_SHA256_BYTES],
                                 char *err_buf, size_t err_cap);

/* Safe credential redaction (never echoes prefix/suffix of raw secret). */
void tripi_auth_redact_credential(const char *raw_secret, char *out, size_t out_cap);

/* Format a safe non-secret principal identifier for structured logs (never raw secret/digest). */
int  tripi_auth_principal_log_id(const TriPiAuthPrincipal *p, char *out, size_t out_cap);

/* ============================================================================
 * Credential Header Parsing & Identity Normalization
 * ============================================================================ */

/* Parse raw HTTP header pairs (case-insensitive Authorization, X-API-Key, X-Tenant-Id,
 * X-TriPi-Tenant, Origin, Access-Control-Request-*). Rejects empty, malformed, oversized,
 * duplicated, or conflicting credential headers. Normalizes Bearer & x-api-key identically. */
int  tripi_auth_parse_raw_headers(const TriPiAuthRawHeader *hdrs, size_t n_hdrs,
                                  TriPiAuthExtractedHeaders *out,
                                  char *err_buf, size_t err_cap);

/* Parse a raw CRLF-delimited header block (zero socket I/O; directly fuzzable). */
int  tripi_auth_parse_header_block(const char *block, size_t len,
                                   TriPiAuthExtractedHeaders *out,
                                   char *err_buf, size_t err_cap);

/* Extract and normalize credentials directly from an H1 TriPiHttpReq. */
int  tripi_auth_extract_http_req(const TriPiHttpReq *req,
                                 TriPiAuthExtractedHeaders *out,
                                 char *err_buf, size_t err_cap);

/* ============================================================================
 * Route Classification, CORS Preflight, Access Policy & Pre-Body H1 Hook
 * ============================================================================ */

/* Classify a route by method, path, and optional H1 TriPiHttpRoute flags. */
TriPiAuthRouteClass tripi_auth_classify_route(const char *method, const char *path,
                                              const TriPiHttpRoute *matched_route);

/* Returns true iff the route class consumes inference quotas (false for public/metrics/admin). */
bool tripi_auth_route_requires_quota(TriPiAuthRouteClass rc);

/* Evaluate CORS preflight (OPTIONS) against configured allowed origins, methods, and headers. */
int  tripi_auth_eval_cors_preflight_parts(const TriPiAuth *auth,
                                          const char *origin,
                                          const char *req_method,
                                          const char *req_headers,
                                          size_t content_length,
                                          TriPiAuthCorsDecision *out);

int  tripi_auth_eval_cors_preflight(const TriPiAuth *auth, const TriPiHttpReq *req,
                                    TriPiAuthCorsDecision *out);

/* Format validated CRLF CORS response headers into out (returns length or -1 on truncation). */
int  tripi_auth_format_cors_headers(const TriPiAuthCorsDecision *dec,
                                    char *out, size_t out_cap);

/* Evaluate Origin header for a non-OPTIONS request (writes Allow-Origin header value if permitted). */
bool tripi_auth_eval_cors_origin(const TriPiAuth *auth, const char *origin,
                                 char *out_allow_origin, size_t out_cap,
                                 bool *out_vary_origin, bool *out_allow_credentials);

/* Authenticate and authorize using pre-extracted headers (supports both X-Tenant-Id
 * and X-TriPi-Tenant, plus standalone fuzzing without constructing a full TriPiHttpReq). */
int  tripi_auth_authorize_extracted(const TriPiAuth *auth,
                                    const char *method,
                                    const char *path,
                                    size_t content_length,
                                    const TriPiAuthExtractedHeaders *ext,
                                    const TriPiHttpRoute *matched_route,
                                    TriPiAuthPrincipal *out_principal,
                                    TriPiHttpAuthzDecision *out_decision);

/* Authenticate and authorize a request BEFORE reading the HTTP body.
 * Resolves principal in constant time, enforces the 401/403/503 access policy matrix,
 * checks header tenant spoofing in scoped mode, and authorizes strictly partitioned
 * /v1/recall/... routes (requiring INFERENCE + valid tenant_id; /v1/recall/reindex requires ADMIN).
 * Returns 0 on ALLOW, -1 on DENY (with out_decision populated for H1). */
int  tripi_auth_authorize_http(const TriPiAuth *auth,
                               const TriPiHttpReq *req,
                               const TriPiHttpRoute *matched_route,
                               TriPiAuthPrincipal *out_principal,
                               TriPiHttpAuthzDecision *out_decision);

/* Ready-to-register H1 pre-body TriPiHttpAuthzFn hook (pass `TriPiAuth *` as ctx). */
void tripi_auth_http_authz_cb(TriPiHttpConn *conn,
                              const TriPiHttpReq *req,
                              const TriPiHttpRoute *matched_route,
                              TriPiHttpAuthzDecision *decision,
                              void *ctx);

/* Resolve effective tenant ID from explicit parts (header tenant + JSON body tenant). */
int  tripi_auth_resolve_tenant_parts(const TriPiAuth *auth,
                                     const TriPiAuthPrincipal *principal,
                                     const char *hdr_tenant,
                                     size_t hdr_tenant_len,
                                     bool hdr_tenant_truncated,
                                     const char *body_tenant,
                                     size_t body_tenant_len,
                                     const char *legacy_bearer_sha256_hex,
                                     char *out_tenant,
                                     size_t out_cap,
                                     int *out_http_status,
                                     char *err_buf,
                                     size_t err_cap);

/* Resolve effective tenant ID AFTER principal authentication (checks JSON body tenant_id
 * and header tenant_id against authenticated principal in scoped mode -> 403/400 on conflict;
 * preserves legacy namespace & 63-byte checks in legacy mode without ever elevating scope). */
int  tripi_auth_resolve_tenant(const TriPiAuth *auth,
                               const TriPiAuthPrincipal *principal,
                               const TriPiHttpReq *req,
                               const char *body_tenant,
                               size_t body_tenant_len,
                               char *out_tenant,
                               size_t out_cap,
                               int *out_http_status,
                               char *err_buf,
                               size_t err_cap);

/* Returns true iff principal is authorized for model mutation (unload/reload/create/delete/pin).
 * Explicitly requires scoped mode + admin_enabled + TRIPI_AUTH_SCOPE_ADMIN (NEVER legacy key). */
bool tripi_auth_can_mutate_model(const TriPiAuth *auth, const TriPiAuthPrincipal *principal);

/* ============================================================================
 * R2 Partitioned Recall & Tool-Archive Isolation Policy
 * ============================================================================ */

/* Returns false (out_http_status = 403) in scoped mode for UNSCOPED shared recall;
 * true in legacy modes. Partitioned R2 handlers must use
 * tripi_auth_recall_allowed_for_principal() / tripi_auth_resolve_recall_scope(). */
bool tripi_auth_recall_allowed(const TriPiAuth *auth, int *out_http_status,
                               char *err_buf, size_t err_cap);

/* Principal-aware R2 recall gate: permits strictly partitioned tenant/conversation recall
 * in SCOPED mode when `principal` is authenticated with valid `tenant_id` and required scope
 * (INFERENCE for query/ingest/compress/range/delete; ADMIN + admin_enabled for REINDEX). */
bool tripi_auth_recall_allowed_for_principal(const TriPiAuth *auth,
                                             const TriPiAuthPrincipal *principal,
                                             TriPiAuthRecallOp op,
                                             int *out_http_status,
                                             char *err_buf,
                                             size_t err_cap);

/* Authoritative R2 recall partition resolver across SCOPED, LEGACY_KEY, and NONE modes.
 * Guarantees:
 *   - SCOPED: strictly partitioned TENANT/CONVERSATION bound to principal->tenant_id
 *     (rejects cross-tenant spoof & repo writes with 403; REINDEX requires ADMIN + admin_enabled).
 *   - LEGACY_KEY: every ingest/compress targets private TENANT/CONVERSATION (derived from key/tenant);
 *     NEVER leaks or falls back into the global repo partition.
 *   - NONE: any request carrying a tenant_id, conv_id, or "tenant"/"conversation" scope targets
 *     that private partition (or fails closed with 400), NEVER falling back into global repo.
 * Returns 0 on success (populating *out_policy), -1 on denial/error (populating *out_http_status). */
int  tripi_auth_resolve_recall_scope(const TriPiAuth *auth,
                                     const TriPiAuthPrincipal *principal,
                                     const TriPiHttpReq *req_opt,
                                     TriPiAuthRecallOp op,
                                     const char *body_tenant_opt,
                                     size_t body_tenant_len,
                                     const char *conv_id_opt,
                                     size_t conv_id_len,
                                     const char *requested_scope_opt,
                                     bool allow_repo_opt,
                                     TriPiAuthRecallScopePolicy *out_policy,
                                     int *out_http_status,
                                     char *err_buf,
                                     size_t err_cap);

/* Per-request recall guard for both OpenAI (/v1/chat/completions) and Ollama (/api/chat).
 * In scoped mode: permits strictly partitioned recall when `principal` is authenticated
 * with INFERENCE scope + valid tenant_id; fails closed (suppress auto-inject, 403 explicit)
 * when principal is missing/unauthenticated/invalid or lacks INFERENCE scope. */
int  tripi_auth_check_recall_request(const TriPiAuth *auth,
                                     const TriPiAuthPrincipal *principal,
                                     bool explicit_recall_requested,
                                     bool auto_recall_enabled,
                                     bool *out_should_inject,
                                     int *out_http_status,
                                     char *err_buf,
                                     size_t err_cap);

/* Startup check for incompatible global --recall-auto / --recall-dir in scoped mode.
 * Returns:
 *   0  -> compatible (or legacy mode)
 *   1  -> scoped mode explicitly disabled auto-recall / warned with diagnostic in diag_buf
 *  -1  -> incompatible startup configuration rejected (when strict_reject=true and recall_auto=true) */
int  tripi_auth_validate_startup_recall_config(const TriPiAuth *auth,
                                               bool recall_dir_set,
                                               bool index_dir_set,
                                               bool recall_auto,
                                               bool strict_reject,
                                               bool *out_effective_recall_auto,
                                               char *diag_buf,
                                               size_t diag_cap);

/* ============================================================================
 * Shared Per-Tenant Quotas & Owned Lease Handle
 * ============================================================================ */

/* Initialize an unacquired lease handle (equivalent to memset 0). */
void tripi_auth_quota_lease_init(TriPiAuthQuotaLease *lease);

/* Returns true iff lease currently holds an active acquired slot. */
bool tripi_auth_quota_lease_is_active(const TriPiAuthQuotaLease *lease);

/* Atomically check concurrency, RPM, and reserve bounded token cost BEFORE execution.
 * Shares limits across all keys of the same tenant_id on a monotonic 60-second window.
 * On saturation returns non-zero TriPiAuthQuotaStatus with out_result->http_status=429
 * and out_result->retry_after_s >= 1, leaving lease unacquired. */
TriPiAuthQuotaStatus tripi_auth_quota_acquire(TriPiAuth *auth,
                                              const TriPiAuthPrincipal *principal,
                                              uint64_t reserved_tokens,
                                              TriPiAuthQuotaLease *lease,
                                              TriPiAuthQuotaResult *out_result);

/* Route-aware acquire: bypasses quota saturation for PUBLIC / METRICS / ADMIN routes
 * so control, health, readiness, and administration stay usable under inference saturation. */
TriPiAuthQuotaStatus tripi_auth_quota_acquire_for_route(TriPiAuth *auth,
                                                        TriPiAuthRouteClass route_class,
                                                        const TriPiAuthPrincipal *principal,
                                                        uint64_t reserved_tokens,
                                                        TriPiAuthQuotaLease *lease,
                                                        TriPiAuthQuotaResult *out_result);

/* Tenant-ID acquire for asynchronous background workers (e.g. /v1/batches item execution)
 * that hold a validated tenant_id rather than a live HTTP request principal. */
TriPiAuthQuotaStatus tripi_auth_quota_acquire_for_tenant(TriPiAuth *auth,
                                                         const char *tenant_id,
                                                         uint64_t reserved_tokens,
                                                         TriPiAuthQuotaLease *lease,
                                                         TriPiAuthQuotaResult *out_result);

/* Reconcile reserved token budget to actual prompt + generated tokens ONCE.
 * Handles partial generation, early cancellation, and minute-window rollover safely. */
TriPiAuthLeaseStatus tripi_auth_quota_reconcile(TriPiAuthQuotaLease *lease,
                                                uint64_t actual_prompt_tokens,
                                                uint64_t actual_generated_tokens);

/* Release concurrency slot EXACTLY ONCE via owned lease handle.
 * Rejects release-before-acquire and double-release without mutating tenant counters. */
TriPiAuthLeaseStatus tripi_auth_quota_release(TriPiAuthQuotaLease *lease);

/* Cleanup callback adapters compatible with H1's tripi_http_conn_add_cleanup().
 * NOTE: H1 runs cleanup hooks after the route handler returns; never pass a
 * handler-local stack pointer! Pass either a long-lived lease pointer with
 * tripi_auth_quota_lease_cleanup_cb() or a heap-allocated TriPiAuthQuotaLease*
 * with tripi_auth_quota_lease_cleanup_free_cb(). */
void tripi_auth_quota_lease_cleanup_cb(void *ctx);
void tripi_auth_quota_lease_cleanup_free_cb(void *ctx);

/* Thread-safe snapshot of a tenant's shared quota counters (returns 0 on found, -1 if not found). */
int  tripi_auth_tenant_quota_snapshot(const TriPiAuth *auth, const char *tenant_id,
                                      TriPiAuthQuotaSnapshot *out);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_AUTH_H */
