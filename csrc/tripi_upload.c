/*
 * tripi_upload.c - Streaming Authenticated Upload Sink with Bounded RSS,
 *                  Atomic Disk-Quota Reservation, Running SHA-256, and
 *                  Crash-Safe Publication (Wave 6 Task H7).
 *
 * Pure C11, server-only, ZERO abort()/exit().
 */
#define _GNU_SOURCE

#include "tripi_upload.h"
#include "tripi_siphash.h"
#include "tripi_time.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

/* ============================================================================
 * Internal Helpers & Types
 * ============================================================================ */

static void upload_set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static bool upload_u64_add(uint64_t a, uint64_t b, uint64_t *out) {
    if (a > UINT64_MAX - b) return false;
    *out = a + b;
    return true;
}

static bool upload_ct_eq_bytes(const uint8_t *a, const uint8_t *b, size_t n) {
    volatile uint8_t diff = 0u;
    for (size_t i = 0u; i < n; i++) {
        diff |= (uint8_t)(a[i] ^ b[i]);
    }
    return diff == 0u;
}

static int upload_hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static bool upload_ascii_ieq(const char *a, size_t a_len, const char *b) {
    size_t b_len = strlen(b);
    if (a_len != b_len) return false;
    for (size_t i = 0u; i < a_len; i++) {
        unsigned char ca = (unsigned char)a[i];
        unsigned char cb = (unsigned char)b[i];
        if (tolower(ca) != tolower(cb)) return false;
    }
    return true;
}

static bool upload_is_tchar(unsigned char c) {
    if ((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) {
        return true;
    }
    switch (c) {
        case '!': case '#': case '$': case '%': case '&': case '\'':
        case '*': case '+': case '-': case '.': case '^': case '_':
        case '`': case '|': case '~':
            return true;
        default:
            return false;
    }
}

static bool upload_is_forbidden_trailer(const char *name, size_t len) {
    /* Aligned strictly with csrc/tripi_server_http.c is_forbidden_trailer_name()
     * plus cookie and proxy-connection. */
    static const char *const kForbidden[] = {
        "authorization",
        "x-api-key",
        "host",
        "content-length",
        "transfer-encoding",
        "x-tripi-tenant",
        "x-tripi-model",
        "x-tripi-mkkv-handle",
        "x-tenant-id",
        "connection",
        "keep-alive",
        "trailer",
        "te",
        "expect",
        "upgrade",
        "proxy-authenticate",
        "proxy-authorization",
        "proxy-connection",
        "www-authenticate",
        "x-request-id",
        "content-type",
        "content-encoding",
        "content-range",
        "range",
        "origin",
        "access-control-request-method",
        "access-control-request-headers",
        "cookie",
    };
    for (size_t i = 0u; i < sizeof(kForbidden) / sizeof(kForbidden[0]); i++) {
        if (upload_ascii_ieq(name, len, kForbidden[i])) return true;
    }
    return false;
}

static bool upload_is_lower_hex(const char *s, size_t len) {
    if (!s || len == 0u) return false;
    for (size_t i = 0u; i < len; i++) {
        char c = s[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

/* Reject symlinks on directories; create directory with mode 0700 if missing. */
static int upload_ensure_dir(const char *path) {
    struct stat sb;
    if (lstat(path, &sb) == 0) {
        if (S_ISLNK(sb.st_mode) || !S_ISDIR(sb.st_mode)) {
            errno = ENOTDIR;
            return -1;
        }
        return 0;
    }
    if (errno != ENOENT) return -1;
    if (mkdir(path, 0700) != 0) {
        if (errno == EEXIST) {
            if (lstat(path, &sb) == 0 && !S_ISLNK(sb.st_mode) && S_ISDIR(sb.st_mode)) {
                return 0;
            }
        }
        return -1;
    }
    return 0;
}

static int upload_fsync_dir(const char *dir_path) {
    int dfd = open(dir_path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (dfd < 0) return -1;
    int rc = fsync(dfd);
    int saved = errno;
    (void)close(dfd);
    errno = saved;
    return rc;
}

/* Derive a safe 16-hex directory hash from tenant_id so raw tenant strings
 * are never directly interpolated into filesystem paths. */
static void upload_tenant_dir_hash(const char *tenant_id, char out_hex16[17]) {
    static const char kDomain[] = "tripi.upload.tenant.v1:";
    TriPiSha256 sha;
    uint8_t dig[TRIPI_SHA256_BYTES];
    char full[TRIPI_SHA256_HEX];
    tripi_sha256_init(&sha);
    tripi_sha256_update(&sha, kDomain, sizeof(kDomain) - 1u);
    tripi_sha256_update(&sha, tenant_id, strlen(tenant_id));
    tripi_sha256_final(&sha, dig);
    tripi_sha256_hex(dig, full);
    memcpy(out_hex16, full, 16u);
    out_hex16[16] = '\0';
}

/* ============================================================================
 * Store & Session Structs
 * ============================================================================ */

typedef struct {
    bool     in_use;
    char     tenant_id[TRIPI_AUTH_TENANT_MAX_LEN + 1u];
    char     tenant_hash[17];
    uint64_t used_bytes;
    uint64_t reserved_bytes;
    uint32_t active_uploads;
} UploadTenantQuota;

typedef struct {
    uint64_t used_bytes;
    uint64_t reserved_bytes;
    uint32_t object_count;
    uint32_t active_uploads;
} UploadNsState;

typedef struct {
    bool              in_use;
    char              tenant_hash[17];
    TriPiUploadObject obj;
} UploadCatalogEntry;

typedef struct {
    bool in_use;
    char basename[96];
} UploadActiveTmp;

struct TriPiUploadStore {
    pthread_mutex_t      mu;
    char                 storage_root[TRIPI_UPLOAD_MAX_PATH_LEN];
    char                 ns_dir[TRIPI_UPLOAD_NS_COUNT][TRIPI_UPLOAD_MAX_PATH_LEN];
    char                 ns_tmp_dir[TRIPI_UPLOAD_NS_COUNT][TRIPI_UPLOAD_MAX_PATH_LEN];
    char                 blobs_sha256_dir[TRIPI_UPLOAD_MAX_PATH_LEN];

    uint64_t             global_quota_bytes;
    uint64_t             global_used_bytes;
    uint64_t             global_reserved_bytes;
    uint64_t             min_free_disk_bytes;
    uint64_t             chunk_reserve_step_bytes;
    uint32_t             max_concurrent_uploads;
    uint32_t             active_uploads;
    uint32_t             max_objects;
    bool                 admin_enabled;
    bool                 sync_on_commit;

    TriPiUploadNsPolicy  ns_policy[TRIPI_UPLOAD_NS_COUNT];
    UploadNsState        ns_state[TRIPI_UPLOAD_NS_COUNT];
    UploadTenantQuota    tenants[TRIPI_UPLOAD_MAX_TENANTS];

    UploadCatalogEntry  *catalog;
    size_t               catalog_cap;
    size_t               catalog_used;
    size_t               catalog_pending;

    UploadActiveTmp     *active_tmps;
    size_t               active_tmps_cap;

    uint64_t             next_seq;
    uint64_t             total_commits;
    uint64_t             total_aborts;
    uint64_t             total_preflight_rejects;
    uint64_t             total_orphans_swept;

    TriPiUploadTestHooks hooks;
};

typedef enum {
    UPLOAD_SESS_ACTIVE    = 0,
    UPLOAD_SESS_COMMITTED = 1,
    UPLOAD_SESS_ABORTED   = 2,
    UPLOAD_SESS_FAILED    = 3,
} UploadSessionState;

typedef enum {
    CHUNK_ST_SIZE_LINE  = 0,
    CHUNK_ST_DATA       = 1,
    CHUNK_ST_DATA_CR    = 2,
    CHUNK_ST_DATA_LF    = 3,
    CHUNK_ST_TRAILERS   = 4,
    CHUNK_ST_DONE       = 5,
    CHUNK_ST_ERROR      = 6,
} UploadChunkState;

struct TriPiUploadSession {
    TriPiUploadStore    *store;
    UploadSessionState   state;
    TriPiUploadError     last_err;

    TriPiUploadNamespace ns;
    TriPiUploadFraming   framing;
    char                 tenant_id[TRIPI_AUTH_TENANT_MAX_LEN + 1u];
    char                 sanitized_filename[TRIPI_UPLOAD_MAX_FILENAME_LEN + 1u];
    char                 content_type[TRIPI_UPLOAD_MAX_CONTENT_TYPE_LEN + 1u];

    bool                 has_expected_size;
    uint64_t             expected_size;
    bool                 has_expected_sha256;
    uint8_t              expected_sha256[TRIPI_SHA256_BYTES];
    char                 expected_sha256_hex[TRIPI_SHA256_HEX];

    double               start_mono;
    double               deadline_mono;

    uint64_t             max_object_bytes;
    uint64_t             reserved_bytes;
    uint64_t             received_bytes;
    uint64_t             written_bytes;
    bool                 quota_held;

    int                  fd;
    char                 tmp_path[TRIPI_UPLOAD_MAX_PATH_LEN];
    char                 tmp_basename[96];
    int                  active_tmp_slot;
    uint64_t             seq_id;

    TriPiSha256          sha;
    uint8_t              write_buf[TRIPI_UPLOAD_WRITE_BUF_BYTES];
    size_t               write_buf_len;

    /* Built-in incremental RFC 9112 chunked decoder state (zero heap alloc). */
    UploadChunkState     chunk_state;
    bool                 chunk_saw_cr;
    uint64_t             chunk_rem;
    uint64_t             chunk_count;
    uint64_t             chunk_wire_bytes;
    uint64_t             chunk_framing_bytes;
    size_t               chunk_line_len;
    char                 chunk_line[TRIPI_UPLOAD_MAX_CHUNK_LINE_BYTES + 1u];
    size_t               trailer_bytes;
    uint32_t             trailer_count;
};

static double upload_now_sec(const TriPiUploadStore *store) {
    if (store && store->hooks.clock_fn) {
        return store->hooks.clock_fn(store->hooks.ctx);
    }
    return tripi_mono_sec();
}

static int upload_probe_disk_free(const TriPiUploadStore *store, const char *dir,
                                  uint64_t *out_avail) {
    if (store && store->hooks.disk_free_fn) {
        return store->hooks.disk_free_fn(dir, out_avail, store->hooks.ctx);
    }
    struct statvfs sv;
    if (statvfs(dir, &sv) != 0) return -1;
    uint64_t bsize = sv.f_frsize ? (uint64_t)sv.f_frsize : (uint64_t)sv.f_bsize;
    uint64_t blocks = (uint64_t)sv.f_bavail;
    if (bsize > 0u && blocks > UINT64_MAX / bsize) {
        *out_avail = UINT64_MAX;
    } else {
        *out_avail = blocks * bsize;
    }
    return 0;
}

/* ============================================================================
 * Public Defaults, Error Mapping & Pure Validators
 * ============================================================================ */

void tripi_upload_config_default(TriPiUploadConfig *cfg, const char *storage_root) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->storage_root             = storage_root;
    cfg->global_quota_bytes       = TRIPI_UPLOAD_DEFAULT_GLOBAL_QUOTA_BYTES;
    cfg->min_free_disk_bytes      = 0u;
    cfg->chunk_reserve_step_bytes = TRIPI_UPLOAD_DEFAULT_CHUNK_RESERVE;
    cfg->max_concurrent_uploads   = TRIPI_UPLOAD_MAX_CONCURRENT_DEFAULT;
    cfg->max_objects              = TRIPI_UPLOAD_MAX_OBJECTS_DEFAULT;
    cfg->admin_enabled            = false;
    cfg->sync_on_commit           = true;

    /* MODEL_BLOB policy (S8): admin-only, larger limit, no TTL expiry. */
    cfg->ns_policy[TRIPI_UPLOAD_NS_MODEL_BLOB].max_object_bytes        = TRIPI_UPLOAD_DEFAULT_BLOB_MAX_BYTES;
    cfg->ns_policy[TRIPI_UPLOAD_NS_MODEL_BLOB].quota_bytes             = TRIPI_UPLOAD_DEFAULT_BLOB_QUOTA_BYTES;
    cfg->ns_policy[TRIPI_UPLOAD_NS_MODEL_BLOB].per_tenant_quota_bytes  = 0u;
    cfg->ns_policy[TRIPI_UPLOAD_NS_MODEL_BLOB].ttl_sec                 = 0.0;
    cfg->ns_policy[TRIPI_UPLOAD_NS_MODEL_BLOB].default_deadline_ms     = TRIPI_UPLOAD_DEFAULT_DEADLINE_MS;
    cfg->ns_policy[TRIPI_UPLOAD_NS_MODEL_BLOB].require_expected_sha256 = false;
    cfg->ns_policy[TRIPI_UPLOAD_NS_MODEL_BLOB].allow_unscoped_local    = false;

    /* PRIVATE_ARTIFACT policy (D4): tenant-owned, per-tenant quota, 24h TTL. */
    cfg->ns_policy[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].max_object_bytes        = TRIPI_UPLOAD_DEFAULT_ARTIFACT_MAX_BYTES;
    cfg->ns_policy[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].quota_bytes             = TRIPI_UPLOAD_DEFAULT_ARTIFACT_QUOTA_BYTES;
    cfg->ns_policy[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].per_tenant_quota_bytes  = TRIPI_UPLOAD_DEFAULT_TENANT_QUOTA_BYTES;
    cfg->ns_policy[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].ttl_sec                 = TRIPI_UPLOAD_DEFAULT_ARTIFACT_TTL_SEC;
    cfg->ns_policy[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].default_deadline_ms     = TRIPI_UPLOAD_DEFAULT_DEADLINE_MS;
    cfg->ns_policy[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].require_expected_sha256 = false;
    cfg->ns_policy[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].allow_unscoped_local    = true;
}

int tripi_upload_error_http_status(TriPiUploadError err) {
    switch (err) {
        case TRIPI_UPLOAD_OK:                    return 200;
        case TRIPI_UPLOAD_ERR_INVALID_ARG:       return 400;
        case TRIPI_UPLOAD_ERR_UNAUTHENTICATED:   return 401;
        case TRIPI_UPLOAD_ERR_FORBIDDEN:         return 403;
        case TRIPI_UPLOAD_ERR_NOT_FOUND:         return 404;
        case TRIPI_UPLOAD_ERR_TIMEOUT:           return 408;
        case TRIPI_UPLOAD_ERR_CONFLICT:          return 409;
        case TRIPI_UPLOAD_ERR_STATE:             return 409;
        case TRIPI_UPLOAD_ERR_TOO_LARGE:         return 413;
        case TRIPI_UPLOAD_ERR_DIGEST_MISMATCH:   return 400;
        case TRIPI_UPLOAD_ERR_SIZE_MISMATCH:     return 400;
        case TRIPI_UPLOAD_ERR_INVALID_CHUNK:     return 400;
        case TRIPI_UPLOAD_ERR_FORBIDDEN_TRAILER: return 400;
        case TRIPI_UPLOAD_ERR_QUOTA_EXCEEDED:    return 507;
        case TRIPI_UPLOAD_ERR_DISK_FULL:         return 507;
        case TRIPI_UPLOAD_ERR_BUSY:              return 503;
        case TRIPI_UPLOAD_ERR_IO:                return 500;
        case TRIPI_UPLOAD_ERR_OOM:               return 500;
    }
    return 500;
}

const char *tripi_upload_error_str(TriPiUploadError err) {
    switch (err) {
        case TRIPI_UPLOAD_OK:                    return "ok";
        case TRIPI_UPLOAD_ERR_INVALID_ARG:       return "invalid_arg";
        case TRIPI_UPLOAD_ERR_UNAUTHENTICATED:   return "unauthenticated";
        case TRIPI_UPLOAD_ERR_FORBIDDEN:         return "forbidden";
        case TRIPI_UPLOAD_ERR_NOT_FOUND:         return "not_found";
        case TRIPI_UPLOAD_ERR_TIMEOUT:           return "timeout";
        case TRIPI_UPLOAD_ERR_CONFLICT:          return "conflict";
        case TRIPI_UPLOAD_ERR_TOO_LARGE:         return "payload_too_large";
        case TRIPI_UPLOAD_ERR_DIGEST_MISMATCH:   return "digest_mismatch";
        case TRIPI_UPLOAD_ERR_SIZE_MISMATCH:     return "size_mismatch";
        case TRIPI_UPLOAD_ERR_INVALID_CHUNK:     return "invalid_chunk";
        case TRIPI_UPLOAD_ERR_FORBIDDEN_TRAILER: return "forbidden_trailer";
        case TRIPI_UPLOAD_ERR_QUOTA_EXCEEDED:    return "quota_exceeded";
        case TRIPI_UPLOAD_ERR_DISK_FULL:         return "disk_full";
        case TRIPI_UPLOAD_ERR_BUSY:              return "busy";
        case TRIPI_UPLOAD_ERR_IO:                return "io_error";
        case TRIPI_UPLOAD_ERR_OOM:               return "out_of_memory";
        case TRIPI_UPLOAD_ERR_STATE:             return "invalid_state";
    }
    return "unknown";
}

const char *tripi_upload_namespace_str(TriPiUploadNamespace ns) {
    switch (ns) {
        case TRIPI_UPLOAD_NS_MODEL_BLOB:       return "model_blob";
        case TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT: return "private_artifact";
        default:                               return "unknown";
    }
}

TriPiUploadError tripi_upload_validate_filename(const char *name, size_t len,
                                                char *out, size_t out_cap) {
    if (!name || len == 0u || len > TRIPI_UPLOAD_MAX_FILENAME_LEN) {
        return TRIPI_UPLOAD_ERR_INVALID_ARG;
    }
    if (out && out_cap <= len) return TRIPI_UPLOAD_ERR_INVALID_ARG;

    /* Reject leading dot (hidden files, ".", "..") or trailing space/dot. */
    if (name[0] == '.' || name[0] == ' ' || name[len - 1u] == ' ') {
        return TRIPI_UPLOAD_ERR_INVALID_ARG;
    }
    for (size_t i = 0u; i < len; i++) {
        unsigned char c = (unsigned char)name[i];
        /* Reject NUL, control chars, DEL, path separators, drive/colon, quotes, wildcards. */
        if (c < 0x20u || c == 0x7Fu || c == '/' || c == '\\' || c == ':' ||
            c == '*' || c == '?' || c == '"' || c == '<' || c == '>' || c == '|') {
            return TRIPI_UPLOAD_ERR_INVALID_ARG;
        }
        /* Reject any ".." substring defensively even though filename is metadata-only. */
        if (c == '.' && i + 1u < len && name[i + 1u] == '.') {
            return TRIPI_UPLOAD_ERR_INVALID_ARG;
        }
        /* Reject percent-encoded traversal tricks like %2e / %2f / %5c. */
        if (c == '%' && i + 2u < len) {
            int h1 = upload_hex_val(name[i + 1u]);
            int h2 = upload_hex_val(name[i + 2u]);
            if (h1 >= 0 && h2 >= 0) {
                unsigned char dec = (unsigned char)((h1 << 4) | h2);
                if (dec == '.' || dec == '/' || dec == '\\' || dec == 0u) {
                    return TRIPI_UPLOAD_ERR_INVALID_ARG;
                }
            }
        }
    }
    if (out) {
        memcpy(out, name, len);
        out[len] = '\0';
    }
    return TRIPI_UPLOAD_OK;
}

TriPiUploadError tripi_upload_parse_digest(const char *s, size_t len,
                                           uint8_t out_bytes[TRIPI_SHA256_BYTES],
                                           char out_hex[TRIPI_SHA256_HEX]) {
    if (!s || len == 0u) return TRIPI_UPLOAD_ERR_INVALID_ARG;
    for (size_t i = 0u; i < len; i++) {
        if (s[i] == '\0') return TRIPI_UPLOAD_ERR_INVALID_ARG;
    }

    const char *p = s;
    size_t rem = len;
    if (rem == 71u && memcmp(p, "sha256:", 7u) == 0) {
        p += 7u;
        rem -= 7u;
    }
    if (rem != 64u) return TRIPI_UPLOAD_ERR_INVALID_ARG;

    uint8_t bytes[TRIPI_SHA256_BYTES];
    char hex[TRIPI_SHA256_HEX];
    static const char kHex[] = "0123456789abcdef";
    for (size_t i = 0u; i < TRIPI_SHA256_BYTES; i++) {
        int hi = upload_hex_val(p[i * 2u]);
        int lo = upload_hex_val(p[i * 2u + 1u]);
        if (hi < 0 || lo < 0) return TRIPI_UPLOAD_ERR_INVALID_ARG;
        bytes[i] = (uint8_t)((hi << 4) | lo);
        hex[i * 2u]      = kHex[(unsigned)hi];
        hex[i * 2u + 1u] = kHex[(unsigned)lo];
    }
    hex[64] = '\0';

    if (out_bytes) memcpy(out_bytes, bytes, TRIPI_SHA256_BYTES);
    if (out_hex)   memcpy(out_hex, hex, TRIPI_SHA256_HEX);
    return TRIPI_UPLOAD_OK;
}

TriPiUploadError tripi_upload_validate_content_type(const char *s, size_t len,
                                                    char *out, size_t out_cap) {
    if (!s || len == 0u || len > TRIPI_UPLOAD_MAX_CONTENT_TYPE_LEN) {
        return TRIPI_UPLOAD_ERR_INVALID_ARG;
    }
    if (out && out_cap <= len) return TRIPI_UPLOAD_ERR_INVALID_ARG;

    bool saw_slash = false;
    for (size_t i = 0u; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x20u || c >= 0x7Fu) return TRIPI_UPLOAD_ERR_INVALID_ARG;
        if (c == '/') saw_slash = true;
    }
    if (!saw_slash || s[0] == '/' || s[len - 1u] == '/') {
        return TRIPI_UPLOAD_ERR_INVALID_ARG;
    }
    if (out) {
        memcpy(out, s, len);
        out[len] = '\0';
    }
    return TRIPI_UPLOAD_OK;
}

uint64_t tripi_upload_route_body_limit(const TriPiUploadStore *store,
                                       const char *method, const char *path,
                                       uint64_t default_json_limit,
                                       TriPiUploadNamespace *out_ns,
                                       bool *out_is_upload) {
    if (out_is_upload) *out_is_upload = false;
    if (!method || !path) return default_json_limit;

    /* Model blob upload routes (S8): POST/PUT /api/blobs/sha256:... */
    if ((strcmp(method, "POST") == 0 || strcmp(method, "PUT") == 0) &&
        strncmp(path, "/api/blobs/", 11u) == 0 && path[11] != '\0') {
        if (out_ns) *out_ns = TRIPI_UPLOAD_NS_MODEL_BLOB;
        if (out_is_upload) *out_is_upload = true;
        return store ? store->ns_policy[TRIPI_UPLOAD_NS_MODEL_BLOB].max_object_bytes
                     : TRIPI_UPLOAD_DEFAULT_BLOB_MAX_BYTES;
    }

    /* Private file / artifact upload route (D4): POST /v1/files */
    if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/files") == 0) {
        if (out_ns) *out_ns = TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT;
        if (out_is_upload) *out_is_upload = true;
        return store ? store->ns_policy[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].max_object_bytes
                     : TRIPI_UPLOAD_DEFAULT_ARTIFACT_MAX_BYTES;
    }

    /* All small JSON endpoints stay strictly capped at default_json_limit. */
    return default_json_limit;
}

/* ============================================================================
 * Internal Tenant Quota & Catalog Helpers (Caller Holds store->mu)
 * ============================================================================ */

static UploadTenantQuota *upload_find_tenant_by_hash_locked(TriPiUploadStore *store,
                                                            const char *thash,
                                                            bool create) {
    UploadTenantQuota *free_slot = NULL;
    UploadTenantQuota *reclaim_slot = NULL;
    for (size_t i = 0u; i < TRIPI_UPLOAD_MAX_TENANTS; i++) {
        UploadTenantQuota *t = &store->tenants[i];
        if (t->in_use) {
            if (strcmp(t->tenant_hash, thash) == 0) {
                return t;
            }
            if (!reclaim_slot &&
                t->used_bytes == 0u &&
                t->reserved_bytes == 0u &&
                t->active_uploads == 0u) {
                reclaim_slot = t;
            }
        } else if (!free_slot) {
            free_slot = t;
        }
    }
    if (!create) return NULL;
    UploadTenantQuota *dst = free_slot ? free_slot : reclaim_slot;
    if (!dst) return NULL;
    memset(dst, 0, sizeof(*dst));
    dst->in_use = true;
    (void)snprintf(dst->tenant_hash, sizeof(dst->tenant_hash), "%s", thash);
    return dst;
}

static UploadTenantQuota *upload_find_or_add_tenant_locked(TriPiUploadStore *store,
                                                           const char *tenant_id,
                                                           bool create) {
    char thash[17];
    upload_tenant_dir_hash(tenant_id, thash);

    UploadTenantQuota *free_slot = NULL;
    UploadTenantQuota *reclaim_slot = NULL;
    for (size_t i = 0u; i < TRIPI_UPLOAD_MAX_TENANTS; i++) {
        UploadTenantQuota *t = &store->tenants[i];
        if (t->in_use) {
            if (t->tenant_id[0] != '\0') {
                if (strcmp(t->tenant_id, tenant_id) == 0) {
                    return t;
                }
            } else if (strcmp(t->tenant_hash, thash) == 0) {
                /* Hydrate tenant_id for a disk-recovered tenant quota entry */
                (void)snprintf(t->tenant_id, sizeof(t->tenant_id), "%s", tenant_id);
                return t;
            }
            if (!reclaim_slot &&
                t->used_bytes == 0u &&
                t->reserved_bytes == 0u &&
                t->active_uploads == 0u) {
                reclaim_slot = t;
            }
        } else if (!free_slot) {
            free_slot = t;
        }
    }
    if (!create) return NULL;
    UploadTenantQuota *dst = free_slot ? free_slot : reclaim_slot;
    if (!dst) return NULL;
    memset(dst, 0, sizeof(*dst));
    dst->in_use = true;
    (void)snprintf(dst->tenant_id, sizeof(dst->tenant_id), "%s", tenant_id);
    memcpy(dst->tenant_hash, thash, sizeof(thash));
    return dst;
}

static UploadCatalogEntry *upload_find_object_locked(TriPiUploadStore *store,
                                                     TriPiUploadNamespace ns,
                                                     const char *object_id) {
    if (!store || !store->catalog || !object_id) return NULL;
    for (size_t i = 0u; i < store->catalog_cap; i++) {
        if (store->catalog[i].in_use &&
            store->catalog[i].obj.ns == ns &&
            strcmp(store->catalog[i].obj.object_id, object_id) == 0) {
            return &store->catalog[i];
        }
    }
    return NULL;
}

static int upload_ensure_catalog_capacity_locked(TriPiUploadStore *store) {
    size_t needed = store->catalog_used + store->catalog_pending + 1u;
    if (needed > store->max_objects) return -1;
    if (needed <= store->catalog_cap) return 0;
    size_t ncap = store->catalog_cap ? store->catalog_cap * 2u : 64u;
    while (ncap < needed) {
        if (ncap > store->max_objects / 2u) {
            ncap = store->max_objects;
            break;
        }
        ncap *= 2u;
    }
    if (ncap > store->max_objects) ncap = store->max_objects;
    if (ncap < needed) return -1;
    UploadCatalogEntry *nc = (UploadCatalogEntry *)realloc(store->catalog,
                                                           ncap * sizeof(UploadCatalogEntry));
    if (!nc) return -1;
    memset(nc + store->catalog_cap, 0, (ncap - store->catalog_cap) * sizeof(UploadCatalogEntry));
    store->catalog = nc;
    store->catalog_cap = ncap;
    return 0;
}

static UploadCatalogEntry *upload_find_free_catalog_slot_locked(TriPiUploadStore *store) {
    for (size_t i = 0u; i < store->catalog_cap; i++) {
        if (!store->catalog[i].in_use) return &store->catalog[i];
    }
    return NULL;
}

static int upload_register_active_tmp_locked(TriPiUploadStore *store, const char *basename) {
    for (size_t i = 0u; i < store->active_tmps_cap; i++) {
        if (!store->active_tmps[i].in_use) {
            store->active_tmps[i].in_use = true;
            (void)snprintf(store->active_tmps[i].basename,
                           sizeof(store->active_tmps[i].basename), "%s", basename);
            return (int)i;
        }
    }
    return -1;
}

static bool upload_is_active_tmp_locked(const TriPiUploadStore *store, const char *basename) {
    for (size_t i = 0u; i < store->active_tmps_cap; i++) {
        if (store->active_tmps[i].in_use &&
            strcmp(store->active_tmps[i].basename, basename) == 0) {
            return true;
        }
    }
    return false;
}

static void upload_unregister_active_tmp_locked(TriPiUploadStore *store, int slot) {
    if (slot >= 0 && (size_t)slot < store->active_tmps_cap) {
        store->active_tmps[slot].in_use = false;
        store->active_tmps[slot].basename[0] = '\0';
    }
}

/* Check global + namespace + tenant quota headroom and reserve `delta` bytes atomically. */
static TriPiUploadError upload_reserve_quota_locked(TriPiUploadStore *store,
                                                    TriPiUploadNamespace ns,
                                                    const char *tenant_id,
                                                    uint64_t delta,
                                                    bool is_new_upload) {
    uint64_t next_global = 0u;
    uint64_t cur_global = 0u;
    if (!upload_u64_add(store->global_used_bytes, store->global_reserved_bytes, &cur_global) ||
        !upload_u64_add(cur_global, delta, &next_global) ||
        next_global > store->global_quota_bytes) {
        return TRIPI_UPLOAD_ERR_QUOTA_EXCEEDED;
    }

    const TriPiUploadNsPolicy *pol = &store->ns_policy[ns];
    UploadNsState *nst = &store->ns_state[ns];
    uint64_t cur_ns = 0u, next_ns = 0u;
    if (!upload_u64_add(nst->used_bytes, nst->reserved_bytes, &cur_ns) ||
        !upload_u64_add(cur_ns, delta, &next_ns) ||
        next_ns > pol->quota_bytes) {
        return TRIPI_UPLOAD_ERR_QUOTA_EXCEEDED;
    }

    UploadTenantQuota *tq = NULL;
    if (ns == TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT) {
        tq = upload_find_or_add_tenant_locked(store, tenant_id, true);
        if (!tq) return TRIPI_UPLOAD_ERR_QUOTA_EXCEEDED;
        uint64_t tlim = pol->per_tenant_quota_bytes ? pol->per_tenant_quota_bytes : pol->quota_bytes;
        uint64_t cur_t = 0u, next_t = 0u;
        if (!upload_u64_add(tq->used_bytes, tq->reserved_bytes, &cur_t) ||
            !upload_u64_add(cur_t, delta, &next_t) ||
            next_t > tlim) {
            return TRIPI_UPLOAD_ERR_QUOTA_EXCEEDED;
        }
    }

    if (is_new_upload && store->active_uploads >= store->max_concurrent_uploads) {
        return TRIPI_UPLOAD_ERR_BUSY;
    }

    /* Commit reservation atomically */
    store->global_reserved_bytes += delta;
    nst->reserved_bytes += delta;
    if (tq) tq->reserved_bytes += delta;
    if (is_new_upload) {
        store->active_uploads++;
        nst->active_uploads++;
        if (tq) tq->active_uploads++;
    }
    return TRIPI_UPLOAD_OK;
}

static void upload_release_reservation_locked(TriPiUploadStore *store,
                                              TriPiUploadNamespace ns,
                                              const char *tenant_id,
                                              uint64_t reserved_bytes,
                                              bool release_active_slot) {
    if (store->global_reserved_bytes >= reserved_bytes) {
        store->global_reserved_bytes -= reserved_bytes;
    } else {
        store->global_reserved_bytes = 0u;
    }
    UploadNsState *nst = &store->ns_state[ns];
    if (nst->reserved_bytes >= reserved_bytes) {
        nst->reserved_bytes -= reserved_bytes;
    } else {
        nst->reserved_bytes = 0u;
    }
    if (release_active_slot) {
        if (store->active_uploads > 0u) store->active_uploads--;
        if (nst->active_uploads > 0u) nst->active_uploads--;
    }
    if (ns == TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT) {
        UploadTenantQuota *tq = upload_find_or_add_tenant_locked(store, tenant_id, false);
        if (tq) {
            if (tq->reserved_bytes >= reserved_bytes) tq->reserved_bytes -= reserved_bytes;
            else tq->reserved_bytes = 0u;
            if (release_active_slot && tq->active_uploads > 0u) tq->active_uploads--;
        }
    }
}

/* Scan persisted committed objects on disk at store creation to restore accurate
 * global, namespace, and per-tenant disk quota usage across restarts without
 * touching .tmp orphan files (left for tripi_upload_sweep_orphans()). */
static void upload_scan_persisted_objects_locked(TriPiUploadStore *store) {
    double now = upload_now_sec(store);

    /* 1. Scan committed MODEL_BLOB objects under <storage_root>/blobs/sha256/<64-hex>. */
    DIR *bdp = opendir(store->blobs_sha256_dir);
    if (bdp) {
        struct dirent *de;
        while ((de = readdir(bdp)) != NULL) {
            if (de->d_name[0] == '.') continue;
            if (strlen(de->d_name) != 64u || !upload_is_lower_hex(de->d_name, 64u)) continue;

            char full[TRIPI_UPLOAD_MAX_PATH_LEN];
            int pn = snprintf(full, sizeof(full), "%s/%s", store->blobs_sha256_dir, de->d_name);
            if (pn <= 0 || (size_t)pn >= sizeof(full)) continue;

            struct stat sb;
            if (lstat(full, &sb) != 0 || S_ISLNK(sb.st_mode) || !S_ISREG(sb.st_mode) ||
                sb.st_size < 0) {
                continue;
            }
            uint64_t fsz = (uint64_t)sb.st_size;
            uint64_t tmp = 0u;
            store->global_used_bytes = upload_u64_add(store->global_used_bytes, fsz, &tmp)
                                     ? tmp : UINT64_MAX;
            store->ns_state[TRIPI_UPLOAD_NS_MODEL_BLOB].used_bytes =
                upload_u64_add(store->ns_state[TRIPI_UPLOAD_NS_MODEL_BLOB].used_bytes, fsz, &tmp)
                ? tmp : UINT64_MAX;
            store->ns_state[TRIPI_UPLOAD_NS_MODEL_BLOB].object_count++;

            if (upload_ensure_catalog_capacity_locked(store) == 0) {
                UploadCatalogEntry *slot = upload_find_free_catalog_slot_locked(store);
                if (slot) {
                    memset(slot, 0, sizeof(*slot));
                    slot->in_use = true;
                    slot->obj.ns = TRIPI_UPLOAD_NS_MODEL_BLOB;
                    (void)snprintf(slot->obj.object_id, sizeof(slot->obj.object_id),
                                   "sha256:%.64s", de->d_name);
                    memcpy(slot->obj.sha256_hex, de->d_name, TRIPI_SHA256_HEX);
                    (void)snprintf(slot->obj.final_path, sizeof(slot->obj.final_path), "%s", full);
                    slot->obj.size_bytes = fsz;
                    slot->obj.created_mono = now;
                    slot->obj.expires_mono = 0.0;
                    store->catalog_used++;
                }
            }
        }
        closedir(bdp);
    }

    /* 2. Scan committed PRIVATE_ARTIFACT objects under
     *    <storage_root>/artifacts/<16-hex-thash>/file_<32-hex>.bin. */
    const TriPiUploadNsPolicy *apol = &store->ns_policy[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT];
    DIR *adp = opendir(store->ns_dir[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT]);
    if (adp) {
        struct dirent *de;
        while ((de = readdir(adp)) != NULL) {
            if (de->d_name[0] == '.') continue;
            if (strlen(de->d_name) != 16u || !upload_is_lower_hex(de->d_name, 16u)) continue;

            char tdir[TRIPI_UPLOAD_MAX_PATH_LEN];
            int dn = snprintf(tdir, sizeof(tdir), "%s/%s",
                              store->ns_dir[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT], de->d_name);
            if (dn <= 0 || (size_t)dn >= sizeof(tdir)) continue;

            struct stat tsb;
            if (lstat(tdir, &tsb) != 0 || S_ISLNK(tsb.st_mode) || !S_ISDIR(tsb.st_mode)) {
                continue;
            }

            DIR *tdp = opendir(tdir);
            if (!tdp) continue;
            uint64_t tenant_bytes = 0u;
            struct dirent *fe;
            while ((fe = readdir(tdp)) != NULL) {
                if (fe->d_name[0] == '.') continue;
                size_t flen = strlen(fe->d_name);
                if (flen != 41u ||
                    strncmp(fe->d_name, "file_", 5u) != 0 ||
                    strcmp(fe->d_name + 37u, ".bin") != 0 ||
                    !upload_is_lower_hex(fe->d_name + 5u, 32u)) {
                    continue;
                }

                char fpath[TRIPI_UPLOAD_MAX_PATH_LEN];
                int fn = snprintf(fpath, sizeof(fpath), "%s/%s", tdir, fe->d_name);
                if (fn <= 0 || (size_t)fn >= sizeof(fpath)) continue;

                struct stat fsb;
                if (lstat(fpath, &fsb) != 0 || S_ISLNK(fsb.st_mode) || !S_ISREG(fsb.st_mode) ||
                    fsb.st_size < 0) {
                    continue;
                }
                uint64_t fsz = (uint64_t)fsb.st_size;
                uint64_t tmp = 0u;
                tenant_bytes = upload_u64_add(tenant_bytes, fsz, &tmp) ? tmp : UINT64_MAX;
                store->global_used_bytes = upload_u64_add(store->global_used_bytes, fsz, &tmp)
                                         ? tmp : UINT64_MAX;
                store->ns_state[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].used_bytes =
                    upload_u64_add(store->ns_state[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].used_bytes,
                                   fsz, &tmp) ? tmp : UINT64_MAX;
                store->ns_state[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].object_count++;

                if (upload_ensure_catalog_capacity_locked(store) == 0) {
                    UploadCatalogEntry *slot = upload_find_free_catalog_slot_locked(store);
                    if (slot) {
                        memset(slot, 0, sizeof(*slot));
                        slot->in_use = true;
                        memcpy(slot->tenant_hash, de->d_name, 17u);
                        slot->obj.ns = TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT;
                        (void)snprintf(slot->obj.object_id, sizeof(slot->obj.object_id),
                                       "%.37s", fe->d_name);
                        (void)snprintf(slot->obj.final_path, sizeof(slot->obj.final_path),
                                       "%s", fpath);
                        slot->obj.size_bytes = fsz;
                        slot->obj.created_mono = now;
                        slot->obj.expires_mono = (apol->ttl_sec > 0.0) ? (now + apol->ttl_sec) : 0.0;
                        store->catalog_used++;
                    }
                }
            }
            closedir(tdp);

            if (tenant_bytes > 0u) {
                UploadTenantQuota *tq = upload_find_tenant_by_hash_locked(store, de->d_name, true);
                if (tq) {
                    uint64_t tmp = 0u;
                    tq->used_bytes = upload_u64_add(tq->used_bytes, tenant_bytes, &tmp)
                                   ? tmp : UINT64_MAX;
                }
            }
        }
        closedir(adp);
    }
}

/* ============================================================================
 * Store Creation, Destruction, Orphan Sweep & Object Management
 * ============================================================================ */

TriPiUploadStore *tripi_upload_store_create(const TriPiUploadConfig *cfg,
                                            TriPiUploadError *out_err,
                                            char *err_buf, size_t err_cap) {
    if (out_err) *out_err = TRIPI_UPLOAD_OK;
    if (!cfg || !cfg->storage_root || cfg->storage_root[0] == '\0') {
        if (out_err) *out_err = TRIPI_UPLOAD_ERR_INVALID_ARG;
        upload_set_err(err_buf, err_cap, "upload store requires non-empty storage_root");
        return NULL;
    }
    size_t root_len = strlen(cfg->storage_root);
    if (root_len > TRIPI_UPLOAD_MAX_PATH_LEN - 96u) {
        if (out_err) *out_err = TRIPI_UPLOAD_ERR_INVALID_ARG;
        upload_set_err(err_buf, err_cap, "upload storage_root path too long");
        return NULL;
    }

    TriPiUploadStore *store = (TriPiUploadStore *)calloc(1u, sizeof(*store));
    if (!store) {
        if (out_err) *out_err = TRIPI_UPLOAD_ERR_OOM;
        upload_set_err(err_buf, err_cap, "out of memory allocating upload store");
        return NULL;
    }
    if (pthread_mutex_init(&store->mu, NULL) != 0) {
        free(store);
        if (out_err) *out_err = TRIPI_UPLOAD_ERR_OOM;
        upload_set_err(err_buf, err_cap, "failed to initialize upload store mutex");
        return NULL;
    }

    memcpy(store->storage_root, cfg->storage_root, root_len + 1u);
    int pn0 = snprintf(store->ns_dir[TRIPI_UPLOAD_NS_MODEL_BLOB],
                       sizeof(store->ns_dir[0]), "%.*s/blobs", (int)root_len, store->storage_root);
    int pn1 = snprintf(store->ns_tmp_dir[TRIPI_UPLOAD_NS_MODEL_BLOB],
                       sizeof(store->ns_tmp_dir[0]), "%.*s/blobs/.tmp", (int)root_len, store->storage_root);
    int pn2 = snprintf(store->blobs_sha256_dir,
                       sizeof(store->blobs_sha256_dir), "%.*s/blobs/sha256", (int)root_len, store->storage_root);
    int pn3 = snprintf(store->ns_dir[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT],
                       sizeof(store->ns_dir[1]), "%.*s/artifacts", (int)root_len, store->storage_root);
    int pn4 = snprintf(store->ns_tmp_dir[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT],
                       sizeof(store->ns_tmp_dir[1]), "%.*s/artifacts/.tmp", (int)root_len, store->storage_root);
    if (pn0 < 0 || (size_t)pn0 >= sizeof(store->ns_dir[0]) ||
        pn1 < 0 || (size_t)pn1 >= sizeof(store->ns_tmp_dir[0]) ||
        pn2 < 0 || (size_t)pn2 >= sizeof(store->blobs_sha256_dir) ||
        pn3 < 0 || (size_t)pn3 >= sizeof(store->ns_dir[1]) ||
        pn4 < 0 || (size_t)pn4 >= sizeof(store->ns_tmp_dir[1])) {
        pthread_mutex_destroy(&store->mu);
        free(store);
        if (out_err) *out_err = TRIPI_UPLOAD_ERR_INVALID_ARG;
        upload_set_err(err_buf, err_cap, "upload storage path overflow");
        return NULL;
    }

    store->global_quota_bytes = cfg->global_quota_bytes;
    store->min_free_disk_bytes = cfg->min_free_disk_bytes;
    store->chunk_reserve_step_bytes = cfg->chunk_reserve_step_bytes
                                    ? cfg->chunk_reserve_step_bytes
                                    : TRIPI_UPLOAD_DEFAULT_CHUNK_RESERVE;
    store->max_concurrent_uploads = cfg->max_concurrent_uploads
                                  ? cfg->max_concurrent_uploads
                                  : TRIPI_UPLOAD_MAX_CONCURRENT_DEFAULT;
    if (store->max_concurrent_uploads > TRIPI_UPLOAD_MAX_CONCURRENT_CAP) {
        store->max_concurrent_uploads = TRIPI_UPLOAD_MAX_CONCURRENT_CAP;
    }
    store->max_objects = cfg->max_objects ? cfg->max_objects : TRIPI_UPLOAD_MAX_OBJECTS_DEFAULT;
    store->admin_enabled = cfg->admin_enabled;
    store->sync_on_commit = cfg->sync_on_commit;
    store->hooks = cfg->hooks;
    store->next_seq = 1u;

    for (int i = 0; i < TRIPI_UPLOAD_NS_COUNT; i++) {
        store->ns_policy[i] = cfg->ns_policy[i];
        if (store->ns_policy[i].default_deadline_ms == 0u) {
            store->ns_policy[i].default_deadline_ms = TRIPI_UPLOAD_DEFAULT_DEADLINE_MS;
        }
    }

    store->active_tmps_cap = (size_t)store->max_concurrent_uploads;
    store->active_tmps = (UploadActiveTmp *)calloc(store->active_tmps_cap, sizeof(UploadActiveTmp));
    if (!store->active_tmps) {
        pthread_mutex_destroy(&store->mu);
        free(store);
        if (out_err) *out_err = TRIPI_UPLOAD_ERR_OOM;
        upload_set_err(err_buf, err_cap, "out of memory allocating active tmp table");
        return NULL;
    }

    /* Create isolated storage directories (refusing symlinks). */
    if (upload_ensure_dir(store->storage_root) != 0 ||
        upload_ensure_dir(store->ns_dir[TRIPI_UPLOAD_NS_MODEL_BLOB]) != 0 ||
        upload_ensure_dir(store->ns_tmp_dir[TRIPI_UPLOAD_NS_MODEL_BLOB]) != 0 ||
        upload_ensure_dir(store->blobs_sha256_dir) != 0 ||
        upload_ensure_dir(store->ns_dir[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT]) != 0 ||
        upload_ensure_dir(store->ns_tmp_dir[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT]) != 0) {
        int saved = errno;
        free(store->active_tmps);
        pthread_mutex_destroy(&store->mu);
        free(store);
        if (out_err) *out_err = TRIPI_UPLOAD_ERR_IO;
        upload_set_err(err_buf, err_cap, "failed creating upload storage dirs under '%s': %s",
                       cfg->storage_root, strerror(saved));
        return NULL;
    }

    /* Restore global, namespace, and per-tenant disk quota usage from persisted objects. */
    upload_scan_persisted_objects_locked(store);

    return store;
}

void tripi_upload_store_destroy(TriPiUploadStore *store) {
    if (!store) return;
    free(store->catalog);
    free(store->active_tmps);
    pthread_mutex_destroy(&store->mu);
    free(store);
}

TriPiUploadError tripi_upload_sweep_orphans(TriPiUploadStore *store,
                                            TriPiUploadSweepStats *out_stats) {
    if (!store) return TRIPI_UPLOAD_ERR_INVALID_ARG;
    TriPiUploadSweepStats st;
    memset(&st, 0, sizeof(st));

    for (int ns = 0; ns < TRIPI_UPLOAD_NS_COUNT; ns++) {
        DIR *dp = opendir(store->ns_tmp_dir[ns]);
        if (!dp) {
            st.errors++;
            continue;
        }
        struct dirent *de;
        while ((de = readdir(dp)) != NULL) {
            if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;

            pthread_mutex_lock(&store->mu);
            bool active = upload_is_active_tmp_locked(store, de->d_name);
            pthread_mutex_unlock(&store->mu);
            if (active) {
                st.active_skipped++;
                continue;
            }

            char full[TRIPI_UPLOAD_MAX_PATH_LEN];
            int n = snprintf(full, sizeof(full), "%s/%s", store->ns_tmp_dir[ns], de->d_name);
            if (n <= 0 || (size_t)n >= sizeof(full)) {
                st.errors++;
                continue;
            }

            struct stat sb;
            uint64_t fsz = 0u;
            if (lstat(full, &sb) == 0 && S_ISREG(sb.st_mode) && sb.st_size > 0) {
                fsz = (uint64_t)sb.st_size;
            }
            if (unlink(full) == 0) {
                st.orphans_removed++;
                st.orphan_bytes_reclaimed += fsz;
            } else if (errno != ENOENT) {
                st.errors++;
            }
        }
        closedir(dp);
    }

    pthread_mutex_lock(&store->mu);
    store->total_orphans_swept += st.orphans_removed;
    pthread_mutex_unlock(&store->mu);

    if (out_stats) *out_stats = st;
    return st.errors ? TRIPI_UPLOAD_ERR_IO : TRIPI_UPLOAD_OK;
}

void tripi_upload_store_get_stats(TriPiUploadStore *store, TriPiUploadStoreStats *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!store) return;
    pthread_mutex_lock(&store->mu);
    out->global_quota_bytes      = store->global_quota_bytes;
    out->global_used_bytes       = store->global_used_bytes;
    out->global_reserved_bytes   = store->global_reserved_bytes;
    out->active_uploads          = store->active_uploads;
    for (int i = 0; i < TRIPI_UPLOAD_NS_COUNT; i++) {
        out->ns_used_bytes[i]     = store->ns_state[i].used_bytes;
        out->ns_reserved_bytes[i] = store->ns_state[i].reserved_bytes;
        out->ns_object_count[i]   = store->ns_state[i].object_count;
        out->ns_active_uploads[i] = store->ns_state[i].active_uploads;
    }
    out->total_commits           = store->total_commits;
    out->total_aborts            = store->total_aborts;
    out->total_preflight_rejects = store->total_preflight_rejects;
    out->total_orphans_swept     = store->total_orphans_swept;
    pthread_mutex_unlock(&store->mu);
}

int tripi_upload_store_get_tenant_usage(TriPiUploadStore *store, const char *tenant_id,
                                        uint64_t *out_used, uint64_t *out_reserved,
                                        uint32_t *out_active) {
    if (!store || !tenant_id || tenant_id[0] == '\0') return -1;
    pthread_mutex_lock(&store->mu);
    UploadTenantQuota *tq = upload_find_or_add_tenant_locked(store, tenant_id, false);
    if (!tq) {
        pthread_mutex_unlock(&store->mu);
        if (out_used) *out_used = 0u;
        if (out_reserved) *out_reserved = 0u;
        if (out_active) *out_active = 0u;
        return -1;
    }
    if (out_used) *out_used = tq->used_bytes;
    if (out_reserved) *out_reserved = tq->reserved_bytes;
    if (out_active) *out_active = tq->active_uploads;
    pthread_mutex_unlock(&store->mu);
    return 0;
}

/* ============================================================================
 * Namespace Authorization Checks
 * ============================================================================ */

static TriPiUploadError upload_check_auth(const TriPiUploadStore *store,
                                          TriPiUploadNamespace ns,
                                          const TriPiAuthPrincipal *p,
                                          bool is_mutation,
                                          char *out_tenant, size_t out_tenant_cap,
                                          char *err_buf, size_t err_cap) {
    if (!p) {
        upload_set_err(err_buf, err_cap, "authentication required for upload");
        return TRIPI_UPLOAD_ERR_UNAUTHENTICATED;
    }
    const TriPiUploadNsPolicy *pol = &store->ns_policy[ns];

    if (ns == TRIPI_UPLOAD_NS_MODEL_BLOB) {
        if (is_mutation && !store->admin_enabled) {
            upload_set_err(err_buf, err_cap, "model blob administration is disabled");
            return TRIPI_UPLOAD_ERR_BUSY; /* HTTP 503 matches H2 admin-disabled matrix */
        }
        if (p->mode == TRIPI_AUTH_MODE_SCOPED) {
            if (!p->authenticated) {
                upload_set_err(err_buf, err_cap, "unauthenticated model blob access");
                return TRIPI_UPLOAD_ERR_UNAUTHENTICATED;
            }
            if ((p->scopes & TRIPI_AUTH_SCOPE_ADMIN) == 0u) {
                upload_set_err(err_buf, err_cap, "admin scope required for model blob operations");
                return TRIPI_UPLOAD_ERR_FORBIDDEN;
            }
        } else if (p->mode == TRIPI_AUTH_MODE_LEGACY_KEY) {
            /* Legacy single API key NEVER elevates to model blob admin mutation (H2 rule). */
            if (!p->authenticated) {
                upload_set_err(err_buf, err_cap, "invalid credentials");
                return TRIPI_UPLOAD_ERR_UNAUTHENTICATED;
            }
            if (is_mutation) {
                upload_set_err(err_buf, err_cap,
                               "legacy api-key cannot perform admin model blob mutations");
                return TRIPI_UPLOAD_ERR_FORBIDDEN;
            }
        } else {
            /* TRIPI_AUTH_MODE_NONE: fail-closed unless explicitly enabled for local dev. */
            if (is_mutation && !pol->allow_unscoped_local) {
                upload_set_err(err_buf, err_cap,
                               "scoped admin authentication required for model blob uploads");
                return TRIPI_UPLOAD_ERR_FORBIDDEN;
            }
        }
        if (out_tenant && out_tenant_cap > 0u) {
            const char *tid = p->tenant_id[0] ? p->tenant_id : "admin";
            (void)snprintf(out_tenant, out_tenant_cap, "%s", tid);
        }
        return TRIPI_UPLOAD_OK;
    }

    /* TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT */
    if (p->mode == TRIPI_AUTH_MODE_SCOPED) {
        if (!p->authenticated) {
            upload_set_err(err_buf, err_cap, "authentication required for private artifact upload");
            return TRIPI_UPLOAD_ERR_UNAUTHENTICATED;
        }
        if ((p->scopes & (TRIPI_AUTH_SCOPE_INFERENCE | TRIPI_AUTH_SCOPE_ADMIN)) == 0u) {
            upload_set_err(err_buf, err_cap, "insufficient scope for private artifact access");
            return TRIPI_UPLOAD_ERR_FORBIDDEN;
        }
        if (!tripi_auth_tenant_id_valid(p->tenant_id, strlen(p->tenant_id))) {
            upload_set_err(err_buf, err_cap, "valid authenticated tenant_id required");
            return TRIPI_UPLOAD_ERR_FORBIDDEN;
        }
        if (out_tenant && out_tenant_cap > 0u) {
            (void)snprintf(out_tenant, out_tenant_cap, "%s", p->tenant_id);
        }
        return TRIPI_UPLOAD_OK;
    }

    if (p->mode == TRIPI_AUTH_MODE_LEGACY_KEY) {
        if (!p->authenticated) {
            upload_set_err(err_buf, err_cap, "authentication required");
            return TRIPI_UPLOAD_ERR_UNAUTHENTICATED;
        }
    } else if (!pol->allow_unscoped_local) {
        upload_set_err(err_buf, err_cap, "authentication required for private artifacts");
        return TRIPI_UPLOAD_ERR_UNAUTHENTICATED;
    }

    const char *tid = p->tenant_id[0] ? p->tenant_id : "default";
    if (!tripi_auth_tenant_id_valid(tid, strlen(tid))) {
        upload_set_err(err_buf, err_cap, "invalid tenant identifier");
        return TRIPI_UPLOAD_ERR_FORBIDDEN;
    }
    if (out_tenant && out_tenant_cap > 0u) {
        (void)snprintf(out_tenant, out_tenant_cap, "%s", tid);
    }
    return TRIPI_UPLOAD_OK;
}

TriPiUploadError tripi_upload_lookup_object(TriPiUploadStore *store,
                                            TriPiUploadNamespace ns,
                                            const TriPiAuthPrincipal *principal,
                                            const char *object_id,
                                            TriPiUploadObject *out_obj) {
    if (!store || !object_id || object_id[0] == '\0' || ns >= TRIPI_UPLOAD_NS_COUNT) {
        return TRIPI_UPLOAD_ERR_INVALID_ARG;
    }
    char tenant[TRIPI_AUTH_TENANT_MAX_LEN + 1u];
    TriPiUploadError aerr = upload_check_auth(store, ns, principal, false,
                                              tenant, sizeof(tenant), NULL, 0u);
    if (aerr != TRIPI_UPLOAD_OK) return aerr;

    double now = upload_now_sec(store);
    pthread_mutex_lock(&store->mu);
    UploadCatalogEntry *ent = upload_find_object_locked(store, ns, object_id);
    if (!ent) {
        pthread_mutex_unlock(&store->mu);
        return TRIPI_UPLOAD_ERR_NOT_FOUND;
    }
    if (ns == TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT) {
        bool is_admin = (principal->mode == TRIPI_AUTH_MODE_SCOPED &&
                         principal->authenticated &&
                         (principal->scopes & TRIPI_AUTH_SCOPE_ADMIN) != 0u);
        bool owner_match = false;
        if (ent->obj.tenant_id[0] != '\0') {
            owner_match = (strcmp(ent->obj.tenant_id, tenant) == 0);
        } else if (ent->tenant_hash[0] != '\0') {
            char caller_thash[17];
            upload_tenant_dir_hash(tenant, caller_thash);
            owner_match = (strcmp(ent->tenant_hash, caller_thash) == 0);
            if (owner_match) {
                (void)snprintf(ent->obj.tenant_id, sizeof(ent->obj.tenant_id), "%s", tenant);
            }
        }
        if (!is_admin && !owner_match) {
            pthread_mutex_unlock(&store->mu);
            return TRIPI_UPLOAD_ERR_FORBIDDEN;
        }
        if (ent->obj.expires_mono > 0.0 && now >= ent->obj.expires_mono) {
            pthread_mutex_unlock(&store->mu);
            return TRIPI_UPLOAD_ERR_NOT_FOUND;
        }
    }
    if (out_obj) *out_obj = ent->obj;
    pthread_mutex_unlock(&store->mu);
    return TRIPI_UPLOAD_OK;
}

TriPiUploadError tripi_upload_delete_object(TriPiUploadStore *store,
                                            TriPiUploadNamespace ns,
                                            const TriPiAuthPrincipal *principal,
                                            const char *object_id,
                                            char *err_buf, size_t err_cap) {
    if (!store || !object_id || object_id[0] == '\0' || ns >= TRIPI_UPLOAD_NS_COUNT) {
        upload_set_err(err_buf, err_cap, "invalid delete arguments");
        return TRIPI_UPLOAD_ERR_INVALID_ARG;
    }
    char tenant[TRIPI_AUTH_TENANT_MAX_LEN + 1u];
    TriPiUploadError aerr = upload_check_auth(store, ns, principal, true,
                                              tenant, sizeof(tenant), err_buf, err_cap);
    if (aerr != TRIPI_UPLOAD_OK) return aerr;

    char path_to_unlink[TRIPI_UPLOAD_MAX_PATH_LEN];
    path_to_unlink[0] = '\0';

    pthread_mutex_lock(&store->mu);
    UploadCatalogEntry *ent = upload_find_object_locked(store, ns, object_id);
    if (!ent) {
        pthread_mutex_unlock(&store->mu);
        upload_set_err(err_buf, err_cap, "object not found");
        return TRIPI_UPLOAD_ERR_NOT_FOUND;
    }
    if (ns == TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT) {
        bool is_admin = (principal->mode == TRIPI_AUTH_MODE_SCOPED &&
                         principal->authenticated &&
                         (principal->scopes & TRIPI_AUTH_SCOPE_ADMIN) != 0u);
        bool owner_match = false;
        if (ent->obj.tenant_id[0] != '\0') {
            owner_match = (strcmp(ent->obj.tenant_id, tenant) == 0);
        } else if (ent->tenant_hash[0] != '\0') {
            char caller_thash[17];
            upload_tenant_dir_hash(tenant, caller_thash);
            owner_match = (strcmp(ent->tenant_hash, caller_thash) == 0);
        }
        if (!is_admin && !owner_match) {
            pthread_mutex_unlock(&store->mu);
            upload_set_err(err_buf, err_cap, "cannot delete another tenant's private artifact");
            return TRIPI_UPLOAD_ERR_FORBIDDEN;
        }
    }
    if (ent->obj.refcount > 0u) {
        pthread_mutex_unlock(&store->mu);
        upload_set_err(err_buf, err_cap, "object is pinned by active lease(s)");
        return TRIPI_UPLOAD_ERR_CONFLICT;
    }

    uint64_t sz = ent->obj.size_bytes;
    char obj_tenant[TRIPI_AUTH_TENANT_MAX_LEN + 1u];
    char obj_thash[17];
    (void)snprintf(obj_tenant, sizeof(obj_tenant), "%s", ent->obj.tenant_id);
    (void)snprintf(obj_thash, sizeof(obj_thash), "%s", ent->tenant_hash);
    (void)snprintf(path_to_unlink, sizeof(path_to_unlink), "%s", ent->obj.final_path);

    ent->in_use = false;
    if (store->catalog_used > 0u) store->catalog_used--;
    if (store->global_used_bytes >= sz) store->global_used_bytes -= sz;
    else store->global_used_bytes = 0u;
    if (store->ns_state[ns].used_bytes >= sz) store->ns_state[ns].used_bytes -= sz;
    else store->ns_state[ns].used_bytes = 0u;
    if (store->ns_state[ns].object_count > 0u) store->ns_state[ns].object_count--;
    if (ns == TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT) {
        UploadTenantQuota *tq = obj_tenant[0] != '\0'
                              ? upload_find_or_add_tenant_locked(store, obj_tenant, false)
                              : (obj_thash[0] != '\0'
                                     ? upload_find_tenant_by_hash_locked(store, obj_thash, false)
                                     : NULL);
        if (tq) {
            if (tq->used_bytes >= sz) tq->used_bytes -= sz;
            else tq->used_bytes = 0u;
        }
    }
    pthread_mutex_unlock(&store->mu);

    if (path_to_unlink[0] != '\0') {
        if (unlink(path_to_unlink) != 0 && errno != ENOENT) {
            upload_set_err(err_buf, err_cap, "unlink failed: %s", strerror(errno));
            return TRIPI_UPLOAD_ERR_IO;
        }
    }
    return TRIPI_UPLOAD_OK;
}

TriPiUploadError tripi_upload_pin_object(TriPiUploadStore *store,
                                         TriPiUploadNamespace ns,
                                         const char *object_id) {
    if (!store || !object_id || ns >= TRIPI_UPLOAD_NS_COUNT) return TRIPI_UPLOAD_ERR_INVALID_ARG;
    pthread_mutex_lock(&store->mu);
    UploadCatalogEntry *ent = upload_find_object_locked(store, ns, object_id);
    if (!ent) {
        pthread_mutex_unlock(&store->mu);
        return TRIPI_UPLOAD_ERR_NOT_FOUND;
    }
    ent->obj.refcount++;
    pthread_mutex_unlock(&store->mu);
    return TRIPI_UPLOAD_OK;
}

TriPiUploadError tripi_upload_unpin_object(TriPiUploadStore *store,
                                           TriPiUploadNamespace ns,
                                           const char *object_id) {
    if (!store || !object_id || ns >= TRIPI_UPLOAD_NS_COUNT) return TRIPI_UPLOAD_ERR_INVALID_ARG;
    pthread_mutex_lock(&store->mu);
    UploadCatalogEntry *ent = upload_find_object_locked(store, ns, object_id);
    if (!ent) {
        pthread_mutex_unlock(&store->mu);
        return TRIPI_UPLOAD_ERR_NOT_FOUND;
    }
    if (ent->obj.refcount > 0u) ent->obj.refcount--;
    pthread_mutex_unlock(&store->mu);
    return TRIPI_UPLOAD_OK;
}

uint32_t tripi_upload_expire_artifacts(TriPiUploadStore *store) {
    if (!store) return 0u;
    double now = upload_now_sec(store);
    uint32_t expired = 0u;

    /* Collect expired unpinned PRIVATE_ARTIFACT paths under lock, unlink outside lock. */
    char paths[64][TRIPI_UPLOAD_MAX_PATH_LEN];
    size_t n_paths = 0u;

    for (;;) {
        n_paths = 0u;
        pthread_mutex_lock(&store->mu);
        for (size_t i = 0u; i < store->catalog_cap && n_paths < 64u; i++) {
            UploadCatalogEntry *ent = &store->catalog[i];
            if (!ent->in_use) continue;
            if (ent->obj.ns != TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT) continue;
            if (ent->obj.refcount > 0u) continue;
            if (ent->obj.expires_mono <= 0.0 || now < ent->obj.expires_mono) continue;

            uint64_t sz = ent->obj.size_bytes;
            (void)snprintf(paths[n_paths], sizeof(paths[0]), "%s", ent->obj.final_path);
            n_paths++;

            if (store->global_used_bytes >= sz) store->global_used_bytes -= sz;
            else store->global_used_bytes = 0u;
            if (store->ns_state[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].used_bytes >= sz) {
                store->ns_state[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].used_bytes -= sz;
            } else {
                store->ns_state[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].used_bytes = 0u;
            }
            if (store->ns_state[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].object_count > 0u) {
                store->ns_state[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].object_count--;
            }
            UploadTenantQuota *tq = ent->obj.tenant_id[0] != '\0'
                                  ? upload_find_or_add_tenant_locked(store, ent->obj.tenant_id, false)
                                  : (ent->tenant_hash[0] != '\0'
                                         ? upload_find_tenant_by_hash_locked(store, ent->tenant_hash, false)
                                         : NULL);
            if (tq) {
                if (tq->used_bytes >= sz) tq->used_bytes -= sz;
                else tq->used_bytes = 0u;
            }
            ent->in_use = false;
            if (store->catalog_used > 0u) store->catalog_used--;
            expired++;
        }
        pthread_mutex_unlock(&store->mu);

        for (size_t i = 0u; i < n_paths; i++) {
            if (paths[i][0] != '\0') (void)unlink(paths[i]);
        }
        if (n_paths < 64u) break;
    }
    return expired;
}

/* ============================================================================
 * Internal Session Cleanup & Flush Helpers
 * ============================================================================ */

static void upload_session_cleanup_fail(TriPiUploadSession *s, TriPiUploadError err,
                                        bool is_explicit_abort) {
    if (!s) return;
    if (s->state == UPLOAD_SESS_COMMITTED) return;

    if (s->fd >= 0) {
        (void)close(s->fd);
        s->fd = -1;
    }
    if (s->tmp_path[0] != '\0') {
        (void)unlink(s->tmp_path);
    }

    if (s->store) {
        pthread_mutex_lock(&s->store->mu);
        if (s->active_tmp_slot >= 0) {
            upload_unregister_active_tmp_locked(s->store, s->active_tmp_slot);
            s->active_tmp_slot = -1;
        }
        if (s->quota_held) {
            upload_release_reservation_locked(s->store, s->ns, s->tenant_id,
                                              s->reserved_bytes, true);
            s->reserved_bytes = 0u;
            s->quota_held = false;
            s->store->total_aborts++;
        }
        pthread_mutex_unlock(&s->store->mu);
    }

    s->write_buf_len = 0u;
    s->last_err = err;
    s->state = is_explicit_abort ? UPLOAD_SESS_ABORTED : UPLOAD_SESS_FAILED;
}

static TriPiUploadError upload_flush_bytes(TriPiUploadSession *s,
                                           const uint8_t *data, size_t len,
                                           char *err_buf, size_t err_cap) {
    if (len == 0u) return TRIPI_UPLOAD_OK;

    if (s->store->hooks.on_flush_fn) {
        int hook_rc = s->store->hooks.on_flush_fn(s->written_bytes, len, s->store->hooks.ctx);
        if (hook_rc < 0) {
            /* Logical sink mode for multi-GB test without filling tmpfs. */
            s->written_bytes += (uint64_t)len;
            return TRIPI_UPLOAD_OK;
        }
        if (hook_rc > 0) {
            if (hook_rc == ENOSPC || hook_rc == EDQUOT) {
                upload_set_err(err_buf, err_cap, "disk full during upload write (%s)",
                               strerror(hook_rc));
                return TRIPI_UPLOAD_ERR_DISK_FULL;
            }
            upload_set_err(err_buf, err_cap, "I/O error during upload write (%s)",
                           strerror(hook_rc));
            return TRIPI_UPLOAD_ERR_IO;
        }
    }

    size_t off = 0u;
    while (off < len) {
        ssize_t w = write(s->fd, data + off, len - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            if (errno == ENOSPC || errno == EDQUOT) {
                upload_set_err(err_buf, err_cap, "disk full during upload write: %s",
                               strerror(errno));
                return TRIPI_UPLOAD_ERR_DISK_FULL;
            }
            upload_set_err(err_buf, err_cap, "write failed during upload: %s",
                           strerror(errno));
            return TRIPI_UPLOAD_ERR_IO;
        }
        if (w == 0) {
            upload_set_err(err_buf, err_cap, "unexpected zero-byte write during upload");
            return TRIPI_UPLOAD_ERR_IO;
        }
        off += (size_t)w;
        s->written_bytes += (uint64_t)w;
    }
    return TRIPI_UPLOAD_OK;
}

static TriPiUploadError upload_flush_buffer(TriPiUploadSession *s,
                                            char *err_buf, size_t err_cap) {
    if (s->write_buf_len == 0u) return TRIPI_UPLOAD_OK;
    TriPiUploadError rc = upload_flush_bytes(s, s->write_buf, s->write_buf_len, err_buf, err_cap);
    s->write_buf_len = 0u;
    return rc;
}

/* ============================================================================
 * Streaming Session API: Begin -> Write / Feed Chunked -> Commit / Abort
 * ============================================================================ */

TriPiUploadError tripi_upload_begin(TriPiUploadStore *store,
                                    const TriPiUploadRequest *req,
                                    TriPiUploadSession **out_session,
                                    char *err_buf, size_t err_cap) {
    if (out_session) *out_session = NULL;
    if (!store || !req || !out_session || req->ns >= TRIPI_UPLOAD_NS_COUNT ||
        (req->framing != TRIPI_UPLOAD_FRAMING_FIXED &&
         req->framing != TRIPI_UPLOAD_FRAMING_CHUNKED)) {
        upload_set_err(err_buf, err_cap, "invalid upload begin arguments");
        return TRIPI_UPLOAD_ERR_INVALID_ARG;
    }

    /* 1. Pre-flight authorization BEFORE touching disk or accepting payload. */
    char tenant[TRIPI_AUTH_TENANT_MAX_LEN + 1u];
    TriPiUploadError aerr = upload_check_auth(store, req->ns, req->principal, true,
                                              tenant, sizeof(tenant), err_buf, err_cap);
    if (aerr != TRIPI_UPLOAD_OK) {
        pthread_mutex_lock(&store->mu);
        store->total_preflight_rejects++;
        pthread_mutex_unlock(&store->mu);
        return aerr;
    }

    const TriPiUploadNsPolicy *pol = &store->ns_policy[req->ns];

    /* 2. Validate optional metadata (filename, content-type, expected SHA-256). */
    char sanitized_filename[TRIPI_UPLOAD_MAX_FILENAME_LEN + 1u];
    sanitized_filename[0] = '\0';
    if (req->client_filename != NULL) {
        TriPiUploadError ferr = tripi_upload_validate_filename(
            req->client_filename, strlen(req->client_filename),
            sanitized_filename, sizeof(sanitized_filename));
        if (ferr != TRIPI_UPLOAD_OK) {
            pthread_mutex_lock(&store->mu);
            store->total_preflight_rejects++;
            pthread_mutex_unlock(&store->mu);
            upload_set_err(err_buf, err_cap, "invalid client filename metadata");
            return ferr;
        }
    }

    char sanitized_ct[TRIPI_UPLOAD_MAX_CONTENT_TYPE_LEN + 1u];
    sanitized_ct[0] = '\0';
    if (req->content_type != NULL) {
        TriPiUploadError cerr = tripi_upload_validate_content_type(
            req->content_type, strlen(req->content_type),
            sanitized_ct, sizeof(sanitized_ct));
        if (cerr != TRIPI_UPLOAD_OK) {
            pthread_mutex_lock(&store->mu);
            store->total_preflight_rejects++;
            pthread_mutex_unlock(&store->mu);
            upload_set_err(err_buf, err_cap, "invalid content-type metadata");
            return cerr;
        }
    }

    bool has_sha = false;
    uint8_t exp_sha_bytes[TRIPI_SHA256_BYTES];
    char exp_sha_hex[TRIPI_SHA256_HEX];
    memset(exp_sha_bytes, 0, sizeof(exp_sha_bytes));
    exp_sha_hex[0] = '\0';
    if (req->expected_sha256 != NULL && req->expected_sha256[0] != '\0') {
        TriPiUploadError derr = tripi_upload_parse_digest(
            req->expected_sha256, strlen(req->expected_sha256),
            exp_sha_bytes, exp_sha_hex);
        if (derr != TRIPI_UPLOAD_OK) {
            pthread_mutex_lock(&store->mu);
            store->total_preflight_rejects++;
            pthread_mutex_unlock(&store->mu);
            upload_set_err(err_buf, err_cap, "malformed expected SHA-256 digest");
            return derr;
        }
        has_sha = true;
    } else if (pol->require_expected_sha256) {
        pthread_mutex_lock(&store->mu);
        store->total_preflight_rejects++;
        pthread_mutex_unlock(&store->mu);
        upload_set_err(err_buf, err_cap, "expected SHA-256 digest is required for this namespace");
        return TRIPI_UPLOAD_ERR_INVALID_ARG;
    }

    /* 3. Pre-flight declared/expected size ceiling check (HTTP 413). */
    bool has_exp_size = (req->framing == TRIPI_UPLOAD_FRAMING_FIXED) || req->has_expected_size;
    uint64_t exp_size = has_exp_size ? req->declared_size : 0u;
    if (has_exp_size && exp_size > pol->max_object_bytes) {
        pthread_mutex_lock(&store->mu);
        store->total_preflight_rejects++;
        pthread_mutex_unlock(&store->mu);
        upload_set_err(err_buf, err_cap,
                       "declared upload size %" PRIu64 " exceeds namespace limit %" PRIu64,
                       exp_size, pol->max_object_bytes);
        return TRIPI_UPLOAD_ERR_TOO_LARGE;
    }

    /* Compute initial atomic disk reservation. */
    uint64_t initial_reserve = 0u;
    if (has_exp_size) {
        initial_reserve = exp_size;
    } else {
        /* For unknown-length chunked uploads, reserve initial bounded step
         * clamped to policy limits; fail closed if zero quota headroom exists. */
        uint64_t step = store->chunk_reserve_step_bytes;
        if (step > pol->max_object_bytes) step = pol->max_object_bytes;
        if (step > pol->quota_bytes) step = pol->quota_bytes;
        if (req->ns == TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT &&
            pol->per_tenant_quota_bytes > 0u && step > pol->per_tenant_quota_bytes) {
            step = pol->per_tenant_quota_bytes;
        }
        initial_reserve = step;
    }

    /* 4. Optional real filesystem free-space floor check BEFORE allocating temp file. */
    if (store->min_free_disk_bytes > 0u || store->hooks.disk_free_fn != NULL) {
        uint64_t avail = 0u;
        if (upload_probe_disk_free(store, store->ns_tmp_dir[req->ns], &avail) == 0) {
            uint64_t need = 0u;
            if (!upload_u64_add(initial_reserve, store->min_free_disk_bytes, &need) ||
                avail < need) {
                pthread_mutex_lock(&store->mu);
                store->total_preflight_rejects++;
                pthread_mutex_unlock(&store->mu);
                upload_set_err(err_buf, err_cap,
                               "insufficient free disk space (avail=%" PRIu64 ", need=%" PRIu64 ")",
                               avail, need);
                return TRIPI_UPLOAD_ERR_DISK_FULL;
            }
        }
    }

    /* 5. Allocate session handle (fixed O(1) size containing 64 KiB write_buf). */
    TriPiUploadSession *s = (TriPiUploadSession *)calloc(1u, sizeof(*s));
    if (!s) {
        upload_set_err(err_buf, err_cap, "out of memory allocating upload session");
        return TRIPI_UPLOAD_ERR_OOM;
    }
    s->store = store;
    s->state = UPLOAD_SESS_ACTIVE;
    s->last_err = TRIPI_UPLOAD_OK;
    s->ns = req->ns;
    s->framing = req->framing;
    s->fd = -1;
    s->active_tmp_slot = -1;
    (void)snprintf(s->tenant_id, sizeof(s->tenant_id), "%s", tenant);
    (void)snprintf(s->sanitized_filename, sizeof(s->sanitized_filename), "%s", sanitized_filename);
    (void)snprintf(s->content_type, sizeof(s->content_type), "%s", sanitized_ct);
    s->has_expected_size = has_exp_size;
    s->expected_size = exp_size;
    s->has_expected_sha256 = has_sha;
    if (has_sha) {
        memcpy(s->expected_sha256, exp_sha_bytes, TRIPI_SHA256_BYTES);
        memcpy(s->expected_sha256_hex, exp_sha_hex, TRIPI_SHA256_HEX);
    }
    s->max_object_bytes = pol->max_object_bytes;
    s->start_mono = upload_now_sec(store);
    uint32_t dms = req->deadline_ms ? req->deadline_ms : pol->default_deadline_ms;
    s->deadline_mono = s->start_mono + (double)dms * 1e-3;
    s->chunk_state = CHUNK_ST_SIZE_LINE;
    tripi_sha256_init(&s->sha);

    /* Gather 128 bits of CSPRNG entropy before taking store->mu. */
    uint8_t tmp_rnd[16];
    (void)tripi_csprng_bytes(tmp_rnd, sizeof(tmp_rnd));

    /* 6. Atomically reserve quota + concurrency slot + unique opaque temp name under store->mu. */
    pthread_mutex_lock(&store->mu);

    /* If unknown-length chunked and remaining quota is smaller than initial_reserve,
     * try reserving the exact remaining available quota (fail closed if 0). */
    if (!has_exp_size) {
        uint64_t g_used = store->global_used_bytes + store->global_reserved_bytes;
        uint64_t g_rem  = (store->global_quota_bytes > g_used) ? (store->global_quota_bytes - g_used) : 0u;
        uint64_t n_used = store->ns_state[req->ns].used_bytes + store->ns_state[req->ns].reserved_bytes;
        uint64_t n_rem  = (pol->quota_bytes > n_used) ? (pol->quota_bytes - n_used) : 0u;
        uint64_t rem = g_rem < n_rem ? g_rem : n_rem;
        if (req->ns == TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT) {
            UploadTenantQuota *tq = upload_find_or_add_tenant_locked(store, tenant, false);
            uint64_t tlim = pol->per_tenant_quota_bytes ? pol->per_tenant_quota_bytes : pol->quota_bytes;
            uint64_t t_used = tq ? (tq->used_bytes + tq->reserved_bytes) : 0u;
            uint64_t t_rem = (tlim > t_used) ? (tlim - t_used) : 0u;
            if (t_rem < rem) rem = t_rem;
        }
        if (rem == 0u && pol->quota_bytes > 0u) {
            store->total_preflight_rejects++;
            pthread_mutex_unlock(&store->mu);
            free(s);
            upload_set_err(err_buf, err_cap, "upload disk quota exhausted");
            return TRIPI_UPLOAD_ERR_QUOTA_EXCEEDED;
        }
        if (initial_reserve > rem) initial_reserve = rem;
    }

    TriPiUploadError qerr = upload_reserve_quota_locked(store, req->ns, tenant,
                                                        initial_reserve, true);
    if (qerr != TRIPI_UPLOAD_OK) {
        store->total_preflight_rejects++;
        pthread_mutex_unlock(&store->mu);
        free(s);
        upload_set_err(err_buf, err_cap, "%s",
                       qerr == TRIPI_UPLOAD_ERR_BUSY
                           ? "maximum concurrent uploads reached"
                           : "upload disk quota exceeded");
        return qerr;
    }

    uint64_t seq = store->next_seq++;
    s->seq_id = seq;
    s->reserved_bytes = initial_reserve;
    s->quota_held = true;

    /* Generate opaque server-owned temp filename mixed with CSPRNG bytes
     * (never predictable from pid+seq+time alone, never derived from client input). */
    char seed_buf[128];
    int slen = snprintf(seed_buf, sizeof(seed_buf), "tmp:%d:%" PRIu64 ":%.9f:%d",
                        (int)getpid(), seq, s->start_mono, (int)req->ns);
    TriPiSha256 id_sha;
    uint8_t id_dig[TRIPI_SHA256_BYTES];
    char id_hex[TRIPI_SHA256_HEX];
    tripi_sha256_init(&id_sha);
    tripi_sha256_update(&id_sha, "tripi.upload.tmp.v2:", 20u);
    tripi_sha256_update(&id_sha, tmp_rnd, sizeof(tmp_rnd));
    tripi_sha256_update(&id_sha, seed_buf, slen > 0 ? (size_t)slen : 0u);
    tripi_sha256_final(&id_sha, id_dig);
    tripi_sha256_hex(id_dig, id_hex);
    (void)snprintf(s->tmp_basename, sizeof(s->tmp_basename),
                   "up-%.24s-%" PRIu64 ".part", id_hex, seq);
    s->active_tmp_slot = upload_register_active_tmp_locked(store, s->tmp_basename);
    pthread_mutex_unlock(&store->mu);

    if (s->active_tmp_slot < 0) {
        upload_session_cleanup_fail(s, TRIPI_UPLOAD_ERR_BUSY, false);
        free(s);
        upload_set_err(err_buf, err_cap, "active temp slot table exhausted");
        return TRIPI_UPLOAD_ERR_BUSY;
    }

    int pn = snprintf(s->tmp_path, sizeof(s->tmp_path), "%s/%s",
                      store->ns_tmp_dir[req->ns], s->tmp_basename);
    if (pn <= 0 || (size_t)pn >= sizeof(s->tmp_path)) {
        upload_session_cleanup_fail(s, TRIPI_UPLOAD_ERR_IO, false);
        free(s);
        upload_set_err(err_buf, err_cap, "temp path overflow");
        return TRIPI_UPLOAD_ERR_IO;
    }

    /* 7. Open opaque temp file strictly with O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC (mode 0600). */
    int fd = open(s->tmp_path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) {
        int saved = errno;
        s->tmp_path[0] = '\0'; /* File was not created; do not unlink. */
        TriPiUploadError ferr = (saved == ENOSPC || saved == EDQUOT)
                              ? TRIPI_UPLOAD_ERR_DISK_FULL
                              : TRIPI_UPLOAD_ERR_IO;
        upload_session_cleanup_fail(s, ferr, false);
        free(s);
        upload_set_err(err_buf, err_cap, "failed to create temp upload file: %s", strerror(saved));
        return ferr;
    }
    s->fd = fd;

    *out_session = s;
    return TRIPI_UPLOAD_OK;
}

TriPiUploadError tripi_upload_write_chunk(TriPiUploadSession *s,
                                          const void *data, size_t len,
                                          char *err_buf, size_t err_cap) {
    if (!s || (len > 0u && !data)) {
        upload_set_err(err_buf, err_cap, "invalid write_chunk arguments");
        return TRIPI_UPLOAD_ERR_INVALID_ARG;
    }
    if (s->state != UPLOAD_SESS_ACTIVE) {
        upload_set_err(err_buf, err_cap, "upload session is not active");
        return TRIPI_UPLOAD_ERR_STATE;
    }

    /* 1. Enforce monotonic deadline. */
    if (upload_now_sec(s->store) > s->deadline_mono) {
        upload_set_err(err_buf, err_cap, "upload monotonic deadline exceeded");
        upload_session_cleanup_fail(s, TRIPI_UPLOAD_ERR_TIMEOUT, false);
        return TRIPI_UPLOAD_ERR_TIMEOUT;
    }

    if (len == 0u) return TRIPI_UPLOAD_OK;

    /* 2. Overflow-checked cumulative byte ceiling + declared-size check. */
    uint64_t next_total = 0u;
    if (!upload_u64_add(s->received_bytes, (uint64_t)len, &next_total) ||
        next_total > s->max_object_bytes) {
        upload_set_err(err_buf, err_cap,
                       "cumulative upload bytes exceed namespace ceiling %" PRIu64,
                       s->max_object_bytes);
        upload_session_cleanup_fail(s, TRIPI_UPLOAD_ERR_TOO_LARGE, false);
        return TRIPI_UPLOAD_ERR_TOO_LARGE;
    }
    if (s->has_expected_size && next_total > s->expected_size) {
        upload_set_err(err_buf, err_cap,
                       "received bytes %" PRIu64 " exceed declared size %" PRIu64,
                       next_total, s->expected_size);
        upload_session_cleanup_fail(s, TRIPI_UPLOAD_ERR_SIZE_MISMATCH, false);
        return TRIPI_UPLOAD_ERR_SIZE_MISMATCH;
    }

    /* 3. Dynamic atomic disk-quota expansion for chunked uploads growing past reservation. */
    if (next_total > s->reserved_bytes) {
        uint64_t deficit = next_total - s->reserved_bytes;
        uint64_t want = deficit;
        if (want < s->store->chunk_reserve_step_bytes) {
            want = s->store->chunk_reserve_step_bytes;
        }
        /* Clamp growth request to remaining namespace object ceiling. */
        uint64_t obj_rem = s->max_object_bytes - s->reserved_bytes;
        if (want > obj_rem) want = obj_rem;

        pthread_mutex_lock(&s->store->mu);
        TriPiUploadError qerr = upload_reserve_quota_locked(s->store, s->ns, s->tenant_id,
                                                            want, false);
        if (qerr != TRIPI_UPLOAD_OK && want > deficit) {
            /* Fall back to reserving exact deficit if step exceeded remaining quota. */
            qerr = upload_reserve_quota_locked(s->store, s->ns, s->tenant_id, deficit, false);
            if (qerr == TRIPI_UPLOAD_OK) want = deficit;
        }
        pthread_mutex_unlock(&s->store->mu);

        if (qerr != TRIPI_UPLOAD_OK) {
            upload_set_err(err_buf, err_cap, "upload disk quota exceeded during streaming");
            upload_session_cleanup_fail(s, qerr, false);
            return qerr;
        }
        s->reserved_bytes += want;

        if (s->store->min_free_disk_bytes > 0u || s->store->hooks.disk_free_fn != NULL) {
            uint64_t avail = 0u;
            if (upload_probe_disk_free(s->store, s->store->ns_tmp_dir[s->ns], &avail) == 0) {
                uint64_t need = 0u;
                if (!upload_u64_add(want, s->store->min_free_disk_bytes, &need) ||
                    avail < need) {
                    upload_set_err(err_buf, err_cap, "disk space floor reached during streaming");
                    upload_session_cleanup_fail(s, TRIPI_UPLOAD_ERR_DISK_FULL, false);
                    return TRIPI_UPLOAD_ERR_DISK_FULL;
                }
            }
        }
    }

    /* 4. Update running SHA-256 digest incrementally. */
    const uint8_t *p = (const uint8_t *)data;
    tripi_sha256_update(&s->sha, p, len);
    s->received_bytes = next_total;

    /* 5. Write through fixed 64 KiB buffer (O(1) memory, zero heap allocs). */
    size_t rem = len;
    while (rem > 0u) {
        if (s->write_buf_len == 0u && rem >= TRIPI_UPLOAD_WRITE_BUF_BYTES) {
            /* Direct 64 KiB-aligned write avoids redundant memcpy while keeping writes bounded. */
            size_t chunk = TRIPI_UPLOAD_WRITE_BUF_BYTES;
            TriPiUploadError werr = upload_flush_bytes(s, p, chunk, err_buf, err_cap);
            if (werr != TRIPI_UPLOAD_OK) {
                upload_session_cleanup_fail(s, werr, false);
                return werr;
            }
            p += chunk;
            rem -= chunk;
            continue;
        }
        size_t space = TRIPI_UPLOAD_WRITE_BUF_BYTES - s->write_buf_len;
        size_t copy_n = rem < space ? rem : space;
        memcpy(s->write_buf + s->write_buf_len, p, copy_n);
        s->write_buf_len += copy_n;
        p += copy_n;
        rem -= copy_n;
        if (s->write_buf_len == TRIPI_UPLOAD_WRITE_BUF_BYTES) {
            TriPiUploadError werr = upload_flush_buffer(s, err_buf, err_cap);
            if (werr != TRIPI_UPLOAD_OK) {
                upload_session_cleanup_fail(s, werr, false);
                return werr;
            }
        }
    }

    return TRIPI_UPLOAD_OK;
}

/* ============================================================================
 * Built-In Incremental RFC 9112 Chunked Transfer-Encoding Decoder
 * ============================================================================ */

static uint64_t upload_chunk_wire_cap(const TriPiUploadSession *s) {
    uint64_t body_cap = s->max_object_bytes;
    if (s->has_expected_size && s->expected_size < body_cap) {
        body_cap = s->expected_size;
    }
    uint64_t overhead = (uint64_t)TRIPI_UPLOAD_MAX_CHUNK_OVERHEAD + (body_cap / 8u);
    uint64_t cap = 0u;
    if (!upload_u64_add(body_cap, overhead, &cap)) return UINT64_MAX;
    return cap;
}

static uint64_t upload_chunk_framing_cap(const TriPiUploadSession *s) {
    uint64_t cap = 0u;
    if (!upload_u64_add((uint64_t)TRIPI_UPLOAD_MAX_CHUNK_OVERHEAD,
                        s->received_bytes / 8u, &cap)) {
        return UINT64_MAX;
    }
    return cap;
}

static bool upload_is_qdtext(unsigned char c) {
    if (c == '\t' || c == ' ' || c == 0x21u) return true;
    if (c >= 0x23u && c <= 0x5Bu) return true;
    if (c >= 0x5Du && c <= 0x7Eu) return true;
    if (c >= 0x80u) return true;
    return false;
}

static bool upload_is_quoted_pair_char(unsigned char c) {
    return (c == '\t' || c == ' ' || (c >= 0x21u && c <= 0x7Eu) || c >= 0x80u);
}

/* Strictly aligned with csrc/tripi_server_http.c parse_chunk_size_line():
 * rejects bare trailing BWS after chunk-size or chunk-ext, enforces RFC 9110
 * token/quoted-string grammar, and rejects >16 hex digits / uint64 overflow. */
static TriPiUploadError upload_parse_chunk_size_line(const char *line, size_t len,
                                                     uint64_t *out_size) {
    if (!line || len == 0u) return TRIPI_UPLOAD_ERR_INVALID_CHUNK;

    size_t pos = 0u;
    size_t hex_digits = 0u;
    uint64_t val = 0u;

    while (pos < len) {
        int hv = upload_hex_val(line[pos]);
        if (hv < 0) break;
        hex_digits++;
        if (hex_digits > TRIPI_UPLOAD_MAX_CHUNK_HEX_DIGITS) {
            return TRIPI_UPLOAD_ERR_INVALID_CHUNK;
        }
        if (val > (UINT64_MAX - (uint64_t)hv) / 16u) {
            return TRIPI_UPLOAD_ERR_INVALID_CHUNK;
        }
        val = (val << 4) | (uint64_t)hv;
        pos++;
    }
    if (hex_digits == 0u) return TRIPI_UPLOAD_ERR_INVALID_CHUNK;

    /* Optional chunk-ext = *( BWS ";" BWS chunk-ext-name [ BWS "=" BWS chunk-ext-val ] ) */
    while (pos < len) {
        size_t ws_start = pos;
        while (pos < len && (line[pos] == ' ' || line[pos] == '\t')) pos++;
        if (pos == len) {
            /* Bare trailing whitespace after chunk-size or chunk-ext with no ';' is invalid */
            if (pos > ws_start) return TRIPI_UPLOAD_ERR_INVALID_CHUNK;
            break;
        }
        if (line[pos] != ';') return TRIPI_UPLOAD_ERR_INVALID_CHUNK;
        pos++; /* consume ';' */
        while (pos < len && (line[pos] == ' ' || line[pos] == '\t')) pos++;
        size_t name_start = pos;
        while (pos < len && upload_is_tchar((unsigned char)line[pos])) pos++;
        if (pos == name_start) return TRIPI_UPLOAD_ERR_INVALID_CHUNK;
        size_t after_name = pos;
        while (pos < len && (line[pos] == ' ' || line[pos] == '\t')) pos++;
        if (pos < len && line[pos] == '=') {
            pos++; /* consume '=' */
            while (pos < len && (line[pos] == ' ' || line[pos] == '\t')) pos++;
            if (pos >= len) return TRIPI_UPLOAD_ERR_INVALID_CHUNK;
            if (line[pos] == '"') {
                pos++;
                bool closed = false;
                while (pos < len) {
                    unsigned char c = (unsigned char)line[pos++];
                    if (c == '\\') {
                        if (pos >= len) return TRIPI_UPLOAD_ERR_INVALID_CHUNK;
                        unsigned char esc = (unsigned char)line[pos++];
                        if (!upload_is_quoted_pair_char(esc)) {
                            return TRIPI_UPLOAD_ERR_INVALID_CHUNK;
                        }
                    } else if (c == '"') {
                        closed = true;
                        break;
                    } else if (!upload_is_qdtext(c)) {
                        return TRIPI_UPLOAD_ERR_INVALID_CHUNK;
                    }
                }
                if (!closed) return TRIPI_UPLOAD_ERR_INVALID_CHUNK;
            } else {
                size_t val_start = pos;
                while (pos < len && upload_is_tchar((unsigned char)line[pos])) pos++;
                if (pos == val_start) return TRIPI_UPLOAD_ERR_INVALID_CHUNK;
            }
        } else if (pos == len && pos > after_name) {
            return TRIPI_UPLOAD_ERR_INVALID_CHUNK;
        } else {
            if (pos < len && line[pos] != ';') {
                return TRIPI_UPLOAD_ERR_INVALID_CHUNK;
            }
        }
    }

    *out_size = val;
    return TRIPI_UPLOAD_OK;
}

static TriPiUploadError upload_validate_trailer_line(const char *line, size_t len) {
    if (len == 0u) return TRIPI_UPLOAD_OK;
    const char *colon = (const char *)memchr(line, ':', len);
    if (!colon || colon == line) return TRIPI_UPLOAD_ERR_INVALID_CHUNK;
    size_t name_len = (size_t)(colon - line);
    for (size_t i = 0u; i < name_len; i++) {
        if (!upload_is_tchar((unsigned char)line[i])) return TRIPI_UPLOAD_ERR_INVALID_CHUNK;
    }
    if (upload_is_forbidden_trailer(line, name_len)) {
        return TRIPI_UPLOAD_ERR_FORBIDDEN_TRAILER;
    }
    /* Validate trailer value contains only VCHAR / SP / HTAB / obs-text. */
    for (size_t i = name_len + 1u; i < len; i++) {
        unsigned char c = (unsigned char)line[i];
        if (c != '\t' && (c < 0x20u || c == 0x7Fu)) {
            return TRIPI_UPLOAD_ERR_INVALID_CHUNK;
        }
    }
    return TRIPI_UPLOAD_OK;
}

TriPiUploadChunkResult tripi_upload_feed_chunked(TriPiUploadSession *s,
                                                 const uint8_t *wire, size_t len,
                                                 size_t *out_consumed,
                                                 TriPiUploadError *out_err,
                                                 char *err_buf, size_t err_cap) {
    if (out_consumed) *out_consumed = 0u;
    if (out_err) *out_err = TRIPI_UPLOAD_OK;

    if (!s || (len > 0u && !wire)) {
        if (out_err) *out_err = TRIPI_UPLOAD_ERR_INVALID_ARG;
        upload_set_err(err_buf, err_cap, "invalid chunked feed arguments");
        return TRIPI_UPLOAD_CHUNK_ERROR;
    }
    if (s->framing != TRIPI_UPLOAD_FRAMING_CHUNKED || s->state != UPLOAD_SESS_ACTIVE) {
        if (out_err) *out_err = TRIPI_UPLOAD_ERR_STATE;
        upload_set_err(err_buf, err_cap, "session is not an active chunked upload");
        return TRIPI_UPLOAD_CHUNK_ERROR;
    }
    if (s->chunk_state == CHUNK_ST_DONE) {
        return TRIPI_UPLOAD_CHUNK_COMPLETE;
    }

    /* Enforce monotonic deadline on every chunked wire feed. */
    if (upload_now_sec(s->store) > s->deadline_mono) {
        upload_set_err(err_buf, err_cap, "upload monotonic deadline exceeded");
        s->chunk_state = CHUNK_ST_ERROR;
        upload_session_cleanup_fail(s, TRIPI_UPLOAD_ERR_TIMEOUT, false);
        if (out_err) *out_err = TRIPI_UPLOAD_ERR_TIMEOUT;
        return TRIPI_UPLOAD_CHUNK_ERROR;
    }

    uint64_t max_wire_bytes = upload_chunk_wire_cap(s);
    size_t pos = 0u;
    while (pos < len && s->chunk_state != CHUNK_ST_DONE && s->chunk_state != CHUNK_ST_ERROR) {
        switch (s->chunk_state) {
            case CHUNK_ST_SIZE_LINE:
            case CHUNK_ST_TRAILERS: {
                uint8_t b = wire[pos++];
                if (s->chunk_wire_bytes >= max_wire_bytes ||
                    s->chunk_framing_bytes >= upload_chunk_framing_cap(s)) {
                    upload_set_err(err_buf, err_cap,
                                   "chunked upload wire overhead exceeds limit");
                    s->chunk_state = CHUNK_ST_ERROR;
                    upload_session_cleanup_fail(s, TRIPI_UPLOAD_ERR_TOO_LARGE, false);
                    if (out_err) *out_err = TRIPI_UPLOAD_ERR_TOO_LARGE;
                    if (out_consumed) *out_consumed = pos;
                    return TRIPI_UPLOAD_CHUNK_ERROR;
                }
                s->chunk_wire_bytes++;
                s->chunk_framing_bytes++;
                if (b == 0u) {
                    upload_set_err(err_buf, err_cap, "embedded NUL byte in chunk framing");
                    s->chunk_state = CHUNK_ST_ERROR;
                    upload_session_cleanup_fail(s, TRIPI_UPLOAD_ERR_INVALID_CHUNK, false);
                    if (out_err) *out_err = TRIPI_UPLOAD_ERR_INVALID_CHUNK;
                    if (out_consumed) *out_consumed = pos;
                    return TRIPI_UPLOAD_CHUNK_ERROR;
                }
                if (s->chunk_saw_cr) {
                    if (b != '\n') {
                        upload_set_err(err_buf, err_cap, "bare CR in chunk framing");
                        s->chunk_state = CHUNK_ST_ERROR;
                        upload_session_cleanup_fail(s, TRIPI_UPLOAD_ERR_INVALID_CHUNK, false);
                        if (out_err) *out_err = TRIPI_UPLOAD_ERR_INVALID_CHUNK;
                        if (out_consumed) *out_consumed = pos;
                        return TRIPI_UPLOAD_CHUNK_ERROR;
                    }
                    s->chunk_saw_cr = false;
                    s->chunk_line[s->chunk_line_len] = '\0';

                    if (s->chunk_state == CHUNK_ST_SIZE_LINE) {
                        if (s->chunk_count >= TRIPI_UPLOAD_MAX_CHUNKS) {
                            upload_set_err(err_buf, err_cap,
                                           "chunked upload exceeds maximum chunk count");
                            s->chunk_state = CHUNK_ST_ERROR;
                            upload_session_cleanup_fail(s, TRIPI_UPLOAD_ERR_TOO_LARGE, false);
                            if (out_err) *out_err = TRIPI_UPLOAD_ERR_TOO_LARGE;
                            if (out_consumed) *out_consumed = pos;
                            return TRIPI_UPLOAD_CHUNK_ERROR;
                        }
                        s->chunk_count++;

                        uint64_t csz = 0u;
                        TriPiUploadError perr = upload_parse_chunk_size_line(
                            s->chunk_line, s->chunk_line_len, &csz);
                        s->chunk_line_len = 0u;
                        if (perr != TRIPI_UPLOAD_OK) {
                            upload_set_err(err_buf, err_cap, "malformed chunk size line");
                            s->chunk_state = CHUNK_ST_ERROR;
                            upload_session_cleanup_fail(s, perr, false);
                            if (out_err) *out_err = perr;
                            if (out_consumed) *out_consumed = pos;
                            return TRIPI_UPLOAD_CHUNK_ERROR;
                        }
                        if (csz == 0u) {
                            s->chunk_state = CHUNK_ST_TRAILERS;
                        } else {
                            /* Check declared chunk against object & wire ceilings BEFORE accepting bytes! */
                            uint64_t proj = 0u;
                            if (!upload_u64_add(s->received_bytes, csz, &proj) ||
                                proj > s->max_object_bytes) {
                                upload_set_err(err_buf, err_cap,
                                               "chunk size exceeds namespace object limit");
                                s->chunk_state = CHUNK_ST_ERROR;
                                upload_session_cleanup_fail(s, TRIPI_UPLOAD_ERR_TOO_LARGE, false);
                                if (out_err) *out_err = TRIPI_UPLOAD_ERR_TOO_LARGE;
                                if (out_consumed) *out_consumed = pos;
                                return TRIPI_UPLOAD_CHUNK_ERROR;
                            }
                            if (s->has_expected_size && proj > s->expected_size) {
                                upload_set_err(err_buf, err_cap,
                                               "chunk size exceeds expected upload size");
                                s->chunk_state = CHUNK_ST_ERROR;
                                upload_session_cleanup_fail(s, TRIPI_UPLOAD_ERR_SIZE_MISMATCH, false);
                                if (out_err) *out_err = TRIPI_UPLOAD_ERR_SIZE_MISMATCH;
                                if (out_consumed) *out_consumed = pos;
                                return TRIPI_UPLOAD_CHUNK_ERROR;
                            }
                            uint64_t proj_wire = 0u;
                            if (!upload_u64_add(s->chunk_wire_bytes, csz, &proj_wire) ||
                                proj_wire > max_wire_bytes) {
                                upload_set_err(err_buf, err_cap,
                                               "chunked upload wire size exceeds limit");
                                s->chunk_state = CHUNK_ST_ERROR;
                                upload_session_cleanup_fail(s, TRIPI_UPLOAD_ERR_TOO_LARGE, false);
                                if (out_err) *out_err = TRIPI_UPLOAD_ERR_TOO_LARGE;
                                if (out_consumed) *out_consumed = pos;
                                return TRIPI_UPLOAD_CHUNK_ERROR;
                            }
                            s->chunk_rem = csz;
                            s->chunk_state = CHUNK_ST_DATA;
                        }
                    } else {
                        /* CHUNK_ST_TRAILERS */
                        size_t tlen = s->chunk_line_len;
                        s->chunk_line_len = 0u;
                        if (tlen == 0u) {
                            s->chunk_state = CHUNK_ST_DONE;
                        } else {
                            s->trailer_count++;
                            s->trailer_bytes += tlen + 2u;
                            if (s->trailer_count > TRIPI_UPLOAD_MAX_TRAILERS ||
                                s->trailer_bytes > TRIPI_UPLOAD_MAX_TRAILER_BYTES) {
                                upload_set_err(err_buf, err_cap, "chunked trailers exceed limit");
                                s->chunk_state = CHUNK_ST_ERROR;
                                upload_session_cleanup_fail(s, TRIPI_UPLOAD_ERR_INVALID_CHUNK, false);
                                if (out_err) *out_err = TRIPI_UPLOAD_ERR_INVALID_CHUNK;
                                if (out_consumed) *out_consumed = pos;
                                return TRIPI_UPLOAD_CHUNK_ERROR;
                            }
                            TriPiUploadError terr = upload_validate_trailer_line(s->chunk_line, tlen);
                            if (terr != TRIPI_UPLOAD_OK) {
                                upload_set_err(err_buf, err_cap,
                                               terr == TRIPI_UPLOAD_ERR_FORBIDDEN_TRAILER
                                                   ? "forbidden security/framing trailer"
                                                   : "malformed chunked trailer");
                                s->chunk_state = CHUNK_ST_ERROR;
                                upload_session_cleanup_fail(s, terr, false);
                                if (out_err) *out_err = terr;
                                if (out_consumed) *out_consumed = pos;
                                return TRIPI_UPLOAD_CHUNK_ERROR;
                            }
                        }
                    }
                    break;
                }

                if (b == '\r') {
                    s->chunk_saw_cr = true;
                } else if (b == '\n') {
                    upload_set_err(err_buf, err_cap, "bare LF in chunk framing");
                    s->chunk_state = CHUNK_ST_ERROR;
                    upload_session_cleanup_fail(s, TRIPI_UPLOAD_ERR_INVALID_CHUNK, false);
                    if (out_err) *out_err = TRIPI_UPLOAD_ERR_INVALID_CHUNK;
                    if (out_consumed) *out_consumed = pos;
                    return TRIPI_UPLOAD_CHUNK_ERROR;
                } else {
                    if (s->chunk_line_len >= TRIPI_UPLOAD_MAX_CHUNK_LINE_BYTES) {
                        upload_set_err(err_buf, err_cap, "chunk line exceeds 4096 byte ceiling");
                        s->chunk_state = CHUNK_ST_ERROR;
                        upload_session_cleanup_fail(s, TRIPI_UPLOAD_ERR_INVALID_CHUNK, false);
                        if (out_err) *out_err = TRIPI_UPLOAD_ERR_INVALID_CHUNK;
                        if (out_consumed) *out_consumed = pos;
                        return TRIPI_UPLOAD_CHUNK_ERROR;
                    }
                    s->chunk_line[s->chunk_line_len++] = (char)b;
                }
                break;
            }

            case CHUNK_ST_DATA: {
                size_t avail = len - pos;
                size_t take = (s->chunk_rem < (uint64_t)avail) ? (size_t)s->chunk_rem : avail;
                TriPiUploadError werr = tripi_upload_write_chunk(s, wire + pos, take,
                                                                 err_buf, err_cap);
                pos += take;
                s->chunk_wire_bytes += (uint64_t)take;
                if (werr != TRIPI_UPLOAD_OK) {
                    s->chunk_state = CHUNK_ST_ERROR;
                    if (out_err) *out_err = werr;
                    if (out_consumed) *out_consumed = pos;
                    return TRIPI_UPLOAD_CHUNK_ERROR;
                }
                s->chunk_rem -= (uint64_t)take;
                if (s->chunk_rem == 0u) {
                    s->chunk_state = CHUNK_ST_DATA_CR;
                }
                break;
            }

            case CHUNK_ST_DATA_CR: {
                uint8_t b = wire[pos++];
                if (s->chunk_wire_bytes >= max_wire_bytes ||
                    s->chunk_framing_bytes >= upload_chunk_framing_cap(s)) {
                    upload_set_err(err_buf, err_cap,
                                   "chunked upload wire overhead exceeds limit");
                    s->chunk_state = CHUNK_ST_ERROR;
                    upload_session_cleanup_fail(s, TRIPI_UPLOAD_ERR_TOO_LARGE, false);
                    if (out_err) *out_err = TRIPI_UPLOAD_ERR_TOO_LARGE;
                    if (out_consumed) *out_consumed = pos;
                    return TRIPI_UPLOAD_CHUNK_ERROR;
                }
                s->chunk_wire_bytes++;
                s->chunk_framing_bytes++;
                if (b != '\r') {
                    upload_set_err(err_buf, err_cap, "missing CR after chunk payload");
                    s->chunk_state = CHUNK_ST_ERROR;
                    upload_session_cleanup_fail(s, TRIPI_UPLOAD_ERR_INVALID_CHUNK, false);
                    if (out_err) *out_err = TRIPI_UPLOAD_ERR_INVALID_CHUNK;
                    if (out_consumed) *out_consumed = pos;
                    return TRIPI_UPLOAD_CHUNK_ERROR;
                }
                s->chunk_state = CHUNK_ST_DATA_LF;
                break;
            }

            case CHUNK_ST_DATA_LF: {
                uint8_t b = wire[pos++];
                if (s->chunk_wire_bytes >= max_wire_bytes ||
                    s->chunk_framing_bytes >= upload_chunk_framing_cap(s)) {
                    upload_set_err(err_buf, err_cap,
                                   "chunked upload wire overhead exceeds limit");
                    s->chunk_state = CHUNK_ST_ERROR;
                    upload_session_cleanup_fail(s, TRIPI_UPLOAD_ERR_TOO_LARGE, false);
                    if (out_err) *out_err = TRIPI_UPLOAD_ERR_TOO_LARGE;
                    if (out_consumed) *out_consumed = pos;
                    return TRIPI_UPLOAD_CHUNK_ERROR;
                }
                s->chunk_wire_bytes++;
                s->chunk_framing_bytes++;
                if (b != '\n') {
                    upload_set_err(err_buf, err_cap, "missing LF after chunk payload CR");
                    s->chunk_state = CHUNK_ST_ERROR;
                    upload_session_cleanup_fail(s, TRIPI_UPLOAD_ERR_INVALID_CHUNK, false);
                    if (out_err) *out_err = TRIPI_UPLOAD_ERR_INVALID_CHUNK;
                    if (out_consumed) *out_consumed = pos;
                    return TRIPI_UPLOAD_CHUNK_ERROR;
                }
                s->chunk_state = CHUNK_ST_SIZE_LINE;
                break;
            }

            default:
                break;
        }
    }

    if (out_consumed) *out_consumed = pos;
    if (s->chunk_state == CHUNK_ST_DONE) return TRIPI_UPLOAD_CHUNK_COMPLETE;
    return TRIPI_UPLOAD_CHUNK_NEED_DATA;
}

/* ============================================================================
 * Atomic Commit, Verification & Publication
 * ============================================================================ */

TriPiUploadError tripi_upload_commit(TriPiUploadSession *s,
                                     TriPiUploadObject *out_obj,
                                     char *err_buf, size_t err_cap) {
    if (!s) {
        upload_set_err(err_buf, err_cap, "null upload session");
        return TRIPI_UPLOAD_ERR_INVALID_ARG;
    }
    if (s->state != UPLOAD_SESS_ACTIVE) {
        upload_set_err(err_buf, err_cap, "upload session is not active");
        return TRIPI_UPLOAD_ERR_STATE;
    }

    /* 1. Deadline check. */
    double now = upload_now_sec(s->store);
    if (now > s->deadline_mono) {
        upload_set_err(err_buf, err_cap, "upload deadline exceeded prior to commit");
        upload_session_cleanup_fail(s, TRIPI_UPLOAD_ERR_TIMEOUT, false);
        return TRIPI_UPLOAD_ERR_TIMEOUT;
    }

    /* 2. Framing completeness & exact byte-length verification BEFORE publication. */
    if (s->framing == TRIPI_UPLOAD_FRAMING_CHUNKED && s->chunk_state != CHUNK_ST_DONE) {
        upload_set_err(err_buf, err_cap, "incomplete chunked stream at commit");
        upload_session_cleanup_fail(s, TRIPI_UPLOAD_ERR_INVALID_CHUNK, false);
        return TRIPI_UPLOAD_ERR_INVALID_CHUNK;
    }
    if (s->has_expected_size && s->received_bytes != s->expected_size) {
        upload_set_err(err_buf, err_cap,
                       "upload truncated/mismatched: got %" PRIu64 " bytes, expected %" PRIu64,
                       s->received_bytes, s->expected_size);
        upload_session_cleanup_fail(s, TRIPI_UPLOAD_ERR_SIZE_MISMATCH, false);
        return TRIPI_UPLOAD_ERR_SIZE_MISMATCH;
    }

    /* 3. Flush remaining 64 KiB buffer bytes to temp file. */
    TriPiUploadError ferr = upload_flush_buffer(s, err_buf, err_cap);
    if (ferr != TRIPI_UPLOAD_OK) {
        upload_session_cleanup_fail(s, ferr, false);
        return ferr;
    }

    /* 4. Finalize running SHA-256 and verify constant-time digest match when provided. */
    uint8_t computed_dig[TRIPI_SHA256_BYTES];
    char computed_hex[TRIPI_SHA256_HEX];
    tripi_sha256_final(&s->sha, computed_dig);
    tripi_sha256_hex(computed_dig, computed_hex);

    if (s->has_expected_sha256 &&
        !upload_ct_eq_bytes(computed_dig, s->expected_sha256, TRIPI_SHA256_BYTES)) {
        upload_set_err(err_buf, err_cap,
                       "SHA-256 digest mismatch (expected %.16s..., got %.16s...)",
                       s->expected_sha256_hex, computed_hex);
        upload_session_cleanup_fail(s, TRIPI_UPLOAD_ERR_DIGEST_MISMATCH, false);
        return TRIPI_UPLOAD_ERR_DIGEST_MISMATCH;
    }

    /* 5. fsync + close temp file before atomic rename() publication. */
    if (s->store->sync_on_commit && fsync(s->fd) != 0) {
        int saved = errno;
        TriPiUploadError serr = (saved == ENOSPC || saved == EDQUOT)
                              ? TRIPI_UPLOAD_ERR_DISK_FULL
                              : TRIPI_UPLOAD_ERR_IO;
        upload_set_err(err_buf, err_cap, "fsync failed before upload publication: %s",
                       strerror(saved));
        upload_session_cleanup_fail(s, serr, false);
        return serr;
    }
    if (close(s->fd) != 0) {
        int saved = errno;
        s->fd = -1;
        TriPiUploadError cerr = (saved == ENOSPC || saved == EDQUOT)
                              ? TRIPI_UPLOAD_ERR_DISK_FULL
                              : TRIPI_UPLOAD_ERR_IO;
        upload_set_err(err_buf, err_cap, "close failed before upload publication: %s",
                       strerror(saved));
        upload_session_cleanup_fail(s, cerr, false);
        return cerr;
    }
    s->fd = -1;

    /* 6. Construct strictly server-generated opaque object_id and destination path. */
    TriPiUploadObject obj;
    memset(&obj, 0, sizeof(obj));
    obj.ns = s->ns;
    (void)snprintf(obj.tenant_id, sizeof(obj.tenant_id), "%s", s->tenant_id);
    memcpy(obj.sha256_hex, computed_hex, TRIPI_SHA256_HEX);
    (void)snprintf(obj.sanitized_filename, sizeof(obj.sanitized_filename), "%s", s->sanitized_filename);
    (void)snprintf(obj.content_type, sizeof(obj.content_type), "%s", s->content_type);
    obj.size_bytes = s->received_bytes;
    obj.created_mono = now;
    const TriPiUploadNsPolicy *pol = &s->store->ns_policy[s->ns];
    obj.expires_mono = (pol->ttl_sec > 0.0) ? (now + pol->ttl_sec) : 0.0;

    char parent_dir[TRIPI_UPLOAD_MAX_PATH_LEN];
    char art_thash[17];
    art_thash[0] = '\0';
    if (s->ns == TRIPI_UPLOAD_NS_MODEL_BLOB) {
        (void)snprintf(obj.object_id, sizeof(obj.object_id), "sha256:%s", computed_hex);
        (void)snprintf(parent_dir, sizeof(parent_dir), "%s", s->store->blobs_sha256_dir);
        int pn = snprintf(obj.final_path, sizeof(obj.final_path), "%s/%s",
                          parent_dir, computed_hex);
        if (pn <= 0 || (size_t)pn >= sizeof(obj.final_path)) {
            upload_set_err(err_buf, err_cap, "blob destination path overflow");
            upload_session_cleanup_fail(s, TRIPI_UPLOAD_ERR_IO, false);
            return TRIPI_UPLOAD_ERR_IO;
        }
    } else {
        upload_tenant_dir_hash(s->tenant_id, art_thash);
        int dn = snprintf(parent_dir, sizeof(parent_dir), "%s/%s",
                          s->store->ns_dir[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT], art_thash);
        if (dn <= 0 || (size_t)dn >= sizeof(parent_dir) || upload_ensure_dir(parent_dir) != 0) {
            upload_set_err(err_buf, err_cap, "failed creating tenant artifact directory");
            upload_session_cleanup_fail(s, TRIPI_UPLOAD_ERR_IO, false);
            return TRIPI_UPLOAD_ERR_IO;
        }
        /* Generate unpredictable opaque server ID mixed with 128-bit CSPRNG: file_<32-hex>. */
        uint8_t id_rnd[16];
        (void)tripi_csprng_bytes(id_rnd, sizeof(id_rnd));
        char id_seed[192];
        int islen = snprintf(id_seed, sizeof(id_seed), "art:%s:%s:%" PRIu64 ":%d:%.9f",
                             art_thash, computed_hex, s->seq_id, (int)getpid(), now);
        TriPiSha256 oid_sha;
        uint8_t oid_dig[TRIPI_SHA256_BYTES];
        char oid_hex[TRIPI_SHA256_HEX];
        tripi_sha256_init(&oid_sha);
        tripi_sha256_update(&oid_sha, "tripi.upload.id.v2:", 19u);
        tripi_sha256_update(&oid_sha, id_rnd, sizeof(id_rnd));
        tripi_sha256_update(&oid_sha, id_seed, islen > 0 ? (size_t)islen : 0u);
        tripi_sha256_final(&oid_sha, oid_dig);
        tripi_sha256_hex(oid_dig, oid_hex);
        (void)snprintf(obj.object_id, sizeof(obj.object_id), "file_%.32s", oid_hex);
        int pn = snprintf(obj.final_path, sizeof(obj.final_path), "%s/%s.bin",
                          parent_dir, obj.object_id);
        if (pn <= 0 || (size_t)pn >= sizeof(obj.final_path)) {
            upload_set_err(err_buf, err_cap, "artifact destination path overflow");
            upload_session_cleanup_fail(s, TRIPI_UPLOAD_ERR_IO, false);
            return TRIPI_UPLOAD_ERR_IO;
        }
    }

    /* 7. Deduplication check for content-addressed MODEL_BLOB + atomic catalog commit. */
    pthread_mutex_lock(&s->store->mu);
    if (s->ns == TRIPI_UPLOAD_NS_MODEL_BLOB) {
        UploadCatalogEntry *existing = upload_find_object_locked(s->store,
                                                                 TRIPI_UPLOAD_NS_MODEL_BLOB,
                                                                 obj.object_id);
        if (existing && existing->obj.size_bytes == obj.size_bytes) {
            /* Exact blob already published: release reservation, unlink temp, return dedup. */
            upload_release_reservation_locked(s->store, s->ns, s->tenant_id,
                                              s->reserved_bytes, true);
            if (s->active_tmp_slot >= 0) {
                upload_unregister_active_tmp_locked(s->store, s->active_tmp_slot);
                s->active_tmp_slot = -1;
            }
            s->reserved_bytes = 0u;
            s->quota_held = false;
            s->store->total_commits++;
            TriPiUploadObject ret = existing->obj;
            ret.deduplicated = true;
            pthread_mutex_unlock(&s->store->mu);

            (void)unlink(s->tmp_path);
            s->tmp_path[0] = '\0';
            s->state = UPLOAD_SESS_COMMITTED;
            s->last_err = TRIPI_UPLOAD_OK;
            if (out_obj) *out_obj = ret;
            return TRIPI_UPLOAD_OK;
        }
    }

    /* Pre-check catalog capacity & grow BEFORE rename() so no object becomes visible
     * prior to atomic rename() and no raw pointer is held across mutex unlock/realloc. */
    if (upload_ensure_catalog_capacity_locked(s->store) != 0) {
        pthread_mutex_unlock(&s->store->mu);
        upload_set_err(err_buf, err_cap, "upload object catalog capacity exhausted");
        upload_session_cleanup_fail(s, TRIPI_UPLOAD_ERR_QUOTA_EXCEEDED, false);
        return TRIPI_UPLOAD_ERR_QUOTA_EXCEEDED;
    }
    s->store->catalog_pending++;
    pthread_mutex_unlock(&s->store->mu);

    /* 8. Atomic rename() publication + parent dir fsync(). */
    if (rename(s->tmp_path, obj.final_path) != 0) {
        int saved = errno;
        pthread_mutex_lock(&s->store->mu);
        if (s->store->catalog_pending > 0u) s->store->catalog_pending--;
        pthread_mutex_unlock(&s->store->mu);
        upload_set_err(err_buf, err_cap, "atomic rename publication failed: %s", strerror(saved));
        upload_session_cleanup_fail(s, TRIPI_UPLOAD_ERR_IO, false);
        return TRIPI_UPLOAD_ERR_IO;
    }
    s->tmp_path[0] = '\0'; /* Temp file atomically published at final_path */

    if (s->store->sync_on_commit) {
        (void)upload_fsync_dir(parent_dir);
    }

    /* 9. Atomically publish catalog entry & reconcile reserved_bytes -> used_bytes. */
    pthread_mutex_lock(&s->store->mu);
    if (s->store->catalog_pending > 0u) s->store->catalog_pending--;

    /* Re-check MODEL_BLOB dedup in case two concurrent uploads published identical SHA-256. */
    if (s->ns == TRIPI_UPLOAD_NS_MODEL_BLOB) {
        UploadCatalogEntry *existing = upload_find_object_locked(s->store,
                                                                 TRIPI_UPLOAD_NS_MODEL_BLOB,
                                                                 obj.object_id);
        if (existing && existing->obj.size_bytes == obj.size_bytes) {
            upload_release_reservation_locked(s->store, s->ns, s->tenant_id,
                                              s->reserved_bytes, true);
            if (s->active_tmp_slot >= 0) {
                upload_unregister_active_tmp_locked(s->store, s->active_tmp_slot);
                s->active_tmp_slot = -1;
            }
            s->store->total_commits++;
            s->reserved_bytes = 0u;
            s->quota_held = false;
            TriPiUploadObject ret = existing->obj;
            ret.deduplicated = true;
            pthread_mutex_unlock(&s->store->mu);

            s->state = UPLOAD_SESS_COMMITTED;
            s->last_err = TRIPI_UPLOAD_OK;
            if (out_obj) *out_obj = ret;
            return TRIPI_UPLOAD_OK;
        }
    }

    UploadCatalogEntry *slot = upload_find_free_catalog_slot_locked(s->store);
    if (!slot) {
        pthread_mutex_unlock(&s->store->mu);
        (void)unlink(obj.final_path);
        upload_set_err(err_buf, err_cap, "upload object catalog slot unavailable");
        upload_session_cleanup_fail(s, TRIPI_UPLOAD_ERR_QUOTA_EXCEEDED, false);
        return TRIPI_UPLOAD_ERR_QUOTA_EXCEEDED;
    }
    slot->in_use = true;
    (void)snprintf(slot->tenant_hash, sizeof(slot->tenant_hash), "%s", art_thash);
    slot->obj = obj;
    s->store->catalog_used++;

    upload_release_reservation_locked(s->store, s->ns, s->tenant_id,
                                      s->reserved_bytes, true);
    if (s->active_tmp_slot >= 0) {
        upload_unregister_active_tmp_locked(s->store, s->active_tmp_slot);
        s->active_tmp_slot = -1;
    }
    s->store->global_used_bytes += obj.size_bytes;
    s->store->ns_state[s->ns].used_bytes += obj.size_bytes;
    s->store->ns_state[s->ns].object_count++;
    if (s->ns == TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT) {
        UploadTenantQuota *tq = upload_find_or_add_tenant_locked(s->store, s->tenant_id, true);
        if (tq) tq->used_bytes += obj.size_bytes;
    }
    s->store->total_commits++;
    s->reserved_bytes = 0u;
    s->quota_held = false;
    pthread_mutex_unlock(&s->store->mu);

    s->state = UPLOAD_SESS_COMMITTED;
    s->last_err = TRIPI_UPLOAD_OK;
    if (out_obj) *out_obj = obj;
    return TRIPI_UPLOAD_OK;
}

void tripi_upload_abort(TriPiUploadSession *s) {
    if (!s) return;
    if (s->state == UPLOAD_SESS_ACTIVE) {
        upload_session_cleanup_fail(s, TRIPI_UPLOAD_OK, true);
    }
}

void tripi_upload_session_destroy(TriPiUploadSession *s) {
    if (!s) return;
    if (s->state == UPLOAD_SESS_ACTIVE) {
        upload_session_cleanup_fail(s, TRIPI_UPLOAD_OK, true);
    }
    free(s);
}

uint64_t tripi_upload_session_received_bytes(const TriPiUploadSession *s) {
    return s ? s->received_bytes : 0u;
}

uint64_t tripi_upload_session_reserved_bytes(const TriPiUploadSession *s) {
    return s ? s->reserved_bytes : 0u;
}

TriPiUploadError tripi_upload_session_last_error(const TriPiUploadSession *s) {
    return s ? s->last_err : TRIPI_UPLOAD_ERR_INVALID_ARG;
}

const char *tripi_upload_session_tmp_path(const TriPiUploadSession *s) {
    return (s && s->tmp_path[0] != '\0') ? s->tmp_path : "";
}
